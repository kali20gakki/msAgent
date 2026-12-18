"""盘上证据、文件 SHA256、Amdahl/SLO 与跨状态不变式校验（fail-closed）。

所有校验错误均为 (field, message) 二元组，逐字段指出修法。
本模块不读历史状态的磁盘证据——只校验「当前待提交 draft」与盘上事实。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from ..context import contained
from ..contracts import ContractError, read_json
from . import schemas
from .snapshots import SnapshotStore, file_sha256, fingerprint_tree

Errors = list[tuple[str, str]]

# 单算子层进整网强制门槛：局部加速比必须 > 1.05（收益 > 5%），fail-closed
MIN_LOCAL_SPEEDUP_FOR_VERIFY = 1.05

# 收工硬门槛：剩余整网收益上限为正（> 0%）的机会必须逐项闭环——被某轮 verify
# 整网实测裁决（keep/rollback 均可，rollback 即实测证伪）或以 disposition=rejected
# + rejection_basis + 证据文件显式排除；deferred/未触碰不等于耗尽，同热点其他
# 机会的排除也不能替它闭环；只有申报收益上限为零/负的机会才允许跳过
EXHAUSTED_GAIN_MIN_PCT = 0.0


@dataclass
class Ledger:
    """从已提交状态链实时重算的台账（meta 防篡改的真源）。"""

    original_fingerprint: str | None = None
    verified_best_fingerprint: str | None = None
    working_fingerprint: str | None = None
    unverified_rounds: list[int] = field(default_factory=list)
    completed_rounds: int = 0
    attempts_started: int = 0
    isolated_root: str | None = None
    baseline_median: float | None = None
    noise_band_pct: float | None = None
    prev_verified_median: float | None = None
    prev_verified_latency: dict[str, float | None] = field(default_factory=dict)
    verified_best_round: int | None = None
    cumulative_delta_pct: float | None = None
    prev_committed: tuple[str, int, dict] | None = None  # (state, round, data)
    plans: dict[int, dict] = field(default_factory=dict)
    implements: dict[int, dict] = field(default_factory=dict)
    verifies: dict[int, dict] = field(default_factory=dict)
    committed: dict[str, tuple[str, int, dict]] = field(default_factory=dict)

    @property
    def has_unverified_changes(self) -> bool:
        return bool(self.unverified_rounds)


@dataclass
class ValidateContext:
    workspace: Path
    snapshots: SnapshotStore
    ledger: Ledger
    brief: dict | None
    remaining_s: float | None
    assigned_rounds: int | None
    e2e_reserve_s: float
    round_no: int

    def isolated_path(self) -> Path | None:
        if self.ledger.isolated_root is None:
            return None
        try:
            return contained(self.workspace, self.ledger.isolated_root)
        except ContractError:
            return None


def _err(errors: Errors, field_: str, message: str) -> None:
    errors.append((field_, message))


def _evidence(ctx: ValidateContext, ref: Any, field_: str, errors: Errors) -> None:
    """证据文件必须位于 workspace 内、真实存在且非空。"""
    if not isinstance(ref, str) or not ref.strip():
        _err(errors, field_, "证据路径应为非空字符串")
        return
    try:
        path = contained(ctx.workspace, ref)
    except ContractError as exc:
        _err(errors, field_, str(exc))
        return
    if not path.is_file() or path.stat().st_size == 0:
        _err(errors, field_, f"证据文件不存在或为空：{ref}")


def _evidence_list(ctx: ValidateContext, refs: Any, field_: str, errors: Errors) -> None:
    if isinstance(refs, list):
        for index, ref in enumerate(refs):
            _evidence(ctx, ref, f"{field_}[{index}]", errors)


def _evidence_dir(ctx: ValidateContext) -> Path:
    """Resolve the invocation's evidence directory from the frozen brief paths."""
    process = (ctx.brief or {}).get("process") or {}
    raw = process.get("evidence_dir")
    if isinstance(raw, str) and raw.strip():
        candidate = Path(raw)
        if candidate.is_absolute():
            return candidate
        ev_parts = PurePosixPath(raw.replace("\\", "/")).parts
        ws_parts = tuple(ctx.workspace.parts)
        if ev_parts:
            for matched in range(min(len(ev_parts), len(ws_parts)), 0, -1):
                if tuple(ws_parts[-matched:]) == tuple(ev_parts[:matched]):
                    return ctx.workspace.joinpath(*ev_parts[matched:])
            return ctx.workspace.joinpath(*ev_parts)
        return ctx.workspace / candidate
    return ctx.workspace / "evidence"


def _isolated_diff(ctx: ValidateContext, snapshot: str, errors: Errors, field_: str) -> None:
    isolated = ctx.isolated_path()
    if isolated is None or not isolated.is_dir():
        _err(errors, field_, f"isolated_source_root 不存在: {ctx.ledger.isolated_root}")
        return
    diffs = ctx.snapshots.diff_against(snapshot, isolated)
    if diffs:
        preview = "; ".join(diffs[:5])
        _err(errors, field_,
             f"isolated_source_root 与 states/snapshots/{snapshot}/ 不一致（{len(diffs)} 处）: {preview}")


def _unresolved_gainful_opportunities(ledger: Ledger,
                                      inflight: dict | None = None) -> list[tuple[int, dict, float]]:
    """扫描已提交 plan 链，列出收益上限 >0% 且未闭环的机会（按 (轮次, opp, 收益上限) 返回）。

    inflight：正在提交、尚未进入 ledger 的 verify draft（check_verify 时传入），
    其 verified_opportunity_ids 一并计入闭环口径。

    闭环口径（满足其一即视为已排除，均按 opportunity_id 精确匹配，不跨机会外推）：
    - opportunity_id 已被某轮 verify 整网实测覆盖（keep 或 rollback——rollback 即实测证伪，
      证据在 verify 状态里），仅闭环该次尝试本身；
    - 在某轮已提交 plan 中以 disposition=rejected 显式排除（plan 层已强制 rejection_basis+
      证据文件），仅闭环被显式排除的那个机会；同热点其他机会仍须各自实测或举证排除。
    """
    rejected_opps: set[str] = set()
    for plan in ledger.plans.values():
        if not isinstance(plan, dict):
            continue
        for opp in plan.get("thinking", {}).get("opportunities", []):
            if not isinstance(opp, dict):
                continue
            if opp.get("disposition") == "rejected" and isinstance(opp.get("opportunity_id"), str):
                rejected_opps.add(opp["opportunity_id"])
    verified_ids: set[str] = set()
    verifies = list(ledger.verifies.values()) + ([inflight] if isinstance(inflight, dict) else [])
    for verify in verifies:
        if not isinstance(verify, dict):
            continue
        ids = verify.get("thinking", {}).get("verified_opportunity_ids")
        verified_ids.update(i for i in (ids or []) if isinstance(i, str))
    unresolved: list[tuple[int, dict, float]] = []
    for round_no in sorted(ledger.plans):
        plan = ledger.plans[round_no]
        if not isinstance(plan, dict):
            continue
        for opp in plan.get("thinking", {}).get("opportunities", []):
            if not isinstance(opp, dict):
                continue
            if opp.get("disposition") == "staged_in_working":
                # 只是标明该热点已在未测轮次暂存实现（check_plan 已核对来源），
                # 由覆盖该轮的 verify 闭环，不是新的待处置候选。
                continue
            benefit = opp.get("benefit_estimation")
            gain_range = benefit.get("amdahl_e2e_gain_pct_range") if isinstance(benefit, dict) else None
            gains = [g for g in (gain_range or [])
                     if isinstance(g, (int, float)) and not isinstance(g, bool)]
            if not gains or max(gains) <= EXHAUSTED_GAIN_MIN_PCT:
                continue
            opp_id = opp.get("opportunity_id")
            if opp_id in verified_ids or opp_id in rejected_opps:
                continue
            unresolved.append((round_no, opp, max(gains)))
    return unresolved


def _check_candidates_exhausted(ctx: ValidateContext, errors: Errors, field_: str,
                                inflight: dict | None = None) -> None:
    for round_no, opp, gain_high in _unresolved_gainful_opportunities(ctx.ledger, inflight):
        _err(errors, field_,
             f"r{round_no:02d} 候选 {opp.get('opportunity_id')}（{opp.get('title')}）剩余整网收益上限 "
             f"{gain_high}% 为正（> {EXHAUSTED_GAIN_MIN_PCT}%），既未经整网实测裁决（keep/rollback）也未带证据 "
             "rejected——deferred 不等于耗尽，禁止以 candidates_exhausted 收工；须继续迭代，"
             "或在 plan 中以 disposition=rejected + rejection_basis + evidence_refs 给出显式排除证据")


# ---------------------------------------------------------------- setup

def check_setup(ctx: ValidateContext, data: dict, errors: Errors) -> None:
    results = data.get("results", {})
    reference = (ctx.brief or {}).get("baseline_reference")
    if isinstance(reference, dict) and isinstance(reference.get("metrics"), dict):
        metrics = reference["metrics"]
        mode = "reused_prelude" if metrics.get("throughput_qps") is not None else "measured_fresh"
        baseline = results.get("baseline_metrics")
        if results.get("baseline_source_mode") != mode:
            _err(errors, "results.baseline_source_mode", f"冻结任务书要求 {mode}")
        elif mode == "reused_prelude" and isinstance(baseline, dict):
            expected = {
                "throughput_qps_median": metrics["throughput_qps"],
                "ttft_ms_median": metrics.get("ttft_ms"),
                "tpot_ms_median": metrics.get("tpot_ms"),
                "noise_band_pct": reference.get("noise_band_pct"),
            }
            for key, value in expected.items():
                if baseline.get(key) != value:
                    _err(errors, f"results.baseline_metrics.{key}", "复用读数必须与冻结任务书一致")

    root_value = results.get("isolated_source_root")
    if isinstance(root_value, str) and root_value.strip():
        try:
            isolated = contained(ctx.workspace, root_value)
            scratch = (ctx.workspace / "scratch").resolve()
            if not isolated.is_relative_to(scratch):
                _err(errors, "results.isolated_source_root",
                     "隔离源码必须位于 <workspace>/scratch/ 内")
            elif not isolated.is_dir():
                _err(errors, "results.isolated_source_root", f"目录不存在: {root_value}")
            else:
                try:
                    actual = fingerprint_tree(isolated)
                except ContractError as exc:
                    _err(errors, "results.isolated_source_root", str(exc))
                else:
                    declared = results.get("original_fingerprint") or ""
                    if declared and declared != actual:
                        _err(errors, "results.original_fingerprint",
                             f"与盘上隔离源码指纹不符（申报 {declared}，实算 {actual}）")
        except ContractError as exc:
            _err(errors, "results.isolated_source_root", str(exc))
    _evidence_list(ctx, results.get("evidence_refs"), "results.evidence_refs", errors)


# ---------------------------------------------------------------- plan

def check_plan(ctx: ValidateContext, data: dict, errors: Errors) -> None:
    results = data.get("results", {})
    thinking = data.get("thinking", {})
    decision = data.get("decision", {})
    ledger = ctx.ledger

    # 画像决策由 Agent 在 thinking 中说明；这里只校验与指纹/来源的事实一致性
    profiled = results.get("profiled_fingerprint")
    source = results.get("profiling_source")
    diagnosis = thinking.get("profile_diagnosis")
    profile_decision = diagnosis.get("profile_decision") if isinstance(diagnosis, dict) else None
    expected_decision = schemas.PROFILE_DECISION_BY_SOURCE.get(source)
    if expected_decision and profile_decision and profile_decision != expected_decision:
        _err(errors, "thinking.profile_diagnosis.profile_decision",
             f"必须与 results.profiling_source={source} 一致，应为 {expected_decision}")
    if source == "profile_agent":
        if profiled and profiled not in (ledger.verified_best_fingerprint,
                                         ledger.working_fingerprint):
            _err(errors, "results.profiled_fingerprint",
                 "新鲜画像必须等于 meta.verified_best_fingerprint 或 meta.working_fingerprint")
    elif source == "reused_previous_profile":
        prior = {plan.get("results", {}).get("profiled_fingerprint")
                 for plan in ledger.plans.values() if isinstance(plan, dict)}
        if profiled not in prior:
            _err(errors, "results.profiled_fingerprint",
                 "复用画像必须如实等于某个前序已提交 plan 的 profiled_fingerprint"
                 "（可追溯复用，禁止伪装成新画像）")

    # staged_in_working 只允许覆盖已暂存在未测轮次里的热点
    staged_hotspots: set[str] = set()
    for round_no in ledger.unverified_rounds:
        plan = ledger.plans.get(round_no, {})
        selected_id = plan.get("decision", {}).get("selected_opportunity_id")
        for opp in plan.get("thinking", {}).get("opportunities", []):
            if isinstance(opp, dict) and opp.get("opportunity_id") == selected_id:
                if opp.get("hotspot_id"):
                    staged_hotspots.add(opp["hotspot_id"])
    for index, opp in enumerate(thinking.get("opportunities", [])):
        if isinstance(opp, dict) and opp.get("disposition") == "staged_in_working":
            if opp.get("hotspot_id") not in staged_hotspots:
                _err(errors, f"thinking.opportunities[{index}].disposition",
                     "staged_in_working 仅允许标注已在前序未测轮次中实现的热点")
        if isinstance(opp, dict):
            _evidence_list(ctx, opp.get("evidence_refs"),
                           f"thinking.opportunities[{index}].evidence_refs", errors)

    for index, hs in enumerate(results.get("top_hotspots", [])):
        if isinstance(hs, dict):
            _evidence(ctx, hs.get("evidence_ref"), f"results.top_hotspots[{index}].evidence_ref", errors)
    if results.get("service_disposition") == "released":
        _evidence(ctx, results.get("release_receipt_ref"), "results.release_receipt_ref", errors)
    _evidence_list(ctx, results.get("evidence_refs"), "results.evidence_refs", errors)

    # 分支硬闸门
    next_state = decision.get("next_state")
    if next_state == "implement":
        if ctx.assigned_rounds is not None and ledger.completed_rounds >= ctx.assigned_rounds:
            _err(errors, "decision.next_state",
                 f"轮次配额已用尽（{ledger.completed_rounds}/{ctx.assigned_rounds}），禁止再开 implement")
        if (ledger.has_unverified_changes and ctx.remaining_s is not None
                and ctx.remaining_s <= ctx.e2e_reserve_s):
            _err(errors, "decision.next_state",
                 f"存在未测改动且剩余时间 {ctx.remaining_s:.0f}s 已跌破 e2e_reserve_s="
                 f"{ctx.e2e_reserve_s:.0f}s——禁止进入 implement，强制转 verify（末轮 E2E 闸门）")
    if next_state == "verify" and not ledger.has_unverified_changes:
        _err(errors, "decision.next_state",
             "plan→verify 仅当存在未测累积改动（unverified_rounds 非空）时合法")
    if next_state == "deliver" and ledger.has_unverified_changes:
        _err(errors, "decision.next_state",
             "仍存在未经整网实测的累积改动，禁止直达 deliver——必须先走 verify（末轮强制 E2E）")


# ---------------------------------------------------------------- implement

def check_implement(ctx: ValidateContext, data: dict, errors: Errors) -> None:
    results = data.get("results", {})
    thinking = data.get("thinking", {})
    decision = data.get("decision", {})
    ledger = ctx.ledger
    outcome = decision.get("outcome")

    # 与本轮 plan 的选型对账
    plan = ledger.plans.get(ctx.round_no)
    selected = (plan or {}).get("decision", {}).get("selected_opportunity_id")
    if selected is not None and thinking.get("opportunity_id") != selected:
        _err(errors, "thinking.opportunity_id",
             f"必须匹配 r{ctx.round_no:02d}_plan.json 的 selected_opportunity_id（{selected}）")

    if results.get("base_fingerprint") and results["base_fingerprint"] != ledger.working_fingerprint:
        _err(errors, "results.base_fingerprint", "必须等于进入本轮前的 meta.working_fingerprint")
    _evidence(ctx, results.get("diff_ref"), "results.diff_ref", errors)

    isolated = ctx.isolated_path()
    if outcome in ("local_accepted_defer_e2e", "ready_for_verify"):
        if not results.get("modified_files"):
            _err(errors, "results.modified_files", "局部通过分支必须申报非空改动文件列表")
        # 逐文件 SHA256 实时重算（防申报与盘上不符）
        if isolated is not None and isolated.is_dir():
            working_manifest = {}
            try:
                working_manifest = ctx.snapshots.manifest("working")
            except ContractError:
                pass
            for index, entry in enumerate(results.get("modified_files", [])):
                if not isinstance(entry, dict):
                    continue
                rel = entry.get("path")
                where = f"results.modified_files[{index}]"
                if not isinstance(rel, str) or not rel:
                    continue
                try:
                    target = contained(isolated, rel)
                except ContractError as exc:
                    _err(errors, f"{where}.path", str(exc))
                    continue
                if not target.is_file():
                    _err(errors, f"{where}.path", f"文件不存在于隔离源码树: {rel}")
                    continue
                actual = file_sha256(target)
                if entry.get("after_sha256") != actual:
                    _err(errors, f"{where}.after_sha256",
                         f"与盘上文件 SHA256 不符（申报 {entry.get('after_sha256')}，实算 {actual}）")
                before = entry.get("before_sha256")
                expected_before = working_manifest.get(rel)
                if before != expected_before:
                    _err(errors, f"{where}.before_sha256",
                         f"与 working 快照不符（申报 {before}，快照 {expected_before}）")
            declared = results.get("candidate_fingerprint") or ""
            if declared:
                try:
                    actual_fp = fingerprint_tree(isolated)
                except ContractError as exc:
                    _err(errors, "results.candidate_fingerprint", str(exc))
                else:
                    if declared != actual_fp:
                        _err(errors, "results.candidate_fingerprint",
                             f"与盘上隔离源码指纹不符（申报 {declared}，实算 {actual_fp}）")
        load = results.get("effective_load_check", {})
        if load.get("verified") is not True or load.get("no_fallback") is not True:
            _err(errors, "results.effective_load_check",
                 "局部通过分支要求 verified=true 且 no_fallback=true（改动必须真实生效且无回退）")
        _evidence(ctx, load.get("evidence_ref"), "results.effective_load_check.evidence_ref", errors)
        accuracy = results.get("local_accuracy", {})
        if accuracy.get("passed") is not True:
            _err(errors, "results.local_accuracy.passed", "局部精度未通过，只能走 local_failed_rollback")
        elif accuracy.get("cases_passed") != accuracy.get("cases_total"):
            _err(errors, "results.local_accuracy.cases_passed", "局部精度必须全量通过")
        _evidence(ctx, accuracy.get("evidence_ref"), "results.local_accuracy.evidence_ref", errors)
        perf = results.get("local_performance", {})
        if perf.get("measured") is not True:
            _err(errors, "results.local_performance.measured", "局部通过分支必须实测局部性能")
        _evidence(ctx, perf.get("evidence_ref"), "results.local_performance.evidence_ref", errors)
        if outcome == "ready_for_verify":
            baseline = perf.get("baseline_us")
            candidate = perf.get("candidate_us")
            if (isinstance(baseline, (int, float)) and isinstance(candidate, (int, float))
                    and not candidate < baseline):
                _err(errors, "results.local_performance.candidate_us",
                     f"设备级无正向证据（candidate_us={candidate} >= baseline_us={baseline}）"
                     "的候选禁止进入 verify，只能走 local_failed_rollback 换方向（§11.4 否决前置）")
            elif (isinstance(baseline, (int, float)) and isinstance(candidate, (int, float))
                    and candidate > 0 and not baseline / candidate > MIN_LOCAL_SPEEDUP_FOR_VERIFY):
                _err(errors, "results.local_performance.candidate_us",
                     f"局部加速比 {baseline / candidate:.4f}x 未超过强制门槛"
                     f" {MIN_LOCAL_SPEEDUP_FOR_VERIFY}x（单算子收益 > 5%）——禁止进入 verify，"
                     "只能继续迭代或走 local_failed_rollback 换方向")
        if outcome == "local_accepted_defer_e2e":
            if (ctx.assigned_rounds is not None
                    and ledger.completed_rounds + 1 >= ctx.assigned_rounds):
                _err(errors, "decision.outcome",
                     f"本轮已是最后一轮配额（completed+1={ledger.completed_rounds + 1} >= "
                     f"assigned={ctx.assigned_rounds}），严禁 defer_e2e——改走 ready_for_verify→verify")
            if ctx.remaining_s is not None and ctx.remaining_s <= ctx.e2e_reserve_s:
                _err(errors, "decision.outcome",
                     f"剩余墙钟 {ctx.remaining_s:.0f}s 已跌破 e2e_reserve_s={ctx.e2e_reserve_s:.0f}s，"
                     "严禁 defer_e2e——改走 ready_for_verify→verify")

    if outcome == "local_failed_rollback":
        # 仅丢弃本轮失败改动，完好保留前序已暂存的 working
        _isolated_diff(ctx, "working", errors, "results.modified_files")
        if decision.get("next_state") == "verify" and not ledger.has_unverified_changes:
            _err(errors, "decision.next_state", "收手去 verify 须存在前序未测改动")
        if decision.get("next_state") == "deliver" and ledger.has_unverified_changes:
            _err(errors, "decision.next_state", "存在未测改动禁止直达 deliver，必须先 verify")


# ---------------------------------------------------------------- verify

def check_verify(ctx: ValidateContext, data: dict, errors: Errors) -> None:
    results = data.get("results", {})
    thinking = data.get("thinking", {})
    decision = data.get("decision", {})
    ledger = ctx.ledger
    metrics = results.get("metrics", {})

    covered = results.get("verified_rounds_covered")
    if isinstance(covered, list) and set(covered) != set(ledger.unverified_rounds):
        _err(errors, "results.verified_rounds_covered",
             f"必须等于 meta.unverified_rounds（{sorted(ledger.unverified_rounds)}），实际为 {covered}")
    if isinstance(covered, list):
        expected_ids = set()
        for round_no in covered:
            plan = ledger.plans.get(round_no, {})
            selected = plan.get("decision", {}).get("selected_opportunity_id")
            if selected:
                expected_ids.add(selected)
        declared_ids = set(thinking.get("verified_opportunity_ids") or [])
        if expected_ids and declared_ids != expected_ids:
            _err(errors, "thinking.verified_opportunity_ids",
                 f"应与被测轮次的 selected_opportunity_id 一致（{sorted(expected_ids)}），实际 {sorted(declared_ids)}")

    if results.get("measured_fingerprint") and results["measured_fingerprint"] != ledger.working_fingerprint:
        _err(errors, "results.measured_fingerprint", "必须等于 meta.working_fingerprint（被测对象即当前累积工作态）")

    baseline = ledger.baseline_median
    prev_median = ledger.prev_verified_median
    samples = [s for s in metrics.get("throughput_samples", [])
               if isinstance(s, (int, float)) and not isinstance(s, bool)]
    median = metrics.get("throughput_qps_median")

    if baseline and samples and isinstance(median, (int, float)):
        expected_original = (median - baseline) / baseline * 100
        declared = metrics.get("delta_vs_original_pct")
        if isinstance(declared, (int, float)) and abs(declared - expected_original) > 0.05:
            _err(errors, "results.metrics.delta_vs_original_pct",
                 f"与复算值不符（申报 {declared}，复算 {expected_original:.2f}，容忍 0.05 百分点）")
    if prev_median and isinstance(median, (int, float)):
        expected_prev = (median - prev_median) / prev_median * 100
        declared_prev = metrics.get("delta_vs_prev_verified_best_pct")
        if isinstance(declared_prev, (int, float)) and abs(declared_prev - expected_prev) > 0.05:
            _err(errors, "results.metrics.delta_vs_prev_verified_best_pct",
                 f"与复算值不符（申报 {declared_prev}，复算 {expected_prev:.2f}，容忍 0.05 百分点）")

    # rollback 后仍以最近一次 keep 为准。首次 keep 前的参考值来自 setup。
    for axis, previous in ledger.prev_verified_latency.items():
        key = f"{axis}_delta_vs_prev_verified_best_pct"
        if previous and metrics.get(key) is None:
            _err(errors, f"results.metrics.{key}", "已有延迟参考值，须填写变化率")
        elif not previous and metrics.get(key) is not None:
            _err(errors, f"results.metrics.{key}", "缺少正的延迟参考值，变化率应留空")

    # SLO 独立复核（brief 声明 latency_slo 时）
    computed_violations: list[str] = []
    slo = (((ctx.brief or {}).get("objective") or {}).get("constraints") or {}).get("latency_slo") or {}
    for axis, key in (("ttft_ms", "ttft_ms_median"), ("tpot_ms", "tpot_ms_median")):
        limit = slo.get(axis)
        measured = metrics.get(key)
        if isinstance(limit, (int, float)) and isinstance(measured, (int, float)) and measured > limit:
            computed_violations.append(f"{axis}: {measured} > {limit}")
    declared_passed = (results.get("slo_check") or {}).get("passed")
    if computed_violations and declared_passed is True:
        _err(errors, "results.slo_check.passed",
             f"脚本独立复核发现 SLO 违约 {computed_violations}，passed 不得为 true")

    outcome = decision.get("round_outcome")
    stability = results.get("service_stability", {})
    if outcome == "keep":
        if stability.get("healthy") is not True:
            _err(errors, "results.service_stability.healthy", "keep 要求服务健康")
        if declared_passed is not True:
            _err(errors, "results.slo_check.passed", "keep 要求 SLO 无违约")
        delta_prev = metrics.get("delta_vs_prev_verified_best_pct")
        if isinstance(delta_prev, (int, float)) and not delta_prev > 0:
            _err(errors, "results.metrics.delta_vs_prev_verified_best_pct",
                 f"实测增益 {delta_prev}% 非正——整网层裁决不设噪声带："
                 "delta_vs_prev_verified_best_pct > 0 才允许 keep，否则必须 rollback")
        _isolated_diff(ctx, "working", errors, "results.measured_fingerprint")
        if (results.get("post_decision_state") or {}).get("effective_fingerprint") not in (
                None, results.get("measured_fingerprint")):
            _err(errors, "results.post_decision_state.effective_fingerprint",
                 "keep 后 effective_fingerprint 应等于 measured_fingerprint")
    if outcome == "rollback":
        _isolated_diff(ctx, "verified_best", errors, "results.measured_fingerprint")
        expected = ledger.verified_best_fingerprint
        if (results.get("post_decision_state") or {}).get("effective_fingerprint") not in (None, expected):
            _err(errors, "results.post_decision_state.effective_fingerprint",
                 "rollback 后 effective_fingerprint 应等于回退前的 verified_best 指纹")

    _evidence(ctx, results.get("runtime_source_binding_ref"), "results.runtime_source_binding_ref", errors)
    _evidence(ctx, stability.get("precheck_ref"), "results.service_stability.precheck_ref", errors)
    _evidence(ctx, (results.get("post_decision_state") or {}).get("evidence_ref"),
              "results.post_decision_state.evidence_ref", errors)
    _evidence_list(ctx, results.get("evidence_refs"), "results.evidence_refs", errors)

    # 业务轮次计数与硬预算防线
    prev = ledger.prev_committed
    follows_ready_implement = bool(
        prev and prev[0] == "implement" and prev[1] == ctx.round_no
        and prev[2].get("decision", {}).get("outcome") == "ready_for_verify")
    completed_after = ledger.completed_rounds + (1 if follows_ready_implement else 0)
    if ctx.assigned_rounds is not None and completed_after >= ctx.assigned_rounds:
        if decision.get("next_state") != "deliver" or decision.get("stop_reason") != "max_rounds":
            _err(errors, "decision.next_state",
                 f"已达轮次上限（{completed_after}/{ctx.assigned_rounds}）——"
                 "强制迁移 deliver 且 stop_reason=max_rounds")
    if ctx.remaining_s is not None and ctx.remaining_s <= 120:
        if decision.get("next_state") != "deliver" or decision.get("stop_reason") != "time_exhausted":
            _err(errors, "decision.next_state",
                 f"剩余墙钟 {ctx.remaining_s:.0f}s 已进入 120s 收尾窗——"
                 "强制迁移 deliver 且 stop_reason=time_exhausted")

    # 进入 delivery 前 fail-fast：candidates_exhausted 必须是真话
    if (decision.get("next_state") == "deliver"
            and decision.get("stop_reason") == "candidates_exhausted"):
        _check_candidates_exhausted(ctx, errors, "decision.stop_reason", inflight=data)


# ---------------------------------------------------------------- deliver / aborted

def _load_result(ctx: ValidateContext, ref: Any, field_: str, errors: Errors) -> dict | None:
    if not isinstance(ref, str) or not ref.strip():
        return None
    try:
        path = contained(ctx.workspace, ref)
    except ContractError as exc:
        _err(errors, field_, str(exc))
        return None
    if not path.is_file():
        _err(errors, field_, f"文件不存在: {ref}")
        return None
    try:
        return read_json(path)
    except ContractError as exc:
        _err(errors, field_, str(exc))
        return None


def _check_round_usage(ctx: ValidateContext, result: dict, field_: str, errors: Errors) -> None:
    usage = result.get("round_usage")
    if usage is None:
        return
    try:
        from domain_agents.common.round_budget import validate_usage
        validate_usage(usage)
    except (ImportError, ValueError) as exc:
        _err(errors, f"{field_}.round_usage", str(exc))
        return
    if usage.get("completed_rounds") != ctx.ledger.completed_rounds:
        _err(errors, f"{field_}.round_usage.completed_rounds",
             f"与状态链重算值不符（申报 {usage.get('completed_rounds')}，"
             f"链上实算 {ctx.ledger.completed_rounds}）")


def check_deliver(ctx: ValidateContext, data: dict, errors: Errors) -> None:
    results = data.get("results", {})
    decision = data.get("decision", {})
    ledger = ctx.ledger

    # 末轮强制 E2E 终极防线
    if ledger.has_unverified_changes:
        _err(errors, "meta.has_unverified_changes",
             "仍存在未经整网实测的改动，彻底禁止交付——先走 verify")
    if ledger.working_fingerprint != ledger.verified_best_fingerprint:
        _err(errors, "results.final_fingerprint",
             "working_fingerprint != verified_best_fingerprint（存在未验收改动）")

    # 交付终闸：candidates_exhausted 必须是真话
    if decision.get("stop_reason") == "candidates_exhausted":
        _check_candidates_exhausted(ctx, errors, "decision.stop_reason")

    if results.get("final_fingerprint") and results["final_fingerprint"] != ledger.verified_best_fingerprint:
        _err(errors, "results.final_fingerprint", "必须等于最终 verified_best 指纹")
    _isolated_diff(ctx, "verified_best", errors, "results.final_fingerprint")
    _evidence(ctx, (results.get("cleanup") or {}).get("evidence_ref"), "results.cleanup.evidence_ref", errors)
    _evidence(ctx, results.get("final_report_ref"), "results.final_report_ref", errors)

    retained = (ledger.original_fingerprint is not None
                and ledger.verified_best_fingerprint != ledger.original_fingerprint)
    if results.get("has_retained_changes") is not None and results["has_retained_changes"] != retained:
        _err(errors, "results.has_retained_changes",
             f"与指纹事实不符（final != original 应为 {retained}）")

    if retained:
        # 必须存在一轮 committed 且 keep 的 verify 验收过最终指纹
        verify_ref = results.get("final_e2e_verify_ref")
        verify_name = verify_ref.rsplit("/", 1)[-1] if isinstance(verify_ref, str) else ""
        entry = ledger.committed.get(verify_name)
        if entry is None:
            _err(errors, "results.final_e2e_verify_ref", f"状态文件不存在或未提交: {verify_ref}")
        else:
            _, _, verify_data = entry
            if verify_data.get("decision", {}).get("round_outcome") != "keep":
                _err(errors, "results.final_e2e_verify_ref", "必须指向一轮 round_outcome=keep 的 verify")
            if verify_data.get("results", {}).get("measured_fingerprint") != ledger.verified_best_fingerprint:
                _err(errors, "results.final_e2e_verify_ref",
                     "其 measured_fingerprint 必须等于最终交付指纹")
        # 提案内嵌 change.files 逐文件 SHA256 与 verified_best 匹配
        proposal = _load_result(ctx, results.get("proposal_ref"), "results.proposal_ref", errors)
        if proposal is not None:
            try:
                from tuner.domains.result import validate_domain_proposal
                for fe in validate_domain_proposal(proposal, path="proposal"):
                    _err(errors, f"results.proposal_ref.{fe.field}", fe.message)
            except ImportError:
                pass
            from ..artifacts import resolve_artifact

            artifacts = proposal.get("artifacts")
            if isinstance(artifacts, list):
                evidence_dir = _evidence_dir(ctx)
                for index, artifact in enumerate(artifacts):
                    try:
                        resolve_artifact(evidence_dir, artifact)
                    except ContractError as exc:
                        _err(
                            errors,
                            f"results.proposal_ref.artifacts[{index}]",
                            str(exc),
                        )
            if proposal.get("kind") != "config_snapshot":
                _err(errors, "results.proposal_ref.kind", "最终提案必须为 config_snapshot")
            try:
                manifest = ctx.snapshots.manifest("verified_best")
            except ContractError:
                manifest = {}
            files = ((proposal.get("change") or {}).get("files")) or []
            delivered = set(results.get("delivered_files") or [])
            for index, entry in enumerate(files):
                if not isinstance(entry, dict):
                    continue
                rel = entry.get("path")
                if rel not in manifest:
                    _err(errors, f"results.proposal_ref.change.files[{index}].path",
                         f"文件不在 verified_best 快照内: {rel}")
                elif entry.get("sha256") != manifest[rel]:
                    _err(errors, f"results.proposal_ref.change.files[{index}].sha256",
                         "与 verified_best 快照逐文件 SHA256 不匹配")
                if rel not in delivered:
                    _err(errors, "results.delivered_files", f"缺少提案文件: {rel}")
            if decision.get("domain_status") == "exhausted":
                _err(errors, "decision.domain_status", "存在保留改动时 domain_status 应为 completed 或 partial")

    # 外层协议门禁直连
    result = _load_result(ctx, results.get("kernel_result_ref"), "results.kernel_result_ref", errors)
    if result is not None:
        if result.get("status") != decision.get("domain_status"):
            _err(errors, "decision.domain_status",
                 f"必须与 kernel_result.json 的 status 一致（{result.get('status')}）")
        _check_round_usage(ctx, result, "kernel_result", errors)
        if ctx.brief is None:
            _err(errors, "results.kernel_result_ref",
                 "deliver 提交必须经 --brief 传入委任状以执行 verify_domain_result 外层门禁")
        else:
            try:
                from tuner.domains.verify import verify_domain_result
                for fe in verify_domain_result(ctx.brief, result):
                    _err(errors, f"kernel_result.{fe.field}", fe.message)
            except ImportError:
                _err(errors, "results.kernel_result_ref", "无法导入 tuner.domains.verify")


def check_aborted(ctx: ValidateContext, data: dict, errors: Errors) -> None:
    results = data.get("results", {})
    decision = data.get("decision", {})
    _evidence(ctx, (results.get("cleanup") or {}).get("evidence_ref"), "results.cleanup.evidence_ref", errors)
    _evidence_list(ctx, results.get("evidence_refs"), "results.evidence_refs", errors)
    result = _load_result(ctx, results.get("kernel_result_ref"), "results.kernel_result_ref", errors)
    if result is not None:
        if result.get("status") != decision.get("domain_status"):
            _err(errors, "decision.domain_status",
                 f"必须与 kernel_result.json 的 status 一致（{result.get('status')}）")
        if result.get("proposals"):
            _err(errors, "kernel_result.proposals", "负结果契约要求 proposals 为空列表")
        _check_round_usage(ctx, result, "kernel_result", errors)
        if ctx.brief is not None:
            try:
                from tuner.domains.verify import verify_domain_result
                for fe in verify_domain_result(ctx.brief, result):
                    _err(errors, f"kernel_result.{fe.field}", fe.message)
            except ImportError:
                pass


CHECKERS = {
    "setup": check_setup,
    "plan": check_plan,
    "implement": check_implement,
    "verify": check_verify,
    "deliver": check_deliver,
    "aborted": check_aborted,
}


def validate(ctx: ValidateContext, state: str, data: dict) -> Errors:
    errors: Errors = []
    CHECKERS[state](ctx, data, errors)
    return errors
