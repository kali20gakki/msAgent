"""声明式字段校验（纯函数，零磁盘依赖）。

每个 validate_<state>(data) -> list[(field, message)]，只检查类型/必填/枚举/
数值范围与同文件内的纯数学一致性；盘上证据、SHA256 重算与跨状态不变式归
validators.py。
"""

from __future__ import annotations

import math
from typing import Any

Errors = list[tuple[str, str]]

BASELINE_SOURCE_MODES = ("reused_prelude", "measured_fresh")
PLAN_NEXT = ("implement", "verify", "deliver")
IMPLEMENT_NEXT = ("plan", "verify", "deliver")
IMPLEMENT_OUTCOMES = ("local_accepted_defer_e2e", "ready_for_verify", "local_failed_rollback")
PROFILING_SOURCES = ("profile_agent", "reused_matching_verified_best")
OPP_CATEGORIES = ("comm_overlap", "fusion", "kernel_opt", "layout_copy", "host_dispatch")
OPP_DISPOSITIONS = ("selected", "deferred", "rejected", "staged_in_working")
E2E_MODES = ("defer_to_final", "verify_this_round")
SERVICE_DISPOSITIONS = ("released", "retained_required")
ROUND_OUTCOMES = ("keep", "rollback")
VERIFY_NEXT = ("plan", "deliver")
VERIFY_STOP_REASONS = ("goal_reached", "max_rounds", "candidates_exhausted", "no_gain", "time_exhausted")
DOMAIN_STATUS_DELIVER = ("completed", "partial", "exhausted")
DOMAIN_STATUS_ABORTED = ("failed", "needs_input")
DELIVER_STOP_REASONS = (
    "goal_reached", "candidates_exhausted", "max_rounds", "no_gain", "time_exhausted", "partial_delivery",
)
_BREAKDOWN_KEYS = ("compute_pct", "communication_pct", "memory_copy_pct", "host_scheduling_pct", "other_pct")
HOTSPOT_COVERAGE_MIN_PCT = 5.0
AMDahl_TOLERANCE = 1.25  # 协同误差缓冲


# ---------------------------------------------------------------- 小工具

def _err(errors: Errors, field: str, message: str) -> None:
    errors.append((field, message))


def _num(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        if not math.isfinite(value):
            return None
    except OverflowError:
        return None
    return float(value)


def _req(errors: Errors, group: Any, key: str, where: str) -> Any:
    if not isinstance(group, dict):
        _err(errors, where, f"应为对象，实际为 {type(group).__name__}")
        return None
    value = group.get(key)
    if value is None:
        _err(errors, f"{where}.{key}", "缺失（必填）")
    return value


def _req_str(errors: Errors, group: Any, key: str, where: str) -> str | None:
    value = _req(errors, group, key, where)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        _err(errors, f"{where}.{key}", "应为非空字符串")
        return None
    return value


def _req_num(errors: Errors, group: Any, key: str, where: str, *, positive=False, nonneg=False) -> float | None:
    value = _req(errors, group, key, where)
    if value is None:
        return None
    number = _num(value)
    if number is None or positive and number <= 0 or nonneg and number < 0:
        want = "正有限数" if positive else "非负有限数" if nonneg else "有限数"
        _err(errors, f"{where}.{key}", f"应为{want}，实际为 {value!r}")
        return None
    return number


def _req_bool(errors: Errors, group: Any, key: str, where: str) -> bool | None:
    value = _req(errors, group, key, where)
    if value is None:
        return None
    if not isinstance(value, bool):
        _err(errors, f"{where}.{key}", f"应为布尔，实际为 {value!r}")
        return None
    return value


def _req_list(errors: Errors, group: Any, key: str, where: str, *, non_empty=False) -> list | None:
    value = _req(errors, group, key, where)
    if value is None:
        return None
    if not isinstance(value, list) or non_empty and not value:
        _err(errors, f"{where}.{key}", f"应为{'非空' if non_empty else ''}列表")
        return None
    return value


def _req_str_list(errors: Errors, group: Any, key: str, where: str, *, non_empty=False) -> list | None:
    value = _req_list(errors, group, key, where, non_empty=non_empty)
    if value is None:
        return None
    if any(not isinstance(item, str) or not item.strip() for item in value):
        _err(errors, f"{where}.{key}", "列表元素应为非空字符串")
        return None
    return value


def _req_enum(errors: Errors, group: Any, key: str, where: str, values: tuple[str, ...]) -> str | None:
    value = _req(errors, group, key, where)
    if value is None:
        return None
    if value not in values:
        _err(errors, f"{where}.{key}", f"应为 {list(values)} 之一，实际为 {value!r}")
        return None
    return value


def _common(data: dict, state: str) -> tuple[Errors, dict, dict, dict]:
    errors: Errors = []
    if set(data) - {"meta", "thinking", "results", "decision"}:
        _err(errors, "<root>", "顶层仅允许 meta/thinking/results/decision 四键")
    thinking = data.get("thinking")
    results = data.get("results")
    decision = data.get("decision")
    for key, value in (("thinking", thinking), ("results", results), ("decision", decision)):
        if not isinstance(value, dict):
            _err(errors, key, "应为对象（缺失或类型错误）")
    return errors, thinking or {}, results or {}, decision or {}


def _median(samples: list[float]) -> float:
    ordered = sorted(samples)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2


def _check_samples(errors: Errors, group: dict, where: str, *, min_len: int) -> list[float] | None:
    samples = _req_list(errors, group, "throughput_samples", where)
    if samples is None:
        return None
    values = [_num(s) for s in samples]
    if any(v is None or v <= 0 for v in values):
        _err(errors, f"{where}.throughput_samples", "应为正有限实数数组")
        return None
    if len(values) < min_len:
        _err(errors, f"{where}.throughput_samples", f"长度应 >= {min_len}，实际为 {len(values)}")
        return None
    median = _req_num(errors, group, "throughput_qps_median", where, positive=True)
    if median is not None and abs(_median(values) - median) > 1e-3:
        _err(errors, f"{where}.throughput_qps_median",
             f"与 samples 中位数不一致（申报 {median}，复算 {_median(values)}）")
    return values


# ---------------------------------------------------------------- setup

def validate_setup(data: dict) -> Errors:
    errors, thinking, results, decision = _common(data, "setup")
    for key in ("objective_understanding", "environment_assessment", "baseline_strategy_rationale"):
        _req_str(errors, thinking, key, "thinking")

    if _req_bool(errors, results, "brief_verified", "results") is not True:
        _err(errors, "results.brief_verified", "必须为 true（brief 核对是开工前提）")
    _req_str(errors, results, "isolated_source_root", "results")
    _req_str(errors, results, "tracked_source_package", "results")
    fingerprint = _req(errors, results, "original_fingerprint", "results")
    if fingerprint is not None and (not isinstance(fingerprint, str)
                                    or fingerprint and not fingerprint.startswith("sha256:")):
        _err(errors, "results.original_fingerprint", '应为 "sha256:..." 或 ""（提交时由状态机重算）')
    _req_enum(errors, results, "baseline_source_mode", "results", BASELINE_SOURCE_MODES)

    metrics = _req(errors, results, "baseline_metrics", "results")
    if isinstance(metrics, dict):
        mode = results.get("baseline_source_mode")
        _check_samples(errors, metrics, "results.baseline_metrics",
                       min_len=1 if mode == "reused_prelude" else 3)
        _req_num(errors, metrics, "ttft_ms_median", "results.baseline_metrics", nonneg=True)
        _req_num(errors, metrics, "tpot_ms_median", "results.baseline_metrics", nonneg=True)
        _req_num(errors, metrics, "noise_band_pct", "results.baseline_metrics", positive=True)

    drift = results.get("baseline_drift_check")
    if results.get("baseline_source_mode") == "reused_prelude":
        if not isinstance(drift, dict):
            _err(errors, "results.baseline_drift_check",
                 "reused_prelude 必须补 1 次漂移核对测量（§11.5；漂移超噪声带应降级 measured_fresh 重测）")
        else:
            _req_num(errors, drift, "drift_pct", "results.baseline_drift_check")
            _req_str(errors, drift, "evidence_ref", "results.baseline_drift_check")
    _req_str_list(errors, results, "evidence_refs", "results", non_empty=True)

    _req_enum(errors, decision, "next_state", "decision", ("plan",))
    _req_str(errors, decision, "handoff_notes", "decision")
    return errors


# ---------------------------------------------------------------- plan

def _check_opportunity(errors: Errors, opp: Any, index: int) -> None:
    where = f"thinking.opportunities[{index}]"
    if not isinstance(opp, dict):
        _err(errors, where, "应为对象")
        return
    _req_str(errors, opp, "opportunity_id", where)
    _req_str(errors, opp, "hotspot_id", where)
    _req_str(errors, opp, "title", where)
    _req_enum(errors, opp, "category", where, OPP_CATEGORIES)
    _req_str(errors, opp, "mechanism", where)
    _req_str_list(errors, opp, "target_files", where, non_empty=True)
    _req_enum(errors, opp, "disposition", where, OPP_DISPOSITIONS)
    _req_str(errors, opp, "rationale", where)

    benefit = _req(errors, opp, "benefit_estimation", where)
    if isinstance(benefit, dict):
        share = _req_num(errors, benefit, "hotspot_e2e_share_pct", f"{where}.benefit_estimation", nonneg=True)
        speedup = _req_list(errors, benefit, "estimated_op_speedup_range", f"{where}.benefit_estimation")
        gain = _req_list(errors, benefit, "amdahl_e2e_gain_pct_range", f"{where}.benefit_estimation")
        _req_str(errors, benefit, "assumptions_and_limits", f"{where}.benefit_estimation")
        speedups = [_num(v) for v in speedup] if isinstance(speedup, list) else []
        gains = [_num(v) for v in gain] if isinstance(gain, list) else []
        if len(speedups) != 2 or any(v is None or v < 1 for v in speedups):
            _err(errors, f"{where}.benefit_estimation.estimated_op_speedup_range", "应为 [low, high] 且 >= 1")
        elif speedups[0] > speedups[1]:
            _err(errors, f"{where}.benefit_estimation.estimated_op_speedup_range", "low 应 <= high")
        if len(gains) != 2 or any(v is None for v in gains):
            _err(errors, f"{where}.benefit_estimation.amdahl_e2e_gain_pct_range", "应为 [low, high] 数值对")
        elif gains[0] > gains[1]:
            _err(errors, f"{where}.benefit_estimation.amdahl_e2e_gain_pct_range", "low 应 <= high")
        # Amdahl 一致性：申报的 E2E 增益下界不得超过理论上界（含协同缓冲）
        if (opp.get("disposition") == "selected" and share is not None
                and len(speedups) == 2 and None not in speedups
                and len(gains) == 2 and None not in gains):
            fraction = share / 100
            high = speedups[1]
            denom = 1 - fraction * (1 - 1 / high)
            if denom > 0:
                max_gain = fraction * (1 - 1 / high) / denom * 100
                if gains[0] > max_gain * AMDahl_TOLERANCE + 1e-9:
                    _err(errors, f"{where}.benefit_estimation.amdahl_e2e_gain_pct_range",
                         f"申报下界 {gains[0]}% 超过 Amdahl 理论上界 {max_gain:.2f}%"
                         f"（含 {AMDahl_TOLERANCE}x 协同缓冲）——按 share={share}%、"
                         f"speedup_high={high} 重算或下调预期")

    if opp.get("disposition") == "rejected":
        basis = opp.get("rejection_basis")
        if not isinstance(basis, str) or not basis.strip():
            _err(errors, f"{where}.rejection_basis",
                 "标记 rejected 时必须提供非空证伪依据（禁止无证据口头排除）")
        refs = opp.get("evidence_refs")
        if not isinstance(refs, list) or not refs:
            _err(errors, f"{where}.evidence_refs",
                 "rejected 机会必须附真实探测/证伪证据文件")


def validate_plan(data: dict) -> Errors:
    errors, thinking, results, decision = _common(data, "plan")

    diagnosis = _req(errors, thinking, "profile_diagnosis", "thinking")
    if isinstance(diagnosis, dict):
        _req_str(errors, diagnosis, "summary", "thinking.profile_diagnosis")
        _req_str(errors, diagnosis, "prefill_vs_decode_insight", "thinking.profile_diagnosis")
    _req_str_list(errors, thinking, "exploration_sources", "thinking", non_empty=True)
    _req_str(errors, thinking, "selection_tradeoff", "thinking")

    opportunities = _req_list(errors, thinking, "opportunities", "thinking")
    if isinstance(opportunities, list):
        for index, opp in enumerate(opportunities):
            _check_opportunity(errors, opp, index)

    fingerprint = _req(errors, results, "profiled_fingerprint", "results")
    if fingerprint is not None and (not isinstance(fingerprint, str)
                                    or not fingerprint.startswith("sha256:")):
        _err(errors, "results.profiled_fingerprint", '应为 "sha256:..."')
    _req_enum(errors, results, "profiling_source", "results", PROFILING_SOURCES)

    coverage = _req(errors, results, "coverage", "results")
    if isinstance(coverage, dict):
        _req_bool(errors, coverage, "coverage_complete", "results.coverage")

    breakdown = _req(errors, results, "bottleneck_breakdown", "results")
    if isinstance(breakdown, dict):
        values = [_req_num(errors, breakdown, key, "results.bottleneck_breakdown", nonneg=True)
                  for key in _BREAKDOWN_KEYS]
        if all(v is not None for v in values):
            total = sum(values)
            if not 95.0 <= total <= 105.0:
                _err(errors, "results.bottleneck_breakdown",
                     f"五项占比总和应在 [95.0, 105.0]，实际为 {total:.1f}")

    hotspots = _req_list(errors, results, "top_hotspots", "results", non_empty=True)
    if isinstance(hotspots, list) and hotspots:
        pcts: list[float] = []
        covered_ids: set[str] = set()
        for index, hs in enumerate(hotspots):
            where = f"results.top_hotspots[{index}]"
            if not isinstance(hs, dict):
                _err(errors, where, "应为对象")
                continue
            hs_id = _req_str(errors, hs, "hotspot_id", where)
            _req_str(errors, hs, "name", where)
            _req_str(errors, hs, "category", where)
            pct = _req_num(errors, hs, "device_time_pct", where, nonneg=True)
            _req_str(errors, hs, "evidence_ref", where)
            if hs_id:
                covered_ids.add(hs_id)
            if pct is not None:
                pcts.append(pct)
        if pcts != sorted(pcts, reverse=True):
            _err(errors, "results.top_hotspots", "应按 device_time_pct 降序排列")
        # 高占比热点防敷衍弃权
        referenced = {
            opp.get("hotspot_id") for opp in (opportunities or []) if isinstance(opp, dict)
        }
        for index, hs in enumerate(hotspots):
            if not isinstance(hs, dict):
                continue
            pct = _num(hs.get("device_time_pct"))
            if pct is not None and pct >= HOTSPOT_COVERAGE_MIN_PCT and hs.get("hotspot_id") not in referenced:
                _err(errors, f"results.top_hotspots[{index}].hotspot_id",
                     f"热点 {hs.get('hotspot_id')}（{hs.get('name')}）耗时占比 {pct}% >="
                     f" {HOTSPOT_COVERAGE_MIN_PCT}%，必须在 thinking.opportunities 中被引用覆盖")

    plan = _req(errors, results, "verification_plan", "results")
    if isinstance(plan, dict):
        for key in ("local_accuracy_plan", "local_perf_criterion", "e2e_accept_criterion"):
            _req_str(errors, plan, key, "results.verification_plan")
        _req_enum(errors, plan, "planned_e2e_mode", "results.verification_plan", E2E_MODES)

    _req_enum(errors, results, "service_disposition", "results", SERVICE_DISPOSITIONS)
    if results.get("service_disposition") == "released":
        _req_str(errors, results, "release_receipt_ref", "results")
    _req_str_list(errors, results, "evidence_refs", "results", non_empty=True)

    next_state = _req_enum(errors, decision, "next_state", "decision", PLAN_NEXT)
    if next_state == "implement":
        _req_str(errors, decision, "selected_opportunity_id", "decision")
        selected = [o for o in (opportunities or [])
                    if isinstance(o, dict) and o.get("disposition") == "selected"]
        if len(selected) != 1:
            _err(errors, "thinking.opportunities",
                 f"next_state=implement 须恰有 1 项 disposition=selected，实际为 {len(selected)}")
        elif selected[0].get("opportunity_id") != decision.get("selected_opportunity_id"):
            _err(errors, "decision.selected_opportunity_id",
                 "必须与唯一 selected 机会的 opportunity_id 一致")
    if next_state == "deliver":
        bad = [o.get("opportunity_id") for o in (opportunities or [])
               if isinstance(o, dict) and o.get("disposition") in ("selected", "deferred")]
        if bad:
            _err(errors, "thinking.opportunities",
                 f"next_state=deliver 时不得存在 selected/deferred 机会: {bad}")
        _req_str(errors, decision, "stop_reason", "decision")
    return errors


# ---------------------------------------------------------------- implement

def validate_implement(data: dict) -> Errors:
    errors, thinking, results, decision = _common(data, "implement")
    _req_str(errors, thinking, "opportunity_id", "thinking")
    _req_str(errors, thinking, "implementation_design", "thinking")
    dead_ends = _req_list(errors, thinking, "iterations_and_dead_ends", "thinking")
    if isinstance(dead_ends, list):
        for index, item in enumerate(dead_ends):
            where = f"thinking.iterations_and_dead_ends[{index}]"
            if not isinstance(item, dict):
                _err(errors, where, "应为对象")
                continue
            for key in ("idea", "result", "lesson"):
                _req_str(errors, item, key, where)
    _req_str(errors, thinking, "local_result_analysis", "thinking")

    for key in ("base_fingerprint",):
        value = _req(errors, results, key, "results")
        if value is not None and (not isinstance(value, str) or not value.startswith("sha256:")):
            _err(errors, f"results.{key}", '应为 "sha256:..."')
    candidate = _req(errors, results, "candidate_fingerprint", "results")
    if candidate is not None and (not isinstance(candidate, str)
                                  or candidate and not candidate.startswith("sha256:")):
        _err(errors, "results.candidate_fingerprint", '应为 "sha256:..." 或 ""（提交时由状态机重算）')

    modified = _req_list(errors, results, "modified_files", "results")
    if isinstance(modified, list):
        for index, entry in enumerate(modified):
            where = f"results.modified_files[{index}]"
            if not isinstance(entry, dict):
                _err(errors, where, "应为对象")
                continue
            _req_str(errors, entry, "path", where)
            before = entry.get("before_sha256")
            if before is not None and not isinstance(before, str):
                _err(errors, f"{where}.before_sha256", "应为 64 位十六进制或 null（新文件）")
            _req_str(errors, entry, "after_sha256", where)
    _req_str(errors, results, "diff_ref", "results")

    load = _req(errors, results, "effective_load_check", "results")
    if isinstance(load, dict):
        _req_bool(errors, load, "verified", "results.effective_load_check")
        _req_bool(errors, load, "no_fallback", "results.effective_load_check")
        _req_str(errors, load, "evidence_ref", "results.effective_load_check")
    accuracy = _req(errors, results, "local_accuracy", "results")
    if isinstance(accuracy, dict):
        _req_bool(errors, accuracy, "passed", "results.local_accuracy")
        total = _req(errors, accuracy, "cases_total", "results.local_accuracy")
        passed = _req(errors, accuracy, "cases_passed", "results.local_accuracy")
        if isinstance(total, bool) or not isinstance(total, int) or total <= 0:
            _err(errors, "results.local_accuracy.cases_total", "应为 > 0 的整数")
        if isinstance(passed, bool) or not isinstance(passed, int) or passed < 0:
            _err(errors, "results.local_accuracy.cases_passed", "应为 >= 0 的整数")
        _req_num(errors, accuracy, "max_abs_error", "results.local_accuracy", nonneg=True)
        _req_str(errors, accuracy, "reference_description", "results.local_accuracy")
        _req_str(errors, accuracy, "evidence_ref", "results.local_accuracy")
    perf = _req(errors, results, "local_performance", "results")
    if isinstance(perf, dict):
        _req_bool(errors, perf, "measured", "results.local_performance")
        baseline = _req_num(errors, perf, "baseline_us", "results.local_performance", positive=True)
        candidate_us = _req_num(errors, perf, "candidate_us", "results.local_performance", positive=True)
        speedup = _req_num(errors, perf, "speedup", "results.local_performance", positive=True)
        _req_str(errors, perf, "evidence_ref", "results.local_performance")
        if baseline and candidate_us and speedup and abs(speedup - baseline / candidate_us) > 0.01 * speedup:
            _err(errors, "results.local_performance.speedup",
                 f"与 baseline_us/candidate_us 不一致（申报 {speedup}，复算 {baseline / candidate_us:.4f}）")

    next_state = _req_enum(errors, decision, "next_state", "decision", IMPLEMENT_NEXT)
    outcome = _req_enum(errors, decision, "outcome", "decision", IMPLEMENT_OUTCOMES)
    if outcome == "local_accepted_defer_e2e":
        if next_state != "plan":
            _err(errors, "decision.next_state", "local_accepted_defer_e2e 的 next_state 必须为 plan")
        _req_str(errors, decision, "defer_e2e_rationale", "decision")
    if outcome == "ready_for_verify" and next_state != "verify":
        _err(errors, "decision.next_state", "ready_for_verify 的 next_state 必须为 verify")
    if outcome == "local_failed_rollback":
        if _req_bool(errors, decision, "rollback_verified", "decision") is not True:
            _err(errors, "decision.rollback_verified", "局部失败回退必须为 true（脚本将逐文件核对）")
    _req_str(errors, decision, "handoff_notes", "decision")
    return errors


# ---------------------------------------------------------------- verify

def validate_verify(data: dict) -> Errors:
    errors, thinking, results, decision = _common(data, "verify")
    _req_str_list(errors, thinking, "verified_opportunity_ids", "thinking", non_empty=True)
    for key in ("estimated_vs_actual_review", "tradeoff_and_adoption_reasoning", "next_step_reasoning"):
        _req_str(errors, thinking, key, "thinking")

    covered = _req_list(errors, results, "verified_rounds_covered", "results", non_empty=True)
    if isinstance(covered, list) and any(
            isinstance(r, bool) or not isinstance(r, int) or r < 1 for r in covered):
        _err(errors, "results.verified_rounds_covered", "应为 >= 1 的整数轮号列表")
    fingerprint = _req(errors, results, "measured_fingerprint", "results")
    if fingerprint is not None and (not isinstance(fingerprint, str)
                                    or not fingerprint.startswith("sha256:")):
        _err(errors, "results.measured_fingerprint", '应为 "sha256:..."')
    _req_str(errors, results, "runtime_source_binding_ref", "results")

    stability = _req(errors, results, "service_stability", "results")
    if isinstance(stability, dict):
        _req_bool(errors, stability, "healthy", "results.service_stability")
        _req_bool(errors, stability, "integration_smoke_passed", "results.service_stability")
        _req_bool(errors, stability, "e2e_accuracy_tested", "results.service_stability")
        if stability.get("e2e_accuracy_tested") is not True:
            _req_str(errors, stability, "accuracy_disclosure", "results.service_stability")
        wait = _req_num(errors, stability, "deploy_wait_s", "results.service_stability", nonneg=True)
        if wait is not None and wait > 180:
            _err(errors, "results.service_stability.deploy_wait_s",
                 f"健康检查总等待窗口封顶 180s（§11.2 贵动作 fail-fast），实际 {wait}s——"
                 "超窗应判部署失败走回退分支，禁止固定节奏轮询")
        _req_str(errors, stability, "precheck_ref", "results.service_stability")

    metrics = _req(errors, results, "metrics", "results")
    if isinstance(metrics, dict):
        early = metrics.get("early_reject")
        if not isinstance(early, bool):
            _err(errors, "results.metrics.early_reject", "应为布尔（§11.1 粗筛早判）")
        samples = _check_samples(errors, metrics, "results.metrics",
                                 min_len=1 if early is True else 3)
        if early is True:
            _req_str(errors, metrics, "early_reject_basis", "results.metrics")
            if isinstance(samples, list) and len(samples) != 1:
                _err(errors, "results.metrics.throughput_samples",
                     "early_reject=true 时应恰为 1 个样本（§11.1；落在噪声带附近或正向须补满 3 轮）")
        for key in ("ttft_ms_median", "tpot_ms_median"):
            _req_num(errors, metrics, key, "results.metrics", nonneg=True)
        for key in ("delta_vs_original_pct", "delta_vs_prev_verified_best_pct",
                    "ttft_delta_vs_prev_verified_best_pct", "tpot_delta_vs_prev_verified_best_pct"):
            _req_num(errors, metrics, key, "results.metrics")

    slo = _req(errors, results, "slo_check", "results")
    if isinstance(slo, dict):
        _req_bool(errors, slo, "passed", "results.slo_check")
        _req_str_list(errors, slo, "violations", "results.slo_check")

    post = _req(errors, results, "post_decision_state", "results")
    if isinstance(post, dict):
        value = _req(errors, post, "effective_fingerprint", "results.post_decision_state")
        if value is not None and (not isinstance(value, str) or not value.startswith("sha256:")):
            _err(errors, "results.post_decision_state.effective_fingerprint", '应为 "sha256:..."')
        if _req_bool(errors, post, "state_verified", "results.post_decision_state") is not True:
            _err(errors, "results.post_decision_state.state_verified", "必须为 true（裁决后状态须核对）")
        _req_str(errors, post, "evidence_ref", "results.post_decision_state")
    _req_str_list(errors, results, "evidence_refs", "results", non_empty=True)

    outcome = _req_enum(errors, decision, "round_outcome", "decision", ROUND_OUTCOMES)
    next_state = _req_enum(errors, decision, "next_state", "decision", VERIFY_NEXT)
    if outcome == "rollback" and isinstance(metrics, dict) and metrics.get("early_reject") is not True:
        pass  # 普通 rollback 合法；keep 门禁在 validators（需要噪声带与基线）
    if next_state == "deliver":
        _req_enum(errors, decision, "stop_reason", "decision", VERIFY_STOP_REASONS)
    _req_str(errors, decision, "handoff_notes", "decision")
    return errors


# ---------------------------------------------------------------- deliver / aborted

def _check_cleanup(errors: Errors, results: dict, where: str = "results") -> None:
    cleanup = _req(errors, results, "cleanup", where)
    if isinstance(cleanup, dict):
        if _req_bool(errors, cleanup, "services_released", f"{where}.cleanup") is not True:
            _err(errors, f"{where}.cleanup.services_released", "必须为 true（清场是交付前提）")
        _req_bool(errors, cleanup, "background_processes_stopped", f"{where}.cleanup")
        _req_str(errors, cleanup, "evidence_ref", f"{where}.cleanup")


def validate_deliver(data: dict) -> Errors:
    errors, thinking, results, decision = _common(data, "deliver")
    _req_str(errors, thinking, "executive_summary", "thinking")
    _req_str(errors, thinking, "remaining_opportunities_for_other_domains", "thinking")
    _req_str_list(errors, thinking, "limitations_and_disclosures", "thinking", non_empty=True)

    _check_cleanup(errors, results)
    fingerprint = _req(errors, results, "final_fingerprint", "results")
    if fingerprint is not None and (not isinstance(fingerprint, str)
                                    or not fingerprint.startswith("sha256:")):
        _err(errors, "results.final_fingerprint", '应为 "sha256:..."')
    if _req_bool(errors, results, "has_retained_changes", "results") is True:
        _req_str(errors, results, "final_e2e_verify_ref", "results")
        _req_str(errors, results, "proposal_ref", "results")
    _req_str_list(errors, results, "delivered_files", "results")
    _req_str(errors, results, "kernel_result_ref", "results")
    _req_str(errors, results, "final_report_ref", "results")
    _req_num(errors, results, "final_e2e_delta_vs_original_pct", "results")

    _req_enum(errors, decision, "domain_status", "decision", DOMAIN_STATUS_DELIVER)
    _req_enum(errors, decision, "stop_reason", "decision", DELIVER_STOP_REASONS)
    return errors


def validate_aborted(data: dict) -> Errors:
    errors, thinking, results, decision = _common(data, "aborted")
    _req_str(errors, thinking, "root_cause", "thinking")
    _check_cleanup(errors, results)
    _req_bool(errors, results, "rollback_to_verified_best", "results")
    _req_str_list(errors, results, "evidence_refs", "results", non_empty=True)
    _req_str(errors, results, "kernel_result_ref", "results")
    _req_enum(errors, decision, "domain_status", "decision", DOMAIN_STATUS_ABORTED)
    return errors


VALIDATORS = {
    "setup": validate_setup,
    "plan": validate_plan,
    "implement": validate_implement,
    "verify": validate_verify,
    "deliver": validate_deliver,
    "aborted": validate_aborted,
}


def validate(state: str, data: dict) -> Errors:
    return VALIDATORS[state](data)
