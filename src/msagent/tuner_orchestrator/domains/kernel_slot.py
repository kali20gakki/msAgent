"""KERNEL 槽位边界（脊柱侧唯一耦合面）：kernel brief 与 kernel result 物化。

边界三件：entry＝brief 物化（跨外层进 KERNEL 时装配，fail-closed）；
drive＝实现自决（实现 A＝tick 循环照旧跑内层机，本模块零触碰）；exit＝
kernel_result 物化（adapter：内部终态→契约 result——status 五态分流、
Best 的 config_snapshot 提案、内部候选弧账本转 iteration_log、
claimed_summary、identity_echo）。

brief 复用黑盒契约的十段生成器（KERNEL 特化：``resource_grant`` 分型单源＝
登记表 ``impl=agent`` 槽位的 ``form``——``propositional`` 时恒 ``null``
（脊柱量具即其测量面）；``leased`` 时授卡/授服务端口（卡号/端口解析复用
域槽位同一套单源解析器，不新开契约语义，见 :func:`materialize_kernel_brief`）；
``slot=KERNEL``；``entry=first|reloop``；工作区＝``kernel/c{cycle}-
r{invocation_no}`` 树——``invocation_no``＝KERNEL 这个槧位名自己被跨
外层调起的第几次，与域槧位各自的独立计数同一把尺，彼此不干扰）。result
的 iteration_log/claimed_summary 是 claim 诊断线——永不进任何判定门
（三闸/KEEP/REJECT），与契约 §2.2 同律。
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from msagent.tuner_orchestrator.domains import brief as dbrief
from msagent.tuner_orchestrator.state.decision import declared_goal_pct

__all__ = [
    "KERNEL_RESULT_NAME",
    "materialize_kernel_brief",
    "materialize_kernel_result",
]

KERNEL_RESULT_NAME = "kernel_result.json"

# 无墙钟预算 run 的接口面缺省窗（与域槽位租约缺省同款）；实现 A 进程内
# 不受此限（预算由 tick 循环另掌），此值供接口对账与实现 B 换入时承接。
_DEFAULT_WINDOW_S = 14400

# 内部终态（exit reason）→ 契约 result 五态的 adapter 分流：
# * goal_reached/target_reached＝KEEP 链走完、Best 落账 → completed；
# * exhausted/no_gain/non_operator＝候选穷尽或无增益可图 → exhausted；
# * budget/max_rounds＝预算类截断（未穷尽但被截） → partial；
# * 其余（error 族）→ failed。域接手（domain_handoff）＝本次调用以路由
#   结论收束 → completed（status_detail 说破让渡）。
_STATUS_OF_REASON = {
    "stop_goal_reached": "completed",
    "target_reached": "completed",
    "domain_handoff": "completed",
    "stop_exhausted": "exhausted",
    "stop_no_gain": "exhausted",
    "close_non_operator": "exhausted",
    "stop_budget": "partial",
    "stop_max_rounds": "partial",
    "close_with_error": "failed",
}


def _json_or_none(path: Path) -> Any:
    """出：JSON 解析结果；文件缺席/坏件＝None（装配层按缺关键面处置）。"""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _latest_round_file(run_dir: Path, name: str) -> Path | None:
    """出：run 目录里轮键控产物的最新一份（round-N/<name> 取 N 最大者在场者）。"""
    best: Path | None = None
    best_round = -1
    for candidate in run_dir.glob(f"round-*/{name}"):
        parts = candidate.parent.name.rsplit("-", 1)
        if len(parts) != 2 or not parts[1].isdigit() or not candidate.is_file():
            continue
        round_no = int(parts[1])
        if round_no > best_round:
            best, best_round = candidate, round_no
    return best


def materialize_kernel_brief(
    *,
    run_dir: Path | str,
    resolved: dict[str, Any],
    params: dict[str, Any],
    macro_cycle: int,
    invocation_no: int,
    entry: str,
    code_id: str,
) -> Path:
    """入：``run_dir`` run 根、``resolved`` 已解析配置、``params`` run 级参数、
    ``macro_cycle`` 宏周期号、``invocation_no`` KERNEL 这个槧位名自己被
    调起的第几次、``entry`` 调用形态（first/reloop）、``code_id`` 码面
    指纹。出：kernel brief 落盘路径。

    装配 fail-closed：基线读数/噪声带/模型身份等单源缺关键面时
    :class:`ValueError`（与域槽位 brief 同款——校验器会拒的件，生成器
    就不该吐出来）；调用方据此具名停车。
    """
    run_dir = Path(run_dir)
    perf = _json_or_none(run_dir / "baseline" / "e2e" / "perf_summary.json") or {}
    baseline_median = perf.get("throughput_median")
    noise_band = perf.get("noise_band_pct")
    if not isinstance(baseline_median, (int, float)) or isinstance(
        baseline_median, bool
    ):
        raise ValueError(
            "baseline/e2e/perf_summary.json 缺 throughput_median——KERNEL brief 的"
            "基线读数单源不齐，量具参照系不能装糊涂"
        )
    if not isinstance(noise_band, (int, float)) or isinstance(noise_band, bool):
        raise ValueError(
            "baseline/e2e/perf_summary.json 缺 noise_band_pct——KERNEL brief 的"
            "噪声带单源不齐"
        )

    # 硬件面：健康快照的设备名（与域槽位同源同款；快照缺席＝unknown）
    npu_type = "unknown"
    health = _json_or_none(run_dir / "state" / "health.json") or {}
    latest = health.get("latest")
    if isinstance(latest, dict):
        values = latest.get("values")
        if isinstance(values, dict) and isinstance(values.get("npu_devices"), list):
            devices = values["npu_devices"]
            if devices and isinstance(devices[0], dict) and devices[0].get("name"):
                npu_type = str(devices[0]["name"])

    # run 级增量目标折算成轴判式（未声明＝None＝判式回落「打过基线读数」）
    goal_pct = declared_goal_pct(_json_or_none(run_dir / "baseline" / "baseline.json"))
    user_goal = None
    if goal_pct is not None:
        user_goal = (
            dbrief.DEFAULT_MAXIMIZE_AXIS,
            ">",
            float(baseline_median) * (1.0 + goal_pct / 100.0),
        )

    # 首入读侧＝PRELUDE 原始画像产物族由 read_only_extras 承载：热点中性件
    # （E′ 蒸馏产物）在场则带上；缺席不臆造。重入形态的 shared_evidence
    # 增面（上一轮本槽位 result 等）随重入形态件落。
    read_only_extras: list[str] = []
    neutral = _latest_round_file(run_dir, "hotspots_neutral.json")
    if neutral is not None:
        read_only_extras.append(str(neutral))

    # 策展目录（run 根/kernel_context/）：测试计划书（kernel_context.json——
    # 隔离源码树/文件清单/cases/测量命令/独立 reference）与其引用件由操作者
    # 预先摆入；每文件同时进 shared_evidence.prior_artifacts 与 read_only_paths
    # （kernel agent 的 context.evidence_reference 两面都查）。目录缺席＝零
    # 注入＝agent 报 needs_input 停车等补料
    prior_artifacts: list[str] = []
    curated = run_dir / "kernel_context"
    if curated.is_dir():
        prior_artifacts.extend(
            str(item) for item in sorted(curated.rglob("*")) if item.is_file()
        )

    budget_minutes = params.get("budget_minutes")
    window_s = (
        int(float(budget_minutes) * 60)
        if isinstance(budget_minutes, (int, float))
        and not isinstance(budget_minutes, bool)
        else _DEFAULT_WINDOW_S
    )

    # 分型单源＝登记表（KERNEL 槽位化方案裁⑤同一把尺）：leased 时授卡/
    # 授服务端口——卡号/端口解析复用域槽位同一套单源解析器（生成器内部
    # 解析器直用，再写一份必然漂移），不是新开一套契约语义
    from msagent.tuner_orchestrator.domains import registry as dreg

    kernel_entry = dreg.builtin_registry().entry_for(dbrief.KERNEL_SLOT)
    grant: dbrief.LeaseGrant | None = None
    if kernel_entry is not None and kernel_entry.form == "leased":
        port = resolved.get("port")
        try:
            service_ports = (int(port),) if port else ()
        except (TypeError, ValueError):
            service_ports = ()
        grant = dbrief.LeaseGrant(
            cards=dbrief._cards_from_resolved(resolved),
            service_ports=service_ports,
            lease_window_s=window_s,
        )

    sources = dbrief.DomainBriefSources(
        run_dir=str(run_dir),
        slot=dbrief.KERNEL_SLOT,
        macro_cycle=int(macro_cycle),
        round_no=int(invocation_no),
        resolved=resolved,
        env_versions=_json_or_none(run_dir / "baseline" / "env_versions.json") or {},
        npu_type=npu_type,
        baseline_metrics={
            dbrief.DEFAULT_MAXIMIZE_AXIS: float(baseline_median)
        },
        noise_band_pct=float(noise_band),
        deadline_wall_clock_s=window_s,
        max_turns=int(params.get("agent_max_turns") or 250),
        code_id=str(code_id or ""),
        user_goal=user_goal,
        prior_artifacts=tuple(prior_artifacts),
        read_only_extras=tuple(read_only_extras),
        entry=entry,
        result_name=KERNEL_RESULT_NAME,
        grant=grant,
    )
    brief = dbrief.build_domain_brief(sources)
    workspace = dbrief.kernel_round_dir(run_dir, int(macro_cycle), int(invocation_no))
    workspace.mkdir(parents=True, exist_ok=True)
    path = workspace / "kernel_brief.json"
    path.write_text(
        json.dumps(brief, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return path


def _verdict_chain(run_dir: Path) -> list[dict[str, Any]]:
    """出：按轮号升序的判定账（``state/verdict-N.json`` 在场者）。"""
    chain: list[tuple[int, dict[str, Any]]] = []
    for candidate in (run_dir / "state").glob("verdict-*.json"):
        stem = candidate.stem.rsplit("-", 1)
        if len(stem) != 2 or not stem[1].isdigit():
            continue
        data = _json_or_none(candidate)
        if isinstance(data, dict):
            chain.append((int(stem[1]), data))
    chain.sort(key=lambda item: item[0])
    return [data for _, data in chain]


def _iteration_entries(run_dir: Path) -> list[dict[str, Any]]:
    """出：内部候选弧账（契约 §2.2 迭代账形态；claim 诊断线，永不进门）。

    每支判定账一条：kept_internally 取 round_directive（keep＝保留、
    rollback/needs_review＝淘汰或存疑）；弧间增量＝相邻累计增益差分
    （verdict 的 derived_state.cumulative_gain_vs_baseline_pct 链）。
    """
    entries: list[dict[str, Any]] = []
    previous_cumulative = 0.0
    for round_no, verdict in enumerate(
        _verdict_chain(run_dir), start=1
    ):
        derived = verdict.get("derived_state")
        derived = derived if isinstance(derived, dict) else {}
        cumulative = derived.get("cumulative_gain_vs_baseline_pct")
        if isinstance(cumulative, (int, float)) and not isinstance(cumulative, bool):
            delta = float(cumulative) - previous_cumulative
            previous_cumulative = float(cumulative)
        else:
            delta = None
        directive = verdict.get("round_directive")
        directive = directive if isinstance(directive, dict) else {}
        entries.append(
            {
                "round": round_no,
                "title": str(verdict.get("reason") or directive.get("note") or ""),
                "kind": "config_snapshot",
                "change_summary": {
                    "serving_flags": {},
                    "env": {},
                    "files": [],
                },
                "proposal_id": None,
                "claimed_e2e_delta_pct": delta,
                "claimed_vs": "baseline_reference",
                "kept_internally": directive.get("directive") == "keep",
            }
        )
    return entries


def _best_face(run_dir: Path) -> dict[str, Any] | None:
    """出：Best 面（最新 effective-keep 记录的读数面）；无 keep 记录＝None。"""
    best: tuple[int, dict[str, Any]] | None = None
    for candidate in (run_dir / "state").glob("effective-r*-keep.json"):
        # 文件名形态 effective-r<N>-keep：<N> 为轮号
        tag = candidate.stem.split("-")[1] if "-" in candidate.stem else ""
        digits = tag[1:] if tag.startswith("r") else tag
        if not digits.isdigit():
            continue
        data = _json_or_none(candidate)
        if isinstance(data, dict) and (best is None or int(digits) > best[0]):
            best = (int(digits), data)
    return best[1] if best is not None else None


def materialize_kernel_result(
    *,
    run_dir: Path | str,
    macro_cycle: int,
    invocation_no: int,
    exit_reason: str,
    exit_detail: str,
    code_id: str,
) -> Path:
    """入：``run_dir`` run 根、``macro_cycle``/``invocation_no`` 本次槽位
    调用的键（与 :func:`materialize_kernel_brief` 同一次调用须传同值）、
    ``exit_reason``/``exit_detail`` 出槽判定的 reason 与说明、``code_id``
    码面指纹。出：kernel result 落盘路径。

    adapter 映射（契约 §2 形态）：status 按 reason 分流（五态表见模块
    docstring）；iteration_log＝内部候选弧账本（verdict 链差分，路径制落
    ``evidence/iteration_log.json``）；Best 面（最新 effective-keep 记录）
    在场且状态非失败时物化 config_snapshot 提案一支（``proposals/`` 路径
    制）＋claimed_summary（best_round＝生效轮、claimed 增益＝累计增益）；
    identity_echo 自本次调用的 kernel brief 回声。
    """
    run_dir = Path(run_dir)
    workspace = dbrief.kernel_round_dir(run_dir, int(macro_cycle), int(invocation_no))
    status = _STATUS_OF_REASON.get(exit_reason, "failed")
    brief_path = workspace / "kernel_brief.json"
    brief = _json_or_none(brief_path)
    brief = brief if isinstance(brief, dict) else {}

    evidence_dir = workspace / "evidence"
    evidence_dir.mkdir(parents=True, exist_ok=True)
    entries = _iteration_entries(run_dir)
    iteration_path = evidence_dir / "iteration_log.json"
    best_entry = max(
        (e for e in entries if e["claimed_e2e_delta_pct"] is not None),
        key=lambda e: e["claimed_e2e_delta_pct"],
        default=None,
    )
    iteration_path.write_text(
        json.dumps(
            {
                "schema_version": "1.2",
                "rounds": entries,
                "best_round": best_entry["round"] if best_entry else None,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    proposals: list[str] = []
    claimed_summary: dict[str, Any] | None = None
    best = _best_face(run_dir)
    if best is not None and status in ("completed", "partial"):
        proposals_dir = workspace / "proposals"
        proposals_dir.mkdir(parents=True, exist_ok=True)
        proposal_id = "kernel-best-config-snapshot"
        proposal_rel = f"proposals/{proposal_id}.json"
        (workspace / proposal_rel).write_text(
            json.dumps(
                {
                    "id": proposal_id,
                    "priority": 1,
                    "title": "KERNEL Best 生效面快照（impl A 内部 EV 桥接）",
                    "kind": "config_snapshot",
                    "change": {
                        "serving_flags": dict(
                            (brief.get("baseline_reference") or {})
                            .get("effective_config", {})
                            .get("serving_flags", {})
                        ),
                        "env": dict(
                            (brief.get("baseline_reference") or {})
                            .get("effective_config", {})
                            .get("env", {})
                        ),
                        # evidence 件只是证据引用（路径制、裸路径字符串），不是
                        # file-change 条目（path+sha256+content 对象形）——两套
                        # 形状不同，塞进 files[] 会被验账器判类型错；证据面已经
                        # 走 evidence_refs 单源承载，这里不重复
                        "files": [],
                    },
                    "rationale": "内部候选弧判卷后的生效面（keep 已物化；"
                    "实测桥接＝同一量具的内部 EV）",
                    "evidence_refs": list(best.get("evidence") or []),
                    "expected_effect": {
                        "metric": dbrief.DEFAULT_MAXIMIZE_AXIS,
                        "delta_pct": float(
                            best.get("cumulative_gain_vs_baseline_pct") or 0.0
                        ),
                        "confidence": "low",
                        "conditions": "",
                    },
                    "internal_validation": {
                        "self_tested": True,
                        "protocol": "spine-internal-ev",
                        "observed": best.get("cumulative_gain_vs_baseline_pct"),
                    },
                    "reversible": True,
                    "artifacts": [],
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        proposals.append(proposal_rel)
        claimed_summary = {
            "best_proposal_id": proposal_id,
            "best_round": best.get("effective_round"),
            "claimed_e2e_delta_pct": best.get("cumulative_gain_vs_baseline_pct"),
            "claimed_vs": "baseline_reference",
        }

    identity = brief.get("identity") if isinstance(brief.get("identity"), dict) else {}
    hardware = (
        identity.get("hardware") if isinstance(identity.get("hardware"), dict) else {}
    )
    model = identity.get("model") if isinstance(identity.get("model"), dict) else {}
    framework = (
        identity.get("framework")
        if isinstance(identity.get("framework"), dict)
        else {}
    )
    # 回声节点＝回声词表形（host/cards——brief 硬件节点的派生键不随声走）
    echo_nodes = [
        {"host": node.get("host"), "cards": list(node.get("cards") or [])}
        for node in (hardware.get("nodes") or [])
        if isinstance(node, dict)
    ]
    ended_at = datetime.now(timezone.utc)
    started_at = datetime.fromtimestamp(brief_path.stat().st_mtime, tz=timezone.utc)
    result = {
        "schema_version": "1.3",
        "brief_id": brief.get("brief_id"),
        "status": status,
        "status_detail": exit_detail or exit_reason,
        "identity_echo": {
            "model_name": model.get("name"),
            "framework_name": framework.get("name"),
            "framework_version": (framework.get("versions") or {}).get("vllm_ascend"),
            "nodes": echo_nodes,
        },
        "proposals": proposals,
        "iteration_log": "evidence/iteration_log.json",
        "private_state": None,
        "claimed_summary": claimed_summary,
        "provenance": {
            "agent": {
                "name": "tuner-orchestrator",
                "version": str(code_id or ""),
                "runtime": "internal-impl-a",
            },
            # 实现A 进程内无会话轮次——turns_used 恒 0（预算面归 tick 循环）；
            # wall_clock 以本次调用的 brief 物化时刻为窗起
            "timing": {
                "started": started_at.isoformat(),
                "ended": ended_at.isoformat(),
                "wall_clock_s": max(0, int((ended_at - started_at).total_seconds())),
                "turns_used": 0,
            },
            "budget_exhausted": exit_reason == "stop_budget",
        },
    }
    path = workspace / KERNEL_RESULT_NAME
    path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return path
