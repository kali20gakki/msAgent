"""阶段出口判定：当前阶段是否完成、下一步去哪。

分为两步执行：

1. :func:`freeze_predicate_inputs` 读取 run 目录，把产物存在性、schema 校验结果、
   数字指标、口径指纹、候选计数等收集成一个扁平的事实字典。这是本模块唯一接触
   文件系统的地方。
2. :func:`decide_next_phase` 只接受上述字典，计算出目标阶段与退出原因。它不做
   任何 IO，同样的输入必然得出同样的结论。

**判定输入随事件落盘**，因此任何一次迁移都能脱离运行环境重新计算——改动判定逻辑后
可用 ``tuner replay`` 在历史会话上验证结论未变。

各阶段的出口条件带编号（IN/PF/BL/PR/AT/OT/RD/EV/DE），与设计文档一致，并随判定
结果记录，事后可查明是哪一条未通过。

部分事实无法从产物推导（服务是否就绪、换卡重试次数、审批状态、判定脚本输出等），
由各阶段的 handler 通过 ``extra`` 参数注入，以保持判定函数的无副作用。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tuner.phases import domain_machine as dm
from tuner.phases.model import (
    BASELINE,
    BLOCKED,
    CLOSE,
    DOMAIN_HYPERPARAM,
    DOMAIN_QUANT,
    DOMAIN_SERVING,
    E_PRIME_REPROFILE,
    INIT,
    PREFLIGHT,
    PROFILE,
    Decision,
    ExitReason,
    inner_of,
    outer_of,
)
from tuner.state import schema

__all__ = [
    "decide_next_phase",
    "freeze_predicate_inputs",
]

# 基线采样与重试下限
MIN_PERF_ROUNDS = 3
MAX_RETRY = 2



# ---------------------------------------------------------------- 冻结输入（IO）


def _json_or_none(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _nonempty(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def freeze_predicate_inputs(
    run_dir: Path,
    phase: str,
    round_no: int,
    *,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """把当前状态冻结成纯数据——判定的唯一入参。

    入：``run_dir`` run 目录、``phase`` 当前阶段、``round_no`` 当前轮号；
    ``extra`` 供 handler 注入**无法从产物推导的运行期事实**，例如
    ``service_healthy``（服务是否就绪）、``baseline_retry_count``（换卡重试次数）、
    ``bench_lock_match``（口径比对结果）。
    出：扁平的事实字典——**无文件句柄、可 JSON 序列化**，故能随事件落盘并离线复算。
    """
    baseline_dir = run_dir / "baseline"
    round_dir = run_dir / f"round-{round_no}"

    inputs: dict[str, Any] = {
        "phase": phase,
        # 分层键（与 "phase"/"round_no" 同属游标身份面、随事件存档）：
        # 外层谓词（决策节点／KernelSlot）读它们；离线重放与人工排障的分层可见性也靠它
        "outer": outer_of(phase),
        "inner": inner_of(phase),
        "round_no": round_no,
        "run_dir_exists": run_dir.is_dir(),
    }

    # --- INIT / PREFLIGHT ---
    intent = _json_or_none(run_dir / "state" / "intent.json")
    inputs["intent_present"] = intent is not None
    if intent:
        inputs["intent_mode"] = intent.get("mode")
        inputs["intent_has_goal"] = bool(intent.get("goal"))
        inputs["intent_has_budget"] = intent.get("budget_minutes") is not None
        inputs["user_goal_resolved"] = bool(intent.get("user_goal"))

    resolved = _json_or_none(baseline_dir / "resolved.json")
    inputs["resolved_present"] = resolved is not None
    if resolved:
        inputs["resolved_has_serve_command"] = bool(resolved.get("serve_command"))
        inputs["resolved_npu_devices"] = resolved.get("env", {}).get(
            "ASCEND_RT_VISIBLE_DEVICES"
        ) or resolved.get("npu_devices")
        inputs["resolved_port"] = resolved.get("port")
        # ③ 准入禁令的 config 冻结点：flag 落 e2e_config.yaml 的
        # tuning 节、随 resolved.json 冻结落盘，本函数是唯一读点（单 flag 单
        # owner）——谓词层不读 config，只消费冻结输入；缺省开，调试期在 config
        # 关掉即放行
        inputs["readmission_ban_enabled"] = bool(
            (resolved.get("tuning") or {}).get("candidate_readmission_ban", True)
        )
        # ② grant 停点的 config 冻结读点，同款单读点纪律。缺省
        # 只在源头 resolve_e2e_config——此处不补缺省：旧
        # resolved.json 字段缺失＝未预授权（与 skill 判定面「字段缺失走第 3 条」
        # 同口径），「新默认只对装后新 run 生效」＝缺省只在 config 源头实现
        inputs["cann_auto_clone"] = bool(
            (resolved.get("tuning") or {}).get("cann_auto_clone")
        )

    # 环境事实（模型路径、工具、端口）由 env.preflight_check 查明后落盘，
    # 此处只读取——冻结输入一律来自产物，判定才可离线重放
    preflight = _json_or_none(baseline_dir / "preflight_report.json")
    inputs["preflight_checked"] = preflight is not None
    if preflight:
        inputs["model_path_exists"] = bool(preflight.get("model_path_exists"))
        inputs["tools_available"] = bool(preflight.get("tools_available"))
        inputs["port_available"] = bool(preflight.get("port_available"))
        inputs["tools_missing"] = preflight.get("tools_missing") or []
        inputs["aisbench_env_ok"] = preflight.get("aisbench_env_ok")
        inputs["dataset_present"] = bool(preflight.get("dataset_present"))
        inputs["torch_npu_available"] = preflight.get("torch_npu_available")
        inputs["torch_npu_python"] = preflight.get("torch_npu_python")
        inputs["torch_npu_probed"] = preflight.get("torch_npu_probed") or []
    # 软件版本快照（env.versions 的产物）在场与否——PF-10 的读源。快照是
    # brief 装配的必经单源（版本快照刀 d31e589），缺席时 KERNEL 入口装配
    # 会具名停车，在 PREFLIGHT 门拦住比事后停便宜
    inputs["versions_snapshot_present"] = _json_or_none(
        baseline_dir / "env_versions.json"
    ) is not None

    # 服务登记（BL-5）：进程、端口与卡的占用记录，由 service.start 落盘
    lease = _json_or_none(baseline_dir / "service_lease.json")
    inputs["service_lease_registered"] = bool(lease and (lease.get("pid") or (lease.get("deployment") and lease.get("session_id"))))
    if lease:
        inputs["service_lease_port"] = lease.get("port")
        inputs["service_pid_namespace"] = lease.get("pid_namespace")

    # --- BASELINE ---
    baseline = _json_or_none(baseline_dir / "baseline.json")
    inputs["baseline_present"] = baseline is not None
    if baseline is not None:
        errors = schema.validate_baseline(baseline, path="baseline/baseline.json")
        inputs["baseline_schema_ok"] = not errors
        inputs["baseline_schema_errors"] = [str(e) for e in errors]
        inputs["baseline_has_bench_lock"] = isinstance(baseline.get("bench_lock"), dict)
        inputs["baseline_golden_consistency"] = baseline.get(
            "golden_baseline_consistency"
        )
    inputs["serve_pid_present"] = _nonempty(baseline_dir / "serve.pid") or bool(
        lease and lease.get("deployment") and lease.get("session_id"))
    perf_dir = baseline_dir / "e2e" / "perf"
    inputs["baseline_perf_rounds"] = (
        len(list(perf_dir.glob("*.json"))) if perf_dir.is_dir() else 0
    )
    acc_dir = baseline_dir / "e2e" / "accuracy"
    inputs["baseline_golden_present"] = acc_dir.is_dir() and any(acc_dir.glob("*.json"))

    # --- 五查（世界重推导）---
    # state/world_checks.json 由协调器在每 tick 头部落盘（state.checks.
    # run_world_checks——采集一个 tick 一次），此处只读产物落扁平键，判定才可
    # 离线重放。老 run 无此件＝以下键全部缺席（C4 additive）：新门 inert，
    # 行为与装前一致。查1（service_healthy）与查4（effective_undecidable）
    # 的判定面维持原键，不在此重复落。
    world = _json_or_none(run_dir / "state" / "world_checks.json")
    inputs["world_checks_present"] = world is not None
    if world:
        cards = world.get("cards") or {}
        inputs["cards_available"] = cards.get("available")
        inputs["cards_probe_reason"] = cards.get("reason")
        inputs["card_count"] = cards.get("count")
        port = world.get("port") or {}
        inputs["port_bindable"] = port.get("bindable")
        inputs["port_held_by_other"] = bool(port.get("held_by_other"))
        inflight = world.get("inflight") or {}
        inputs["inflight_dead"] = inflight.get("dead_failed") or []
        budget = world.get("budget") or {}
        inputs["budget_deadline_set"] = bool(budget.get("deadline_set"))
        inputs["budget_exhausted"] = bool(budget.get("exhausted"))
        inputs["budget_remaining_sec"] = budget.get("remaining_sec")
    return _finish_freeze(inputs, extra)


def _bench_lock_diff(
    baseline: dict | None, round_json: dict | None
) -> tuple[bool | None, list[str]]:
    """入：``baseline`` 基线摘要、``round_json`` 本轮摘要。
    出：``(是否一致, 不一致的字段说明列表)``；任一方缺失时一致性为 None（尚不可判，
    不等于不一致）。

    逐字段比对而非比对整体哈希：字段集可能随版本增减，而判定关心的是**共有字段
    是否取值相同**。基线有而本轮没有的字段视为不一致——复测漏锁了口径同样使
    数字不可比。返回具体差异而非仅布尔：排查时需要知道是哪个参数变了。
    """
    if not isinstance(baseline, dict) or not isinstance(round_json, dict):
        return None, []
    base_lock = baseline.get("bench_lock")
    round_lock = round_json.get("bench_lock") or (round_json.get("e2e") or {}).get(
        "bench_lock"
    )
    if not isinstance(base_lock, dict):
        return None, []
    if not isinstance(round_lock, dict):
        return False, ["本轮摘要未记录 bench_lock，无法比对口径"]
    mismatched = [
        f"{key}: 基线 {value!r} → 本轮 {round_lock.get(key)!r}"
        for key, value in base_lock.items()
        if round_lock.get(key) != value
    ]
    return not mismatched, mismatched


def _finish_freeze(
    inputs: dict[str, Any], extra: dict[str, Any] | None
) -> dict[str, Any]:
    """入：``inputs`` 已算出的输入、``extra`` 运行期注入项。出：合并后的输入字典。

    运行期事实后合并：它们覆盖产物推导值（如服务健康以实时探测为准，而非 PID
    文件是否存在）。
    """
    if extra:
        inputs.update(extra)
    return inputs


# ---------------------------------------------------------------- 判定（纯函数）


def _decision(
    target: str,
    reason: str,
    gates: dict[str, bool],
    inputs: dict[str, Any],
    *,
    blocked_reason: str | None = None,
    detail: str = "",
) -> Decision:
    return Decision(
        target=target,
        reason=reason,
        gate_results=gates,
        predicate_inputs=inputs,
        blocked_reason=blocked_reason,
        detail=detail,
    )


def _blocked(
    reason_code: str, inputs: dict[str, Any], gates: dict[str, bool], detail: str
) -> Decision:
    return _decision(
        BLOCKED,
        reason_code.lower(),
        gates,
        inputs,
        blocked_reason=reason_code,
        detail=detail,
    )


# 阻塞说明里最多列几条字段错误。全列会把命令行输出冲掉，一条不列则等于把算好的
# 诊断丢掉——交接边界的缺陷（27 条错误算出后被丢弃）正是后者，而它在 BL-4 与 EV-5
# 上同样成立：两处都算了 ``*_schema_errors`` 却只报一句"schema 不合法"。
MAX_SHOWN_FIELD_ERRORS = 8


def _with_field_errors(detail: str, inputs: dict[str, Any], key: str) -> str:
    """入：``detail`` 阻塞说明、``inputs`` 冻结输入、``key`` 字段错误所在的键。
    出：附上具体字段错误的说明；无错误时原样返回。

    判定是纯函数，不能自己写事件，故把诊断**带在结论里**——完整清单随
    ``predicate_inputs`` 落入 ``phase_decision`` 事件，此处只负责让人在命令行上
    直接看到是哪几个字段。
    """
    errors = inputs.get(key) or []
    if not isinstance(errors, list) or not errors:
        return detail
    shown = [str(item) for item in errors[:MAX_SHOWN_FIELD_ERRORS]]
    omitted = len(errors) - len(shown)
    lines = [f"{detail}（{len(errors)} 项）：", *(f"  - {item}" for item in shown)]
    if omitted > 0:
        lines.append(f"  …另有 {omitted} 项，详见 events.jsonl 的 predicate_inputs")
    return "\n".join(lines)


def _init(inputs: dict[str, Any]) -> Decision | None:
    """INIT → PREFLIGHT：IN-1~IN-4。"""
    gates = {
        "IN-1": bool(inputs.get("intent_present"))
        and inputs.get("intent_mode") is not None,
        "IN-2": bool(inputs.get("resolved_present") or inputs.get("intent_has_goal")),
        "IN-3": bool(inputs.get("user_goal_resolved")),
        "IN-4": bool(inputs.get("run_dir_exists")),
    }
    if all(gates.values()):
        return _decision(PREFLIGHT, ExitReason.INTENT_READY, gates, inputs)
    if inputs.get("input_request_exhausted"):
        return _blocked(
            "BLOCKED_MISSING_INPUT", inputs, gates, "必填输入缺失且无法从用户获取"
        )
    return None  # 继续在本阶段补输入


def _preflight(inputs: dict[str, Any]) -> Decision | None:
    """PREFLIGHT → BASELINE：PF-1~PF-10。"""
    # 配置尚未解析、或环境事实尚未查明时停留本阶段：BLOCKED 的含义是"需人工介入"，
    # 不是"还没做完"。两者混淆会让刚进入阶段、任务尚未派出就被判阻塞。
    if not inputs.get("resolved_present") or not inputs.get("preflight_checked"):
        return None
    # AISBench 检查是独立一步，其结果并入同一份报告；尚未写入时继续停留
    if inputs.get("aisbench_env_ok") is None:
        return None

    gates = {
        "PF-1": bool(inputs.get("resolved_present"))
        and bool(inputs.get("resolved_has_serve_command")),
        "PF-2": bool(inputs.get("model_path_exists")),
        "PF-3": bool(inputs.get("tools_available")),
        "PF-4": bool(inputs.get("resolved_npu_devices")),
        "PF-5": bool(inputs.get("port_available")),
        # PF-7 AISBench 环境可用。基准测试贯穿基线与各轮复测，环境不可用则整个
        # 度量无从进行，故在预检拦住而非等到跑基准时才发现。
        "PF-7": bool(inputs.get("aisbench_env_ok")),
        # PF-8 golden 数据集就绪。精度底座是 BL-2 的硬要求，缺它基线阶段必然不过；
        # 在此拦住可省去一次数分钟的服务启动。不做精度判定的模式不受此约束。
        "PF-8": bool(inputs.get("dataset_present")) or not _golden_required(inputs),
        # PF-10 软件版本快照在场（env.versions 任务产物）。它在 handler 链尾
        # （preflight_check→check_aisbench→versions）——先前的门不含它，
        # 转移先于链尾派发＝快照永不生成、KERNEL 入口 brief 装配断线
        # （005059 三发真机实锤）。
        "PF-10": bool(inputs.get("versions_snapshot_present")),
    }
    if all(gates.values()):
        return _decision(BASELINE, ExitReason.ENV_READY, gates, inputs)
    failed = [k for k, v in gates.items() if not v]
    # PF-10（版本快照）是「任务还没跑完」的瞬态信号（env.versions 是
    # fail-soft 链尾任务，恒 succeeded，缺席只代表还没派发/跑到），不是
    # 人工能处置的环境问题——从路由判据里剔除，不与真实阻塞原因混进同一条
    # detail（否则具名诊断会被顺带带上的通用失败项覆盖）。
    blocking = [k for k in failed if k != "PF-10"]
    if not blocking:
        return None  # 只剩 PF-10 未满足：留本阶段等 env.versions 跑完
    if blocking == ["PF-8"]:
        return _blocked(
            "BLOCKED_MISSING_INPUT",
            inputs,
            gates,
            "PF-8：本 run 需做精度判定，但未提供 golden 问答数据集。缺精度底座时"
            "基线阶段的 BL-2 必然不过，故在此拦住；请以 --dataset 指定问答 jsonl "
            "后重新开始",
        )
    if blocking == ["PF-7"]:
        return _blocked(
            "BLOCKED_ENV",
            inputs,
            gates,
            "PF-7：AISBench 环境不可用，基线与各轮复测都无从进行；"
            "详见 state/preflight.log",
        )
    return _blocked(
        "BLOCKED_ENV", inputs, gates, f"环境预检未通过：{', '.join(blocking)}"
    )


def _golden_required(inputs: dict[str, Any]) -> bool:
    """完整优化循环必须有精度底座。"""
    return True


def _baseline(inputs: dict[str, Any]) -> Decision | None:
    """BASELINE → KERNEL：BL-1~BL-5；卡被抢占时自环重试。"""
    gates = {
        "BL-1": bool(inputs.get("service_healthy"))
        and bool(inputs.get("serve_pid_present")),
        "BL-2": bool(inputs.get("baseline_golden_present")),
        "BL-3": int(inputs.get("baseline_perf_rounds") or 0) >= MIN_PERF_ROUNDS,
        "BL-4": bool(inputs.get("baseline_schema_ok"))
        and bool(inputs.get("baseline_has_bench_lock"))
        and inputs.get("baseline_golden_consistency") is not None,
        "BL-5": bool(inputs.get("service_lease_registered")),
    }
    if all(gates.values()):
        return _decision(E_PRIME_REPROFILE, ExitReason.BASELINE_READY, gates, inputs)

    # 卡被抢占：本阶段内换卡重试（≤2 次）
    if inputs.get("service_preempted"):
        if int(inputs.get("baseline_retry_count") or 0) < MAX_RETRY:
            return _decision(BASELINE, ExitReason.PREEMPTED_RETRY, gates, inputs)
        return _blocked(
            "BLOCKED_SERVICE_PREEMPTED", inputs, gates, "换卡重试次数已达上限"
        )
    if not gates["BL-1"]:
        return None  # 服务仍在启动中（轮询 /v1/models）

    # 度量尚未跑完：golden 与三轮 perf 需多个 tick 逐步完成，缺产物不等于不合格。
    # 以 baseline.json 是否已组装为"本阶段工作已结束"的标志——它是最后一步。
    # 确定性失败由协调器的失败计数与空转计数兜住，不会无声空转。
    if not inputs.get("baseline_present"):
        return None

    failed = [k for k, v in gates.items() if not v]
    if "BL-4" in failed:
        return _blocked(
            "BLOCKED_BASELINE_ARTIFACT",
            inputs,
            gates,
            _with_field_errors(
                "baseline.json 字段校验未通过", inputs, "baseline_schema_errors"
            ),
        )
    return _blocked(
        "BLOCKED_SERVICE",
        inputs,
        gates,
        f"基线未就绪：{', '.join(failed)}",
    )


def _profile(inputs: dict[str, Any]) -> Decision:
    """Resume a legacy PROFILE checkpoint without collecting or parsing data."""
    return _decision(E_PRIME_REPROFILE, ExitReason.PROFILE_RETIRED, {}, inputs)


def _e_prime_reprofile(inputs: dict[str, Any]) -> Decision | None:
    """E_PRIME_REPROFILE：KERNEL 槽位的唯一内层相位。

    外部 kernel agent 全程驻留本相位（entry/drive/exit 三件边界面——见
    :mod:`~tuner.domains.kernel_slot`），出口判定读
    :func:`_kernel_agent_decide`（agent 的 result 驱动）。
    """
    return _kernel_agent_decide(inputs)


def _kernel_agent_decide(inputs: dict[str, Any]) -> Decision | None:
    """KERNEL 外部 agent 恰一次 result 驱动出口。

    契约单元内环自维护 Best（1112 设计档 §3.2）——脊柱不 redeploy/rollback，
    终态生效面＝单元交回时的现状；本判定只在 close／换下一槧位（域接手）／
    reloop（再独立调一次 agent）三者间路由。

    **needs_input＝停车等补料**：agent 报缺料没开工不是终局——BLOCKED 可解除
    停车，人补料后恢复。恢复后要真正再调一次 agent 须先移走盘上这份 needs_input
    卷（spawn 闸①见 result 在场即 already_finished 不重跑），处置写进停车
    detail。

    **search_space 判据＝status=="partial"**（agent 自家预算/会话尽、报
    Best-so-far 且暗示还有料）——"completed"（agent 自己的内环已走完、
    Best 已定）与 "exhausted"/"failed" 都不该靠再调一次 agent 挖出更多东西。

    **三闸复用 :func:`domain_machine.reloop_gates`**（1112 档 §7「外闸
    （槧位级，新设）」）；衰减闸输入恒 None——claims 永不进门（§9.1
    不变式：claimed_summary 是声明位，实测列唯一写入面＝重测窗，未接前
    衰减闸无合法输入即关门），重测窗落线后改喂实测列。判序＝预算门最先
    （高于任何建议）→ 域接手（:func:`_domain_handoff`，链上有未访域就改道）
    → 三闸全开即 reloop → 其余收口时 status 自申报的终局语义优先
    （failed→CLOSE_WITH_ERROR／exhausted·completed→STOP_EXHAUSTED），
    partial 才按首关闸报（decay→STOP_NO_GAIN／max_rounds→
    STOP_MAX_ROUNDS，与域机同序）。
    """
    result = inputs.get("kernel_agent_result")
    if not isinstance(result, dict):
        return None  # 尚未交卷：规划器继续派 spawn/collect
    status = str(result.get("status") or "")
    detail = str(result.get("status_detail") or f"KERNEL agent status={status}")
    if status == "needs_input":
        return _blocked(
            "BLOCKED_KERNEL_NEEDS_INPUT",
            inputs,
            {"KA-1": True},
            detail
            + "——补齐所缺材料、移走/改名本次调用的 kernel_result.json 后 "
            "resume --unblock 再派（spawn 闸①见卷在场即不重跑）",
        )
    invocation_no = int(inputs.get("kernel_agent_invocation_no") or 1)
    gates = dm.reloop_gates(
        cycle_gain_pct=None,
        macro_cycle=max(0, invocation_no - 1),
        remaining_disposable_s=inputs.get("remaining_budget_s"),
        min_run_window_s=inputs.get("kernel_min_run_window_s"),
        round_no=invocation_no,
        max_rounds=inputs.get("kernel_max_rounds"),
        search_space_remaining=(status == "partial"),
    )
    if not gates["budget"]:
        return _decision(
            CLOSE,
            ExitReason.STOP_BUDGET,
            gates,
            inputs,
            detail="可支配余量不足最小可跑窗——收口保终报（预算门高于任何建议）",
        )
    handoff = _domain_handoff(
        inputs, gates, site=f"KERNEL agent 交卷 status={status}"
    )
    if handoff is not None:
        return handoff
    if all(gates[k] for k in ("decay", "max_rounds", "search_space")):
        return _decision(
            E_PRIME_REPROFILE,
            ExitReason.KEEP_CONTINUE,
            gates,
            inputs,
            detail=(
                f"KERNEL agent 交卷 status={status}（预算尽/会话超限、报 "
                "Best-so-far）——三闸全开，再独立调一次 agent"
            ),
        )
    if status == "failed":
        reason = ExitReason.CLOSE_WITH_ERROR
    elif status in ("exhausted", "completed"):
        # agent 自申报的终局语义优先于占位闸：exhausted＝确定性扫描面穷尽、
        # completed＝内环走完 Best 已定——都不该被 decay 的「无实测输入」
        # 关门改写成无增益
        reason = ExitReason.STOP_EXHAUSTED
    else:
        reason = {
            "decay": ExitReason.STOP_NO_GAIN,
            "max_rounds": ExitReason.STOP_MAX_ROUNDS,
        }[
            next(k for k in ("decay", "max_rounds") if not gates[k])
        ]
    return _decision(CLOSE, reason, gates, inputs, detail=detail)


def phase_work_pending(inputs: dict[str, Any], required_kinds: tuple[str, ...]) -> bool:
    """入：``inputs`` 冻结输入、``required_kinds`` 本阶段必经的任务类型。
    出：是否仍有必经任务未执行。

    供各阶段区分"该步尚未执行"与"执行过但产物缺失"。前者应停留等下一 tick，
    后者才是故障——缺这个区分会造成死锁：产物由某任务写出，而缺该产物的门禁在
    该任务被调度前就判了终态阻塞。
    """
    done = set(inputs.get("completed_kinds") or [])
    return any(kind not in done for kind in required_kinds)


def _domain_handoff(
    inputs: dict[str, Any], gates: dict[str, bool], *, site: str
) -> Decision | None:
    """由登记表和当前宏周期的未访槽位决定是否转入下一域。
    出：改道决策（DOMAIN_HANDOFF）；``None``＝无域可接（调用方按原路径收口）。

    键语义：登记表空（全跳过/老 run）＝键不注入＝不接手，行为零变化；
    登记表在场＝``domain_registry_active`` 真、``domain_next_phase`` 为本宏
    周期内第一未访域相位。
    """
    next_phase = inputs.get("domain_next_phase")
    if not inputs.get("domain_registry_active"):
        return None
    if isinstance(next_phase, str) and next_phase:
        return _decision(
            next_phase,
            ExitReason.DOMAIN_HANDOFF,
            gates,
            inputs,
            detail=(
                f"{site}；已接入域未走完（本宏周期）——改道 {next_phase} 走域弧"
                "（黑盒插件逐提案真测真采纳），kernel 弧的收口建议随交卸存档"
            ),
        )
    return None


def _domain_phase(inputs: dict[str, Any]) -> Decision | None:
    """域相位族（DOMAIN_SERVING / DOMAIN_QUANT / DOMAIN_HYPERPARAM）：子状态
    到 CONTROL 才有相位出口。

    子状态未到 DOMAIN_CONTROL 时恒 ``None``（域轮还在推进——「现在该派什么」
    由子状态机的派发表回答，相位层不越权）；到 CONTROL 即调
    :func:`domain_machine.control_decision`（四动**脊柱自判**＋三闸——
    判序与语义见其自身 docstring）。
    """
    if inputs.get("domain_state") != dm.DOMAIN_CONTROL:
        return None  # 域轮推进中：子状态机管「走到哪」，派发表管「派什么」
    return dm.control_decision(inputs)


_HANDLERS = {
    INIT: _init,
    PREFLIGHT: _preflight,
    BASELINE: _baseline,
    PROFILE: _profile,
    E_PRIME_REPROFILE: _e_prime_reprofile,
    DOMAIN_SERVING: _domain_phase,
    DOMAIN_QUANT: _domain_phase,
    DOMAIN_HYPERPARAM: _domain_phase,
}


def decide_next_phase(inputs: dict[str, Any]) -> Decision | None:
    """纯函数：根据冻结输入判定下一阶段。

    入：``inputs`` :func:`freeze_predicate_inputs` 的产物（须含 ``phase``）。
    出：:class:`Decision`（目标阶段 + 退出原因 + 门禁结果 + 判定输入）；
    ``None`` 表示本阶段尚未完成，继续当前阶段的任务。
    无 IO、同输入必同输出——这是 ``tuner replay`` 能复算历史判定的前提。

    **产物被改动时一律阻塞，先于任何阶段谓词。** 它与"尚未完成"是两回事：尚未完成
    要停留等下一 tick，被改动则是**已有的判定依据不可信**，继续往下算只会把错误沉淀
    成结论。放在各阶段谓词之前，是因为每个阶段都适用，逐个加会漏掉某一个——而漏掉的
    那个不会报错。

    **环境硬阻塞同理，紧随其后。** 磁盘写不下去、器件自报不健康、温度超硬上限这三类
    之下，再测也测不出可用的数字。它与软档（温度进降频区等）分开：软档说的是"这次
    数字不该用来下结论"，归批次 2 的可比性判定，不在此处拦。

    **端口被他人占用同族（五查·查3）。** 起服是基线与复测的必经路，端口被
    别的进程绑住时再跑也只是失败循环烧熔断——立即停泊（BLOCKED_ENV，可解除）
    比烧完三连失败更早给出人可处置的信号。判定读的是采集侧落下的
    ``port_held_by_other`` 旗标（pid 活性是 IO，归 state.checks 采集），
    老事件无此键＝门 inert。
    """
    tampered = inputs.get("artifact_tamper")
    if tampered:
        shown = list(tampered)[:MAX_SHOWN_FIELD_ERRORS]
        detail = "产物与登记的摘要不符，判定依据不可信：" + "；".join(
            str(x) for x in shown
        )
        if len(tampered) > len(shown):
            detail += f"（另有 {len(tampered) - len(shown)} 条）"
        return _blocked("BLOCKED_ROUND_ARTIFACT", inputs, {}, detail)
    blocking = inputs.get("env_blocking")
    if blocking:
        shown = list(blocking)[:MAX_SHOWN_FIELD_ERRORS]
        detail = "环境已不足以继续：" + "；".join(str(x) for x in shown)
        if len(blocking) > len(shown):
            detail += f"（另有 {len(blocking) - len(shown)} 条）"
        return _blocked("BLOCKED_ENV", inputs, {}, detail)
    held = inputs.get("port_held_by_other")
    if held:
        # 查3：绑定失败且本 run 持有者不活＝他人占。继续跑也只是把
        # service.start 推进熔断——停车把「等外部释放」显式化。旗标来自采集侧
        # （state.checks 每 tick 落 world_checks.json，freeze 读产物转扁平键），
        # 这里不碰 socket。
        return _blocked(
            "BLOCKED_ENV",
            inputs,
            {},
            f"端口 {inputs.get('resolved_port')} 被其他进程占用（五查·查3："
            "绑定失败且本 run 服务未持有），起服必失败。处置：排查占用方"
            "（兄弟 run／外部服务／残留进程）并释放端口，然后 resume --unblock 解除",
        )
    undecidable = inputs.get("effective_undecidable")
    if undecidable:
        # 代码态**未知**（patch 半应用）而非错——此时任何度量都不可信，而不可信的
        # 数字一旦进了账本就再也分不清是哪一份代码测出来的
        return _blocked(
            "BLOCKED_RECONCILE",
            inputs,
            {},
            f"生效态无法判定，拒绝在度量前继续：{undecidable}。"
            "处置：确认 patch 应用状态后重新应用完整 diff，或清工作树回退"
            "（rollback.execute 即处置手段，恢复成功会清掉在途标记），"
            "再以 resume --unblock 解除",
        )
    phase = inputs.get("phase")
    handler = _HANDLERS.get(str(phase))
    if handler is None:
        return None  # CLOSE（终态）与 BLOCKED（等外部解除）无出口谓词
    return handler(inputs)
