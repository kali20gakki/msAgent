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
    DOMAIN_KERNEL,
    DOMAIN_PHASE_NAMES,
    DOMAIN_QUANT,
    FINAL_BENCH,
    INIT,
    PREFLIGHT,
    PROFILE,
    Decision,
    ExitReason,
    inner_of,
    outer_of,
)
from tuner.resources.service import aisbench_service_record
from tuner.state import schema

__all__ = [
    "decide_next_phase",
    "freeze_predicate_inputs",
]

# 基线采样与重试下限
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
        inputs["user_goal_resolved"] = True  # 11-25 D5：--goal 下线后 intent 在场即已解析
        inputs["skip_domains"] = list(intent.get("skip_domains") or [])

    resolved = _json_or_none(baseline_dir / "resolved.json")
    inputs["resolved_present"] = resolved is not None
    if resolved:
        inputs["resolved_has_serve_command"] = bool(resolved.get("serve_command"))
        inputs["resolved_npu_devices"] = resolved.get("env", {}).get(
            "ASCEND_RT_VISIBLE_DEVICES"
        ) or resolved.get("npu_devices")
        inputs["resolved_port"] = resolved.get("port")
        # ③ 准入禁令的 config 冻结点：flag 落 e2e_config.yaml 的
        # kernel 节、随 resolved.json 冻结落盘，本函数是唯一读点（单 flag 单
        # owner）——谓词层不读 config，只消费冻结输入；缺省开，调试期在 config
        # 关掉即放行
        inputs["readmission_ban_enabled"] = bool(
            (resolved.get("kernel", resolved.get("tuning")) or {}).get("candidate_readmission_ban", True)
        )
        # ② grant 停点的 config 冻结读点，同款单读点纪律。缺省
        # 只在源头 resolve_e2e_config——此处不补缺省：旧
        # resolved.json 字段缺失＝未预授权（与 skill 判定面「字段缺失走第 3 条」
        # 同口径），「新默认只对装后新 run 生效」＝缺省只在 config 源头实现
        inputs["cann_auto_clone"] = bool(
            (resolved.get("kernel", resolved.get("tuning")) or {}).get("cann_auto_clone")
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
        inputs["environment_contract_ok"] = preflight.get("environment_contract_ok")
        inputs["environment_contract_issues"] = preflight.get("environment_contract_issues") or []
        inputs["cli_runtime_python"] = preflight.get("cli_runtime_python")
        inputs["aisbench_env_python"] = preflight.get("aisbench_env_python")
        inputs["cli_runtime_matches_controller"] = preflight.get("cli_runtime_matches_controller")
        inputs["environment_entries_distinct"] = preflight.get("environment_entries_distinct")
        inputs["deploy_eval_v2_path"] = preflight.get("deploy_eval_v2_path")
        inputs["deploy_eval_v2_matches_cli_runtime"] = preflight.get("deploy_eval_v2_matches_cli_runtime")
        inputs["dataset_present"] = bool(preflight.get("dataset_present"))
        inputs["gpqa_dataset_present"] = bool(preflight.get("gpqa_dataset_present"))
        inputs["torch_npu_available"] = preflight.get("torch_npu_available")
        inputs["torch_npu_python"] = preflight.get("torch_npu_python")
        inputs["torch_npu_probed"] = preflight.get("torch_npu_probed") or []
        inputs["msprof_mcp_available"] = preflight.get("msprof_mcp_available")
        inputs["msprof_analyze_available"] = preflight.get("msprof_analyze_available")
        inputs["hyperparam_env_ok"] = preflight.get("hyperparam_env_ok")
        inputs["hyperparam_missing"] = preflight.get("hyperparam_missing") or []
        # agent 后端链事实（PF-13/PF-14 读源）：env.preflight_check 探明落盘，
        # 此处只读——判据换语义靠重放面，不靠现场重探
        inputs["agent_runtime_missing"] = preflight.get("agent_runtime_missing") or []
        inputs["agent_sdk_importable"] = preflight.get("agent_sdk_importable")
        inputs["claude_cli_path"] = preflight.get("claude_cli_path")
        inputs["claude_version"] = preflight.get("claude_version")
        inputs["gateway_reachable"] = preflight.get("gateway_reachable")
        inputs["anthropic_key_set"] = preflight.get("anthropic_key_set")
        inputs["model_defaulted_sonnet"] = preflight.get("model_defaulted_sonnet")
        inputs["vllm_disable_usage_stats"] = preflight.get("vllm_disable_usage_stats")
        inputs["node_connectivity_ok"] = preflight.get("node_connectivity_ok")
        inputs["node_connectivity_failures"] = preflight.get("node_connectivity_failures") or []
        # kernel 知识面事实（PF-17 读源）：cannbot skills 载荷。报告缺席（旧
        # run）＝None，谓词按「探不出不拦」降级——与 msprof/quant 键同款。
        inputs["cannbot_skills_ok"] = preflight.get("cannbot_skills_ok")
        inputs["cannbot_skills_root"] = preflight.get("cannbot_skills_root")
        inputs["cannbot_resolve_level"] = preflight.get("cannbot_resolve_level")
        inputs["cannbot_install_error"] = preflight.get("cannbot_install_error")
    # 软件版本快照（env.versions 的产物）在场与否——PF-10 的读源。快照是
    # brief 装配的必经单源（版本快照刀 d31e589），缺席时 KERNEL 入口装配
    # 会具名停车，在 PREFLIGHT 门拦住比事后停便宜
    inputs["versions_snapshot_present"] = _json_or_none(
        baseline_dir / "env_versions.json"
    ) is not None

    # 服务登记（BL-5）：进程、端口与卡的占用记录。三种登记形态按优先级：
    # ① 旧单机 service.start 写的 service_lease.json（pid）；② 多目标 deployment
    #    的 session_id；③ AISBench 起服写的 <run>/a/bd/service.json（owned，
    #    baseline.aisbench_perf 的 deploy_and_eval 派单落盘）。
    lease = _json_or_none(baseline_dir / "service_lease.json")
    deployed = aisbench_service_record(run_dir)
    inputs["service_lease_registered"] = bool(
        (lease and (lease.get("pid") or (lease.get("deployment") and lease.get("session_id"))))
        or deployed
    )
    if lease:
        inputs["service_lease_port"] = lease.get("port")
        inputs["service_pid_namespace"] = lease.get("pid_namespace")
    inputs["aisbench_deployed_service"] = bool(deployed)

    # --- BASELINE / FINAL_BENCH ---
    _freeze_baseline_fields(baseline_dir, "baseline/baseline.json", "baseline", inputs)
    _freeze_baseline_fields(
        run_dir / "final_bench",
        "final_bench/baseline.json",
        "final_bench",
        inputs,
    )
    inputs["serve_pid_present"] = _nonempty(baseline_dir / "serve.pid") or bool(
        lease and lease.get("deployment") and lease.get("session_id")) or inputs["aisbench_deployed_service"]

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
        token = world.get("token") or {}
        # token 面为停牌判定量(additive:老 run 无 world_checks.token 键＝
        # 以下键缺席＝门 inert)。计量失明(meter_error)时 exhausted 恒落 False——
        # world_checks 查6 已保证失明时 exhausted 不点火,这里只转录。
        inputs["token_budget_set"] = bool(token.get("effective_tokens"))
        inputs["token_exhausted"] = bool(token.get("exhausted"))
        inputs["token_spent"] = token.get("spent_tokens")
        inputs["token_meter_error"] = token.get("meter_error")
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
        "IN-2": bool(
            inputs.get("resolved_present")
            or inputs.get("intent_has_goal")
            or inputs.get("intent_present")
        ),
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

    skip_domains = set(inputs.get("skip_domains") or ())
    enabled = inputs.get("enabled_domains")
    if enabled is not None:
        skip_domains.update(set(DOMAIN_PHASE_NAMES) - set(enabled))
    msprof_mcp_raw = inputs.get("msprof_mcp_available")
    msprof_analyze_raw = inputs.get("msprof_analyze_available")
    msprof_ok = "kernel" in skip_domains or (
        (True if msprof_mcp_raw is None else bool(msprof_mcp_raw))
        and (True if msprof_analyze_raw is None else bool(msprof_analyze_raw))
    )
    hyperparam_raw = inputs.get("hyperparam_env_ok")
    hyperparam_ok = (
        True
        if ("hyperparam" in skip_domains or hyperparam_raw is None)
        else bool(hyperparam_raw)
    )
    conn_raw = inputs.get("node_connectivity_ok")
    node_connectivity_ok = True if conn_raw is None else bool(conn_raw)
    cannbot_raw = inputs.get("cannbot_skills_ok")
    cannbot_ok = (
        True
        if ("kernel" in skip_domains or cannbot_raw is None)
        else bool(cannbot_raw)
    )

    gates = {
        "PF-1": bool(inputs.get("resolved_present"))
        and bool(inputs.get("resolved_has_serve_command")),
        "PF-2": bool(inputs.get("model_path_exists")),
        "PF-3": bool(inputs.get("tools_available")),
        "PF-4": bool(inputs.get("resolved_npu_devices")),
        "PF-5": bool(inputs.get("port_available")),
        # PF-7 AISBench 环境可用，且 two-entry 契约成立（unverified 为空、
        # cli_runtime 就是控制进程、两个入口互不相同、deploy-eval-v2 属于
        # cli_runtime）。这些约束过去只在 BASELINE 的 _site/top_input 校验，
        # 配置错了要先跑完预检、到派单才失败；现在在 PREFLIGHT 一次拦住。
        "PF-7": bool(inputs.get("aisbench_env_ok")) and bool(inputs.get("environment_contract_ok")),
        # PF-8：起服务前确认 GPQA 数据集就绪。
        "PF-8": bool(inputs.get("gpqa_dataset_present")),
        # PF-10 软件版本快照在场（env.versions 任务产物）。它在 handler 链尾
        # （preflight_check→check_aisbench→versions）——先前的门不含它，
        # 转移先于链尾派发＝快照永不生成、KERNEL 入口 brief 装配断线
        # （005059 三发真机实锤）。
        "PF-10": bool(inputs.get("versions_snapshot_present")),
        # PF-11：msprof-mcp 与 msprof-analyze 在控制面可用（kernel 域必需）。
        "PF-11": msprof_ok,
        # PF-12：hyperparam（OptiX）域所需环境变量与工具链就绪（跳过该域时放行）。
        "PF-12": hyperparam_ok,
        # PF-13：agent 后端链可达（SDK 可 import、claude CLI 在场且 --version
        # 冒烟通过、node 在 npm 形态下在场）。agent 子进程经 SDK 拉起 claude
        # CLI——这些依赖此前只在 KERNEL spawn 才被撞上，BASELINE（起服+压测
        # ~50min）烧完才知道。探不到也放行的形态不存在：裸 resume 丢 PYTHONPATH
        # 的实锤（usage unknown 关预算）说明这条链上任何一环缺失都是烧钱故障。
        # PF-17：kernel 知识面（cannbot skills）载荷就位——kernel agent 的
        # CANN 知识检索全走它，载荷缺席时 MCP 连接照常成功而工具全部报缺失，
        # 静默失去算子调优参考库（软失败，run 走完但质量劣化）。报告缺席
        # （旧 run）按「探不出不拦」降级；skip_domains 含 kernel 时放行。
        "PF-13": bool(inputs.get("agent_sdk_importable"))
        and bool(inputs.get("claude_cli_path"))
        and bool(inputs.get("claude_version"))
        and not any(
            item in {"claude", "node", "claude_agent_sdk(PYTHONPATH)", "TUNER_CLAUDE_EXE", "claude(version)"}
            for item in (inputs.get("agent_runtime_missing") or [])
        ),
        # PF-14：网关三键在场且 TCP 可达。三键缺＝agent 无凭据/无地址；三键齐
        # 而网关连不通＝发车后首次模型调用必死。两者都要在预检拦下。
        "PF-14": bool(inputs.get("anthropic_key_set"))
        and bool(inputs.get("gateway_reachable")),
        # PF-15：多机部署时各节点之间网络必须互通（避免启动超时才暴露）。
        "PF-15": node_connectivity_ok,
        # PF-17：cannbot skills 载荷（kernel 知识面，判据见上）。
        "PF-17": cannbot_ok,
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
        return _blocked("BLOCKED_MISSING_INPUT", inputs, gates,
                        "PF-8：请将 aisbench.gpqa_dataset_dir 指向包含 gpqa_diamond.csv 的目录")
    if blocking == ["PF-7"]:
        issues = inputs.get("environment_contract_issues") or []
        detail = (
            "PF-7：AISBench 环境不可用或两入口契约不成立，基线与各轮复测都无从进行；"
            "详见 state/preflight.log"
        )
        if issues:
            detail += "；契约问题：" + "；".join(map(str, issues))
        return _blocked("BLOCKED_ENV", inputs, gates, detail)
    if blocking == ["PF-11"]:
        missing_msprof = [
            name
            for name, raw in (
                ("msprof-mcp", msprof_mcp_raw),
                ("msprof-analyze", msprof_analyze_raw),
            )
            if raw is False
        ]
        return _blocked(
            "BLOCKED_ENV",
            inputs,
            gates,
            f"PF-11：缺少画像分析工具（{', '.join(missing_msprof) or 'msprof-mcp / msprof-analyze'}），"
            "请确认控制面 venv 已安装并加入 PATH",
        )
    if blocking == ["PF-12"]:
        missing_hp = ", ".join(inputs.get("hyperparam_missing") or []) or "MSMODELING_ROOT / OPTIX_PYTHON"
        return _blocked(
            "BLOCKED_ENV",
            inputs,
            gates,
            f"PF-12：hyperparam（OptiX）域依赖未就绪（缺少 {missing_hp}）；"
            "请配置环境变量或使用 --skip-domains hyperparam 跳过",
        )
    if blocking and set(blocking) <= {"PF-13", "PF-14"}:
        missing = list(inputs.get("agent_runtime_missing") or [])
        detail = (
            "PF-13/PF-14：agent 后端链不可用——agent 子进程经 SDK 拉起 claude CLI，"
            "任一环缺失都会在烧完 BASELINE 后才暴露。缺失项："
            + ("、".join(missing) if missing else "见 preflight_report.json 的 agent 段")
            + "。处置：进 NPU 容器并 source 环境脚本（claude/node/三键/网关），"
            "或用 TUNER_CLAUDE_EXE 钉 claude 绝对路径后重跑预检"
        )
        if not inputs.get("anthropic_key_set"):
            detail += "；ANTHROPIC_API_KEY/AUTH_TOKEN 未设置"
        if inputs.get("gateway_reachable") is False:
            detail += (
                f"；网关 {inputs.get('anthropic_base_url') or '(未配置)'} TCP 不可达"
                "（隧道/网关服务未起？）"
            )
        return _blocked("BLOCKED_ENV", inputs, gates, detail)
    if blocking == ["PF-15"]:
        failures = inputs.get("node_connectivity_failures") or []
        pairs = [
            f"{f.get('from')} -> {f.get('to')} ({f.get('host')}): {f.get('error') or '不可达'}"
            for f in failures
            if isinstance(f, dict)
        ]
        detail = (
            "PF-15：多机节点间网络不通，无法进行跨机通信（避免启动阶段超时才失败）。"
            + ("失败链路：" + "；".join(pairs) if pairs else "详见 baseline/preflight_report.json")
            + "。请检查节点间路由、防火墙或容器网络模式（建议 host 网络）后重跑预检"
        )
        return _blocked("BLOCKED_ENV", inputs, gates, detail)
    if blocking == ["PF-17"]:
        root = inputs.get("cannbot_skills_root") or "(未解析到)"
        level = inputs.get("cannbot_resolve_level") or "none"
        install_error = inputs.get("cannbot_install_error")
        detail = (
            "PF-17：cannbot skills 知识载荷缺失——kernel agent 的 CANN 知识检索"
            f"全走它，缺席是静默劣化（run 照走但丢算子调优参考库）。当前解析级别"
            f"{level}，根目录 {root}（判据：目录存在且含 SKILL.md）。"
        )
        if install_error:
            # 预检已试过自动 clone（探针层自愈），失败原因如实点名——
            # 别让人再走一遍注定同样失败的下载
            detail += f"自动安装已尝试且失败：{install_error}；"
        detail += (
            "处置：设置 CANNBOT_SKILLS_DIR 指向知识库（或修好网络后重跑预检"
            "触发再次自动安装）；或用 --skip-domains kernel 跳过 kernel 域"
        )
        return _blocked("BLOCKED_ENV", inputs, gates, detail)
    return _blocked(
        "BLOCKED_ENV", inputs, gates, f"环境预检未通过：{', '.join(blocking)}"
    )


def _freeze_baseline_fields(
    target_dir: Path, rel_path: str, prefix: str, inputs: dict[str, Any]
) -> None:
    """冻结基线（或优化后复测）摘要的存在性、schema 校验与 GPQA 校验键。"""
    doc = _json_or_none(target_dir / "baseline.json")
    inputs[f"{prefix}_present"] = doc is not None
    inputs[f"verified_gpqa_{prefix}"] = False
    if doc is not None:
        errors = schema.validate_baseline(doc, path=rel_path)
        inputs[f"{prefix}_schema_ok"] = not errors
        inputs[f"{prefix}_schema_errors"] = [str(e) for e in errors]
        inputs[f"{prefix}_has_bench_lock"] = isinstance(doc.get("bench_lock"), dict)
        inputs[f"verified_gpqa_{prefix}"] = (
            doc.get("baseline_protocol") == "aisbench-subagent/v1"
            and isinstance(doc.get("gpqa"), dict)
        )


def _eval_baseline_gates(inputs: dict[str, Any], *, is_final: bool) -> Decision | None:
    """BASELINE / FINAL_BENCH 出口门禁（BL-1~BL-5；卡被抢占时自环重试）。"""
    prefix = "final_bench" if is_final else "baseline"
    phase = FINAL_BENCH if is_final else BASELINE
    completed = inputs.get("completed_kinds", ())
    gates = {
        "BL-1": bool(inputs.get("service_healthy"))
        and bool(inputs.get("serve_pid_present")),
        "BL-2": bool(inputs.get(f"verified_gpqa_{prefix}")) and "baseline.aisbench_gpqa" in completed,
        "BL-3": "baseline.aisbench_perf" in completed,
        "BL-4": bool(inputs.get(f"{prefix}_schema_ok") and inputs.get(f"{prefix}_has_bench_lock")),
        "BL-5": bool(inputs.get("service_lease_registered")),
    }
    if all(gates.values()):
        if is_final:
            return _decision(CLOSE, ExitReason.FINAL_BENCH_READY, gates, inputs)
        target = inputs.get("domain_next_phase", DOMAIN_KERNEL)
        return _decision(target or CLOSE, ExitReason.BASELINE_READY, gates, inputs)

    # resume 收账后 close 流程已释放服务，BL-1/5 在此形态恒 false 是正形；
    # 测量已完成且产物在盘，按产物门关账。
    artifact_gates = {"BL-2": gates["BL-2"], "BL-3": gates["BL-3"], "BL-4": gates["BL-4"]}
    if all(artifact_gates.values()) and inputs.get(f"{prefix}_present"):
        if is_final:
            return _decision(CLOSE, ExitReason.FINAL_BENCH_READY, gates, inputs)
        target = inputs.get("domain_next_phase", DOMAIN_KERNEL)
        return _decision(target or CLOSE, ExitReason.BASELINE_READY, gates, inputs)

    # 卡被抢占：本阶段内换卡重试（≤2 次）
    if inputs.get("service_preempted"):
        if int(inputs.get("baseline_retry_count") or 0) < MAX_RETRY:
            return _decision(phase, ExitReason.PREEMPTED_RETRY, gates, inputs)
        return _blocked(
            "BLOCKED_SERVICE_PREEMPTED", inputs, gates, "换卡重试次数已达上限"
        )
    if not gates["BL-1"]:
        return None  # 服务仍在启动中（轮询 /v1/models）

    # 性能和 GPQA 分步执行，缺产物时等待基线摘要。
    # 以 baseline.json 是否已组装为"本阶段工作已结束"的标志——它是最后一步。
    # 确定性失败由协调器的失败计数与空转计数兜住，不会无声空转。
    if not inputs.get(f"{prefix}_present"):
        return None

    failed = [k for k, v in gates.items() if not v]
    if "BL-4" in failed:
        return _blocked(
            "BLOCKED_BASELINE_ARTIFACT",
            inputs,
            gates,
            _with_field_errors(
                f"{prefix}/baseline.json 字段校验未通过", inputs, f"{prefix}_schema_errors"
            ),
        )
    return _blocked(
        "BLOCKED_SERVICE",
        inputs,
        gates,
        f"基线未就绪：{', '.join(failed)}",
    )


def _baseline(inputs: dict[str, Any]) -> Decision | None:
    """BASELINE → KERNEL：BL-1~BL-5；卡被抢占时自环重试。"""
    return _eval_baseline_gates(inputs, is_final=False)


def _final_bench(inputs: dict[str, Any]) -> Decision | None:
    """FINAL_BENCH → CLOSE：BL-1~BL-5；卡被抢占时自环重试。"""
    return _eval_baseline_gates(inputs, is_final=True)


def _profile(inputs: dict[str, Any]) -> Decision:
    """Resume a PROFILE checkpoint without collecting or parsing data.

    出：进域链入口相位（量化前置后链首是 quant；``entry_domain_phase`` 由协调器
    按注册面算好冻进来，缺省回 kernel 保持老 run 行为）。
    """
    entry = str(inputs.get("entry_domain_phase") or DOMAIN_KERNEL)
    return _decision(entry, ExitReason.PROFILE_RETIRED, {}, inputs)


def phase_work_pending(inputs: dict[str, Any], required_kinds: tuple[str, ...]) -> bool:
    """入：``inputs`` 冻结输入、``required_kinds`` 本阶段必经的任务类型。
    出：是否仍有必经任务未执行。

    供各阶段区分"该步尚未执行"与"执行过但产物缺失"。前者应停留等下一 tick，
    后者才是故障——缺这个区分会造成死锁：产物由某任务写出，而缺该产物的门禁在
    该任务被调度前就判了终态阻塞。
    """
    done = set(inputs.get("completed_kinds") or [])
    return any(kind not in done for kind in required_kinds)


def _domain_phase(inputs: dict[str, Any]) -> Decision | None:
    """域相位族（DOMAIN_QUANT / DOMAIN_KERNEL / DOMAIN_HYPERPARAM）：子状态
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
    DOMAIN_QUANT: _domain_phase,
    DOMAIN_KERNEL: _domain_phase,
    DOMAIN_HYPERPARAM: _domain_phase,
    FINAL_BENCH: _final_bench,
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
