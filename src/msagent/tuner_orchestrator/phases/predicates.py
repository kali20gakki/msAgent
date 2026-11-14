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

from msagent.tuner_orchestrator.phases import domain_machine as dm
from msagent.tuner_orchestrator.phases import op_machine as om
from msagent.tuner_orchestrator.phases.model import (
    BASELINE,
    BLOCKED,
    BLOCKED_REASONS,
    CLOSE,
    DECIDE,
    DOMAIN_HYPERPARAM,
    DOMAIN_QUANT,
    DOMAIN_SERVING,
    E2E_VALIDATE,
    E_PRIME_REPROFILE,
    F_DISTILL,
    G_PLAN,
    INIT,
    OPERATOR_TUNING,
    PREFLIGHT,
    PROFILE,
    REDEPLOY,
    ROLLBACK,
    Decision,
    ExitReason,
    inner_of,
    outer_of,
)
from msagent.tuner_orchestrator.state import codeid
from msagent.tuner_orchestrator.state import schema
from msagent.tuner_orchestrator.state.bench_lock import build_bench_lock

__all__ = [
    "decide_next_phase",
    "freeze_predicate_inputs",
    "readmission_ban_reason",
]

# AT-4 准入禁令的两类豁免拒因：env_or_build 拒的是
# 现场（环境/工程），修好后该候选该能复活（reject_detail 尾行是
# 复活判断素材）；below_threshold 是 2a 杠下不丢档——「测过不达杠」非
# 判死，可能是基线失真的误杀，读数与 patch 随档案
# reject_facts 留，基线重建/占比变化/新 shape 即新证据。**单源定义**：
# freeze 面（批量算 banned 列表）与 attribution.select 任务（提案期拦
# 禁选算子）都消费它，两处口径永不漂移。
READMISSION_EXEMPT_REASONS: tuple[str, ...] = (
    ExitReason.REJECT_ENV_OR_BUILD,
    ExitReason.REJECT_BELOW_THRESHOLD,
)


def readmission_ban_reason(run_dir: Path, op: str) -> str | None:
    """入：``run_dir`` 与算子名。出：AT-4 准入禁令对该算子生效的拒因；无禁
    为 ``None``（不在 run 级档案、或拒因在豁免列）。

    拒证读 ``state/rejected_ops.json`` 累积档案——池条目的拒因会被 agent
    重新归因的整池重写覆盖、历史轮留档又是拒绝前的 selected 形态，都拿不
    到跨轮拒证，故档案由结转单点累积（_carry_candidates_forward 唯一写、
    本函数唯一读）。
    """
    archive = _json_or_none(run_dir / "state" / "rejected_ops.json") or {}
    entry = archive.get(op)
    if not isinstance(entry, dict):
        return None
    reason = str(entry.get("reason") or "")
    if reason and reason not in READMISSION_EXEMPT_REASONS:
        return reason
    return None

# 采集窗口硬校验（现网口径）
PROFILE_WINDOW_MIN_S = 30
PROFILE_WINDOW_MAX_S = 120
PROFILE_WINDOW_HARD_CAP_S = 300
MIN_PERF_ROUNDS = 3
MIN_PROFILE_LOADS = 2
MAX_RETRY = 2

# profiling 的三个关键交付件
PROFILE_DELIVERABLES = ("trace_view.json", "op_statistic.csv", "kernel_details.csv")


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
    ``approval_satisfied``（审批状态）、``bench_lock_match``（口径比对结果）、
    ``verdict_action``（判定脚本输出）、``critic_verdict``（审查结论）。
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
        # 采集能力只能在服务启动时指定，故在预检阶段就要知道它开没开（PF-6）
        command = resolved.get("serve_command")
        inputs["profiler_enabled"] = isinstance(command, list) and any(
            str(item) == "--profiler-config" for item in command
        )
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

    # 服务登记（BL-5）：进程、端口与卡的占用记录，由 service.start 落盘
    lease = _json_or_none(baseline_dir / "service_lease.json")
    inputs["service_lease_registered"] = bool(lease and lease.get("pid"))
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
    inputs["serve_pid_present"] = _nonempty(baseline_dir / "serve.pid")
    perf_dir = baseline_dir / "e2e" / "perf"
    inputs["baseline_perf_rounds"] = (
        len(list(perf_dir.glob("*.json"))) if perf_dir.is_dir() else 0
    )
    acc_dir = baseline_dir / "e2e" / "accuracy"
    inputs["baseline_golden_present"] = acc_dir.is_dir() and any(acc_dir.glob("*.json"))

    # --- PROFILE ---
    profiling_dir = round_dir / "profiling"
    loads: dict[str, bool] = {}
    if profiling_dir.is_dir():
        # 交付件要求按负载类型区分：prefill 型不产算子级统计（实测窗口
        # 70s 与 200s 均如此，非数据量不足），只要求时间线级产物。类型依据取自
        # 采集计划里的输入输出长度，而非目录名——后者由用户自由命名。
        from msagent.tuner_orchestrator.executors.profiling import (
            plan_load_lengths,
            required_deliverables,
        )

        load_lengths = plan_load_lengths(run_dir, round_no)
        for load_dir in sorted(p for p in profiling_dir.iterdir() if p.is_dir()):
            in_len, out_len = load_lengths.get(load_dir.name, (None, None))
            required = required_deliverables(
                load_dir.name, input_len=in_len, output_len=out_len
            )
            # 交付件可能位于 <load>/<ascend_pt>/ASCEND_PROFILER_OUTPUT/
            outputs = list(load_dir.rglob("ASCEND_PROFILER_OUTPUT"))
            ok = bool(outputs) and all(
                _nonempty(outputs[0] / name) for name in required
            )
            loads[load_dir.name] = ok
    inputs["profile_loads"] = loads
    inputs["profile_loads_ok"] = sum(1 for ok in loads.values() if ok)
    manifest = _json_or_none(round_dir / "profile_manifest.json")
    inputs["profile_manifest_present"] = manifest is not None
    if manifest:
        inputs["profile_window_seconds"] = manifest.get("window_seconds")
        inputs["profile_code_state_matches"] = manifest.get("code_state_matches")

    # --- hotspots（归因候选档：G 派生建池与选中，机器门 AT-1..AT-7 读它）---
    hotspots = _json_or_none(round_dir / "hotspots.json")
    inputs["hotspots_present"] = hotspots is not None
    if hotspots is not None:
        errors, _ = schema.validate_hotspots(
            hotspots, path=f"round-{round_no}/hotspots.json"
        )
        inputs["hotspots_schema_ok"] = not errors
        inputs["hotspots_schema_errors"] = [str(e) for e in errors]
        candidates = hotspots.get("candidates") or []
        inputs["candidates_total"] = len(candidates)
        inputs["candidates_selected"] = [
            c.get("op") for c in candidates if c.get("status") == "selected"
        ]
        inputs["candidates_pending"] = sum(
            1 for c in candidates if c.get("status") == "pending"
        )
        inputs["candidates_blocked_or_exhausted"] = sum(
            1
            for c in candidates
            # qualified_pending_review（① 保底回桌）同样非活：候选在 E2E 终审、
            # 不在本轮可选池——归入此计数，判定库才分得清「池里还有活候选」与
            # 「候选移去终审后池已空」（后者该走 CANDIDATES_EXHAUSTED 而非
            # 空转等一个不会回来的 selected）
            if c.get("status")
            in (
                "blocked",
                "exhausted",
                "qualified_pending_review",
                # 2a 杠下不丢档：under_threshold（杠下降级）同样非活——复活走
                # 归因重新提名（新条目或重选，AT-4 豁免放行），不是把降级条目
                # 当活候选空等；池全杠下照样走 CANDIDATES_EXHAUSTED
                "under_threshold",
            )
        )
        selected = next((c for c in candidates if c.get("status") == "selected"), None)
        if selected:
            inputs["selected_has_source_path"] = bool(selected.get("source_path"))
            inputs["selected_shapes_count"] = len(selected.get("shapes_topn") or [])
            inputs["selected_source"] = selected.get("source")
            # ② grant 停点的 CANN 标记面之一：排序阶段给 CANN 内置候选的
            # needs_external_source 软标记（skill 第 3 步），与 source=cann 词表
            # 值在判定侧互为备份——会话漏写标记不丢停点
            inputs["selected_needs_external_source"] = bool(
                selected.get("needs_external_source")
            )
        inputs["non_operator_bottleneck"] = bool(hotspots.get("non_operator"))
        # 真人回灌面（② grant 停点）：对话授权/拒绝须立即落盘进本轮
        # hotspots.json 的 cann_clone_grant（granted/时间/原话摘要）——记录
        # 在场＝已授权。此处只认**本轮**文件：freeze 读的就是当前轮
        # hotspots.json，先前轮落的 grant 不会出现在这里——跨轮不再问实际
        # 靠的是 source_path 持久化（克隆落盘后 AT-5 放行、不再进 cann_pending
        # 判定），不是旧轮 grant 被本处读到
        inputs["cann_clone_grant"] = hotspots.get("cann_clone_grant")
        if inputs["candidates_selected"]:
            # ③ 准入禁令：正式阶段上一轮 rejected 的算子不得
            # 作为下一轮 selected。拒证读 run 级累积档案 state/rejected_ops.json
            # ——池条目的拒因会被 agent 重新归因的整池重写覆盖、历史轮留档又是
            # 拒绝前的 selected 形态，都拿不到跨轮拒证，故档案由结转单点累积
            # （_carry_candidates_forward 唯一写、readmission_ban_reason 唯一
            # 读——本处与 attribution.select 提案门共用它，豁免口径单源）。
            # 豁免两类拒因可复活（口径见 READMISSION_EXEMPT_REASONS 注记）。
            # 弧内 attempt 在 op_machine 层自环、不经 AT 门，天然不在禁令面内
            banned = [
                op
                for op in inputs["candidates_selected"]
                if readmission_ban_reason(run_dir, op)
            ]
            inputs["readmission_banned"] = banned
            inputs["readmission_ok"] = not (
                banned and inputs.get("readmission_ban_enabled", True)
            )

    # --- OPERATOR_TUNING / REDEPLOY ---
    # 两阶段仍由 AI 会话执行（P1 分期接入），其结论经两份交接回传产物进入判定。
    # 此前 OT 与 RD 两组门禁的输入没有任何产出方：`op_converged` 恒假使调优阶段
    # 永远停在"子状态机仍在迭代"，`effective_verified`/`effective_state_present`
    # 恒假使回灌阶段永远过不去——交接出去的 run 回不来。
    tuning_dir = round_dir / "tuning"
    inputs["redeploy_log_present"] = _nonempty(round_dir / "redeploy.log")

    tuning_result = _json_or_none(tuning_dir / "tuning_result.json")
    # 写通道守卫：present＝「调优结论已提交」，交卷＝写盘＋登记。直写盘
    # 当交卷（last_message「结论落盘」、
    # intents 无 SUBMIT_RESULT）＝本守卫要挡的形态。登记维度＝协调器注入的
    # ``op_tuning_result_registered``（predicates 纯函数无 store；事件流两面认读
    # 见 coordinator._tuning_result_registered——SUBMIT_RESULT 申报 ∪ 人工
    # 接受）。未登记在盘＝present False→「仍在迭代」→:429 反馈环调起教
    # SUBMIT_RESULT（教完登记自愈），不 BLOCKED 不死锁。
    # 文件面分支（:309- 以下 schema 预检与申报键落档）不设登记维度：
    # channel 预检/收口校验的语义是「你写的这份对不对」，读盘即正确
    inputs["tuning_result_present"] = tuning_result is not None and bool(
        (extra or {}).get("op_tuning_result_registered")
    )
    if tuning_result is not None:
        errors, _ = schema.validate_tuning_result(
            tuning_result,
            path=f"round-{round_no}/tuning/tuning_result.json",
            round_no=round_no,
        )
        inputs["tuning_result_schema_ok"] = not errors
        inputs["tuning_result_schema_errors"] = [str(e) for e in errors]
        if not errors:
            inputs["op_converged"] = bool(tuning_result.get("converged"))
            inputs["op_build_failed"] = bool(tuning_result.get("build_failed"))
            inputs["op_precision_pass"] = bool(tuning_result.get("precision_pass"))
            # agent 在 tuning_result 里
            # 自写 critic_verdict="approve" 单方面顶过 OT-8——该门自建成起读的
            # 就是这里的申报值（「两阶段由 AI 会话执行、结论经交接回传产物进
            # 判定」的遗存），critic.json 键控版从未接到阶段级门上（不在
            # _OP_PLANNER_KEYS 白名单；present 别名在、verdict 不在＝漏接线，
            # 非有意断开）。17 裁「判据面归一、档案面保留」：判定键
            # critic_verdict 只认审查器落盘版（白名单并入的键控版）；申报值改落
            # declared_ 前缀键留档——predicate_inputs 全量落盘，审计面「agent
            # 申报 vs 机器审」两面如实可对。schema 仍照收 critic_verdict 字段
            # （产物九字段契约不动、留档面保留），只是不再顶门
            inputs["declared_critic_verdict"] = tuning_result.get("critic_verdict")
            # OT-7 净收益门已裁撤（值不值得保留由 agent 在停止准则里
            # 自判，机器不复核收益**大小区间**）：门槛三键（op_gain_threshold_pct/
            # op_gain_threshold_missing/op_gain_above_threshold）整键退役、判定
            # 不再因配置缺失 BLOCKED。op_speedup_pct 记入 predicate_inputs 落档
            # （审计事实）且供正负号路由判 ≤0（skill L0：净≤0 不合入
            # 不回灌——大小区间仍不复核）；产物九字段契约里的 gain_threshold_pct
            # 照收（档案对账用），判定不吃它
            inputs["op_speedup_pct"] = float(
                tuning_result.get("op_speedup_pct") or 0.0
            )
            # comparison.md 须真实存在：产物里写了路径不等于文件在
            comparison_rel = str(tuning_result.get("comparison") or "")
            inputs["comparison_present"] = bool(comparison_rel) and _nonempty(
                run_dir / comparison_rel
            )

    redeploy_result = _json_or_none(round_dir / "redeploy_result.json")
    inputs["redeploy_result_present"] = redeploy_result is not None
    if redeploy_result is not None:
        errors, _ = schema.validate_redeploy_result(
            redeploy_result,
            path=f"round-{round_no}/redeploy_result.json",
            round_no=round_no,
        )
        inputs["redeploy_result_schema_ok"] = not errors
        inputs["redeploy_result_schema_errors"] = [str(e) for e in errors]
        if not errors:
            inputs["redeploy_applied"] = bool(redeploy_result.get("applied"))
            inputs["effective_verified"] = bool(
                redeploy_result.get("effective_verified")
            )

    effective = _json_or_none(run_dir / "state" / "effective_state.json")
    inputs["effective_state_present"] = effective is not None
    if effective:
        inputs["effective_round"] = effective.get("round_no")

    # --- E2E_VALIDATE / DECIDE ---
    round_json = _json_or_none(round_dir / f"round-{round_no}.json")
    inputs["round_json_present"] = round_json is not None
    if round_json is not None:
        errors, _ = schema.validate_round(
            round_json,
            path=f"round-{round_no}/round-{round_no}.json",
            round_no=round_no,
        )
        inputs["round_schema_ok"] = not errors
        inputs["round_schema_errors"] = [str(e) for e in errors]
        # 【第五案接线·EV-5 加严】轮摘要的 producer 新鲜度与 schema 同格冻结
        # （strict：件缺席则键不落，门读 bool 缺省 False）。判据单源＝codeid.
        # producer_matches_current——decision.collect 的 stale_producer_rounds
        # 同款。此前 EV-5 只查在场×schema，而 DECIDE 消费面查 producer 戳：一个
        # 产物两套新鲜度契约，装机续行时 aggregate/golden/projection 新界重派而
        # round_summary 派发格被同 tick 迁移跳过，旧戳轮摘要直通 DECIDE 才被拦
        # （BLOCKED_ROUND_ARTIFACT，resume24 实锤）。加严后失配轮在装配面就
        # 停下（EV-5 关、阶段不迁移），规划器重派 report.round_summary 同轮重写
        # 新戳自愈
        inputs["round_json_current_producer"] = codeid.producer_matches_current(
            round_json
        )
        e2e = round_json.get("e2e") or {}
        inputs["round_comparable"] = e2e.get("comparable", True)
        inputs["round_action"] = round_json.get("action")

    # DECIDE 的路由依据。``decide.evaluate`` 把判定写进 ``state/verdict-N.json``，
    # 此处读出——**它此前没有任何产出方**：谓词读 ``verdict_action``，而契约测试的
    # 豁免清单把它声明成"协调器注入"，协调器却从未注入过。于是 DE-1 恒假、
    # ``_decide`` 恒返回 None，**DECIDE 永远路由不出去，run 会停在那里**。
    # 与 P1 查出的"OT/RD 交接永远回不来"同形，也同样藏在那份手工维护的豁免清单后面。
    #
    # 放在 freeze 而非协调器注入：它是产物，而产物推出的事实一律在此读取，这样
    # ``tuner replay`` 能离线复算这次路由。两个键已从豁免清单移出，自此受契约测试覆盖。
    verdict = _json_or_none(run_dir / "state" / f"verdict-{round_no}.json")
    inputs["verdict_present"] = verdict is not None
    if verdict is not None:
        inputs["verdict_action"] = verdict.get("action")
        inputs["verdict_directive"] = (verdict.get("round_directive") or {}).get(
            "directive"
        )
        # 阻塞原因由判定给出（如环境连续不可比给 BLOCKED_ENV）；缺省由消费方兜底
        inputs["verdict_blocked_reason"] = (verdict.get("derived_state") or {}).get(
            "blocked_reason"
        )
        # 判定自己的说明优先于谓词的泛化措辞——它知道是哪一条触发的
        inputs["verdict_reason"] = verdict.get("reason")
    round_perf = round_dir / "e2e" / "perf"
    inputs["round_perf_rounds"] = (
        len(list(round_perf.glob("*.json"))) if round_perf.is_dir() else 0
    )
    inputs["projection_report_present"] = _nonempty(round_dir / "projection_report.md")

    # ROLLBACK 的复验结论。与 verdict-N 同形的历史：谓词读 rollback_executed /
    # rollback_verified / rollback_done，而此前**没有任何产出方**——契约测试把
    # 前两者记在"已知缺口"清单（声明成"协调器注入"而协调器从未注入），ROLLBACK
    # 阶段成功回退一样走不出去（RB 门恒假停摆），DECIDE 回来后 rollback_done
    # 恒假又弹回 ROLLBACK 成环。现在 rollback.execute 把结论落
    # state/rollback-N.json，此处读出。放在 freeze 而非协调器注入：它是产物，
    # ``tuner replay`` 能离线复算这次路由；三个键自此受契约测试覆盖。
    rb_state = _json_or_none(run_dir / "state" / f"rollback-{round_no}.json")
    inputs["rollback_state_present"] = rb_state is not None
    if rb_state is not None:
        executed = bool(rb_state.get("executed"))
        inputs["rollback_executed"] = executed
        inputs["rollback_verified"] = bool(rb_state.get("verified"))
        # DECIDE 的路由依据：回退执行过即算 done——它要区分的是"还没回退"与
        # "回退过了"（后者按 verdict 路由，不再弹回 ROLLBACK）；复验结论由 RB-2
        # 单独表达。若把 done 定义成"verified"，复验不可得的轮会永远在
        # ROLLBACK ↔ DECIDE 之间弹环
        inputs["rollback_done"] = executed
        unavailable = bool(rb_state.get("verify_unavailable"))
        inputs["rollback_unavailable"] = unavailable
        if unavailable:
            inputs["rollback_unavailable_note"] = str(
                rb_state.get("unavailable_note") or ""
            )

    # keep 物化结论。与 rollback-N 同形：产出方是 keep.execute 落的
    # state/kept-N.json，DECIDE 迁移门据此等树转正完成（账面 keep 而树还挂着
    # 未提交改动的形态不放进下一轮或终局）。放在 freeze 而非协调器注入——同
    # 上，replay 可离线复算
    kept_state = _json_or_none(run_dir / "state" / f"kept-{round_no}.json")
    inputs["keep_state_present"] = kept_state is not None
    if kept_state is not None:
        inputs["keep_materialized"] = bool(kept_state.get("executed"))

    # EV-2 本轮 golden 复测产物。与基线侧同构：精度底座要前后两轮对比才有意义，
    # 只有基线一侧无法判定精度是否保持。
    round_acc = round_dir / "e2e" / "accuracy"
    inputs["round_golden_present"] = round_acc.is_dir() and any(
        round_acc.glob("*.json")
    )

    # EV-1 度量口径一致性：本轮复测的 bench_lock 须与基线锁定的一致，否则两轮
    # 数字不可比，收益无从计算。这是整个判定可比性的根基，故在此逐字段比对而非
    # 依赖外部注入——此前该输入无产出方，EV-1 恒假。
    #
    # 轮侧锁的取值：先读已落盘的 round-N.json（重放/复算时的既成事实）；
    # 轮文件缺席时**从同一份 resolved 现算**——round-N.json 由 report.round_summary
    # 写出，每个全新轮的首个摘要规划 tick 它必然不存在，而摘要落盘的锁正是从这份
    # resolved 构造的（state.bench_lock 同源），故此刻比出的结论与落盘后比同值。
    # 没有这一步时轮文件缺席 → 比对返回 None（尚不可判）→ 下游把 None 塌成
    # False，EV-1 幽灵烙进每个新轮的 comparable=false（旧摘要
    # 换新码重产后 EV-1 理由消失＝幽灵性质坐实）。resolved 也缺席才留 None——
    # 那才是真的"没比过"，由消费面按 unknown 记录，不判不可比。
    if not isinstance(round_json, dict) and isinstance(resolved, dict):
        fallback_lock = build_bench_lock(resolved)
        if fallback_lock:
            round_json = {"bench_lock": fallback_lock}
    match, mismatched = _bench_lock_diff(baseline, round_json)
    inputs["bench_lock_match"] = match
    inputs["bench_lock_mismatches"] = mismatched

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
    """PREFLIGHT → BASELINE / F_DISTILL（旁路）：PF-1~PF-5 或 PF-V1。"""
    # 旁路：用户提供现成 ascend_pt 交付件
    if inputs.get("external_deliverable_validated"):
        return _decision(
            F_DISTILL,
            ExitReason.EXTERNAL_DELIVERABLE_OK,
            {"PF-V1": True},
            inputs,
            detail="外部 profiling 交付件校验通过；本 run 无基线与同口径复验能力",
        )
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
        # PF-6 仅对将执行采集的 run 生效。采集能力只能在服务启动时指定，而基线与
        # 采集复用同一实例；若此刻放行，流程会在基线测完、服务已运行数分钟后才在
        # 起采那一刻失败。不采集的 run（operator_only 或走旁路）不受此约束。
        "PF-6": bool(inputs.get("profiler_enabled")) or not _profiling_required(inputs),
        # PF-7 AISBench 环境可用。基准测试贯穿基线与各轮复测，环境不可用则整个
        # 度量无从进行，故在预检拦住而非等到跑基准时才发现。
        "PF-7": bool(inputs.get("aisbench_env_ok")),
        # PF-8 golden 数据集就绪。精度底座是 BL-2 的硬要求，缺它基线阶段必然不过；
        # 在此拦住可省去一次数分钟的服务启动。不做精度判定的模式不受此约束。
        "PF-8": bool(inputs.get("dataset_present")) or not _golden_required(inputs),
        # PF-9 存在带 torch_npu 的解释器。采集数据须离线解析，而控制面自身的解释器
        # 在隔离环境里通常不带 torch_npu；不预先探明就要等采集跑完数分钟才在解析
        # 那一步失败。不采集的 run 不受此约束。
        "PF-9": bool(inputs.get("torch_npu_available"))
        or not _profiling_required(inputs),
    }
    if all(gates.values()):
        return _decision(BASELINE, ExitReason.ENV_READY, gates, inputs)
    failed = [k for k, v in gates.items() if not v]
    if failed == ["PF-9"]:
        probed = inputs.get("torch_npu_probed") or []
        return _blocked(
            "BLOCKED_ENV",
            inputs,
            gates,
            "PF-9：未找到带 torch_npu 的解释器，采集数据将无法离线解析。"
            f"已探测：{'、'.join(str(p) for p in probed) or '无候选'}。"
            "请在 e2e_config 以 torch_npu_python 指定（通常即运行 vllm 的那个解释器）",
        )
    if failed == ["PF-8"]:
        return _blocked(
            "BLOCKED_MISSING_INPUT",
            inputs,
            gates,
            "PF-8：本 run 需做精度判定，但未提供 golden 问答数据集。缺精度底座时"
            "基线阶段的 BL-2 必然不过，故在此拦住；请以 --dataset 指定问答 jsonl "
            "后重新开始",
        )
    if failed == ["PF-7"]:
        return _blocked(
            "BLOCKED_ENV",
            inputs,
            gates,
            "PF-7：AISBench 环境不可用，基线与各轮复测都无从进行；"
            "详见 state/preflight.log",
        )
    if failed == ["PF-6"]:
        return _blocked(
            "BLOCKED_ENV",
            inputs,
            gates,
            "PF-6：本 run 需执行采集，但服务启动命令未带 --profiler-config。"
            "采集能力只能在启动时指定，请在 e2e_config.yaml 置 "
            "with_profiler_config: true 后重新开始",
        )
    return _blocked(
        "BLOCKED_ENV", inputs, gates, f"环境预检未通过：{', '.join(failed)}"
    )


def _golden_required(inputs: dict[str, Any]) -> bool:
    """入：``inputs`` 冻结输入。出：本 run 是否需要精度底座。

    ``analysis_only`` 只输出分析报告、不改代码，故无需精度比对；其余模式都要以
    golden 底座判定优化前后精度是否保持。
    """
    return inputs.get("intent_mode") != "analysis_only"


def _profiling_required(inputs: dict[str, Any]) -> bool:
    """入：``inputs`` 冻结输入。出：本 run 是否会执行采集阶段。

    ``operator_only`` 模式从算子调优入，跳过基线与采集；走外部交付件旁路时同样
    不采集。其余情形（``full_loop`` 与 ``analysis_only``）都需要采集。
    """
    if inputs.get("intent_mode") == "operator_only":
        return False
    return not inputs.get("external_deliverable_validated")


def _baseline(inputs: dict[str, Any]) -> Decision | None:
    """BASELINE → PROFILE：BL-1~BL-5；卡被抢占时自环重试。"""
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
        return _decision(PROFILE, ExitReason.BASELINE_READY, gates, inputs)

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


def _profile_decide(
    inputs: dict[str, Any], *, phase: str, ready_target: str
) -> Decision | None:
    """画像采集收口判定（PR-1~PR-5；交付件缺失时自环重采）。

    ``phase``＝当前相位（自环重采的目标）、``ready_target``＝采集完成后的
    迁移目标。两个调用形态共用本判定：PRELUDE 首采（PROFILE→E′，进 KERNEL
    后由 E′ 入口重测判放行）与 KERNEL 重测（E′→F）。
    """
    window = inputs.get("profile_window_seconds")
    window_ok = (
        window is not None
        and PROFILE_WINDOW_MIN_S <= float(window) <= PROFILE_WINDOW_MAX_S
    )
    gates = {
        # PR-1 窗口与请求数硬校验（>300s 一律拒绝）
        "PR-1": window_ok and bool(inputs.get("profile_num_prompts_ok", True)),
        "PR-2": int(inputs.get("profile_loads_ok") or 0) >= MIN_PROFILE_LOADS,
        "PR-3": bool(inputs.get("profile_loads"))
        and all(inputs["profile_loads"].values()),
        "PR-4": bool(inputs.get("profile_manifest_present")),
        "PR-5": bool(inputs.get("profile_code_state_matches")),
    }
    if window is not None and float(window) > PROFILE_WINDOW_HARD_CAP_S:
        return _blocked(
            "BLOCKED_PROFILE_PLAN",
            inputs,
            gates,
            f"采集窗口 {window}s 超过硬上限 {PROFILE_WINDOW_HARD_CAP_S}s",
        )
    if all(gates.values()):
        return _decision(ready_target, ExitReason.PROFILE_READY, gates, inputs)
    if not gates["PR-2"] or not gates["PR-3"]:
        if int(inputs.get("profile_retry_count") or 0) < MAX_RETRY:
            return _decision(phase, ExitReason.RECOLLECT, gates, inputs)
        return _blocked("BLOCKED_PROFILE", inputs, gates, "同口径重采次数已达上限")
    failed = [k for k, v in gates.items() if not v]
    # 清单缺失与代码态不匹配要分开说：前者是采集收口未完成（validate 尚未写出
    # 清单，或写入失败），后者是采集期间代码变了、数据对应哪份实现已无法确定。
    # 两者处置完全不同，混在"采集未就绪"里看不出该查什么。
    if not inputs.get("profile_manifest_present"):
        # 校验任务尚未执行 → 本阶段工作未完成，停留等下一 tick 把它排上。
        # 清单由 profile.validate 写出，若在它被调度前就判终态阻塞，便成死锁：
        # 清单缺失 → 阻塞 → validate 永不执行 → 清单永不出现。
        if "profile.validate" not in (inputs.get("completed_kinds") or []):
            return None
        return _blocked(
            "BLOCKED_PROFILE",
            inputs,
            gates,
            "PR-4：采集校验已执行，但采集口径清单 profile_manifest.json 仍缺失——"
            "写入失败（磁盘或权限问题），见该轮 profiling 目录与任务错误",
        )
    if not gates["PR-5"]:
        return _blocked(
            "BLOCKED_PROFILE",
            inputs,
            gates,
            "PR-5：采集所对应的代码态与生效态记录不一致——采集期间代码发生变更，"
            "采到的数据对应哪一份实现已无法确定，须重新采集",
        )
    return _blocked(
        "BLOCKED_PROFILE", inputs, gates, f"采集未就绪：{', '.join(failed)}"
    )


def _profile(inputs: dict[str, Any]) -> Decision | None:
    """PROFILE → E_PRIME_REPROFILE：PR-1~PR-5；交付件缺失时自环重采。

    首采完成即 PRELUDE 出口；KERNEL 入口的 E′ 会再过一遍同样的门——
    画像刚完成且代码态未变时门直接放行（不重复采集）。
    """
    return _profile_decide(inputs, phase=PROFILE, ready_target=E_PRIME_REPROFILE)


def _e_prime_reprofile(inputs: dict[str, Any]) -> Decision | None:
    """E_PRIME_REPROFILE → F_DISTILL：PR-1~PR-5；交付件缺失时自环重采。

    重测判据与首采同一套门（同口径才可比）；是否重测由本相位自决——
    前序改动在场或 keep 落地后热点已变时重采，画像仍新鲜时门直接放行。

    KERNEL impl=agent 占位本相位全程驻留（entry/drive/exit 三件边界面——
    见 :mod:`~msagent.tuner_orchestrator.domains.kernel_slot`），判定改读
    :func:`_kernel_agent_decide`（外部 kernel agent 的 result 驱动，而非
    画像交付件）。
    """
    if inputs.get("kernel_impl_agent"):
        return _kernel_agent_decide(inputs)
    return _profile_decide(
        inputs, phase=E_PRIME_REPROFILE, ready_target=F_DISTILL
    )


def _kernel_agent_decide(inputs: dict[str, Any]) -> Decision | None:
    """KERNEL impl=agent：外部 kernel agent 恰一次 result 驱动出口。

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


def _f_distill(inputs: dict[str, Any]) -> Decision | None:
    """F_DISTILL → G_PLAN：蒸馏在 tick 头完成，出口不设门。

    热点蒸馏由本相位 tick 头的维持钩执行（轻量程序档；材料在场而解析不出
    算子级摘要时升全量档＝交 analyst 会话），重蒸、同指纹复用、材料缺席
    三态都是合法收口。共享先验是 G 派生的辅助证据而非前置门：维持失败
    降级不拦出口（G 照走原料），故本谓词无门、恒转 G。
    """
    return _decision(G_PLAN, ExitReason.DISTILLED, {}, inputs)


def _g_plan(inputs: dict[str, Any]) -> Decision | None:
    """G_PLAN → OPERATOR_TUNING / CLOSE / DECIDE / DOMAIN_*：AT-1~AT-7。"""
    # ② grant 停点的判定原料：待取源码的 CANN 候选认双信号
    # ——needs_external_source 软标记（skill 第 3 步排序时标）或 source=cann
    # 词表值，任一即认（会话漏写标记不丢停点）；两源任一即预授权：冻结面
    # tuning.cann_auto_clone，或本轮 hotspots.json 已落盘的 cann_clone_grant
    # （先前轮人工授权落盘的同样直接克隆、不再问）
    cann_pending = not inputs.get("selected_has_source_path") and (
        bool(inputs.get("selected_needs_external_source"))
        or inputs.get("selected_source") == "cann"
    )
    grant_ok = (
        not cann_pending
        or bool(inputs.get("cann_auto_clone"))
        or inputs.get("cann_clone_grant") is not None
    )
    gates = {
        "AT-1": bool(inputs.get("hotspots_present"))
        and bool(inputs.get("hotspots_schema_ok")),
        "AT-2": inputs.get("non_operator_bottleneck") is not None,
        "AT-3": bool(inputs.get("candidates_selected")),
        "AT-4": bool(inputs.get("readmission_ok", True)),
        "AT-5": bool(inputs.get("selected_has_source_path")),
        "AT-6": int(inputs.get("selected_shapes_count") or 0) > 0,
        "AT-7": grant_ok,
    }
    if not gates["AT-1"]:
        return None  # 归因仍在进行

    # 非算子瓶颈 → 输出优化路径建议后结束（原 N 路径）；注册域未走完时先
    # 改道域弧（非算子瓶颈正是域插件的主场——通信/调度/服务配置类优化在
    # 归因侧只能给建议，域弧能真测真采纳）
    if inputs.get("non_operator_bottleneck"):
        handoff = _domain_handoff(
            inputs,
            gates,
            site="瓶颈非算子类：输出通信/调度/Host/内存优化路径建议，"
            "不做源码修改",
        )
        if handoff is not None:
            return handoff
        return _decision(
            CLOSE,
            ExitReason.CLOSE_NON_OPERATOR,
            gates,
            inputs,
            detail="瓶颈非算子类：输出通信/调度/Host/内存优化路径建议，不做源码修改",
        )
    # 候选池耗尽 → 交 DECIDE 走 stop_exhausted
    if int(inputs.get("candidates_pending") or 0) == 0 and not inputs.get(
        "candidates_selected"
    ):
        return _decision(DECIDE, ExitReason.CANDIDATES_EXHAUSTED, gates, inputs)
    # 准入禁令命中：rejected 算子被重选为 selected——转次
    # 候选（本阶段自环），交接文本带命中名单，agent 换选择；env_or_build
    # 拒因在 freeze 侧已剔除。放在 all(gates) 前：禁了的候选不该再看源码面
    if gates["AT-3"] and not gates["AT-4"]:
        return _decision(
            G_PLAN,
            ExitReason.NEXT_CANDIDATE,
            gates,
            inputs,
            detail=(
                "准入禁令：上一轮 rejected 的算子不得作为下一轮 selected"
                f"（命中 {inputs.get('readmission_banned')}）——换候选重新归因"
            ),
        )
    # 授权缺口停泊（② grant 停点）：机器面替代会话自觉——不拦则缺授权的
    # CANN 候选会落进下面「候选不可用」分支被静默跳过烧掉（缺授权撞
    # cann_clone_grant 墙即此形态）。CANN 克隆授权＝全流程唯一确认点
    # （窄义）：只对当前 selected（TOP1）问、只问授权这一件事、无重试
    if gates["AT-3"] and not gates["AT-7"]:
        return _blocked(
            "BLOCKED_CANN_GRANT_MISSING",
            inputs,
            gates,
            detail=(
                "TOP1 是 CANN 内置候选（待取源码、无 source_path）而源码自动克隆"
                "未预授权（resolved.json 的 tuning.cann_auto_clone 非 true）、本轮"
                "hotspots.json 也无 cann_clone_grant 授权记录——停泊等真人。"
                "授权：把决定落盘进本轮 hotspots.json 的 cann_clone_grant"
                "（形态：granted/时间/原话摘要）后 resume --unblock；拒绝："
                "把该候选标 blocked（拒因记录须含「已询问，用户拒绝/克隆失败」"
                "或「预授权克隆失败」字样）、改选下一候选后 resume --unblock"
            ),
        )
    if all(gates.values()):
        return _decision(OPERATOR_TUNING, ExitReason.CANDIDATE_SELECTED, gates, inputs)
    # 候选不可用 → 转次候选（本阶段自环）；待取源码的 CANN 候选例外＝
    # 授权已在手（预授权或已回灌）、源码获取在途，归因仍在进行——等会话
    # 克隆落盘，不当不可用跳掉
    if gates["AT-3"] and not (gates["AT-5"] and gates["AT-6"]):
        if cann_pending:
            return None
        return _decision(G_PLAN, ExitReason.NEXT_CANDIDATE, gates, inputs)
    return None


def _operator_tuning(inputs: dict[str, Any]) -> Decision | None:
    """OPERATOR_TUNING → REDEPLOY / F_DISTILL：正负号路由、OT-6、OT-8。

    OT-7 净收益门已裁撤（值不值得保留由 agent 自判——它看得见自己
    的读数、目标与噪声带；收益申报与读数对不上的夹带归 OT-8 对账兜底）；大小区间
    不复核，净收益 ≤ 0 的收口仍不合入不回灌（skill L0 硬规则，正负号
    路由）。
    """
    gates = {
        "OT-6": bool(inputs.get("comparison_present"))
        and bool(inputs.get("op_precision_pass")),
        "OT-8": inputs.get("critic_verdict") in ("approve", "advise"),
    }
    if inputs.get("op_build_failed"):
        return _decision(
            F_DISTILL,
            ExitReason.REJECT_ENV_OR_BUILD,
            gates,
            inputs,
            detail="编译或工程正确性全集失败，转次候选",
        )
    # 判弃即收口：子状态机终态（ACCEPT/REJECT 无出边、新提案不再
    # 消费——op_machine「终态优先于一切」）之后，converged=false 的「仍在迭代」
    # 是伪状态：迭代客观已无法继续，而 ⑥e 教面要求负收益终局以 declared_negative
    # =true 如实申报（converged 纯工作态，不再顶替申报）。
    # 同一个布尔曾有两张消费面、语义相反：⑥e freeze 旧版把 converged=false
    # 定义为负结果申报（子机器据此判弃），本出口却把它读成仍在迭代——27B
    # round-1 停泊实锤（判弃后相位永不出、三发调起烧满退人工）。调优结论在盘
    # 且 schema 全过时收口不再等 converged=true：
    #   REJECT 终态＝判弃（⑥e 申报或轮次耗尽）——一律转次候选，速度为正也不
    #     回灌：「停止准则命中不构成回灌依据」，converged=true
    #     两门皆真混进 REDEPLOY 的形状在此面一并收口
    #   ACCEPT 终态＝判定已过结论门——converged 检查让位于下方正负号路由
    #     （≤0 防线与两门照旧），converged=false 的如实申报不再堵出口
    _concluded = bool(inputs.get("tuning_result_present")) and bool(
        inputs.get("tuning_result_schema_ok")
    )
    if str(inputs.get("op_state") or "") == om.REJECT and _concluded:
        return _decision(
            F_DISTILL,
            ExitReason.REJECT_DECLARED_NEGATIVE,
            gates,
            inputs,
            detail="本候选已被判弃（子状态机 REJECT 终态、新提案不再消费）——"
            "判弃即收口：记 aborted(candidate) 不合入不回灌，转次候选；"
            "converged 如实申报工作态即可（负结果申报另走 declared_negative），"
            "不再要求 true",
        )
    _accepted_concluded = (
        str(inputs.get("op_state") or "") == om.ACCEPT and _concluded
    )
    # 注：调优结论在盘但 schema 拒收时，op_converged 等键全不落（freeze 的
    # ``if not errors`` 分支），本谓词照走「仍在迭代」——这不是漏：tuning_result
    # 是 agent 产物，schema 错误的正确出口是 handoff 反馈环（交接文本带明细，
    # agent 收到反馈自纠重写），而非 BLOCKED 停给人。曾试过在此判
    # BLOCKED_ROUND_ARTIFACT，被 test_handoff_reports_schema_errors_of_
    # tuning_result 拦下——它钉的正是这条反馈通路
    if not _accepted_concluded and not inputs.get("op_converged"):
        return None  # 子状态机仍在迭代
    # 正负号路由（skill L0 不变式）：净收益 ≤ 0 的收口
    # 不合入、不回灌——转次候选。已裁撤的 OT-7 是收益**大小区间**门槛
    # （值不值得保留 agent 自判），正负号是出口路由、不在裁撤面内；净 ≤ 0 时
    # OT-6/OT-8 即便全过也不得路由 REDEPLOY（反例：旧代码曾
    # reject_exhausted 收口以 converged=true 落盘、两门皆真进了 REDEPLOY，
    # 违背「停止准则命中不构成回灌依据」）。负收益终局的正确申报面是
    # declared_negative=true（⑥e 出口），此分支是机器防线：
    # 终稿忘写申报（converged=true 而净≤0）也不放行
    speedup = float(inputs.get("op_speedup_pct") or 0.0)
    if speedup <= 0:
        # 收口扣押·sign 面：负收益烧候选前先过机器核账
        # （``om.closure_withholds`` 单源）——判卷背书读数无同指纹 perf 章＝
        # 该编辑从未被机器测过、正负号没有测量基础；本轮有未清契约欠账＝
        # 会话欠着机器说过的账没收。任一在场＝不烧：返回 None 停在本阶段
        # （反馈环重调 agent 补账、额度尽停泊报人），绝不把「没测过/没收账」
        # 的负申报当「测过且负」烧进 rejected 桶（反例形态：读数
        # measured_diff_sha256=null＋op.edit 契约拒未清＋ok:true 会话收工，
        # 候选被按「测过」语义误烧）。⑥e 判弃
        # 出口（:968 段）不走此面——负结果诚实申报自带全套机器事实
        if any(path == "sign" for path, _ in om.closure_withholds(inputs)):
            return None
        return _decision(
            F_DISTILL,
            ExitReason.REJECT_NON_POSITIVE,
            gates,
            inputs,
            detail=(
                f"净收益 {speedup}% ≤ 0：不合入不回灌，记 aborted(candidate) "
                "转次候选（负收益终局应以 declared_negative=true 申报）"
            ),
        )
    if all(gates.values()):
        return _decision(REDEPLOY, ExitReason.ACCEPT, gates, inputs)
    if not gates["OT-8"]:
        # critic 否决是唯一的拒（反例：唯一过线的真收益被 critic 拒，档案里
        # 却记 reject_below_threshold——对账时分不清是收益不够还是审查否决，
        # 两种拒的处置完全不同）
        verdict = str(inputs.get("critic_verdict") or "")
        # 保底回桌：redirect＝中间门非终审——critic 打回重审
        # （补证回炉），不是实质否决。redirect 链走到头（子状态机到终态仍没过
        # OT-8）而历史轮有实测达标记录的候选不烧：恢复达标版送 E2E 复测终审。
        # verdict=reject/超时是实质否决、不保底照旧转次候选——保底只认「证据还
        # 没凑齐但收益真实在过」的形态，否决过的重测是浪费 E2E 预算。净收益
        # 检查在本分支之前（定案「非负收益」）：净≤0 的收口不属保底面。
        # 触发面两路：键控版 redirect＝同窗形态（critic
        # 刚打回、edit_round 未翻即收口）；翻轮后收口形态（critic.json 现行版是
        # 旧轮 redirect、edit_round 键控缺席的反例形态）下键控
        # 版不在键——保底若只认键控版就把「redirect 链走到头＋历史达标」弃了，
        # 寄生在门的输入键上是窄实现。扩面吃非键控历史事实键 critic_latest_verdict
        # （critic.json 现行版 verdict、freeze_op_inputs 始终落、经白名单并入）：
        # 保底初衷本就是历史累计语义、「redirect 历史在案跨轮有效」与
        # 豁免门认旧章同一家族判例。门不扩——OT-8 仍只认键控版（现轮独立
        # 审查）；扩面下游由 E2E 终审背书/证伪兜底。现行版 reject 不保底：
        # 「历史 redirect」不救济「实质否决」
        redirect_in_record = verdict == "redirect" or str(
            inputs.get("critic_latest_verdict") or ""
        ) == "redirect"
        if redirect_in_record:
            qualified = om.qualified_round(inputs.get("op_iteration_state"))
            if qualified is not None:
                return _decision(
                    REDEPLOY,
                    ExitReason.ESCORT_FINAL_REVIEW,
                    gates,
                    inputs,
                    detail=(
                        f"redirect 链走到头而轮 {qualified['round']} 实测达标"
                        f"（speedup {qualified['speedup_pct']}%）——曾达标待裁，"
                        "恢复达标版送 E2E 复测终审"
                    ),
                )
        # 收口扣押·critic 面：审查否决是唯一的拒，但「拒」的前提
        # 是审面真的开过、被审的东西真的测过、会话欠的账真的清了
        # （``om.closure_withholds`` 单源）。假阴性闭合的四机器事实正形态
        # 全在此路被烧：op.edit 契约拒未清＋键控 critic 缺席（verdict 空）
        # ＋读数无章（perf_measured 假）＋OT-8 false——OT-8 的 fail-closed 把
        # 「从未受审」与「审后否决」混一路 reject_critic（run 级烧候选），
        # escort 保底只救 redirect＋历史达标、不覆盖本形态。扣＝返回 None 停
        # 本阶段，候选留 pending；redirect 保底（上方）仍在扣压之前——
        # 够格的保底先走，本检查只拦「烧」这一步
        if any(path == "critic" for path, _ in om.closure_withholds(inputs)):
            return None
        return _decision(
            F_DISTILL,
            ExitReason.REJECT_CRITIC,
            gates,
            inputs,
            detail=f"critic verdict={verdict}，不予合入",
        )
    return None


def _redeploy(inputs: dict[str, Any]) -> Decision | None:
    """REDEPLOY → E2E_VALIDATE / ROLLBACK：RD-1~RD-6。"""
    gates = {
        "RD-1": bool(inputs.get("approval_satisfied", True)),
        "RD-2": bool(inputs.get("redeploy_log_present")),
        "RD-3": bool(inputs.get("redeploy_applied")),
        "RD-4": bool(inputs.get("service_healthy")),
        "RD-5": bool(inputs.get("effective_verified")),
        "RD-6": bool(inputs.get("effective_state_present")),
    }
    if not gates["RD-1"]:
        return _blocked("BLOCKED_APPROVAL", inputs, gates, "高风险动作审批未通过")
    if all(gates.values()):
        return _decision(E2E_VALIDATE, ExitReason.EFFECTIVE_VERIFIED, gates, inputs)
    if gates["RD-3"] and not gates["RD-5"]:
        return _decision(
            ROLLBACK,
            ExitReason.VERIFY_FAILED,
            gates,
            inputs,
            detail="三层生效验证未通过，回退到上一生效态",
        )
    if not gates["RD-4"] and all(v for k, v in gates.items() if k != "RD-4"):
        # RD-4 断供分两态说破：AI 会话手工路径起服
        # 不回写登记，is_running 恒假使本门停在 None——反复调会话它也补不了登记面，
        # 循环了三批才定位到。停泊报人一次说破，不再烧 HANDOFF 循环。
        # 只在「余门全真、独缺服务健康」的饥饿形态出手：余门有假＝回灌还没
        # 做完，仍走 None 交 HANDOFF 干活（执行器起步、manual_required 人工
        # 接管停泊都不受此门影响）。
        if not inputs.get("serve_pid_present"):
            return _blocked(
                "BLOCKED_SERVICE_REGISTRATION_MISSING",
                inputs,
                gates,
                "服务登记缺席（baseline/serve.pid 不在）：手工路径起服后必须回写"
                "登记两件套——serve.pid（协调器可探活的进程号）与同目录 "
                "service_lease.json（字段见 resources/service.py 的 _write_lease）。"
                "推进门 RD-4 探活读的就是这份登记，登记缺席时反复交由 AI 会话也"
                "补不了；回写后 resume 推进。",
            )
        return _blocked(
            "BLOCKED_SERVICE_DOWN",
            inputs,
            gates,
            "服务登记在案但进程探活失败（RD-4）：真服务问题，按现场处置"
            "（重启后回写登记两件套），resume 推进。",
        )
    return None


def _e2e_validate(inputs: dict[str, Any]) -> Decision | None:
    """E2E_VALIDATE → DECIDE：EV-1~EV-5。本阶段只采集落盘，不做裁决。

    EV-5 是三键合取（在场×schema×producer 新鲜）——producer 失配**不再判
    BLOCKED**（:1119 分支收窄为 schema 专属），而是返回 None 停留本阶段：
    规划器对 report.round_summary 按当前代码键控重派（done_by_current_code），
    同轮重写轮摘要即盖新戳，下一 tick 重冻 EV-5 打开、再迁 DECIDE——自愈
    而非报人。判据与 DECIDE 消费面（decision.collect 的 stale_producer_rounds）
    同源（codeid.producer_matches_current），两套新鲜度契约由此合一（第五案）。
    """
    gates = {
        "EV-1": bool(inputs.get("bench_lock_match")),
        "EV-2": bool(inputs.get("round_golden_present")),
        "EV-3": int(inputs.get("round_perf_rounds") or 0) >= MIN_PERF_ROUNDS,
        "EV-4": bool(inputs.get("projection_report_present")),
        "EV-5": bool(inputs.get("round_json_present"))
        and bool(inputs.get("round_schema_ok"))
        and bool(inputs.get("round_json_current_producer")),
    }
    if not gates["EV-1"] and inputs.get("bench_lock_match") is not None:
        detail_suffix = (
            "；差异：" + "，".join(inputs.get("bench_lock_mismatches") or [])
            if inputs.get("bench_lock_mismatches")
            else ""
        )
        return _blocked(
            "BLOCKED_MEASUREMENT_MISMATCH",
            inputs,
            gates,
            "复测口径与 baseline 不一致，禁止带偏差口径出数" + detail_suffix,
        )
    if all(gates.values()):
        return _decision(DECIDE, ExitReason.MEASURED, gates, inputs)
    # BLOCKED 收窄为 schema 专属：条件与旧 EV-5 定义（在场×schema）下的
    # 「EV-5 关且件在场」逐字等价，而 producer 失配不再落此门——那不是产物
    # 坏了（人无从修 schema），是产物旧了（阶段重派刷新即自愈，见函数 docstring）
    if inputs.get("round_json_present") and not inputs.get("round_schema_ok"):
        return _blocked(
            "BLOCKED_ROUND_ARTIFACT",
            inputs,
            gates,
            _with_field_errors(
                "round-N.json 字段校验未通过", inputs, "round_schema_errors"
            ),
        )
    if (
        not gates["EV-4"]
        and not inputs.get("projection_params_present")
        # round-N.json 在场＝phase 其余步已全部跑完（轮摘要排在折算之后），
        # 只差折算这一步——此前不拦：门禁不得抢在产出任务有机会被调度之前
        # 判终态（第二维契约）——走完若干 tick 后停在这
        and inputs.get("round_json_present")
    ):
        # 结构口修正：折算参数**双缺席**——run 级
        # projection 段不在、盘上推算也不齐（op、freeze 两键、两侧 E2E 中位轮
        # 件，必需五参任一缺）——handler 无从派发 report.projection，谓词恒
        # None，阶段空转到停泊。与「参数在场而
        # 报告不在」分开：后者是任务失败环，既有重试/失败上限接手；参数双缺席
        # 是配置缺口，机器无从自愈。显式段补齐或盘上件补齐任一即出环（推算
        # 兜底自动装配），不再是「只在 intent_json 补段」的单出口
        return _blocked(
            "BLOCKED_PROJECTION_PARAMS_MISSING",
            inputs,
            gates,
            "折算报告的参数不在——run 级 projection 段缺、盘上推算也缺（op、"
            "operator_baseline/operator_optimized、e2e_perf_baseline/e2e_perf_"
            "optimized，任一不齐）：EV-4 无从满足而本阶段只会空转。在 runs 表"
            " intent_json 补 projection 段（算子级结果来自调优阶段交接产物；路径"
            "写绝对路径——脚本按编排进程 CWD 解析）后 resume，或补齐盘上缺件"
            "（推算兜底自动装配）；若本轮确无算子级结果，按现场决定收口方式",
        )
    return None


def _decide(inputs: dict[str, Any]) -> Decision | None:
    """DECIDE → E_PRIME_REPROFILE / ROLLBACK / CLOSE：DE-1~DE-4。

    verdict 由 ``decision.evaluate`` 计算（judge executor 注入），本谓词只做路由。
    """
    verdict = inputs.get("verdict_action")
    directive = inputs.get("verdict_directive")
    gates = {
        "DE-1": verdict is not None,
        "DE-2": bool(inputs.get("directive_executed", True)),
        "DE-3": verdict is not None and verdict != "blocked",
        # keep 物化门：directive 非 keep 时恒真（不拦），keep 时看树是否已转正
        "DE-4": directive != "keep" or bool(inputs.get("keep_materialized")),
    }
    if verdict is None:
        return None  # 判定尚未执行
    if verdict == "blocked":
        # 阻塞原因由判定给出：连续不可比给 BLOCKED_ENV（现场问题，理好后 resume），
        # 产物不全给 BLOCKED_ROUND_ARTIFACT（补齐后重判）。缺省取后者，因为那是本
        # 分支原先唯一的含义——两种原因的处置完全不同，一律报产物问题会把现场问题
        # 指向错误的方向。
        reason = inputs.get("verdict_blocked_reason")
        if reason not in BLOCKED_REASONS:
            reason = "BLOCKED_ROUND_ARTIFACT"
        return _blocked(
            str(reason),
            inputs,
            gates,
            inputs.get("verdict_reason") or "判定返回 blocked，需按阻塞原因处置",
        )
    # 待回退：先走 ROLLBACK，回来后再按 verdict 路由
    if directive == "rollback" and not inputs.get("rollback_done"):
        return _decision(ROLLBACK, ExitReason.ROLLBACK_CONTINUE, gates, inputs)
    # 待物化：keep 判定的树转正未毕。上界＝下一轮 freeze / op.baseline 脏树前置
    # 之前、终局＝CLOSE 落账之前——两条路都要等 keep.execute 完成。返回 None
    # 停在本阶段，规划器会派 keep.execute；物化失败时门恒关，按失败熔断停泊
    if directive == "keep" and not inputs.get("keep_materialized"):
        return None
    if verdict.startswith("stop_") or verdict.startswith("rollback_then_stop"):
        reason = verdict.replace("rollback_then_", "")
        # 域接手（SB2 域接手②）只认**软收口类**：候选耗尽/无增益是「kernel 弧
        # 走到头了」的判断，宏周期链还有域弧可走时就该续走；硬门（预算尽/
        # 轮数上限/目标达标）不接手——**预算门高于任何建议**，达标是事实不是
        # 建议，轮帽是用户拍过的上限。三者在域控制面（control_decision）有
        # 各自的同款门，那里才是它们的裁判席
        if reason in (ExitReason.STOP_EXHAUSTED, ExitReason.STOP_NO_GAIN):
            handoff = _domain_handoff(
                inputs,
                gates,
                site=f"kernel 弧 {reason} 收口",
            )
            if handoff is not None:
                return handoff
        return _decision(CLOSE, reason, gates, inputs)
    # continue / rollback_then_continue → 下一轮重新采集
    return _decision(
        E_PRIME_REPROFILE,
        ExitReason.KEEP_CONTINUE,
        gates,
        inputs,
        detail="verdict=continue：下一轮基于当前生效态重测画像（热点分布已变）",
    )


def _rollback(inputs: dict[str, Any]) -> Decision | None:
    """ROLLBACK → DECIDE：回退完成且复验通过；失败则 BLOCKED（不得进下一轮）。

    RB-2 为假分两种，处置方向不同，文案分开（阻塞码同为
    BLOCKED_ROLLBACK_FAILED——两者都卡在"复验没有通过"这一层，但下一步动作
    不同）：观测不可得（① 的 unavailable 态——执行器以"已执行未复验"收口）
    交人工观测，确认回退实现在跑后 resume；确定未过交人工比对回退目标与
    实际运行的实现。
    """
    gates = {
        "RB-1": bool(inputs.get("rollback_executed")),
        "RB-2": bool(inputs.get("rollback_verified")),
    }
    if all(gates.values()):
        return _decision(DECIDE, ExitReason.ROLLED_BACK, gates, inputs)
    if inputs.get("rollback_executed") and not inputs.get("rollback_verified"):
        if inputs.get("rollback_unavailable"):
            note = str(inputs.get("rollback_unavailable_note") or "")
            return _blocked(
                "BLOCKED_ROLLBACK_FAILED",
                inputs,
                gates,
                "回退已执行但复验观测不可得——"
                + (f"（{note}）" if note else "")
                + "需人工观测确认回退实现在跑后 resume（--unblock）",
            )
        return _blocked(
            "BLOCKED_ROLLBACK_FAILED", inputs, gates, "回退后复验未通过，不得进入下一轮"
        )
    return None


def _domain_handoff(
    inputs: dict[str, Any], gates: dict[str, bool], *, site: str
) -> Decision | None:
    """域接手判定（G_PLAN 非算子瓶颈 / DECIDE 软收口类共用的改路由面）。

    入：``inputs`` 冻结输入（须含注册面三键——``domain_registry_active``/
    ``domain_registry_errors``/``domain_next_phase``，由协调器在 G_PLAN/
    DECIDE 的 freeze 里注入）、``gates`` 调用方的门禁结果（进结论保审计完整）、
    ``site`` 接手点的语义描述（进 detail——两个调用方各自的收口语境）。
    出：改道决策（DOMAIN_HANDOFF/BLOCKED_DOMAIN_REGISTRY）；``None``＝无域
    可接或不接手（调用方按原路径收口）。

    三键语义：注册件缺席＝三键全缺＝老 run 退化形（不接手，行为零变化）；
    注册件在场且合法＝``domain_registry_active`` 真、``domain_next_phase``
    为第一未访域相位（本宏周期内）；注册件在场但不合法＝errors 非空＝
    **具名停车**（fail-closed：接入意图在场而接入不了，静默忽略比停车贵）。
    """
    errors = inputs.get("domain_registry_errors")
    if isinstance(errors, list) and errors:
        return _blocked(
            "BLOCKED_DOMAIN_REGISTRY",
            inputs,
            gates,
            _with_field_errors(
                f"{site}——本可改道域弧，但域插件注册表不合法", inputs,
                "domain_registry_errors",
            ),
        )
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
                f"{site}；注册域未走完（本宏周期）——改道 {next_phase} 走域弧"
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
    判序与语义见其自身 docstring）。注册面在此复验：进了域相位而
    注册件不在场/不合法，都是结构性异常（进域的路由本要求注册面活着），
    fail-closed 停车。
    """
    if not inputs.get("domain_registry_active") or inputs.get(
        "domain_registry_errors"
    ):
        errors = inputs.get("domain_registry_errors")
        detail = "域相位内注册面失活（注册件被移走或损坏）"
        if isinstance(errors, list) and errors:
            detail = _with_field_errors(
                "域相位内注册件不合法", inputs, "domain_registry_errors"
            )
        return _blocked("BLOCKED_DOMAIN_REGISTRY", inputs, {}, detail)
    if inputs.get("domain_state") != dm.DOMAIN_CONTROL:
        return None  # 域轮推进中：子状态机管「走到哪」，派发表管「派什么」
    return dm.control_decision(inputs)


_HANDLERS = {
    INIT: _init,
    PREFLIGHT: _preflight,
    BASELINE: _baseline,
    PROFILE: _profile,
    E_PRIME_REPROFILE: _e_prime_reprofile,
    F_DISTILL: _f_distill,
    G_PLAN: _g_plan,
    OPERATOR_TUNING: _operator_tuning,
    REDEPLOY: _redeploy,
    E2E_VALIDATE: _e2e_validate,
    DECIDE: _decide,
    ROLLBACK: _rollback,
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
