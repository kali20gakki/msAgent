"""出口谓词测试：纯函数性、门禁编号、可重放。

覆盖 `phases/predicates.py` 的 `freeze_predicate_inputs`（唯一 IO 点）与
`decide_next_phase`（纯函数判定）。

谓词为纯函数，只接受冻结后的 dict，故用例无需准备产物目录——直接构造输入断言
Decision。这同时验证了可重放契约：把历史事件中的 `predicate_inputs` 重新喂入，
即可复算出当时的结论。
"""

from __future__ import annotations

import builtins
from pathlib import Path

import pytest

from msagent.tuner_orchestrator.phases import model as pm
from msagent.tuner_orchestrator.phases import op_machine as om
from msagent.tuner_orchestrator.phases.predicates import (
    decide_next_phase,
    freeze_predicate_inputs,
)


def _inputs(phase: str, **kw) -> dict:
    """构造谓词输入。

    入：``phase`` 当前阶段、``kw`` 覆盖或追加的输入项。
    出：含必备公共字段（阶段、轮号、run 目录存在）的输入字典。各用例只需写出
    与本次断言相关的字段，其余由本函数补齐。
    """
    base = {"phase": phase, "round_no": 1, "run_dir_exists": True}
    base.update(kw)
    return base


# ---------------------------------------------------------------- 纯函数性


def test_decide_performs_no_io(monkeypatch):
    """decide_next_phase 必须无 IO——可重放契约的地基。"""

    def _boom(*args, **kwargs):  # pragma: no cover
        raise AssertionError("decide_next_phase 不得执行任何 IO")

    monkeypatch.setattr(builtins, "open", _boom)
    monkeypatch.setattr(Path, "read_text", _boom)
    monkeypatch.setattr(Path, "is_dir", _boom)
    decision = decide_next_phase(
        _inputs(
            pm.E2E_VALIDATE,
            bench_lock_match=True,
            round_golden_present=True,
            round_perf_rounds=3,
            projection_report_present=True,
            round_json_present=True,
            round_schema_ok=True,
            round_json_current_producer=True,
        )
    )
    assert decision is not None and decision.target == pm.DECIDE


def test_decide_is_deterministic():
    """同输入必同输出（含 gate_results 与 predicate_inputs）。"""
    inputs = _inputs(
        pm.PROFILE,
        profile_window_seconds=60,
        profile_loads={"d": True, "p": True},
        profile_loads_ok=2,
        profile_manifest_present=True,
        profile_code_state_matches=True,
    )
    first, second = decide_next_phase(inputs), decide_next_phase(inputs)
    assert first == second


def test_replay_from_event_payload_reproduces_decision():
    """用事件里的 predicate_inputs 重算，结论一致——tuner replay 的核心。"""
    inputs = _inputs(
        pm.BASELINE,
        service_healthy=True,
        serve_pid_present=True,
        baseline_golden_present=True,
        baseline_perf_rounds=3,
        baseline_schema_ok=True,
        baseline_has_bench_lock=True,
        baseline_golden_consistency=0.97,
        service_lease_registered=True,
    )
    original = decide_next_phase(inputs)
    assert original is not None
    payload = original.as_event_payload(pm.BASELINE)
    replayed = decide_next_phase(payload["predicate_inputs"])
    assert replayed is not None
    assert (replayed.target, replayed.reason) == (original.target, original.reason)


def test_unknown_phase_returns_none():
    """CLOSE（终态）与 BLOCKED（等外部解除）无出口谓词。"""
    assert decide_next_phase(_inputs(pm.CLOSE)) is None
    assert decide_next_phase(_inputs(pm.BLOCKED)) is None


# ---------------------------------------------------------------- 各阶段出口


def test_init_requires_all_gates():
    """INIT 出口须 IN-1 至 IN-4 全部通过：缺任一项则停留原阶段（返回 None），
    四项齐备后才迁往 PREFLIGHT，且 gate_results 须逐项记录通过情况。"""
    assert decide_next_phase(_inputs(pm.INIT, intent_present=True)) is None
    decision = decide_next_phase(
        _inputs(
            pm.INIT,
            intent_present=True,
            intent_mode="full_loop",
            intent_has_goal=True,
            user_goal_resolved=True,
        )
    )
    assert decision is not None
    assert decision.target == pm.PREFLIGHT
    assert decision.gate_results == {
        "IN-1": True,
        "IN-2": True,
        "IN-3": True,
        "IN-4": True,
    }


def test_init_blocks_when_input_unavailable():
    """向用户索取必要输入的次数用尽后进入 BLOCKED，而非以默认值继续——
    目标与口径不明确时产出的结论无法采信。"""
    decision = decide_next_phase(_inputs(pm.INIT, input_request_exhausted=True))
    assert decision is not None
    assert decision.target == pm.BLOCKED
    assert decision.blocked_reason == "BLOCKED_MISSING_INPUT"


def test_preflight_bypass_with_external_deliverable():
    """已有 ascend_pt 交付件：跳过基线与采集直达归因。"""
    decision = decide_next_phase(
        _inputs(pm.PREFLIGHT, external_deliverable_validated=True)
    )
    assert decision is not None
    assert decision.target == pm.ATTRIBUTION
    assert decision.gate_results == {"PF-V1": True}
    assert "无基线与同口径复验" in decision.detail


def test_preflight_blocks_on_env_failure():
    """环境校验任一项不通过即进入 BLOCKED，且 detail 须指明未通过的门禁编号
    （本例为模型路径不存在，对应 PF-2），便于直接定位待修项。"""
    decision = decide_next_phase(
        _inputs(
            pm.PREFLIGHT,
            resolved_present=True,
            resolved_has_serve_command=True,
            preflight_checked=True,
            aisbench_env_ok=True,
            dataset_present=True,
            model_path_exists=False,
            tools_available=True,
            resolved_npu_devices="0,1",
            port_available=True,
        )
    )
    assert decision is not None
    assert decision.blocked_reason == "BLOCKED_ENV"
    assert "PF-2" in decision.detail


def test_baseline_requires_three_perf_rounds():
    """BL-3：perf 必须 ≥3 轮（判定口径硬要求，中位数才有意义）。"""
    common = dict(
        service_healthy=True,
        serve_pid_present=True,
        # baseline.json 已组装，表示本阶段工作已结束；缺它则按"度量尚未跑完"停留
        baseline_present=True,
        baseline_golden_present=True,
        baseline_schema_ok=True,
        baseline_has_bench_lock=True,
        baseline_golden_consistency=0.97,
        service_lease_registered=True,
    )
    two = decide_next_phase(_inputs(pm.BASELINE, baseline_perf_rounds=2, **common))
    assert two is not None and two.target == pm.BLOCKED
    three = decide_next_phase(_inputs(pm.BASELINE, baseline_perf_rounds=3, **common))
    assert three is not None and three.target == pm.PROFILE


def test_baseline_retries_on_preemption_then_blocks():
    """卡被抢占：换卡重试 ≤2 次，超限 BLOCKED。"""
    args = dict(service_preempted=True, service_healthy=False)
    retry = decide_next_phase(_inputs(pm.BASELINE, baseline_retry_count=1, **args))
    assert retry is not None and retry.target == pm.BASELINE
    assert retry.reason == pm.ExitReason.PREEMPTED_RETRY
    exhausted = decide_next_phase(_inputs(pm.BASELINE, baseline_retry_count=2, **args))
    assert exhausted is not None
    assert exhausted.blocked_reason == "BLOCKED_SERVICE_PREEMPTED"


@pytest.mark.parametrize(
    "window,expect_block",
    [(20, False), (30, False), (120, False), (200, False), (301, True)],
)
def test_profile_window_hard_cap(window, expect_block):
    """PR-1：窗口 30–120s 合法；>300s 一律拒绝（硬上限）。"""
    decision = decide_next_phase(
        _inputs(
            pm.PROFILE,
            profile_window_seconds=window,
            profile_loads={"d": True, "p": True},
            profile_loads_ok=2,
            profile_manifest_present=True,
            profile_code_state_matches=True,
        )
    )
    assert decision is not None
    if expect_block:
        assert decision.blocked_reason == "BLOCKED_PROFILE_PLAN"
        assert "硬上限" in decision.detail
    else:
        # 窗口不在 30–120 内时 PR-1 不过，但不是硬上限拒绝
        assert decision.blocked_reason != "BLOCKED_PROFILE_PLAN"


def test_profile_requires_two_loads():
    """PR-2：≥2 类负载（decode 型 / prefill 型）。"""
    one = decide_next_phase(
        _inputs(
            pm.PROFILE,
            profile_window_seconds=60,
            profile_loads={"decode": True},
            profile_loads_ok=1,
            profile_manifest_present=True,
            profile_code_state_matches=True,
            profile_retry_count=0,
        )
    )
    assert one is not None and one.target == pm.PROFILE  # 自环重采
    assert one.reason == pm.ExitReason.RECOLLECT


def test_profile_code_state_must_match():
    """PR-5：采集前代码态须与生效态一致——防对错误代码态采集。"""
    decision = decide_next_phase(
        _inputs(
            pm.PROFILE,
            profile_window_seconds=60,
            profile_loads={"d": True, "p": True},
            profile_loads_ok=2,
            profile_manifest_present=True,
            profile_code_state_matches=False,
        )
    )
    assert decision is not None
    assert decision.target == pm.BLOCKED
    assert "PR-5" in decision.detail


def test_attribution_non_operator_goes_to_close():
    """F0 分流：非算子瓶颈输出建议后结束（原 N 路径）。"""
    decision = decide_next_phase(
        _inputs(
            pm.ATTRIBUTION,
            hotspots_present=True,
            hotspots_schema_ok=True,
            non_operator_bottleneck=True,
        )
    )
    assert decision is not None
    assert decision.target == pm.CLOSE
    assert decision.reason == pm.ExitReason.CLOSE_NON_OPERATOR


def test_attribution_exhausted_goes_to_decide():
    """候选池耗尽 → DECIDE 走 stop_exhausted。"""
    decision = decide_next_phase(
        _inputs(
            pm.ATTRIBUTION,
            hotspots_present=True,
            hotspots_schema_ok=True,
            non_operator_bottleneck=False,
            candidates_selected=[],
            candidates_pending=0,
        )
    )
    assert decision is not None
    assert decision.target == pm.DECIDE
    assert decision.reason == pm.ExitReason.CANDIDATES_EXHAUSTED


def test_attribution_full_pass_enters_operator_tuning():
    """归因门禁全部通过（热点产物合规、瓶颈在算子、候选已选出、二次入选校验通过、
    源码可得、形状齐备）时迁往算子调优阶段。"""
    decision = decide_next_phase(
        _inputs(
            pm.ATTRIBUTION,
            hotspots_present=True,
            hotspots_schema_ok=True,
            non_operator_bottleneck=False,
            candidates_selected=["matmul"],
            candidates_pending=2,
            readmission_ok=True,
            selected_has_source_path=True,
            selected_shapes_count=2,
        )
    )
    assert decision is not None
    assert decision.target == pm.OPERATOR_TUNING
    assert all(decision.gate_results.values())


def test_attribution_next_candidate_when_source_unavailable():
    """源码不可得 → 转次候选（本阶段自环）。"""
    decision = decide_next_phase(
        _inputs(
            pm.ATTRIBUTION,
            hotspots_present=True,
            hotspots_schema_ok=True,
            non_operator_bottleneck=False,
            candidates_selected=["x"],
            candidates_pending=1,
            selected_has_source_path=False,
            selected_shapes_count=0,
        )
    )
    assert decision is not None
    assert decision.target == pm.ATTRIBUTION
    assert decision.reason == pm.ExitReason.NEXT_CANDIDATE


def test_attribution_readmission_ban_redirects_to_next_candidate():
    """③ 准入禁令（10-30 晚拍板）：上一轮 rejected 的算子被重选为 selected →
    AT-4 不过，本阶段自环换候选，交接文本带命中名单。

    禁令拦在 all(gates) 前：禁了的候选不该再看源码面（AT-5/AT-6 都给过了
    也要先换）。此时 readmission_ok 终值由 freeze 从 run 级拒证档案算出。
    """
    decision = decide_next_phase(
        _inputs(
            pm.ATTRIBUTION,
            hotspots_present=True,
            hotspots_schema_ok=True,
            non_operator_bottleneck=False,
            candidates_selected=["demo_op"],
            candidates_pending=1,
            readmission_banned=["demo_op"],
            readmission_ok=False,
            selected_has_source_path=True,
            selected_shapes_count=2,
        )
    )
    assert decision is not None
    assert decision.target == pm.ATTRIBUTION
    assert decision.reason == pm.ExitReason.NEXT_CANDIDATE
    assert "demo_op" in decision.detail
    assert "准入禁令" in decision.detail


def test_attribution_readmission_ban_off_in_debug_allows_selection():
    """禁令是 config 冻结点上的开关（默认开）：调试期置关后，重选不再被拦，
    照常进算子调优——开关终值由 freeze 算好（readmission_ok=True）。"""
    decision = decide_next_phase(
        _inputs(
            pm.ATTRIBUTION,
            hotspots_present=True,
            hotspots_schema_ok=True,
            non_operator_bottleneck=False,
            candidates_selected=["demo_op"],
            candidates_pending=1,
            readmission_banned=["demo_op"],
            readmission_ok=True,
            selected_has_source_path=True,
            selected_shapes_count=2,
        )
    )
    assert decision is not None
    assert decision.target == pm.OPERATOR_TUNING
    assert decision.gate_results["AT-4"] is True


def test_attribution_grant_stop_blocks_unauthorized_cann_top1():
    """② grant 停点（10-30 晚拍板）：TOP1 是待取源码的 CANN 内置候选
    （needs_external_source 标记、无 source_path）而预授权关、无 cann_clone_grant
    授权记录 → 机器 BLOCKED 停泊报人，不当不可用候选静默跳过（115 resume #6
    撞 cann_clone_grant 墙的正是此形态——此前只有会话自觉，机器面缺席）。"""
    decision = decide_next_phase(
        _inputs(
            pm.ATTRIBUTION,
            hotspots_present=True,
            hotspots_schema_ok=True,
            non_operator_bottleneck=False,
            candidates_selected=["MatMulV2"],
            candidates_pending=2,
            readmission_ok=True,
            selected_has_source_path=False,
            selected_needs_external_source=True,
            selected_shapes_count=2,
            cann_auto_clone=False,
        )
    )
    assert decision is not None
    assert decision.target == pm.BLOCKED
    assert decision.blocked_reason == "BLOCKED_CANN_GRANT_MISSING"
    assert decision.gate_results["AT-7"] is False
    # 报文指名操作面（第五刀同款纪律）：说「等授权」不说「在哪授、授完怎么
    # 走」＝白停；拒绝出路带措辞纪律（事后审计可区分死因）
    detail = decision.detail
    assert "cann_clone_grant" in detail and "hotspots.json" in detail
    assert "resume --unblock" in detail
    assert "granted" in detail
    assert "已询问，用户拒绝/克隆失败" in detail


def test_attribution_grant_stop_catches_cann_source_without_marker():
    """双信号判定：会话漏写 needs_external_source 软标记不丢停点——
    source=cann 词表值（schema 对 selected 必填）同样命中。真机撞墙弧
    的现场不保证带软标记，机器面靠必填词表值兜住。"""
    decision = decide_next_phase(
        _inputs(
            pm.ATTRIBUTION,
            hotspots_present=True,
            hotspots_schema_ok=True,
            non_operator_bottleneck=False,
            candidates_selected=["MatMulV2"],
            candidates_pending=2,
            readmission_ok=True,
            selected_has_source_path=False,
            selected_source="cann",
            selected_shapes_count=2,
            cann_auto_clone=False,
        )
    )
    assert decision is not None
    assert decision.target == pm.BLOCKED
    assert decision.blocked_reason == "BLOCKED_CANN_GRANT_MISSING"


def test_attribution_grant_relief_after_human_grant_stays_in_progress():
    """真人回灌授权记录后不再停泊：授权在手、源码获取在途（source_path 未
    落）＝归因仍在进行，返回 None——不把授权已解决的候选当不可用跳掉，机器
    等会话克隆落盘（115 回灌后 resume 的正确形态）。"""
    decision = decide_next_phase(
        _inputs(
            pm.ATTRIBUTION,
            hotspots_present=True,
            hotspots_schema_ok=True,
            non_operator_bottleneck=False,
            candidates_selected=["MatMulV2"],
            candidates_pending=2,
            readmission_ok=True,
            selected_has_source_path=False,
            selected_needs_external_source=True,
            selected_shapes_count=2,
            cann_auto_clone=False,
            cann_clone_grant={"granted": True, "time": "10-30", "note": "原话摘要"},
        )
    )
    assert decision is None


def test_attribution_preauth_on_leaves_cann_in_flight():
    """预授权开（② 默认翻 True 后的默认形态）：CANN 候选源码获取在途不停
    泊——会话按时序分支②直接克隆，机器等 source_path 落盘。"""
    decision = decide_next_phase(
        _inputs(
            pm.ATTRIBUTION,
            hotspots_present=True,
            hotspots_schema_ok=True,
            non_operator_bottleneck=False,
            candidates_selected=["MatMulV2"],
            candidates_pending=2,
            readmission_ok=True,
            selected_has_source_path=False,
            selected_needs_external_source=True,
            selected_shapes_count=2,
            cann_auto_clone=True,
        )
    )
    assert decision is None


def test_operator_tuning_requires_critic_verdict():
    """OT-8：无 critic 同意不得进 REDEPLOY。

    收益给正（10-318 型真收益）：本用例钉的是 critic 路由，正负号路由
    （10-30 复装）须先放行才轮到 OT-8 说话。收口侧守卫（11-04 批）后烧路径
    须给全「已测已审」的机器事实——``perf_measured=True``＝读数有同指纹
    机器 perf 章（存量真测过形的隐含前提显式化），verdict=None 形拆到
    ``test_operator_tuning_unreviewed_closure_withholds``（未受审不再照烧）。
    """
    common = dict(
        op_converged=True,
        comparison_present=True,
        op_precision_pass=True,
        op_speedup_pct=10.318,
        perf_measured=True,
    )
    for verdict, expect in [
        ("approve", pm.REDEPLOY),
        ("advise", pm.REDEPLOY),
        # redirect 有专门的回炉通道（op 层 CRITIC_GATE 回 CANDIDATE_EDIT），
        # 但**它不是放行词**：收口产物里仍写着 redirect，意味着回炉后子状态机
        # 结束了（编辑轮数耗尽等终态）——phase 层按不合入处理
        ("redirect", pm.ATTRIBUTION),
        ("reject", pm.ATTRIBUTION),
    ]:
        decision = decide_next_phase(
            _inputs(pm.OPERATOR_TUNING, critic_verdict=verdict, **common)
        )
        assert decision is not None, f"verdict={verdict}"
        assert decision.target == expect, f"verdict={verdict}"


def test_operator_tuning_unreviewed_closure_withholds():
    """收口扣押·A 面（11-04 批）：审面从未开过＝未受审，不是「审后否决」——
    候选不烧、轮次留 OPERATOR_TUNING 等反馈环。

    run #1 四机器事实正形态：op.edit 契约拒未清＋读数无章＋declared 申报
    advise「不构成 reject」而键控审面零开张——OT-8 的 fail-closed 把「从未
    受审」混「审后否决」烧了 MatMulV2（此处原断言 None→ATTRIBUTION），
    逼出整个 27B 复选 run。判据两键合缺（键控版＋历史版）：历史版在场＝
    审过（A 不扣，见 stale 用例）；declared 申报不算数。
    """
    decision = decide_next_phase(
        _inputs(
            pm.OPERATOR_TUNING,
            op_converged=True,
            comparison_present=True,
            op_precision_pass=True,
            op_speedup_pct=10.318,
            # 有章读数＋契约无欠账——只有审面缺席这一条
            perf_measured=True,
        )
    )
    assert decision is None
    # 历史版在场（旧轮审过）＝审面开过：A 不扣，照旧 fail-closed 拒
    decision = decide_next_phase(
        _inputs(
            pm.OPERATOR_TUNING,
            op_converged=True,
            comparison_present=True,
            op_precision_pass=True,
            op_speedup_pct=10.318,
            perf_measured=True,
            critic_latest_verdict="reject",
        )
    )
    assert decision is not None
    assert decision.target == pm.ATTRIBUTION
    assert decision.reason == pm.ExitReason.REJECT_CRITIC


def test_operator_tuning_accepts_regardless_of_gain():
    """OT-7 撤门（10-29 用户）：收口不再看收益**大小区间**——值不值得保留由
    agent 在停止准则里自判，机器不复核收益值。

    serial 28 的 +10.318% 被旧杠 20 毙在杠下即此形的实证；撤门后 critic
    同意即回灌，读数与申报对不上的夹带归 OT-8 对账兜底。正负号路由（10-30
    复装）只判 ≤0 转次候选，正收益无论多小（带内 1.5%、乃至 0.025%）照回灌。
    """
    for gain in (10.318, 1.5, 0.025):
        decision = decide_next_phase(
            _inputs(
                pm.OPERATOR_TUNING,
                op_converged=True,
                comparison_present=True,
                op_precision_pass=True,
                op_speedup_pct=gain,
                critic_verdict="approve",
            )
        )
        assert decision is not None, f"gain={gain}"
        assert decision.target == pm.REDEPLOY, f"gain={gain}"
        assert decision.reason == pm.ExitReason.ACCEPT, f"gain={gain}"


def test_operator_tuning_non_positive_gain_never_redeploys():
    """正负号路由（10-30 复装，skill L0 不变式）：净收益 ≤ 0 的收口不合入、
    不回灌——OT-6/OT-8 两门全过也不得路由 REDEPLOY。

    真机 115 round-4 缺陷实例的防回归钉：reject_exhausted 收口以
    converged=true 落盘、两门皆真进了 REDEPLOY，违背「停止准则命中不构成
    回灌依据」。负收益终局的正确申报面是 converged=false（⑥e 出口），
    本分支是收口形态写错时的机器防线。收口侧守卫（11-04 批）后烧路径
    须给全「已测」事实——``perf_measured=True``＝该形真机本就有实测章
    （delta -0.034 是实测数）。
    """
    for gain in (-5.9, -1.7, 0.0):
        decision = decide_next_phase(
            _inputs(
                pm.OPERATOR_TUNING,
                op_converged=True,
                comparison_present=True,
                op_precision_pass=True,
                op_speedup_pct=gain,
                critic_verdict="approve",
                perf_measured=True,
            )
        )
        assert decision is not None, f"gain={gain}"
        assert decision.target == pm.ATTRIBUTION, f"gain={gain}"
        assert decision.reason == pm.ExitReason.REJECT_NON_POSITIVE, f"gain={gain}"


def test_operator_tuning_not_converged_stays():
    """算子优化尚未收敛时返回 None，即停留本阶段继续迭代，不触发迁移。"""
    assert decide_next_phase(_inputs(pm.OPERATOR_TUNING, op_converged=False)) is None


def test_reject_terminal_declared_negative_closes_the_round():
    """判弃即收口（B①）：⑥e 如实申报负收益（converged=false）被子状态机判弃后，
    相位不再把同一个 false 读成「仍在迭代」——REJECT 终态×结论 schema 全过即
    转次候选。

    27B round-1 停泊实锤的防回归钉：agent 照 ⑥e 教面申报、子机器判弃候选、
    相位卡「仍在迭代」永不出，attempt 三发烧满退人工。同一个布尔在 ⑥e freeze
    （负结果申报）与相位出口（仍在迭代）两张消费面语义相反——终态后后者是伪状态。
    """
    decision = decide_next_phase(
        _inputs(
            pm.OPERATOR_TUNING,
            op_state=om.REJECT,
            tuning_result_present=True,
            tuning_result_schema_ok=True,
            op_converged=False,
            op_speedup_pct=-0.034,
            critic_verdict="advise",
            comparison_present=True,
            op_precision_pass=True,
        )
    )
    assert decision is not None
    assert decision.target == pm.ATTRIBUTION
    assert decision.reason == pm.ExitReason.REJECT_DECLARED_NEGATIVE


def test_reject_terminal_never_redeploys_even_with_positive_speedup():
    """判弃即收口的速度防线：REJECT 终态×结论在盘，速度为正、两门皆真也不回灌
    ——「停止准则命中不构成回灌依据」的 115 round-4 形状（reject_exhausted 以
    converged=true 落盘、两门皆真混进 REDEPLOY）在判弃面上被一并收口。"""
    decision = decide_next_phase(
        _inputs(
            pm.OPERATOR_TUNING,
            op_state=om.REJECT,
            tuning_result_present=True,
            tuning_result_schema_ok=True,
            op_converged=True,
            op_speedup_pct=10.318,
            critic_verdict="approve",
            comparison_present=True,
            op_precision_pass=True,
        )
    )
    assert decision is not None
    assert decision.target == pm.ATTRIBUTION
    assert decision.reason == pm.ExitReason.REJECT_DECLARED_NEGATIVE


def test_reject_terminal_without_conclusion_keeps_waiting():
    """守卫：判弃但调优结论未落盘（REJECT_EXHAUSTED 未交卷的形态）不得空手出
    相位——出口等的是结论，不是终态本身；缺卷仍走 handoff 反馈环。"""
    assert (
        decide_next_phase(
            _inputs(pm.OPERATOR_TUNING, op_state=om.REJECT, op_converged=False)
        )
        is None
    )
    # 结论在盘但 schema 拒收：同样不放行——schema 错误的出口是 handoff 反馈环
    # （交接文本带明细、agent 自纠重写），不是带着坏卷收口
    assert (
        decide_next_phase(
            _inputs(
                pm.OPERATOR_TUNING,
                op_state=om.REJECT,
                tuning_result_present=True,
                tuning_result_schema_ok=False,
                op_converged=False,
            )
        )
        is None
    )


def test_accept_terminal_skips_the_converged_wait():
    """对称夹角（B① 同刀收）：ACCEPT 终态＝判定已过结论门，converged=false 的
    如实申报（「还能再调但按停止准则收工」）不再堵出口——照正负号路由走
    REDEPLOY；负收益仍被 ≤0 防线拦下转次候选，两门与防线语义不变。
    收口侧守卫（11-04 批）：烧路径须给全「已测」事实（perf_measured=True）。"""
    decision = decide_next_phase(
        _inputs(
            pm.OPERATOR_TUNING,
            op_state=om.ACCEPT,
            tuning_result_present=True,
            tuning_result_schema_ok=True,
            op_converged=False,
            op_speedup_pct=0.025,
            critic_verdict="approve",
            comparison_present=True,
            op_precision_pass=True,
            perf_measured=True,
        )
    )
    assert decision is not None and decision.target == pm.REDEPLOY
    negative = decide_next_phase(
        _inputs(
            pm.OPERATOR_TUNING,
            op_state=om.ACCEPT,
            tuning_result_present=True,
            tuning_result_schema_ok=True,
            op_converged=False,
            op_speedup_pct=-1.7,
            critic_verdict="approve",
            comparison_present=True,
            op_precision_pass=True,
            perf_measured=True,
        )
    )
    assert negative is not None
    assert negative.target == pm.ATTRIBUTION
    assert negative.reason == pm.ExitReason.REJECT_NON_POSITIVE


def test_redeploy_verify_failure_goes_to_rollback():
    """三层生效验证失败 → ROLLBACK。"""
    decision = decide_next_phase(
        _inputs(
            pm.REDEPLOY,
            approval_satisfied=True,
            redeploy_log_present=True,
            redeploy_applied=True,
            service_healthy=True,
            effective_verified=False,
            effective_state_present=False,
        )
    )
    assert decision is not None
    assert decision.target == pm.ROLLBACK
    assert decision.reason == pm.ExitReason.VERIFY_FAILED


def test_redeploy_blocks_on_approval_denied():
    """审批未满足时进入 BLOCKED 等待人工处置，不得先行部署——重部署会改变
    线上服务状态，属不可自动回收的副作用。"""
    decision = decide_next_phase(_inputs(pm.REDEPLOY, approval_satisfied=False))
    assert decision is not None
    assert decision.blocked_reason == "BLOCKED_APPROVAL"


def test_redeploy_blocks_on_missing_service_registration():
    """RD-4 断供两态之一（10-31 1.95 r33~r35 实锤）：AI 会话手工路径起服
    不回写登记两件套，is_running 恒假使 RD 门停在 None——反复调会话它也补不了
    登记面，循环了三批才定位。登记缺席必须停泊说破指路，不烧 HANDOFF 循环。"""
    decision = decide_next_phase(
        _inputs(
            pm.REDEPLOY,
            approval_satisfied=True,
            redeploy_log_present=True,
            redeploy_applied=True,
            service_healthy=False,
            effective_verified=True,
            effective_state_present=True,
            serve_pid_present=False,
        )
    )
    assert decision is not None
    assert decision.blocked_reason == "BLOCKED_SERVICE_REGISTRATION_MISSING"


def test_redeploy_blocks_when_registered_service_is_dead():
    """RD-4 断供两态之二：登记在案、探活失败＝真服务问题，同样停泊报人处置，
    不回 None 烧 HANDOFF——会话对已交割的工作只会说「已交割不重发」。"""
    decision = decide_next_phase(
        _inputs(
            pm.REDEPLOY,
            approval_satisfied=True,
            redeploy_log_present=True,
            redeploy_applied=True,
            service_healthy=False,
            effective_verified=True,
            effective_state_present=True,
            serve_pid_present=True,
        )
    )
    assert decision is not None
    assert decision.blocked_reason == "BLOCKED_SERVICE_DOWN"


def test_e2e_blocks_on_bench_lock_mismatch():
    """EV-1：口径不一致直接 BLOCKED——数字作废优于结论含糊。"""
    decision = decide_next_phase(_inputs(pm.E2E_VALIDATE, bench_lock_match=False))
    assert decision is not None
    assert decision.blocked_reason == "BLOCKED_MEASUREMENT_MISMATCH"


def test_e2e_blocks_when_projection_params_missing():
    """EV-4 两态之「参数缺失」（115修 A → 结构口刀）：折算参数**双缺席**——
    run 级 projection 段不在、盘上推算也不齐（present 由 effective_
    projection_params 单源算出）——handler 无从派发 report.projection、EV-4
    只会恒假。静默空转停泊是 115 E2E 十二 tick 的实锤形状。须 BLOCKED 报人，
    detail 带修法（补段或补盘上件两出口）。"""
    inputs = _inputs(
        pm.E2E_VALIDATE,
        bench_lock_match=True,
        round_golden_present=True,
        round_perf_rounds=3,
        projection_report_present=False,
        round_json_present=True,
        round_schema_ok=True,
        round_json_current_producer=True,
    )
    decision = decide_next_phase(inputs)
    assert decision is not None
    assert decision.blocked_reason == "BLOCKED_PROJECTION_PARAMS_MISSING"
    assert "projection" in decision.detail and "resume" in decision.detail
    # 修法必须指到操作面：说「补段」不说「在哪补」＝补段无门（115 手术 B
    # 前置核验实锤——intent_json 外无任何注入面）
    assert "intent_json" in decision.detail


def test_e2e_projection_params_present_stays_in_failure_loop():
    """EV-4 两态之「任务失败环」：参数在场而报告不在＝派了没成，走既有重试/
    失败上限——谓词返回 None 让 tick 继续派发，不得误报参数缺失。"""
    inputs = _inputs(
        pm.E2E_VALIDATE,
        bench_lock_match=True,
        round_golden_present=True,
        round_perf_rounds=3,
        projection_report_present=False,
        projection_params_present=True,
        round_json_present=True,
        round_schema_ok=True,
        round_json_current_producer=True,
    )
    assert decide_next_phase(inputs) is None


def test_e2e_producer_stale_stays_schema_bad_still_blocks():
    """EV-5 三键合取后 ：1119 分支的两半：producer 失配＝产物**旧了**（不是
    坏了）——停留本阶段等 report.round_summary 重派刷新（None 自愈，不
    BLOCKED）；schema 不过＝产物坏了——照旧 BLOCKED_ROUND_ARTIFACT 报人。
    收窄前两态共用一个 BLOCKED 分支（EV-5 关且件在场），语义按病种分开后
    各自钉死，谁也不许漂回对方。"""
    inputs = _inputs(
        pm.E2E_VALIDATE,
        bench_lock_match=True,
        round_golden_present=True,
        round_perf_rounds=3,
        projection_report_present=True,
        round_json_present=True,
        round_schema_ok=True,
        round_json_current_producer=False,
    )
    assert decide_next_phase(inputs) is None

    inputs["round_schema_ok"] = False
    decision = decide_next_phase(inputs)
    assert decision is not None
    assert decision.blocked_reason == "BLOCKED_ROUND_ARTIFACT"


def test_decide_routes_by_verdict():
    """DECIDE 只做路由，verdict 由 decision.evaluate 计算。

    keep 判定须带 ``keep_materialized=True``（树已转正）：迁移门等物化完成后
    才放行——本用例测的是路由本身，物化门的「等待」形态在 test_keep.py。"""
    cont = decide_next_phase(
        _inputs(
            pm.DECIDE,
            verdict_action="continue",
            verdict_directive="keep",
            keep_materialized=True,
        )
    )
    assert cont is not None and cont.target == pm.PROFILE

    stop = decide_next_phase(
        _inputs(
            pm.DECIDE,
            verdict_action="stop_goal_reached",
            verdict_directive="keep",
            keep_materialized=True,
        )
    )
    assert stop is not None and stop.target == pm.CLOSE
    assert stop.reason == "stop_goal_reached"

    rb = decide_next_phase(
        _inputs(
            pm.DECIDE,
            verdict_action="rollback_then_continue",
            verdict_directive="rollback",
            rollback_done=False,
        )
    )
    assert rb is not None and rb.target == pm.ROLLBACK

    rb_done = decide_next_phase(
        _inputs(
            pm.DECIDE,
            verdict_action="rollback_then_continue",
            verdict_directive="rollback",
            rollback_done=True,
        )
    )
    assert rb_done is not None and rb_done.target == pm.PROFILE


def test_decide_strips_rollback_prefix_for_stop_reason():
    """rollback_then_stop_* 进 CLOSE 时 reason 去掉前缀，才能镜像为 stop_reason。"""
    decision = decide_next_phase(
        _inputs(
            pm.DECIDE,
            verdict_action="rollback_then_stop_no_gain",
            verdict_directive="rollback",
            rollback_done=True,
        )
    )
    assert decision is not None
    assert decision.target == pm.CLOSE
    assert decision.reason == "stop_no_gain"
    assert pm.is_stop_reason(decision.reason)


def test_decide_blocks_on_verdict_blocked():
    """判定脚本因轮次产物缺失或损坏而无法得出结论时进入 BLOCKED，
    不按"无收益"处理——两者应对措施完全不同。"""
    decision = decide_next_phase(_inputs(pm.DECIDE, verdict_action="blocked"))
    assert decision is not None
    assert decision.blocked_reason == "BLOCKED_ROUND_ARTIFACT"


def test_rollback_failure_blocks_not_continues():
    """回退失败必须 BLOCKED——不得带病进入下一轮。"""
    decision = decide_next_phase(
        _inputs(pm.ROLLBACK, rollback_executed=True, rollback_verified=False)
    )
    assert decision is not None
    assert decision.blocked_reason == "BLOCKED_ROLLBACK_FAILED"


def test_rollback_success_returns_to_decide():
    """回退执行且验证通过后回到 DECIDE 重新路由，由其决定继续下一轮还是结束。"""
    decision = decide_next_phase(
        _inputs(pm.ROLLBACK, rollback_executed=True, rollback_verified=True)
    )
    assert decision is not None
    assert decision.target == pm.DECIDE


def test_rollback_unavailable_blocks_with_distinct_wording():
    """① 三态的谓词面：观测不可得与确定未过的阻塞码相同
    （BLOCKED_ROLLBACK_FAILED——都卡在"复验没通过"这层），但文案分开——
    前者交人工观测后 --unblock resume，后者交人工比对回退目标与运行实现，
    处置方向完全不同。"""
    decision = decide_next_phase(
        _inputs(
            pm.ROLLBACK,
            rollback_executed=True,
            rollback_verified=False,
            rollback_unavailable=True,
            rollback_unavailable_note="maps：读不到 /proc/123/maps",
        )
    )
    assert decision is not None
    assert decision.blocked_reason == "BLOCKED_ROLLBACK_FAILED"
    assert "观测不可得" in decision.detail
    assert "读不到 /proc/123/maps" in decision.detail
    # 确定未过的文案不带"观测不可得"
    plain = decide_next_phase(
        _inputs(pm.ROLLBACK, rollback_executed=True, rollback_verified=False)
    )
    assert plain is not None
    assert "观测不可得" not in plain.detail


def test_freeze_reads_rollback_state_file(tmp_path):
    """state/rollback-N.json 是 RB-1/RB-2/rollback_done 的产出方（① 的收口件）
    ——此前三键无产出方（契约测试缺口清单记着），成功回退也走不出 ROLLBACK。"""
    import json

    run = tmp_path / "tuner-demo"
    (run / "state").mkdir(parents=True)
    (run / "state" / "rollback-1.json").write_text(
        json.dumps(
            {
                "round": 1,
                "executed": True,
                "verified": False,
                "verify_unavailable": True,
                "unavailable_note": "maps：读不到",
            }
        ),
        encoding="utf-8",
    )
    inputs = freeze_predicate_inputs(run, pm.ROLLBACK, 1)
    assert inputs["rollback_state_present"] is True
    assert inputs["rollback_executed"] is True
    assert inputs["rollback_verified"] is False
    # rollback_done＝执行过即 done（DECIDE 的路由依据）：若定义成 verified，
    # 复验不可得的轮会在 ROLLBACK ↔ DECIDE 之间弹环
    assert inputs["rollback_done"] is True
    assert inputs["rollback_unavailable"] is True
    assert inputs["rollback_unavailable_note"] == "maps：读不到"


def test_freeze_without_rollback_state_file_stays_pending(tmp_path):
    """无 state 文件的轮：RB 门保持待执行（RB-1 假），不误判已回退。"""
    run = tmp_path / "tuner-demo"
    run.mkdir()
    inputs = freeze_predicate_inputs(run, pm.ROLLBACK, 1)
    assert inputs["rollback_state_present"] is False
    assert inputs.get("rollback_executed") is None
    assert inputs.get("rollback_done") is None


# ---------------------------------------------------------------- 冻结输入


def test_freeze_reads_products(tmp_path):
    """freeze 是唯一 IO 点：把产物状态收集成纯数据。"""
    import json

    run = tmp_path / "tuner-demo"
    (run / "baseline" / "e2e" / "perf").mkdir(parents=True)
    (run / "baseline" / "e2e" / "accuracy").mkdir(parents=True)
    (run / "state").mkdir()
    (run / "baseline" / "baseline.json").write_text(
        json.dumps(
            {
                "throughput_median": 100.0,
                "bench_lock": {"seed": 0},
                "golden_baseline_consistency": 0.97,
            }
        ),
        encoding="utf-8",
    )
    for i in range(3):
        (run / "baseline" / "e2e" / "perf" / f"r{i}.json").write_text(
            "{}", encoding="utf-8"
        )
    (run / "baseline" / "e2e" / "accuracy" / "golden.json").write_text(
        "{}", encoding="utf-8"
    )
    (run / "baseline" / "serve.pid").write_text("1234", encoding="utf-8")

    inputs = freeze_predicate_inputs(run, pm.BASELINE, 1)
    assert inputs["baseline_present"] is True
    assert inputs["baseline_schema_ok"] is True
    assert inputs["baseline_perf_rounds"] == 3
    assert inputs["baseline_golden_present"] is True
    assert inputs["serve_pid_present"] is True


def test_freeze_accepts_extra_runtime_facts(tmp_path):
    """运行期事实（重试次数、审批状态等）无法从产物推导，由 handler 注入。"""
    run = tmp_path / "tuner-demo"
    run.mkdir()
    inputs = freeze_predicate_inputs(
        run, pm.BASELINE, 1, extra={"service_healthy": True, "baseline_retry_count": 1}
    )
    assert inputs["service_healthy"] is True
    assert inputs["baseline_retry_count"] == 1


def test_freeze_marks_missing_products(tmp_path):
    """空 run 目录下 freeze 须给出"产物不存在"的确定结论（布尔 False、计数 0），
    而非抛错或留空——谓词据此判定门禁不通过，无需再做存在性判断。"""
    run = tmp_path / "empty"
    run.mkdir()
    inputs = freeze_predicate_inputs(run, pm.INIT, 1)
    assert inputs["intent_present"] is False
    assert inputs["baseline_present"] is False
    assert inputs["baseline_perf_rounds"] == 0


def test_freeze_builds_round_lock_from_resolved_when_round_file_missing(tmp_path):
    """轮文件缺席时从 resolved 现算口径锁（刀③）——EV-1 幽灵的根因钉死。

    全新轮的首个摘要规划 tick 上 round-N.json 必然不存在（它由
    report.round_summary 自己写出），旧实现据此让比对返回 None，消费侧再把
    None 塌成 False——每个新轮都带着假 EV-1。resolved 现算的锁与摘要落盘的
    锁同源同值（state.bench_lock 一份构造两处用），此刻比出的结论与落盘后
    比同值。
    """
    import json

    run = tmp_path / "tuner-demo"
    (run / "baseline").mkdir(parents=True)
    (run / "baseline" / "baseline.json").write_text(
        json.dumps(
            {
                "throughput_median": 100.0,
                "bench_lock": {
                    "model_name": "demo",
                    "num_prompts": 16,
                    "batch_size": 4,
                    "input_len": 128,
                    "output_len": 128,
                    "metric": "output_throughput",
                },
                "golden_baseline_consistency": 0.97,
            }
        ),
        encoding="utf-8",
    )
    (run / "baseline" / "resolved.json").write_text(
        json.dumps(
            {
                "aisbench_args": {
                    "model_name": "demo",
                    "perf": {
                        "num_prompts": 16,
                        "batch_size": 4,
                        "input_len": 128,
                        "output_len": 128,
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    inputs = freeze_predicate_inputs(run, pm.E2E_VALIDATE, 1)
    assert inputs["round_json_present"] is False
    assert inputs["bench_lock_match"] is True
    assert inputs["bench_lock_mismatches"] == []


def test_freeze_fallback_lock_catches_config_drift(tmp_path):
    """resolved 现算不是恒真：口径真漂了照判不一致——这才是 EV-1 该拦的。

    真机形态：batch_size 4→16 吞吐天差地别。旧实现要等轮文件落盘才发现（而
    新轮首个 tick 上它必缺席）；刀③ 让派发时就比出来。
    """
    import json

    run = tmp_path / "tuner-demo"
    (run / "baseline").mkdir(parents=True)
    (run / "baseline" / "baseline.json").write_text(
        json.dumps(
            {
                "throughput_median": 100.0,
                "bench_lock": {
                    "model_name": "demo",
                    "num_prompts": 16,
                    "batch_size": 4,
                    "input_len": 128,
                    "output_len": 128,
                    "metric": "output_throughput",
                },
                "golden_baseline_consistency": 0.97,
            }
        ),
        encoding="utf-8",
    )
    (run / "baseline" / "resolved.json").write_text(
        json.dumps(
            {
                "aisbench_args": {
                    "model_name": "demo",
                    "perf": {
                        "num_prompts": 16,
                        "batch_size": 16,
                        "input_len": 128,
                        "output_len": 128,
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    inputs = freeze_predicate_inputs(run, pm.E2E_VALIDATE, 1)
    assert inputs["bench_lock_match"] is False
    assert any("batch_size" in m for m in inputs["bench_lock_mismatches"])


def test_freeze_leaves_bench_lock_unverifiable_when_no_aisbench_args(tmp_path):
    """resolved 在场但没有 aisbench_args 时锁为空、不进回退——留 None 交消费面
    记 unknown（刀③）。空锁不是"一致"：拿空锁当一致会让缺配置的 run 静默通过。"""
    import json

    run = tmp_path / "tuner-demo"
    (run / "baseline").mkdir(parents=True)
    (run / "baseline" / "baseline.json").write_text(
        json.dumps(
            {
                "throughput_median": 100.0,
                "bench_lock": {
                    "model_name": "demo",
                    "num_prompts": 16,
                    "batch_size": 4,
                    "input_len": 128,
                    "output_len": 128,
                    "metric": "output_throughput",
                },
                "golden_baseline_consistency": 0.97,
            }
        ),
        encoding="utf-8",
    )
    (run / "baseline" / "resolved.json").write_text(
        json.dumps({"tuning": {}}), encoding="utf-8"
    )
    inputs = freeze_predicate_inputs(run, pm.E2E_VALIDATE, 1)
    assert inputs["bench_lock_match"] is None


def test_operator_tuning_retires_the_threshold_keys(tmp_path):
    """OT-7 撤门后冻结输入不再产出门槛三键；收益仍落档作审计事实。

    门槛键的历史：曾从 agent 手抄读（两层同轮翻转），后归 resolved.json 单源
    reader，10-29 用户裁撤净收益门后整键退役——配置仍由 resolver 照旧落盘，
    但判定不再读它（真机 115 曾配了 20 也读成 0 的那份权威源，自此无消费方）。
    """
    import json

    run = tmp_path / "tuner-demo"
    (run / "baseline").mkdir(parents=True)
    tuning_dir = run / "round-1" / "tuning"
    tuning_dir.mkdir(parents=True)
    (run / "baseline" / "resolved.json").write_text(
        json.dumps({"tuning": {"op_gain_threshold_pct": 20.0}}),
        encoding="utf-8",
    )
    (tuning_dir / "comparison.md").write_text("# delta\n", encoding="utf-8")
    payload = {
        "round": 1,
        "op": "demo_op",
        "converged": True,
        "build_failed": False,
        "precision_pass": True,
        "declared_negative": False,
        "op_speedup_pct": 9.457,
        "gain_threshold_pct": 5.0,  # 九字段契约照收（档案对账用），判定不吃它
        "critic_verdict": "approve",
        "comparison": "round-1/tuning/comparison.md",
    }
    (tuning_dir / "tuning_result.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )
    inputs = freeze_predicate_inputs(run, pm.OPERATOR_TUNING, 1)
    assert inputs["op_speedup_pct"] == 9.457  # 审计事实仍落档
    for key in (
        "op_gain_threshold_pct",
        "op_gain_threshold_missing",
        "op_gain_above_threshold",
    ):
        assert key not in inputs
    # 键控审查版由 op freeze 经 _OP_PLANNER_KEYS 白名单并入（coordinator 面，
    # 第六案 11-02 接线）；本用例测门槛退役、不是测审查门，直注凑两门全过
    inputs["critic_verdict"] = "approve"
    # 配置在不在都放行：收口判定不再被门槛绊住
    assert decide_next_phase(inputs).target == pm.REDEPLOY


def test_operator_tuning_ignores_a_missing_threshold_config(tmp_path):
    """门槛配置缺失不再 BLOCKED——门已撤，resolved.json 没配也不影响收口。

    此前门槛读不到时 BLOCKED_MISSING_INPUT 停给人补配置（不兜 0、不烧候选
    的收紧刀）；10-29 用户裁撤净收益门后该分支整体退役。
    """
    import json

    run = tmp_path / "tuner-demo"
    (run / "baseline").mkdir(parents=True)
    tuning_dir = run / "round-1" / "tuning"
    tuning_dir.mkdir(parents=True)
    # resolved.json 存在但 tuning 节没配门槛——此前最常见的未配置形态
    (run / "baseline" / "resolved.json").write_text(
        json.dumps({"serve_command": ["vllm", "serve"]}),
        encoding="utf-8",
    )
    (tuning_dir / "comparison.md").write_text("# delta\n", encoding="utf-8")
    payload = {
        "round": 1,
        "op": "demo_op",
        "converged": True,
        "build_failed": False,
        "precision_pass": True,
        "declared_negative": False,
        "op_speedup_pct": 9.457,
        "gain_threshold_pct": 5.0,
        "critic_verdict": "approve",
        "comparison": "round-1/tuning/comparison.md",
    }
    (tuning_dir / "tuning_result.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )
    inputs = freeze_predicate_inputs(run, pm.OPERATOR_TUNING, 1)
    # 键控审查版由 coordinator 白名单并入（同上用例注记），单元面直注
    inputs["critic_verdict"] = "approve"
    assert decide_next_phase(inputs).target == pm.REDEPLOY
    # 未收敛（仍在迭代）时照旧停留
    payload["converged"] = False
    (tuning_dir / "tuning_result.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )
    inputs = freeze_predicate_inputs(run, pm.OPERATOR_TUNING, 1)
    assert decide_next_phase(inputs) is None


def test_operator_tuning_critic_reject_has_its_own_reason():
    """critic 否决与收益不达标是两种拒——档案里分得清，处置才分得开。

    真机 1.95 round 2：+8.299% 唯一过线真收益被 critic 拒，档案记的却是
    reject_below_threshold——对账时分不清是收益不够还是审查否决。

    收益给正（8.299 型真收益）：钉 critic 路由，正负号路由须先放行。
    收口侧守卫（11-04 批）：烧路径须给全「已测」事实——该形的 +8.299% 本就
    是实测数（perf_measured=True）。
    """
    common = dict(
        op_converged=True,
        comparison_present=True,
        op_precision_pass=True,
        op_speedup_pct=8.299,
        perf_measured=True,
    )
    decision = decide_next_phase(
        _inputs(pm.OPERATOR_TUNING, critic_verdict="reject", **common)
    )
    assert decision is not None
    assert decision.target == pm.ATTRIBUTION
    assert decision.reason == pm.ExitReason.REJECT_CRITIC
    # redirect 不在 OT-8 的放行词表里，但它有专门的回炉通道（op 层
    # CRITIC_REDIRECT），phase 层按不合入处理、理由与 reject 分开可辨
    decision = decide_next_phase(
        _inputs(pm.OPERATOR_TUNING, critic_verdict="redirect", **common)
    )
    assert decision is not None
    assert decision.reason == pm.ExitReason.REJECT_CRITIC


def _iteration_state(rounds, *, direction="lower", goal_pct=None, noise=5.0):
    """构造 ① 保底回桌判据所读的迭代状态（om.iteration_state 的产出形态）。"""
    return {
        "operator": "op",
        "baseline_us": 100.0,
        "goal": {
            "metric": "kernel_avg_us",
            "direction": direction,
            "goal_pct": goal_pct,
            "noise_band_pct": noise,
        },
        "rounds": rounds,
    }


def _round_row(index, *, precision="pass", delta=None, speedup=None):
    return {
        "round": index,
        "mechanism": f"m{index}",
        "precision": precision,
        "delta_pct": delta,
        "in_noise": delta is not None and abs(delta) <= 5.0,
        "after_us": None if delta is None else 100.0 / (1 + (speedup or 0) / 100),
        "speedup_pct": speedup,
    }


def test_operator_tuning_redirect_with_qualified_round_escorts():
    """① 保底回桌（10-30 拍板）：redirect 链走到头而有实测达标轮的候选不烧——
    送 E2E 复测终审，而不是随池转次候选。

    达标轮在历史（round 2）而链尾（round 3）未达标：goal_reached 只看最近
    一轮会漏掉它，保底判据正是历史任一轮。"""
    state = _iteration_state(
        [
            _round_row(1, delta=-1.2, speedup=1.2),
            _round_row(2, delta=-8.5, speedup=8.5),
            _round_row(3, delta=-0.3, speedup=0.3),
        ]
    )
    decision = decide_next_phase(
        _inputs(
            pm.OPERATOR_TUNING,
            op_converged=True,
            comparison_present=True,
            op_precision_pass=True,
            op_speedup_pct=8.5,
            critic_verdict="redirect",
            op_iteration_state=state,
        )
    )
    assert decision is not None
    assert decision.target == pm.REDEPLOY
    assert decision.reason == pm.ExitReason.ESCORT_FINAL_REVIEW
    assert "轮 2" in decision.detail


def test_operator_tuning_redirect_without_qualified_round_rejects():
    """① 保底的判据缺一不可：redirect 在场而无达标轮（全在噪声带内/精度没过）
    ——不保底，照旧转次候选。保底只认「收益真实在过」的形态。
    收口侧守卫（11-04 批）：烧路径须给全「已测」事实（perf_measured=True）。"""
    state = _iteration_state(
        [
            _round_row(1, delta=-1.2, speedup=1.2),
            _round_row(2, delta=-3.0, speedup=3.0),
        ]
    )
    decision = decide_next_phase(
        _inputs(
            pm.OPERATOR_TUNING,
            op_converged=True,
            comparison_present=True,
            op_precision_pass=True,
            op_speedup_pct=3.0,
            critic_verdict="redirect",
            op_iteration_state=state,
            perf_measured=True,
        )
    )
    assert decision is not None
    assert decision.target == pm.ATTRIBUTION
    assert decision.reason == pm.ExitReason.REJECT_CRITIC
    # 精度三种不入账（None）的轮同样不构成达标——幻影达标轮进不来保底
    state = _iteration_state([_round_row(1, precision=None, delta=-9.9, speedup=9.9)])
    decision = decide_next_phase(
        _inputs(
            pm.OPERATOR_TUNING,
            op_converged=True,
            comparison_present=True,
            op_precision_pass=True,
            op_speedup_pct=9.9,
            critic_verdict="redirect",
            op_iteration_state=state,
            perf_measured=True,
        )
    )
    assert decision is not None
    assert decision.reason == pm.ExitReason.REJECT_CRITIC


def test_operator_tuning_substantive_reject_does_not_escort():
    """① 保底只认 redirect（中间门）：verdict=reject 是实质否决——曾有达标轮
    也不保底，重测是否决过的东西是浪费 E2E 预算。收口侧守卫（11-04 批）后
    verdict=None（未受审）拆到 A 面用例——实质否决须给全「已测已审」事实
    （perf_measured=True）。"""
    state = _iteration_state([_round_row(2, delta=-8.5, speedup=8.5)])
    decision = decide_next_phase(
        _inputs(
            pm.OPERATOR_TUNING,
            op_converged=True,
            comparison_present=True,
            op_precision_pass=True,
            op_speedup_pct=8.5,
            critic_verdict="reject",
            op_iteration_state=state,
            perf_measured=True,
        )
    )
    assert decision is not None
    assert decision.target == pm.ATTRIBUTION
    assert decision.reason == pm.ExitReason.REJECT_CRITIC


def test_operator_tuning_stale_redirect_escorts_via_latest_key():
    """D'-扩（17 裁，11-02）：翻轮后收口形态——critic.json 现行版是旧轮
    redirect、edit_round 键控缺席（27B r002 serial 6 实锤形），保底触发面扩到
    非键控历史事实键 critic_latest_verdict：redirect 在案跨轮有效（与豁免门
    认旧章同族判例），历史达标行不烧。门不扩——OT-8 仍只认键控版。"""
    state = _iteration_state(
        [
            _round_row(1, delta=-8.5, speedup=8.5),
            _round_row(2, delta=-0.3, speedup=0.3),
        ]
    )
    decision = decide_next_phase(
        _inputs(
            pm.OPERATOR_TUNING,
            op_converged=True,
            comparison_present=True,
            op_precision_pass=True,
            op_speedup_pct=8.5,
            critic_latest_verdict="redirect",
            op_iteration_state=state,
        )
    )
    assert decision is not None
    assert decision.target == pm.REDEPLOY
    assert decision.reason == pm.ExitReason.ESCORT_FINAL_REVIEW
    assert "轮 1" in decision.detail


def test_operator_tuning_stale_reject_does_not_escort():
    """D'-扩负例：「历史 redirect」不救济「实质否决」——critic.json 现行版是
    reject（键控缺席、latest 摆 reject）时不保底，照旧 REJECT_CRITIC。
    收口侧守卫（11-04 批）A 面判据两键合缺：历史版在场＝审面开过＝审后
    否决，照烧（perf_measured=True 补全「已测」事实）；无 critic.json
    （latest 也不在）＝从未受审，拆到 A 面扣压、不再照烧。"""
    state = _iteration_state([_round_row(2, delta=-8.5, speedup=8.5)])
    decision = decide_next_phase(
        _inputs(
            pm.OPERATOR_TUNING,
            op_converged=True,
            comparison_present=True,
            op_precision_pass=True,
            op_speedup_pct=8.5,
            critic_latest_verdict="reject",
            op_iteration_state=state,
            perf_measured=True,
        )
    )
    assert decision is not None
    assert decision.target == pm.ATTRIBUTION
    assert decision.reason == pm.ExitReason.REJECT_CRITIC


def test_operator_tuning_declared_verdict_does_not_gate():
    """第六案单元回归：申报值改落 declared_critic_verdict 后不再顶 OT-8——
    只有 declared approve 而无键控版（机器审查从未 approve）时不放行；键控
    approve 在案时照走 ACCEPT，两键并存不冲突（各有唯一写入方）。
    收口侧守卫（11-04 批）后的处置变迁：declared-only＝审面从未开过
    （两键合缺）＝未受审——不再照烧（原 REJECT_CRITIC），改扣压留 pending、
    反馈环让审面真开（防回归点不变：申报永远不顶门，两路都不进 REDEPLOY）。"""
    common = dict(
        op_converged=True,
        comparison_present=True,
        op_precision_pass=True,
        op_speedup_pct=8.5,
        perf_measured=True,
    )
    decision = decide_next_phase(
        _inputs(pm.OPERATOR_TUNING, declared_critic_verdict="approve", **common)
    )
    assert decision is None  # 未受审扣压：不烧、不放行，等审面真开
    decision = decide_next_phase(
        _inputs(
            pm.OPERATOR_TUNING,
            declared_critic_verdict="approve",
            critic_verdict="approve",
            **common,
        )
    )
    assert decision is not None
    assert decision.target == pm.REDEPLOY
    assert decision.reason == pm.ExitReason.ACCEPT


def test_operator_tuning_negative_gain_precedes_escort():
    """① 定案「非负收益」：净 ≤0 的收口不属保底面——正负号路由在前，redirect
    ＋达标轮也拦不回。115 round-4 缺陷实例的防线不因保底松动。
    收口侧守卫（11-04 批）：烧路径须给全「已测」事实（perf_measured=True）。"""
    state = _iteration_state([_round_row(2, delta=-8.5, speedup=8.5)])
    for gain in (-5.9, 0.0):
        decision = decide_next_phase(
            _inputs(
                pm.OPERATOR_TUNING,
                op_converged=True,
                comparison_present=True,
                op_precision_pass=True,
                op_speedup_pct=gain,
                critic_verdict="redirect",
                op_iteration_state=state,
                perf_measured=True,
            )
        )
        assert decision is not None, f"gain={gain}"
        assert decision.target == pm.ATTRIBUTION, f"gain={gain}"
        assert decision.reason == pm.ExitReason.REJECT_NON_POSITIVE, f"gain={gain}"


def test_operator_tuning_run1_incident_withholds_the_burn():
    """收口扣押·run #1 事故正形态钉（27B r1 MatMulV2，11-04 批）：

    op.edit-0027 contract_violation（先测后提拒、恢复指令明确可执行）→agent
    未走 in-error 恢复即 ok:true 262 turns 收工→读数 measured_diff_sha256=
    null（无章）→审面零开张（OT-8 false）→declared 申报 advise「不构成
    reject」——四个机器事实零核对，OT-8 fail-closed 把「从未受审」混「审后
    否决」按「测过」语义烧进 rejected 桶（run 级死亡、逼出整个复选 run）。
    三门全开（B 欠账/C 无章/A 未受审）下收口判卷必须扣压：候选留 pending、
    轮次留 OPERATOR_TUNING 等反馈环补账——对照形：三面全清后同样的 critic
    缺席才照烧（fail-closed 语义不变，只是「没审过」不再冒充「审后否决」）。
    """
    incident = dict(
        op_converged=True,
        comparison_present=True,
        op_precision_pass=True,
        op_speedup_pct=1.263,  # 正收益——sign 路放行、critic 路收口
        op_unresolved_contracts=("op.edit",),
    )
    decision = decide_next_phase(_inputs(pm.OPERATOR_TUNING, **incident))
    assert decision is None  # B+C+A 全在：两路都不烧
    # 逐面拆开也各扣各的：只有 A（审面零开张）
    decision = decide_next_phase(
        _inputs(
            pm.OPERATOR_TUNING,
            op_converged=True,
            comparison_present=True,
            op_precision_pass=True,
            op_speedup_pct=1.263,
            perf_measured=True,
        )
    )
    assert decision is None
    # 只有 C（读数无章）
    decision = decide_next_phase(
        _inputs(
            pm.OPERATOR_TUNING,
            op_converged=True,
            comparison_present=True,
            op_precision_pass=True,
            op_speedup_pct=1.263,
            critic_verdict="reject",
        )
    )
    assert decision is None


def test_operator_tuning_contract_debt_withholds_sign_burn():
    """收口扣押·B 面 sign 路：欠账未清的负收益申报不烧。

    「测过且负」才配烧进 rejected 桶；本轮机器拒过的交付还没被满足（先测
    后提拒而未走恢复即收工）就申报负收益＝收口形态写错，机器防线不改判、
    改扣压（反馈环重调 agent 清账或如实走 ⑥e）。对照：同形欠账清了照烧
    （存量 REJECT_NON_POSITIVE 语义不变）。
    """
    common = dict(
        op_converged=True,
        comparison_present=True,
        op_precision_pass=True,
        op_speedup_pct=-1.713,
        critic_verdict="approve",
        perf_measured=True,
    )
    decision = decide_next_phase(
        _inputs(
            pm.OPERATOR_TUNING,
            op_unresolved_contracts=("op.edit",),
            **common,
        )
    )
    assert decision is None  # 欠账扣 sign 路
    decision = decide_next_phase(_inputs(pm.OPERATOR_TUNING, **common))
    assert decision is not None
    assert decision.reason == pm.ExitReason.REJECT_NON_POSITIVE


def test_operator_tuning_unstamped_negative_withholds():
    """收口扣押·C 面 sign 路：无章读数的负收益申报不烧。

    判卷背书读数没有同指纹机器 perf 章＝该编辑从未被机器按新栈测过
    （freeze 指纹对账口径：对不上账＝未测过）——正负号没有测量基础，
    烧了就是把噪声/幻影读数当实测负收益记进档案（run #1 的读数
    measured_diff_sha256=null 正是此形）。对照：有章照烧。
    """
    common = dict(
        op_converged=True,
        comparison_present=True,
        op_precision_pass=True,
        op_speedup_pct=-1.713,
        critic_verdict="approve",
    )
    decision = decide_next_phase(_inputs(pm.OPERATOR_TUNING, **common))
    assert decision is None  # 无章扣 sign 路
    decision = decide_next_phase(
        _inputs(pm.OPERATOR_TUNING, perf_measured=True, **common)
    )
    assert decision is not None
    assert decision.reason == pm.ExitReason.REJECT_NON_POSITIVE


# ------------------------------------------- ③ 准入禁令的冻结面（10-30 晚拍板）


def _write_selected_pool(run: Path, round_no: int = 1) -> Path:
    """构造「已选定一个候选」的最小合规归因轮产物。

    selected 的 demo_op 带 source/shape（schema 对 selected 的硬要求），
    另给一个 pending 的 other_op——禁令只看 selected 交集，它用来钉这个边界。
    """
    import json

    path = run / f"round-{round_no}" / "hotspots.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "round": round_no,
                "non_operator": False,
                "candidates": [
                    {
                        "op": "demo_op",
                        "source": "vllm-ascend",
                        "dsl": "triton",
                        "status": "selected",
                        "score_pct": 13.3,
                        "source_path": "/src/demo.py",
                        "shapes_topn": [["8,157", "int64"]],
                    },
                    {
                        "op": "other_op",
                        "source": "vllm-ascend",
                        "status": "pending",
                        "score_pct": 9.1,
                        "source_path": "/src/other.py",
                        "shapes_topn": [["4,64", "int32"]],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    return path


def _write_rejected_archive(run: Path, entries: dict) -> Path:
    """构造 run 级拒证档案 state/rejected_ops.json（结转单点累积的落盘形态）。"""
    import json

    path = run / "state" / "rejected_ops.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(entries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return path


def test_freeze_flags_readmission_from_rejected_archive(tmp_path):
    """拒证档案里有 selected 同名且拒因非 env_or_build → 冻结面报
    readmission_banned（只含 selected 交集），readmission_ok=False。

    拒证必须读 run 级累积档案：池条目的拒因会被 agent 重新归因的整池重写
    覆盖、历史轮留档又是拒绝前的 selected 形态——都拿不到跨轮拒证。
    """
    import json

    run = tmp_path / "tuner-demo"
    (run / "baseline").mkdir(parents=True)
    (run / "baseline" / "resolved.json").write_text(
        json.dumps({"tuning": {"candidate_readmission_ban": True}}),
        encoding="utf-8",
    )
    _write_selected_pool(run)
    _write_rejected_archive(
        run,
        {
            "demo_op": {"round": 1, "reason": "reject_critic"},
            "other_op": {"round": 1, "reason": "reject_critic"},
        },
    )
    inputs = freeze_predicate_inputs(run, pm.ATTRIBUTION, 1)
    # other_op 拒证在案但本轮是 pending：禁令只拦被重新选中的
    assert inputs["readmission_banned"] == ["demo_op"]
    assert inputs["readmission_ok"] is False
    assert inputs["readmission_ban_enabled"] is True


def test_freeze_readmission_env_or_build_exception(tmp_path):
    """例外拒因可复活：env_or_build 拒的是现场（环境/工程），修好后该候选
    该能回来——freeze 侧剔除该拒因，AT-4 放行。拒因在案机器可判。"""
    run = tmp_path / "tuner-demo"
    _write_selected_pool(run)
    _write_rejected_archive(
        run, {"demo_op": {"round": 1, "reason": "reject_env_or_build"}}
    )
    inputs = freeze_predicate_inputs(run, pm.ATTRIBUTION, 1)
    assert inputs["readmission_banned"] == []
    assert inputs["readmission_ok"] is True


def test_freeze_readmission_below_threshold_exception(tmp_path):
    """2a 杠下不丢档：杠下拒因同样豁免禁令——「测过、收益不达杠」非判死，
    可能是基线失真的误杀（真机 1.95 serial 28：+10.318% 被漂移基线毙掉，
    净树真改善 ~22.4% 过杠）。读面豁免对旧档案追溯生效：升级前以
    reject_below_threshold 落档的候选自动解锁。档案条目多出的 reject_facts
    （读数与 patch 定位）不干扰禁令计算——读面只认 reason。"""
    run = tmp_path / "tuner-demo"
    _write_selected_pool(run)
    _write_rejected_archive(
        run,
        {
            "demo_op": {
                "round": 1,
                "reason": "reject_below_threshold",
                "reject_facts": {
                    "speedup_pct": 10.318,
                    "baseline_us": 630.674,
                    "after_us": 565.601,
                    "edit_round": 2,
                    "patch": "round-1/tuning/demo_op/rounds/2/patch.diff",
                },
            },
            # 混合档案：critic 判死类在案但本轮未被重选——禁令只拦被重新
            # 选中的（选了它照样禁，见 test_freeze_flags_readmission_from_
            # rejected_archive）
            "other_op": {"round": 1, "reason": "reject_critic"},
        },
    )
    inputs = freeze_predicate_inputs(run, pm.ATTRIBUTION, 1)
    assert inputs["readmission_banned"] == []
    assert inputs["readmission_ok"] is True


def _write_cann_selected_pool(run: Path, round_no: int = 1, grant: dict | None = None):
    """「TOP1 是待取源码的 CANN 内置候选」的最小合规归因轮产物——
    source=cann 词表值＋needs_external_source 软标记、无 source_path；
    grant 给定时落盘 cann_clone_grant 记录（granted/时间/原话摘要）。"""
    import json

    path = run / f"round-{round_no}" / "hotspots.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "round": round_no,
        "non_operator": False,
        "candidates": [
            {
                "op": "MatMulV2",
                "source": "cann",
                "dsl": "ascendc",
                "status": "selected",
                "score_pct": 30.21,
                "needs_external_source": True,
                "shapes_topn": [["16,256", "float16"]],
            }
        ],
    }
    if grant is not None:
        data["cann_clone_grant"] = grant
    path.write_text(json.dumps(data), encoding="utf-8")


def test_freeze_reads_cann_grant_faces(tmp_path):
    """② grant 停点的冻结读面全部来自落盘事实（可离线重放）：预授权读
    frozen tuning、CANN 双标记与授权记录读本轮 hotspots.json——软字段
    （needs_external_source/cann_clone_grant）过 schema，不破坏 AT-1。"""
    import json

    run = tmp_path / "tuner-demo"
    (run / "baseline").mkdir(parents=True)
    (run / "baseline" / "resolved.json").write_text(
        json.dumps({"tuning": {"cann_auto_clone": False}}), encoding="utf-8"
    )
    grant = {"granted": True, "time": "2026-10-30", "note": "用户原话摘要"}
    _write_cann_selected_pool(run, grant=grant)
    inputs = freeze_predicate_inputs(run, pm.ATTRIBUTION, 1)
    assert inputs["hotspots_schema_ok"] is True
    assert inputs["cann_auto_clone"] is False
    assert inputs["selected_needs_external_source"] is True
    assert inputs["selected_has_source_path"] is False
    assert inputs["selected_source"] == "cann"
    assert inputs["cann_clone_grant"] == grant


def test_freeze_absent_cann_auto_clone_means_not_preauthorized(tmp_path):
    """旧盘冻结面缺字段＝未预授权（与 skill 判定面「字段缺失走第 3 条」同
    口径）——缺省只在 config 源头补（resolve_e2e_config 已翻 True），读点不
    补，「新默认只对装后新 run 生效」由此实现。"""
    import json

    run = tmp_path / "tuner-demo"
    (run / "baseline").mkdir(parents=True)
    (run / "baseline" / "resolved.json").write_text(
        json.dumps({"tuning": {}}), encoding="utf-8"
    )
    _write_cann_selected_pool(run)
    inputs = freeze_predicate_inputs(run, pm.ATTRIBUTION, 1)
    assert inputs["cann_auto_clone"] is False


def test_freeze_cann_auto_clone_true_when_frozen(tmp_path):
    """config 冻结面带 true＝已预授权——AT-7 对 CANN 候选不拦，会话按时序
    分支②直接克隆。"""
    import json

    run = tmp_path / "tuner-demo"
    (run / "baseline").mkdir(parents=True)
    (run / "baseline" / "resolved.json").write_text(
        json.dumps({"tuning": {"cann_auto_clone": True}}), encoding="utf-8"
    )
    _write_cann_selected_pool(run)
    inputs = freeze_predicate_inputs(run, pm.ATTRIBUTION, 1)
    assert inputs["cann_auto_clone"] is True


def test_freeze_counts_under_threshold_as_not_live(tmp_path):
    """2a 杠下不丢档：降级条目计入非活集合（candidates_blocked_or_exhausted）
    ——判定库据此分得清「池里还有活候选」与「池全降级」；池全杠下（无
    pending 无 selected）照走 CANDIDATES_EXHAUSTED，不空转等复活条目。"""
    import json

    run = tmp_path / "tuner-demo"
    round_dir = run / "round-1"
    round_dir.mkdir(parents=True)
    (round_dir / "hotspots.json").write_text(
        json.dumps(
            {
                "round": 1,
                "non_operator": False,
                "candidates": [
                    {
                        "op": "demo_op",
                        "source": "vllm-ascend",
                        "status": "under_threshold",
                        "score_pct": 13.3,
                        "rejected_in_round": 1,
                        "reject_reason": "reject_below_threshold",
                    },
                    {
                        "op": "other_op",
                        "source": "vllm-ascend",
                        "status": "under_threshold",
                        "score_pct": 9.1,
                        "rejected_in_round": 1,
                        "reject_reason": "reject_below_threshold",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    inputs = freeze_predicate_inputs(run, pm.ATTRIBUTION, 1)
    assert inputs["candidates_pending"] == 0
    assert inputs["candidates_blocked_or_exhausted"] == 2
    # 池全降级＝无活候选：耗尽路由照走（键在 pending/selected）
    decision = decide_next_phase(
        _inputs(
            pm.ATTRIBUTION,
            hotspots_present=True,
            hotspots_schema_ok=True,
            non_operator_bottleneck=False,
            candidates_selected=[],
            candidates_pending=0,
        )
    )
    assert decision is not None
    assert decision.target == pm.DECIDE
    assert decision.reason == pm.ExitReason.CANDIDATES_EXHAUSTED


def test_freeze_readmission_without_archive(tmp_path):
    """无拒证档案（首归因轮的常态）→ 不设禁令，照常放行。"""
    run = tmp_path / "tuner-demo"
    _write_selected_pool(run)
    inputs = freeze_predicate_inputs(run, pm.ATTRIBUTION, 1)
    assert inputs["readmission_banned"] == []
    assert inputs["readmission_ok"] is True


def test_freeze_readmission_ban_flag_reads_resolved_tuning(tmp_path):
    """禁令开关落 e2e_config.yaml 的 tuning 节、随 resolved.json 冻结落盘
    （单 flag 单 owner，freeze 是唯一读点）：调试期置关即放行。

    命中名单照算（审计事实），拦不拦由开关终值说话。
    """
    import json

    run = tmp_path / "tuner-demo"
    (run / "baseline").mkdir(parents=True)
    (run / "baseline" / "resolved.json").write_text(
        json.dumps({"tuning": {"candidate_readmission_ban": False}}),
        encoding="utf-8",
    )
    _write_selected_pool(run)
    _write_rejected_archive(
        run, {"demo_op": {"round": 1, "reason": "reject_critic"}}
    )
    inputs = freeze_predicate_inputs(run, pm.ATTRIBUTION, 1)
    assert inputs["readmission_ban_enabled"] is False
    assert inputs["readmission_banned"] == ["demo_op"]
    assert inputs["readmission_ok"] is True


def test_freeze_readmission_ban_defaults_on_without_flag(tmp_path):
    """resolved.json 没配该键（旧配置升级前形态）→ 缺省开：禁令仍生效。
    resolver 落盘有 DEFAULT_TUNING_ARGS 兜底，此处钉的是 freeze 侧缺省。"""
    import json

    run = tmp_path / "tuner-demo"
    (run / "baseline").mkdir(parents=True)
    (run / "baseline" / "resolved.json").write_text(
        json.dumps({"tuning": {"op_gain_threshold_pct": 5.0}}),
        encoding="utf-8",
    )
    _write_selected_pool(run)
    _write_rejected_archive(
        run, {"demo_op": {"round": 1, "reason": "reject_critic"}}
    )
    inputs = freeze_predicate_inputs(run, pm.ATTRIBUTION, 1)
    assert inputs["readmission_ban_enabled"] is True
    assert inputs["readmission_ok"] is False
