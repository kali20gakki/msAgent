"""阶段机测试：迁移表穷举、单写者约束、BLOCKED 语义。

覆盖 `phases/model.py` 的迁移表与两套 reason 词汇，以及 `phases/machine.py` 的
`advance` 与 `unblock`。

迁移表是迁移的唯一权威，故**用例源即表本身**——穷举全部 (from, to) 组合，表内
必通、表外必拒。新增阶段或改动迁移关系时，用例随之自动覆盖，无需手工补充。
"""

from __future__ import annotations

import pytest

from msagent.tuner_orchestrator.phases import model as pm
from msagent.tuner_orchestrator.phases.machine import (
    IllegalTransition,
    PhaseMachine,
    hangs_pre_round_shift,
    rolls_round,
)
from msagent.tuner_orchestrator.phases.model import Decision, PhaseState

# ---------------------------------------------------------------- 迁移表


def test_every_phase_has_transition_entry():
    """每个阶段都要在迁移表里有条目（漏了会在 advance 时静默拒绝一切目标）。"""
    for phase in pm.PHASES:
        assert phase in pm.TRANSITIONS, f"{phase} 缺迁移表条目"


def test_close_is_terminal():
    """CLOSE 为终态，迁移表中不得存在任何后继目标。"""
    assert pm.TRANSITIONS[pm.CLOSE] == frozenset()


def test_blocked_can_return_to_any_flow_phase():
    """BLOCKED 是停车态：解除后可回到任意流程阶段（目标由 blocked_from 决定）。"""
    assert pm.TRANSITIONS[pm.BLOCKED] == frozenset(set(pm.PHASES) - {pm.BLOCKED})


def test_every_phase_except_close_can_reach_blocked():
    """除终态外每个阶段都要能进 BLOCKED——否则该阶段的故障无处可去。"""
    for phase in pm.PHASES:
        if phase in (pm.CLOSE, pm.BLOCKED):
            continue
        assert pm.BLOCKED in pm.TRANSITIONS[phase], f"{phase} 无法进入 BLOCKED"


@pytest.mark.parametrize("source", sorted(pm.PHASES))
@pytest.mark.parametrize("target", sorted(pm.PHASES))
def test_transition_legality_matches_table(source, target):
    """穷举 (from, to)：表内合法、表外非法——以表为唯一真相。"""
    expected = target in pm.TRANSITIONS.get(source, frozenset())
    assert pm.is_legal_transition(source, target) is expected


@pytest.mark.parametrize("source", sorted(pm.PHASES))
@pytest.mark.parametrize("target", sorted(pm.PHASES))
def test_advance_rejects_illegal_transitions(source, target):
    """advance 只接受表内目标，表外抛 IllegalTransition。"""
    machine = PhaseMachine(PhaseState(phase=source))
    decision = Decision(target=target, reason="test")
    if pm.is_legal_transition(source, target):
        machine.advance(decision)
        assert machine.phase == target
    else:
        with pytest.raises(IllegalTransition):
            machine.advance(decision)
        assert machine.phase == source, "非法迁移不得改变阶段"


def test_pre_round_shift_hook_predicate_matches_the_ruling():
    """「轮转移前」hook 挂在 DECIDE 判卷完成时（continue 与终局**两态皆挂**
    ＝出 DECIDE 的全部非 BLOCKED 边）＋全部换轮边；其余边一律不挂——含
    OT→REDEPLOY 保底回桌阴性对照与全部 BLOCKED 停车边（停车态归 resume）。
    对全迁移表穷举＝谓词判据漂移即翻红（表动用例自动跟随）。"""
    for source, targets in sorted(pm.TRANSITIONS.items()):
        for target in targets:
            # 挂点＝出 DECIDE 的全部非 BLOCKED 边 ∪ rolls_round 换轮边族
            # （kernel→DOMAIN 进域/DOMAIN→DOMAIN 换域/DOMAIN→E′ 宏 reloop——
            # 进域前维持一次热点中性先验恰是 brief.shared_evidence 的取材面）
            expected = (source == pm.DECIDE and target != pm.BLOCKED) or rolls_round(
                source, target
            )
            got = hangs_pre_round_shift(source, target)
            assert got is expected, (
                f"{source} → {target} 期望挂点={expected}、实际 {got}"
                "（DECIDE 非 BLOCKED 全出边∪换轮边族）"
            )


# ---------------------------------------------------------------- 关键迁移语义


def test_decide_to_e_prime_opens_new_round():
    """DECIDE → E′ 是换轮边（keep_continue 开下一候选弧），轮号递增。"""
    machine = PhaseMachine(PhaseState(phase=pm.DECIDE, round_no=2))
    machine.advance(
        Decision(target=pm.E_PRIME_REPROFILE, reason=pm.ExitReason.KEEP_CONTINUE)
    )
    assert machine.round_no == 3


def test_other_transitions_keep_round_no():
    """非宏循环边界的迁移不得改变轮号，否则本轮产物会被归档至错误的轮次目录。"""
    machine = PhaseMachine(PhaseState(phase=pm.E2E_VALIDATE, round_no=2))
    machine.advance(Decision(target=pm.DECIDE, reason=pm.ExitReason.MEASURED))
    assert machine.round_no == 2


# ------------------------------------------------ 换候选即换轮（#32）


def test_ot_reject_back_to_f_distill_opens_new_round():
    """OT 拒绝回流同样递增轮号——换候选即换轮。

    调优产物、任务账与调起预算全按轮键控：换候选不换轮，旧候选的
    tuning_result 与 selected 原样顶着新候选两边的门，同轮对踢串
    正是这么来的。
    """
    machine = PhaseMachine(PhaseState(phase=pm.OPERATOR_TUNING, round_no=1))
    machine.advance(
        Decision(target=pm.F_DISTILL, reason=pm.ExitReason.REJECT_BELOW_THRESHOLD)
    )
    assert machine.round_no == 2


def test_ot_accept_keeps_round_no():
    """达标放行 REDEPLOY 不换轮——轮的边界是"换候选"，不是"离开调优阶段"。"""
    machine = PhaseMachine(PhaseState(phase=pm.OPERATOR_TUNING, round_no=2))
    machine.advance(Decision(target=pm.REDEPLOY, reason=pm.ExitReason.ACCEPT))
    assert machine.round_no == 2


def test_g_plan_selection_keeps_round_no():
    """G 派生选定候选进 OT 不换轮——换轮只发生在拒绝回流那一步。"""
    machine = PhaseMachine(PhaseState(phase=pm.G_PLAN, round_no=2))
    machine.advance(
        Decision(target=pm.OPERATOR_TUNING, reason=pm.ExitReason.CANDIDATE_SELECTED)
    )
    assert machine.round_no == 2


# ------------------------------------------------ 对踢熔断的判定输入（#32）


def _history_entry(frm: str, to: str, reason: str, round_no: int = 1) -> dict:
    """出：一条最简迁移史条目——``pingpong_streak`` 只读 from/to/reason/round_no。"""
    return {"from": frm, "to": to, "reason": reason, "round_no": round_no}


def test_pingpong_streak_counts_prior_same_form_in_tail_alternation():
    """尾部交替串里数同形态迁移：此前已有两次 OT→F(reject)，本次是第 3 次。

    迁移史为机制测试合成的两相交替（实际回链经 G 派生，四步一循环）——
    本组用例只测计数判据，不测边合法性。
    """
    state = PhaseState(phase=pm.OPERATOR_TUNING, round_no=1)
    state.history += [
        _history_entry(pm.F_DISTILL, pm.OPERATOR_TUNING, "candidate_selected"),
        _history_entry(pm.OPERATOR_TUNING, pm.F_DISTILL, "reject_below_threshold"),
        _history_entry(pm.F_DISTILL, pm.OPERATOR_TUNING, "candidate_selected"),
        _history_entry(pm.OPERATOR_TUNING, pm.F_DISTILL, "reject_below_threshold"),
        _history_entry(pm.F_DISTILL, pm.OPERATOR_TUNING, "candidate_selected"),
    ]
    machine = PhaseMachine(state)
    streak = machine.pingpong_streak(
        Decision(target=pm.F_DISTILL, reason="reject_below_threshold")
    )
    assert streak == 2


def test_pingpong_streak_is_zero_once_round_moved():
    """轮号动过即结构性进展：合法的多次换候选各有各的轮，不算对踢。

    每次 OT 拒绝都开新轮，同形态迁移天然分处不同轮——熔断不得拦它，
    否则候选一多必误伤（这正是熔断条件里"轮号未动"的存在理由）。
    """
    state = PhaseState(phase=pm.OPERATOR_TUNING, round_no=3)
    state.history += [
        _history_entry(pm.F_DISTILL, pm.OPERATOR_TUNING, "candidate_selected", 1),
        _history_entry(pm.OPERATOR_TUNING, pm.F_DISTILL, "reject_below_threshold", 1),
        _history_entry(pm.F_DISTILL, pm.OPERATOR_TUNING, "candidate_selected", 2),
        _history_entry(pm.OPERATOR_TUNING, pm.F_DISTILL, "reject_below_threshold", 2),
        _history_entry(pm.F_DISTILL, pm.OPERATOR_TUNING, "candidate_selected", 3),
    ]
    machine = PhaseMachine(state)
    streak = machine.pingpong_streak(
        Decision(target=pm.F_DISTILL, reason="reject_below_threshold")
    )
    assert streak == 0


def test_pingpong_streak_is_zero_for_self_loop():
    """自环不计：同阶段重入（如 G 派生跳过不可用候选）是设计内的合法重复。"""
    state = PhaseState(phase=pm.G_PLAN, round_no=1)
    state.history += [
        _history_entry(pm.G_PLAN, pm.G_PLAN, "next_candidate")
    ] * 5
    machine = PhaseMachine(state)
    streak = machine.pingpong_streak(
        Decision(target=pm.G_PLAN, reason="next_candidate")
    )
    assert streak == 0


def test_pingpong_streak_stops_at_broken_chain():
    """串断了就停：中间夹过别的迁移，更早的同形态不算连续。"""
    state = PhaseState(phase=pm.OPERATOR_TUNING, round_no=1)
    state.history += [
        _history_entry(pm.OPERATOR_TUNING, pm.F_DISTILL, "reject_below_threshold"),
        _history_entry(pm.DECIDE, pm.E_PRIME_REPROFILE, "keep_continue"),  # 交替串在此断开
        _history_entry(pm.F_DISTILL, pm.OPERATOR_TUNING, "candidate_selected"),
        _history_entry(pm.OPERATOR_TUNING, pm.F_DISTILL, "reject_below_threshold"),
        _history_entry(pm.F_DISTILL, pm.OPERATOR_TUNING, "candidate_selected"),
    ]
    machine = PhaseMachine(state)
    streak = machine.pingpong_streak(
        Decision(target=pm.F_DISTILL, reason="reject_below_threshold")
    )
    # 尾部三步连续：同形态只数到 1 次，串外的第 1 条不并账
    assert streak == 1


def test_pingpong_streak_counts_only_the_same_reason():
    """同方向不同原因的迁移延续串但不计数——形态是 (from, to, reason) 三元组。"""
    state = PhaseState(phase=pm.OPERATOR_TUNING, round_no=1)
    state.history += [
        _history_entry(pm.F_DISTILL, pm.OPERATOR_TUNING, "candidate_selected"),
        _history_entry(pm.OPERATOR_TUNING, pm.F_DISTILL, "reject_env_or_build"),
        _history_entry(pm.F_DISTILL, pm.OPERATOR_TUNING, "candidate_selected"),
        _history_entry(pm.OPERATOR_TUNING, pm.F_DISTILL, "reject_below_threshold"),
        _history_entry(pm.F_DISTILL, pm.OPERATOR_TUNING, "candidate_selected"),
    ]
    machine = PhaseMachine(state)
    streak = machine.pingpong_streak(
        Decision(target=pm.F_DISTILL, reason="reject_below_threshold")
    )
    # reject_env_or_build 那次同方向不同原因：串没断，但不并进本形态的账
    assert streak == 1


# ------------------------------------------------ 自环重入判据（1.95 r2 空转）


def test_self_loop_repeated_requires_a_prior_identical_self_loop():
    """尾部紧邻同轮号同 reason 的自环才算重入：首次自环（此前是正常迁入）不是。

    禁令自环可每 tick 落一条、数百连转零任务。判据只认「未变下的重来」——
    第一次自环照常 apply 落历史（审计有痕），第二次同形态才转起会话/停交接，
    而不是每次都拦（跳过不可用候选的合法自环首次落账权由此保住）。
    """
    state = PhaseState(phase=pm.G_PLAN, round_no=2)
    state.history.append(_history_entry(pm.OPERATOR_TUNING, pm.F_DISTILL, "reject_declared_negative", 1))
    machine = PhaseMachine(state)
    decision = Decision(target=pm.G_PLAN, reason=pm.ExitReason.NEXT_CANDIDATE)
    assert machine.self_loop_repeated(decision) is False
    machine.advance(decision)  # 首次自环：apply 落账
    assert machine.self_loop_repeated(decision) is True  # 未变再来：重入


def test_self_loop_repeated_breaks_on_other_reason_or_round():
    """异 reason 自环或换过轮号都算「中间发生过事」：判据从「未变」退成「像」，不拦。"""
    state = PhaseState(phase=pm.G_PLAN, round_no=2)
    machine = PhaseMachine(state)
    machine.advance(Decision(target=pm.G_PLAN, reason="other_cause"))
    assert (
        machine.self_loop_repeated(
            Decision(target=pm.G_PLAN, reason=pm.ExitReason.NEXT_CANDIDATE)
        )
        is False
    )
    state2 = PhaseState(phase=pm.G_PLAN, round_no=3)
    state2.history.append(_history_entry(pm.G_PLAN, pm.G_PLAN, pm.ExitReason.NEXT_CANDIDATE, 2))
    machine2 = PhaseMachine(state2)
    assert (
        machine2.self_loop_repeated(
            Decision(target=pm.G_PLAN, reason=pm.ExitReason.NEXT_CANDIDATE)
        )
        is False
    )


def test_self_loop_repeated_ignores_non_self_loop_decisions():
    """非自环决策（目标异于当前阶段）一概 False——判据只服务交接路径的自环护网。"""
    machine = PhaseMachine(PhaseState(phase=pm.G_PLAN, round_no=2))
    leaving = Decision(target=pm.OPERATOR_TUNING, reason=pm.ExitReason.CANDIDATE_SELECTED)
    assert machine.self_loop_repeated(leaving) is False


def test_stop_reason_mirrors_only_for_stop_class():
    """只有停止类 exit reason 才镜像为 run 级 stop_reason。"""
    machine = PhaseMachine(PhaseState(phase=pm.DECIDE))
    machine.advance(Decision(target=pm.CLOSE, reason=pm.ExitReason.STOP_GOAL_REACHED))
    assert machine.state.stop_reason == pm.ExitReason.STOP_GOAL_REACHED


def test_non_stop_reason_does_not_set_stop_reason():
    """非停止类 reason 进 CLOSE 时不写 stop_reason——避免"阶段退出"被误读为"任务失败"。"""
    machine = PhaseMachine(PhaseState(phase=pm.G_PLAN))
    machine.advance(Decision(target=pm.CLOSE, reason="some_internal_exit"))
    assert machine.state.stop_reason is None


def test_history_records_letter_mapping():
    """历史条目并列记录字母阶段，便于与旧流程对照。"""
    machine = PhaseMachine(PhaseState(phase=pm.PROFILE))
    machine.advance(
        Decision(target=pm.E_PRIME_REPROFILE, reason=pm.ExitReason.PROFILE_READY)
    )
    entry = machine.state.history[-1]
    assert entry["from_letter"] == "E"
    assert entry["to_letter"] == "E′"


# ---------------------------------------------------------------- BLOCKED


def test_blocked_records_source_and_reason():
    """进入 BLOCKED 时须记录来源阶段、原因码与明细：前者决定解除后的回归目标，
    后两者供恢复逻辑匹配与人工排查。"""
    machine = PhaseMachine(PhaseState(phase=pm.BASELINE))
    machine.advance(
        Decision(
            target=pm.BLOCKED,
            reason="blocked_service_preempted",
            blocked_reason="BLOCKED_SERVICE_PREEMPTED",
            detail="换卡重试次数已达上限",
        )
    )
    assert machine.is_blocked
    assert machine.state.blocked_from == pm.BASELINE
    assert machine.state.blocked_reason == "BLOCKED_SERVICE_PREEMPTED"
    assert "重试" in machine.state.blocked_detail["detail"]


def test_unblock_returns_to_blocked_phase():
    """解除后回到被阻塞阶段的待决任务，而非从头开始。"""
    machine = PhaseMachine(PhaseState(phase=pm.PROFILE))
    machine.advance(
        Decision(target=pm.BLOCKED, reason="x", blocked_reason="BLOCKED_PROFILE")
    )
    machine.unblock()
    assert machine.phase == pm.PROFILE
    assert machine.state.blocked_from is None


def test_advance_clears_blocked_fields_on_normal_transition():
    """正常迁移须清空阻塞字段，避免历史阻塞记录残留并干扰后续的恢复判断。"""
    machine = PhaseMachine(PhaseState(phase=pm.INIT))
    machine.state.blocked_from = pm.BASELINE
    machine.state.blocked_reason = "BLOCKED_ENV"
    machine.advance(Decision(target=pm.PREFLIGHT, reason=pm.ExitReason.INTENT_READY))
    assert machine.state.blocked_from is None
    assert machine.state.blocked_reason is None


def test_blocked_reason_codes_are_known():
    """blocked_reason 取值须在枚举内——防止拼写漂移导致恢复逻辑匹配不上。"""
    assert "BLOCKED_ENV" in pm.BLOCKED_REASONS
    assert "BLOCKED_ROLLBACK_FAILED" in pm.BLOCKED_REASONS


# ---------------------------------------------------------------- 事件与持久化


def test_advance_emits_phase_decision_event():
    """每次迁移发出一条 phase_decision 事件，且须携带判定输入与门禁结果——
    离线重放依据这两项重算迁移，缺任一项该次迁移即不可复现。"""
    events: list[tuple[str, dict]] = []
    machine = PhaseMachine(
        PhaseState(phase=pm.E2E_VALIDATE),
        on_event=lambda t, p: events.append((t, p)),
    )
    machine.advance(
        Decision(
            target=pm.DECIDE,
            reason=pm.ExitReason.MEASURED,
            gate_results={"EV-1": True},
            predicate_inputs={"bench_lock_match": True},
        )
    )
    assert len(events) == 1
    kind, payload = events[0]
    assert kind == "phase_decision"
    # evidence 必须带回判定输入——这是可重放的来源
    assert payload["predicate_inputs"] == {"bench_lock_match": True}
    assert payload["gate_results"] == {"EV-1": True}


def test_phase_state_roundtrip():
    """阶段状态序列化后再反序列化须完整还原，这是中断恢复时读回控制态的前提。"""
    state = PhaseState(phase=pm.DECIDE, round_no=3, stop_reason=None)
    state.history.append({"from": "X", "to": "Y"})
    restored = PhaseState.from_dict(state.to_dict())
    assert restored.phase == pm.DECIDE
    assert restored.round_no == 3
    assert restored.history == state.history


# ------------------------------------------------ S4a 双层编码（1112 档 §5-§7）


def test_dual_layer_vocabulary_partitions_every_phase():
    """S4a-1 词表完备互斥：每个相位恰一层分解——PRELUDE/KERNEL 内层相位
    （全名＝内层名）、域相位与 CLOSE/BLOCKED 外层直驻（无内层）。三桶并集
    ＝PHASES 且互不相交，漏一个相位 advance 的判定面就会 KeyError。"""
    prelude = set(pm.PRELUDE_INNERS)
    kernel = set(pm.KERNEL_INNERS)
    outer_only = set(pm.OUTER_ONLY_PHASES)
    assert not (prelude & kernel) and not (prelude & outer_only) and not (
        kernel & outer_only
    ), "三桶互斥"
    assert prelude | kernel | outer_only == set(pm.PHASES), "三桶并集＝全词表"
    for phase in pm.PHASES:
        outer, inner = pm.outer_of(phase), pm.inner_of(phase)
        assert outer in pm.OUTER_PHASES, f"{phase} 外层不在外层词表"
        if inner is None:
            assert phase in outer_only and phase == outer, f"{phase} 应外层直驻"
        else:
            assert phase == inner, f"{phase} 全名应＝内层名（外层 {outer}）"
            assert outer in (pm.PRELUDE, pm.KERNEL), f"{phase} 外层非法：{outer}"


def test_outer_transitions_match_an_independent_projection():
    """S4a-3 外层导出表＝TRANSITIONS 在 (outer, inner) 投影下的聚合并——
    与逐边独立重算逐值对照（防投影实现漂移；聚合写法是必须的：同名外层
    多个源须并集而非互相覆盖）。"""
    expected: dict[str, set[str]] = {}
    for source, targets in pm.TRANSITIONS.items():
        bucket = expected.setdefault(pm.outer_of(source), set())
        bucket.update(pm.outer_of(target) for target in targets)
    assert set(pm.OUTER_TRANSITIONS) == set(expected)
    for outer, targets in expected.items():
        assert pm.OUTER_TRANSITIONS[outer] == frozenset(targets), outer


def test_cross_outer_edges_are_pinned_with_round_semantics():
    """跨外层边的机器钉：PRELUDE→KERNEL 前进边恰两条、KERNEL→PRELUDE 与
    域相位→PRELUDE 无回边——逐条对上换轮语义。回边统一收口为 KERNEL 内层
    换轮边（DECIDE→E′/OT→F），外层表无回 PRELUDE 边。"""
    edges = {
        (source, target)
        for source, targets in pm.TRANSITIONS.items()
        for target in targets
    }

    prelude_to_kernel = {
        e for e in edges if pm.outer_of(e[0]) == pm.PRELUDE and pm.outer_of(e[1]) == pm.KERNEL
    }
    assert prelude_to_kernel == {
        (pm.PREFLIGHT, pm.F_DISTILL),
        (pm.PROFILE, pm.E_PRIME_REPROFILE),
    }, "PRELUDE→KERNEL 前进边恰两条（旁路进 F/profile 完成进 E′），不换轮"
    for edge in prelude_to_kernel:
        assert not rolls_round(*edge), f"{edge} 前进边不该换轮"

    kernel_to_prelude = {
        e for e in edges if pm.outer_of(e[0]) == pm.KERNEL and pm.outer_of(e[1]) == pm.PRELUDE
    }
    assert kernel_to_prelude == set(), "KERNEL→PRELUDE 无回边（换轮收口在 KERNEL 内层）"

    domain_to_prelude = {
        e
        for e in edges
        if pm.is_domain_phase(e[0]) and pm.outer_of(e[1]) == pm.PRELUDE
    }
    assert domain_to_prelude == set(), "域相位回 PRELUDE 无边（宏周期 reloop 回 KERNEL E′）"


def test_advance_records_dual_layer_keys_in_history_and_event():
    """history 条目与 phase_decision 事件都带**迁入相位**的 (outer, inner)
    分解——与 PhaseState 快照 to_dict 的双键同一约定（from 侧分解可经词表
    纯查表导出，不另存）；machine.outer/inner 存取器与 state 同源。"""
    events: list[tuple[str, dict]] = []
    machine = PhaseMachine(
        PhaseState(phase=pm.G_PLAN),
        on_event=lambda t, p: events.append((t, p)),
    )
    machine.advance(
        Decision(target=pm.OPERATOR_TUNING, reason=pm.ExitReason.CANDIDATE_SELECTED)
    )
    entry = machine.state.history[-1]
    assert entry["outer"] == pm.KERNEL
    assert entry["inner"] == pm.OPERATOR_TUNING
    assert entry["to"] == pm.OPERATOR_TUNING, "双键是 to 侧分解、旧键不动"
    kind, payload = events[0]
    assert kind == "phase_decision"
    assert payload["outer"] == pm.KERNEL
    assert payload["inner"] == pm.OPERATOR_TUNING
    assert payload["to"] == pm.OPERATOR_TUNING
    assert machine.outer == pm.KERNEL
    assert machine.inner == pm.OPERATOR_TUNING


def test_phase_state_roundtrip_carries_dual_keys():
    """快照双键随 roundtrip 完整还原（outer/inner 是 phase 的派生兼容读写面，
    旧读方按旧键照用）。"""
    state = PhaseState(phase=pm.DOMAIN_QUANT, round_no=2)
    assert state.outer == pm.DOMAIN_QUANT
    assert state.inner is None, "域相位外层直驻、无内层"
    data = state.to_dict()
    assert data["outer"] == pm.DOMAIN_QUANT
    assert data["inner"] is None
    restored = PhaseState.from_dict(data)
    assert restored.phase == pm.DOMAIN_QUANT
    assert restored.outer == pm.DOMAIN_QUANT
    assert restored.inner is None


def test_from_dict_rebuilds_phase_from_dual_keys():
    """前向兼容面：``phase`` 键缺席时按 inner/outer 直读重建全名（写侧恒写
    phase，本分支是 belts-and-braces——内层名优先、外层直驻相位走 outer）。"""
    inner_bearing = {"outer": pm.KERNEL, "inner": pm.OPERATOR_TUNING, "round_no": 2}
    assert PhaseState.from_dict(inner_bearing).phase == pm.OPERATOR_TUNING
    outer_only = {"outer": pm.DOMAIN_SERVING, "inner": None}
    assert PhaseState.from_dict(outer_only).phase == pm.DOMAIN_SERVING
    empty = {}
    assert PhaseState.from_dict(empty).phase == pm.INIT, "全缺席＝INIT 缺省"


# ------------------------------------------------ 池耗尽入口事实
#
# 「候选池耗尽＝整体停」的运行期事实：本次居留在 DECIDE 的入口是否为
# G 派生的拒尽迁入。弃选链不落 round-N.json，判定库无法从产物推导，
# 只能由 freeze 从迁移历史注入——查询法的正确性是整条管道的地基。


def _at_decide_via(reason: str, *, from_phase: str = pm.G_PLAN) -> PhaseMachine:
    """入：``reason`` 迁入理由、``from_phase`` 来源阶段。出：刚迁入 DECIDE 的机器。"""
    machine = PhaseMachine(PhaseState(phase=from_phase))
    machine.advance(Decision(target=pm.DECIDE, reason=reason))
    return machine


def test_exhausted_entry_true_when_g_plan_reports_exhaustion():
    """G 派生拒尽迁入 DECIDE：查询为真——这是判定库区分干涸终态与产物缺失的依据。"""
    machine = _at_decide_via(pm.ExitReason.CANDIDATES_EXHAUSTED)
    assert machine.decide_entry_exhausted() is True


def test_exhausted_entry_false_for_normal_e2e_entry():
    """正常 E2E 测完迁入（measured）：查询为假——池没干，判定照旧走产物判据。"""
    machine = _at_decide_via(pm.ExitReason.MEASURED, from_phase=pm.E2E_VALIDATE)
    assert machine.decide_entry_exhausted() is False


def test_exhausted_entry_false_outside_decide():
    """非 DECIDE 相位恒假：入口事实只描述 DECIDE 居留段，离开即失效。"""
    machine = _at_decide_via(pm.ExitReason.CANDIDATES_EXHAUSTED)
    machine.advance(
        Decision(target=pm.E_PRIME_REPROFILE, reason=pm.ExitReason.KEEP_CONTINUE)
    )
    assert machine.decide_entry_exhausted() is False


def test_exhausted_entry_survives_blocked_roundtrip():
    """BLOCKED → DECIDE 回流（unblock）不改写入口事实：阻塞是停车不是重入。"""
    machine = _at_decide_via(pm.ExitReason.CANDIDATES_EXHAUSTED)
    machine.advance(Decision(target=pm.BLOCKED, reason="decide_gate_missing"))
    machine.unblock(detail="人工解除后重判")
    assert machine.phase == pm.DECIDE
    assert machine.decide_entry_exhausted() is True


def test_exhausted_entry_survives_rollback_bounce():
    """ROLLBACK 弹回（rollback_then_stop_exhausted 先回退再停）不丢耗尽事实。

    弹回后入口理由变 rolled_back——只认最近一条迁入会把「停」判回「续勘」，
    空勘白烧无上限（1.95 现役零 E2E 形态的真机风险）。
    """
    machine = _at_decide_via(pm.ExitReason.CANDIDATES_EXHAUSTED)
    machine.advance(
        Decision(target=pm.ROLLBACK, reason=pm.ExitReason.ROLLBACK_CONTINUE)
    )
    machine.advance(Decision(target=pm.DECIDE, reason=pm.ExitReason.ROLLED_BACK))
    assert machine.decide_entry_exhausted() is True


def test_exhausted_entry_survives_resume_replay():
    """history 随 state/phase.json 全量落盘：resume 重建的机器查询照常成立。"""
    machine = _at_decide_via(pm.ExitReason.CANDIDATES_EXHAUSTED)
    restored = PhaseMachine(PhaseState.from_dict(machine.state.to_dict()))
    assert restored.decide_entry_exhausted() is True


# ------------------------------------------------ 外层槽位轮（双轮账本）


def test_kernel_internal_arc_edges_do_not_bump_the_slot_round():
    """KERNEL 内部候选弧边（宏循环/换候选）只开盘面轮，不开外层槽位轮——
    槽位轮＝槽位调用数，单元内部的候选循环不是槽位调用。"""
    machine = PhaseMachine(PhaseState(phase=pm.DECIDE, round_no=2, slot_round=1))
    machine.advance(
        Decision(target=pm.E_PRIME_REPROFILE, reason=pm.ExitReason.KEEP_CONTINUE)
    )
    assert machine.round_no == 3 and machine.state.slot_round == 1

    machine = PhaseMachine(
        PhaseState(phase=pm.OPERATOR_TUNING, round_no=1, slot_round=1)
    )
    machine.advance(
        Decision(target=pm.F_DISTILL, reason=pm.ExitReason.REJECT_BELOW_THRESHOLD)
    )
    assert machine.round_no == 2 and machine.state.slot_round == 1


def test_domain_invocations_bump_the_slot_round():
    """进域/换域/reloop 回 kernel 各计一次槽位调用；盘面轮同步照旧
    （域调起一次计一轮——盘面产物隔离与槽位轮同 bump）。"""
    machine = PhaseMachine(PhaseState(phase=pm.G_PLAN, round_no=1, slot_round=1))
    machine.advance(
        Decision(target=pm.DOMAIN_SERVING, reason=pm.ExitReason.DOMAIN_HANDOFF)
    )
    assert machine.state.slot_round == 2 and machine.round_no == 2

    machine.advance(
        Decision(target=pm.DOMAIN_QUANT, reason=pm.ExitReason.SWITCH_DOMAIN)
    )
    assert machine.state.slot_round == 3

    machine.advance(
        Decision(target=pm.E_PRIME_REPROFILE, reason=pm.ExitReason.RELOOP_SELF)
    )
    assert machine.state.slot_round == 4 and machine.state.macro_cycle == 1


def test_phase_state_round_trips_the_slot_round():
    """phase.json 往返携带槽位轮；老 run 无此字段＝1（零行为变化）。"""
    import json

    state = PhaseState(phase=pm.G_PLAN, round_no=3, slot_round=4)
    restored = PhaseState.from_dict(json.loads(json.dumps(state.to_dict())))
    assert restored.slot_round == 4
    legacy = PhaseState.from_dict({"phase": pm.G_PLAN, "round_no": 3})
    assert legacy.slot_round == 1


def test_history_and_events_carry_the_slot_round():
    """迁移历史与 phase_decision 事件都带槽位轮（外层轮号的可观测面），
    与 round_no 同拍同值——读方按缺席容忍老条目。"""
    events: list[tuple[str, dict]] = []
    machine = PhaseMachine(
        PhaseState(phase=pm.DECIDE, round_no=2, slot_round=3),
        on_event=lambda kind, payload: events.append((kind, payload)),
    )
    machine.advance(
        Decision(target=pm.E_PRIME_REPROFILE, reason=pm.ExitReason.KEEP_CONTINUE)
    )
    (kind, payload) = events[-1]
    assert kind == "phase_decision" and payload["slot_round"] == 3
    assert machine.state.history[-1]["slot_round"] == 3
