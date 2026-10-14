"""阶段机测试：迁移表穷举、单写者约束、BLOCKED 语义。

覆盖 `phases/model.py` 的迁移表与两套 reason 词汇，以及 `phases/machine.py` 的
`advance` 与 `unblock`。

迁移表是迁移的唯一权威，故**用例源即表本身**——穷举全部 (from, to) 组合，表内
必通、表外必拒。新增阶段或改动迁移关系时，用例随之自动覆盖，无需手工补充。
"""

from __future__ import annotations

import pytest

from msagent.tuner_orchestrator.phases import model as pm
from msagent.tuner_orchestrator.phases.machine import IllegalTransition, PhaseMachine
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


# ---------------------------------------------------------------- 关键迁移语义


def test_decide_to_profile_opens_new_round():
    """DECIDE → PROFILE 是宏循环边界，轮号递增。"""
    machine = PhaseMachine(PhaseState(phase=pm.DECIDE, round_no=2))
    machine.advance(Decision(target=pm.PROFILE, reason=pm.ExitReason.KEEP_CONTINUE))
    assert machine.round_no == 3


def test_other_transitions_keep_round_no():
    """非宏循环边界的迁移不得改变轮号，否则本轮产物会被归档至错误的轮次目录。"""
    machine = PhaseMachine(PhaseState(phase=pm.E2E_VALIDATE, round_no=2))
    machine.advance(Decision(target=pm.DECIDE, reason=pm.ExitReason.MEASURED))
    assert machine.round_no == 2


def test_stop_reason_mirrors_only_for_stop_class():
    """只有停止类 exit reason 才镜像为 run 级 stop_reason。"""
    machine = PhaseMachine(PhaseState(phase=pm.DECIDE))
    machine.advance(Decision(target=pm.CLOSE, reason=pm.ExitReason.STOP_GOAL_REACHED))
    assert machine.state.stop_reason == pm.ExitReason.STOP_GOAL_REACHED


def test_non_stop_reason_does_not_set_stop_reason():
    """非停止类 reason 进 CLOSE 时不写 stop_reason——避免"阶段退出"被误读为"任务失败"。"""
    machine = PhaseMachine(PhaseState(phase=pm.ATTRIBUTION))
    machine.advance(Decision(target=pm.CLOSE, reason="some_internal_exit"))
    assert machine.state.stop_reason is None


def test_history_records_letter_mapping():
    """历史条目并列记录字母阶段，便于与旧流程对照。"""
    machine = PhaseMachine(PhaseState(phase=pm.PROFILE))
    machine.advance(Decision(target=pm.ATTRIBUTION, reason=pm.ExitReason.PROFILE_READY))
    entry = machine.state.history[-1]
    assert entry["from_letter"] == "E"
    assert entry["to_letter"] == "F/F0+G"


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
