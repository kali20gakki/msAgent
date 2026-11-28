"""阶段迁移表、轮号、阻塞恢复与分层状态的现役契约。"""

from __future__ import annotations

import pytest

from tuner.phases import model as pm
from tuner.phases.machine import (
    IllegalTransition,
    PhaseMachine,
    bumps_slot_round,
    rolls_round,
)
from tuner.phases.model import Decision, PhaseState


def test_transition_table_covers_every_phase():
    assert set(pm.TRANSITIONS) == set(pm.PHASES)
    assert pm.TRANSITIONS[pm.CLOSE] == frozenset()
    assert pm.TRANSITIONS[pm.BLOCKED] == frozenset(pm.PHASES) - {pm.BLOCKED}
    for phase in pm.PHASES:
        if phase not in (pm.CLOSE, pm.BLOCKED):
            assert pm.BLOCKED in pm.TRANSITIONS[phase]


@pytest.mark.parametrize("source", sorted(pm.PHASES))
@pytest.mark.parametrize("target", sorted(pm.PHASES))
def test_transition_legality_and_advance(source, target):
    machine = PhaseMachine(PhaseState(phase=source))
    expected = target in pm.TRANSITIONS[source]
    assert pm.is_legal_transition(source, target) is expected
    if expected:
        machine.advance(Decision(target=target, reason="test"))
        assert machine.phase == target
    else:
        with pytest.raises(IllegalTransition):
            machine.advance(Decision(target=target, reason="test"))
        assert machine.phase == source


def test_kernel_entry_advances_round():
    """11-19 裁②「包含」：kernel 调起占一轮——PROFILE→DOMAIN_KERNEL 换轮
    （此前 kernel 在链外不换轮；收归后 max_rounds 的一轮覆盖整条链）。"""
    machine = PhaseMachine(PhaseState(phase=pm.PROFILE, round_no=1))
    machine.advance(Decision(target=pm.DOMAIN_KERNEL, reason=pm.ExitReason.PROFILE_READY))
    assert machine.round_no == 2
    assert machine.state.slot_round == 2
    assert machine.state.macro_cycle == 0  # 首入不是 reloop 边


@pytest.mark.parametrize(
    ("source", "target"),
    [
        # 域链只剩两成员（11-19 后链序 kernel→hyperparam）：换域边与
        # 链末 reloop 回边——两族换轮边各钉一条
        (pm.DOMAIN_KERNEL, pm.DOMAIN_HYPERPARAM),
        (pm.DOMAIN_HYPERPARAM, pm.DOMAIN_KERNEL),
    ],
)
def test_domain_invocation_advances_round_and_slot(source, target):
    machine = PhaseMachine(PhaseState(phase=source, round_no=2, slot_round=3))
    assert rolls_round(source, target)
    assert bumps_slot_round(source, target)
    machine.advance(Decision(target=target, reason="domain_transition"))
    assert machine.round_no == 3
    assert machine.state.slot_round == 4


def test_blocked_unblock_keeps_round_and_origin():
    machine = PhaseMachine(PhaseState(phase=pm.DOMAIN_KERNEL, round_no=4))
    machine.advance(Decision(target=pm.BLOCKED, reason="missing_result", blocked_reason="BLOCKED_ROUND_ARTIFACT"))
    assert machine.state.blocked_from == pm.DOMAIN_KERNEL
    assert machine.state.blocked_reason == "BLOCKED_ROUND_ARTIFACT"
    machine.unblock(detail="材料补齐")
    assert machine.phase == pm.DOMAIN_KERNEL
    assert machine.round_no == 4
    assert machine.state.blocked_from is None


def test_stop_reason_mirrors_only_for_stop_class():
    machine = PhaseMachine(PhaseState(phase=pm.DOMAIN_KERNEL))
    machine.advance(Decision(target=pm.CLOSE, reason=pm.ExitReason.STOP_EXHAUSTED))
    assert machine.state.stop_reason == pm.ExitReason.STOP_EXHAUSTED
    other = PhaseMachine(PhaseState(phase=pm.DOMAIN_KERNEL))
    other.advance(Decision(target=pm.CLOSE, reason="non_stop_exit"))
    assert other.state.stop_reason is None


def test_phase_history_and_snapshot_preserve_dual_layer():
    events: list[tuple[str, dict]] = []
    machine = PhaseMachine(
        PhaseState(phase=pm.PROFILE),
        on_event=lambda kind, payload: events.append((kind, payload)),
    )
    machine.advance(
        Decision(
            target=pm.DOMAIN_KERNEL,
            reason=pm.ExitReason.PROFILE_READY,
            gate_results={"PR-1": True},
            predicate_inputs={"profile_loads_ok": 2},
        )
    )
    entry = machine.state.history[-1]
    # 11-19 收归后 kernel 相位外层直驻（外层 KERNEL 退役）
    assert entry["outer"] == pm.DOMAIN_KERNEL and entry["inner"] is None
    assert events[-1][1]["predicate_inputs"] == {"profile_loads_ok": 2}
    restored = PhaseState.from_dict(machine.state.to_dict())
    assert restored.phase == pm.DOMAIN_KERNEL
    assert restored.history == machine.state.history
    assert restored.slot_round == machine.state.slot_round


def test_layer_partition_and_projected_edges():
    """11-19 收归后无 KERNEL 外层：PRELUDE 内层 ∪ 外层直驻＝全相位、两两不交。"""
    prelude, outer_only = map(set, (pm.PRELUDE_INNERS, pm.OUTER_ONLY_PHASES))
    assert not prelude & outer_only
    assert prelude | outer_only == set(pm.PHASES)
    assert not hasattr(pm, "KERNEL")
    assert not hasattr(pm, "KERNEL_INNERS")
    expected: dict[str, set[str]] = {}
    for source, targets in pm.TRANSITIONS.items():
        expected.setdefault(pm.outer_of(source), set()).update(
            pm.outer_of(target) for target in targets
        )
    assert pm.OUTER_TRANSITIONS == {k: frozenset(v) for k, v in expected.items()}
    assert pm.TRANSITIONS[pm.PROFILE] & {pm.DOMAIN_KERNEL}
    assert all(pm.outer_of(target) != pm.PRELUDE for target in pm.TRANSITIONS[pm.DOMAIN_KERNEL])
