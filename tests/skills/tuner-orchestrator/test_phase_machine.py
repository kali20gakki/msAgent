"""阶段迁移表、轮号、阻塞恢复与分层状态的现役契约。"""

from __future__ import annotations

import pytest

from msagent.tuner_orchestrator.phases import model as pm
from msagent.tuner_orchestrator.phases.machine import (
    IllegalTransition,
    PhaseMachine,
    bumps_slot_round,
    rolls_round,
)
from msagent.tuner_orchestrator.phases.model import Decision, PhaseState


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


def test_kernel_entry_does_not_advance_round():
    machine = PhaseMachine(PhaseState(phase=pm.PROFILE, round_no=1))
    machine.advance(Decision(target=pm.E_PRIME_REPROFILE, reason=pm.ExitReason.PROFILE_READY))
    assert machine.round_no == 1
    assert machine.state.slot_round == 1


@pytest.mark.parametrize(
    ("source", "target"),
    [
        (pm.E_PRIME_REPROFILE, pm.DOMAIN_SERVING),
        (pm.DOMAIN_SERVING, pm.DOMAIN_QUANT),
        (pm.DOMAIN_QUANT, pm.E_PRIME_REPROFILE),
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
    machine = PhaseMachine(PhaseState(phase=pm.E_PRIME_REPROFILE, round_no=4))
    machine.advance(Decision(target=pm.BLOCKED, reason="missing_result", blocked_reason="BLOCKED_ROUND_ARTIFACT"))
    assert machine.state.blocked_from == pm.E_PRIME_REPROFILE
    assert machine.state.blocked_reason == "BLOCKED_ROUND_ARTIFACT"
    machine.unblock(detail="材料补齐")
    assert machine.phase == pm.E_PRIME_REPROFILE
    assert machine.round_no == 4
    assert machine.state.blocked_from is None


def test_stop_reason_mirrors_only_for_stop_class():
    machine = PhaseMachine(PhaseState(phase=pm.E_PRIME_REPROFILE))
    machine.advance(Decision(target=pm.CLOSE, reason=pm.ExitReason.STOP_EXHAUSTED))
    assert machine.state.stop_reason == pm.ExitReason.STOP_EXHAUSTED
    other = PhaseMachine(PhaseState(phase=pm.E_PRIME_REPROFILE))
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
            target=pm.E_PRIME_REPROFILE,
            reason=pm.ExitReason.PROFILE_READY,
            gate_results={"PR-1": True},
            predicate_inputs={"profile_loads_ok": 2},
        )
    )
    entry = machine.state.history[-1]
    assert entry["outer"] == pm.KERNEL and entry["inner"] == pm.E_PRIME_REPROFILE
    assert events[-1][1]["predicate_inputs"] == {"profile_loads_ok": 2}
    restored = PhaseState.from_dict(machine.state.to_dict())
    assert restored.phase == pm.E_PRIME_REPROFILE
    assert restored.history == machine.state.history
    assert restored.slot_round == machine.state.slot_round


def test_layer_partition_and_projected_edges():
    prelude, kernel, outer_only = map(
        set, (pm.PRELUDE_INNERS, pm.KERNEL_INNERS, pm.OUTER_ONLY_PHASES)
    )
    assert not (prelude & kernel or prelude & outer_only or kernel & outer_only)
    assert prelude | kernel | outer_only == set(pm.PHASES)
    assert kernel == {pm.E_PRIME_REPROFILE}
    expected: dict[str, set[str]] = {}
    for source, targets in pm.TRANSITIONS.items():
        expected.setdefault(pm.outer_of(source), set()).update(
            pm.outer_of(target) for target in targets
        )
    assert pm.OUTER_TRANSITIONS == {k: frozenset(v) for k, v in expected.items()}
    assert pm.TRANSITIONS[pm.PROFILE] & {pm.E_PRIME_REPROFILE}
    assert all(pm.outer_of(target) != pm.PRELUDE for target in pm.TRANSITIONS[pm.E_PRIME_REPROFILE])
