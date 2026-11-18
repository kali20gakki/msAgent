from tuner.phases import model as pm
from tuner.phases.predicates import _baseline
from tuner.phases.domain_machine import control_decision
from tuner.phases.machine import PhaseMachine
from tuner.coordinator import Coordinator
from tuner.executors.base import ExecutorDeps


def baseline(mode):
    return dict(
        phase=pm.BASELINE,
        intent_mode=mode,
        service_healthy=True,
        serve_pid_present=True,
        baseline_golden_present=True,
        baseline_perf_rounds=5,
        baseline_schema_ok=True,
        baseline_has_bench_lock=True,
        baseline_golden_consistency=1.0,
        service_lease_registered=True,
    )


def test_debug_only_skips_after_full_baseline():
    data = baseline('optix_debug')
    decision = _baseline(data)
    assert decision.target == pm.DOMAIN_HYPERPARAM
    assert pm.is_legal_transition(pm.BASELINE, decision.target)
    data['baseline_golden_present'] = False
    assert _baseline(data) is None
    assert _baseline(baseline('full_loop')).target == pm.PROFILE


def test_real_state_machine_enters_hyperparam_and_initializes_yield(tmp_path):
    machine = PhaseMachine(pm.PhaseState(phase=pm.BASELINE, round_no=1))
    machine.advance(_baseline(baseline('optix_debug')))
    assert machine.phase == pm.DOMAIN_HYPERPARAM
    assert machine.round_no == 2
    coordinator = Coordinator(
        tmp_path, 'test', params={'intent_mode': 'optix_debug'}, deps=ExecutorDeps(run_dir=tmp_path)
    )
    try:
        coordinator.machine.state = machine.state
        coordinator._ensure_domain_state(2, pm.DOMAIN_HYPERPARAM)
        state = coordinator._read_domain_state(2)
        assert state['slot'] == 'hyperparam'
        assert state['domain_state'] == 'DOMAIN_YIELD'
        assert coordinator._domain_runtime_extras(pm.DOMAIN_HYPERPARAM, 2)['optix_debug']
    finally:
        coordinator.close()


def test_debug_does_not_reenter_profile_or_bypass_environment_gate():
    data = dict(optix_debug=True, round_outcome='exhausted', next_domain_phase=pm.DOMAIN_QUANT)
    assert control_decision(data).target == pm.CLOSE
    data['env_blocking'] = ['device failure']
    assert control_decision(data).target == pm.BLOCKED
    data['env_blocking'] = []
    for outcome in ('failed', 'needs_input'):
        data['round_outcome'] = outcome
        assert control_decision(data).target == pm.BLOCKED


def test_domain_port_exemption_requires_live_matching_lease(tmp_path, monkeypatch):
    import time
    from tuner.executors import domain

    coordinator = Coordinator(tmp_path, 'port-test', deps=ExecutorDeps(run_dir=tmp_path))
    try:
        coordinator.machine.state.phase = pm.DOMAIN_HYPERPARAM
        monkeypatch.setattr(
            coordinator, '_read_domain_state', lambda n: {'domain_state': 'DOMAIN_COLLECT', 'slot': 'hyperparam'}
        )
        monkeypatch.setattr(coordinator, '_slot_invocation_count', lambda slot: 1)
        record = {'pid': 123, 'slot': 'hyperparam', 'reap_mark': 'unique', 'deadline_epoch': time.time() + 60}
        monkeypatch.setattr(coordinator, '_json_or_none', lambda path: record)
        monkeypatch.setattr(domain, '_pid_alive', lambda pid: True)
        monkeypatch.setattr(domain, '_proc_environ', lambda pid: {'TUNER_DOMAIN_REAP_MARK': 'unique'})
        assert coordinator._domain_leased_handoff_active()
        monkeypatch.setattr(domain, '_proc_environ', lambda pid: {'TUNER_DOMAIN_REAP_MARK': 'other'})
        assert not coordinator._domain_leased_handoff_active()
        record['deadline_epoch'] = time.time() - 1
        assert not coordinator._domain_leased_handoff_active()
        record['deadline_epoch'] = time.time() + 60
        monkeypatch.setattr(domain, '_pid_alive', lambda pid: False)
        assert not coordinator._domain_leased_handoff_active()
    finally:
        coordinator.close()
