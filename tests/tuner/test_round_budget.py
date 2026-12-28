"""Exact workflow allocation, frozen resume, protocol and chain routing."""

from dataclasses import replace

import pytest

from domain_agents.common.round_budget import PROTOCOL, config
from tuner.domains.registry import DomainRegistry, builtin_registry
from tuner.phases import domain_machine as dm, model as pm
from tuner.round_budget import allocate, ensure_plan, grant, read_plan, record_usage


def all_roles():
    kernel = builtin_registry().entry_for("kernel")
    quant = builtin_registry().entry_for("quant")
    return DomainRegistry({
        "kernel": kernel,
        "serving": replace(kernel, slot="serving", round_unit="serving/v1"),
        # quant 用真实注册条目：冻结计划按 (protocol, unit, validator) 三元组核对，
        # 用 kernel 的替身会被判成「能力变了」。
        "quant": quant,
        "hyperparam": replace(kernel, slot="hyperparam", round_unit="hyperparam/v1"),
    })


def test_default_is_unlimited_including_unadapted_roles():
    options, counts = allocate({}, builtin_registry())
    assert options["total_rounds"] is None
    assert counts == {"kernel": None, "quant": None, "hyperparam": None}
    assert allocate({}, all_roles())[1] == {"kernel": None, "quant": None, "hyperparam": None}


def test_equal_defaults_redistribute_across_participating_roles():
    registry = all_roles()
    for slots, expected in [
        (("kernel", "serving", "hyperparam"), {"kernel": 6, "hyperparam": 6}),
        (("kernel", "quant"), {"kernel": 4, "quant": 8}),
    ]:
        participating = DomainRegistry({s: registry.entry_for(s) for s in slots})
        assert allocate({"total_rounds": 12}, participating)[1] == expected
    assert allocate({"total_rounds": 12}, registry)[1] == {"kernel": 3, "quant": 6, "hyperparam": 3}


def test_user_weight_override_still_takes_priority():
    assert allocate({"total_rounds": 10, "weights": {"kernel": 0.75}}, all_roles())[1] == {
        "kernel": 5, "quant": 3, "hyperparam": 2}


def test_exact_and_largest_remainder():
    assert allocate({"total_rounds": 6, "exact_rounds": {"kernel": 3}}, all_roles())[1] == {
        "kernel": 3, "quant": 2, "hyperparam": 1}
    assert allocate({"total_rounds": 3}, builtin_registry())[1] == {"kernel": 1, "quant": 1, "hyperparam": 1}
    assert allocate({"exact_rounds": {"kernel": 3}}, builtin_registry())[1] == {"kernel": 3, "quant": None, "hyperparam": None}


@pytest.mark.parametrize("raw", [{"total_rounds": True}, {"total_rounds": 0}, {"total_rounds": 1.5},
                                     {"weights": {"kernel": float("nan")}}, {"weights": {"kernel": -1}},
                                     {"exact_rounds": {"kernel": False}}, {"weights": {"unknown": 1}},
                                     {"unknown": 1}, {"weights": None}])
def test_invalid_configuration(raw):
    with pytest.raises(ValueError):
        config(raw)


def test_explicit_unready_or_skipped_domain_rejected():
    # serving 在预算词表之外（公平性口径：它不消耗业务轮），显式给它配额必须被拒；
    # quant 现在是已接入域，不再适合当“不可用”样本。
    for key in ("weights", "exact_rounds"):
        with pytest.raises(ValueError, match="serving"):
            allocate({key: {"serving": 1}, "total_rounds": 3}, builtin_registry())


def test_plan_is_frozen_across_registration_and_resume(tmp_path):
    original = ensure_plan(tmp_path, {"total_rounds": 3}, builtin_registry())
    assert grant(tmp_path, "kernel")["assigned_rounds"] == 1
    assert ensure_plan(tmp_path, {"total_rounds": 3}, all_roles()) == original
    with pytest.raises(ValueError, match="changed"):
        ensure_plan(tmp_path, {"total_rounds": 4}, all_roles())
    with pytest.raises(ValueError, match="capability"):
        ensure_plan(tmp_path, {"total_rounds": 3}, DomainRegistry({}))
    path = tmp_path / "state/budget-plan.json"
    path.write_text(path.read_text().replace('"total_rounds": 3', '"total_rounds": 4'))
    with pytest.raises(ValueError, match="checksum"):
        read_plan(tmp_path)


def test_existing_plan_keeps_allocation_when_defaults_change(tmp_path, monkeypatch):
    import tuner.round_budget as budget
    registry = all_roles()
    with monkeypatch.context() as patch:
        patch.setattr(budget, "DEFAULT_WEIGHTS", dict(zip(registry.entries, (0.30, 0.28, 0.14, 0.28))))
        original = ensure_plan(tmp_path, {}, registry)
    resumed = ensure_plan(tmp_path, {}, registry)
    assert resumed == original
    assert {s: v["assigned_rounds"] for s, v in resumed["allocations"].items()} == {
        "kernel": None, "quant": None, "hyperparam": None}


def test_usage_is_replacement_not_addition(tmp_path):
    ensure_plan(tmp_path, {"total_rounds": 3}, builtin_registry())
    value = {"completed_rounds": 2, "quota_status": "running"}
    record_usage(tmp_path, "kernel", value)
    record_usage(tmp_path, "kernel", value)
    import json
    assert json.loads((tmp_path / "state/budget-usage.json").read_text())["completed_rounds"] == 2


def test_exact_mode_ignores_goal_and_never_reloops():
    inputs = {"round_budget_active": True, "goal_reached": True, "remaining_budget_s": 20000,
              "min_run_window_s": 600, "round_outcome": "delivered", "result_status": "completed"}
    result = dm.control_decision({**inputs, "next_domain_phase": pm.DOMAIN_HYPERPARAM})
    assert result.target == pm.DOMAIN_HYPERPARAM
    assert dm.control_decision(inputs).target == pm.FINAL_BENCH
    assert dm.control_decision(inputs).reason == pm.ExitReason.STOP_ROUND_SHORTFALL
    assert dm.control_decision({**inputs, "round_budget_fulfilled": True}).reason == pm.ExitReason.STOP_ROUND_QUOTA
    assert dm.control_decision({**inputs, "round_budget_active": False}).reason == pm.ExitReason.STOP_CHAIN_COMPLETED


def test_capabilities_are_explicit():
    registry = builtin_registry()
    assert registry.entry_for("kernel").round_protocol == PROTOCOL
    assert registry.entry_for("hyperparam").round_protocol is None


def test_coordinator_freezes_and_routes_only_allocated_roles(tmp_path):
    import json
    from tuner.coordinator import Coordinator
    resolved_path = tmp_path / "baseline/resolved.json"
    resolved_path.parent.mkdir()
    resolved_path.write_text(json.dumps({"kernel": {}, "round_budget": {"total_rounds": 3}}))
    coordinator = Coordinator(tmp_path, "test-rounds")
    try:
        assert coordinator._round_plan() is None
        (tmp_path / "baseline/baseline.json").write_text("{}")
        assert coordinator._round_plan()["allocations"]["kernel"]["assigned_rounds"] == 1
        assert coordinator._domain_registry()[0].slots_in_order() == ("quant", "kernel", "hyperparam")
        assert read_plan(tmp_path) == coordinator._round_plan()
        coordinator.params["total_rounds"] = 4
        with pytest.raises(ValueError, match="changed"):
            coordinator._round_plan()
    finally:
        coordinator.close()


def test_new_brief_carries_the_frozen_allocation(tmp_path):
    from test_domain_brief_and_verify import _sources
    from tuner.domains.brief import build_domain_brief
    from tuner.domains.handoff import validate_domain_brief
    ensure_plan(tmp_path, {"total_rounds": 3}, builtin_registry())
    brief = build_domain_brief(_sources(run_dir=str(tmp_path), slot="kernel", round_no=1))
    assert brief["schema_version"] == "1.5"
    assert brief["process"]["round_budget"] == grant(tmp_path, "kernel")
    assert validate_domain_brief(brief, path="test") == []


def test_future_role_validator_is_called_and_must_confirm_persisted_usage(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from tuner.round_budget import verify_usage
    registry = all_roles()
    ensure_plan(tmp_path, {"total_rounds": 4}, registry)
    brief = {"domain": "quant", "brief_id": "quant-call", "process": {"round_budget": grant(tmp_path, "quant")}}
    from tuner.budget import control
    brief["process"]["budget_control"] = control(tmp_path, "quant", start=True)
    value = {"allocation_id": grant(tmp_path, "quant")["allocation_id"], "assigned_rounds": 2,
             "completed_rounds": 2, "quota_status": "finished", "shortfall_reason": "max_rounds", "state_ref": "existing.json"}
    calls = []

    def adapter(incoming, root, claimed):
        calls.append((incoming, root, claimed))
        return value

    monkeypatch.setattr("tuner.round_budget.importlib.import_module", lambda _: SimpleNamespace(verify_usage=adapter))
    assert verify_usage(tmp_path, brief, {"brief_id": "quant-call", "round_usage": value}) == value
    assert calls == [(brief, tmp_path, value)]
    with pytest.raises(ValueError, match="persisted"):
        verify_usage(tmp_path, brief, {"brief_id": "quant-call", "round_usage": {
            **value, "completed_rounds": 0, "quota_status": "finished", "shortfall_reason": "candidates_exhausted"}})


def test_role_without_a_validator_records_the_claim_instead_of_rejecting_it(tmp_path):
    import json
    from tuner.round_budget import verify_usage
    registry = DomainRegistry({
        "kernel": builtin_registry().entry_for("kernel"),
        "hyperparam": replace(builtin_registry().entry_for("kernel"), slot="hyperparam",
                              round_unit="hyperparam/unverified", round_validator=None),
    })
    ensure_plan(tmp_path, {"total_rounds": 2}, registry)
    allocation = read_plan(tmp_path)["allocations"]["hyperparam"]
    assert allocation["validator"] is None and not allocation["skipped"]
    claimed = {"allocation_id": allocation["allocation_id"], "assigned_rounds": allocation["assigned_rounds"],
               "completed_rounds": 1, "quota_status": "finished", "shortfall_reason": "no_gain",
               "state_ref": "evidence/optix_state.json"}
    brief = {"domain": "hyperparam", "brief_id": "hyperparam-call", "process": {}}
    assert verify_usage(tmp_path, brief, {"brief_id": "hyperparam-call", "round_usage": claimed}) is None
    usage = json.loads((tmp_path / "state/budget-usage.json").read_text(encoding="utf-8"))
    assert usage["domains"]["hyperparam"]["completed_rounds"] is None
    assert usage["domains"]["hyperparam"]["verified"] is False
    with pytest.raises(ValueError, match="allocation mismatch"):
        verify_usage(tmp_path, brief, {"brief_id": "hyperparam-call",
                                       "round_usage": {**claimed, "allocation_id": "budget-other:hyperparam"}})
    bare = tmp_path / "bare"
    bare.mkdir()
    # No round budget was allocated to this role; an extra informational
    # round_usage is ignored rather than failing the whole collect.
    assert verify_usage(bare, brief, {"brief_id": "hyperparam-call", "round_usage": claimed}) is None
    brief_with_budget = {**brief, "process": {"round_budget": {"allocation_id": "budget-kernel:hyperparam"}}}
    with pytest.raises(ValueError, match="without a frozen plan"):
        verify_usage(bare, brief_with_budget, {"brief_id": "hyperparam-call", "round_usage": claimed})
