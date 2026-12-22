"""Cooperative allocation, clocks, restart and routing contracts."""
import json
from dataclasses import replace

import pytest

from domain_agents.common.budget import distribute, options, validate_control
from tuner.budget import BudgetInsufficient, control, ensure_plan, record, summary
from tuner.domains.registry import DomainRegistry, builtin_registry
from tuner.round_budget import digest, read_plan


def registry():
    kernel = builtin_registry().entry_for("kernel")
    return DomainRegistry({s: replace(kernel, slot=s) for s in ("kernel", "quant", "hyperparam")})


def test_post_baseline_pool_and_different_default_weights(tmp_path):
    plan = ensure_plan(tmp_path, {"total_rounds": 12}, {"total_minutes": 240}, registry(),
                       started_epoch=1000, now=4600)
    # 终测预留 90 分钟（3×3）：240 − 60(已耗) − 90 − 10 = 80 分钟池子
    assert plan["time"]["role_pool_s"] == 4800
    assert {k: a["assigned_rounds"] for k, a in plan["allocations"].items()} == {
        "kernel": 3, "quant": 6, "hyperparam": 3}
    assert {a["max_s"] for a in plan["allocations"].values()} == {1600}
    assert "serving" not in plan["allocations"]


def test_fixed_times_exclude_preparation_and_never_shrink(tmp_path):
    plan = ensure_plan(tmp_path, {}, {"exact_minutes": {"kernel": 60}}, registry(), started_epoch=1, now=9999)
    assert plan["allocations"]["kernel"]["max_s"] == 3600
    assert plan["allocations"]["quant"]["max_s"] is None
    grant = control(tmp_path, "kernel", start=True, now=10000)
    assert grant["deadline_epoch"] == 13600
    assert validate_control(grant) == grant


def test_fixed_time_conflict_detected_before_and_after_baseline(tmp_path):
    with pytest.raises(ValueError, match="budget_insufficient"):
        options({"total_minutes": 60, "exact_minutes": {"kernel": 40}}, time=True)
    # 3×3 口径的终测预留是 90 分钟：固定时段仍要能在池子里放得下才算通过
    with pytest.raises(BudgetInsufficient, match="shortfall=600"):
        ensure_plan(tmp_path, {}, {"total_minutes": 200, "exact_minutes": {"kernel": 70}},
                    registry(), started_epoch=1000, now=3400)
    assert not (tmp_path / "state/budget-plan.json").exists()


def test_retry_and_cache_loss_keep_original_deadline(tmp_path):
    ensure_plan(tmp_path, {}, {"total_minutes": 120}, registry(), started_epoch=1000, now=1600)
    first = control(tmp_path, "kernel", start=True, now=1700)
    folder = tmp_path / "kernel/c0-r1"
    folder.mkdir(parents=True)
    brief = {"process": {"budget_control": first, "result_path": str(folder / "result.json")}}
    (folder / "handoff_brief.json").write_text(json.dumps(brief))
    assert control(tmp_path, "kernel", start=True, now=2000) == first
    # No Kernel snapshot yet: clock is still independently recoverable from brief.
    (tmp_path / "state/budget-usage.json").unlink()
    assert control(tmp_path, "kernel", start=True, now=3000) == first


def test_global_cutoff_tightens_late_role_but_does_not_finish_it(tmp_path):
    ensure_plan(tmp_path, {}, {"total_minutes": 190}, registry(), started_epoch=1000, now=1000)
    grant = control(tmp_path, "kernel", start=True, now=6300)
    assert grant["max_s"] == 1800
    assert grant["deadline_epoch"] == 6400
    assert summary(tmp_path)["domains"]["kernel"]["status"] == "running"
    assert summary(tmp_path)["domains"]["kernel"]["budget_exceeded"] is True
    record(tmp_path, "kernel", ended=True, reason="time_exhausted")
    assert summary(tmp_path)["domains"]["kernel"]["status"] == "finished"


def test_zero_role_is_skipped_and_shares_renormalized(tmp_path):
    plan = ensure_plan(tmp_path, {"total_rounds": 8, "exact_rounds": {"kernel": 0}},
                       {"total_minutes": 160}, registry(), started_epoch=1000, now=1000)
    assert plan["allocations"]["kernel"]["skipped"] is True
    assert [plan["allocations"][s]["assigned_rounds"] for s in ("quant", "hyperparam")] == [5, 3]
    assert [plan["allocations"][s]["max_s"] for s in ("quant", "hyperparam")] == [1800, 1800]
    with pytest.raises(ValueError, match="conflicting"):
        ensure_plan(tmp_path / "conflict", {"exact_rounds": {"kernel": 0}},
                    {"exact_minutes": {"kernel": 10}}, registry())


def test_time_default_renormalizes_over_registered_roles():
    assert distribute({"total_minutes": 150}, ("kernel", "hyperparam"), time=True, pool=600) == {
        "kernel": 300, "hyperparam": 300}


def test_migrate_signed_legacy_plan_without_reallocation(tmp_path):
    root = tmp_path / "state"
    root.mkdir()
    plan = {"version": 1, "config": {"total_rounds": 10, "weights": {}, "exact_rounds": {}},
            "plan_id": "legacy", "allocations": {}, "total_rounds": 10}
    plan["sha256"] = digest(plan)
    (root / "round-plan.json").write_text(json.dumps(plan))
    from tuner.round_budget import ensure_plan as legacy_ensure
    assert legacy_ensure(tmp_path, {}, registry()) == plan
    assert read_plan(tmp_path) == plan
    assert not (root / "round-plan.json").exists()


def test_task_elapsed_freezes_only_after_role_finishes(tmp_path, monkeypatch):
    from tuner.budget import finish
    ensure_plan(tmp_path, {}, {}, registry(), started_epoch=1000, now=1200)
    control(tmp_path, "kernel", start=True, now=1300)
    finish(tmp_path, "stop_budget")
    assert summary(tmp_path)["time"]["ended_epoch"] is None
    record(tmp_path, "kernel", ended=True)
    monkeypatch.setattr("tuner.budget.time.time", lambda: 1600)
    finish(tmp_path, "closed")
    monkeypatch.setattr("tuner.budget.time.time", lambda: 2000)
    assert summary(tmp_path)["time"]["elapsed_s"] == 600
    control(tmp_path, "kernel", start=True)
    assert summary(tmp_path)["time"]["ended_epoch"] is None


def test_restart_clears_the_previous_attempts_terminal_reason(tmp_path):
    """A crash retry is the same invocation: the old execution_failed must not
    keep describing a role that is running again."""
    ensure_plan(tmp_path, {}, {}, registry(), started_epoch=1000, now=1200)
    control(tmp_path, "kernel", start=True, now=1300)
    record(tmp_path, "kernel", ended=True, reason="execution_failed")
    assert summary(tmp_path)["domains"]["kernel"]["stop_reason"] == "execution_failed"
    control(tmp_path, "kernel", start=True, now=1400)
    domain = summary(tmp_path)["domains"]["kernel"]
    assert domain["status"] == "running"
    assert domain.get("stop_reason") is None


def test_retry_only_compares_the_frozen_invocation_identity():
    """Volatile per-assembly fields (time_budget/prior_state) are not identity."""
    from tuner.round_budget import invocation_identity

    base = {"brief_id": "brief-quant-c0-r1", "domain": "quant",
            "cycle": {"macro_cycle": 0, "round": 1},
            "process": {"workspace_dir": "/run/domains/quant/c0-r1",
                        "time_budget": {"total_s": 7200, "elapsed_s": 100,
                                        "remaining_disposable_s": 5300}}}
    retried = {**base, "process": {**base["process"],
                                   "time_budget": {"total_s": 7200, "elapsed_s": 260,
                                                   "remaining_disposable_s": 5140}}}
    assert invocation_identity(base) == invocation_identity(retried)
    assert invocation_identity({**base, "cycle": {"macro_cycle": 0, "round": 2}}) != invocation_identity(base)
    assert invocation_identity({**base, "process": {"workspace_dir": "/run/domains/quant/c0-r9"}}) != invocation_identity(base)
