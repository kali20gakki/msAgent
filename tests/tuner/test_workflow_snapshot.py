"""Workflow snapshots preserve contracts and never promote unverified claims."""

import json

import pytest

from tuner.phases.model import PhaseState
from tuner.state.artifacts import atomic_write_json
from tuner.state.workflow import WorkflowState


def seed_workflow_host(run_dir):
    """Seed one legal Workflow frame before a coordinator is built.

    The run root state.json is shared now: the Workflow snapshot owns the
    schema keys, and the progress account (stages/current_stage/status/
    updated_at) joins by read-modify-write, keeping the Workflow keys. The
    schema check in load_or_init rejects a host without the Workflow keys,
    so a coordinator built on an empty run_dir would try to write its first
    frame into a host the progress account just created and fail softly ever
    after. A host with one legal frame is what the account is designed to
    live with; every coordinator-level test here starts from one.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    WorkflowState(run_dir).save(PhaseState().to_dict())


def seed(tmp_path):
    resolved = {"model_path": "/models/example", "tensor_parallel_size": 2,
                "serve_command": ["vllm", "serve", "/models/example", "--tensor-parallel-size", "2",
                                  "--max-num-batched-tokens", "8192", "--port", "18007", "--dtype", "bfloat16"],
                "aisbench_args": {"perf": {"input_len": 128, "output_len": 16, "batch_size": 2}}}
    atomic_write_json(tmp_path / "baseline/resolved.json", resolved)
    atomic_write_json(tmp_path / "baseline/baseline.json", {"throughput_median": 100})
    return resolved


def test_latest_phase_baseline_and_launch_are_consistent(tmp_path):
    seed(tmp_path)
    store = WorkflowState(tmp_path)
    store.save(PhaseState(phase="BASELINE").to_dict())
    state = store.save(PhaseState(phase="DOMAIN_KERNEL", macro_cycle=1).to_dict())
    assert state["phase"] == "DOMAIN_KERNEL"
    assert state["current_best"]["throughput"] == 100
    assert state["current_best"]["accuracy"] is None
    assert state["current_best"]["launch"]["args"]["max-num-batched-tokens"] == 8192
    assert "port" not in state["current_best"]["launch"]["args"]
    assert state["contract"]["parallel"]["tp"] == 2


def test_contract_change_rejected_without_replacing_previous_snapshot(tmp_path):
    resolved = seed(tmp_path)
    store = WorkflowState(tmp_path)
    phase = PhaseState().to_dict()
    before = store.save(phase)
    resolved["aisbench_args"]["perf"]["batch_size"] = 3
    atomic_write_json(tmp_path / "baseline/resolved.json", resolved)
    with pytest.raises(ValueError, match="frozen"):
        store.save(phase)
    assert json.loads(store.path.read_text()) == before


def test_current_step_follows_running_task_and_clears_at_close(tmp_path, monkeypatch):
    from test_coordinator import make_coordinator

    seed_workflow_host(tmp_path / "tuner-demo")
    coordinator = make_coordinator(tmp_path)
    execute = coordinator.dispatcher.execute

    def check_during_execution(task, **kwargs):
        assert WorkflowState(coordinator.run_dir).load_or_init()["current_step"] == task.kind
        return execute(task, **kwargs)

    monkeypatch.setattr(coordinator.dispatcher, "execute", check_during_execution)
    coordinator.tick()
    assert WorkflowState(coordinator.run_dir).load_or_init()["current_step"] is None
    coordinator.machine.state.phase = "BASELINE"
    coordinator.store.insert_task({"task_id": "perf", "kind": "bench.perf", "state": "running"})
    coordinator._refresh_workflow_state()
    snapshot = WorkflowState(coordinator.run_dir)
    assert snapshot.load_or_init()["current_step"] == "bench.perf"
    coordinator.machine.state.phase = "CLOSE"
    coordinator._refresh_workflow_state()
    assert snapshot.load_or_init()["current_step"] is None
    coordinator.store.close()


@pytest.mark.parametrize("field", ["contract", "current_best", "baseline_tput", "schema_version"])
def test_phase_update_cannot_overwrite_contract_or_results(tmp_path, field):
    seed(tmp_path)
    store = WorkflowState(tmp_path)
    phase = PhaseState().to_dict()
    original = store.save(phase)
    with pytest.raises(ValueError, match="only phase fields"):
        store.save({**phase, field: "unexpected overwrite"})
    assert json.loads(store.path.read_text()) == original


@pytest.mark.parametrize("damaged", [{}, {"schema_version": 1}])
def test_damaged_existing_snapshot_is_not_treated_as_a_new_run(tmp_path, damaged, caplog):
    seed(tmp_path)
    store = WorkflowState(tmp_path)
    atomic_write_json(store.path, damaged)
    before = store.path.read_bytes()
    store.refresh(PhaseState(phase="CLOSE").to_dict())
    assert store.path.read_bytes() == before
    assert "could not be refreshed" in caplog.text


@pytest.mark.parametrize("stage", [None, "stable", "total"])
def test_model_best_updates_metrics_and_launch_once_and_rebuilds_from_account(tmp_path, stage):
    from test_coordinator import make_coordinator
    seed_workflow_host(tmp_path / "tuner-demo")
    coordinator = make_coordinator(tmp_path)
    root = coordinator.run_dir
    seed(root)
    if stage is not None:
        atomic_write_json(root / "baseline/baseline.json", {"throughput_median": 100, "metric_stage": stage})
    best = {"throughput": 110, "accuracy": None,
            "launch": {"parallel": {"tp": 2}, "args": {"max-num-batched-tokens": 16384}, "env": {}, "pd": None},
            "proposal_ref": "kernel/c0-r1/proposals/best.json", "evidence_refs": ["kernel/c0-r1/evidence/workflow/decision.json"]}
    coordinator.store.insert_task({"task_id": "accepted", "kind": "domain.collect", "state": "succeeded"})
    coordinator.store.record_task_metrics("accepted", {"workflow_best": best})
    coordinator._refresh_workflow_state()
    store = WorkflowState(root)
    first = store.load_or_init()
    assert first["current_best"] == {k: best[k] for k in ("throughput", "accuracy", "launch")}
    assert first["baseline_tput"] == 100
    assert first["contract"]["parallel"]["tp"] == 2
    if stage is None:
        assert first["cumulative_gain_validated"] == pytest.approx(10)
    else:
        assert first["cumulative_gain_validated"] is None
    coordinator._refresh_workflow_state()
    assert store.load_or_init() == first
    store.path.unlink()
    coordinator._refresh_workflow_state()
    # A rebuild re-projects only the Workflow keys. The progress account
    # shares this file but takes no part in a snapshot rebuild, so compare
    # the Workflow's own keys, not the whole host.
    progress_keys = {"stages", "current_stage", "status", "updated_at"}
    rebuilt = store.load_or_init()
    assert rebuilt == {k: v for k, v in first.items() if k not in progress_keys}
    coordinator.store.close()
