import asyncio
import hashlib
import json
import sqlite3

import pytest

from domain_agents.common.role_progress import ContractError
from domain_agents.optix.progress import create_store, observe, tool_registry
from tuner.monitor import RunMonitor


def _brief(workspace):
    return {
        "run_id": workspace.parents[2].name,
        "brief_id": "hyperparam-c0-r1",
        "cycle": {"macro_cycle": 0, "round": 1},
        "process": {"workspace_dir": str(workspace)},
    }


def test_observer_reads_trial_metrics(tmp_path):
    folder = tmp_path / "trials" / "candidate"
    folder.mkdir(parents=True)
    (folder / "trial.json").write_text(json.dumps({
        "id": "candidate", "phase": "search", "status": "measured", "started": True,
        "metrics": {"throughput_median": 123, "latency": {}}, "meets_slo": False,
    }), encoding="utf-8")
    observation = observe(folder.parent)
    assert observation["last_round"]["candidate_id"] == "candidate"
    assert observation["last_round"]["performance"]["generate_speed"] == 123
    assert observation["last_round"]["slo_violated"] is True


def test_monitor_uses_registered_spawn_and_rejects_stale_attempt(tmp_path):
    root = tmp_path / "run"
    workspace = root / "domains/hyperparam/c0-r1"
    workspace.mkdir(parents=True)
    brief = _brief(workspace)
    spawn = {"reap_mark": "attempt-1", "started_epoch": 100}
    (workspace / "spawn.json").write_text(json.dumps(spawn))
    store = create_store(brief, workspace, brief["brief_id"] + ":attempt-1")
    store.initialize()
    store.lifecycle("running")
    (root / "state").mkdir()
    with sqlite3.connect(root / "state/coordinator.db") as db:
        db.execute("CREATE TABLE tasks (run_id TEXT, kind TEXT, params_json TEXT, state TEXT)")
        db.execute("INSERT INTO tasks VALUES (?,?,?,?)", (
            root.name, "domain.spawn", json.dumps({"slot": "hyperparam", "brief": brief}), "succeeded",
        ))
    monitor = RunMonitor(root)
    monitor._phase = "DOMAIN_HYPERPARAM"
    assert monitor._read_optix_state()["execution_id"] == hashlib.sha256(
        (brief["brief_id"] + ":attempt-1").encode()
    ).hexdigest()[:24]
    monitor._hyperparam_entered_at = 101
    assert monitor._read_optix_state()["execution_status"] == "waiting"
    monitor._hyperparam_entered_at = 99
    (workspace / "state.json").write_text("{", encoding="utf-8")
    assert monitor._read_optix_state()["read_status"] == "last_valid"
    (workspace / "spawn.json").write_text(json.dumps({"reap_mark": "attempt-2"}))
    assert monitor._read_optix_state()["execution_status"] == "waiting"


def test_tool_registry_reports_semantic_progress(tmp_path):
    workspace = tmp_path / "run/domains/hyperparam/c0-r1"
    workspace.mkdir(parents=True)
    store = create_store(_brief(workspace), workspace, "invocation")
    store.initialize()
    store.lifecycle("running")
    registry = tool_registry(store)
    result = asyncio.run(registry.invoke("report_progress", {"action": "enter", "stage": "preparation"}))
    assert result["recorded"]


def test_forward_progress_implicitly_enters_stage(tmp_path):
    workspace = tmp_path / "run/domains/hyperparam/c0-r1"
    workspace.mkdir(parents=True)
    store = create_store(_brief(workspace), workspace, "auto-enter")
    store.initialize()
    store.lifecycle("running")
    store.report({"action": "enter", "stage": "preparation", "message": "prepared"})
    store.report({"action": "update", "stage": "search", "step": "evaluate", "candidate_id": "r1-a"})
    state = json.loads((workspace / "state.json").read_text(encoding="utf-8"))
    assert state["current_stage"] == "search"
    assert state["current_step"] == "evaluate"
    assert state["candidate_id"] == "r1-a"
    # preparation running -> completed；baseline 未进入过，仍为 pending；search 自动进入并 running
    assert [row["status"] for row in state["stages"][:3]] == ["completed", "pending", "running"]
    # 回退仍被拒绝
    with pytest.raises(ContractError, match="different current stage"):
        store.report({"action": "update", "stage": "baseline", "message": "backwards"})


def test_tool_returns_rejection_reason(tmp_path):
    workspace = tmp_path / "run/domains/hyperparam/c0-r1"
    workspace.mkdir(parents=True)
    store = create_store(_brief(workspace), workspace, "reject-reason")
    store.initialize()
    store.lifecycle("running")
    store.report({"action": "enter", "stage": "verification"})
    registry = tool_registry(store)
    rejected = asyncio.run(registry.invoke(
        "report_progress", {"action": "complete", "stage": "preparation"}))
    assert rejected["recorded"] is False
    assert "different current stage" in rejected["error"]
    accepted = asyncio.run(registry.invoke(
        "report_progress", {"action": "complete", "stage": "delivery"}))
    assert accepted["recorded"] is True
    state = json.loads((workspace / "state.json").read_text(encoding="utf-8"))
    assert state["current_stage"] == "delivery"
    assert state["stages"][-1]["status"] == "completed"
    assert state["stages"][3]["status"] == "completed"

@pytest.mark.parametrize("action", ["enter", "update", "complete", "skip", "issue"])
def test_optix_rejects_all_backward_progress_actions(tmp_path, action):
    workspace = tmp_path / "run/domains/hyperparam/c0-r1"
    workspace.mkdir(parents=True)
    store = create_store(_brief(workspace), workspace, "backward")
    store.initialize()
    store.report({"action": "enter", "stage": "search"})
    with pytest.raises(ContractError, match="stages only move forward"):
        store.report({"action": action, "stage": "baseline", "message": "test"})
    assert json.loads(store.path.read_text(encoding="utf-8"))["current_stage"] == "search"


def test_step_complete_enters_stage_as_running(tmp_path):
    """A forward complete-with-step enters the stage without closing it."""
    workspace = tmp_path / "run/domains/hyperparam/c0-r1"
    workspace.mkdir(parents=True)
    store = create_store(_brief(workspace), workspace, "step-complete")
    store.initialize()
    store.lifecycle("running")
    store.report({"action": "enter", "stage": "preparation"})
    store.report({"action": "complete", "stage": "verification", "step": "cleanup"})
    state = json.loads((workspace / "state.json").read_text(encoding="utf-8"))
    assert state["current_stage"] == "verification"
    assert state["stages"][0]["status"] == "completed"
    assert state["stages"][3]["status"] == "running"
    assert state["stages"][3]["finished_at"] is None