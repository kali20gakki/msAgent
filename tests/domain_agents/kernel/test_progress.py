"""Progress contract: identity, concurrency, trusted facts and real lifecycle."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
import pytest
from jsonschema import ValidationError

from domain_agents.kernel.context import KernelContext
from domain_agents.kernel.contracts import ContractError, atomic_json, read_json
from domain_agents.kernel.progress import RoleStateStore
from domain_agents.kernel.progress import tool_registry
from domain_agents.kernel.progress import execution_progress, finalizing
from test_support import create_fixture


@pytest.fixture
def progress(tmp_path):
    brief, _ = create_fixture(tmp_path)
    context = KernelContext.load(brief, tmp_path)
    store = RoleStateStore(context, "execution-1")
    store.initialize()
    return store


def test_tool_cannot_change_identity_or_claim_observed(progress):
    registry = tool_registry(progress)
    async def exercise():
        await registry.invoke("report_progress", {"action": "enter", "stage": "analysis"})
        for key, value in (("execution_id", "another"), ("verification", "observed"),
                           ("execution_status", "completed"), ("best_candidate_id", "fake")):
            with pytest.raises(ValidationError):
                await registry.invoke("report_progress", {"action": "update", "stage": "analysis", key: value})
    asyncio.run(exercise())
    state = read_json(progress.path)
    assert state["execution_id"] == "execution-1"
    assert state["execution_status"] == "starting"
    assert state["stages"][3]["verification"] == "reported"


def test_retry_archives_and_rejects_late_updates(progress):
    progress.report({"action": "enter", "stage": "analysis"})
    replacement = RoleStateStore(progress.context, "execution-2")
    replacement.initialize()
    with pytest.raises(ContractError, match="stale"):
        progress.report({"action": "complete", "stage": "analysis"})
    previous = progress.context.workspace / "progress/attempts/execution-1/state.json"
    assert read_json(previous)["execution_id"] == "execution-1"
    assert read_json(replacement.path)["attempt"] == 2


def test_locked_updates_no_lost_revisions(progress):
    progress.report({"action": "enter", "stage": "optimization"})
    with ThreadPoolExecutor(max_workers=5) as executor:
        list(executor.map(lambda i: progress.report({"action": "update", "stage": "optimization",
                                                    "message": str(i)}), range(20)))
    assert read_json(progress.path)["revision"] == 21


def test_failed_atomic_replace_preserves_previous_snapshot(progress, monkeypatch):
    from domain_agents.kernel import contracts

    before = progress.path.read_bytes()
    def fail_replace(*args):
        raise OSError("publication interrupted")
    monkeypatch.setattr(contracts.os, "replace", fail_replace)
    with pytest.raises(OSError, match="publication interrupted"):
        progress.report({"action": "enter", "stage": "analysis"})
    assert progress.path.read_bytes() == before
    assert not list(progress.path.parent.glob(".state.json.*.tmp"))


def test_failure_does_not_complete_unexecuted_stages(progress):
    progress.report({"action": "enter", "stage": "optimization", "step": "accuracy"})
    progress.lifecycle("timed_out", error={"message": "deadline"})
    state = read_json(progress.path)
    assert state["stages"][4]["status"] == "interrupted"
    assert state["stages"][5]["status"] == "pending"
    with pytest.raises(ContractError, match="terminal"):
        progress.report({"action": "complete", "stage": "optimization"})


def test_step_completion_does_not_complete_parent_stage(progress):
    progress.report({"action": "enter", "stage": "source_mapping", "step": "model_start"})
    progress.report({"action": "complete", "stage": "source_mapping", "step": "model_start"})
    state = read_json(progress.path)
    assert state["stages"][1]["status"] == "running"
    assert state["stages"][1]["finished_at"] is None
    state = progress.report({"action": "complete", "stage": "source_mapping"})
    assert state["stages"][1]["status"] == "completed"


def test_receipt_keeps_execution_completion_separate_from_domain_status(progress):
    async def exercise():
        async with execution_progress(progress.context, "execution-2") as store:
            store.report({"action": "enter", "stage": "delivery"})
            with finalizing(store, True):
                assert read_json(store.path)["execution_status"] == "finalizing"
            atomic_json(store.context.evidence / "invocation_receipt.json",
                        {"domain_status": "needs_input", "sdk_status": "completed"})
    asyncio.run(exercise())
    state = read_json(progress.path)
    assert state["execution_status"] == "completed"
    assert state["domain_status"] == "needs_input"
    assert state["finalization"] == {"cleanup": "completed", "delivery_check": "completed"}
    assert state["stages"][6]["verification"] == "observed"
    assert state["stages"][4]["status"] == "pending"


def test_first_update_from_old_child_cannot_bind_to_replacement(progress, monkeypatch):
    from domain_agents.kernel.lifecycle import REPORT_NAME
    from domain_agents.kernel.progress import runtime_step

    replacement = RoleStateStore(progress.context, "execution-2")
    replacement.initialize()
    atomic_json(progress.context.workspace / REPORT_NAME,
                {"state": "running", "attempt_id": "execution-2"})
    monkeypatch.setenv("TUNER_DOMAIN_REAP_MARK", "execution-1")
    runtime_step(progress.context, "optimization", "performance")
    assert read_json(replacement.path)["revision"] == 0
    monkeypatch.setenv("TUNER_DOMAIN_REAP_MARK", "execution-2")
    runtime_step(progress.context, "optimization", "performance")
    assert read_json(replacement.path)["current_step"] == "performance"


def test_failed_delivery_check_is_explicit_after_successful_cleanup(progress):
    async def exercise():
        with pytest.raises(ContractError, match="invalid delivery"):
            async with execution_progress(progress.context, "execution-2") as store:
                with finalizing(store, True):
                    assert read_json(store.path)["finalization"]["cleanup"] == "running"
                assert read_json(store.path)["finalization"]["delivery_check"] == "running"
                raise ContractError("invalid delivery")
    asyncio.run(exercise())
    state = read_json(progress.path)
    assert state["execution_status"] == "failed"
    assert state["finalization"] == {"cleanup": "completed", "delivery_check": "failed"}


def test_resume_model_best_comes_from_model_verdict_not_checkpoint_round(progress):
    context = progress.context
    directory = context.evidence / "workflow"
    atomic_json(directory / "operator-attempts.json", {"attempts": [
        {"attempt": 1, "candidate_id": "H1", "state": "completed", "model_rounds": [1, 2]}]})
    verdict = {"action": "continue", "best_round": 2}
    atomic_json(directory / "decision.json", verdict)
    atomic_json(directory / "decision-receipt.json", {"verdict": verdict})
    state = progress.resumed({"round": 7, "model_best_round": 5, "plan_ref": None,
                              "evidence": "evidence/checkpoint.json"})
    assert (state["iteration"], state["candidate_id"], state["best_candidate_id"]) == (1, "H1", "model-round-002")
    assert state["current_step"] == "restore"
    before = progress.path.read_bytes()
    atomic_json(directory / "decision.json", {"action": "continue", "best_round": 99})
    with pytest.raises(ContractError, match="differs from its receipt"):
        progress.resumed({"round": 7, "plan_ref": None, "evidence": "evidence/checkpoint.json"})
    assert progress.path.read_bytes() == before


def test_forward_update_requires_explicit_enter_for_kernel(progress):
    """Kernel keeps the strict contract: a later stage needs an explicit enter."""
    progress.report({"action": "enter", "stage": "analysis"})
    with pytest.raises(ContractError, match="different current stage"):
        progress.report({"action": "update", "stage": "optimization"})

def test_kernel_enter_does_not_complete_previous_stage(progress):
    progress.report({"action": "enter", "stage": "analysis"})
    state = progress.report({"action": "enter", "stage": "optimization"})
    assert next(row for row in state["stages"] if row["id"] == "analysis")["status"] == "running"


def test_report_progress_returns_cooperative_budget(progress, monkeypatch):
    from domain_agents.kernel import round_budget

    progress.context.brief["process"]["budget_control"] = {"enabled": True}
    monkeypatch.setattr(round_budget, "state", lambda context: {
        "completed_rounds": 2, "assigned_rounds": 6,
    })
    monkeypatch.setattr(type(progress.context), "remaining", lambda self, **kwargs: 123)
    result = asyncio.run(tool_registry(progress).invoke(
        "report_progress", {"action": "enter", "stage": "analysis"}))
    assert result["budget"]["completed_rounds"] == 2
    assert result["budget"]["max_rounds"] == 6
    assert result["budget"]["remaining_s"] == 123
