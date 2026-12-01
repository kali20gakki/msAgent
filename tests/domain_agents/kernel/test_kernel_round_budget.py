"""Recorded Kernel integration loops; no NPU or model API required."""

import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

from domain_agents.kernel.checkpoints import begin_attempt, _read, _restore, _publish
from domain_agents.kernel.context import KernelContext
from domain_agents.kernel.contracts import ContractError, atomic_json, read_json
from domain_agents.kernel.model_loop import start_operator, finish_operator, evaluate_model_loop, validate_model_stop
from domain_agents.kernel.round_budget import state, usage, verify_usage
from domain_agents.kernel.delivery import negative_result, result_object
from test_support import create_fixture


@pytest.fixture
def kernel(tmp_path):
    return create_kernel(tmp_path)


def create_kernel(root, *, read_only=(), initialize=True):
    brief_path, _ = create_fixture(root)
    brief = read_json(brief_path)
    brief["schema_version"] = "1.5"
    brief["process"]["deadline_wall_clock_s"] = 3600
    brief["process"]["read_only_paths"].extend(map(str, read_only))
    brief["process"]["round_budget"] = {
        "plan_id": "rb-test", "plan_sha256": "a" * 64, "allocation_id": "rb-test:kernel",
        "unit": "kernel_operator_e2e/v1", "assigned_rounds": 3, "attempt_limit": 6}
    brief["baseline_reference"]["metrics"] = {"throughput_qps": 100}
    brief["baseline_reference"]["noise_band_pct"] = 1
    brief["measurement_protocol"]["judge"]["value"] = 105
    atomic_json(brief_path, brief)
    atomic_json(Path(brief["baseline_reference"]["launch"]["recipe_ref"]), {"kernel": {}})
    context = KernelContext.load(brief_path, root)
    directory = context.evidence / "workflow"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "profile.log").write_text("profile data")
    ledger = {"schema_version": 1, "implementation": "v0",
              "coverage": [{"host": "localhost", "cards": [0], "status": "profiled", "evidence": ["workflow/profile.log"]}],
              "candidates": [{"id": name, "status": "pending", "reason": "profiled hotspot",
                              "operator_identity": {"entrypoint": f"module.{name}", "implementation_scope": f"src/{name}.py"}}
                             for name in ("A", "B", "C", "D", "E", "F", "G")]}
    atomic_json(directory / "candidates.json", ledger)
    atomic_json(directory / "model-history.json", [])
    if initialize:
        begin_attempt(context, resume=False)
    return context


@pytest.mark.parametrize('cap', [False, True])
def test_partial_delivery_preserves_checkpoint_progress_and_verifies_receipt(tmp_path, monkeypatch, cap):
    from domain_agents.kernel import delivery_checks
    from domain_agents.kernel.context import digest
    context = capped_kernel(tmp_path) if cap else create_kernel(tmp_path)
    atomic_json(context.workspace / 'proposal.json', {'id': 'best', 'change': {
                'files': [{'path': 'op.py', 'sha256': 'verified'}]}})
    result = result_object(context, status='partial', detail='verified patch, search unfinished',
                           proposals=['proposal.json'], turns_used=1, runtime='fixture', budget_exhausted=False)
    monkeypatch.setattr(delivery_checks, 'verify_patch', lambda *_: {'kind': 'measured', 'files': {'op.py': 'sha'}})
    normalized, report = delivery_checks.normalize_delivery(context, result)
    assert normalized['round_usage']['completed_rounds'] == 0
    assert normalized['round_usage']['shortfall_reason'] == 'partial_delivery'
    atomic_json(context.result_path, normalized)
    with pytest.raises(ContractError):
        verify_usage(context.brief, context.run_root, normalized['round_usage'])
    atomic_json(context.evidence / 'invocation_receipt.json', {'sdk_status': 'completed',
                'result_sha256': digest(normalized), 'process_check': report})
    assert verify_usage(context.brief, context.run_root, normalized['round_usage']) == normalized['round_usage']


def complete(context, candidate, metric=110, *, local=False, rejected=False):
    directory = context.evidence / "workflow"
    entry = start_operator(context, candidate)
    history = json.loads((directory / "model-history.json").read_text())
    numbers = []
    if not local:
        n = len(history) + 1
        numbers = [n]
        history.append({"round": n, "metrics": {} if rejected else {"throughput_qps": metric},
                        "precision_pass": not rejected, "service_stable": True,
                        "comparable": True, "load_verified": True})
    atomic_json(directory / "model-history.json", history)
    if not local:
        preview = evaluate_model_loop(context)
        assert preview["finish_operator_required"] is True
        assert preview["action"] == "continue"
    ledger = read_json(directory / "candidates.json")
    (directory / f"{candidate}.log").write_text("actual integration and final state validation")
    decision = "rollback" if rejected or metric <= 110 and candidate != "A" else "keep"
    if local:
        decision = "rollback"
    before = ledger["implementation"]
    after = f"v-{candidate}" if decision == "keep" else before
    trial = {"candidate_id": candidate, "outcome": "precision_failed" if rejected else "no_gain",
             "artifacts": [f"workflow/{candidate}.log"],
             "integration": {"load_verified": True, "comparable": True, "final_state_verified": True,
                             "decision": decision, "effective_implementation": after,
                             "artifacts": [f"workflow/{candidate}.log"]}}
    atomic_json(directory / f"{candidate}.json", trial)
    for c in ledger["candidates"]:
        if c["id"] == candidate:
            c.update(status="tested", evidence=[f"workflow/{candidate}.json"])
    atomic_json(directory / "candidates.json", ledger)
    finish_operator(context, f"workflow/{candidate}.json", numbers)
    ledger["implementation"] = after
    atomic_json(directory / "candidates.json", ledger)
    return entry


def capped_kernel(root, *, rounds=3, seconds=None, goal=1000):
    import time
    context = create_kernel(root, initialize=False)
    grant = context.brief["process"]["round_budget"]
    grant.update(semantics="cap", assigned_rounds=rounds, attempt_limit=None)
    now = time.time()
    context.brief["process"]["budget_control"] = {
        "version": 2, "plan_id": grant["plan_id"], "allocation_id": grant["allocation_id"],
        "max_rounds": rounds, "max_s": seconds, "started_epoch": now,
        "deadline_epoch": now + seconds if seconds is not None else None}
    context.brief["measurement_protocol"]["judge"]["value"] = goal
    begin_attempt(context, resume=False)
    return context


def test_cap_stops_at_business_round_limit_and_delivers_after_time_passes(tmp_path):
    context = capped_kernel(tmp_path, rounds=1)
    complete(context, "A")
    verdict = evaluate_model_loop(context)
    assert verdict["stop_reason"] == "max_rounds"
    result = result_object(context, status="exhausted", detail="cap", proposals=[], turns_used=999,
                           runtime="test", budget_exhausted=True)
    assert result["round_usage"]["shortfall_reason"] == "max_rounds"
    validate_model_stop(context, result)
    assert verify_usage(context.brief, context.run_root, result["round_usage"])["completed_rounds"] == 1
    with pytest.raises(ContractError, match="cannot start"):
        start_operator(context, "B")


def test_cap_allows_goal_early_exit(tmp_path):
    context = capped_kernel(tmp_path, rounds=3, goal=105)
    complete(context, "A")
    assert evaluate_model_loop(context)["stop_reason"] == "goal_reached"
    result = result_object(context, status="exhausted", detail="goal", proposals=[], turns_used=1,
                           runtime="test", budget_exhausted=False)
    assert verify_usage(context.brief, context.run_root, result["round_usage"])["completed_rounds"] == 1


def test_time_admission_requires_evidence_and_recent_whole_round_durations(tmp_path):
    import time
    from domain_agents.kernel.budget import estimate, apply
    context = capped_kernel(tmp_path, rounds=None, seconds=1000)
    assert evaluate_model_loop(context)["action"] == "estimate_required"
    with pytest.raises(ContractError, match="nonempty"):
        estimate(context, "A", 20)
    prediction = estimate(context, "A", 100, evidence=["workflow/profile.log"])
    assert evaluate_model_loop(context, next_estimate=prediction)["can_start_next_round"] is True
    assert start_operator(context, "A")["state"] == "running"
    verdict = {"action": "continue", "stop_reason": None, "directive": "continue"}
    history = [{"business_round_no": n, "started_epoch": 1000, "ended_epoch": 1500} for n in range(1, 4)]
    remaining = context.brief["process"]["budget_control"]["deadline_epoch"] - 700
    decided = apply(context, verdict, history, next_estimate=prediction, now=remaining)
    assert decided["stop_reason"] == "insufficient_time_for_next_round"
    assert decided["next_round_estimate"]["required_s"] == 745


def test_estimate_insufficient_stops_and_is_independently_verified(tmp_path):
    from domain_agents.kernel.budget import estimate
    context = capped_kernel(tmp_path, rounds=3, seconds=200)
    prediction = estimate(context, "A", 100, evidence=["workflow/profile.log"])
    assert evaluate_model_loop(context, next_estimate=prediction)["stop_reason"] == "insufficient_time_for_next_round"
    result = result_object(context, status="exhausted", detail="too short", proposals=[], turns_used=1,
                           runtime="test", budget_exhausted=False)
    assert verify_usage(context.brief, context.run_root, result["round_usage"])["completed_rounds"] == 0


def test_timeout_during_profiling_allows_summary_without_fabricated_round(tmp_path):
    context = capped_kernel(tmp_path, seconds=1)
    (context.evidence / "workflow/candidates.json").unlink()
    (context.evidence / "workflow/model-history.json").unlink()
    assert evaluate_model_loop(context)["stop_reason"] == "budget"
    result = negative_result(context, status="exhausted", detail="time spent profiling", turns_used=1, runtime="test")
    assert result["round_usage"]["completed_rounds"] == 0
    assert verify_usage(context.brief, context.run_root, result["round_usage"])["shortfall_reason"] == "time_exhausted"
    assert context.remaining() >= 120  # Cleanup commands are still usable.


def test_interrupted_operator_requires_verified_rollback_and_never_counts(tmp_path):
    context = capped_kernel(tmp_path)
    start_operator(context, "A")
    directory = context.evidence / "workflow"
    trial = {"candidate_id": "A", "outcome": "no_gain", "artifacts": ["workflow/profile.log"],
             "integration": {"decision": "rollback", "final_state_verified": True,
                             "effective_implementation": "wrong", "artifacts": ["workflow/profile.log"]}}
    atomic_json(directory / "abort.json", trial)
    with pytest.raises(ContractError, match="verified rollback"):
        finish_operator(context, "workflow/abort.json", [], aborted=True)
    trial["integration"]["effective_implementation"] = "v0"
    atomic_json(directory / "abort.json", trial)
    finish_operator(context, "workflow/abort.json", [], aborted=True)
    assert state(context)["completed_rounds"] == 0
    assert state(context)["active_attempt"] is None
    assert evaluate_model_loop(context)["action"] == "continue"
    assert verify_usage(context.brief, context.run_root)["completed_rounds"] == 0


def test_three_hotspots_continue_after_goal_and_no_gain(kernel):
    complete(kernel, "A", 110)
    assert state(kernel)["completed_rounds"] == 1
    assert evaluate_model_loop(kernel)["action"] == "continue"
    complete(kernel, "B", 100)
    assert evaluate_model_loop(kernel)["directive"] == "rollback"
    complete(kernel, "C", 100)
    assert state(kernel)["completed_rounds"] == 3
    assert evaluate_model_loop(kernel)["stop_reason"] == "quota_fulfilled"
    with pytest.raises(ContractError, match="cannot start"):
        start_operator(kernel, "D")
    result = result_object(kernel, status="exhausted", detail="done", proposals=[],
                           turns_used=1, runtime="test", budget_exhausted=False)
    validate_model_stop(kernel, result)
    assert verify_usage(kernel.brief, kernel.run_root, result["round_usage"])["completed_rounds"] == 3


def test_local_failure_not_a_round_and_correctness_rejection_can_count(kernel):
    complete(kernel, "A", local=True)
    assert state(kernel)["completed_rounds"] == 0
    complete(kernel, "B", rejected=True)
    assert state(kernel)["completed_rounds"] == 1
    assert state(kernel)["attempts_started"] == 2


def test_duplicate_finish_is_idempotent_and_same_hotspot_cannot_repeat(kernel):
    complete(kernel, "A")
    finish_operator(kernel, "workflow/A.json", [1])
    assert state(kernel)["completed_rounds"] == 1
    ledger = read_json(kernel.evidence / "workflow/candidates.json")
    ledger["candidates"][1]["operator_identity"] = ledger["candidates"][0]["operator_identity"]
    atomic_json(kernel.evidence / "workflow/candidates.json", ledger)
    with pytest.raises(ContractError, match="hotspot already"):
        start_operator(kernel, "B")


def test_start_replay_does_not_consume_new_attempt(kernel):
    assert start_operator(kernel, "A") == start_operator(kernel, "A")
    assert state(kernel)["attempts_started"] == 1


def test_crash_before_checkpoint_does_not_commit(kernel):
    with patch("domain_agents.kernel.checkpoints._publish", side_effect=OSError("crash")):
        with pytest.raises(OSError, match="crash"):
            complete(kernel, "A")
    assert state(kernel)["completed_rounds"] == 0
    # Resume restores the old task account but keeps cumulative attempt metadata.
    begin_attempt(kernel, resume=True)
    assert state(kernel)["attempts_started"] == 1
    assert not (kernel.evidence / "workflow/operator-attempts.json").exists()
    complete(kernel, "A")
    assert state(kernel)["attempts_started"] == 1
    assert state(kernel)["completed_rounds"] == 1


def test_crash_after_publish_retains_count_and_local_checkpoints_preserve_it(kernel):
    complete(kernel, "A")
    before = _read(kernel)
    _publish(kernel, before["round"] + 1, before["decision"], "local intermediate", before["evidence"])
    assert state(kernel)["completed_rounds"] == 1
    begin_attempt(kernel, resume=True)
    assert state(kernel)["completed_rounds"] == 1
    assert len(read_json(kernel.evidence / "workflow/operator-attempts.json")["attempts"]) == 1


def test_uncommitted_workspace_changes_do_not_change_verified_count(kernel):
    complete(kernel, "A")
    reported = usage(kernel)
    atomic_json(kernel.evidence / "workflow/operator-attempts.json", {"attempts": []})
    assert verify_usage(kernel.brief, kernel.run_root, reported)["completed_rounds"] == 1


def test_integration_evidence_required_and_failure_cannot_be_counted(kernel):
    directory = kernel.evidence / "workflow"
    with patch("domain_agents.kernel.round_budget.validate_completed", side_effect=ContractError("invalid integration")):
        with pytest.raises(ContractError, match="invalid integration"):
            complete(kernel, "A")
    assert state(kernel)["completed_rounds"] == 0


def test_premature_normal_delivery_is_rejected(kernel):
    complete(kernel, "A")
    evaluate_model_loop(kernel)
    result = result_object(kernel, status="exhausted", detail="early", proposals=[],
                           turns_used=1, runtime="test", budget_exhausted=False)
    with pytest.raises(ContractError, match="requires continue"):
        validate_model_stop(kernel, result)


def test_resume_does_not_reset_time_origin(kernel):
    started = kernel.start()["started_epoch"]
    begin_attempt(kernel, resume=True)
    assert kernel.start()["started_epoch"] == started


def test_usage_accepts_external_read_only_model_and_framework(tmp_path):
    model = tmp_path / "models/model"
    framework = tmp_path / "opt/vllm"
    model.mkdir(parents=True)
    framework.mkdir(parents=True)
    (model / "config.json").write_text("model input")
    context = create_kernel(tmp_path / "run", read_only=(model, framework))
    complete(context, "A")
    assert verify_usage(context.brief, context.run_root, usage(context))["completed_rounds"] == 1
    assert (model / "config.json").read_text() == "model input"


@pytest.mark.parametrize("distributed", [False, True], ids=["local", "distributed"])
def test_self_tests_continue_between_business_rounds_and_after_resume(kernel, distributed):
    import sys
    from domain_agents.kernel.testing import prepare, self_test

    plan_ref = "inputs/kernel_context.json"
    source = kernel.workspace / "source/kernel.py"
    if distributed:
        worker = source.with_name("fixture_test.py")
        worker.write_text(worker.read_text().replace("import argparse,hashlib,json", "import argparse,hashlib,json,os")
            .replace("base=Path('../evidence/tests/baseline/source.json')", "base=Path(os.environ['KERNEL_BASELINE_DIR'])/'source.json'"))
        plan = read_json(kernel.run_root / plan_ref)
        plan.update(execution_mode="multi_node_cpu_fixture", test_scope="independent", targets=[
            {"id": f"node-{i}", "host": "localhost", "transport": "local", "python": sys.executable,
             "root": str(kernel.scratch / "targets" / f"node-{i}"),
             "cards": [], "runtime_device_ids": [], "rank": i, "runtime_files": ["source/kernel.py"],
             "discovery_modules": ["json"], "source_files": [str(source)]}
            for i in range(2)])
        plan.pop("runtime_files")
        atomic_json(kernel.run_root / plan_ref, plan)

    prepare(kernel, plan_ref)
    assert self_test(kernel, plan_ref, "baseline", allow_execution=True)["ok"]
    source.write_text("FACTOR = 2\n")
    assert self_test(kernel, plan_ref, "candidate-001", allow_execution=True)["selection"]["kept"]
    complete(kernel, "A")
    assert _read(kernel)["round"] == 2
    source.write_text("FACTOR = 3\n")
    assert self_test(kernel, plan_ref, "candidate-002", allow_execution=True)["selection"]["kept"]
    assert _read(kernel)["round"] == 3
    assert state(kernel)["completed_rounds"] == 1
    complete(kernel, "B", metric=120)
    begin_attempt(kernel, resume=True)
    source.write_text("FACTOR = 4\n")
    assert self_test(kernel, plan_ref, "candidate-003", allow_execution=True)["selection"]["kept"]
    assert _read(kernel)["round"] == 5
    assert state(kernel)["completed_rounds"] == 2


def test_initial_timer_failure_can_retry_without_a_checkpoint(tmp_path):
    context = create_kernel(tmp_path, initialize=False)
    with patch.object(KernelContext, "start", side_effect=OSError("timer write interrupted")):
        with pytest.raises(OSError, match="timer write interrupted"):
            begin_attempt(context, resume=False)
    assert _read(context) is None
    begin_attempt(context, resume=False)
    assert state(context)["completed_rounds"] == 0
    assert context.start()["started_epoch"] > 0


def test_initial_publication_failure_preserves_timer_on_lifecycle_resume(tmp_path):
    from domain_agents.kernel.context import digest
    from domain_agents.kernel.lifecycle import REPORT_NAME, _resume_mode

    context = create_kernel(tmp_path, initialize=False)
    with patch("domain_agents.kernel.checkpoints._publish", side_effect=OSError("checkpoint interrupted")):
        with pytest.raises(OSError, match="checkpoint interrupted"):
            begin_attempt(context, resume=False)
    session = context.workspace / ".kernel-local-session.json"
    assert session.is_file()
    timing = read_json(session)
    timing["started_epoch"] -= 30
    atomic_json(session, timing)
    report = context.workspace / REPORT_NAME
    atomic_json(report, {"brief_sha256": digest(context.brief), "state": "failed"})
    resume = _resume_mode(context, True, report)
    assert resume is False
    begin_attempt(context, resume=resume)
    assert read_json(session) == timing


def test_workflow_verifies_live_and_final_usage_and_rebuilds_cache(kernel):
    from tuner.domains.registry import builtin_registry
    from tuner.round_budget import ensure_plan, grant, refresh_usage, verify_usage as verify_result, summary, finalize_usage
    ensure_plan(kernel.run_root, {"total_rounds": 6}, builtin_registry())
    # Bind the real Kernel invocation to the workflow's frozen allocation before launch.
    kernel.brief["process"]["round_budget"] = grant(kernel.run_root, "kernel")
    from tuner.budget import control
    kernel.brief["process"]["budget_control"] = control(kernel.run_root, "kernel", start=True)
    kernel.brief["measurement_protocol"]["judge"]["value"] = 1000
    (kernel.workspace / ".kernel-checkpoints/latest.json").unlink()
    (kernel.workspace / ".kernel-local-session.json").unlink()
    atomic_json(kernel.workspace / "handoff_brief.json", kernel.brief)
    begin_attempt(kernel, resume=False)
    complete(kernel, "A")
    refresh_usage(kernel.run_root, kernel.brief)
    assert summary(kernel.run_root)["domains"]["kernel"]["quota_status"] == "running"
    (kernel.run_root / "state/budget-usage.json").unlink()
    ensure_plan(kernel.run_root, {"total_rounds": 6}, builtin_registry())
    assert summary(kernel.run_root)["completed_rounds"] == 1
    result = result_object(kernel, status="failed", detail="interrupted", proposals=[],
                           turns_used=1, runtime="test", budget_exhausted=False)
    assert verify_result(kernel.run_root, kernel.brief, result)["completed_rounds"] == 1
    result["round_usage"]["completed_rounds"] = 2
    with pytest.raises(ValueError, match="persisted"):
        verify_result(kernel.run_root, kernel.brief, result)
    start_operator(kernel, "B")
    saved = _read(kernel)
    _publish(kernel, saved["round"] + 1, saved["decision"], "running operator", saved["evidence"])
    finalize_usage(kernel.run_root, "close_with_error")
    assert summary(kernel.run_root)["completed_rounds"] == 1
    assert summary(kernel.run_root)["domains"]["kernel"]["completed_rounds"] == 1


def test_forged_time_exhaustion_is_rejected(kernel):
    complete(kernel, "A")
    with pytest.raises(ContractError, match="deadline"):
        verify_usage(kernel.brief, kernel.run_root, usage(kernel, reason="time_exhausted"))


def test_committed_measurements_cannot_be_rewritten(kernel):
    complete(kernel, "A")
    path = kernel.evidence / "workflow/model-history.json"
    history = json.loads(path.read_text())
    history[0]["metrics"]["throughput_qps"] = 111
    atomic_json(path, history)
    saved = _read(kernel)
    with pytest.raises(ContractError, match="committed model"):
        _publish(kernel, saved["round"] + 1, saved["decision"], "rewrite history", saved["evidence"])


def test_attempt_limit_does_not_cut_off_active_last_attempt(kernel):
    for name in ("A", "B", "C", "D", "E"):
        complete(kernel, name, local=True)
    complete(kernel, "F", local=True)
    assert state(kernel)["completed_rounds"] == 0
    assert evaluate_model_loop(kernel)["stop_reason"] == "attempt_limit"
    result = result_object(kernel, status="exhausted", detail="attempts exhausted", proposals=[],
                           turns_used=1, runtime="test", budget_exhausted=False)
    validate_model_stop(kernel, result)
    assert verify_usage(kernel.brief, kernel.run_root, result["round_usage"])["shortfall_reason"] == "attempt_limit"


def test_resume_requires_original_time_record(kernel):
    (kernel.workspace / ".kernel-local-session.json").unlink()
    with pytest.raises(ContractError, match="original session"):
        begin_attempt(kernel, resume=True)


def test_normal_delivery_command_preserves_round_usage(kernel):
    for name in ("A", "B", "C"):
        complete(kernel, name)
    evaluate_model_loop(kernel)
    result = negative_result(kernel, status="exhausted", detail="three complete cycles", turns_used=1, runtime="test")
    assert result["round_usage"]["completed_rounds"] == 3
    assert read_json(kernel.result_path) == result


def test_positive_delivery_command_preserves_exact_quota(kernel):
    from domain_agents.kernel.delivery import deliver
    from domain_agents.kernel.testing import prepare, self_test
    prepare(kernel, "inputs/kernel_context.json")
    self_test(kernel, "inputs/kernel_context.json", "baseline", allow_execution=True)
    (kernel.workspace / "source/kernel.py").write_text("FACTOR = 2\n")
    self_test(kernel, "inputs/kernel_context.json", "candidate-001", allow_execution=True)
    for name in ("A", "B", "C"):
        complete(kernel, name)
    evaluate_model_loop(kernel)
    result = deliver(kernel, "inputs/kernel_context.json", "candidate-001", summary="CPU fixture",
                     rationale="verified fixture", expected_metric="kernel_avg_us", expected_delta_pct=-50,
                     conditions="CPU fixture", turns_used=1, runtime="test")
    assert result["round_usage"]["completed_rounds"] == 3
    assert len(result["proposals"]) == 1
    assert verify_usage(kernel.brief, kernel.run_root, result["round_usage"]) == result["round_usage"]


def test_sdk_retries_share_actual_turn_budget_and_crashes_close_unknown_usage(kernel):
    import asyncio
    from types import SimpleNamespace
    from domain_agents.kernel.launcher import _run_model_loop
    from domain_agents.kernel.progress import RoleStateStore
    from domain_agents.kernel.round_budget import update_metadata
    brief_path = kernel.workspace / "handoff_brief.json"
    atomic_json(brief_path, kernel.brief)
    progress = RoleStateStore(kernel, "quota-sdk-test")
    progress.initialize()
    maximum = kernel.brief["process"]["budget"]["max_turns"]

    class SDK:
        calls = []

        async def run_role(self, role, **kwargs):
            self.calls.append(kwargs)
            return SimpleNamespace(usage={"num_turns": 2}, status="failed", data=None, invocation_id="test")

    sdk = SDK()
    update_metadata(kernel, lambda progress: progress.update(turns_used=3))
    result, _ = asyncio.run(_run_model_loop(sdk, kernel, brief_path, kernel.run_root, "test", progress))
    assert result.usage["num_turns"] == 5
    assert sdk.calls[0]["max_turns"] == maximum - 3
    assert state(kernel)["turns_used"] == 5

    class CrashingSDK:
        async def run_role(self, role, **kwargs):
            raise RuntimeError("host interrupted")

    with pytest.raises(RuntimeError, match="interrupted"):
        asyncio.run(_run_model_loop(CrashingSDK(), kernel, brief_path, kernel.run_root, "test", progress))
    assert state(kernel)["turns_used"] == maximum


def test_blocked_handoff_cannot_bypass_frozen_quota(kernel):
    from domain_agents.kernel.model_loop import request_handoff
    with pytest.raises(ContractError, match="frozen round allocation"):
        request_handoff(kernel, "dependency missing", ["workflow/profile.log"])
    assert state(kernel)["completed_rounds"] == 0
