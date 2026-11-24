import hashlib
import time
from types import SimpleNamespace

import pytest

from tuner.coordinator import TickOutcome
from tuner.domains.registry import builtin_registry
from tuner.executors import domain, post_run_verifier as verifier
from tuner.executors.base import failed, succeeded
from tuner.state.artifacts import atomic_write_json
from tuner.tasks.model import RunnerContext, Task


@pytest.mark.parametrize("slot", ["kernel", "hyperparam"])
@pytest.mark.parametrize("enabled", [[], ["accuracy"], ["performance"], ["accuracy", "performance"]])
def test_flags_read_only_from_registered_sdk_role(tmp_path, monkeypatch, slot, enabled):
    entry = builtin_registry().entry_for(slot)
    config = tmp_path / "agent-sdk.yaml"
    body = f"version: 1\nbackends: {{claude: {{}}}}\nroles:\n  {entry.sdk_role}:\n    system_prompt: {{inline: Test}}\n"
    config.write_text(body + "".join(f"    post_run_{item}_test: true\n" for item in enabled), encoding="utf-8")
    monkeypatch.setenv(entry.sdk_config_env, str(config))
    saved = verifier.snapshot(entry)
    assert saved["enabled"] == enabled
    config.write_text(body + '    post_run_accuracy_test: "false"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="boolean"):
        verifier.snapshot(entry)
    assert saved["enabled"] == enabled
    assert verifier.snapshot(builtin_registry().entry_for("serving")) is None


@pytest.mark.parametrize("first", ["succeeded", "failed", "timed_out"])
def test_verifier_resumes_one_session_and_does_not_rerun_items(tmp_path, monkeypatch, first):
    calls = []

    async def invoke(workspace, root, book, item, invocation, session, new_session_id, timeout, marker):
        calls.append((item, session, new_session_id))
        trace = root / "agent-sdk/invocations" / hashlib.sha256(invocation.encode()).hexdigest()[:24]
        atomic_write_json(trace / "session.json", {"backend_session_id": session or new_session_id})
        state = first if item == "accuracy" else "succeeded"
        if state == "succeeded":
            atomic_write_json(marker, {"status": "succeeded", "placeholder": True})
        return SimpleNamespace(error=None, status=state)

    monkeypatch.setattr(verifier, "_invoke", invoke)
    book = {"invocation_id": "tuning-attempt", "run_id": "r", "enabled": list(verifier.ITEMS)}

    def execute(item):
        task = Task("verify-test", verifier.KIND, "DOMAIN_KERNEL", 1, {"item": item, "book": book})
        return verifier.execute(RunnerContext(task, tmp_path), SimpleNamespace(run_dir=tmp_path))

    accuracy = execute("accuracy")
    assert accuracy.ok is (first == "succeeded")
    assert execute("performance").ok
    session_id = accuracy.metrics["session_id"]
    assert session_id and execute("accuracy").metrics["session_id"] == session_id
    assert calls == [("accuracy", None, session_id), ("performance", session_id, None)]


@pytest.mark.parametrize("slot", ["kernel", "hyperparam"])
@pytest.mark.parametrize("terminal", ["completed", "failed", "timeout", "no_candidate", "delivery_rejected", "needs_input"])
def test_collect_waits_for_exit_and_passes_terminal_book(tmp_path, monkeypatch, slot, terminal):
    workspace = tmp_path / "agent"
    workspace.mkdir()
    monkeypatch.setattr(domain, "kernel_round_dir", lambda *_: workspace)
    monkeypatch.setattr(domain, "domain_round_dir", lambda *_: workspace)
    result_path = workspace / "result.json"
    atomic_write_json(result_path, {})
    atomic_write_json(workspace / domain.BRIEF_FILE_NAME, {})
    atomic_write_json(workspace / domain.SPAWN_FILE_NAME, {
        "pid": 100, "result_path": str(result_path), "deadline_epoch": time.time() + 60,
        "reap_mark": "test-launch", "post_run_verification": {"enabled": ["accuracy"]},
    })
    alive = True
    monkeypatch.setattr(domain, "_pid_alive", lambda _: alive)
    monkeypatch.setattr(domain, "_reap_candidate_pids", lambda: [])
    cleanups = []
    monkeypatch.setattr(domain, "reap_by_mark", lambda _: [])
    monkeypatch.setattr(domain, "_cleanup_model_services", lambda *_: cleanups.append(True))
    result = {
        "completed": succeeded(metrics={"status": "completed", "proposals": 1}),
        "failed": failed("crashed"),
        "timeout": failed("lease expired", metrics={"lease_expired": True}),
        "no_candidate": succeeded(metrics={"status": "exhausted", "proposals": 0}),
        "delivery_rejected": failed("rejected", metrics={"validation_errors": ["bad result"]}),
        "needs_input": succeeded(metrics={"status": "needs_input"}),
    }[terminal]
    monkeypatch.setattr(domain, "_collect_terminal", lambda *args, **kwargs: result)
    task = Task("collect-test", "domain.collect", "DOMAIN_KERNEL", 1, {"slot": slot, "max_wait_s": -1})
    ctx = RunnerContext(task, tmp_path)
    deps = SimpleNamespace(run_dir=tmp_path)
    running = domain.collect(ctx, deps)
    assert running.metrics["still_running"] and not cleanups
    alive = False
    assert domain.collect(ctx, deps).metrics["post_run_book"]["terminal"] == terminal
    assert cleanups == [True]


def test_ledger_replays_only_interrupted_item(tmp_path):
    from test_coordinator import make_coordinator

    coord = make_coordinator(tmp_path)
    coord.machine.state.phase = "DOMAIN_KERNEL"
    round_no = coord.machine.round_no
    collect = Task("collect-1", "domain.collect", "DOMAIN_KERNEL", round_no)
    coord.dispatcher.submit(collect)
    book = {"invocation_id": "a", "enabled": list(verifier.ITEMS)}
    coord.dispatcher._commit(collect, succeeded(metrics={"post_run_book": book}))
    calls = []
    coord.dispatcher.registry.register(verifier.KIND, lambda ctx: calls.append(ctx.task.params["item"]) or succeeded())
    outcome = TickOutcome("DOMAIN_KERNEL", round_no)
    assert coord._post_run_pending(outcome)
    assert calls == ["accuracy"]
    interrupted = Task("performance-interrupted", verifier.KIND, "DOMAIN_KERNEL", round_no,
                       {"book": book, "item": "performance"})
    coord.dispatcher.submit(interrupted)
    coord.store.update_task(interrupted.task_id, state="failed", error_class="dead_holder")
    assert coord._post_run_pending(outcome)
    assert not coord._post_run_pending(outcome)
    assert calls == ["accuracy", "performance"]
    coord.store.close()


@pytest.mark.parametrize("native_started", [False, True])
def test_resume_before_sdk_trace_has_session_id(tmp_path, monkeypatch, native_started):
    calls = []

    async def invoke(workspace, root, book, item, invocation, session, new_session_id, timeout, marker):
        calls.append((session, new_session_id))
        if len(calls) == 1:
            raise KeyboardInterrupt
        atomic_write_json(marker, {"status": "succeeded", "placeholder": True})
        return SimpleNamespace(error=None, status="succeeded")

    monkeypatch.setattr(verifier, "_invoke", invoke)
    monkeypatch.setattr(verifier, "_native_session_exists", lambda identity, workspace: native_started)
    book = {"invocation_id": "interrupted", "run_id": "r", "enabled": ["accuracy"]}
    task = Task("verify-test", verifier.KIND, "DOMAIN_KERNEL", 1, {"item": "accuracy", "book": book})
    ctx, deps = RunnerContext(task, tmp_path), SimpleNamespace(run_dir=tmp_path)
    with pytest.raises(KeyboardInterrupt):
        verifier.execute(ctx, deps)
    assert verifier.execute(ctx, deps).ok
    _, identity = calls[0]
    assert identity
    assert calls[1] == ((identity, None) if native_started else (None, identity))


def test_timeout_survives_cleanup_retry(tmp_path, monkeypatch):
    workspace = tmp_path / "agent"
    monkeypatch.setattr(domain, "kernel_round_dir", lambda *_: workspace)
    atomic_write_json(workspace / domain.BRIEF_FILE_NAME, {})
    atomic_write_json(workspace / domain.SPAWN_FILE_NAME, {
        "pid": 100, "result_path": str(workspace / "result.json"), "deadline_epoch": time.time() - 60,
        "reap_mark": "test-launch", "post_run_verification": {"enabled": ["accuracy"]},
    })
    processes = {100, 101}
    monkeypatch.setattr(domain, "_pid_alive", processes.__contains__)
    monkeypatch.setattr(domain, "_terminate_spawned", processes.remove)
    monkeypatch.setattr(domain, "_reap_candidate_pids", lambda: [101])
    monkeypatch.setattr(domain, "_proc_environ", lambda _: {domain.ENV_REAP_MARK: "test-launch"})
    monkeypatch.setattr(domain, "reap_by_mark", lambda _: [])
    monkeypatch.setattr(domain, "_cleanup_model_services", lambda *_: None)
    task = Task("collect-test", "domain.collect", "DOMAIN_KERNEL", 1, {"slot": "kernel", "max_wait_s": -1})
    ctx, deps = RunnerContext(task, tmp_path), SimpleNamespace(run_dir=tmp_path)
    first = domain.collect(ctx, deps)
    assert first.metrics["cleaning_up"] and "post_run_book" not in first.metrics
    processes.remove(101)
    result = domain.collect(ctx, deps)
    assert result.metrics["post_run_book"]["terminal"] == "timeout"
    assert result.metrics["lease_expired"] is True


@pytest.mark.parametrize("slot,phase", [("kernel", "DOMAIN_KERNEL"), ("hyperparam", "DOMAIN_HYPERPARAM"),
                                         ("serving", "DOMAIN_SERVING")])
@pytest.mark.parametrize("enabled", [[], ["accuracy"], ["performance"], ["accuracy", "performance"]])
def test_frozen_flags_control_dispatch(tmp_path, monkeypatch, slot, phase, enabled):
    from test_coordinator import make_coordinator

    coord = make_coordinator(tmp_path)
    coord.machine.state.phase = phase
    workspace = tmp_path / "agent"
    entry = builtin_registry().entry_for(slot)
    config = tmp_path / "agent-sdk.yaml"
    body = "version: 1\nbackends: {claude: {}}\nroles:\n  " + (entry.sdk_role or "serving") + ":\n    system_prompt: {inline: Test}\n"
    config.write_text(body + "".join(f"    post_run_{item}_test: true\n" for item in enabled), encoding="utf-8")
    if entry.sdk_config_env:
        monkeypatch.setenv(entry.sdk_config_env, str(config))
    frozen = verifier.snapshot(entry)
    config.write_text(body, encoding="utf-8")
    result_path = workspace / "result.json"
    atomic_write_json(result_path, {})
    atomic_write_json(workspace / domain.BRIEF_FILE_NAME, {})
    atomic_write_json(workspace / domain.SPAWN_FILE_NAME, {
        "pid": 100, "result_path": str(result_path), "deadline_epoch": time.time() + 60,
        "reap_mark": "test-launch", "post_run_verification": frozen,
    })
    monkeypatch.setattr(domain, "kernel_round_dir", lambda *_: workspace)
    monkeypatch.setattr(domain, "domain_round_dir", lambda *_: workspace)
    monkeypatch.setattr(domain, "_pid_alive", lambda _: False)
    monkeypatch.setattr(domain, "_reap_candidate_pids", lambda: [])
    monkeypatch.setattr(domain, "_cleanup_model_services", lambda *_: None)
    monkeypatch.setattr(domain, "_collect_terminal", lambda *a, **k: failed("tuning failed"))
    task = Task("collect-1", "domain.collect", phase, coord.machine.round_no, {"slot": slot})
    coord.dispatcher.submit(task)
    result = domain.collect(RunnerContext(task, tmp_path), SimpleNamespace(run_dir=tmp_path))
    coord.dispatcher._commit(task, result)
    calls = []
    coord.dispatcher.registry.register(verifier.KIND, lambda ctx: calls.append(ctx.task.params["item"]) or failed("verification failed"))
    outcome = TickOutcome(phase, coord.machine.round_no)
    expected = enabled if slot != "serving" else []
    for _ in expected:
        assert coord._post_run_pending(outcome)
    assert not coord._post_run_pending(outcome)
    assert calls == expected
    coord.store.close()
