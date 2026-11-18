"""A new spawn attempt for the same frozen kernel handoff."""

import json
import subprocess
import sys
from pathlib import Path

from domain_agents.kernel.contracts import atomic_json, read_json
from tuner.domains.brief import build_domain_brief, kernel_round_dir
from tuner.executors import domain
from tuner.phases import model as pm

from test_domain_spawn_collect import _ctx, _deps, _sources, _spawn_params
from test_kernel_agent import _enter_kernel_as_agent, _seed_kernel_task


DRIVER = """
import sys
from pathlib import Path
from domain_agents.kernel import kernel_agent_entry as entry
from domain_agents.kernel.checkpoints import begin_attempt
from domain_agents.kernel.context import KernelContext

def work(args, resume):
    ctx = KernelContext.load(Path(args.brief), Path(args.run_root))
    begin_attempt(ctx, resume=resume)
    if not resume:
        (ctx.scratch / 'incomplete').write_text('unfinished')
        raise RuntimeError('gateway unavailable')
    assert not (ctx.scratch / 'incomplete').exists()
    (ctx.workspace / 'retried').touch()

entry._invoke = work
sys.exit(entry.main(sys.argv[1:]))
"""


def test_existing_retry_resumes_only_dead_attempt_with_same_frozen_brief(tmp_path, monkeypatch):
    deps, run_dir = _deps(tmp_path)
    brief = build_domain_brief(_sources(run_dir, slot="kernel"))
    workspace = Path(brief["process"]["workspace_dir"])
    params = _spawn_params(brief, slot="kernel", spawn_attempt=1, invocation=[
        "{python}", "-m", "domain_agents.kernel.kernel_agent_entry", "--brief", "{brief}", "--run-root", "{run_root}"])
    procs = []
    def launch(argv, *, env, cwd, stdout_path, stderr_path):
        with stdout_path.open("ab") as out, stderr_path.open("ab") as err:
            proc = subprocess.Popen([sys.executable, "-c", DRIVER, *argv[3:]],
                                    stdout=out, stderr=err, cwd=cwd, env=env)
        procs.append(proc)
        return proc.pid

    monkeypatch.setattr(domain, "_launch", launch)
    first = domain.spawn(_ctx("first", "domain.spawn", params, run_dir), deps)
    assert first.status == "succeeded"
    first_record = domain.read_spawn_record(workspace)
    assert procs[-1].wait(timeout=15) == 1, Path(first_record["stderr_log"]).read_text()
    original = read_json(workspace / domain.BRIEF_FILE_NAME)
    attempt2 = {**params, "spawn_attempt": 2}
    mismatch = {**attempt2, "brief": {**brief, "caller": "different-frozen-caller"}}
    assert domain.spawn(_ctx("wrong", "domain.spawn", mismatch, run_dir), deps).status == "failed"
    assert read_json(workspace / domain.BRIEF_FILE_NAME) == original
    assert len(procs) == 1
    reaped = []
    monkeypatch.setattr(domain, "reap_by_mark", lambda mark: reaped.append(mark) or [])
    second = domain.spawn(_ctx("second", "domain.spawn", attempt2, run_dir), deps)
    assert second.status == "succeeded"
    record = domain.read_spawn_record(workspace)
    assert procs[-1].wait(timeout=15) == 0, Path(record["stderr_log"]).read_text()
    assert reaped == [first_record["reap_mark"]]
    assert record["argv"][-1] == "--resume"
    assert (workspace / "retried").exists()
    assert record["stderr_log"] != first_record["stderr_log"]
    assert read_json(Path(record["previous_kernel_exit"]))["reason"] == "exception"
    # The documented needs_input recovery moves the old domain result after
    # providing inputs. Reopen only that terminal status for the same attempt.
    receipt = Path(brief["process"]["evidence_dir"]) / "invocation_receipt.json"
    previous_delivery = {"attempt_id": record["reap_mark"], "domain_status": "completed"}
    atomic_json(receipt, previous_delivery)
    third = {**params, "spawn_attempt": 3}
    assert domain.spawn(_ctx("final", "domain.spawn", third, run_dir), deps).status == "failed"
    assert read_json(receipt) == previous_delivery
    atomic_json(receipt, {**previous_delivery, "domain_status": "needs_input"})
    assert domain.spawn(_ctx("supplied", "domain.spawn", third, run_dir), deps).status == "succeeded"
    reopened = domain.read_spawn_record(workspace)
    assert procs[-1].wait(timeout=15) == 0, Path(reopened["stderr_log"]).read_text()
    assert read_json(Path(reopened["previous_kernel_receipt"]))["domain_status"] == "needs_input"


def test_freeze_requires_accepted_result_for_current_kernel_attempt(tmp_path):
    coordinator, run_dir = _enter_kernel_as_agent(tmp_path)
    try:
        workspace = kernel_round_dir(run_dir, 0, 1)
        result = {"status": "needs_input"}
        (workspace / "kernel_result.json").write_text(json.dumps(result))
        _seed_kernel_task(coordinator, "domain.spawn", 1, "succeeded")
        poll = _seed_kernel_task(coordinator, "domain.collect", 1, "succeeded")
        coordinator.store.record_task_metrics(poll, {"still_running": True})
        def delivered():
            return coordinator._freeze(pm.E_PRIME_REPROFILE, 1)["kernel_agent_result"]
        assert delivered() is None
        coordinator.store.record_task_metrics(poll, {"status": "needs_input", "still_running": False})
        assert delivered() == result
        _seed_kernel_task(coordinator, "domain.collect", 1, "failed")
        _seed_kernel_task(coordinator, "domain.spawn", 2, "succeeded")
        assert delivered() is None
        _seed_kernel_task(coordinator, "domain.collect", 2, "succeeded")
        assert delivered() == result
    finally:
        coordinator.close()
