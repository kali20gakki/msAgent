"""A new spawn attempt for the same frozen kernel handoff."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from domain_agents.kernel.contracts import atomic_json, read_json
from tuner.domains.brief import build_domain_brief, kernel_round_dir
from tuner.executors import domain
from tuner.phases import domain_machine as dm
from tuner.phases import model as pm

from test_domain_spawn_collect import _ctx, _deps, _sources, _spawn_params
from test_kernel_agent import _enter_kernel_as_agent, _seed_kernel_task


DRIVER = """
import sys
from pathlib import Path
from domain_agents.kernel import kernel_agent_entry as entry
from domain_agents.kernel.context import KernelContext
from domain_agents.kernel.state_machine.engine import Engine

def work(args, resume):
    ctx = KernelContext.load(Path(args.brief), Path(args.run_root))
    Engine(ctx.workspace, ctx.brief).resume()
    if not resume:
        raise RuntimeError('gateway unavailable')
    (ctx.workspace / 'retried').touch()

entry._invoke = work
sys.exit(entry.main(sys.argv[1:]))
"""


def test_spawn_recovers_install_before_archiving_result(tmp_path, monkeypatch):
    from domain_agents.kernel import runtime_install
    deps, run_dir = _deps(tmp_path)
    brief = build_domain_brief(_sources(run_dir, slot='kernel'))
    workspace = Path(brief['process']['workspace_dir'])
    # Exercise a non-default evidence location as well as ordering.
    evidence = workspace / 'custom-evidence'
    brief['process']['evidence_dir'] = str(evidence)
    atomic_json(workspace / domain.BRIEF_FILE_NAME, brief)
    atomic_json(Path(brief['process']['result_path']), {'saved': 'delivery'})
    atomic_json(evidence / 'workflow/runtime-install.json', {'state': 'installed'})
    calls = []
    def recover(context, **kwargs):
        assert context.evidence == evidence.resolve()
        assert read_json(context.result_path) == {'saved': 'delivery'}
        calls.append('recovered')
        return {'attempt_id': 'saved'}
    monkeypatch.setattr(runtime_install, 'recover_install', recover)
    monkeypatch.setattr(domain, '_launch', lambda *_args, **_kwargs: pytest.fail('must not spawn'))
    params = _spawn_params(brief, slot='kernel', spawn_attempt=1, invocation=[
        '{python}', '-m', 'domain_agents.kernel.kernel_agent_entry', '--brief', '{brief}', '--run-root', '{run_root}'])
    result = domain.spawn(_ctx('recover', 'domain.spawn', params, run_dir), deps)
    assert result.ok and result.metrics['already_finished']
    assert calls == ['recovered']
    assert not list(workspace.glob('kernel_result.json.rejected-*'))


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
        return proc.pid, proc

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
        phase = pm.DOMAIN_KERNEL
        round_no = coordinator.machine.round_no

        def inputs():
            return coordinator._freeze(phase, round_no)

        workspace = kernel_round_dir(run_dir, 0, 1)
        workspace.mkdir(parents=True, exist_ok=True)
        result_path = workspace / "kernel_result.json"
        result = {"status": "needs_input", "status_detail": "当前尝试已验收的说明"}
        result_path.write_text(json.dumps(result), encoding="utf-8")
        _seed_kernel_task(coordinator, "domain.spawn", 1, "succeeded")
        coordinator._advance_domain_state(round_no, phase)
        assert inputs()["domain_state"] == dm.DOMAIN_COLLECT
        assert inputs()["result_status"] is None

        poll = _seed_kernel_task(coordinator, "domain.collect", 1, "succeeded")
        coordinator.store.record_task_metrics(poll, {"still_running": True})
        assert inputs()["collect_outcome"] == "still_running"
        assert inputs()["result_status"] is None
        coordinator._advance_domain_state(round_no, phase)
        assert inputs()["domain_state"] == dm.DOMAIN_COLLECT
        assert inputs()["status_detail"] is None

        coordinator.store.record_task_metrics(poll, {"status": result["status"]})
        assert inputs()["collect_outcome"] == "delivered"
        assert inputs()["result_status"] == result["status"]
        _seed_kernel_task(coordinator, "domain.collect", 1, "failed")
        coordinator._advance_domain_state(round_no, phase)
        assert inputs()["domain_state"] == dm.DOMAIN_SPAWN
        assert inputs()["spawn_attempts"] == 2

        _seed_kernel_task(coordinator, "domain.spawn", 2, "succeeded")
        coordinator._advance_domain_state(round_no, phase)
        assert inputs()["domain_state"] == dm.DOMAIN_COLLECT
        assert inputs()["collect_outcome"] is None
        assert inputs()["result_status"] is None
        _seed_kernel_task(coordinator, "domain.collect", 2, "succeeded")
        assert inputs()["collect_outcome"] == "delivered"
        assert inputs()["result_status"] == result["status"]
        coordinator._advance_domain_state(round_no, phase)
        assert inputs()["domain_state"] == dm.DOMAIN_CONTROL
        assert inputs()["status_detail"] == result["status_detail"]
    finally:
        coordinator.close()


def test_failed_final_collect_cannot_absorb_staged_kernel_result(tmp_path):
    coordinator, run_dir = _enter_kernel_as_agent(tmp_path)
    try:
        phase = pm.DOMAIN_KERNEL
        round_no = coordinator.machine.round_no
        workspace = kernel_round_dir(run_dir, 0, 1)
        workspace.mkdir(parents=True, exist_ok=True)
        (workspace / "kernel_result.json").write_text(
            json.dumps({"status": "needs_input", "status_detail": "未验收的盘面结果"}),
            encoding="utf-8",
        )

        for attempt in range(1, dm.MAX_DOMAIN_SPAWN_ATTEMPTS + 1):
            _seed_kernel_task(coordinator, "domain.spawn", attempt, "succeeded")
            coordinator._advance_domain_state(round_no, phase)
            _seed_kernel_task(coordinator, "domain.collect", attempt, "failed")
            coordinator._advance_domain_state(round_no, phase)

        inputs = coordinator._freeze(phase, round_no)
        assert inputs["domain_state"] == dm.DOMAIN_CONTROL
        assert inputs["round_outcome"] == "failed"
        assert inputs["result_status"] is None
        assert inputs["status_detail"] is None
    finally:
        coordinator.close()


# ── ①② 的收账层：人工类判据与中断人话块（kernel_exit.json 驱动）


def _supervised(tmp_path, *, reason="exception", message="RuntimeError: boom",
                last_completed_round=None, stderr="", spawn_attempt=1, archive=None,
                **report_extra):
    """铺一份「kernel 已死且留了终态报告」的盘面，出 (deps, run_dir, workspace, 收账结果)。

    进程判活与收割注入，其余（brief/spawn 记账/kernel_exit.json/日志）全走盘上事实。
    """
    from domain_agents.kernel.context import digest
    from domain_agents.kernel.lifecycle import REPORT_NAME

    deps, run_dir = _deps(tmp_path)
    brief = build_domain_brief(_sources(run_dir, slot="kernel"))
    workspace = Path(brief["process"]["workspace_dir"])
    assert workspace == kernel_round_dir(run_dir, 0, 3), "工作区推导与收账参数须同源"
    for sub in ("", "scratch", "evidence"):
        (workspace / sub).mkdir(parents=True, exist_ok=True)
    atomic_json(workspace / domain.BRIEF_FILE_NAME, brief)
    (workspace / "spawn.stderr.log").write_text(stderr, encoding="utf-8")
    (workspace / "spawn.stdout.log").write_text("", encoding="utf-8")
    report = {
        "version": 1, "domain": "kernel", "run_id": brief["run_id"],
        "brief_id": brief["brief_id"], "brief_sha256": digest(brief),
        "attempt_id": "mark-now", "pid": 4242, "state": "failed", "reason": reason,
        "message": message, "exit_code": 1, "signal": None,
        "last_completed_round": last_completed_round, **report_extra,
    }
    atomic_json(workspace / REPORT_NAME, report)
    if archive is not None:
        atomic_json(workspace / f"kernel-exit-attempt-{spawn_attempt - 1}.json", archive)
    atomic_json(workspace / domain.SPAWN_FILE_NAME, {
        "pid": 4242, "reap_mark": "mark-now", "kernel_exit_protocol": 1,
        "deadline_epoch": 1e12, "result_path": str(workspace / "kernel_result.json"),
        "stdout_log": str(workspace / "spawn.stdout.log"),
        "stderr_log": str(workspace / "spawn.stderr.log"),
    })
    monkey = pytest.MonkeyPatch()
    monkey.setattr(domain, "_pid_alive", lambda pid: False)
    monkey.setattr(domain, "reap_by_mark", lambda mark: [])
    try:
        result = domain.collect(_ctx("c1", "domain.collect", {
            "slot": pm.KERNEL_SLOT_KEY, "macro_cycle": 0, "round_no": 3,
            "spawn_attempt": spawn_attempt, "max_wait_s": -1,
        }, run_dir), deps)
    finally:
        monkey.undo()
    return deps, run_dir, workspace, report, result


@pytest.mark.parametrize("finalizing", [False, True])
def test_kernel_failure_parks_only_before_host_finalization(tmp_path, monkeypatch, finalizing):
    deps, root, workspace, _, _ = _supervised(tmp_path, spawn_attempt=2)
    monkeypatch.setattr(domain, "_pid_alive", lambda pid: False)
    monkeypatch.setattr(domain, "_cleanup_after_exit", lambda *args: ([], None))
    if finalizing:
        atomic_json(workspace / "evidence/workflow/launcher-finalization.json", {"sdk_status": "completed"})
        atomic_json(workspace / "kernel_result.json", {"status": "completed", "proposals": ["best.json"]})
    params = {"slot": "kernel", "macro_cycle": 0, "round_no": 3, "spawn_attempt": 2}
    result = domain.collect(_ctx("c2", "domain.collect", params, root), deps)
    assert not result.ok
    atomic_json(dm.domain_state_path(root, 3), {"slot": "kernel", "domain_state": dm.DOMAIN_CONTROL,
                                               "spawn_attempts": 2, "round_outcome": "failed"})
    inputs = dm.freeze_domain_inputs(
        root, phase=pm.DOMAIN_KERNEL, round_no=3, extra={"next_domain_phase": pm.DOMAIN_HYPERPARAM},
        task_rows=[{"kind": "domain.collect", "params": params, "state": "failed", "metrics": result.metrics}],
    )
    assert dm.control_decision(inputs).target == (pm.DOMAIN_HYPERPARAM if finalizing else pm.BLOCKED)


def test_missing_result_after_kernel_success_waits_for_unblock_instead_of_retrying_a_sealed_attempt(tmp_path):
    _, root, _, _, result = _supervised(tmp_path, state="succeeded", exit_code=0, reason=None)
    assert not result.ok
    atomic_json(dm.domain_state_path(root, 3), {"slot": "kernel", "domain_state": dm.DOMAIN_COLLECT,
                                               "spawn_attempts": 1})
    inputs = dm.freeze_domain_inputs(
        root, phase=pm.DOMAIN_KERNEL, round_no=3, extra={"next_domain_phase": pm.DOMAIN_HYPERPARAM},
        task_rows=[{"kind": "domain.collect", "params": {"spawn_attempt": 1},
                    "state": "failed", "metrics": result.metrics}],
    )
    assert dm.decide_next_domain_state(inputs).target == dm.DOMAIN_CONTROL
    assert dm.control_decision({**inputs, "round_outcome": "failed"}).target == pm.BLOCKED


def test_unblocked_kernel_reopens_failed_terminal_without_losing_previous_rounds(tmp_path, monkeypatch):
    from test_domain_spawn_collect import _FakeLaunch
    from domain_agents.kernel.lifecycle import DELIVERY_RECEIPT

    deps, root, workspace, _, _ = _supervised(tmp_path, state="succeeded", exit_code=0, reason=None)
    brief = read_json(workspace / domain.BRIEF_FILE_NAME)
    result = Path(brief["process"]["result_path"])
    atomic_json(result, {"status": "failed"})
    previous = workspace / "states/r01_verify.json"
    atomic_json(previous, {"meta": {"state": "verify", "round": 1, "status": "committed"}})
    terminal = workspace / "states/aborted.json"
    atomic_json(terminal, {"meta": {"state": "aborted", "status": "committed"}})
    receipt = workspace / "evidence" / DELIVERY_RECEIPT
    atomic_json(receipt, {"domain_status": "failed", "attempt_id": "mark-now"})
    checkpoint = workspace / "evidence/workflow/launcher-finalization.json"
    atomic_json(checkpoint, {"sdk_status": "completed"})
    record = domain.read_spawn_record(workspace)
    atomic_json(workspace / domain.SPAWN_FILE_NAME, {
        **record, "brief_path": str(workspace / domain.BRIEF_FILE_NAME),
        "result_path": str(result), "spawn_attempt": 1,
    })
    params = _spawn_params(brief, slot="kernel", spawn_attempt=2, retry_agent=True, invocation=[
        "{python}", "-m", "domain_agents.kernel.kernel_agent_entry",
        "--brief", "{brief}", "--run-root", "{run_root}"])
    launch = _FakeLaunch()
    monkeypatch.setattr(domain, "_launch", launch)
    monkeypatch.setattr(domain, "_pid_alive", lambda pid: False)
    resumed = domain.spawn(_ctx("retry", "domain.spawn", params, root), deps)
    assert resumed.ok and launch.calls[-1]["argv"][-1] == "--resume"
    assert previous.is_file()
    for path in (result, terminal, receipt, checkpoint):
        assert not path.exists() and list(path.parent.glob(path.name + ".rejected-*"))


def test_collect_names_the_completed_round_and_the_resume_promise(tmp_path):
    """②：中断回执必答四问——第几次尝试、完成到第几轮、现场在哪、续跑从哪接。

    ``last_completed_round`` 在场＝承诺「从第 N+1 轮继续」；同时点名冻结面
    边界（改委任状就不能续跑），免得人在现场才发现。本例死因与归档无对照
    （无归档件）＝可自动重试，``human_required`` 不该在场（①的对照半边）。
    """
    _, _, workspace, _, result = _supervised(
        tmp_path, reason="exception", message="RuntimeError: kernel blew up",
        last_completed_round=3, spawn_attempt=2,
    )
    assert result.status == "failed"
    assert "第 2 次尝试中断" in result.error
    assert "角色进程抛异常（reason=exception）" in result.error
    assert "已完成到第 3 轮" in result.error
    assert "从第 4 轮继续，不是重头跑" in result.error
    assert "RuntimeError: kernel blew up" in result.error
    assert str(workspace) in result.error
    assert "改委任状" in result.error
    assert "human_required" not in result.metrics
    assert result.metrics["kernel_exit"]["reason"] == "exception"


def test_collect_promises_a_fresh_run_when_no_round_was_published(tmp_path):
    """②对照半边：没有已发布轮次就不许许诺续跑——spawn 重试面无检查点即
    不带 ``--resume``，承诺按真实形态写。"""
    _, _, _, _, result = _supervised(
        tmp_path, reason="oom", message="NPU out of memory", last_completed_round=None,
    )
    assert "未发布任何完整轮次" in result.error
    assert "从零跑同一份委任状" in result.error
    assert "继续，不是重头跑" not in result.error


def test_collect_flags_repeated_death_for_human(tmp_path):
    """①判据二：续跑后死因与上一尝试逐键一致＝换不出路，一败即停。

    双向对照：同死因判人工类；死因变了（同 reason 不同 message）＝可能是
    瞬时面，仍走既有熔断账。
    """
    same = {"reason": "exception", "message": "RuntimeError: boom",
            "exit_code": 1, "signal": None}
    _, _, _, _, repeated = _supervised(tmp_path / "same", spawn_attempt=2, archive=same)
    assert repeated.metrics["human_required"] == "续跑后死因与上一尝试逐键一致——换不出路"
    _, _, _, _, moved = _supervised(
        tmp_path / "moved", spawn_attempt=2,
        archive={**same, "message": "RuntimeError: another wall"},
    )
    assert "human_required" not in moved.metrics


def test_collect_leaves_gateway_transient_on_the_backoff_path(tmp_path):
    """①的禁区：瞬时网关信号一律不判人工类——那条有自己的退避重试面，
    同一抖动连两次也该等退避而不是叫人。"""
    same = {"reason": "sdk_error", "message": "upstream rejected the call",
            "exit_code": 1, "signal": None}
    _, _, _, _, result = _supervised(
        tmp_path, reason="sdk_error", message="upstream rejected the call", spawn_attempt=2,
        archive=same, stderr="HTTP 429 rate limit exceeded\n",
    )
    assert result.error_class == domain.ERROR_GATEWAY_TRANSIENT
    assert "human_required" not in result.metrics


def test_collect_flags_structurally_unfixable_deaths(tmp_path):
    """①判据一：冻结委任状不可用、检查点读不出——续跑的依据本身坏了，
    第一次就该叫人，别再烧两次完整调起。"""
    _, _, _, _, brief_dead = _supervised(
        tmp_path / "brief", reason="invalid_brief", message="brief is not an object",
    )
    assert brief_dead.metrics["human_required"] == "冻结委任状本身不可用——重试同一份必同死"
    _, _, _, _, checkpoint_dead = _supervised(
        tmp_path / "ckpt", reason="exception", checkpoint_error="checkpoint is corrupt",
    )
    assert "检查点读不出" in checkpoint_dead.metrics["human_required"]
    # 恢复前的状态门拒收（检查点坏／工作区属于别的委任状／已交过终态回执）
    # ——真机首验挂账件修完后它才有自己的死因，之前降级成 process_lost
    _, _, _, _, gate_dead = _supervised(
        tmp_path / "gate", reason="invalid_state",
        message="ContractError: checkpoint is corrupt or belongs to a different frozen brief",
    )
    assert "状态门拒收" in gate_dead.metrics["human_required"]
    assert "恢复前的状态门拒收" in gate_dead.error


def test_collect_points_at_stderr_when_the_process_left_no_record(tmp_path):
    """process_lost 的真实报错只在 stderr 尾里——回执必须指路，不然人得先猜。"""
    _, _, workspace, _, result = _supervised(
        tmp_path, reason="process_lost",
        message="kernel exited without recording its terminal status",
        stderr="ContractError: no kernel checkpoint for this brief\n",
    )
    assert str(workspace / "spawn.stderr.log") in result.error
    assert "ContractError" in result.metrics["stderr_tail"]


@pytest.mark.parametrize("finalizing", [False, True])
def test_retry_spawn_reports_the_resume_point(tmp_path, monkeypatch, finalizing):
    """③的发车半边：续跑事实进回执（协调器据它落 kernel_attempt_resumed）。

    盯守面此前只看到「又派了一轮 spawn」，分不出重发与续跑。``spawn_attempt``
    也随记账落盘——监控面要靠它答「第几次发车」。不真起进程（_launch seam），
    判的是回执与记账。
    """
    from test_domain_spawn_collect import _FakeLaunch, _fake_scripts, SMI_TEXT_FREE
    from tuner.executors.base import ExecutorDeps
    from domain_agents.kernel.lifecycle import REPORT_NAME

    run_dir = tmp_path / "tuner-demo"
    deps = ExecutorDeps(run_dir=run_dir, scripts=_fake_scripts(SMI_TEXT_FREE))
    brief = build_domain_brief(_sources(run_dir, slot="kernel"))
    workspace = Path(brief["process"]["workspace_dir"])
    for sub in ("", "scratch", "evidence"):
        (workspace / sub).mkdir(parents=True, exist_ok=True)
    atomic_json(workspace / domain.BRIEF_FILE_NAME, brief)
    atomic_json(workspace / "states" / "r03_verify.json",
                {"meta": {"state": "verify", "round": 3, "status": "committed"}})
    atomic_json(workspace / REPORT_NAME, {"state": "failed", "reason": "exception"})
    result_path = Path(brief["process"]["result_path"])
    if finalizing:
        atomic_json(result_path, {"status": "partial", "proposals": ["best.json"]})
        atomic_json(workspace / "evidence/workflow/launcher-finalization.json", {"sdk_status": "completed"})
    atomic_json(workspace / domain.SPAWN_FILE_NAME, {
        "pid": 4242, "reap_mark": "mark-prev", "kernel_exit_protocol": 1,
        "spawn_attempt": 1, "deadline_epoch": 1e12,
        "brief_path": str(workspace / domain.BRIEF_FILE_NAME),
        "result_path": brief["process"]["result_path"],
        "stdout_log": str(workspace / "spawn.stdout.log"),
        "stderr_log": str(workspace / "spawn.stderr.log"),
    })
    launch = _FakeLaunch()
    monkeypatch.setattr(domain, "_launch", launch)
    monkeypatch.setattr(domain, "_pid_alive", lambda pid: False)
    monkeypatch.setattr(domain, "reap_by_mark", lambda mark: pytest.fail("unconfirmed cleanup"))
    monkeypatch.setattr(domain, "_stop_domain_services", lambda *_: {
        "stopped": False, "error": "AISBench cleanup: INVALID_INPUT: unmanifested runtime content",
    })

    if finalizing:
        brief["process"]["time_budget"] = {"elapsed_s": 900}
    params = _spawn_params(brief, slot="kernel", spawn_attempt=2, invocation=[
        "{python}", "-m", "domain_agents.kernel.kernel_agent_entry",
        "--brief", "{brief}", "--run-root", "{run_root}"])
    result = domain.spawn(_ctx("retry", "domain.spawn", params, run_dir), deps)

    assert result.ok, result.error
    assert result.metrics["kernel_resumed"] is True
    assert result.metrics["resumed_from_round"] == 3
    assert result.metrics["spawn_attempt"] == 2
    assert launch.calls[-1]["argv"][-1] == "--resume"
    assert domain.read_spawn_record(workspace)["spawn_attempt"] == 2
    assert domain.read_spawn_record(workspace)["retry_service_cleanup"]["stopped"] is False
    if finalizing:
        assert read_json(result_path)["proposals"] == ["best.json"]
        assert not list(workspace.glob("kernel_result.json.rejected-*"))
        assert (workspace / "kernel-exit-attempt-1.json").exists()


def test_first_spawn_reports_no_resume(tmp_path, monkeypatch):
    """对照半边：首次发车不是续跑——回执不带续跑事实，事件面也就不会误报。"""
    from test_domain_spawn_collect import _FakeLaunch, _fake_scripts, SMI_TEXT_FREE
    from tuner.executors.base import ExecutorDeps

    run_dir = tmp_path / "tuner-demo"
    deps = ExecutorDeps(run_dir=run_dir, scripts=_fake_scripts(SMI_TEXT_FREE))
    brief = build_domain_brief(_sources(run_dir, slot="kernel"))
    launch = _FakeLaunch()
    monkeypatch.setattr(domain, "_launch", launch)
    params = _spawn_params(brief, slot="kernel", spawn_attempt=1, invocation=[
        "{python}", "-m", "domain_agents.kernel.kernel_agent_entry",
        "--brief", "{brief}", "--run-root", "{run_root}"])
    result = domain.spawn(_ctx("first", "domain.spawn", params, run_dir), deps)

    assert result.ok, result.error
    assert "kernel_resumed" not in result.metrics
    assert result.metrics["spawn_attempt"] == 1
    assert "--resume" not in launch.calls[-1]["argv"]
