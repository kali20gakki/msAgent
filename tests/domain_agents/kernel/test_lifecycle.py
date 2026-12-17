"""Real process boundary for kernel interruption and workflow collection."""

import errno
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from domain_agents.kernel.context import KernelContext, digest
from domain_agents.kernel.contracts import atomic_json, read_json
from domain_agents.kernel.lifecycle import REPORT_NAME, observe_exit
from fixture_support import create_fixture


# Replace only the SDK work. Arg parsing, locking, signal dispositions,
# checkpoint lookup, and the parent's Popen/wait are real.
DRIVER = """
from pathlib import Path
import sys, time
from domain_agents.kernel import kernel_agent_entry as entry

operation, root, brief, *flags = sys.argv[1:]
def invoke(args, resume):
    if operation == 'checkpoint':
        from domain_agents.kernel.context import KernelContext
        from domain_agents.kernel.state_machine.engine import Engine
        ctx = KernelContext.load(Path(brief), Path(root))
        Engine(ctx.workspace, ctx.brief).resume()
        raise RuntimeError('checkpointed failure')
    if operation == 'bootstrap' and resume:
        raise RuntimeError('bootstrap was never initialized')
    if operation == 'before_publish':
        from domain_agents.kernel.context import KernelContext
        KernelContext.load(Path(brief), Path(root)).start()
    if operation == 'orphan':
        import subprocess
        child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'],
                                 stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                 stderr=subprocess.DEVNULL, start_new_session=True)
        Path(root, 'orphan.pid').write_text(str(child.pid))
    if operation in {'hold', 'before_publish', 'orphan'}:
        Path(root, 'ready').touch()
        time.sleep(60)
    if operation == 'exception':
        raise RuntimeError('fixture failure')
    if operation == 'oom':
        import resource
        limit = 128 * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
        bytearray(limit * 2)
entry._invoke = invoke
sys.exit(entry.main(['--brief', brief, '--run-root', root, *flags]))
"""


class LifecycleTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.brief, _ = create_fixture(self.root)
        self.context = KernelContext.load(self.brief, self.root)
        self.report = self.context.workspace / REPORT_NAME

    def start(self, mode, *flags, mark=None):
        env = dict(os.environ)
        src = str(Path(__file__).resolve().parents[3] / "src")
        env["PYTHONPATH"] = os.pathsep.join([src, env.get("PYTHONPATH", "")])
        # Each subprocess has its own spawn token, including conflicting calls.
        env["TUNER_DOMAIN_REAP_MARK"] = mark or mode
        proc = subprocess.Popen([sys.executable, "-c", DRIVER, mode, str(self.root), str(self.brief), *flags],
                                env=env, cwd=self.context.workspace, start_new_session=(os.name == "posix"),
                                stderr=subprocess.PIPE, text=True)
        def cleanup():
            if proc.poll() is None:
                proc.kill()
            proc.communicate(timeout=10)
        self.addCleanup(cleanup)
        return proc

    def hold(self, mode="hold", *, mark=None):
        proc = self.start(mode, mark=mark)
        end = time.monotonic() + 10
        while not (self.root / "ready").exists():
            if proc.poll() is not None or time.monotonic() > end:
                self.fail(f"kernel did not start: {proc.poll()}")
            time.sleep(0.02)
        return proc

    def observe(self, proc, **kwargs):
        return observe_exit(self.brief, self.root, pid=proc.pid, returncode=proc.returncode, **kwargs)

    def test_exception_and_new_success(self):
        proc = self.start("exception")
        self.assertEqual(proc.wait(timeout=10), 1)
        report = self.observe(proc, attempt_id="exception")
        self.assertEqual(report["reason"], "exception")
        self.assertIn("fixture failure", report["message"])
        self.assertEqual(report, read_json(self.report))
        proc = self.start("ok")
        self.assertEqual(proc.wait(timeout=10), 0)
        self.assertEqual(self.observe(proc)["state"], "succeeded")
        self.assertEqual(self.observe(proc, attempt_id="stale")["reason"], "process_lost")

    def test_rejected_restart_preserves_previous_terminal_report(self):
        proc = self.start("checkpoint")
        self.assertEqual(proc.wait(timeout=10), 1)
        original = read_json(self.report)
        self.assertEqual(original["reason"], "exception")
        duplicate = self.start("ok")
        self.assertEqual(duplicate.wait(timeout=10), 1)
        self.assertEqual(read_json(self.report), original)

    def test_resume_after_death_before_first_checkpoint(self):
        proc = self.start("exception")
        self.assertEqual(proc.wait(timeout=10), 1)
        retry = self.start("bootstrap", "--resume")
        self.assertEqual(retry.wait(timeout=10), 0)

    def test_resume_after_session_start_before_first_manifest_renews_clock(self):
        proc = self.hold("before_publish")
        old = self.context.start()["started_epoch"]
        proc.kill()
        proc.wait(timeout=10)
        retry = self.start("bootstrap", "--resume")
        self.assertEqual(retry.wait(timeout=10), 0)
        self.assertGreater(self.context.start()["started_epoch"], old)

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux RLIMIT_AS")
    def test_bounded_allocator_oom(self):
        proc = self.start("oom")
        self.assertEqual(proc.wait(timeout=10), 1)
        self.assertEqual(self.observe(proc)["reason"], "oom")

    @unittest.skipUnless(os.name == "posix", "POSIX signal delivery")
    def test_signal_reporting_and_nonblocking_lock(self):
        for signum, reason in [(signal.SIGINT, "interrupted"), (signal.SIGTERM, "signal")]:
            with self.subTest(signum=signum):
                (self.root / "ready").unlink(missing_ok=True)
                proc = self.hold()
                competing = self.start("ok")
                self.assertNotEqual(competing.wait(timeout=10), 0)
                self.assertEqual(read_json(self.report)["pid"], proc.pid)
                proc.send_signal(signum)
                self.assertEqual(proc.wait(timeout=10), 128 + signum)
                report = self.observe(proc, attempt_id="hold")
                self.assertEqual(report["reason"], reason)
                self.assertEqual(report["signal"], signum.name)

    @unittest.skipUnless(os.name == "posix", "SIGKILL")
    def test_sigkill_and_reaped_process(self):
        proc = self.hold()
        proc.kill()
        self.assertEqual(proc.wait(timeout=10), -signal.SIGKILL)
        self.assertEqual(read_json(self.report)["state"], "running")
        self.assertEqual(self.observe(proc)["signal"], "SIGKILL")
        self.assertEqual(self.observe(proc)["reason"], "signal")
        self.assertEqual(self.observe(proc, oom_killed=True)["reason"], "oom")
        self.assertEqual(observe_exit(self.brief, self.root, pid=proc.pid)["reason"], "process_lost")
        retry = self.start("ok")
        self.assertEqual(retry.wait(timeout=10), 0)

    @unittest.skipUnless(os.name == "posix", "SIGKILL")
    def test_committed_delivery_wins_over_late_kill_only_for_matching_digest(self):
        proc = self.hold()
        data = {"status": "completed"}
        atomic_json(self.context.result_path, data)
        atomic_json(self.context.evidence / "invocation_receipt.json",
                    {"attempt_id": "hold", "result_sha256": digest(data)})
        proc.kill()
        proc.wait(timeout=10)
        self.assertEqual(self.observe(proc)["state"], "succeeded")
        atomic_json(self.context.result_path, {"status": "changed"})
        self.assertEqual(self.observe(proc)["reason"], "signal")

    def test_duplicate_spawn_preserves_live_record_before_result(self):
        from tuner.executors import domain

        workspace = self.context.workspace
        record = {"pid": os.getpid(), "reap_mark": "original", "kernel_exit_protocol": 1}
        atomic_json(workspace / domain.SPAWN_FILE_NAME, record)
        params = {"slot": "kernel", "invocation": ["python", "-m", "domain_agents.kernel.kernel_agent_entry"]}
        with patch.object(domain, "kernel_round_dir", return_value=workspace):
            result = domain.spawn(SimpleNamespace(task=SimpleNamespace(params=params)),
                                  SimpleNamespace(run_dir=self.root))
        self.assertTrue(result.metrics["still_running"])
        self.assertEqual(domain.read_spawn_record(workspace), record)

    def supervised_workspace(self):
        from tuner.executors import domain

        workspace = self.root / "kernel/c0-r1"
        workspace.mkdir(parents=True)
        brief = self.context.brief
        for key in ("workspace_dir", "result_path", "scratch_dir", "evidence_dir"):
            brief["process"][key] = brief["process"][key].removeprefix("domains/")
        self.brief = workspace / domain.BRIEF_FILE_NAME
        atomic_json(self.brief, brief)
        self.context = KernelContext.load(self.brief, self.root)
        self.report = workspace / REPORT_NAME
        return workspace

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux detached process groups")
    def test_tuner_stop_interrupts_owned_detached_kernel_and_records_reason(self):
        from tuner import cli
        from tuner.executors import domain

        workspace = self.supervised_workspace()
        proc = self.hold()
        driver = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        self.addCleanup(driver.kill)
        self.addCleanup(lambda: driver.poll())
        (self.root / "run.pid").write_text(str(driver.pid))
        atomic_json(workspace / domain.SPAWN_FILE_NAME, {
            "pid": proc.pid, "reap_mark": "hold", "kernel_exit_protocol": 1,
        })
        with patch.object(cli, "_read_run", return_value={"run_id": "fixture"}):
            code = cli._stop(SimpleNamespace(run_dir=str(self.root), grace=2.0, as_json=True))
        self.assertEqual(code, 0)
        self.assertEqual(proc.wait(timeout=10), 130)
        self.assertIsNotNone(driver.wait(timeout=5))
        report = self.observe(proc)
        self.assertEqual(report["reason"], "interrupted")
        self.assertEqual(report["stop_source"], "tuner stop")

    def dead_leader_and_child(self):
        from tuner.executors.domain import SPAWN_FILE_NAME
        from tuner.state.reconcile import _pid_alive

        workspace = self.supervised_workspace()
        mark = uuid.uuid4().hex
        leader = self.hold("orphan", mark=mark)
        child_pid = int((self.root / "orphan.pid").read_text())
        child_fd = os.pidfd_open(child_pid)
        self.addCleanup(os.close, child_fd)
        def cleanup_child():
            try:
                signal.pidfd_send_signal(child_fd, signal.SIGKILL)
            except ProcessLookupError:
                pass
        self.addCleanup(cleanup_child)
        self.assertEqual(os.getpgid(child_pid), child_pid)
        leader.kill()
        leader.wait(timeout=10)
        self.assertTrue(_pid_alive(child_pid))
        record = {"pid": leader.pid, "reap_mark": mark, "kernel_exit_protocol": 1,
                  "slot": "kernel", "brief_path": str(self.brief)}
        return workspace / SPAWN_FILE_NAME, record, child_pid

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux detached process groups")
    def test_explicit_stop_reaps_detached_child_after_leader_death(self):
        from tuner.kernel_stop import stop_kernel_attempts
        from tuner.state.reconcile import _pid_alive

        spawn_path, record, child_pid = self.dead_leader_and_child()

        def stop():
            return stop_kernel_attempts(self.root, source="tuner stop", grace=0.2)

        # A stale journal must not authorize a different attempt's mark.
        atomic_json(spawn_path, dict(record, reap_mark=uuid.uuid4().hex))
        self.assertEqual(stop(), [])
        self.assertTrue(_pid_alive(child_pid))
        atomic_json(spawn_path, record)
        with patch.object(os, "pidfd_open", side_effect=OSError(errno.ENOSYS, "fixture")):
            with self.assertRaisesRegex(RuntimeError, "does not support PID-bound signalling"):
                stop()
        self.assertTrue(_pid_alive(child_pid))
        reports = stop()
        self.assertFalse(_pid_alive(child_pid))
        self.assertEqual(len(reports), 1)
        self.assertEqual(reports[0]["reason"], "process_lost")
        self.assertNotIn("stop_source", reports[0])
        self.assertEqual(reports[0]["orphan_cleanup"], {"source": "tuner stop", "reaped_pids": [child_pid]})
        self.assertEqual(read_json(self.report), reports[0])
        self.assertEqual(stop(), [])
        self.assertEqual(read_json(self.report), reports[0])

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux detached process groups")
    def test_orphan_cleanup_leaves_recycled_leader_pid_alive(self):
        from tuner.kernel_stop import stop_kernel_attempts
        from tuner.state.reconcile import _pid_alive

        path, record, child_pid = self.dead_leader_and_child()
        self.report.unlink()
        # An unrelated live PID, or a tagged process in a different cwd, is
        # insufficient evidence that the recorded leader actually died.
        for env_mark in (uuid.uuid4().hex, record["reap_mark"]):
            env = dict(os.environ, TUNER_DOMAIN_REAP_MARK=env_mark)
            with subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"],
                                  env=env, start_new_session=True) as other:
                try:
                    atomic_json(path, dict(record, pid=other.pid))
                    with patch("tuner.kernel_stop.os.killpg", side_effect=AssertionError("live group")):
                        self.assertEqual(stop_kernel_attempts(self.root, source="tuner stop"), [])
                    self.assertTrue(_pid_alive(child_pid))
                    self.assertIsNone(other.poll())
                    self.assertFalse(self.report.exists())
                finally:
                    other.kill()
        atomic_json(path, record)
        reports = stop_kernel_attempts(self.root, source="tuner stop")
        self.assertEqual(reports[0]["orphan_cleanup"]["reaped_pids"], [child_pid])

    def test_collect_reports_failure_even_after_result_appears(self):
        from tuner.executors import domain

        proc = self.start("exception")
        self.assertEqual(proc.wait(timeout=10), 1)
        workspace = self.context.workspace
        atomic_json(workspace / domain.BRIEF_FILE_NAME, self.context.brief)
        atomic_json(self.context.result_path, {"status": "completed"})
        atomic_json(workspace / domain.SPAWN_FILE_NAME, {
            "pid": proc.pid, "reap_mark": "exception", "kernel_exit_protocol": 1,
            "deadline_epoch": time.time() + 60, "result_path": str(self.context.result_path),
            "stdout_log": str(workspace / "stdout"), "stderr_log": str(workspace / "stderr"),
        })
        ctx = SimpleNamespace(task=SimpleNamespace(params={"slot": "kernel", "max_wait_s": -1}))
        with patch.object(domain, "kernel_round_dir", return_value=workspace), \
                patch.object(domain, "reap_by_mark", return_value=[]):
            with patch.object(domain, "_pid_alive", return_value=True):
                pending = domain.collect(ctx, SimpleNamespace(run_dir=self.root))
            self.assertTrue(pending.metrics["still_running"])
            failed = domain.collect(ctx, SimpleNamespace(run_dir=self.root))
        self.assertEqual(failed.status, "failed")
        self.assertEqual(failed.metrics["kernel_exit"], read_json(self.report))
        self.assertFalse(failed.metrics["exit_without_result"])
