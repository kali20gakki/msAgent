"""Real process boundary for kernel interruption and workflow collection."""

import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from domain_agents.kernel.context import KernelContext, digest
from domain_agents.kernel.contracts import atomic_json, read_json
from domain_agents.kernel.lifecycle import REPORT_NAME, observe_exit
from test_support import create_fixture


# Replace only the SDK work. Arg parsing, locking, signal dispositions,
# checkpoint lookup, and the parent's Popen/wait are real.
DRIVER = """
from pathlib import Path
import sys, time
from domain_agents.kernel import kernel_agent_entry as entry

operation, root, brief, *flags = sys.argv[1:]
def invoke(args, resume):
    if operation == 'checkpoint':
        from domain_agents.kernel.checkpoints import begin_attempt
        from domain_agents.kernel.context import KernelContext
        begin_attempt(KernelContext.load(Path(brief), Path(root)), resume=resume)
        raise RuntimeError('checkpointed failure')
    if operation == 'bootstrap' and resume:
        raise RuntimeError('bootstrap was never initialized')
    if operation == 'before_publish':
        from domain_agents.kernel.context import KernelContext
        KernelContext.load(Path(brief), Path(root)).start()
    if operation in {'hold', 'before_publish'}:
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

    def start(self, mode, *flags):
        env = dict(os.environ)
        src = str(Path(__file__).resolve().parents[3] / "src")
        env["PYTHONPATH"] = os.pathsep.join([src, env.get("PYTHONPATH", "")])
        # Each subprocess has its own spawn token, including conflicting calls.
        env["TUNER_DOMAIN_REAP_MARK"] = mode
        proc = subprocess.Popen([sys.executable, "-c", DRIVER, mode, str(self.root), str(self.brief), *flags],
                                env=env, cwd=self.context.workspace, start_new_session=(os.name == "posix"),
                                stderr=subprocess.PIPE, text=True)
        def cleanup():
            if proc.poll() is None:
                proc.kill()
            proc.communicate(timeout=10)
        self.addCleanup(cleanup)
        return proc

    def hold(self, mode="hold"):
        proc = self.start(mode)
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

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux detached process groups")
    def test_tuner_stop_interrupts_owned_detached_kernel_and_records_reason(self):
        from tuner import cli
        from tuner.executors import domain

        workspace = self.root / "kernel/c0-r1"
        workspace.mkdir(parents=True)
        brief = self.context.brief
        for key in ("workspace_dir", "result_path", "scratch_dir", "evidence_dir"):
            brief["process"][key] = brief["process"][key].removeprefix("domains/")
        self.brief = workspace / domain.BRIEF_FILE_NAME
        atomic_json(self.brief, brief)
        self.context = KernelContext.load(self.brief, self.root)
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
