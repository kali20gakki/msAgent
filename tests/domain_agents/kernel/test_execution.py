"""Standard-library tests; run with unittest discovery or pytest."""

import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock


# Load only the independent module; no package/tuner imports or installation.
_MODULE_PATH = (
    Path(__file__).resolve().parents[3]
    / "src" / "domain_agents" / "kernel" / "execution.py"
)
_SPEC = importlib.util.spec_from_file_location("kernel_execution_under_test", _MODULE_PATH)
execution = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(execution)


class RunCommandTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.log = self.root / "logs" / "command.log"

    def run_python(self, script, **kwargs):
        return execution.run_command(
            [sys.executable, "-c", script],
            cwd=self.root,
            log_path=self.log,
            timeout_sec=kwargs.pop("timeout_sec", 5),
            **kwargs,
        )

    def test_success_streams_stdout_and_stderr_to_log(self):
        result = self.run_python(
            "import os, sys; print(os.getcwd()); print('output'); "
            "print('diagnostic', file=sys.stderr)"
        )
        self.assertEqual(
            set(result),
            {"argv", "returncode", "timed_out", "duration_s", "log_path", "ok"},
        )
        self.assertTrue(result["ok"])
        self.assertEqual(result["returncode"], 0)
        self.assertFalse(result["timed_out"])
        self.assertGreaterEqual(result["duration_s"], 0)
        self.assertEqual(result["log_path"], str(self.log))
        output = self.log.read_text()
        self.assertIn(str(self.root), output)
        self.assertIn("output", output)
        self.assertIn("diagnostic", output)

    def test_nonzero_exit_is_failure(self):
        result = self.run_python("import sys; print('failed'); sys.exit(7)")
        self.assertFalse(result["ok"])
        self.assertEqual(result["returncode"], 7)
        self.assertFalse(result["timed_out"])
        self.assertIn("failed", self.log.read_text())

    def test_large_output_is_written_directly(self):
        result = self.run_python("import sys; sys.stdout.write('x' * 2_000_000)")
        self.assertTrue(result["ok"])
        self.assertEqual(self.log.stat().st_size, 2_000_000)
        self.assertNotIn("stdout", result)

    def test_environment_is_passed(self):
        env = dict(os.environ, KERNEL_EXECUTION_TEST="explicit-value")
        result = self.run_python(
            "import os; print(os.environ['KERNEL_EXECUTION_TEST'])", env=env
        )
        self.assertTrue(result["ok"])
        self.assertEqual(self.log.read_text().strip(), "explicit-value")

    def test_shell_metacharacters_are_literal_arguments(self):
        argument = "literal & echo not-a-shell | > marker"
        argv = [sys.executable, "-c", "import sys; print(sys.argv[1])", argument]
        result = execution.run_command(
            argv, cwd=self.root, log_path=self.log, timeout_sec=5
        )
        self.assertTrue(result["ok"])
        self.assertEqual(result["argv"], argv)
        self.assertEqual(self.log.read_text().strip(), argument)
        self.assertFalse((self.root / "marker").exists())

    def test_timeout(self):
        result = self.run_python(
            "import time; print('started', flush=True); time.sleep(60)",
            timeout_sec=0.5,
        )
        self.assertTrue(result["timed_out"])
        self.assertFalse(result["ok"])
        self.assertIsNotNone(result["returncode"])
        self.assertLess(result["duration_s"], 10)

    def test_invalid_argv(self):
        for argv in ([], "python", ("python",), [1], [""], ["python", ""], ["x\0y"]):
            with self.subTest(argv=argv), self.assertRaises(ValueError):
                execution.run_command(
                    argv, cwd=self.root, log_path=self.log, timeout_sec=1
                )
        self.assertFalse(self.log.exists())

    def test_invalid_timeouts(self):
        for timeout in (0, -1, float("nan"), float("inf"), -float("inf"), True, "1", None, 10**1000):
            with self.subTest(timeout=timeout), self.assertRaises(ValueError):
                self.run_python("pass", timeout_sec=timeout)

    def test_cwd_must_be_existing_directory(self):
        file_path = self.root / "not-a-directory"
        file_path.write_text("file")
        for cwd in (file_path, self.root / "missing"):
            with self.subTest(cwd=cwd), self.assertRaises(ValueError):
                execution.run_command(
                    [sys.executable], cwd=cwd, log_path=self.log, timeout_sec=1
                )

    def test_invalid_environment(self):
        for env in ([], {"A": 1}, {"A=B": "c"}, {"": "v"}, {"A": "\0"}):
            with self.subTest(env=env), self.assertRaises(ValueError):
                self.run_python("pass", env=env)

    def test_missing_executable_is_structured_os_failure(self):
        result = execution.run_command(
            [str(self.root / "nonexistent-executable")],
            cwd=self.root, log_path=self.log, timeout_sec=1,
        )
        self.assertFalse(result["ok"])
        self.assertIsNone(result["returncode"])
        self.assertFalse(result["timed_out"])
        self.assertIn("error", result)

    def test_unwritable_log_is_structured_os_failure(self):
        # Opening a directory as a file fails even with elevated permissions.
        result = execution.run_command(
            [sys.executable, "-c", "pass"], cwd=self.root,
            log_path=self.root, timeout_sec=1,
        )
        self.assertFalse(result["ok"])
        self.assertIsNone(result["returncode"])
        self.assertIn("error", result)

    def test_popen_options_use_file_handles_not_pipes(self):
        process = mock.Mock(returncode=0)
        with mock.patch.object(execution.subprocess, "Popen", return_value=process) as popen:
            result = self.run_python("pass")
        self.assertTrue(result["ok"])
        options = popen.call_args.kwargs
        self.assertIs(options["shell"], False)
        self.assertEqual(options["start_new_session"], os.name != "nt")
        self.assertEqual(options["stdout"].name, str(self.log))
        self.assertEqual(options["stderr"], subprocess.STDOUT)
        self.assertNotEqual(options["stdout"], subprocess.PIPE)

    def test_posix_kills_group_even_after_leader_exit(self):
        process = mock.Mock(pid=12345, returncode=0)
        events = []
        with (
            mock.patch.object(execution.os, "name", "posix"),
            mock.patch.object(execution.os, "killpg", create=True) as killpg,
            mock.patch.object(execution.signal, "SIGKILL", 9, create=True),
            mock.patch.object(execution.time, "sleep") as sleep,
        ):
            killpg.side_effect = lambda *args: events.append(args)
            process.wait.side_effect = lambda: events.append("wait")
            execution._terminate_tree(process, mock.Mock())
            self.assertEqual(events, [(12345, signal.SIGTERM), (12345, 9), "wait"])
            self.assertLessEqual(sleep.call_args.args[0], 1)
            process.poll.assert_not_called()

    def test_windows_taskkill_precedes_wait(self):
        process = mock.Mock(pid=12345)
        process.poll.return_value = None
        events = []
        with (
            mock.patch.object(execution.os, "name", "nt"),
            mock.patch.object(execution.subprocess, "run") as taskkill,
        ):
            taskkill.side_effect = lambda *args, **kwargs: events.append("taskkill")
            process.wait.side_effect = lambda: events.append("wait")
            execution._terminate_tree(process, mock.Mock())
        self.assertEqual(events, ["taskkill", "wait"])
        self.assertEqual(
            taskkill.call_args.args[0], ["taskkill", "/PID", "12345", "/T", "/F"]
        )
        self.assertIs(taskkill.call_args.kwargs["shell"], False)
        process.kill.assert_called_once()

    @unittest.skipUnless(os.name == "posix", "requires POSIX process groups")
    def test_timeout_stops_term_ignoring_descendant_after_leader_exits(self):
        child = (
            "import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
            "print('child-ready', flush=True); "
            "exec(\"while True:\\n print('tick', flush=True); time.sleep(.05)\")"
        )
        parent = (
            "import subprocess,sys,time; "
            f"subprocess.Popen([sys.executable, '-c', {child!r}]); "
            "time.sleep(60)"
        )
        result = self.run_python(parent, timeout_sec=1.5)
        self.assertTrue(result["timed_out"])
        self.assertIn("child-ready", self.log.read_text())
        size = self.log.stat().st_size
        time.sleep(0.2)
        self.assertEqual(self.log.stat().st_size, size)


class MeasurementValueTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "measurement.json"

    def test_accepts_positive_integer_and_float(self):
        for value in (1, 2.75, 1e-100):
            with self.subTest(value=value):
                self.path.write_text(json.dumps({"latency": value}), encoding="utf-8")
                actual = execution.measurement_value(self.path, "latency")
                self.assertIsInstance(actual, float)
                self.assertEqual(actual, float(value))

    def test_rejects_invalid_numbers_and_types(self):
        for value in (True, False, 0, -1, float("nan"), float("inf"), -float("inf"), "1.2", None, [], {}, 10**1000):
            with self.subTest(value=value):
                self.path.write_text(json.dumps({"latency": value}), encoding="utf-8")
                with self.assertRaises(ValueError):
                    execution.measurement_value(self.path, "latency")

    def test_requires_exact_top_level_field(self):
        for data in ({}, {"nested": {"latency": 1}}, [1], 1, "latency=1"):
            with self.subTest(data=data):
                self.path.write_text(json.dumps(data), encoding="utf-8")
                with self.assertRaises(ValueError):
                    execution.measurement_value(self.path, "latency")

    def test_does_not_guess_numbers_from_text(self):
        self.path.write_text("latency: 1.23 ms", encoding="utf-8")
        with self.assertRaises(json.JSONDecodeError):
            execution.measurement_value(self.path, "latency")

    def test_missing_file_propagates_os_error(self):
        with self.assertRaises(FileNotFoundError):
            execution.measurement_value(self.path, "latency")


if __name__ == "__main__":
    unittest.main()
