import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[4] / "skills/operator/ascendc-device-tracing/scripts/check_trace.py"


def capture(*stages):
    return {
        "traceEvents": [{"ph": "X", "name": stage, "ts": 0.0, "dur": 1.2, "args": {"op": op}} for op, stage in stages],
        "otherData": {
            "format": "Ascend stage trace v1",
            "intervals": len(stages),
            "child_exit_code": 0,
            "diagnostics": [],
        },
    }


class CheckTraceTest(unittest.TestCase):
    def run_check(self, document, *options):
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "trace.json"
            trace.write_text(json.dumps(document), encoding="utf-8")
            return subprocess.run(
                [sys.executable, str(SCRIPT), str(trace), *options],
                capture_output=True,
                text=True,
                check=False,
            )

    def test_accepts_complete_stages(self):
        trace = capture(("aclnnTarget", "kernel"), ("aclnnTarget", "compute"))
        result = self.run_check(trace, "--op", "Target", "--stage", "kernel", "--stage", "compute")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("2 matching intervals", result.stdout)

    def test_stage_on_another_operator_does_not_pass(self):
        trace = capture(("aclnnTarget", "kernel"), ("aclnnOther", "compute"))
        result = self.run_check(trace, "--op", "Target", "--stage", "compute")
        self.assertEqual(result.returncode, 1)
        self.assertIn("missing expected stage", result.stderr)

    def test_partial_capture_with_spans_fails(self):
        trace = capture(("aclnnTarget", "kernel"))
        trace["otherData"]["child_exit_code"] = 7
        trace["otherData"]["diagnostics"] = ["AIC0 launch0 dropped 2 events"]
        result = self.run_check(trace)
        self.assertEqual(result.returncode, 1)
        self.assertIn("workload exit code is 7", result.stderr)
        self.assertIn("dropped 2 events", result.stderr)

    def test_empty_trace_fails(self):
        result = self.run_check(capture())
        self.assertEqual(result.returncode, 1)
        self.assertIn("no complete intervals", result.stderr)

    def test_invalid_interval_fails(self):
        trace = capture(("aclnnTarget", "kernel"))
        trace["traceEvents"][0]["dur"] = float("inf")
        result = self.run_check(trace)
        self.assertEqual(result.returncode, 1)
        self.assertIn("invalid timestamp or duration", result.stderr)
