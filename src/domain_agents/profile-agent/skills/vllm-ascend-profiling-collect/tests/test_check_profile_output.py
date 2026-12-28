import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


SCRIPT = Path(__file__).parents[1] / "scripts" / "check_profile_output.py"
SPEC = importlib.util.spec_from_file_location("check_profile_output", SCRIPT)
checker = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(checker)


def run_main(config):
    with patch.object(sys, "argv", ["check_profile_output.py", "--config", str(config)]):
        return checker.main()


class CheckProfileOutputTests(unittest.TestCase):
    def write_config(self, directory, output_dir):
        config = Path(directory) / "config.json"
        config.write_text(json.dumps({"nodes": [{"name": "decode-b", "stage": "decode", "output_dir": str(output_dir)}]}), encoding="utf-8")
        return config

    def create_profile_output(self, output_dir, db_content=b"db"):
        output = output_dir / "worker_20261118_ascend_pt" / "ASCEND_PROFILER_OUTPUT"
        output.mkdir(parents=True)
        for name in checker.CSV_FILES:
            (output / name).write_text("header\nrow\n", encoding="utf-8")
        (output / "ascend_pytorch_profiler_0.db").write_bytes(db_content)
        return output

    def test_passes_for_required_nonempty_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "trace"
            self.create_profile_output(output)
            self.assertEqual(run_main(self.write_config(tmp, output)), 0)

    def test_fails_for_empty_required_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "trace"
            profile_output = self.create_profile_output(output)
            (profile_output / "kernel_details.csv").write_bytes(b"")
            self.assertEqual(run_main(self.write_config(tmp, output)), 1)

    def test_fails_for_empty_db(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "trace"
            profile_output = self.create_profile_output(output)
            (profile_output / "ascend_pytorch_profiler_0.db").write_bytes(b"")
            self.assertEqual(run_main(self.write_config(tmp, output)), 1)

    def test_fails_for_missing_required_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "trace"
            profile_output = self.create_profile_output(output)
            (profile_output / "step_trace_time.csv").unlink()
            self.assertEqual(run_main(self.write_config(tmp, output)), 1)

    def test_fails_without_ascend_pt_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(run_main(self.write_config(tmp, Path(tmp) / "missing")), 1)

    def test_returns_two_for_empty_nodes(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "config.json"
            config.write_text(json.dumps({"nodes": []}), encoding="utf-8")
            self.assertEqual(run_main(config), 2)


if __name__ == "__main__":
    unittest.main()
