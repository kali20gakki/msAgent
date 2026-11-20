import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


SCRIPT = Path(__file__).parents[1] / "scripts" / "preflight_profiler.py"
SPEC = importlib.util.spec_from_file_location("preflight_profiler", SCRIPT)
preflight = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(preflight)


class PreflightProfilerTests(unittest.TestCase):
    def test_route_exists_uses_post_when_options_is_not_supported(self):
        with patch.object(
            preflight,
            "probe",
            side_effect=[(405, ""), (202, "started")],
        ) as probe:
            result = preflight.route_exists("http://node:8000", "/start_profile")
        self.assertEqual(result, (True, 202, "started"))
        self.assertEqual(probe.call_count, 2)

    def test_route_exists_accepts_options_success(self):
        with patch.object(preflight, "probe", return_value=(204, "")) as probe:
            result = preflight.route_exists("http://node:8000", "/stop_profile")
        self.assertEqual(result, (True, 204, ""))
        probe.assert_called_once_with("http://node:8000/stop_profile", "OPTIONS")

    def test_main_passes_for_complete_node(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "config.json"
            config.write_text(
                json.dumps({
                    "proxy": {"host": "10.0.0.20", "port": 9000},
                    "nodes": [{
                        "name": "prefill-a", "host": "10.0.0.1", "port": 8003,
                        "stage": "prefill",
                    }]
                }), encoding="utf-8"
            )
            responses = [(200, "ok"), (200, "models"), (405, ""), (202, ""), (405, ""), (204, "")]
            with patch.object(preflight, "probe", side_effect=responses) as probe:
                with patch.object(sys, "argv", ["preflight_profiler.py", "--config", str(config)]):
                    self.assertEqual(preflight.main(), 0)
            self.assertEqual(probe.call_args_list[1].args[0], "http://10.0.0.20:9000/v1/models")

    def test_main_does_not_require_or_check_output_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "config.json"
            config.write_text(
                json.dumps({
                    "proxy": {"host": "10.0.0.20", "port": 9000},
                    "nodes": [{
                        "name": "decode-a", "host": "10.0.0.2", "port": 8004,
                        "output_dir": str(Path(tmp) / "does-not-exist"),
                    }]
                }), encoding="utf-8"
            )
            responses = [(200, "ok"), (200, "models"), (405, ""), (202, ""), (405, ""), (204, "")]
            with patch.object(preflight, "probe", side_effect=responses):
                with patch.object(sys, "argv", ["preflight_profiler.py", "--config", str(config)]):
                    self.assertEqual(preflight.main(), 0)

    def test_main_fails_for_missing_field_and_output_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "config.json"
            config.write_text(json.dumps({"proxy": {"host": "127.0.0.1", "port": 8000}, "nodes": [{"name": "bad", "host": "127.0.0.1"}]}), encoding="utf-8")
            with patch.object(sys, "argv", ["preflight_profiler.py", "--config", str(config)]):
                self.assertEqual(preflight.main(), 1)

    def test_main_returns_two_for_invalid_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "bad.json"
            config.write_text("{invalid", encoding="utf-8")
            with patch.object(sys, "argv", ["preflight_profiler.py", "--config", str(config)]):
                self.assertEqual(preflight.main(), 2)


if __name__ == "__main__":
    unittest.main()
