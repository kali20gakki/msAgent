# -------------------------------------------------------------------------
# This file is part of the MindStudio project.
# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
#
# MindStudio is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#
#          http://license.coscl.org.cn/MulanPSL2
#
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
# -------------------------------------------------------------------------

"""Tests for the optional training-step offload/resume weight-chain check."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SKILL_ROOT = REPO_ROOT / "skills" / "accuracy" / "uwc-verify"
sys.path.insert(0, str(SKILL_ROOT / "runtime"))
sys.path.insert(0, str(SKILL_ROOT / "scripts"))

try:
    import torch
except Exception as exc:  # pragma: no cover
    torch = None
    TORCH_ERROR = exc
else:
    TORCH_ERROR = None


def _load_step_chain():
    path = SKILL_ROOT / "scripts" / "uwc_step_chain.py"
    spec = importlib.util.spec_from_file_location("uwc_step_chain_under_test", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _write_point(root: Path, point: str, step: int, weights: dict) -> None:
    out = root / "stage6_step_chain"
    out.mkdir(parents=True, exist_ok=True)
    torch.save(weights, out / f"{point}_step{step}_rank0.pt")


@unittest.skipIf(torch is None, f"torch unavailable: {TORCH_ERROR}")
class StepChainReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = _load_step_chain()

    def test_identical_chain_passes(self):
        base = {"model.layers.0.w": torch.arange(4, dtype=torch.float32)}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for point in ("A_pre_offload", "A_offload", "B_resume"):
                _write_point(root, point, 0, {k: v.clone() for k, v in base.items()})
            report = self.mod.analyze(root, step=0, exact=True)
            self.assertEqual(report["overall"]["status"], "pass")
            self.assertEqual(report["overall"]["checked_pairs"], 3)
            self.assertEqual(report["overall"]["failed_pairs"], 0)

    def test_changed_weight_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_point(root, "A_pre_offload", 0, {"w": torch.tensor([1.0, 2.0])})
            _write_point(root, "A_offload", 0, {"w": torch.tensor([1.0, 3.0])})
            _write_point(root, "B_resume", 0, {"w": torch.tensor([1.0, 3.0])})
            report = self.mod.analyze(root, step=0, exact=True)
            self.assertEqual(report["overall"]["status"], "fail")
            self.assertEqual(report["comparisons"][0]["status"], "fail")
            self.assertEqual(report["comparisons"][1]["status"], "pass")

    def test_missing_point_is_partial(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_point(root, "A_pre_offload", 0, {"w": torch.tensor([1.0])})
            _write_point(root, "A_offload", 0, {"w": torch.tensor([1.0])})
            report = self.mod.analyze(root, step=0)
            self.assertEqual(report["overall"]["status"], "partial")
            self.assertEqual(report["missing_points"], ["B_resume"])
            self.assertEqual(report["comparisons"][2]["status"], "missing")

    def test_markdown_contains_three_comparisons(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for point in ("A_pre_offload", "A_offload", "B_resume"):
                _write_point(root, point, 0, {"w": torch.tensor([1.0])})
            text = self.mod.render_markdown(self.mod.analyze(root, step=0))
            self.assertIn("optimizer_to_offload", text)
            self.assertIn("offload_to_resume", text)
            self.assertIn("optimizer_to_resume", text)


@unittest.skipIf(torch is None, f"torch unavailable: {TORCH_ERROR}")
class Stage6CollectorTests(unittest.TestCase):
    def test_collect_exports_per_tensor_weights(self):
        from uwc.collectors import stage6_step_chain_collector as collector

        class FakeEngine:
            def get_per_tensor_param(self):
                return [("model.layers.0.w", torch.arange(4, dtype=torch.float32))], None

        with tempfile.TemporaryDirectory() as tmp:
            path = collector.collect(FakeEngine(), "A_pre_offload", dump_dir=tmp, step=3)
            self.assertTrue(path)
            payload = torch.load(path, map_location="cpu", weights_only=True)
            self.assertEqual(sorted(payload), ["model.layers.0.w"])
            self.assertTrue(torch.equal(payload["model.layers.0.w"], torch.arange(4, dtype=torch.float32)))
            meta = json.loads(Path(path).with_suffix(".json").read_text(encoding="utf-8"))
            self.assertEqual(meta["point"], "A_pre_offload")
            self.assertEqual(meta["step"], 3)

    def test_collect_falls_back_to_state_dict(self):
        from uwc.collectors import stage6_step_chain_collector as collector

        class FakeModule:
            def state_dict(self):
                return {"w": torch.tensor([1.0, 2.0])}

        class FakeEngine:
            module = FakeModule()

        with tempfile.TemporaryDirectory() as tmp:
            path = collector.collect(FakeEngine(), "B_resume", dump_dir=tmp, step=0)
            payload = torch.load(path, map_location="cpu", weights_only=True)
            self.assertTrue(torch.equal(payload["w"], torch.tensor([1.0, 2.0])))

    def test_collect_rejects_unknown_point(self):
        from uwc.collectors import stage6_step_chain_collector as collector

        with self.assertRaises(ValueError):
            collector.collect(object(), "not_a_point", dump_dir=tempfile.gettempdir(), step=0)


@unittest.skipIf(torch is None, f"torch unavailable: {TORCH_ERROR}")
class MainExitCodeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = _load_step_chain()

    def test_corrupted_snapshot_returns_2(self):
        with tempfile.TemporaryDirectory() as tmp:
            point_dir = Path(tmp) / "stage6_step_chain"
            point_dir.mkdir(parents=True)
            (point_dir / "A_pre_offload_step0_rank0.pt").write_bytes(b"not a torch checkpoint")
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                rc = self.mod.main(["--dump-dir", tmp, "--step", "0"])
            self.assertEqual(rc, 2)
            self.assertIn("failed to load/analyze step-chain snapshots", stderr.getvalue())

    def test_report_write_failure_returns_2(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            point_dir = root / "stage6_step_chain"
            point_dir.mkdir(parents=True)
            base = {"w": torch.tensor([1.0, 2.0])}
            for point in ("A_pre_offload", "A_offload", "B_resume"):
                torch.save(base, point_dir / f"{point}_step0_rank0.pt")
            # A directory at the report path makes write_text() fail.
            bad_out = root / "report.json"
            bad_out.mkdir()
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                rc = self.mod.main(["--dump-dir", tmp, "--step", "0", "--out", str(bad_out)])
            self.assertEqual(rc, 2)
            self.assertIn("failed to write step-chain report", stderr.getvalue())


if __name__ == "__main__":
    unittest.main(verbosity=2)
