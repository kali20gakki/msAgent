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

"""Tests for the LayerNorm quick layer-by-layer comparison."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SKILL_ROOT = REPO_ROOT / "skills" / "accuracy" / "rl-consistency-dump-analysis"
SCRIPTS = SKILL_ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

try:
    import torch
except Exception as exc:  # pragma: no cover
    torch = None
    TORCH_ERROR = exc
else:
    TORCH_ERROR = None


def _load_module():
    path = SCRIPTS / "compare_layernorm.py"
    spec = importlib.util.spec_from_file_location("compare_layernorm_under_test", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _save(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


@unittest.skipIf(torch is None, f"torch unavailable: {TORCH_ERROR}")
class NameParsingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = _load_module()

    def test_kinds_and_layers(self):
        cases = {
            "model.layers.12.input_layernorm.weight": ("input", 12),
            "model.layers.3.post_attention_layernorm.weight": ("post_attention", 3),
            "model.norm.weight": ("final", 10**9),
            "model.layers.0.self_attn.q_norm.weight": ("q", 0),
        }
        for key, expected in cases.items():
            self.assertEqual((self.mod.norm_kind(key), self.mod.layer_index(key)), expected)

    def test_non_norm_key_is_ignored(self):
        self.assertIsNone(self.mod.norm_kind("lm_head.weight"))


@unittest.skipIf(torch is None, f"torch unavailable: {TORCH_ERROR}")
class CompareTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = _load_module()

    def _base(self):
        return {
            "model.layers.0.input_layernorm.weight": torch.tensor([1.0, 2.0, 3.0]),
            "model.layers.1.input_layernorm.weight": torch.tensor([4.0, 5.0, 6.0]),
            "model.norm.weight": torch.tensor([7.0, 8.0]),
        }

    def test_identical_dumps_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _save(root / "train.pt", self._base())
            _save(root / "infer.pt", {k: v.clone() for k, v in self._base().items()})
            report = self.mod.compare_dumps(root / "train.pt", root / "infer.pt", exact=True)
            self.assertEqual(report["overall"]["status"], "pass")
            self.assertIsNone(report["first_divergence_layer"])
            self.assertEqual(report["overall"]["exact"], 3)

    def test_changed_layer_reports_first_divergence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train = self._base()
            infer = {k: v.clone() for k, v in train.items()}
            infer["model.layers.1.input_layernorm.weight"] = torch.tensor([4.0, 5.0, 7.0])
            _save(root / "train.pt", train)
            _save(root / "infer.pt", infer)
            report = self.mod.compare_dumps(root / "train.pt", root / "infer.pt", exact=True)
            self.assertEqual(report["overall"]["status"], "fail")
            self.assertEqual(report["first_divergence_layer"], 1)
            mismatched = [item for item in report["items"] if item["status"] == "MISMATCH"]
            self.assertEqual(len(mismatched), 1)

    def test_close_value_is_not_a_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train = {"model.layers.0.input_layernorm.weight": torch.tensor([1.0, 2.0])}
            infer = {"model.layers.0.input_layernorm.weight": torch.tensor([1.0, 2.0001])}
            _save(root / "train.pt", train)
            _save(root / "infer.pt", infer)
            report = self.mod.compare_dumps(root / "train.pt", root / "infer.pt", atol=1e-3)
            self.assertEqual(report["items"][0]["status"], "CLOSE")
            self.assertEqual(report["overall"]["status"], "pass")

    def test_missing_node_is_partial(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train = self._base()
            infer = {k: v.clone() for k, v in train.items() if "layers.1" not in k}
            _save(root / "train.pt", train)
            _save(root / "infer.pt", infer)
            report = self.mod.compare_dumps(root / "train.pt", root / "infer.pt")
            self.assertEqual(report["overall"]["status"], "partial")
            self.assertEqual(report["overall"]["missing"], 1)

    def test_name_map_aligns_different_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train = {"train.layers.0.input_layernorm.weight": torch.tensor([1.0, 2.0])}
            infer = {"infer.layers.0.input_layernorm.weight": torch.tensor([1.0, 2.0])}
            _save(root / "train.pt", train)
            _save(root / "infer.pt", infer)
            report = self.mod.compare_dumps(
                root / "train.pt",
                root / "infer.pt",
                name_map={"train.layers.0.input_layernorm.weight": "infer.layers.0.input_layernorm.weight"},
            )
            self.assertEqual(report["overall"]["status"], "pass")
            self.assertEqual(report["items"][0]["infer_key"], "infer.layers.0.input_layernorm.weight")

    def test_name_map_falls_back_to_same_name_and_structure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train = {
                "train.layers.0.input_layernorm.weight": torch.tensor([1.0, 2.0]),
                "model.layers.1.input_layernorm.weight": torch.tensor([3.0, 4.0]),
                "model.norm.weight": torch.tensor([5.0, 6.0]),
            }
            infer = {
                "infer.layers.0.input_layernorm.weight": torch.tensor([1.0, 2.0]),
                "model.layers.1.input_layernorm.weight": torch.tensor([3.0, 4.0]),
                "model.norm.weight": torch.tensor([5.0, 6.0]),
            }
            _save(root / "train.pt", train)
            _save(root / "infer.pt", infer)
            report = self.mod.compare_dumps(
                root / "train.pt",
                root / "infer.pt",
                exact=True,
                name_map={"train.layers.0.input_layernorm.weight": "infer.layers.0.input_layernorm.weight"},
            )
            self.assertEqual(report["overall"]["status"], "pass")
            self.assertEqual(report["overall"]["matched"], 3)
            self.assertEqual(report["overall"]["missing"], 0)
            self.assertEqual(report["overall"]["extra"], 0)
            self.assertEqual(len(report["name_map"]["applied"]), 1)
            self.assertEqual(report["name_map"]["unused"], [])

    def test_unused_name_map_is_reported_and_fallback_still_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train = {"model.layers.0.input_layernorm.weight": torch.tensor([1.0, 2.0])}
            infer = {"model.layers.0.input_layernorm.weight": torch.tensor([1.0, 2.0])}
            _save(root / "train.pt", train)
            _save(root / "infer.pt", infer)
            report = self.mod.compare_dumps(
                root / "train.pt",
                root / "infer.pt",
                exact=True,
                name_map={"model.layers.0.input_layernorm.weight": "infer.missing.weight"},
            )
            self.assertEqual(report["overall"]["status"], "pass")
            self.assertEqual(report["overall"]["matched"], 1)
            self.assertEqual(len(report["name_map"]["unused"]), 1)
            self.assertIn("not a recognized LayerNorm node", report["name_map"]["unused"][0]["reason"])

    def test_shape_difference_is_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _save(root / "train.pt", {"model.layers.0.input_layernorm.weight": torch.zeros(3)})
            _save(root / "infer.pt", {"model.layers.0.input_layernorm.weight": torch.zeros(4)})
            report = self.mod.compare_dumps(root / "train.pt", root / "infer.pt")
            self.assertEqual(report["overall"]["status"], "fail")
            self.assertEqual(report["items"][0]["status"], "SHAPE_DIFF")


if __name__ == "__main__":
    unittest.main(verbosity=2)
