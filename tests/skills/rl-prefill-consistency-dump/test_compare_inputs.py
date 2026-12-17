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

"""Tests for the deep train/infer input consistency comparison."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SKILL_ROOT = REPO_ROOT / "skills" / "accuracy" / "rl-prefill-consistency-dump"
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
    path = SCRIPTS / "compare_inputs.py"
    spec = importlib.util.spec_from_file_location("compare_inputs_under_test", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _save(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


@unittest.skipIf(torch is None, f"torch unavailable: {TORCH_ERROR}")
class InputCategoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = _load_module()

    def test_category_aliases(self):
        self.assertEqual(self.mod.category_of("input_ids"), "tokens")
        self.assertEqual(self.mod.category_of("inputs.input_ids"), "tokens")
        self.assertEqual(self.mod.category_of("inputs_embeds"), "embedding")
        self.assertEqual(self.mod.category_of("model.layers.0.input_layernorm_input"), "first_layer_input")
        self.assertIsNone(self.mod.category_of("lm_head.weight"))


@unittest.skipIf(torch is None, f"torch unavailable: {TORCH_ERROR}")
class InputCompareTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = _load_module()

    def _base(self):
        return {
            "input_ids": torch.tensor([[1, 2, 3], [4, 5, 6]]),
            "attention_mask": torch.ones(2, 3, dtype=torch.long),
            "position_ids": torch.arange(3).repeat(2, 1),
            "inputs_embeds": torch.arange(18, dtype=torch.float32).reshape(2, 3, 3),
            "request_id": "req-1",
        }

    def test_identical_inputs_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _save(root / "train.pt", self._base())
            _save(root / "infer.pt", {k: (v.clone() if hasattr(v, "clone") else v) for k, v in self._base().items()})
            report = self.mod.compare_inputs(root / "train.pt", root / "infer.pt", exact=True)
            self.assertEqual(report["overall"]["status"], "pass")
            self.assertEqual({item["status"] for item in report["items"]}, {"EXACT"})

    def test_token_mismatch_reports_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train = self._base()
            infer = {k: (v.clone() if hasattr(v, "clone") else v) for k, v in self._base().items()}
            infer["input_ids"][1, 1] = 99
            _save(root / "train.pt", train)
            _save(root / "infer.pt", infer)
            report = self.mod.compare_inputs(root / "train.pt", root / "infer.pt")
            tokens = [item for item in report["items"] if item["category"] == "tokens"][0]
            self.assertEqual(tokens["status"], "MISMATCH")
            self.assertEqual(tokens["first_mismatch_index"], 4)
            self.assertEqual(report["overall"]["status"], "fail")

    def test_embedding_close_is_not_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train = self._base()
            infer = {k: (v.clone() if hasattr(v, "clone") else v) for k, v in self._base().items()}
            infer["inputs_embeds"] = infer["inputs_embeds"] + 1e-5
            _save(root / "train.pt", train)
            _save(root / "infer.pt", infer)
            report = self.mod.compare_inputs(root / "train.pt", root / "infer.pt", atol=1e-3)
            embedding = [item for item in report["items"] if item["category"] == "embedding"][0]
            self.assertEqual(embedding["status"], "CLOSE")
            self.assertEqual(report["overall"]["status"], "pass")

    def test_missing_embedding_is_partial(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train = self._base()
            infer = {k: (v.clone() if hasattr(v, "clone") else v) for k, v in self._base().items()}
            infer.pop("inputs_embeds")
            _save(root / "train.pt", train)
            _save(root / "infer.pt", infer)
            report = self.mod.compare_inputs(root / "train.pt", root / "infer.pt")
            self.assertEqual(report["overall"]["status"], "partial")
            self.assertTrue(any(item["status"] == "MISSING" for item in report["items"]))

    def test_metadata_difference_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train = self._base()
            infer = {k: (v.clone() if hasattr(v, "clone") else v) for k, v in self._base().items()}
            infer["request_id"] = "req-2"
            _save(root / "train.pt", train)
            _save(root / "infer.pt", infer)
            report = self.mod.compare_inputs(root / "train.pt", root / "infer.pt")
            self.assertEqual(report["overall"]["status"], "fail")
            self.assertTrue(any(item["status"] == "DIFF" for item in report["metadata_items"]))

    def test_strict_turns_missing_into_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train = self._base()
            infer = {k: (v.clone() if hasattr(v, "clone") else v) for k, v in self._base().items()}
            infer.pop("inputs_embeds")
            _save(root / "train.pt", train)
            _save(root / "infer.pt", infer)
            relaxed = self.mod.compare_inputs(root / "train.pt", root / "infer.pt")
            strict = self.mod.compare_inputs(root / "train.pt", root / "infer.pt", strict=True)
            self.assertEqual(relaxed["overall"]["status"], "partial")
            self.assertEqual(strict["overall"]["status"], "fail")

    def test_nested_inputs_dict_is_flattened(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _save(root / "train.pt", {"inputs": {"input_ids": torch.tensor([1, 2])}, "request_id": "r"})
            _save(root / "infer.pt", {"inputs": {"input_ids": torch.tensor([1, 2])}, "request_id": "r"})
            report = self.mod.compare_inputs(root / "train.pt", root / "infer.pt")
            self.assertEqual(report["overall"]["status"], "pass")
            self.assertTrue(any(item["train_key"] == "inputs.input_ids" for item in report["items"]))

    def test_float64_precision_is_preserved(self):
        left = torch.tensor([1.0], dtype=torch.float64)
        right = torch.tensor([1.0 + 1e-10], dtype=torch.float64)
        result = self.mod.compare_float(left, right, atol=0.0, rtol=0.0, exact=False)
        self.assertEqual(result["status"], "MISMATCH")
        self.assertGreater(result["max_abs"], 0.0)

    def test_rtol_is_elementwise_not_global_max(self):
        left = torch.tensor([1e6, 0.0])
        right = torch.tensor([1e6, 1.0])
        result = self.mod.compare_float(left, right, atol=0.0, rtol=1e-6, exact=False)
        self.assertEqual(result["status"], "MISMATCH")

    def test_rtol_allows_elementwise_relative_error(self):
        left = torch.tensor([1e6, 0.5])
        right = torch.tensor([1e6, 0.5 + 1e-7])
        result = self.mod.compare_float(left, right, atol=0.0, rtol=1e-6, exact=False)
        self.assertEqual(result["status"], "CLOSE")

    def test_bad_name_map_returns_exit_2(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _save(root / "train.pt", self._base())
            _save(root / "infer.pt", self._base())
            base_args = [
                "--train",
                str(root / "train.pt"),
                "--infer",
                str(root / "infer.pt"),
                "--out",
                str(root / "out.json"),
            ]
            missing = self.mod.main(base_args + ["--name-map", str(root / "missing.json")])
            self.assertEqual(missing, 2)
            bad = root / "bad.json"
            bad.write_text("{not json", encoding="utf-8")
            invalid = self.mod.main(base_args + ["--name-map", str(bad)])
            self.assertEqual(invalid, 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
