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

"""Tests for the config-from-log extractor and train/rollout comparison."""

from __future__ import annotations

import argparse
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SKILL_ROOT = REPO_ROOT / "skills" / "accuracy" / "rl-prefill-consistency-dump"
SCRIPTS = SKILL_ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))


def _load_module():
    path = SCRIPTS / "config_from_log.py"
    spec = importlib.util.spec_from_file_location("config_from_log_under_test", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


HYDRA = """\
actor_rollout_ref:
  model:
    path: /models/qwen3
    dtype: bfloat16
  actor:
    dtype: bfloat16
    max_seq_len: 4096
    tensor_model_parallel_size: 2
  rollout:
    dtype: float16
    max_seq_len: 4096
    tensor_parallel_size: 2
    max_model_len: 2048
"""

LOG = """\
(TaskRunner pid=10) {\'actor_rollout_ref\': {\'actor\': {\'dtype\': \'bfloat16\',
(TaskRunner pid=10)  \'max_seq_len\': 4096}, \'rollout\': {\'dtype\': \'bfloat16\',
(TaskRunner pid=10)  \'max_model_len\': 2048}}}
"""


class ConfigExtractionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = _load_module()

    def test_find_hydra_config_from_run_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "outputs" / "2026-12-08" / "10-00-00"
            (run / ".hydra").mkdir(parents=True)
            (run / ".hydra" / "config.yaml").write_text(HYDRA, encoding="utf-8")
            config, source, ambiguous = self.mod.find_hydra_config(run)
            self.assertIsNotNone(config)
            self.assertIn("actor_rollout_ref", config)
            self.assertTrue(source.endswith("config.yaml"))
            self.assertFalse(ambiguous)

    def test_parse_printed_config_with_ray_prefix(self):
        config = self.mod.parse_printed_config(LOG)
        self.assertIsNotNone(config)
        sections = self.mod.extract_sections(config)
        self.assertEqual(sections["train"]["dtype"], "bfloat16")
        self.assertEqual(sections["infer"]["max_model_len"], 2048)

    def test_extract_sections_flattens_nested_keys(self):
        config = self.mod.parse_printed_config(LOG)
        sections = self.mod.extract_sections(config)
        self.assertEqual(sections["train"]["max_seq_len"], 4096)
        self.assertNotIn("actor", sections["train"])

    def test_compare_intersection_reports_diff(self):
        config = self.mod.parse_printed_config(LOG)
        sections = self.mod.extract_sections(config)
        # max_seq_len is the only common key in this small fixture.  Add dtype
        # to the infer side so the test also exercises a real value difference.
        sections["infer"]["dtype"] = "float16"
        result = self.mod.compare_flat(sections["train"], sections["infer"])
        self.assertFalse(result["passed"])
        self.assertEqual(result["mode"], "intersection")
        self.assertIn("DIFF", [item["status"] for item in result["items"]])

    def test_mapping_compares_renamed_fields(self):
        train = {"tensor_model_parallel_size": 2, "enable_eager": True}
        infer = {"tensor_parallel_size": 2, "enforce_eager": True}
        mapping = {
            "items": [
                {"semantic": "tp", "train": "tensor_model_parallel_size", "infer": "tensor_parallel_size"},
                {"semantic": "eager", "train": "enable_eager", "infer": "enforce_eager"},
            ]
        }
        result = self.mod.compare_flat(train, infer, mapping=mapping)
        self.assertTrue(result["passed"])
        self.assertEqual({item["status"] for item in result["items"]}, {"EXACT"})

    def test_strict_turns_missing_side_into_failure(self):
        train = {"only_train": 1, "shared": 2}
        infer = {"only_infer": 3, "shared": 2}
        mapping = {
            "items": [
                {"semantic": "shared", "train": "shared", "infer": "shared"},
                {"semantic": "missing", "train": "only_train", "infer": "absent"},
            ]
        }
        relaxed = self.mod.compare_flat(train, infer, mapping=mapping)
        strict = self.mod.compare_flat(train, infer, mapping=mapping, strict=True)
        self.assertTrue(relaxed["passed"])
        self.assertFalse(strict["passed"])

    def test_build_report_from_explicit_configs(self):
        with tempfile.TemporaryDirectory() as tmp:
            train_path = Path(tmp) / "train.json"
            infer_path = Path(tmp) / "infer.json"
            train_path.write_text('{"dtype": "bfloat16", "tp": 2}', encoding="utf-8")
            infer_path.write_text('{"dtype": "float16", "tp": 2}', encoding="utf-8")
            args = argparse.Namespace(
                source=None,
                train_config=str(train_path),
                infer_config=str(infer_path),
                mapping=None,
                strict=False,
            )
            report = self.mod.build_report(args)
            self.assertFalse(report["comparison"]["passed"])
            self.assertEqual(report["comparison"]["mismatch_points"], ["A1"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
