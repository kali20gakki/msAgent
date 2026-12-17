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

"""Tests for CP / sequence-pack layout normalization."""

from __future__ import annotations

import importlib.util
import json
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
    path = SCRIPTS / "normalize_parallel_layout.py"
    spec = importlib.util.spec_from_file_location("normalize_layout_under_test", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _write_rank(root: Path, rank: int, tensors: dict, meta: dict) -> None:
    rank_dir = root / f"rank_{rank}"
    rank_dir.mkdir(parents=True, exist_ok=True)
    torch.save(tensors, rank_dir / "dump.pt")
    (rank_dir / "meta.json").write_text(json.dumps({"rank": rank, **meta}), encoding="utf-8")


def _zigzag_rank(sequences, cp_size: int, rank: int):
    parts = []
    for sequence in sequences:
        chunk = sequence.shape[0] // (2 * cp_size)
        parts.append(sequence[rank * chunk : (rank + 1) * chunk])
        second_start = (2 * cp_size - 1 - rank) * chunk
        parts.append(sequence[second_start : second_start + chunk])
    return torch.cat(parts, dim=0)


@unittest.skipIf(torch is None, f"torch unavailable: {TORCH_ERROR}")
class CPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = _load_module()

    def test_zigzag_two_ranks_restores_original_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = torch.arange(16, dtype=torch.float32).reshape(8, 2)
            _write_rank(
                root,
                0,
                {"hidden": _zigzag_rank([original], 2, 0)},
                {"cp_size": 2, "cp_rank": 0, "layout": "zigzag", "seqlens": [8]},
            )
            _write_rank(
                root,
                1,
                {"hidden": _zigzag_rank([original], 2, 1)},
                {"cp_size": 2, "cp_rank": 1, "layout": "zigzag", "seqlens": [8]},
            )
            manifest = self.mod.normalize(root, root / "out")
            self.assertEqual(manifest["mode"], "cp")
            self.assertEqual(manifest["layout"], "zigzag")
            restored = torch.load(root / "out" / "dump.pt", map_location="cpu", weights_only=True)["hidden"]
            self.assertTrue(torch.equal(restored, original))

    def test_zigzag_unequal_sequences(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seq0 = torch.arange(16, dtype=torch.float32).reshape(8, 2)
            seq1 = torch.arange(24, 48, dtype=torch.float32).reshape(12, 2)
            _write_rank(
                root,
                0,
                {"hidden": _zigzag_rank([seq0, seq1], 2, 0)},
                {"cp_size": 2, "cp_rank": 0, "layout": "zigzag", "seqlens": [8, 12]},
            )
            _write_rank(
                root,
                1,
                {"hidden": _zigzag_rank([seq0, seq1], 2, 1)},
                {"cp_size": 2, "cp_rank": 1, "layout": "zigzag", "seqlens": [8, 12]},
            )
            self.mod.normalize(root, root / "out")
            restored = torch.load(root / "out" / "dump.pt", map_location="cpu", weights_only=True)["hidden"]
            self.assertTrue(torch.equal(restored, torch.cat([seq0, seq1], dim=0)))

    def test_contiguous_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = torch.arange(16, dtype=torch.float32).reshape(8, 2)
            _write_rank(
                root, 0, {"hidden": original[:4]}, {"cp_size": 2, "cp_rank": 0, "layout": "contiguous", "seqlens": [8]}
            )
            _write_rank(
                root, 1, {"hidden": original[4:]}, {"cp_size": 2, "cp_rank": 1, "layout": "contiguous", "seqlens": [8]}
            )
            self.mod.normalize(root, root / "out")
            restored = torch.load(root / "out" / "dump.pt", map_location="cpu", weights_only=True)["hidden"]
            self.assertTrue(torch.equal(restored, original))

    def test_cu_seqlens_is_converted_to_lengths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = torch.arange(16, dtype=torch.float32).reshape(8, 2)
            _write_rank(
                root,
                0,
                {"hidden": _zigzag_rank([original], 2, 0)},
                {"cp_size": 2, "cp_rank": 0, "layout": "zigzag", "cu_seqlens": [0, 8]},
            )
            _write_rank(
                root,
                1,
                {"hidden": _zigzag_rank([original], 2, 1)},
                {"cp_size": 2, "cp_rank": 1, "layout": "zigzag", "cu_seqlens": [0, 8]},
            )
            self.mod.normalize(root, root / "out")
            restored = torch.load(root / "out" / "dump.pt", map_location="cpu", weights_only=True)["hidden"]
            self.assertTrue(torch.equal(restored, original))

    def test_missing_seqlens_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_rank(root, 0, {"hidden": torch.zeros(4, 2)}, {"cp_size": 2, "cp_rank": 0})
            _write_rank(root, 1, {"hidden": torch.zeros(4, 2)}, {"cp_size": 2, "cp_rank": 1})
            with self.assertRaises(ValueError):
                self.mod.normalize(root, root / "out")


@unittest.skipIf(torch is None, f"torch unavailable: {TORCH_ERROR}")
class PackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = _load_module()

    def test_pack_splits_segments(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            packed = torch.arange(20, dtype=torch.float32).reshape(10, 2)
            _write_rank(root, 0, {"hidden": packed}, {"mode": "pack", "seqlens": [3, 7]})
            manifest = self.mod.normalize(root, root / "out", mode="pack")
            self.assertEqual(manifest["segments"]["hidden"], [[3, 2], [7, 2]])
            self.assertEqual(manifest["transforms"]["hidden"], "split")
            segment_dir = root / "out" / "segments" / "hidden"
            seq0 = torch.load(segment_dir / "seq_0000.pt", map_location="cpu", weights_only=True)
            seq1 = torch.load(segment_dir / "seq_0001.pt", map_location="cpu", weights_only=True)
            self.assertTrue(torch.equal(seq0, packed[:3]))
            self.assertTrue(torch.equal(seq1, packed[3:]))

    def test_pack_resets_position_ids_and_rebuilds_block_diagonal_mask(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_rank(
                root,
                0,
                {
                    "hidden": torch.arange(20, dtype=torch.float32).reshape(10, 2),
                    "position_ids": torch.arange(10),
                    "attention_mask": torch.ones(10, 10),
                    "loss_mask": torch.tensor([1, 1, 0, 1, 0, 1, 1, 1, 0, 1]),
                },
                {"mode": "pack", "seqlens": [3, 7]},
            )
            manifest = self.mod.normalize(root, root / "out", mode="pack")
            self.assertEqual(manifest["status"], "normalized")
            self.assertEqual(manifest["transforms"]["position_ids"], "position_reset")
            self.assertEqual(manifest["transforms"]["attention_mask"], "attention_mask_block_diag")
            self.assertEqual(manifest["transforms"]["loss_mask"], "split")
            out = root / "out" / "segments"
            pos0 = torch.load(out / "position_ids" / "seq_0000.pt", map_location="cpu", weights_only=True)
            pos1 = torch.load(out / "position_ids" / "seq_0001.pt", map_location="cpu", weights_only=True)
            self.assertTrue(torch.equal(pos0, torch.arange(3)))
            self.assertTrue(torch.equal(pos1, torch.arange(7)))
            mask0 = torch.load(out / "attention_mask" / "seq_0000.pt", map_location="cpu", weights_only=True)
            mask1 = torch.load(out / "attention_mask" / "seq_0001.pt", map_location="cpu", weights_only=True)
            self.assertEqual(list(mask0.shape), [3, 3])
            self.assertEqual(list(mask1.shape), [7, 7])
            self.assertTrue(torch.equal(mask0, torch.ones(3, 3)))
            self.assertTrue(torch.equal(mask1, torch.ones(7, 7)))
            loss1 = torch.load(out / "loss_mask" / "seq_0001.pt", map_location="cpu", weights_only=True)
            self.assertTrue(torch.equal(loss1, torch.tensor([1, 0, 1, 1, 1, 0, 1])))

    def test_pack_rejects_bad_attention_mask_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_rank(
                root,
                0,
                {
                    "hidden": torch.arange(20, dtype=torch.float32).reshape(10, 2),
                    "attention_mask": torch.ones(10, 5),
                },
                {"mode": "pack", "seqlens": [3, 7]},
            )
            manifest = self.mod.normalize(root, root / "out", mode="pack")
            self.assertEqual(manifest["status"], "partial")
            self.assertIn("attention_mask", manifest["errors"])

    def test_repeated_run_excludes_output_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            rank_dir = Path(tmp) / "rank_0"
            rank_dir.mkdir()
            torch.save(
                {
                    "hidden": torch.arange(20, dtype=torch.float32).reshape(10, 2),
                    "position_ids": torch.arange(10),
                },
                rank_dir / "dump.pt",
            )
            (rank_dir / "meta.json").write_text(json.dumps({"mode": "pack", "seqlens": [3, 7]}), encoding="utf-8")
            args = ["--dump-dir", str(rank_dir), "--mode", "pack", "--seqlens", "3,7"]
            self.assertEqual(self.mod.main(args), 0)
            self.assertEqual(self.mod.main(args), 0)
            manifest = json.loads((rank_dir / "normalized" / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["status"], "normalized")
            self.assertEqual(manifest["errors"], {})
            self.assertEqual(manifest["duplicate_keys"]["0"], [])
            self.assertEqual(manifest["keys"], ["hidden", "position_ids"])

    def test_out_cannot_overlap_dump_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_rank(root, 0, {"hidden": torch.zeros(10, 2)}, {"mode": "pack", "seqlens": [3, 7]})
            with self.assertRaises(ValueError):
                self.mod.normalize(root, root, mode="pack")

    def test_pack_rejects_multiple_ranks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_rank(root, 0, {"hidden": torch.zeros(10, 2)}, {"mode": "pack", "seqlens": [3, 7]})
            _write_rank(root, 1, {"hidden": torch.zeros(10, 2)}, {"mode": "pack", "seqlens": [3, 7]})
            with self.assertRaises(ValueError):
                self.mod.normalize(root, root / "out", mode="pack")


@unittest.skipIf(torch is None, f"torch unavailable: {TORCH_ERROR}")
class CompareWithTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = _load_module()

    def test_compare_with_identical_normalized_dump(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = torch.arange(16, dtype=torch.float32).reshape(8, 2)
            _write_rank(
                root,
                0,
                {"hidden": _zigzag_rank([original], 2, 0)},
                {"cp_size": 2, "cp_rank": 0, "layout": "zigzag", "seqlens": [8]},
            )
            _write_rank(
                root,
                1,
                {"hidden": _zigzag_rank([original], 2, 1)},
                {"cp_size": 2, "cp_rank": 1, "layout": "zigzag", "seqlens": [8]},
            )
            self.mod.normalize(root, root / "out")
            manifest = self.mod.normalize(root, root / "out2", compare_with=root / "out" / "dump.pt")
            self.assertEqual(manifest["comparison"]["status"], "pass")


if __name__ == "__main__":
    unittest.main(verbosity=2)
