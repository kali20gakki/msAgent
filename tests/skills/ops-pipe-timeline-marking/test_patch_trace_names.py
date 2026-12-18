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

"""Tests for ops-pipe-timeline-marking trace-name patching."""

from __future__ import annotations

import importlib.util
import json
import struct
import sys
from pathlib import Path

_SCRIPTS = Path(__file__).resolve().parents[3] / "skills" / "operator" / "ops-pipe-timeline-marking" / "scripts"


def _load(name: str):
    path = _SCRIPTS / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


patch_trace_names = _load("patch_trace_names")


def _write_mapping(path: Path) -> None:
    path.write_text(
        json.dumps(
            {
                "trace_config": {
                    "descid_display": {
                        "1001": "QK_Matmul_M",
                        "1005": "Softmax_V",
                    }
                }
            }
        ),
        encoding="utf-8",
    )


def test_patch_trace_json_replaces_region_only(tmp_path: Path) -> None:
    mapping_path = tmp_path / "trace_config.json"
    _write_mapping(mapping_path)
    trace_path = tmp_path / "trace.json"
    trace_path.write_text(
        json.dumps(
            {
                "traceEvents": [
                    {"name": "Region1001", "ph": "X", "ts": 0, "dur": 1},
                    {"name": "region_1005", "ph": "X", "ts": 1, "dur": 1},
                    {"name": "MarkStamp1001", "ph": "X", "ts": 2, "dur": 0},
                    {"name": "Mark 0x3e9", "ph": "X", "ts": 3, "dur": 0},
                    {"name": "MarkStamp2029", "ph": "X", "ts": 4, "dur": 0},
                ]
            }
        ),
        encoding="utf-8",
    )

    mapping = patch_trace_names.load_mapping(mapping_path)
    stats = patch_trace_names.patch_trace_json(trace_path, mapping, tmp_path / "out.json")
    events = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))["traceEvents"]

    assert [e["name"] for e in events] == [
        "QK_Matmul_M",
        "Softmax_V",
        "MarkStamp1001",
        "Mark 0x3e9",
        "MarkStamp2029",
    ]
    assert stats["region"] == 2
    assert stats["unmatched"] == 0


def test_patch_bin_replaces_trace_section(tmp_path: Path) -> None:
    mapping_path = tmp_path / "trace_config.json"
    _write_mapping(mapping_path)
    trace = {
        "displayTimeUnit": "ns",
        "traceEvents": [
            {"name": "Region1005", "ph": "X", "ts": 0, "dur": 1},
            {"name": "MarkStamp1005", "ph": "X", "ts": 0, "dur": 0},
        ],
    }
    body = json.dumps(trace, separators=(",", ":")).encode("utf-8")
    padding = (8 - len(body) % 8) % 8
    body += b"\x00" * padding
    header = struct.Struct("<QBBBB").pack(len(body), 2, padding, 0x5A, 0x5A)
    bin_path = tmp_path / "visualize_data.bin"
    bin_path.write_bytes(header + body)

    mapping = patch_trace_names.load_mapping(mapping_path)
    stats = patch_trace_names.patch_bin(bin_path, mapping, tmp_path / "out.bin")
    raw = (tmp_path / "out.bin").read_bytes()
    content_size, typ, _, _, _ = struct.Struct("<QBBBB").unpack(raw[:12])
    patched = json.loads(raw[12 : 12 + content_size].rstrip(b"\x00").decode("utf-8"))

    assert typ == 2
    assert [e["name"] for e in patched["traceEvents"]] == ["Softmax_V", "MarkStamp1005"]
    assert stats["region"] == 1
    assert stats["sections"] == 1


def test_analyze_excludes_zero_duration_point_events() -> None:
    analyze_pipe_trace = _load("analyze_pipe_trace")

    assert not analyze_pipe_trace.is_manual_interval({"name": "QK_Matmul_M", "dur": 0})
    assert not analyze_pipe_trace.is_manual_interval({"name": "MarkStamp1001", "dur": 0})
    assert analyze_pipe_trace.is_manual_interval({"name": "QK_Matmul_M", "dur": 1})
