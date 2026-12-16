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

"""Compare weights around the training-step offload/resume path.

The runtime hook (``UWC_STEP_CHAIN=1``) writes three snapshots per step:

``A_pre_offload``
    After the optimizer update, before the weights leave the device.
``A_offload``
    After the engine weights have been moved to CPU.
``B_resume``
    After the weights have been moved back to the device.

This script loads those snapshots and checks three invariants:

1. ``A_pre_offload == A_offload``: moving to CPU does not change values.
2. ``A_offload == B_resume``: moving back does not change values.
3. ``A_pre_offload == B_resume``: the full step-boundary chain is lossless.

Usage::

    python scripts/uwc_step_chain.py --dump-dir /path/to/uwc_dump --step 0

Exit codes: ``0`` pass, ``1`` numerical mismatch, ``2`` missing/partial data.
``--allow-missing`` turns a partial report into exit code 0.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SKILL_ROOT = Path(__file__).resolve().parent.parent
RUNTIME_DIR = SKILL_ROOT / "runtime"
if str(RUNTIME_DIR) not in sys.path:
    sys.path.insert(0, str(RUNTIME_DIR))

from uwc.comparator import compare_weight_dicts  # noqa: E402

POINTS = ("A_pre_offload", "A_offload", "B_resume")
PAIRS = (
    ("optimizer_to_offload", "A_pre_offload", "A_offload"),
    ("offload_to_resume", "A_offload", "B_resume"),
    ("optimizer_to_resume", "A_pre_offload", "B_resume"),
)


def _torch():
    import torch

    return torch


def _load_file(path: Path) -> dict:
    """Load one .pt/.safetensors snapshot as ``{name: tensor}``."""
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        payload = load_file(str(path), device="cpu")
        return dict(payload)

    torch = _torch()
    try:
        payload = torch.load(str(path), map_location="cpu", weights_only=True)
    except Exception:
        # Snapshots contain plain tensors, but legacy captures may contain
        # extra metadata. Only fall back for trusted local artifacts.
        payload = torch.load(str(path), map_location="cpu", weights_only=False)

    if isinstance(payload, dict):
        return {str(name): tensor for name, tensor in payload.items()}
    if isinstance(payload, (list, tuple)):
        return {str(name): tensor for name, tensor in payload}
    return {path.stem: payload}


def load_snapshot_dir(root: str | Path) -> tuple[dict, list[str]]:
    """Merge every snapshot file under ``root`` into one name -> tensor dict."""
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"snapshot directory not found: {root}")

    merged: dict = {}
    duplicates: list[str] = []
    files = sorted(root.glob("*.pt")) + sorted(root.glob("*.safetensors"))
    for path in files:
        payload = _load_file(path)
        for name, tensor in payload.items():
            if name in merged:
                duplicates.append(name)
                continue
            merged[name] = tensor
    return merged, duplicates


def _point_dir(dump_dir: Path) -> Path:
    return dump_dir / "stage6_step_chain"


def _load_point(dump_dir: Path, point: str, step: int) -> tuple[dict, list[str], list[str]]:
    point_dir = _point_dir(dump_dir)
    if not point_dir.is_dir():
        return {}, [], []
    files = sorted(point_dir.glob(f"{point}_step{step}_rank*.pt"))
    files += sorted(point_dir.glob(f"{point}_step{step}_rank*.safetensors"))
    if not files:
        return {}, [], []
    merged: dict = {}
    duplicates: list[str] = []
    for path in files:
        payload = _load_file(path)
        for name, tensor in payload.items():
            if name in merged:
                duplicates.append(name)
                continue
            merged[name] = tensor
    return merged, duplicates, [str(path) for path in files]


def _format_value(value) -> str:
    if isinstance(value, float):
        if value != value:  # NaN
            return "nan"
        return f"{value:.6g}"
    return str(value)


def analyze(
    dump_dir: str | Path,
    step: int = 0,
    atol: float = 1e-3,
    rtol: float = 0.0,
    exact: bool = False,
) -> dict:
    """Build a JSON-serialisable step-chain report."""
    dump_dir = Path(dump_dir)
    snapshots = {}
    missing = []
    duplicate_keys = {}
    source_files = {}
    for point in POINTS:
        tensors, duplicates, files = _load_point(dump_dir, point, step)
        snapshots[point] = tensors
        if duplicates:
            duplicate_keys[point] = sorted(set(duplicates))
        source_files[point] = files
        if not tensors:
            missing.append(point)

    comparisons = []
    for name, left, right in PAIRS:
        if not snapshots.get(left) or not snapshots.get(right):
            comparisons.append(
                {
                    "name": name,
                    "left": left,
                    "right": right,
                    "status": "missing",
                    "reason": "one or both snapshots are absent",
                }
            )
            continue
        result = compare_weight_dicts(
            snapshots[left],
            snapshots[right],
            atol=atol,
            rtol=rtol,
            exact=exact,
        )
        comparisons.append({"name": name, "left": left, "right": right, **result})

    failed = [item for item in comparisons if item["status"] == "fail"]
    checked = [item for item in comparisons if item["status"] != "missing"]
    if failed:
        overall = "fail"
    elif missing:
        overall = "partial"
    else:
        overall = "pass"

    return {
        "schema": "uwc-step-chain/v1",
        "dump_dir": str(dump_dir),
        "step": step,
        "points": list(POINTS),
        "missing_points": missing,
        "duplicate_keys": duplicate_keys,
        "source_files": source_files,
        "thresholds": {
            "exact": exact,
            "atol": atol,
            "rtol": rtol,
        },
        "comparisons": comparisons,
        "overall": {
            "status": overall,
            "checked_pairs": len(checked),
            "failed_pairs": len(failed),
            "missing_pairs": sum(1 for item in comparisons if item["status"] == "missing"),
        },
    }


def render_markdown(report: dict) -> str:
    lines = [
        "# 训练 step 间权重 offload/resume 检查",
        "",
        f"- dump: `{report['dump_dir']}`",
        f"- step: `{report['step']}`",
        f"- 总状态: **{report['overall']['status']}**",
        f"- 阈值: {report['thresholds']}",
        "",
        "| 比较 | 状态 | 比较 key 数 | 不一致 key 数 | 最大绝对误差 | 缺失 key |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for item in report["comparisons"]:
        if item["status"] == "missing":
            lines.append(f"| {item['name']} | missing | 0 | 0 | - | - |")
            continue
        lines.append(
            "| {name} | {status} | {compared} | {mismatched} | {max_abs} | {missing} |".format(
                name=item["name"],
                status=item["status"],
                compared=item.get("compared_keys", 0),
                mismatched=item.get("mismatched_keys", 0),
                max_abs=_format_value(item.get("max_abs_diff", 0.0)),
                missing=item.get("missing_count", 0) + item.get("extra_count", 0),
            )
        )

    if report["missing_points"]:
        lines += ["", "## 缺失快照", ""]
        lines += [f"- `{point}`" for point in report["missing_points"]]
    if report["duplicate_keys"]:
        lines += ["", "## 重复 key（保留第一份）", ""]
        for point, keys in report["duplicate_keys"].items():
            lines.append(f"- `{point}`: {len(keys)} 个，例如 `{keys[0]}`")

    lines += [
        "",
        "## 怎么读",
        "",
        "- `optimizer_to_offload` 失败：权重搬到 CPU 的过程中被改写，优先查 offload 拷贝/类型转换。",
        "- `offload_to_resume` 失败：权重搬回设备时被改写，优先查 resume 加载路径和缓冲区复用。",
        "- `optimizer_to_resume` 失败但前两项通过：单步搬运没问题，问题可能出在跨 step 的保存/恢复或覆盖写。",
        "- `partial`：至少一个采样点没采到，先看缺失快照和训练日志里的 `[UWC]` 警告。",
    ]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dump-dir", required=True, help="UWC dump root containing stage6_step_chain/")
    parser.add_argument("--step", type=int, default=0)
    parser.add_argument("--out", default=None, help="report JSON path (default: <dump>/stage6_step_chain/report.json)")
    parser.add_argument("--atol", type=float, default=1e-3)
    parser.add_argument("--rtol", type=float, default=0.0)
    parser.add_argument("--exact", action="store_true", help="require bitwise equality")
    parser.add_argument("--allow-missing", action="store_true", help="exit 0 when snapshots are missing")
    args = parser.parse_args(argv)

    try:
        report = analyze(args.dump_dir, step=args.step, atol=args.atol, rtol=args.rtol, exact=args.exact)
    except Exception as exc:
        print(f"ERROR: failed to load/analyze step-chain snapshots: {exc}", file=sys.stderr)
        return 2

    out = Path(args.out) if args.out else Path(args.dump_dir) / "stage6_step_chain" / "report.json"
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        markdown = out.with_suffix(".md")
        markdown.write_text(render_markdown(report), encoding="utf-8")
    except Exception as exc:
        print(f"ERROR: failed to write step-chain report: {exc}", file=sys.stderr)
        return 2

    print(f"report: {out}")
    print(f"markdown: {markdown}")
    print(f"status: {report['overall']['status']}")

    if report["overall"]["status"] == "pass":
        return 0
    if report["overall"]["status"] == "partial":
        return 0 if args.allow_missing else 2
    return 1


if __name__ == "__main__":
    sys.exit(main())
