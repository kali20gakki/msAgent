#!/usr/bin/env python3
"""Aggregate Ascend kernel details and rank performance candidates.

Uses only the Python standard library. ``cube_utilization(%)`` and PMU pipe
ratios are retained as evidence, but never used as whole-device utilization or
as a standalone optimization decision.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


def _field(row: dict[str, str], *names: str) -> str | None:
    folded = {key.strip().lower(): value for key, value in row.items() if key}
    for name in names:
        value = folded.get(name.lower())
        if value is not None and value.strip():
            return value.strip()
    return None


def _number(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        result = float(value.strip().rstrip("%"))
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        sample = handle.read(8192)
        handle.seek(0)
        # kernel_details exports are comma-delimited; semicolons commonly occur
        # inside shape and dtype fields and must never become the delimiter.
        header = sample.splitlines()[0] if sample.splitlines() else ""
        if "," in header:
            dialect = csv.excel
        else:
            try:
                dialect = csv.Sniffer().sniff(sample, delimiters="\t;")
            except csv.Error:
                dialect = csv.excel
        return list(csv.DictReader(handle, dialect=dialect))


def analyze(path: Path, *, min_duration_us: float, min_calls: int,
            short_kernel_us: float, bound_ratio: float) -> dict[str, Any]:
    groups: dict[tuple[str, ...], dict[str, Any]] = defaultdict(
        lambda: {"count": 0, "duration_us": 0.0, "wait_us": 0.0,
                 "cube_values": [], "pmu": defaultdict(list), "shapes": "", "dtypes": "", "core": ""}
    )
    rows = _read_rows(path)
    skipped = 0
    total_duration = 0.0
    for row in rows:
        duration = _number(_field(row, "Duration(us)", "Duration (us)", "Duration"))
        if duration is None or duration < 0:
            skipped += 1
            continue
        name = _field(row, "Name", "Kernel Name", "Operator Name") or "<unknown>"
        core = _field(row, "Accelerator Core", "Core") or "<unknown>"
        shapes = _field(row, "Input Shapes", "Input Shape") or ""
        dtypes = _field(row, "Input Data Types", "Input DataType") or ""
        key = (name, core, shapes, dtypes)
        group = groups[key]
        group["count"] += 1
        group["duration_us"] += duration
        group["wait_us"] += _number(_field(row, "Wait Time(us)", "Wait Time (us)", "Wait Time")) or 0.0
        group["shapes"] = shapes
        group["dtypes"] = dtypes
        group["core"] = core
        total_duration += duration

        cube = _number(_field(row, "cube_utilization(%)", "cube_utilization_pct", "Cube Utilization(%)"))
        if cube is not None:
            group["cube_values"].append(cube)
        for metric in (
            "aic_mac_ratio", "aic_scalar_ratio", "aic_mte1_ratio", "aic_mte2_ratio",
            "aic_fixpipe_ratio", "aiv_vec_ratio", "aiv_scalar_ratio", "aiv_mte2_ratio", "aiv_mte3_ratio",
        ):
            value = _number(_field(row, metric))
            if value is not None:
                group["pmu"][metric].append(value)

    results = []
    for (name, core, shapes, dtypes), group in groups.items():
        cube_values = group["cube_values"]
        cube_mean = sum(cube_values) / len(cube_values) if cube_values else None
        pmu_mean = {key: sum(values) / len(values) for key, values in group["pmu"].items() if values}
        non_scalar = [value for key, values in group["pmu"].items()
                      if "scalar" not in key for value in values]
        top_non_scalar = max(non_scalar, default=0.0)
        mean_duration = group["duration_us"] / group["count"]
        short_kernel = mean_duration <= short_kernel_us and group["count"] >= min_calls
        long_unbound = group["duration_us"] >= min_duration_us and top_non_scalar < bound_ratio
        if short_kernel:
            status = "repeated_short_kernel_candidate"
            reason = "调用次数多且单次耗时短，需复核 launch、等待、依赖和序列融合开销"
        elif long_unbound:
            status = "pipeline_balance_candidate"
            reason = "累计耗时达到门槛但非 scalar 流水线未形成高占用 bound，需结合 shape、数据搬运和序列复核"
        else:
            status = "not_flagged"
            reason = "未达到重复短 kernel 或非 scalar 流水线平衡复核条件"
        results.append({
            "kernel_name": name,
            "accelerator_core": core,
            "input_shapes": shapes,
            "input_dtypes": dtypes,
            "calls": group["count"],
            "total_duration_us": round(group["duration_us"], 3),
            "duration_share_pct": round(group["duration_us"] / total_duration * 100, 3) if total_duration else 0,
            "mean_duration_us": round(group["duration_us"] / group["count"], 3),
            "total_wait_time_us": round(group["wait_us"], 3),
            "mean_cube_utilization_pct": round(cube_mean, 3) if cube_mean is not None else None,
            "mean_pmu_pipe_ratios": {key: round(value, 6) for key, value in sorted(pmu_mean.items())},
            "top_non_scalar_pmu_ratio": round(top_non_scalar, 6),
            "status": status,
            "reason": reason,
        })
    results.sort(key=lambda item: (item["status"] != "not_flagged", item["total_duration_us"]), reverse=True)
    return {
        "schema_version": "npu-kernel-utilization-analysis/1",
        "source": str(path),
        "row_count": len(rows),
        "valid_row_count": len(rows) - skipped,
        "skipped_row_count": skipped,
        "total_kernel_duration_us": round(total_duration, 3),
        "thresholds": {"minimum_group_duration_us": min_duration_us, "minimum_calls": min_calls,
                       "short_kernel_us": short_kernel_us, "bound_ratio": bound_ratio},
        "interpretation": "Candidates are heuristic. cube_utilization(%) and PMU pipe ratios are evidence only; pipe ratios are active-time fractions, not device-wide utilization or causal proof.",
        "kernels": results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="path to kernel_details.csv")
    parser.add_argument("--min-duration-us", type=float, default=50.0, help="minimum cumulative duration before flagging")
    parser.add_argument("--min-calls", type=int, default=2, help="minimum calls for repeated short-kernel candidates")
    parser.add_argument("--short-kernel-us", type=float, default=50.0, help="mean duration threshold for short-kernel candidates")
    parser.add_argument("--bound-ratio", type=float, default=0.8, help="non-scalar PMU ratio used only for balance evidence")
    parser.add_argument("--output", type=Path, help="write JSON report to this path (default: stdout)")
    args = parser.parse_args(argv)
    if not args.csv.is_file():
        parser.error(f"CSV not found: {args.csv}")
    if args.min_duration_us < 0 or args.min_calls < 1 or args.short_kernel_us < 0 or args.bound_ratio < 0 or args.bound_ratio > 1:
        parser.error("thresholds are invalid")
    report = analyze(args.csv, min_duration_us=args.min_duration_us,
                     min_calls=args.min_calls, short_kernel_us=args.short_kernel_us,
                     bound_ratio=args.bound_ratio)
    output = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(output + "\n", encoding="utf-8")
    else:
        print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
