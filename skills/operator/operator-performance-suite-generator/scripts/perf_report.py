#!/usr/bin/env python3
"""汇总性能测试套结果，生成性能地图报告 markdown。

读 perf_grid + 逐 shape 的 result JSON + bound 分类，按 bound 区域分组，
输出 shape×bound 矩阵 + Roofline 描述 + 前后对比（如有 optimized 数据）。

用法:
  python3 scripts/perf_report.py \\
      --grid perf_grid.json \\
      --results-dir results/ \\
      --bound-classification bound_classification.json \\
      --op matmul \\
      --output perf_map.md
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path


def load_results(results_dir: str) -> dict:
    d = Path(results_dir)
    out = {}
    for f in d.glob("shape_*.json"):
        try:
            out[f.stem] = json.loads(f.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            pass
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate performance map report")
    parser.add_argument("--grid", required=True, help="perf_grid.json")
    parser.add_argument("--results-dir", required=True, help="逐 shape 结果目录")
    parser.add_argument("--bound-classification", default=None, help="bound_analyzer 分类 JSON")
    parser.add_argument("--optimized-grid", default=None, help="优化后 perf_grid（前后对比时用）")
    parser.add_argument("--optimized-results-dir", default=None, help="优化后结果目录")
    parser.add_argument("--op", required=True, help="算子名")
    parser.add_argument("--output", required=True, help="报告 markdown 路径")
    args = parser.parse_args()

    grid = json.loads(Path(args.grid).read_text(encoding="utf-8"))
    cases = grid.get("cases", [])
    results = load_results(args.results_dir)

    bound_map = {}
    if args.bound_classification and Path(args.bound_classification).exists():
        bound_data = json.loads(Path(args.bound_classification).read_text(encoding="utf-8"))
        bound_map = bound_data.get("shapes", {}) if isinstance(bound_data, dict) else {}

    opt_results = load_results(args.optimized_results_dir) if args.optimized_results_dir else {}

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    region_groups = defaultdict(list)
    for c in cases:
        cid = c["case_id"]
        region = bound_map.get(cid, {}).get("bound", c.get("predicted_region", "?"))
        r = results.get(cid, {})
        region_groups[region].append((cid, c, r))

    lines = [
        f"# 算子 {args.op} 性能地图",
        f"",
        f"> 生成时间 {ts}",
        f"",
        f"## shape × bound 矩阵",
        f"| shape | dtype | kernel_avg_us | MFU | bound | 说明 |",
        f"|---|---|---|---|---|---|",
    ]
    for region in ["latency", "memory", "compute"]:
        for cid, c, r in region_groups.get(region, []):
            ku = r.get("kernel_avg_us", "N/A")
            mfu = r.get("mfu", "N/A")
            note = bound_map.get(cid, {}).get("note", c.get("predicted_note", ""))
            shape = c.get("shape", {})
            lines.append(f"| {shape} | {c.get('dtype', '?')} | {ku} | {mfu} | {region} | {note} |")
    lines.append("")

    lines.append(f"## Roofline 曲线")
    lines.append("横轴算力强度 [ops/byte]，纵轴实测 TFLOPS。")
    lines.append("")
    lines.append("| case_id | intensity | TFLOPS | region |")
    lines.append("|---|---|---|---|")
    for cid, c, r in sorted(region_groups.get("compute", []) + region_groups.get("memory", []) + region_groups.get("latency", [])):
        intensity = c.get("estimated_intensity", "N/A")
        tflops = r.get("tflops", "N/A")
        region = bound_map.get(cid, {}).get("bound", c.get("predicted_region", "?"))
        lines.append(f"| {cid} | {intensity} | {tflops} | {region} |")
    lines.append("")

    lines.append(f"## 关键发现")
    findings = []
    compute_cases = region_groups.get("compute", [])
    memory_cases = region_groups.get("memory", [])
    latency_cases = region_groups.get("latency", [])

    compute_mfus = [r.get("mfu") for _, _, r in compute_cases if r.get("mfu") is not None]
    if compute_mfus:
        max_mfu = max(compute_mfus)
        findings.append(f"compute-bound 区域最高 MFU {max_mfu}，距峰值差距见上方表格")
    if memory_cases:
        findings.append(f"memory-bound 区域 {len(memory_cases)} 个 shape，检查 MTE2 带宽是否达峰值")
    if latency_cases:
        findings.append(f"latency-bound 区域 {len(latency_cases)} 个 shape，launch 开销占比需单独评估")
    for f in findings:
        lines.append(f"- {f}")
    lines.append("")

    if opt_results:
        lines.append(f"## 前后对比")
        lines.append("| region | shape | baseline_us | optimized_us | speedup |")
        lines.append("|---|---|---|---|---|")
        for region in ["latency", "memory", "compute"]:
            for cid, c, r in region_groups.get(region, []):
                opt = opt_results.get(cid, {})
                b_us = r.get("kernel_avg_us")
                o_us = opt.get("kernel_avg_us")
                sp = f"{b_us / o_us:.2f}x" if b_us and o_us and o_us > 0 else "N/A"
                lines.append(f"| {region} | {c.get('shape', {})} | {b_us} | {o_us} | {sp} |")
        lines.append("")
        lines.append("噪声判定（参考 ops-performance-tuning）：±5% 内不算收益也不算劣化。")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Perf map saved: {out} ({len(results)} results, {len(region_groups)} regions)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
