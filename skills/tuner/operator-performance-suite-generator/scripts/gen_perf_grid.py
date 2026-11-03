#!/usr/bin/env python3
"""生成覆盖 compute/memory/latency-bound 三区域的性能 shape 网格。

补齐仓内缺失的"shape 网格生成"能力。确保每区域 ≥3 shape，超 --max-shapes 时降采样保留区域覆盖。
生成时估算每个 shape 的算力强度（ops/byte）并标注预期 bound 区域，便于 Roofline 拟合前预判。

用法:
  python3 scripts/gen_perf_grid.py \\
      --op-type matmul \\
      --dtypes fp16,bf16 \\
      --grid "M=1,64,4096,16384;N=1024,8192;K=64,1024,16384" \\
      --ensure-regions compute,memory,latency \\
      --max-shapes 40 \\
      --output perf_grid.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

DTYPE_BYTES = {"fp16": 2, "bf16": 2, "fp32": 4, "fp8": 1, "int8": 1}

REGION_DEFAULTS = {
    "matmul": {
        "latency": [{"M": 1, "N": 64, "K": 64}, {"M": 1, "N": 128, "K": 128}, {"M": 1, "N": 256, "K": 256}],
        "memory": [{"M": 1, "N": 8192, "K": 16384}, {"M": 8, "N": 8192, "K": 8192}, {"M": 64, "N": 8192, "K": 4096}],
        "compute": [{"M": 4096, "N": 8192, "K": 16384}, {"M": 8192, "N": 8192, "K": 16384}, {"M": 16384, "N": 8192, "K": 16384}],
    },
    "flash_attention": {
        "latency": [{"seq_len": 1, "heads": 8, "head_dim": 64, "groups": 1}, {"seq_len": 1, "heads": 32, "head_dim": 128, "groups": 16}],
        "memory": [{"seq_len": 128, "heads": 8, "head_dim": 64, "groups": 1}, {"seq_len": 256, "heads": 8, "head_dim": 128, "groups": 1}],
        "compute": [{"seq_len": 8192, "heads": 32, "head_dim": 128, "groups": 1}, {"seq_len": 8192, "heads": 64, "head_dim": 128, "groups": 16}, {"seq_len": 16384, "heads": 32, "head_dim": 256, "groups": 1}],
    },
    "rms_norm": {
        "latency": [{"D": 64, "batch": 1, "seq": 1}],
        "memory": [{"D": 8192, "batch": 1, "seq": 1}, {"D": 1024, "batch": 1, "seq": 8192}],
        "compute": [{"D": 4096, "batch": 8, "seq": 8192}],
    },
}


def parse_kv_grid(s: str) -> dict:
    if not s:
        return {}
    result = {}
    for part in s.split(";"):
        if "=" in part:
            k, vs = part.split("=", 1)
            vals = []
            for v in vs.split(","):
                v = v.strip()
                try:
                    vals.append(int(v))
                except ValueError:
                    vals.append(v)
            result[k.strip()] = vals
    return result


def estimate_intensity(shape: dict, op_type: str, dtype_bytes: int) -> float:
    """估算算力强度 ops/byte（粗略，用于预判 bound 区域）。"""
    if op_type == "matmul":
        M = shape.get("M", 1); N = shape.get("N", 1024); K = shape.get("K", 1024)
        flops = 2 * M * N * K
        bytes_moved = (M * K + K * N + M * N) * dtype_bytes
        return flops / max(bytes_moved, 1)
    if op_type == "flash_attention":
        S = shape.get("seq_len", 1024); H = shape.get("heads", 8); D = shape.get("head_dim", 64)
        flops = 4 * H * S * S * D * 2
        bytes_moved = (3 * H * S * D + H * S * D) * dtype_bytes
        return flops / max(bytes_moved, 1)
    if op_type == "rms_norm":
        D = shape.get("D", 1024); B = shape.get("batch", 1); S = shape.get("seq", 1)
        flops = 2 * B * S * D
        bytes_moved = 2 * B * S * D * dtype_bytes
        return flops / max(bytes_moved, 1)
    return 0.0


def predict_region(shape: dict, op_type: str, intensity: float) -> str:
    if intensity < 5:
        return "latency" if all(v <= 256 if isinstance(v, int) else True for v in shape.values()) else "memory"
    if intensity < 50:
        return "memory"
    return "compute"


def ensure_regions(grid_shapes: list[dict], op_type: str, dtypes: list[str]) -> list[dict]:
    """确保三区域都有 ≥3 shape；缺失则从 REGION_DEFAULTS 补。"""
    regions_present = {"latency": 0, "memory": 0, "compute": 0}
    for s in grid_shapes:
        regions_present[predict_region(s, op_type, estimate_intensity(s, op_type, 2))] += 1

    defaults = REGION_DEFAULTS.get(op_type, {})
    supplemented = []
    for region in ["latency", "memory", "compute"]:
        needed = max(0, 3 - regions_present[region])
        for default in defaults.get(region, [])[:needed]:
            entry = dict(default)
            entry["_region"] = region
            supplemented.append(entry)
    return supplemented + grid_shapes


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate performance shape grid covering 3 bound regions")
    parser.add_argument("--op-type", required=True, choices=sorted(REGION_DEFAULTS.keys()),
                        help="算子类型（决定默认区域 shape）")
    parser.add_argument("--dtypes", default="fp16,bf16", help="dtype 列表，逗号分隔")
    parser.add_argument("--grid", required=True, help="shape 维度，格式 M=1,64,4096;N=1024,8192;K=64,1024")
    parser.add_argument("--ensure-regions", default="compute,memory,latency", help="强制覆盖的区域")
    parser.add_argument("--max-shapes", type=int, default=40, help="shape 上限")
    parser.add_argument("--output", required=True, help="输出 JSON 路径")
    args = parser.parse_args()

    dims = parse_kv_grid(args.grid)
    dtypes = [d.strip() for d in args.dtypes.split(",")]
    keys = list(dims.keys())
    value_lists = [dims[k] for k in keys]
    combos = list(itertools.product(*value_lists))
    base_shapes = [dict(zip(keys, c)) for c in combos]

    all_shapes = ensure_regions(base_shapes, args.op_type, dtypes)

    if len(all_shapes) > args.max_shapes:
        step = max(1, len(all_shapes) // args.max_shapes)
        all_shapes = all_shapes[::step][:args.max_shapes]

    cases = []
    for dtype in dtypes:
        db = DTYPE_BYTES.get(dtype, 2)
        for i, shape in enumerate(all_shapes, 1):
            intensity = estimate_intensity(shape, args.op_type, db)
            region = shape.get("_region") or predict_region(shape, args.op_type, intensity)
            clean_shape = {k: v for k, v in shape.items() if k != "_region"}
            cases.append({
                "case_id": f"shape_{i:03d}_{dtype}",
                "shape": clean_shape,
                "dtype": dtype,
                "estimated_intensity": round(intensity, 2),
                "predicted_region": region,
            })

    grid = {
        "op_type": args.op_type,
        "dtypes": dtypes,
        "shape_count": len(cases),
        "cases": cases,
        "generated_at": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
    }

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(grid, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    region_counts = {"latency": 0, "memory": 0, "compute": 0}
    for c in cases:
        region_counts[c["predicted_region"]] += 1
    print(f"Perf grid saved: {out} ({len(cases)} cases)")
    print(f"  region coverage: latency={region_counts['latency']}, "
          f"memory={region_counts['memory']}, compute={region_counts['compute']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
