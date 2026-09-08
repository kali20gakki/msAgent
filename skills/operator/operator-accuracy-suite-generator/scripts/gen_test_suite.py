#!/usr/bin/env python3
"""按算子类型的维度矩阵生成组合精度测试套。

补齐仓内缺失的 combinatorial 测试用例生成能力。笛卡尔积展开维度组合，
超 --max-cases 时降级为边界 + 代表值采样。必含异常位型用例（语义变更类强制）。

用法:
  # 生成 FA 组合测试套
  python3 scripts/gen_test_suite.py \\
      --op-type flash_attention \\
      --dtypes fp16,bf16 \\
      --shapes "seq_len=128,1024,8192;heads=8,32;groups=1,16;head_dim=64,128" \\
      --attrs "causal=true,false;mask=true,false" \\
      --max-cases 60 \\
      --output test_suite.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_DIMENSIONS = {
    "flash_attention": {
        "dtypes": ["fp16", "bf16"],
        "batch": [1, 8],
        "heads": [8, 32],
        "seq_len": [128, 1024, 8192],
        "head_dim": [64, 128],
        "groups": [1, 16],
        "causal": [True, False],
        "mask": [False, True],
    },
    "matmul": {
        "dtypes": ["fp16", "bf16", "fp32"],
        "M": [1, 64, 4096],
        "N": [64, 1024, 8192],
        "K": [64, 1024, 16384],
        "transpose_a": [False, True],
        "transpose_b": [False, True],
    },
    "rms_norm": {
        "dtypes": ["fp16", "bf16"],
        "D": [64, 1024, 8192],
        "batch": [1, 8],
        "seq": [1, 128],
        "epsilon": [1e-6, 1e-5],
        "zero_input": [False, True],
    },
    "rope": {
        "dtypes": ["fp16", "bf16"],
        "seq_len": [128, 1024, 8192],
        "head_dim": [64, 128],
        "rotate_half": [True, False],
    },
    "moe": {
        "dtypes": ["fp16", "bf16"],
        "num_experts": [8, 64],
        "top_k": [1, 2, 8],
        "seq_len": [128, 1024],
        "expert_capacity": [0, 128],
    },
}

ABNORMAL_BITTYPES = [
    {"name": "nan", "construct": "input 包含 NaN 元素", "audit": "校验链是否全一致即 pass"},
    {"name": "inf", "construct": "input 包含 ±Inf", "audit": "数值转换是否销毁 Inf"},
    {"name": "zero", "construct": "input 全 0", "audit": "归约除零保护"},
    {"name": "maxval", "construct": "input 填 dtype 最大值", "audit": "上溢保护"},
]


def parse_kv_dimension(s: str) -> dict:
    """解析 'k=v1,v2;k2=v3' 为 {'k': [v1, v2], 'k2': [v3]}"""
    if not s:
        return {}
    result = {}
    for part in s.split(";"):
        if "=" in part:
            k, vs = part.split("=", 1)
            vals = []
            for v in vs.split(","):
                v = v.strip()
                if v.lower() in ("true", "false"):
                    vals.append(v.lower() == "true")
                else:
                    try:
                        vals.append(float(v) if "." in v or "e" in v.lower() else int(v))
                    except ValueError:
                        vals.append(v)
            result[k.strip()] = vals
    return result


def sample_dimensions(dims: dict, max_cases: int) -> list[dict]:
    """笛卡尔积展开；超 max_cases 时每维取 [首, 中, 尾] 降采样。"""
    keys = list(dims.keys())
    value_lists = [dims[k] for k in keys]
    total = 1
    for vs in value_lists:
        total *= len(vs)
    if total <= max_cases:
        combos = list(itertools.product(*value_lists))
    else:
        reduced = []
        for vs in value_lists:
            if len(vs) <= 3:
                reduced.append(vs)
            else:
                reduced.append([vs[0], vs[len(vs) // 2], vs[-1]])
        combos = list(itertools.product(*reduced))
        if len(combos) > max_cases:
            step = max(1, len(combos) // max_cases)
            combos = combos[::step][:max_cases]
    return [dict(zip(keys, c)) for c in combos]


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate combinatorial accuracy test suite")
    parser.add_argument("--op-type", required=True, choices=sorted(DEFAULT_DIMENSIONS.keys()),
                        help="算子类型（决定默认维度矩阵）")
    parser.add_argument("--dtypes", default=None, help="覆盖 dtype 列表，逗号分隔")
    parser.add_argument("--shapes", default="", help="覆盖 shape 维度，格式 k=v1,v2;k2=v3")
    parser.add_argument("--attrs", default="", help="属性维度，格式 causal=true,false;mask=true,false")
    parser.add_argument("--max-cases", type=int, default=60, help="用例上限")
    parser.add_argument("--abnormal", action="store_true", default=True, help="附加异常位型用例（默认开）")
    parser.add_argument("--no-abnormal", dest="abnormal", action="store_false")
    parser.add_argument("--output", required=True, help="输出 JSON 路径")
    args = parser.parse_args()

    dims = dict(DEFAULT_DIMENSIONS[args.op_type])
    if args.dtypes:
        dims["dtypes"] = [d.strip() for d in args.dtypes.split(",")]
    dims.update(parse_kv_dimension(args.shapes))
    dims.update(parse_kv_dimension(args.attrs))

    cases = sample_dimensions(dims, args.max_cases)

    suite = {
        "op_type": args.op_type,
        "dimensions": {k: [str(v) if isinstance(v, bool) else v for v in vs] for k, vs in dims.items()},
        "case_count": len(cases),
        "abnormal_cases": ABNORMAL_BITTYPES if args.abnormal else [],
        "cases": cases,
        "generated_at": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
    }

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(suite, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    print(f"Test suite saved: {out} ({len(cases)} cases, "
          f"{len(suite['abnormal_cases'])} abnormal)")
    print(f"  dimensions: {', '.join(dims.keys())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
