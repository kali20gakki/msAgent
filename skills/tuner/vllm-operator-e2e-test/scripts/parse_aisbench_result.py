#!/usr/bin/env python3
"""解析 AISBench perf 运行结果，归一化为 e2e_projection_report.py 直接可读的规范字段。

输入是一次 perf/pressure 运行的时间戳目录（命令输出中的
"Base path of result&log"，如 <work_dir>/20251106_103326），读取：

- performances/<abbr>/<ds>.json  端到端 Common Metric（吞吐类聚合指标）
- performances/<abbr>/<ds>.csv   逐请求性能分布（TTFT / TPOT / ITL 的
                                 Average / Median / P90 / P99）
- （<ds>_details.json / .h5 为完整打点明细，本脚本不消费）

输出规范字段 JSON（旧 vllm bench 字段名作规范 schema，报告脚本零改动消费）：

    output_throughput / request_throughput / total_token_throughput  (token/s, req/s)
    mean_ttft_ms / mean_tpot_ms / mean_itl_ms / mean_e2el_ms         (ms, 来自 CSV)
    p90/p99_ttft_ms / p90/p99_tpot_ms / p90/p99_itl_ms               (ms)
    total_requests / failed_requests / success_requests
    benchmark_duration_ms

字段名/结构以 AISBench 实际落盘为准做过兼容（值可能带单位字符串、JSON 可能是
行列表或按 stage 分组），实现时若字段对不上请先核对一次真实结果文件再改。

用法:
  python3 scripts/parse_aisbench_result.py \
      --run-dir <work_dir>/20251106_103326 \
      --output e2e_perf/baseline/perf_normalized.json
"""

from __future__ import annotations

import argparse
import csv as csv_mod
import json
import re
import sys
from pathlib import Path

# 规范字段 <- AISBench Common Metric 键（归一化比较：小写、去空格/下划线）
COMMON_METRIC_KEYS = {
    "output_throughput": ("outputtokenthroughput",),
    "request_throughput": ("requestthroughput",),
    "total_token_throughput": ("totaltokenthroughput",),
    "prefill_token_throughput": ("prefilltokenthroughput",),
    "total_requests": ("totalrequests",),
    "failed_requests": ("failedrequests",),
    "success_requests": ("successrequests",),
    "benchmark_duration_ms": ("benchmarkduration",),
}

# CSV 首列指标名 -> 输出前缀（数值统一按 ms/token/s 原样保留单位换算前的数值）
CSV_METRICS = {
    "ttft": "ttft",
    "tpot": "tpot",
    "itl": "itl",
    "e2el": "e2el",
    "outputtokenthroughput": "output_token_throughput_per_req",
}


def norm_key(s: str) -> str:
    return re.sub(r"[\s_]+", "", s).lower()


def parse_number(value) -> float | None:
    """从 '41.622 token/s' / '98409.4916 ms' / 8 / '8' 中提取数值。"""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", str(value))
    return float(m.group()) if m else None


def extract_common_metric(obj) -> dict:
    """兼容三种落盘形态：行列表 / 按 stage 分组 dict / 扁平 dict。
    返回归一化键 -> 原始值 的映射。"""
    flat: dict[str, str] = {}

    def absorb(d: dict) -> None:
        for k, v in d.items():
            if isinstance(v, (str, int, float)) and not isinstance(v, bool):
                flat.setdefault(norm_key(str(k)), v)

    if isinstance(obj, list):  # 行列表: [{"Common Metric": k, "Stage": s, "Value": v}, ...]
        for row in obj:
            if not isinstance(row, dict):
                continue
            name = row.get("Common Metric") or row.get("Metric") or \
                row.get("Performance Parameters") or row.get("Parameter")
            value = row.get("Value")
            if name is not None and value is not None:
                flat.setdefault(norm_key(str(name)), value)
    elif isinstance(obj, dict):
        absorbed = False
        for v in obj.values():  # 按 stage 分组: {"total": {...}, "stable": {...}}
            if isinstance(v, dict):
                absorb(v)
                absorbed = True
        if not absorbed:
            absorb(obj)  # 扁平 dict
    return flat


def parse_perf_json(path: Path) -> dict:
    obj = json.loads(path.read_text(encoding="utf-8"))
    flat = extract_common_metric(obj)
    out: dict = {}
    for canon, aliases in COMMON_METRIC_KEYS.items():
        for alias in aliases:
            if alias in flat:
                out[canon] = parse_number(flat[alias])
                break
    return out


def parse_perf_csv(path: Path) -> dict:
    """CSV = 逐请求性能分布表：首列指标名，列为 Average/Min/Max/Median/P75/P90/P99/N。"""
    out: dict = {}
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv_mod.reader(f))
    header_idx = None
    for i, row in enumerate(rows):
        normed = [norm_key(c) for c in row]
        if "average" in normed or "median" in normed:
            header_idx = i
            break
    if header_idx is None:
        return out
    header = [norm_key(c) for c in rows[header_idx]]

    def col(name: str) -> int | None:
        return header.index(name) if name in header else None

    stat_cols = {stat: col(stat) for stat in ("average", "median", "p90", "p99")}
    for row in rows[header_idx + 1:]:
        if not row:
            continue
        metric = norm_key(row[0])
        if metric not in CSV_METRICS:
            continue
        suffix = "" if metric == "outputtokenthroughput" else "_ms"
        key = f"{{stat}}_{CSV_METRICS[metric]}{suffix}"
        for stat, idx in stat_cols.items():
            if idx is not None and idx < len(row):
                val = parse_number(row[idx])
                if val is not None:
                    out[key.format(stat=stat)] = val
    # 归一化命名：average_* -> mean_*（与规范 schema 对齐）
    for name in list(out):
        if name.startswith("average_"):
            out[name.replace("average_", "mean_", 1)] = out.pop(name)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Normalize AISBench perf results")
    parser.add_argument("--run-dir", required=True,
                        help="单次运行的时间戳目录（ais_bench 输出的 'Base path of result&log'）")
    parser.add_argument("--output", default=None,
                        help="归一化 JSON 落盘路径（默认 <run_dir>/perf_normalized.json）")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    if not run_dir.is_dir():
        print(f"[ERROR] 运行目录不存在: {run_dir}", file=sys.stderr)
        return 1

    perf_root = run_dir / "performances"
    if not perf_root.is_dir():
        # 常见误用：把 work_dir 根目录传进来（其下是多个时间戳目录）
        candidates = sorted(p for p in run_dir.iterdir() if p.is_dir() and (p / "performances").is_dir())
        if candidates:
            print(f"[ERROR] {run_dir} 是输出根目录而非单次运行目录；请传具体时间戳目录，候选：",
                  file=sys.stderr)
            for c in candidates:
                print(f"  {c}", file=sys.stderr)
        else:
            print(f"[ERROR] {run_dir} 下找不到 performances/ 目录（这不是 perf 模式运行产物）",
                  file=sys.stderr)
        return 1

    # Common Metric JSON：排除 _details.json（完整打点明细）与 *_plot*
    jsons = sorted(p for p in perf_root.glob("*/*.json")
                   if not p.name.endswith("_details.json"))
    csvs = sorted(perf_root.glob("*/*.csv"))
    if not jsons and not csvs:
        print(f"[ERROR] {perf_root} 下没有可解析的 *.json / *.csv 结果文件", file=sys.stderr)
        return 1

    result: dict = {"source": "ais_bench", "run_dir": str(run_dir)}
    warnings = []

    if jsons:
        if len(jsons) > 1:
            warnings.append(f"发现 {len(jsons)} 个 Common Metric JSON，取第一个: {jsons[0]}")
        result["perf_json"] = str(jsons[0])
        result.update(parse_perf_json(jsons[0]))
    else:
        warnings.append("未找到 Common Metric JSON，吞吐类聚合指标缺失")

    if csvs:
        if len(csvs) > 1:
            warnings.append(f"发现 {len(csvs)} 个逐请求 CSV，取第一个: {csvs[0]}")
        result["perf_csv"] = str(csvs[0])
        result.update(parse_perf_csv(csvs[0]))
    else:
        warnings.append("未找到逐请求 CSV，TTFT/TPOT/ITL 分布指标缺失")

    if result.get("failed_requests"):
        warnings.append(f"存在 {result['failed_requests']} 个失败请求，性能数字置信度受损，"
                        "先排查失败原因再采信")
    if result.get("total_requests") is not None and result.get("success_requests") is not None:
        if result["success_requests"] < result["total_requests"]:
            warnings.append("success < total：stable_stage 可能未达稳态或有请求失败")

    result["warnings"] = warnings
    for w in warnings:
        print(f"[WARN] {w}", file=sys.stderr)

    out_path = Path(args.output) if args.output else run_dir / "perf_normalized.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8")
    print(f"Normalized perf result saved: {out_path}")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
