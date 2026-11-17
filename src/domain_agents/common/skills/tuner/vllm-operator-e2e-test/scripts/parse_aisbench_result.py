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
    max_e2el_ms                                                      (ms, stable_stage 置信度用)
    p90/p99_ttft_ms / p90/p99_tpot_ms / p90/p99_itl_ms               (ms)
    total_requests / failed_requests / success_requests
    benchmark_duration_ms                                            (统一归一到 ms)
    metric_stage / stable_confidence_ok                              (口径与置信度标记)

字段名/结构以 AISBench 实际落盘为准做过兼容（值可能带单位字符串、JSON 可能是
行列表或按 stage 分组——stage 优先取 stable，CSV 指标名容忍 "(ms)" 等单位
后缀），实现时若字段对不上请先核对一次真实结果文件再改。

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

# 阶段名词表：用于区分"指标 -> {阶段: 值}"与"阶段 -> {指标...}"两种转置形态。
# perf 口径取 stable 段（stable_stage 汇总器只统计并发达峰后的请求）。
STAGE_KEYS = ("stable", "total", "warmup", "all", "ramp", "rampup")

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


def clean_metric_name(s: str) -> str:
    """指标名归一：去掉括号内的单位/说明（如 'TTFT (ms)' -> 'ttft'），再压缩空白。"""
    s = re.sub(r"[（(【\[].*?[)）】\]]", "", str(s))
    return norm_key(s)


def parse_number(value) -> float | None:
    """从 '41.622 token/s' / '98409.4916 ms' / 8 / '8' 中提取数值。"""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", str(value))
    return float(m.group()) if m else None


def parse_duration_ms(value) -> float | None:
    """解析时长并统一归一到 ms：'41.62 s' -> 41620.0，'19897.85 ms' -> 19897.85。

    无单位时按 ms 处理（AISBench 表格默认毫秒口径）。"""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    s = str(value)
    v = parse_number(s)
    if v is None:
        return None
    low = s.lower()
    if "ms" not in low and re.search(r"\d\s*s\b", low):
        v *= 1000.0
    return v


def extract_common_metric(obj) -> tuple[dict, str | None]:
    """兼容四种落盘形态：行列表 / 指标→阶段 dict / 阶段→指标 dict / 扁平 dict。

    perf 口径是 stable_stage，故一律优先取 stable 段，无 stable 时才退化为
    "先到先得"。返回 (归一化键 -> 原始值, 实际采用的 stage)。

    **指标→阶段**是实测形态（stable_stage 汇总器）：
    ``{"Output Token Throughput": {"stable": "849.9827 token/s"}, ...}``——外层是
    指标名、内层是阶段。它与**阶段→指标**（``{"stable": {指标...}}``）恰好转置，
    若按后者解析会把阶段名当指标名，得到一份只含 "stable" 一个键的空结果。
    两者靠内层键是否全为阶段名区分。
    """
    flat: dict[str, str] = {}
    stage_used: str | None = None

    def absorb(d: dict, stage: str | None = None) -> None:
        nonlocal stage_used
        for k, v in d.items():
            if isinstance(v, (str, int, float)) and not isinstance(v, bool):
                flat.setdefault(clean_metric_name(k), v)
        if stage and stage_used is None:
            stage_used = stage

    if isinstance(obj, list):
        rows = [r for r in obj if isinstance(r, dict)]
        stable_rows = [r for r in rows if norm_key(str(r.get("Stage", ""))) == "stable"]
        for row in (stable_rows or rows):  # 优先 stable 段
            name = row.get("Common Metric") or row.get("Metric") or \
                row.get("Performance Parameters") or row.get("Parameter")
            value = row.get("Value")
            if name is not None and value is not None:
                flat.setdefault(clean_metric_name(name), value)
        if stable_rows:
            stage_used = "stable"
    elif isinstance(obj, dict):
        per_metric = {k: v for k, v in obj.items()
                      if isinstance(v, dict) and v
                      and all(norm_key(str(ik)) in STAGE_KEYS for ik in v)}
        if per_metric:  # 指标 -> {阶段: 值}
            for metric, by_stage in per_metric.items():
                stage = next((s for s in by_stage if norm_key(str(s)) == "stable"), None)
                if stage is None:
                    stage = next(iter(by_stage))
                value = by_stage[stage]
                if isinstance(value, (str, int, float)) and not isinstance(value, bool):
                    flat.setdefault(clean_metric_name(metric), value)
                if stage_used is None:
                    stage_used = norm_key(str(stage))
            # 同层的非嵌套标量一并收入
            absorb({k: v for k, v in obj.items() if not isinstance(v, dict)})
        else:
            stage_dicts = {k: v for k, v in obj.items() if isinstance(v, dict)}
            if stage_dicts:  # 阶段 -> {指标...}
                chosen_key = next(
                    (k for k in stage_dicts if norm_key(str(k)) == "stable"), None
                )
                for k, v in ([(chosen_key, stage_dicts[chosen_key])] if chosen_key
                             else list(stage_dicts.items())):
                    absorb(v, stage=str(k))
            else:
                absorb(obj)  # 扁平 dict
    return flat, stage_used


def parse_perf_json(path: Path) -> dict:
    obj = json.loads(path.read_text(encoding="utf-8"))
    flat, stage = extract_common_metric(obj)
    out: dict = {}
    for canon, aliases in COMMON_METRIC_KEYS.items():
        for alias in aliases:
            if alias in flat:
                value = flat[alias]
                # 时长统一归一到 ms（落盘可能给 '41.62 s' 或 '19897 ms'）
                out[canon] = parse_duration_ms(value) if canon == "benchmark_duration_ms" \
                    else parse_number(value)
                break
    if stage:
        out["metric_stage"] = stage
    return out


def parse_perf_csv(path: Path) -> tuple[dict, list[str]]:
    """CSV = 逐请求性能分布表：首列指标名，列为 Average/Min/Max/Median/P75/P90/P99/N。

    返回 (归一化指标, warnings)。指标名容忍 '(ms)' 等单位后缀；E2EL 额外提取 Max
    （stable_stage 置信度：max E2EL < Benchmark Duration / 3）。"""
    out: dict = {}
    csv_warnings: list[str] = []
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv_mod.reader(f))
    header_idx = None
    for i, row in enumerate(rows):
        normed = [norm_key(c) for c in row]
        if "average" in normed or "median" in normed:
            header_idx = i
            break
    if header_idx is None:
        csv_warnings.append(f"CSV 未找到 Average/Median 表头行，逐请求分布全部缺失: {path}")
        return out, csv_warnings
    header = [norm_key(c) for c in rows[header_idx]]

    def col(name: str) -> int | None:
        return header.index(name) if name in header else None

    stat_cols = {stat: col(stat) for stat in ("average", "median", "p90", "p99", "max")}
    # N = 该指标在稳态窗口内的样本数。stable_stage 只统计在飞并发维持在
    # max_concurrency 附近的那段请求，故 N 远小于总请求数是正常的；但 N 过小时
    # 中位数由个别请求主导，失去统计意义，故一并提取供上层判定可信度。
    n_col = col("n")
    data_rows = 0
    for row in rows[header_idx + 1:]:
        if not row:
            continue
        data_rows += 1
        metric = clean_metric_name(row[0])
        if metric not in CSV_METRICS:
            continue
        if n_col is not None and n_col < len(row):
            sample_n = parse_number(row[n_col])
            if sample_n is not None:
                # 各指标的 N 同源（同一稳态窗口），取其一即可
                out.setdefault("stable_sample_count", int(sample_n))
        is_per_req_thr = metric == "outputtokenthroughput"
        suffix = "" if is_per_req_thr else "_ms"
        key = f"{{stat}}_{CSV_METRICS[metric]}{suffix}"
        for stat, idx in stat_cols.items():
            if idx is None or idx >= len(row):
                continue
            if stat == "max" and metric != "e2el":
                continue  # Max 列只提取 E2EL（stable_stage 置信度核算用）
            val = parse_number(row[idx])
            if val is not None:
                out[key.format(stat=stat)] = val
    if data_rows and not any(k.startswith(("mean_", "median_", "p90_", "p99_", "max_"))
                             for k in out):
        csv_warnings.append(
            f"CSV 有 {data_rows} 行数据但未命中任何已知指标行（TTFT/TPOT/ITL/E2EL/"
            "OutputTokenThroughput）；请核对 CSV 首列指标名格式（可先人工查看 "
            f"{path}），延迟指标将全部缺失")
    # 归一化命名：average_* -> mean_*（与规范 schema 对齐）
    for name in list(out):
        if name.startswith("average_"):
            out[name.replace("average_", "mean_", 1)] = out.pop(name)
    return out, csv_warnings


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
        csv_metrics, csv_warnings = parse_perf_csv(csvs[0])
        result.update(csv_metrics)
        warnings.extend(csv_warnings)
    else:
        warnings.append("未找到逐请求 CSV，TTFT/TPOT/ITL 分布指标缺失")

    if result.get("failed_requests"):
        warnings.append(f"存在 {result['failed_requests']} 个失败请求，性能数字置信度受损，"
                        "先排查失败原因再采信")
    if result.get("total_requests") is not None and result.get("success_requests") is not None:
        if result["success_requests"] < result["total_requests"]:
            warnings.append("success < total：stable_stage 可能未达稳态或有请求失败")

    # stable_stage 置信度：最大单请求 E2EL < Benchmark Duration / 3（e2e-perf-benchmark.md §3.1）
    if result.get("max_e2el_ms") is not None and result.get("benchmark_duration_ms"):
        ok = result["max_e2el_ms"] < result["benchmark_duration_ms"] / 3
        result["stable_confidence_ok"] = ok
        if not ok:
            warnings.append(
                f"max E2EL {result['max_e2el_ms']} ms >= Benchmark Duration "
                f"{result['benchmark_duration_ms']} ms / 3：吞吐数据置信度不足，"
                "加大 num_prompts/batch_size 复跑（或改用 pressure 模式）")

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
