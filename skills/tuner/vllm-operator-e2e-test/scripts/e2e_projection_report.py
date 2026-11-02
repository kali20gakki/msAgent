#!/usr/bin/env python3
"""生成端到端调优投射报告：算子级 speedup × 服务级吞吐/MFU 变化。

读 baseline 和 optimized 两份结果 JSON，汇总四级证据（算子级 / 单算子精度 / E2E 精度 / E2E 性能），
产出 markdown 投射报告。不夸大收益，明确标注"非完全线性投射"的原因。

用法:
  python3 scripts/e2e_projection_report.py \\
      --op matmul \\
      --operator-baseline operator_tuning/baseline/baseline_board_*.json \\
      --operator-optimized operator_tuning/round-01/optimized_board_*.json \\
      --unit-accuracy unit_accuracy/verify.json \\
      --e2e-accuracy e2e_accuracy/golden_compare.json \\
      --e2e-perf-baseline e2e_perf/baseline/perf_normalized.json \\
      --e2e-perf-optimized e2e_perf/optimized/perf_normalized.json \\
      --output e2e_artifacts/matmul/projection_report.md

perf JSON 来自 parse_aisbench_result.py（AISBench 结果归一化）；
e2e accuracy JSON 来自 compare_aisbench_predictions.py（golden 底座法对比）。

性能达标判定（默认口径，见 e2e-perf-benchmark.md §6.1）：TTFT 有效性硬门
（两侧 mean TTFT <= --ttft-limit-ms，默认 20）+ 吞吐或 TPOT 任一改善超出
--noise-band-pct（默认 5%）；劣化超出噪声带判 regress（性能回归，按回滚处理），
golden 底座法疑似回归（低于下沿）须加采样复测，不得据此单次回滚。
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path


def load_json(path: str) -> dict:
    p = Path(path)
    if not p.exists():
        print(f"[WARN] 未找到 {path}，该级证据标记为缺失", file=sys.stderr)
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def safe_get(d: dict, *keys, default=None):
    """按顺序取第一个非 None 的键（fallback 语义，非嵌套查找）。"""
    for k in keys:
        if isinstance(d, dict):
            v = d.get(k)
            if v is not None:
                return v
    return default


def pct_change(before, after):
    if before is None or after is None or before == 0:
        return None
    return (after - before) / before * 100.0


def speedup(before, after):
    if before is None or after is None or after == 0:
        return None
    return before / after


def fmt_pct(v, unit="%", higher_better=True):
    if v is None:
        return "N/A"
    sign = "+" if v >= 0 else ""
    tag = "" if higher_better else ""
    return f"{sign}{v:.1f}{unit}{tag}"


def fmt_x(v, higher_better=True):
    if v is None:
        return "N/A"
    return f"{v:.2f}x"


def judge_perf(thr_pct, tpot_pct, ttft_b, ttft_o, ttft_limit, band):
    """按默认口径判定 E2E 性能达标（e2e-perf-benchmark.md §6.1）。

    返回 (verdict, reasons)，verdict ∈ pass / fail / invalid_baseline /
    regress / noise / unknown：
    - TTFT 有效性硬门：两侧 mean TTFT 均须 <= ttft_limit；baseline 超限 =>
      该轮基准无效；optimized 超限 => 判否（红线）。
    - 达标（满足其一）：吞吐 +>band% 或 TPOT ->band%。
    - 劣化（任一超出带宽的反向变化）：吞吐 <-band% 或 TPOT +>band% => regress
      （性能回归，不宣称收益，按回滚处理）。
    - 其余（均在带内或数据缺失）=> noise / unknown。
    """
    if ttft_b is None or ttft_o is None:
        return "unknown", ["缺少 mean TTFT，TTFT 有效性硬门无法判定"]
    if ttft_b > ttft_limit:
        return "invalid_baseline", [
            f"baseline mean TTFT {ttft_b} ms > 硬门 {ttft_limit:g} ms，该轮基准无效"
            "（先排查环境/口径：服务过载、输入长度、batch_size、stable_stage 置信度）"]
    if ttft_o > ttft_limit:
        return "fail", [
            f"optimized mean TTFT {ttft_o} ms > 硬门 {ttft_limit:g} ms（红线），判不达标"]
    reasons = []
    if thr_pct is not None and thr_pct > band:
        reasons.append(f"吞吐 {fmt_pct(thr_pct)} > +{band:g}% 噪声带")
    if tpot_pct is not None and tpot_pct < -band:
        reasons.append(f"TPOT {fmt_pct(tpot_pct)} < -{band:g}% 噪声带")
    if reasons:
        return "pass", reasons
    regress = []
    if thr_pct is not None and thr_pct < -band:
        regress.append(f"吞吐 {fmt_pct(thr_pct)} < -{band:g}%（劣化超出噪声带）")
    if tpot_pct is not None and tpot_pct > band:
        regress.append(f"TPOT {fmt_pct(tpot_pct)} > +{band:g}%（劣化超出噪声带）")
    if regress:
        return "regress", regress
    if thr_pct is None and tpot_pct is None:
        return "unknown", ["缺少 throughput/TPOT 数据，无法判定"]
    return "noise", [
        f"吞吐/TPOT 变化均未超出 ±{band:g}% 噪声带，不宣称收益也不判劣化"
        "（prefill-only 的 TTFT 改善不判达标，仅如实记录）"]


def interpret_pass(passed, total=None, failed=None):
    """把 passed 字段的多种真实形态归一为 pass/fail/未知。

    接受：bool、"pass"/"fail"、数字（计数，需配 total 或 failed 才可判定）。
    返回 (判定字符串, 展示文本)。
    """
    if passed is None:
        return None, "未知"
    if isinstance(passed, bool):
        return ("pass" if passed else "fail"), ("pass" if passed else "fail")
    if isinstance(passed, str):
        low = passed.strip().lower()
        if low in ("pass", "passed", "true", "ok"):
            return "pass", passed
        if low in ("fail", "failed", "false"):
            return "fail", passed
        return None, passed
    if isinstance(passed, (int, float)):
        if total is not None and total:
            verdict = "pass" if passed >= total else "fail"
            return verdict, f"{passed}/{total} [{verdict}]"
        if failed is not None:
            verdict = "pass" if failed == 0 else "fail"
            return verdict, f"{passed} passed, {failed} failed [{verdict}]"
        return None, str(passed)
    return None, str(passed)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate E2E projection report")
    parser.add_argument("--op", required=True, help="算子名")
    parser.add_argument("--operator-baseline", required=True, help="算子级 baseline result JSON")
    parser.add_argument("--operator-optimized", required=True, help="算子级 optimized result JSON")
    parser.add_argument("--unit-accuracy", default=None, help="单算子级精度验证 JSON")
    parser.add_argument("--e2e-accuracy", default=None, help="E2E 精度验证 JSON")
    parser.add_argument("--e2e-perf-baseline", required=True,
                        help="E2E 性能 baseline JSON (parse_aisbench_result.py 归一化)")
    parser.add_argument("--e2e-perf-optimized", required=True,
                        help="E2E 性能 optimized JSON (parse_aisbench_result.py 归一化)")
    parser.add_argument("--op-mfu-baseline", default=None, help="算子 MFU baseline (可选)")
    parser.add_argument("--op-mfu-optimized", default=None, help="算子 MFU optimized (可选)")
    parser.add_argument("--ttft-limit-ms", type=float, default=20.0,
                        help="TTFT 有效性硬门（ms）：baseline 与 optimized mean TTFT 均须 <= 该值，默认 20")
    parser.add_argument("--noise-band-pct", type=float, default=5.0,
                        help="噪声带宽（%%）：吞吐/TPOT 改善超出该幅度才判达标，默认 5")
    parser.add_argument("--output", required=True, help="报告输出路径 (markdown)")
    args = parser.parse_args()

    op_b = load_json(args.operator_baseline)
    op_o = load_json(args.operator_optimized)
    unit = load_json(args.unit_accuracy) if args.unit_accuracy else {}
    e2e_acc = load_json(args.e2e_accuracy) if args.e2e_accuracy else {}
    perf_b = load_json(args.e2e_perf_baseline)
    perf_o = load_json(args.e2e_perf_optimized)
    mfu_b = load_json(args.op_mfu_baseline) if args.op_mfu_baseline else {}
    mfu_o = load_json(args.op_mfu_optimized) if args.op_mfu_optimized else {}

    op_time_b = safe_get(op_b, "kernel_avg_us")
    op_time_o = safe_get(op_o, "kernel_avg_us")
    op_prec_b = safe_get(op_b, "precision", default="?")
    op_prec_o = safe_get(op_o, "precision", default="?")
    op_speedup = speedup(op_time_b, op_time_o)

    unit_cosine = safe_get(unit, "cosine_similarity", "cosine")
    unit_mae = safe_get(unit, "max_diff", "max_abs_err", "mae")
    unit_verdict, unit_pass_disp = interpret_pass(
        safe_get(unit, "passed", "pass"),
        total=safe_get(unit, "total"),
        failed=safe_get(unit, "failed"))

    e2e_acc_match = safe_get(e2e_acc, "match_rate")
    e2e_acc_loss_diff = safe_get(e2e_acc, "loss_diff_pct")
    e2e_acc_note = safe_get(e2e_acc, "note")
    e2e_acc_verdict, e2e_acc_pass_disp = interpret_pass(
        safe_get(e2e_acc, "passed", "pass"),
        total=safe_get(e2e_acc, "total"),
        failed=safe_get(e2e_acc, "failed"))
    # match_rate / loss_diff 也能判定：一致率 100% 或 loss diff ≤1% 视为 pass（无显式 passed 时）
    if e2e_acc_verdict is None and e2e_acc:
        if e2e_acc_match is not None:
            e2e_acc_verdict = "pass" if e2e_acc_match >= 100.0 else (
                "fail" if e2e_acc_match < 99.0 else None)
        elif e2e_acc_loss_diff is not None:
            e2e_acc_verdict = "pass" if e2e_acc_loss_diff <= 1.0 else "fail"
        if e2e_acc_verdict is not None:
            e2e_acc_pass_disp = e2e_acc_verdict

    # AISBench perf 结果经 parse_aisbench_result.py 归一化后的规范字段（兼容旧
    # vllm bench 字段名）：output_throughput / total_token_throughput /
    # request_throughput / mean_ttft_ms / mean_tpot_ms / mean_itl_ms。
    # 键链补 median 变体与 throughput_median（结构口刀，11-02 判读注记三）：
    # 归一化件同时落 mean_*/median_* 两套延迟键（CSV 的 Average 与 Median 两
    # 列都提，件内以哪套为实面当以盘上原文为准）；汇总件（perf_summary /
    # baseline / round-N 一族）只有 throughput_median——人工补段指向中位面
    # 汇总件时吞吐也得读得到。规范键在前，变体只在规范键缺席时兜底，既有
    # 件面的读数不变
    thr_b = safe_get(perf_b, "output_throughput", "total_token_throughput",
                     "request_throughput", "throughput", "throughput_median")
    thr_o = safe_get(perf_o, "output_throughput", "total_token_throughput",
                     "request_throughput", "throughput", "throughput_median")
    ttft_b = safe_get(perf_b, "mean_ttft_ms", "median_ttft_ms", "mean_ttft")
    ttft_o = safe_get(perf_o, "mean_ttft_ms", "median_ttft_ms", "mean_ttft")
    tpot_b = safe_get(perf_b, "mean_tpot_ms", "median_tpot_ms", "mean_tpot")
    tpot_o = safe_get(perf_o, "mean_tpot_ms", "median_tpot_ms", "mean_tpot")
    itl_b = safe_get(perf_b, "mean_itl_ms", "median_itl_ms", "mean_itl")
    itl_o = safe_get(perf_o, "mean_itl_ms", "median_itl_ms", "mean_itl")
    thr_pct = pct_change(thr_b, thr_o)
    ttft_pct = pct_change(ttft_b, ttft_o)
    tpot_pct = pct_change(tpot_b, tpot_o)
    itl_pct = pct_change(itl_b, itl_o)

    # 性能达标判定（默认口径，见 e2e-perf-benchmark.md §6.1）
    band = args.noise_band_pct
    ttft_limit = args.ttft_limit_ms
    perf_verdict, perf_reasons = judge_perf(
        thr_pct=thr_pct, tpot_pct=tpot_pct,
        ttft_b=ttft_b, ttft_o=ttft_o,
        ttft_limit=ttft_limit, band=band)

    mfu_b_v = safe_get(mfu_b, "mfu")
    mfu_o_v = safe_get(mfu_o, "mfu")
    mfu_pct = pct_change(mfu_b_v, mfu_o_v)

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    lines = [
        f"# 端到端调优收益报告 — 算子 {args.op} vLLM 集成验证",
        f"",
        f"> 生成时间 {ts}。所有结论来自真实 vLLM 服务实测。",
        f"",
        f"## 算子级收益（来自 ops-performance-tuning）",
        f"- kernel_avg_us: {op_time_b} → {op_time_o}",
        f"- speedup: {fmt_x(op_speedup)}",
        f"- precision: baseline={op_prec_b}, optimized={op_prec_o}",
        f"",
        f"## 单算子级精度对齐（E2E 前置门禁）",
    ]
    if unit:
        lines += [
            f"- Cosine Similarity: {unit_cosine}",
            f"- MAE: {unit_mae}",
            f"- 判定: {unit_pass_disp}",
        ]
    else:
        lines.append("- [缺失] 未提供单算子级精度验证 JSON")
    lines.append("")

    lines += [f"## E2E 精度（服务级）"]
    if e2e_acc:
        if e2e_acc_match is not None:
            lines.append(f"- golden prompt 输出一致率: {e2e_acc_match}%")
        if e2e_acc_loss_diff is not None:
            lines.append(f"- loss diff: {e2e_acc_loss_diff}%（≤1% 阈值）")
        lines.append(f"- 判定: {e2e_acc_pass_disp}")
        if e2e_acc_note:
            lines.append(f"- note: {e2e_acc_note}")
    else:
        lines.append("- [缺失] 未提供 E2E 精度验证 JSON")
    lines.append("")

    lines += [f"## E2E 性能（AISBench 压测 + HTTP API profiler）"]
    lines += [
        f"- serving throughput: {thr_b} → {thr_o} tok/s ({fmt_pct(thr_pct)})",
        f"- mean TTFT: {ttft_b} → {ttft_o} ms ({fmt_pct(ttft_pct, higher_better=False)})",
        f"- mean TPOT: {tpot_b} → {tpot_o} ms ({fmt_pct(tpot_pct, higher_better=False)})",
        f"- mean ITL: {itl_b} → {itl_o} ms ({fmt_pct(itl_pct, higher_better=False)})",
    ]
    if mfu_b or mfu_o:
        lines.append(f"- 算子 MFU: {mfu_b_v} → {mfu_o_v} ({fmt_pct(mfu_pct)})")
    lines.append("")

    verdict_disp = {
        "pass": "pass",
        "fail": "fail（optimized mean TTFT 超硬门，红线）",
        "invalid_baseline": "基准无效（baseline mean TTFT 超硬门，须排查环境/口径后重跑）",
        "regress": "regress（吞吐/TPOT 劣化超出噪声带，性能回归）",
        "noise": "噪声带内（不宣称收益也不判劣化）",
        "unknown": "未知（数据缺失）",
    }
    lines += [f"### 性能达标判定（TTFT 硬门 {ttft_limit:g} ms + 吞吐/TPOT 任一超 ±{band:g}% 噪声带）",
              f"- 判定: {verdict_disp[perf_verdict]}"]
    lines += [f"  - {r}" for r in perf_reasons]
    lines.append("")

    lines += [f"## 投射结论"]
    parts = []
    if op_speedup is not None and thr_pct is not None:
        parts.append(f"算子 {fmt_x(op_speedup)} → 服务吞吐 {fmt_pct(thr_pct)}")
        if op_speedup > 1 and thr_pct < (op_speedup - 1) * 100 * 0.5:
            parts.append("非完全线性投射：算子收益被通信/调度/其他算子稀释（算子占总耗时占比不足）")
    else:
        parts.append("算子级或服务级数据缺失，无法计算投射")
    lines.append("- " + "；".join(parts))

    if e2e_acc_verdict == "fail":
        if e2e_acc_note and "低于底座下沿" in str(e2e_acc_note):
            # 底座法纪律：低于下沿不得单次判否，先加采样复测（控制面 Q 阶段口径）
            lines.append(f"- ⚠ 疑似精度回归（低于底座下沿）：先加采样轮次或扩大 prompt 集"
                         f"复测，仍稳定低于才判回归；复测定论前不得回滚也不得宣称收益")
        else:
            lines.append("- ⚠ 精度回归，性能收益不成立，须回滚")
    elif e2e_acc_verdict == "pass":
        lines.append("- 精度未回归")
    else:
        lines.append("- 精度判定：未知（缺少可判定的精度字段）")
    if perf_verdict == "pass":
        lines.append("- 性能达标（" + "；".join(perf_reasons) + "）")
    elif perf_verdict == "regress":
        lines.append("- 性能回归：" + "；".join(perf_reasons)
                     + "；不宣称收益（按回滚处理并记录）")
    elif perf_verdict == "noise":
        lines.append('- 性能收益未达判定线：吞吐/TPOT 均未超出噪声带，标注"算子收益未投射到服务级"')
    elif perf_verdict == "fail":
        lines.append("- 性能不达标：optimized mean TTFT 超硬门（红线）")
    elif perf_verdict == "invalid_baseline":
        lines.append("- 基准无效：baseline mean TTFT 超硬门，先排查环境/口径再重跑")
    else:
        lines.append("- 性能判定：未知（缺少 TTFT/吞吐/TPOT 数据）")
    lines.append("")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Projection report saved: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
