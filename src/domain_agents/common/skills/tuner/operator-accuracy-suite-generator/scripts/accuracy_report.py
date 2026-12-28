#!/usr/bin/env python3
"""汇总精度测试套结果，生成覆盖报告 markdown。

读 execution_plan.json + 各 case 结果 JSON，按 dtype/shape/attr 维度统计覆盖与 pass/fail，
输出 bad case 清单和校验链审计结论。

用法:
  python3 scripts/accuracy_report.py \\
      --plan results/execution_plan.json \\
      --results-dir results/ \\
      --suite test_suite.json \\
      --audit audit.md \\
      --output report.md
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
    for f in d.glob("case_*.json"):
        try:
            out[f.stem] = json.loads(f.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            pass
    for f in d.glob("abnormal_*.json"):
        try:
            out[f.stem] = json.loads(f.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            pass
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate accuracy coverage report")
    parser.add_argument("--plan", required=True, help="run_accuracy_suite 生成的 execution_plan.json")
    parser.add_argument("--results-dir", required=True, help="各 case 结果 JSON 所在目录")
    parser.add_argument("--suite", default=None, help="test_suite.json（取维度定义）")
    parser.add_argument("--audit", default=None, help="audit.md 校验链审计记录（可选）")
    parser.add_argument("--op", required=True, help="算子名")
    parser.add_argument("--output", required=True, help="报告输出 markdown 路径")
    args = parser.parse_args()

    plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    results = load_results(args.results_dir)
    suite = json.loads(Path(args.suite).read_text(encoding="utf-8")) if args.suite and Path(args.suite).exists() else {}
    audit_text = Path(args.audit).read_text(encoding="utf-8") if args.audit and Path(args.audit).exists() else "[未提供 audit.md]"

    total = len(plan)
    executed = sum(1 for c in plan if c.get("case_id") in results)
    passed = sum(1 for r in results.values() if r.get("passed") is True or r.get("status") == "pass")
    failed = sum(1 for r in results.values() if r.get("passed") is False or r.get("status") == "fail")
    skipped = sum(1 for r in results.values() if r.get("status") == "skipped")

    dim_coverage = defaultdict(lambda: defaultdict(int))
    for c in plan:
        for k, v in c.get("params", {}).items():
            dim_coverage[k][str(v)] += 1

    fails = []
    for cid, r in results.items():
        if r.get("passed") is False or r.get("status") == "fail":
            fails.append((cid, r))

    def _fail_reason(r: dict) -> str:
        if r.get("reason"):
            return str(r["reason"])
        if r.get("error"):
            return str(r["error"])[:120]
        return "数值超容差（max_diff / max_rel_err 超 dtype 阈值）"

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    lines = [
        f"# 算子 {args.op} 精度测试报告",
        f"",
        f"> 生成时间 {ts}",
        f"",
        f"## 覆盖",
        f"- 用例总数: {total}，已执行: {executed}，通过: {passed}，失败: {failed}，跳过: {skipped}",
        f"- 维度覆盖:",
    ]
    for dim, vals in sorted(dim_coverage.items()):
        cov_str = ", ".join(f"{v}×{n}" for v, n in sorted(vals.items()))
        lines.append(f"  - {dim}: {cov_str}")
    lines.append("")

    lines.append(f"## 失败用例")
    if fails:
        lines.append("| case_id | shape | dtype | attr | max_diff | max_rel_err | 原因 |")
        lines.append("|---|---|---|---|---|---|---|")
        for cid, r in fails:
            p = r.get("params", r.get("case_params", {}))
            shape = {k: v for k, v in p.items() if k not in ("dtypes", "dtype", "causal", "mask")}
            lines.append(f"| {cid} | {shape} | {p.get('dtypes', p.get('dtype', '?'))} | "
                         f"{ {k: v for k, v in p.items() if k in ('causal', 'mask')} } | "
                         f"{r.get('max_diff', r.get('max_abs_err', 'N/A'))} | "
                         f"{r.get('max_rel_err', 'N/A')} | "
                         f"{_fail_reason(r)} |")
    else:
        lines.append("无失败用例")
    lines.append("")

    lines.append(f"## 校验链审计")
    lines.append("```")
    lines.append(audit_text)
    lines.append("```")
    lines.append("")

    overall = "通过" if failed == 0 and executed > 0 else ("部分失败" if failed > 0 else "未执行")
    lines.append(f"## 结论")
    lines.append(f"- 算子级精度 [{overall}]（{passed}/{executed}）")
    if failed > 0:
        lines.append(f"- {failed} 个用例失败，详见上方失败用例表，建议修复或针对性放宽容差")
    lines.append("")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Accuracy report saved: {out} ({passed}/{executed} passed, {failed} failed)")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
