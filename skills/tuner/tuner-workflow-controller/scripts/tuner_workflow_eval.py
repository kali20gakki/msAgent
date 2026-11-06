#!/usr/bin/env python3
"""模型级优化循环判定 — CLI 壳子（判定逻辑已库化，见下）。

实现位于 ``msagent.tuner_orchestrator.state.decision``；本文件只负责参数解析、
导入自举与输出，**CLI 契约（参数、--output、退出码）与历史版本完全一致**。

用法：
  python3 tuner_workflow_eval.py --root tuner-<模型名>-<时间戳>/ \
      [--max-rounds N] [--goal-throughput-pct P] [--no-gain-pct P] [--no-gain-rounds N]

循环参数三层解析（优先级从高到低）：
  1. CLI 显式参数（人工补跑判定时覆盖用）
  2. baseline.json 的 user_goal（agent 在 D 阶段按「对话显式输入 > e2e_config.yaml
     tuning 段 > 默认值」落盘）
  3. 内置默认：goal 5%、max_rounds None（不设上限——11-06 与 skill 模式停止
     条件对齐）、no_gain_pct 2%、no_gain_rounds 3

输入（产物根目录）：
  baseline/baseline.json          基线摘要（含口径锁定与用户指标）
  round-N/round-N.json            各轮摘要（追加式；最新轮 action 允许为 null=待判定）

输出（stdout，verdict JSON）：
  action ∈ stop_goal_reached / rollback_then_continue / rollback_then_stop_* /
           continue / stop_no_gain / stop_exhausted / stop_max_rounds / blocked
  reason / derived_state / round_directive（keep | rollback | needs_review）

退出码：blocked → 2；其余 → 0。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

try:
    from msagent.tuner_orchestrator.state import decision
except ImportError as exc:  # pragma: no cover - 环境问题，非逻辑分支
    raise SystemExit(
        "[tuner_workflow_eval] 无法导入 msagent.tuner_orchestrator.state.decision："
        f"{exc}\n判定逻辑已库化至 msagent 包，请先安装：pip install -e .（仓库根目录）"
    ) from exc


def main() -> int:
    parser = argparse.ArgumentParser(description="模型级优化循环判定（产物即状态）")
    parser.add_argument(
        "--root", required=True, help="产物根目录 tuner-<模型名>-<时间戳>/"
    )
    parser.add_argument(
        "--max-rounds",
        type=int,
        default=None,
        help="轮数上限（读 baseline.json user_goal.max_rounds；三层均缺省＝不设上限"
        "——11-06 与 skill 模式停止条件对齐，不硬编码轮数；"
        "e2e_config.yaml tuning.max_rounds 可配置）",
    )
    parser.add_argument(
        "--goal-throughput-pct",
        type=float,
        default=None,
        help="无用户指标时的默认吞吐目标%%（默认读 baseline.json "
        "user_goal.throughput_pct，再默认 5）",
    )
    parser.add_argument(
        "--no-gain-pct",
        type=float,
        default=None,
        help="增量收益低于该%%视为无进展（默认读 baseline.json user_goal.no_gain_pct，再默认 2）",
    )
    parser.add_argument(
        "--no-gain-rounds",
        type=int,
        default=None,
        help="连续无进展轮数阈值（默认读 baseline.json user_goal.no_gain_rounds，再默认 3）",
    )
    parser.add_argument(
        "--keep-threshold-mode",
        choices=["fixed", "decaying"],
        default=None,
        help="keep 阈值模式：fixed=固定 no_gain_pct（默认，与历史行为一致）；"
        "decaying=随轮次衰减 0.1+0.9/N",
    )
    parser.add_argument(
        "--needs-review-policy",
        choices=["rollback", "keep"],
        default=None,
        help="三值判定第三态（口径不可比）的处置：默认 rollback",
    )
    parser.add_argument("--output", help="verdict JSON 落盘路径（可选，默认仅 stdout）")
    args = parser.parse_args()

    verdict = decision.evaluate_from_root(
        Path(args.root),
        {
            "max_rounds": args.max_rounds,
            "goal_throughput_pct": args.goal_throughput_pct,
            "no_gain_pct": args.no_gain_pct,
            "no_gain_rounds": args.no_gain_rounds,
            "keep_threshold_mode": args.keep_threshold_mode,
            "needs_review_policy": args.needs_review_policy,
        },
    )

    payload = verdict.as_dict()
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    print(text)
    for warning in verdict.warnings:
        print(f"[tuner_workflow_eval] WARN: {warning}", file=sys.stderr)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    return 2 if verdict.is_blocked else 0


if __name__ == "__main__":
    raise SystemExit(main())
