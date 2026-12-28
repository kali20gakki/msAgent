#!/usr/bin/env python3
# ruff: noqa
# fmt: off
# ==== 冻结文件：P0 差分回归的基准实现，请勿修改或格式化 ====
# 来源：git show <P0 之前的 HEAD>:skills/tuner/tuner-workflow-controller/scripts/tuner_workflow_eval.py
# 用途：证明新实现与改造前行为一致（预期分歧见 test_differential.py 的白名单）
"""模型级优化循环判定 — 从产物目录推导状态，输出 verdict（追加式产物即状态，零独立状态文件）。

用法：
  python3 tuner_workflow_eval.py --root tuner-<模型名>-<时间戳>/ \
      [--max-rounds N] [--goal-throughput-pct P] [--no-gain-pct P] [--no-gain-rounds N]

循环参数三层解析（优先级从高到低）：
  1. CLI 显式参数（人工补跑判定时覆盖用）
  2. baseline.json 的 user_goal（agent 在 D 阶段按「对话显式输入 > e2e_config.yaml
     tuning 段 > 默认值」落盘，字段：throughput_pct / max_rounds / no_gain_pct /
     no_gain_rounds）
  3. 内置默认：goal 5%、max_rounds 10、no_gain_pct 2%、no_gain_rounds 3

输入（产物根目录，由 agent 按 SKILL.md 契约落盘）：
  baseline/baseline.json          基线摘要（含口径锁定与用户指标）
  round-N/round-N.json            各轮摘要（追加式；最新轮的 action 允许为 null=待判定）

输出（stdout，verdict JSON）：
  action ∈
    stop_goal_reached        达到用户指标（或默认 >goal-pct%）且精度无回归 → 交付 final_report
    rollback_then_continue   最新轮收益<0 / 精度回归 / 服务不稳 → 回退到上一生效态，继续下一轮
    rollback_then_stop       同上，但停止条件同时触发
    continue                 改动保留（keep），继续下一轮
    stop_no_gain             连续 no-gain-rounds 轮增量收益 ≤ no-gain-pct%
    stop_exhausted           最新轮候选耗尽（candidates_remaining == 0）
    stop_max_rounds          完成轮数 ≥ max-rounds
    blocked                  产物缺失/schema 不合法（先补产物再判定）
  reason                     人类可读判定理由
  derived_state              推导出的状态（当前生效轮/commit、累计收益、无进展计数等）
  round_directive            对最新待决轮的处置指令：keep | rollback（附 rollback_to）

规则与 SKILL.md 同步维护；口径纪律：gain 一律用各轮 E2E 复测的中位数。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROUND_RE = re.compile(r"^round-(\d+)$")
REQUIRED_ROUND_KEYS = ("round", "e2e", "status")
REQUIRED_E2E_KEYS = ("throughput_median", "gain_vs_baseline_pct",
                     "gain_vs_last_effective_pct", "precision_pass")

DEFAULT_MAX_ROUNDS = 10
DEFAULT_GOAL_PCT = 5.0
DEFAULT_NO_GAIN_PCT = 2.0
DEFAULT_NO_GAIN_ROUNDS = 3  # 连续 3 轮无正收益即停止（原 2，按调优纪律收紧为 3）


def _load(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"[tuner_workflow_eval] WARN: 无法读取 {path}: {exc}", file=sys.stderr)
        return None


def _collect(root: Path) -> tuple[dict | None, list[dict]]:
    baseline = _load(root / "baseline" / "baseline.json")
    rounds: list[dict] = []
    for entry in sorted(root.iterdir(), key=lambda p: p.name) if root.is_dir() else []:
        match = ROUND_RE.match(entry.name)
        if not match or not entry.is_dir():
            continue
        data = _load(entry / f"{entry.name}.json")
        if data is None:
            continue
        missing = [k for k in REQUIRED_ROUND_KEYS if k not in data]
        if missing:
            print(f"[tuner_workflow_eval] WARN: {entry.name}.json 缺字段 {missing}，跳过", file=sys.stderr)
            continue
        data["_round_no"] = int(match.group(1))
        rounds.append(data)
    return baseline, rounds


def _last_effective(rounds: list[dict]) -> dict | None:
    """当前生效态 = 从最新往前第一个 action=keep 且 status=active 的轮；无则 None（= baseline）。"""
    for data in reversed(rounds):
        if data.get("status") == "active" and data.get("action") == "keep":
            return data
    return None


def _completed(rounds: list[dict]) -> list[dict]:
    """已完成复测的轮（active 且有 e2e 数据；aborted 轮不参与收益判定）。"""
    return [r for r in rounds if r.get("status") == "active"
            and all(k in r.get("e2e", {}) for k in REQUIRED_E2E_KEYS)]


def _resolve_loop_params(baseline: dict | None, cli_max_rounds: int | None,
                         cli_goal_pct: float | None, cli_no_gain_pct: float | None,
                         cli_no_gain_rounds: int | None) -> tuple[int, float, float, int]:
    """三层参数解析：CLI 显式 > baseline.json user_goal > 内置默认。

    user_goal 由 agent 在 D 阶段按「对话显式输入 > e2e_config.yaml tuning 段 > 默认值」
    落盘，因此本函数的 baseline 层即承载了 yaml 配置。
    """
    ug = (baseline or {}).get("user_goal") or {}

    def pick(cli_v, key, default):
        if cli_v is not None:
            return cli_v
        v = ug.get(key)
        return v if v is not None else default

    return (int(pick(cli_max_rounds, "max_rounds", DEFAULT_MAX_ROUNDS)),
            float(pick(cli_goal_pct, "throughput_pct", DEFAULT_GOAL_PCT)),
            float(pick(cli_no_gain_pct, "no_gain_pct", DEFAULT_NO_GAIN_PCT)),
            int(pick(cli_no_gain_rounds, "no_gain_rounds", DEFAULT_NO_GAIN_ROUNDS)))


def evaluate(root: Path, max_rounds: int | None, goal_pct: float | None,
             no_gain_pct: float | None, no_gain_rounds: int | None) -> dict:
    baseline, rounds = _collect(root)
    if baseline is None:
        return {"action": "blocked",
                "reason": "baseline/baseline.json 缺失或不可读",
                "derived_state": {"rounds_found": len(rounds)}}
    done = _completed(rounds)
    if not done:
        return {"action": "blocked",
                "reason": "无任何已完成复测的轮（round-N.json 缺失或 schema 不合法）",
                "derived_state": {"rounds_found": len(rounds)}}

    # 三层解析：CLI 显式 > baseline.json user_goal（含 e2e_config.yaml tuning 段）> 默认
    max_rounds, goal, no_gain_pct, no_gain_rounds = _resolve_loop_params(
        baseline, max_rounds, goal_pct, no_gain_pct, no_gain_rounds)

    latest = done[-1]
    eff = _last_effective(rounds)
    effective_round = eff["_round_no"] if eff else 0
    effective_commit = (eff or {}).get("effective_commit") or baseline.get("base_commit")
    cumulative_gain = (eff or latest).get("e2e", {}).get("gain_vs_baseline_pct")

    # 无进展计数：从最新往前数连续增量收益 ≤ no_gain_pct 的已完成轮（回退轮也计入）
    no_gain_count = 0
    for data in reversed(done):
        if data["e2e"]["gain_vs_last_effective_pct"] <= no_gain_pct:
            no_gain_count += 1
        else:
            break

    # 最新待决轮处置：收益<0 / 精度回归 / 服务不稳 → rollback；否则 keep
    latest_e2e = latest["e2e"]
    need_rollback = (latest_e2e["gain_vs_last_effective_pct"] < 0
                     or not latest_e2e.get("precision_pass", False)
                     or not latest_e2e.get("service_stable", True))
    round_directive = None
    if latest.get("action") is None:
        round_directive = {
            "directive": "rollback" if need_rollback else "keep",
            "rollback_to": (effective_commit if need_rollback else None),
            "note": "回退到上一生效态（非 baseline）；round-N 产物保留，action 字段回填后重跑判定"
                    if need_rollback else "改动保留并作为下一轮的生效态",
        }

    # ---- 停止条件（优先级从高到低；rollback 待决时停止类 verdict 一律带 rollback 前缀）----
    prefix = "rollback_then_" if (round_directive and need_rollback) else ""
    state = {
        "rounds_completed": len(done),
        "rounds_total": len(rounds),
        "current_effective_round": effective_round,
        "current_effective_commit": effective_commit,
        "cumulative_gain_vs_baseline_pct": cumulative_gain,
        "consecutive_no_gain": no_gain_count,
        "user_goal_pct": goal,
        "max_rounds": max_rounds,
    }
    verdict = {"derived_state": state, "round_directive": round_directive}

    # 1) 目标达成（以当前生效态计；精度门禁在轮判定已保证）
    if cumulative_gain is not None and cumulative_gain > goal:
        verdict["action"] = prefix + "stop_goal_reached"
        verdict["reason"] = (f"生效态（round-{effective_round or 'baseline'}）累计收益 "
                             f"{cumulative_gain:+.1f}% > 目标 {goal}%")
        return verdict

    # 2) 连续无进展
    if no_gain_count >= no_gain_rounds:
        verdict["action"] = prefix + "stop_no_gain"
        verdict["reason"] = (f"连续 {no_gain_count} 轮增量收益 ≤ {no_gain_pct}%"
                             f"（阈值 {no_gain_rounds} 轮）")
        return verdict

    # 3) 候选耗尽（最新轮声明的剩余可落地候选；容忍数字或列表两种写法）
    remaining = latest.get("candidates_remaining")
    if isinstance(remaining, (list, tuple)):
        remaining = len(remaining)
    if remaining is not None and int(remaining) == 0:
        verdict["action"] = prefix + "stop_exhausted"
        verdict["reason"] = "最新轮归因后无可落地候选（候选池耗尽）"
        return verdict

    # 4) 轮数上限（兜底，防时间/预算失控）
    if len(done) >= max_rounds:
        verdict["action"] = prefix + "stop_max_rounds"
        verdict["reason"] = f"已完成 {len(done)} 轮 ≥ max_rounds={max_rounds}（可经 e2e_config.yaml 覆盖）"
        return verdict

    # 5) 继续
    if round_directive and need_rollback:
        verdict["action"] = "rollback_then_continue"
        verdict["reason"] = (f"round-{latest['_round_no']} 增量 "
                             f"{latest_e2e['gain_vs_last_effective_pct']:+.1f}% / 精度 "
                             f"{'pass' if latest_e2e.get('precision_pass') else 'FAIL'} → 回退后继续")
    else:
        verdict["action"] = "continue"
        verdict["reason"] = (f"round-{latest['_round_no']} 增量 "
                             f"{latest_e2e['gain_vs_last_effective_pct']:+.1f}%（未达停止条件，"
                             f"累计 {cumulative_gain if cumulative_gain is None else round(cumulative_gain, 1)}%）"
                             f"；剩余候选 {remaining if remaining is not None else '?'}")
    return verdict


def main() -> int:
    parser = argparse.ArgumentParser(description="模型级优化循环判定（产物即状态）")
    parser.add_argument("--root", required=True, help="产物根目录 tuner-<模型名>-<时间戳>/")
    parser.add_argument("--max-rounds", type=int, default=None,
                        help="轮数上限（默认读 baseline.json user_goal.max_rounds，"
                             "再默认 10；e2e_config.yaml tuning.max_rounds 可配置）")
    parser.add_argument("--goal-throughput-pct", type=float, default=None,
                        help="无用户指标时的默认吞吐目标%%（默认读 baseline.json "
                             "user_goal.throughput_pct，再默认 5；e2e_config.yaml "
                             "tuning.goal_throughput_pct 可配置）")
    parser.add_argument("--no-gain-pct", type=float, default=None,
                        help="增量收益低于该%%视为无进展（默认读 baseline.json "
                             "user_goal.no_gain_pct，再默认 2；e2e_config.yaml "
                             "tuning.no_gain_pct 可配置）")
    parser.add_argument("--no-gain-rounds", type=int, default=None,
                        help="连续无进展轮数阈值（默认读 baseline.json "
                             "user_goal.no_gain_rounds，再默认 3；e2e_config.yaml "
                             "tuning.no_gain_rounds 可配置）")
    parser.add_argument("--output", help="verdict JSON 落盘路径（可选，默认仅 stdout）")
    args = parser.parse_args()

    verdict = evaluate(Path(args.root), args.max_rounds, args.goal_throughput_pct,
                       args.no_gain_pct, args.no_gain_rounds)
    text = json.dumps(verdict, ensure_ascii=False, indent=2)
    print(text)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    return 0 if verdict["action"] != "blocked" else 2


if __name__ == "__main__":
    raise SystemExit(main())
