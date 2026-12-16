#!/usr/bin/env python3
"""算子调优停止条件评估接口（Step 7 单变量迭代的终止判定）。

把 SKILL.md Step 7 的停止条件从"散文约定"变成**程序化接口**：每轮迭代结束后，
agent 用本脚本评估是否继续，输入是结构化的轮次状态 JSON，输出是结构化判定 JSON。

## 评估器（可插拔）

  --evaluator rules   默认。确定性规则后端，实现 SKILL.md Step 7 四条停止条件：
                      ① goal_reached   达到显式目标（仅 goal.goal_pct 声明时启用；
                                       无目标不触发——默认持续优化，见下）
                      ② candidates_exhausted  候选耗尽（无剩余已验证候选机制）
                      ③ consecutive_no_gain   连续 N 轮（默认 2）无稳定收益
                      ④ hardware_limit_evidence     证据显示接近硬件上限
                      另有硬门禁：任意轮 precision != pass → 强制 rollback_and_stop
  --evaluator cmd --evaluator-cmd <shell 模板>   外部评估器（**模型接入点**）：
                      shell 命令收到的 stdin 是与本文件相同的 state JSON，
                      stdout 必须输出与 rules 相同结构的 verdict JSON。
                      未来接入评估模型时实现该契约即可，无需改本脚本与 SKILL.md。

## state JSON（输入，agent 每轮迭代后组装）

{
  "operator": "RGDR",
  "goal": {"metric": "task_duration_us", "direction": "lower", "goal_pct": null,
            "noise_band_pct": 5},
  "rounds": [
    {"round": 1, "mechanism": "v-split 扩核", "precision": "pass",
     "delta_pct": -32.6, "in_noise": false, "after_us": 67.4, "speedup_pct": 32.6}
  ],
  "candidates": {"remaining": ["prelude 裁剪", "barrier 链缩短"], "exhausted": ["扩核"]},
  "hardware_limit_evidence": null,
  "budget": {"max_rounds": 3, "deadline": null}
}

**delta_pct 的符号是度量本身的变化，不是改善幅度。** direction=lower（如耗时）时
收益为负数：-32.6 表示耗时降了 32.6%，达标判据是 d <= -阈值。此前本示例写的是
+32.6 并被当作收益，与下面 goal_reached 的实现相反——符号写反不会报错，只会让真实
收益被判成无收益并据此收手。

**有目标按目标优化，无目标默认一直优化。** goal.goal_pct 为 null（未声明）时
① goal_reached 恒不命中：5% 是单算子「正向优化」认定线——改善方向收益 ≤5%
不算正向优化（该轮按无稳定收益计入条件③、补丁不晋升 op_best 也不进整网验证），
由 agent 按当前条件判断放弃转下一个算子或继续迭代；它不是达标线，不因首个
超线收益判停。tuner 给了目标值（goal_pct 非 null）才按目标值判定达标。

## verdict JSON（输出）

{
  "evaluator": "rules-v1",
  "action": "continue|rollback_and_next|rollback_and_stop|stop|recollect",
  "reason": "人类可读判定理由",
  "rule_hits": [{"rule": "consecutive_no_gain", "hit": true, "detail": "..."}],
  "gate_violations": [...]
}

## 用法

  python3 scripts/stop_condition_eval.py --state round_state.json
  python3 scripts/stop_condition_eval.py --state round_state.json \
      --evaluator cmd --evaluator-cmd "python3 my_model_evaluator.py"
  python3 scripts/stop_condition_eval.py --state round_state.json --output verdict.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

EVALUATOR_ID = "rules-v1"
NOISE_BAND_PCT = 5.0
DEFAULT_MAX_CONSEC_NO_GAIN = 2

# 默认配置（--config 未提供或字段缺失时的兜底值，可全部被配置文件覆盖）
DEFAULT_TUNING_CONFIG = {
    "stop_conditions": {
        "max_consecutive_no_gain": 2,       # 连续 N 轮无稳定收益 → 终止（SKILL 条件③）
        "noise_band_pct": 5.0,              # 已弃用（保留键仅为兼容旧配置）：收益硬线固定 5%，见 NOISE_BAND_PCT
        "hardware_limit_evidence": False,   # 是否采信硬件上限证据触发终止
        "max_rounds": None,                 # 硬轮次上限（null=不限制，仅靠条件③等判定）
    },
    "precision_repair": {                    # Step 2 精度自动修复（不达标→修复→重测）
        "max_attempts": 2,                   # 修复尝试上限（超出则停止并转精度调试）
        "budget_pct": 0.2,                   # 修复可消耗的算子调优预算占比
    },
    "time_budget_minutes": None,             # 算子调优独立时间预算（分钟）——与端到端预算分离
}


def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_tuning_config(path: str | None) -> tuple[dict, str]:
    """读调优配置（停止条件参数/修复策略/独立预算）。未提供或文件缺字段时用默认值。"""
    if not path:
        return DEFAULT_TUNING_CONFIG, "defaults"
    p = Path(path)
    if not p.is_file():
        print(f"[ERROR] 配置文件不存在: {path}", file=sys.stderr)
        sys.exit(1)
    try:
        cfg = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        print(f"[ERROR] 配置 JSON 解析失败: {e}", file=sys.stderr)
        sys.exit(1)
    merged = _deep_merge(DEFAULT_TUNING_CONFIG, cfg)
    return merged, "file"


def _load(path: Path) -> dict:
    if not path.is_file():
        print(f"[ERROR] state 文件不存在: {path}", file=sys.stderr)
        sys.exit(1)
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        print(f"[ERROR] state JSON 解析失败: {e}", file=sys.stderr)
        sys.exit(1)
    if not isinstance(state, dict) or "rounds" not in state:
        print("[ERROR] state 必须为包含 rounds 数组的 JSON 对象", file=sys.stderr)
        sys.exit(1)
    return state


def _rule_hits(state: dict, cfg: dict) -> tuple[list[dict], str | None]:
    """rules 后端：逐条评估四条件 + 硬门禁。返回 (rule_hits, action_override)。"""
    rounds = state.get("rounds", [])
    stop_cfg = cfg.get("stop_conditions", {})
    # 收益硬线固定 5%：仅作条件③「无稳定收益」判定线（op_best 晋升线同理），
    # 不再采信 state/配置中的 noise_band_pct 覆盖；不复用为 goal_reached 达标线——
    # 达标线只认显式目标 goal.goal_pct（无目标时①恒不命中，默认持续优化）
    noise = NOISE_BAND_PCT
    budget = state.get("budget", {}) or {}
    cand = state.get("candidates", {}) or {}
    hits: list[dict] = []
    override: str | None = None

    # 硬门禁：精度失败 → 强制回滚并停止（Step 7 三道精度门禁的程序化表达）
    bad = [r.get("round") for r in rounds if r.get("precision") not in ("pass", None)]
    if bad:
        hits.append({"rule": "precision_gate", "hit": True,
                     "detail": f"轮次 {bad} 精度未通过——强制回滚并停止（Step 7 精度门禁）"})
        override = "rollback_and_stop"

    if not rounds:
        hits.append({"rule": "no_rounds", "hit": True, "detail": "尚无迭代轮次"})
        return hits, override

    # ① goal_reached：最近一轮收益达到目标阈值
    # 阈值只认显式目标 goal.goal_pct（如 50 表示收益须 ≥50%）。无目标时恒不命中：
    # 此前缺省把 5% 噪声带复用为达标线，首个 >5% 收益即判 stop——与「无目标默认
    # 一直优化（收益 >5% 的算子继续迭代）」的契约相反（SKILL.md 收益契约节）。
    last = rounds[-1]
    d = last.get("delta_pct")
    direction = state.get("goal", {}).get("direction", "lower")
    goal_pct = state.get("goal", {}).get("goal_pct")
    if goal_pct is None:
        hits.append({"rule": "goal_reached", "hit": False,
                     "detail": ("未声明目标（goal.goal_pct 为空）：不设达标线，默认持续优化——"
                                f"{noise}% 为单算子正向优化认定线（≤则按无稳定收益计，条件③），"
                                "不作达标线")})
    else:
        threshold = abs(float(goal_pct))          # 显式目标阈值（正数语义：改善幅度）
        threshold_src = f"显式目标 {threshold}%"
        reached = d is not None and (
            (direction == "lower" and d <= -threshold) or
            (direction == "higher" and d >= threshold))
        # 文案必须带方向（2026-10 真机 #28）：只写"delta 6.377%（达标线 5.0%）"时，
        # -6.4% 的劣化与 6.4% 的改善在人眼与 agent 眼里都区分不开
        improve_word = ("数值变小才是改善，达标需 delta ≤ -" if direction == "lower"
                        else "数值变大才是改善，达标需 delta ≥ +")
        speedup_note = ""
        if isinstance(last.get("speedup_pct"), (int, float)):
            speedup_note = f"；该轮 speedup {last['speedup_pct']}%（正数=改善）"
        hits.append({"rule": "goal_reached",
                     "hit": bool(reached and last.get("precision") == "pass"),
                     "detail": (f"最近一轮 delta {d}%（方向 {direction}：{improve_word}"
                                f"{threshold:.1f}%，来源: {threshold_src}{speedup_note}）")})

    # ② candidates_exhausted：无剩余候选机制。形态不符或键缺失时如实报（真机
    # 1.95：耗尽信息记在自由文本、remaining/exhausted 键形态不对，判读显示
    # 「? ?」后照常 continue——档案里分不清是「还有候选」还是「组装错了形态」；
    # 键缺失时此前的默认值 [] 更糟：显示「剩余 0 个」像已耗尽，hit 却是 False）。
    # 判定维持保守：非列表形态不臆造成「空」（错报耗尽会直接判停，比多试
    # 一轮危险），但 detail 必须把形态不符说破，让组装方当轮就看见
    remaining = cand.get("remaining")
    exhausted = cand.get("exhausted")
    malformed = not (isinstance(remaining, list) and isinstance(exhausted, list))
    no_remaining = isinstance(remaining, list) and len(remaining) == 0
    detail = (
        f"剩余候选 {len(remaining) if isinstance(remaining, list) else '？'} 个，"
        f"已证伪 {len(exhausted) if isinstance(exhausted, list) else '？'} 个"
    )
    if malformed:
        detail += (
            "（candidates 形态不符：remaining/exhausted 须为字符串数组，"
            "耗尽与否只从这两个键判，自由文本不参与判读）"
        )
    hits.append({"rule": "candidates_exhausted",
                 "hit": bool(no_remaining and exhausted),
                 "detail": detail})

    # ③ consecutive_no_gain：连续 N 轮无稳定收益（劣化或噪声带内）
    # N 来自配置文件 stop_conditions.max_consecutive_no_gain（默认 2）
    n = int(stop_cfg.get("max_consecutive_no_gain", DEFAULT_MAX_CONSEC_NO_GAIN))
    tail = rounds[-n:]
    no_gain = [
        r for r in tail
        if r.get("delta_pct") is not None and (
            r.get("in_noise") is True or
            (direction == "lower" and r["delta_pct"] >= -noise) or
            (direction == "higher" and r["delta_pct"] <= noise))
        and r.get("precision") == "pass"  # 精度失败走硬门禁，不重复计
    ]
    hit3 = len(rounds) >= n and len(no_gain) == n and all(
        r.get("round") == (tail[0].get("round", 0) + i) for i, r in enumerate(tail))
    hits.append({"rule": "consecutive_no_gain", "hit": hit3,
                 "detail": f"最近 {len(tail)} 轮中 {len(no_gain)} 轮无稳定收益（阈值连续 {n} 轮，来源: 配置）"})

    # ④ hardware_limit_evidence：用户提供/agent 采证的硬件上限证据
    # 是否采信该证据触发终止由配置 stop_conditions.hardware_limit_evidence 控制（默认不采信）
    hl = state.get("hardware_limit_evidence")
    hl_enabled = bool(stop_cfg.get("hardware_limit_evidence", False))
    hits.append({"rule": "hardware_limit_evidence",
                 "hit": bool(hl and hl_enabled),
                 "detail": (str(hl)[:120] if hl else "无硬件上限证据")
                           + ("" if hl_enabled else "（配置未启用该条件，仅记录）")})

    # 预算上限（可选，非 SKILL 四条件，属资源约束）
    # 来源优先级：state.budget.max_rounds（agent 按配置换算）> 配置文件 stop_conditions.max_rounds
    max_r = budget.get("max_rounds")
    if max_r is None:
        max_r = stop_cfg.get("max_rounds")
    if isinstance(max_r, int) and len(rounds) >= max_r and override is None:
        hits.append({"rule": "budget_max_rounds", "hit": True,
                     "detail": f"已达轮数上限 {max_r}"})
        override = "rollback_and_stop"

    # 独立时间预算（算子调优专属，与端到端预算分离）：state 可带 elapsed_minutes，
    # 超时触发回滚终止（配置 time_budget_minutes 为准；null=不启用）
    tb = cfg.get("time_budget_minutes")
    elapsed = state.get("elapsed_minutes")
    if isinstance(tb, (int, float)) and isinstance(elapsed, (int, float)) and elapsed >= tb:
        hits.append({"rule": "time_budget_exhausted", "hit": True,
                     "detail": f"算子调优独立时间预算耗尽：{elapsed}min / {tb}min"})
        override = "rollback_and_stop"

    return hits, override


def _rules_decide(state: dict, hits: list[dict], override: str | None) -> tuple[str, str]:
    by = {h["rule"]: h for h in hits}
    if override == "rollback_and_stop" or by.get("precision_gate", {}).get("hit"):
        return "rollback_and_stop", "精度门禁失败——按 Step 7 强制回滚并停止本轮机制"
    if by.get("goal_reached", {}).get("hit"):
        return "stop", "达到显式目标收益——按 Step 7 停止并进入 Step 8 前后对比"
    if by.get("hardware_limit_evidence", {}).get("hit"):
        return "stop", "存在接近硬件上限的证据——继续迭代无空间"
    if by.get("consecutive_no_gain", {}).get("hit"):
        return "rollback_and_stop", "连续多轮无稳定收益——按 Step 7 停止准则终止（负结果完整交付）"
    if by.get("candidates_exhausted", {}).get("hit"):
        return "rollback_and_stop", "候选机制耗尽——按 Step 7 终止（Y 路径）"
    if by.get("budget_max_rounds", {}).get("hit"):
        return "rollback_and_stop", "达到轮数预算上限"
    return "continue", "未命中停止条件——继续单变量迭代"


def _decide_via_cmd(state: dict, cmd: str) -> tuple[str, dict]:
    """外部评估器（模型接入点）：state JSON 走 stdin，verdict JSON 走 stdout。"""
    proc = subprocess.run([cmd], input=json.dumps(state, ensure_ascii=False),
                          capture_output=True, text=True, shell=True)
    if proc.returncode != 0:
        print(f"[ERROR] 外部评估器退出码 {proc.returncode}: {proc.stderr[-300:]}",
              file=sys.stderr)
        sys.exit(1)
    try:
        verdict = json.loads(proc.stdout)
    except json.JSONDecodeError as e:
        print(f"[ERROR] 外部评估器输出不是合法 JSON: {e}\nstdout: {proc.stdout[:300]}",
              file=sys.stderr)
        sys.exit(1)
    action = verdict.get("action")
    if action not in ("continue", "rollback_and_next", "rollback_and_stop", "stop", "recollect"):
        print(f"[ERROR] 外部评估器返回非法 action: {action}", file=sys.stderr)
        sys.exit(1)
    return action, verdict


def main() -> int:
    parser = argparse.ArgumentParser(description="算子调优停止条件评估（Step 7 可插拔接口）")
    parser.add_argument("--state", required=True, help="轮次状态 JSON（schema 见本文件 docstring）")
    parser.add_argument("--config", default=None,
                        help="调优配置 JSON（停止条件参数/精度修复策略/独立时间预算；"
                             "缺省时用内置默认值。工作目录无配置则用默认）")
    parser.add_argument("--evaluator", default="rules", choices=("rules", "cmd"),
                        help="rules=内置确定性规则（默认）；cmd=外部评估器（模型接入点）")
    parser.add_argument("--evaluator-cmd", default=None,
                        help='外部评估器 shell 命令（stdin=state JSON，stdout=verdict JSON），'
                             '仅 --evaluator cmd 时有效，如 "python3 my_model_judge.py"')
    parser.add_argument("--output", default=None, help="verdict JSON 落盘路径（默认 stdout）")
    args = parser.parse_args()

    state = _load(Path(args.state))
    cfg, cfg_source = load_tuning_config(args.config)

    if args.evaluator == "cmd":
        if not args.evaluator_cmd:
            print("[ERROR] --evaluator cmd 需要 --evaluator-cmd", file=sys.stderr)
            return 1
        action, verdict = _decide_via_cmd(state, args.evaluator_cmd)
        verdict.setdefault("evaluator", f"cmd:{args.evaluator_cmd}")
        verdict["action"] = action
    else:
        hits, override = _rule_hits(state, cfg)
        action, reason = _rules_decide(state, hits, override)
        verdict = {"evaluator": EVALUATOR_ID, "action": action, "reason": reason,
                   "rule_hits": hits, "gate_violations": [h for h in hits if "precision" in h.get("rule", "")]}
    verdict["config_source"] = cfg_source
    verdict["tuning_time_budget_minutes"] = cfg.get("time_budget_minutes")

    text = json.dumps(verdict, indent=2, ensure_ascii=False)
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
        print(f"verdict saved: {out}")
    print(text)
    # 退出码约定：0=continue，1=停止/回滚类（供 shell 编排用）
    return 0 if verdict["action"] == "continue" else 1


if __name__ == "__main__":
    raise SystemExit(main())
