#!/usr/bin/env python3
"""Registered routing script for the quantization flow.

Reads admissible edges from stdin; writes one selected edge as JSON.
It cannot invent an edge: the engine validates the choice against admissible.

兜底由引擎负责：任何状态在“全体门禁都不通过”时落到通用终态 `UNEXPECTED`
（`outcome=fail`），不再停在 blocked 上。flow 里不需要写兜底边。
"""
from __future__ import annotations

import json
import sys

PRIORITY = {
    "GOAL": ["goal_abort", "goal_ok", "goal_retry"],
    "ENV_QUANT": [
        "env_fatal",
        "env_disk_low",
        "env_retry",
        "env_fail",
        "env_ok_fp_eval",
        "env_ok_strategy",
        "env_fallback",
    ],
    "FP_EVAL": ["fp_eval_fail", "fp_eval_retry", "fp_eval_ok"],
    "ADAPT": ["adapt_fail", "adapt_ok"],
    "QUANTIZE": [
        "quant_fatal",
        "quant_env_fail",
        "quant_scheme_fail",
        "quant_model_fail",
        "quant_retry",
        "quant_fail",
        "quant_ok",
        "quant_fallback",
    ],
    "SUMMARY": ["summary_pass", "summary_retry", "summary_fail"],
    "ESCALATE": ["escalate_retry", "escalate_abort"],
}

RESUME = {
    "GOAL": "resume_goal",
    "ENV_QUANT": "resume_env",
    "FP_EVAL": "resume_fp_eval",
    "STRATEGY": "resume_strategy",
    "ADAPT": "resume_adapt",
    "QUANTIZE": "resume_quantize",
    "EVALUATE": "resume_evaluate",
    "SUMMARY": "resume_summary",
}


def main() -> int:
    payload = json.load(sys.stdin)
    state = payload.get("state") or {}
    st = state.get("state")
    admissible = [e.get("edge") for e in payload.get("admissible") or [] if e.get("edge")]
    if not admissible:
        print(json.dumps({"error": "no admissible edges"}, ensure_ascii=False))
        return 0

    order = list(PRIORITY.get(st, []))
    obs = payload.get("observation") or {}
    if st == "STRATEGY":
        order = ["strategy_summary", "strategy_next", "strategy_retry", "strategy_none",
                 ]
        cont = obs.get("continue_tuning")
        if cont is True:
            allowed = [e for e in admissible if e != "strategy_summary"]
            for edge in ("strategy_next", "strategy_retry", "strategy_none"):
                if edge in allowed:
                    print(json.dumps({"edge": edge, "reason": "STRATEGY: continue_tuning=true"}, ensure_ascii=False))
                    return 0
            print(json.dumps({"error": "continue_tuning=true 但没有可继续的边", "admissible": admissible}, ensure_ascii=False))
            return 0
        if cont is False:
            for edge in ("strategy_summary", "strategy_next", "strategy_retry", "strategy_none",
                         "strategy_fallback"):
                if edge in admissible:
                    print(json.dumps({"edge": edge, "reason": "STRATEGY: continue_tuning=false"}, ensure_ascii=False))
                    return 0
        print(json.dumps({"error": "STRATEGY 缺 continue_tuning 布尔值", "admissible": admissible}, ensure_ascii=False))
        return 0
    if st == "ENV_QUANT":
        ctx = state.get("context") or {}
        goal = (ctx.get("states") or {}).get("GOAL") or {}
        per = ((goal.get("accuracy_requirement") or {}).get("per_dataset") or {})
        have = ((goal.get("fp_baseline") or {}).get("datasets") or {})
        # 基线只在缺的时候测；覆盖全部数据集才跳过 FP_EVAL
        complete = bool(per) and set(per) <= set(have)
        preferred = "env_ok_strategy" if complete else "env_ok_fp_eval"
        order = ["env_fatal", "env_disk_low", "env_retry", "env_fail", preferred, "env_fallback"]
    if st == "ESCALATE":
        preferred = RESUME.get(obs.get("resume_to") or "")
        order = ["escalate_retry", "escalate_abort"]
        if preferred:
            order.append(preferred)
        else:
            order.extend(admissible)

    for edge in order + admissible:
        if edge in admissible:
            print(json.dumps({"edge": edge, "reason": f"{st}: first allowed by priority"}, ensure_ascii=False))
            return 0

    print(json.dumps({"error": f"no priority match for {st}", "admissible": admissible}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
