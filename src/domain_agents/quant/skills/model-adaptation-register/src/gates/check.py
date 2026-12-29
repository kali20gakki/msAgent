#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""通用门禁脚本：retry / failure 模式（上游方言）。

payload["gate"] 里读：
- mode:            "retry" | "failure"
- budget_key:      重试预算键（如 base_retries），取自 payload["budget"]，>0 才允许再试
- state_failures:  允许匹配的失败类型列表；空数组=任意失败

观测协议（与上游一致）：observation.status == "failed"，失败归类写在
observation.state_failure，来源写在 observation.source{kind,code}。
"""
import json
import sys


def main():
    payload = json.load(sys.stdin)
    gate_cfg = payload.get("gate") or {}
    mode = gate_cfg.get("mode", "failure")
    obs = payload.get("observation") or {}
    budget = payload.get("budget") or {}

    status = obs.get("status")
    state_failure = obs.get("state_failure")
    allowed = gate_cfg.get("state_failures") or []
    matched = (not allowed) or (state_failure in allowed)

    if mode == "retry":
        budget_key = gate_cfg.get("budget_key", "")
        remaining = int(budget.get(budget_key, 0) or 0)
        ok = (status == "failed") and matched and (remaining > 0)
        reason = "retry: status={}, state_failure={}, {}={}".format(
            status, state_failure, budget_key, remaining)
    else:
        ok = (status == "failed") and matched
        reason = "failure: status={}, state_failure={}, allowed={}".format(
            status, state_failure, allowed)

    verdict = {
        "gate_pass": ok,
        "mode": mode,
        "state_failure": state_failure if ok else None,
        "source": obs.get("source"),
    }
    print(json.dumps({"pass": ok, "reason": reason, "verdict": verdict}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
