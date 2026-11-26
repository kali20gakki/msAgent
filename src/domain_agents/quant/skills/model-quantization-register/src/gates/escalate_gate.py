#!/usr/bin/env python3
"""ESCALATE gate: human decision must be allowed for the state_failure."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from biz import goal as _goal  # noqa: E402

ALLOWED = {
    "env_retryable": {"ENV_QUANT", "GOAL"},
    "device_unavailable": {"ENV_QUANT", "GOAL"},
    "resource_exhausted": {"ENV_QUANT", "QUANTIZE", "GOAL"},
    "disk_low": {"ENV_QUANT", "GOAL"},
    "fatal": {"GOAL"},
    "unknown": {"GOAL"},
    "fp_eval_env_failed": {"FP_EVAL"},
    "fp_eval_unknown": {"FP_EVAL"},
    "strategy_no_solution": {"GOAL"},
    "adapter_or_model": {"ADAPT", "STRATEGY", "GOAL"},
    "transient": {"QUANTIZE"},
    "interrupted": {"QUANTIZE"},
    "runtime_load_failed": {"EVALUATE", "STRATEGY"},
    "accuracy_miss": {"STRATEGY", "GOAL"},
}


def emit(passed: bool, reason: str) -> int:
    print(json.dumps({"pass": passed, "reason": reason,
                      "verdict": {"gate_pass": passed}}, ensure_ascii=False))
    return 0


def main() -> int:
    payload = json.load(sys.stdin)
    gate = payload.get("gate") or {}
    obs = payload.get("observation") or {}
    mode = gate.get("mode", "resume")
    target = gate.get("target")

    if not payload.get("run_id"):
        if mode == "retry":
            return emit(obs.get("status") == "failed", f"status={obs.get('status')!r}")
        if mode == "abort":
            return emit(obs.get("decision") == "abort", f"decision={obs.get('decision')!r}")
        return emit(obs.get("resume_to") == target, f"resume_to={obs.get('resume_to')!r}")

    state = payload.get("state") or {}
    goal = _goal(payload)
    ctx = state.get("context") or {}
    raw_work = ctx.get("workdir")
    if not raw_work:
        return emit(False, "workdir missing")
    work = Path(raw_work).resolve()
    raw_path = obs.get("exception_decision_path")
    if raw_path:
        path = Path(raw_path)
        if not path.is_absolute():
            path = work / path
    else:
        path = work / "exception_decision.json"
    if not path.is_file():
        return emit(mode == "retry", "exception_decision missing")
    try:
        decision = json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception:  # noqa: BLE001
        return emit(mode == "retry", "exception_decision invalid")

    sf = decision.get("state_failure") or obs.get("state_failure")
    chosen = decision.get("resume_to")
    dec = decision.get("decision")
    reason = str(decision.get("reason") or "").strip()
    if not sf:
        return emit(False, "state_failure 缺失：exception_decision.json 里必须带 "
                           "state_failure（gate 靠它查这个失败码允许恢复到哪里）")
    if mode == "abort":
        return emit(dec == "abort" and bool(reason), f"decision={dec!r}")
    if mode == "retry":
        cands = decision.get("resume_candidates") or obs.get("resume_candidates") or []
        allowed = {c.get("resume_to") for c in cands if isinstance(c, dict)}
        valid = dec in {"resume", "abort"}
        if dec == "resume":
            valid = bool(cands) and chosen in ALLOWED.get(sf, set()) and chosen in allowed
        return emit(not valid, f"decision={dec!r} sf={sf!r} resume_to={chosen!r} candidates={sorted(allowed)}")
    if dec != "resume" or chosen != target:
        return emit(False, f"decision={dec!r} resume_to={chosen!r} target={target!r}")
    if not reason:
        return emit(False, "reason missing")
    if chosen not in ALLOWED.get(sf, set()):
        return emit(False, f"resume not allowed: sf={sf!r} -> {chosen!r}")
    return emit(True, f"resume {sf!r} -> {chosen!r}")


if __name__ == "__main__":
    raise SystemExit(main())
