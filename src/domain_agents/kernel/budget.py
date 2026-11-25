"""Kernel-owned next-round admission; stopping preserves the delivery session."""

from __future__ import annotations

import math
import time

from .contracts import ContractError, read_json

EXIT_RESERVE_S = 120


def estimate(context, candidate_id, seconds, exit_seconds=120, evidence=None):
    if not isinstance(candidate_id, str) or not candidate_id:
        raise ContractError("next-round estimate requires candidate_id")
    ledger = read_json(context.evidence / "workflow/candidates.json")
    if not any(c.get("id") == candidate_id and c.get("status") in {"pending", "blocked"}
               for c in ledger["candidates"]):
        raise ContractError("estimate must refer to a remaining hotspot candidate")
    for value in (seconds, exit_seconds):
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ContractError("estimates must be positive finite seconds")
    from .model_loop import _evidence
    fingerprints = {}
    _evidence(context, evidence, fingerprints)
    if not fingerprints:
        raise ContractError("estimate requires measured evidence (baseline/tool timings or previous trials)")
    return {"candidate_id": candidate_id, "implementation": ledger["implementation"], "agent_estimate_s": seconds,
            "exit_reserve_s": max(EXIT_RESERVE_S, exit_seconds), "evidence_sha256": fingerprints,
            "evidence": evidence}


def apply(context, verdict, attempts, *, next_estimate=None, now=None):
    """Return a decision derived from the same frozen facts on delivery replay."""
    control = context.brief["process"].get("budget_control")
    if control is None:
        return verdict
    now = time.time() if now is None else now
    deadline = control["deadline_epoch"]
    remaining = deadline - now if deadline is not None else None
    active = attempts[-1] if attempts and attempts[-1].get("state") == "running" else None
    result = {**verdict, "remaining_s": remaining, "deadline_epoch": deadline,
              "evaluated_epoch": now, "next_round_estimate": next_estimate,
              "can_start_next_round": False}
    if verdict["action"] == "blocked":
        return result
    exit_s = max(EXIT_RESERVE_S, (next_estimate or {}).get("exit_reserve_s", 0))
    reason = None
    if verdict["action"] == "stop":
        reason = verdict["stop_reason"]
    elif remaining is not None and remaining <= exit_s:
        reason = "budget"
    elif not active and remaining is not None:
        if next_estimate is None:
            result.update(action="estimate_required", stop_reason=None, directive="estimate_next_round")
            return result
        from .model_loop import _evidence
        ledger = read_json(context.evidence / "workflow/candidates.json")
        if next_estimate["implementation"] != ledger["implementation"]:
            raise ContractError("next-round estimate belongs to another model implementation")
        fingerprints = {}
        _evidence(context, next_estimate["evidence"], fingerprints)
        if fingerprints != next_estimate["evidence_sha256"]:
            raise ContractError("next-round estimate evidence changed")
        history = [a["ended_epoch"] - a["started_epoch"] for a in attempts
                   if a.get("business_round_no") is not None and "started_epoch" in a and "ended_epoch" in a][-3:]
        recent = max(history, default=0)
        required = math.ceil(max(next_estimate["agent_estimate_s"], recent) * 1.25) + exit_s
        result["next_round_estimate"] = {**next_estimate, "recent_max_s": recent,
                                         "safety_factor": 1.25, "required_s": required}
        if remaining <= required:
            reason = "insufficient_time_for_next_round"
    if reason:
        result.update(action="stop", stop_reason=reason, directive="restore_best",
                      finish_operator_required=active is not None)
    else:
        result["can_start_next_round"] = active is None
    return result


def previous_estimate(context, candidate_id=None):
    path = context.evidence / "workflow/decision-receipt.json"
    if not path.exists():
        return None
    receipt = read_json(path)
    value = receipt.get("next_round_estimate")
    if candidate_id is not None and value and value["candidate_id"] != candidate_id:
        return None
    return value
