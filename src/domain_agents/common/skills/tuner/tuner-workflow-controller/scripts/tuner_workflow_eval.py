#!/usr/bin/env python3
"""Evaluate measured model rounds without importing an orchestration framework."""

import argparse
import json
import math
import sys
from pathlib import Path


def number(value, name, *, positive=False):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or (positive and value <= 0)):
        raise ValueError(f"invalid {name}")
    return float(value)


def evaluate(brief, records, policy=None, checkpoint=None):
    """Replay all rounds; claimed keep flags and claimed gains are never inputs."""
    try:
        return _evaluate(brief, records, policy or {}, checkpoint)
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        return {"action": "blocked", "directive": "restore_best",
                "reason": str(exc), "stop_reason": None}


def _evaluate(brief, records, policy, checkpoint):
    baseline = brief["baseline_reference"]["metrics"]
    noise = number(brief["baseline_reference"]["noise_band_pct"], "noise")
    if noise < 0:
        raise ValueError("negative noise")
    judge = brief["measurement_protocol"]["judge"]
    metric, op = judge["metric"], judge["op"]
    if op not in {">", ">=", "<", "<="}:
        raise ValueError("unsupported judge operator")
    lower = op in {"<", "<="}
    target = number(judge["value"], "target")
    original = number(baseline[metric], "baseline metric", positive=True)
    constraints = brief["objective"]["constraints"]
    for key in policy:
        if key not in {"max_rounds", "no_gain_rounds", "no_gain_pct", "continue_after_goal"}:
            raise ValueError(f"unknown policy: {key}")
    if "continue_after_goal" in policy and type(policy["continue_after_goal"]) is not bool:
        raise ValueError("continue_after_goal must be boolean")
    for key in ("max_rounds", "no_gain_rounds"):
        value = policy.get(key)
        if value is not None and (type(value) is not int or value < 1):
            raise ValueError(f"invalid {key}")
    threshold = number(policy.get("no_gain_pct", noise), "no_gain_pct")
    if threshold < 0:
        raise ValueError("negative no_gain_pct")
    if not isinstance(records, list) or (not records and checkpoint is None):
        raise ValueError("no completed model measurements")
    rounds = sorted(records, key=lambda r: r["round"])
    if [r["round"] for r in rounds] != list(range(1, len(rounds) + 1)):
        raise ValueError("round numbers must be contiguous from 1")
    best, best_round, no_gain = original, 0, 0
    trace = []
    for record in rounds:
        if type(record["round"]) is not int:
            raise ValueError("invalid round number")
        flags = [record[key] for key in (
            "precision_pass", "service_stable", "comparable", "load_verified")]
        if any(type(flag) is not bool for flag in flags):
            raise ValueError("measurement gates must be explicit booleans")
        if not record["comparable"] or not record["load_verified"]:
            raise ValueError(f"round {record['round']}: incomparable or unverified implementation")
        if not record["precision_pass"] or not record["service_stable"]:
            # Correctness failures must never require running a performance test.
            no_gain += 1
            trace.append({"round": record["round"], "directive": "rollback",
                          "increment_pct": None, "best_round": best_round})
            continue
        values = record["metrics"]
        current = number(values[metric], "candidate metric", positive=True)
        gain = ((best - current) / best if lower else (current - best) / best) * 100
        constraints_pass = True
        for axis, limit in constraints.get("latency_slo", {}).items():
            value = number(values[f"{axis}_ms"], axis, positive=True)
            constraints_pass &= value <= number(limit, "latency SLO", positive=True)
        for axis in constraints.get("no_regression_axes", []):
            key = f"{axis}_ms" if axis in {"ttft", "tpot", "itl"} else axis
            # The handoff contract defines a 5% relative latency regression gate.
            value = number(values[key], key, positive=True)
            reference = number(baseline[key], "regression baseline", positive=True)
            constraints_pass &= (value <= reference * 1.05 if key.endswith("_ms")
                                 else value >= reference * .95)
        valid = constraints_pass
        stable = valid and gain > noise
        directive = ("keep" if stable else "tentative" if valid and gain > 0
                     else "rollback")
        if stable:
            best, best_round = current, record["round"]
        no_gain = no_gain + 1 if not valid or gain <= max(threshold, noise) else 0
        trace.append({"round": record["round"], "directive": directive,
                      "increment_pct": gain, "best_round": best_round})
    latest = checkpoint if checkpoint is not None else rounds[-1]
    remaining = latest["candidates_remaining"]
    if remaining is not None and (type(remaining) is not int or remaining < 0):
        raise ValueError("invalid candidates_remaining")
    if type(latest["budget_exhausted"]) is not bool:
        raise ValueError("budget_exhausted must be boolean")
    reached = {">": best > target, ">=": best >= target,
               "<": best < target, "<=": best <= target}[op]
    # A baseline that already meets a target is not evidence of a new improvement.
    reason = None
    if latest["budget_exhausted"]:
        reason = "budget"
    elif best_round and reached and not policy.get("continue_after_goal", False):
        reason = "goal_reached"
    elif remaining == 0:
        reason = "candidates_exhausted"
    elif policy.get("max_rounds") and len(rounds) >= policy["max_rounds"]:
        reason = "max_rounds"
    elif policy.get("no_gain_rounds") and no_gain >= policy["no_gain_rounds"]:
        reason = "no_gain"
    directive = trace[-1]["directive"] if trace else "continue"
    return {"action": "stop" if reason else "continue",
            "directive": ("restore_best" if reason and (checkpoint is not None or directive != "keep")
                          else directive),
            "stop_reason": reason, "best_round": best_round, "best_metric": best,
            "cumulative_gain_pct": ((original - best) / original if lower
                                    else (best - original) / original) * 100,
            "consecutive_no_gain": no_gain, "rounds": trace}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--brief", required=True)
    parser.add_argument("--history", required=True, help="JSON array of model measurements")
    parser.add_argument("--policy", help="JSON object of explicitly declared loop limits")
    parser.add_argument("--checkpoint", help="Current candidate count and budget between measurements")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    try:
        def read(path):
            return json.loads(Path(path).read_text(encoding="utf-8"))
        verdict = evaluate(read(args.brief), read(args.history), read(args.policy) if args.policy else {},
                           read(args.checkpoint) if args.checkpoint else None)
    except (OSError, ValueError) as exc:
        verdict = {"action": "blocked", "directive": "restore_best", "reason": str(exc)}
    Path(args.output).write_text(json.dumps(verdict, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(verdict, ensure_ascii=False))
    return 2 if verdict["action"] == "blocked" else 0


if __name__ == "__main__":
    if any(arg == "--root" or arg.startswith("--root=") for arg in sys.argv[1:]):
        from legacy_artifact_eval import main as artifact_main

        raise SystemExit(artifact_main())
    raise SystemExit(main())
