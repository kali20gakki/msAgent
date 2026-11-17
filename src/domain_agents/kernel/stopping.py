"""Invoke the shared standalone stopping evaluator with measured domain history."""

import sys
from pathlib import Path

from .contracts import ContractError, atomic_json, read_json
from .execution import run_command


def evaluate(context, plan, summary):
    # The shared skill ships beside resources in the source checkout. An installed
    # caller may supply its explicitly authorized copy as stop_evaluator_file.
    configured = plan.get("stop_evaluator_file")
    if configured:
        script = context.evidence_reference(configured)
    else:
        from importlib.resources import files

        script = Path(str(files("domain_agents.kernel"))) / (
            "skills/operator/ops-performance-tuning/scripts/stop_condition_eval.py"
        )
    if not script.is_file():
        raise ContractError("standalone stop evaluator is missing; deploy its skill and provide stop_evaluator_file")
    noise = context.brief["baseline_reference"]["noise_band_pct"]
    # Supply all thresholds explicitly, so the skill's historical 5% default
    # never silently replaces the invocation's measured noise band.
    rounds = []
    best = read_json(context.evidence / "tests/baseline/validation.json")["kernel_avg_us"]
    history = sorted((context.evidence / "tests").glob("candidate-*/validation.json"),
                     key=lambda path: int(path.parent.name.split("-")[1]))
    for record in history:
        value = read_json(record)
        delta = (value["kernel_avg_us"] / best - 1) * 100 if value.get("ok") else None
        rounds.append({"round": len(rounds) + 1, "precision": "pass" if value.get("precision_pass") else "fail",
                       "delta_pct": delta, "in_noise": not value.get("selection", {}).get("stable_gain", False)})
        if value.get("selection", {}).get("kept"):
            best = value["kernel_avg_us"]
    state = {"goal": {"metric": "kernel_avg_us", "direction": "lower", "goal_pct": None, "noise_band_pct": noise},
             "rounds": rounds, "candidates": plan.get("candidates", {"remaining": None, "exhausted": None}),
             "hardware_limit_evidence": None, "budget": {}}
    config = {"stop_conditions": {"noise_band_pct": noise, "max_consecutive_no_gain": 2,
                                  "hardware_limit_evidence": False, "max_rounds": None}}
    # Rule hits are preserved even when the local keeper retains a small gain.
    directory = context.evidence / "tests" / summary["label"]
    atomic_json(directory / "stop-state.json", state)
    atomic_json(directory / "stop-config.json", config)
    output = directory / "stop-skill-verdict.json"
    outcome = run_command([sys.executable, str(script), "--state", str(directory / "stop-state.json"),
                          "--config", str(directory / "stop-config.json"), "--output", str(output)],
                          cwd=context.workspace, log_path=directory / "stop.log",
                          timeout_sec=min(5, context.remaining()))
    if outcome.get("timed_out") or outcome.get("returncode") not in {0, 1} or not output.is_file():
        raise ContractError("standalone stopping evaluator failed")
    verdict = read_json(output)
    action = verdict.get("action")
    if action not in {"continue", "rollback_and_next", "rollback_and_stop", "stop", "recollect"}:
        raise ContractError("stop evaluator returned an unsupported action")
    # The old skill treats an unspecified goal as "any gain above noise".
    # This invocation has no kernel target: an E2E objective is not one. Keep
    # the raw verdict, but do not turn the first stable gain into early success.
    hits = verdict.get("rule_hits")
    if not isinstance(hits, list) or any(not isinstance(hit, dict) for hit in hits):
        raise ContractError("stop evaluator did not return structured rule hits")
    effective_hits = []
    for hit in hits:
        if hit.get("rule") == "goal_reached":
            hit = {**hit, "hit": False, "detail": "No kernel target was declared; stable gain alone does not terminate tuning."}
        effective_hits.append(hit)
    if action == "stop" and any(hit.get("rule") == "goal_reached" and hit.get("hit") for hit in hits):
        remaining = {hit.get("rule") for hit in effective_hits if hit.get("hit")}
        if remaining & {"precision_gate", "consecutive_no_gain", "candidates_exhausted",
                        "budget_max_rounds", "time_budget_exhausted"}:
            action = "rollback_and_stop"
        elif "hardware_limit_evidence" in remaining:
            action = "stop"
        elif remaining:
            raise ContractError("stop evaluator returned an unknown stopping rule")
        else:
            action = "continue"
    verdict = {**verdict, "action": action, "rule_hits": effective_hits,
               "adapter": "kernel-no-implicit-goal-v1", "reason": (
                   "No implicit kernel goal; decision follows the remaining stopping rules. "
                   f"Original evaluator: {verdict.get('reason', '')}")}
    atomic_json(directory / "stop-verdict.json", verdict)
    return {"state": state, "verdict": verdict, "action": action, "source": str(script)}
