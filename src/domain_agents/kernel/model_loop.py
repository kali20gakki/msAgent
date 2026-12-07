"""Kernel-local candidate accounting and verified model-loop termination."""

from __future__ import annotations

import hashlib
import json
import time
import runpy
from functools import lru_cache
from pathlib import Path

from .context import contained, digest
from .contracts import ContractError, atomic_json, read_json
from .config import load_config

RESERVE_SECONDS = 120
NORMAL_STATUSES = {"completed", "partial", "exhausted"}
OPEN_STATUSES = {"pending", "blocked"}
CLOSED_STATUSES = {"tested", "out_of_scope", "unavailable_source"}
OUTCOMES = {"gain", "no_gain", "precision_failed", "execution_failed"}
EVALUATOR = (Path(__file__).resolve().parents[1] / "common/skills/tuner/"
             "tuner-workflow-controller/scripts/tuner_workflow_eval.py")
FUSION_EVALUATOR = (EVALUATOR.parents[2] / "operator-fusion-analysis/scripts/fusion_candidate.py")


class SearchIncomplete(ContractError):
    """Search bookkeeping cannot establish full completion; patch proof is separate."""


def delivery_stop_report(context, result):
    """Only explicit search-policy gaps may become partial-delivery warnings."""
    try:
        validate_model_stop(context, result)
    except SearchIncomplete as exc:
        if result.get("status") not in {"completed", "partial"}:
            raise
        return [{"code": "search_incomplete", "detail": str(exc)}]
    return []


def _directory(context):
    return context.writable(context.evidence / "workflow")


def requires_model_loop(context):
    directory = _directory(context)
    return context.brief["resource_grant"] is not None or any(
        (directory / name).exists() for name in ("candidates.json", "model-history.json"))


def _text(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ContractError(f"model loop requires nonempty {field}")
    return value


def _evidence(context, refs, fingerprints):
    if not isinstance(refs, list) or not refs:
        raise ContractError("model loop requires nonempty evidence references")
    paths = []
    for ref in refs:
        _text(ref, "evidence path")
        if Path(ref).is_absolute() or ".." in ref.replace("\\", "/").split("/"):
            raise ContractError("model loop evidence must be relative to evidence_dir")
        path = contained(context.evidence, ref)
        if not path.is_file() or not path.stat().st_size:
            raise ContractError(f"model loop evidence missing or empty: {ref}")
        fingerprints[path.relative_to(context.evidence).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
        paths.append(path)
    return paths


def _candidates(context, ledger, fingerprints):
    if ledger.get("schema_version") != 1:
        raise ContractError("model loop candidate schema_version must be 1")
    _text(ledger.get("implementation"), "implementation fingerprint")
    coverage = ledger.get("coverage")
    if not isinstance(coverage, list):
        raise ContractError("model loop requires profiling coverage")
    nodes = (context.brief["resource_grant"] or context.brief["identity"]["hardware"])["nodes"]
    required = {(n["host"], card) for n in nodes for card in n["cards"]}
    covered = set()
    for entry in coverage:
        if not isinstance(entry, dict) or entry.get("status") not in {"profiled", "unknown"}:
            raise ContractError("invalid profiling coverage entry")
        cards = entry.get("cards")
        if not isinstance(entry.get("host"), str) or not isinstance(cards, list) or any(
                type(card) is not int for card in cards):
            raise ContractError("profiling coverage requires host and integer cards")
        pairs = {(entry["host"], card) for card in cards}
        if not pairs or not pairs.issubset(required):
            raise ContractError("profiling coverage references an ungranted node/card")
        if entry["status"] == "profiled":
            _evidence(context, entry.get("evidence"), fingerprints)
            covered.update(pairs)
    candidates = ledger.get("candidates")
    if not isinstance(candidates, list):
        raise ContractError("model loop candidates must be an array")
    seen, remaining = set(), 0
    for entry in candidates:
        if not isinstance(entry, dict):
            raise ContractError("invalid model loop candidate")
        candidate_id = _text(entry.get("id"), "candidate id")
        if candidate_id in seen:
            raise ContractError("duplicate model loop candidate id")
        seen.add(candidate_id)
        _text(entry.get("reason"), "candidate reason")
        status = _text(entry.get("status"), "candidate status")
        if status in OPEN_STATUSES:
            remaining += 1
        elif status in CLOSED_STATUSES:
            paths = _evidence(context, entry.get("evidence"), fingerprints)
            if status == "tested":
                # A prose ceiling estimate is not a completed candidate test.
                trials = [read_json(path) for path in paths if path.suffix == ".json"]
                trials = [trial for trial in trials if trial.get("candidate_id") == candidate_id
                          and isinstance(trial.get("outcome"), str) and trial["outcome"] in OUTCOMES]
                if not trials:
                    raise ContractError(f"tested candidate {candidate_id} requires a trial JSON")
                for trial in trials:
                    _evidence(context, trial.get("artifacts"), fingerprints)
        else:
            raise ContractError(f"invalid candidate status: {status}; use pending/blocked until evidenced")
    # Partial PD/rank coverage is unknown, never an empty search space.
    return remaining if required.issubset(covered) else None


def _inputs(context):
    directory = _directory(context)
    if context.brief["process"].get("budget_control") and context.remaining(allow_expired=True) <= RESERVE_SECONDS:
        # It is valid to run out of optimization time during initial profiling.
        # Unknown coverage must remain unknown, rather than pretend exhaustion.
        if not (directory / "candidates.json").exists():
            atomic_json(directory / "candidates.json", {"schema_version": 1,
                        "implementation": "baseline-not-profiled", "coverage": [], "candidates": []})
        if not (directory / "model-history.json").exists():
            atomic_json(directory / "model-history.json", [])
    ledger = read_json(directory / "candidates.json")
    history = json.loads((directory / "model-history.json").read_text(encoding="utf-8"))
    if not isinstance(history, list):
        raise ContractError("model-history must be a JSON array")
    fingerprints = {}
    remaining = _candidates(context, ledger, fingerprints)
    return ledger, history, remaining, fingerprints


@lru_cache(maxsize=1)
def _evaluator():
    return runpy.run_path(str(EVALUATOR))["evaluate"]


def _verdict(context, history, remaining, budget_exhausted, config, fingerprints, *, allow_running=False):
    quota = context.brief["process"].get("round_budget")
    verdict = _evaluator()(config["brief"], history,
                           policy={"continue_after_goal": True} if quota and quota.get("semantics") != "cap" else None, checkpoint={
        "candidates_remaining": remaining, "budget_exhausted": budget_exhausted})
    path = _directory(context) / "operator-attempts.json"
    account = read_json(path) if path.exists() else {"attempts": []}
    attempts = account.get("attempts")
    if not isinstance(attempts, list):
        raise ContractError("operator attempts must be an array")
    no_gain, assigned = 0, []
    options = config["options"]
    threshold = max(options["no_gain_pct"], context.brief["baseline_reference"]["noise_band_pct"])
    judge = config["judge"]
    best = config["brief"]["baseline_reference"]["metrics"][judge["metric"]]
    by_round = {r["round"]: r for r in history} if verdict["action"] != "blocked" else {}
    for index, attempt in enumerate(attempts, 1):
        if (not isinstance(attempt, dict) or type(attempt.get("attempt")) is not int
                or (not quota and attempt["attempt"] != index)
                or (quota and (attempt["attempt"] < 1 or index > 1 and attempt["attempt"] <= attempts[index - 2]["attempt"]))
                or not isinstance(attempt.get("candidate_id"), str)):
            raise ContractError("operator attempts must have contiguous numbers and candidate IDs")
        if attempt.get("state") == "aborted" and quota and quota.get("semantics") == "cap":
            from .round_budget import validate_aborted
            validate_aborted(context, attempt, history)
            assigned.extend(attempt["model_rounds"])
            continue
        if attempt.get("state") != "completed":
            if quota and allow_running and index == len(attempts) and attempt.get("state") == "running":
                # Preview adoption before operator-finish can verify final keep/rollback.
                continue
            raise SearchIncomplete("finish the running operator attempt before model delivery/evaluation")
        trial = read_json(_evidence(context, [attempt.get("trial")], fingerprints)[0])
        if trial.get("candidate_id") != attempt["candidate_id"] or trial.get("outcome") not in OUTCOMES:
            raise ContractError("operator attempt trial does not match candidate/outcome")
        _evidence(context, trial.get("artifacts"), fingerprints)
        _check_fusion_trial(context, attempt, trial, fingerprints)
        numbers = attempt.get("model_rounds")
        if not isinstance(numbers, list) or any(type(n) is not int or n < 1 or n > len(history) for n in numbers):
            raise ContractError("invalid operator attempt model_rounds")
        assigned.extend(numbers)
        after = best
        if numbers and verdict["action"] != "blocked":
            best_round = verdict["rounds"][numbers[-1] - 1]["best_round"]
            if best_round:
                after = by_round[best_round]["metrics"][judge["metric"]]
        # Aggregate the retained model gain over this whole operator task.
        # Repeated measurements and operator-only speedups do not reset the count.
        gain = ((best - after) if judge["op"] in {"<", "<="} else (after - best)) / best * 100
        improved = gain > threshold
        best = after
        no_gain = 0 if improved else no_gain + 1
    running_preview = bool(quota and allow_running and attempts and attempts[-1].get("state") == "running")
    if (assigned != list(range(1, len(history) + 1)) and not (
            running_preview and assigned == list(range(1, len(assigned) + 1))) and (
            attempts or options["max_rounds"] is not None or options["no_gain_rounds"] is not None)):
        raise ContractError("each model measurement must belong to exactly one completed operator attempt")
    if options["max_rounds"] is not None or options["no_gain_rounds"] is not None:
        ledger = read_json(_directory(context) / "candidates.json")
        accounted = {a["candidate_id"] for a in attempts}
        if any(c["status"] == "tested" and c["id"] not in accounted for c in ledger["candidates"]):
            raise ContractError("tested candidates require a completed operator attempt, including local failures")
    verdict.update(operator_attempts=len(attempts), consecutive_no_gain_operators=no_gain)
    if quota and verdict["action"] != "blocked":
        from .round_budget import state, tally
        progress = state(context)
        count = tally(context, attempts, history)
        if count != progress["completed_rounds"]:
            raise SearchIncomplete("operator account is not committed with the business round checkpoint")
        cap = quota.get("semantics") == "cap"
        limit = quota["assigned_rounds"]
        if cap and options["max_rounds"] is not None:
            limit = min(limit, options["max_rounds"]) if limit is not None else options["max_rounds"]
        attempt_limit = quota.get("attempt_limit")
        reason = ("budget" if budget_exhausted else ("max_rounds" if cap else "quota_fulfilled")
                  if limit is not None and count >= limit
                  else verdict.get("stop_reason") if cap and verdict["action"] == "stop"
                  else "no_gain" if cap and options["no_gain_rounds"] is not None and no_gain >= options["no_gain_rounds"]
                  else "candidates_exhausted" if remaining == 0
                  else "attempt_limit" if attempt_limit is not None and progress["attempts_started"] >= attempt_limit and not progress.get("active_attempt") else None)
        directive = verdict["rounds"][-1]["directive"] if verdict["rounds"] else "continue"
        if running_preview:
            verdict.update(action="continue", stop_reason=None, directive=directive,
                           completed_rounds=count, assigned_rounds=quota["assigned_rounds"],
                           finish_operator_required=True)
            return verdict
        verdict.update(action="stop" if reason else "continue", stop_reason=reason,
                       directive="restore_best" if reason else directive,
                       completed_rounds=count, assigned_rounds=quota["assigned_rounds"])
        return verdict
    if verdict["action"] == "continue":
        reason = ("max_rounds" if options["max_rounds"] is not None and len(attempts) >= options["max_rounds"]
                  else "no_gain" if options["no_gain_rounds"] is not None and no_gain >= options["no_gain_rounds"]
                  else None)
        if reason:
            verdict.update(action="stop", directive="restore_best", stop_reason=reason)
    # An incomplete search is not exhausted, but a documented lack of executable
    # work must not force an agent to idle until the wall-clock lease expires.
    handoff_path = _directory(context) / "blocked-handoff.json"
    if verdict["action"] == "continue" and handoff_path.exists():
        ledger = read_json(_directory(context) / "candidates.json")
        handoff = read_json(handoff_path)
        if handoff.get("ledger_sha256") != digest(ledger):
            raise ContractError("blocked handoff is stale; re-evaluate the current candidate ledger")
        _evidence(context, handoff.get("evidence"), fingerprints)
        if not attempts or handoff.get("attempts_sha256") != _attempts_digest(context):
            raise ContractError("blocked handoff requires completed operator work and current attempts")
        for candidate in ledger["candidates"]:
            if candidate["status"] == "pending":
                raise ContractError("blocked handoff cannot skip a pending operator candidate")
            if candidate["status"] in {"blocked", "unavailable_source"}:
                _evidence(context, candidate.get("evidence"), fingerprints)
        verdict.update(action="stop", directive="restore_best", stop_reason="blocked_candidates",
                       search_complete=False, limitation=handoff["reason"])
    return verdict


def request_handoff(context, reason, evidence):
    """Request an audited partial handoff; never shorten clocks or invent exhaustion."""
    if context.brief["process"].get("round_budget"):
        raise ContractError("frozen round allocation cannot be bypassed; report a real blocker as needs_input")
    _text(reason, "handoff reason")
    ledger, _, _, _ = _inputs(context)
    fingerprints = {}
    _evidence(context, evidence, fingerprints)
    account_path = _directory(context) / "operator-attempts.json"
    account = read_json(account_path) if account_path.exists() else {"attempts": []}
    if not account.get("attempts") or any(a.get("state") != "completed" for a in account["attempts"]):
        raise ContractError("blocked handoff requires at least one completed operator attempt")
    if any(c["status"] == "pending" for c in ledger["candidates"]):
        raise ContractError("pending candidates must be executed, not skipped for an estimated budget")
    for candidate in ledger["candidates"]:
        if candidate["status"] in {"blocked", "unavailable_source"}:
            _evidence(context, candidate.get("evidence"), fingerprints)
    atomic_json(_directory(context) / "blocked-handoff.json", {
        "reason": reason, "evidence": evidence, "ledger_sha256": digest(ledger),
        "attempts_sha256": _attempts_digest(context)})
    return evaluate_model_loop(context)


def _check_pre_edit_analysis(context, candidate, implementation):
    analysis = candidate.get("pre_edit_analysis")
    if not isinstance(analysis, dict) or analysis.get("route") != "fusion":
        return None
    if analysis.get("implementation") != implementation:
        raise ContractError("pre-edit analysis must match the current implementation")
    refs = [analysis.get("source_evidence"), analysis.get("development_brief")]
    fingerprints = {}
    _, _, chain_path, result_path = _evidence(
        context, refs + [analysis.get("chain"), analysis.get("assessment")], fingerprints
    )
    evaluator = runpy.run_path(str(FUSION_EVALUATOR))
    spec = read_json(chain_path)
    try:
        result = evaluator["analyze"](spec)
        result["evidence_files"] = evaluator["check_evidence_files"](spec, context.evidence)
    except (ValueError, OSError) as exc:
        raise ContractError(f"invalid fusion assessment: {exc}") from exc
    if result != read_json(result_path):
        raise ContractError("fusion assessment does not match the current chain and evidence")
    decision = result["decision"]
    if result["feasibility"] != "verified":
        raise ContractError(f"fusion assessment is {decision}; resolve it before operator-start")
    return {"route": "fusion", "decision": decision, "analysis_sha256": digest(analysis),
            "evidence_sha256": fingerprints}


def start_operator(context, candidate_id, *, next_estimate=None):
    quota = context.brief["process"].get("round_budget")
    path = _directory(context) / "operator-attempts.json"
    if quota and path.exists():
        account = read_json(path)
        if account.get("attempts") and account["attempts"][-1]["state"] == "running":
            if account["attempts"][-1]["candidate_id"] == candidate_id:
                return account["attempts"][-1]
            raise ContractError("another operator attempt is running")
    if context.brief["process"].get("budget_control"):
        from .budget import previous_estimate
        next_estimate = next_estimate or previous_estimate(context, candidate_id)
        if next_estimate is not None and next_estimate["candidate_id"] != candidate_id:
            raise ContractError("next-round estimate belongs to another candidate")
    verdict = evaluate_model_loop(context, next_estimate=next_estimate)
    if verdict["action"] != "continue":
        raise ContractError(f"cannot start another operator: {verdict['action']} / {verdict.get('stop_reason')}")
    ledger = read_json(_directory(context) / "candidates.json")
    candidate = next((c for c in ledger["candidates"]
                      if c["id"] == candidate_id and c["status"] in OPEN_STATUSES), None)
    if candidate is None:
        raise ContractError("operator must be a pending/blocked candidate in the current ledger")
    analysis_receipt = _check_pre_edit_analysis(context, candidate, ledger["implementation"])
    path = _directory(context) / "operator-attempts.json"
    account = read_json(path) if path.exists() else {"attempts": []}
    entry = {"attempt": len(account["attempts"]) + 1, "candidate_id": candidate_id, "state": "running", "started_epoch": time.time(),
             "starting_implementation": ledger["implementation"]}
    if analysis_receipt is not None:
        entry["pre_edit_analysis"] = analysis_receipt
    if quota:
        from .round_budget import operator_identity, start_attempt
        identity = operator_identity(candidate)
        if any(a.get("business_round_no") is not None and a.get("operator_identity") == identity for a in account["attempts"]):
            raise ContractError("hotspot already consumed a business round")
        completed = [a for a in account["attempts"] if a.get("business_round_no") is not None]
        if completed:
            previous = read_json(_evidence(context, [completed[-1]["trial"]], {})[0])["integration"]
            if ledger["implementation"] != previous["effective_implementation"]:
                raise ContractError("refresh profiling for the retained implementation before selecting the next hotspot")
        active = start_attempt(context, candidate_id, identity)
        entry.update(attempt=active["attempt"], operator_identity=identity, business_round_no=None)
    account["attempts"].append(entry)
    atomic_json(path, account)
    from .progress import runtime_account
    runtime_account(context, entry=entry)
    return entry


def finish_operator(context, trial_ref, model_rounds, *, aborted=False):
    path = _directory(context) / "operator-attempts.json"
    account = read_json(path)
    quota = context.brief["process"].get("round_budget")
    final_state = "aborted" if aborted else "completed"
    if aborted and (not quota or quota.get("semantics") != "cap"):
        raise ContractError("operator-abort requires cooperative budget control")
    if quota and account.get("attempts") and account["attempts"][-1].get("state") == final_state:
        last = account["attempts"][-1]
        if last.get("trial") == trial_ref and last.get("model_rounds") == model_rounds:
            from .round_budget import state, publish_attempt
            if state(context).get("active_attempt") is not None:
                publish_attempt(context, account)
            return last
    if not account.get("attempts") or account["attempts"][-1]["state"] != "running":
        raise ContractError("no running operator attempt")
    entry = account["attempts"][-1]
    fingerprints = {}
    trial = read_json(_evidence(context, [trial_ref], fingerprints)[0])
    if trial.get("candidate_id") != entry["candidate_id"] or trial.get("outcome") not in OUTCOMES:
        raise ContractError("trial candidate/outcome does not match the running attempt")
    _evidence(context, trial.get("artifacts"), fingerprints)
    _check_fusion_trial(context, entry, trial, fingerprints)
    history = json.loads((_directory(context) / "model-history.json").read_text(encoding="utf-8"))
    assigned = [n for a in account["attempts"][:-1] for n in a["model_rounds"]]
    if (not isinstance(model_rounds, list) or any(type(n) is not int for n in model_rounds)
            or assigned + model_rounds != list(range(1, len(history) + 1))):
        raise ContractError("model_rounds must assign all new measurements exactly once in order")
    if aborted and model_rounds:
        raise ContractError("measured integration must use operator-finish; abort is for an incomplete unmeasured operator")
    if trial["outcome"] == "gain" and (not model_rounds or aborted):
        raise ContractError("operator gain is not a model gain; attach model measurements or report no_gain")
    entry.update(state=final_state, trial=trial_ref, model_rounds=model_rounds, ended_epoch=time.time())
    if quota:
        from .round_budget import state, validate_completed, publish_attempt
        if aborted:
            from .round_budget import validate_aborted
            validate_aborted(context, entry, history)
        elif validate_completed(context, entry, trial, history):
            entry["business_round_no"] = state(context)["completed_rounds"] + 1
        publish_attempt(context, account)
        from .progress import runtime_account
        runtime_account(context, entry=entry)
        from .knowledge import observe_trial
        observe_trial(context, trial)
        return entry
    atomic_json(path, account)
    from .progress import runtime_account
    runtime_account(context, entry=entry)
    from .knowledge import observe_trial
    observe_trial(context, trial)
    return entry


def _check_fusion_trial(context, entry, trial, fingerprints):
    if entry.get("pre_edit_analysis", {}).get("route") != "fusion":
        return
    if trial["outcome"] not in {"gain", "no_gain"}:
        return
    path = _evidence(context, [trial.get("paired_performance")], fingerprints)[0]
    spec = read_json(path)
    if not isinstance(spec, dict) or spec.get("candidate_id") != entry["candidate_id"]:
        raise ContractError("paired performance candidate differs from the running attempt")
    checker = FUSION_EVALUATOR.with_name("check_paired_performance.py")
    try:
        checked = runpy.run_path(str(checker))["check"](spec, context.evidence)
    except (ValueError, OSError) as exc:
        raise ContractError(f"invalid fusion paired performance: {exc}") from exc
    for files in checked["evidence_files"].values():
        fingerprints.update(files)


def evaluate_model_loop(context, *, next_estimate=None):
    """Compute candidate count and wall-clock budget; never consume claimed totals."""
    ledger, history, remaining, fingerprints = _inputs(context)
    directory = _directory(context)
    registry_path = directory / "candidate-registry.json"
    registry = read_json(registry_path) if registry_path.exists() else {}
    previous = set(registry.get(ledger["implementation"], []))
    current = {entry["id"] for entry in ledger["candidates"]}
    if not previous.issubset(current):
        raise ContractError("model loop cannot remove previously registered candidates from the same implementation")
    registry[ledger["implementation"]] = sorted(current)
    atomic_json(registry_path, registry)
    remaining_s = context.remaining(allow_expired=True)
    budget = remaining_s <= RESERVE_SECONDS
    config = load_config(context)
    verdict = _verdict(context, history, remaining, budget, config, fingerprints, allow_running=True)
    if context.brief["process"].get("budget_control"):
        from .budget import apply
        path = directory / "operator-attempts.json"
        attempts = read_json(path)["attempts"] if path.exists() else []
        verdict = apply(context, verdict, attempts, next_estimate=next_estimate)
    atomic_json(directory / "effective-kernel-config.json", {k: v for k, v in config.items() if k != "brief"})
    atomic_json(directory / "decision.json", verdict)
    receipt = {"brief_sha256": digest(context.brief), "ledger_sha256": digest(ledger),
               "history_sha256": digest(history), "evidence_sha256": fingerprints,
               "config_sha256": digest(config), "attempts_sha256": _attempts_digest(context),
               "evaluator_sha256": hashlib.sha256(EVALUATOR.read_bytes()).hexdigest(),
               "candidates_remaining": remaining, "budget_exhausted": budget,
               "remaining_s": remaining_s if remaining_s != float("inf") else None, "verdict": verdict,
               "next_round_estimate": next_estimate}
    atomic_json(directory / "decision-receipt.json", receipt)
    if context.brief["process"].get("budget_control") and verdict["action"] == "stop":
        from .round_budget import state
        if state(context).get("active_attempt") is None:
            # Keep the terminal decision in the existing recoverable snapshot.
            # The checkpoint sequence is independent of completed business rounds.
            from .checkpoints import _read, _publish, _store
            from .lifecycle import exclusive_lock
            with exclusive_lock(_store(context) / "write.lock"):
                saved = _read(context)
                _publish(context, saved["round"] + 1, saved["decision"], "Budget stop evaluated",
                         saved["evidence"], saved["plan_ref"], saved["plan_sha256"], saved["source_dirs"],
                         saved["best_round"], model_best_round=saved.get("model_best_round"), round_budget=state(context))
    from .progress import runtime_account
    runtime_account(context, verdict=verdict)
    return verdict


def _attempts_digest(context):
    path = _directory(context) / "operator-attempts.json"
    return digest(read_json(path)) if path.exists() else None


def validate_model_stop(context, result):
    """Recompute the verdict before normal delivery, including negative exhausted."""
    if context.brief["process"].get("round_budget") is not None:
        from .round_budget import usage
        from domain_agents.common.round_budget import validate_usage
        reported = validate_usage(result.get("round_usage"))
        if reported != usage(context, reason=reported["shortfall_reason"]):
            raise ContractError("delivery round_usage differs from committed checkpoint")
        if result.get("status") == "partial" and reported["shortfall_reason"] == "partial_delivery":
            raise SearchIncomplete("verified partial delivery before full search completion")
        if result.get("status") in {"failed", "needs_input"}:
            expected_reason = "needs_input" if result["status"] == "needs_input" else "execution_failed"
            if reported["quota_status"] != "fulfilled" and reported["shortfall_reason"] != expected_reason:
                raise ContractError("failure status differs from round shortfall reason")
            return
        if result.get("status") in NORMAL_STATUSES and not requires_model_loop(context):
            raise SearchIncomplete("normal quota delivery requires the persisted model loop")
    if result.get("status") not in NORMAL_STATUSES or not requires_model_loop(context):
        return
    directory = _directory(context)
    if not (directory / "decision-receipt.json").is_file():
        raise SearchIncomplete("workflow-evaluate stop receipt missing; verified patches may be delivered as partial")
    try:
        receipt = read_json(directory / "decision-receipt.json")
        if type(receipt.get("budget_exhausted")) is not bool:
            raise ContractError("model loop receipt requires a boolean budget state")
        ledger, history, remaining, fingerprints = _inputs(context)
        config = load_config(context)
        verdict = _verdict(context, history, remaining, receipt.get("budget_exhausted") is True, config, fingerprints)
        if context.brief["process"].get("budget_control"):
            from .budget import apply
            account = read_json(directory / "operator-attempts.json") if (directory / "operator-attempts.json").exists() else {"attempts": []}
            verdict = apply(context, verdict, account["attempts"], next_estimate=receipt.get("next_round_estimate"),
                            now=receipt["verdict"]["evaluated_epoch"])
        expected = {"brief_sha256": digest(context.brief), "ledger_sha256": digest(ledger),
                    "history_sha256": digest(history), "evidence_sha256": fingerprints,
                    "evaluator_sha256": hashlib.sha256(EVALUATOR.read_bytes()).hexdigest(),
                    "candidates_remaining": remaining}
        expected.update(config_sha256=digest(config), attempts_sha256=_attempts_digest(context))
        if any(receipt.get(key) != value for key, value in expected.items()):
            raise SearchIncomplete("model loop stop receipt is stale or inputs/evidence changed")
        budget = context.remaining(allow_expired=True) <= RESERVE_SECONDS
        # A receipt issued before a new deadline/resume must not claim budget stop.
        if receipt.get("budget_exhausted") and not budget:
            raise SearchIncomplete("model loop budget stop no longer matches the actual deadline")
        if verdict != receipt.get("verdict") or verdict != read_json(directory / "decision.json"):
            raise ContractError("model loop stop verdict does not match replay")
        if verdict.get("action") != "stop":
            raise SearchIncomplete("model loop requires continue: execute directive and return to E/G")
        if verdict.get("stop_reason") == "blocked_candidates" and result.get("status") in {"completed", "exhausted"}:
            raise SearchIncomplete("blocked handoff is partial or needs_input, never completed/full search")
        if context.brief["process"].get("round_budget") and reported["quota_status"] != "fulfilled":
            reason = {"budget": "time_exhausted"}.get(verdict["stop_reason"], verdict["stop_reason"])
            if reported["shortfall_reason"] != reason:
                raise SearchIncomplete("round shortfall reason differs from evaluated stop")
    except SearchIncomplete:
        raise
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise ContractError(f"normal model delivery requires workflow-evaluate stop: {exc}") from exc
