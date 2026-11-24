"""Verified Kernel business rounds using the existing task account and checkpoint."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from dataclasses import replace
from pathlib import Path

from .context import KernelContext, contained, digest
from .contracts import ContractError, atomic_json, read_json


def allocation(context):
    return context.brief["process"].get("round_budget")


def initial(context):
    grant = allocation(context)
    control = context.brief["process"].get("budget_control")
    return {"allocation_id": grant["allocation_id"], "assigned_rounds": grant["assigned_rounds"],
            **({"time_budget": control} if control else {}),
            "completed_rounds": 0, "attempts_started": 0, "active_attempt": None, "turns_used": 0}


def state(context):
    from .checkpoints import _read
    saved = _read(context)
    if saved is None or "round_budget" not in saved:
        raise ContractError("round allocation requires an initialized checkpoint")
    value = saved["round_budget"]
    grant = allocation(context)
    if (value["allocation_id"], value["assigned_rounds"]) != (grant["allocation_id"], grant["assigned_rounds"]):
        raise ContractError("checkpoint round allocation mismatch")
    if type(value["completed_rounds"]) is not int or not 0 <= value["completed_rounds"] <= (grant["assigned_rounds"] if grant["assigned_rounds"] is not None else float("inf")):
        raise ContractError("invalid completed business rounds")
    if type(value.get("attempts_started")) is not int or not value["completed_rounds"] <= value["attempts_started"] <= (grant["attempt_limit"] if grant["attempt_limit"] is not None else float("inf")):
        raise ContractError("invalid cumulative operator attempts")
    if type(value.get("turns_used")) is not int or not 0 <= value["turns_used"] <= (float("inf") if context.brief["process"].get("budget_control") else context.brief["process"]["budget"]["max_turns"]):
        raise ContractError("invalid shared turn usage")
    active = value.get("active_attempt")
    if active is not None and (not isinstance(active, dict) or active.get("attempt") != value["attempts_started"]
                               or not isinstance(active.get("candidate_id"), str) or not isinstance(active.get("identity"), str)):
        raise ContractError("invalid active operator attempt")
    return value


def update_metadata(context, update):
    from .checkpoints import _read, _store, LATEST_NAME
    from .lifecycle import exclusive_lock
    with exclusive_lock(_store(context) / "write.lock"):
        saved = _read(context)
        value = dict(state(context))
        update(value)
        saved["round_budget"] = value
        atomic_json(_store(context) / LATEST_NAME, {**saved, "checksum": digest(saved)})
        return value


def start_attempt(context, candidate_id, identity):
    def update(value):
        active = value.get("active_attempt")
        if active is not None:
            if active["candidate_id"] != candidate_id or active["identity"] != identity:
                raise ContractError("finish or recover the active operator before selecting another")
            return
        if value["assigned_rounds"] is not None and value["completed_rounds"] >= value["assigned_rounds"]:
            raise ContractError("business round allocation already fulfilled")
        if allocation(context)["attempt_limit"] is not None and value["attempts_started"] >= allocation(context)["attempt_limit"]:
            raise ContractError("operator attempt limit reached")
        value["attempts_started"] += 1
        value["active_attempt"] = {"attempt": value["attempts_started"],
                                   "candidate_id": candidate_id, "identity": identity}
    return update_metadata(context, update)["active_attempt"]


def operator_identity(candidate):
    identity = candidate.get("operator_identity")
    if not isinstance(identity, dict) or set(identity) != {"entrypoint", "implementation_scope"}:
        raise ContractError("round candidates require operator_identity: entrypoint, implementation_scope")
    if any(not isinstance(v, str) or not v.strip() for v in identity.values()):
        raise ContractError("operator identity fields must be nonempty")
    return digest({k: v.strip().replace("\\", "/") for k, v in identity.items()})


def legacy_rollbacks(context, history):
    """Preserve pre-upgrade gate decisions for the immutable committed prefix only."""
    from .checkpoints import _read

    saved = _read(context)
    if saved is None or not saved["round_budget"]["completed_rounds"]:
        return set()
    base = context.evidence / "workflow"
    account_path = base / "operator-attempts.json"
    history_path = base / "model-history.json"

    def snapshot(path):
        entry = saved["entries"].get(path.relative_to(context.workspace).as_posix(), {})
        if "sha256" not in entry:
            raise ContractError("missing committed model round evidence")
        blob = context.workspace / ".kernel-checkpoints/objects" / entry["sha256"]
        # verify_usage stages checkpoint files and has already checked their hashes.
        data = (blob if blob.is_file() else path).read_bytes()
        if hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise ContractError("committed model round evidence changed")
        return json.loads(data)

    committed = snapshot(account_path)["attempts"]
    legacy = [a for a in committed if a.get("business_round_no") is not None
              and "adoption_policy" not in a]
    if not legacy:
        return set()
    original = snapshot(history_path)
    end = min(len(history), max(a["model_rounds"][-1] for a in legacy))
    if original[:end] != history[:end]:
        raise ContractError("committed legacy model measurements changed")
    from .config import _recipe
    from .model_loop import ANCHOR, _directory

    # Replay only the old gate outcomes sealed in the committed prefix. A multi-
    # measurement trial can roll its last measurement back to an earlier keep.
    # Its final decision alone cannot reconstruct which earlier rounds it kept.
    _, _, _, options = _recipe(context)
    anchor = snapshot(_directory(context) / ANCHOR)["accuracy"]["value"]
    max_drop = options.get("accuracy_max_drop_pp", 3.0)
    max_truncated = options.get("accuracy_max_truncated_pct", 5.0)
    rejected = set()
    for attempt in legacy:
        for number in attempt["model_rounds"]:
            if number > end:
                break
            record = original[number - 1]
            if record["precision_pass"] is not True:
                continue
            reading = record["accuracy"]
            if (reading["validity"] != "VERIFIED"
                    or anchor - reading["value"] > max_drop + 1e-9
                    or reading["truncated_samples"] / reading["num_samples"] * 100 > max_truncated + 1e-9):
                rejected.add(number)
    return rejected


def validate_completed(context, attempt, trial, history):
    """A local failed attempt is not a round; integration requires explicit evidence."""
    numbers = attempt["model_rounds"]
    if (not isinstance(numbers, list) or any(type(n) is not int or not 1 <= n <= len(history) for n in numbers)
            or numbers != sorted(set(numbers))):
        raise ContractError("invalid business round model measurement references")
    if not numbers:
        return False
    from .model_loop import _evidence
    integration = trial.get("integration")
    if not isinstance(integration, dict):
        raise ContractError("business round requires trial.integration verification")
    for flag in ("load_verified", "comparable", "final_state_verified"):
        if integration.get(flag) is not True:
            raise ContractError(f"business round integration.{flag} must be true")
    if integration.get("decision") not in {"keep", "rollback"}:
        raise ContractError("business round requires keep or verified rollback")
    if not isinstance(integration.get("effective_implementation"), str) or not integration["effective_implementation"].strip():
        raise ContractError("business round requires effective implementation fingerprint")
    _evidence(context, integration.get("artifacts"), {})
    for number in numbers:
        record = history[number - 1]
        if record.get("load_verified") is not True or record.get("comparable") is not True or record.get("service_stable") is not True:
            raise ContractError("invalid integration measurement cannot consume a round")
    from .model_loop import _evaluator
    from .config import load_config
    verdict = _evaluator()(load_config(context)["brief"], history[:numbers[-1]],
                           policy={"continue_after_goal": True},
                           checkpoint={"candidates_remaining": 1, "budget_exhausted": False})
    if verdict["action"] == "blocked":
        raise ContractError("invalid integration adoption evidence")
    expected = "keep" if verdict["rounds"][-1]["directive"] == "keep" else "rollback"
    if integration["decision"] != expected:
        raise ContractError("integration decision differs from measured adoption rule")
    if trial["outcome"] == "execution_failed":
        raise ContractError("execution failure cannot consume a business round")
    return True


def validate_aborted(context, attempt, history):
    """An interrupted operator is saved with verified rollback, without a round."""
    from .model_loop import _evidence
    trial = read_json(_evidence(context, [attempt.get("trial")], {})[0])
    integration = trial.get("integration", {})
    if (trial.get("candidate_id") != attempt["candidate_id"] or trial.get("outcome") == "gain"
            or integration.get("decision") != "rollback" or integration.get("final_state_verified") is not True
            or not attempt.get("starting_implementation")
            or integration.get("effective_implementation") != attempt["starting_implementation"]
            or attempt.get("business_round_no") is not None):
        raise ContractError("aborted operator requires verified rollback to its starting implementation")
    _evidence(context, trial.get("artifacts"), {})
    _evidence(context, integration.get("artifacts"), {})
    numbers = attempt.get("model_rounds")
    if numbers != []:
        raise ContractError("aborted operator must not contain completed model measurements")


def tally(context, attempts, history):
    from .model_loop import _evidence
    seen, completed, measurements = set(), 0, []
    for attempt in attempts:
        if attempt.get("state") == "aborted":
            validate_aborted(context, attempt, history)
        if attempt.get("state") in {"completed", "aborted"}:
            numbers = attempt.get("model_rounds")
            if not isinstance(numbers, list) or any(type(n) is not int for n in numbers):
                raise ContractError("invalid completed operator measurement references")
            measurements.extend(numbers)
            if measurements != list(range(1, len(measurements) + 1)) or len(measurements) > len(history):
                raise ContractError("operator measurements must be assigned once in order")
        number = attempt.get("business_round_no")
        if number is None:
            continue
        if attempt.get("state") != "completed" or type(number) is not int or number != completed + 1:
            raise ContractError("business round numbers must be contiguous and completed")
        trial = read_json(_evidence(context, [attempt.get("trial")], {})[0])
        if trial.get("candidate_id") != attempt.get("candidate_id"):
            raise ContractError("trial identity differs from completed operator")
        if not validate_completed(context, attempt, trial, history):
            raise ContractError("local attempt cannot be counted as an integrated business round")
        identity = attempt.get("operator_identity")
        if not isinstance(identity, str) or identity in seen:
            raise ContractError("duplicate or missing business operator identity")
        seen.add(identity)
        completed += 1
    return completed


def publish_attempt(context, account):
    """Commit task account, code and count through one existing checkpoint publication."""
    from .checkpoints import _read, _store, _publish
    from .lifecycle import exclusive_lock
    with exclusive_lock(_store(context) / "write.lock"):
        saved = _read(context)
        value = dict(state(context))
        history = json.loads((context.evidence / "workflow/model-history.json").read_text(encoding="utf-8"))
        completed = tally(context, account["attempts"], history)
        if not value["completed_rounds"] <= completed <= min(value["assigned_rounds"] if value["assigned_rounds"] is not None else float("inf"), value["completed_rounds"] + 1):
            raise ContractError("invalid business round increment")
        value.update(completed_rounds=completed, active_attempt=None)
        atomic_json(context.evidence / "workflow/operator-attempts.json", account)
        _publish(context, saved["round"] + 1, saved["decision"], "Operator attempt committed",
                 saved["evidence"], saved["plan_ref"], saved["plan_sha256"], saved["source_dirs"],
                 saved["best_round"], model_best_round=saved.get("model_best_round"), round_budget=value)


def usage(context, *, reason=None):
    value = state(context)
    if allocation(context).get("semantics") == "cap":
        return {"allocation_id": value["allocation_id"], "assigned_rounds": value["assigned_rounds"],
                "completed_rounds": value["completed_rounds"], "quota_status": "finished" if reason else "running",
                "shortfall_reason": reason, "state_ref": ".kernel-checkpoints/latest.json"}
    fulfilled = value["completed_rounds"] == value["assigned_rounds"]
    return {"allocation_id": value["allocation_id"], "assigned_rounds": value["assigned_rounds"],
            "completed_rounds": value["completed_rounds"],
            "quota_status": "fulfilled" if fulfilled else "unfulfilled",
            "shortfall_reason": None if fulfilled else reason or "execution_failed",
            "state_ref": ".kernel-checkpoints/latest.json"}


def validate_snapshot_progress(context, previous, new):
    """Later local checkpoints cannot erase committed business work."""
    from .checkpoints import _store
    account_path = context.evidence / "workflow/operator-attempts.json"
    account = read_json(account_path) if account_path.exists() else {"attempts": []}
    history_path = context.evidence / "workflow/model-history.json"
    history = json.loads(history_path.read_text(encoding="utf-8")) if history_path.exists() else []
    if tally(context, account["attempts"], history) != new["round_budget"]["completed_rounds"]:
        raise ContractError("checkpoint completed_rounds differs from validated operator account")
    if previous is None:
        return
    old = previous["round_budget"]
    if (new["round_budget"]["completed_rounds"] < old["completed_rounds"]
            or new["round_budget"]["attempts_started"] < old["attempts_started"]):
        raise ContractError("checkpoint cannot decrease cumulative round usage")
    relative = account_path.relative_to(context.workspace).as_posix()
    entry = previous["entries"].get(relative)
    if entry is None:
        return
    old_data = json.loads((_store(context) / "objects" / entry["sha256"]).read_text(encoding="utf-8"))
    history_key = history_path.relative_to(context.workspace).as_posix()
    history_entry = previous["entries"].get(history_key)
    if history_entry:
        old_history = json.loads((_store(context) / "objects" / history_entry["sha256"]).read_text(encoding="utf-8"))
        committed_end = max((n for a in old_data["attempts"] if a.get("business_round_no") is not None
                             for n in a["model_rounds"]), default=0)
        if history[:committed_end] != old_history[:committed_end]:
            raise ContractError("checkpoint cannot change committed model measurements")
    by_number = {a.get("business_round_no"): a for a in account["attempts"] if a.get("business_round_no") is not None}
    for attempt in old_data["attempts"]:
        number = attempt.get("business_round_no")
        if number is None:
            continue
        if by_number.get(number) != attempt:
            raise ContractError("checkpoint cannot change a committed business round")
        trial_path = context.evidence / attempt["trial"]
        trial = read_json(trial_path)
        refs = [attempt["trial"], *trial["artifacts"], *trial["integration"]["artifacts"]]
        for ref in refs:
            key = (context.evidence / ref).relative_to(context.workspace).as_posix()
            if previous["entries"].get(key) != new["entries"].get(key):
                raise ContractError("checkpoint cannot replace committed trial evidence")


def verify_usage(brief, run_root, claimed=None):
    """Read evidence versions from the published snapshot, never the dirty workspace."""
    from .checkpoints import _read, _store
    from .model_loop import _inputs, RESERVE_SECONDS
    context = KernelContext.from_brief(brief, Path(run_root))
    workspace = context.workspace
    if claimed is not None and claimed["state_ref"] != ".kernel-checkpoints/latest.json":
        raise ContractError("unexpected Kernel round state reference")
    saved = _read(context)
    if saved is None:
        raise ContractError("missing published checkpoint")
    reason = claimed["shortfall_reason"] if claimed else None
    if reason == "time_exhausted":
        if not (workspace / ".kernel-local-session.json").is_file():
            raise ContractError("time exhaustion requires the original session record")
        if context.remaining(allow_expired=True) > RESERVE_SECONDS:
            raise ContractError("time exhaustion differs from the original deadline")
    with tempfile.TemporaryDirectory(prefix="kernel-round-verify-") as directory:
        staging = Path(directory).resolve()
        evidence_rel = context.evidence.relative_to(workspace)
        for name, entry in saved["entries"].items():
            path = Path(name)
            if path.is_absolute() or ".." in path.parts:
                raise ContractError("invalid checkpoint entry")
            if "sha256" not in entry:
                continue
            blob = _store(context) / "objects" / entry["sha256"]
            with blob.open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != entry["sha256"]:
                raise ContractError("checkpoint evidence corrupted")
            if not path.is_relative_to(evidence_rel):
                continue
            dest = contained(staging, path)
            dest.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(blob, dest)
            except OSError:
                shutil.copyfile(blob, dest)
        atomic_json(staging / ".kernel-checkpoints/latest.json", {**saved, "checksum": digest(saved)})
        view = replace(context, workspace=staging, evidence=staging / evidence_rel, scratch=staging / "scratch")
        account_path = view.evidence / "workflow/operator-attempts.json"
        account = read_json(account_path) if account_path.exists() else {"attempts": []}
        count = state(view)["completed_rounds"]
        if (view.evidence / "workflow/candidates.json").exists():
            _, history, remaining, fingerprints = _inputs(view)
            if tally(view, account["attempts"], history) != count:
                raise ContractError("checkpoint count differs from operator account")
            if reason == "candidates_exhausted" and (remaining != 0 or state(view).get("active_attempt")):
                raise ContractError("candidate exhaustion is not evidenced")
        elif count or reason == "candidates_exhausted" or any(a.get("business_round_no") is not None for a in account["attempts"]):
            raise ContractError("checkpoint omitted completed operator rounds")
        progress = state(view)
        if reason == "attempt_limit" and (progress["attempts_started"] < allocation(context)["attempt_limit"] or progress.get("active_attempt")):
            raise ContractError("attempt limit has not been reached")
        verified = usage(view, reason=reason)
        if allocation(context).get("semantics") == "cap" and reason not in {None, "execution_failed", "needs_input", "cancelled"}:
            from .model_loop import validate_model_stop
            validate_model_stop(view, {"status": "exhausted", "round_usage": verified})
    return verified
