"""Build domain-contract results, keeping local op measurements as claims."""

from __future__ import annotations

import hashlib
import time
from datetime import UTC, datetime, timezone

from . import __version__
from .artifacts import commit_result, identity_echo, pack
from .context import KernelContext
from .contracts import ContractError, atomic_json, finite_number, read_json
from .domain_contract import validate_proposal


def baseline_files(context, plan: dict) -> list[dict]:
    """Recover the complete prior code edit set from an explicit frozen inventory."""
    edits = context.brief["baseline_reference"]["effective_config"]["code_edits"]
    if not edits:
        return []
    ref = plan.get("baseline_inventory_file")
    if not ref:
        raise ContractError("existing code_edits require baseline_inventory_file; refusing to drop history")
    inventory = read_json(context.evidence_reference(ref))
    files = inventory.get("files")
    if not isinstance(files, list):
        raise ContractError("baseline inventory requires files")
    declared = {}
    from .artifacts import relative_path
    for entry in files:
        if not isinstance(entry, dict) or set(entry) != {"path", "sha256", "content"}:
            raise ContractError("baseline inventory files require path/sha256/content")
        relative_path(context.workspace, entry["path"])
        if not isinstance(entry["content"], str) or hashlib.sha256(entry["content"].encode()).hexdigest() != entry["sha256"]:
            raise ContractError("baseline inventory content fingerprint mismatch")
        if entry["path"] in declared:
            raise ContractError("duplicate baseline inventory file")
        declared[entry["path"]] = entry
    expected = {}
    for edit in edits:
        if not isinstance(edit.get("path"), str) or not isinstance(edit.get("sha256"), str):
            raise ContractError("prior code_edits must identify path/sha256 for complete snapshot delivery")
        expected[edit["path"]] = edit["sha256"]
    if {p: f["sha256"] for p, f in declared.items()} != expected:
        raise ContractError("baseline inventory does not exactly cover prior code_edits")
    snapshot = read_json(context.scratch / "baseline-source/manifest.json")["files"]
    for name, entry in declared.items():
        if name in plan["files"] and snapshot.get(name) != entry["sha256"]:
            raise ContractError("prepared baseline differs from the cumulative inventory")
    return files


def result_object(context: KernelContext, *, status: str, detail: str,
                  proposals: list[str], turns_used: int, runtime: str,
                  budget_exhausted: bool, iteration_log: str | None = None,
                  best_proposal_id: str | None = None) -> dict:
    if type(turns_used) is not int or turns_used < 0:
        raise ContractError("turns_used must be a known nonnegative integer, never a fabricated default")
    if not runtime.strip():
        raise ContractError("runtime must identify the actual caller")
    state = context.start()
    now = time.time()
    elapsed = now - state["started_epoch"]
    if elapsed < 0:
        raise ContractError("clock moved backwards")
    return {"schema_version": "1.2", "brief_id": context.brief["brief_id"],
            "status": status, "status_detail": detail, "identity_echo": identity_echo(context),
            "proposals": proposals, "iteration_log": iteration_log, "private_state": None,
            "claimed_summary": {"best_proposal_id": best_proposal_id,
                                "claimed_e2e_delta_pct": None, "claimed_vs": None, "best_round": None},
            "provenance": {"agent": {"name": "kernel-agent", "version": __version__, "runtime": runtime},
                           "timing": {"started": state["started"],
                                      "ended": datetime.fromtimestamp(now, UTC).isoformat(),
                                      "wall_clock_s": int(elapsed), "turns_used": turns_used},
                           "budget_exhausted": budget_exhausted}}


def deliver(context: KernelContext, plan_ref: str, label: str, *, summary: str,
            rationale: str, expected_metric: str, expected_delta_pct: float,
            conditions: str, turns_used: int, runtime: str,
            status: str = "completed", confidence: str = "low") -> dict:
    if status not in {"completed", "partial"}:
        raise ContractError("deliver requires completed/partial; use negative-result for no-proposal statuses")
    finite_number(expected_delta_pct, "expected_effect.delta_pct")
    plan = context.plan(plan_ref)
    grant = context.brief["resource_grant"]
    effective = context.brief["baseline_reference"]["effective_config"]
    prior_files = baseline_files(context, plan) if grant else []
    report = pack(context, plan_ref, label, summary=summary)
    directory = context.evidence / "packages" / label
    files = []
    for file in report["files"]:
        if file["operation"] == "delete":
            raise ContractError("v1.2 files does not encode deletion; use the package manifest with an explicit compatible consumer")
        try:
            content = (directory / "files" / file["path"]).read_bytes().decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ContractError("v1.2 inline content cannot encode binary files; use the package manifest with an explicit compatible consumer") from exc
        files.append({"path": file["path"], "sha256": file["sha256"], "content": content})
    if grant:
        combined = {entry["path"]: entry for entry in prior_files}
        combined.update({entry["path"]: entry for entry in files})
        files = list(combined.values())
    claim = report["internal_validation"]
    kind = "config_snapshot" if grant is not None else "files"
    proposal = {"id": label, "priority": 1, "title": summary,
                "kind": kind,
                "change": {"serving_flags": dict(effective["serving_flags"]) if grant else {},
                           "env": dict(effective["env"]) if grant else {}, "files": files},
                "rationale": rationale, "evidence_refs": [str(context.workspace / p) for p in report["evidence"]],
                "expected_effect": {"metric": expected_metric, "delta_pct": expected_delta_pct,
                                    "confidence": confidence, "conditions": conditions},
                "internal_validation": {"self_tested": True,
                                        "protocol": report["measurement_protocol"], "observed": claim},
                "reversible": True,
                "artifacts": [(directory / "package_manifest.json").relative_to(context.evidence).as_posix()]}
    validate_proposal(proposal)
    proposal_path = context.writable(context.workspace / "proposals" / f"{label}.json")
    if proposal_path.exists():
        raise ContractError("proposal already exists")
    atomic_json(proposal_path, proposal)
    local_log = read_json(context.evidence / "local_iteration_log.json")
    rounds = []
    for entry in local_log["rounds"]:
        if entry["label"] == "baseline":
            continue
        rounds.append({"round": len(rounds)+1, "title": entry["label"], "kind": kind,
                       "proposal_id": label if entry["label"] == label else None,
                       "claimed_e2e_delta_pct": None, "claimed_vs": None,
                       "kept_internally": entry["label"] == label,
                       "validation": entry["validation"], "precision_pass": entry["precision_pass"]})
    log_path = context.writable(context.evidence / "iteration_log.json")
    atomic_json(log_path, {"schema_version": "1.2", "rounds": rounds, "best_round": None})
    result = result_object(context, status=status, detail=summary,
                           proposals=[proposal_path.relative_to(context.workspace).as_posix()],
                           turns_used=turns_used, runtime=runtime, budget_exhausted=status == "partial",
                           iteration_log=log_path.relative_to(context.workspace).as_posix(), best_proposal_id=label)
    commit_result(context, result)
    return result


def negative_result(context: KernelContext, *, status: str, detail: str,
                    turns_used: int, runtime: str, budget_exhausted: bool = False) -> dict:
    if status not in {"needs_input", "exhausted", "failed"}:
        raise ContractError("negative status must be needs_input/exhausted/failed")
    if not detail.strip():
        raise ContractError("negative result requires a reason in status_detail")
    result = result_object(context, status=status, detail=detail, proposals=[],
                           turns_used=turns_used, runtime=runtime, budget_exhausted=budget_exhausted)
    commit_result(context, result)
    return result
