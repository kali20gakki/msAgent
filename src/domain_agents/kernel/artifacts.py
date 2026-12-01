"""Domain v1.2 bundle checks and local cumulative source packaging."""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path, PurePosixPath, PureWindowsPath

from .context import (
    LOCAL_PROFILE,
    KernelContext,
    contained,
    plan_signature,
    source_manifest,
)
from .contracts import ContractError, atomic_json, finite_number, read_json
from .domain_contract import validate_proposal, validate_result
from .iterations import best_label
from .source_git import SourceGit, tag
from .validation import runtime_manifest


def relative_path(root: Path, value: str) -> Path:
    if not isinstance(value, str) or not value or PureWindowsPath(value).is_absolute() or PurePosixPath(value).is_absolute():
        raise ContractError("artifact reference must be a nonempty relative path")
    if ".." in value.replace("\\", "/").split("/"):
        raise ContractError("artifact reference must not traverse parent directories")
    return contained(root, value)


def inspect_output(context: KernelContext, result: dict | None = None) -> dict:
    if result is None:
        result = read_json(context.result_path)
    errors, warnings, proposals = [], [], []
    if not isinstance(result, dict):
        return {"structurally_readable": False, "contract_validated": False, "framework_accepted": False,
                "readable_proposal_count": 0, "errors": ["result must be an object"], "warnings": [], "proposals": []}
    try:
        validate_result(result)
    except ContractError as exc:
        errors.append(str(exc))
    if result.get("brief_id") != context.brief["brief_id"]:
        errors.append("brief_id differs from this invocation")
    if result.get("identity_echo") != identity_echo(context):
        errors.append("identity_echo differs from brief identity")
    refs = result.get("proposals", [])
    ids, priorities = set(), set()
    if isinstance(refs, list):
        for ref in refs:
            entry = {"path": ref, "readable": False}
            try:
                proposal = read_json(relative_path(context.workspace, ref))
                validate_proposal(proposal)
                if proposal["id"] in ids or proposal["priority"] in priorities:
                    raise ContractError("duplicate proposal id or priority")
                for file in proposal["change"]["files"]:
                    relative_path(context.workspace, file["path"])
                    if "content" in file and hashlib.sha256(file["content"].encode("utf-8")).hexdigest() != file["sha256"]:
                        raise ContractError(f"content sha256 mismatch: {file['path']}")
                for artifact in proposal["artifacts"]:
                    if not relative_path(context.evidence, artifact).is_file():
                        raise ContractError(f"artifact missing: {artifact}")
                ids.add(proposal["id"])
                priorities.add(proposal["priority"])
                entry.update(readable=True, kind=proposal["kind"])
            except (ContractError, TypeError) as exc:
                entry["error"] = str(exc)
            proposals.append(entry)
    positive = result.get("status") in {"completed", "partial"}
    readable_count = sum(p["readable"] for p in proposals)
    if positive and not readable_count:
        errors.append("positive delivery requires at least one readable proposal")
    claimed = result.get("claimed_summary")
    best = claimed.get("best_proposal_id") if isinstance(claimed, dict) else None
    if best is not None and best not in ids:
        errors.append("best_proposal_id does not identify a readable proposal")
    # 租借（NPU）交付才要求整体快照；grant=null 的 CPU 夹具自测不声明 NPU
    # 验证（testing.cpu_fixture 同一条判据），其交付形态不受快照纪律约束。
    if context.brief["resource_grant"] is not None and positive:
        if (len(proposals) != 1 or not proposals[0]["readable"]
                or proposals[0].get("kind") != "config_snapshot"):
            errors.append("leased positive delivery requires exactly one loadable config_snapshot")
    iteration = result.get("iteration_log")
    if iteration:
        try:
            log = read_json(relative_path(context.workspace, iteration))
            if not isinstance(log.get("rounds"), list):
                raise ContractError("iteration rounds must be an array")
        except (ContractError, TypeError) as exc:
            warnings.append(f"iteration history unavailable (non-blocking): {exc}")
    state = result.get("private_state")
    if state:
        try:
            if not relative_path(context.workspace, state).is_file():
                warnings.append("private_state missing (non-blocking)")
        except ContractError as exc:
            warnings.append(f"private_state unavailable (non-blocking): {exc}")
    return {"structurally_readable": not errors, "contract_validated": not errors,
            "readable_proposal_count": readable_count,
            "framework_accepted": False, "errors": errors, "warnings": warnings,
            "proposals": proposals}


def identity_echo(context: KernelContext) -> dict:
    identity = context.brief["identity"]
    return {"model_name": identity["model"]["name"],
            "framework_name": identity["framework"]["name"],
            "framework_version": identity["framework"]["versions"]["vllm_ascend"],
            "nodes": [{"host": n["host"], "cards": list(n["cards"])}
                      for n in identity["hardware"]["nodes"]]}


def verify_source_history(context: KernelContext, result: dict, *, legacy: bool = False, patch=None) -> list:
    """Gate new code delivered by the actual SDK role, including hand-written proposals."""
    inherited = {row.get("path"): row.get("sha256") for row in
                 context.brief["baseline_reference"]["effective_config"]["code_edits"]}
    primary = (result.get("claimed_summary") or {}).get("best_proposal_id")
    proposals = []
    for ref in result["proposals"]:
        proposal = read_json(relative_path(context.workspace, ref))
        edits = {row["path"]: row["sha256"] for row in proposal["change"]["files"]
                 if row["sha256"] != inherited.get(row["path"])}
        proposals.append((len(result["proposals"]) == 1 or proposal["id"] == primary, edits))
    if (context.evidence / "operator.git").exists():
        from .source_git import PENDING
        history = SourceGit.open(context)
        if history.oid(PENDING, optional=True) and patch is not None:
            # A measured pending revision is usable, but contradictory Git bytes
            # for that same measurement must not be hidden by the fallback.
            from .iterations import best_label
            label = best_label(context)
            measurement = context.evidence / "tests" / label / "validation.json"
            if measurement.is_file():
                measured = read_json(measurement)
                if "source_commit" in measured and (history.oid(tag(label)) != measured["source_commit"] or
                        not history.matches(measured["source_commit"], measured["source_files"])):
                    raise ContractError("Git revision differs from measured delivery source")
            return [{"code": "source_history_incomplete", "detail": "pending Git candidate; measured delivery snapshot verified separately"}]
        SourceGit.open(context).verify_delivery(proposals)
    elif any(edits for _, edits in proposals):
        if patch is None:
            from .delivery_checks import verify_patch
            patch = verify_patch(context, result)
        return [{"code": "source_history_incomplete", "detail": "operator.git unavailable; measured source snapshot verified"}]
    return []


def pack(context: KernelContext, plan_ref: str, label: str, *, summary: str,
         proposal_template: str | None = None, result_template: str | None = None) -> dict:
    if label == "baseline" or not label.startswith("candidate-"):
        raise ContractError("pack requires a candidate label, not baseline")
    if bool(proposal_template) != bool(result_template):
        raise ContractError("proposal-template and result-template must be supplied together")
    plan = context.plan(plan_ref)
    source = Path(plan["_source_path"])
    baseline = read_json(context.evidence / "tests/baseline/validation.json")
    candidate = read_json(relative_path(context.evidence / "tests", label) / "validation.json")
    snapshot = read_json(context.scratch / "baseline-source/manifest.json")
    for value in (baseline, candidate):
        if not value.get("ok") or value.get("precision_pass") is not True:
            raise ContractError("pack requires successful baseline and candidate accuracy/performance")
        if value.get("plan_sha256") != plan_signature(plan):
            raise ContractError("test plan changed; remeasure")
    if baseline["source_files"] != snapshot["files"]:
        raise ContractError("baseline differs from prepared source snapshot")
    if candidate["source_files"] != source_manifest(plan):
        raise ContractError("source changed after candidate measurement; remeasure")
    if candidate["measurement_protocol"] != baseline["measurement_protocol"]:
        raise ContractError("baseline/candidate measurement protocols differ")
    b = finite_number(baseline.get("kernel_avg_us"), "baseline_us", positive=True)
    c = finite_number(candidate.get("kernel_avg_us"), "candidate_us", positive=True)
    if c >= b or label != best_label(context):
        raise ContractError("pack requires the selected best candidate with positive baseline gain")
    if candidate.get("runtime_files") != runtime_manifest(context, plan):
        raise ContractError("runtime artifacts changed after measurement; revalidate")
    restoration = context.evidence / "restore.json"
    if restoration.is_file() and read_json(restoration).get("runtime_revalidation_required"):
        raise ContractError("restored runtime has not passed revalidation")
    directory = context.writable(context.evidence / "packages" / label)
    if directory.exists():
        raise ContractError("package already exists; choose a new candidate label")
    changes = []
    history = SourceGit.open(context) if (context.evidence / "operator.git").exists() else None

    def original_bytes(name):
        if history:
            return history.blob("baseline", name)
        return (context.scratch / "baseline-source/files" / name).read_bytes()

    for name in sorted(set(snapshot["files"]) | set(candidate["source_files"])):
        sha = candidate["source_files"].get(name)
        baseline_sha = snapshot["files"].get(name)
        if baseline_sha is not None and hashlib.sha256(original_bytes(name)).hexdigest() != baseline_sha:
            raise ContractError("prepared baseline snapshot has been modified")
        if sha != baseline_sha:
            operation = "delete" if sha is None else "add" if baseline_sha is None else "modify"
            changes.append({"path": name, "sha256": sha, "baseline_sha256": baseline_sha, "operation": operation})
    if not changes:
        raise ContractError("no declared source changes to package")
    comparison = context.writable(directory / "comparison.md")
    directory.mkdir(parents=True)
    rows = ["# Operator comparison", "", "Baseline precision: pass; candidate precision: pass.", "",
            "| Case | Baseline median us | Candidate median us |", "|---|---:|---:|"]
    for key, row in baseline["case_performance"].items():
        rows.append(f"| {key} | {row['median_us']} | {candidate['case_performance'][key]['median_us']} |")
    comparison.write_text("\n".join(rows) + "\n", encoding="utf-8")
    for change in changes:
        name = change["path"]
        if change["baseline_sha256"] is not None:
            backup = context.writable(directory / "baseline-files" / name)
            backup.parent.mkdir(parents=True, exist_ok=True)
            backup.write_bytes(original_bytes(name))
        if change["operation"] == "delete":
            continue
        destination = context.writable(directory / "files" / name)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / name, destination)
    report = {"local_profile": LOCAL_PROFILE, "official_contract": False,
              "brief_id": context.brief["brief_id"], "summary": summary,
              "label": label, "files": changes,
              "internal_validation": {"claim_only": True, "execution_mode": candidate["execution_mode"],
                                      "precision_pass": True, "baseline_us": b, "candidate_us": c,
                                      "latency_reduction_pct": (b-c)/b*100,
                                      "latency_speedup_pct": (b/c-1)*100,
                                      "e2e_measured": False},
              "measurement_protocol": candidate["measurement_protocol"],
              "evidence": [p.relative_to(context.workspace).as_posix() for p in
                           (context.evidence / "tests/baseline/validation.json",
                            context.evidence / "tests" / label / "validation.json", comparison)]}
    if plan.get("targets") is not None:
        deployment = {"plan_sha256": plan_signature(plan),
                      "topology": context.brief["identity"]["hardware"]["topology"],
                      "test_scope": plan["test_scope"], "targets": candidate["targets"],
                      "discovery": candidate["discovery"],
                      "runtime_files": candidate["runtime_files"],
                      "aggregation": candidate["aggregation"], "e2e_measured": False}
        deployment_path = directory / "target_manifest.json"
        atomic_json(deployment_path, deployment)
        report["evidence"].append(deployment_path.relative_to(context.workspace).as_posix())
        report["internal_validation"]["target_count"] = len(plan["targets"])
    atomic_json(context.writable(directory / "package_manifest.json"), report)
    if proposal_template:
        proposal = read_json(relative_path(context.workspace, proposal_template))
        result = read_json(relative_path(context.workspace, result_template))
        validate_proposal(proposal)
        validate_result(result)
        actual = {(f["path"], f["sha256"]) for f in proposal["change"]["files"]}
        expected_files = {(f["path"], f["sha256"]) for f in changes}
        if actual != expected_files:
            raise ContractError("proposal template does not describe the measured source changes")
        if proposal["change"]["serving_flags"] or proposal["change"]["env"]:
            raise ContractError("local source tests do not validate template flag/environment changes")
        proposal_path = context.writable(directory / "proposal.json")
        expected = proposal_path.relative_to(context.workspace).as_posix()
        if result["proposals"] != [expected]:
            raise ContractError(f"result template proposals must be [{expected!r}]")
        atomic_json(proposal_path, proposal)
        commit_result(context, result)
        report["result_check"] = inspect_output(context)
    return report


def commit_result(context: KernelContext, result: dict) -> None:
    check = inspect_output(context, result)
    if not check["contract_validated"] or any(not p["readable"] for p in check["proposals"]):
        raise ContractError(f"result bundle invalid: {check}")
    if context.result_path.exists():
        raise ContractError("result already exists; refusing to replace a previous delivery")
    from .delivery_checks import normalize_delivery
    normalized, _ = normalize_delivery(context, result)
    if normalized is not result:
        result.clear()
        result.update(normalized)
    atomic_json(context.writable(context.result_path), result)
