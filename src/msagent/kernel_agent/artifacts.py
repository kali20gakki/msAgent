"""Domain v1.2 bundle checks and local cumulative source packaging."""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path, PurePosixPath, PureWindowsPath

from .context import LOCAL_PROFILE, KernelContext, contained, plan_signature, source_manifest
from .contracts import ContractError, atomic_json, finite_number, read_json
from .domain_contract import validate_proposal, validate_result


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
                ids.add(proposal["id"])
                priorities.add(proposal["priority"])
                for file in proposal["change"]["files"]:
                    if "content" in file and hashlib.sha256(file["content"].encode("utf-8")).hexdigest() != file["sha256"]:
                        raise ContractError(f"content sha256 mismatch: {file['path']}")
                for artifact in proposal["artifacts"]:
                    if not relative_path(context.evidence, artifact).is_file():
                        raise ContractError(f"artifact missing: {artifact}")
                entry.update(readable=True, kind=proposal["kind"])
            except (ContractError, TypeError) as exc:
                entry["error"] = str(exc)
            proposals.append(entry)
    positive = result.get("status") in {"completed", "partial"}
    if context.brief["resource_grant"] is not None:
        if positive and (len(proposals) != 1 or not proposals[0]["readable"]
                         or proposals[0].get("kind") != "config_snapshot"):
            errors.append("leased positive delivery requires exactly one loadable config_snapshot")
        elif not positive:
            warnings.append("upstream verify currently requires a leased snapshot even for negative status; framework fix required")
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
            "framework_accepted": False, "errors": errors, "warnings": warnings,
            "proposals": proposals}


def identity_echo(context: KernelContext) -> dict:
    identity = context.brief["identity"]
    return {"model_name": identity["model"]["name"],
            "framework_name": identity["framework"]["name"],
            "framework_version": identity["framework"]["versions"]["vllm_ascend"],
            "nodes": [{"host": n["host"], "cards": list(n["cards"])}
                      for n in identity["hardware"]["nodes"]]}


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
    directory = context.writable(context.evidence / "packages" / label)
    if directory.exists():
        raise ContractError("package already exists; choose a new candidate label")
    changes = []
    for name, sha in candidate["source_files"].items():
        original = context.scratch / "baseline-source/files" / name
        if hashlib.sha256(original.read_bytes()).hexdigest() != snapshot["files"][name]:
            raise ContractError("prepared baseline snapshot has been modified")
        if sha != snapshot["files"][name]:
            changes.append({"path": name, "sha256": sha, "baseline_sha256": snapshot["files"][name]})
    if not changes:
        raise ContractError("no declared source changes to package")
    directory.mkdir(parents=True)
    for change in changes:
        name = change["path"]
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
                            context.evidence / "tests" / label / "validation.json")]}
    atomic_json(context.writable(directory / "package_manifest.json"), report)
    if proposal_template:
        proposal = read_json(relative_path(context.workspace, proposal_template))
        result = read_json(relative_path(context.workspace, result_template))
        validate_proposal(proposal)
        validate_result(result)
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
    atomic_json(context.writable(context.result_path), result)
