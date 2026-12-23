"""Domain result bundle checks (v1.4); source history is owned by state_machine."""

from __future__ import annotations

import hashlib
from pathlib import Path, PurePosixPath, PureWindowsPath

from .context import KernelContext, contained
from .contracts import ContractError, read_json
from .domain_contract import validate_proposal, validate_result


def relative_path(root: Path, value: str) -> Path:
    if not isinstance(value, str) or not value or PureWindowsPath(value).is_absolute() or PurePosixPath(value).is_absolute():
        raise ContractError("artifact reference must be a nonempty relative path")
    if ".." in value.replace("\\", "/").split("/"):
        raise ContractError("artifact reference must not traverse parent directories")
    return contained(root, value)


def resolve_artifact(evidence: Path, value: str) -> Path:
    """Resolve one proposal artifact; paths are relative to the evidence directory."""
    if not isinstance(value, str) or not value:
        raise ContractError("artifact reference must be a nonempty relative path")
    normalized = value.replace("\\", "/")
    if normalized.startswith("evidence/"):
        corrected = normalized[len("evidence/"):]
        raise ContractError(
            f"artifact path must be relative to evidence/ (use {corrected!r}, not {value!r})"
        )
    path = relative_path(evidence, value)
    if not path.is_file():
        raise ContractError(
            f"artifact missing: {value} (artifacts are relative to evidence/; "
            f"resolved to evidence/{normalized})"
        )
    return path


def inspect_output(context: KernelContext, result: dict | None = None) -> dict:
    """Inspect a delivered result.

    Result-field/schema and identity-consistency findings are warnings: they do
    not block promotion of an otherwise loadable proposal. Only findings that
    leave no usable proposal, or break the leased single-snapshot delivery
    rule, stay in ``errors`` because there is nothing safe to install then.
    """
    if result is None:
        result = read_json(context.result_path)
    errors, warnings, proposals = [], [], []
    if not isinstance(result, dict):
        return {"structurally_readable": False, "contract_validated": False, "framework_accepted": False,
                "readable_proposal_count": 0, "errors": ["result must be an object"], "warnings": [], "proposals": []}
    try:
        validate_result(result)
    except ContractError as exc:
        warnings.append(f"result field validation failed (non-blocking): {exc}")
    if result.get("brief_id") != context.brief["brief_id"]:
        warnings.append("brief_id differs from this invocation (non-blocking)")
    expected_echo = identity_echo(context)
    actual_echo = result.get("identity_echo")
    if actual_echo != expected_echo:
        if isinstance(actual_echo, dict):
            diff = "; ".join(
                f"{key}: result={actual_echo.get(key)!r}, brief={expected_echo[key]!r}"
                for key in ("model_name", "framework_name", "framework_version", "nodes")
                if actual_echo.get(key) != expected_echo[key]
            )
        else:
            diff = f"result identity_echo is not an object: {actual_echo!r}"
        warnings.append(f"identity_echo differs from brief identity (non-blocking): {diff}")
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
                    resolve_artifact(context.evidence, artifact)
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
        warnings.append("best_proposal_id does not identify a readable proposal (non-blocking)")
    # 租借（NPU）交付才要求整体快照；grant=null 的 CPU 夹具自测不声明 NPU
    # 验证，其交付形态不受快照纪律约束。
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
