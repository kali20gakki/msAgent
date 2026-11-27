"""Optional host adapter; standalone KB never imports tuner."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import subprocess
import sys
from pathlib import Path

from . import config as kernel_config
from .contracts import ContractError, atomic_json


def _policy(context):
    value = kernel_config.load_config(context).get("options", {}).get("knowledge")
    if isinstance(value, dict):
        value = {**value, "selfcheck": str(Path(__file__).resolve().parents[3] / "knowledge/operator_kb/selfcheck.py"),
                 "audit": str(Path(value["root"]).parent / "adapter-audit/experience.jsonl")}
    if (not isinstance(value, dict) or not {"selfcheck", "audit"}.issubset(value)
            or set(value) - {"required", "enabled", "selfcheck", "audit", "root"}):
        raise ContractError("kernel.knowledge requires selfcheck and audit")
    enabled = value.get("enabled", value.get("required", True))
    if type(enabled) is not bool:
        raise ContractError("kernel.knowledge.enabled must be boolean")
    if not enabled:
        return None
    for key in ("selfcheck", "audit"):
        if not isinstance(value[key], str) or not Path(value[key]).is_absolute():
            raise ContractError(f"kernel.knowledge.{key} requires an absolute host path")
        path = Path(value[key]).resolve()
        if path.is_relative_to(context.workspace):
            raise ContractError(f"kernel.knowledge.{key} must be outside the Agent workspace")
    script = Path(value["selfcheck"]).resolve()
    if not script.is_file() or not any(script == p or script.is_relative_to(p) for p in context.read_only):
        raise ContractError("knowledge selfcheck must exist in frozen read_only_paths")
    if "root" in value:
        root = Path(value["root"])
        if not root.is_absolute() or root.resolve().is_relative_to(context.workspace):
            raise ContractError("knowledge root must be an absolute path outside the Agent workspace")
        if Path(value["audit"]).resolve() != root.resolve().parent / "adapter-audit/experience.jsonl":
            raise ContractError("knowledge audit must match the adapter root")
        if not (script.parent / "adapter.py").is_file():
            raise ContractError("knowledge adapter.py is missing")
    return value


def _run(args):
    try:
        return subprocess.run(args, check=False, capture_output=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ContractError(f"knowledge process unavailable: {exc}") from exc


def _execute(context, config, request):
    directory = context.writable(context.evidence / "knowledge")
    raw = json.dumps(request, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    name = hashlib.sha256(raw).hexdigest()[:16]
    request_path, output = directory / f"{name}-request.json", directory / f"{name}-response.json"
    atomic_json(request_path, request)
    process = _run([sys.executable, str(Path(config["selfcheck"]).parent / "adapter.py"),
                              "--root", config["root"], "--request", str(request_path), "--output", str(output)],
                             )
    if process.returncode:
        raise ContractError(f"knowledge query failed: {process.stderr.decode(errors='replace')[:1000]}")
    from .contracts import read_json
    return {"request": str(request_path), "response": str(output), "context": request.get("context"),
            "result": read_json(output)}


def _prepare_knowledge(context):
    """Query method cards before the role starts, using only frozen host facts."""
    config = policy(context)
    if config is None or "root" not in config:
        return None
    identity = context.brief["identity"]
    observed = {"framework": identity["framework"]["name"],
                "versions": identity["framework"]["versions"],
                "model": identity["model"]["name"]}
    return _execute(context, config, {"operation": "search", "domain": "kernel",
                    "query": "operator profiling layout cache fusion reduction matmul",
                    "observed": observed, "include_unknown": True})


def _search_knowledge(context, request):
    """Complete environment facts from the frozen brief; task facts stay explicit."""
    config = policy(context)
    if config is None or "root" not in config:
        raise ContractError("kernel.knowledge.root must be configured")
    identity = context.brief["identity"]
    versions = identity["framework"]["versions"]
    if not isinstance(request, dict) or not isinstance(request.get("context"), dict):
        raise ContractError("knowledge-search requires a context object")
    operator_id = request.get("operator_id")
    if not isinstance(operator_id, str) or not operator_id.strip():
        raise ContractError("knowledge-search requires the model-loop operator_id")
    devices = {node["npu"] for node in identity["hardware"]["nodes"]}
    if len(devices) != 1:
        raise ContractError("knowledge-search requires a homogeneous device scope; split heterogeneous targets")
    supplied = request["context"]
    if supplied.get("domain") != "kernel":
        raise ContractError("knowledge context domain must be kernel")
    target = dict(supplied["identity"])
    # The owning project must be the project frozen in this invocation.
    framework = identity["framework"]["name"]
    if target.get("framework") != framework:
        raise ContractError("knowledge project differs from frozen brief")
    version_key = framework.replace("-", "_")
    target.update(framework_version=versions.get(version_key, "unknown"), backend="ascend", device=next(iter(devices)))
    case = dict(supplied.get("case", {}))
    if case:
        case.update(compiler="cann-" + versions["cann"], runtime_versions=versions,
                    parallelism=identity["model"].get("parallelism", {"tp": "unknown"}))
    actual = {**supplied, "identity": target, "case": case}
    value = {"operation": "search", "operator_id": operator_id, "context": actual,
             **{key: request[key] for key in ("query", "limit", "cursor", "expand_analogous") if key in request}}
    return _execute(context, config, value)


async def validate_knowledge(context, result):
    config = policy(context)
    if config is None:
        return
    receipt = {"ok": False, "non_blocking": True, "problems": []}
    try:
        process = await asyncio.create_subprocess_exec(
            sys.executable, config["selfcheck"], str(context.workspace), "--audit", config["audit"],
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        try:
            stdout, _ = await asyncio.wait_for(process.communicate(), timeout=10)
        except BaseException:
            process.kill()
            await process.communicate()
            raise
        parsed = json.loads(stdout)
        if not isinstance(parsed, dict):
            raise ValueError("invalid diagnostic result")
        receipt.update(parsed)
        receipt["non_blocking"] = True
    except (OSError, ValueError, TypeError, asyncio.TimeoutError) as exc:
        receipt["problems"].append(str(exc))
    try:
        atomic_json(context.writable(context.evidence / "knowledge-delivery-check.json"), receipt)
    except (OSError, ValueError) as exc:
        logging.getLogger(__name__).warning("KB diagnostics unavailable: %s", exc)


def _warning(operation, exc):
    message = f"knowledge {operation} unavailable: {exc}"
    logging.getLogger(__name__).warning(message)
    return {"status": "unavailable", "warning": message, "non_blocking": True}


def policy(context):
    try:
        return _policy(context)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        _warning("configuration", exc)
        return None


def prepare_knowledge(context):
    try:
        return _prepare_knowledge(context)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return _warning("bootstrap", exc)


def search_knowledge(context, request):
    try:
        return _search_knowledge(context, request)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return _warning("search", exc)


def record_trial(context, trial):
    """Project existing local reports; optional trial.knowledge binds KB IDs only.

    No report conclusions supplied in this binding are accepted as measurements.
    Missing evidence is non-blocking and never upgraded to verified.
    """
    config = policy(context)
    if config is None or "root" not in config:
        return None
    try:
        binding = trial.get("knowledge")
        if not binding:
            return {"status": "not_recorded", "reason": "trial has no knowledge candidate binding", "non_blocking": True}
        from .contracts import read_json
        def report(ref):
            path = context.writable(ref)
            return path, read_json(path)
        query_path, query = report(binding["query_ref"])
        baseline_path, baseline = report(binding["baseline_ref"])
        validation_path, validation = report(binding["validation_ref"])
        if query.get("operator_id") != trial.get("candidate_id"):
            raise ContractError("knowledge query belongs to another operator")
        case_id = binding["case_id"]
        expected_boundary = query["context"].get("measurement", {}).get("boundary")
        if not expected_boundary or any(doc.get("boundary") != expected_boundary for doc in (baseline, validation)):
            raise ContractError("local report measurement boundary differs from knowledge context")
        if not baseline.get("ok") or not validation.get("ok") or validation.get("precision_pass") is not True:
            raise ContractError("local validation is incomplete; no successful KB result recorded")
        # This hook only claims local results. A model-level verdict needs
        # independently bound integration evidence at the host verifier.
        evidence = {name: {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                    for name, path in (("baseline", baseline_path), ("validation", validation_path), ("query", query_path))}
        request = {"operation": "record", "context": query["context"], "measurement": {
            "candidate_id": binding["candidate_id"],
            "measurement_id": binding.get("measurement_id") or f"{context.brief['run_id']}/{trial['candidate_id']}/{validation.get('label', case_id)}",
            "outcome": "no_gain", "model_verdict": "operator_only",
            "baseline_us": baseline["case_performance"][case_id]["median_us"],
            "candidate_us": validation["case_performance"][case_id]["median_us"],
            "methods": binding.get("methods", []), "evidence": evidence}}
        return _execute(context, config, request)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        return _warning("writeback", exc)


def observe_trial(context, trial):
    receipt = record_trial(context, trial)
    if receipt is not None:
        try:
            name = hashlib.sha256(json.dumps(trial, sort_keys=True).encode()).hexdigest()[:16]
            atomic_json(context.writable(context.evidence / "knowledge" / f"{name}-writeback.json"), receipt)
        except (OSError, ValueError, TypeError) as exc:
            _warning("writeback receipt", exc)
