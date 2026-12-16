"""Compose the FINAL_BENCH delivery stack from accepted role outputs.

FINAL_BENCH must measure the delivered stack, not the frozen baseline:

* quant: ``state/delivered-model.json`` model path + quantization;
* kernel: verify ``kernel/*/evidence/workflow/runtime-install.json``;
* hyperparam: apply the accepted ``config_snapshot`` flags/env.

Order is quant -> kernel verification -> hyperparam delta. Later steps only
apply deltas against the baseline, so earlier role additions are preserved.

Compatibility:

* absent role artifact => skipped, no error;
* present but invalid artifact => fail closed, never silently fall back;
* an existing composition is not recomputed by this module (the caller owns
  resume/idempotence and must reuse ``final_bench/resolved.json``).
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

from domain_agents.common.model_service.inputs import bind_model
from tuner import delivery
from tuner.domains.brief import baseline_bindings, serving_env_from_resolved
from tuner.domains.handoff import PROTECTED_ENV, binding_warnings
from tuner.domains.result import load_result_proposals

COMPOSITION_REL = Path("final_bench") / "composition.json"
RESOLVED_REL = Path("final_bench") / "resolved.json"

# Frozen topology / model identity: no role may change these in final compose.
_PROTECTED_FLAGS = frozenset(
    {
        "host",
        "port",
        "model",
        "served-model-name",
        "tensor-parallel-size",
        "tp_degree",
        "tokenizer",
        "tokenizer-path",
        "quantization",
        "kv-transfer-config",
        "config",
    }
)
_SERVE_ARG_FIELDS = {
    "gpu-memory-utilization": ("gpu_memory_utilization", float),
    "max-model-len": ("max_model_len", int),
    "max-num-batched-tokens": ("max_num_batched_tokens", int),
    "max-num-seqs": ("max_num_seqs", int),
    "block-size": ("block_size", int),
    "dtype": ("dtype", str),
    "tensor-parallel-size": ("tensor_parallel_size", int),
}


class FinalComposeError(ValueError):
    """Raised when the final delivery stack cannot be composed safely."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _canonical_sha(data: dict[str, Any]) -> str:
    raw = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _rel(run_dir: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(run_dir.resolve()).as_posix()
    except ValueError:
        return str(path)


def _result_path(run_dir: Path, slot: str, accepted: dict | None) -> Path | None:
    if accepted is None:
        # Standalone inspection of an unambiguous single-round workspace.
        pattern = "kernel/*/kernel_result.json" if slot == "kernel" else f"domains/{slot}/*/result.json"
        paths = list(run_dir.glob(pattern))
        if len(paths) > 1:
            raise FinalComposeError(f"multiple {slot} results require a collect record")
        return paths[0] if paths else None
    entry = accepted.get(slot)
    if not entry:
        return None
    path = run_dir / entry["path"]
    if not path.is_file() or _sha(path) != entry["sha256"]:
        raise FinalComposeError(f"accepted {slot} result missing or changed: {path}")
    return path


def _render(value: Any) -> str:
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _set_flag(command: list[Any], key: str, value: Any) -> None:
    """Remove all existing occurrences, then append the new value."""
    prefix = f"--{key}"
    out: list[Any] = []
    i = 0
    while i < len(command):
        text = str(command[i])
        if text == prefix:
            i += 1
            if i < len(command) and not str(command[i]).startswith("--"):
                i += 1
            continue
        if text.startswith(prefix + "="):
            i += 1
            continue
        out.append(command[i])
        i += 1
    if value is True:
        out.append(prefix)
    elif value is not None and value is not False:
        out.append(f"{prefix}={_render(value)}")
    command[:] = out


def _flags_from_command(command: list[Any]) -> dict[str, Any]:
    flags: dict[str, Any] = {}
    i = 0
    while i < len(command):
        text = str(command[i])
        if not text.startswith("--"):
            i += 1
            continue
        if "=" in text:
            key, value = text[2:].split("=", 1)
            flags[key] = value
            i += 1
            continue
        key = text[2:]
        if i + 1 < len(command) and not str(command[i + 1]).startswith("--"):
            flags[key] = command[i + 1]
            i += 2
        else:
            flags[key] = True
            i += 1
    return flags


def _same(left: Any, right: Any) -> bool:
    if left is None or right is None:
        return left is right
    return str(left) == str(right)


def _apply_delta(
    resolved: dict,
    flags: dict[str, Any],
    baseline_flags: dict[str, Any],
    *,
    source: str,
    changed_keys: list[str] | None = None,
) -> list[str]:
    """Apply only flags that differ from the baseline; keep earlier additions."""
    keys = changed_keys if changed_keys is not None else [
        key for key, value in flags.items() if not _same(value, baseline_flags.get(key))
    ]
    commands = [resolved["serve_command"]]
    if resolved.get("deployment") is not None:
        commands = [service["argv"] for service in resolved["deployment"]["services"]
                    if service["role"] in {"prefill", "decode"}]
    applied: list[str] = []
    for key in keys:
        # OptiX includes removed flags in changed_keys only.
        value = flags.get(key)
        if _same(value, baseline_flags.get(key)):
            continue
        if key.replace("_", "-") in _PROTECTED_FLAGS or key == "tp_degree":
            raise FinalComposeError(
                f"{source} attempted to change frozen launch flag --{key}"
            )
        for command in commands:
            if value is not None:
                opposite = key[3:] if key.startswith("no-") else f"no-{key}"
                _set_flag(command, opposite, None)
            _set_flag(command, key, value)
        applied.append(key)
    return applied


def _merge_env(
    resolved: dict[str, Any],
    env: dict[str, Any],
    baseline_env: dict[str, Any],
    *,
    source: str,
    run_dir: Path,
    warnings: list[str],
) -> list[str]:
    """Compare snapshot bindings with the frozen deployment, never replay them."""
    applied: list[str] = []
    frozen = {**baseline_env, **serving_env_from_resolved(resolved)}
    frozen.update(baseline_bindings(run_dir, resolved))
    warnings.extend(binding_warnings(frozen, env, source))
    for key, value in env.items():
        if key in PROTECTED_ENV:
            continue
        if not isinstance(value, str):
            raise FinalComposeError(f"{source} requires a string value for env {key}")
        if _same(value, baseline_env.get(key)):
            continue
        resolved.setdefault("env", {})[key] = value
        if resolved.get("deployment") is None:
            resolved.setdefault("serving_env_delta", {})[key] = value
        else:
            for service in resolved["deployment"]["services"]:
                if service["role"] in {"prefill", "decode"}:
                    service.setdefault("env", {})[key] = value
        applied.append(key)
    return applied


def _quant(resolved: dict, run_dir: Path, composition: dict, result_path: Path | None) -> None:
    record = delivery.load_base(run_dir)
    if record is None:
        if result_path is not None:
            result = _read_json(result_path) or {}
            if result.get("status") in {"completed", "partial"}:
                raise FinalComposeError(
                    "quant has a result but state/delivered-model.json is invalid: "
                    f"{_rel(run_dir, result_path)}"
                )
        composition["roles"]["quant"] = {
            "status": "skipped",
            "reason": "no delivered-model",
        }
        return

    raw_model_path = str(record.get("model_path") or "").strip()
    if not raw_model_path:
        raise FinalComposeError("quant delivered-model has no model_path")
    model_path = str(Path(raw_model_path).resolve())
    if not Path(model_path).is_dir():
        raise FinalComposeError(f"quant model path does not exist: {model_path!r}")
    # AISBench's tester model_path is the frozen tokenizer directory.
    resolved.update(bind_model(resolved, {**record, "model_path": model_path}))
    quantization = record.get("quantization")

    if result_path is not None:
        result = _read_json(result_path) or {}
        origin_id = (record.get("origin") or {}).get("brief_id")
        if origin_id and origin_id != result.get("brief_id"):
            raise FinalComposeError("quant model and accepted result reference different briefs")
        workspace = result_path.parent
        good, rejected = load_result_proposals(workspace, result)
        if rejected:
            composition["warnings"].append(
                f"quant: {len(rejected)} proposal(s) rejected by validation"
            )
        proposal = next(
            (item for item in good if item.get("kind") == "config_snapshot"), None
        )
        if not proposal:
            raise FinalComposeError("quant delivery has no usable config_snapshot")
        change = proposal["change"]
        bound = {"model", "served-model-name", "quantization", "tokenizer", "tokenizer-path"}
        flags = {k: v for k, v in change["serving_flags"].items() if k not in bound}
        keys = [k for k in change.get("changed_keys", flags) if k not in bound]
        _apply_delta(resolved, flags, _flags_from_command(resolved["serve_command"]),
                     source="quant", changed_keys=keys)
        _merge_env(resolved, change["env"], serving_env_from_resolved(resolved),
                   source="quant", run_dir=run_dir, warnings=composition["warnings"])

    composition["roles"]["quant"] = {
        "status": "applied",
        "record": "state/delivered-model.json",
        "model_path": model_path,
        "quantization": quantization,
    }


def _kernel(run_dir: Path, composition: dict, result_path: Path | None) -> None:
    if result_path is None:
        composition["roles"]["kernel"] = {
            "status": "skipped",
            "reason": "no runtime-install",
        }
        return

    from domain_agents.kernel.context import KernelContext
    from tuner.executors.post_run_target import _verify_installed_delivery

    workspace = result_path.parent
    result = _read_json(result_path) or {}
    proposals, rejected = load_result_proposals(workspace, result)
    if rejected or len(proposals) != 1:
        raise FinalComposeError("kernel requires one verified delivery")
    proposal = proposals[0]
    if not proposal["change"]["files"]:
        composition["roles"]["kernel"] = {"status": "skipped", "reason": "no runtime files"}
        return
    context = KernelContext.load(workspace / "handoff_brief.json", run_dir)
    receipt_path = context.evidence / "workflow/runtime-install.json"
    _verify_installed_delivery(context, result, proposal)
    receipt = _read_json(receipt_path) or {}
    if receipt.get("state") != "installed":
        raise FinalComposeError(
            f"kernel runtime receipt state is not installed: {receipt.get('state')!r}"
        )
    nodes = receipt.get("nodes")
    if not isinstance(nodes, dict) or not nodes:
        raise FinalComposeError("kernel runtime receipt has no nodes")
    composition["roles"]["kernel"] = {
        "status": "applied",
        "receipt": _rel(run_dir, receipt_path),
        "files": next(iter(nodes.values()))["files"],
        "nodes": sorted(nodes),
    }


def _pd_delta(resolved: dict, changes: dict) -> None:
    """Only apply explicit per-role vLLM flags on the frozen PD topology."""
    plan = resolved.get("deployment") or {}
    if plan.get("mechanism") != "pd_disaggregated":
        raise FinalComposeError("PD delivery requires a frozen PD deployment")
    for name, pair in changes.items():
        param, _, role = name.rpartition("_")
        flag = param.lower().replace("_", "-")
        if role not in {"prefill", "decode"} or flag not in {
            "max-num-seqs", "max-num-batched-tokens", "gpu-memory-utilization",
            "block-size", "max-model-len", "async-scheduling", "enable-chunked-prefill",
        }:
            raise FinalComposeError(f"unsupported PD delivery parameter: {name}")
        targets = [s for s in plan["services"] if s["role"] == role]
        if len(targets) != 1:
            raise FinalComposeError(f"ambiguous PD service for {name}")
        argv = targets[0]["argv"]
        current = _flags_from_command(argv)
        if flag in current and not _same(current[flag], pair.get("baseline")):
            raise FinalComposeError(f"PD delivery baseline differs for {name}")
        value = pair.get("winner")
        _set_flag(argv, f"no-{flag}", True if value is False else None)
        _set_flag(argv, flag, value)


def _hyperparam(
    resolved: dict, run_dir: Path, composition: dict, result_path: Path | None
) -> None:
    if result_path is None:
        composition["roles"]["hyperparam"] = {
            "status": "skipped",
            "reason": "no result",
        }
        return
    result = _read_json(result_path) or {}
    status = result.get("status")
    if status not in {"completed", "partial"}:
        composition["roles"]["hyperparam"] = {
            "status": "skipped",
            "reason": f"status={status}",
            "result": _rel(run_dir, result_path),
        }
        return
    workspace = result_path.parent
    good, rejected = load_result_proposals(workspace, result)
    if len(good) != 1 or good[0]["kind"] not in {"config_snapshot", "pd_parameter_delta"}:
        raise FinalComposeError(
            f"hyperparam status {status} requires one usable config_snapshot or PD delta: "
            f"{_rel(run_dir, result_path)}"
        )
    proposal = good[0]
    if rejected:
        composition["warnings"].append(
            f"hyperparam: {len(rejected)} proposal(s) rejected by validation"
        )

    role = composition["roles"]["hyperparam"] = {
        "status": "applied" if status == "completed" else "partial",
        "result": _rel(run_dir, result_path),
        "proposal": proposal["id"],
    }
    from domain_agents.optix import LEGACY_REPLAY_REF, REPLAY_REF

    if any(ref in proposal["artifacts"] for ref in (REPLAY_REF, LEGACY_REPLAY_REF)):
        from domain_agents.common.model_service.plan import from_resolved
        from domain_agents.optix.delivery import replay, update_resolved

        brief = _read_json(workspace / "handoff_brief.json")
        plan = from_resolved(resolved, host=brief["resource_grant"]["nodes"][0]["host"])
        candidate = replay(plan, brief, proposal, workspace)
        update_resolved(resolved, plan, candidate)
        changes = proposal["change"].get("pd_parameter_delta") or proposal["change"].get("changed_keys", [])
        role.update(changed_keys=list(changes), env_keys=[])
        return
    if proposal["kind"] == "pd_parameter_delta":
        changes = proposal["change"]["pd_parameter_delta"]
        _pd_delta(resolved, changes)
        role.update(changed_keys=list(changes), env_keys=[])
        return
    brief = _read_json(workspace / "handoff_brief.json") or {}
    reference = brief.get("baseline_reference") or {}
    base_config = reference.get("effective_config") or {}
    baseline_flags = base_config.get("serving_flags")
    if not isinstance(baseline_flags, dict):
        baseline_flags = _flags_from_command(resolved["serve_command"])
    baseline_env = serving_env_from_resolved(resolved)
    for section in (base_config, reference.get("launch")):
        if isinstance(section, dict) and isinstance(section.get("env"), dict):
            baseline_env.update(section["env"])

    change = proposal.get("change") or {}
    flags = change.get("serving_flags") or {}
    changed_keys = change.get("changed_keys")
    applied_flags = _apply_delta(
        resolved,
        flags,
        baseline_flags,
        source="hyperparam",
        changed_keys=list(changed_keys) if isinstance(changed_keys, list) else None,
    )
    applied_env = _merge_env(
        resolved, change.get("env") or {}, baseline_env, source="hyperparam",
        run_dir=run_dir, warnings=composition["warnings"],
    )
    role.update(changed_keys=applied_flags, env_keys=applied_env)


def _sync_serve_args(resolved: dict[str, Any], original: dict[str, Any]) -> None:
    """Project the final argv into the two inputs used by AISBench translate()."""
    if resolved.get("deployment") is not None:
        services = [s for s in resolved["deployment"]["services"] if s["role"] in {"prefill", "decode"}]
        if not services:
            raise FinalComposeError("missing PD compute services")
        resolved["serve_command"] = list(services[0]["argv"])
        caps = [_flags_from_command(s["argv"]).get("max-model-len") for s in services]
        if all(caps):
            resolved.setdefault("serve_args", {})["max_model_len"] = min(map(int, caps))
        return
    command = resolved.get("serve_command")
    if not isinstance(command, list):
        raise FinalComposeError("resolved.serve_command is not a list")
    if command == original["serve_command"] and isinstance(resolved.get("serve_args"), dict):
        return
    flags = _flags_from_command(command)
    args = resolved.setdefault("serve_args", {})
    for flag, (field, cast) in _SERVE_ARG_FIELDS.items():
        if flag not in flags:
            args.pop(field, None)
            continue
        value = flags[flag]
        try:
            args[field] = cast(value)
        except (TypeError, ValueError) as exc:
            raise FinalComposeError(
                f"cannot parse launch flag --{flag}: {value!r}"
            ) from exc
    if "max_model_len" not in args:
        raise FinalComposeError("final launch requires --max-model-len")
    if "max_model_len" in resolved:
        resolved["max_model_len"] = args["max_model_len"]
    # Rebuild extras so old values cannot override a new flag or restore
    # a switch removed by the winning snapshot.
    extra = []
    for name, value in flags.items():
        if name in _SERVE_ARG_FIELDS or name in {"served-model-name", "model", "host", "port"}:
            continue
        extra.append(f"--{name}")
        if value is not True:
            extra.append(_render(value))
    resolved["extra_serve_args"] = extra


def compose_final_resolved(
    run_dir: Path | str, baseline_resolved: dict[str, Any], *, accepted: dict | None = None
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compose the final delivery resolved config.

    Verify installed files on their serving nodes. The caller persists the result.
    """
    run_dir = Path(run_dir)
    if not isinstance(baseline_resolved, dict):
        raise FinalComposeError("baseline resolved is not an object")
    resolved = copy.deepcopy(baseline_resolved)
    composition: dict[str, Any] = {
        "schema_version": 1,
        "baseline_resolved_sha256": _canonical_sha(baseline_resolved),
        "roles": {},
        "warnings": [],
    }
    quant = _result_path(run_dir, "quant", accepted)
    if accepted is not None and quant is None:
        composition["roles"]["quant"] = {"status": "skipped", "reason": "no accepted delivery"}
    else:
        _quant(resolved, run_dir, composition, quant)
    _kernel(run_dir, composition, _result_path(run_dir, "kernel", accepted))
    _hyperparam(resolved, run_dir, composition, _result_path(run_dir, "hyperparam", accepted))
    _sync_serve_args(resolved, baseline_resolved)

    command = resolved.get("serve_command")
    if not isinstance(command, list) or not command:
        raise FinalComposeError("composed resolved.serve_command is empty")
    composition["final_resolved_sha256"] = _canonical_sha(resolved)
    return resolved, composition
