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

from tuner import delivery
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
    }
)
_PROTECTED_ENV = frozenset(
    {
        "ASCEND_RT_VISIBLE_DEVICES",
        "NPU_VISIBLE_DEVICES",
        "VLLM_HOST_IP",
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


def _latest(run_dir: Path, pattern: str) -> Path | None:
    paths = [p for p in run_dir.glob(pattern) if p.is_file()]
    if not paths:
        return None
    return max(paths, key=lambda p: (p.stat().st_mtime, p.as_posix()))


def _render(value: Any) -> str:
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _flag_present(command: list[Any], key: str) -> tuple[bool, Any]:
    prefix = f"--{key}"
    for i, token in enumerate(command):
        text = str(token)
        if text == prefix:
            return True, command[i + 1] if i + 1 < len(command) else None
        if text.startswith(prefix + "="):
            return True, text.split("=", 1)[1]
    return False, None


def _set_flag(command: list[Any], key: str, value: Any) -> None:
    """Remove all existing occurrences, then append the new value."""
    prefix = f"--{key}"
    out: list[Any] = []
    i = 0
    while i < len(command):
        text = str(command[i])
        if text == prefix:
            i += 2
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
    command: list[Any],
    flags: dict[str, Any],
    baseline_flags: dict[str, Any],
    *,
    source: str,
    changed_keys: list[str] | None = None,
) -> list[str]:
    """Apply only flags that differ from the baseline; keep earlier additions."""
    keys = changed_keys or [
        key for key, value in flags.items() if not _same(value, baseline_flags.get(key))
    ]
    applied: list[str] = []
    for key in keys:
        if key not in flags:
            continue
        value = flags[key]
        if _same(value, baseline_flags.get(key)):
            continue
        if key in _PROTECTED_FLAGS:
            raise FinalComposeError(
                f"{source} attempted to change frozen launch flag --{key}"
            )
        _set_flag(command, key, value)
        applied.append(key)
    return applied


def _merge_env(
    resolved: dict[str, Any],
    env: dict[str, Any],
    baseline_env: dict[str, Any],
    *,
    source: str,
) -> list[str]:
    applied: list[str] = []
    target = resolved.setdefault("environment", {})
    if not isinstance(target, dict):
        target = {}
        resolved["environment"] = target
    for key, value in env.items():
        if _same(value, baseline_env.get(key)):
            continue
        if key in _PROTECTED_ENV:
            raise FinalComposeError(
                f"{source} attempted to change protected env {key}"
            )
        target[key] = value
        applied.append(key)
    alias = resolved.get("env")
    if isinstance(alias, dict):
        for key in applied:
            alias[key] = target[key]
    return applied


def _positional_model(command: list[Any]) -> int:
    try:
        serve = command.index("serve")
    except ValueError as exc:
        raise FinalComposeError("resolved.serve_command has no 'serve'") from exc
    for i in range(serve + 1, len(command)):
        if not str(command[i]).startswith("--"):
            return i
    raise FinalComposeError("resolved.serve_command has no model positional")


def _set_model_path(resolved: dict[str, Any], model_path: str) -> None:
    command = resolved.get("serve_command")
    if not isinstance(command, list):
        raise FinalComposeError("resolved.serve_command is not a list")
    present, _ = _flag_present(command, "model")
    if present:
        _set_flag(command, "model", model_path)
    else:
        command[_positional_model(command)] = model_path
    resolved["model_path"] = model_path
    ais = resolved.get("aisbench_args")
    if isinstance(ais, dict):
        ais["model_path"] = model_path


def _quant(resolved: dict[str, Any], run_dir: Path, composition: dict[str, Any]) -> None:
    record = delivery.load_base(run_dir)
    result_path = _latest(run_dir, "domains/quant/*/result.json")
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
    _set_model_path(resolved, model_path)

    quantization = record.get("quantization")
    if quantization:
        _set_flag(resolved["serve_command"], "quantization", quantization)

    if not record.get("tokenizer_included"):
        tokenizer = resolved.get("tokenizer")
        if tokenizer:
            _set_flag(resolved["serve_command"], "tokenizer", tokenizer)
        else:
            composition["warnings"].append(
                "quant model has no tokenizer and resolved has no baseline tokenizer; "
                "final launch may fail"
            )

    if result_path is not None:
        result = _read_json(result_path) or {}
        workspace = result_path.parent
        good, rejected = load_result_proposals(workspace, result)
        if rejected:
            composition["warnings"].append(
                f"quant: {len(rejected)} proposal(s) rejected by validation"
            )
        proposal = next(
            (item for item in good if item.get("kind") == "config_snapshot"), None
        )
        if proposal:
            change = proposal.get("change") or {}
            base_flags = _flags_from_command(resolved["serve_command"])
            base_env = resolved.get("environment") or {}
            flags = change.get("serving_flags") or {}
            flags = {
                key: value
                for key, value in flags.items()
                if key not in {"model", "served-model-name", "quantization", "tokenizer"}
            }
            _apply_delta(
                resolved["serve_command"],
                flags,
                base_flags,
                source="quant",
                changed_keys=[
                    key for key in (change.get("changed_keys") or []) if key in flags
                ]
                or None,
            )
            _merge_env(resolved, change.get("env") or {}, base_env, source="quant")

    composition["roles"]["quant"] = {
        "status": "applied",
        "record": "state/delivered-model.json",
        "model_path": model_path,
        "quantization": quantization,
    }


def _kernel(resolved: dict[str, Any], run_dir: Path, composition: dict[str, Any]) -> None:
    receipt_path = _latest(
        run_dir, "kernel/*/evidence/workflow/runtime-install.json"
    )
    if receipt_path is None:
        result_path = _latest(run_dir, "kernel/*/kernel_result.json")
        if result_path is not None:
            result = _read_json(result_path) or {}
            if result.get("proposals"):
                raise FinalComposeError(
                    "kernel has proposals but no runtime installation receipt: "
                    f"{_rel(run_dir, result_path)}"
                )
        composition["roles"]["kernel"] = {
            "status": "skipped",
            "reason": "no runtime-install",
        }
        return

    receipt = _read_json(receipt_path) or {}
    if receipt.get("state") != "installed":
        raise FinalComposeError(
            f"kernel runtime receipt state is not installed: {receipt.get('state')!r}"
        )
    nodes = receipt.get("nodes")
    if not isinstance(nodes, dict) or not nodes:
        raise FinalComposeError("kernel runtime receipt has no nodes")
    checked: dict[str, str] = {}
    for node, data in nodes.items():
        if not isinstance(data, dict):
            raise FinalComposeError(f"kernel runtime receipt node is invalid: {node}")
        root = Path(str(data.get("root") or ""))
        files = data.get("files") or {}
        if not root.is_dir() or not isinstance(files, dict):
            raise FinalComposeError(f"kernel runtime receipt node is unavailable: {node}")
        for name, expected in files.items():
            target = root / name
            if not target.is_file():
                # Accept both receipt coordinate systems: root is vllm_ascend,
                # or root is its parent.
                target = root.parent / name
            if not target.is_file() or _sha(target) != expected:
                raise FinalComposeError(
                    f"kernel installed file hash mismatch: {target}"
                )
            checked[name] = expected
    composition["roles"]["kernel"] = {
        "status": "applied",
        "receipt": _rel(run_dir, receipt_path),
        "files": checked,
    }


def _hyperparam(
    resolved: dict[str, Any], run_dir: Path, composition: dict[str, Any]
) -> None:
    result_path = _latest(run_dir, "domains/hyperparam/*/result.json")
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
    proposal = next(
        (item for item in good if item.get("kind") == "config_snapshot"), None
    )
    if proposal is None:
        raise FinalComposeError(
            f"hyperparam status {status} has no usable config_snapshot: "
            f"{_rel(run_dir, result_path)}"
        )
    if rejected:
        composition["warnings"].append(
            f"hyperparam: {len(rejected)} proposal(s) rejected by validation"
        )

    brief = _read_json(workspace / "handoff_brief.json") or {}
    base_config = (brief.get("baseline_reference") or {}).get("effective_config") or {}
    baseline_flags = base_config.get("serving_flags")
    if not isinstance(baseline_flags, dict):
        baseline_flags = _flags_from_command(resolved["serve_command"])
    baseline_env = base_config.get("env")
    if not isinstance(baseline_env, dict):
        baseline_env = resolved.get("environment") or {}

    change = proposal.get("change") or {}
    flags = change.get("serving_flags") or {}
    changed_keys = change.get("changed_keys")
    applied_flags = _apply_delta(
        resolved["serve_command"],
        flags,
        baseline_flags,
        source="hyperparam",
        changed_keys=list(changed_keys) if isinstance(changed_keys, list) else None,
    )
    applied_env = _merge_env(
        resolved, change.get("env") or {}, baseline_env, source="hyperparam"
    )
    proposal_file = workspace / "proposals" / "optix-best.json"
    composition["roles"]["hyperparam"] = {
        "status": "applied" if status == "completed" else "partial",
        "result": _rel(run_dir, result_path),
        "proposal": _rel(run_dir, proposal_file)
        if proposal_file.is_file()
        else str(proposal.get("id") or ""),
        "changed_keys": applied_flags,
        "env_keys": applied_env,
    }


def _sync_serve_args(resolved: dict[str, Any]) -> None:
    command = resolved.get("serve_command")
    if not isinstance(command, list):
        raise FinalComposeError("resolved.serve_command is not a list")
    args = resolved.get("serve_args")
    if not isinstance(args, dict):
        args = {}
        resolved["serve_args"] = args
    for flag, (field, cast) in _SERVE_ARG_FIELDS.items():
        present, value = _flag_present(command, flag)
        if not present or value is None:
            continue
        try:
            args[field] = cast(value)
        except (TypeError, ValueError) as exc:
            raise FinalComposeError(
                f"cannot parse launch flag --{flag}: {value!r}"
            ) from exc
    if "max_model_len" in resolved:
        resolved["max_model_len"] = args["max_model_len"]


def compose_final_resolved(
    run_dir: Path | str, baseline_resolved: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compose the final delivery resolved config.

    Pure read-only filesystem work; the caller writes and executes the result.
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
    _quant(resolved, run_dir, composition)
    _kernel(resolved, run_dir, composition)
    _hyperparam(resolved, run_dir, composition)
    _sync_serve_args(resolved)

    command = resolved.get("serve_command")
    if not isinstance(command, list) or not command:
        raise FinalComposeError("composed resolved.serve_command is empty")
    composition["final_resolved_sha256"] = _canonical_sha(resolved)
    return resolved, composition
