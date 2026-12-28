"""Compose FINAL_BENCH launch parameters from collected model and serving changes.

Kernel patches are already installed by the role. The benchmark uses the current
runtime without loading the Kernel contract or probing installation targets.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

from domain_agents.common.model_service.inputs import bind_model
from tuner import delivery
from tuner.domains.brief import baseline_bindings, serving_env_from_resolved
from tuner.domains.handoff import PROTECTED_ENV, binding_warnings
from tuner.domains.result import delivery_status, proposal_refs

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
        "tp-degree",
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


_CONFIG_ERRORS = (OSError, KeyError, ValueError, TypeError, IndexError, AttributeError, OverflowError, RecursionError)


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_bytes())
    except (OSError, ValueError, RecursionError):
        return None
    return data if isinstance(data, dict) else None


def write_final_composition(run_dir: Path, resolved: dict, composition: dict) -> None:
    """Persist the paired final deployment and workload selection."""
    from tuner.state.artifacts import atomic_write_json

    (run_dir / COMPOSITION_REL).parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(run_dir / COMPOSITION_REL, composition)
    atomic_write_json(run_dir / RESOLVED_REL, resolved)


def _canonical_sha(data: dict[str, Any]) -> str:
    raw = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _rel(run_dir: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(run_dir.resolve()).as_posix()
    except ValueError:
        return str(path)


def _result_path(run_dir: Path, slot: str, accepted: dict | None, warnings: list[str]) -> Path | None:
    if accepted is None:
        # Standalone inspection has no collect order.
        paths = list(run_dir.glob(f"domains/{slot}/*/result.json"))
        if len(paths) > 1:
            warnings.append(f"{slot} 有多轮结果，缺少收账顺序，跳过提案")
        return paths[0] if len(paths) == 1 else None
    entry = accepted.get(slot)
    path = entry.get("path") if isinstance(entry, dict) else None
    if not isinstance(path, str) or not path:
        if isinstance(entry, dict) and entry.get("workload_result"):
            return None
        if slot in accepted:
            warnings.append(f"{slot} 缺少结果登记，跳过提案")
        return None
    return run_dir / path


def _proposal(path: Path, source: str, warnings: list[str], rejected: list[str]) -> tuple[dict, dict]:
    """Read the launch delta only. Domain contracts were checked at collect."""
    result = _read_json(path) or {}
    if delivery_status(result) not in ("completed", "partial"):
        warnings.append(f"{source} 没有可采用的正向交付，沿用已有启动参数")
        return result, {}
    candidates = []
    for ref in proposal_refs(result):
        if not isinstance(ref, str) or ref in rejected:
            continue
        file = path.parent / ref
        try:
            if not file.resolve().is_relative_to(path.parent.resolve()):
                continue
        except (OSError, RuntimeError, ValueError):
            continue
        proposal = _read_json(file) or {}
        if isinstance(proposal.get("change"), dict):
            candidates.append(proposal)
    if len(candidates) == 1:
        return result, candidates[0]
    summary = result.get("claimed_summary")
    best = summary.get("best_proposal_id") if isinstance(summary, dict) else None
    if best:
        for proposal in candidates:
            if proposal.get("id") == best:
                return result, proposal
    warnings.append(f"{source} 无法确定可用提案，沿用已有启动参数")
    return result, {}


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


def _usable_flag(key: str, value: Any) -> bool:
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", key):
        return False
    if value is None:
        return key != "max-model-len"
    if isinstance(value, str) and ("\x00" in value or value.startswith("--")):
        return False
    if key not in _SERVE_ARG_FIELDS:
        return True
    if key == "dtype":
        return isinstance(value, str) and bool(value.strip())
    try:
        number = _SERVE_ARG_FIELDS[key][1](str(value))
    except (TypeError, ValueError, OverflowError):
        return False
    return number > 0 and (key != "gpu-memory-utilization" or number <= 1)


def _apply_delta(
    resolved: dict,
    flags: dict[str, Any],
    baseline_flags: dict[str, Any],
    *,
    source: str,
    changed_keys: list[str],
    warnings: list[str],
) -> list[str]:
    """Apply only flags that differ from the baseline; keep earlier additions."""
    commands = [resolved["serve_command"]]
    if resolved.get("deployment") is not None:
        commands = [service["argv"] for service in resolved["deployment"]["services"]
                    if service["role"] in {"prefill", "decode"}]
    applied: list[str] = []
    for key in changed_keys:
        if not isinstance(key, str):
            warnings.append(f"{source} 启动参数名无效，已跳过")
            continue
        # OptiX includes removed flags in changed_keys only.
        value = flags.get(key)
        if _same(value, baseline_flags.get(key)):
            continue
        if key.replace("_", "-").removeprefix("no-") in _PROTECTED_FLAGS:
            warnings.append(f"{source} 忽略对 --{key} 的修改，保留部署配置")
            continue
        if not _usable_flag(key, value):
            warnings.append(f"{source} 启动参数 --{key} 无效，保留原值")
            continue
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
    try:
        frozen.update(baseline_bindings(run_dir, resolved))
    except ValueError:
        warnings.append(f"{source} 设备绑定信息无法解析，沿用部署绑定")
    warnings.extend(binding_warnings(frozen, env, source))
    for key, value in env.items():
        if key in PROTECTED_ENV:
            continue
        if not isinstance(value, str) or "\x00" in value or not key or "=" in key or "\x00" in key:
            warnings.append(f"{source} 环境变量 {key} 无效，已跳过")
            continue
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
    record = delivery.read_base_record(run_dir)
    if not record or not record.get("model_path"):
        if result_path or delivery.record_path(run_dir).exists():
            composition["warnings"].append("quant 模型记录不可用，沿用基线模型")
        return
    # Paths belong to the serving environment. Do not inspect weights here.
    if isinstance(record.get("model_path_rel"), str) and record["model_path_rel"].strip():
        record["model_path"] = os.path.abspath(record["model_path"])
    resolved.update(bind_model(resolved, record))
    composition["roles"]["quant"] = {
        "status": "applied",
        "record": "state/delivered-model.json",
        "model_path": resolved["model_path"],
        "quantization": record.get("quantization"),
    }


def _pd_delta(resolved: dict, changes: dict, warnings: list[str]) -> list[str]:
    """Only apply explicit per-role flags on the existing PD topology."""
    plan = resolved.get("deployment") or {}
    if plan.get("mechanism") != "pd_disaggregated":
        warnings.append("hyperparam 缺少 PD 部署，跳过 PD 参数")
        return []
    applied = []
    for name, pair in changes.items():
        param, _, role = name.rpartition("_")
        flag = param.lower().replace("_", "-")
        targets = [s for s in plan["services"] if s["role"] == role]
        if (role not in {"prefill", "decode"} or len(targets) != 1
                or flag not in {"max-num-seqs", "max-num-batched-tokens", "gpu-memory-utilization",
                                "block-size", "max-model-len", "async-scheduling", "enable-chunked-prefill"}
                or not isinstance(pair, dict) or "winner" not in pair):
            warnings.append(f"hyperparam 无法应用 PD 参数 {name}，已跳过")
            continue
        argv = targets[0]["argv"]
        current = _flags_from_command(argv)
        if flag in current and not _same(current[flag], pair.get("baseline")):
            warnings.append(f"hyperparam PD 参数 {name} 基线不一致，保留原值")
            continue
        value = pair["winner"]
        if value is None or not _usable_flag(flag, value):
            warnings.append(f"hyperparam PD 参数 {name} 无效，保留原值")
            continue
        _set_flag(argv, f"no-{flag}", True if value is False else None)
        _set_flag(argv, flag, value)
        applied.append(name)
    return applied


def _apply_proposal(
    resolved: dict, run_dir: Path, composition: dict, source: str, path: Path, rejected: list[str],
) -> None:
    warnings = composition["warnings"]
    result, proposal = _proposal(path, source, warnings, rejected)
    if not proposal:
        return
    change = proposal["change"]
    role = composition["roles"][source]
    from tuner.domains.registry import builtin_registry

    adapter = builtin_registry().delivery_adapter_for(source, proposal)
    if adapter is not None:
        brief = _read_json(path.parent / "handoff_brief.json") or {}
        details = adapter.compose_delivery(resolved, brief, proposal, path.parent)
        role.update(status="partial" if delivery_status(result) == "partial" else "applied",
                    result=_rel(run_dir, path), proposal=proposal.get("id"), **details)
        return
    if source == "hyperparam":
        role.update(result=_rel(run_dir, path), proposal=proposal.get("id"))
        if proposal.get("kind") == "pd_parameter_delta":
            keys = _pd_delta(resolved, change["pd_parameter_delta"], warnings)
            if keys:
                status = "partial" if delivery_status(result) == "partial" else "applied"
                role.update(status=status, changed_keys=keys, env_keys=[])
            return
    if proposal.get("kind") != "config_snapshot":
        warnings.append(f"{source} 提案没有启动参数快照，已跳过")
        return
    baseline_flags = _flags_from_command(resolved["serve_command"])
    baseline_env = serving_env_from_resolved(resolved)
    if source == "hyperparam":
        brief = _read_json(path.parent / "handoff_brief.json") or {}
        reference = brief.get("baseline_reference")
        if not isinstance(reference, dict):
            warnings.append("hyperparam 缺少任务书基线，使用当前启动参数计算差异")
            reference = {}
        base_config = reference.get("effective_config")
        if not isinstance(base_config, dict):
            base_config = {}
        if isinstance(base_config.get("serving_flags"), dict):
            baseline_flags = base_config["serving_flags"]
        for section in (base_config, reference.get("launch")):
            if isinstance(section, dict) and isinstance(section.get("env"), dict):
                baseline_env.update(section["env"])

    flags = change.get("serving_flags", {})
    keys = change.get("changed_keys")
    if not isinstance(flags, dict):
        warnings.append(f"{source} 启动参数格式错误，保留原值")
        flags, keys = {}, []
    if not isinstance(keys, list):
        keys = list(flags)
    elif source == "hyperparam":
        # Explicit removals only appear in changed_keys. Keep them, but a
        # stale list must not hide other changes present in the snapshot.
        missing = [k for k, v in flags.items() if k not in keys and not _same(v, baseline_flags.get(k))]
        if missing:
            warnings.append(f"{source} changed_keys 有遗漏，按实际快照补充变更")
            keys = [*keys, *missing]
    elif not any(isinstance(k, str) and k for k in keys) and flags:
        warnings.append(f"{source} changed_keys 为空，按实际快照计算差异")
        keys = list(flags)
    if source == "quant":
        # bind_model already selected the model, tokenizer and quantization.
        bound = {"model", "served-model-name", "quantization", "tokenizer", "tokenizer-path"}
        keys = [k for k in keys if isinstance(k, str) and k not in bound]
    applied = _apply_delta(resolved, flags, baseline_flags, source=source, changed_keys=keys, warnings=warnings)
    env = change.get("env", {})
    if not isinstance(env, dict):
        warnings.append(f"{source} 环境变量格式错误，保留原值")
        env = {}
    applied_env = _merge_env(
        resolved, env, baseline_env, source=source, run_dir=run_dir, warnings=warnings,
    )
    if source == "hyperparam":
        if applied or applied_env:
            role["status"] = "partial" if delivery_status(result) == "partial" else "applied"
        role.update(changed_keys=applied, env_keys=applied_env)


def _sync_serve_args(resolved: dict[str, Any], original: dict[str, Any], warnings: list[str]) -> None:
    """Project the final argv into the two inputs used by AISBench translate()."""
    if resolved.get("deployment") is not None:
        services = [s for s in resolved["deployment"]["services"] if s["role"] in {"prefill", "decode"}]
        if not services:
            warnings.append("未找到 PD 计算服务，沿用原启动参数")
            return
        resolved["serve_command"] = list(services[0]["argv"])
        caps = [_flags_from_command(s["argv"]).get("max-model-len") for s in services]
        if all(caps):
            try:
                resolved.setdefault("serve_args", {})["max_model_len"] = min(map(int, caps))
            except (ValueError, TypeError, OverflowError):
                warnings.append("PD 上下文长度无法解析，保留已有配置")
        return
    command = resolved.get("serve_command")
    if not isinstance(command, list):
        warnings.append("无法同步启动命令，沿用已有 serve_args")
        return
    if command == original.get("serve_command") and isinstance(resolved.get("serve_args"), dict):
        return
    flags = _flags_from_command(command)
    args = resolved.setdefault("serve_args", {})
    for flag, (field, cast) in _SERVE_ARG_FIELDS.items():
        if flag not in flags:
            if field != "max_model_len":
                args.pop(field, None)
            continue
        value = flags[flag]
        try:
            args[field] = cast(value)
        except (TypeError, ValueError, OverflowError):
            warnings.append(f"无法解析 --{flag}，保留已有配置")
    if "max_model_len" not in args:
        warnings.append("缺少 --max-model-len，沿用已有上下文配置")
        if resolved.get("max_model_len"):
            args["max_model_len"] = resolved["max_model_len"]
    if "max_model_len" in resolved and "max_model_len" in args:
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
    """Apply collected launch changes independently, preserving the last usable config."""
    run_dir = Path(run_dir)
    warnings: list[str] = []
    if not isinstance(baseline_resolved, dict) or not baseline_resolved:
        baseline_resolved = _read_json(run_dir / "baseline/resolved.json")
        if not baseline_resolved:
            raise ValueError("FINAL_BENCH 缺少可用的基线起服配置")
        warnings.append("任务缺少基线配置，已读取 baseline/resolved.json")
    resolved = copy.deepcopy(baseline_resolved)
    if accepted is not None and not isinstance(accepted, dict):
        accepted = {}
        warnings.append("收账记录不可读，沿用基线配置")
    roles = {slot: {"status": "skipped"} for slot in ("quant", "kernel", "hyperparam")}
    if accepted and "kernel" in accepted:
        roles["kernel"] = {"status": "collected"}
    composition = {
        "schema_version": 1,
        "baseline_resolved_sha256": _canonical_sha(baseline_resolved),
        "roles": roles,
        "warnings": warnings,
    }

    # Model binding and optional launch deltas are independent. An unreadable
    # snapshot must not undo a successful model binding or an earlier delta.
    for slot in ("quant", "hyperparam"):
        if accepted is not None and slot not in accepted:
            continue
        path = _result_path(run_dir, slot, accepted, warnings)
        if slot == "quant":
            try:
                _quant(resolved, run_dir, composition, path)
            except _CONFIG_ERRORS as exc:
                warnings.append(f"quant 模型路径无法绑定（{type(exc).__name__}），沿用基线模型")
            if roles["quant"]["status"] != "applied":
                continue
        entry = accepted.get(slot, {}) if accepted is not None else {}
        workload = entry.get("workload") if isinstance(entry, dict) else None
        if workload and not isinstance(workload, dict):
            warnings.append(f"{slot} 负载建议不可读，沿用冻结负载")
            workload = None
        if path is None:
            if workload and entry.get("workload_result") and not workload.get("requires_proposal"):
                roles[slot]["workload"] = workload
                roles[slot]["workload_result"] = entry["workload_result"]
            continue
        candidate = copy.deepcopy(resolved)
        try:
            rejected = entry.get("rejected") or [] if isinstance(entry, dict) else []
            _apply_proposal(candidate, run_dir, composition, slot, path, rejected)
        except _CONFIG_ERRORS as exc:
            warnings.append(f"{slot} 提案无法应用（{type(exc).__name__}），沿用已有配置")
        else:
            resolved = candidate
            if workload and roles[slot]["status"] in {"applied", "partial"} and workload.get("requires_proposal", True):
                roles[slot]["workload"] = workload
    if resolved != baseline_resolved:
        try:
            _sync_serve_args(resolved, baseline_resolved, warnings)
        except _CONFIG_ERRORS as exc:
            warnings.append(f"起服参数同步失败（{type(exc).__name__}），沿用已有配置")
    composition["final_resolved_sha256"] = _canonical_sha(resolved)
    return resolved, composition
