"""Standalone build/test support. Commands run trusted code, not an OS sandbox."""

from __future__ import annotations

import os
import re
import time
from pathlib import Path

from .context import KernelContext, plan_signature, source_manifest
from .contracts import ContractError, atomic_json, finite_number, read_json, require
from .execution import measurement_value, run_command


def prepare(context: KernelContext, plan_ref: str) -> dict:
    plan = context.plan(plan_ref)
    context.start()
    root = context.writable(context.scratch / "baseline-source")
    snapshot = context.writable(root / "manifest.json")
    if snapshot.exists():
        raise ContractError("baseline snapshot already exists; use a new workspace to reset")
    manifest = source_manifest(plan)
    for name in plan["files"]:
        target = context.writable(root / "files" / name)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((Path(plan["_source_path"]) / name).read_bytes())
    state = {"files": manifest, "plan_sha256": plan_signature(plan), "created_epoch": time.time()}
    atomic_json(snapshot, state)
    return state


def self_test(context: KernelContext, plan_ref: str, label: str, *,
              allow_execution: bool = False, host: str | None = None) -> dict:
    if not allow_execution:
        raise ContractError("execution requires --allow-local-execution; commands are NOT sandboxed")
    if not re.fullmatch(r"baseline|candidate-[0-9]{3,}", label):
        raise ContractError("label must be baseline or candidate-NNN")
    plan = context.plan(plan_ref)
    mode = plan.get("execution_mode")
    grant = context.brief["resource_grant"]
    if mode == "cpu_fixture":
        if grant is not None:
            raise ContractError("cpu_fixture requires resource_grant=null; no NPU validation is claimed")
        device_env = {"ASCEND_RT_VISIBLE_DEVICES": "", "CUDA_VISIBLE_DEVICES": ""}
    elif mode == "single_node_npu":
        if not grant or len(grant["nodes"]) != 1:
            raise ContractError("this prototype executes single-node granted jobs only")
        node = grant["nodes"][0]
        if host != node["host"]:
            raise ContractError("--host must match the granted host; caller must run on that actual node")
        runtime_ids = plan.get("runtime_device_ids", node["cards"])
        if (not isinstance(runtime_ids, list) or len(runtime_ids) != len(node["cards"])
                or any(type(i) is not int or i < 0 for i in runtime_ids)
                or len(runtime_ids) != len(set(runtime_ids))):
            raise ContractError("runtime_device_ids must map each granted card to a unique nonnegative runtime ID")
        device_env = {"ASCEND_RT_VISIBLE_DEVICES": ",".join(map(str, runtime_ids)),
                      "NPU_VISIBLE_DEVICES": ",".join(map(str, node["cards"]))}
    else:
        raise ContractError("execution_mode must be cpu_fixture or single_node_npu; multi-node not implemented")
    context.remaining()
    snapshot = read_json(context.scratch / "baseline-source" / "manifest.json")
    if snapshot.get("plan_sha256") != plan_signature(plan):
        raise ContractError("kernel context changed since prepare; use a new workspace")
    before = source_manifest(plan)
    baseline_path = context.evidence / "tests" / "baseline" / "validation.json"
    if label == "baseline":
        if before != snapshot["files"]:
            raise ContractError("baseline source differs from prepared snapshot")
    else:
        baseline = read_json(baseline_path)
        if not baseline.get("ok") or baseline["source_files"] != snapshot["files"]:
            raise ContractError("candidate testing requires a valid baseline first")
    directory = context.writable(context.evidence / "tests" / label)
    if directory.exists():
        raise ContractError(f"test label already exists; choose a fresh candidate label: {label}")
    directory.mkdir(parents=True)
    summary = {"local_profile": "kernel-local-v0.1", "label": label,
               "brief_id": context.brief["brief_id"], "execution_mode": mode,
               "source_files": before, "plan_sha256": plan_signature(plan),
               "measurement_protocol": require(plan, "measurement_protocol", dict),
               "ok": False, "steps": [], "precision_pass": False}
    timeout = finite_number(plan.get("command_timeout_sec"), "command_timeout_sec", positive=True)
    try:
        for stage in ("build", "accuracy", "perf"):
            spec = plan.get(stage)
            if stage == "build" and spec is None:
                continue
            if not isinstance(spec, dict):
                raise ContractError(f"{stage}: missing command specification")
            argv = require(spec, "argv", list, f"{stage}.")
            if not argv or any(not isinstance(a, str) or not a for a in argv):
                raise ContractError(f"{stage}.argv: expected nonempty string list")
            result_path = context.writable(directory / f"{stage}.json")
            substitutions = {"{result_path}": str(result_path),
                             "{source_dir}": plan["_source_path"],
                             "{workspace}": str(context.workspace)}
            expanded = []
            for argument in argv:
                for token, value in substitutions.items():
                    argument = argument.replace(token, value)
                expanded.append(argument)
            child_env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", **device_env}
            child_env.pop("TUNER_DOMAIN_REAP_MARK", None)
            outcome = run_command(expanded, cwd=Path(plan["_source_path"]),
                                  log_path=context.writable(directory / f"{stage}.log"),
                                  timeout_sec=min(timeout, context.remaining()), env=child_env)
            summary["steps"].append({"stage": stage, **outcome})
            if not outcome["ok"]:
                summary["error"] = f"{stage} command failed or timed out"
                break
            context.remaining()
            if stage == "accuracy":
                if read_json(result_path).get("precision") != "pass":
                    summary["error"] = "accuracy did not explicitly report precision=pass"
                    break
                summary["precision_pass"] = True
            elif stage == "perf":
                field = require(spec, "metric_field", str, "perf.")
                summary["kernel_avg_us"] = measurement_value(result_path, field)
                summary["ok"] = True
        if source_manifest(plan) != before:
            summary["ok"] = False
            summary["error"] = "source files changed during measurement; results are stale"
    except (ContractError, ValueError, OSError) as exc:
        summary["ok"] = False
        summary["error"] = str(exc)
    atomic_json(context.writable(directory / "validation.json"), summary)
    local_log_path = context.writable(context.evidence / "local_iteration_log.json")
    local_log = (read_json(local_log_path) if local_log_path.exists() else
                 {"local_profile": "kernel-local-v0.1", "official_contract": False, "rounds": []})
    local_log["rounds"].append({"label": label, "ok": summary["ok"],
                                "precision_pass": summary["precision_pass"],
                                "kernel_avg_us": summary.get("kernel_avg_us"),
                                "source_files": before, "claim_only": True,
                                "e2e_measured": False,
                                "validation": str((directory / "validation.json").relative_to(context.workspace))})
    atomic_json(local_log_path, local_log)
    return summary
