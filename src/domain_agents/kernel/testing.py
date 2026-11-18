"""Standalone build/test support. Commands run trusted code, not an OS sandbox."""

from __future__ import annotations

import os
import re
import time
from pathlib import Path

from . import validation
from .checkpoints import complete_round, register_plan
from .context import KernelContext, plan_signature, source_manifest
from .contracts import ContractError, atomic_json, finite_number, read_json, require
from .execution import run_command
from .iterations import restore, select
from .iterations import snapshot as save_source
from .source_git import SourceGit


def prepare(context: KernelContext, plan_ref: str) -> dict:
    plan = context.plan(plan_ref)
    validation.validate_plan(context, plan)
    context.start()
    root = context.writable(context.scratch / "baseline-source")
    snapshot = context.writable(root / "manifest.json")
    if snapshot.exists():
        raise ContractError("baseline snapshot already exists; use a new workspace to reset")
    register_plan(context, plan_ref, plan_signature(plan))
    manifest = source_manifest(plan)
    history = SourceGit(context, plan["_source_path"], plan["files"])
    commit = history.init()
    state = {"files": manifest, "source_commit": commit,
             "plan_sha256": plan_signature(plan), "created_epoch": time.time()}
    atomic_json(snapshot, state)
    return state


def self_test(context: KernelContext, plan_ref: str, label: str, *,
              allow_execution: bool = False, host: str | None = None) -> dict:
    if not allow_execution:
        raise ContractError("execution requires --allow-local-execution; commands are NOT sandboxed")
    if not re.fullmatch(r"baseline|candidate-[0-9]{3,}", label):
        raise ContractError("label must be baseline or candidate-NNN")
    plan = context.plan(plan_ref)
    validation.validate_plan(context, plan)
    mode = plan.get("execution_mode")
    if plan.get("targets") is not None:
        from .distributed import self_test as distributed_test
        return distributed_test(context, plan_ref, plan, label)
    grant = context.brief["resource_grant"]
    if mode == "cpu_fixture":
        if grant is not None:
            raise ContractError("cpu_fixture requires resource_grant=null; no NPU validation is claimed")
        device_env = {"ASCEND_RT_VISIBLE_DEVICES": "", "CUDA_VISIBLE_DEVICES": ""}
    elif mode == "single_node_npu":
        nodes = [n for n in (grant or {}).get("nodes", []) if n["host"] == host]
        if len(nodes) != 1:
            raise ContractError("--host must match the granted host; caller must run on that actual node")
        node = nodes[0]
        if plan.get("execution_host", host) != host:
            raise ContractError("--host differs from frozen execution_host")
        if len(grant["nodes"]) > 1 and plan.get("execution_host") != host:
            raise ContractError("multi-node grants require a frozen execution_host for single-node tests")
        runtime_ids = plan.get("runtime_device_ids", node["cards"])
        if (not isinstance(runtime_ids, list) or len(runtime_ids) != len(node["cards"])
                or any(type(i) is not int or i < 0 for i in runtime_ids)
                or len(runtime_ids) != len(set(runtime_ids))):
            raise ContractError("runtime_device_ids must map each granted card to a unique nonnegative runtime ID")
        device_env = {"ASCEND_RT_VISIBLE_DEVICES": ",".join(map(str, runtime_ids)),
                      "NPU_VISIBLE_DEVICES": ",".join(map(str, node["cards"]))}
    else:
        raise ContractError("unknown execution_mode or missing explicit targets")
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
    history = SourceGit.open(context) if "source_commit" in snapshot else None
    if history:
        commit = snapshot["source_commit"] if label == "baseline" else history.attempt(label)
    directory.mkdir(parents=True)
    if history:
        atomic_json(directory / "source.json", before)
    else:
        # Existing workspaces have measured file snapshots predating Git tracking.
        save_source(context, plan, directory)
    summary = {"local_profile": plan["local_profile"], "label": label,
               "brief_id": context.brief["brief_id"], "execution_mode": mode,
               "source_files": before, "plan_sha256": plan_signature(plan),
               "measurement_protocol": require(plan, "measurement_protocol", dict),
               "execution_host": host,
               "ok": False, "steps": [], "precision_pass": False}
    if history:
        summary["source_commit"] = commit
    timeout = finite_number(plan.get("command_timeout_sec"), "command_timeout_sec", positive=True)
    from .progress import runtime_step, current_store
    progress_stage = "baseline" if label == "baseline" else "optimization"
    try:
        for stage in ("build", "effective", "align", "accuracy", "perf"):
            spec = plan.get(stage)
            if stage == "build" and spec is None:
                continue
            if stage == "align" and plan["implementation_kind"] != "compiled":
                continue
            if not isinstance(spec, dict):
                raise ContractError(f"{stage}: missing command specification")
            argv = require(spec, "argv", list, f"{stage}.")
            if not argv or any(not isinstance(a, str) or not a for a in argv):
                raise ContractError(f"{stage}.argv: expected nonempty string list")
            result_path = context.writable(directory / f"{stage}.json")
            substitutions = {"{result_path}": str(result_path),
                             "{source_dir}": plan["_source_path"],
                             "{baseline_dir}": str(context.evidence / "tests/baseline"),
                             "{workspace}": str(context.workspace)}
            expanded = []
            for argument in argv:
                for token, value in substitutions.items():
                    argument = argument.replace(token, value)
                expanded.append(argument)
            child_env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", **device_env}
            # TUNER_DOMAIN_REAP_MARK 照传不摘：自测阶段经 serve/起服脚本拉起的
            # 服务进程会 daemonize 脱管（父进程死后归 PID 1），摘了标记＝
            # collect 侧 reap_by_mark 扫不到它们＝49GB 级孤儿占卡堵下一域
            # （1119 联调 run …20261118-153829 实锤：EngineCore 孤儿占 NPU 8，
            # serving 交接 spawn_busy_refused）。带标记的服务进程死后由
            # collect 终态收割——这正是 spawn 打标的目的。
            runtime_step(context, progress_stage, "performance" if stage == "perf" else stage,
                         candidate_id=label, message=f"Running {stage}: {label}")
            outcome = run_command(expanded, cwd=Path(plan["_source_path"]),
                                  log_path=context.writable(directory / f"{stage}.log"),
                                  timeout_sec=min(timeout, context.remaining()), env=child_env)
            summary["steps"].append({"stage": stage, **outcome})
            if not outcome["ok"]:
                summary["error"] = f"{stage} command failed or timed out"
                break
            context.remaining()
            if stage == "build" and plan["implementation_kind"] == "compiled":
                build = read_json(result_path)
                if build.get("source_files") != before or build.get("artifacts") != validation.runtime_manifest(context, plan):
                    raise ContractError("build artifacts are not bound to the current source")
                if label != "baseline" and before != baseline["source_files"] and build["artifacts"] == baseline["runtime_files"]:
                    raise ContractError("compiled candidate reused unchanged baseline artifacts; prove a fresh build")
                summary["build"] = build
            elif stage == "effective":
                report = read_json(result_path)
                summary["implementation"] = validation.implementation(context, plan, report)
                summary["runtime_files"] = validation.runtime_manifest(context, plan)
                for index, name in enumerate(plan["runtime_files"]):
                    (directory / f"runtime-{index}").write_bytes(context.writable(name).read_bytes())
            elif stage in {"align", "accuracy"}:
                report = read_json(result_path)
                summary[stage] = validation.accuracy(context, plan, report)
                if stage == "align":
                    continue
                summary["precision_pass"] = True
            elif stage == "perf":
                report = read_json(result_path)
                summary["case_performance"] = validation.performance(context, plan, report,
                    baseline=None if label == "baseline" else baseline)
                summary["kernel_avg_us"] = sum(row["median_us"] for row in summary["case_performance"].values()) / len(summary["case_performance"])
                summary["ok"] = True
            if stage != "build" and validation.runtime_manifest(context, plan) != summary["runtime_files"]:
                raise ContractError("runtime artifacts changed during measurement")
            if stage != "build" and plan["implementation_kind"] == "compiled" and summary["build"]["artifacts"] != summary["runtime_files"]:
                raise ContractError("loaded artifacts differ from the current build")
        if source_manifest(plan) != before:
            summary["ok"] = False
            summary["error"] = "source files changed during measurement; results are stale"
    except (ContractError, ValueError, OSError) as exc:
        summary["ok"] = False
        summary["error"] = str(exc)
    atomic_json(context.writable(directory / "validation.json"), summary)
    if summary["ok"]:
        marker = context.evidence / "restore.json"
        if marker.is_file():
            atomic_json(marker, {"label": label, "source_files": before, "runtime_revalidation_required": False})
    if (label == "baseline" and summary["ok"]) or label != "baseline":
        summary["selection"] = select(context, summary)
        atomic_json(context.writable(directory / "validation.json"), summary)
        if label != "baseline":
            if summary["selection"]["kept"]:
                if history:
                    history.accept(label)
            else:
                summary["restore"] = restore(context, plan_ref, summary["selection"]["best_label"], rejected=label)
                atomic_json(context.writable(directory / "validation.json"), summary)
        atomic_json(context.evidence / "selection.json", summary["selection"])
        if label != "baseline":
            from .stopping import evaluate
            try:
                summary["stop_evaluation"] = evaluate(context, plan, summary)
                summary["selection"]["action"] = summary["stop_evaluation"]["action"]
            except ContractError as exc:
                summary["stop_evaluation"] = {"error": str(exc), "action": "stop"}
                summary["selection"]["action"] = "stop"
            atomic_json(context.evidence / "selection.json", summary["selection"])
            atomic_json(context.writable(directory / "validation.json"), summary)
    progress = current_store(context)
    if progress:
        progress.safe(lambda: progress.tested(summary, (directory / "validation.json").relative_to(context.workspace).as_posix()))
    if summary.get("restore", {}).get("runtime_revalidation_required"):
        # The raw validation and restore.json describe the interrupted rollback.
        # It is not a completed iteration for delivery or for resumption.
        return summary
    local_log_path = context.writable(context.evidence / "local_iteration_log.json")
    local_log = (read_json(local_log_path) if local_log_path.exists() else
                 {"local_profile": plan["local_profile"], "official_contract": False, "rounds": []})
    local_log["rounds"].append({"label": label, "ok": summary["ok"],
                                "precision_pass": summary["precision_pass"],
                                "kernel_avg_us": summary.get("kernel_avg_us"),
                                "source_files": before, "claim_only": True,
                                "e2e_measured": False,
                                "validation": str((directory / "validation.json").relative_to(context.workspace))})
    atomic_json(local_log_path, local_log)
    if "selection" in summary:
        decision = "baseline" if label == "baseline" else (
            "keep" if summary["selection"]["kept"] else "rollback")
        number = sum(r["label"] != "baseline" for r in local_log["rounds"])
        complete_round(context, number, decision,
                       f"{label}: {summary['selection']['reason']}; best={summary['selection']['best_label']}",
                       f"tests/{label}/validation.json", local_harness=True)
    return summary
