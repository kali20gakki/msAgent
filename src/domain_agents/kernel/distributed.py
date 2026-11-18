"""Kernel-owned source distribution and stage barriers across bound targets.

Stage launch is concurrent, not a collective barrier. A distributed operator
harness must initialize its own rendezvous and synchronize timed device work.
"""

from __future__ import annotations

import base64
import hashlib
import time
from pathlib import Path

from . import validation
from .checkpoints import complete_round
from .context import contained, digest, plan_signature, source_manifest
from .contracts import ContractError, atomic_json, read_json, require
from .iterations import best_label, select, snapshot
from .source_git import PENDING, SourceGit, tag
from .targets import parallel, rpc, validate_targets


def encoded(path):
    return {"sha256": validation.file_hash(path), "content": base64.b64encode(path.read_bytes()).decode()}


def deployment(context, plan, baseline=None):
    source = Path(plan["_source_path"])
    return {"action": "deploy", "source": {name: encoded(contained(source, name)) for name in source_manifest(plan)},
            "reference": encoded(context.evidence_reference(plan["reference_file"])),
            "baseline_source_files": baseline}


def flatten(responses):
    return {key + ":" + path: value for key, result in responses.items() for path, value in result["runtime_files"].items()}


def current_runtime(context, plan):
    validate_targets(context, plan)
    results = parallel(context, plan, {"action": "inspect"},
                       context.evidence / "target-inspections" / str(time.time_ns()))
    if any(result["source_files"] != source_manifest(plan) for result in results.values()):
        raise ContractError("deployed target source differs from current candidate")
    return flatten(results)


def stage(context, plan, name, label, directory):
    argv = require(require(plan, name, dict), "argv", list)
    if not argv or any(not isinstance(arg, str) or not arg or "\0" in arg for arg in argv):
        raise ContractError(f"{name}.argv must contain nonempty strings")
    timeout = min(plan["command_timeout_sec"], context.remaining() - 2)
    if timeout <= 0:
        raise ContractError("insufficient time for target stage and cleanup")
    from .progress import runtime_step
    runtime_step(context, "baseline" if label == "baseline" else "optimization",
                 "performance" if name == "perf" else name, candidate_id=label,
                 message=f"Running distributed {name}: {label}")
    from concurrent.futures import ThreadPoolExecutor
    results, errors = {}, {}
    with ThreadPoolExecutor(max_workers=len(plan["targets"])) as pool:
        pending = {target["id"]: pool.submit(rpc, context, plan, target,
                   {"action": "stage", "stage": name, "label": label, "argv": argv,
                    "timeout": timeout, "rank": rank, "world_size": len(plan["targets"]),
                    "run_id": digest({"brief": context.brief["brief_id"], "plan": plan_signature(plan), "label": label})}, directory / target["id"])
                   for rank, target in enumerate(plan["targets"])}
        for key, future in pending.items():
            try:
                results[key] = future.result()
            except (ContractError, ValueError, OSError) as exc:
                errors[key] = str(exc)
    if errors:
        raise ContractError(str(errors))
    return results


def validate_stage(context, plan, name, results, before, summary, baseline=None):
    for rank, target in enumerate(plan["targets"]):
        key = target["id"]
        result = results[key]
        if result["source_files"] != before:
            raise ContractError(f"{key}: source distribution fingerprint mismatch")
        report, runtime = result["report"], result["runtime_files"]
        target_plan = {**plan, "_runtime_manifest": runtime}
        target_summary = summary.setdefault("targets", {}).setdefault(key, {"binding": target})
        if name == "build":
            if plan["implementation_kind"] == "compiled":
                if report.get("source_files") != before or report.get("artifacts") != runtime:
                    raise ContractError(f"{key}: build is not bound to current source/artifacts")
                if baseline and before != baseline["source_files"] and runtime == baseline["targets"][key]["runtime_files"]:
                    raise ContractError(f"{key}: changed source reused baseline binaries")
                target_summary["build"] = report
            continue
        validation.implementation(context, target_plan, report)
        if name == "effective":
            target_summary["implementation"] = report["implementation"]
            target_summary["runtime_files"] = runtime
            if plan["implementation_kind"] == "compiled" and target_summary["build"]["artifacts"] != runtime:
                raise ContractError(f"{key}: loaded artifacts differ from build")
        elif runtime != target_summary["runtime_files"]:
            raise ContractError(f"{key}: runtime changed during measurement")
        if name in {"align", "accuracy"}:
            target_summary[name] = validation.accuracy(context, target_plan, report)
        elif name == "perf":
            if plan["test_scope"] == "collective":
                collective = require(report, "distributed", dict)
                if collective != {"rank": rank, "world_size": len(plan["targets"]),
                                  "run_id": results[key]["run_id"], "synchronized": True}:
                    raise ContractError(f"{key}: collective timing requires matching rank/run and synchronized device work")
            base = None if baseline is None else {"case_performance": baseline["targets"][key]["case_performance"],
                                                   "source_files": baseline["source_files"]}
            target_summary["case_performance"] = validation.performance(context, target_plan, report, base)


def self_test(context, plan_ref, plan, label):
    validate_targets(context, plan)
    context.remaining()
    prepared = read_json(context.scratch / "baseline-source/manifest.json")
    if prepared["plan_sha256"] != plan_signature(plan):
        raise ContractError("plan changed since prepare")
    before = source_manifest(plan)
    baseline = None
    if label == "baseline":
        if before != prepared["files"]:
            raise ContractError("baseline source differs from prepared snapshot")
    else:
        baseline = read_json(context.evidence / "tests/baseline/validation.json")
        if not baseline.get("ok") or baseline["source_files"] != prepared["files"]:
            raise ContractError("candidate requires a valid baseline")
        marker = context.evidence / "restore.json"
        if marker.exists() and read_json(marker).get("runtime_revalidation_required"):
            raise ContractError("unresolved target state; restore before another candidate")
    directory = context.writable(context.evidence / "tests" / label)
    if directory.exists():
        raise ContractError("test label already exists")
    history = SourceGit.open(context) if "source_commit" in prepared else None
    if history:
        commit = prepared["source_commit"] if label == "baseline" else history.attempt(label)
    directory.mkdir(parents=True)
    if history:
        atomic_json(directory / "source.json", before)
    else:
        snapshot(context, plan, directory)
    summary = {"local_profile": plan["local_profile"], "brief_id": context.brief["brief_id"],
               "label": label, "plan_sha256": plan_signature(plan), "execution_mode": plan["execution_mode"],
               "measurement_protocol": plan["measurement_protocol"], "source_files": before,
               "ok": False, "precision_pass": False, "steps": [], "targets": {},
               "aggregation": "mean of per-case maximum target medians; all target/case regressions gated",
               "e2e_measured": False}
    if history:
        summary["source_commit"] = commit
    atomic_json(context.evidence / "restore.json", {"label": label, "runtime_revalidation_required": True})
    try:
        summary["discovery"] = parallel(context, plan, {"action": "discover"}, directory / "discovery")
        deployed = parallel(context, plan, deployment(context, plan, prepared["files"]), directory / "deploy")
        if any(value["source_files"] != before for value in deployed.values()):
            raise ContractError("deployed source fingerprint mismatch")
        # All targets complete each stage before any target advances to the next.
        for name in ("build", "effective", "align", "accuracy", "perf"):
            if name == "build" and not plan.get("build"):
                continue
            if name == "align" and plan["implementation_kind"] != "compiled":
                continue
            results = stage(context, plan, name, label, directory / name)
            validate_stage(context, plan, name, results, before, summary, baseline)
            summary["steps"].append({"stage": name, "targets": list(results), "ok": True})
            if name == "accuracy":
                summary["precision_pass"] = True
        snapshots = parallel(context, plan, {"action": "snapshot", "freeze_baseline": label == "baseline"},
                             directory / "runtime-snapshots")
        for key, result in snapshots.items():
            if result["source_files"] != before or result["runtime_files"] != summary["targets"][key]["runtime_files"]:
                raise ContractError("target changed after measurement")
        summary["runtime_files"] = flatten(snapshots)
        summary["case_performance"] = {key + "/" + case: row for key, value in summary["targets"].items()
                                       for case, row in value["case_performance"].items()}
        summary["kernel_avg_us"] = sum(max(value["case_performance"][case["id"]]["median_us"]
            for value in summary["targets"].values()) for case in plan["cases"]) / len(plan["cases"])
        if source_manifest(plan) != before:
            raise ContractError("canonical source changed during measurement")
        context.remaining()
        summary["ok"] = True
        atomic_json(context.evidence / "restore.json", {"label": label, "runtime_revalidation_required": False})
    except (ContractError, ValueError, OSError, KeyError, TypeError) as exc:
        summary["error"] = str(exc)
    atomic_json(directory / "validation.json", summary)
    if summary["ok"] or label != "baseline":
        summary["selection"] = select(context, summary)
        atomic_json(directory / "validation.json", summary)
        if label != "baseline":
            if summary["selection"]["kept"]:
                if history:
                    history.accept(label)
            else:
                try:
                    summary["restore"] = restore(context, plan, summary["selection"]["best_label"], rejected=label)
                except (ContractError, ValueError, OSError) as exc:
                    summary["restore"] = {"error": str(exc), "runtime_revalidation_required": True}
        if label != "baseline":
            from .stopping import evaluate
            try:
                summary["stop_evaluation"] = evaluate(context, plan, summary)
                summary["selection"]["action"] = summary["stop_evaluation"]["action"]
            except ContractError as exc:
                summary["stop_evaluation"] = {"error": str(exc), "action": "stop"}
            if summary.get("restore", {}).get("runtime_revalidation_required"):
                summary["selection"]["action"] = "stop"
        atomic_json(context.evidence / "selection.json", summary["selection"])
        atomic_json(directory / "validation.json", summary)
    from .progress import current_store
    progress = current_store(context)
    if progress:
        progress.safe(lambda: progress.tested(summary, (directory / "validation.json").relative_to(context.workspace).as_posix()))
    if summary.get("restore", {}).get("runtime_revalidation_required"):
        return summary
    log_path = context.evidence / "local_iteration_log.json"
    log = read_json(log_path) if log_path.exists() else {"local_profile": plan["local_profile"], "official_contract": False, "rounds": []}
    log["rounds"].append({"label": label, "ok": summary["ok"], "precision_pass": summary["precision_pass"],
        "kernel_avg_us": summary.get("kernel_avg_us"), "source_files": before, "claim_only": True, "e2e_measured": False,
        "validation": (directory / "validation.json").relative_to(context.workspace).as_posix()})
    atomic_json(log_path, log)
    if "selection" in summary:
        decision = "baseline" if label == "baseline" else (
            "keep" if summary["selection"]["kept"] else "rollback")
        number = sum(row["label"] != "baseline" for row in log["rounds"])
        complete_round(context, number, decision,
                       f"{label}: {summary['selection']['reason']}; best={summary['selection']['best_label']}",
                       f"tests/{label}/validation.json", local_harness=True)
    return summary


def restore(context, plan, label=None, *, rejected=None):
    validate_targets(context, plan)
    label = label or best_label(context)
    import re
    if not re.fullmatch(r"baseline|candidate-[0-9]{3,}", label):
        raise ContractError("invalid restore label")
    directory = context.evidence / "tests" / label
    measured = read_json(directory / "validation.json")
    expected = read_json(directory / "source.json")
    if not measured.get("ok") or measured["source_files"] != expected or measured["plan_sha256"] != plan_signature(plan):
        raise ContractError("restore requires a successfully measured snapshot with the same plan")
    snapshots = {}
    history = SourceGit.open(context) if "source_commit" in measured else None
    # Validate all source and target snapshots before any mutation.
    if history:
        if history.oid(tag(label)) != measured["source_commit"] or any(
            hashlib.sha256(history.blob(label, name)).hexdigest() != sha for name, sha in expected.items()
        ):
            raise ContractError("Git revision differs from the measured source")
    else:
        for name, sha in expected.items():
            if name not in plan["files"] or validation.file_hash(contained(directory / "files", name)) != sha:
                raise ContractError("source snapshot modified")
    for target in plan["targets"]:
        key = target["id"]
        saved = read_json(directory / "runtime-snapshots" / key / "receipt.json")
        if saved["runtime_files"] != measured["targets"][key]["runtime_files"] or set(saved["snapshot"]) != set(target["runtime_files"]):
            raise ContractError("target snapshot manifest differs from measured runtime")
        for name, blob in saved["snapshot"].items():
            raw = base64.b64decode(blob["content"], validate=True)
            if target["transport"] == "local" and not target.get("container_id"):
                runtime_path = str(context.writable(target["root"]) / name)
            else:
                from pathlib import PurePosixPath
                runtime_path = str(PurePosixPath(target["root"]) / name)
            if hashlib.sha256(raw).hexdigest() != blob["sha256"] or saved["runtime_files"].get(runtime_path) != blob["sha256"]:
                raise ContractError("target snapshot modified")
        snapshots[key] = saved["snapshot"]
    state = {"label": label, "source_files": expected, "runtime_revalidation_required": True}
    from .progress import runtime_step
    runtime_step(context, "optimization", "restore", candidate_id=label,
                 message=f"Restoring distributed measured snapshot: {label}")
    atomic_json(context.evidence / "restore.json", state)
    if history:
        revision = tag(label)
        state["source_commit"] = measured["source_commit"]
        # A resumed checkpoint restores the canonical source and its Git history.
        # Only the target runtimes need reinstalling when that state already matches.
        if (rejected is not None or history.oid(PENDING, optional=True)
                or history.oid("HEAD^{tree}") != history.oid(revision + "^{tree}")
                or source_manifest(plan) != expected):
            state["rollback_commit"] = history.restore(revision, rejected=rejected)
        if source_manifest(plan) != expected:
            raise ContractError("restored source fingerprint mismatch")
        atomic_json(context.evidence / "restore.json", state)
    else:
        for name in plan["files"]:
            path = contained(Path(plan["_source_path"]), name)
            if name in expected:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(contained(directory / "files", name).read_bytes())
            elif path.is_file():
                path.unlink()
    output = context.evidence / "restores" / (label + "-" + str(time.time_ns()))
    # Cleanup remains bounded after lease expiry; it never starts new hardware tests.
    errors = {}
    try:
        parallel(context, plan, deployment(context, plan, read_json(context.scratch / "baseline-source/manifest.json")["files"]),
                 output / "deploy", cleanup=True)
    except (ContractError, ValueError, OSError) as exc:
        errors["deploy"] = str(exc)
    for target in plan["targets"]:
        try:
            rpc(context, plan, target, {"action": "restore", "snapshot": snapshots[target["id"]]},
                output / "runtime" / target["id"], cleanup=True)
        except (ContractError, ValueError, OSError) as exc:
            errors[target["id"]] = str(exc)
    if errors:
        raise ContractError("partial target restore: " + str(errors))
    try:
        context.remaining()
    except ContractError:
        return state
    restored = {"targets": {key: {"binding": value["binding"], "build": value.get("build")}
                             for key, value in measured["targets"].items()}}
    for name in ("effective", "align", "accuracy"):
        if name == "align" and plan["implementation_kind"] != "compiled":
            continue
        results = stage(context, plan, name, output.name, output / name)
        if flatten(results) != measured["runtime_files"]:
            raise ContractError("restored target runtime differs from measured snapshot")
        validate_stage(context, plan, name, results, expected, restored)
    state["runtime_revalidation_required"] = False
    atomic_json(context.evidence / "restore.json", state)
    return state
