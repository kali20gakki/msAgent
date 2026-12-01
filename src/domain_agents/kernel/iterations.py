"""Preserve measured candidates and restore the best source without Tuner state."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from .context import contained, plan_signature, source_manifest
from .contracts import ContractError, atomic_json, read_json
from .source_git import SourceGit, tag
from .validation import file_hash


def snapshot(context, plan: dict, directory: Path) -> dict:
    files = source_manifest(plan)
    for name in files:
        target = contained(directory / "files", name)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(contained(Path(plan["_source_path"]), name).read_bytes())
    atomic_json(directory / "source.json", files)
    return files


def best_label(context) -> str:
    path = context.evidence / "selection.json"
    return read_json(path)["best_label"] if path.is_file() else "baseline"


def select(context, summary: dict) -> dict:
    path = context.evidence / "selection.json"
    if summary["label"] == "baseline":
        decision = {"best_label": "baseline", "last_label": "baseline", "kept": True,
                    "reason": "baseline", "consecutive_no_gain": 0, "action": "continue"}
    else:
        previous = read_json(path)
        best = read_json(context.evidence / "tests" / previous["best_label"] / "validation.json")
        improves = summary["ok"] and summary["kernel_avg_us"] < best["kernel_avg_us"]
        no_regression = summary["ok"] and all(
            summary["case_performance"][key]["median_us"] <= row["median_us"]
            for key, row in best["case_performance"].items())
        kept = bool(improves and no_regression)
        # Every positive gain is retained. Noise only qualifies the claim of stability.
        noise = context.brief["baseline_reference"]["noise_band_pct"]
        stable = kept and (best["kernel_avg_us"] - summary["kernel_avg_us"]) / best["kernel_avg_us"] * 100 > noise
        count = 0 if stable else previous["consecutive_no_gain"] + 1
        decision = {"best_label": summary["label"] if kept else previous["best_label"],
                    "last_label": summary["label"], "kept": kept, "stable_gain": stable,
                    "reason": "positive gain without case regression" if kept else "failed, non-positive or case regression",
                    "consecutive_no_gain": count, "action": "stop" if count >= 2 else "continue"}
    return decision


def restore(context, plan_ref: str, label: str | None = None, *, rejected: str | None = None) -> dict:
    plan = context.plan(plan_ref)
    if plan.get("targets") is not None:
        from .distributed import restore as distributed_restore
        return distributed_restore(context, plan, label, rejected=rejected)
    label = label or best_label(context)
    if not re.fullmatch(r"baseline|candidate-[0-9]{3,}", label):
        raise ContractError("invalid restore label")
    directory = context.evidence / "tests" / label
    expected = read_json(directory / "source.json")
    measured = read_json(directory / "validation.json")
    if measured.get("plan_sha256") != plan_signature(plan):
        raise ContractError("restore plan differs from measured snapshot")
    if not measured.get("ok") or measured.get("source_files") != expected:
        raise ContractError("restore requires a successfully measured snapshot")
    runtime = measured.get("runtime_files", {})
    for index, name in enumerate(plan["runtime_files"]):
        if file_hash(directory / f"runtime-{index}") != runtime.get(str(context.writable(name))):
            raise ContractError("runtime snapshot was modified")
    history = SourceGit.open(context) if "source_commit" in measured and (context.evidence / "operator.git").exists() else None
    if history:
        if history.oid(tag(label)) != measured["source_commit"] or any(
            hashlib.sha256(history.blob(label, name)).hexdigest() != digest for name, digest in expected.items()
        ):
            raise ContractError("Git revision differs from the measured source")
    else:
        # Keep restore compatible with pre-Git evidence directories.
        for name, digest in expected.items():
            if name not in plan["files"] or file_hash(contained(directory / "files", name)) != digest:
                raise ContractError("candidate snapshot was modified")
    from .progress import runtime_step
    runtime_step(context, "optimization", "restore", candidate_id=label,
                 message=f"Restoring measured snapshot: {label}")
    rollback = None
    if history:
        rollback = history.restore(tag(label), rejected=rejected)
    else:
        source = Path(plan["_source_path"])
        for name in plan["files"]:
            target = contained(source, name)
            if name in expected:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(contained(directory / "files", name).read_bytes())
            elif target.is_file():
                target.unlink()
    if source_manifest(plan) != expected:
        raise ContractError("restored source fingerprint mismatch")
    for index, name in enumerate(plan["runtime_files"]):
        target = context.writable(name)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((directory / f"runtime-{index}").read_bytes())
    state = {"label": label, "source_files": expected, "runtime_revalidation_required": True}
    if rollback:
        state.update(source_commit=measured["source_commit"], rollback_commit=rollback)
    atomic_json(context.evidence / "restore.json", state)
    # Restore files even after budget expiry; do not start new hardware work then.
    try:
        context.remaining()
    except ContractError:
        return state
    revalidate(context, plan, directory, label)
    state["runtime_revalidation_required"] = False
    atomic_json(context.evidence / "restore.json", state)
    return state


def revalidate(context, plan: dict, directory: Path, label: str) -> None:
    """Probe restored runtime and correctness before allowing another delivery."""
    import os
    import time

    from . import validation
    from .execution import run_command

    output = context.evidence / "restores" / f"{label}-{time.time_ns()}"
    output.mkdir(parents=True)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    # TUNER_DOMAIN_REAP_MARK 照传不摘（同 testing.py 的纪律）：复验阶段起的
    # 服务进程 daemonize 脱管后只有标记能把它们交给 collect 收割。
    if plan["execution_mode"] == "cpu_fixture":
        env.update(ASCEND_RT_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES="")
    else:
        nodes = context.brief["resource_grant"]["nodes"]
        execution_host = plan.get("execution_host", read_json(directory / "validation.json").get("execution_host"))
        selected = [node for node in nodes if node["host"] == execution_host]
        if len(selected) != 1:
            raise ContractError("restore requires the measured execution host")
        cards = selected[0]["cards"]
        env.update(ASCEND_RT_VISIBLE_DEVICES=",".join(map(str, plan.get("runtime_device_ids", cards))),
                   NPU_VISIBLE_DEVICES=",".join(map(str, cards)))
    for stage in ("effective", "align", "accuracy"):
        if stage == "align" and plan["implementation_kind"] != "compiled":
            continue
        result_path = output / f"{stage}.json"
        replacements = {"{result_path}": str(result_path), "{source_dir}": plan["_source_path"],
                        "{workspace}": str(context.workspace), "{baseline_dir}": str(context.evidence / "tests/baseline")}
        argv = []
        for arg in plan[stage]["argv"]:
            for token, value in replacements.items():
                arg = arg.replace(token, value)
            argv.append(arg)
        outcome = run_command(argv, cwd=Path(plan["_source_path"]), log_path=output / f"{stage}.log",
                              timeout_sec=min(plan["command_timeout_sec"], context.remaining()), env=env)
        if not outcome["ok"]:
            raise ContractError(f"restored {stage} probe failed; inspect {output}")
        report = read_json(result_path)
        if stage == "effective":
            validation.implementation(context, plan, report)
        else:
            validation.accuracy(context, plan, report)
        if validation.runtime_manifest(context, plan) != read_json(directory / "validation.json")["runtime_files"]:
            raise ContractError("restored runtime changed during revalidation")
