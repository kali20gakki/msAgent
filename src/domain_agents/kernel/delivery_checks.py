"""Patch qualification and non-blocking search/progress diagnostics."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import PurePosixPath

from .contracts import ContractError, finite_number, read_json
from .context import digest


def source_name(value):
    parts = PurePosixPath(value).parts
    if "vllm_ascend" in parts:
        return "/".join(parts[parts.index("vllm_ascend"):])
    return value


def delivered_files(context, result):
    from .artifacts import relative_path
    files = {}
    for ref in result["proposals"]:
        for entry in read_json(relative_path(context.workspace, ref))["change"]["files"]:
            name = source_name(entry["path"])
            data = (entry["content"].encode("utf-8") if "content" in entry else
                    relative_path(context.workspace, entry["path"]).read_bytes())
            if hashlib.sha256(data).hexdigest() != entry["sha256"]:
                raise ContractError(f"delivered source hash mismatch: {name}")
            if name in files:
                raise ContractError(f"duplicate delivered source: {name}")
            files[name] = entry["sha256"]
    return files


def _matches(files, measured):
    return all(measured.get(name) == sha for name, sha in files.items())


def verify_patch(context, result):
    """Require measured source, correctness and gain independently of Git/rounds."""
    files = delivered_files(context, result)
    if not files:
        return {"kind": "no_source_changes", "files": {}}
    if context.brief.get("resource_grant"):
        return _verify_model_patch(context, files)
    # Local harness records are generated after implementation/accuracy/perf checks.
    from .iterations import best_label
    label = best_label(context)
    path = context.evidence / "tests" / label / "validation.json"
    if label != "baseline" and path.is_file():
        candidate = read_json(path)
        baseline = read_json(context.evidence / "tests/baseline/validation.json")
        measured = {source_name(n): sha for n, sha in candidate.get("source_files", {}).items()}
        if not _matches(files, measured):
            raise ContractError("delivery differs from measured candidate source")
        for value in (candidate, baseline):
            if value.get("ok") is not True or value.get("precision_pass") is not True:
                raise ContractError("patch requires successful correctness and performance tests")
            if value.get("brief_id") != context.brief["brief_id"]:
                raise ContractError("patch measurement belongs to another brief")
        if (candidate.get("plan_sha256") != baseline.get("plan_sha256")
                or candidate.get("measurement_protocol") != baseline.get("measurement_protocol")):
            raise ContractError("patch measurement protocol or plan changed")
        b = finite_number(baseline.get("kernel_avg_us"), "baseline latency", positive=True)
        c = finite_number(candidate.get("kernel_avg_us"), "candidate latency", positive=True)
        if c >= b:
            raise ContractError("patch has no measured performance gain")
        _verify_snapshot(context, path.parent, candidate)
        return {"kind": "operator_measurement", "files": files,
                "evidence": str(path.relative_to(context.workspace)), "measurement_sha256": digest(candidate)}
    raise ContractError("code delivery requires a measured candidate snapshot (operator.git alone is insufficient)")


def _verify_snapshot(context, directory, measurement):
    from .artifacts import relative_path
    if "source_commit" in measurement and (context.evidence / "operator.git").exists():
        from .source_git import SourceGit, tag
        history = SourceGit.open(context)
        if (history.oid(tag(measurement["label"])) != measurement["source_commit"] or
                not history.matches(measurement["source_commit"], measurement["source_files"])):
            raise ContractError("Git differs from measured source snapshot")
    for name, sha in measurement["source_files"].items():
        path = relative_path(directory / "files", name)
        if path.is_file():
            if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
                raise ContractError("measured source snapshot was modified")
        elif (context.evidence / "operator.git").exists():
            from .source_git import SourceGit
            if hashlib.sha256(SourceGit.open(context).blob(measurement["label"], name)).hexdigest() != sha:
                raise ContractError("Git differs from measured source snapshot")
        else:
            raise ContractError("measured source snapshot missing; remeasure the delivered patch")


def _verify_model_patch(context, files):
    from .artifacts import relative_path
    from .config import load_config
    from .model_loop import _evaluator
    history_path = context.evidence / "workflow/model-history.json"
    try:
        history = json.loads(history_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ContractError(f"model patch requires measured history: {exc}") from exc
    if not isinstance(history, list) or not history:
        raise ContractError("model patch requires nonempty measured history")
    verdict = _evaluator()(load_config(context)["brief"], history,
                           checkpoint={"candidates_remaining": None, "budget_exhausted": False})
    if verdict["action"] == "blocked" or not verdict.get("best_round"):
        raise ContractError(f"model patch has no valid retained gain: {verdict}")
    record = next(r for r in history if r["round"] == verdict["best_round"])
    # These references are produced by existing AISBench and operator test commands.
    perf = read_json(relative_path(context.evidence, record.get("measurement_ref", "")))
    binding = perf.get("source_binding", {})
    measured = binding.get("files", {})
    if (binding.get("brief_sha256") != digest(context.brief) or not _matches(files, measured)
            or record.get("source_files") != measured):
        raise ContractError("model measurement is not bound to the delivered source")
    from statistics import median
    rows = perf.get("measurements")
    if not isinstance(rows, list) or len(rows) < 3:
        raise ContractError("model patch requires repeated native measurements")
    for metric, value in record["metrics"].items():
        if metric == "throughput_qps":
            samples = [finite_number(row.get("throughput_median"), metric, positive=True) for row in rows]
        elif metric in {"ttft_ms", "tpot_ms", "itl_ms"}:
            samples = [finite_number(row.get("latency", {}).get(metric.replace("_ms", "_median_ms")), metric, positive=True) for row in rows]
        else:
            samples = [finite_number(row.get(metric), metric, positive=True) for row in rows]
        if median(samples) != value:
            raise ContractError(f"model metrics differ from native measurements: {metric}")
    refs = record.get("correctness_ref", [])
    refs = [refs] if isinstance(refs, str) else refs
    if not isinstance(refs, list) or not refs:
        raise ContractError("model patch requires source-bound correctness evidence")
    covered, correctness = {}, []
    for ref in refs:
        path = relative_path(context.evidence, ref)
        precision = read_json(path)
        if (precision.get("brief_id") != context.brief["brief_id"] or precision.get("ok") is not True
                or precision.get("precision_pass") is not True or not precision.get("source_files")):
            raise ContractError("model patch requires source-bound correctness evidence")
        _verify_snapshot(context, path.parent, precision)
        if precision.get("kind") == "script_accuracy":
            _verify_script_accuracy(context, precision)
        elif not precision.get("plan_sha256"):
            raise ContractError("correctness requires a harness validation or a script_accuracy report")
        dependencies = {source_name(n): sha for n, sha in precision['source_files'].items()}
        if any(measured.get(name) != sha for name, sha in dependencies.items() if name.startswith('vllm_ascend/')):
            raise ContractError('correctness tests used different model source dependencies')
        covered.update(dependencies)
        correctness.append(digest(precision))
    if not _matches(files, covered):
        raise ContractError("correctness evidence does not cover all delivered source")
    baseline_path = context.evidence / 'workflow/runtime-baseline.json'
    baseline = read_json(baseline_path)
    if baseline.get('brief_sha256') != digest(context.brief) or not baseline.get('nodes'):
        raise ContractError('model patch baseline belongs to another invocation or has no targets')
    for node in baseline['nodes'].values():
        if set(node['files']) - measured.keys():
            raise ContractError('measured package omits original source files; deletion is not supported')
        changed = {name: sha for name, sha in measured.items() if node['files'].get(name) != sha}
        if any(files.get(name) != sha for name, sha in changed.items()):
            raise ContractError('delivery omits measured cumulative source changes')
    from .aisbench import verify_binding
    verify_binding(context, perf)
    return {"kind": "model_measurement", "files": files, "best_round": record["round"],
            "measurement_sha256": digest(perf), "correctness_sha256": correctness}


def _verify_script_accuracy(context, manifest):
    """Accept existing engineering scripts without requiring a kernel_context plan.

    Scripts persist their raw case output and source copies at test time. A final
    model-authored boolean or a service health check cannot replace those records.
    """
    from .artifacts import relative_path
    from .validation import case_rows

    def artifact(key):
        item = manifest.get(key, {})
        path = relative_path(context.evidence, item.get("path", ""))
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != item.get("sha256"):
            raise ContractError(f"correctness {key} artifact missing or modified")
        return path

    report = read_json(artifact("accuracy_report"))
    artifact("reference")
    implementation = report.get("implementation", {})
    if (report.get("precision") != "pass"
            or report.get("reference_sha256") != manifest["reference"]["sha256"]
            or implementation.get("source_files") != manifest["source_files"]
            or implementation.get("fallback") is not False):
        raise ContractError("correctness report is not bound to the tested implementation/reference")
    cases = manifest.get("cases")
    if (not isinstance(cases, list) or not cases or any(
            not isinstance(case, dict) or not isinstance(case.get("id"), str) or not case["id"]
            or not isinstance(case.get("shape"), list) or not isinstance(case.get("dtype"), str)
            for case in cases)):
        raise ContractError("correctness requires a nonempty case manifest")
    rows = case_rows({"cases": cases}, report)
    if len(rows) != len(cases):
        raise ContractError("correctness case IDs must be unique")
    for case in cases:
        row = rows[case["id"]]
        atol = finite_number(case.get("atol"), "accuracy atol")
        rtol = finite_number(case.get("rtol"), "accuracy rtol")
        error = finite_number(row.get("max_abs_error"), "accuracy error")
        scale = finite_number(row.get("reference_abs_max"), "accuracy scale")
        if (row.get("precision") != "pass" or min(atol, rtol, error, scale) < 0
                or error > atol + rtol * scale):
            raise ContractError("correctness case failed or exceeded the declared tolerance")


def normalize_delivery(context, result):
    """Qualify positive results before tolerating process-only omissions."""
    from .model_loop import delivery_stop_report
    if result.get("status") not in {"completed", "partial"}:
        delivery_stop_report(context, result)
        return result, {"warnings": [], "patch": None}
    patch = verify_patch(context, result)
    if context.brief["process"].get("round_budget") and result.get("status") == "partial":
        from .round_budget import usage
        if result.get("round_usage") != usage(context, reason=result.get("round_usage", {}).get("shortfall_reason")):
            raise ContractError('delivery round_usage differs from committed checkpoint')
    warnings = delivery_stop_report(context, result)
    from .checkpoints import last_completed_round
    from .artifacts import relative_path, verify_source_history
    if result.get("iteration_log"):
        try:
            rounds = read_json(relative_path(context.workspace, result["iteration_log"]))["rounds"]
        except (ContractError, KeyError) as exc:
            warnings.append({"code": "iteration_history_incomplete", "detail": str(exc)})
        else:
            if not isinstance(rounds, list):
                raise ContractError("iteration rounds must be an array")
            if len(rounds) > (last_completed_round(context) or 0):
                warnings.append({"code": "checkpoint_incomplete", "detail": "iteration history exceeds published checkpoints"})
    warnings.extend(verify_source_history(context, result, patch=patch))
    updated = copy.deepcopy(result)
    if warnings:
        updated["status"] = "partial"
        if context.brief["process"].get("round_budget"):
            from .round_budget import usage
            updated["round_usage"] = usage(context, reason="partial_delivery")
        detail = "; ".join(f"{w['code']}: {w['detail']}" for w in warnings)
        if detail not in updated.get("status_detail", ""):
            updated["status_detail"] = (updated.get("status_detail", "") + "\n" + detail).strip()
    from .domain_contract import validate_result
    validate_result(updated)
    return updated, {"warnings": warnings, "patch": patch}
