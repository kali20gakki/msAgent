"""Evidence gates for a trusted, case-aware local operator harness."""

from __future__ import annotations

import hashlib
from pathlib import Path
from statistics import median

from .context import source_manifest
from .contracts import ContractError, finite_number, require


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_plan(context, plan: dict) -> None:
    if plan.get("execution_mode") in {"multi_node_npu", "multi_node_cpu_fixture"} and plan.get("targets") is None:
        raise ContractError("multi-node execution requires explicit target bindings")
    if plan.get("targets") is not None:
        from .targets import validate_targets
        validate_targets(context, plan)
    kind = plan.get("implementation_kind")
    if kind not in {"python", "triton", "compiled"}:
        raise ContractError("implementation_kind must be python, triton or compiled")
    cases = require(plan, "cases", list)
    if not cases or any(not isinstance(c, dict) or not isinstance(c.get("id"), str) or not c["id"] for c in cases):
        raise ContractError("cases must contain unique, nonempty case IDs")
    if len({c["id"] for c in cases}) != len(cases):
        raise ContractError("cases must contain unique, nonempty case IDs")
    for case in cases:
        require(case, "id", str)
        require(case, "shape", list)
        require(case, "dtype", str)
        for key in ("atol", "rtol"):
            if finite_number(case.get(key), key) < 0:
                raise ContractError("accuracy tolerances cannot be negative")
    reference = context.evidence_reference(require(plan, "reference_file", str))
    if reference.is_relative_to(Path(plan["_source_path"])):
        raise ContractError("reference must be independent of candidate source")
    if file_hash(reference) != plan.get("reference_sha256"):
        raise ContractError("reference fingerprint differs from frozen test plan")
    protocol = require(plan, "measurement_protocol", dict)
    for name, minimum in (("warmup", 1), ("repeat", 3)):
        if type(protocol.get(name)) is not int or protocol[name] < minimum:
            raise ContractError(f"measurement_protocol.{name} must be >= {minimum}")
    if kind == "compiled" and not isinstance(plan.get("build"), dict):
        raise ContractError("compiled implementation requires a build command")
    if plan.get("targets") is not None:
        runtime_files = [p for target in plan["targets"] for p in target.get("runtime_files", [])]
    else:
        runtime_files = require(plan, "runtime_files", list)
    if not runtime_files or any(not isinstance(p, str) or not p for p in runtime_files):
        raise ContractError("runtime_files must identify the actually loaded implementation")
    if plan.get("targets") is None and len(set(runtime_files)) != len(runtime_files):
        raise ContractError("duplicate runtime_files")
    for name in runtime_files if plan.get("targets") is None else []:
        path = context.writable(name)
        if kind == "compiled" and path.is_relative_to(Path(plan["_source_path"])):
            raise ContractError("compiled runtime artifacts must be outside the isolated source tree")
    if kind == "compiled" and not isinstance(plan.get("align"), dict):
        raise ContractError("compiled implementation requires an independent alignment command")
    if not isinstance(plan.get("effective"), dict):
        raise ContractError("an effective command must probe the loaded implementation before measurement")
    if plan["execution_mode"] not in {"cpu_fixture", "multi_node_cpu_fixture"}:
        verdict = context.evidence_reference(require(plan, "bound_evidence", str))
        from .contracts import read_json
        bound = read_json(verdict)
        for key in ("bound", "evidence", "counter_evidence"):
            require(bound, key, str)
        confidence = finite_number(bound.get("confidence"), "bound.confidence")
        if not 0 <= confidence <= 1:
            raise ContractError("bound.confidence must be between zero and one")
        for evidence in require(bound, "artifacts", list):
            if file_hash(context.evidence_reference(evidence["path"])) != evidence["sha256"]:
                raise ContractError("Bound evidence fingerprint changed")
        if not bound["artifacts"]:
            raise ContractError("Bound verdict must cite frozen profiler evidence")


def implementation(context, plan: dict, report: dict) -> dict:
    evidence = require(report, "implementation", dict)
    if evidence.get("source_files") != source_manifest(plan):
        raise ContractError("harness ran a different source fingerprint")
    expected = plan.get("_runtime_manifest")
    if expected is None:
        expected = {str(context.writable(p)): file_hash(context.writable(p)) for p in plan["runtime_files"]}
    if evidence.get("loaded_files") != expected:
        raise ContractError("harness loaded_files do not match current runtime artifact fingerprints")
    if evidence.get("fallback") is not False:
        raise ContractError("harness must explicitly attest no fallback")
    if plan["implementation_kind"] == "triton" and not evidence.get("jit_key"):
        raise ContractError("Triton evidence requires the actual JIT specialization key")
    return evidence


def accuracy(context, plan: dict, report: dict) -> dict:
    implementation(context, plan, report)
    reference = context.evidence_reference(plan["reference_file"])
    if file_hash(reference) != plan["reference_sha256"] or report.get("reference_sha256") != plan["reference_sha256"]:
        raise ContractError("accuracy used a changed or different reference")
    if report.get("precision") != "pass":
        raise ContractError("accuracy did not explicitly report precision=pass")
    rows = case_rows(plan, report)
    for case in plan["cases"]:
        row = rows[case["id"]]
        if row.get("precision") != "pass":
            raise ContractError(f"case {case['id']}: precision did not pass")
        error = finite_number(row.get("max_abs_error"), "max_abs_error")
        scale = finite_number(row.get("reference_abs_max"), "reference_abs_max")
        if error < 0 or scale < 0 or error > case["atol"] + case["rtol"] * scale:
            raise ContractError(f"case {case['id']}: error exceeds frozen tolerance")
    return rows


def case_rows(plan: dict, report: dict) -> dict:
    rows = require(report, "cases", list)
    if any(not isinstance(row, dict) for row in rows):
        raise ContractError("case results must be objects")
    ids = [row.get("id") for row in rows]
    if any(not isinstance(key, str) for key in ids):
        raise ContractError("case result IDs must be strings")
    expected = {case["id"] for case in plan["cases"]}
    if len(ids) != len(set(ids)) or set(ids) != expected:
        raise ContractError("harness case coverage differs from the frozen case manifest")
    result = {row["id"]: row for row in rows}
    for case in plan["cases"]:
        if any(result[case["id"]].get(key) != case[key] for key in ("shape", "dtype")):
            raise ContractError("harness case metadata differs from the frozen manifest")
    return result


def performance(context, plan: dict, report: dict, baseline: dict | None = None) -> dict:
    implementation(context, plan, report)
    rows = case_rows(plan, report)
    protocol = plan["measurement_protocol"]
    for row in rows.values():
        if type(row.get("warmup_runs")) is not int or row["warmup_runs"] < protocol["warmup"]:
            raise ContractError("performance warmup is insufficient")
        samples = require(row, "samples_us", list)
        if len(samples) < protocol["repeat"]:
            raise ContractError("performance samples are insufficient")
        values = [finite_number(v, "sample_us", positive=True) for v in samples]
        row["median_us"] = median(values)
        if baseline is not None:
            paired = require(row, "paired_baseline_samples_us", list)
            if len(paired) < protocol["repeat"]:
                raise ContractError("candidate requires same-window paired baseline samples for every case")
            paired_median = median(finite_number(v, "paired_sample_us", positive=True) for v in paired)
            original = baseline["case_performance"][row["id"]]["median_us"]
            noise = context.brief["baseline_reference"]["noise_band_pct"]
            if abs(paired_median - original) / original * 100 > noise:
                raise ContractError("paired baseline drift exceeds the frozen noise band; recollect baseline")
            row["paired_baseline_median_us"] = paired_median
    if baseline is not None and report.get("baseline_source_files") != baseline["source_files"]:
        raise ContractError("paired measurement must identify the frozen baseline source")
    return rows


def runtime_manifest(context, plan: dict) -> dict:
    if plan.get("targets") is not None:
        from .distributed import current_runtime
        return current_runtime(context, plan)
    return {str(context.writable(p)): file_hash(context.writable(p)) for p in plan["runtime_files"]}
