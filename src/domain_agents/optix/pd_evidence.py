"""Extract traceable parameter differences from OptiX PD experiment anchors."""

from __future__ import annotations

from pathlib import Path
import json
import math
import hashlib
import re
import os
import importlib.util
import sys
import tomllib
from statistics import median


def _is_optix_optimization_trial(root, filename, trial):
    """Reuse the OptiX exporter's archived-candidate classification."""
    script = Path(os.environ["MSMODELING_ROOT"]) / ".agents/skills/optix-assistant/scripts/export_best_config.py"
    spec = importlib.util.spec_from_file_location("tuner_optix_export_best_config", script)
    if spec is None or spec.loader is None:
        raise ValueError("OptiX export classifier is unavailable")
    module = importlib.util.module_from_spec(spec)
    # The Skill is a standalone script and imports optix_assistant_common from
    # its sibling directory, which is not necessarily on the SDK process path.
    sys.path.insert(0, str(script.parent))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(script.parent))
    candidates = root / filename.replace("results.round-", "candidates.round-", 1)
    if not candidates.is_file():
        raise ValueError("independent trial has no candidate archive")
    return module._is_optimization_trial(trial, module._candidate_trial_types(candidates), candidates)


def extract_measured_changes(run_dir):
    """Compare OptiX's archived baseline and winner, refusing ambiguous values.

    This describes search evidence; it does not claim independent verification,
    apply a proposal, or invent a performance gain.
    """
    from optix.optimizer.agentic.pd_evidence import verification_anchor

    root = Path(run_dir).resolve()
    baseline = verification_anchor(root, "baseline")
    winner = verification_anchor(root, "winner")
    before = baseline["expected"]["params"]
    after = winner["expected"]["params"]
    if not isinstance(before, dict) or not isinstance(after, dict):
        raise ValueError("baseline and winner must contain measured effective parameters")
    if baseline["expected"]["benchmark_spec"] != winner["expected"]["benchmark_spec"]:
        raise ValueError("baseline and winner benchmark specifications differ")
    if set(before) != set(after):
        raise ValueError("baseline and winner parameter sets differ; inherited values cannot be guessed")
    changes = {
        key: {"baseline": before[key], "winner": after[key]} for key in sorted(before) if before[key] != after[key]
    }
    old_layout = baseline["launch_plan"]["layout"]
    new_layout = winner["launch_plan"]["layout"]
    return {
        "baseline_ref": baseline["reference"],
        "winner_ref": winner["reference"],
        "benchmark_spec": baseline["expected"]["benchmark_spec"],
        "parameter_changes": changes,
        "layout_changed": old_layout != new_layout,
        "layout_change": {"baseline": old_layout, "winner": new_layout} if old_layout != new_layout else None,
        "verification_status": "not_assessed",
    }


def extract_verified_target_positions(run_dir):
    """Read position declarations from both independently verified configs."""
    from optix.optimizer.agentic.pd_evidence import verification_anchor

    root = Path(run_dir).resolve()
    summary = json.loads((root / "pd_search_summary.json").read_text(encoding="utf-8"))["verification"]
    if summary.get("status") != "verified":
        raise ValueError("OptiX PD independent verification is not complete")
    sides = []
    for side in ("baseline", "winner"):
        reference = summary["sides"][side]["measurements"][0]["reference"]
        match = re.fullmatch(r"(results\.round-\d+\.json)#trials\[(\d+)\]", reference)
        if not match:
            raise ValueError("invalid PD verification reference")
        trial = json.loads((root / match.group(1)).read_text(encoding="utf-8"))["trials"][int(match.group(2))]
        text = trial["metadata"]["launch_plan"]["config_toml"]
        anchor = verification_anchor(root, side)["expected"]
        if hashlib.sha256(text.encode("utf-8")).hexdigest() != anchor["config_sha256"]:
            raise ValueError("verified OptiX configuration fingerprint differs")
        fields = tomllib.loads(text).get("vllm_pd", {}).get("target_field", [])
        positions = {}
        for field in fields:
            name, position = field.get("name"), field.get("config_position")
            if not isinstance(name, str) or not name or name in positions or position not in {"run", "env"}:
                raise ValueError("ambiguous OptiX PD target position")
            positions[name] = position
        sides.append(positions)
    if sides[0] != sides[1]:
        raise ValueError("baseline and winner OptiX target positions differ")
    return sides[0]


def extract_verified_gain(run_dir, brief):
    """Calculate output-token throughput gain from bound independent PD trials."""
    from optix.optimizer.agentic.pd_evidence import verification_anchor

    root = Path(run_dir).resolve()
    from domain_agents.optix.benchmark_spec import perf_args
    from domain_agents.optix.pd_benchmark_config import prepare_benchmark
    from domain_agents.optix.pd_round import validate_benchmark_document, validate_slo_document

    spec_path = Path(brief["measurement_protocol"]["bench_protocol"]["spec_file"]["path"]).resolve()
    allowed = {Path(path).resolve() for path in brief["process"]["read_only_paths"]}
    if spec_path not in allowed:
        raise ValueError("Tuner benchmark specification is not authorized")
    raw = spec_path.read_bytes()
    perf_args(brief, raw)
    perf = json.loads(raw)["perf"]
    frozen = {
        "input_len_avg": perf["input_tokens"],
        "output_len_avg": perf["output_tokens"],
        "num_requests": perf["formal_requests"],
        "concurrency": perf["concurrency"],
        "concurrency_range": None,
    }
    expected_benchmark = prepare_benchmark(brief)
    summary = json.loads((root / "pd_search_summary.json").read_text(encoding="utf-8"))["verification"]
    budget = json.loads((root / "pd_verification_budget.frozen.json").read_text(encoding="utf-8"))
    if summary.get("status") != "verified":
        raise ValueError("OptiX PD independent verification is not complete")
    seen = set()
    medians = {}
    latency_medians = {}
    specs = []
    for side in ("baseline", "winner"):
        anchor = verification_anchor(root, side)["expected"]
        specs.append(anchor["benchmark_spec"])
        group = summary["sides"][side]
        required = group["required_repetitions"]
        measurements = group["measurements"]
        if not isinstance(required, int) or isinstance(required, bool):
            raise ValueError("invalid PD repetition count")
        if (
            required < 2
            or len(measurements) < required
            or required != budget.get("required_repetitions")
            or budget.get("aggregation") != "median_fitness"
        ):
            raise ValueError("insufficient independent PD repetitions")
        speeds = []
        latency = {"ttft": [], "tpot": []}
        for measurement in measurements:
            ref = measurement["reference"]
            match = re.fullmatch(r"(results\.round-\d+\.json)#trials\[(\d+)\]", ref)
            if not match or ref in seen:
                raise ValueError("invalid or duplicated independent trial reference")
            seen.add(ref)
            filename, index = match.group(1), int(match.group(2))
            trial = json.loads((root / filename).read_text(encoding="utf-8"))["trials"][index]
            if not _is_optix_optimization_trial(root, filename, trial):
                raise ValueError("diagnostic trial cannot be used as independent verification")
            context = json.loads(
                (root / filename.replace("results.round-", "context.round-", 1)).read_text(encoding="utf-8")
            )
            metadata = trial.get("metadata") or {}
            plan = metadata.get("launch_plan") or {}
            config_text = plan.get("config_toml")
            if (
                not isinstance(config_text, str)
                or hashlib.sha256(config_text.encode("utf-8")).hexdigest() != anchor["config_sha256"]
            ):
                raise ValueError("independent trial configuration fingerprint differs")
            document = tomllib.loads(config_text)
            validate_benchmark_document(document, expected_benchmark)
            validate_slo_document(document, brief)
            invalid_execution = (
                trial.get("error")
                or trial.get("slo_violated") is not False
                or trial.get("early_exit")
                or (trial.get("performance") or {}).get("early_exit")
                or metadata.get("trial_type") == "diagnosis"
            )
            invalid_evidence = (
                (metadata.get("deployment_proposal") or {}).get("purpose") != anchor["purpose"]
                or plan.get("config_sha256") != anchor["config_sha256"]
                or trial.get("params") != anchor["params"]
                or context.get("benchmark_spec") != anchor["benchmark_spec"]
                or measurement.get("performance") != trial.get("performance")
            )
            if invalid_execution or invalid_evidence:
                raise ValueError("independent trial does not match archived deployment and workload")
            speed = (trial.get("performance") or {}).get("generate_speed")
            if type(speed) not in (int, float) or not math.isfinite(speed) or speed <= 0:
                raise ValueError("independent trial lacks valid output-token throughput")
            for axis, field in (("ttft", "time_to_first_token"), ("tpot", "time_per_output_token")):
                value = (trial.get("performance") or {}).get(field)
                if (
                    type(value) not in (int, float)
                    or not math.isfinite(value)
                    or value <= 0
                    or value > document[axis + "_slo"]
                ):
                    raise ValueError(f"independent trial violates or lacks {axis} SLO")
                latency[axis].append(value * 1000)
            speeds.append(speed)
        medians[side] = median(speeds)
        latency_medians[side] = {axis: median(values) for axis, values in latency.items()}
    if specs[0] != specs[1]:
        raise ValueError("baseline and winner benchmark specifications differ")
    if specs[0] != frozen:
        raise ValueError("OptiX workload differs from the frozen Tuner benchmark")
    return {
        "metric": "output_tokens_per_second",
        "baseline": medians["baseline"],
        "winner": medians["winner"],
        "delta_pct": (medians["winner"] / medians["baseline"] - 1) * 100,
        "latency_median_ms": latency_medians,
        "source": "optix_independent_pd_repetitions",
        "tuner_verdict": "not_assessed",
    }
