"""Convert an evidence-backed OptiX PD report to a Tuner delta proposal."""

from __future__ import annotations

import json
import math
from pathlib import Path

from domain_agents.optix.pd_report import write_report
from domain_agents.optix.pd_apply import apply_pd_parameter_delta
from domain_agents.optix.pd_baseline import load_pd_baseline
from domain_agents.optix.pd_evidence import extract_verified_target_positions
from tuner.domains.result import validate_domain_proposal


def write_proposal(brief_path, run_dir):
    brief_path = Path(brief_path).resolve()
    brief = json.loads(brief_path.read_text(encoding="utf-8"))
    constraints = brief["objective"]["constraints"]
    if brief["objective"]["maximize"] not in {"throughput_qps", "output_tokens_per_second"}:
        raise ValueError("native PD delivery currently supports output-token throughput only")
    if constraints.get("golden_pass_required") or brief["measurement_protocol"].get("golden_check"):
        raise ValueError("golden verification is required but is not yet represented in native PD evidence")
    report_path = write_report(brief_path, run_dir)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report["layout_change"] is not None:
        raise ValueError("PD layout changes cannot yet be represented by a parameter-only proposal")
    changes = report["parameter_changes"]
    if not changes:
        raise ValueError("OptiX PD winner has no parameter differences")
    forbidden = set(constraints.get("forbidden_changes") or [])
    if forbidden - {"tp_degree"}:
        raise ValueError("unknown forbidden change constraints require explicit native PD mapping")
    if "tp_degree" in forbidden and any(
        name.upper() in {"TENSOR_PARALLEL_SIZE_PREFILL", "TENSOR_PARALLEL_SIZE_DECODE"} for name in changes
    ):
        raise ValueError("OptiX PD winner changes forbidden TP degree")
    # Prove the delta is applicable to the frozen Tuner baseline before
    # admitting a proposal. This does not replace Tuner's own application or
    # independent performance and golden validation.
    positions = extract_verified_target_positions(run_dir)
    apply_pd_parameter_delta(load_pd_baseline(brief), changes, constraints, positions)
    effect = report["optix_verified_effect"]
    axes = constraints.get("no_regression_axes") or []
    if set(axes) - {"ttft", "tpot"}:
        raise ValueError("unsupported relative no-regression axis")
    for axis in axes:
        latency = effect.get("latency_median_ms") or {}
        try:
            before, after = latency["baseline"][axis], latency["winner"][axis]
        except (KeyError, TypeError) as exc:
            raise ValueError(f"missing verified {axis} latency") from exc
        invalid_type = type(before) not in (int, float) or type(after) not in (int, float)
        invalid_value = (
            (
                not math.isfinite(before)
                or not math.isfinite(after)
                or before <= 0
                or after <= 0
                or after > before * 1.05
            )
            if not invalid_type
            else True
        )
        if invalid_type or invalid_value:
            raise ValueError(f"{axis} regressed by more than the Tuner 5% limit")
    workspace = Path(brief["process"]["workspace_dir"]).resolve()
    evidence = str(report_path.relative_to(workspace))
    proposal = {
        "id": "optix-pd-delta",
        "priority": 1,
        "title": "OptiX PD 实测参数差异",
        "kind": "pd_parameter_delta",
        "change": {"serving_flags": {}, "env": {}, "files": [], "pd_parameter_delta": changes},
        "rationale": "OptiX PD 相同冻结负载下基线与胜出方案的参数差异；Tuner 尚未独立验收。",
        "evidence_refs": [evidence],
        "expected_effect": {
            "metric": brief["objective"]["maximize"],
            "delta_pct": effect["delta_pct"],
            "confidence": "low",
            "conditions": "OptiX 独立复测，非 Tuner 验收结论",
        },
        "internal_validation": {
            "self_tested": True,
            "protocol": "OptiX PD independent repetitions",
            "observed": effect,
        },
        "reversible": True,
        "artifacts": [evidence],
    }
    errors = validate_domain_proposal(proposal, path="proposal")
    if errors:
        raise ValueError(f"invalid PD proposal: {errors}")
    directory = workspace / "proposals"
    directory.mkdir(parents=True, exist_ok=True)
    if not directory.resolve().is_relative_to(workspace) or directory.is_symlink():
        raise ValueError("proposal directory escapes workspace")
    target = directory / "optix-pd-delta.json"
    if target.is_symlink():
        raise ValueError("proposal cannot be a symbolic link")
    content = json.dumps(proposal, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    try:
        with target.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(content)
    except FileExistsError:
        if target.read_text(encoding="utf-8") != content:
            raise ValueError("existing proposal differs; preserve prior evidence") from None
    return target
