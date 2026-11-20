"""Convert an evidence-backed OptiX PD report to a Tuner delta proposal."""

from __future__ import annotations

import json
import math
import argparse
import sys
from pathlib import Path

from domain_agents.optix.pd_report import write_report
from domain_agents.optix.pd_apply import apply_pd_parameter_delta
from domain_agents.optix.pd_baseline import load_pd_baseline
from domain_agents.optix.pd_evidence import extract_verified_target_positions
from domain_agents.optix.pd_cleanup import require_native_pd_cleanup
from domain_agents.optix.pd_retest import retest_verified_delta
from domain_agents.optix.pd_search import PDSearch, prepare_pd
from domain_agents.common.model_service.plan import fingerprint
from tuner.domains.result import validate_domain_proposal


def write_proposal(brief_path, run_dir):
    brief_path = Path(brief_path).resolve()
    brief = json.loads(brief_path.read_text(encoding="utf-8"))
    constraints = brief["objective"]["constraints"]
    if brief["objective"]["maximize"] not in {"throughput_qps", "output_tokens_per_second"}:
        raise ValueError("native PD delivery currently supports output-token throughput only")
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
    require_native_pd_cleanup(workspace)
    retest, retest_path = _tuner_retest(brief, changes, positions)
    if not retest["eligible"]:
        raise ValueError("Tuner PD retest rejected the winner: " + "; ".join(retest["rejection_reasons"]))
    if (
        constraints.get("golden_pass_required") or brief["measurement_protocol"].get("golden_check")
    ) and not retest.get("golden_pass"):
        raise ValueError("Tuner PD golden verification did not pass")
    evidence = str(report_path.relative_to(workspace))
    retest_evidence = str(retest_path.relative_to(workspace))
    proposal = {
        "id": "optix-pd-delta",
        "priority": 1,
        "title": "OptiX PD 实测参数差异",
        "kind": "pd_parameter_delta",
        "change": {"serving_flags": {}, "env": {}, "files": [], "pd_parameter_delta": changes},
        "rationale": "OptiX PD 参数差异；Tuner 资源管理器使用同一冻结负载独立复测。",
        "evidence_refs": [evidence, retest_evidence],
        "expected_effect": {
            "metric": brief["objective"]["maximize"],
            "delta_pct": retest["effect"]["delta_pct"],
            "confidence": "low",
            "conditions": "Tuner 管理的域内成对复测；最终采纳仍由 Tuner 决定",
        },
        "internal_validation": {
            "self_tested": True,
            "protocol": "OptiX PD independent repetitions and Tuner managed paired retest",
            "observed": {"optix": effect, "tuner_retest": retest["effect"], "golden_pass": retest["golden_pass"]},
        },
        "reversible": True,
        "artifacts": [evidence, retest_evidence],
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


def _tuner_retest(brief, changes, positions):
    """Remeasure the verified winner using Tuner's frozen PD baseline."""
    workspace = Path(brief["process"]["workspace_dir"]).resolve()
    directory = workspace / "evidence" / "optix-pd"
    if not (directory / "context.json").is_file():
        prepare_pd(brief)
    search = PDSearch(brief)
    result = retest_verified_delta(search, changes, positions)
    trial_path = directory / ("trial-" + fingerprint(result["deployment"])[:16]) / "trial.json"
    if not trial_path.resolve().is_relative_to(workspace) or not trial_path.is_file():
        raise ValueError("Tuner PD retest evidence is missing")
    return result, trial_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--brief", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        path = write_proposal(args.brief, args.run_dir)
        brief = json.loads(args.brief.read_text(encoding="utf-8"))
        relative = str(path.relative_to(Path(brief["process"]["workspace_dir"]).resolve()))
        print(json.dumps({"proposal": relative, "candidate": "optix-pd-delta"}, ensure_ascii=False))
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"OptiX PD delivery failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
