"""Adapt an OptiX PD result into one Tuner parameter-delta proposal."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import median

from domain_agents.optix.benchmark_spec import perf_args
from tuner.domains.handoff import validate_domain_brief
from tuner.domains.result import validate_domain_proposal
from tuner.state.artifacts import atomic_write_json


def build_proposal(brief, workspace, run_dir):
    """Use OptiX's verified result and archive; do not re-run its optimizer."""
    from optix.optimizer.agentic.pd_evidence import verification_anchor

    if brief["objective"]["maximize"] not in {"throughput_qps", "output_tokens_per_second"}:
        raise ValueError("OptiX output throughput cannot represent the requested objective")
    if not run_dir.is_relative_to(workspace):
        raise ValueError("OptiX run directory must be inside the domain workspace")
    verification = json.loads((run_dir / "pd_search_summary.json").read_text(encoding="utf-8"))["verification"]
    if verification.get("status") != "verified":
        raise ValueError("OptiX independent PD verification is incomplete")
    baseline = verification_anchor(run_dir, "baseline")
    winner = verification_anchor(run_dir, "winner")
    before, after = baseline["expected"]["params"], winner["expected"]["params"]
    if not isinstance(before, dict) or not isinstance(after, dict) or set(before) != set(after):
        raise ValueError("OptiX baseline and winner parameter sets differ")
    benchmark = baseline["expected"]["benchmark_spec"]
    if benchmark != winner["expected"]["benchmark_spec"] or benchmark != verification["benchmark_spec"]:
        raise ValueError("OptiX baseline and winner benchmark differ")
    spec_path = Path(brief["measurement_protocol"]["bench_protocol"]["spec_file"]["path"]).resolve()
    if spec_path not in {Path(p).resolve() for p in brief["process"]["read_only_paths"]}:
        raise ValueError("Tuner benchmark spec is not authorized")
    raw = spec_path.read_bytes()
    perf_args(brief, raw)
    perf = json.loads(raw)["perf"]
    expected = {
        "input_len_avg": perf["input_tokens"],
        "output_len_avg": perf["output_tokens"],
        "num_requests": perf["formal_requests"],
        "concurrency": perf["concurrency"],
        "concurrency_range": None,
    }
    if benchmark != expected:
        raise ValueError("OptiX benchmark differs from Tuner frozen workload")
    if (
        verification["winner_params"] != after
        or verification["winner_config_sha256"] != winner["expected"]["config_sha256"]
    ):
        raise ValueError("OptiX verification does not describe the exported winner")
    changes = {
        name: {"baseline": before[name], "winner": after[name]}
        for name in sorted(before)
        if before[name] != after[name]
    }
    old_layout, new_layout = baseline["launch_plan"]["layout"], winner["launch_plan"]["layout"]
    if old_layout != new_layout:
        changes["deployment.layout"] = {"baseline": old_layout, "winner": new_layout}
    if not changes:
        raise ValueError("OptiX winner has no change from baseline")
    medians = {}
    for side in ("baseline", "winner"):
        group = verification["sides"][side]
        if group.get("status") != "verified":
            raise ValueError(f"OptiX {side} verification is incomplete")
        values = [(record.get("performance") or {}).get("generate_speed") for record in group["measurements"]]
        if not values or any(
            isinstance(v, bool) or not isinstance(v, (float, int)) or not math.isfinite(v) or v <= 0 for v in values
        ):
            raise ValueError(f"OptiX {side} has no valid measured output throughput")
        medians[side] = median(values)
    delta = (medians["winner"] / medians["baseline"] - 1) * 100
    refs = [str((run_dir / name).relative_to(workspace)) for name in ("best_result.json", "pd_search_summary.json")]
    proposal = {
        "id": "optix-pd-delta",
        "priority": 1,
        "title": "OptiX PD 参数差异",
        "kind": "pd_parameter_delta",
        "change": {"serving_flags": {}, "env": {}, "files": [], "pd_parameter_delta": changes},
        "rationale": "OptiX 真实寻优及独立复测的 P/D 参数差异。",
        "evidence_refs": refs,
        "expected_effect": {
            "metric": "output_tokens_per_second",
            "delta_pct": delta,
            "confidence": "low",
            "conditions": "OptiX 输出 token/s 独立复测；Tuner 尚未验收；brief throughput_qps 为历史命名",
        },
        "internal_validation": {
            "self_tested": True,
            "protocol": "OptiX PD independent repetitions",
            "observed": {"metric": "output_tokens_per_second", **medians},
        },
        "reversible": True,
        "artifacts": refs,
    }
    errors = validate_domain_proposal(proposal, path="proposal")
    if errors:
        raise ValueError(f"invalid PD proposal: {errors}")
    return proposal


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--brief", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    brief = json.loads(args.brief.read_text(encoding="utf-8"))
    if validate_domain_brief(brief, path="brief") or brief.get("domain") != "hyperparam":
        raise ValueError("invalid hyperparam brief")
    workspace = Path(brief["process"]["workspace_dir"]).resolve()
    if args.brief.resolve().parent != workspace:
        raise ValueError("brief must be inside the domain workspace")
    run_dir = args.run_dir.resolve()
    proposal = build_proposal(brief, workspace, run_dir)
    target = workspace / "proposals" / "optix-pd-delta.json"
    if target.is_symlink() or not target.resolve().is_relative_to(workspace):
        raise ValueError("proposal path escapes workspace")
    atomic_write_json(target, proposal)
    print(json.dumps({"proposal": str(target.relative_to(workspace)), "candidate": proposal["id"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
