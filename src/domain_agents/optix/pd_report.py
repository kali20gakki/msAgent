"""Export a compact, evidence-bound OptiX PD result summary."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from domain_agents.optix.pd_evidence import extract_measured_changes, extract_verified_gain
from tuner.domains.handoff import validate_domain_brief


def write_report(brief_path, run_dir):
    brief_path = Path(brief_path).resolve()
    brief = json.loads(brief_path.read_text(encoding="utf-8"))
    if validate_domain_brief(brief, path="brief") or brief.get("domain") != "hyperparam":
        raise ValueError("invalid hyperparam brief")
    workspace = Path(brief["process"]["workspace_dir"]).resolve()
    run_dir = Path(run_dir).resolve()
    if brief_path.parent != workspace or not run_dir.is_relative_to(workspace):
        raise ValueError("brief and OptiX run must belong to the domain workspace")
    changes = extract_measured_changes(run_dir)
    effect = extract_verified_gain(run_dir, brief)
    report = {
        "schema_version": "1.0",
        "baseline_ref": changes["baseline_ref"],
        "winner_ref": changes["winner_ref"],
        "parameter_changes": changes["parameter_changes"],
        "layout_change": changes["layout_change"],
        "optix_verified_effect": effect,
        "tuner_verdict": "not_assessed",
    }
    path = workspace / "optix-pd-delta.json"
    if path.is_symlink():
        raise ValueError("report must not be a symbolic link")
    content = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    try:
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(content)
    except FileExistsError:
        if path.read_text(encoding="utf-8") != content:
            raise ValueError("existing PD report differs; preserve prior evidence") from None
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--brief", required=True)
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()
    print(write_report(args.brief, args.run_dir))


if __name__ == "__main__":
    main()
