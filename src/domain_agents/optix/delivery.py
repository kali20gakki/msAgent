"""Convert an OptiX measured best result into a Tuner proposal.

Conversion is fail-closed; the caller must stop its services before delivering.
"""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any


def _read(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"expected JSON object: {path}")
    return data


# 旗标"未显式设置"时的等价默认值（与 vllm 0.30 的 ParallelConfig 一致）。
# 基线没写、提案写默认值 → 生效面没变，不该算改动；否则 diff 里全是噪声。
_FLAG_DEFAULTS = {
    "data-parallel-size": "1",
    "pipeline-parallel-size": "1",
}


def _differs_from_baseline(name: str, flags: dict[str, Any], baseline: dict[str, Any]) -> bool:
    """出：该旗标相对基线是否真的改了（把"补写默认值"排除在外）。"""
    if name not in flags:
        return True
    if name not in baseline:
        return str(flags[name]) != _FLAG_DEFAULTS.get(name)
    return str(baseline[name]) != str(flags[name])


def _flags(argv: list[Any]) -> dict[str, Any]:
    if not isinstance(argv, list) or len(argv) < 3 or argv[:2] != ["vllm", "serve"]:
        raise ValueError("expected vllm serve argv")
    flags: dict[str, Any] = {}
    i = 3
    while i < len(argv):
        token = argv[i]
        if not isinstance(token, str) or not token.startswith("--") or "=" in token:
            raise ValueError("unsupported or ambiguous serve argv token")
        name = token[2:]
        if not name or name in flags:
            raise ValueError("empty or duplicate serve flag")
        if i + 1 < len(argv) and not str(argv[i + 1]).startswith("--"):
            flags[name] = str(argv[i + 1])
            i += 2
        else:
            flags[name] = True
            i += 1
    return flags


def build_proposal(brief: dict[str, Any], run_dir: Path) -> dict[str, Any]:
    """Return one proposal only when winning result and exported command are credible."""
    best = _read(run_dir / "best_result.json")
    cmd = _read(run_dir / "serve_command.json")
    ref = best.get("source_ref", "")
    match = re.fullmatch(r"results\.round-(\d+)\.json#trials\[(\d+)\]", ref)
    if not match:
        raise ValueError("best result has no valid trial reference")
    results = _read(run_dir / f"results.round-{match.group(1)}.json")
    try:
        trial = results["trials"][int(match.group(2))]
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError("winning trial not found") from exc
    if (
        not isinstance(trial, dict)
        or trial.get("candidate_id") != best.get("candidate_id")
        or trial.get("error")
        or trial.get("failure")
    ):
        raise ValueError("best does not match a successful measured trial")
    if (
        not isinstance(trial.get("performance"), dict)
        or not trial["performance"]
        or trial.get("performance") != best.get("performance")
    ):
        raise ValueError("best does not match a successful measured trial")
    argv = cmd.get("argv")
    flags = _flags(argv)
    baseline = _flags(brief["baseline_reference"]["launch"]["argv"])
    if argv[2] != brief["identity"]["model"]["path"]:
        raise ValueError("exported model path differs from brief")
    # 快照仍给全量生效面（租借型交付的硬要求），但单独列出真实差异：
    # 消费方不必自己拿基线 argv 去 diff，也不会把"基线没显式写、取默认值"
    # 的旗标误读成改动（baseline_flags 里为 null 即表示基线未显式设置）。
    changed_keys = sorted(name for name in set(flags) | set(baseline) if _differs_from_baseline(name, flags, baseline))
    changed_baseline = {name: baseline.get(name) for name in changed_keys}
    forbidden = brief["objective"]["constraints"]["forbidden_changes"]
    mapping = {"tp_degree": "tensor-parallel-size"}
    for item in forbidden:
        flag = mapping.get(item, item)
        if flag not in baseline or flag not in flags or str(baseline[flag]) != str(flags[flag]):
            raise ValueError(f"cannot verify forbidden change: {item}")
    from domain_agents.optix.pd_resources import port_allowed

    grant = brief["resource_grant"]
    if not any(port_allowed(grant, host, int(flags.get("port", 0))) for host in grant["service_ports"]):
        raise ValueError("exported port not in resource grant")
    inherited_env = dict(brief["baseline_reference"]["launch"].get("env") or {})
    candidate_env = cmd.get("env") or {}
    if not isinstance(candidate_env, dict):
        raise ValueError("exported env must be an object")
    # Retain the observed values for auditing. Deployment owns device and
    # network bindings and reports any differences against the frozen plan.
    inherited_env.update(candidate_env)
    return {
        "id": "optix-best",
        "priority": 1,
        "title": "OptiX 实测最佳配置",
        "kind": "config_snapshot",
        "change": {
            "serving_flags": flags,
            "changed_keys": changed_keys,
            "baseline_flags": changed_baseline,
            "env": inherited_env,
            "files": [],
        },
        "rationale": f"由 OptiX 实测结果 {ref} 导出；收益由 Tuner 独立裁决。",
        "evidence_refs": [],
        "expected_effect": {
            "metric": brief["objective"]["maximize"],
            "delta_pct": 0.0,
            "confidence": "low",
            "conditions": "未推断基线收益；以 Tuner 复测为准",
        },
        "internal_validation": {
            "self_tested": True,
            "protocol": "OptiX AISBench trial",
            "observed": trial["performance"],
        },
        "reversible": True,
        "artifacts": [],
    }



def main(argv: list[str] | None = None) -> int:
    import argparse
    import hashlib
    import sys
    from domain_agents.optix.recipe_export import (
        build_effective_resolved, build_selection_receipt, write_decision, write_effective,
    )
    from tuner.domains.handoff import validate_domain_brief
    from tuner.domains.result import validate_domain_proposal

    parser = argparse.ArgumentParser(description="Export one verified OptiX best snapshot for Tuner")
    parser.add_argument("--brief", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        brief = _read(args.brief)
        errors = validate_domain_brief(brief, path="brief")
        if errors or brief.get("domain") != "hyperparam":
            raise ValueError("invalid hyperparam brief: " + "; ".join(str(x) for x in errors))
        workspace = Path(brief["process"]["workspace_dir"]).resolve()
        run_dir = args.run_dir.resolve()
        if not run_dir.is_relative_to(workspace):
            raise ValueError("OptiX run directory is outside workspace")
        proposal = build_proposal(brief, run_dir)
        errors = validate_domain_proposal(proposal, path="proposal")
        if errors:
            raise ValueError("invalid proposal: " + "; ".join(str(x) for x in errors))
        dest = workspace / "proposals" / "optix-best.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        from tuner.state.artifacts import atomic_write_json

        atomic_write_json(dest, proposal)
        receipt = build_selection_receipt(
            brief, proposal, proposal_ref="proposals/optix-best.json",
            proposal_sha256=hashlib.sha256(dest.read_bytes()).hexdigest())
        write_decision(workspace, receipt)
        write_effective(workspace, build_effective_resolved(brief, proposal, run_dir)
                        if receipt["selected"] else None)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"OptiX delivery failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"proposal": "proposals/optix-best.json", "candidate": proposal["id"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
