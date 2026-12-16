"""Provide frozen Tuner facts to the native OptiX Agent workflow."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from domain_agents.optix.benchmark_spec import install_named_configs
from domain_agents.optix.delivery import _flags
from domain_agents.optix.pd_inputs import latency_slo_source, optix_settings
from domain_agents.optix.pd_resources import port_allowed
from tuner.domains.handoff import validate_domain_brief


def _baseline_facts(brief: dict[str, Any]) -> dict[str, Any]:
    """Authoritative baseline env and hardware facts shared by both modes."""
    launch = brief["baseline_reference"]["launch"]
    hardware = (brief.get("identity") or {}).get("hardware") or {}
    nodes = hardware.get("nodes") if isinstance(hardware, dict) else None
    memory_gb = None
    for node in nodes or []:
        if isinstance(node, dict):
            value = node.get("memory_gb_per_card")
            if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
                memory_gb = float(value)
                break
    return {
        "baseline_env": dict(launch.get("env") or {}),
        "hardware": {
            "topology": hardware.get("topology") if isinstance(hardware, dict) else None,
            "nodes": nodes or [],
            "single_card_memory_gb": memory_gb,
        },
    }


def prepare(brief_path: Path) -> dict[str, Any]:
    brief = json.loads(brief_path.read_text(encoding="utf-8"))
    errors = validate_domain_brief(brief, path="brief")
    if errors or brief.get("domain") != "hyperparam":
        raise ValueError("invalid hyperparam brief: " + "; ".join(str(x) for x in errors))
    workspace = Path(brief["process"]["workspace_dir"]).resolve()
    if brief_path.resolve().parent != workspace:
        raise ValueError("brief must be inside workspace")
    if brief["baseline_reference"]["launch"].get("multi_node"):
        from domain_agents.optix.pd_inputs import check_slo_feasibility, prepare_inputs

        check_slo_feasibility(brief)
        result = prepare_inputs(brief)
        result.update(_baseline_facts(brief))
        return result

    nodes = brief["resource_grant"]["nodes"]
    if len(nodes) != 1:
        raise ValueError("single-service mode requires one resource node")
    cards = nodes[0]["cards"]
    if not cards or len(set(cards)) != len(cards):
        raise ValueError("invalid granted devices")
    launch = brief["baseline_reference"]["launch"]
    argv = launch["argv"]
    flags = _flags(argv)
    model = brief["identity"]["model"]["path"]
    if argv[2] != model:
        raise ValueError("model path differs from launch")
    host, port = flags.get("host"), flags.get("port")
    if not isinstance(host, str) or not port_allowed(brief["resource_grant"], nodes[0]["host"], int(port)):
        raise ValueError("service host or leased port is missing")

    settings = optix_settings(brief)
    spec_path = Path(brief["measurement_protocol"]["bench_protocol"]["spec_file"]["path"]).resolve()
    allowed = {Path(path).resolve() for path in brief["process"]["read_only_paths"]}
    if spec_path not in allowed:
        raise ValueError("benchmark spec not authorized for reading")
    raw = spec_path.read_bytes()
    root = workspace / "configs"
    for name in ("models", "datasets"):
        (root / name).mkdir(parents=True, exist_ok=True)
    bench = install_named_configs(brief, raw, root, allow_concurrency=settings["allow_concurrency_search"])
    return {
        "mode": "optix_agent_single_inputs",
        "workspace": str(workspace),
        "model": brief["identity"]["model"],
        "baseline_launch": launch,
        "baseline_flags": flags,
        "resource_grant": brief["resource_grant"],
        "constraints": brief["objective"]["constraints"],
        # 延迟参照逐轴解析（声明 > 上一槽位交付实测 > 冻结基线实测；语义
        # 同 PD 路径 pd_inputs.latency_slo_source）
        "prior_delivered_latency": latency_slo_source(brief),
        "benchmark": bench,
        "benchmark_perf": json.loads(raw)["perf"],
        "optix": settings,
        **_baseline_facts(brief),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare frozen Tuner inputs for OptiX")
    parser.add_argument("--brief", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = prepare(args.brief)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"OptiX preparation failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
