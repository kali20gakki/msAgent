"""Collect frozen Tuner inputs for preparing an OptiX Agent PD experiment."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

from domain_agents.optix.pd_baseline import load_pd_baseline
from domain_agents.optix.pd_benchmark_config import prepare_benchmark
from domain_agents.optix.pd_resources import pd_nodes_from_plan


def check_optix_environment():
    """Ensure the selected OptiX interpreter registers the real PD plugin."""
    python = os.environ.get("OPTIX_PYTHON")
    if not python:
        raise ValueError("OPTIX_PYTHON is required for native PD execution")
    code = (
        "import importlib.metadata as m, importlib.util as u, sys; "
        "eps=m.entry_points(); "
        "eps=eps.select(group='optix.plugins') if hasattr(eps,'select') else eps.get('optix.plugins',()); "
        "ok=any(e.name=='vllm_pd_simulator' for e in eps); "
        "sys.exit(0 if ok and u.find_spec('vllm_pd_simulator') and u.find_spec('fabric') else 2)"
    )
    try:
        result = subprocess.run([python, "-c", code], capture_output=True, text=True, timeout=30, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError("cannot check OptiX PD plugin environment") from exc
    if result.returncode:
        raise ValueError("OPTIX_PYTHON requires the installed vllm_pd_simulator plugin and fabric dependency")


def prepare_inputs(brief):
    """Provide explicit inputs without treating them as a runnable PD config."""
    check_optix_environment()
    deployment = load_pd_baseline(brief)
    nodes = pd_nodes_from_plan(deployment, brief["resource_grant"])
    benchmark = prepare_benchmark(brief)
    protocol = brief["measurement_protocol"]["bench_protocol"]
    spec = json.loads(Path(protocol["spec_file"]["path"]).read_text(encoding="utf-8"))
    return {
        "mode": "optix_agent_pd_inputs",
        "deployment": deployment,
        "nodes": nodes,
        "benchmark": benchmark,
        "benchmark_perf": spec["perf"],
        "constraints": brief["objective"]["constraints"],
        "resource_grant": brief["resource_grant"],
        "workspace": brief["process"]["workspace_dir"],
        "tuner_pythonpath": str(Path(__file__).resolve().parents[2]),
    }
