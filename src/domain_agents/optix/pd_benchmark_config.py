"""Prepare the frozen Tuner workload for an OptiX PD router."""

from __future__ import annotations

import copy
import json
from pathlib import Path

from domain_agents.optix.benchmark_spec import install_named_configs
from domain_agents.optix.pd_baseline import load_pd_baseline


def prepare_benchmark(brief):
    """Write named AISBench configs in this workspace using the frozen spec."""
    plan = load_pd_baseline(brief)
    workspace = Path(brief["process"]["workspace_dir"]).resolve()
    allowed = {Path(path).resolve() for path in brief["process"]["read_only_paths"]}
    protocol = brief["measurement_protocol"]["bench_protocol"]
    spec_path = Path(protocol["spec_file"]["path"]).resolve()
    if spec_path not in allowed:
        raise ValueError("benchmark specification is not authorized for reading")
    raw = spec_path.read_bytes()
    recipe = json.loads(Path(brief["baseline_reference"]["launch"]["recipe_ref"]).read_text(encoding="utf-8"))
    tokenizer = (recipe.get("aisbench_args") or {}).get("model_path")
    if not isinstance(tokenizer, str) or not Path(tokenizer, "tokenizer_config.json").is_file():
        raise ValueError("controller-readable benchmark tokenizer is required")
    proxy = plan["endpoint"]
    mapped = copy.deepcopy(brief)
    mapped["identity"]["model"]["path"] = tokenizer
    mapped["baseline_reference"]["effective_config"]["serving_flags"].update(
        {"host": proxy["host"], "port": proxy["port"], "served-model-name": proxy["model"]}
    )
    root = workspace / "optix-pd-aisbench"
    if not root.resolve().is_relative_to(workspace):
        raise ValueError("benchmark configuration escapes workspace")
    for kind in ("models", "datasets"):
        (root / kind).mkdir(parents=True, exist_ok=True)
    return install_named_configs(mapped, raw, root)
