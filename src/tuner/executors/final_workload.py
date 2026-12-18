"""Resolve the accepted workload for the single FINAL_BENCH performance run."""

import json
from hashlib import sha256


def recommendation_for(root):
    composition = root / "final_bench/composition.json"
    if not composition.is_file():
        return None
    roles = json.loads(composition.read_bytes()).get("roles", {})
    workloads = [role["workload"] for role in roles.values() if role.get("workload")]
    if not workloads:
        return None
    if len(workloads) != 1:
        raise ValueError("multiple domains selected a final benchmark workload")
    (workload,) = workloads
    spec_bytes = (root / "bench_spec.json").read_bytes()
    if workload["bench_spec_sha256"] != sha256(spec_bytes).hexdigest():
        raise ValueError("accepted workload differs from the frozen benchmark")
    return workload["ref"], {**json.loads(spec_bytes)["perf"], "concurrency": workload["concurrency"]}


def performance_spec_for(root):
    """Resume the already frozen performance load before considering a recommendation."""
    top = root / "final_bench/aisbench/perf/top_input.json"
    if top.is_file():
        params = json.loads(top.read_bytes())["evaluation"]["params"]
        spec = json.loads((root / "bench_spec.json").read_bytes())["perf"]
        spec = {**spec, **params}
        return None, spec
    recommendation = recommendation_for(root)
    return recommendation if recommendation is not None else (None, None)
