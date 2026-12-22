"""Resolve the accepted workload for the single FINAL_BENCH performance run."""

import json
from hashlib import sha256

_FORMAL_REQUESTS_FACTOR = 15


def _apply_recommended_concurrency(spec, concurrency):
    """Apply the setup-skill load floor when final bench changes concurrency.

    The frozen setup load only describes the baseline concurrency. If OptiX
    recommends a different concurrency for FINAL_BENCH, keep the measurement a
    minimum of 15 requests per concurrent slot (and at least one warmup wave),
    while preserving any larger explicitly configured request/warmup count.
    Invalid recommendation data is ignored and the frozen workload is kept.
    """
    if not isinstance(spec, dict):
        return spec
    updated = {**spec}
    if type(concurrency) is not int or concurrency < 1:
        return updated
    updated["concurrency"] = concurrency
    required_requests = concurrency * _FORMAL_REQUESTS_FACTOR
    current_requests = updated.get("formal_requests")
    if type(current_requests) is not int or current_requests < required_requests:
        updated["formal_requests"] = required_requests
    current_warmups = updated.get("num_warmups")
    if type(current_warmups) is not int or current_warmups < concurrency:
        updated["num_warmups"] = concurrency
    return updated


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
    return workload["ref"], _apply_recommended_concurrency(
        json.loads(spec_bytes)["perf"], workload.get("concurrency")
    )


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
