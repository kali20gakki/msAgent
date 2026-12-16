"""Resolve the workload for the single FINAL_BENCH performance run."""

import json
from hashlib import sha256

from domain_agents.optix.workload import RECOMMENDATION
from tuner.state.progress import _latest_workspace


def recommendation_for(root):
    workspace = _latest_workspace(root / "domains" / "hyperparam")
    if workspace is None:
        return None
    path = workspace / RECOMMENDATION
    if not path.is_file():
        return None
    spec_bytes = (root / "bench_spec.json").read_bytes()
    spec = json.loads(spec_bytes)["perf"]
    recommendation = json.loads(path.read_bytes())
    brief = json.loads((workspace / "handoff_brief.json").read_bytes())
    concurrency = recommendation["concurrency"]
    if (recommendation["schema"] != "optix-workload-recommendation/v1"
            or recommendation["brief_id"] != brief["brief_id"]
            or recommendation["bench_spec_sha256"].lower() != sha256(spec_bytes).hexdigest()
            or recommendation["baseline_concurrency"] != spec["concurrency"]
            or type(concurrency) is not int or not 1 <= concurrency <= spec["formal_requests"]
            or concurrency == spec["concurrency"]):
        raise ValueError("workload recommendation differs from the frozen benchmark")
    return path.relative_to(root).as_posix(), {**spec, "concurrency": concurrency}
