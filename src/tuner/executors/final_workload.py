"""Resolve the workload for the single FINAL_BENCH performance run."""

import json
from hashlib import sha256

from domain_agents.optix.workload import RECOMMENDATION
from tuner.state.progress import _latest_workspace


def recommendation_for(root):
    composition = root / "final_bench/composition.json"
    roles = json.loads(composition.read_bytes()).get("roles", {}) if composition.is_file() else {}
    applied = roles.get("hyperparam", {})
    result_ref = applied.get("result") if applied.get("status") in {"applied", "partial"} else None
    workspace = (root / result_ref).parent if result_ref else _latest_workspace(root / "domains" / "hyperparam")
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
    proposal_sha256 = recommendation.get("proposal_sha256")
    if proposal_sha256:
        if not result_ref:
            return None
        (proposal_ref,) = json.loads((root / result_ref).read_bytes())["proposals"]
        proposal = (workspace / proposal_ref).read_bytes()
        observed = json.loads(proposal)["internal_validation"]["observed"]
        if (sha256(proposal).hexdigest() != proposal_sha256
                or observed.get("candidate_concurrency") != concurrency):
            raise ValueError("workload recommendation does not match the applied proposal")
    elif "proposal_sha256" in recommendation and result_ref:
        raise ValueError("Independent workload recommendation does not match the applied service proposal")
    return path.relative_to(root).as_posix(), {**spec, "concurrency": concurrency}
