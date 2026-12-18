"""Report AISBench concurrency separately from the deployment proposal."""

import json
from hashlib import sha256
from pathlib import Path


RECOMMENDATION = "workload-recommendation.json"


def recommend(winner, case, limits, brief, *, proposal_sha256=None):
    if winner["concurrency"] == case["concurrency"]:
        return None
    return {
        "schema": "optix-workload-recommendation/v1",
        "brief_id": brief["brief_id"],
        "bench_spec_sha256": brief["measurement_protocol"]["bench_protocol"]["spec_file"]["sha256"],
        "baseline_concurrency": case["concurrency"],
        "concurrency": winner["concurrency"],
        "output_tokens_per_second": winner["metrics"]["throughput_median"],
        "latency_ms": winner["metrics"]["latency"],
        "slo_ms": limits,
        "proposal_sha256": proposal_sha256,
        "trial_ref": f"trials/{winner['id']}/trial.json",
    }


def validate_delivery(brief, result, run_root):
    """Freeze a workload recommendation only as part of a valid domain result."""
    root = Path(run_root).resolve()
    workspace = (root / brief["process"]["workspace_dir"]).resolve()
    if not workspace.is_relative_to(root):
        raise ValueError("workload workspace is outside the run")
    path = workspace / RECOMMENDATION
    if not path.is_file() or result.get("status") not in {"completed", "partial", "exhausted"}:
        return None
    path = path.resolve()
    if not path.is_relative_to(workspace):
        raise ValueError("workload recommendation is outside its workspace")
    raw = path.read_bytes()
    recommendation = json.loads(raw)
    spec_bytes = (root / "bench_spec.json").read_bytes()
    spec_hash = sha256(spec_bytes).hexdigest()
    spec = json.loads(spec_bytes)["perf"]
    concurrency = recommendation["concurrency"]
    if (recommendation["schema"] != "optix-workload-recommendation/v1"
            or recommendation["brief_id"] != brief["brief_id"]
            or result.get("brief_id") != brief["brief_id"]
            or str(recommendation["bench_spec_sha256"]).lower() != spec_hash
            or brief["measurement_protocol"]["bench_protocol"]["spec_file"]["sha256"].lower() != spec_hash
            or recommendation["baseline_concurrency"] != spec["concurrency"]
            or type(concurrency) is not int or not 1 <= concurrency <= spec["formal_requests"]
            or concurrency == spec["concurrency"]):
        raise ValueError("workload recommendation differs from the frozen benchmark")
    proposal_hash = recommendation.get("proposal_sha256")
    if proposal_hash is not None:
        if result.get("status") not in {"completed", "partial"}:
            raise ValueError("joint workload requires a positive service delivery")
        (ref,) = result["proposals"]
        proposal_path = (workspace / ref).resolve()
        if not proposal_path.is_relative_to(workspace):
            raise ValueError("workload proposal is outside its workspace")
        proposal = proposal_path.read_bytes()
        observed = json.loads(proposal)["internal_validation"]["observed"]
        if sha256(proposal).hexdigest() != proposal_hash or observed.get("candidate_concurrency") != concurrency:
            raise ValueError("workload recommendation does not match the service proposal")
    elif result.get("status") != "exhausted" or result.get("proposals"):
        raise ValueError("independent workload requires an exhausted result without service proposals")
    return {"ref": path.relative_to(root).as_posix(), "sha256": sha256(raw).hexdigest(),
            "bench_spec_sha256": spec_hash, "concurrency": concurrency,
            "requires_proposal": proposal_hash is not None}
