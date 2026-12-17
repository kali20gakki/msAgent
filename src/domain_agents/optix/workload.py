"""Report AISBench concurrency separately from the deployment proposal."""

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
