"""Report AISBench concurrency separately from the deployment proposal."""

import math

RECOMMENDATION = "workload-recommendation.json"


def recommend(measured, case, limits, brief):
    base = case["concurrency"]
    candidates = [row for row in measured if row["phase"] == "search" and row["meets_slo"]
                  and base != row["concurrency"] <= case["formal_requests"]]
    baselines = [row["metrics"]["throughput_median"] for row in measured if row["phase"] == "baseline"]
    if not candidates or not baselines:
        return None
    winner = max(candidates, key=lambda row: (row["metrics"]["throughput_median"], -row["concurrency"]))
    speed = winner["metrics"]["throughput_median"]
    if not math.isfinite(speed) or speed <= max(baselines):
        return None
    return {
        "schema": "optix-workload-recommendation/v1",
        "brief_id": brief["brief_id"],
        "bench_spec_sha256": brief["measurement_protocol"]["bench_protocol"]["spec_file"]["sha256"],
        "baseline_concurrency": base,
        "concurrency": winner["concurrency"],
        "output_tokens_per_second": speed,
        "latency_ms": winner["metrics"]["latency"],
        "slo_ms": limits,
        "trial_ref": f"trials/{winner['id']}/trial.json",
    }
