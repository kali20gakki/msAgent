"""Read-only inspection of Tuner input for OptiX integration readiness."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def inspect_inputs(brief: dict[str, Any], spec_path: Path) -> dict[str, Any]:
    """Report evidence and missing decisions without guessing defaults or writing configs."""
    raw = spec_path.read_bytes()
    spec = json.loads(raw)
    bench = brief["measurement_protocol"]["bench_protocol"]
    expected = bench["spec_file"]["sha256"]
    if hashlib.sha256(raw).hexdigest().lower() != expected.lower():
        raise ValueError("benchmark spec sha256 mismatch")
    perf = spec["perf"]
    workload = brief["workload"]
    for src, dest in (("input_tokens", "isl"), ("output_tokens", "osl"), ("concurrency", "conc")):
        if perf[src] != workload[dest]:
            raise ValueError(f"benchmark mismatch: {src}/{dest}")
    missing = []
    if brief.get("domain") != "hyperparam":
        missing.append("hyperparam brief required (this sample belongs to another domain)")
    # Neither numeric SLO is present as a dedicated v1.3 field in this sample.
    missing.append("TTFT and TPOT SLO source or alternative scoring contract not agreed")
    missing.append("benchmark field fidelity and full launch-command mapping not yet verified")
    return {
        "ready": False,
        "domain": brief.get("domain"),
        "benchmark_sha256_verified": True,
        "model": brief["identity"]["model"],
        "workload": workload,
        "benchmark_perf": perf,
        "objective": brief["objective"],
        "missing": missing,
    }
