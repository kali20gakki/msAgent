"""Independently remeasure the OptiX PD winner with Tuner service controls."""

from __future__ import annotations

from domain_agents.optix.pd_apply import apply_pd_parameter_delta
from domain_agents.optix.pd_delta import pd_parameter_delta


def retest_verified_delta(search, changes, positions):
    """Run Tuner's paired benchmark for a previously verified OptiX delta.

    ``search`` supplies Tuner's existing deployment manager, frozen workload,
    benchmark, cleanup and golden checks. This function does not search or
    generate candidates. Its return value is an independent retest, not an
    instruction to adopt the result.
    """
    baseline = search.context["baseline"]
    constraints = search.brief["objective"]["constraints"]
    candidate = apply_pd_parameter_delta(baseline, changes, constraints, positions)
    service_changes = pd_parameter_delta(baseline, candidate)
    services = {}
    for service_id, entry in service_changes.items():
        if entry["env"]:
            raise ValueError("PD retest does not support unverified environment changes")
        flags = {}
        for name, value in entry["serving_flags"].items():
            try:
                flags[name] = int(value)
            except (ValueError, TypeError) as exc:
                raise ValueError("PD retest batching value must be an integer") from exc
        if flags:
            services[service_id] = flags
    if not services:
        raise ValueError("PD winner contains no retestable service changes")
    result = search.trial({"services": services})
    if result["deployment"] != candidate:
        raise ValueError("Tuner retested a different deployment")
    return result
