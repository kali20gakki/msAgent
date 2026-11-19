"""Compare two verified PD service plans without exporting the baseline again."""

from __future__ import annotations

import copy
import math
from typing import Any

from domain_agents.common.model_service.plan import validate_plan
from domain_agents.optix.delivery import _flags


def pd_parameter_delta(baseline: dict[str, Any], measured: dict[str, Any]) -> dict[str, Any]:
    """Describe per-service changes; reject topology or unrepresentable changes.

    Both inputs must be the exact structured plans corresponding to the measured
    baseline and winner. A missing flag/env value cannot be silently represented
    as a change; this function intentionally fails closed.
    """
    before, after = validate_plan(baseline), validate_plan(measured)
    if before["mechanism"] != "pd_disaggregated" or after["mechanism"] != "pd_disaggregated":
        raise ValueError("both plans must be PD deployments")
    old_services = {service["id"]: service for service in before["services"]}
    clean = copy.deepcopy(after)
    changes: dict[str, Any] = {}
    for current in clean["services"]:
        old = old_services.get(current["id"])
        if old is None:
            raise ValueError("winner changed service identity")
        if current["role"] not in {"prefill", "decode"}:
            if current != old:
                raise ValueError("winner changed a non-PD service")
            continue
        if current["argv"][:3] != old["argv"][:3]:
            raise ValueError("winner changed service executable or model")
        old_flags, new_flags = _flags(old["argv"]), _flags(current["argv"])
        if set(old_flags) - set(new_flags):
            raise ValueError("winner removed flags; delta cannot safely represent this")
        flags = {key: value for key, value in new_flags.items() if old_flags.get(key) != value}
        fixed = {
            "host",
            "port",
            "served-model-name",
            "kv-transfer-config",
            "data-parallel-address",
            "data-parallel-rpc-port",
        }
        if fixed & flags.keys():
            raise ValueError("winner changed a deployment identity or connection flag")
        old_env, new_env = old.get("env", {}), current.get("env", {})
        if set(old_env) - set(new_env):
            raise ValueError("winner removed environment variables")
        env = {key: value for key, value in new_env.items() if old_env.get(key) != value}
        if {"ASCEND_RT_VISIBLE_DEVICES", "NPU_VISIBLE_DEVICES"} & env.keys():
            raise ValueError("winner changed leased device bindings")
        if flags or env:
            changes[current["id"]] = {"role": current["role"], "serving_flags": flags, "env": env}
        current["argv"] = old["argv"]
        if "env" in old:
            current["env"] = old["env"]
        else:
            current.pop("env", None)
    if clean != before:
        raise ValueError("winner changed deployment topology or service identity")
    return changes


def measured_throughput_effect(baseline: dict[str, Any], winner: dict[str, Any]) -> dict[str, Any]:
    """Compare measured output throughput only when frozen workloads match."""
    spec = baseline.get("benchmark_spec")
    if not isinstance(spec, dict) or not spec or spec != winner.get("benchmark_spec"):
        raise ValueError("baseline and winner benchmark specs do not match")
    base_value, winner_value = baseline.get("output_tokens_per_second"), winner.get("output_tokens_per_second")
    if any(
        type(value) not in (int, float) or not math.isfinite(value) or value <= 0
        for value in (base_value, winner_value)
    ):
        raise ValueError("measured throughput must be positive and finite")
    return {
        "metric": "output_tokens_per_second",
        "baseline": base_value,
        "winner": winner_value,
        "delta_pct": (winner_value / base_value - 1) * 100,
    }
