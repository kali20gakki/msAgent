"""Translate verified OptiX PD parameter deltas to a frozen service plan."""

from __future__ import annotations

from decimal import Decimal, InvalidOperation

from domain_agents.common.model_service.plan import validate_plan
from domain_agents.optix.delivery import _flags


# Only these OptiX run-position variables have a verified argument mapping.
# Environment-position fields are exported as env, not vLLM CLI flags.
_ROLE_FLAGS = {
    "MAX_NUM_BATCHED_TOKENS": "max-num-batched-tokens",
    "MAX_NUM_SEQS": "max-num-seqs",
}


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError("PD parameter must be numeric")
    try:
        number = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError("PD parameter must be numeric") from exc
    if not number.is_finite() or number <= 0:
        raise ValueError("PD parameter must be positive and finite")
    return number


def apply_pd_parameter_delta(baseline, delta, constraints, positions):
    """Apply only mapped role flags, checking every declared baseline value.

    The input plan is copied by validate_plan. The returned plan is a candidate
    for Tuner's independent measurement, not an accepted configuration.
    """
    plan = validate_plan(baseline)
    if plan["mechanism"] != "pd_disaggregated" or not isinstance(delta, dict) or not delta:
        raise ValueError("PD deployment and nonempty parameter delta required")
    forbidden = set(constraints.get("forbidden_changes") or ())
    for name, values in delta.items():
        if not isinstance(name, str) or not isinstance(values, dict) or set(values) != {"baseline", "winner"}:
            raise ValueError("malformed PD parameter delta")
        try:
            variable, role = name.rsplit("_", 1)
            flag = _ROLE_FLAGS[variable]
        except (ValueError, KeyError) as exc:
            raise ValueError(f"unsupported OptiX PD parameter: {name}") from exc
        if role not in {"prefill", "decode"} or flag in forbidden or name in forbidden:
            raise ValueError(f"forbidden or unsupported PD parameter: {name}")
        if positions.get(name) != "run":
            raise ValueError(f"{name} is not a verified OptiX run-position parameter")
        before, after = _number(values["baseline"]), _number(values["winner"])
        if before == after:
            raise ValueError("PD parameter delta must change the value")
        if after != after.to_integral_value():
            raise ValueError(f"{name} must be an integer")
        services = [service for service in plan["services"] if service["role"] == role]
        if not services:
            raise ValueError(f"no {role} service in frozen deployment")
        for service in services:
            argv = service["argv"]
            flags = _flags(argv)
            if flag not in flags or flags[flag] is True or _number(flags[flag]) != before:
                raise ValueError(f"{name} baseline differs from service {service['id']}")
            index = argv.index("--" + flag)
            argv[index + 1] = str(values["winner"])
    return validate_plan(plan)
