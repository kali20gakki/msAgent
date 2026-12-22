"""Shared budget configuration and allocation; roles own consumption and stopping."""

from __future__ import annotations

import math
from decimal import Decimal

ORDER = ("quant", "kernel", "hyperparam")  # 链位序：量化前置（11-25 裁），tie-break 同向
ROUND_WEIGHTS = {"kernel": .25, "quant": .5, "hyperparam": .25}
TIME_WEIGHTS = dict.fromkeys(ORDER, 1)
MEASUREMENT_RESERVE_S = 5400
CLOSING_RESERVE_S = 600


def number(value, name, *, minimum=0):
    if type(value) not in (int, float) or not math.isfinite(value) or value < minimum:
        raise ValueError(f"{name} must be a finite number >= {minimum}")
    return value


def options(raw, *, time=False):
    total, exact = ("total_minutes", "exact_minutes") if time else ("total_rounds", "exact_rounds")
    if not isinstance(raw, dict) or raw.keys() - {total, exact, "weights"}:
        raise ValueError(f"budget accepts only {total}, {exact}, weights")
    value = raw.get(total)
    if value is not None:
        number(value, total, minimum=0)
        if value <= 0 or not time and type(value) is not int:
            raise ValueError(f"{total} must be positive" + (" integer" if not time else ""))
    result = {total: value}
    for key in ("weights", exact):
        values = raw.get(key, {})
        if not isinstance(values, dict) or values.keys() - set(ORDER):
            raise ValueError(f"{key}: supported roles are kernel, quant, hyperparam; serving is excluded")
        for role, item in values.items():
            number(item, f"{key}.{role}")
            if key == exact and not time and type(item) is not int:
                raise ValueError(f"{key}.{role} must be an integer")
        result[key] = dict(values)
    if result["weights"].keys() & result[exact].keys():
        raise ValueError("a role cannot have both explicit weight and fixed allocation")
    if value is None and result["weights"]:
        raise ValueError(f"weights require {total}")
    fixed = sum(result[exact].values())
    if value is not None and fixed > value:
        raise ValueError(f"{exact} sum exceeds {total}")
    if time and value is not None and fixed * 60 + MEASUREMENT_RESERVE_S + CLOSING_RESERVE_S > value * 60:
        raise ValueError(
            f"budget_insufficient: fixed role times plus {MEASUREMENT_RESERVE_S // 60}-minute measurement "
            f"and {CLOSING_RESERVE_S // 60}-minute closing exceed total")
    return result


def distribute(raw, roles, *, time=False, pool=None, order=ORDER):
    """Largest remainders in stable chain order; fixed values are never shrunk."""
    cfg = options(raw, time=time)
    total, exact = ("total_minutes", "exact_minutes") if time else ("total_rounds", "exact_rounds")
    roles = tuple(s for s in order if s in roles)
    explicit = cfg["weights"].keys() | cfg[exact].keys()
    if explicit - set(roles):
        raise ValueError(f"explicit allocation for unavailable/skipped role: {sorted(explicit - set(roles))}")
    scale = 60 if time else 1
    counts = {s: int(Decimal(str(n)) * scale) for s, n in cfg[exact].items()}
    if cfg[total] is None:
        return {s: counts.get(s) for s in roles}
    amount = int(Decimal(str(cfg[total])) * scale) if pool is None else int(pool)
    left = amount - sum(counts.values())
    if left < 0:
        raise ValueError(f"budget_insufficient: available={amount}s, fixed={sum(counts.values())}s, shortfall={-left}s"
                         if time else "exact_rounds sum exceeds total_rounds")
    weights = (TIME_WEIGHTS if time else ROUND_WEIGHTS) | cfg["weights"]
    eligible = [s for s in roles if s not in counts and weights[s] > 0]
    if left and not eligible and any(s not in counts for s in roles):
        raise ValueError("remaining budget has no role with a positive weight")
    if eligible:
        denominator = sum(Decimal(str(weights[s])) for s in eligible)
        shares = {s: Decimal(left) * Decimal(str(weights[s])) / denominator for s in eligible}
        counts.update({s: int(n) for s, n in shares.items()})
        for s in sorted(eligible, key=lambda s: (-(shares[s] - int(shares[s])), roles.index(s)))[:left - sum(int(n) for n in shares.values())]:
            counts[s] += 1
    return {s: counts.get(s, 0) for s in roles}


def validate_control(value):
    required = {"version", "plan_id", "allocation_id", "max_rounds", "max_s", "started_epoch", "deadline_epoch"}
    if not isinstance(value, dict) or set(value) != required or value["version"] != 2:
        raise ValueError("invalid process.budget_control")
    for key in ("plan_id", "allocation_id"):
        if not isinstance(value[key], str) or not value[key].strip():
            raise ValueError(f"budget_control.{key} must be nonempty")
    for key in ("max_rounds", "max_s", "started_epoch", "deadline_epoch"):
        if value[key] is not None:
            number(value[key], key)
    if value["max_rounds"] is not None and type(value["max_rounds"]) is not int:
        raise ValueError("max_rounds must be an integer or null")
    if value["started_epoch"] is None and value["deadline_epoch"] is not None:
        raise ValueError("deadline requires the original role start")
    if value["started_epoch"] is not None and value["max_s"] is not None and (
            value["deadline_epoch"] is None or value["deadline_epoch"] > value["started_epoch"] + value["max_s"]):
        raise ValueError("deadline must not extend the allocated role time")
    return value
