"""Shared, I/O-free round protocol. Role implementations own their business unit."""

from __future__ import annotations

import math

PROTOCOL = "round_budget/v1"
ORDER = ("kernel", "serving", "quant", "hyperparam")
DEFAULT_WEIGHTS = dict(zip(ORDER, (0.30, 0.28, 0.14, 0.28)))
DEFAULT_TOTAL = 10
SHORTFALL_REASONS = frozenset({"time_exhausted", "candidates_exhausted", "needs_input",
                              "execution_failed", "attempt_limit", "cancelled"})


def positive_int(value, name, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum} (not bool)")
    return value


def config(raw):
    if not isinstance(raw, dict) or raw.keys() - {"total_rounds", "weights", "exact_rounds"}:
        raise ValueError("round_budget must contain only total_rounds, weights, exact_rounds")
    result = {"total_rounds": positive_int(raw.get("total_rounds", DEFAULT_TOTAL), "total_rounds")}
    for key in ("weights", "exact_rounds"):
        values = raw.get(key, {})
        if not isinstance(values, dict) or values.keys() - set(ORDER):
            raise ValueError(f"round_budget.{key}: unknown domain or invalid mapping")
        for name, value in values.items():
            if key == "exact_rounds":
                positive_int(value, f"exact_rounds.{name}", 0)
            elif (type(value) not in (int, float) or not math.isfinite(value) or value < 0):
                raise ValueError(f"weights.{name} must be a finite nonnegative number")
        result[key] = dict(values)
    return result


def validate_grant(value):
    required = {"plan_id", "plan_sha256", "allocation_id", "unit", "assigned_rounds"}
    if not isinstance(value, dict) or not required <= value.keys() or value.keys() - required - {"attempt_limit"}:
        raise ValueError("invalid process.round_budget fields")
    for name in ("plan_id", "plan_sha256", "allocation_id", "unit"):
        if not isinstance(value[name], str) or not value[name].strip():
            raise ValueError(f"round_budget.{name} must be nonempty")
    positive_int(value["assigned_rounds"], "assigned_rounds")
    if "attempt_limit" in value:
        positive_int(value["attempt_limit"], "attempt_limit")
    return value


def validate_usage(value):
    required = {"allocation_id", "assigned_rounds", "completed_rounds", "quota_status",
                "shortfall_reason", "state_ref"}
    if not isinstance(value, dict) or set(value) != required:
        raise ValueError("invalid round_usage fields")
    for key in ("allocation_id", "state_ref"):
        if not isinstance(value[key], str) or not value[key].strip():
            raise ValueError(f"round_usage.{key} must be nonempty")
    assigned = positive_int(value["assigned_rounds"], "assigned_rounds")
    completed = positive_int(value["completed_rounds"], "completed_rounds", 0)
    if completed > assigned:
        raise ValueError("completed_rounds exceeds allocation")
    fulfilled = completed == assigned
    if value["quota_status"] != ("fulfilled" if fulfilled else "unfulfilled"):
        raise ValueError("quota_status disagrees with completed_rounds")
    reason = value["shortfall_reason"]
    if fulfilled and reason is not None or not fulfilled and (not isinstance(reason, str) or reason not in SHORTFALL_REASONS):
        raise ValueError("invalid shortfall_reason")
    return value
