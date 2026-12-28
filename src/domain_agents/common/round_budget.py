"""Shared, I/O-free round protocol. Role implementations own their business unit."""

from __future__ import annotations

PROTOCOL = "round_budget/v1"
ORDER = ("quant", "kernel", "hyperparam")  # 与 registry.SLOT_CHAIN_ORDER 同向（11-25 量化前置）
DEFAULT_WEIGHTS = {"kernel": .25, "quant": .5, "hyperparam": .25}
DEFAULT_TOTAL = None
SHORTFALL_REASONS = frozenset({"time_exhausted", "candidates_exhausted", "needs_input",
                              "execution_failed", "attempt_limit", "cancelled", "goal_reached", "no_gain",
                              "insufficient_time_for_next_round", "estimate_unavailable", "global_time_limit", "partial_delivery"})


def positive_int(value, name, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum} (not bool)")
    return value


def config(raw):
    try:
        from .budget import options
    except ImportError:
        import runpy
        from pathlib import Path
        options = runpy.run_path(str(Path(__file__).with_name("budget.py")))["options"]
    return options(raw)


def validate_grant(value):
    required = {"plan_id", "plan_sha256", "allocation_id", "unit", "assigned_rounds"}
    if not isinstance(value, dict) or not required <= value.keys() or value.keys() - required - {"attempt_limit", "semantics"}:
        raise ValueError("invalid process.round_budget fields")
    for name in ("plan_id", "plan_sha256", "allocation_id", "unit"):
        if not isinstance(value[name], str) or not value[name].strip():
            raise ValueError(f"round_budget.{name} must be nonempty")
    cap = value.get("semantics") == "cap"
    if "semantics" in value and not cap:
        raise ValueError("semantics must be cap when present")
    if value["assigned_rounds"] is not None or not cap:
        positive_int(value["assigned_rounds"], "assigned_rounds")
    if "attempt_limit" in value and value["attempt_limit"] is not None:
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
    if value["quota_status"] in {"running", "finished"}:
        assigned = value["assigned_rounds"]
        if assigned is not None:
            positive_int(assigned, "assigned_rounds")
        completed = positive_int(value["completed_rounds"], "completed_rounds", 0)
        if assigned is not None and completed > assigned:
            raise ValueError("completed_rounds exceeds allocation")
        reason = value["shortfall_reason"]
        if reason is not None and reason not in SHORTFALL_REASONS | {"max_rounds"}:
            raise ValueError("invalid stop reason")
        if (value["quota_status"] == "finished") != (reason is not None):
            raise ValueError("finished usage requires a stop reason; running usage must not have one")
        return value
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
