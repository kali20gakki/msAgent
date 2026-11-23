"""Frozen workflow allocations and verified role usage, independent of role search loops."""

from __future__ import annotations

import hashlib
import importlib
import json
from decimal import Decimal
from pathlib import Path

from domain_agents.common.round_budget import DEFAULT_WEIGHTS, ORDER, PROTOCOL, config, validate_usage
from tuner.state.artifacts import atomic_write_json

PLAN = "state/round-plan.json"
USAGE = "state/round-usage.json"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def allocate(raw, registry):
    options = config(raw)
    available = {s: e for s, e in registry.entries.items()
                 if e.round_protocol == PROTOCOL and e.round_unit and e.round_validator}
    for key in ("weights", "exact_rounds"):
        for slot, value in options[key].items():
            if value > 0 and slot not in available:
                raise ValueError(f"{slot}: explicit allocation requires {PROTOCOL} capability and cannot be skipped")
    weights = DEFAULT_WEIGHTS | options["weights"]
    counts = {s: n for s, n in options["exact_rounds"].items() if s in available}
    remaining = options["total_rounds"] - sum(counts.values())
    if remaining < 0:
        raise ValueError("exact_rounds sum exceeds total_rounds")
    eligible = [s for s in ORDER if s in available and s not in counts and weights[s] > 0]
    if remaining and not eligible:
        raise ValueError("remaining rounds have no eligible domain")
    if remaining:
        denominator = sum(Decimal(str(weights[s])) for s in eligible)
        shares = {s: Decimal(remaining) * Decimal(str(weights[s])) / denominator for s in eligible}
        counts.update({s: int(n) for s, n in shares.items()})
        for s in sorted(eligible, key=lambda s: (-(shares[s] - int(shares[s])), ORDER.index(s)))[:remaining - sum(int(n) for n in shares.values())]:
            counts[s] += 1
    if counts.get("kernel", 0) < 1:
        raise ValueError("kernel requires at least one round")
    return options, {s: counts.get(s, 0) for s in ORDER if s in available}


def read_plan(run_dir):
    path = Path(run_dir) / PLAN
    if not path.exists():
        return None
    plan = json.loads(path.read_text(encoding="utf-8"))
    signed = {k: v for k, v in plan.items() if k != "sha256"}
    if plan.get("sha256") != digest(signed):
        raise ValueError("round plan checksum mismatch")
    return plan


def ensure_plan(run_dir, raw, registry):
    existing = read_plan(run_dir)
    if existing is not None:
        if existing["config"] != config(raw):
            raise ValueError("round_budget changed after plan freeze")
        # New registry entries never change a frozen allocation; lost capabilities fail closed.
        for slot, allocation in existing["allocations"].items():
            e = registry.entry_for(slot)
            if not e or (e.round_protocol, e.round_unit, e.round_validator) != (PROTOCOL, allocation["unit"], allocation["validator"]):
                raise ValueError(f"{slot}: frozen round capability unavailable")
        if not (Path(run_dir) / USAGE).exists():
            rebuild_usage(run_dir)
        return existing
    options, counts = allocate(raw, registry)
    plan_id = "rb-" + digest({"run": str(Path(run_dir).resolve()), "config": options, "counts": counts})[:20]
    allocations = {}
    for slot, n in counts.items():
        if n:
            entry = registry.entry_for(slot)
            allocations[slot] = {"allocation_id": f"{plan_id}:{slot}", "assigned_rounds": n,
                                 "unit": entry.round_unit, "validator": entry.round_validator}
            if slot == "kernel":
                allocations[slot]["attempt_limit"] = max(3, 2 * n)
    plan = {"version": 1, "plan_id": plan_id, "config": options, "total_rounds": options["total_rounds"],
            "allocations": allocations, "excluded_domains": {s: "unsupported_or_skipped" for s in ORDER if s not in counts}}
    plan["sha256"] = digest(plan)
    atomic_write_json(Path(run_dir) / PLAN, plan)
    atomic_write_json(Path(run_dir) / USAGE, {"plan_id": plan_id, "completed_rounds": 0,
                     "domains": {s: {"completed_rounds": 0, "quota_status": "pending", "shortfall_reason": None} for s in allocations}})
    return plan


def grant(run_dir, slot):
    plan = read_plan(run_dir)
    if plan is None:
        return None
    allocation = plan["allocations"].get(slot)
    if allocation is None:
        raise ValueError(f"{slot} has no frozen round allocation")
    return {"plan_id": plan["plan_id"], "plan_sha256": plan["sha256"],
            **{k: v for k, v in allocation.items() if k != "validator"}}


def verify_usage(run_dir, brief, result):
    expected = grant(run_dir, brief["domain"])
    if expected is None:
        if "round_usage" in result or "round_budget" in brief["process"]:
            raise ValueError("round usage without a frozen plan")
        return None
    if brief["process"].get("round_budget") != expected or result.get("brief_id") != brief["brief_id"]:
        raise ValueError("round allocation or invocation identity mismatch")
    value = validate_usage(result.get("round_usage"))
    if value["quota_status"] != "fulfilled":
        status, reason = result.get("status"), value["shortfall_reason"]
        if (status == "needs_input" and reason != "needs_input"
                or status == "failed" and reason != "execution_failed"
                or status in {"completed", "partial", "exhausted"} and reason not in {
                    "time_exhausted", "candidates_exhausted", "attempt_limit"}):
            raise ValueError("result status differs from round shortfall reason")
    if (value["allocation_id"], value["assigned_rounds"]) != (expected["allocation_id"], expected["assigned_rounds"]):
        raise ValueError("result allocation mismatch")
    plan = read_plan(run_dir)
    module, name = plan["allocations"][brief["domain"]]["validator"].split(":")
    verified = getattr(importlib.import_module(module), name)(brief, Path(run_dir), value)
    if verified != value:
        raise ValueError("round_usage differs from verified persisted state")
    return value


def refresh_usage(run_dir, brief, *, terminal_reason=None):
    """Rebuild the aggregate from a role's published state, including interrupted calls.

    Protocol adapters accept claimed=None to inspect progress without a final result.
    A missing initial checkpoint leaves the allocation pending; invalid state is visible.
    """
    plan = read_plan(run_dir)
    if plan is None:
        return None
    slot = brief["domain"]
    if brief["process"].get("round_budget") != grant(run_dir, slot):
        raise ValueError("progress brief differs from frozen allocation")
    module, name = plan["allocations"][slot]["validator"].split(":")
    try:
        value = validate_usage(getattr(importlib.import_module(module), name)(brief, Path(run_dir), None))
        expected = grant(run_dir, slot)
        if (value["allocation_id"], value["assigned_rounds"]) != (expected["allocation_id"], expected["assigned_rounds"]):
            raise ValueError("progress adapter returned a different allocation")
    except (ValueError, OSError, KeyError) as exc:
        # Never turn unverifiable state into a claimed completed round.
        value = {"completed_rounds": 0, "quota_status": "unfulfilled" if terminal_reason else "pending",
                 "shortfall_reason": terminal_reason, "verification_error": str(exc)}
    else:
        if value["quota_status"] != "fulfilled":
            value = {**value, "quota_status": "unfulfilled" if terminal_reason else "running",
                     "shortfall_reason": terminal_reason}
    record_usage(run_dir, slot, value)
    return value


def record_usage(run_dir, slot, value):
    plan = read_plan(run_dir)
    path = Path(run_dir) / USAGE
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"plan_id": plan["plan_id"], "domains": {}}
    if data["plan_id"] != plan["plan_id"]:
        raise ValueError("round usage plan mismatch")
    if slot not in plan["allocations"]:
        raise ValueError("round usage for unallocated role")
    data["domains"][slot] = value
    data["completed_rounds"] = sum(v["completed_rounds"] for v in data["domains"].values())
    atomic_write_json(path, data)


def invocation_briefs(run_dir, slot):
    root = Path(run_dir)
    folders = [root / "domains" / slot]
    if slot == "kernel":
        folders.append(root / "kernel")
    briefs = []
    for folder in folders:
        for path in folder.glob("*/handoff_brief.json"):
            brief = json.loads(path.read_text(encoding="utf-8"))
            if brief.get("domain") == slot and brief.get("process", {}).get("round_budget") == grant(root, slot):
                briefs.append(brief)
    if len(briefs) > 1:
        raise ValueError(f"{slot}: one allocation cannot be used by multiple invocations")
    return briefs


def rebuild_usage(run_dir, *, terminal_reason=None):
    """Recover the disposable aggregate from the original handoff workspaces."""
    root = Path(run_dir)
    plan = read_plan(root)
    if plan is None:
        return
    for slot in plan["allocations"]:
        briefs = invocation_briefs(root, slot)
        if briefs:
            refresh_usage(root, briefs[0], terminal_reason=terminal_reason)
        else:
            record_usage(root, slot, {"completed_rounds": 0, "quota_status": "unfulfilled" if terminal_reason else "pending",
                                     "shortfall_reason": terminal_reason})


def finalize_usage(run_dir, stop_reason):
    """Expose every unfulfilled allocation when the workflow closes."""
    reason = "time_exhausted" if stop_reason in {"stop_budget", "budget_exhausted"} else "cancelled" if stop_reason == "stopped" else "execution_failed"
    rebuild_usage(run_dir, terminal_reason=reason)
    plan = read_plan(run_dir)
    if plan is None:
        return
    # Preserve specific verified terminal reasons from structured results.
    root = Path(run_dir)
    for slot in plan["allocations"]:
        for brief in invocation_briefs(root, slot):
            result_path = root / brief["process"]["result_path"]
            if result_path.is_file():
                try:
                    value = verify_usage(root, brief, json.loads(result_path.read_text(encoding="utf-8")))
                except (ValueError, OSError, KeyError):
                    continue
                record_usage(root, slot, value)


def summary(run_dir):
    """Read-only view; missing aggregate can be rebuilt by the workflow collector."""
    plan = read_plan(run_dir)
    if plan is None:
        return None
    path = Path(run_dir) / USAGE
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"domains": {}}
    if data.get("plan_id", plan["plan_id"]) != plan["plan_id"]:
        raise ValueError("round usage plan mismatch")
    domains = {}
    for slot, allocation in plan["allocations"].items():
        value = data.get("domains", {}).get(slot, {})
        domains[slot] = {"assigned_rounds": allocation["assigned_rounds"], "completed_rounds": value.get("completed_rounds", 0),
                         "quota_status": value.get("quota_status", "pending"), "shortfall_reason": value.get("shortfall_reason"),
                         **({"verification_error": value["verification_error"]} if value.get("verification_error") else {})}
    completed = sum(v["completed_rounds"] for v in domains.values())
    return {"total_rounds": plan["total_rounds"], "completed_rounds": completed,
            "fulfilled": completed == plan["total_rounds"], "domains": domains,
            "excluded_domains": plan["excluded_domains"]}


def progress_lines(value):
    if value is None:
        return []
    lines = [f"业务轮次：{value['completed_rounds']}/{value['total_rounds']}；"
             + ("配额已履行" if value["fulfilled"] else "配额尚未履行")]
    for slot, item in value["domains"].items():
        reason = f"；{item['shortfall_reason']}" if item.get("shortfall_reason") else ""
        if item.get("verification_error"):
            reason += f"；状态未核验：{item['verification_error']}"
        lines.append(f"  {slot}: {item['completed_rounds']}/{item['assigned_rounds']} {item['quota_status']}{reason}")
    return lines
