"""Frozen workflow budgets and observational usage; never terminates a role."""

from __future__ import annotations

import importlib
import json
import time
from datetime import datetime
from pathlib import Path

from domain_agents.common.budget import (
    CLOSING_RESERVE_S, MEASUREMENT_RESERVE_S, ORDER, distribute, options,
)
from domain_agents.common.round_budget import PROTOCOL
from tuner.state.artifacts import atomic_write_json

PLAN = "state/budget-plan.json"
USAGE = "state/budget-usage.json"


class BudgetInsufficient(ValueError):
    """Configured fixed budgets cannot fit; preserve baseline and report the gap."""


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _started(root):
    # The run DB is the authority for preparation time, including a resumed run.
    import sqlite3
    path = Path(root) / "state/coordinator.db"
    if not path.exists():
        return time.time()
    with sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True) as connection:
        row = connection.execute("SELECT created_at FROM runs LIMIT 1").fetchone()
    return datetime.fromisoformat(row[0]).timestamp() if row else time.time()


def ensure_plan(root, rounds, clock, registry, *, started_epoch=None, now=None):
    from tuner.round_budget import digest, read_plan
    root = Path(root)
    now = time.time() if now is None else now
    cfg = {"rounds": options(rounds or {}), "time": options(clock or {}, time=True)}
    existing = read_plan(root)
    if existing:
        if existing.get("version") != 2:
            return existing
        if existing["config"] != cfg:
            raise ValueError("budget configuration changed after plan freeze")
        for role, allocation in existing["allocations"].items():
            entry = registry.entry_for(role)
            if role not in registry.slots_in_order() or entry is None or allocation["validator"] and (
                    entry.round_protocol, entry.round_unit, entry.round_validator) != (
                    PROTOCOL, allocation["unit"], allocation["validator"]):
                raise ValueError(f"{role}: frozen budget capability unavailable")
        if not (root / USAGE).exists():
            rebuild(root)
        return existing
    roles = registry.slots_in_order()
    explicit = set().union(*(set(c[k]) for c in cfg.values() for k in c if k in {"weights", "exact_rounds", "exact_minutes"}))
    if explicit - set(roles):
        raise ValueError(f"explicit allocation for unavailable/skipped role: {sorted(explicit - set(roles))}")
    # A zero explicit allocation skips the role in both dimensions.
    explicit_zero = {s for s, n in cfg["rounds"]["exact_rounds"].items() if n == 0}
    explicit_zero |= {s for s, n in cfg["time"]["exact_minutes"].items() if n == 0}
    explicit_zero |= {s for c in cfg.values() for s, n in c["weights"].items() if n == 0}
    for s in explicit_zero:
        other = cfg["time"]["exact_minutes"].get(s, 0) or cfg["rounds"]["exact_rounds"].get(s, 0)
        if other or cfg["rounds"]["weights"].get(s, 0) or cfg["time"]["weights"].get(s, 0):
            raise ValueError(f"{s}: conflicting zero and positive allocations")
    # Zero weights/exact values skip a role; normalize both pools over the rest.
    active = tuple(s for s in roles if s not in explicit_zero)
    def without_zero(raw, exact):
        return {**raw, exact: {s: n for s, n in raw.get(exact, {}).items() if s not in explicit_zero},
                "weights": {s: n for s, n in raw.get("weights", {}).items() if s not in explicit_zero}}
    counts = distribute(without_zero(rounds or {}, "exact_rounds"), active, order=roles)
    # Integer rounding can also assign zero business rounds; no role invocation.
    zero_rounds = {s for s, n in counts.items() if n == 0}
    if any(cfg["time"]["exact_minutes"].get(s, 0) > 0 for s in zero_rounds):
        raise ValueError("positive fixed time conflicts with zero allocated business rounds")
    active = tuple(s for s in active if s not in zero_rounds)
    total = cfg["time"]["total_minutes"]
    started = started_epoch if started_epoch is not None else _started(root)
    elapsed = max(0, now - started)
    pool = int(total * 60 - elapsed - MEASUREMENT_RESERVE_S - CLOSING_RESERVE_S) if total is not None else None
    if pool is not None and pool < 0:
        raise BudgetInsufficient(
            f"budget_insufficient: total={total * 60}s elapsed={elapsed:.0f}s "
            f"measurement={MEASUREMENT_RESERVE_S}s closing={CLOSING_RESERVE_S}s available={pool}s")
    explicit_zero |= zero_rounds
    clock_raw = without_zero(clock or {}, "exact_minutes")
    try:
        durations = distribute(clock_raw, active, time=True, pool=pool, order=roles)
    except ValueError as exc:
        raise BudgetInsufficient(str(exc)) from exc
    plan_id = "budget-" + digest({"root": str(root.resolve()), "config": cfg, "started": started})[:20]
    allocations = {}
    for role in roles:
        entry = registry.entry_for(role)
        supported = bool(entry.round_protocol == PROTOCOL and entry.round_validator and entry.round_unit)
        allocations[role] = {
            "allocation_id": f"{plan_id}:{role}", "assigned_rounds": counts.get(role, 0),
            "max_s": durations.get(role, 0), "unit": entry.round_unit if supported else f"{role}/unverified",
            "validator": entry.round_validator if supported else None,
            "semantics": "cap", "attempt_limit": None,
            "skipped": role in explicit_zero or counts.get(role) == 0 or durations.get(role) == 0,
        }
    plan = {"version": 2, "plan_id": plan_id, "config": cfg,
            "total_rounds": cfg["rounds"]["total_rounds"], "allocations": allocations,
            "excluded_domains": {s: "unavailable_or_skipped" for s in ORDER if s not in roles} | {"serving": "not_planned"},
            "time": {"total_s": total * 60 if total is not None else None,
                     "started_epoch": started, "allocation_frozen_epoch": now,
                     "deadline_epoch": started + total * 60 if total is not None else None,
                     "measurement_reserve_s": MEASUREMENT_RESERVE_S, "closing_reserve_s": CLOSING_RESERVE_S,
                     "role_pool_s": pool}}
    plan["sha256"] = digest(plan)
    atomic_write_json(root / PLAN, plan)
    rebuild(root)
    return plan


def control(root, role, *, start=False, now=None):
    """The first role start fixes its clock; retries never grant another window."""
    from tuner.round_budget import read_plan
    plan = read_plan(root)
    if not plan or plan["version"] != 2 or role not in plan["allocations"]:
        return None
    allocation = plan["allocations"][role]
    path = Path(root) / USAGE
    if not path.exists():
        rebuild(root)
    data = _read(path)
    if data.get("plan_id") != plan["plan_id"]:
        raise ValueError("budget usage plan mismatch")
    if start:
        data.pop("ended_epoch", None)
        data.pop("workflow_stop_reason", None)
    value = data["domains"][role]
    if start:
        # A retry is the same logical invocation again: the previous attempt's
        # terminal reason must not keep describing a role that is running now.
        value.pop("stop_reason", None)
    if start and value.get("started_epoch") is None:
        now = time.time() if now is None else now
        deadlines = []
        if allocation["max_s"] is not None:
            deadlines.append(now + allocation["max_s"])
        if plan["time"]["deadline_epoch"] is not None:
            deadlines.append(plan["time"]["deadline_epoch"] - MEASUREMENT_RESERVE_S - CLOSING_RESERVE_S)
        value.update(started_epoch=now, deadline_epoch=min(deadlines) if deadlines else None, status="running")
        atomic_write_json(path, data)
    elif start:
        value.update(status="running")
        value.pop("ended_epoch", None)
        atomic_write_json(path, data)
    return {"version": 2, "plan_id": plan["plan_id"], "allocation_id": allocation["allocation_id"],
            "max_rounds": allocation["assigned_rounds"], "max_s": allocation["max_s"],
            "started_epoch": value.get("started_epoch"), "deadline_epoch": value.get("deadline_epoch")}


def record(root, role, usage=None, *, ended=False, reason=None):
    from tuner.round_budget import read_plan
    plan = read_plan(root)
    path = Path(root) / USAGE
    data = _read(path) if path.exists() else {"version": 2, "plan_id": plan["plan_id"], "domains": {}}
    if data["plan_id"] != plan["plan_id"]:
        raise ValueError("budget usage plan mismatch")
    if role not in plan["allocations"]:
        raise ValueError("budget usage for unallocated role")
    previous = data["domains"].get(role, {})
    value = {**previous, **(usage or {})}
    if ended:
        value.update(ended_epoch=previous.get("ended_epoch") or time.time(), status="finished", stop_reason=reason)
    data["domains"][role] = value
    known = [v.get("completed_rounds") for v in data["domains"].values()]
    data["completed_rounds"] = sum(n for n in known if n is not None)
    data["all_rounds_verified"] = all(n is not None for n in known)
    data["updated_epoch"] = time.time()
    atomic_write_json(path, data)


def finish(root, reason):
    """Freeze task elapsed time only after its roles have actually returned."""
    path = Path(root) / USAGE
    if not path.exists():
        rebuild(root)
    data = _read(path)
    if any(v.get("status") == "running" for v in data["domains"].values()):
        return
    data.update(ended_epoch=data.get("ended_epoch") or time.time(), workflow_stop_reason=reason)
    atomic_write_json(path, data)


def rebuild(root):
    from tuner.round_budget import read_plan
    plan = read_plan(root)
    path = Path(root) / USAGE
    if path.exists():
        return
    domains = {}
    for role, allocation in plan["allocations"].items():
        domains[role] = {"completed_rounds": None, "verified": False, "status": "skipped" if allocation["skipped"] else "pending"}
        folders = [Path(root) / "domains" / role, Path(root) / "kernel"] if role == "kernel" else [Path(root) / "domains" / role]
        seen = False
        for folder in folders:
            for brief_path in folder.glob("*/handoff_brief.json"):
                brief = _read(brief_path)
                budget = brief.get("process", {}).get("budget_control")
                if not budget or budget["allocation_id"] != allocation["allocation_id"]:
                    continue
                if seen:
                    raise ValueError(f"{role}: one allocation cannot belong to multiple invocations")
                seen = True
                domains[role].update(started_epoch=budget["started_epoch"], deadline_epoch=budget["deadline_epoch"], status="running")
                result = Path(root) / brief["process"]["result_path"]
                spawn = _read(brief_path.parent / "spawn.json") if (brief_path.parent / "spawn.json").exists() else {}
                from tuner.executors.domain import _pid_alive
                alive = bool(spawn.get("pid") and _pid_alive(spawn["pid"]))
                if result.exists() and not alive:
                    domains[role].update(ended_epoch=result.stat().st_mtime, status="finished")
                if allocation["validator"]:
                    module, name = allocation["validator"].split(":")
                    try:
                        claimed = _read(result).get("round_usage") if result.exists() and not alive else None
                        usage = getattr(importlib.import_module(module), name)(brief, Path(root), claimed)
                    except (ValueError, OSError, KeyError) as exc:
                        domains[role]["verification_error"] = str(exc)
                    else:
                        domains[role].update(usage, verified=True)
    atomic_write_json(path, {"version": 2, "plan_id": plan["plan_id"], "domains": domains})


def summary(root):
    from tuner.round_budget import read_plan
    plan = read_plan(root)
    if not plan or plan["version"] != 2:
        return None
    data = _read(Path(root) / USAGE) if (Path(root) / USAGE).exists() else {"domains": {}}
    if data.get("plan_id", plan["plan_id"]) != plan["plan_id"]:
        raise ValueError("budget usage plan mismatch")
    now = time.time()
    task_end = data.get("ended_epoch") or now
    domains = {}
    for role, allocation in plan["allocations"].items():
        value = data["domains"].get(role, {})
        started, deadline = value.get("started_epoch"), value.get("deadline_epoch")
        end = value.get("ended_epoch") or now
        domains[role] = {**value, "assigned_rounds": allocation["assigned_rounds"], "max_s": allocation["max_s"],
                         "used_s": max(0, end - started) if started is not None else 0,
                         "remaining_s": max(0, deadline - end) if deadline is not None else None,
                         "overrun_s": max(0, end - deadline) if deadline is not None else 0,
                         "budget_exceeded": deadline is not None and end >= deadline}
    total = plan["time"]["total_s"]
    return {"version": 2, "total_rounds": plan["total_rounds"],
            "completed_rounds": sum(v.get("completed_rounds") or 0 for v in domains.values()),
            "fulfilled": False, "domains": domains, "excluded_domains": plan["excluded_domains"],
            "time": {**plan["time"], "ended_epoch": data.get("ended_epoch"),
                     "elapsed_s": max(0, task_end - plan["time"]["started_epoch"]),
                     "remaining_s": max(0, plan["time"]["deadline_epoch"] - task_end) if total is not None else None}}
