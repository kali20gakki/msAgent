"""Frozen workflow allocations and verified role usage, independent of role search loops."""

from __future__ import annotations

import hashlib
import importlib
import json
import logging
from pathlib import Path

from domain_agents.common.round_budget import DEFAULT_WEIGHTS, PROTOCOL, config, validate_usage
from tuner.state.artifacts import atomic_write_json

PLAN = "state/budget-plan.json"
USAGE = "state/budget-usage.json"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def allocate(raw, registry):
    from domain_agents.common.budget import distribute
    roles = registry.slots_in_order()
    return config(raw), distribute(raw, roles, order=roles)


def read_plan(run_dir):
    path = Path(run_dir) / PLAN
    for old_name, new_name in (("state/round-plan.json", PLAN), ("state/round-usage.json", USAGE)):
        old, new = Path(run_dir) / old_name, Path(run_dir) / new_name
        if old.exists():
            if new_name == USAGE and new.exists():
                # A legacy usage cache must not block reading the frozen plan.
                logging.getLogger(__name__).warning("新旧预算用量文件同时存在，沿用 budget-usage.json")
                continue
            if new.exists() and json.loads(old.read_text(encoding="utf-8")) != json.loads(new.read_text(encoding="utf-8")):
                raise ValueError("conflicting old and new budget state")
            old.replace(new)
    if not path.exists():
        return None
    plan = json.loads(path.read_text(encoding="utf-8"))
    signed = {k: v for k, v in plan.items() if k != "sha256"}
    if plan.get("sha256") != digest(signed):
        raise ValueError("round plan checksum mismatch")
    return plan


def ensure_plan(run_dir, raw, registry):
    existing = read_plan(run_dir)
    if existing is None or existing.get("version") == 2:
        from tuner.budget import ensure_plan as unified_plan
        return unified_plan(run_dir, raw, None, registry)
    if existing is not None:
        # Version 1 used a default total of ten and four roles. Keep its signed
        # configuration, even though new tasks have different defaults/semantics.
        original = existing["config"]
        requested = {"total_rounds": raw.get("total_rounds", 10),
                     "weights": raw.get("weights", {}), "exact_rounds": raw.get("exact_rounds", {})}
        if original != requested:
            raise ValueError("round_budget changed after plan freeze")
        # New registry entries never change a frozen allocation; lost capabilities fail closed.
        for slot, allocation in existing["allocations"].items():
            e = registry.entry_for(slot)
            if not e or (e.round_protocol, e.round_unit, e.round_validator) != (PROTOCOL, allocation["unit"], allocation["validator"]):
                raise ValueError(f"{slot}: frozen round capability unavailable")
        if not (Path(run_dir) / USAGE).exists():
            rebuild_usage(run_dir)
        return existing


def grant(run_dir, slot):
    plan = read_plan(run_dir)
    if plan is None:
        return None
    allocation = plan["allocations"].get(slot)
    if plan.get("version") == 2:
        if allocation is None or allocation["skipped"] or not allocation["validator"]:
            return None
        return {"plan_id": plan["plan_id"], "plan_sha256": plan["sha256"],
                **{k: allocation[k] for k in ("allocation_id", "assigned_rounds", "unit", "attempt_limit", "semantics")}}
    if allocation is None:
        raise ValueError(f"{slot} has no frozen round allocation")
    return {"plan_id": plan["plan_id"], "plan_sha256": plan["sha256"],
            **{k: v for k, v in allocation.items() if k != "validator"}}


def verify_usage(run_dir, brief, result):
    expected = grant(run_dir, brief["domain"])
    if expected is None:
        plan = read_plan(run_dir)
        allocation = (plan.get("allocations") or {}).get(brief["domain"]) if plan is not None else None
        if allocation is not None and plan.get("version") == 2 and not allocation.get("skipped"):
            claimed = result.get("round_usage")
            if claimed is not None:
                value = validate_usage(claimed)
                if (value["allocation_id"], value["assigned_rounds"]) != (
                        allocation["allocation_id"], allocation["assigned_rounds"]):
                    raise ValueError("result allocation mismatch")
            record_usage(run_dir, brief["domain"], {"completed_rounds": None, "verified": False})
            return None
        if "round_usage" in result or "round_budget" in brief["process"]:
            # Roles are not allocated business rounds in this run.  A stochastic
            # agent may still include an informational round_usage block; there
            # is no allocation to verify, so ignore it instead of failing collect.
            if brief["process"].get("round_budget") is None:
                return None
            raise ValueError("round usage without a frozen plan")
        return None
    plan = read_plan(run_dir)
    if plan.get("version") == 2:
        from tuner.budget import control
        if brief["process"].get("budget_control") != control(run_dir, brief["domain"]):
            raise ValueError("budget clock differs from the original invocation")
    if brief["process"].get("round_budget") != expected or result.get("brief_id") != brief["brief_id"]:
        raise ValueError("round allocation or invocation identity mismatch")
    value = validate_usage(result.get("round_usage"))
    if value["shortfall_reason"] == "partial_delivery" and not (
            brief.get("domain") == "kernel" and result.get("status") == "partial"):
        raise ValueError("partial_delivery is only valid for a Kernel partial result")
    if expected.get("semantics") == "cap":
        if value["quota_status"] != "finished" or not value["shortfall_reason"]:
            raise ValueError("final cap result requires finished usage and a stop reason")
        reason = value["shortfall_reason"]
        if (result.get("status") == "needs_input" and reason != "needs_input"
                or result.get("status") == "failed" and reason != "execution_failed"):
            raise ValueError("result status differs from budget stop reason")
    if value["quota_status"] not in {"fulfilled", "finished", "running"}:
        status, reason = result.get("status"), value["shortfall_reason"]
        if (status == "needs_input" and reason != "needs_input"
                or status == "failed" and reason != "execution_failed"
                or status in {"completed", "partial", "exhausted"} and reason not in {
                    "time_exhausted", "candidates_exhausted", "attempt_limit"}
                and not (brief.get("domain") == "kernel" and status == "partial" and reason == "partial_delivery")):
            raise ValueError("result status differs from round shortfall reason")
    if (value["allocation_id"], value["assigned_rounds"]) != (expected["allocation_id"], expected["assigned_rounds"]):
        raise ValueError("result allocation mismatch")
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
    if plan.get("version") == 2 and not plan["allocations"][slot]["validator"]:
        record_usage(run_dir, slot, {"completed_rounds": None, "verified": False})
        return None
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
        value = {"completed_rounds": None if plan.get("version") == 2 else 0, "quota_status": "unfulfilled" if terminal_reason else "pending",
                 "shortfall_reason": terminal_reason, "verification_error": str(exc)}
    else:
        if value["quota_status"] != "fulfilled":
            value = {**value, "quota_status": ("finished" if plan.get("version") == 2 else "unfulfilled") if terminal_reason else "running",
                     "shortfall_reason": terminal_reason}
    if plan.get("version") == 2:
        value.update(verified="verification_error" not in value)
        if slot == "kernel" and value["verified"]:
            from domain_agents.kernel.context import KernelContext
            from domain_agents.kernel.round_budget import state
            progress = state(KernelContext.from_brief(brief, Path(run_dir)))
            value.update({k: progress[k] for k in ("active_attempt", "attempts_started", "turns_used")})
        from tuner.budget import record
        record(run_dir, slot, value, ended=terminal_reason is not None, reason=terminal_reason)
    else:
        record_usage(run_dir, slot, value)
    return value


def record_usage(run_dir, slot, value):
    plan = read_plan(run_dir)
    if plan.get("version") == 2:
        from tuner.budget import record
        record(run_dir, slot, value)
        return
    path = Path(run_dir) / USAGE
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"plan_id": plan["plan_id"], "domains": {}}
    if data["plan_id"] != plan["plan_id"]:
        raise ValueError("round usage plan mismatch")
    if slot not in plan["allocations"]:
        raise ValueError("round usage for unallocated role")
    data["domains"][slot] = value
    data["completed_rounds"] = sum(v["completed_rounds"] for v in data["domains"].values())
    atomic_write_json(path, data)


def invocation_identity(brief):
    """出：一次逻辑调用的冻结身份（一份 allocation 只能绑定它）。

    ``process.time_budget``（``elapsed_s`` 随墙钟变化）、``prior_state``、发现式
    ``read_only_paths`` 都是每次装配都会变的运行期账；崩溃重试沿用原轮次和原
    工作区即可，**不能因为整份 brief 不逐字节相等就判成「另一份委托」**。
    """
    process = brief.get("process") or {}
    cycle = brief.get("cycle") or {}
    return (brief.get("brief_id"), brief.get("domain"),
            cycle.get("macro_cycle"), cycle.get("round"),
            process.get("workspace_dir"))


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
    if plan.get("version") == 2:
        from tuner.budget import rebuild
        rebuild(root)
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
    if plan.get("version") == 2:
        from tuner.budget import finish
        finish(run_dir, stop_reason)
        return
    # Preserve specific verified terminal reasons from structured results.
    root = Path(run_dir)
    for slot in plan["allocations"]:
        for brief in invocation_briefs(root, slot):
            result_path = root / brief["process"]["result_path"]
            if result_path.is_file():
                try:
                    value = verify_usage(root, brief, json.loads(result_path.read_text(encoding="utf-8")))
                    if value is not None:
                        record_usage(root, slot, value)
                except (ValueError, OSError, KeyError, TypeError, AttributeError, IndexError, OverflowError):
                    # The per-role collection already reports this discrepancy.
                    continue


def summary(run_dir):
    """Read-only view; missing aggregate can be rebuilt by the workflow collector."""
    plan = read_plan(run_dir)
    if plan is None:
        return None
    if plan.get("version") == 2:
        from tuner.budget import summary as unified_summary
        return unified_summary(run_dir)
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
    if value.get("version") == 2:
        lines = [f"业务轮次：已核验完成 {value['completed_rounds']}；总上限 {value['total_rounds'] if value['total_rounds'] is not None else '不限'}"]
        for slot, item in value["domains"].items():
            count = item.get("completed_rounds")
            clock = f"已耗 {item['used_s']:.0f}s；剩余 {item['remaining_s']:.0f}s" if item['remaining_s'] is not None else f"已耗 {item['used_s']:.0f}s；时间不限"
            state = item.get("status", "pending")
            if item.get("budget_exceeded") and state == "running":
                state = f"预算已到，角色仍在运行；已超出 {item['overrun_s']:.0f}s"
            if item.get("stop_reason"):
                state += f"；{item['stop_reason']}"
            lines.append(f"  {slot}: {count if count is not None else '未核验'}/{item['assigned_rounds'] if item['assigned_rounds'] is not None else '不限'}；{clock}；{state}")
        return lines
    lines = [f"业务轮次：{value['completed_rounds']}/{value['total_rounds']}；"
             + ("配额已履行" if value["fulfilled"] else "配额尚未履行")]
    for slot, item in value["domains"].items():
        reason = f"；{item['shortfall_reason']}" if item.get("shortfall_reason") else ""
        if item.get("verification_error"):
            reason += f"；状态未核验：{item['verification_error']}"
        lines.append(f"  {slot}: {item['completed_rounds']}/{item['assigned_rounds']} {item['quota_status']}{reason}")
    return lines
