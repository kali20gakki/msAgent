"""Observational OptiX role progress, backed by Tuner trial records."""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
from pathlib import Path

from domain_agents.common.role_progress import ContractError, RoleStateStore, read_json
from domain_agents.common.agent_sdk.models import ToolRegistry

log = logging.getLogger(__name__)
STAGES = ("preparation", "baseline", "search", "verification", "delivery")
STEPS = ("analysis", "candidate", "execute", "evaluate", "cleanup")


class _Context:
    def __init__(self, brief, workspace):
        self.brief, self.workspace = brief, Path(workspace).resolve()

    def writable(self, path):
        path = Path(path)
        path = (path if path.is_absolute() else self.workspace / path).resolve()
        if not path.is_relative_to(self.workspace):
            raise ContractError("progress path escapes workspace")
        return path


class OptixStateStore(RoleStateStore):
    stages, steps = STAGES, STEPS
    workflow, role_id = "optix/v1", "hyperparam"
    # The OptiX agent reports update/complete without an explicit enter; let a
    # forward report advance the pointer. Kernel keeps the strict contract.
    implicit_forward_entry = True

def create_store(brief, workspace, invocation_id):
    execution_id = hashlib.sha256(invocation_id.encode()).hexdigest()[:24]
    return OptixStateStore(_Context(brief, workspace), execution_id)


def tool_registry(store):
    registry = ToolRegistry()
    async def report(args):
        try:
            state = store.report(args)
        except Exception as exc:
            # Surface the reason: a silent recorded=False cannot be self-corrected by the agent.
            log.warning("report_progress rejected: %s", exc)
            return {"recorded": False, "error": f"{type(exc).__name__}: {exc}"}
        return {"recorded": True, "revision": state.get("revision") if state else None}
    registry.register_tool("report_progress", "Report semantic OptiX progress; not a verdict. "
                          "Stages advance monotonically; reporting a later stage implicitly enters it.", {
        "type": "object", "additionalProperties": False, "required": ["action", "stage"],
        "properties": {
            "action": {"enum": ["enter", "update", "complete", "skip", "issue"]},
            "stage": {"enum": list(STAGES)}, "step": {"enum": list(STEPS)},
            "iteration": {"type": "integer", "minimum": 0}, "candidate_id": {"type": "string"},
            "message": {"type": "string"}, "evidence_refs": {"type": "array", "items": {"type": "string"}},
        },
    }, report)
    return registry


def _read(path):
    try:
        if path.is_symlink() or path.stat().st_size > 4 * 1024 * 1024:
            return None
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else None
    except (OSError, ValueError):
        return None


def observe(output):
    """Summarize the newest trial from the Tuner-backed executor."""
    output = Path(output)
    rows = []
    for path in output.glob("*/trial.json"):
        if path.parent.is_symlink():
            continue
        value = _read(path)
        if value and value.get("id") == path.parent.name:
            try:
                rows.append((path.stat().st_mtime_ns, path, value))
            except OSError:
                continue
    if not rows:
        return None
    _, path, latest = max(rows, key=lambda item: (item[0], str(item[1])))
    search = [row for _, _, row in rows if row.get("phase") == "search" and row.get("started")]
    observations = {
        "source": "runtime",
        "verification": "observed",
        "baseline_available": any(row.get("phase") == "baseline" and row.get("status") == "measured"
                                  for _, _, row in rows),
        "last_round": {
            "round": len(search),
            "status": latest.get("status"),
            "candidate_id": latest["id"],
            "candidate_status": latest.get("status"),
            "purpose": latest.get("phase"),
            "slo_violated": not latest["meets_slo"] if isinstance(latest.get("meets_slo"), bool) else None,
            "evidence_ref": path.relative_to(output.parent).as_posix(),
        },
    }
    throughput = (latest.get("metrics") or {}).get("throughput_median")
    if isinstance(throughput, (int, float)) and math.isfinite(throughput):
        performance = {"generate_speed": throughput}
        for key, field in (("ttft_median_ms", "time_to_first_token"), ("tpot_median_ms", "time_per_output_token")):
            value = latest["metrics"].get("latency", {}).get(key)
            if isinstance(value, (int, float)) and math.isfinite(value):
                performance[field] = value / 1000
        observations["last_round"]["performance"] = performance
    return observations


async def watch(store, interval=2):
    last = None
    while True:
        try:
            output = store.context.writable("trials")
            state = store.safe(lambda: read_json(store.path))
            observed = observe(output) if state else None
            if observed and observed != last:
                store.safe(lambda: store.mutate(lambda doc: doc.update(optix_observation=observed)))
                last = observed
        except Exception:
            log.exception("Unable to observe OptiX progress")
        await asyncio.sleep(interval)
