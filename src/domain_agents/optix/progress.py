"""Observational OptiX role progress, backed by native optimizer artifacts."""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import re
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

    def bind_run(self, run_dir):
        path = self.context.writable(run_dir)
        root = self.context.writable(".agent_optimizer/runs")
        if path.parent != root or not path.is_dir():
            raise ContractError("OptiX run must be an existing run under this workspace")
        relative = path.relative_to(self.context.workspace).as_posix()
        def apply(state):
            existing = state.get("optix_run_dir")
            if existing and existing != relative:
                raise ContractError("execution already bound to a different OptiX run")
            state["optix_run_dir"] = relative
        return self.mutate(apply)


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
    async def bind(args):
        try:
            state = store.bind_run(args["run_dir"])
        except Exception as exc:
            log.warning("bind_optix_run rejected: %s", exc)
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
    registry.register_tool("bind_optix_run", "Bind the current OptiX run directory for observation.", {
        "type": "object", "additionalProperties": False, "required": ["run_dir"],
        "properties": {"run_dir": {"type": "string"}},
    }, bind)
    return registry


def _read(path):
    try:
        if path.is_symlink() or path.stat().st_size > 4 * 1024 * 1024:
            return None
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else None
    except (OSError, ValueError):
        return None


def observe(run_dir):
    """Return the latest numbered native snapshot, explicitly marked as last observed."""
    run_dir = Path(run_dir)
    rounds = []
    for path in run_dir.glob("progress.round-*.json"):
        match = re.fullmatch(r"progress\.round-(\d+)\.json", path.name)
        if match:
            value = _read(path)
            if value and value.get("round") == int(match.group(1)):
                rounds.append((int(match.group(1)), value))
    baseline = run_dir / "baseline.json"
    baseline_data = _read(baseline)
    result = {"source": "runtime", "verification": "observed",
              "baseline_available": bool(baseline_data and isinstance(baseline_data.get("performance"), dict))}
    best = _read(run_dir / "best_result.json")
    if best:
        result["best_candidate_id"] = best.get("candidate_id")
    summary = _read(run_dir / "pd_search_summary.json")
    if summary and isinstance(summary.get("verification"), dict):
        result["verification_status"] = summary["verification"].get("status")
    if rounds:
        number, progress = max(rounds, key=lambda item: item[0])
        trials = progress.get("trials") or []
        candidates = [t for t in trials if isinstance(t, dict) and t.get("candidate_id")]
        candidate = next((t for t in candidates if t.get("status") == "running"), None)
        if candidate is None:
            candidate = next((t for t in reversed(candidates) if t.get("status") != "pending"), {})
        purpose, attempt = None, -1
        for path in run_dir.glob(f"execution.round-{number}*.json"):
            entry = _read(path)
            if (entry and entry.get("round") == number and entry.get("candidate_id") == candidate.get("candidate_id")
                    and isinstance(entry.get("attempt"), int) and entry["attempt"] > attempt):
                purpose, attempt = entry.get("purpose"), entry["attempt"]
        raw_performance = candidate.get("performance")
        performance = {}
        if isinstance(raw_performance, dict):
            for name in ("generate_speed", "time_to_first_token", "time_per_output_token", "success_rate", "throughput"):
                value = raw_performance.get(name)
                if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
                    performance[name] = value
        result["last_round"] = {
            "round": number, "status": progress.get("status"), "step": progress.get("stage"),
            "candidate_id": candidate.get("candidate_id"), "candidate_status": candidate.get("status"),
            "purpose": purpose, "updated_at": (progress.get("timestamps") or {}).get("updated"),
            "purpose_source": "prepared" if purpose else None,
            "performance": performance,
            "slo_violated": candidate.get("slo_violated") if isinstance(candidate.get("slo_violated"), bool) else None,
            "completed": progress.get("completed"), "total": progress.get("total"),
            "evidence_ref": f"progress.round-{number}.json",
        }
        proposed = _read(run_dir / f"candidates.round-{number}.json") or {}
        for item in proposed.get("candidates") or []:
            if isinstance(item, dict) and item.get("candidate_id") == candidate.get("candidate_id"):
                params = item.get("params")
                if isinstance(params, dict):
                    result["last_round"]["parameter_names"] = sorted(str(key) for key in params)
                break
        completed = _read(run_dir / f"results.round-{number}.json") or {}
        for item in completed.get("trials") or []:
            if isinstance(item, dict) and item.get("candidate_id") == candidate.get("candidate_id"):
                metadata = item.get("metadata") or {}
                proposal = metadata.get("deployment_proposal") if isinstance(metadata, dict) else {}
                if isinstance(proposal, dict) and proposal.get("purpose"):
                    result["last_round"]["purpose"] = proposal["purpose"]
                    result["last_round"]["purpose_source"] = "result"
                if item.get("error"):
                    result["last_round"]["error"] = f"候选失败，详情见 results.round-{number}.json"
                result["last_round"]["result_ref"] = f"results.round-{number}.json"
                break
    return result


async def watch(store, interval=2):
    last = None
    while True:
        try:
            state = store.safe(lambda: read_json(store.path))
            if state and state.get("optix_run_dir"):
                run_dir = store.context.writable(state["optix_run_dir"])
                observed = observe(run_dir)
                if observed != last:
                    store.safe(lambda: store.mutate(lambda doc: doc.update(optix_observation=observed)))
                    last = observed
        except Exception:
            log.exception("Unable to observe OptiX progress")
        await asyncio.sleep(interval)
