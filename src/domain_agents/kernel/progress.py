"""Kernel Role progress snapshots; observational, never a checkpoint or verdict."""

from __future__ import annotations

import asyncio
import copy
import logging
import os
import time
from contextlib import asynccontextmanager, contextmanager, suppress
from datetime import datetime, timezone
from uuid import uuid4

from .contracts import ContractError, atomic_json, read_json
from .lifecycle import KernelBusy, SDKInvocationError, exclusive_lock

log = logging.getLogger(__name__)
STAGES = ("intake", "source_mapping", "baseline", "analysis", "optimization", "e2e_self_test", "delivery")
STEPS = ("plan", "edit", "build", "effective", "align", "accuracy", "performance", "evaluate", "restore",
         "model_start", "model_baseline", "model_profile", "attribution", "integrate", "model_perf")


def now():
    return datetime.now(timezone.utc).isoformat()


class RoleStateStore:
    """One locked storage implementation for launcher, tools and test processes."""

    def __init__(self, context, execution_id):
        self.context = context
        self.execution_id = execution_id
        self.path = context.writable(context.workspace / "state.json")
        self.lock_path = context.writable(context.workspace / ".role-state.lock")

    @contextmanager
    def locked(self):
        # CLI children and the heartbeat share this lock, not an asyncio lock.
        deadline = time.monotonic() + 5
        while True:
            manager = exclusive_lock(self.lock_path)
            try:
                manager.__enter__()
                break
            except KernelBusy:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(.02)
        try:
            yield
        finally:
            manager.__exit__(None, None, None)

    def initialize(self):
        with self.locked():
            old = read_json(self.path) if self.path.exists() else None
            if old is not None:
                if old.get("schema_version") != "1.0":
                    raise ContractError("unsupported Role state schema")
                if old.get("brief_id") != self.context.brief["brief_id"] or old.get("run_id") != self.context.brief["run_id"]:
                    raise ContractError("Role progress belongs to a different frozen invocation")
                atomic_json(self.context.writable(self.context.workspace / "progress/attempts"
                            / old["execution_id"] / "state.json"), old)
            cycle = self.context.brief["cycle"]
            stamp = now()
            state = {"schema_version": "1.0", "workflow": "kernel/v1",
                     "run_id": self.context.brief["run_id"], "role_id": "kernel",
                     "brief_id": self.context.brief["brief_id"], "execution_id": self.execution_id,
                     "parent_execution_id": None,
                     "cycle": {"macro_cycle": cycle["macro_cycle"], "invocation_no": cycle["round"]},
                     "attempt": old["attempt"] + 1 if old else 1, "revision": 0,
                     "execution_status": "starting", "domain_status": None,
                     "started_at": stamp, "updated_at": stamp, "heartbeat_at": stamp,
                     "current_stage": None, "current_step": None, "iteration": None,
                     "candidate_id": None, "best_candidate_id": None, "message": "",
                     "stages": [{"id": name, "status": "pending", "visit": 0} for name in STAGES],
                     "step_progress": None,
                     "finalization": {"cleanup": "pending", "delivery_check": "pending"}, "error": None}
            atomic_json(self.path, state)
            return state

    def mutate(self, operation, *, heartbeat=False):
        with self.locked():
            state = read_json(self.path)
            if state.get("schema_version") != "1.0" or state.get("execution_id") != self.execution_id:
                raise ContractError("stale execution or unsupported Role state schema")
            if state["execution_status"] not in {"starting", "running", "finalizing"}:
                raise ContractError("Role execution is already terminal")
            operation(state)
            state["revision"] += 1
            state["heartbeat_at" if heartbeat else "updated_at"] = now()
            atomic_json(self.path, state)
            return state

    def report(self, arguments, *, source="model"):
        args = copy.deepcopy(arguments)
        allowed = {"action", "stage", "step", "iteration", "candidate_id", "message", "evidence_refs", "step_progress"}
        if set(args) - allowed or args.get("action") not in {"enter", "update", "complete", "skip", "issue"}:
            raise ContractError("unsupported progress update")
        if args.get("stage") not in STAGES or args.get("step") not in (*STEPS, None):
            raise ContractError("unknown progress stage or step")
        if args.get("action") == "skip" and not args.get("message"):
            raise ContractError("skip requires a reason")
        if "iteration" in args and (type(args["iteration"]) is not int or args["iteration"] < 0):
            raise ContractError("iteration must be a nonnegative integer")
        count = args.get("step_progress")
        if count is not None:
            if (not isinstance(count, dict) or set(count) != {"completed", "total", "unit"}
                    or type(count["completed"]) is not int or type(count["total"]) is not int
                    or not 0 <= count["completed"] <= count["total"] or count["total"] <= 0
                    or not isinstance(count["unit"], str) or not count["unit"]):
                raise ContractError("step_progress requires real completed/total counts and a unit")
        refs = args.get("evidence_refs", [])
        if not isinstance(refs, list):
            raise ContractError("evidence_refs must be an array")
        for ref in refs:
            path = self.context.writable(ref)
            if not path.is_file():
                raise ContractError(f"progress evidence does not exist: {ref}")

        def apply(state):
            row = next(r for r in state["stages"] if r["id"] == args["stage"])
            action = args["action"]
            if action in {"update", "complete", "skip", "issue"} and state["current_stage"] != args["stage"]:
                if action != "skip" or row["status"] != "pending":
                    raise ContractError("progress update belongs to a different current stage")
            if action == "enter" and (row["status"] != "running" or state["current_stage"] != row["id"]):
                row.update(visit=row["visit"] + 1, started_at=now(), finished_at=None)
            if action in {"enter", "update"}:
                row["status"] = "running"
            elif action in {"complete", "skip"} and args.get("step") is None:
                row.update(status="completed" if action == "complete" else "skipped", finished_at=now())
            row.update(source=source, verification="observed" if source == "runtime" else "reported")
            if refs:
                row["evidence_refs"] = list(dict.fromkeys(row.get("evidence_refs", []) + refs))
            if "message" in args:
                row["message"] = state["message"] = args["message"]
            state.update(current_stage=args["stage"], current_step=args.get("step"))
            state["step_progress"] = count
            for key in ("iteration", "candidate_id"):
                if key in args:
                    state[key] = args[key]
        return self.mutate(apply)

    def model_account(self, entry=None, verdict=None):
        """Observe validated accounting; model rounds are distinct from local tests."""
        def apply(state):
            row = next(r for r in state["stages"] if r["id"] == "optimization")
            if entry:
                if row["status"] != "running" or state["current_stage"] != "optimization":
                    row.update(visit=row["visit"] + 1, started_at=now(), finished_at=None)
                row.update(status="running", source="runtime", verification="observed")
                state.update(current_stage="optimization",
                             current_step="plan" if entry["state"] == "running" else "evaluate",
                             iteration=entry["attempt"], candidate_id=entry["candidate_id"], step_progress=None)
                refs = [(self.context.evidence / "workflow/operator-attempts.json").relative_to(self.context.workspace).as_posix()]
                if entry.get("trial"):
                    refs.append((self.context.evidence / entry["trial"]).relative_to(self.context.workspace).as_posix())
                row["evidence_refs"] = list(dict.fromkeys(row.get("evidence_refs", []) + refs))
                state["message"] = f"Operator attempt {entry['attempt']}: {entry['state']}"
            if verdict and verdict.get("action") != "blocked":
                number = verdict["best_round"]
                state["best_candidate_id"] = f"model-round-{number:03d}" if number else "baseline"
                row["evidence_refs"] = list(dict.fromkeys(row.get("evidence_refs", []) + [
                    (self.context.evidence / f"workflow/{name}").relative_to(self.context.workspace).as_posix()
                    for name in ("decision.json", "decision-receipt.json")]))
        return self.mutate(apply)

    def lifecycle(self, status, *, error=None):
        if status not in {"starting", "running", "finalizing", "completed", "failed", "timed_out", "cancelled", "interrupted"}:
            raise ContractError("unknown execution status")
        def apply(state):
            state["execution_status"] = status
            state["error"] = error
            if status not in {"starting", "running", "finalizing"}:
                for row in state["stages"]:
                    if row["status"] == "running":
                        row.update(status="interrupted", finished_at=now())
        return self.mutate(apply)

    def tested(self, summary, evidence_ref):
        """Publish only the measured selection, not a model-proposed best."""
        def apply(state):
            stage = "baseline" if summary["label"] == "baseline" else "optimization"
            row = next(r for r in state["stages"] if r["id"] == stage)
            status = ("completed" if summary["ok"] else "failed") if stage == "baseline" else "running"
            row.update(status=status, source="runtime", verification="observed")
            state.update(current_stage=stage, candidate_id=summary["label"], current_step="evaluate")
            if stage == "baseline":
                row["finished_at"] = now()
            row["evidence_refs"] = list(dict.fromkeys(row.get("evidence_refs", []) + [evidence_ref]))
            selection = summary.get("selection", {})
            if selection.get("best_label"):
                state["best_candidate_id"] = selection["best_label"]
            if stage == "optimization":
                state.update(iteration=int(summary["label"].split("-")[-1]), current_step="evaluate")
            state["message"] = summary.get("error") or "Local test completed; see validation evidence"
        return self.mutate(apply)

    def resumed(self, checkpoint):
        """Describe restored evidence without copying the previous attempt's progress."""
        if checkpoint["round"] < 0:
            return
        selection_path = self.context.evidence / "selection.json"
        selection = read_json(selection_path) if checkpoint["plan_ref"] and selection_path.is_file() else None
        account_path = self.context.evidence / "workflow/operator-attempts.json"
        attempts = read_json(account_path)["attempts"] if account_path.is_file() else []
        decision_path = self.context.evidence / "workflow/decision-receipt.json"
        verdict = read_json(decision_path)["verdict"] if decision_path.is_file() else None
        if verdict is not None and verdict != read_json(decision_path.with_name("decision.json")):
            raise ContractError("restored model verdict differs from its receipt")
        def apply(state):
            row = next(r for r in state["stages"] if r["id"] == "optimization")
            row.update(status="running", visit=1, started_at=now(), finished_at=None,
                       source="runtime", verification="observed",
                       evidence_refs=[".kernel-checkpoints/latest.json", checkpoint["evidence"]])
            state.update(current_stage="optimization", current_step="restore",
                         message="Checkpoint restored; confirm the loaded implementation before continuing")
            if selection:
                label = selection["last_label"]
                state.update(candidate_id=label, best_candidate_id=selection["best_label"],
                             iteration=0 if label == "baseline" else int(label.split("-")[-1]))
                row["evidence_refs"].append(selection_path.relative_to(self.context.workspace).as_posix())
            else:
                if verdict and verdict["action"] != "blocked":
                    number = verdict["best_round"]
                    state["best_candidate_id"] = f"model-round-{number:03d}" if number else "baseline"
                    row["evidence_refs"].append(decision_path.relative_to(self.context.workspace).as_posix())
                if attempts:
                    state.update(iteration=attempts[-1]["attempt"], candidate_id=attempts[-1]["candidate_id"])
                    row["evidence_refs"].append(account_path.relative_to(self.context.workspace).as_posix())
        return self.mutate(apply)

    def safe(self, operation):
        try:
            return operation()
        except (OSError, ValueError, KeyError, TypeError):
            log.exception("Role progress could not be recorded: %s", self.path)
            return None


async def _heartbeat(store):
    while True:
        await asyncio.sleep(10)
        store.safe(lambda: store.mutate(lambda state: None, heartbeat=True))


def _delivered(store):
    receipt = read_json(store.context.evidence / "invocation_receipt.json")
    def apply(state):
        state["domain_status"] = receipt["domain_status"]
        state["finalization"]["delivery_check"] = "completed"
        if state["current_stage"] == "delivery":
            row = next(row for row in state["stages"] if row["id"] == "delivery")
            if row["status"] in {"running", "completed"}:
                row.update(status="completed", source="runtime", verification="observed", finished_at=now())
    store.safe(lambda: store.mutate(apply))
    status = {"completed": "completed", "timed_out": "timed_out", "cancelled": "cancelled"}
    store.safe(lambda: store.lifecycle(status.get(receipt["sdk_status"], "interrupted")))


@asynccontextmanager
async def execution_progress(context, execution_id=None):
    store = RoleStateStore(context, execution_id or uuid4().hex)
    context._role_progress = store
    store.safe(store.initialize)
    store.safe(lambda: store.lifecycle("running"))
    heartbeat = asyncio.create_task(_heartbeat(store))
    try:
        yield store
        store.safe(lambda: _delivered(store))
    except BaseException as exc:
        status = "cancelled" if isinstance(exc, (asyncio.CancelledError, KeyboardInterrupt)) else "failed"
        if isinstance(exc, SDKInvocationError):
            status = {"timed_out": "timed_out", "cancelled": "cancelled"}.get(exc.status, "failed")
        elif not isinstance(exc, Exception) and status != "cancelled":
            status = "interrupted"
        error = {"type": type(exc).__name__, "message": str(exc)}
        def failed_check(state):
            if state["finalization"]["delivery_check"] == "running":
                state["finalization"]["delivery_check"] = "failed"
        store.safe(lambda: store.mutate(failed_check))
        store.safe(lambda: store.lifecycle(status, error=error))
        raise
    finally:
        heartbeat.cancel()
        with suppress(asyncio.CancelledError):
            await heartbeat


@contextmanager
def finalizing(store, has_cleanup):
    store.safe(lambda: store.lifecycle("finalizing"))
    store.safe(lambda: store.mutate(lambda state: state["finalization"].update(cleanup="running")))
    outcome = "completed" if has_cleanup else "skipped"
    try:
        yield
    except BaseException:
        outcome = "failed"
        raise
    finally:
        store.safe(lambda: store.mutate(lambda state: state["finalization"].update(cleanup=outcome)))
    store.safe(lambda: store.mutate(lambda state: state["finalization"].update(delivery_check="running")))


def current_store(context):
    """CLI children bind to the attempt published by the owning process shell."""
    from .lifecycle import REPORT_NAME

    if hasattr(context, "_role_progress"):
        return context._role_progress
    report = context.workspace / REPORT_NAME
    path = context.workspace / "state.json"
    if not report.is_file() or not path.is_file():
        return None
    try:
        owner = read_json(report)
        if owner.get("state") != "running":
            return None
        inherited = os.environ.get("TUNER_DOMAIN_REAP_MARK")
        if inherited and inherited != owner["attempt_id"]:
            raise ContractError("progress caller belongs to an earlier execution")
        store = RoleStateStore(context, owner["attempt_id"])
    except (OSError, ValueError, KeyError, TypeError):
        log.exception("Role owner record could not be read: %s", report)
        return None
    context._role_progress = store
    return store


def runtime_step(context, stage, step, *, message="", evidence_refs=None, candidate_id=None):
    store = current_store(context)
    if store:
        args = {"action": "enter", "stage": stage, "step": step, "message": message,
                "evidence_refs": evidence_refs or []}
        if candidate_id:
            args["candidate_id"] = candidate_id
        store.safe(lambda: store.report(args, source="runtime"))


def runtime_account(context, *, entry=None, verdict=None):
    store = current_store(context)
    if store:
        store.safe(lambda: store.model_account(entry, verdict))


def model_service_operation(context, action):
    return model_operation(context, f"Model service {action}")


@contextmanager
def model_operation(context, message, *, mode=None):
    """Observe an explicitly bound operation; completion is not a measurement verdict."""
    store = current_store(context) if context is not None else None
    state = store.safe(lambda: read_json(store.path)) if store else None
    args = None
    if state:
        candidate = state.get("candidate_id")
        stage = "e2e_self_test" if candidate and candidate != "baseline" else "source_mapping"
        step = "integrate" if stage == "e2e_self_test" else "model_start"
        if mode == "perf":
            step = "model_perf" if stage == "e2e_self_test" else "model_baseline"
        elif mode == "pressure":
            stage, step = "source_mapping", "model_profile"
        elif mode == "golden":
            step = "accuracy"
        args = {"action": "enter", "stage": stage, "step": step,
                "message": f"{message} started"}
        store.safe(lambda: store.report(args, source="runtime"))
    outcome = {"ok": True}
    try:
        yield outcome
    except BaseException:
        if args:
            store.safe(lambda: store.report({**args, "action": "issue",
                                            "message": f"{message} failed"}, source="runtime"))
        raise
    else:
        if args:
            store.safe(lambda: store.report({**args, "action": "complete" if outcome["ok"] else "issue",
                                            "message": f"{message} " + ("completed" if outcome["ok"] else "failed")},
                                           source="runtime"))


def tool_registry(store):
    from domain_agents.common.agent_sdk.models import ToolRegistry

    async def handler(args):
        state = store.report(args)
        output = {"revision": state["revision"], "current_stage": state["current_stage"],
                  "current_step": state["current_step"]}
        if store.context.brief["process"].get("budget_control"):
            from .round_budget import state as budget_state
            progress = budget_state(store.context)
            remaining = store.context.remaining(allow_expired=True)
            output["budget"] = {"completed_rounds": progress["completed_rounds"],
                                "max_rounds": progress["assigned_rounds"],
                                "remaining_s": remaining if remaining != float("inf") else None,
                                "instruction": "Run workflow-evaluate before starting another hotspot; stop optimization and summarize when either cap is reached."}
        return output

    registry = ToolRegistry()
    registry.register_tool("report_progress", "Report Kernel semantic progress; never adjudicates results.", {
        "type": "object", "additionalProperties": False, "required": ["action", "stage"],
        "properties": {"action": {"enum": ["enter", "update", "complete", "skip", "issue"]},
                       "stage": {"enum": list(STAGES)}, "step": {"enum": list(STEPS)},
                       "iteration": {"type": "integer", "minimum": 0}, "candidate_id": {"type": "string"},
                       "message": {"type": "string"},
                       "step_progress": {"type": "object", "additionalProperties": False,
                           "required": ["completed", "total", "unit"], "properties": {
                               "completed": {"type": "integer", "minimum": 0},
                               "total": {"type": "integer", "minimum": 1}, "unit": {"type": "string", "minLength": 1}}},
                       "evidence_refs": {"type": "array", "items": {"type": "string"}}}}, handler)
    return registry
