"""Kernel Role progress snapshots; observational, never a checkpoint or verdict.

状态机架构下本件为被动投影器：stage/iteration 面由 state_machine.engine 在每次
状态迁移时刷新 state.json，本件只负责尝试级生命周期（initialize/heartbeat/
finalizing）与 model_service 工具链的小型观察钩子。
"""

from __future__ import annotations

import asyncio
import logging
import os
from contextlib import asynccontextmanager, contextmanager, suppress
from datetime import datetime, timezone
from uuid import uuid4

from domain_agents.common.role_progress import RoleStateStore as SharedRoleStateStore

from .contracts import ContractError, atomic_json, read_json
from .lifecycle import KernelBusy, SDKInvocationError, exclusive_lock

log = logging.getLogger(__name__)
STAGES = ("intake", "source_mapping", "baseline", "analysis", "optimization", "e2e_self_test", "delivery")
STEPS = ("plan", "edit", "build", "effective", "align", "accuracy", "performance", "evaluate", "restore",
         "model_start", "model_baseline", "model_profile", "attribution", "integrate", "model_perf")


def now():
    return datetime.now(timezone.utc).isoformat()


class RoleStateStore(SharedRoleStateStore):
    """Kernel-specific progress data backed by the shared role store."""

    stages = STAGES
    steps = STEPS
    workflow = "kernel/v1"
    role_id = "kernel"

    def __init__(self, context, execution_id):
        super().__init__(context, execution_id, reader=read_json, writer=atomic_json,
                         locker=exclusive_lock, busy_error=KernelBusy, error_type=ContractError)


async def _heartbeat(store):
    while True:
        await asyncio.sleep(10)
        store.safe(lambda: store.mutate(lambda state: None, heartbeat=True))


def _delivered(store):
    # 状态机 deliver 提交时 engine 已写 invocation_receipt.json（无 sdk_status）；
    # max_turns 兜底路径由 launcher 写（带 sdk_status）。两者都宽松读取。
    try:
        receipt = read_json(store.context.evidence / "invocation_receipt.json")
    except ContractError:
        receipt = {}
    def apply(state):
        state["domain_status"] = receipt.get("domain_status")
        state["finalization"]["delivery_check"] = "completed"
        if state["current_stage"] == "delivery":
            row = next(row for row in state["stages"] if row["id"] == "delivery")
            if row["status"] in {"running", "completed"}:
                row.update(status="completed", source="runtime", verification="observed", finished_at=now())
    store.safe(lambda: store.mutate(apply))
    status = {"completed": "completed", "timed_out": "timed_out", "cancelled": "cancelled"}
    store.safe(lambda: store.lifecycle(status.get(receipt.get("sdk_status", "completed"), "interrupted")))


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
