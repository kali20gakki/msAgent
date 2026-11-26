"""Shared observational role progress storage."""

from __future__ import annotations

import copy
import errno
import json
import logging
import os
import tempfile
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)


def now():
    return datetime.now(timezone.utc).isoformat()


class ContractError(ValueError):
    """An input or artifact cannot safely be consumed."""


def read_json(path: Path) -> dict[str, Any]:
    def reject_constant(value: str) -> None:
        raise ContractError(f"non-finite JSON constant: {value}")

    try:
        value = json.loads(path.read_text(encoding="utf-8"), parse_constant=reject_constant)
    except (OSError, ValueError) as exc:
        raise ContractError(f"{path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ContractError(f"{path}: expected a JSON object")
    return value


def sync_directory(path: Path) -> None:
    """Persist directory entries on the Linux filesystems used by Kernel workers."""
    if os.name == "nt":
        return
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
        sync_directory(path.parent)
    finally:
        Path(name).unlink(missing_ok=True)



class ProgressBusy(ContractError):
    """Another process holds the progress lock."""


@contextmanager
def exclusive_lock(path: Path):
    # Keep the lock file in place. The OS releases the lock even on SIGKILL.
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as lock:
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
                raise ProgressBusy(f"another progress operation holds {path.name}") from exc
            raise
        yield


class RoleStateStore:
    """One locked storage implementation for launcher, tools and test processes."""

    stages = ()
    steps = ()
    workflow = ""
    role_id = ""
    # Subclasses opt in when a forward report may implicitly enter its stage.
    implicit_forward_entry = False

    def __init__(self, context, execution_id, *, reader=None, writer=None, locker=None,
                 busy_error=None, error_type=None):
        self._read = reader or read_json
        self._write = writer or atomic_json
        self._lock = locker or exclusive_lock
        self._busy_error = busy_error or ProgressBusy
        self._error_type = error_type or ContractError
        self.context = context
        self.execution_id = execution_id
        self.path = context.writable(context.workspace / "state.json")
        self.lock_path = context.writable(context.workspace / ".role-state.lock")

    @contextmanager
    def locked(self):
        # CLI children and the heartbeat share this lock, not an asyncio lock.
        deadline = time.monotonic() + 5
        while True:
            manager = self._lock(self.lock_path)
            try:
                manager.__enter__()
                break
            except self._busy_error:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(.02)
        try:
            yield
        finally:
            manager.__exit__(None, None, None)

    def initialize(self):
        with self.locked():
            old = self._read(self.path) if self.path.exists() else None
            if old is not None:
                if old.get("schema_version") != "1.0":
                    raise self._error_type("unsupported Role state schema")
                if old.get("brief_id") != self.context.brief["brief_id"] or old.get("run_id") != self.context.brief["run_id"]:
                    raise self._error_type("Role progress belongs to a different frozen invocation")
                self._write(self.context.writable(self.context.workspace / "progress/attempts"
                            / old["execution_id"] / "state.json"), old)
            cycle = self.context.brief["cycle"]
            stamp = now()
            state = {"schema_version": "1.0", "workflow": self.workflow,
                     "run_id": self.context.brief["run_id"], "role_id": self.role_id,
                     "brief_id": self.context.brief["brief_id"], "execution_id": self.execution_id,
                     "parent_execution_id": None,
                     "cycle": {"macro_cycle": cycle["macro_cycle"], "invocation_no": cycle["round"]},
                     "attempt": old["attempt"] + 1 if old else 1, "revision": 0,
                     "execution_status": "starting", "domain_status": None,
                     "started_at": stamp, "updated_at": stamp, "heartbeat_at": stamp,
                     "current_stage": None, "current_step": None, "iteration": None,
                     "candidate_id": None, "best_candidate_id": None, "message": "",
                     "stages": [{"id": name, "status": "pending", "visit": 0} for name in self.stages],
                     "step_progress": None,
                     "finalization": {"cleanup": "pending", "delivery_check": "pending"}, "error": None}
            self._write(self.path, state)
            return state

    def mutate(self, operation, *, heartbeat=False):
        with self.locked():
            state = self._read(self.path)
            if state.get("schema_version") != "1.0" or state.get("execution_id") != self.execution_id:
                raise self._error_type("stale execution or unsupported Role state schema")
            if state["execution_status"] not in {"starting", "running", "finalizing"}:
                raise self._error_type("Role execution is already terminal")
            operation(state)
            state["revision"] += 1
            state["heartbeat_at" if heartbeat else "updated_at"] = now()
            self._write(self.path, state)
            return state

    def report(self, arguments, *, source="model"):
        args = copy.deepcopy(arguments)
        allowed = {"action", "stage", "step", "iteration", "candidate_id", "message", "evidence_refs", "step_progress"}
        if set(args) - allowed or args.get("action") not in {"enter", "update", "complete", "skip", "issue"}:
            raise self._error_type("unsupported progress update")
        if args.get("stage") not in self.stages or args.get("step") not in (*self.steps, None):
            raise self._error_type("unknown progress stage or step")
        if args.get("action") == "skip" and not args.get("message"):
            raise self._error_type("skip requires a reason")
        if "iteration" in args and (type(args["iteration"]) is not int or args["iteration"] < 0):
            raise self._error_type("iteration must be a nonnegative integer")
        count = args.get("step_progress")
        if count is not None:
            if (not isinstance(count, dict) or set(count) != {"completed", "total", "unit"}
                    or type(count["completed"]) is not int or type(count["total"]) is not int
                    or not 0 <= count["completed"] <= count["total"] or count["total"] <= 0
                    or not isinstance(count["unit"], str) or not count["unit"]):
                raise self._error_type("step_progress requires real completed/total counts and a unit")
        refs = args.get("evidence_refs", [])
        if not isinstance(refs, list):
            raise self._error_type("evidence_refs must be an array")
        for ref in refs:
            path = self.context.writable(ref)
            if not path.is_file():
                raise self._error_type(f"progress evidence does not exist: {ref}")

        def _advance(state, row):
            """Move the stage pointer forward, closing earlier running stages."""
            index = self.stages.index(row["id"])
            if self.implicit_forward_entry:
                for earlier in state["stages"][:index]:
                    if earlier["status"] == "running":
                        earlier.update(status="completed", finished_at=now())
            if self.implicit_forward_entry and row["status"] == "pending":
                # The pointer is here and a step completed: the stage is running even
                # though the agent has not declared stage-level completion.
                row["status"] = "running"
            row.update(visit=row["visit"] + 1, started_at=now(), finished_at=None)

        def apply(state):
            row = next(r for r in state["stages"] if r["id"] == args["stage"])
            action = args["action"]
            current = state.get("current_stage")
            if (self.implicit_forward_entry and current in self.stages
                    and self.stages.index(args["stage"]) < self.stages.index(current)):
                raise self._error_type("progress update belongs to a different current stage; stages only move forward")
            if action in {"update", "complete", "skip", "issue"} and state["current_stage"] != args["stage"]:
                current = state.get("current_stage")
                current_index = self.stages.index(current) if current in self.stages else -1
                if self.implicit_forward_entry and self.stages.index(row["id"]) > current_index:
                    # Progress is monotonic: a later stage implicitly enters itself so agents
                    # that only report update/complete still advance the pointer.
                    _advance(state, row)
                    state["current_stage"] = row["id"]
                    state["current_step"] = args.get("step")
                elif action != "skip" or row["status"] != "pending":
                    raise self._error_type(
                        "progress update belongs to a different current stage"
                        f" (current={current or 'none'}, target={args['stage']});"
                        " stages only move forward, or use action=enter"
                    )
            if action == "enter" and (row["status"] != "running" or state["current_stage"] != row["id"]):
                _advance(state, row)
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

    def lifecycle(self, status, *, error=None):
        if status not in {"starting", "running", "finalizing", "completed", "failed", "timed_out", "cancelled", "interrupted"}:
            raise self._error_type("unknown execution status")
        def apply(state):
            state["execution_status"] = status
            state["error"] = error
            if status not in {"starting", "running", "finalizing"}:
                for row in state["stages"]:
                    if row["status"] == "running":
                        row.update(status="interrupted", finished_at=now())
        return self.mutate(apply)

    def safe(self, operation):
        try:
            return operation()
        except (OSError, ValueError, KeyError, TypeError):
            log.exception("Role progress could not be recorded: %s", self.path)
            return None

