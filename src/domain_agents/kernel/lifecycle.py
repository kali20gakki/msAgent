"""Kernel CLI attempt state and the post-exit interface for the owning workflow."""

from __future__ import annotations

import asyncio
import errno
import logging
import os
import re
import signal
import sys
import uuid
from contextlib import contextmanager
from pathlib import Path

from .context import KernelContext, digest
from .contracts import ContractError, atomic_json, read_json

REPORT_NAME = "kernel_exit.json"
DELIVERY_RECEIPT = "workflow/launcher-delivery.json"


class SDKInvocationError(ContractError):
    def __init__(self, status, error):
        self.status = status
        self.error = error or {}
        super().__init__(f"SDK invocation did not complete: {status}; {error}")


class KernelBusy(ContractError):
    """Another task owns this workspace lock."""


class _Stopped(BaseException):
    def __init__(self, signum):
        self.signum = signum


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
                raise KernelBusy(f"another kernel operation holds {path.name}") from exc
            raise
        yield


@contextmanager
def _stop_signals():
    received = []

    def stop(signum, frame):
        received.append(signum)
        raise _Stopped(signum)

    previous = {}
    try:
        for signum in (signal.SIGINT, signal.SIGTERM):
            previous[signum] = signal.signal(signum, stop)
        yield received
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def _report(brief, pid, attempt_id):
    return {
        "version": 1, "domain": "kernel", "run_id": brief.get("run_id"),
        "brief_id": brief.get("brief_id"), "brief_sha256": digest(brief),
        "attempt_id": attempt_id, "pid": pid,
        "state": "running", "reason": None, "message": "", "exit_code": None,
        "signal": None, "last_completed_round": None,
    }


def _round(context, report):
    from .state_machine.engine import published_round

    try:
        report["last_completed_round"] = published_round(context.workspace)
    except (OSError, ValueError, KeyError) as exc:
        # State-chain damage must not hide the cause of death.
        report["checkpoint_error"] = str(exc)


def _signal_failure(report, signum):
    try:
        name = signal.Signals(signum).name
    except ValueError:
        name = str(signum)
    reason = "interrupted" if signum == signal.SIGINT else "signal"
    report.update(state="failed", reason=reason, message=f"kernel received {name}",
                  signal=name, exit_code=128 + signum)


_OOM_ERROR = re.compile(
    r"\b(?:MemoryError|OutOfMemoryError)\b|\b(?:CUDA|NPU|HIP|MPS) out of memory\b",
    re.IGNORECASE,
)


def _exception_failure(report, exc):
    if isinstance(exc, _Stopped):
        _signal_failure(report, exc.signum)
        return
    if isinstance(exc, KeyboardInterrupt):
        _signal_failure(report, signal.SIGINT)
        return
    message = f"{type(exc).__name__}: {exc}"
    reason = "exception"
    if isinstance(exc, asyncio.CancelledError):
        reason = "cancelled"
    elif isinstance(exc, SDKInvocationError):
        reason = {"cancelled": "cancelled", "timed_out": "timeout"}.get(exc.status, "sdk_error")
        report["sdk_status"] = exc.status
        report["sdk_code"] = exc.error.get("code")
    if (isinstance(exc, MemoryError) or isinstance(exc, OSError) and exc.errno == errno.ENOMEM
            or _OOM_ERROR.search(message)):
        reason = "oom"
    report.update(state="failed", reason=reason, message=message[:4096], exit_code=1)


def _has_state_chain(workspace):
    from .state_machine.engine import state_chain_exists
    return state_chain_exists(workspace)


def _validate_attempt(context, *, resume):
    """states/ 状态链的存在性门禁（原 checkpoints.validate_attempt 的等价判定）。"""
    if not resume:
        if _has_state_chain(context.workspace):
            raise ContractError("kernel state chain already exists; resume the original brief with --resume")
        session = context.workspace / ".kernel-local-session.json"
        if session.exists() and read_json(session).get("brief_sha256") != digest(context.brief):
            raise ContractError("workspace already belongs to a different brief")
    elif not _has_state_chain(context.workspace):
        raise ContractError("no kernel state chain for this brief; start a fresh attempt")
    elif (context.evidence / DELIVERY_RECEIPT).exists():
        raise ContractError("kernel already delivered a final invocation receipt")
    elif (context.evidence / "invocation_receipt.json").exists():
        receipt = read_json(context.evidence / "invocation_receipt.json")
        # A state-machine deliver receipt is written before the launcher finishes.
        # Keep legacy final receipts and host fallback receipts terminal.
        if (receipt.get("state") != "deliver" or "result_sha256" in receipt
                or "sdk_status" in receipt):
            raise ContractError("kernel already delivered a final invocation receipt")


def _resume_mode(context, resume, path):
    try:
        _validate_attempt(context, resume=resume)
    except ContractError:
        # The entry can die between publishing "running" and creating the first
        # state. Only that same frozen invocation may restart from zero.
        if (not resume or not path.is_file() or context.result_path.exists()
                or (context.evidence / "invocation_receipt.json").exists()):
            raise
        previous = read_json(path)
        if (previous.get("brief_sha256") != digest(context.brief)
                or previous.get("state") not in {"running", "failed"}):
            raise
        _validate_attempt(context, resume=False)
        # start() records the session before the first manifest is published.
        # Legacy invocations renew their lease. Quota invocations keep the original
        # deadline, including an interruption before initial checkpoint publication.
        if (context.workspace / ".kernel-local-session.json").exists():
            context.start(renew=context.brief["process"].get("round_budget") is None)
        return False
    return resume


def run_attempt(context, invoke, *, resume):
    """Own the workspace until the final status and any committed round are visible."""
    from tuner.executors.domain import ENV_REAP_MARK

    path = context.writable(context.workspace / REPORT_NAME)
    with exclusive_lock(context.writable(context.workspace / ".kernel-attempt.lock")):
        from .runtime_install import recover_install
        previous = read_json(path) if path.is_file() else {}
        recovered = recover_install(context, attempt_id=previous.get("attempt_id"))
        if recovered is not None:
            previous.update(state="succeeded", reason=None, message="", exit_code=0)
            atomic_json(path, previous)
            return 0
        report = _report(context.brief, os.getpid(), os.environ.get(ENV_REAP_MARK) or uuid.uuid4().hex)
        try:
            resume = _resume_mode(context, resume, path)
        except ContractError as exc:
            if not resume:
                # A fresh attempt rejected because the workspace already holds
                # state is a stray spawn, not this workspace's history: leave
                # the previous attempt's terminal record exactly as it is.
                raise
            # A resumed attempt owns this workspace, so its pre-flight state
            # gate (corrupt checkpoint, receipt already delivered) must record
            # its own death too. It used to raise past the process shell: one
            # stderr line, no terminal record, and the workflow could only read
            # process_lost with the real cause buried in the log.
            report.update(state="failed", reason="invalid_state",
                          message=f"{type(exc).__name__}: {exc}"[:4096], exit_code=1)
            atomic_json(path, report)
            print(f"kernel-agent-entry: {report['message']}", file=sys.stderr)
            return report["exit_code"]
        with _stop_signals() as received:
            try:
                atomic_json(path, report)
                invoke(resume)
                report.update(state="succeeded", exit_code=0)
            except (Exception, KeyboardInterrupt, asyncio.CancelledError, _Stopped) as exc:
                _exception_failure(report, exc)
            if received:
                _signal_failure(report, received[0])
            if report["state"] == "failed" and _delivery_committed(context, report["attempt_id"]):
                report.update(state="succeeded", reason=None, message="", signal=None,
                              observed_returncode=report["exit_code"], exit_code=0)
            _round(context, report)
            atomic_json(path, report)
        if report["state"] == "failed":
            print(f"kernel-agent-entry: {report['message']}", file=sys.stderr)
        return report["exit_code"]


def _zombie_returncode(pid):
    """Linux keeps wait status in /proc/PID/stat field 52 until the child is reaped."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        fields = stat[stat.rindex(")") + 1:].split()
        if fields[0] == "Z":
            return os.waitstatus_to_exitcode(int(fields[49]))
    except (OSError, ValueError, IndexError, AttributeError):
        pass
    return None


def _delivery_committed(context, attempt_id):
    """Only explicit launcher success or a legacy digest-bound receipt wins."""
    if not attempt_id:
        return False
    try:
        result = read_json(context.result_path)
    except ContractError:
        return False
    try:
        receipt = read_json(context.evidence / DELIVERY_RECEIPT)
    except ContractError:
        receipt = None
    if isinstance(receipt, dict):
        if (receipt.get("framework_accepted") is not True
                or receipt.get("sdk_status") != "completed"
                or receipt.get("attempt_id") != attempt_id):
            return False
        if (receipt.get("brief_sha256") != digest(context.brief)
                or receipt.get("result_sha256") != digest(result)):
            if receipt.get("runtime_install") != "installed":
                return False
            logging.getLogger(__name__).warning("Kernel 同次调用已安装，launcher 回执摘要不一致")
        return True
    try:
        legacy = read_json(context.evidence / "invocation_receipt.json")
    except ContractError:
        return False
    if "result_sha256" in legacy:
        # 旧式回执：attempt_id 与逐字节结果哈希双重绑定。
        return (legacy.get("attempt_id") == attempt_id
                and legacy["result_sha256"] == digest(result))
    # 状态机 deliver 回执只是提交事实，不证明 launcher review/install 已成功。
    return False


def observe_exit(brief_path: Path, run_root: Path, *, pid: int, attempt_id: str | None = None,
                 returncode: int | None = None, oom_killed: bool = False) -> dict:
    """After confirming exit, recover installation and return the final record.

    Supply Popen.returncode when available (negative on POSIX signals). Set
    oom_killed only with independent, process-specific OOM-killer evidence.
    A missing terminal record never constitutes successful delivery.
    """
    try:
        context = KernelContext.load(brief_path, run_root)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        report = _report({}, pid, attempt_id)
        report.update(state="failed", reason="invalid_brief", message=str(exc), exit_code=returncode)
        return report
    report = _report(context.brief, pid, attempt_id)
    try:
        saved = read_json(context.writable(context.workspace / REPORT_NAME))
    except ContractError:
        saved = {}
    matched = (saved.get("version") == 1 and saved.get("pid") == pid
            and saved.get("brief_id") == report["brief_id"] and saved.get("run_id") == report["run_id"]
            and (attempt_id is None or saved.get("attempt_id") == attempt_id))
    if matched and saved.get("state") == "succeeded" and returncode in {None, 0} and not oom_killed:
        return saved
    if (context.evidence / "workflow/runtime-install.json").is_file():
        try:
            with exclusive_lock(context.writable(context.workspace / ".kernel-attempt.lock")):
                from .runtime_install import recover_install
                recovered = recover_install(context, attempt_id=attempt_id)
                if recovered is not None:
                    report.update(state="succeeded", reason=None, message="", exit_code=0,
                                  attempt_id=recovered["attempt_id"])
                    atomic_json(context.workspace / REPORT_NAME, report)
                    return report
        except (ValueError, OSError, KeyError) as exc:
            report.update(state="failed", reason="invalid_state", message=f"runtime installation recovery: {exc}", exit_code=1)
            return report
    if matched:
        report["attempt_id"] = saved.get("attempt_id")
        _round(context, report)
        if _delivery_committed(context, report["attempt_id"]):
            report.update(state="succeeded", reason=None, message="", exit_code=0,
                          observed_returncode=returncode)
            return report
        if saved.get("state") == "failed":
            return saved
    if returncode is None:
        returncode = _zombie_returncode(pid)
    report.update(state="failed", reason="process_lost",
                  message="kernel exited without recording its terminal status", exit_code=returncode)
    if returncode is not None and returncode < 0:
        _signal_failure(report, -returncode)
    elif returncode:
        report.update(reason="process_exit", message=f"kernel exited with code {returncode}")
    if oom_killed:
        report.update(reason="oom", message="kernel process was killed by the OOM killer")
    return report
