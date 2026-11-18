"""Forward an explicit workflow stop to its detached kernel attempts."""

from __future__ import annotations

import os
import signal
import time
from pathlib import Path

from domain_agents.kernel.contracts import ContractError, atomic_json, read_json
from domain_agents.kernel.lifecycle import REPORT_NAME, KernelBusy, exclusive_lock, observe_exit
from tuner.executors.domain import (
    BRIEF_FILE_NAME, ENV_REAP_MARK, SPAWN_FILE_NAME, _proc_environ, _taskkill_tree,
    read_spawn_record, reap_by_mark,
)
from tuner.state.reconcile import _pid_alive


def _windows_spawn_matches(pid, started, recorded):
    """A recycled PID has a creation time later than the original spawn record."""
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.restype = wintypes.HANDLE
    handle = kernel.OpenProcess(0x1000, False, pid)
    if not handle:
        return False
    try:
        times = [wintypes.FILETIME() for _ in range(4)]
        if not kernel.GetProcessTimes(wintypes.HANDLE(handle), *(ctypes.byref(t) for t in times)):
            return False
        ticks = (times[0].dwHighDateTime << 32) | times[0].dwLowDateTime
        created = ticks / 10_000_000 - 11_644_473_600
        return started <= created <= recorded
    finally:
        kernel.CloseHandle(wintypes.HANDLE(handle))


def _owned(workspace, pid, mark, record):
    if not isinstance(pid, int) or pid <= 0 or not isinstance(mark, str) or not mark:
        return False
    if not _pid_alive(pid):
        return False
    if os.name == "nt":
        started = record.get("started_epoch")
        return (pid == record.get("pid") and mark == record.get("reap_mark")
                and isinstance(started, (int, float)) and _windows_spawn_matches(
                    pid, started, (workspace / SPAWN_FILE_NAME).stat().st_mtime))
    environ = _proc_environ(pid) or {}
    try:
        return (environ.get(ENV_REAP_MARK) == mark and os.getpgid(pid) == pid
                and Path(f"/proc/{pid}/cwd").resolve(strict=True) == workspace.resolve())
    except OSError:
        return False


def _stop_attempt(workspace, run_dir, source, grace):
    record = read_spawn_record(workspace) or {}
    try:
        status = read_json(workspace / REPORT_NAME)
    except ContractError:
        status = {}
    # The kernel can have started before the coordinator finished writing spawn.json.
    candidates = []
    if status.get("state") == "running":
        candidates.append((status.get("pid"), status.get("attempt_id")))
    if record.get("kernel_exit_protocol") == 1:
        candidates.append((record.get("pid"), record.get("reap_mark")))
    for pid, mark in candidates:
        if not _owned(workspace, pid, mark, record):
            continue
        try:
            if os.name == "nt":
                _taskkill_tree(pid)
            else:
                os.killpg(pid, signal.SIGINT)
                deadline = time.monotonic() + grace
                while _pid_alive(pid) and time.monotonic() < deadline:
                    time.sleep(0.05)
                if _owned(workspace, pid, mark, record):
                    os.killpg(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        reap_by_mark(mark)
        deadline = time.monotonic() + 2
        while _pid_alive(pid) and time.monotonic() < deadline:
            time.sleep(0.05)
        if _pid_alive(pid):
            raise RuntimeError(f"could not stop kernel pid {pid} in {workspace}")
        with exclusive_lock(workspace / ".kernel-attempt.lock"):
            try:
                latest = read_json(workspace / REPORT_NAME)
            except ContractError:
                latest = {}
            if latest and latest != status and (latest.get("pid"), latest.get("attempt_id")) != (pid, mark):
                return None
            report = observe_exit(workspace / BRIEF_FILE_NAME, run_dir, pid=pid, attempt_id=mark)
            if report["state"] == "failed":
                report["stop_source"] = source
                if report["reason"] in {"signal", "process_exit", "process_lost"}:
                    report.update(reason="interrupted", message=f"kernel stopped by {source}")
                atomic_json(workspace / REPORT_NAME, report)
        return report
    return None


def stop_kernel_attempts(run_dir: Path, *, source: str, grace: float = 10.0) -> list[dict]:
    """Called after stopping the driver, so it cannot spawn another kernel."""
    reports = []
    for workspace in (run_dir / "kernel").glob("c*-r*"):
        if workspace.is_symlink() or not workspace.is_dir():
            continue
        try:
            with exclusive_lock(workspace / ".kernel-spawn.lock"):
                report = _stop_attempt(workspace, run_dir, source, max(0.0, grace))
        except KernelBusy:
            # A different invocation now owns this workspace.
            continue
        if report is not None:
            reports.append(report)
    return reports
