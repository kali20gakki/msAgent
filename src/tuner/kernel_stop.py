"""统一收队面：显式停机（stopped 语义）对脱管子进程的补杀与收割。

kernel 工作区走 exit-protocol 的账面（observe_exit/报告改写），非 kernel
域工作区走轻量收队梯。两者只挂在 stopped 语义的产生点（信号收口、
``tuner stop``、follow Ctrl+C）——停泊/崩溃路径不调（resume 接管在飞
子进程，spawn 崩溃恢复闸依赖它们在场）。
"""

from __future__ import annotations

import errno
import json
import os
import signal
import sys
import time
from contextlib import ExitStack
from pathlib import Path

from domain_agents.kernel.context import KernelContext, digest
from domain_agents.kernel.contracts import ContractError, atomic_json, read_json
from domain_agents.kernel.lifecycle import REPORT_NAME, KernelBusy, exclusive_lock, observe_exit
from tuner.executors.domain import (
    BRIEF_FILE_NAME, ENV_REAP_MARK, SPAWN_FILE_NAME, STOP_MARKER_NAME, _final_kill_spawned,
    _proc_environ, _reap_candidate_pids, _taskkill_tree, _terminate_spawned,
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


def _reap_orphans(leader, mark):
    """Pin each Linux process before checking its tag and signalling it."""
    import select

    reaped = []
    with ExitStack() as owned:
        poller = select.poll()
        for pid in _reap_candidate_pids():
            if pid == leader or (_proc_environ(pid) or {}).get(ENV_REAP_MARK) != mark:
                continue
            try:
                fd = os.pidfd_open(pid)
                owned.callback(os.close, fd)
                if (_proc_environ(pid) or {}).get(ENV_REAP_MARK) != mark:
                    continue
                signal.pidfd_send_signal(fd, signal.SIGKILL)
            except ProcessLookupError:
                continue
            except (AttributeError, OSError) as exc:
                if isinstance(exc, AttributeError) or exc.errno == errno.ENOSYS:
                    raise RuntimeError(
                        f"kernel pid {leader} left a tagged child ({pid}); this Linux host "
                        "does not support PID-bound signalling (pidfd)"
                    ) from exc
                raise
            reaped.append(pid)
            poller.register(fd, select.POLLIN)
        pending = len(reaped)
        deadline = time.monotonic() + 2
        while pending:
            events = poller.poll(max(0, int((deadline - time.monotonic()) * 1000)))
            if not events:
                raise RuntimeError(f"could not confirm exit of kernel descendants for pid {leader}")
            for fd, _ in events:
                poller.unregister(fd)
            pending -= len(events)
    return reaped


def _stop_orphans(workspace, run_dir, source, record):
    if not sys.platform.startswith("linux"):
        return None
    brief_path = workspace / BRIEF_FILE_NAME
    with exclusive_lock(workspace / ".kernel-attempt.lock"):
        try:
            status_path = workspace / REPORT_NAME
            status = read_json(status_path) if status_path.exists() else {}
            context = KernelContext.load(brief_path, run_dir)
        except (OSError, ValueError, KeyError, TypeError):
            return None
        if context.workspace != workspace.resolve() or (record and record.get("kernel_exit_protocol") != 1):
            return None
        if status:
            pid, mark = status.get("pid"), status.get("attempt_id")
            if (status.get("brief_sha256") != digest(context.brief) or status.get("version") != 1
                    or status.get("domain") != "kernel"
                    or record and (record.get("pid"), record.get("reap_mark")) != (pid, mark)):
                return None
        else:
            if record.get("slot") != "kernel" or record.get("brief_path") != str(brief_path.resolve()):
                return None
            pid, mark = record.get("pid"), record.get("reap_mark")
        if type(pid) is not int or pid <= 0 or not isinstance(mark, str) or not mark or _pid_alive(pid):
            return None
        reaped = _reap_orphans(pid, mark)
        if not reaped:
            return None
        # The explicit stop removed descendants. Preserve the leader's own
        # outcome, including an earlier crash or an already committed delivery.
        report = observe_exit(brief_path, run_dir, pid=pid, attempt_id=mark)
        report["orphan_cleanup"] = {"source": source, "reaped_pids": reaped}
        atomic_json(workspace / REPORT_NAME, report)
        return report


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
    return _stop_orphans(workspace, run_dir, source, record)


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


def stop_domain_attempts(run_dir: Path, *, source: str, grace: float = 5.0) -> list[dict]:
    """非 kernel 域工作区的统一收队（stopped 语义专用；停泊/崩溃路径不调）。

    glob ``run_dir/domains/*/c*-r*/spawn.json``，逐记录：归属复核（防 PID
    复用误杀——``_owned`` 与 kernel 同款：POSIX 按环境标记＋pgid＋cwd，
    Windows 按 ``started_epoch``＋进程创建时间窗）→ 收队梯
    ``_terminate_spawned``（TERM 进程组／Windows 树杀）→ ``grace`` 宽限 →
    ``_final_kill_spawned``（KILL 组）→ ``reap_by_mark`` 收 daemonize 孙
    进程。对死 pid 幂等：主 pid 已死只做标记清扫，不炸不误杀。kernel 工作区
    不在本函数——它有 exit protocol 的账面（observe_exit），走
    :func:`stop_kernel_attempts`。

    宽限缺省 5s：``KILL_GRACE_S``（60s）是「结论已成立、挂死现场」的陪跑窗；
    硬停时人已表态，5s 足够正常插件退场，超时即 KILL（v2 方案 §5）。
    ``source`` 进报告供对账（与 kernel 面同款纪律）。
    """
    reports: list[dict] = []
    domains_root = run_dir / "domains"
    if not domains_root.is_dir():
        return reports
    for spawn_path in sorted(domains_root.glob(f"*/c*-r*/{SPAWN_FILE_NAME}")):
        workspace = spawn_path.parent
        if workspace.is_symlink() or not workspace.is_dir():
            continue
        record = read_spawn_record(workspace) or {}
        pid = record.get("pid")
        mark = record.get("reap_mark")
        entry: dict = {
            "slot": record.get("slot") or workspace.parent.name,
            "source": source,
            "workspace": str(workspace),
        }
        alive = isinstance(pid, int) and pid > 0 and _pid_alive(pid)
        if alive and _owned(workspace, pid, mark, record):
            # 动手前先落人工来源标记（best-effort）：collect 的无卷退出分支
            # 读它豁免发车预算与熔断账——写不进只是豁免失效（收队照常走）
            try:
                (workspace / STOP_MARKER_NAME).write_text(
                    json.dumps(
                        {
                            "source": source,
                            "reap_mark": mark,
                            "pid": pid,
                            "ts": time.time(),
                        }
                    ),
                    encoding="utf-8",
                )
            except OSError:
                pass
            try:
                _terminate_spawned(pid)
                deadline = time.monotonic() + max(0.0, grace)
                while _pid_alive(pid) and time.monotonic() < deadline:
                    time.sleep(0.05)
                if _pid_alive(pid):
                    _final_kill_spawned(pid)
                entry["state"] = "terminated"
            except ProcessLookupError:
                entry["state"] = "terminated"  # 收队途中已死——遗留面已清
        elif alive:
            # 归属不符＝PID 被无关进程复用——拒杀主 pid；标记清扫照跑
            # （带着本 run REAP 标记的 daemonize 孙进程无论主 pid 死活都是遗留）
            entry["state"] = "refused"
        else:
            entry["state"] = "already_dead"
        reaped = reap_by_mark(mark) if isinstance(mark, str) and mark else []
        if reaped:
            entry["reaped_pids"] = reaped
        reports.append(entry)
    return reports


def stop_spawned_children(run_dir: Path, *, source: str, grace: float = 5.0) -> list[dict]:
    """统一收队入口：非 kernel 域工作区＋kernel 工作区（kernel 走既有
    exit-protocol 逻辑）。幂等：死 pid／无记录＝no-op；只挂在 stopped 语义
    的产生点——信号收口（``Coordinator._sweep_spawned_children``）、
    ``tuner stop``、follow Ctrl+C（v2 方案 §5，cli 接线）。
    """
    reports = stop_domain_attempts(run_dir, source=source, grace=grace)
    reports.extend(stop_kernel_attempts(run_dir, source=source, grace=grace))
    return reports
