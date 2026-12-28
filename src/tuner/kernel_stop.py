"""统一收队面：显式停机（stopped 语义）与收口（closed 语义）对脱管子进程
的补杀、收割与域工作区远端服务停服。

kernel 工作区走 exit-protocol 的账面（observe_exit/报告改写），非 kernel
域工作区走轻量收队梯。两者挂在 stopped/closed 语义的产生点（信号收口、
``tuner stop``、follow Ctrl+C、closed 收口扫荡）——停泊/崩溃路径不调
（resume 接管在飞子进程，spawn 崩溃恢复闸依赖它们在场）。

121 收口定谳的补全面：收队梯此前只杀**进程**（TERM→宽限→KILL→reap），
不碰域 agent 起的**远端部署**（ssh/docker 面的 vllm，注册在工作区自己的
``evidence/model-service``）——「进程死了、服务还活着」正是收口后卡不
释放的形态。现在梯内嵌 ``cleanup_workspace``：杀完进程顺手停服务，同一
份实现供 stopped 与 closed 两处消费。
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
    _proc_environ, _reap_direct_child, _reap_candidate_pids, _taskkill_tree,
    _terminate_spawned, read_spawn_record, reap_by_mark,
)
from tuner.state.reconcile import _pid_alive


def stop_workspace_services(workspace: Path, run_root: Path | None = None) -> dict | None:
    """停一个域工作区自建部署的远端服务（fail-soft，不炸收队梯）。

    出：无注册表（该工作区没起过远端服务）为 None——空账面不产回执，
    收队报告保持只记动手面；有注册表则回执 ``{"stopped": True}`` 或
    ``{"stopped": False, "error": ...}``。注册表越界（symlink 逃逸工作区）
    与停服失败都只落回执不抛——收队是「尽力把现场清干净」，一层失败
    不拦下一层（与 collect 侧 ``_cleanup_model_services`` 的 fail-soft
    纪律同源，但这里**不拦**本体：收队本体是进程收割，服务停不掉也要
    把进程账收完）。
    """
    from domain_agents.common.model_service.aisbench_cleanup import DISPATCH
    from domain_agents.common.model_service.manager import cleanup_workspace

    registry = Path(workspace) / "evidence" / "model-service"
    if not registry.is_dir() and not (workspace / DISPATCH).is_dir():
        return None
    try:
        cleanup_workspace(workspace, run_root)
    except Exception as exc:  # noqa: BLE001 - fail-soft：停服失败只留痕
        return {"stopped": False, "error": f"{type(exc).__name__}: {exc}"}
    return {"stopped": True}


def live_spawned_children(run_dir: Path) -> list[dict]:
    """清点在飞的域 agent/kernel 尝试（只看不动手）。

    供 closed 收口的优雅退场窗消费：判活＋归属复核与收队梯同一把尺
    （``_owned``）——清点面与动手面口径一致，不会出现「等到了一个收队
    梯会拒杀的 pid」。出：``[{slot, pid, workspace, reap_mark}]``。
    """
    entries: list[dict] = []
    run_dir = Path(run_dir)
    domains_root = run_dir / "domains"
    if domains_root.is_dir():
        for spawn_path in sorted(domains_root.glob(f"*/c*-r*/{SPAWN_FILE_NAME}")):
            workspace = spawn_path.parent
            if workspace.is_symlink() or not workspace.is_dir():
                continue
            record = read_spawn_record(workspace) or {}
            pid = record.get("pid")
            mark = record.get("reap_mark")
            if (
                isinstance(pid, int)
                and pid > 0
                and _pid_alive(pid)
                and _owned(workspace, pid, mark, record)
            ):
                entries.append(
                    {
                        "slot": record.get("slot") or workspace.parent.name,
                        "pid": pid,
                        "workspace": str(workspace),
                        "reap_mark": mark,
                    }
                )
    kernel_root = run_dir / "kernel"
    if kernel_root.is_dir():
        for workspace in sorted(kernel_root.glob("c*-r*")):
            if workspace.is_symlink() or not workspace.is_dir():
                continue
            record = read_spawn_record(workspace) or {}
            pid = record.get("pid")
            mark = record.get("reap_mark")
            if (
                isinstance(pid, int)
                and pid > 0
                and _pid_alive(pid)
                and _owned(workspace, pid, mark, record)
            ):
                entries.append(
                    {
                        "slot": record.get("slot") or "kernel",
                        "pid": pid,
                        "workspace": str(workspace),
                        "reap_mark": mark,
                    }
                )
    return entries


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


def _stop_orphans(workspace, run_dir, source, record, release_services):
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
        services = release_services()
        if services is not None and not services["stopped"]:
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


def _stop_attempt(workspace, run_dir, source, grace, release_services):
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
        deadline = time.monotonic() + 2
        while _pid_alive(pid) and time.monotonic() < deadline:
            time.sleep(0.05)
        if _pid_alive(pid):
            raise RuntimeError(f"could not stop kernel pid {pid} in {workspace}")
        # 收尸刀（域面同款）：亲生的在登记表里，wait 掉退出状态并把它喂给
        # observe_exit 的 returncode 面（负值＝POSIX 信号，lifecycle 按
        # _signal_failure 归因）；接管的子进程＝None（收尸权在 PID 1），
        # observe_exit 退回自己的 /proc Z 态读数，不报错。
        reaped_code = _reap_direct_child(pid)
        services = release_services()
        if services is None or services["stopped"]:
            reap_by_mark(mark)
        with exclusive_lock(workspace / ".kernel-attempt.lock"):
            try:
                latest = read_json(workspace / REPORT_NAME)
            except ContractError:
                latest = {}
            if latest and latest != status and (latest.get("pid"), latest.get("attempt_id")) != (pid, mark):
                return None
            report = observe_exit(workspace / BRIEF_FILE_NAME, run_dir, pid=pid,
                                  attempt_id=mark, returncode=reaped_code)
            if report["state"] == "failed":
                report["stop_source"] = source
                if report["reason"] in {"signal", "process_exit", "process_lost"}:
                    report.update(reason="interrupted", message=f"kernel stopped by {source}")
                atomic_json(workspace / REPORT_NAME, report)
        return report
    return _stop_orphans(workspace, run_dir, source, record, release_services)


def stop_kernel_attempts(run_dir: Path, *, source: str, grace: float = 10.0) -> list[dict]:
    """Called after stopping the driver, so it cannot spawn another kernel.

    服务面与域面同款（121 补全面）：每个工作区随后停注册表里的远端服务；
    exit-report 为 None（空账面/报告归属他人）也不跳过服务面——服务回执
    以 ``services`` 键挂进报告，或（无报告时）单独成条，与 exit-report
    同列供对账。
    """
    reports = []
    for workspace in (run_dir / "kernel").glob("c*-r*"):
        if workspace.is_symlink() or not workspace.is_dir():
            continue
        services, attempted = None, False

        def release_services():
            nonlocal services, attempted
            if not attempted:
                services = stop_workspace_services(workspace, run_dir)
                attempted = True
            return services

        try:
            with exclusive_lock(workspace / ".kernel-spawn.lock"):
                report = _stop_attempt(workspace, run_dir, source, max(0.0, grace), release_services)
                release_services()
        except KernelBusy:
            # Do not release resources while another caller owns the workspace.
            continue
        if report is not None:
            if services is not None:
                report["services"] = services
            reports.append(report)
        elif services is not None:
            reports.append(
                {
                    "slot": "kernel",
                    "source": source,
                    "workspace": str(workspace),
                    "services": services,
                }
            )
    return reports


def stop_domain_attempts(run_dir: Path, *, source: str, grace: float = 5.0) -> list[dict]:
    """非 kernel 域工作区的统一收队（stopped 语义专用；停泊/崩溃路径不调）。

    glob ``run_dir/domains/*/c*-r*/spawn.json``，逐记录：归属复核（防 PID
    复用误杀——``_owned`` 与 kernel 同款：POSIX 按环境标记＋pgid＋cwd，
    Windows 按 ``started_epoch``＋进程创建时间窗）→ 收队梯
    ``_terminate_spawned``（TERM 进程组／Windows 树杀）→ ``grace`` 宽限 →
    ``_final_kill_spawned``（KILL 组）→ 停工作区登记的远端服务 → 按标记收遗留进程。
    自动收口时服务归属或释放不明则保留现场（agent 常规路径交卷时 collect 会停；被杀/崩的 agent
    服务成遗孤，收队梯是最后的收口面）。对死 pid 幂等：主 pid 已死只做
    标记清扫，不炸不误杀。kernel 工作区不在本函数——它有 exit protocol
    的账面（observe_exit），走 :func:`stop_kernel_attempts`。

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
            # 收尸刀：本进程亲生的（登记表里有 Popen）在这里 wait 掉——杀只
            # 终止执行，退出状态要 wait 才清。无句柄（resume 接管的/别的进程
            # 起的）＝收尸权不在手，返回 None，不报错：那些孩子归 PID 1。
            reaped_code = _reap_direct_child(pid)
            if reaped_code is not None:
                entry["exit_code"] = reaped_code
        elif alive:
            # 归属不符＝PID 被无关进程复用——拒杀主 pid；标记清扫照跑
            # （带着本 run REAP 标记的 daemonize 孙进程无论主 pid 死活都是遗留）
            entry["state"] = "refused"
        else:
            entry["state"] = "already_dead"
        services = stop_workspace_services(workspace, run_dir)
        if services is not None:
            entry["services"] = services
        if source != "run_closed" or services is None or services.get("stopped"):
            reaped = reap_by_mark(mark) if isinstance(mark, str) and mark else []
            if reaped:
                entry["reaped_pids"] = reaped
        reports.append(entry)
    return reports


def stop_spawned_children(run_dir: Path, *, source: str, grace: float = 5.0) -> list[dict]:
    """统一收队入口：非 kernel 域工作区＋kernel 工作区（kernel 走既有
    exit-protocol 逻辑），进程收割之外同趟停工作区注册表里的远端服务。
    幂等：死 pid／无记录＝no-op；挂在 stopped/closed 语义的产生点——
    信号收口（``Coordinator._sweep_spawned_children``）、``tuner stop``、
    follow Ctrl+C（v2 方案 §5，cli 接线）、closed 收口扫荡
    （``Coordinator._record_stop``，121 刀 1）。
    """
    reports = stop_domain_attempts(run_dir, source=source, grace=grace)
    reports.extend(stop_kernel_attempts(run_dir, source=source, grace=grace))
    return reports
