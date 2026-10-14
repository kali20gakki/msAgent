"""Reconciler：每 tick 的第一个动作，修复优先于准入。

"Repair first, admit second"——一个没人结算的任务、一条进程已死的租约、一份
等不到回应的审批，都会把后面所有门禁堵死，所以它跑在 tick 最前且**不受任何
门禁约束**。

规则之间互不依赖：单条规则抛异常只记入 ``failures``，不影响其余规则——
修复逻辑本身不该成为新的故障点。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from msagent.tuner_orchestrator.state.store import StateStore

__all__ = ["ReconcileReport", "Reconciler"]

# 审批与 review 的超时（秒）——超时按否决处理，避免无限等待
APPROVAL_TTL_SEC = 1800.0
# 健康采样阈值〔设，P3 调优〕
DISK_FREE_MIN_GB = 5.0


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _pid_alive(pid: int) -> bool:
    """进程是否存活（跨平台）。

    POSIX：``os.kill(pid, 0)`` 对不存在的进程抛 ``ProcessLookupError``。
    Windows：抛 ``OSError(errno=EINVAL, winerror=87)``——不是 ``ProcessLookupError``，
    故需额外识别，否则死进程会被当成存活（孤儿服务与死任务都清不掉）。
    权限不足（``PermissionError`` / ``EPERM``）说明进程确实存在，按存活处理。
    """
    if pid <= 0:
        return False
    if os.name == "nt":
        return _pid_alive_windows(pid)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # 存在但无权限
    except OSError:
        return True  # 不确定时按存活处理，不误杀
    return True


def _pid_alive_windows(pid: int) -> bool:
    """Windows 下用 OpenProcess 查询——比 os.kill 的错误码更明确。"""
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFO
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong()
            if kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return exit_code.value == 259  # STILL_ACTIVE
            return True
        finally:
            kernel32.CloseHandle(handle)
    except Exception:
        return True  # 查询失败时保守处理


@dataclass
class ReconcileReport:
    """本次校准做了什么。``acted`` 为真表示有实际修复动作。"""

    failed_tasks: list[str] = field(default_factory=list)
    expired_approvals: list[str] = field(default_factory=list)
    reaped_servers: list[int] = field(default_factory=list)
    health_warnings: list[str] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)

    @property
    def acted(self) -> bool:
        """出：本次校准是否有实际修复动作（无动作则不写事件，避免噪声）。"""
        return bool(
            self.failed_tasks
            or self.expired_approvals
            or self.reaped_servers
            or self.health_warnings
        )

    def as_payload(self) -> dict[str, Any]:
        """出：事件 payload 字典（供 ``append_event("reconcile", ...)``）。"""
        return {
            "failed_tasks": self.failed_tasks,
            "expired_approvals": self.expired_approvals,
            "reaped_servers": self.reaped_servers,
            "health_warnings": self.health_warnings,
            "failures": self.failures,
        }


class Reconciler:
    """外部态校准。各规则独立，失败互不影响。"""

    def __init__(
        self,
        run_dir: Path,
        store: StateStore,
        *,
        enable_health_sampling: bool = False,
    ) -> None:
        """入：``run_dir`` run 目录（孤儿服务与健康采样基于它）、``store`` 控制态、
        ``enable_health_sampling`` 是否启用环境采样（P3 内容，默认关）。出：无。
        """
        self.run_dir = Path(run_dir)
        self.store = store
        # 健康采样属 P3 内容，P1 先留开关（默认关闭）
        self.enable_health_sampling = enable_health_sampling

    def run(self) -> ReconcileReport:
        """执行全部校准规则。

        入：无（状态从 store 与 run 目录读取）。出：:class:`ReconcileReport`
        （修复了什么 + 规则自身的失败）；有动作时同时写一条 reconcile 事件。
        """
        report = ReconcileReport()
        for rule in (
            self._fail_dead_tasks,
            self._expire_approvals,
            self._reap_orphan_servers,
            self._sample_health,
        ):
            try:
                rule(report)
            except Exception as exc:  # 修复逻辑不该成为新故障点
                report.failures.append(f"{rule.__name__}: {exc}")
        if report.acted or report.failures:
            self.store.append_event("reconcile", report.as_payload())
        return report

    # ------------------------------------------------------------ 规则

    def _fail_dead_tasks(self, report: ReconcileReport) -> None:
        """有 DB 行但进程已死的 running 任务 → 标记失败，释放其租约。"""
        for task in self.store.tasks_by_state("running"):
            pid = task.get("lease_id")
            # lease_id 形如 "pid:12345"；无 PID 信息的任务不判死
            if not pid or not str(pid).startswith("pid:"):
                continue
            try:
                value = int(str(pid).split(":", 1)[1])
            except ValueError:
                continue
            if not _pid_alive(value):
                self.store.update_task(
                    task["task_id"],
                    state="failed",
                    error="执行进程已不存在（reconciler 判死）",
                    error_class="dead_holder",
                    finished_at=_now().isoformat(),
                )
                report.failed_tasks.append(task["task_id"])

    def _expire_approvals(self, report: ReconcileReport) -> None:
        """超 TTL 未决的审批 → 记为超时（按否决处理，不无限等待）。"""
        deadline = _now() - timedelta(seconds=APPROVAL_TTL_SEC)
        for approval in self.store.pending_approvals():
            requested = approval.get("requested_at")
            if not requested:
                continue
            try:
                when = datetime.fromisoformat(str(requested))
            except ValueError:
                continue
            if when < deadline:
                self.store.decide_approval(
                    approval["approval_id"], "timeout", by="reconciler"
                )
                report.expired_approvals.append(approval["approval_id"])

    def _reap_orphan_servers(self, report: ReconcileReport) -> None:
        """回收本 run 落盘的 serve.pid 所指的孤儿服务。

        **只扫本 run 自己的 PID 文件**——禁止按 argv 模式匹配（one-shot 任务的
        命令行里含 "vllm" 字样，扫杀会杀死 agent 自身，这是实战事故）。
        """
        pid_file = self.run_dir / "baseline" / "serve.pid"
        if not pid_file.is_file():
            return
        try:
            pid = int(pid_file.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            return
        if pid > 0 and not _pid_alive(pid):
            # 进程已不在：清理 PID 文件，避免后续误判服务仍在
            try:
                pid_file.unlink()
            except OSError:
                pass
            report.reaped_servers.append(pid)

    def _sample_health(self, report: ReconcileReport) -> None:
        """环境健康采样（P3 启用）：磁盘水位等。

        目的不是"环境坏了没人管"，而是防**环境变慢被误判为优化无效**——
        温度降频、磁盘将满都会让复测偏低，若不识别就会判成 stop_no_gain。
        """
        if not self.enable_health_sampling:
            return
        try:
            usage = os.statvfs(self.run_dir)  # type: ignore[attr-defined]
            free_gb = usage.f_bavail * usage.f_frsize / (1024**3)
        except (AttributeError, OSError):
            return  # Windows 无 statvfs；P3 再补平台适配
        if free_gb < DISK_FREE_MIN_GB:
            report.health_warnings.append(
                f"磁盘可用空间 {free_gb:.1f}GB < {DISK_FREE_MIN_GB}GB"
            )
