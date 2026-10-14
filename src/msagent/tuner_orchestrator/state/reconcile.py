"""在每个 tick 开始时清理上一个 tick 遗留的不一致状态。

检查四类残留：

1. **僵死任务** —— 数据库记录为 running，但执行进程已不存在，将其标记为失败
   并释放占用。
2. **超时审批** —— 用户审批请求超过 30 分钟未响应，按超时处理，避免流程无限等待。
3. **孤儿 PID 文件** —— 服务进程已退出但 PID 文件仍存在，清理该文件，否则后续
   会误判服务仍在运行。
4. **磁盘水位** —— 可用空间低于阈值时告警（默认关闭，P3 启用）。

**为何置于 tick 首位**：一个停留在 running 状态的任务会阻塞后续排队任务的调度；
一个残留的 PID 文件会使服务启动逻辑误判。这类不一致状态会阻塞整个流程的推进，
因此必须先完成清理，再进入正常的任务派发。

**执行方式**：四条规则彼此独立，任一条抛出异常仅记入失败清单，不影响其余规则
执行。本次 tick 若有实际清理动作则写入一条 reconcile 事件，无动作则不记录，
避免产生日志噪声。
"""

from __future__ import annotations

import os
import shutil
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

# Linux 的 /proc 可用性（主路径判据）——容器与常规发行版均有，
# Windows / macOS 则没有，退回各自的探测方式
_PROC_FS_AVAILABLE = Path("/proc").is_dir()


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _pid_alive(pid: int) -> bool:
    """进程是否存活。

    **目标环境以 Linux 为主**（昇腾 NPU 服务端），Windows 仅作开发期兼容。

    入：``pid`` 进程号（``<= 0`` 视为不存在）。出：是否存活。

    判定路径：

    1. **Linux**（主路径）：优先查 ``/proc/<pid>``——直接反映内核进程表，且能识别
       僵尸进程（``Z`` 状态视为已死：父进程未 wait 的残留，不该再当成活服务）。
    2. **其他 POSIX**（macOS 等）：``os.kill(pid, 0)``，``ProcessLookupError``
       表示不存在，``PermissionError`` 表示存在但无权限。
    3. **Windows**（兼容路径）：``os.kill(pid, 0)`` 对不存在的进程抛的是
       ``OSError(errno=EINVAL, winerror=87)`` 而非 ``ProcessLookupError``，
       据此判断会把死进程当成存活（孤儿服务与死任务都清不掉），故改用
       ``OpenProcess`` + ``GetExitCodeProcess``。

    不确定时一律按**存活**处理——误判存活只是少清理一次，误判死亡会导致清理掉
    真实服务。
    """
    if pid <= 0:
        return False
    if _PROC_FS_AVAILABLE:
        return _pid_alive_procfs(pid)
    if os.name == "nt":
        return _pid_alive_windows(pid)
    return _pid_alive_posix(pid)


def _pid_alive_procfs(pid: int) -> bool:
    """Linux 主路径：查 ``/proc/<pid>/stat``，并把僵尸进程视为已死。"""
    stat_path = Path(f"/proc/{pid}/stat")
    try:
        content = stat_path.read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return False
    except OSError:
        # /proc 存在但读不了（权限/命名空间）——退回信号探测，而非贸然判死
        return _pid_alive_posix(pid)
    # stat 格式：pid (comm) state ...；comm 可能含空格与括号，故从右侧末个 ')' 切分
    try:
        state = content[content.rindex(")") + 1 :].split()[0]
    except (ValueError, IndexError):
        return True  # 解析失败按存活处理
    return state != "Z"  # 僵尸进程：残留表项，不该当成活服务


def _pid_alive_posix(pid: int) -> bool:
    """POSIX 通用路径：0 号信号探测。"""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # 存在但无权限（如跨用户的服务进程）
    except OSError:
        return True  # 不确定时按存活处理，避免误清真实服务
    return True


def _pid_alive_windows(pid: int) -> bool:
    """Windows 兼容路径：``OpenProcess`` + ``GetExitCodeProcess``。

    不用 ``os.kill(pid, 0)``——它对不存在的进程抛 ``OSError(winerror=87)``，
    与"存在但无权限"无法区分。
    """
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
        return True  # 查询失败时按存活处理


@dataclass
class ReconcileReport:
    """本次校准做了什么。``acted`` 为真表示有实际修复动作。"""

    failed_tasks: list[str] = field(default_factory=list)
    expired_approvals: list[str] = field(default_factory=list)
    reaped_servers: list[int] = field(default_factory=list)
    reaped_leases: list[str] = field(default_factory=list)
    health_warnings: list[str] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)

    @property
    def acted(self) -> bool:
        """出：本次校准是否有实际修复动作（无动作则不写事件，避免噪声）。"""
        return bool(
            self.failed_tasks
            or self.expired_approvals
            or self.reaped_servers
            or self.reaped_leases
            or self.health_warnings
        )

    def as_payload(self) -> dict[str, Any]:
        """出：事件 payload 字典（供 ``append_event("reconcile", ...)``）。"""
        return {
            "failed_tasks": self.failed_tasks,
            "expired_approvals": self.expired_approvals,
            "reaped_servers": self.reaped_servers,
            "reaped_leases": self.reaped_leases,
            "health_warnings": self.health_warnings,
            "failures": self.failures,
        }

    def summary(self) -> str:
        """出：一行中文摘要，供 tick 日志与命令行输出；无动作时为空串。"""
        parts = []
        if self.failed_tasks:
            parts.append(f"{len(self.failed_tasks)} 个死任务判失败")
        if self.expired_approvals:
            parts.append(f"{len(self.expired_approvals)} 项审批过期")
        if self.reaped_servers:
            parts.append(f"{len(self.reaped_servers)} 个孤儿服务回收")
        if self.reaped_leases:
            parts.append(f"{len(self.reaped_leases)} 份超时租约回收")
        if self.health_warnings:
            parts.append(f"{len(self.health_warnings)} 条环境告警")
        if self.failures:
            parts.append(f"{len(self.failures)} 条规则自身失败")
        return "、".join(parts)


class Reconciler:
    """外部态校准。各规则独立，失败互不影响。"""

    def __init__(
        self,
        run_dir: Path,
        store: StateStore,
        *,
        resources: Any | None = None,
        enable_health_sampling: bool = False,
    ) -> None:
        """入：``run_dir`` run 目录（孤儿服务与健康采样基于它）、``store`` 控制态、
        ``resources`` 资源管理器（给定时回收超时租约；持有者进程异常退出后租约不会
        自行释放，需在此回收）、``enable_health_sampling`` 是否启用环境采样
        （P3 内容，默认关）。出：无。
        """
        self.run_dir = Path(run_dir)
        self.store = store
        self.resources = resources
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
            self._reap_expired_leases,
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

    def _reap_expired_leases(self, report: ReconcileReport) -> None:
        """回收已超时的资源租约。

        持有者进程异常退出时租约不会自行释放，若不回收，该资源在本 run 内将永久
        不可用——后续任务会一直因资源占用而被推迟。
        """
        if self.resources is None:
            return
        for lease in self.resources.reap_expired():
            report.reaped_leases.append(lease.lease_id)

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
            # 进程已不在：清理 PID 文件与服务登记，避免后续误判服务仍在运行。
            # 两者须一并清理——留下登记会使 BL-5 门禁据陈旧记录放行。
            for stale in (pid_file, self.run_dir / "baseline" / "service_lease.json"):
                try:
                    stale.unlink()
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
            # shutil.disk_usage 在 Linux 与 Windows 上均可用，优于 os.statvfs
            usage = shutil.disk_usage(self.run_dir)
            free_gb = usage.free / (1024**3)
        except OSError:
            return  # 路径不可达时跳过采样，不作为故障
        if free_gb < DISK_FREE_MIN_GB:
            report.health_warnings.append(
                f"磁盘可用空间 {free_gb:.1f}GB < {DISK_FREE_MIN_GB}GB"
            )
