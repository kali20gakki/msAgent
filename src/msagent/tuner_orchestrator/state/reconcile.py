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

import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from msagent.tuner_orchestrator.state import effective, health, observe
from msagent.tuner_orchestrator.state.artifacts import atomic_write_json
from msagent.tuner_orchestrator.state.effective import EffectiveState

if TYPE_CHECKING:
    from msagent.tuner_orchestrator.state.store import StateStore

__all__ = ["ReconcileReport", "Reconciler"]

# 审批与 review 的超时（秒）——超时按否决处理，避免无限等待
APPROVAL_TTL_SEC = 1800.0

# 自跑任务（无租约行）的 running 寿命上限（秒）——协调器自跑类任务正常执行
# 秒级完成，超此窗仍在 running 即判为协调器中断遗留。宁可误判重派（幂等与
# 熔断都在前面接住），不留不可判死的 barrier 永久 hold（005059 真机实锤形态：
# profile.parse 无租约行、协调器被 SIGTERM、running 行结构性判死不了）
INPROCESS_TASK_TTL_SEC = 600.0

# 生效态对账结论的落点。阶段判定读它（判定是纯函数不做 IO，而对账要跑 git 与算摘要）
EFFECTIVE_RECONCILE_REL_PATH = "state/effective_reconcile.json"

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
    # **没采到的项，与告警分开。** 采样失败静默算作健康，会让它在最该提醒的时候
    # （环境异常常伴随工具异常）恰好什么都不说。它不是告警，故不计入 ``acted``——
    # 只要环境没变，每个 tick 都会有同样的"未采到"，计入会让事件流全是噪声。
    health_unknown: list[str] = field(default_factory=list)
    # 生效态与账本不符的项（可重建），以及无法判定的情形（patch 半应用）。
    # 两者分开：前者知道怎么恢复，后者必须停——"不符"与"不知道"的处置相反。
    effective_mismatches: list[str] = field(default_factory=list)
    effective_undecidable: list[str] = field(default_factory=list)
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
            or self.effective_mismatches
            or self.effective_undecidable
        )

    def as_payload(self) -> dict[str, Any]:
        """出：事件 payload 字典（供 ``append_event("reconcile", ...)``）。"""
        return {
            "failed_tasks": self.failed_tasks,
            "expired_approvals": self.expired_approvals,
            "reaped_servers": self.reaped_servers,
            "reaped_leases": self.reaped_leases,
            "health_warnings": self.health_warnings,
            "health_unknown": self.health_unknown,
            "effective_mismatches": self.effective_mismatches,
            "effective_undecidable": self.effective_undecidable,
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
        if self.health_unknown:
            # 如实报"没采到"：它不是告警，但读的人需要知道这次的结论建立在多少项
            # 实际读数之上
            parts.append(f"{len(self.health_unknown)} 项环境读数未采到")
        if self.effective_mismatches:
            parts.append(f"{len(self.effective_mismatches)} 项生效态不符")
        if self.effective_undecidable:
            parts.append("生效态无法判定（patch 半应用）")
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
        enable_health_sampling: bool = True,
        command_runner: Any | None = None,
    ) -> None:
        """入：``run_dir`` run 目录（孤儿服务与健康采样基于它）、``store`` 控制态、
        ``resources`` 资源管理器（给定时回收超时租约；持有者进程异常退出后租约不会
        自行释放，需在此回收）、``enable_health_sampling`` 是否启用环境采样、
        ``command_runner`` 只读查询命令的执行回调（单测注入假 ``npu-smi`` 输出）。
        出：无。

        **采样默认开启。** 它此前默认关闭且协调器从未传过这个开关，故
        ``_sample_health`` 在生产路径上一次都没跑过——而它要防的"环境变慢被误判为
        优化无效"恰恰只在生产路径上才会发生。采样全只读、每 tick 一次，代价是一次
        ``npu-smi info``。
        """
        self.run_dir = Path(run_dir)
        self.store = store
        self.resources = resources
        self.enable_health_sampling = enable_health_sampling
        self.command_runner = command_runner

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
            self._reconcile_effective,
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
        """有 DB 行但进程已死的 running 任务 → 标记失败，释放其租约。

        判死依据按 ``lease_id`` 形态三分：

        * ``pid:12345`` 形（派发给子进程的任务）——按 PID 存活探测判死；
        * **其他一切形态**（无租约行＝协调器自跑类任务；``lease-XXXX`` 租约
          句柄形＝进程内 ResourceManager 的内存租约——协调器死则租约表随
          进程蒸发，DB 里的句柄行成幽灵、查表也查不到持者）——按行寿命
          判死：running 超过 :data:`INPROCESS_TASK_TTL_SEC` 仍无终态即判
          失败。这类任务正常执行都在秒/分钟级；卡到 TTL 只可能是协调器
          中断遗留（正常 tick 边界的行会被提交路径收口，轮不到 reconciler）。
        """
        for task in self.store.tasks_by_state("running"):
            lease = task.get("lease_id")
            dead = False
            reason = ""
            if lease and str(lease).startswith("pid:"):
                try:
                    value = int(str(lease).split(":", 1)[1])
                except ValueError:
                    continue
                if not _pid_alive(value):
                    dead = True
                    reason = "执行进程已不存在（reconciler 判死）"
            else:
                started = task.get("started_at")
                try:
                    when = (
                        datetime.fromisoformat(str(started))
                        if started
                        else None
                    )
                except ValueError:
                    when = None
                if when is None:
                    # 无起跑时刻的 running 行（老 run 前代形态）——无从计寿，
                    # 按 TTL 已满处理（宁可误判重派，不留永久 barrier）
                    dead = True
                else:
                    dead = (_now() - when) > timedelta(
                        seconds=INPROCESS_TASK_TTL_SEC
                    )
                if dead:
                    reason = (
                        f"任务 running 超 {INPROCESS_TASK_TTL_SEC}s"
                        "（协调器进程中断遗留——自跑或租约句柄形；"
                        "reconciler 判死）"
                    )
            if dead:
                self.store.update_task(
                    task["task_id"],
                    state="failed",
                    error=reason,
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
        """环境健康采样（只读）：磁盘水位、NPU 温度功率、服务常驻内存。

        入：``report`` 本次校准报告。出：无（就地累积告警，并落
        ``state/health.json``）。

        目的不是"环境坏了没人管"，而是防**环境变慢被误判为优化无效**——温度降频、
        磁盘将满都会让复测偏低，若不识别就会判成 stop_no_gain，而那与真相正好相反。

        **快照必须落盘，不能只进事件。** 阶段出口判定要读"现在环境能不能出可比的
        数字"，而判定是纯函数、不做 IO；采样一个 tick 一次、判定一个 tick 若干次，
        两者只能经产物相接。落盘也让"相对首次的增长"可算——单点读数区分不出
        "一直这么大"与"涨上来的"。
        """
        if not self.enable_health_sampling:
            return
        history = self._read_health_history()
        result = health.sample(
            self.run_dir,
            service_pid=self._service_pid(),
            baseline_rss_mb=self._baseline_rss(history),
            runner=self.command_runner,
        )
        report.health_warnings.extend(result.warnings)
        report.health_unknown.extend(result.unknown)
        self._write_health(result, history, report)

    def _reconcile_effective(self, report: ReconcileReport) -> None:
        """生效态对账（只读）：账本记的那一份，是不是现在真的在跑的那一份。

        入：``report`` 本次校准报告。出：无（就地累积，并落
        ``state/effective_reconcile.json``）。

        **补的是"比较函数早就写好、却没人采集它的输入"那个缺口。** 三值各自的含义：

        * 一致 —— 继续
        * 可重建 —— 现场与账本不符但知道怎么恢复（重启服务、重新部署）
        * 无法判定 —— patch 半应用，**此时代码态是未知的而不是错的**；拒绝在度量
          前继续，因为此刻测出来的数字会被当成结论记进账本

        尚无账本（首轮还没 keep 过）时判一致：基线态本身就是起点。
        """
        recorded = EffectiveState.read(self.run_dir)
        if recorded is None and not observe.patch_half_applied(self.run_dir):
            return  # 无账本且无在途 patch：没什么可对的，不写噪声
        baseline = self._read_baseline()
        actual = observe.observe(
            self.run_dir,
            repo_dir=(recorded.source or {}).get("repo") if recorded else None,
            recorded=recorded,
            bench_lock=baseline.get("bench_lock") or {},
        )
        verdict = effective.compare(recorded, actual)
        self._write_effective_reconcile(verdict, actual, report)
        if verdict.needs_block:
            report.effective_undecidable.append(verdict.detail)
        elif not verdict.is_consistent:
            report.effective_mismatches.extend(verdict.mismatches)

    def _read_baseline(self) -> dict[str, Any]:
        """出：基线产物内容；不可读时为空字典。"""
        path = self.run_dir / "baseline" / "baseline.json"
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        return data if isinstance(data, dict) else {}

    def _write_effective_reconcile(
        self,
        verdict: Any,
        actual: dict[str, Any],
        report: ReconcileReport,
    ) -> None:
        """落盘对账结论与观测值。

        入：``verdict`` 对账结论、``actual`` 本次观测值、``report`` 校准报告。出：无。

        **必须落盘**：阶段出口判定是纯函数不做 IO，而对账要跑 git 与算摘要；两者
        经产物相接。观测值一并留下，因为"它当时量到了什么"是事后唯一能复查的依据。
        """
        payload = {
            "status": verdict.status,
            "mismatches": list(verdict.mismatches or []),
            "detail": verdict.detail,
            "observed": actual,
            "checked_at": _now().isoformat(),
        }
        path = self.run_dir / EFFECTIVE_RECONCILE_REL_PATH
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_json(path, payload)
        except OSError as exc:
            report.failures.append(
                f"生效态对账结论落盘失败（{type(exc).__name__}: {exc}）——"
                "阶段判定将读不到本次对账"
            )

    def _service_pid(self) -> int | None:
        """出：本 run 服务的进程号；无 PID 文件或进程已退出时为 None。

        只读本 run 自己的 PID 文件——禁止按 argv 模式匹配（控制面自身的命令行里就带
        vllm 字样）。进程已退出时返回 None，由采样侧记成"未采到"而非 0。
        """
        pid_file = self.run_dir / "baseline" / "serve.pid"
        try:
            pid = int(pid_file.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            return None
        return pid if pid > 0 and _pid_alive(pid) else None

    def _read_health_history(self) -> list[dict[str, Any]]:
        """出：已落盘的采样历史（最早在前）；无文件或不可解析时为空列表。"""
        path = self.run_dir / health.HEALTH_REL_PATH
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        samples = data.get("samples") if isinstance(data, dict) else None
        return [s for s in samples or [] if isinstance(s, dict)]

    @staticmethod
    def _baseline_rss(history: list[dict[str, Any]]) -> float | None:
        """入：``history`` 采样历史。出：最早一次采到的服务 RSS；没有则 None。

        取**最早**一次而非上一次：相邻两次的差被噪声淹没，而"相对起点涨了多少"才是
        内存膨胀的信号。
        """
        for item in history:
            value = (item.get("values") or {}).get("service_rss_mb")
            if isinstance(value, (int, float)) and value > 0:
                return float(value)
        return None

    def _write_health(
        self,
        result: health.HealthSample,
        history: list[dict[str, Any]],
        report: ReconcileReport,
    ) -> None:
        """落盘最新采样与历史。

        入：``result`` 本次采样、``history`` 已有历史、``report`` 本次校准报告。出：无。

        落盘失败只记进 ``failures``：采样是诊断，它写不下去不该中断 tick——而且写不
        下去本身往往正是磁盘告警要说的那件事。
        """
        payload = {
            "latest": result.to_dict(),
            "samples": [*history, result.to_dict()][-health.HEALTH_HISTORY_MAX :],
        }
        path = self.run_dir / health.HEALTH_REL_PATH
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_json(path, payload)
        except OSError as exc:
            report.failures.append(
                f"健康快照落盘失败（{type(exc).__name__}: {exc}）——"
                "阶段判定将读不到本次采样"
            )
