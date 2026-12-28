"""协调器：驱动整个优化循环的 tick 循环。

每个 tick 依次做五件事：

1. **校准**——清理上次异常退出留下的残留（死任务、过期租约、孤儿服务）。
2. **规划**——问阶段处理器当前该派什么任务。
3. **执行**——派发并执行本 tick 的任务。
4. **冻结判定输入**——这是整个循环唯一的产物读取点。
5. **判定与迁移**——纯函数算出下一阶段，经迁移栅栏写入。

循环在三种情况下结束：进入终态、进入阻塞态等待人工处置、或到达交接点。

**交接点**是 P1 的分期接入方式：归因、算子调优与回灌仍由原 AI 会话承担，协调器
推进到这些阶段的入口即暂停并返回，由调用方转交 AI 会话；AI 完成后把产物落在同一
目录，再以 ``resume`` 续跑。这样确定性阶段先行接管，不必等全部阶段改造完成。

**一个 tick 只推进一步**。任务规划每次只返回一步，判定在任务执行后立即进行。如此
任一步失败都能被独立观察，中断后也只会重做最后一步。
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tuner import ladder, process
from tuner.domains.result import delivery_status, load_result_proposals, proposal_refs
from tuner.executors import register_all
from tuner.executors import report as report_exec
from tuner.executors.base import ExecutorDeps
from tuner.phases import domain_chain
from tuner.phases import domain_machine as dm
from tuner.phases import handlers
from tuner.phases import model as pm
from tuner.phases.machine import (
    IllegalTransition,
    PhaseMachine,
)
from tuner.phases.predicates import (
    decide_next_phase,
    freeze_predicate_inputs,
)
from tuner.resources.leases import ResourceManager
from tuner.state import health
from tuner.state.artifacts import (
    MAX_BACKUP_BYTES,
    ArtifactStore,
)
from tuner.state.checks import run_world_checks
from tuner.state.progress import KEY_OF_PHASE, RunProgress, output_text
from tuner.state.reconcile import Reconciler
from tuner.state.store import StateStore
from tuner.tasks.dispatcher import Dispatcher, ExecutorRegistry

if TYPE_CHECKING:
    from tuner.tasks.model import Task, TaskResult

__all__ = ["Coordinator", "TickOutcome", "RunOutcome"]

# 单个阶段内允许的连续空转 tick 数。既无任务可派、出口谓词也不放行时，继续转下去
# 不会有任何进展，到达上限即判阻塞，避免无声空转耗尽预算。
MAX_IDLE_TICKS = 3

# 同一动作在同一阶段同一轮内允许的失败次数。派发层已对基础设施类失败重试过，仍
# 反复失败说明问题不在偶发因素；规划器每 tick 会重派同一步，若不设限会一直空转。
# v7 S2b 起「失败次数」指 L4 熔断账：L1–L3 经 ladder.breaker_rows 摘出（L2 崩溃
# 残留连簇摘首笔、L3 停派窗族整族）——判据单源见 ladder.py。
MAX_KIND_FAILURES = 3

# 基准连败的窗与弃阈值移居子状态机（``om.BENCH_FAILURES_TO_WINDOW`` /
# ``BENCH_FAILURES_TO_REJECT``，#51）：窗开在量具身份键控上，弃候选
# （``build_failed``）键控在同一身份上——两处阈值必须同源，分裂会漂成
# "窗开了弃不掉"或"弃了却从没开过窗"

# 对踢熔断阈值（#32 兜底）：同一 ``(from, to, reason)`` 且轮号未动的迁移出现到
# 第 3 次即拦下交人工。真机 286 次来回里零任务执行、每 tick 一次迁移，phase_decision
# 算进展、idle 永不触发——本该 3 次就停。轮号未动这个条件（见
# ``PhaseMachine.pingpong_streak``）把合法的多次换候选（每次换轮=结构性进展）与
# 死旋分开，不误伤
PINGPONG_LIMIT = 3

# 同一动作允许的排队任务数。正常情况下规划器每次只排一条、当 tick 即执行，故排队
# 数应为 0；出现积压说明执行被反复挡回（资源长期不可得等），继续排只会无界增长。
MAX_QUEUED_PER_KIND = 2

# closed 收口前活域 agent 的优雅退场窗（秒）。brief 承诺的是「发车时刻已验
# 零」而非独占——上一域 agent 可能还在退场/收尾，收口判定成立时给它有界的
# 自主退场时间，窗尽走统一收队梯再收口。与 ``tuner stop --grace`` 缺省 40s
# 同源（停机预算上界：落账＋收队＋停服梯）；参数键 ``close_agent_grace_s``
# 可覆写（run 级参数面，不进 CLI——收口节奏不属日常操作面）。
CLOSE_AGENT_GRACE_S = 40.0

# 冻结判定输入时跳过大文件的哈希复算。
MAX_VERIFY_BYTES = MAX_BACKUP_BYTES


@dataclass
class TickOutcome:
    """一个 tick 的结果。

    ``progressed`` 表示本 tick 是否有实际进展（派了任务或发生了迁移）；
    ``stop_reason`` 非空表示循环应结束，取值为 ``closed`` / ``blocked`` /
    ``handoff`` / ``stalled`` / ``budget_exhausted``（``paused`` 由循环边界的
    暂停检查产生，不出现在 tick 结果里）。
    """

    phase: str
    round_no: int
    tasks: list[str] = field(default_factory=list)
    transition: str | None = None
    progressed: bool = False
    stop_reason: str | None = None
    detail: str = ""


@dataclass
class RunOutcome:
    """一次 ``run`` 调用的结果。

    ``stop_reason`` 说明循环为何结束（``paused`` = 收到暂停请求在 tick 边界停泊，
    resume 即续跑）；``handoff_phase`` 在交接点停止时给出待接管的阶段，调用方
    据此转交 AI 会话。
    """

    phase: str
    round_no: int
    ticks: int
    stop_reason: str
    detail: str = ""
    handoff_phase: str | None = None
    # blocked 停泊时的阻塞码（其余停法为 None）：CLI 据此把处置指向正确的门——
    # BLOCKED_ENV 的出路是 retest（resume --unblock 只会回流一圈再停回来），
    # 产物类阻塞才是 --unblock 的领地
    blocked_reason: str | None = None


class Coordinator:
    """优化循环的驱动者。

    入参 ``run_dir`` 为产物根目录，``run_id`` 为 run 标识；``params`` 为 run 级参数
    （轮次上限、目标收益、数据集路径等），由阶段处理器按需取用；``deps`` 为执行器
    依赖，测试可注入假脚本与假服务。
    """

    def __init__(
        self,
        run_dir: Path,
        run_id: str,
        *,
        params: dict[str, Any] | None = None,
        deps: ExecutorDeps | None = None,
        store: StateStore | None = None,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.run_id = run_id
        self.reject_retired_run_before_open(self.run_dir)
        self.params = params or {}
        self.store = store or StateStore(self.run_dir, run_id)
        self.deps = deps or ExecutorDeps(run_dir=self.run_dir)
        # 独立审查者经 run 级参数注入（与 ``agent_runner`` 同一条路：它是可调用
        # 对象，进不了控制态，只能由命令行在本进程里给）。**不覆盖已有的**：
        # 显式传进来的 deps 优先，便于回放与合成测试各自接自己的审查者。
        if self.deps.critic is None and callable(self.params.get("critic")):
            self.deps.critic = self.params["critic"]
        self.resources = ResourceManager()
        self.artifacts = ArtifactStore(self.run_dir, self.store)
        self.registry = ExecutorRegistry()
        register_all(self.registry, self.deps)
        self.dispatcher = Dispatcher(
            self.run_dir,
            self.store,
            self.resources,
            self.registry,
            artifacts=self.artifacts,
        )
        self.reconciler = Reconciler(self.run_dir, self.store, resources=self.resources)
        self.machine = PhaseMachine(
            self._load_phase_state(),
            on_event=self._emit_phase_event,
            cancel_queued=self.dispatcher.cancel_queued,
            running_count=self.dispatcher.running_count,
        )
        self._idle_ticks = 0
        # 已完成的 tick 数——崩溃兜底（:meth:`run` 的异常面）要用它报进度，
        # 故存在实例上而非只作循环局部变量
        self._ticks_done = 0
        # 代码身份要**尽早**算：进程刚 import 完，磁盘上的文件还没机会被换掉。
        # 放到 tick 里算就会算成"当前磁盘"而不是"本进程跑的那份"。
        self._code = self._observe_code_identity()
        # 复用与失败计数同一条分界语义（见 _observe_code_identity）：旧代码判下
        # 的成功不算这份代码的账——装新代码后同参数须真执行，而不是把旧判据
        # 钦定的结论再复用一遍。观测在 machine 构造之后（code_change 事件要记
        # 当前阶段），赋值在任何派发之前（run 之前），无竞态
        self.dispatcher.code_boundary = str(self._code.get("since") or "")
        # 进度文件（run 根 state.json，展示面）：起跑/resume 即装载；顶层
        # current_phase 与机器相位不符（新 run、或 resume 到另一相位）时补
        # enter，保证读方（pane attach）从第一拍起就能读到「现在在哪一步」。
        # BLOCKED 无目录条目（不是步骤），不在此列——被阻塞 phase 的条目
        # 原样保留。与 WorkflowState 快照同住一个文件、各写各的键。
        self.progress = RunProgress.load(
            self.run_dir,
            run_id=run_id,
            model=str(self.params.get("model") or ""),
        )
        progress_key = KEY_OF_PHASE.get(self.machine.phase)
        if progress_key is not None and self.progress.current_phase != progress_key:
            self.progress.enter(self.machine.phase)
        # 上游 PR #29：run 根 state.json 的 Workflow 快照（contract/相位/基线/
        # current_best），构造时写首帧；此后每 tick 的 finally、停泊与收口
        # 各重投影一次（fail-soft）。
        self._refresh_workflow_state()

    # ------------------------------------------------------------ 循环

    def run(
        self, *, max_ticks: int | None = None, deadline: float | None = None
    ) -> RunOutcome:
        """驱动循环直至结束。

        入：``max_ticks`` 测试可显式设置 tick 数上限；默认由阶段条件结束。
        ``deadline`` 预算参考时刻（``time.monotonic`` 基准）；角色预算采用协作收尾，
        不在主循环按此时刻终止角色。
        出：:class:`RunOutcome`。

        **异常兜底**：循环里任何没被下层接住的异常都在此收口为
        ``crashed``（而不是让它穿过 run 冒到 CLI）。理由是 run 的收尾是
        一整套记账——``run_stopped`` 事件、runs 行的 ``stop_reason``、
        停服释放卡与端口（见 :meth:`_record_stop`）。异常穿出去时这三件
        一件都不发生：盘上看这个 run 还"在跑"（stop_reason 为空）、卡和
        端口还占着、事件流里没有任何交代，而进程其实已经没了——与挂死
        的现场特征一模一样，排查时先要花时间区分这两种。收口成 crashed
        后这些照常做，原始 traceback 进停泊文案，``resume`` 可续（崩溃
        不是人工门禁，不需要 ``--unblock``）。

        **停机信号**：SIGTERM/SIGINT 经 :mod:`tuner.graceful_stop` 翻译成
        ``StopRequested`` 在此收口为 ``stopped``（人/停机闸要求停＝落账走人，
        与 crashed 同款收尾面；tick 可达分钟到小时级，抛异常经 PEP 475
        秒级打断阻塞中的 syscall，不等 tick 边界）。Windows 无温和信号不装
        （行为退回现状）；``SystemExit`` 仍不接——运行时要求走人按原样冒出去。
        """
        from tuner import graceful_stop
        from tuner.graceful_stop import StopRequested

        installed = graceful_stop.install()
        try:
            return self._run_loop(max_ticks=max_ticks, deadline=deadline)
        except StopRequested as sig:
            # 人/停机闸要求停：落账在先（亚秒）、收队在后（fail-soft 分段，
            # 见 _stop_gracefully）；第二击信号已在 handler 还原 SIG_DFL＝硬死逃生门
            detail = (
                f"收到信号 {sig.signum}，run 按人工硬停收口"
                "（已收队子进程、停服、放租约）——resume 可续"
            )
            self._stop_gracefully(detail)
            return RunOutcome(
                self.machine.phase,
                self.machine.round_no,
                self._ticks_done,
                "stopped",
                detail,
            )
        except Exception as exc:  # noqa: BLE001 - 收口面：任何漏网异常都要落账
            from tuner.budget import BudgetInsufficient
            if isinstance(exc, BudgetInsufficient):
                self._record_stop("budget_insufficient", str(exc))
                return RunOutcome(self.machine.phase, self.machine.round_no, self._ticks_done,
                                  "budget_insufficient", str(exc))
            return self._crashed_outcome(exc)
        finally:
            if installed:
                graceful_stop.uninstall()

    def _crashed_outcome(self, exc: Exception) -> RunOutcome:
        """入：``exc`` 冒到 :meth:`run` 的异常。出：``crashed`` 的 RunOutcome
        （已落 ``run_stopped`` 事件、runs 行 stop_reason 与停服释放）。

        落账本身可能再炸（库坏、盘满）——那时不让它盖住原始异常：记账失败
        只是少了档，而调用方拿不到真死因才是排查的死路。
        """
        import traceback

        summary = f"{type(exc).__name__}: {exc}"
        detail = (
            f"tick 循环未捕获异常，run 按 crashed 收口（已停服释放卡与端口）：{summary}\n"
            f"{traceback.format_exc()[-1500:]}"
            "——排查后 resume 续跑（崩溃不是人工门禁，无需 --unblock）"
        )
        try:
            self._record_stop("crashed", detail)
        except Exception:  # noqa: BLE001 - 记账失败不许盖住原始死因
            pass
        return RunOutcome(
            self.machine.phase,
            self.machine.round_no,
            self._ticks_done,
            "crashed",
            detail,
        )

    def _run_loop(
        self, *, max_ticks: int | None = None, deadline: float | None = None
    ) -> RunOutcome:
        """:meth:`run` 的循环体（异常兜底在调用方）。"""
        ticks = 0
        self._ticks_done = 0
        # 总预算用于后续发车判定与观察，不能在此截断正在运行的角色。
        self._run_deadline = deadline
        minutes = self.params.get("budget_minutes")
        if minutes is None:
            minutes = (self._load_resolved().get("time_budget") or {}).get("total_minutes")
        if minutes is not None:
            created = datetime.fromisoformat(self.store.get_run()["created_at"]).timestamp()
            deadline = time.monotonic() + float(minutes) * 60 - (time.time() - created)
            self._run_deadline = deadline
        # Resume the pane state together with the business loop.
        self.progress.set_status("running")
        # 入口即一个 tick 边界：合法的暂停请求在此停泊（含 spawn 后立刻 pause 的
        # 竞态情形）；死进程遗留的请求（pid 对不上）在此收尸——resume 不被旧请求绊住
        paused = self._consume_pause_request(ticks)
        if paused is not None:
            return paused
        while max_ticks is None or ticks < max_ticks:
            paused = self._consume_pause_request(ticks)
            if paused is not None:
                return paused
            ticks += 1
            outcome = self.tick()
            self._ticks_done = ticks
            if outcome.stop_reason:
                return RunOutcome(
                    outcome.phase,
                    outcome.round_no,
                    ticks,
                    outcome.stop_reason,
                    outcome.detail,
                    handoff_phase=(
                        outcome.phase if outcome.stop_reason == "handoff" else None
                    ),
                    blocked_reason=(
                        self.machine.state.blocked_reason
                        if outcome.stop_reason == "blocked"
                        else None
                    ),
                )
        self.progress.set_status("tick_limit")
        return RunOutcome(
            self.machine.phase,
            self.machine.round_no,
            ticks,
            "tick_limit",
            f"已达 tick 上限 {max_ticks}",
        )

    def _consume_pause_request(self, ticks: int) -> RunOutcome | None:
        """消费暂停请求：归属本进程就停泊，别人的（进程已死遗留）就收尸。

        入：``ticks`` 已完成的 tick 数。出：停泊时的 :class:`RunOutcome`；无请求
        或不归本进程时为 None（后者顺手删除请求文件）。

        暂停是协作式的：控制文件（``state/pause.request``，见 :mod:`..process`）
        平台中立、跨进程，tick 边界检查生效——tick 可为分钟到小时级（基线、
        agent 调起都在 tick 内），等不及的人走 ``stop`` 硬停。停泊发生在边界上，
        **已完成的 tick 不重跑**：resume 从下一个 tick 继续，与中断恢复同一入口。
        """
        path = self.run_dir / process.PAUSE_REQUEST_NAME
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None  # 没有请求文件（或读不了）不拦循环
        if isinstance(data, dict) and data.get("pid") not in (None, os.getpid()):
            # 归属别的 pid：那是给一个已死进程的请求，本进程只是替它收尸
            path.unlink(missing_ok=True)
            return None
        path.unlink(missing_ok=True)
        detail = "收到暂停请求，在 tick 边界停泊（已完成的 tick 不重跑）"
        self._record_stop("paused", detail)
        return RunOutcome(
            self.machine.phase, self.machine.round_no, ticks, "paused", detail
        )

    def tick(self) -> TickOutcome:
        """Run one control tick and publish its observational snapshot."""
        try:
            return self._tick()
        finally:
            self._refresh_workflow_state()

    def _refresh_workflow_state(self, *, dispatched_step: str | None = None) -> None:
        from tuner.state.workflow import WorkflowState

        phase = self.machine.state.to_dict()
        run = self.store.get_run() or {}
        phase["stop_reason"] = phase.get("stop_reason") or run.get("stop_reason")
        best_records = [metrics["workflow_best"] for row in self.store.tasks_by_state("succeeded")
                        if row["kind"] == "domain.collect"
                        and (metrics := self.store.task_metrics(row["task_id"])) and metrics.get("workflow_best")]
        running = self.store.tasks_by_state("running")
        current_step = running[-1]["kind"] if running and phase["phase"] not in {"BLOCKED", "CLOSE"} else None
        if dispatched_step is not None and phase["phase"] not in {"BLOCKED", "CLOSE"}:
            current_step = dispatched_step
        WorkflowState(self.run_dir).refresh(phase, best_records=best_records, current_step=current_step)

    def _tick(self) -> TickOutcome:
        """执行一个 tick。

        入：无。出：:class:`TickOutcome`。
        本方法不抛异常——任务失败、判定阻塞都表现为结果中的状态，使循环本身不会
        因单步失败而中断。
        """
        phase = self.machine.phase
        round_no = self.machine.round_no
        outcome = TickOutcome(phase=phase, round_no=round_no)

        # 1. 校准：清理上次异常退出的残留
        report = self.reconciler.run()
        if self._post_run_pending(outcome):
            return outcome
        if report.acted:
            outcome.detail = f"校准处置 {report.summary()}"
        # Old checkpoints may contain queued collection jobs. Retiring a phase
        # must retire its pending work too, otherwise the transition barrier holds.
        for row in self.store.tasks_by_state("queued"):
            if str(row.get("kind", "")).startswith("profile."):
                self.store.update_task(row["task_id"], state="cancelled",
                                       finished_at=datetime.now(timezone.utc).isoformat())
                self.store.append_event("task_cancelled", {"task_id": row["task_id"],
                    "kind": row["kind"], "reason": "profiling is owned by roles"},
                    phase=phase, round_no=round_no)

        # 2. 五查（世界重推导，每 tick 一次）：服务进程／DB 在飞／卡与端口／
        #    树账／预算。结果落 state/world_checks.json（覆盖写），冻结面读它
        #    落 additive 键——采集一个 tick 一次、判定按需读产物，与 health.json
        #    同纪律。预检后不因端口归属不明停车。角色接手期间不探端口，
        #    端口可能被角色合法占用。
        # token 预算账（token_budget_design.md）：每 tick 头幂等
        # ensure——resolved.json 在 env 相位之后才存在，YAML 里的预算只有从第二个
        # tick 起才取得到。CLI 覆盖 YAML；既有账沿用（resume 语义）；fail-open：
        # 预算是观察面，坏配置落事件后按无预算继续，不拦 run。
        from tuner import token_budget
        try:
            token_budget.ensure(self.run_dir, self._load_resolved(), self.params)
        except (ValueError, OSError) as exc:
            self.store.append_event(
                "token_budget_invalid",
                {"error": str(exc)},
                phase=phase,
                round_no=round_no,
            )
        run_world_checks(
            self.run_dir,
            intent_mode=self.params.get("intent_mode", "full_loop"),
            reconcile_report=report,
            deadline=getattr(self, "_run_deadline", None),
            leased_handoff_active=self._leased_handoff_active(),
            runner=self.reconciler.command_runner,
        )

        # objective 快速通道已随 --goal 下线整段删除（11-25 D5）：编排层不再
        # 有"目标达成即收口"的判据，收口由链尽/收益枯竭/候选枯竭/轮数/预算承担。

        # 3. 域相位由子状态机推进（kernel 相位同为域相位——11-19 收归域链）；
        # 其他相位直接规划。
        inputs = self._freeze(phase, round_no)
        if pm.is_domain_phase(phase):
            self._ensure_domain_state(round_no, phase)
            self._advance_domain_state(round_no, phase)
            inputs = self._freeze(phase, round_no)
        context = self._plan_context(phase, round_no, inputs)
        planned = self._dispatch_planned(outcome, context)
        if planned == "yield":
            return outcome

        # 5. 任务执行后重新冻结：产物已变，判定须基于最新事实
        if outcome.tasks:
            inputs = self._freeze(phase, round_no)

        # 轮件缺失时以规划器已走到最后一步为准，不能把缺测当成实测成功。
        if phase in (pm.BASELINE, pm.FINAL_BENCH):
            inputs["measurement_settled"] = planned == "none"
        if inputs.get("port_held_by_other") and phase not in (pm.INIT, pm.PREFLIGHT):
            logging.getLogger(__name__).warning("端口归属未确认，保留原进程，继续调度 %s", phase)
        # 6. 判定与迁移
        decision = decide_next_phase(inputs)
        if decision is None:
            if pm.is_domain_phase(phase) and not outcome.tasks:
                if self._domain_can_advance(round_no, phase):
                    return outcome
                # 瞬时网关错误的退避是有界等待，不能被连续空转熔断抢先结束。
                if inputs.get("domain_state") == dm.DOMAIN_SPAWN:
                    remaining = context.gateway_backoff_remaining_s("domain.collect")
                    if remaining > 0:
                        self._idle_ticks = 0
                        time.sleep(min(1.0, remaining))
                        return outcome
            return self._handle_idle(outcome)
        return self._apply_decision(outcome, decision, phase)

    # ------------------------------------------------------------ 内部

    def _apply_decision(
        self, outcome: TickOutcome, decision: Any, phase: str
    ) -> TickOutcome:
        """执行一次迁移并把结果写入 tick 结果。

        入：``outcome`` 本 tick 结果、``decision`` 出口判定、``phase`` 迁移前的阶段。
        出：补充了迁移与停止原因的同一对象。迁移前先过栅栏与对踢熔断；非法迁移按
        阻塞处理而非抛出，使循环不因单步错误中断。
        """
        self._idle_ticks = 0
        # 对踢熔断：同形态迁移在对踢串里已是第 PINGPONG_LIMIT 次，
        # 不再执行，改判 BLOCKED 交人工。对踢串里零任务执行、每 tick
        # 一次迁移即算进展——idle 拦不住它，只有这里拦得住
        if decision.target != pm.BLOCKED and self.machine.pingpong_streak(
            decision
        ) >= PINGPONG_LIMIT - 1:
            detail = (
                f"对踢熔断：{phase} → {decision.target}（{decision.reason}）已是"
                f"第 {PINGPONG_LIMIT} 次同形态迁移，且轮号未动、期间无结构性进展。"
                "两边的门禁各自成立却互相触发，机器无法自行脱身，转人工对账。"
            )
            blocked = pm.Decision(
                target=pm.BLOCKED,
                reason="pingpong_blocked",
                detail=detail,
                blocked_reason="BLOCKED_RECONCILE",
            )
            return self._apply_decision(outcome, blocked, phase)
        if not self.machine.barrier(decision.target):
            outcome.detail = "迁移栅栏推迟：仍有任务在执行"
            return outcome
        source_round = self.machine.round_no
        try:
            self.machine.advance(decision)
        except IllegalTransition as exc:
            outcome.stop_reason = "blocked"
            outcome.detail = f"非法迁移：{exc}"
            self._record_stop("blocked", outcome.detail)
            return outcome

        self._persist_phase_state()
        outcome.transition = f"{phase} → {decision.target}"
        outcome.progressed = True

        # 进度文件：一次迁移两笔——源 phase 出口收笔、目标 phase 入口开笔。
        # BLOCKED 不是步骤：目标为 BLOCKED 时源条目记 blocked、不开新笔
        self._progress_transition(phase, decision, source_round)

        if pm.is_domain_phase(phase) and decision.target == pm.FINAL_BENCH:
            self._await_agent_retreat_on_close()
        if decision.target == pm.CLOSE:
            # 收口等活 agent（121 刀 4a）：收口判定成立时上一域 agent 可能
            # 还在退场——有界窗给它自主收尾，窗尽走 closed 扫荡强收。不再
            # 出现「收口 22 秒后 agent 起新部署占满卡面」的形态；窗在终报
            # 生成之前，窗内交卷的 result 终报也吃得到。
            self._await_agent_retreat_on_close()
            # 终报内联生成（0.5B 断链修复，用户拍板方案 A）：收口当刻由代码从
            # 盘上产物确定性拼装 final_report.md——零 LLM 零会话零提案。旧路
            # report.final 是活死条目：目录有条目、执行器有注册，但 CLOSE 不在
            # 任何角色的承接面里，无人能提案，0.5B 收口后终报从未生成。
            # fail-soft：终报缺失不该让 run 收不了口，失败只记入 detail 留痕
            ok, note = report_exec.write_final_report(
                self.run_dir,
                stop_reason=decision.reason,
                based_on_round=source_round,
            )
            if ok:
                # 终报不走任务派发（内联生成），checklist 由这里手动收账
                self.progress.finish_step("final_report", "done", "终报已生成")
            outcome.stop_reason = "closed"
            outcome.detail = (
                decision.reason
                if ok
                else f"{decision.reason}；终报生成失败：{note}"
            )
            # 收口即停服（同批修）：此前本分支只置位即返回——run_stopped 事件、
            # run 行 stop_reason 与服务/租约回收全不发生，而 CLOSE tick 永远不
            # 来（run 循环见 stop_reason 即退出），0.5B 收口后服务占着共享集群
            # 的卡直到人工发现。语义红线不变：停服失败不影响收口结论——
            # _release_service 吞 OSError 不上抛
            self._record_stop("closed", decision.reason)
        elif decision.target == pm.BLOCKED:
            outcome.stop_reason = "blocked"
            outcome.detail = decision.detail or decision.reason
            self._record_stop("blocked", outcome.detail)
        return outcome

    def _progress_transition(
        self, source: str, decision: Any, source_round: int
    ) -> None:
        """把一次相位迁移写进进度文件（state.json）。

        离开相位时保留单域失败状态。后续阶段独立进入，不继承这个状态。
        """
        status = "blocked" if decision.target == pm.BLOCKED else "done"
        if status == "done" and pm.is_domain_phase(source):
            if decision.predicate_inputs.get("round_outcome") in {"failed", "needs_input", *dm.SITE_BLOCKED_OUTCOMES}:
                status = "failed"
        self.progress.finish(source, decision.reason, round_no=source_round, status=status)
        self.progress.enter(decision.target)

    def _progress_note(self, kind: str, result: Any, repeat: Any = None) -> None:
        """任务执行后向进度文件当前条目收账。

        入：``kind`` 任务种类、``result`` 派发结果、``repeat`` 轮次兜底（失败
        的 TaskResult 不携带 metrics，轮次从任务参数传入）。出：无。成功/失败
        都记（失败一行同样有信息量），blocked 跳过（资源推迟，不是事实）；
        checklist 相位（非 agent）由 :meth:`RunProgress.task_result` 改步骤
        状态，其余相位落 outputs 事件流——分派在 progress 内部，此处不感知。
        展示面不拦业务：progress 模块内部已吞 OSError。
        """
        status = str(getattr(result, "status", "") or "")
        if status == "blocked":
            return
        self.progress.task_result(
            kind,
            "done" if status == "succeeded" else "failed",
            output_text(kind, result, repeat=repeat),
            metrics=getattr(result, "metrics", None) or None,
            repeat=repeat,
        )

    def _observe_code_identity(self) -> dict[str, Any]:
        """登记本进程执行的那份代码，并在代码变化时落下失败计数的分界点。

        入：无。出：:func:`codeid.observe` 的结果。

        换了代码之后旧的失败不该再算在新代码头上——``MAX_KIND_FAILURES`` 要拦的是
        "再试多少次结果都一样"，而这句话只在代码没变时为真。真机上一次完整白跑就
        栽在这儿：四个任务由旧代码派出、必然失败，修好之后那 4 次仍压在计数里。

        身份算不出来时不设分界点（``since`` 为空 → 全部历史照算）。宁可多算：少算
        的后果是一个必然失败的任务无限重试，而那道护栏失效时不报错。
        """
        from datetime import datetime, timezone

        from tuner.state import codeid

        info = codeid.observe(
            self.run_dir, now=datetime.now(timezone.utc).isoformat()
        )
        if info.get("changed"):
            self.store.append_event(
                "code_change",
                {
                    "code_id": info.get("code_id"),
                    "previous": info.get("previous") or "",
                    "package": info.get("package"),
                    "failures_counted_since": info.get("since"),
                },
                phase=self.machine.phase,
                round_no=self.machine.round_no,
            )
        return info

    def _repeated_failures(self, phase: str, round_no: int, kind: str) -> int:
        """入：``phase`` 阶段、``round_no`` 轮号、``kind`` 动作类型。
        出：该动作在此阶段此轮内的失败次数。

        用于区分偶发失败与确定性失败：前者下个 tick 重试即可，后者再试多少次结果
        都一样，应转阻塞交人工处置。

        **只数当前这份代码产生的失败**：代码换过时分界点之前的失败不计入（见
        :meth:`_observe_code_identity`）。没有分界点时数全部——这是降级方向。

        **只数最近一次解除阻塞之后的失败**（11-08 件1）：``--unblock`` 是人工
        断言「阻塞条件已变」，与代码分界同一条纪律——旧失败不该压在重试头上。
        真机 r11 实锤：计数跨 unblock 累计 3→4，解除后第一次重试当场再熔断、
        零 agent 会话，量具修复环（#51/#53 窗）结构性轮不到开。两条分界取
        较晚者（``_failure_account_since``）。

        **点名快照优先于时刻**（件1 时钟粒度补刀）：``run_unblocked`` 事件随带
        解除时刻已在账的失败行 id 快照（见 :meth:`unblock`），此处按行身份排除
        ——确定的旧账排确定的名。时刻判法（``>=`` 严侧）在时钟粒度内会 tie，
        本机实测 ``datetime.now`` 量化步长毫秒级，tie 时把确定的旧账数进新账、
        修复窗被同一毫秒内的旧账吃掉；按行身份判不受时钟粒度影响。事件无
        快照键（b592e2e 时代老事件）或格式坏时 ``_unblock_stale_ids`` 返 None，
        回退纯时刻判法——宁多算不赦免的严侧兜底不翻版。

        **熔断只对 L4 累计**（v7 S2b 异常梯）：账面边界过滤后幸存的行再过
        :func:`ladder.breaker_rows`——L2（``dead_holder`` 崩溃残留）连簇摘首笔
        （清理重建的重试凭据）、L3（停派窗族）整族摘出。梯级判据与账面规则
        单源在 :mod:`tuner.ladder`。返回值因此是 **L4
        熔断账**，不是该键失败行的原始条数——离线对账时以事件计数为准、
        DB 行数对梯面解释。
        """
        from tuner.state import codeid

        rows = [
            row
            for row in self.store.tasks_by_state("failed")
            if row.get("phase") == phase
            and int(row.get("round_no") or 0) == round_no
            and row.get("kind") == kind
        ]
        # 人工硬停产生的失败不进熔断账：死因是人的动作（任务 metrics 带
        # stopped_by_human——停机收队路径的来源标记），不是环境/量具的
        # 失败模式——反复手动停不该被 L4 当成「同一种失败烧三次」熔断
        rows = [
            row
            for row in rows
            if not self.store.task_metric(row["task_id"], "stopped_by_human")
        ]
        stale = self._unblock_stale_ids()
        if stale:
            rows = [row for row in rows if row.get("task_id") not in stale]
        survived = codeid.rows_since(rows, self._failure_account_since())
        return len(ladder.breaker_rows(survived))

    def _unblock_stale_ids(self) -> set[str] | None:
        """出：最近一次 ``run_unblocked`` 点名的旧失败行 id 集；无键/格式坏＝None。

        解除分界的第一判据：按行身份判「解除前已在账」——确定事实，不受
        时钟粒度影响（时刻判法退居兜底与老事件回退面，见
        :meth:`_failure_account_since`）。最近一次事件的键说了算：失败行是
        终态行，最近快照仍含全部历史残留，更早的解除被更近的盖住；键不在
        （b592e2e 时代老事件）或格式坏＝None，消费方回退时刻判法＝严侧
        兜底，不翻版不炸老 run。
        """
        stale: Any = None
        for row in self.store.events(event_type="run_unblocked"):
            payload = row.get("payload") or {}
            stale = payload.get("stale_task_ids")
        if not isinstance(stale, list):
            return None
        return {str(item) for item in stale}

    def _failure_account_since(self) -> str:
        """出：失败计数起算时刻——代码分界与最近一次 ``run_unblocked`` 的较晚者。

        解除断点读事件 ts。它与任务行 ``finished_at`` 出自同一进程 lineage 的
        UTC ISO 时钟，没有 codeid 注释里那种跨进程对时问题；解析不了的断点
        不认——宁多算不赦免，与 ``codeid.rows_since`` 的严侧同向。

        【件1 时钟粒度补刀后定位】本时刻判法对 unblock 分界退居兜底与老事件
        回退面：新面 ``run_unblocked`` 事件的**点名快照**（``stale_task_ids``）
        才是解除分界的第一判据——时刻在时钟粒度内会 tie（本机量化步长毫秒级），
        tie 时严侧 ``>=`` 把确定在解除前的旧账数进新账；快照键缺（老事件）时
        本判法即全权接管，行为与 b592e2e 原面零回退。代码分界不涉 unblock，
        仍由本判法独立承担。
        """
        from datetime import datetime

        boundary = str(self._code.get("since") or "")
        for row in self.store.events(event_type="run_unblocked"):
            ts = str(row.get("ts") or "")
            if not ts:
                continue
            try:
                later = datetime.fromisoformat(ts)
            except ValueError:
                continue
            if not boundary:
                boundary = ts
                continue
            try:
                current = datetime.fromisoformat(boundary)
            except ValueError:
                boundary = ts
                continue
            if later > current:
                boundary = ts
        return boundary





    # ------------------------------------------- 域子状态机（SB2 ⑧：op 版镜像）

    def _domain_registry(self) -> tuple[Any, list[Any]]:
        """返回内置 agent 登记表；跳过名单决定在场槽位（kernel 也可跳过）。"""
        from tuner.domains import registry as dreg

        registry = dreg.builtin_registry(skip=self._skip_domains())
        plan = self._round_plan()
        if plan is not None:
            registry = dreg.DomainRegistry({s: e for s, e in registry.entries.items()
                                           if s in plan["allocations"] and not plan["allocations"][s].get("skipped", False)})
        return registry, []

    def _round_plan(self):
        from tuner.round_budget import ensure_plan, read_plan
        from tuner.domains.registry import builtin_registry
        existing = read_plan(self.run_dir)
        resolved = self._load_resolved()
        if not resolved:
            if existing is not None:
                raise ValueError("frozen round plan requires the original resolved configuration")
            return existing
        raw = resolved.get("round_budget")
        if self.params.get("max_rounds") is not None and raw is not None:
            raise ValueError("--max-rounds conflicts with round_budget")
        total = self.params.get("total_rounds")
        # 配额模式只认**显式配置**（yaml 段／--total-rounds／盘上已冻结的计划）。
        # resolver 会给缺省注入 total_rounds=10（value_source=default），若把它当
        # 显式意图，配额模式恒开，链会被裁到只有 round_budget/v1 能力的域
        # （quant/kernel），serving/hyperparam 结构性永不执行——真机 11-26 实证。
        if (
            total is None
            and existing is None
            and isinstance(resolved.get("value_source"), dict)
            and (resolved.get("value_source") or {}).get("round_budget") != "file"
        ):
            return None
        if total is not None:
            if self.params.get("max_rounds") is not None:
                raise ValueError("--total-rounds conflicts with --max-rounds")
            raw = {**(raw or {}), "total_rounds": total}
        if existing and existing.get("version") == 1:
            return ensure_plan(self.run_dir, raw or {}, builtin_registry(skip=self._skip_domains()))
        clock = dict(resolved.get("time_budget") or {})
        if self.params.get("budget_minutes") is not None:
            clock["total_minutes"] = self.params["budget_minutes"]
        # resolved.json precedes model loading: validate now, freeze after baseline.
        from domain_agents.common.budget import options
        options(raw or {})
        options(clock, time=True)
        if raw is not None and (resolved.get("kernel") or {}).get("max_rounds") is not None:
            raise ValueError("round_budget conflicts with kernel.max_rounds")
        if existing is None and not (self.run_dir / "baseline/baseline.json").is_file():
            return None
        from tuner.budget import ensure_plan as unified_plan
        created = self.store.get_run()
        started = datetime.fromisoformat(created["created_at"]).timestamp() if created else None
        return unified_plan(self.run_dir, raw, clock, builtin_registry(skip=self._skip_domains() | {"serving"}),
                            started_epoch=started)

    @staticmethod
    def _entry_domain_phase(registry: Any) -> str:
        """出：域链入口相位——首个在场槽位（链位序由 registry 的 SLOT_CHAIN_ORDER 定，
        被跳过的槽位不占位）。没有在场槽位时收口。
        """
        slots = registry.slots_in_order()
        return pm.domain_phase_name(slots[0]) if slots else pm.CLOSE

    def _skip_domains(self) -> frozenset[str]:
        """返回本 run 跳过的域名；新 run 缺省全配。"""
        raw = self.params.get("skip_domains")
        if isinstance(raw, (list, tuple, set, frozenset)):
            return frozenset(str(name) for name in raw)
        return frozenset()

    def _emit_domain_skip_event(self) -> None:
        """新 run 发车时对用户跳过的域逐名记录事件。"""
        for name in sorted(self._skip_domains()):
            self.store.append_event(
                "domain_agent_skipped",
                {"slot": name, "reason": "user_specified"},
                phase=pm.INIT,
                round_no=1,
            )

    def _leased_handoff_active(self) -> bool:
        """域租借窗内不探端口，避免把 agent 自测误判为外部抢占。

        全槽位通用（11-19 顺带正确化）：此前只对 KERNEL 外层豁免、域租借窗
        仍在探——口径不一致，agent 自起服的自测对域槽同样会被误判为外部
        抢占。"""
        return pm.is_domain_phase(self.machine.phase)

    def _domain_routing_keys(self, registry: Any = None) -> dict[str, Any]:
        """返回链序内下一个槽位的接手信息；链尾/无注册时目标为 None。"""
        if registry is None:
            registry, _ = self._domain_registry()
        return {
            "domain_registry_active": True,
            "domain_registry_errors": [],
            "domain_next_phase": self._domain_next_phase(
                registry, pm.domain_slot_of(self.machine.phase)
            ),
        }

    def _domain_next_phase(
        self, registry: Any, current_slot: str | None = None
    ) -> str | None:
        """按部署顺序寻找本周期内尚未访问的下一个在场槽位。

        进入域后只向后寻找。BASELINE 没有当前槽位，从链首寻找。
        """
        if registry is None or not registry.is_active:
            return None
        chain = registry.slots_in_order()
        if not chain:
            return None
        # 只有显式 reloop 开启新周期；普通换域进入 kernel 仍是同一周期。
        visited = self._domain_visited_slots()
        start = 0 if current_slot is None or current_slot not in chain else chain.index(current_slot) + 1
        for slot in chain[start:]:
            if slot not in visited:
                return pm.domain_phase_name(slot)
        return None

    def _domain_visited_slots(self) -> set[str]:
        """Roles visited in the current cycle. Only an explicit reloop starts a new cycle."""
        visited: set[str] = set()
        for entry in reversed(self.machine.state.history):
            slot = pm.domain_slot_of(str(entry.get("to") or ""))
            if slot:
                visited.add(slot)
            if entry.get("reason") == pm.ExitReason.RELOOP_SELF:
                break
        return visited

    def _entry_slot_name(self, entry: dict[str, Any]) -> str | None:
        """入：一条迁移历史条目。出：若该条目是「进槧位」事件，出其槧位名
        （域注册键）；非进槧位边（如进 CLOSE/BLOCKED）＝None。

        11-19 收归后 kernel 相位就是域相位，进槽边全走通用分支（含
        keep_continue 自环＝再独立调起一次，新任务书用新工作区）。
        """
        target = entry.get("to")
        if not isinstance(target, str) or not pm.is_domain_phase(target):
            return None
        source = str(entry.get("from") or "")
        if source == pm.BLOCKED:
            # 解除（unblock）恒回到 blocked_from 记的那个相位（machine.unblock
            # 的 target 单源），从未代表「进槧位」的新调起——它是
            # 恢复进 BLOCKED 前正在进行的那次调用，不是第二次。不排除会把
            # BLOCKED→域相位的解除边误计成新调起（005059
            # 真机实锤：needs_input 停车解除后 invocation_no 被多算一次，
            # brief 写进了错的工作区）。
            return None
        return pm.domain_slot_of(target)

    def _slot_invocation_count(self, slot: str) -> int:
        """出：``slot``（域注册键或 ``"kernel"``）迄今被跨外层调起的次数——
        history 全量扫、每条「跨外层进该槧位」的边计一次。**各槧位名各自
        独立计数**（quant 的第 3 次与 serving 的第 3 次互不相关）——brief
        的 ``cycle.round`` 与工作区命名（``domain_round_dir``/
        ``kernel_round_dir``）的轮号分量单源于此。
        """
        return sum(
            1
            for entry in self.machine.state.history
            if self._entry_slot_name(entry) == slot
        )

    def _prior_slot_artifacts(
        self, current_slot: str
    ) -> tuple[tuple[str, ...], str | None]:
        """出：续链上一槧位（KERNEL 或某域）的 ``(proposals 在场件, result
        路径)``——跨槧位类型统一续链（替代按轮号跨树比较，轮号在槧位独立
        计数后不再跨树可比）。

        迁移历史倒查（不止本宏周期——重入形态下 shared_evidence 本就要带
        上遍前序槧位产物，见契约 §3.1/§4）：跳过本条目自身（history 末条
        ＝本次刚发生的进槧位边）与同槧位名的历史条目（找的是「上一个
        **不同**槧位」），命中后用该条目记的 ``macro_cycle`` 与该槧位名
        在该条目位置为止的累计调起次数，重建其工作区路径读 result。
        """
        history = self.machine.state.history
        for index in range(len(history) - 2, -1, -1):
            slot_name = self._entry_slot_name(history[index])
            if slot_name is None or slot_name == current_slot:
                continue
            # 收账失败时盘上可能仍有临时提案，不能传给下一角色。
            # history 记录的是迁移前的轮号。进域时轮号加一。
            prior_round = int(history[index].get("round_no") or 0) + 1
            if self._read_domain_state(prior_round).get("round_outcome") in {
                "failed", "needs_input", *dm.SITE_BLOCKED_OUTCOMES
            }:
                continue
            macro_cycle = int(history[index].get("macro_cycle") or 0)
            invocation_no = sum(
                1
                for earlier in history[: index + 1]
                if self._entry_slot_name(earlier) == slot_name
            )
            return self._slot_result_artifacts(slot_name, macro_cycle, invocation_no)
        return (), None

    def _slot_result_artifacts(
        self, slot_name: str, macro_cycle: int, invocation_no: int
    ) -> tuple[tuple[str, ...], str | None]:
        """出：某槧位某次调起的 ``(proposals 在场件, result 路径)``；result
        不在盘＝``((), None)``（半途/未竟调起，合法形态）。"""
        from tuner.domains import brief as dbrief
        from tuner.domains import kernel_slot

        if slot_name == "kernel":
            workspace = dbrief.kernel_round_dir(
                self.run_dir, macro_cycle, invocation_no
            )
            result_path = workspace / kernel_slot.KERNEL_RESULT_NAME
        else:
            workspace = dbrief.domain_round_dir(
                self.run_dir, slot_name, macro_cycle, invocation_no
            )
            result_path = workspace / "result.json"
        if not result_path.is_file():
            return (), None
        result = self._json_or_none(result_path)
        artifacts: list[str] = []
        if isinstance(result, dict) and delivery_status(result) in ("completed", "partial"):
            for rel in proposal_refs(result):
                if not isinstance(rel, str) or not rel.strip():
                    continue
                path = Path(rel)
                if not path.is_absolute():
                    path = workspace / path
                if path.is_file():
                    artifacts.append(str(path))
        return tuple(artifacts), str(result_path)

    def _own_prior_result(self, slot: str) -> tuple[str, dict[str, Any]] | None:
        """出：``slot``（域注册键或 ``"kernel"``）**自己**上一次调用（同槧位
        名、更早的历史条目）的 ``(工作区路径, result 内容)``——reloop 重入
        形态的私载续跑读源（契约 §2 段语义 4：同域单消费者）。更早调用
        不存在／result 不在盘＝None（首入合法形态）。
        """
        history = self.machine.state.history
        for index in range(len(history) - 2, -1, -1):
            if self._entry_slot_name(history[index]) != slot:
                continue
            macro_cycle = int(history[index].get("macro_cycle") or 0)
            invocation_no = sum(
                1
                for earlier in history[: index + 1]
                if self._entry_slot_name(earlier) == slot
            )
            _, result_path = self._slot_result_artifacts(
                slot, macro_cycle, invocation_no
            )
            if result_path is None:
                return None
            result = self._json_or_none(Path(result_path))
            if not isinstance(result, dict):
                return None
            return str(Path(result_path).parent), result
        return None

    def _domain_task_rows(self, round_no: int) -> list[dict[str, Any]]:
        """出：本轮任务行归一化（dm.freeze_domain_inputs 的行契约：
        kind/state/params/metrics——tasks 表的 params_json/metrics_json
        解析成 dict 后传入，非裸 SQL 行）。"""
        from tuner.tasks.model import Task

        rows: list[dict[str, Any]] = []
        for row in self.store.tasks_by_round(round_no):
            try:
                params = Task.from_row(row).params
            except (KeyError, ValueError):
                # 坏行按空参处理：equals 行键过滤不认它＝「未做」侧，重派
                params = {}
            rows.append(
                {
                    "kind": row.get("kind"),
                    "state": row.get("state"),
                    "params": params,
                    "metrics": self.store.task_metrics(row["task_id"]),
                }
            )
        return rows

    def _remaining_budget_s(self) -> float | None:
        """出：预算墙剩余秒；本 run 不设预算＝None。"""
        deadline = getattr(self, "_run_deadline", None)
        if deadline is None:
            minutes = self.params.get("budget_minutes")
            if minutes is None:
                minutes = (self._load_resolved().get("time_budget") or {}).get("total_minutes")
            run = self.store.get_run()
            if minutes is None or not run:
                return None
            started = datetime.fromisoformat(run["created_at"]).timestamp()
            return max(0.0, started + minutes * 60 - time.time())
        return max(0.0, deadline - time.monotonic())

    def _domain_disposable_budget_s(self) -> float | None:
        """出：可支配余量（墙钟剩余−收尾窗−终审测量价）；无预算＝None。

        域面全部闸门（发车闸/reloop 预算门/轮租约上帽）吃这个口径；保留项
        常量单源在 dm（CLOSING_RESERVE_SEC/MEASUREMENT_ROUND_SEC）。
        """
        remaining = self._remaining_budget_s()
        if remaining is None:
            return None
        return remaining - (dm.CLOSING_RESERVE_SEC + dm.MEASUREMENT_ROUND_SEC)

    def _time_budget_table(self) -> dict[str, float] | None:
        """出：run 级时间账三键（brief 的 ``process.time_budget``）；本 run
        不设预算墙＝None。

        总量取 runs 表登记的 ``budget_minutes``（resume 按登记值重臂，与
        租约/闸门同源）；已耗＝总量−墙钟剩余；可支配余量＝已扣收尾窗与终审
        测量价的那个口径（``_domain_disposable_budget_s``——域面闸门吃的同
        一个数，agent 读到的和脊柱判的是一笔账）。
        """
        remaining = self._remaining_budget_s()
        if remaining is None:
            return None
        minutes = self.params.get("budget_minutes")
        if minutes is None:
            minutes = (self._load_resolved().get("time_budget") or {}).get("total_minutes")
        total_s = (
            float(minutes) * 60.0
            if isinstance(minutes, (int, float)) and not isinstance(minutes, bool)
            else float(remaining)
        )
        return {
            "total_s": round(total_s, 1),
            "elapsed_s": round(max(0.0, total_s - float(remaining)), 1),
            "remaining_disposable_s": round(
                float(self._domain_disposable_budget_s() or 0.0), 1
            ),
        }

    def _world_checks_snapshot(self) -> dict[str, Any] | None:
        """出：tick 头落盘的五查快照（读产物——采集一个 tick 一次的纪律）。"""
        try:
            data = json.loads(
                (self.run_dir / "state" / "world_checks.json").read_text(
                    encoding="utf-8"
                )
            )
        except (OSError, ValueError):
            return None
        return data if isinstance(data, dict) else None

    def _domain_workspace(
        self, state: dict[str, Any], round_no: int
    ) -> Path | None:
        """出：该域轮的工作区；slot 缺席＝None（路径单源＝brief 的轮目录
        函数；kernel 槽走 ``kernel/`` 布局、域槽走 ``domains/<slot>/``——布局
        统一另批走，此处按槽位分流）。"""
        slot = str(state.get("slot") or "")
        if not slot:
            return None
        from tuner.domains import brief as dbrief

        macro_cycle = int(state.get("macro_cycle") or 0)
        invocation = max(1, self._slot_invocation_count(slot))
        if slot == pm.KERNEL_SLOT_KEY:
            return dbrief.kernel_round_dir(self.run_dir, macro_cycle, invocation)
        return dbrief.domain_round_dir(self.run_dir, slot, macro_cycle, invocation)

    def _read_domain_result(
        self, state: dict[str, Any], round_no: int
    ) -> dict[str, Any] | None:
        """读取槽位约定的回账文件，隔离、缺件或坏件时返回 None。"""
        workspace = self._domain_workspace(state, round_no)
        if workspace is None:
            return None
        result_name = "result.json"
        if state.get("slot") == pm.KERNEL_SLOT_KEY:
            from tuner.domains.kernel_slot import KERNEL_RESULT_NAME

            result_name = KERNEL_RESULT_NAME
        try:
            data = json.loads((workspace / result_name).read_bytes())
        except (OSError, ValueError):
            return None
        return data if isinstance(data, dict) and data else None

    def _domain_runtime_extras(self, phase: str, round_no: int) -> dict[str, Any]:
        """出：域 freeze 的运行期注入项（产物推导不出的面——_freeze 域对应物）。"""
        registry, errors = self._domain_registry()
        state = self._read_domain_state(round_no)
        slot = str(state.get("slot") or "")
        entry = registry.entry_for(slot) if registry is not None and slot else None
        disposable = self._domain_disposable_budget_s()
        dispatch_available = disposable
        from tuner.round_budget import summary as round_summary
        try:
            rounds = round_summary(self.run_dir)
        except (ValueError, OSError, TypeError, AttributeError, KeyError, OverflowError) as exc:
            logging.getLogger(__name__).warning("轮次用量无法汇总，保留冻结计划，不声明已完成：%s", exc)
            rounds = None
        if entry is not None:
            min_window = 1 if self._round_plan() and self._round_plan().get("version") == 2 else int(entry.min_run_window_s)
        else:
            from tuner.domains.registry import (
                DEFAULT_MIN_RUN_WINDOW_S,
            )

            min_window = DEFAULT_MIN_RUN_WINDOW_S
        # 通用预门四键（decide_next_phase 头部门对域相位同样生效）
        tampered, unverified = self._verify_round_artifacts(round_no)
        world = self._world_checks_snapshot()
        extras: dict[str, Any] = {
            "artifact_tamper": tampered,
            "artifacts_unverified": unverified,
            "env_blocking": self._env_blocking(),
            "effective_undecidable": self._effective_undecidable(),
            "port_held_by_other": bool(((world or {}).get("port") or {}).get(
                "held_by_other"
            )),
            # 注册面（域相位内复验：进域后注册件被移走/损坏＝结构性异常停车）
            "domain_registry_active": registry is not None and registry.is_active,
            "domain_registry_errors": [str(e) for e in errors],
            "next_domain_phase": self._domain_next_phase(registry, slot or None),
            "entry_domain_phase": self._entry_domain_phase(registry),
            # 预算账本（remaining_budget_s＝可支配口径，域面闸门全吃它）
            "remaining_budget_s": self._domain_disposable_budget_s(),
            "dispatch_available_s": dispatch_available,
            # run 级时间账三键（进 brief 的 process.time_budget；None＝不设
            # 预算墙）——与上面那个数同一笔账，只是给 agent 的是全貌
            "time_budget": self._time_budget_table(),
            "min_run_window_s": min_window,
            "round_budget_active": self._round_plan() is not None,
            "round_budget_fulfilled": bool(rounds and rounds["fulfilled"]),
            "budget_caps_active": bool(rounds and rounds.get("version") == 2),
            # 衰减闸输入恒缺席（11-19 定谳：claims 永不进门，脊柱实测增益
            # 的来源已随三态退役；重测窗落线后改喂实测列）——reloop_gates
            # 对 None＝关门（无证据不续走）
            "cycle_gain_pct": None,
            "max_rounds": self.params.get("max_rounds"),
            # v1 恒开：收口由衰减门/预算门/轮帽承载（result 的待扫面申报已
            # 随五裁① 出 v1，status_detail 自由文本不进判据——SB2 边界记档）
            "search_space_remaining": True,
            # golden_required 的 dataset 半边（协议半边在 brief；freeze 合取）
            "custom_dataset_path": self.params.get("custom_dataset_path"),
        }
        if slot:
            # 槧位名独立计数（brief.cycle.round／工作区命名单源）与跨槧位
            # 续链（替代按轮号跨树比较——轮号独立计数后不再跨树可比）；
            # 两者单源于迁移历史，brief 装配面（handlers._domain_brief）
            # 读这里，不再自行按 round_no 推算
            extras["slot_invocation_no"] = self._slot_invocation_count(slot)
            if slot == pm.KERNEL_SLOT_KEY:
                # 缺少前序结果不代表 Kernel 是首个角色。解除 BLOCKED 也不算新调用。
                extras["kernel_previous_phase"] = next(
                    (edge.get("from") for edge in reversed(self.machine.state.history)
                     if self._entry_slot_name(edge) == slot),
                    None,
                )
            prior_artifacts, prior_result_path = self._prior_slot_artifacts(slot)
            extras["prior_slot_artifacts"] = list(prior_artifacts)
            extras["prior_slot_result_path"] = prior_result_path
            own_prior = self._own_prior_result(slot)
            extras["prior_own_workspace"] = own_prior[0] if own_prior else None
            extras["prior_own_result"] = own_prior[1] if own_prior else None
        return extras

    def _domain_freeze(self, phase: str, round_no: int) -> dict[str, Any]:
        """出：域相位的判定输入（dm.freeze_domain_inputs 的协调器组装面）。"""
        extras = self._domain_runtime_extras(phase, round_no)
        # 人工硬停来源的盘面兜底：stop 的信号常落在 collect 执行中途（它是
        # 60s 有界等待的长任务），该行由 reconciler 裸标 dead_holder、无
        # metrics——collect 侧的指标面取不到。退读停机收队落盘的证据
        # （kernel＝退出报告的 stop_source、非 kernel＝stopped-by.json），
        # reap_mark/attempt_id 锚定本次发车：重发车换号后旧证据自然失配
        if not extras.get("death_stopped_by_human"):
            state = self._read_domain_state(round_no)
            workspace = self._domain_workspace(state, round_no)
            if workspace is not None:
                from tuner.executors.domain import (
                    read_spawn_record,
                    read_stop_marker,
                    stopped_by_human_source,
                )

                record = read_spawn_record(workspace) or {}
                if record.get("reap_mark"):
                    stopped_by = (read_stop_marker(workspace, record) or {}).get(
                        "source"
                    ) or stopped_by_human_source(workspace, record)
                    if stopped_by:
                        extras["death_stopped_by_human"] = stopped_by
        return dm.freeze_domain_inputs(
            self.run_dir,
            phase=phase,
            round_no=round_no,
            task_rows=self._domain_task_rows(round_no),
            extra=extras,
        )

    def _read_domain_state(self, round_no: int) -> dict[str, Any]:
        """入：轮号。出：该轮域子状态；无文件/坏件＝{}（freeze 走「未起笔」分支，
        _ensure_domain_state 负责起笔）。"""
        try:
            data = json.loads(
                dm.domain_state_path(self.run_dir, round_no).read_text(
                    encoding="utf-8"
                )
            )
        except (OSError, json.JSONDecodeError):
            data = {}
        return data if isinstance(data, dict) else {}

    def _write_domain_state(self, round_no: int, state: dict[str, Any]) -> None:
        """入：轮号、域子状态。出：无（原子写；失败不中断循环——恢复时按盘上
        旧态重走，未完成分支由 decide 的「停留」兜住，不双写不跳格）。"""
        from tuner.state.artifacts import atomic_write_json

        try:
            atomic_write_json(dm.domain_state_path(self.run_dir, round_no), state)
        except OSError:
            pass

    def _ensure_domain_state(self, round_no: int, phase: str) -> None:
        """落域轮初始子状态（幂等——文件在场即跳过）。

        初值为 YIELD（先让渡资源），spawn_attempts=1。注册面失活或条目
        缺席时不落笔，由相位谓词具名停车。
        """
        if dm.domain_state_path(self.run_dir, round_no).is_file():
            return
        registry, errors = self._domain_registry()
        if errors or registry is None or not registry.is_active:
            return
        slot = pm.domain_slot_of(phase)
        entry = registry.entry_for(slot) if slot else None
        if entry is None:
            return
        self._write_domain_state(
            round_no,
            {
                "domain_state": dm.DOMAIN_YIELD,
                "slot": slot,
                "macro_cycle": int(
                    getattr(self.machine.state, "macro_cycle", 0) or 0
                ),
                "spawn_attempts": 1,
            },
        )

    def _advance_domain_state(self, round_no: int, phase: str) -> None:
        """推进域轮子状态机（op 版镜像：decide → 合法性 → 变更 → 落盘 → 事件）。

        每次迁移落 ``domain_decision`` 事件（payload 含冻结输入与判定产物
        detail）——与 op_decision 同纪律，任何一格可离线复算「为什么走了
        这条边」。一次 tick 只迁一格（#49 同款节奏：派发面见新子状态后
        重新规划）。
        """
        inputs = self._freeze(phase, round_no)
        decision = dm.decide_next_domain_state(inputs)
        if decision is None:
            return
        current = str(inputs.get("domain_state") or "")
        if not dm.is_legal_domain_transition(current, decision.target):
            self.store.append_event(
                "domain_illegal_transition",
                {"from": current, "to": decision.target, "reason": decision.reason},
                phase=phase,
                round_no=round_no,
            )
            return
        state = self._read_domain_state(round_no)
        payload = decision.as_event_payload(current)
        self._mutate_domain_state(state, decision, round_no, inputs, payload)
        self._write_domain_state(round_no, state)
        self.store.append_event(
            "domain_decision", payload, phase=phase, round_no=round_no
        )

    def _mutate_domain_state(
        self,
        state: dict[str, Any],
        decision: Any,
        round_no: int,
        inputs: dict[str, Any],
        payload: dict[str, Any],
    ) -> None:
        """按迁移原因改子状态（与 dm.DomainReason 词表一一对应）。

        迁移本体落 ``domain_state``＝目标格（缺了它＝事件说走了、盘上原地
        踏步，每 tick 重判同一格）。交账类（RESULT_*／ROUND_FAILED）收账
        result.json；重试类翻尝试号（freeze 的行键面随之切档——旧尝试的
        spawn/collect 行整体不可见）；跳支/判定类动游标与判定账（**跳支也要
        记账**：ADJUDICATE 的 ``rows_done >= cursor+1`` 不变式靠 skip 行撑住，
        不记会死锁在「判定行未落」）；→CONTROL 落域轮判定件。
        终局类原因（RESULT_*／ROUND_FAILED／YIELD_FAILED／SPAWN_BUSY_REFUSED）
        落 ``round_outcome``——五裁①：脊柱自有账户，由迁移原因单源映射
        （:data:`dm.ROUND_OUTCOME_BY_REASON`），不来自插件申报。
        BUDGET_GATE_REFUSED 不落 round_outcome：预算门在 CONTROL 出口自有
        裁席，outcome 无消费者。
        """
        reason = decision.reason
        state["domain_state"] = decision.target
        outcome = dm.ROUND_OUTCOME_BY_REASON.get(reason)
        if outcome is not None:
            state["round_outcome"] = outcome
        if reason in (
            dm.DomainReason.RESULT_DELIVERED,
            dm.DomainReason.RESULT_NO_PROPOSALS,
            dm.DomainReason.RESULT_EXHAUSTED,
            dm.DomainReason.RESULT_NEEDS_INPUT,
            dm.DomainReason.ROUND_FAILED,
        ):
            absorbed = self._absorb_domain_result(state, round_no, inputs)
            if absorbed:
                payload["result_absorbed"] = absorbed
        elif reason == dm.DomainReason.RESULT_REJECTED_RETRY:
            state["spawn_attempts"] = max(1, int(state.get("spawn_attempts") or 1)) + 1
            if inputs.get("death_stopped_by_human"):
                # 人工硬停的死亡退款：发车号照常递增（行过滤/归档依赖单调），
                # 但不占 MAX 预算——人工停＋续跑是所有者操作，真实失败仍
                # 共享既有的发车上限（_retry_or_fail 按差额计预算）
                state["human_stopped_deaths"] = (
                    int(state.get("human_stopped_deaths") or 0) + 1
                )

    def _absorb_domain_result(
        self, state: dict[str, Any], round_no: int, inputs: dict[str, Any]
    ) -> list[str]:
        """交账面收账：result.json 的申报面抄进子状态文件（freeze 的单源）。

        v1.2 抄写面（五裁①③）：status→result_status、status_detail（在场才
        抄）、proposals **路径制装载**→proposal_ids/proposal_kinds（priority
        稳定序）＋proposals_rejected（坏一支拒一支不拦整轮——五裁②，拒收
        逐支记路径与错误）。result.json 隔离/缺件＝按冻结输入的 collect 指标
        兜底（best-effort，只兜 result_status——路径制下提案体在产物件里，
        隔离件兜不了内容，两源都无只留 round_outcome）。
        出＝抄了哪些面（审计进事件 payload）。
        """
        if inputs.get("collect_outcome") != "delivered":
            return []  # 启动或安装失败时不能采用盘上未验收的临时交付。
        absorbed: list[str] = []
        result = self._read_domain_result(state, round_no)
        if result is not None and delivery_status(result) != inputs.get("result_status"):
            result = None
        if result is not None:
            state["result_status"] = delivery_status(result)
            detail = result.get("status_detail")
            if detail is not None:
                state["status_detail"] = detail
            workspace = self._domain_workspace(state, round_no)
            if workspace is not None:
                _good, rejected = load_result_proposals(workspace, result, warnings=[], domain=state.get("slot"))
                if rejected:
                    state["proposals_rejected"] = rejected
                    absorbed.append("proposals_rejected")
            absorbed.append("result_json")
        else:
            # 兜底：collect 指标带回的申报面（冻结输入已合并 metrics 补位）
            state["result_status"] = inputs.get("result_status")
            absorbed.append("collect_metrics_fallback")
        return absorbed

    def _domain_can_advance(self, round_no: int, phase: str) -> bool:
        """出：域子状态机是否还有格子可走（#49 的域对应物——files 跳支链、
        判定记账类迁移的 tick 规划器合法空手，停泊即进程退出）。"""
        return (
            dm.decide_next_domain_state(self._freeze(phase, round_no)) is not None
        )







    def _plan_context(
        self, phase: str, round_no: int, inputs: dict[str, Any]
    ) -> handlers.PlanContext:
        """出：当前 tick 的规划上下文（常规路径与交接分支共用同一构造）。

        两处各写一份就会漂：交接分支少带一个 ``code_since``，重试门在那条路径上
        就悄悄按"无分界全算"记账——同一条门、两套口径。
        """
        return handlers.PlanContext(
            self.store,
            phase=phase,
            round_no=round_no,
            inputs=inputs,
            resolved=self._load_resolved(),
            params=self.params,
            # 重试门与次数上限只数这份代码判定的成功（见 PlanContext.count_since_code）
            code_since=str(self._code.get("since") or ""),
        )

    def _expect_rounds(self, context: handlers.PlanContext) -> None:
        """相位入口预置测量轮次账（D4/G-07）：按规划轮数与标签预置。

        步骤目录的轮数来自 ``context.count`` 与常量的比较，而多轮测量按盘上
        轮件推进、轮数随配置走——预置是让 pane 一次显示正确轮数与标签的
        唯一入口；``finish_step`` 只有在 ``rounds`` 已知时才会把步骤置 done。
        """
        if context.phase not in {pm.BASELINE, pm.FINAL_BENCH}:
            return
        from tuner import measurement

        plan = measurement.round_plan(context.resolved or {})
        specs = measurement.round_roles(plan["perf_warmup_rounds"], plan["perf_rounds"])
        self.progress.expect("baseline.aisbench_perf", len(specs), [spec.label for spec in specs])
        if context.phase == pm.BASELINE:
            accuracy_rounds = int(plan["accuracy_rounds"])
        else:
            # 终测精度轮数自适应：首轮闭环即 1，未闭环按计划补满（§6.3）
            closed = measurement.final_closed(
                self.store.run_dir, threshold_pp=plan["accuracy_drift_threshold_pp"])
            accuracy_rounds = 1 if closed is True else int(plan["accuracy_rounds"])
        self.progress.expect("baseline.aisbench_gpqa", accuracy_rounds,
                             [f"精度{number}" for number in range(1, accuracy_rounds + 1)])

    def _dispatch_planned(
        self, outcome: TickOutcome, context: handlers.PlanContext
    ) -> str:
        """派发规划出的任务（原 tick 第 3 步的派发循环，交接阶段共用）。

        入：``outcome`` 本 tick 的结果（任务、状态都记在它身上）、``context``
        规划上下文。出："none"（规划为空，无事可派）、"ran"（循环走完且至少
        一个任务成功）、"failed"（派了但全部失败，交接分支据此滑落到 agent/
        人工路径——自动通道走不通时，AI 会话仍是合法兜底）、"yield"（outcome
        已盖章，调用方须立即返回）。

        "yield" 覆盖五种情形：同类任务排队让路、队容上限、资源挡回、熔断、
        人工类失败一败即停——它们的共同点是本 tick 不能再往下走，但差异只在
        文案，故共用一个返回值。
        常规路径对 "ran" 与 "failed" 同处置（往下走第 4/5 步，失败已按序入账）。
        """
        ran_any = False
        any_ok = False
        self._expect_rounds(context)
        for task in handlers.plan_tasks(context):
            ran_any = True
            # 在途去重：同类任务已有排队中的实例时不再新排。规划器只回答"下一步
            # 该做什么"，不知道上一个 tick 排的那个还没执行——若不去重，执行被挡回
            # 的每个 tick 都会新排一条，排队行无界增长，迁移栅栏也因"仍有在途任务"
            # 而永远过不去（真机实测累计 998 条排队的 service.start）。
            pending = self._queued_count(task.kind)
            if pending >= MAX_QUEUED_PER_KIND:
                outcome.stop_reason = "blocked"
                outcome.detail = (
                    f"{task.kind} 已有 {pending} 条排队任务未执行，规划停止——"
                    "通常因所需资源长期不可得或执行被反复挡回，须查该动作的资源声明"
                    "与租约持有情况"
                )
                self._record_stop("blocked", outcome.detail)
                return "yield"
            if pending:
                running = self.store.tasks_by_state("running")
                if any(row["kind"] == task.kind for row in running):
                    outcome.detail = f"{task.kind} 正在执行"
                    self._idle_ticks = 0
                    return "yield"
                # 提交后、执行前中断，或申请资源失败时，库里会留下 queued。
                # 只有与本次计划一致的任务才复用原 ID；继续使用新计划中的资源声明。
                queued = next((row for row in self.store.tasks_by_round(context.round_no)
                               if row["kind"] == task.kind and row["phase"] == context.phase
                               and row["state"] == "queued" and row["origin"] == task.origin
                               and row["idempotency_key"] == task.idempotency_key), None)
                if queued is None:
                    self._wait_for_task(outcome, f"{task.kind} 已有与当前计划不匹配的排队任务")
                    return "yield"
                task.task_id = queued["task_id"]
            elif not self.dispatcher.submit(task):
                # 机器规划走预留计数器取号，撞号＝控制面内部异常而非业务形态；
                # 跳过执行并把异常说出来，不让它在静默里变成「规划了但没派」
                outcome.detail = (outcome.detail or "") + (
                    f"{task.kind} 任务 {task.task_id} 撞已存在任务行，本 tick 跳过"
                    "（审计见 task_submit_refused 事件）。\n"
                )
                continue
            # 派发即落盘：执行前 checklist 就亮 running（execute 是同步长任务，
            # 分钟级的空窗里读者能看到「这一步开始了」）
            self.progress.begin_step(task.kind, round_no=task.params.get("repeat"))
            self._refresh_workflow_state(dispatched_step=task.kind)
            deadline = getattr(self, "_run_deadline", None)
            result = self.dispatcher.execute(task, extra={"inputs": context.inputs, "run_id": self.run_id,
                                                         "run_deadline": deadline,
                                                         "step_progress": self.progress.update_step})
            self._refresh_workflow_state()
            self._settle_deferred_task(task, result)
            self._progress_note(
                task.kind, result, repeat=task.params.get("repeat")
            )
            outcome.tasks.append(task.task_id)
            self._emit_kernel_attempt_event(task, result)
            if result.status == "blocked":
                self.dispatcher.reset_deferred()
                self._wait_for_task(outcome, result.error or "资源占用，推迟执行")
                return "yield"
            outcome.progressed = True
            self._idle_ticks = 0
            if (result.metrics or {}).get("post_run_book") and self._post_run_pending(outcome):
                return "yield"
            if result.ok:
                any_ok = True
            else:
                if self._apply_task_failure(outcome, task.kind, result.error, result.metrics):
                    return "yield"
        if not ran_any:
            return "none"
        return "ran" if any_ok else "failed"







    def _apply_task_failure(self, outcome, kind, error, metrics) -> bool:
        # 基线是后续调优的参照，测量或汇总失败时留在原阶段，解除后从缺失处续跑。
        # 环境快照缺失只影响诊断，角色和终测仍按各自的容错策略推进。
        if outcome.phase == pm.BASELINE and kind != "env.snapshot":
            outcome.stop_reason = "blocked"
            outcome.detail = f"基线测量失败（{kind}）：{error}。排除原因后 resume --unblock 续跑"
            self._record_stop("blocked", outcome.detail)
            return True
        if pm.is_domain_phase(outcome.phase) and kind == "domain.collect":
            logging.getLogger(__name__).warning("%s 收账失败，由域状态机判定重试或停留：%s", outcome.phase, error)
            return False
        if pm.is_domain_phase(outcome.phase) or outcome.phase in (pm.BASELINE, pm.FINAL_BENCH):
            logging.getLogger(__name__).warning("%s %s 执行失败，继续后续步骤：%s", outcome.phase, kind, error)
            return False
        human_required = str((metrics or {}).get("human_required") or "")
        repeated = self._repeated_failures(outcome.phase, outcome.round_no, kind)
        if not human_required and repeated < MAX_KIND_FAILURES:
            return False
        reason = f"一败即停（判据：{human_required}）" if human_required else f"已失败 {repeated} 次（L4 熔断账）"
        outcome.stop_reason = "blocked"
        outcome.detail = (f"{kind} 在 {outcome.phase} 第 {outcome.round_no} 轮{reason}：\n{error}\n"
                          "排除原因后 resume --unblock 续跑，失败计数自解除时刻重起")
        self._record_stop("blocked", outcome.detail)
        return True

    def _verification_handoff_active(self) -> bool:
        if not pm.is_domain_phase(self.machine.phase):
            return False
        state = self._read_domain_state(self.machine.round_no)
        if state.get("domain_state") not in {dm.DOMAIN_SPAWN, dm.DOMAIN_COLLECT}:
            return False
        slot = state.get("slot")
        if not slot:
            return False
        from tuner.executors.domain import read_spawn_record

        workspace = self._domain_workspace(state, self.machine.round_no)
        record = (read_spawn_record(workspace) or {}) if workspace is not None else {}
        verification = record.get("post_run_verification")
        return (record.get("spawn_attempt") == state.get("spawn_attempts")
                and isinstance(verification, dict) and bool(verification.get("enabled"))
                and bool(record.get("pid")))

    def _post_run_pending(self, outcome: TickOutcome | None = None) -> bool:
        from tuner.executors.post_run_aisbench import TASK_LEDGER_LIMIT
        from tuner.executors.post_run_verifier import KIND, PROTOCOL
        from tuner.tasks.model import Task

        if not pm.is_domain_phase(self.machine.phase):
            return False
        rows = self.store.tasks_by_round(self.machine.round_no)
        item_rows: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for row in rows:
            if row["kind"] == KIND:
                try:
                    params = Task.from_row(row).params
                    key = (params["book"]["invocation_id"], params["item"])
                    item_rows.setdefault(key, []).append(row)
                except (ValueError, KeyError, AttributeError, TypeError):
                    logging.getLogger(__name__).warning("复测任务 %s 记录不可读，继续处理其他任务", row["task_id"])
        for row in rows:
            if row["kind"] != "domain.collect":
                continue
            metrics = self.store.task_metrics(row["task_id"])
            book = metrics.get("post_run_book")
            if not book:
                continue
            if not isinstance(book, dict) or not isinstance(book.get("enabled"), list) or not isinstance(
                book.get("invocation_id"), str
            ):
                logging.getLogger(__name__).warning("复测记录 %s 不完整，保留角色交付并继续", row["task_id"])
                continue
            for item in book["enabled"]:
                if not isinstance(item, str):
                    logging.getLogger(__name__).warning("忽略无法识别的复测项 %r", item)
                    continue
                matches = item_rows.get((book["invocation_id"], item), [])
                if any(r["state"] in {"succeeded", "failed"} and r.get("error_class") != "dead_holder"
                       for r in matches):
                    continue
                if outcome is None:
                    return True
                queued = next((r for r in matches if r["state"] == "queued"), None)
                if any(r["state"] == "running" for r in matches):
                    self._idle_ticks = 0
                    return True
                real = book.get("protocol") == PROTOCOL
                timeout = TASK_LEDGER_LIMIT if real else 100
                resources = ["service", "port"] if real and book.get("target") else []
                if queued:
                    task = Task.from_row(queued)
                else:
                    task = self._plan_context(self.machine.phase, self.machine.round_no, {}).task(
                        KIND, {"book": book, "item": item}, resources=resources,
                        side_effects=["post_run_verification"], timeout_sec=timeout)
                    if not self.dispatcher.submit(task):
                        self._wait_for_task(outcome, f"{KIND} 任务未能入队")
                        return True
                task.side_effects = ("post_run_verification",)
                task.requires_resources = resources
                task.timeout_sec = timeout
                deadline = getattr(self, "_run_deadline", None)
                budget = deadline - time.monotonic() if deadline is not None else float("inf")
                self._refresh_workflow_state(dispatched_step=KIND)
                result = self.dispatcher.execute(task, extra={"post_run_seconds": budget})
                self._settle_deferred_task(task, result)
                self._progress_note(KIND, result)
                outcome.tasks.append(task.task_id)
                if result.status == "blocked":
                    self.dispatcher.reset_deferred()
                    self._wait_for_task(outcome, result.error or "复测资源占用，推迟执行")
                    return True
                outcome.progressed = True
                self._idle_ticks = 0
                return True
        return False

    def _emit_kernel_attempt_event(self, task: Task, result: TaskResult) -> None:
        """入：``task`` 刚执行的任务、``result`` 它的回执。出：无（按需落事件）。

        ③的事件面：kernel 的中断与续跑此前在事件流里不存在——失败任务不落
        事件（只有 ``task_submitted``），停泊前整段自动重试对盯守面是静音的，
        要知道出了什么事只能主动跑 status 或翻盘上文件。两条事件补上这段：

        * ``kernel_attempt_interrupted``——收账判出 agent 中断（回执带
          ``kernel_exit``）：带尝试号、死因、已发布轮次、是否判了人工类。
          文案全文不进事件（停泊时 ``run_stopped.detail`` 自带），事件面只
          留点名字段，盯守壳一行渲染得下。
        * ``kernel_attempt_resumed``——发车带 ``--resume``（回执带
          ``kernel_resumed``）：盯守面此前只看到「又派了一轮 spawn」，分不出
          重发与续跑。

        落事件不改任何判定（失败计数、一败即停、相位出口全在别处），纯取证面。
        """
        metrics = result.metrics or {}
        exit_report = metrics.get("kernel_exit")
        if isinstance(exit_report, dict) and not result.ok:
            self.store.append_event(
                "kernel_attempt_interrupted",
                {
                    "spawn_attempt": metrics.get("spawn_attempt")
                    or (task.params or {}).get("spawn_attempt"),
                    "reason": exit_report.get("reason"),
                    "state": exit_report.get("state"),
                    "last_completed_round": exit_report.get("last_completed_round"),
                    "human_required": metrics.get("human_required") or None,
                    "error_class": result.error_class,
                },
                phase=task.phase,
                round_no=task.round_no,
            )
        elif metrics.get("kernel_resumed") and result.ok:
            self.store.append_event(
                "kernel_attempt_resumed",
                {
                    "spawn_attempt": metrics.get("spawn_attempt"),
                    "resumed_from_round": metrics.get("resumed_from_round"),
                    "pid": metrics.get("pid"),
                },
                phase=task.phase,
                round_no=task.round_no,
            )

    def _settle_deferred_task(self, task: Task, result: TaskResult) -> None:
        """达到原空转上限时只结算本任务，不抢占仍在使用的资源。"""
        if result.status != "blocked" or self._idle_ticks + 1 < MAX_IDLE_TICKS:
            return
        if not (pm.is_domain_phase(task.phase) or task.phase in (pm.BASELINE, pm.FINAL_BENCH)):
            return
        if not self.dispatcher.running_count():
            self.dispatcher.fail_deferred(task, result)
            logging.getLogger(__name__).warning("%s 等待资源未果，继续调度：%s", task.kind, result.error)

    def _wait_for_task(self, outcome: TickOutcome, detail: str) -> None:
        outcome.detail = detail
        if self.dispatcher.running_count():
            self._idle_ticks = 0
        else:
            self._handle_idle(outcome)

    def _handle_idle(self, outcome: TickOutcome) -> TickOutcome:
        """处理空转 tick。

        入：``outcome`` 本 tick 结果。出：补充了停止原因的同一对象。
        既无任务可派、出口谓词也不放行时继续转下去不会有进展，连续若干次后判阻塞。
        """
        if outcome.progressed:
            self._idle_ticks = 0
            return outcome
        self._idle_ticks += 1
        if self._idle_ticks >= MAX_IDLE_TICKS:
            outcome.stop_reason = "stalled"
            reason = outcome.detail or "无任务可派且出口条件未满足，疑有门禁输入缺失"
            outcome.detail = (
                f"{outcome.phase} 阶段连续 {self._idle_ticks} 个 tick 未推进：{reason}"
            )
            self._record_stop("stalled", outcome.detail)
        return outcome

    def _freeze(self, phase: str, round_no: int) -> dict[str, Any]:
        """入：``phase`` 当前阶段、``round_no`` 轮号。
        出：冻结后的判定输入。运行期事实（服务健康、重试次数、审批状态）无法从产物
        推导，在此一并注入。

        其中 ``completed_kinds`` 是本阶段本轮已成功的任务类型集合。谓词据它区分
        "该步尚未执行"与"执行过但产物缺失"——前者应停留等下一 tick，后者才是故障。
        缺这项区分会造成死锁：产物由某任务写出，而缺该产物的门禁在该任务被调度前
        就判了终态阻塞。
        """
        if pm.is_domain_phase(phase):
            # 域相位（含 kernel）不走通用键湖：判定输入是域子状态机自己的
            # 扁平事实（dm.freeze_domain_inputs——单 IO 点）。通用预门四键
            # （篡改/环境/端口/生效不可判）由 _domain_runtime_extras 并入。
            return self._domain_freeze(phase, round_no)
        try:
            service_healthy = self.deps.service_manager().is_running()
        except Exception as exc:
            logging.getLogger(__name__).warning("无法确认服务状态，继续按任务记录调度：%s", exc)
            service_healthy = False
        registry, _ = self._domain_registry()
        tampered, unverified = self._verify_round_artifacts(round_no)
        extra: dict[str, Any] = {
            "service_healthy": service_healthy,
            "intent_mode": self.params.get("intent_mode", "full_loop"),
            "completed_kinds": self._completed_kinds(phase, round_no),
            "artifact_tamper": tampered,
            "artifacts_unverified": unverified,
            "env_blocking": self._env_blocking(),
            "effective_undecidable": self._effective_undecidable(),
            "entry_domain_phase": self._entry_domain_phase(registry),
        }
        extra.update(self.params.get("predicate_overrides") or {})
        if phase == pm.PREFLIGHT:
            extra["enabled_domains"] = registry.slots_in_order()
        extra.update(self._domain_routing_keys(registry))
        return freeze_predicate_inputs(self.run_dir, phase, round_no, extra=extra)



    def _effective_undecidable(self) -> str:
        """出：生效态无法判定时的说明；可判定时为空串。

        读校准落下的对账结论，不在此处重新对账——对账要跑 git 与算摘要，而冻结在
        一个 tick 里会被调用若干次。与健康快照同一条分工：**采集一个 tick 一次，
        判定按需读产物**，两者经 ``state/effective_reconcile.json`` 相接。

        只取"无法判定"这一档。"可重建"（服务重启过、二进制被覆盖）是能自动恢复的
        情形，不该阻塞整个流程；**"无法判定"才必须停**——patch 半应用时代码态是未知
        的，此刻测出来的数字会被当成结论记进账本。
        """
        from tuner.state.reconcile import (
            EFFECTIVE_RECONCILE_REL_PATH,
        )

        data = self._json_or_none(self.run_dir / EFFECTIVE_RECONCILE_REL_PATH)
        if not isinstance(data, dict) or data.get("status") != "undecidable":
            return ""
        return str(data.get("detail") or "生效态无法判定")

    def _env_blocking(self) -> tuple[str, ...]:
        """出：本次采样判定为硬阻塞的环境条件（无则空元组）。

        **读 Reconciler 落下的快照，不在此处采样。** 采样要起子进程（``npu-smi``），
        而冻结在一个 tick 里会被调用若干次；采样一个 tick 一次、判定按需读快照，两者
        经 ``state/health.json`` 相接。落盘也让这条判定可离线复算——冻结输入里的值
        随判定一起存档，而它的来源是一份同样留在 run 目录里的产物。

        只取硬档。软档（温度进降频区、服务内存增长）是批次 2 的输入，**此处不消费
        是声明过的**：那条路要先有环境快照可比，才能说"这次不可比"。
        """
        data = self._json_or_none(self.run_dir / health.HEALTH_REL_PATH)
        latest = (data or {}).get("latest") if isinstance(data, dict) else None
        if not isinstance(latest, dict):
            return ()
        hard = latest.get("hard")
        return tuple(str(item) for item in hard or [])

    def _verify_round_artifacts(self, round_no: int) -> tuple[tuple[str, ...], int]:
        """校验本轮登记产物与登记的 sha256 是否一致（PolicyGate 第三层）。

        入：``round_no`` 轮号。出：``(被改动的路径, 未校验的份数)``。

        **补的是"算了存了但从不比对"**：登记时就算了 sha256，而此前没有任何地方比对
        它——于是产物的"存在性"受保护、"同一性"不受保护。被改过的基线不会报错，它只会
        让后面每一轮的收益都算在一个错的基准上。

        **超过 ``MAX_VERIFY_BYTES`` 的产物不校验，但计数并上报。** 阶段出口判定每 tick
        要跑若干次，重算 GB 级采集件的 sha256 代价不可接受。这个阈值天然把决策依据
        （JSON 产物，都很小）全覆盖，跳过的是体量大而不被直接读数的采集件。
        **"没校验"与"校验通过"不是一回事**，故如实计数——否则"查过了"这句话会在
        最需要它可靠的地方失效。
        """
        if self.artifacts is None:
            return (), 0
        tampered: list[str] = []
        unverified = 0
        for record in self.store.artifacts_by_round(round_no):
            path = str(record.get("path") or "")
            if not path or not record.get("sha256"):
                continue
            if int(record.get("size_bytes") or 0) > MAX_VERIFY_BYTES:
                unverified += 1
                continue
            ok, note = self.artifacts.verify(path)
            if not ok and "缺失" not in note:
                # 缺失由各阶段门禁按自己的语义处置（"尚未产出"与"产出后被删"在不同
                # 阶段含义不同）；此处只管"在、但不是原来那份"
                tampered.append(note)
        return tuple(tampered), unverified



    def unblock(self, *, detail: str = "") -> None:
        """解除 BLOCKED 并立即落盘——还原不落盘即是粘性地雷。

        入：``detail`` 解除说明（记入迁移历史）。出：无；当前非 BLOCKED 时
        机器层空操作，但落盘照做（幂等地对齐两条持久化通道也无害）。

        真机 27B 实证（BLOCKED 粘性）：``machine.unblock`` 只还原内存态，而
        阶段落盘（``_persist_phase_state``）只挂在 ``_apply_decision`` 的
        advance 之后——unblock 是 advance 直调，不经过它。顶层停在
        OPERATOR_TUNING 的 run 可以整天没有新的顶层迁移，两条持久化通道
        （``state/phase.json`` 与 runs 表的 current_phase）便双双冻结在进
        BLOCKED 的那一刻：每次 resume 读到的都是那个 BLOCKED，都得再
        --unblock；哪次忘了带就停摆。此处还原后立即落盘，block 的 entry
        留在 history 里作审计尾迹。

        【失败账分界点（11-08 件1）】真解除同时落 ``run_unblocked`` 事件，
        其 ts 是 ``_repeated_failures`` 的第二条起算线（与 codeid 分界同一条
        纪律：人工断言阻塞条件已变，旧失败不压新条件头上）。真机 r11 实锤：
        熔断计数跨 unblock 累计 3→4，解除后的第一次重试当场再熔断、零 agent
        会话——量具修复环（#51/#53 窗的停派递修法）被旧计数结构性挡在门外。
        解除后计数重起：同量具两连败先开窗交 agent 修，修不好烧满新账再熔断，
        兜底不丢。「真解除」认两层：机器层 BLOCKED（迁移类阻塞），或 run 级
        ``stop_reason=="blocked"``（熔断类停止——kind 失败上限不进机器
        BLOCKED，只记 run 停止原因，``_dispatch_planned`` 的熔断路径即此形）。
        两层都没有时是幂等空操作，不落分界点——否则一次顺手调用就能清空失败账。

        【点名快照（件1 时钟粒度补刀）】时刻判法在时钟粒度内会 tie——本机
        Windows 实测 ``datetime.now`` 量化步长毫秒级（300000 次紧循环读只有
        ~300 个不同值），解除前最后一笔失败的 ``finished_at`` 与本事件 ts 落进
        同一时钟步时等值，``rows_since`` 的严侧 ``>=`` 把确定在解除前的旧账
        数进新账，修复窗被同一毫秒内的旧账吃掉（test_unblocked_retry 闪败
        两枪同根）。故真解除同时在事件里落**点名快照** ``stale_task_ids``
        ＝解除时刻已在账的失败行 id 全集，``_repeated_failures`` 按行身份
        排除——确定事实不受时钟粒度影响；老事件无键回退时刻判法零回退。
        """
        was_blocked = self.machine.is_blocked
        retry_agent = was_blocked and self.machine.state.blocked_reason == "BLOCKED_AGENT"
        run_was_stopped = (self.store.get_run() or {}).get("stop_reason") == "blocked"
        self.machine.unblock(detail=detail)
        self.store.update_run(stop_reason=None)
        if was_blocked:
            # BLOCKED 往返＝重入：被阻塞 phase 的条目重开（runs+1、清 summary/
            # metrics、outputs 保留续追加），「末位=当前」不变式恢复。进 BLOCKED
            # 时源条目记的是 blocked 状态，这里重开即翻回执行中
            self.progress.enter(self.machine.phase)
        if was_blocked or run_was_stopped:
            self.store.append_event(
                "run_unblocked",
                {
                    "detail": detail,
                    "phase": self.machine.phase,
                    "round_no": self.machine.round_no,
                    "stale_task_ids": [
                        row.get("task_id") or ""
                        for row in self.store.tasks_by_state("failed")
                    ],
                },
                phase=self.machine.phase,
                round_no=self.machine.round_no,
            )
        self._reset_parked_domain_round(resume_human_block=run_was_stopped, retry_agent=retry_agent)
        self._persist_phase_state()  # noqa: SLF001 - 本方法就是它的公开薄壳

    def _reset_parked_domain_round(self, *, resume_human_block: bool = False, retry_agent: bool = False) -> None:
        """解除后把「可停车续走类终局」的域轮退回发车前，让它真的再试一次。

        * **Agent 失败或未交付**——只在本次解除 BLOCKED_AGENT 时重派，
          不把宿主安装失败等同样记为 failed 的轮次重新执行。

        * **现场类终局**（yield_failed／spawn_busy_refused）——失败原因在
          机器现场（serve 停不掉/卡面未清零），不在本轮工作内容；
        * **needs_input**——兼容旧版单独因缺料停泊的检查点。
        * **kernel 人工类失败**——执行器当拍停车，子状态仍在发车或收账。
          解除后丢开当前失败任务行，使用同一工作区重新发车。

        ``round_outcome`` 是持久化字段，unblock 只把相位从
        BLOCKED 翻回域相位，子状态仍停在 CONTROL、仍读到同一个 outcome，
        出口判定（control_decision）当场再判同一个终局——承诺结构上不可
        兑现，unblock 多少次都是一拍回弹（真机 115 实锤：卡忙被拒后两次
        unblock 均在 1 tick 内复现同一 detail）。退回 ``DOMAIN_YIELD``（发车
        序列起点）重走让渡与卡面检查；**烧掉旧发车**（尝试号＋1——旧
        spawn/collect 成功行按尝试号键控判定面，不换号则 COLLECT 一直读
        到「已交卷」当场再停车；11-14 needs_input 恢复死锁修复的域机形态）。
        其余 outcome（交付毕/扫尽/预算关门…）是本轮工作的真实结论，
        unblock 不得洗掉。
        """
        phase = self.machine.phase
        if not pm.is_domain_phase(phase):
            return
        round_no = self.machine.round_no
        state = self._read_domain_state(round_no)
        if not retry_agent and str(state.get("round_outcome") or "") not in dm.REARM_ON_UNBLOCK_OUTCOMES:
            task_kind = {dm.DOMAIN_SPAWN: "domain.spawn", dm.DOMAIN_COLLECT: "domain.collect"}.get(
                str(state.get("domain_state") or "")
            )
            if not (resume_human_block and phase == pm.DOMAIN_KERNEL
                    and state.get("slot") == pm.KERNEL_SLOT_KEY and task_kind):
                return
            latest = next(
                (row for row in reversed(self._domain_task_rows(round_no))
                 if row["kind"] == task_kind
                 and row["params"].get("slot") == pm.KERNEL_SLOT_KEY
                 and row["params"].get("spawn_attempt") == state.get("spawn_attempts")),
                None,
            )
            if not latest or latest["state"] != "failed" or not (latest["metrics"] or {}).get("human_required"):
                return
            if latest["metrics"]["human_required"] == "post_run_cleanup_pending":
                return
        state["domain_state"] = dm.DOMAIN_YIELD
        state.pop("round_outcome", None)
        state.pop("result_status", None)
        state.pop("status_detail", None)
        state.pop("proposals_rejected", None)
        state["spawn_attempts"] = int(state.get("spawn_attempts") or 1) + 1
        if retry_agent:
            # 仅本次重派隔离旧交付，后续崩溃恢复仍可直接接收新交付。
            state["agent_retry_attempt"] = state["spawn_attempts"]
        self._write_domain_state(round_no, state)
        self.store.append_event(
            "domain_round_rearmed",
            {
                "slot": state.get("slot"),
                "macro_cycle": state.get("macro_cycle"),
                "domain_state": dm.DOMAIN_YIELD,
                "spawn_attempts": state["spawn_attempts"],
                "detail": "解除阻塞后在原工作区重新调起当前角色",
            },
            phase=phase,
            round_no=round_no,
        )

    def accept_artifacts(self, rel_paths: list[str]) -> list[dict[str, Any]]:
        """人工复核后重登记 run 产物摘要，并留 ``artifact_accepted`` 事件。"""
        accepted: list[dict[str, Any]] = []
        for rel in rel_paths:
            record = self.store.get_artifact(rel)
            old = str((record or {}).get("sha256") or "")
            try:
                fresh = self.artifacts.register(
                    rel,
                    type_=str((record or {}).get("type") or "accepted"),
                    produced_by_task="cli:accept_artifact",
                    round_no=(record or {}).get("round_no") or self.machine.round_no,
                )
            except FileNotFoundError:
                accepted.append(
                    {"path": rel, "old": old, "new": "", "error": "产物不存在"}
                )
                continue
            self.store.append_event(
                "artifact_accepted",
                {"path": rel, "old_sha256": old, "new_sha256": fresh["sha256"]},
                phase=self.machine.phase,
                round_no=self.machine.round_no,
            )
            accepted.append({"path": rel, "old": old, "new": fresh["sha256"]})
        return accepted

    @staticmethod
    def _json_or_none(path: Any) -> dict[str, Any] | None:
        """入：``path`` 文件路径。出：解析后的 JSON 对象；不可读时为 None。"""
        import json

        try:
            data = json.loads(path.read_bytes())
        except (OSError, ValueError):
            return None
        return data if isinstance(data, dict) else None

    def _queued_count(self, kind: str) -> int:
        """入：``kind`` 动作类型。出：该类型排队**或执行中**的任务数。

        用于在途去重：规划器不知道上一个 tick 排的任务是否已执行，由调用方据此
        避免重复入队。121 刀 2c 起 running 也计数——此前只数 queued，对
        「另一个驱动正在执行的同 kind 任务」完全失明（双驱动下 spawn 的提交
        窗口重叠、collect 被重复内联执行的直接机制）；单驱动下任务在 tick 内
        同步跑完，本方法见不到 running 行（开库校准会把死进程的 running 行
        标失败），计数变化对单驱动零影响。
        """
        return sum(
            1
            for state in ("queued", "running")
            for row in self.store.tasks_by_state(state)
            if row.get("kind") == kind
        )

    def _completed_kinds(self, phase: str, round_no: int) -> list[str]:
        """入：``phase`` 阶段、``round_no`` 轮号。
        出：该阶段该轮内已成功的任务类型列表（去重排序）。
        """
        kinds = {
            row["kind"]
            for row in self.store.tasks_by_state("succeeded")
            if row.get("phase") == phase and int(row.get("round_no") or 0) == round_no
        }
        return sorted(kinds)




    def _load_resolved(self) -> dict[str, Any]:
        """出：``baseline/resolved.json`` 的内容；尚未解析时为空字典。"""
        import json

        path = self.run_dir / "baseline" / "resolved.json"
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        return data if isinstance(data, dict) else {}

    @staticmethod
    def reject_retired_run_before_open(run_dir: Path) -> None:
        """拒绝续跑旧相位，避免开库时的自动迁移先改写旧 run。"""
        run_dir = Path(run_dir)
        db_path = run_dir / "state" / "coordinator.db"
        if not db_path.is_file():
            return
        # WAL 中可能有尚未 checkpoint 的当前阶段；immutable 会忽略它。
        # 有 WAL 时读连接须读取 WAL，不能用主库里的过时阶段放行旧 run。
        has_wal = Path(f"{db_path}-wal").exists()
        mode = "mode=ro" if has_wal else "immutable=1"
        connection = sqlite3.connect(f"file:{db_path.resolve().as_posix()}?{mode}", uri=True)
        try:
            row = connection.execute("SELECT current_phase FROM runs LIMIT 1").fetchone()
        finally:
            connection.close()
        if row is None:
            return
        Coordinator._verify_domain_chain_snapshot(run_dir)
        phase = row[0]
        if isinstance(phase, str):
            Coordinator._require_live_phase(phase)
        snapshot_path = run_dir / "state" / "phase.json"
        try:
            snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        if isinstance(snapshot, dict):
            blocked_from = snapshot.get("blocked_from")
            if isinstance(blocked_from, str) and blocked_from:
                Coordinator._require_live_phase(blocked_from)

    def _load_phase_state(self) -> pm.PhaseState:
        """出：从控制态恢复的阶段状态；新 run 则为初始状态。

        恢复而非重置，是断点续跑的基础。优先读 ``state/phase.json``——它含阻塞来源
        与迁移历史，而控制态只有阶段与轮号。缺了阻塞来源，``--unblock`` 会回落到
        INIT 而非被阻塞的那个阶段，已完成的工作全部重来。
        """
        run = self.store.get_run()
        if not run:
            self.store.create_run(
                model=str(self.params.get("model", "")),
                intent=self.params.get("intent"),
                budget_minutes=self.params.get("budget_minutes"),
            )
            self._write_intent()
            self._write_domain_chain_snapshot()
            self._emit_domain_skip_event()
            return pm.PhaseState(phase=pm.INIT, round_no=1)

        # Runs created before the snapshot existed acquire it after the read-only
        # live-phase and deployment checks in reject_retired_run_before_open.
        if not (self.run_dir / "state" / "domain_chain.json").is_file():
            self._write_domain_chain_snapshot()
        snapshot = self._read_phase_snapshot()
        if snapshot is not None:
            # 以控制态的阶段与轮号为准（它是单写者 advance 的落点），其余字段取快照
            snapshot.phase = run.get("current_phase") or snapshot.phase
            snapshot.round_no = int(run.get("round_no") or snapshot.round_no)
            self._require_live_phase(snapshot.phase)
            if snapshot.blocked_from:
                self._require_live_phase(snapshot.blocked_from)
            return snapshot
        phase = run.get("current_phase") or pm.INIT
        self._require_live_phase(phase)
        return pm.PhaseState(
            phase=phase,
            round_no=int(run.get("round_no") or 1),
            stop_reason=run.get("stop_reason"),
        )

    @staticmethod
    def _require_live_phase(phase: str) -> None:
        """拒绝用现役相位机续跑已退役相位的旧 run。"""
        if pm.is_domain_phase(phase) and phase not in pm.DOMAIN_TRANSITIONS:
            raise ValueError(f"run 的阶段 {phase!r} 不在当前 domain_chain.yaml 中，不得用本配置续跑")
        if phase not in pm.PHASES:
            raise ValueError(
                f"run 的阶段 {phase!r} 已不受当前编排器支持；"
                "不得用新代码续跑旧流程，请保留原 run 现场并用原版本处理"
            )

    def _write_domain_chain_snapshot(self) -> None:
        from tuner.state.artifacts import atomic_write_json

        atomic_write_json(self.run_dir / "state" / "domain_chain.json", {
            "chain_order": list(domain_chain.DOMAIN_CHAIN_ORDER),
            "transitions": {slot: sorted(targets) for slot, targets in domain_chain.DOMAIN_CHAIN_TRANSITIONS.items()},
            "fingerprint": domain_chain.current_fingerprint(),
        })

    @staticmethod
    def _verify_domain_chain_snapshot(run_dir: Path) -> None:
        """Verify the saved structure and its deployment before changing an existing run."""
        path = run_dir / "state" / "domain_chain.json"
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
            order, edges = domain_chain.parse_structure(saved, source=str(path))
            fingerprint = domain_chain.structure_fingerprint(order, edges)
            if saved.get("fingerprint") != fingerprint:
                raise ValueError("域链内容与快照指纹不一致")
        except FileNotFoundError:
            return
        except (OSError, ValueError, RuntimeError) as exc:
            raise ValueError(f"{path} 读不出或不合法") from exc
        if fingerprint != domain_chain.current_fingerprint():
            raise ValueError(
                f"起跑时的域链与当前部署不一致：{saved.get('chain_order')} → {list(domain_chain.DOMAIN_CHAIN_ORDER)}。"
                "请恢复原来的 domain_chain.yaml 再续跑，或使用新域链新建 run。"
            )

    def _read_phase_snapshot(self) -> pm.PhaseState | None:
        """出：``state/phase.json`` 还原的阶段状态；不可读时为 None。"""
        import json

        path = self.run_dir / "state" / "phase.json"
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(data, dict):
            return None
        try:
            return pm.PhaseState.from_dict(data)
        except (TypeError, KeyError):
            return None

    def _write_intent(self) -> None:
        """出：无（把意图写入 ``state/intent.json``）。

        意图是 INIT 门禁的输入，须以磁盘产物形式存在：控制态记录只在库内，而判定
        输入的冻结一律从产物读取，这样离线重放不依赖数据库。
        """
        intent = self.params.get("intent")
        if not isinstance(intent, dict):
            return
        from tuner.state.artifacts import atomic_write_json

        atomic_write_json(self.run_dir / "state" / "intent.json", intent)

    def _persist_phase_state(self) -> None:
        """出：无（把阶段游标与轮号写回控制态，并把完整阶段状态落盘）。

        控制态只存当前阶段与轮号；而阻塞来源、阻塞原因与迁移历史同样要跨进程保留
        ——``--unblock`` 要回到被阻塞的那个阶段，缺了来源就只能回落到 INIT，已完成
        的工作全部重来（真机实测即如此）。
        """
        self.store.enter_phase(self.machine.phase, self.machine.round_no)
        fields: dict[str, Any] = {
            "current_phase": self.machine.phase,
            "round_no": self.machine.round_no,
        }
        if self.machine.state.stop_reason:
            fields["stop_reason"] = self.machine.state.stop_reason
        self.store.update_run(**fields)
        self._write_phase_snapshot()

    def _write_phase_snapshot(self) -> None:
        """出：无（把阶段状态写入 ``state/phase.json``）。"""
        from tuner.state.artifacts import atomic_write_json

        try:
            atomic_write_json(
                self.run_dir / "state" / "phase.json", self.machine.state.to_dict()
            )
        except OSError:
            pass  # 落盘失败不应中断循环；恢复时会回落到控制态里的阶段与轮号

    def _write_stop_account(self, reason: str, detail: str = "") -> None:
        """入：``reason`` 停止原因、``detail`` 说明。出：无。

        记账核心两件：``run_stopped`` 事件＋runs 行 ``stop_reason``——从
        :meth:`_record_stop` 抽出的纯记账面，供 stopped 专用收口
        (:meth:`_stop_gracefully`) 复用：亚秒先落，SIGKILL 截断时这两件
        任何形态下保住（v2 方案 §6 降级设计）。
        """
        self.store.append_event(
            "run_stopped",
            {"reason": reason, "detail": detail},
            phase=self.machine.phase,
            round_no=self.machine.round_no,
        )
        self.store.update_run(stop_reason=reason)

    def _finalize_round_usage(self, reason: str) -> None:
        """入：``reason`` 停止原因。出：无。

        停终 reason（预算耗尽/崩溃/人工硬停）的用量收账——消费面在
        ``round_budget.finalize_usage``（stopped 映射 cancelled）；失败
        留痕不挡收口。既有 ``_record_stop`` 路径与 stopped 收口同源走它，
        两处不各写一份。
        """
        if reason not in {"budget_exhausted", "crashed", "stopped"}:
            return
        from tuner.round_budget import finalize_usage
        try:
            finalize_usage(self.run_dir, reason)
        except (ValueError, OSError, KeyError, TypeError, AttributeError) as exc:
            self.store.append_event(
                "round_usage_verification_failed", {"error": str(exc)}
            )

    def _sweep_spawned_children(self, source: str) -> list[dict]:
        """档 2 统一收队的协调器委托（:meth:`_stop_gracefully` 与 closed
        收口扫荡共用的收队段）。

        挂在 stopped/closed 语义产生点（v2 不变式 2：停泊/崩溃不清场——
        resume 接管在飞子进程）。报告落 ``children_swept`` 事件：收队是
        人工硬停与收口的执行面，事件流是第一手取证。
        """
        from tuner.kernel_stop import stop_spawned_children

        reports = stop_spawned_children(self.run_dir, source=source)
        self.store.append_event(
            "children_swept",
            {"source": source, "reports": reports},
            phase=self.machine.phase,
            round_no=self.machine.round_no,
        )
        return reports

    def _await_agent_retreat_on_close(self) -> None:
        """closed 前的活域 agent 优雅退场窗（121 刀 4a）。

        收口判定成立时若有 agent 还在飞（上一域的退场/收尾残翼——brief
        承诺的是「发车时刻已验零」而非独占），先给有界窗让它自主退场；
        窗尽即走 ``_record_stop("closed")`` 的统一收队梯强收。窗内零新
        派发（本进程已在收口路径上），只同步轮询清点面：1s 步进，窗长
        :data:`CLOSE_AGENT_GRACE_S`（与停机预算同源）。事实落
        ``agent_retreat_window`` 事件（窗口形态的取证第一手）；常态零
        成本——无活 agent 直接返回、不等待不落事件。
        """
        from tuner.kernel_stop import live_spawned_children

        grace = float(self.params.get("close_agent_grace_s", CLOSE_AGENT_GRACE_S))
        try:
            live = live_spawned_children(self.run_dir)
            if not live:
                return
            start = time.monotonic()
            deadline = start + max(0.0, grace)
            while live:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                time.sleep(min(1.0, remaining))
                live = live_spawned_children(self.run_dir)
        except Exception as exc:
            logging.getLogger(__name__).warning("无法确认角色退场，保留现场并继续：%s", exc)
            return
        self.store.append_event(
            "agent_retreat_window",
            {
                "waited_s": round(time.monotonic() - start, 1),
                "grace_s": grace,
                "outcome": "window_expired" if live else "exited",
                "remaining_pids": [entry["pid"] for entry in live],
            },
            phase=self.machine.phase,
            round_no=self.machine.round_no,
        )

    def _stop_gracefully(self, detail: str) -> None:
        """stopped（人工硬停）专用有序收口——段间独立 try，一段失败不拦其余。

        次序即预算（v2 方案 §6）：关键账亚秒最先落 → 统一收队（TERM→5s→
        KILL＋标记清扫，≤7s——花钱的最先杀）→ 服务停梯最慢故殿后 → 租约
        放 → 进度面收笔。不走 :meth:`_record_stop`：那里 finalize 在停服
        之后且无分段——半截 SIGKILL 会把最关键的账截掉，而本收口把账前置。
        """
        try:
            self._write_stop_account("stopped", detail)
            self._finalize_round_usage("stopped")
        except Exception:  # noqa: BLE001 - fail-soft 分段：记账失败不拦收尾
            pass
        try:
            self._sweep_spawned_children(source="stop_signal")
        except Exception:  # noqa: BLE001
            pass
        try:
            self._release_service("stopped")
        except Exception:  # noqa: BLE001
            pass
        try:
            for lease in self.resources.active_leases():
                self.resources.release(lease)
        except Exception:  # noqa: BLE001
            pass
        try:
            self.progress.set_status("stopped")
        except Exception:  # noqa: BLE001
            pass
        try:
            self._refresh_workflow_state()
        except Exception:  # noqa: BLE001
            pass

    def _record_stop(self, reason: str, detail: str = "") -> None:
        """入：``reason`` 停止原因、``detail`` 说明。出：无（写入事件与 run 状态，
        并按需回收服务；``closed`` 终态再自动退役清理）。"""
        self._write_stop_account(reason, detail)
        # 进度文件：顶层状态对齐停车/收口事实；closed 时 close 条目一并收笔
        # （_apply_decision 先写终报后 _record_stop，提取器此刻读得到）。
        if reason == "closed":
            self.progress.finish(
                pm.CLOSE, reason, round_no=self.machine.round_no
            )
        self.progress.set_status(reason)
        released = self._release_service(reason)
        if reason == "closed":
            # 121 刀 1：closed 收口扫荡——_release_service 只停脊柱自家服务
            # （基线管家），域 agent 自起的远端部署记在各自工作区注册表里，
            # 脊柱任何让渡/收口路径都够不着它们（收口后 22 秒 kernel agent
            # 起自己的 PD 部署占满 16 卡直到人工清场的形态）。统一收队梯杀
            # 进程＋停远端服务，fail-soft：扫荡是善后，失败留痕不拦收口
            # （收口是判定结论）；blocked/paused 等停泊不走这里（resume 接管
            # 在飞子进程的不变式与 stopped 收口同款）。
            try:
                self._sweep_spawned_children(source="run_closed")
            except Exception as exc:  # noqa: BLE001 - fail-soft：扫荡失败不拦收口
                self.store.append_event(
                    "children_sweep_failed",
                    {"source": "run_closed", "error": f"{type(exc).__name__}: {exc}"},
                    phase=self.machine.phase,
                    round_no=self.machine.round_no,
                )
        self._finalize_round_usage(reason)
        if reason == "closed":
            # CLOSE tick 永远不来（run 循环见 stop_reason 即退出），服务回收
            # 由 _release_service 在此完成——checklist 的最后一步由这里收账
            if released:
                self.progress.finish_step("service.stop", "done", "服务已回收")
            else:
                self.progress.finish_step("service.stop", "failed", "服务释放未确认，见 service_release_failed")
            self._auto_retire_on_close()
        self._refresh_workflow_state()

    def _auto_retire_on_close(self) -> None:
        """收口终态自动收走自己的东西（retire 自动化面、170606 事故根治步）。

        退役 run 的账内改动跨 run 遗留共享树，此前的闭环依赖人记得跑
        ``retire``——人工兜底里的「残余＝run 产物」误判曾 rm -rf 整目录
        删掉出厂标配（115 run B 三连崩的根因）。账本完整性刀让机器清得
        干净，本钩子让「清」这个动作不再等人：``closed`` 当刻自动按账
        回退树面＋盘点产物（**不带 purge**：产物删除留显式——mtime 严侧
        分界防得住「被后续构建覆盖」、防不住「被别的 run 复用」，那层
        留人裁）。``blocked``/``budget_exhausted``/``paused``/``stalled``
        停泊不触发（resume 还要续跑，清了就把停泊 run 的工作毁了）。
        fail-soft：清理异常不拦收口——收口是判定结论，清理是善后；失败
        落 ``auto_retire_failed`` 事件留痕，人工补跑 ``retire`` 即可。
        """
        try:
            from tuner import retire as retire_mod

            retire_mod.retire_run(
                self.store,
                self.run_dir,
                purge=False,
                deps=ExecutorDeps(run_dir=self.run_dir),
            )
        except Exception as exc:  # noqa: BLE001
            self.store.append_event(
                "auto_retire_failed",
                {"error": str(exc)},
                phase=self.machine.phase,
                round_no=self.machine.round_no,
            )

    def _release_service(self, reason: str) -> bool:
        """入：``reason`` 停止原因。出：是否无需进一步清理。

        非正常结束时（阻塞、停滞、预算耗尽）与收口（closed）都经此回收——服务
        占着共享集群的计算卡与端口，不释放会使下一个 run 在预检阶段被端口占用
        拦住，而排查方向完全指向别处。收口路径原以为「CLOSE 阶段本就会派停服
        任务」，实际 CLOSE tick 永远不来（run 循环见 stop_reason 即退出），
        0.5B 收口后服务一直占着——故收口当刻在 ``_apply_decision`` 内同步调用
        本方法；``_close`` 规划器的 service.stop 派发只作 resume 兜底路径。

        以 ``keep_service_on_stop`` 关闭该行为：阻塞后若要连上服务排查现场，
        保留它比产物更直接。默认回收，因为"下一个 run 被莫名拦住"的代价高于
        "少一次现场排查"，且日志与产物都已落盘。**豁免词表显式排除
        ``stopped``**（v2 §7）：``tuner stop`` 是人明确说「拆」，硬停不停服
        会让该旗把拆台变成停泊——既有 reason 的豁免行为零变化。
        """
        if self.params.get("keep_service_on_stop") and reason != "stopped":
            return True
        from tuner.resources.service import ServiceManager

        manager = self.deps.services
        try:
            if manager is None or not (manager.is_running() or (
                    isinstance(manager, ServiceManager) and manager.deployed_service())):
                return True
            stopped = manager.stop()
        except Exception as exc:
            self.store.append_event("service_release_failed", {"reason": reason, "detail": str(exc)},
                                    phase=self.machine.phase, round_no=self.machine.round_no)
            return False
        for lease in self.resources.active_leases():
            self.resources.release(lease)
        self.store.append_event(
            "service_released",
            {"reason": reason, "stopped": stopped},
            phase=self.machine.phase,
            round_no=self.machine.round_no,
        )
        return True

    def _emit_phase_event(self, event_type: str, payload: dict[str, Any]) -> None:
        """入：``event_type`` 事件类型、``payload`` 事件内容。出：无（写入事件流）。

        阶段机经本回调发事件，故判定输入随事件落盘，离线重放据此重算迁移。
        """
        self.store.append_event(
            event_type,
            payload,
            phase=self.machine.phase,
            round_no=self.machine.round_no,
        )

    def close(self) -> None:
        """出：无（释放租约与数据库连接）。"""
        self._refresh_workflow_state()
        for lease in self.resources.active_leases():
            self.resources.release(lease)
        self.store.close()
