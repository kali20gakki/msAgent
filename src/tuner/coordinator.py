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
import os
import sqlite3
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tuner import ladder, process
from tuner.domains.result import (
    load_iteration_log,
    load_result_proposals,
)
from tuner.executors import register_all
from tuner.executors import report as report_exec
from tuner.executors.base import ExecutorDeps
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
from tuner.state.reconcile import Reconciler
from tuner.state.store import StateStore
from tuner.tasks.dispatcher import Dispatcher, ExecutorRegistry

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
        # 代码身份要**尽早**算：进程刚 import 完，磁盘上的文件还没机会被换掉。
        # 放到 tick 里算就会算成"当前磁盘"而不是"本进程跑的那份"。
        self._code = self._observe_code_identity()
        # 复用与失败计数同一条分界语义（见 _observe_code_identity）：旧代码判下
        # 的成功不算这份代码的账——装新代码后同参数须真执行，而不是把旧判据
        # 钦定的结论再复用一遍。观测在 machine 构造之后（code_change 事件要记
        # 当前阶段），赋值在任何派发之前（run 之前），无竞态
        self.dispatcher.code_boundary = str(self._code.get("since") or "")

    # ------------------------------------------------------------ 循环

    def run(
        self, *, max_ticks: int = 1000, deadline: float | None = None
    ) -> RunOutcome:
        """驱动循环直至结束。

        入：``max_ticks`` tick 数上限（防御性上限，正常结束由阶段决定）、
        ``deadline`` 截止时刻（``time.monotonic`` 基准），超过即按预算耗尽结束。
        出：:class:`RunOutcome`。
        """
        ticks = 0
        # 预算同时约束 agent 调起（见 _agent_deadline）。原先调起读的是一个没有
        # 产出方的 params["deadline"]，故从没被限制过
        self._run_deadline = deadline
        # 入口即一个 tick 边界：合法的暂停请求在此停泊（含 spawn 后立刻 pause 的
        # 竞态情形）；死进程遗留的请求（pid 对不上）在此收尸——resume 不被旧请求绊住
        paused = self._consume_pause_request(ticks)
        if paused is not None:
            return paused
        while ticks < max_ticks:
            if deadline is not None and time.monotonic() > deadline:
                self._record_stop("budget_exhausted")
                return RunOutcome(
                    self.machine.phase,
                    self.machine.round_no,
                    ticks,
                    "budget_exhausted",
                    "已达时间预算",
                )
            paused = self._consume_pause_request(ticks)
            if paused is not None:
                return paused
            ticks += 1
            outcome = self.tick()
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
        #    同纪律。查3「端口被他人占」在 decide_next_phase 预相位门消费
        #    （BLOCKED_ENV，可解除停车）；查5 预算的停机语义留在 run() 顶既有
        #    budget_exhausted（行为等价门：不另开第二停机路径）。KERNEL 租借
        #    发车后不探端口：脊柱服务已让渡，端口可能被 agent 合法占用。
        run_world_checks(
            self.run_dir,
            intent_mode=self.params.get("intent_mode", "full_loop"),
            reconcile_report=report,
            deadline=getattr(self, "_run_deadline", None),
            leased_handoff_active=self._kernel_leased_handoff_active(),
            runner=self.reconciler.command_runner,
        )

        # 用户声明目标达到后，待在飞任务清场再收口。
        if pm.outer_of(phase) not in (pm.CLOSE, pm.BLOCKED):
            from tuner.state import decision as sd

            verdict = sd.objective_attained(self.run_dir)
            if verdict is not None:
                if self.dispatcher.running_count() > 0:
                    # 在飞未清：本 tick 只持有（不派新活、不迁移），等在飞
                    # 跑完落账——下一 tick 重判后进收口。栅栏语义与正常迁移
                    # 推迟同族，只是不叠 phase_barrier_hold 事件流
                    outcome.detail = (
                        "objective 快速通道：目标已达标，等在飞任务跑完落账后"
                        f"收口（{verdict.reason}）"
                    )
                    return outcome
                fast = pm.Decision(
                    target=pm.CLOSE,
                    reason=pm.ExitReason.TARGET_REACHED,
                    detail=verdict.reason,
                    predicate_inputs={
                        "fast_lane": "objective_attained",
                        "verdict_action": verdict.action,
                        "derived_state": verdict.derived_state,
                    },
                )
                return self._apply_decision(outcome, fast, phase)

        # 3. 域相位由子状态机推进；其他相位直接规划。
        inputs = self._freeze(phase, round_no)
        if pm.is_domain_phase(phase):
            self._ensure_domain_state(round_no, phase)
            self._advance_domain_state(round_no, phase)
            inputs = self._freeze(phase, round_no)
        context = self._plan_context(phase, round_no, inputs)
        if self._dispatch_planned(outcome, context) == "yield":
            return outcome

        # 5. 任务执行后重新冻结：产物已变，判定须基于最新事实
        if outcome.tasks:
            inputs = self._freeze(phase, round_no)

        # 6. 判定与迁移
        decision = decide_next_phase(inputs)
        if decision is None:
            if (
                pm.is_domain_phase(phase)
                and not outcome.tasks
                and self._domain_can_advance(round_no, phase)
            ):
                # #49 同族（域对应物）：files 类跳支、判定记账类迁移规划器
                # 合法空手——子状态机还有格子可走，停泊即进程退出、下一 tick
                # 永远不来。放行续走；推不动又派不出才落到 idle 账（stalled）
                return outcome
            return self._handle_idle(outcome)
        return self._apply_decision(outcome, decision, phase)

    # ------------------------------------------------------------ 内部

    def _materialize_kernel_brief_at_entry(self, source: str) -> None:
        """KERNEL 槽位入口：物化 kernel brief（脊柱侧边界面的 entry 件）。

        入：``source`` 迁移源阶段（外层≠KERNEL——PRELUDE 首入或域链 reloop）。
        出：无。装配成功＝落盘＋``kernel_brief_materialized`` 事件；装配失败
        ＝迁 BLOCKED 具名停车（``BLOCKED_ROUND_ARTIFACT`` 族）——不带半份
        接口进槽；解除后再入槽时本钩自会重试装配（BLOCKED→KERNEL 也是跨
        外层入槽边）。

        """
        from tuner.domains import kernel_slot

        entry = "first" if pm.outer_of(source) == pm.PRELUDE else "reloop"
        invocation_no = self._slot_invocation_count("kernel")
        artifacts, prior_state = self._prior_slot_artifacts("kernel")
        own_prior = self._own_prior_result("kernel")
        own_workspace, own_result = own_prior if own_prior else (None, None)
        if prior_state is None and own_workspace:
            prior_state = str(Path(own_workspace) / kernel_slot.KERNEL_RESULT_NAME)
        try:
            path = kernel_slot.materialize_kernel_brief(
                run_dir=self.run_dir,
                resolved=self._load_resolved() or {},
                params=self.params,
                macro_cycle=self.machine.state.macro_cycle,
                invocation_no=invocation_no,
                entry=entry,
                code_id=str(self._code.get("code_id") or ""),
                time_budget=self._time_budget_table(),
                prior_artifacts=artifacts,
                prior_state=prior_state,
                prior_private_state=handlers._anchor_prior_private_state(own_result, own_workspace),
                prior_workspace=own_workspace,
            )
        except (ValueError, OSError) as exc:
            self.machine.advance(
                pm.Decision(
                    target=pm.BLOCKED,
                    reason="kernel_brief_failed",
                    detail=f"KERNEL 槽位入口 brief 装配失败：{exc}",
                    blocked_reason="BLOCKED_ROUND_ARTIFACT",
                )
            )
            return
        self.store.append_event(
            "kernel_brief_materialized",
            {
                "path": path.relative_to(self.run_dir).as_posix(),
                "entry": entry,
                "macro_cycle": self.machine.state.macro_cycle,
                "invocation_no": invocation_no,
            },
            phase=self.machine.phase,
            round_no=self.machine.round_no,
        )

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

        # 跨外层进 KERNEL 或 agent 再调起时物化新任务书。
        if (
            pm.outer_of(phase) != pm.KERNEL
            and pm.outer_of(decision.target) == pm.KERNEL
        ) or (
            phase == pm.E_PRIME_REPROFILE
            and decision.target == pm.E_PRIME_REPROFILE
            and decision.reason == pm.ExitReason.KEEP_CONTINUE
        ):
            self._materialize_kernel_brief_at_entry(phase)

        self._persist_phase_state()
        outcome.transition = f"{phase} → {decision.target}"
        outcome.progressed = True

        if decision.target == pm.CLOSE:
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
        """返回内置 agent 登记表；跳过名单只影响可选域，kernel 始终在场。"""
        from tuner.domains import registry as dreg

        return dreg.builtin_registry(skip=self._skip_domains()), []

    def _skip_domains(self) -> frozenset[str]:
        """返回本 run 跳过的域名；新 run 缺省全配。"""
        raw = self.params.get("skip_domains")
        if isinstance(raw, (list, tuple, set, frozenset)):
            return frozenset(str(name) for name in raw)
        return frozenset()

    def _kernel_brief_missing(self) -> bool:
        """出：本次 KERNEL 调用（macro_cycle×invocation_no 键控）的
        kernel_brief.json 是否缺席——unblock 补 fire 入口钩的幂等条件。"""
        from tuner.domains import brief as dbrief

        invocation_no = self._slot_invocation_count(pm.KERNEL_SLOT_KEY)
        workspace = dbrief.kernel_round_dir(
            self.run_dir, self.machine.state.macro_cycle, invocation_no
        )
        return not (workspace / "kernel_brief.json").is_file()

    def _emit_domain_skip_event(self) -> None:
        """新 run 发车时对用户跳过的域逐名记录事件。"""
        for name in sorted(self._skip_domains()):
            self.store.append_event(
                "domain_agent_skipped",
                {"slot": name, "reason": "user_specified"},
                phase=pm.INIT,
                round_no=1,
            )

    def _kernel_leased_handoff_active(self) -> bool:
        """KERNEL 租借窗内不探端口，避免把 agent 自测误判为外部抢占。"""
        return pm.outer_of(self.machine.phase) == pm.KERNEL

    def _domain_routing_keys(self) -> dict[str, Any]:
        """返回下一个未访域的接手信息；没有可选域时目标为 None。"""
        registry, _ = self._domain_registry()
        return {
            "domain_registry_active": True,
            "domain_registry_errors": [],
            "domain_next_phase": self._domain_next_phase(registry),
        }

    def _domain_next_phase(self, registry: Any) -> str | None:
        """出：本宏周期链序内第一个未访域的相位名；全访毕/无注册＝None。"""
        if registry is None or not registry.is_active:
            return None
        visited = self._domain_visited_slots()
        for slot in registry.slots_in_order():
            if slot not in visited:
                return pm.domain_phase_name(slot)
        return None

    def _domain_visited_slots(self) -> set[str]:
        """出：本宏周期内已访域槽位（迁移历史倒查）。

        反向走 history：遇「域相位 → E_PRIME_REPROFILE」即宏周期边界（reloop
        边），更早的访位属上一周期；其余「X → 域相位」的边收集其槽位。BLOCKED
        回流不改写访位（unblock 回来还是本周期）。history 随 state/phase.json
        全量落盘，resume 后照常成立。
        """
        visited: set[str] = set()
        for entry in reversed(self.machine.state.history):
            source = str(entry.get("from") or "")
            target = entry.get("to")
            if pm.is_domain_phase(source) and target == pm.E_PRIME_REPROFILE:
                break
            if isinstance(target, str) and pm.is_domain_phase(target):
                slot = pm.domain_slot_of(target)
                if slot:
                    visited.add(slot)
        return visited

    def _entry_slot_name(self, entry: dict[str, Any]) -> str | None:
        """入：一条迁移历史条目。出：若该条目是「跨外层进某槧位」事件，
        出其槧位名（域注册键或 ``"kernel"``）；KERNEL 内部边/非进槧位边
        （如进 CLOSE/BLOCKED）＝None。

        KERNEL 相位的 ``keep_continue`` 自环表示外部 kernel agent 再独立调起一次，
        新任务书使用新的工作区；其他自环只重进当前相位。
        """
        target = entry.get("to")
        if not isinstance(target, str):
            return None
        source = str(entry.get("from") or "")
        if source == pm.BLOCKED:
            # 解除（unblock）恒回到 blocked_from 记的那个相位（machine.unblock
            # 的 target 单源），从未代表「跨外层进某槧位」的新调起——它是
            # 恢复进 BLOCKED 前正在进行的那次调用，不是第二次。不排除会把
            # BLOCKED→域相位／BLOCKED→KERNEL 内层都误计成新调起（005059
            # 真机实锤：needs_input 停车解除后 invocation_no 被多算一次，
            # brief 写进了错的工作区）。
            return None
        if pm.is_domain_phase(target):
            return pm.domain_slot_of(target)
        if (
            target == pm.E_PRIME_REPROFILE
            and source == pm.E_PRIME_REPROFILE
            and entry.get("reason") == pm.ExitReason.KEEP_CONTINUE
        ):
            return "kernel"
        if pm.outer_of(target) == pm.KERNEL and pm.outer_of(source) != pm.KERNEL:
            return "kernel"
        return None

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
        if isinstance(result, dict) and isinstance(result.get("proposals"), list):
            for rel in result["proposals"]:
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
            return None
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

    def _goal_reached(self) -> bool:
        """出：user_goal 生效态累计是否已达标（objective 快通道同源判据——
        tick 头 2½ 的域内对应面，CONTROL 判序第一位）。"""
        from tuner.state import decision as sd

        return sd.objective_attained(self.run_dir) is not None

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

    def _macro_cycle_gain_pct(self) -> float | None:
        """出：本宏周期内已 KEEP 提案的最大实测增量（%）；无 keep＝None。

        周期号取机器态（domain→KERNEL reloop 时 +1，域轮进行中＝当前周期）；
        逐域轮读 domains/<slot>/c{M}-r*/domain_verdict.json 的 verdict_rows。
        reloop 衰减门消费——增益 None＝整周期零测量＝关门（无证据不续走）。
        """
        domains_dir = self.run_dir / "domains"
        if not domains_dir.is_dir():
            return None
        cycle = int(getattr(self.machine.state, "macro_cycle", 0) or 0)
        best: float | None = None
        for verdict_path in domains_dir.glob(f"*/c{cycle}-r*/domain_verdict.json"):
            try:
                data = json.loads(verdict_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(data, dict):
                continue
            for row in data.get("verdict_rows") or []:
                if not isinstance(row, dict) or row.get("outcome") != "keep":
                    continue
                gain = row.get("measured_delta_pct")
                if isinstance(gain, (int, float)) and (
                    best is None or float(gain) > best
                ):
                    best = float(gain)
        return best

    def _domain_workspace(
        self, state: dict[str, Any], round_no: int
    ) -> Path | None:
        """出：该域轮的工作区；slot 缺席＝None（路径单源＝brief.domain_round_dir）。"""
        slot = str(state.get("slot") or "")
        if not slot:
            return None
        from tuner.domains import brief as dbrief

        return dbrief.domain_round_dir(
            self.run_dir,
            slot,
            int(state.get("macro_cycle") or 0),
            max(1, self._slot_invocation_count(slot)),
        )

    def _read_domain_result(
        self, state: dict[str, Any], round_no: int
    ) -> dict[str, Any] | None:
        """出：工作区 result.json（隔离/缺件/坏件＝None——收账与提案体共用读点）。"""
        workspace = self._domain_workspace(state, round_no)
        if workspace is None:
            return None
        try:
            data = json.loads((workspace / "result.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return data if isinstance(data, dict) else None

    def _domain_proposal_by_id(
        self, proposal_id: str, state: dict[str, Any], round_no: int
    ) -> dict[str, Any] | None:
        """出：**路径制装载**出的该 id 提案体（缺席＝None）。

        v1.2 路径制（五裁②）：提案体在产物件里、result.json 只带路径；
        装载/校验/跨件唯一性与 :func:`...domains.result.load_result_proposals`
        单源（坏支拒收在此同样生效——拒收支不该被 apply）。
        """
        result = self._read_domain_result(state, round_no)
        if not isinstance(result, dict):
            return None
        workspace = self._domain_workspace(state, round_no)
        if workspace is None:
            return None
        good, _rejected = load_result_proposals(workspace, result)
        for proposal in good:
            if str(proposal.get("id") or "") == proposal_id:
                return proposal
        return None

    def _domain_apply_unsupported(
        self, state: dict[str, Any], round_no: int
    ) -> bool:
        """出：APPLY 态当前支是否落不了派生 resolved（判据面）。

        与派发面共 dm.apply_proposal_to_resolved 纯函数单源——「一个字段两套
        契约」的第四案教训在此同样适用；提案体缺（result 隔离）＝落不了面。
        """
        proposal_ids = list(state.get("proposal_ids") or [])
        cursor = int(state.get("proposal_cursor") or 0)
        if cursor >= len(proposal_ids):
            return False
        proposal = self._domain_proposal_by_id(
            str(proposal_ids[cursor]), state, round_no
        )
        if proposal is None:
            return True
        return dm.apply_refusal(self._load_resolved() or {}, proposal) is not None

    def _domain_apply_refusal(
        self, state: dict[str, Any], round_no: int
    ) -> str | None:
        """出：当前支落不了面的具名理由（记账用）；None＝可落面。

        与判据面同读 :func:`...domain_machine.apply_refusal`。跳支此前只记
        ``apply_unsupported_v1`` 一个泛化词——读账的人看不出「为什么这支
        没测」，而最常见的原因（快照不完整）恰恰是能一句话点明的。
        """
        proposal_ids = list(state.get("proposal_ids") or [])
        cursor = int(state.get("proposal_cursor") or 0)
        if cursor >= len(proposal_ids):
            return None
        proposal = self._domain_proposal_by_id(
            str(proposal_ids[cursor]), state, round_no
        )
        if proposal is None:
            return "提案体读不出（result 隔离面缺件或坏件）"
        return dm.apply_refusal(self._load_resolved() or {}, proposal)

    def _domain_runtime_extras(self, phase: str, round_no: int) -> dict[str, Any]:
        """出：域 freeze 的运行期注入项（产物推导不出的面——_freeze 域对应物）。"""
        registry, errors = self._domain_registry()
        state = self._read_domain_state(round_no)
        slot = str(state.get("slot") or "")
        entry = registry.entry_for(slot) if registry is not None and slot else None
        if entry is not None:
            min_window = int(entry.min_run_window_s)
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
            "next_domain_phase": self._domain_next_phase(registry),
            # 预算账本（remaining_budget_s＝可支配口径，域面闸门全吃它）
            "remaining_budget_s": self._domain_disposable_budget_s(),
            # run 级时间账三键（进 brief 的 process.time_budget；None＝不设
            # 预算墙）——与上面那个数同一笔账，只是给 agent 的是全貌
            "time_budget": self._time_budget_table(),
            "min_run_window_s": min_window,
            "goal_reached": self._goal_reached(),
            "cycle_gain_pct": self._macro_cycle_gain_pct(),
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
            prior_artifacts, prior_result_path = self._prior_slot_artifacts(slot)
            extras["prior_slot_artifacts"] = list(prior_artifacts)
            extras["prior_slot_result_path"] = prior_result_path
            own_prior = self._own_prior_result(slot)
            extras["prior_own_workspace"] = own_prior[0] if own_prior else None
            extras["prior_own_result"] = own_prior[1] if own_prior else None
        domain_state = str(state.get("domain_state") or "")
        if domain_state == dm.DOMAIN_APPLY:
            extras["apply_unsupported"] = self._domain_apply_unsupported(
                state, round_no
            )
        elif domain_state == dm.DOMAIN_ADJUDICATE:
            # 复原门只在全支毕有语义（中途支 best_keeper 与 last_started 错位
            # 是常态——decide 侧同样只在收口分支消费此键）
            proposal_ids = list(state.get("proposal_ids") or [])
            cursor = int(state.get("proposal_cursor") or 0)
            last_started = state.get("last_started_proposal_id")
            extras["restore_needed"] = bool(
                last_started
                and cursor + 1 >= len(proposal_ids)
                and dm.best_keeper_id(list(state.get("verdict_rows") or []))
                != last_started
            )
        return extras

    def _domain_freeze(self, phase: str, round_no: int) -> dict[str, Any]:
        """出：域相位的判定输入（dm.freeze_domain_inputs 的协调器组装面）。"""
        return dm.freeze_domain_inputs(
            self.run_dir,
            phase=phase,
            round_no=round_no,
            task_rows=self._domain_task_rows(round_no),
            extra=self._domain_runtime_extras(phase, round_no),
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
                "proposal_ids": [],
                "proposal_kinds": {},
                "proposal_cursor": 0,
                "verdict_rows": [],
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
        elif reason == dm.DomainReason.PROPOSAL_APPLIED:
            state["last_started_proposal_id"] = decision.detail.get("proposal_id")
        elif reason == dm.DomainReason.PROPOSAL_SKIPPED:
            state["proposal_cursor"] = int(state.get("proposal_cursor") or 0) + 1
            kind = str(decision.detail.get("kind") or "")
            row: dict[str, Any] = {
                "proposal_id": decision.detail.get("proposal_id"),
                "outcome": "skip",
                "reason": (
                    "files_kind_unsupported_v1"
                    if kind == "files"
                    else "apply_unsupported_v1"
                ),
            }
            # 跳支留具名理由（reason 词表不动——既有判据与断言照旧吃它；
            # detail 是给读账的人的那一句）
            if kind != "files":
                refusal = self._domain_apply_refusal(state, round_no)
                if refusal:
                    row["detail"] = refusal
            state.setdefault("verdict_rows", []).append(row)
        elif reason == dm.DomainReason.MEASUREMENT_DONE:
            row = decision.detail.get("verdict_row")
            if isinstance(row, dict):
                state.setdefault("verdict_rows", []).append(row)
        elif reason == dm.DomainReason.VERDICT_RECORDED:
            state["proposal_cursor"] = int(state.get("proposal_cursor") or 0) + 1
        if decision.target == dm.DOMAIN_CONTROL:
            self._write_domain_verdict(state, decision, round_no)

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
        absorbed: list[str] = []
        result = self._read_domain_result(state, round_no)
        good: list[dict[str, Any]] = []
        if result is not None:
            state["result_status"] = result.get("status")
            detail = result.get("status_detail")
            if detail is not None:
                state["status_detail"] = detail
            workspace = self._domain_workspace(state, round_no)
            if workspace is not None:
                good, rejected = load_result_proposals(workspace, result)
                if rejected:
                    state["proposals_rejected"] = rejected
                    absorbed.append("proposals_rejected")
            absorbed.append("result_json")
        else:
            # 兜底：collect 指标带回的申报面（冻结输入已合并 metrics 补位）
            state["result_status"] = inputs.get("result_status")
            absorbed.append("collect_metrics_fallback")
        if good:
            # priority 稳定序（契约 §3 ⑤）：装载层按 result 原序归还，次序
            # 单源在 dm.ordered_proposals——吸收面在这里排掉（A8 对齐刀
            # 抓出的缺口：此前原序入账、下游按账面序 apply）
            ranked = dm.ordered_proposals(good)
            state["proposal_ids"] = [str(p.get("id") or "") for p in ranked]
            state["proposal_kinds"] = {
                str(p.get("id") or ""): p.get("kind") for p in ranked
            }
            absorbed.append("proposals")
        return absorbed

    def _write_domain_verdict(
        self, state: dict[str, Any], decision: Any, round_no: int
    ) -> None:
        """落域轮判定件 domains/<slot>/c{M}-r{N}/domain_verdict.json（v1.2 双锚）。

        双锚两列（v1.2③——**两列都只由脊柱 pair 实测更新**）：

        * ``round_delta_pct`` — 本轮水位 vs 上一域轮水位（无上一域轮＝对
          session 基线——首轮即对基线）；
        * ``cumulative_vs_session_baseline_pct`` — 本轮水位 vs session 基线。

        水位＝采纳 keeper 的 ``measured_median``（无采纳＝沿用上一水位——
        拒收不洗账；连上一水位也无＝session 基线）；``watermark_median``
        落件供下一域轮续锚。三列对照（诊断面）：``iteration_claims``（Σ迭代
        自报，容错解析——坏件记 error 不拦终审）×``claimed_summary``（result
        回账自报）×实测 round_delta——对账漂移点名。
        消费方：_macro_cycle_gain_pct（衰减门输入——keep 行 ``measured_delta_pct``
        旧形保留）、终报、人工复盘。采纳面优先取判定产物（ADJUDICATE 收口
        分支带 adopted_proposal_id），其余 CONTROL 入口按判定账现算
        （best_keeper_id 单源）。
        """
        workspace = self._domain_workspace(state, round_no)
        if workspace is None:
            return
        slot_invocation_no = max(
            1, self._slot_invocation_count(str(state.get("slot") or ""))
        )
        adopted = decision.detail.get("adopted_proposal_id")
        if not adopted:
            adopted = dm.best_keeper_id(list(state.get("verdict_rows") or []))
        session_baseline = self._domain_session_baseline()
        prev_watermark = self._domain_prior_watermark()
        watermark = self._domain_round_watermark(round_no, adopted)
        if watermark is None:
            watermark = prev_watermark
        if watermark is None:
            watermark = session_baseline
        round_delta = dm.delta_pct(
            watermark, prev_watermark if prev_watermark is not None else session_baseline
        )
        cumulative = dm.delta_pct(watermark, session_baseline)
        claims: dict[str, Any] = {}
        result = self._read_domain_result(state, round_no)
        if isinstance(result, dict):
            log = load_iteration_log(workspace, result)
            if log.get("rounds") or log.get("error"):
                claims["iteration_claims"] = log
            summary = result.get("claimed_summary")
            if isinstance(summary, dict):
                claims["claimed_summary"] = {
                    "best_proposal_id": summary.get("best_proposal_id"),
                    "claimed_e2e_delta_pct": summary.get("claimed_e2e_delta_pct"),
                    "claimed_vs": summary.get("claimed_vs"),
                    "best_round": summary.get("best_round"),
                    # 延迟声明面（TTFT/TPOT；代理没测＝缺席，原样抄不解析
                    # ——claims 是诊断列，判定走脊柱 pair 实测那一列）
                    "claimed_latency": summary.get("claimed_latency"),
                }
        from tuner.state.artifacts import atomic_write_json

        try:
            atomic_write_json(
                workspace / "domain_verdict.json",
                {
                    "slot": state.get("slot"),
                    "macro_cycle": int(state.get("macro_cycle") or 0),
                    # 两个轮号都记、各自具名：slot_invocation_no 是本件所在
                    # 工作区的 r 号（槽位自己的调用数、目录坐标单源），
                    # outer_round_no 是落账当时的外层相位轮号。只记一个
                    # round_no 会让读者把「c0-r1 目录里写着 round_no: 2」
                    # 当成错位（真机 115 读者实测困惑点）。
                    "slot_invocation_no": slot_invocation_no,
                    "outer_round_no": int(round_no),
                    "round_outcome": state.get("round_outcome"),
                    "adopted_proposal_id": adopted,
                    "verdict_rows": list(state.get("verdict_rows") or []),
                    "result_status": state.get("result_status"),
                    "status_detail": state.get("status_detail"),
                    "proposals_rejected": list(
                        state.get("proposals_rejected") or []
                    ),
                    # v1.2 双锚（水位＋两列——脊柱 pair 实测单源）
                    "watermark_median": watermark,
                    "session_baseline_median": session_baseline,
                    "round_delta_pct": round_delta,
                    "cumulative_vs_session_baseline_pct": cumulative,
                    # 三列对照的 claimed 半边（诊断面——缺席＝记档不炸判定件）
                    **claims,
                },
            )
        except OSError:
            pass  # 判定账本体在 state 文件与事件流，此件缺不拦迁移

    def _domain_session_baseline(self) -> float | None:
        """session 基线＝baseline/e2e/perf_summary.json 的 throughput_median
        （读不到＝None——双锚 cumulative 列与首轮锚缺席，量不出不冒充）。"""
        try:
            data = json.loads(
                (self.run_dir / "baseline" / "e2e" / "perf_summary.json").read_text(
                    encoding="utf-8"
                )
            )
        except (OSError, ValueError):
            return None
        if not isinstance(data, dict):
            return None
        value = data.get("throughput_median")
        return float(value) if isinstance(value, (int, float)) else None

    def _domain_prior_watermark(self) -> float | None:
        """按迁移历史找上一已结算域轮；各槽位的工作区轮号不可跨域比较。"""
        history = self.machine.state.history
        current_slot = pm.domain_slot_of(self.machine.phase)
        current_invocation = self._slot_invocation_count(current_slot) if current_slot else 0
        from tuner.domains import brief as dbrief

        for index in range(len(history) - 1, -1, -1):
            slot = self._entry_slot_name(history[index])
            if slot is None or slot == pm.KERNEL_SLOT_KEY:
                continue
            invocation = sum(
                self._entry_slot_name(entry) == slot for entry in history[: index + 1]
            )
            if slot == current_slot and invocation == current_invocation:
                continue
            workspace = dbrief.domain_round_dir(
                self.run_dir,
                slot,
                int(history[index].get("macro_cycle") or 0),
                invocation,
            )
            try:
                data = json.loads((workspace / "domain_verdict.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            value = data.get("watermark_median") if isinstance(data, dict) else None
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return float(value)
        return None

    def _domain_round_watermark(
        self, round_no: int, adopted: str | None
    ) -> float | None:
        """本轮水位＝采纳 keeper 的 measured_median（round-N/<tag>/e2e/
        perf_summary.json，tag＝提案 id——与 freeze 测量件同路径单源）。
        无采纳/读不到＝None（调用方沿用上一水位——拒收不洗账）。"""
        if not adopted:
            return None
        try:
            data = json.loads(
                (
                    self.run_dir
                    / f"round-{int(round_no)}"
                    / str(adopted)
                    / "e2e"
                    / "perf_summary.json"
                ).read_text(encoding="utf-8")
            )
        except (OSError, ValueError):
            return None
        if not isinstance(data, dict):
            return None
        value = data.get("throughput_median")
        return float(value) if isinstance(value, (int, float)) else None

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

    def _dispatch_planned(
        self, outcome: TickOutcome, context: handlers.PlanContext
    ) -> str:
        """派发规划出的任务（原 tick 第 3 步的派发循环，交接阶段共用）。

        入：``outcome`` 本 tick 的结果（任务、状态都记在它身上）、``context``
        规划上下文。出："none"（规划为空，无事可派）、"ran"（循环走完且至少
        一个任务成功）、"failed"（派了但全部失败，交接分支据此滑落到 agent/
        人工路径——自动通道走不通时，AI 会话仍是合法兜底）、"yield"（outcome
        已盖章，调用方须立即返回）。

        "yield" 覆盖四种情形：同类任务排队让路、队容上限、资源挡回、熔断——
        它们的共同点是本 tick 不能再往下走，但差异只在文案，故共用一个返回值。
        常规路径对 "ran" 与 "failed" 同处置（往下走第 4/5 步，失败已按序入账）。
        """
        ran_any = False
        any_ok = False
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
            if pending > 0:
                outcome.detail = f"{task.kind} 已在排队中，本 tick 不重复规划"
                return "yield"

            if not self.dispatcher.submit(task):
                # 机器规划走预留计数器取号，撞号＝控制面内部异常而非业务形态；
                # 跳过执行并把异常说出来，不让它在静默里变成「规划了但没派」
                outcome.detail = (outcome.detail or "") + (
                    f"{task.kind} 任务 {task.task_id} 撞已存在任务行，本 tick 跳过"
                    "（审计见 task_submit_refused 事件）。\n"
                )
                continue
            result = self.dispatcher.execute(task, extra={"inputs": context.inputs})
            outcome.tasks.append(task.task_id)
            outcome.progressed = True
            if result.status == "blocked":
                # 资源被占用：本 tick 跳过，下一 tick 重试
                outcome.detail = result.error or "资源占用，推迟执行"
                return "yield"
            if result.ok:
                any_ok = True
            else:
                repeated = self._repeated_failures(
                    context.phase, context.round_no, task.kind
                )
                if repeated >= MAX_KIND_FAILURES:
                    outcome.stop_reason = "blocked"
                    outcome.detail = (
                        f"{task.kind} 在 {context.phase} 第 {context.round_no} 轮"
                        f"已失败 {repeated} 次（L4 熔断账；崩溃残留首笔已摘出）："
                        f"{result.error}。人工排除原因后 resume --unblock 续跑，"
                        "失败计数自解除时刻重起"
                    )
                    self._record_stop("blocked", outcome.detail)
                    return "yield"
        if not ran_any:
            return "none"
        return "ran" if any_ok else "failed"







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
            outcome.detail = (
                f"{outcome.phase} 阶段连续 {self._idle_ticks} 个 tick 无任务可派且"
                "出口条件未满足，疑有门禁输入缺失"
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
            # 域相位不走通用键湖：判定输入是域子状态机自己的扁平事实
            # （dm.freeze_domain_inputs——单 IO 点）。通用预门四键（篡改/环境/
            # 端口/生效不可判）由 _domain_runtime_extras 并入，门照常在场。
            return self._domain_freeze(phase, round_no)
        manager = self.deps.service_manager()
        tampered, unverified = self._verify_round_artifacts(round_no)
        extra: dict[str, Any] = {
            "service_healthy": manager.is_running(),
            "intent_mode": self.params.get("intent_mode", "full_loop"),
            "completed_kinds": self._completed_kinds(phase, round_no),
            "artifact_tamper": tampered,
            "artifacts_unverified": unverified,
            "env_blocking": self._env_blocking(),
            "effective_undecidable": self._effective_undecidable(),
        }
        if phase == pm.E_PRIME_REPROFILE:
                # 外部 kernel agent 的结果决定 KERNEL 槽位出口。
            from tuner.domains import brief as dbrief
            from tuner.domains import kernel_slot

            invocation_no = self._slot_invocation_count(pm.KERNEL_SLOT_KEY)
            workspace = dbrief.kernel_round_dir(
                self.run_dir, self.machine.state.macro_cycle, invocation_no
            )
            extra["kernel_agent_macro_cycle"] = self.machine.state.macro_cycle
            extra["kernel_agent_invocation_no"] = invocation_no
            extra["kernel_agent_brief"] = self._json_or_none(
                workspace / "kernel_brief.json"
            )
            extra["kernel_agent_result"] = self._json_or_none(
                workspace / kernel_slot.KERNEL_RESULT_NAME
            )
            # Published files become deliveries only after collect verifies them.
            invocation_rows = [
                row for row in self._domain_task_rows(self.machine.round_no)
                if (row.get("params") or {}).get("slot") == pm.KERNEL_SLOT_KEY
                and int((row.get("params") or {}).get("macro_cycle") or 0)
                == self.machine.state.macro_cycle
                and int((row.get("params") or {}).get("round_no") or 0) == invocation_no
            ]
            if any(row["kind"] == "domain.spawn" for row in invocation_rows) and not any(
                row["kind"] == "domain.collect" and row["state"] == "succeeded"
                for row in invocation_rows
            ):
                extra["kernel_agent_result"] = None
            # 发车尝试号＝1＋本次调用（macro_cycle＋invocation_no 键控）内
            # 失败的 collect 行数——每次收账失败烧掉当前发车（进程已死没
            # 交卷、或验账拒），下一拍以新尝试号重发；旧成功行不再顶门。
            # 与域子状态机 RESULT_REJECTED_RETRY 同语义，KERNEL 无子状态
            # 机，故在冻结面就地推导（needs_input 停车补料后的恢复路径
            # 依赖此机制——否则 collect 对死进程三连败直接熔断）
            failed_collects = sum(
                1
                for row in self._domain_task_rows(self.machine.round_no)
                if row.get("kind") == "domain.collect"
                and row.get("state") == "failed"
                and (row.get("params") or {}).get("slot") == pm.KERNEL_SLOT_KEY
                and int((row.get("params") or {}).get("macro_cycle") or 0)
                == self.machine.state.macro_cycle
                and int((row.get("params") or {}).get("round_no") or 0)
                == invocation_no
            )
            extra["kernel_spawn_attempts"] = 1 + failed_collects
            # 槧位级外闸（P1·1112 档 §7）：墙钟预算门＋衰减门槛的输入面，
            # reloop 决策节点（_kernel_agent_decide）复用 dm.reloop_gates
            # 同款三闸。注册件缺席/entry 缺失＝min_run_window_s 缺席
            # （reloop_gates 对缺省 None 按「门开」降级，与域面同律）。
            extra["remaining_budget_s"] = self._domain_disposable_budget_s()
            extra["kernel_max_rounds"] = self.params.get("max_rounds")
            registry, _ = self._domain_registry()
            entry = registry.entry_for(pm.KERNEL_SLOT_KEY)
            if entry is not None:
                extra["kernel_min_run_window_s"] = entry.min_run_window_s
            extra.update(self._domain_routing_keys())
        extra.update(self.params.get("predicate_overrides") or {})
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
        run_was_stopped = (self.store.get_run() or {}).get("stop_reason") == "blocked"
        self.machine.unblock(detail=detail)
        self.store.update_run(stop_reason=None)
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
        # 解除后回到 KERNEL 内层相位（如 BLOCKED→E′ 的 needs_input 恢复）＝
        # 该次 KERNEL 调用的接口件必须在场——入口钩在此补 fire：unblock 是
        # advance 直调（11-08 粘性地雷修复只补了持久化面），不经过
        # _apply_decision 的钩段。**停车路径的 from 本身就是 KERNEL 内层**
        # （needs_input 从 E′ 进 BLOCKED），_apply_decision 的「from outer≠
        # KERNEL」条件在解除边上语义不适用，这里的判据＝目标在 KERNEL 外层
        # ＋本次调用的 brief 缺席（在场＝装配已成功过，不覆盖写保 entry
        # 形态不被 BLOCKED 来源改判 reloop）。
        if (
            pm.outer_of(self.machine.phase) == pm.KERNEL
            and self._kernel_brief_missing()
        ):
            self._materialize_kernel_brief_at_entry(pm.BLOCKED)
        self._reset_site_blocked_domain_round()
        self._persist_phase_state()  # noqa: SLF001 - 本方法就是它的公开薄壳

    def _reset_site_blocked_domain_round(self) -> None:
        """解除后把「现场类终局」的域轮退回发车前，让它真的再试一次。

        现场类终局（``yield_failed``／``spawn_busy_refused``）是**唯一**承诺
        「修好现场后 resume --unblock 续走」的出口，但 ``round_outcome`` 是
        持久化字段：unblock 只把相位从 BLOCKED 翻回域相位，子状态仍停在
        CONTROL、仍读到同一个 outcome，于是 ``control_decision`` 当场再判
        BLOCKED——承诺结构上不可兑现，unblock 多少次都是一拍回到停车。
        真机 115 实锤：卡忙被拒后卡已释放，两次 unblock 均在 1 tick 内复现
        同一 detail，``spawn_attempts`` 恒 1、事件流无新 ``domain.spawn``。

        重置面只碰这两种 outcome：它们的共同点是「失败原因在机器现场、不在
        本轮工作内容」，所以退回 ``DOMAIN_YIELD``（发车序列起点）重走让渡
        与卡面检查是对的。其余 outcome（交付毕/判定毕/预算关门…）是本轮工作
        的真实结论，unblock 不得把它们洗掉。
        """
        phase = self.machine.phase
        if not pm.is_domain_phase(phase):
            return
        round_no = self.machine.round_no
        state = self._read_domain_state(round_no)
        if str(state.get("round_outcome") or "") not in dm.SITE_BLOCKED_OUTCOMES:
            return
        state["domain_state"] = dm.DOMAIN_YIELD
        state.pop("round_outcome", None)
        self._write_domain_state(round_no, state)
        self.store.append_event(
            "domain_round_rearmed",
            {
                "slot": state.get("slot"),
                "macro_cycle": state.get("macro_cycle"),
                "domain_state": dm.DOMAIN_YIELD,
                "detail": "现场类终局经 unblock 退回发车前（重走让渡与卡面检查）",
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
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        return data if isinstance(data, dict) else None

    def _queued_count(self, kind: str) -> int:
        """入：``kind`` 动作类型。出：该类型处于排队状态的任务数。

        用于在途去重：规划器不知道上一个 tick 排的任务是否已执行，由调用方据此
        避免重复入队。
        """
        return sum(
            1 for row in self.store.tasks_by_state("queued") if row.get("kind") == kind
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
        phase = row[0]
        if isinstance(phase, str) and phase not in pm.PHASES:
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
            self._emit_domain_skip_event()
            return pm.PhaseState(phase=pm.INIT, round_no=1)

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
        if phase not in pm.PHASES:
            raise ValueError(
                f"run 的阶段 {phase!r} 已不受当前编排器支持；"
                "不得用新代码续跑旧流程，请保留原 run 现场并用原版本处理"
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

    def _record_stop(self, reason: str, detail: str = "") -> None:
        """入：``reason`` 停止原因、``detail`` 说明。出：无（写入事件与 run 状态，
        并按需回收服务；``closed`` 终态再自动退役清理）。"""
        self.store.append_event(
            "run_stopped",
            {"reason": reason, "detail": detail},
            phase=self.machine.phase,
            round_no=self.machine.round_no,
        )
        self.store.update_run(stop_reason=reason)
        self._release_service(reason)
        if reason == "closed":
            self._auto_retire_on_close()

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

    def _release_service(self, reason: str) -> None:
        """入：``reason`` 停止原因。出：无（停止服务并释放租约）。

        非正常结束时（阻塞、停滞、预算耗尽）与收口（closed）都经此回收——服务
        占着共享集群的计算卡与端口，不释放会使下一个 run 在预检阶段被端口占用
        拦住，而排查方向完全指向别处。收口路径原以为「CLOSE 阶段本就会派停服
        任务」，实际 CLOSE tick 永远不来（run 循环见 stop_reason 即退出），
        0.5B 收口后服务一直占着——故收口当刻在 ``_apply_decision`` 内同步调用
        本方法；``_close`` 规划器的 service.stop 派发只作 resume 兜底路径。

        以 ``keep_service_on_stop`` 关闭该行为：阻塞后若要连上服务排查现场，
        保留它比产物更直接。默认回收，因为"下一个 run 被莫名拦住"的代价高于
        "少一次现场排查"，且日志与产物都已落盘。
        """
        if self.params.get("keep_service_on_stop"):
            return
        manager = self.deps.services
        if manager is None or not manager.is_running():
            return
        stopped = manager.stop()
        for lease in self.resources.active_leases():
            self.resources.release(lease)
        self.store.append_event(
            "service_released",
            {"reason": reason, "stopped": stopped},
            phase=self.machine.phase,
            round_no=self.machine.round_no,
        )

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
        for lease in self.resources.active_leases():
            self.resources.release(lease)
        self.store.close()
