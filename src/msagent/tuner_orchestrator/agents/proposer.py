"""代理调起契约（v7 S2d）：``propose(projection, spec) → Proposal``。

脊柱（tick 循环＋相位机）是唯一控制器（§7 相位调起制）：LLM 以职能代理身份按
相位被调起、无常驻。任何被调起的角色——程序或 LLM——走**同一契约门**：入参一份
状态投影（拉取式开卷：投影是唯一事实源，会话不自带记忆）与一次调起的边界
（:class:`InvocationSpec`，脊柱单方决定），出参一份 :class:`Proposal`——会话结果
加它写满意图的那条通道。意图在会话内经 :class:`~...IntentChannel` 缓冲、会后由
脊柱派发（``_dispatch_agent_tasks``），「AI 想做什么」与「系统实际做了什么」不糊
成一条记录。

两角色硬编码改契约实现（开发计划 S2d 行文）：analyst／operator 的会话装配原先
内联在 ``Coordinator._invoke_agent``，本模块把它提出为 :class:`SessionProposer`。
分工边界——**门与账留在脊柱**（auto_agent 开关、runner 注入、额度、REDEPLOY
manual 闸、agent_invoked／agent_finished 事件、越轨写入恢复、任务派发），
**会话本体经契约调起**（通道构造、按 RoleSpec 装工具面、提示词渲染自投影、
runner 调用与异常包裹）。策略类意图 v1 无发射者（``POLICY_INTENT_TYPES`` 休眠，
刻意不进 INTENT_TYPES），激活时实现同一 :class:`Proposer` 接口即可——门不变。

**调起点升正式相位位留 S4b-7**（需新轴）：本模块落的是「代理→脊柱」的通用契约
与两角色的契约实现，三个 fallback 调起点（HANDOFF_PHASES 决策空转／自环重入／
MIXED_PHASES 无任务不迁移）仍在脊柱侧按现有轴判，届时随调起卡（入参＝投影＋
相位任务句、出参＝intents／产物、用完即收）一起升位。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from msagent.tuner_orchestrator.agents.projection import StateProjection
    from msagent.tuner_orchestrator.agents.registry import AgentOutcome, AgentRunner
    from msagent.tuner_orchestrator.intents.channel import IntentChannel
    from msagent.tuner_orchestrator.state.store import StateStore
    from msagent.tuner_orchestrator.tasks.model import Task

__all__ = ["InvocationSpec", "Proposal", "Proposer", "SessionProposer"]


@dataclass(frozen=True)
class InvocationSpec:
    """一次调起的脊柱侧边界（v7 S2d）。

    会话序号、墙钟、步预算、审批策略——这些由控制面单方决定、不由代理自定，
    故它们在契约的 spec 半边而不是投影里。S4b-7 调起卡落位后，本结构即卡的
    脊柱侧半张（另一半是相位任务句，届时随卡补）。
    """

    attempt: int
    deadline: float | None
    max_turns: int
    approval_policy: str


@dataclass
class Proposal:
    """一次代理会话的产出（v7 S2d）。

    ``intents`` 是会话写进通道的意图缓冲——**派发不在契约里**：通道接纳的
    任务由脊柱统一取走执行，「AI 想做什么」与「系统实际做了什么」不糊成
    一条记录。
    """

    role: str
    outcome: "AgentOutcome"
    channel: "IntentChannel"

    @property
    def intents(self) -> "list[Task]":
        """出：会话写进通道、尚未派发的意图（设计面的 ``[intents]``）。"""
        return list(self.channel.pending)


class Proposer(Protocol):
    """代理→脊柱的通用契约（§7 相位调起制）。

    任何被调起的角色——程序或 LLM、v1 的两角色或后续激活的策略意图发射者
    ——实现本接口。同门原则不变：全部发射者走同一契约门，而门与账（门禁、
    事件、额度、派发）在脊柱。
    """

    def propose(
        self, projection: "StateProjection", spec: InvocationSpec
    ) -> Proposal: ...


class SessionProposer:
    """两角色（analyst／operator）的契约实现（v7 S2d）。

    原先内联在 ``Coordinator._invoke_agent`` 的会话装配——通道、工具面、
    AgentRequest、runner 调用——整体搬入本类；协调器保留门禁与记账。每次
    调起构造一个新实例：触发器／沙箱的预算随实例走（与原实现同纪律）。

    ``deps``／``dispatcher`` 只作引用转交（触发工具构造用），本类自己不碰
    机器；``artifacts`` 透传给通道（已登记产物守卫）；``run_test_budget``
    透传给 :class:`RunTestTrigger`（None＝不设帽）。
    """

    def __init__(
        self,
        *,
        role: str,
        phase: str,
        round_no: int,
        run_dir: Path,
        store: "StateStore",
        deps: Any,
        dispatcher: Any,
        artifacts: Any | None,
        runner: "AgentRunner",
        run_test_budget: int | None = None,
        task_segment: str | None = None,
    ) -> None:
        self._role = role
        self._phase = phase
        self._round_no = round_no
        self._run_dir = Path(run_dir)
        self._store = store
        self._deps = deps
        self._dispatcher = dispatcher
        self._artifacts = artifacts
        self._runner = runner
        self._run_test_budget = run_test_budget
        # 调起段（v7 S3d）：同相位同角色、段不同任务句——"eprime"＝E′ 蒸馏段
        # （产共享先验）、None＝G 段（产判断）。门与账不分段（都在脊柱），
        # 分的只是提示词的任务面
        self._task_segment = task_segment

    def propose(
        self, projection: "StateProjection", spec: InvocationSpec
    ) -> Proposal:
        """入：``projection`` 状态投影（拉取式开卷）、``spec`` 调起边界。
        出：会话产出。

        装配全程不做门禁判定、不写事件——门与账在脊柱（``_invoke_agent``）。
        提示词由投影渲染：会话不自带记忆，它看到的一切都来自这一份投影。
        runner 契约要求不抛，但不能指望它守约：抛出包成失败结果，让调起失败
        走「退回人工」而不是炸 tick。
        """
        from msagent.tuner_orchestrator.agents import registry as reg
        from msagent.tuner_orchestrator.agents.prompts import render_role
        from msagent.tuner_orchestrator.intents.channel import IntentChannel
        from msagent.tuner_orchestrator.tasks.bound_tools import BoundTools
        from msagent.tuner_orchestrator.tasks.caller_tools import CallerTools
        from msagent.tuner_orchestrator.tasks.lab_tools import LabTools
        from msagent.tuner_orchestrator.tasks.run_test import RunTestTrigger

        channel = IntentChannel(
            self._run_dir,
            self._store,
            phase=self._phase,
            round_no=self._round_no,
            artifacts=self._artifacts,
        )
        # 同步触发通道（P2.7）：声明了 run_test 的角色才构造——测量任务经同一条
        # Dispatcher 派发，触发器只补"会话内按一下扳机"这一段。每次调起一个新
        # 实例（预算随实例走）
        role_spec = reg.role_spec(self._role)
        tester = (
            RunTestTrigger(
                deps=self._deps,
                store=self._store,
                dispatcher=self._dispatcher,
                run_dir=self._run_dir,
                phase=self._phase,
                round_no=self._round_no,
                budget=self._run_test_budget,
            )
            if role_spec is not None and "run_test" in role_spec.tools
            else None
        )
        # bound 工具通道（⑥a，10-29 用户：分析判读＝会话工具）：声明了
        # bound_analyze 的角色才构造——与 tester 同一条「声明才构造」纪律；
        # 一次调起一个新实例，初筛预算随实例走
        bound = (
            BoundTools(
                deps=self._deps,
                store=self._store,
                dispatcher=self._dispatcher,
                run_dir=self._run_dir,
                phase=self._phase,
                round_no=self._round_no,
            )
            if role_spec is not None and "bound_analyze" in role_spec.tools
            else None
        )
        # 调用方反查通道（⑥d，10-29 用户裁「给通道」）：机制②的可见域缺口
        # 补口——声明了 caller_scan 的角色才构造，同一条「声明才构造」纪律
        caller = (
            CallerTools(
                deps=self._deps,
                store=self._store,
                dispatcher=self._dispatcher,
                run_dir=self._run_dir,
                phase=self._phase,
                round_no=self._round_no,
            )
            if role_spec is not None and "caller_scan" in role_spec.tools
            else None
        )
        # 分析实验沙箱（analyst 放宽刀，11-08 用户拍板「要放宽」）：分析计算
        # 放开、测量不放开——声明了 analysis_run 的角色才构造，同一条「声明才
        # 构造」纪律；一次调起一个新实例，实验预算随实例走（缺省 20）
        lab = (
            LabTools(
                deps=self._deps,
                store=self._store,
                dispatcher=self._dispatcher,
                run_dir=self._run_dir,
                phase=self._phase,
                round_no=self._round_no,
            )
            if role_spec is not None and "analysis_run" in role_spec.tools
            else None
        )
        # code_search（刀B S1-9）此处不构造：绑定窗随 analyst 面接线另定，
        # 未接线的工具面不出现（RoleSpec 未声明＝dormant）
        request = reg.AgentRequest(
            role=self._role,
            phase=self._phase,
            round_no=self._round_no,
            prompt=render_role(projection, self._role, segment=self._task_segment),
            run_dir=self._run_dir,
            channel=channel,
            reader=channel.reader,
            tester=tester,
            bound=bound,
            caller=caller,
            lab=lab,
            deadline=spec.deadline,
            max_turns=spec.max_turns,
            attempt=spec.attempt,
            approval_policy=spec.approval_policy,
        )
        try:
            outcome = self._runner(request)
        except Exception as exc:  # runner 契约要求不抛，但不能指望它守约
            outcome = reg.AgentOutcome(ok=False, error=f"{type(exc).__name__}: {exc}")
        return Proposal(role=self._role, outcome=outcome, channel=channel)
