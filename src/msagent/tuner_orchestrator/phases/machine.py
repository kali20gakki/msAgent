"""阶段机：迁移裁决、单写者 advance、迁移栅栏。

``advance()`` 是**阶段迁移的唯一写者**，只被 Coordinator 调用。agent 想改变阶段
只能发 ESCALATE intent（建议），由谓词裁决——它没有调用本模块的通道。

迁移栅栏（``barrier``）按 Hyperloom 的真实形态实现：不是一个抽象层，而是
"取消目标阶段不接纳的排队任务 + 停在飞动作 + 有 running 就推迟到下个 tick"
三段逻辑，保证新阶段在静默资源上开始。
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from typing import Any

from msagent.tuner_orchestrator.phases import model as pm
from msagent.tuner_orchestrator.phases.model import Decision, PhaseState

__all__ = ["IllegalTransition", "PhaseMachine"]


class IllegalTransition(RuntimeError):
    """目标阶段不在迁移表内——防的是代码 bug（agent 无 advance 通道）。"""

    def __init__(self, source: str, target: str) -> None:
        super().__init__(
            f"非法迁移 {source} → {target}；合法目标：{sorted(pm.TRANSITIONS.get(source, []))}"
        )
        self.source = source
        self.target = target


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class PhaseMachine:
    """阶段游标的持有者与迁移裁决者。

    与 Coordinator 的分工：本类负责"能不能迁、迁到哪、迁移前清场"；
    Coordinator 负责"什么时候问、任务怎么派、结果怎么提交"。
    """

    def __init__(
        self,
        state: PhaseState,
        *,
        on_event: Callable[[str, dict[str, Any]], Any] | None = None,
        cancel_queued: Callable[[str, frozenset[str]], Awaitable[int]] | None = None,
        cancel_inflight: Callable[[str], Awaitable[int]] | None = None,
        running_count: Callable[[], Awaitable[int]] | None = None,
    ) -> None:
        self.state = state
        self._on_event = on_event
        self._cancel_queued = cancel_queued
        self._cancel_inflight = cancel_inflight
        self._running_count = running_count

    # ------------------------------------------------------------ 查询

    @property
    def phase(self) -> str:
        return self.state.phase

    @property
    def round_no(self) -> int:
        return self.state.round_no

    @property
    def is_terminal(self) -> bool:
        return self.state.phase == pm.CLOSE

    @property
    def is_blocked(self) -> bool:
        return self.state.phase == pm.BLOCKED

    def legal_targets(self) -> frozenset[str]:
        return pm.TRANSITIONS.get(self.state.phase, frozenset())

    # ------------------------------------------------------------ 迁移

    async def barrier(self, target: str, *, reason: str = "") -> bool:
        """迁移栅栏：清场并确认资源静默。

        返回 ``False`` 表示仍有在飞任务——迁移推迟到下个 tick（不是阻塞等待）。
        """
        label = reason or f"phase_transition:{self.state.phase}->{target}"
        allowed = pm.TRANSITIONS.get(target, frozenset())
        if self._cancel_queued is not None:
            await self._cancel_queued(label, allowed)
        if self._cancel_inflight is not None:
            await self._cancel_inflight(label)
        if self._running_count is not None:
            running = await self._running_count()
            if running > 0:
                self._emit(
                    "phase_barrier_hold",
                    {"from": self.state.phase, "to": target, "running": running},
                )
                return False
        return True

    def advance(self, decision: Decision) -> None:
        """执行迁移——**唯一写者**。目标不在迁移表内直接拒绝。"""
        source = self.state.phase
        target = decision.target
        if not pm.is_legal_transition(source, target):
            raise IllegalTransition(source, target)

        entered_at = _now()
        entry: dict[str, Any] = {
            "from": source,
            "from_letter": pm.PHASE_LETTERS.get(source, "-"),
            "to": target,
            "to_letter": pm.PHASE_LETTERS.get(target, "-"),
            "reason": decision.reason,
            "round_no": self.state.round_no,
            "entered_at": entered_at,
            "gate_results": decision.gate_results,
        }
        self.state.history.append(entry)

        # BLOCKED：记录来源与缺失项，解除后回到被阻塞阶段的待决任务
        if target == pm.BLOCKED:
            self.state.blocked_from = source
            self.state.blocked_reason = decision.blocked_reason or decision.reason
            self.state.blocked_detail = {
                "detail": decision.detail,
                "gate_results": decision.gate_results,
            }
        else:
            self.state.blocked_from = None
            self.state.blocked_reason = None
            self.state.blocked_detail = {}

        # 开新一轮：DECIDE → PROFILE 是宏循环边界
        if source == pm.DECIDE and target == pm.PROFILE:
            self.state.round_no += 1

        # 只有停止类 exit reason 才镜像为 run 级 stop_reason——避免"算子阶段
        # 提前退出"被误写成"整个任务失败"
        if target == pm.CLOSE and pm.is_stop_reason(decision.reason):
            self.state.stop_reason = decision.reason

        self.state.phase = target
        self.state.entered_at = entered_at
        self._emit("phase_decision", decision.as_event_payload(source))

    def unblock(self, *, detail: str = "") -> None:
        """解除 BLOCKED，回到被阻塞的阶段（不从头开始）。"""
        if self.state.phase != pm.BLOCKED:
            return
        target = self.state.blocked_from or pm.INIT
        decision = Decision(
            target=target,
            reason="unblocked",
            detail=detail or f"阻塞解除，回到 {target} 的待决任务",
        )
        self.advance(decision)

    # ------------------------------------------------------------ 内部

    def _emit(self, event_type: str, payload: dict[str, Any]) -> None:
        if self._on_event is not None:
            self._on_event(event_type, payload)
