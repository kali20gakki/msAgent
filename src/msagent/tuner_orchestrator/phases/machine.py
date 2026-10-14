"""阶段迁移的执行者。

``advance()`` 是阶段状态的唯一写入点，仅由 Coordinator 调用。AI 侧若需跳过阶段
只能提交 ESCALATE 提议，由出口谓词裁决，没有直接调用本模块的通道。

``barrier()`` 在迁移前清场：取消目标阶段不接纳的排队任务、停止在飞动作，若仍有
任务在运行则返回 False，迁移推迟到下一个 tick 重试（不阻塞等待）。这保证新阶段
在资源静默的状态下开始——例如进入算子调优前服务已停、显存已释放。

``advance()`` 的三项副作用：从 DECIDE 迁往 PROFILE 时递增轮号（这是多轮循环的
边界）；进入 BLOCKED 时记录来源阶段；停止类退出原因进入 CLOSE 时写入 run 级
停止原因。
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
        """入：``state`` 阶段游标（持有者）；以下回调均可为 None（测试与早期阶段
        不需要全部接入）——``on_event(type, payload)`` 写事件、
        ``cancel_queued(reason, allowed_kinds)`` 取消目标阶段不接纳的排队任务、
        ``cancel_inflight(reason)`` 停在飞动作、``running_count()`` 查在飞任务数。
        出：无。
        """
        self.state = state
        self._on_event = on_event
        self._cancel_queued = cancel_queued
        self._cancel_inflight = cancel_inflight
        self._running_count = running_count

    # ------------------------------------------------------------ 查询

    @property
    def phase(self) -> str:
        """出：当前阶段名。"""
        return self.state.phase

    @property
    def round_no(self) -> int:
        """出：当前轮号（DECIDE → PROFILE 时递增）。"""
        return self.state.round_no

    @property
    def is_terminal(self) -> bool:
        """出：是否已到终态 CLOSE。"""
        return self.state.phase == pm.CLOSE

    @property
    def is_blocked(self) -> bool:
        """出：是否处于 BLOCKED 停车态（等外部解除）。"""
        return self.state.phase == pm.BLOCKED

    def legal_targets(self) -> frozenset[str]:
        """出：当前阶段的合法迁移目标集合。"""
        return pm.TRANSITIONS.get(self.state.phase, frozenset())

    # ------------------------------------------------------------ 迁移

    async def barrier(self, target: str, *, reason: str = "") -> bool:
        """迁移栅栏：清场并确认资源静默。

        入：``target`` 目标阶段（据它决定哪些排队任务可保留）、``reason`` 栅栏标签
        （默认按 ``phase_transition:A->B`` 生成，用于事件与日志）。
        出：``True`` 可以迁移；``False`` 表示仍有在飞任务——迁移推迟到下个 tick
        （不是阻塞等待）。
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
        """执行迁移——**唯一写者**。目标不在迁移表内直接拒绝。

        入：``decision`` 出口判定结果（target / reason / gate_results /
        predicate_inputs / blocked_reason）。出：无——就地更新阶段游标与历史，
        写 ``phase_decision`` 事件；目标非法抛 :class:`IllegalTransition`。
        副作用：DECIDE → PROFILE 递增轮号；进 BLOCKED 记来源阶段；
        停止类 reason 进 CLOSE 时镜像为 ``stop_reason``。
        """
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
        """解除 BLOCKED，回到被阻塞的阶段（不从头开始）。

        入：``detail`` 解除说明（记入迁移历史）。出：无；当前非 BLOCKED 时空操作。
        """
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
