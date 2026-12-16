"""阶段迁移的执行者。

``advance()`` 是阶段状态的唯一写入点，仅由 Coordinator 调用。AI 侧若需跳过阶段
只能提交 ESCALATE 提议，由出口谓词裁决，没有直接调用本模块的通道。

``barrier()`` 在迁移前清场：取消目标阶段不接纳的排队任务、停止在飞动作，若仍有
任务在运行则返回 False，迁移推迟到下一个 tick 重试（不阻塞等待）。这保证新阶段
在资源静默的状态下开始——例如进入算子调优前服务已停、显存已释放。

``advance()`` 的副作用：域相位族换轮边（进域/换域/reloop 回运行链首）递增轮号
（**域调起一次计一
轮**——调优产物、任务账与调起预算全按轮隔离，不换轮则旧候选的 tuning_result
与 selected 原样顶着两边的门）；进入 BLOCKED 时记录来源阶段；停止类退出原因
进入 CLOSE 时写入 run 级停止原因。

**双轮账本**：``round_no``＝盘面轮号（候选弧＋域调起，驱动 round-N/ 产物与
候选弧级内闸）；``slot_round``＝外层槽位轮（槽位调用数——进域/换域/reloop
各计一次，KERNEL 内部候选弧不计；首入 KERNEL＝第 1 轮）。槽位级外闸读
``slot_round``。
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any

from tuner.phases import model as pm
from tuner.phases.model import Decision, PhaseState

__all__ = [
    "IllegalTransition",
    "PhaseMachine",
    "bumps_slot_round",
    "rolls_round",
]


class IllegalTransition(RuntimeError):
    """目标阶段不在迁移表内——防的是代码 bug（agent 无 advance 通道）。"""

    def __init__(self, source: str, target: str) -> None:
        super().__init__(
            f"非法迁移 {source} → {target}；合法目标：{sorted(pm.TRANSITIONS.get(source, []))}"
        )
        self.source = source
        self.target = target


def rolls_round(source: str, target: str) -> bool:
    """入：``source`` 迁移源阶段、``target`` 目标阶段。出：该迁移边是否递增轮号。

    判据与 :meth:`PhaseMachine.advance` 的递增边**同表同源**：
    advance 改递增判据时本谓词必须同改——它是「换轮事实」的单源投影。

    域相位族（11-19 裁②「包含」：槽位调起一次计一轮——kernel 也在内）：
    进域（PROFILE→DOMAIN_KERNEL 首入、kernel→DOMAIN 域接手）＝该域调起占
    一轮；DOMAIN→DOMAIN 换域＝下一域调起占一轮；链末域→DOMAIN_KERNEL＝
    宏 reloop 回运行链首 起步轮（域改动在场、入口重画像）。max_rounds 的
    一轮因此覆盖整条链（kernel＋三域——同一帽下能跑的宏周期变少，存量
    显式配置的语义随裁②被动改变，照录）。
    """
    if source == pm.BLOCKED:
        return False  # 解除回原阶段＝原轮待决任务，不换轮（BLOCKED→X 全族同律）
    # 域相位族：进域/换域/reloop 回运行链首（target 是域相位即换轮）
    if pm.is_domain_phase(target):
        return True
    return False


def bumps_slot_round(source: str, target: str) -> bool:
    """入：``source`` 迁移源阶段、``target`` 目标阶段。出：该边是否递增外层槽位轮。

    槽位轮＝槽位调用数：进域（含 kernel 首入）、换域（前向）、reloop 回
    kernel（新周期起步）各计一次。首入链（PROFILE→DOMAIN_KERNEL）＝第 1 轮：
    初值即首次槽位调用，不递增。槽位级外闸（衰减门槛／max_rounds）读本计数；
    与 :func:`rolls_round` 的分野＝外层轮 vs 盘面轮（域族两边同 bump）。
    """
    if source == pm.BLOCKED:
        return False
    return pm.is_domain_phase(target)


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
        cancel_queued: Callable[[str, frozenset[str]], int] | None = None,
        cancel_inflight: Callable[[str], int] | None = None,
        running_count: Callable[[], int] | None = None,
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
    def outer(self) -> str:
        """出：当前相位的外层（存取器——分层读面收口，判定逻辑零改）。"""
        return self.state.outer

    @property
    def inner(self) -> str | None:
        """出：当前相位的内层（外层直驻相位为 ``None``）。"""
        return self.state.inner

    @property
    def round_no(self) -> int:
        """出：当前轮号（域相位族换轮边递增）。"""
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

    def pingpong_streak(self, decision: Decision) -> int:
        """出：本迁移若执行，此前的迁移史里同一形态的对踢已出现过几次。

        入：``decision`` 待执行的迁移。出：计数——"同一形态"指 ``(from, to,
        reason)`` 逐项相同；只在**尾部交替串**里数（从最新一条往回，只认在这对
        阶段之间来回的迁移，遇到别的迁移即断）。三种不算：自环（同阶段的合法
        重入，如 G_PLAN 跳过不可用候选——重复是设计内行为）；轮号动过
        （换轮即结构性进展，多次换候选各有各的轮，不是对踢）；串已断（中间夹过
        别的迁移，更早的同形态不算连续）。

        消费方是协调器的对踢熔断：对踢串里每 tick 迁移一次、零任务执行，而
        phase_decision 算进展、idle 永不触发、max-ticks 拦在很后面。熔断不该
        拦的东西由本方法的三种豁免保证，而不该放的东西由"同形态 + 轮号未动"
        钉死。
        """
        source = self.state.phase
        target = decision.target
        if source == target:
            return 0
        count = 0
        rounds = {self.state.round_no}
        for entry in reversed(self.state.history):
            pair = {entry.get("from"), entry.get("to")}
            if pair != {source, target}:
                break  # 交替串断了：更早的同形态不连续
            rounds.add(int(entry.get("round_no") or 0))
            if (
                entry.get("from") == source
                and entry.get("to") == target
                and entry.get("reason") == decision.reason
            ):
                count += 1
        if len(rounds) > 1:
            return 0  # 轮号动过 = 结构性进展（换候选即换轮），不是对踢
        return count

    def self_loop_repeated(self, decision: Decision) -> bool:
        """出：本迁移若执行，是否为「盘面未变的同形态自环重入」——迁移史尾部
        紧邻一条同轮号、同 reason 的自环（from/to 均为本阶段）。

        自环是设计内行为（G_PLAN 跳过不可用候选等），但 ``advance`` 对
        自环唯一的盘面效果是追加历史与事件——同形态自环紧邻重现，说明两次判定
        之间没有任何事物变化，这正是空转判据（同轮自环可每 tick 连转数百下
        零任务；pingpong 熔断对自环豁免、idle 视迁移为进展、max-ticks 拦在
        千位）。换候选的真实推进只会由会话产物落盘带来，它不会自己发生——
        消费方（协调器交接路径）据此在重入时转起会话或停交接点，而不是继续
        烧 tick。

        只看尾部一条：自环串里夹进任何别的迁移（BLOCKED 往返、换轮、异 reason
        自环）即断——它们各意味着中间发生过别的事，判据从「未变」退成「像」。
        """
        if decision.target != self.state.phase or not self.state.history:
            return False
        entry = self.state.history[-1]
        return (
            entry.get("from") == decision.target
            and entry.get("to") == decision.target
            and entry.get("reason") == decision.reason
            and int(entry.get("round_no") or 0) == self.state.round_no
        )

    # ------------------------------------------------------------ 迁移

    def barrier(self, target: str, *, reason: str = "") -> bool:
        """迁移栅栏：清场并确认资源静默。

        入：``target`` 目标阶段（据它决定哪些排队任务可保留）、``reason`` 栅栏标签
        （默认按 ``phase_transition:A->B`` 生成，用于事件与日志）。
        出：``True`` 可以迁移；``False`` 表示仍有在飞任务——迁移推迟到下个 tick
        （不是阻塞等待）。
        """
        label = reason or f"phase_transition:{self.state.phase}->{target}"
        allowed = pm.TRANSITIONS.get(target, frozenset())
        if self._cancel_queued is not None:
            self._cancel_queued(label, allowed)
        if self._cancel_inflight is not None:
            self._cancel_inflight(label)
        if self._running_count is not None:
            running = self._running_count()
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
        副作用：域相位族换轮边递增轮号（判据的单源投影见模块级
        :func:`rolls_round`）；进
        BLOCKED 记来源阶段；停止类 reason 进 CLOSE 时镜像为
        ``stop_reason``。
        """
        source = self.state.phase
        target = decision.target
        # Skipping or allocating zero rounds to the deployment head moves the
        # cycle's return edge to the first role actually enabled for this run.
        returns_to_run_head = (
            decision.reason == pm.ExitReason.RELOOP_SELF
            and source in pm.DOMAIN_TRANSITIONS
            and target in pm.DOMAIN_TRANSITIONS
            and target == decision.predicate_inputs.get("entry_domain_phase")
        )
        if not pm.is_legal_transition(source, target) and not returns_to_run_head:
            raise IllegalTransition(source, target)

        entered_at = _now()
        entry: dict[str, Any] = {
            "from": source,
            "from_letter": pm.PHASE_LETTERS.get(source, "-"),
            "to": target,
            "to_letter": pm.PHASE_LETTERS.get(target, "-"),
            # 双键：迁入相位的分层分解（与 phase.json 快照、事件 payload
            # 三面同约定）；老条目无此二键——读方按缺席容忍，迁移 v1 补齐存量
            "outer": pm.outer_of(target),
            "inner": pm.inner_of(target),
            "reason": decision.reason,
            "round_no": self.state.round_no,
            # 槽位轮（外层轮号＝槽位调用数）与 round_no 同拍记（本迁移发生在
            # 哪个槽位轮）；老条目无此键——读方按缺席容忍
            "slot_round": self.state.slot_round,
            # 宏周期号——捕的是本迁移发生**那一刻**的值（本方法内宏周期
            # 的递增判据在本行之后才跑，故这里取到的是「这次迁移属于哪个
            # 宏周期」而非迁移之后的新值）；供按槧位名回溯其历史产物目录
            # 坐标（domain_round_dir/kernel_round_dir 的 macro_cycle 分量）
            "macro_cycle": self.state.macro_cycle,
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

        # 开新一轮：换轮判据单源投影 :func:`rolls_round`（本方法改判据时两处
        # 必须同改的风险，由「advance 直接调用投影」根治）。轮是隔离边界——
        # completed_kinds、调起预算全按轮键控：
        # * 域相位族三边＝域调起一次计一轮：进域/换域各占一轮（max_rounds
        #   防循环门由此自然罩住域链）、reloop 回运行链首＝新周期起步轮。
        if rolls_round(source, target):
            self.state.round_no += 1

        # 外层槽位轮（判据单源投影 :func:`bumps_slot_round`）：槽位调用数——
        # 进域/换域/reloop 各计一次；KERNEL 内部候选弧边不计（单元内部账本
        # 由 round_no 承载）。槽位级外闸读本计数。
        if bumps_slot_round(source, target):
            self.state.slot_round += 1

        # 宏周期 reloop：**判据按迁移理由、不按目标相位**（11-25 量化前置）——
        # 量化进链首后，"进 DOMAIN_KERNEL"已不再等于"新周期起步"（quant→kernel
        # 只是链内前进边），旧判据会把每次前进都算成新周期。reloop_self 是链尾
        # 回边的专属理由，语义即"一个宏周期走完、回重画像"。
        # 现役该边不可达（无实测增益→衰减门恒关，见 domain_machine.reloop_gates），
        # 判据仍按语义写，避免将来开 loop 时口径漂移。
        if decision.reason == pm.ExitReason.RELOOP_SELF:
            self.state.macro_cycle += 1

        # 只有停止类 exit reason 才镜像为 run 级 stop_reason——避免"算子阶段
        # 提前退出"被误写成"整个任务失败"
        if target == pm.CLOSE and pm.is_stop_reason(decision.reason):
            self.state.stop_reason = decision.reason

        self.state.phase = target
        self.state.entered_at = entered_at
        payload = decision.as_event_payload(source)
        # 槽位轮随事件落盘（外层轮号的可观测面；与 history 条目同拍同值）
        payload["slot_round"] = entry["slot_round"]
        self._emit("phase_decision", payload)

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
