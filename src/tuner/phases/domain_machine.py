"""域弧子状态机（DOMAIN_SERVING/DOMAIN_QUANT/DOMAIN_HYPERPARAM 相位内的推进器）。

**定位**：顶层阶段机答「现在在哪个域相位」，本件答「这个域轮推进到哪一步」。
子状态常量＋迁移表**唯一权威**＋纯函数判定层＋单点冻结。协调器单写子状态
（``state/domain-r{N}.json``——每域轮占独立顶层轮号〔``rolls_round``〕故按轮
键控），每 tick 经 :func:`decide_next_domain_state` 推进，迁移经
``domain_decision`` 事件落盘（离线可复算）。

一个域轮的生命周期（子状态＝契约验账的机器面）：

* ``DOMAIN_YIELD`` — 让渡（发车序列第一步：停自家 serve，把卡与端口交给
  租借期内的 agent——所有 agent 均为租借型，轮初始恒从本态起）；
* ``DOMAIN_SPAWN`` — 发车（派 ``domain.spawn``；发车闸关＝收口保终报）；
* ``DOMAIN_COLLECT`` — 收账（有界轮询派 ``domain.collect``；still_running
  停留下 tick；失败形态〔验账拒/无卷退出〕按进程纪律重试一次，
  再败＝域轮负）；
* ``DOMAIN_CONTROL`` — 终态（不派任务）：交卷直通后按 result 的 status
  自申报路由（needs_input 停车等补料、failed/exhausted/completed 终局语义
  优先于占位闸）＋三闸 → 相位出口（:func:`control_decision` 产顶层
  ``Decision``）。

**测量在 agent 单元内**（11-19 定谳：所有 agent 均为租借型自足单元，自己
起服、自己测，不依赖脊柱）：APPLY/MEASURE/ADJUDICATE 三态随定谳退役——
agent 交卷即本轮工作的事实，脊柱不再逐提案起服复测/判卷。数值声明只进
claims 声明位、判卷不消费；衰减闸输入恒缺席（无实测输入即关门，保守侧）。

**预算账本**（契约 §3 四层，纯函数面在下方）：总量 ``budget_minutes`` 全弧
共享 → 先行扣除两项保留（收尾窗＋终审测量价——域轮永远碰不到）→ 轮租约
``min(可支配余量, 域类型上限)`` → 发车闸 ``min_run_window``（可支配余量不足
最小可跑窗＝不发车、收口保终报）。**预算门高于任何推进**——预算尽即收口
（四动脊柱自判：五裁①）。

**v1 边界（呈报面，可否决）**：

1. 让渡序列全实现，真机验证归验证窗（仓内参考实现是确定性桩，
   不跑真实验）；
2. 无增益连胜 streak（连败 N 才收敛）不做——衰减闸无实测输入即关门
   （契约 §3 参考面「耐噪差异真机后可调」）。

**⑧ 接线契约**（协调器/谓词/规划器按此接线，本件不导执行器）：

* 派发表——YIELD: ``service.stop``；SPAWN: ``domain.spawn``；COLLECT:
  ``domain.collect``（带 ``side_effects``）；CONTROL 不派任务；
* 迁移应用面（协调器单写 state 文件）——COLLECT→CONTROL：抄
  result 的 status/status_detail＋坏支拒收账进 state；
* 出相位——谓词层见子状态＝DOMAIN_CONTROL 即调 :func:`control_decision`
  （交卷直通后的路由——五裁①：不消费插件建议，按产物状态/预算门/链位走）。

**纪律**：纯函数层不导执行器（成环）；「尚未完成」（返回 None 停留）与
「完成后不合格」（判负走 CONTROL）必须可区分。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tuner.phases import model as pm
from tuner.state.decision import decaying_keep_threshold_pct

__all__ = [
    "CHAIN_ADVANCING_OUTCOMES",
    "CLOSING_RESERVE_SEC",
    "DOMAIN_COLLECT",
    "DOMAIN_CONTROL",
    "DOMAIN_SPAWN",
    "DOMAIN_STATES",
    "DOMAIN_TRANSITIONS",
    "DOMAIN_YIELD",
    "DomainDecision",
    "DomainReason",
    "MAX_DOMAIN_SPAWN_ATTEMPTS",
    "MEASUREMENT_ROUND_SEC",
    "REARM_ON_UNBLOCK_OUTCOMES",
    "ROUND_OUTCOME_BY_REASON",
    "ROUND_OUTCOMES",
    "control_decision",
    "decide_next_domain_state",
    "disposable_budget_s",
    "freeze_domain_inputs",
    "is_legal_domain_transition",
    "lease_window_for",
    "reloop_gates",
]

# ---------------------------------------------------------------- 子状态

DOMAIN_YIELD = "DOMAIN_YIELD"
DOMAIN_SPAWN = "DOMAIN_SPAWN"
DOMAIN_COLLECT = "DOMAIN_COLLECT"
DOMAIN_CONTROL = "DOMAIN_CONTROL"

DOMAIN_STATES = frozenset(
    {
        DOMAIN_YIELD,
        DOMAIN_SPAWN,
        DOMAIN_COLLECT,
        DOMAIN_CONTROL,
    }
)

# 迁移表唯一权威：穷举即全覆盖——「忘了声明某条边」会在用例变红而不是
# 静默放行。COLLECT→SPAWN＝失败重试；交卷/重试尽直通 CONTROL。
DOMAIN_TRANSITIONS: dict[str, frozenset[str]] = {
    DOMAIN_YIELD: frozenset({DOMAIN_SPAWN, DOMAIN_CONTROL}),
    DOMAIN_SPAWN: frozenset({DOMAIN_COLLECT, DOMAIN_CONTROL}),
    DOMAIN_COLLECT: frozenset({DOMAIN_SPAWN, DOMAIN_CONTROL}),
    DOMAIN_CONTROL: frozenset(),
}

# 四动词表已出 v1（五裁①——状态切换权＝脊柱状态机按产物状态自行判定，
# 插件不再建议）。脊柱侧的出口动作由 ``pm.ExitReason`` 承载（SWITCH_DOMAIN/
# RELOOP_SELF/STOP_*），本层不再复写插件侧建议词表。

# 域轮终局词表（round_outcome——CONTROL 出口的脊柱自有账户输入，五裁①：
# 由迁移原因落账，不来自插件申报）。判定面只认这些值；None＝未到终局
# （BUDGET_GATE_REFUSED 等 CONTROL 入口不落 outcome——预算门在出口自有
# 裁席，outcome 无消费者）。
ROUND_OUTCOMES = (
    "delivered",  # 交卷有提案（RESULT_DELIVERED）
    "no_proposals",  # 交卷零提案（RESULT_NO_PROPOSALS）
    "exhausted",  # 搜索空间扫尽＝域轮 declared_negative（RESULT_EXHAUSTED）
    "needs_input",  # 要补料（RESULT_NEEDS_INPUT——停车等补料）
    "failed",  # 重试尽＝域轮负（ROUND_FAILED——⑥e 域对应物）
    "yield_failed",  # 让渡失败（现场问题→BLOCKED）
    "spawn_busy_refused",  # 卡面未清零（现场问题→BLOCKED）
)

# 链推进可发生的终局（换域的合法前置——failed 也推进：链上其他域不该被
# 一个坏插件扣住整条链；needs_input/现场类停车不推进）
CHAIN_ADVANCING_OUTCOMES = frozenset(
    {"delivered", "no_proposals", "exhausted", "failed"}
)

# 现场类终局：失败原因在机器现场（serve 停不掉／卡面未清零），不在本轮工作
# 内容里。它们是唯一承诺「修好现场后 resume --unblock 续走」的出口，故
# unblock 时须把域轮退回发车前重试（Coordinator._reset_site_blocked_domain_
# round）——判定面与重置面读同一份词表，分成两处手抄必漂移。
SITE_BLOCKED_OUTCOMES = frozenset({"yield_failed", "spawn_busy_refused"})

# 解除停车后须把域轮退回发车前的终局全集：现场类之外，needs_input 停车
# （11-19 裁③「都停车等人」）的恢复承诺＝补料＋移走旧 result 卷再
# resume --unblock——不退回发车前的话，outcome 恒 needs_input 会让
# control_decision 当场再停车（与现场类同一拍回弹坑，unblock 多少次都
# 回同一格）。
REARM_ON_UNBLOCK_OUTCOMES = SITE_BLOCKED_OUTCOMES | {"needs_input"}

# 迁移原因 → round_outcome（_mutate_domain_state 落账用；RESULT_REJECTED_RETRY
# 不是终局、BUDGET_GATE_REFUSED 无消费者——两者缺席）
ROUND_OUTCOME_BY_REASON = {
    "result_delivered": "delivered",
    "result_no_proposals": "no_proposals",
    "result_exhausted": "exhausted",
    "result_needs_input": "needs_input",
    "round_failed": "failed",
    "yield_failed": "yield_failed",
    "spawn_busy_refused": "spawn_busy_refused",
}


def is_legal_domain_transition(source: str, target: str) -> bool:
    """入：``source``/``target`` 子状态。出：该迁移是否在迁移表内。"""
    return target in DOMAIN_TRANSITIONS.get(source, frozenset())


# ---------------------------------------------------------------- 原因词表


class DomainReason:
    """子状态迁移原因（进 ``domain_decision`` 事件，不进阶段历史）。"""

    # 让渡毕（service.stop 已确认）
    YIELD_DONE = "yield_done"
    # 让渡失败（自家 serve 停不掉——现场问题，走相位层 BLOCKED）
    YIELD_FAILED = "yield_failed"
    # 发车毕（新进程 / 崩溃恢复的 already_finished 都算——收账归 collect）
    SPAWNED = "domain_spawned"
    # 发车闸关（可支配余量不足最小可跑窗——收口保终报）
    BUDGET_GATE_REFUSED = "budget_gate_refused"
    # 卡面未清零（gpus_busy_at_handoff：外部占用不抢，走相位层 BLOCKED）
    SPAWN_BUSY_REFUSED = "spawn_busy_refused"
    # 交卷且验账过、有提案
    RESULT_DELIVERED = "result_delivered"
    # 交卷且验账过、但零提案（completed 而空载）
    RESULT_NO_PROPOSALS = "result_no_proposals"
    # 搜索空间扫尽（§2 表：exhausted＝域轮 declared_negative，不污染 run 级账）
    RESULT_EXHAUSTED = "result_exhausted"
    # 要补料（11-19 裁③：停车等补料——CONTROL 出口停车、unblock 退回发车前）
    RESULT_NEEDS_INPUT = "result_needs_input"
    # 验账拒/无卷退出——重试一次（spawn_attempts 计数）
    RESULT_REJECTED_RETRY = "result_rejected_retry"
    # 重试尽（进程纪律内一次重试后再败＝域轮负，⑥e 域对应物）
    ROUND_FAILED = "round_failed"


@dataclass
class DomainDecision:
    """子状态出口判定结果。

    与顶层 ``Decision``/``OpDecision`` 同构：``gate_results`` 逐门禁记录，
    ``inputs`` 是冻结的判定输入、``detail`` 承载判定产物（MEASUREMENT_DONE
    的 verdict_row、ROUND_CONTROLLED 的采纳面）——有它们才能离线复算
    「当时为什么走了这条边」。
    """

    target: str
    reason: str
    gate_results: dict[str, bool] = field(default_factory=dict)
    inputs: dict[str, Any] = field(default_factory=dict)
    detail: dict[str, Any] = field(default_factory=dict)

    def as_event_payload(self, source: str) -> dict[str, Any]:
        """入：``source`` 迁移前的子状态。出：``domain_decision`` 事件 payload。"""
        return {
            "from": source,
            "to": self.target,
            "reason": self.reason,
            "gate_results": self.gate_results,
            "domain_inputs": self.inputs,
            "detail": self.detail,
        }


# ---------------------------------------------------------------- 预算账本（纯函数）

# 先行扣除的两项保留（契约 §3 账本第 2 层——域轮永远碰不到的底仓）：
# 收尾窗＝终报生成＋最终 pair；终测测量价＝计量 3 + 精度至多 3（无独立预热轮）。
# 参考面 Hyperloom closing_reserve_sec/measurement_round_sec 同款形态；
# 测量预留与 ``domain_agents.common.budget.MEASUREMENT_RESERVE_S`` 同值
# （3×3 口径下由 20 分钟上调至 90 分钟，D12 实测后校准）。
CLOSING_RESERVE_SEC = 600
MEASUREMENT_ROUND_SEC = 5400

# 进程纪律：验账拒/无卷退出/租约到期重试一次（契约 §2 failed 路「进程纪律
# 内重试一次」）——初发＋一次重试
MAX_DOMAIN_SPAWN_ATTEMPTS = 2


def disposable_budget_s(total_s: Any, elapsed_s: Any) -> float | None:
    """可支配余量＝总量−已耗−两项先行扣除（收尾窗＋终测测量预留）。

    入：``total_s`` 预算总量秒（None＝本 run 不设预算墙——返回 None，
    门全部按开处理，调用方以 None 判「无预算面」）；``elapsed_s`` 已耗秒。
    出：可支配余量（可为负——负值＝连收尾都在吃紧，任何发车闸都关）。
    """
    if total_s is None:
        return None
    return float(total_s) - float(elapsed_s or 0.0) - (
        CLOSING_RESERVE_SEC + MEASUREMENT_ROUND_SEC
    )


def lease_window_for(
    remaining_disposable_s: Any, domain_cap_s: int | None
) -> None:
    """出：轮租约秒数——**恒为 ``None``＝不设租约上限**。

    历史公式是 ``min(可支配余量, 域类型上限)``（契约 §3 预算账本第 3 层）。
    现行语义改为「所有 role 不设时间上限、自由执行」：编排层不再切租约，
    domain.spawn 因而不算 ``deadline_epoch``、不注入
    ``TUNER_DOMAIN_E2E_TIMEOUT_S``、domain.collect 也不按租约到期收队。

    保留函数与签名只为调用面兼容（以及单测/外部调用的稳定入口）；``None``
    是唯一返回值。run 级 ``time_budget``／``round_budget``／``budget_control``
    与 bench 任务自己的 timeout 不受影响——那些是另几条预算账，不属租约。
    """
    del remaining_disposable_s, domain_cap_s
    return None


def dispatch_gate_open(remaining_disposable_s: Any, min_run_window_s: Any) -> bool:
    """发车闸：可支配余量 ≥ 最小可跑窗才开（不足＝不发车、收口保终报）。

    入：``remaining_disposable_s`` 可支配余量（None＝无预算面→开）、
    ``min_run_window_s`` 域类型最小可跑窗（registry 面，全局下限 600 兜底）。
    """
    if remaining_disposable_s is None or min_run_window_s is None:
        return True
    return float(remaining_disposable_s) >= float(min_run_window_s)


def reloop_gates(
    *,
    cycle_gain_pct: Any,
    macro_cycle: int,
    remaining_disposable_s: Any,
    min_run_window_s: Any,
    round_no: int,
    max_rounds: Any,
    search_space_remaining: Any,
) -> dict[str, bool]:
    """宏周期 reloop 三闸＋搜索空间门（契约 §3——全开才续走，任一关门即收口）。

    * **预算门**（「够不够」，墙钟）：可支配余量 ≥ 最小可跑窗＋终审测量价
      （下一轮的最小可行足迹）；
    * **衰减门槛**（「值不值」）：本周期实测水位增益 ≥
      ``decaying_keep_threshold_pct(macro_cycle+1)``（周期 0→1.0%、1→0.55%、
      地板 0.1%——与模型级 keep 阈值同一衰减函数，键换周期号）。增益 None
      （整周期零测量）＝关门（无证据不续走，保守侧）；
    * **max_rounds**（「防循环」，域调起一次计一轮）：None＝不设上限
      （90f10ca 口径）；round_no 已达上限＝关门；
    * **搜索空间**：还有想法才续走（本轮 status=partial（v1.2 后＝status_
      detail 自由文本）／下一域的待扫面——调用方合成，本函数只消费布尔）。
    """
    if remaining_disposable_s is None or min_run_window_s is None:
        budget_open = True
    else:
        budget_open = float(remaining_disposable_s) >= float(
            min_run_window_s
        ) + MEASUREMENT_ROUND_SEC
    if cycle_gain_pct is None:
        decay_open = False
    else:
        decay_open = float(cycle_gain_pct) >= decaying_keep_threshold_pct(
            int(macro_cycle) + 1
        )
    rounds_open = max_rounds is None or int(round_no) < int(max_rounds)
    return {
        "budget": budget_open,
        "decay": decay_open,
        "max_rounds": rounds_open,
        "search_space": bool(search_space_remaining),
    }


# ---------------------------------------------------------------- 子状态推进（纯函数）


def _decision(
    target: str,
    reason: str,
    inputs: dict[str, Any],
    *,
    gates: dict[str, bool] | None = None,
    detail: dict[str, Any] | None = None,
) -> DomainDecision:
    return DomainDecision(
        target=target,
        reason=reason,
        gate_results=gates or {},
        inputs=inputs,
        detail=detail or {},
    )


def decide_next_domain_state(inputs: dict[str, Any]) -> DomainDecision | None:
    """域轮子状态推进（纯函数——与 ``decide_next_op_state`` 同职责）。

    入：``inputs`` :func:`freeze_domain_inputs` 冻结的扁平事实。出：
    ``DomainDecision``（迁移）或 **None＝停留**（任务在途/门未齐——「尚未
    完成」，与「完成后不合格」〔判负走 CONTROL〕必须可区分）。

    交卷直通（11-19 定谳：测量在 agent 单元内）：COLLECT 见 delivered 即按
    status 路由进 CONTROL——有提案/零提案/扫尽/要补料都是本轮工作的真实
    终局，脊柱不再逐提案复测。失败处理分层：任务失败**不在本层重试**——
    进程面重试走 ``spawn_attempts``（MAX_DOMAIN_SPAWN_ATTEMPTS 计），任务
    级连败走协调器既有熔断器（3 败 blocked）。
    """
    state = str(inputs.get("domain_state") or "")
    if state == DOMAIN_CONTROL or state not in DOMAIN_STATES:
        return None

    # token 预算门:超限且计量未失明 → BLOCKED 停泊。停牌标记与 interrupt
    # 收尾由 collect 侧承担,这里只判「run 该停」。
    # **停泊而非收口**:时间预算的「墙到了正常收」是终局,token 预算的
    # 「烧穿了等修订」是停泊——
    # BLOCKED 语义=等人工动作(改预算)后继续,resume --token-budget N
    # 修订即解,与 needs_input 停车同形态。
    # fail-open:token_meter_error 在场(计量失明)时 token_exhausted 由查6
    # 保证为 False,老 run 键缺席同样不点火。判序在最前(先于任何域内推进)。
    if inputs.get("token_exhausted") and not inputs.get("token_meter_error"):
        return pm.Decision(
            target=pm.BLOCKED,
            reason="blocked_token_budget",
            gate_results={"token_budget": True},
            predicate_inputs=inputs,
            blocked_reason="BLOCKED_TOKEN_BUDGET",
            detail="token 预算已耗尽——停牌停泊(超限 invocation 经 token_stop/interrupt "
            "优雅退出,宽限窗尽走硬梯;改预算后 resume --token-budget N 续跑,"
            "拒发闸随 effective_tokens 翻新自动解除)",
        )

    if state == DOMAIN_YIELD:
        if inputs.get("stop_failed"):
            # 自家 serve 停不掉＝现场问题（外部依赖/僵尸占用），相位层 BLOCKED
            return _decision(
                DOMAIN_CONTROL, DomainReason.YIELD_FAILED, inputs
            )
        if inputs.get("service_stopped"):
            return _decision(DOMAIN_SPAWN, DomainReason.YIELD_DONE, inputs)
        return None

    if state == DOMAIN_SPAWN:
        spawn_outcome = inputs.get("spawn_outcome")
        if spawn_outcome in ("launched", "already_finished"):
            return _decision(DOMAIN_COLLECT, DomainReason.SPAWNED, inputs)
        # 发车闸（预算门复核——派发前后各核一次，闸面同源）
        if not dispatch_gate_open(
            inputs.get("dispatch_available_s", inputs.get("remaining_budget_s")), inputs.get("min_run_window_s")
        ):
            return _decision(
                DOMAIN_CONTROL,
                DomainReason.BUDGET_GATE_REFUSED,
                inputs,
                gates={"dispatch_gate": False},
            )
        if spawn_outcome == "busy":
            # 卡面未清零（gpus_busy_at_handoff）：外部占用不抢——跳过域轮，
            # 相位层 BLOCKED（改好现场 resume --unblock 续走）
            return _decision(
                DOMAIN_CONTROL,
                DomainReason.SPAWN_BUSY_REFUSED,
                inputs,
                gates={"cards_free": False},
            )
        return None  # 在途/失败计数走熔断器

    if state == DOMAIN_COLLECT:
        outcome = inputs.get("collect_outcome")
        if outcome == "delivered":
            status = inputs.get("result_status")
            proposal_count = int(inputs.get("proposal_count") or 0)
            if status in ("completed", "partial"):
                if proposal_count > 0:
                    return _decision(
                        DOMAIN_CONTROL, DomainReason.RESULT_DELIVERED, inputs
                    )
                return _decision(
                    DOMAIN_CONTROL, DomainReason.RESULT_NO_PROPOSALS, inputs
                )
            if status == "exhausted":
                return _decision(
                    DOMAIN_CONTROL, DomainReason.RESULT_EXHAUSTED, inputs
                )
            if status == "needs_input":
                return _decision(
                    DOMAIN_CONTROL, DomainReason.RESULT_NEEDS_INPUT, inputs
                )
            # status=failed：进程纪律内重试一次
            return _retry_or_fail(inputs)
        if outcome in ("verify_rejected", "crashed", "expired", "missing"):
            return _retry_or_fail(inputs)
        return None  # still_running / 在途

    return None


def _retry_or_fail(inputs: dict[str, Any]) -> DomainDecision:
    """验账拒/无卷退出的重试裁决（进程纪律内一次）。

    **人工硬停的死亡不占预算**（所有者操作不受故障护栏配给）：
    ``spawn_attempts`` 照常单调递增（行过滤/归档依赖它），但按
    ``human_stopped_deaths`` 退款——真实失败共享的仍是
    ``MAX_DOMAIN_SPAWN_ATTEMPTS`` 次发车；当笔死亡是人工来源时直通重试
    （退款在迁移应用面才落账，这里兜住「上一次人工死还没退款」的时序）。
    """
    attempts = int(inputs.get("spawn_attempts") or 0)
    human_stops = int(inputs.get("human_stopped_deaths") or 0)
    detail = {"spawn_attempts": attempts, "human_stopped_deaths": human_stops}
    if (
        attempts - human_stops < MAX_DOMAIN_SPAWN_ATTEMPTS
        or inputs.get("death_stopped_by_human")
    ):
        return _decision(
            DOMAIN_SPAWN,
            DomainReason.RESULT_REJECTED_RETRY,
            inputs,
            gates={"retry_budget": True},
            detail=detail,
        )
    return _decision(
        DOMAIN_CONTROL,
        DomainReason.ROUND_FAILED,
        inputs,
        gates={"retry_budget": False},
        detail=detail,
    )


# ---------------------------------------------------------------- 相位出口（CONTROL）


def _needs_input_park(inputs: dict[str, Any]) -> "pm.Decision" | None:
    """needs_input＝停车等补料（11-19 裁③「都停车等人」——全槽位统一口径）。

    出：停车决策；非 needs_input 终局＝None（调用方按原判序走）。

    agent 报缺料没开工不是终局——BLOCKED 可解除停车，人补料后恢复。恢复后
    要真正再调一次 agent 须先移走盘上这份 needs_input 卷（spawn 闸①见卷在
    场即 already_finished 不重跑）；unblock 侧由
    :data:`REARM_ON_UNBLOCK_OUTCOMES` 把域轮退回发车前（不退则 outcome 恒
    needs_input、本判定当场再停车）。工作区路径按槽位布局名指认——kernel
    槽与域槽的卷名/目录不同（布局统一另批走）。
    """
    outcome = inputs.get("round_outcome")
    status = inputs.get("result_status")
    if outcome != "needs_input" and status != "needs_input":
        return None
    slot = str(inputs.get("slot") or "")
    detail_text = str(inputs.get("status_detail") or "agent status=needs_input")
    # 量化域（链首）缺料＝**回落而非停车**（11-25 D2-A 的补齐面）：
    # 量化是"换底座"的手段，它的工具链不到位不该把整条链扣死；有下一域就带着
    # 原始 FP 模型继续，终报「量化底座」段点名未启用。其余槽位维持"停车等补料"
    # （kernel 缺料必须等人，不能带着半成品往下跑）。
    if slot == "quant":
        next_phase = inputs.get("next_domain_phase")
        if isinstance(next_phase, str) and next_phase:
            return pm.Decision(
                target=next_phase,
                reason=pm.ExitReason.SWITCH_DOMAIN,
                gate_results={"KA-1": True},
                predicate_inputs=inputs,
                detail=detail_text
                + "——量化域缺料未交出权重：按 D2-A 回落原始 FP 模型继续下一域"
                "（终报「量化底座」段会点名未启用）",
            )
    if slot == pm.KERNEL_SLOT_KEY:
        # 配额已履行后 kernel 报 needs_input＝"还要更多轮"（它自己已出
        # stop/quota_fulfilled 判定）：配额模式只走一遍分配好的链，不能再给它
        # 加轮——按链尽处理（有下一域就推进，否则按配额收口），不要扣死在停车。
        if inputs.get("round_budget_fulfilled"):
            next_phase = inputs.get("next_domain_phase")
            if isinstance(next_phase, str) and next_phase:
                return pm.Decision(
                    target=next_phase,
                    reason=pm.ExitReason.SWITCH_DOMAIN,
                    gate_results={"KA-1": False},
                    predicate_inputs=inputs,
                    detail=detail_text
                    + "——本次调用配额已履行（round_budget_fulfilled），按链序推进下一域",
                )
            return pm.Decision(
                target=pm.FINAL_BENCH,
                reason=pm.ExitReason.STOP_ROUND_QUOTA,
                gate_results={"KA-1": False, "round_budget_fulfilled": True},
                predicate_inputs=inputs,
                detail=detail_text + "——配额已履行且链内无下一域，进入优化后基线对比",
            )
        from tuner.domains.brief import kernel_round_dir
        from tuner.domains.kernel_slot import KERNEL_RESULT_NAME

        workspace = kernel_round_dir(
            Path(str(inputs.get("run_dir") or ".")),
            int(inputs.get("macro_cycle") or 0),
            int(inputs.get("slot_invocation_no") or 0),
        )
        result_ref = f"{workspace / KERNEL_RESULT_NAME}"
    else:
        workspace = (
            Path(str(inputs.get("run_dir") or "."))
            / "domains" / slot
            / f"c{int(inputs.get('macro_cycle') or 0)}-r{int(inputs.get('slot_invocation_no') or 0)}"
        )
        result_ref = f"{workspace / 'result.json'}"
    return pm.Decision(
        target=pm.BLOCKED,
        reason="blocked_needs_input",
        gate_results={"KA-1": True},
        predicate_inputs=inputs,
        blocked_reason="BLOCKED_KERNEL_NEEDS_INPUT",
        detail=detail_text
        + f"——补齐所缺材料、移走/改名本次调用的交卷卷（{result_ref}）后 "
        "resume --unblock 再派（spawn 闸①见卷在场即不重跑）",
    )


def control_decision(inputs: dict[str, Any]) -> "pm.Decision":
    """CONTROL 终态的相位出口（交卷直通后的路由——五裁①＋11-19 定谳）。

    入：``inputs`` 冻结事实（round_outcome/result_status/
    cycle_gain_pct/macro_cycle/remaining_disposable_s/min_run_window_s/round_no/
    max_rounds/search_space_remaining/next_domain_phase/env_blocking）。出：顶层
    ``Decision``（BLOCKED/DOMAIN_<next>/CLOSE）。

    **脊柱自判**（五裁①——状态切换权＝脊柱状态机按产物状态自行判断；
    插件不再建议，本函数不消费任何插件申报的控制面字段）。判序（11-25 起：
    目标达成快通道已随 ``--goal`` 下线，判序第一位删除）：

    1. **needs_input** → BLOCKED(BLOCKED_KERNEL_NEEDS_INPUT)（裁③：停车
       等补料，先于预算门——停车可恢复、收口是终局，缺料不该被饿死成
       预算收口）；
    2. **预算门**（可支配余量撑不起下一轮最小足迹）→ CLOSE(STOP_BUDGET)
       （保终报窗——收口优先于任何推进）；
    3. **脊柱世界态 env_blocking** → BLOCKED_ENV（现场问题——五查快照面，
       修好 resume --unblock 续走）；
    4. **现场类终局**（yield_failed/spawn_busy_refused——serve 停不掉/
       卡面未清零）→ BLOCKED_ENV（同上，产物状态自判）；
    5. **链推进**（本轮终局在 :data:`CHAIN_ADVANCING_OUTCOMES` 且链序内
       还有下一域）→ DOMAIN_<next>(SWITCH_DOMAIN)（链序前向不回跳；
       failed 也推进——链上其他域不该被一个坏插件扣住整条链）；
    6. 配额模式 → CLOSE(stop_round_budget_*)（已分配域链结束）；
    7. 其余（链尾／非终局入口）→ **三闸**：全开 → 本次运行的链首
       (RELOOP_SELF)（现役不可达：无实测增益→衰减门恒关）；关门时
       **链尾＋正结果 → CLOSE(STOP_CHAIN_COMPLETED)**（11-25 D6：活干完了），
       failed→CLOSE_WITH_ERROR、exhausted→STOP_EXHAUSTED，partial 才按首关闸
       报（budget→STOP_BUDGET／decay→STOP_NO_GAIN／max_rounds→STOP_MAX_ROUNDS／
       search_space→STOP_EXHAUSTED）。

    衰减闸输入恒缺席（claims 永不进门——§9.1 不变式；三态退役后脊柱
    实测增益的来源也消失）：增益 None＝关门（无证据不续走，保守侧）。
    """
    gates: dict[str, bool] = {}
    # 目标达成快通道已随 --goal 下线（11-25 D5）：原判序第一位删除。

    parked = _needs_input_park(inputs)
    if parked is not None:
        return parked

    # token 超限停泊门:时间预算门与 token 门同时开火时,BLOCKED 优先于
    # CLOSE——时间预算的「墙到了收口」是终局,token 预算的「烧穿了等修订」
    # 是停泊;若时间门先判,run 会被 CLOSE 收走,改预算后 resume 无活可续。
    # token 停泊 detail 直接给出修订出路。
    if inputs.get("token_exhausted") and not inputs.get("token_meter_error"):
        return pm.Decision(
            target=pm.BLOCKED,
            reason="blocked_token_budget",
            gate_results={"token_budget": True},
            predicate_inputs=inputs,
            blocked_reason="BLOCKED_TOKEN_BUDGET",
            detail="token 预算已耗尽——停泊等修订(resume --token-budget N 续跑,"
            "拒发闸随 effective_tokens 翻新自动解除;时间预算余量不再参与判停)",
        )

    disposable = inputs.get("remaining_budget_s")
    min_window = inputs.get("min_run_window_s")
    if not dispatch_gate_open(disposable, min_window):
        return pm.Decision(
            target=pm.CLOSE,
            reason=pm.ExitReason.STOP_BUDGET,
            gate_results={"dispatch_gate": False},
            predicate_inputs=inputs,
            detail="可支配余量不足最小可跑窗——收口保终报（预算门高于链位，"
            "脊柱自判：五裁①）",
        )

    if inputs.get("env_blocking"):
        return pm.Decision(
            target=pm.BLOCKED,
            reason="blocked_env",
            gate_results=gates,
            predicate_inputs=inputs,
            blocked_reason="BLOCKED_ENV",
            detail="脊柱世界态判现场阻塞（五查面）——修好现场后 "
            "resume --unblock 续走（五裁①：现场判定收归脊柱自有账户）",
        )
    outcome = inputs.get("round_outcome")
    if outcome in SITE_BLOCKED_OUTCOMES:
        return pm.Decision(
            target=pm.BLOCKED,
            reason="blocked_env",
            gate_results=gates,
            predicate_inputs=inputs,
            blocked_reason="BLOCKED_ENV",
            detail="让渡/发车现场问题（serve 停不掉或卡面未清零）"
            "——修好现场后 resume --unblock 续走",
        )

    next_phase = inputs.get("next_domain_phase")
    if (
        outcome in CHAIN_ADVANCING_OUTCOMES
        and isinstance(next_phase, str)
        and next_phase
    ):
        return pm.Decision(
            target=next_phase,
            reason=pm.ExitReason.SWITCH_DOMAIN,
            gate_results=gates,
            predicate_inputs=inputs,
            detail=f"域轮终局（{outcome}）＋链内未访域——链序前向推进"
            "（脊柱自判：五裁①）",
        )

    if inputs.get("budget_caps_active"):
        return pm.Decision(target=pm.FINAL_BENCH, reason=pm.ExitReason.STOP_EXHAUSTED,
                           predicate_inputs=inputs, gate_results={"allocation_chain_finished": True},
                           detail="角色链已结束；实际用量见 budget-usage.json；进入优化后基线对比")
    if inputs.get("round_budget_active"):
        reason = pm.ExitReason.STOP_ROUND_QUOTA if inputs.get("round_budget_fulfilled") else pm.ExitReason.STOP_ROUND_SHORTFALL
        return pm.Decision(target=pm.FINAL_BENCH, reason=reason,
                           predicate_inputs=inputs, gate_results={"allocation_chain_finished": True},
                           detail="已分配域链结束；配额履行情况见 budget-usage.json，进入优化后基线对比")

    # 三闸（链尾 reloop／非终局 CONTROL 入口兜底——全走同一条续走判据）。
    # 搜索空间门吃 status：交卷自申报终局（failed/exhausted/completed——
    # needs_input 已在前面停车）＝没料可挖，搜索空间关；partial/无申报
    # （ROUND_FAILED 等）＝还有料，按 extras 的值走
    status_for_search = str(inputs.get("result_status") or "partial")
    gates = reloop_gates(
        cycle_gain_pct=inputs.get("cycle_gain_pct"),
        macro_cycle=int(inputs.get("macro_cycle") or 0),
        remaining_disposable_s=disposable,
        min_run_window_s=min_window,
        round_no=int(inputs.get("round_no") or 0),
        max_rounds=inputs.get("max_rounds"),
        search_space_remaining=bool(inputs.get("search_space_remaining"))
        and status_for_search == "partial",
    )
    if all(gates.values()):
        return pm.Decision(
            # Historical frozen decisions predate entry_domain_phase and returned to kernel.
            target=str(inputs.get("entry_domain_phase") or pm.DOMAIN_KERNEL),
            reason=pm.ExitReason.RELOOP_SELF,
            gate_results=gates,
            predicate_inputs=inputs,
        )

    status = str(inputs.get("result_status") or "")
    # 链走完的正常收口（11-25 裁 D6）：链内已无下一域、末域交的是 **completed**
    # ——"活干完了"，与"没料可挖"（agent 自申报 exhausted）分家。此前这种形态
    # 会落到 stop_exhausted。**只有 completed 算**：partial 表示 agent 自认没跑完
    # （配额/时间/尝试次数耗尽，`round_budget.py` 强制它带 shortfall 原因），
    # 报"完成"会把 max_rounds/衰减闸的真实关门理由吞掉。配额模式在前面的分支
    # 已收口，到不了这里。
    if next_phase is None and status == "completed":
        return pm.Decision(
            target=pm.FINAL_BENCH,
            reason=pm.ExitReason.STOP_CHAIN_COMPLETED,
            gate_results=gates,
            predicate_inputs=inputs,
            detail="域链走尽：链内已无下一域，末域交 completed——进入优化后基线对比",
        )
    if status == "failed":
        close_reason: str = pm.ExitReason.CLOSE_WITH_ERROR
    elif status in ("exhausted", "completed"):
        close_reason = pm.ExitReason.STOP_EXHAUSTED
    else:
        closed = [name for name, open_ in gates.items() if not open_]
        reason_by_gate = {
            "budget": pm.ExitReason.STOP_BUDGET,
            "decay": pm.ExitReason.STOP_NO_GAIN,
            "max_rounds": pm.ExitReason.STOP_MAX_ROUNDS,
            "search_space": pm.ExitReason.STOP_EXHAUSTED,
        }
        close_reason = reason_by_gate[closed[0]]
    detail = f"关门闸：{'、'.join(name for name, open_ in gates.items() if not open_)}"
    if status in ("failed", "exhausted", "completed"):
        detail = f"agent 自申报终局（status={status}）优先于占位闸——{detail}"
    declared = str(inputs.get("status_detail") or "").strip()
    if declared:
        detail = f"{declared}——{detail}"
    close_target = (
        pm.CLOSE
        if close_reason in (pm.ExitReason.CLOSE_WITH_ERROR, pm.ExitReason.STOP_BUDGET)
        else pm.FINAL_BENCH
    )
    return pm.Decision(
        target=close_target,
        reason=close_reason,
        gate_results=gates,
        predicate_inputs=inputs,
        detail=detail,
    )


# ---------------------------------------------------------------- 冻结（唯一 IO 点）

# 子状态文件名（协调器单写；每域轮占独立顶层轮号故按轮键控——与 op-rN 同纪律）
DOMAIN_STATE_FILE = "domain-r{n}.json"


def domain_state_path(run_dir: Any, round_no: int) -> Path:
    """出：域轮子状态文件路径（``state/domain-r{N}.json``）。"""
    return Path(run_dir) / "state" / DOMAIN_STATE_FILE.format(n=int(round_no))


def _read_json(path: Path) -> dict[str, Any] | None:
    """读 JSON 对象（缺失/坏/非对象＝None——冻结面不炸，走「未完成」分支）。"""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _latest_task(
    task_rows: list[dict[str, Any]] | None,
    kind: str,
    marker: str | None = None,
    equals: tuple[str, Any] | None = None,
) -> dict[str, Any] | None:
    """取最近一行任务（按 marker/equals 过滤 params——两过滤都 None＝不过滤）。

    ``marker``＝键真值过滤（行归属）；``equals``＝(键, 值) 精确匹配——
    **行键面**：spawn/collect 按 ``spawn_attempt`` 取「当前账面口径」的
    行。重试换号重发车靠这个过滤器把上一次的同 kind 行从当前判定面摘掉
    （没有它，COLLECT→SPAWN 重试仍见旧 launched 行会即刻弹回 COLLECT
    而从不真正重发车——逐 tick 推演实锤的回弹坑）。
    """
    if not task_rows:
        return None
    for row in reversed(task_rows):
        if str(row.get("kind") or "") != kind:
            continue
        params = row.get("params")
        params = params if isinstance(params, dict) else {}
        if marker is not None and not params.get(marker):
            continue
        if equals is not None and params.get(equals[0]) != equals[1]:
            continue
        return row
    return None


def _task_succeeded(row: dict[str, Any] | None) -> bool:
    """任务行状态判成功（行形态＝归一化任务行：state 字段）。

    列名以 store.tasks 表 schema 为准（``state``）；⑦ 期测试夹具曾自造
    ``status`` 键——与盘面不符，夹具已随本修正在案。
    """
    return bool(row) and str(row.get("state") or "") == "succeeded"


def _metrics_of(row: dict[str, Any] | None) -> dict[str, Any]:
    metrics = row.get("metrics") if row else None
    return metrics if isinstance(metrics, dict) else {}


def _task_in_flight(row: dict[str, Any] | None) -> bool:
    """任务行在途（queued/running）——执行器还没落终态。

    单驱动下判定面见不到在途行（任务在 tick 内同步跑完）；双驱动/跨进程
    窗口里，在途行出现在判定面即意味着**另一个驱动正在执行它**——此时
    行没有 metrics、没有成败，任何失败形态的分型（missing/crashed）都是
    把活人当死人的误判（121 定谳：第二驱动把在途 collect 判 missing，
    agent 还活着就被 round_failed）。判定层停留（返回 None）是唯一合法
    的消费方式。
    """
    return bool(row) and str(row.get("state") or "") in {"queued", "running"}


def _collect_outcome_of(row: dict[str, Any] | None) -> str | None:
    """domain.collect 行 → 收账结果分型（delivered/still_running/失败形态）。

    在途行（queued/running）不分型（None＝判定层停留）——metrics 与
    终态都还没落，任何失败形态都是对活执行的误判。
    """
    if row is None:
        return None
    if _task_in_flight(row):
        return None
    if not _task_succeeded(row):
        metrics = _metrics_of(row)
        if metrics.get("human_required") == "post_run_cleanup_pending":
            return None
        if metrics.get("validation_errors"):
            return "verify_rejected"
        if metrics.get("exit_without_result") or metrics.get("result_unparseable"):
            return "crashed"
        if metrics.get("lease_expired"):
            return "expired"
        return "missing"
    metrics = _metrics_of(row)
    if metrics.get("still_running"):
        return "still_running"
    if "status" in metrics:
        return "delivered"
    return None


def _spawn_outcome_of(row: dict[str, Any] | None) -> str | None:
    """domain.spawn 行 → 发车结果分型（launched/already_finished/busy/闸关）。

    在途行（queued/running）显式不分型（None＝判定层停留）——此前它靠
    「无 metrics 的失败行返回 None」顺带落在停留位，分型语义与在途语义
    混在一起；显式分流后防御纵深成立（121 刀 2.2），失败形态的分型不再
    依赖 metrics 缺席这种偶然。
    """
    if row is None:
        return None
    if _task_in_flight(row):
        return None
    if not _task_succeeded(row):
        if _metrics_of(row).get("gpus_busy_at_handoff"):
            return "busy"
        if _metrics_of(row).get("budget_gate_refused"):
            return "budget_refused"
        return None  # 其余失败走熔断器
    if _metrics_of(row).get("already_finished"):
        return "already_finished"
    if _metrics_of(row).get("pid"):
        return "launched"
    return None


def freeze_domain_inputs(
    run_dir: Any,
    *,
    phase: str,
    round_no: int,
    task_rows: list[dict[str, Any]] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """把域轮的当前状态冻结成扁平数据（**唯一的 IO 点**）。

    入：``run_dir`` run 根目录、``phase``/``round_no`` 当前相位与轮号、
    ``task_rows`` 本轮任务行（协调器传入——dispatch 事实的取数面；None＝
    无任务行，全部走「未完成」分支）、``extra`` 运行期事实（预算/目标/
    链位/搜索空间等无法从盘上推导的项）。
    出：扁平事实字典——可 JSON 序列化，随 ``domain_decision`` 事件落盘、
    离线复算。

    **task_rows 行契约**（归一化行——协调器 `_domain_task_rows` 从
    tasks 表取行后解析 ``params_json``/``metrics_json`` 再传入，非裸
    SQL 行）：每行至少 ``kind``（str）/``state``（str——列名同 store
    schema）/``params``（dict）/``metrics``（dict）四键。spawn/collect
    行的 params 须带 ``spawn_attempt``（＝发车时的尝试号）——freeze 按
    它取「当前账面口径」的行（重试换号后，上一次的同 kind 行不再顶门）。

    盘面读取（崩恢复安全——事实全在盘上）：子状态文件
    ``state/domain-r{N}.json``（status/status_detail/round_outcome 都是
    迁移应用面收账时抄进来的单源）。``extra`` 后合并覆盖盘面推导值
    （运行期事实优先——``_finish_freeze`` 同纪律）。
    """
    base = Path(run_dir)
    state = _read_json(domain_state_path(base, round_no)) or {}

    inputs: dict[str, Any] = {
        "phase": phase,
        # S4a-8 分层键（与 "phase"/"round_no" 同属游标身份面、随 domain_decision
        # 事件存档）——通用键湖 freeze_predicate_inputs 同款约定
        "outer": pm.outer_of(phase),
        "inner": pm.inner_of(phase),
        "run_dir": str(run_dir),
        "round_no": int(round_no),
        "domain_state": state.get("domain_state"),
        "slot": state.get("slot"),
        "macro_cycle": int(state.get("macro_cycle") or 0),
        "spawn_attempts": int(state.get("spawn_attempts") or 0),
        # 人工硬停死亡的退款账（迁移应用面在 RESULT_REJECTED_RETRY 递增）：
        # 发车预算按「spawn_attempts − human_stopped_deaths」计——人工停不
        # 占预算，真实失败仍共享 MAX_DOMAIN_SPAWN_ATTEMPTS 次发车
        "human_stopped_deaths": int(state.get("human_stopped_deaths") or 0),
        "result_status": state.get("result_status"),
        "status_detail": state.get("status_detail"),
        "round_outcome": state.get("round_outcome"),
    }

    # 派发事实（任务行；行键面见 _latest_task docstring）
    attempt = inputs["spawn_attempts"]
    collect_row = _latest_task(
        task_rows, "domain.collect", equals=("spawn_attempt", attempt)
    )
    spawn_row = _latest_task(
        task_rows, "domain.spawn", equals=("spawn_attempt", attempt)
    )
    inputs["collect_outcome"] = _collect_outcome_of(collect_row)
    inputs["spawn_outcome"] = _spawn_outcome_of(spawn_row)
    # 当前尝试的死因是否人工来源（最新一笔 collect 失败行的 stopped_by_human
    # 指标——kernel 走退出报告 stop_source、其他域走 stopped-by.json 标记）
    if collect_row is not None and not _task_succeeded(collect_row):
        stopped_by = _metrics_of(collect_row).get("stopped_by_human")
        if stopped_by:
            inputs["death_stopped_by_human"] = str(stopped_by)
    if collect_row is not None and _task_succeeded(collect_row):
        metrics = _metrics_of(collect_row)
        # proposals＝装载过的好提案支数（坏支在 metrics.proposals_rejected 记
        # 账——五裁② 坏一支拒一支不拦整轮，坏支不进计数）
        inputs["proposal_count"] = int(metrics.get("proposals") or 0)
        rejected = metrics.get("proposals_rejected")
        if isinstance(rejected, list):
            inputs["proposals_rejected"] = rejected
        if not inputs.get("result_status"):
            inputs["result_status"] = metrics.get("status")

    stop_row = _latest_task(task_rows, "service.stop")
    inputs["service_stopped"] = _task_succeeded(stop_row)
    inputs["stop_failed"] = bool(stop_row) and not _task_succeeded(stop_row)

    if extra:
        inputs.update(extra)
    return inputs
