"""现役阶段、合法迁移与阶段历史的数据结构。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from tuner.phases import domain_chain as _domain_chain

__all__ = [
    "BLOCKED_REASONS",
    "DOMAIN_HYPERPARAM",
    "DOMAIN_QUANT",
    "DOMAIN_PHASE_NAMES",
    "DOMAIN_PHASES",
    "KERNEL_SLOT_KEY",
    "OUTER_ONLY_PHASES",
    "OUTER_PHASES",
    "OUTER_TRANSITIONS",
    "PHASES",
    "PHASE_LETTERS",
    "PRELUDE",
    "PRELUDE_INNERS",
    "STOP_REASONS",
    "TRANSITIONS",
    "Decision",
    "ExitReason",
    "PhaseState",
    "domain_phase_name",
    "domain_slot_of",
    "inner_of",
    "is_domain_phase",
    "is_legal_transition",
    "is_stop_reason",
    "outer_of",
]

# ---------------------------------------------------------------- 阶段常量

INIT = "INIT"
PREFLIGHT = "PREFLIGHT"
BASELINE = "BASELINE"
PROFILE = "PROFILE"
# kernel 相位（11-19 收归域链：与域 agent 语义相同——租借型自足单元，
# 全程驻留本相位、按一次 result 决定收口/域接手/reloop；链首位成员）。
DOMAIN_KERNEL = "DOMAIN_KERNEL"
# 域相位（SB2 域相位化三裁①：每个外部接入 agent＝顶层相位机的独立成员）。
# 无插件注册＝这些相位零流量＝老 run 逐字节同行为（退化形 PRELUDE→链尽收口）。
# 量化相位（11-25 链首）：量化换掉权重、成为后续域的模型底座，故链位在
# kernel 之前；`--skip-domains` 跳过它时基线直接交棒 kernel。
DOMAIN_QUANT = "DOMAIN_QUANT"
# HYPERPARAM 链位开放（S4a-7）。11-19 收归域链后链序＝QUANT→KERNEL→HYPERPARAM
# （kernel 进链首位——它的入口/出口点身份随收归退役）。
DOMAIN_HYPERPARAM = "DOMAIN_HYPERPARAM"
FINAL_BENCH = "FINAL_BENCH"
CLOSE = "CLOSE"
BLOCKED = "BLOCKED"

PHASES: tuple[str, ...] = (
    INIT,
    PREFLIGHT,
    BASELINE,
    PROFILE,
    DOMAIN_QUANT,
    DOMAIN_KERNEL,
    DOMAIN_HYPERPARAM,
    FINAL_BENCH,
    CLOSE,
    BLOCKED,
)

# 链位开放的槽位→相位映射（11-19 收归：kernel 进链首位——链序
# KERNEL→HYPERPARAM；两处词表由契约测试对账。
DOMAIN_PHASE_NAMES: dict[str, str] = {
    "quant": DOMAIN_QUANT,
    "kernel": DOMAIN_KERNEL,
    "hyperparam": DOMAIN_HYPERPARAM,
}
DOMAIN_PHASES: tuple[str, ...] = tuple(DOMAIN_PHASE_NAMES.values())


def _domain_transitions_from_chain() -> dict[str, frozenset[str]]:
    """出：域链相位边（11-19 收归域链后的可配置面——详见
    ``phases/domain_chain.yaml``/``phases/domain_chain.py``；只服务"调整/
    开关现有槧位"，新增全新域类型仍须改本文件的相位常量＋
    ``DOMAIN_PHASE_NAMES``）。

    把 ``domain_chain.py`` 的槧位名图（装载时已校验过 forward-only 规则与
    ``chain_order`` 一致）翻译成相位名边，并统一补上每槧位隐含的终态边
    （``CLOSE``/``BLOCKED``——结构常量，YAML 不必列、这里补齐，不随链序变化）。
    """
    return {
        DOMAIN_PHASE_NAMES[slot]: frozenset(
            {DOMAIN_PHASE_NAMES[target] for target in targets} | {FINAL_BENCH, CLOSE, BLOCKED}
        )
        for slot, targets in _domain_chain.DOMAIN_CHAIN_TRANSITIONS.items()
    }

# KERNEL 槽位的注册键风格名字（与域槽位的 "serving"/"quant"/"hyperparam"
# 同一词表层级——契约 brief 的 ``domain`` 字段填的是这个，不是相位名
# ``KERNEL``）。
KERNEL_SLOT_KEY = "kernel"


def domain_phase_name(slot: str) -> str:
    """入：``slot`` 域槽位名（注册件键）。出：该域的顶层相位名。

    未开放链位的槽位抛 :class:`KeyError`——调用方（注册件校验）先行把关，
    这里不做静默降级（静默＝操作者以为接上了、机器永不调它）。
    """
    return DOMAIN_PHASE_NAMES[slot]


def domain_slot_of(phase: str) -> str | None:
    """入：``phase`` 相位名。出：域槽位名（非域相位为 ``None``）。"""
    for slot, name in DOMAIN_PHASE_NAMES.items():
        if phase == name:
            return slot
    return None


def is_domain_phase(phase: str) -> bool:
    """入：``phase`` 相位名。出：是否为域相位（外部域代理的调起相位）。"""
    return phase in DOMAIN_PHASES


# ---------------------------------------------------------------- 双层词表（S4a-1）

# 外层相位从现役相位表投影；域相位、CLOSE 和 BLOCKED 没有内层。
# 11-19 收归域链：外层 KERNEL 退役（kernel 相位与域相位同为外层直驻成员）。
PRELUDE = "PRELUDE"

# PRELUDE 完成配置、环境和模型基线后直接进入 KERNEL。
# PROFILE 仅保留旧 checkpoint 的恢复词面，不再派发任务。
PRELUDE_INNERS: tuple[str, ...] = (INIT, PREFLIGHT, BASELINE, PROFILE)
# 外层直驻相位：域相位（kernel 与 hyperparam 两个域槽——11-19 收归后两成员）＋
# CLOSE（终态）＋BLOCKED（停车态）——无内层可言
OUTER_ONLY_PHASES: tuple[str, ...] = (
    DOMAIN_QUANT,
    DOMAIN_KERNEL,
    DOMAIN_HYPERPARAM,
    FINAL_BENCH,
    CLOSE,
    BLOCKED,
)
OUTER_PHASES: tuple[str, ...] = (PRELUDE, *OUTER_ONLY_PHASES)

# 相位→分层分解（纯查表、盘面可判定）。S4a-5 迁移 v1 在 state/migration.py
# **冻结一份同款映射**——迁移是盘面历史的改写器，S4b 换内层词表后本活表
# 跟漂、迁移表不动（v1 戳的 run 永远按 v1 语义升格）；两处由 tests/tuner/migration
# 契约钉对账（hotspots 同纪律）。
_PHASE_LAYERS: dict[str, tuple[str, str | None]] = {
    **{name: (PRELUDE, name) for name in PRELUDE_INNERS},
    **{name: (name, None) for name in OUTER_ONLY_PHASES},
}


def outer_of(phase: str) -> str:
    """入：``phase`` 相位名（全名）。出：其外层（PRELUDE／域相位〔含 kernel〕／
    CLOSE／BLOCKED）——词表外名字 :class:`KeyError`（fail-loud，与
    :func:`domain_phase_name` 同纪律：静默降级＝操作者以为接上了）。

    S4a-2 的读面单源：``PhaseState.outer``、事件双键、freeze 分层键全走本表。
    """
    return _PHASE_LAYERS[phase][0]


def inner_of(phase: str) -> str | None:
    """入：``phase`` 相位名（全名）。出：其内层（内层承载相位＝全名即内层
    名；外层直驻相位为 ``None``）。"""
    return _PHASE_LAYERS[phase][1]


# 与旧 Tuner.md（已下线）字母阶段的对应（事件与报告中并列展示，便于对照旧流程）；
# 域相位无旧字母对应（新轴），用 DS/DQ 标记以便事件流一眼可辨
PHASE_LETTERS: dict[str, str] = {
    INIT: "A",
    PREFLIGHT: "B",
    BASELINE: "C+D",
    PROFILE: "E",
    DOMAIN_QUANT: "DQ",
    # DK：kernel 收归域链（原 E′；旧 run 历史里的 E′ 字样由读方按字面解读）
    DOMAIN_KERNEL: "DK",
    DOMAIN_HYPERPARAM: "DH",
    FINAL_BENCH: "FB",
    CLOSE: "Z/Y",
    BLOCKED: "-",
}

# ---------------------------------------------------------------- 迁移表

# v7 S2e（objective 快速通道）：流程阶段均可直进 CLOSE——判据不在表上，在
# tick 头的纯函数（``decision.objective_attained``：user_goal 已声明×生效态
# 累计达标×最新轮已落账）。BLOCKED 不走（停车态归 resume 机制，解除回流程
# 相位后本门自会接管）。表边只管「合法」：未声明 user_goal 的 run 判据恒
# 不成立，这些边零流量。
#
# 域相位族的边（DOMAIN_KERNEL/DOMAIN_SERVING/DOMAIN_QUANT/DOMAIN_HYPERPARAM
# 彼此之间）由 ``_domain_transitions_from_chain()`` 拼入——单源于
# ``phases/domain_chain.yaml``（11-19 收归域链后的可配置面：调整/开关现有
# 槧位改那份文件，不改本字面量）。PRELUDE 主干（INIT→…→PROFILE）与
# CLOSE/BLOCKED 的收口/停车边是结构固定的部分，不随链序变化，留在此处。
TRANSITIONS: dict[str, frozenset[str]] = {
    INIT: frozenset({PREFLIGHT, CLOSE, BLOCKED}),
    PREFLIGHT: frozenset({BASELINE, CLOSE, BLOCKED}),
    # 自环：卡被抢占时换卡重拉。量化在链首：被 --skip-domains 跳过时基线
    # 直接交棒 kernel（11-26 真机跑法）。
    BASELINE: frozenset(
        {DOMAIN_QUANT, DOMAIN_KERNEL, DOMAIN_HYPERPARAM, BASELINE, FINAL_BENCH, CLOSE, BLOCKED}
    ),
    # 仅保留旧 PROFILE checkpoint 的恢复入口；编排器不采集或解析画像。
    PROFILE: frozenset({DOMAIN_QUANT, DOMAIN_KERNEL, CLOSE, BLOCKED}),
    # kernel 相位（11-19 收归域链：链首位成员）：恰一次 result 直接判出
    # close／域接手／reloop（自环＝三闸全开再独立调一次 agent；单元内环
    # 自维护 Best，脊柱不 redeploy/rollback）
    DOMAIN_KERNEL: frozenset(
        {
            DOMAIN_KERNEL,
            DOMAIN_HYPERPARAM,
            FINAL_BENCH,
            CLOSE,
            BLOCKED,
        }
    ),
    # 链首域（量化）：出边覆盖到链上任意后位域——不是"能乱跳"，而是
    # `--skip-domains` 允许跳掉中间槽位（跳 kernel 时下一域就是 hyperparam）；
    # 链序本身仍由 `_domain_next_phase` 单源决定，本表只管"边合法"。
    **_domain_transitions_from_chain(),
    # 优化后基线对比：与 BASELINE 同构，测完进 CLOSE（卡被抢占时自环重试）
    FINAL_BENCH: frozenset({FINAL_BENCH, CLOSE, BLOCKED}),
    CLOSE: frozenset(),  # 终态
    # 解除后回到被阻塞阶段——目标由 blocked_from 决定，故允许回到任意流程阶段
    BLOCKED: frozenset(set(PHASES) - {BLOCKED}),
}


def is_legal_transition(source: str, target: str) -> bool:
    """入：``source`` 当前阶段、``target`` 目标阶段。出：该迁移是否在 ``TRANSITIONS``
    表内（表是唯一权威，表外一律非法）。
    """
    return target in TRANSITIONS.get(source, frozenset())


def _project_transitions() -> dict[str, frozenset[str]]:
    """出：TRANSITIONS 在 (outer, inner) 投影下的外层边表（聚合同外层源）。"""
    projected: dict[str, set[str]] = {}
    for source, targets in TRANSITIONS.items():
        bucket = projected.setdefault(outer_of(source), set())
        bucket.update(outer_of(target) for target in targets)
    return {outer: frozenset(targets) for outer, targets in projected.items()}


# 外层转移表由 TRANSITIONS 投影得到；相位迁移与换轮由现役相位表约束。
OUTER_TRANSITIONS: dict[str, frozenset[str]] = _project_transitions()


# ---------------------------------------------------------------- reason 词汇


class ExitReason:
    """阶段 exit reason（只进 phase_history；停止类才镜像为 stop_reason）。"""

    # INIT / PREFLIGHT
    INTENT_READY = "intent_ready"
    ENV_READY = "env_ready"
    EXTERNAL_DELIVERABLE_OK = "external_deliverable_ok"
    # BASELINE / PROFILE / FINAL_BENCH
    BASELINE_READY = "baseline_ready"
    FINAL_BENCH_READY = "final_bench_ready"
    PROFILE_RETIRED = "profile_retired"
    PREEMPTED_RETRY = "preempted_retry"
    PROFILE_READY = "profile_ready"
    RECOLLECT = "recollect"
    DOMAIN_HANDOFF = "domain_handoff"
    # 域轮毕、链内还有下一域 → switch_domain（前向不回跳，链序 kernel→hyperparam）
    SWITCH_DOMAIN = "switch_domain"
    # 域链毕、三闸开着（预算够/衰减门槛值/轮数未顶）→ reloop_self＝宏周期
    # reloop（macro_cycle+1、回 kernel 相位入口重画像、prior_state 带回）
    RELOOP_SELF = "reloop_self"
    KEEP_CONTINUE = "keep_continue"
    # 终止类（镜像为 stop_reason）
    STOP_GOAL_REACHED = "stop_goal_reached"
    TARGET_REACHED = "target_reached"
    STOP_NO_GAIN = "stop_no_gain"
    STOP_EXHAUSTED = "stop_exhausted"
    STOP_MAX_ROUNDS = "stop_max_rounds"
    STOP_ROUND_QUOTA = "stop_round_budget_fulfilled"
    STOP_ROUND_SHORTFALL = "stop_round_budget_unfulfilled"
    STOP_BUDGET = "stop_budget"
    # 链走尽、末域交 completed：活干完了，不是「没料可挖」（11-25 裁 D6）
    STOP_CHAIN_COMPLETED = "stop_chain_completed"
    CLOSE_WITH_ERROR = "close_with_error"


STOP_REASONS: frozenset[str] = frozenset(
    {
        ExitReason.STOP_GOAL_REACHED,
        ExitReason.TARGET_REACHED,
        ExitReason.STOP_NO_GAIN,
        ExitReason.STOP_EXHAUSTED,
        ExitReason.STOP_MAX_ROUNDS,
        ExitReason.STOP_ROUND_QUOTA,
        ExitReason.STOP_ROUND_SHORTFALL,
        ExitReason.STOP_BUDGET,
        ExitReason.STOP_CHAIN_COMPLETED,
        ExitReason.FINAL_BENCH_READY,
        ExitReason.CLOSE_WITH_ERROR,
    }
)

# 成功 / 正常终止 / 中止 / 失败——供报表与 outcome 判定
SUCCESS_STOP_REASONS: frozenset[str] = frozenset(
    {ExitReason.STOP_GOAL_REACHED, ExitReason.TARGET_REACHED}
)
NORMAL_STOP_REASONS: frozenset[str] = frozenset(
    {
        ExitReason.STOP_NO_GAIN,
        ExitReason.STOP_EXHAUSTED,
        ExitReason.STOP_MAX_ROUNDS,
        ExitReason.STOP_ROUND_QUOTA,
        ExitReason.STOP_ROUND_SHORTFALL,
        ExitReason.STOP_BUDGET,
        ExitReason.STOP_CHAIN_COMPLETED,
        ExitReason.FINAL_BENCH_READY,
    }
)


def is_stop_reason(reason: str) -> bool:
    """该 exit reason 是否应镜像为 run 级 stop_reason。

    入：``reason`` 阶段退出原因。出：是否属停止类——只有停止类才写入
    ``run.stop_reason``，避免"算子阶段提前退出"被误读为"整个任务失败"。
    """
    return reason in STOP_REASONS


BLOCKED_REASONS: frozenset[str] = frozenset(
    {
        "BLOCKED_MISSING_INPUT",
        "BLOCKED_ENV",
        "BLOCKED_SERVICE_PREEMPTED",
        "BLOCKED_PROFILE",
        "BLOCKED_PROFILE_PLAN",
        "BLOCKED_ROUND_ARTIFACT",
        "BLOCKED_RECONCILE",
        "BLOCKED_KERNEL_NEEDS_INPUT",
        # 注册件在场但不合法（SB2-1 fail-closed 不静默降级）：具名停车、
        # 改好注册件 resume --unblock 解除——静默降级＝把接入意图悄悄扔掉
        "BLOCKED_DOMAIN_REGISTRY",
    }
)

# ---------------------------------------------------------------- 判定结果


@dataclass(frozen=True)
class Decision:
    """阶段出口判定结果。

    ``predicate_inputs`` 是冻结的判定输入，随 evidence 一并落盘——任何一次迁移
    都能脱离运行时离线复算（``tuner replay``）。
    """

    target: str
    reason: str
    gate_results: dict[str, bool] = field(default_factory=dict)
    predicate_inputs: dict[str, Any] = field(default_factory=dict)
    blocked_reason: str | None = None
    detail: str = ""

    def as_event_payload(self, source: str) -> dict[str, Any]:
        """入：``source`` 迁移前的阶段。出：``phase_decision`` 事件的 payload
        （含 ``predicate_inputs``——这是 ``tuner replay`` 离线复算的来源）。

        S4a-6 双键：``outer``/``inner`` 描述**迁入后**的相位（与
        :class:`PhaseState` 快照、history 条目三面同约定）；旧 ``from``/``to``
        保留，旧事件条目不重写、读方按缺席兼容。
        """
        payload: dict[str, Any] = {
            "from": source,
            "to": self.target,
            "outer": outer_of(self.target),
            "inner": inner_of(self.target),
            "reason": self.reason,
            "gate_results": self.gate_results,
            "predicate_inputs": self.predicate_inputs,
        }
        if self.blocked_reason:
            payload["blocked_reason"] = self.blocked_reason
        if self.detail:
            payload["detail"] = self.detail
        return payload


@dataclass
class PhaseState:
    """run 的阶段游标与历史（持久化在 state/phase.json 与 SQLite）。"""

    phase: str = INIT
    round_no: int = 1
    entered_at: str = ""
    history: list[dict[str, Any]] = field(default_factory=list)
    # BLOCKED 时记录来源阶段与缺失项，解除后据此回到待决任务
    blocked_from: str | None = None
    blocked_reason: str | None = None
    blocked_detail: dict[str, Any] = field(default_factory=dict)
    stop_reason: str | None = None
    # 宏周期号（SB2 域相位化）：PRELUDE→kernel→域链走完算
    # 一个宏周期；reloop_self 时 +1、回 kernel 相位起步重归因。老 run 无此
    # 字段＝0，零行为变化（无域注册时永不递增）。
    macro_cycle: int = 0
    # 外层槽位轮：外层轮号＝槽位调用数——进域（含 kernel）／换域／
    # reloop 回 kernel 各计一次；单元内部边（宏循环与换候选）不计
    # 外层轮（候选弧账本由 ``round_no`` 承载、驱动 round-N/ 盘面与内闸）。
    # 首入链＝第 1 轮（初值即首次槽位调用）。槽位级外闸读本值；老 run
    # 无此字段＝1，零行为变化。
    slot_round: int = 1

    # ------------------------------------------------------------ S4a-2 双字段

    @property
    def outer(self) -> str:
        """出：当前相位的外层（``phase`` 全名仍是唯一存储位，本属性与
        :attr:`inner` 是其分层投影——派生兼容读写，判定面读分层走这里）。"""
        return _PHASE_LAYERS[self.phase][0]

    @property
    def inner(self) -> str | None:
        """出：当前相位的内层（外层直驻相位为 ``None``）。"""
        return _PHASE_LAYERS[self.phase][1]

    def to_dict(self) -> dict[str, Any]:
        """入：无。出：可序列化字典（落盘为 ``state/phase.json``）。

        S4a-5 双层：``outer``/``inner`` 与旧 ``phase`` 并存（旧键保留——读方
        旧代码照用，迁移 v1 给存量 run 补齐同款双键）。
        """
        return {
            "phase": self.phase,
            "outer": self.outer,
            "inner": self.inner,
            "round_no": self.round_no,
            "slot_round": self.slot_round,
            "entered_at": self.entered_at,
            "history": self.history,
            "blocked_from": self.blocked_from,
            "blocked_reason": self.blocked_reason,
            "blocked_detail": self.blocked_detail,
            "stop_reason": self.stop_reason,
            "macro_cycle": self.macro_cycle,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PhaseState:
        """入：``data`` :meth:`to_dict` 的产物（字段缺失时取默认）。
        出：:class:`PhaseState` 实例——恢复时据此重建阶段游标。

        ``phase`` 缺席时按双键直读重建（全名＝内层名或外层名——写侧恒写
        ``phase``，本分支是 belts-and-braces 的前向兼容面）。
        """
        phase = data.get("phase")
        if not isinstance(phase, str) or not phase:
            phase = data.get("inner") or data.get("outer") or INIT
        return cls(
            phase=phase,
            round_no=int(data.get("round_no", 1)),
            slot_round=int(data.get("slot_round", 1) or 1),
            entered_at=data.get("entered_at", ""),
            history=list(data.get("history", [])),
            blocked_from=data.get("blocked_from"),
            blocked_reason=data.get("blocked_reason"),
            blocked_detail=dict(data.get("blocked_detail", {})),
            stop_reason=data.get("stop_reason"),
            macro_cycle=int(data.get("macro_cycle", 0) or 0),
        )
