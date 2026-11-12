"""阶段定义、迁移表与判定结果的数据结构。

**迁移表**（``TRANSITIONS``）声明每个阶段的合法后继，是迁移合法性的唯一依据。
``advance()`` 只接受表内的目标，表外一律拒绝——非法迁移因此在结构上不会发生。
此处防的是代码缺陷，AI 侧没有调用该方法的通道。

**阶段用字符串常量**而非枚举：阶段名需写入事件流与 JSON 产物，字符串更直接。
``PHASE_LETTERS`` 记录与旧 Tuner.md（双轨期提示词，已随工具瘦身下线）字母阶段
（A/B/C…）的对应，便于对照旧流程。

**BLOCKED 是停车状态**而非流程阶段：进入时记录来源阶段与缺失项，解除后回到原阶段
的待决任务，不从头开始。

**两套退出原因**：阶段退出原因（``ExitReason``）只写入阶段历史；其中停止类（目标
达成、无进展、候选耗尽、轮数上限等）才镜像为 run 级 ``stop_reason``——避免
"算子调优阶段提前退出"被误读为"整个任务失败"。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "BLOCKED_REASONS",
    "DOMAIN_PHASE_NAMES",
    "DOMAIN_PHASES",
    "DOMAIN_QUANT",
    "DOMAIN_SERVING",
    "PHASES",
    "PHASE_LETTERS",
    "STOP_REASONS",
    "TRANSITIONS",
    "Decision",
    "ExitReason",
    "PhaseState",
    "domain_phase_name",
    "domain_slot_of",
    "is_domain_phase",
    "is_legal_transition",
    "is_stop_reason",
]

# ---------------------------------------------------------------- 阶段常量

INIT = "INIT"
PREFLIGHT = "PREFLIGHT"
BASELINE = "BASELINE"
PROFILE = "PROFILE"
ATTRIBUTION = "ATTRIBUTION"
OPERATOR_TUNING = "OPERATOR_TUNING"
REDEPLOY = "REDEPLOY"
E2E_VALIDATE = "E2E_VALIDATE"
DECIDE = "DECIDE"
ROLLBACK = "ROLLBACK"
# 域相位（SB2 域相位化三裁①：每个外部接入 agent＝顶层相位机的独立成员）。
# KERNEL 保持内部形态（三裁③裁 B：现役 INIT→…→DECIDE 弧即 KERNEL＋PRELUDE
# 的内部脊柱弧，不槽位化、零改动）；外部插件只增新相位。SWEEP 不建（裁 A）。
# 无插件注册＝这些相位零流量＝老 run 逐字节同行为（退化形 PRELUDE→KERNEL）。
DOMAIN_SERVING = "DOMAIN_SERVING"
DOMAIN_QUANT = "DOMAIN_QUANT"
CLOSE = "CLOSE"
BLOCKED = "BLOCKED"

PHASES: tuple[str, ...] = (
    INIT,
    PREFLIGHT,
    BASELINE,
    PROFILE,
    ATTRIBUTION,
    OPERATOR_TUNING,
    REDEPLOY,
    E2E_VALIDATE,
    DECIDE,
    ROLLBACK,
    DOMAIN_SERVING,
    DOMAIN_QUANT,
    CLOSE,
    BLOCKED,
)

# v1 链位开放的槽位→相位映射（用户三裁②链「PRELUDE→KERNEL/SERVING/QUANT」
# 按序缺省调）。framework 槽位在域槽位词表内、链位未开（注册它会被注册件
# 校验具名拒绝）；开链位须用户点名。注册清单装载面（domains.registry）按
# 本映射解析链序——两处词表由契约测试对账。
DOMAIN_PHASE_NAMES: dict[str, str] = {
    "serving": DOMAIN_SERVING,
    "quant": DOMAIN_QUANT,
}
DOMAIN_PHASES: tuple[str, ...] = tuple(DOMAIN_PHASE_NAMES.values())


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


# 与旧 Tuner.md（已下线）字母阶段的对应（事件与报告中并列展示，便于对照旧流程）；
# 域相位无旧字母对应（新轴），用 DS/DQ 标记以便事件流一眼可辨
PHASE_LETTERS: dict[str, str] = {
    INIT: "A",
    PREFLIGHT: "B",
    BASELINE: "C+D",
    PROFILE: "E",
    ATTRIBUTION: "F/F0+G",
    OPERATOR_TUNING: "H/I-L/L0",
    REDEPLOY: "O",
    E2E_VALIDATE: "Q/Q0",
    DECIDE: "R",
    ROLLBACK: "O 回滚",
    DOMAIN_SERVING: "DS",
    DOMAIN_QUANT: "DQ",
    CLOSE: "Z/Y",
    BLOCKED: "-",
}

# ---------------------------------------------------------------- 迁移表

# v7 S2e（objective 快速通道）：除 DECIDE 外的流程阶段均可直进 CLOSE——判据
# 不在表上，在 tick 头的纯函数（``decision.objective_attained``：user_goal 已
# 声明×生效态累计达标×最新轮已落账）。DECIDE 不走此门：轮边界判卷自有权
# （stop_goal_reached 词汇与判定面绑定）；BLOCKED 也不走（停车态归 resume
# 机制，解除回流程相位后本门自会接管）。表边只管「合法」：未声明 user_goal
# 的 run 判据恒不成立，这些边零流量。
TRANSITIONS: dict[str, frozenset[str]] = {
    INIT: frozenset({PREFLIGHT, CLOSE, BLOCKED}),
    # 旁路：用户已有 ascend_pt 交付件时直接进归因（无基线与同口径复验能力）
    PREFLIGHT: frozenset({BASELINE, ATTRIBUTION, CLOSE, BLOCKED}),
    # 自环：卡被抢占时换卡重拉
    BASELINE: frozenset({PROFILE, BASELINE, CLOSE, BLOCKED}),
    # 自环：交付件缺失时同口径重采
    PROFILE: frozenset({ATTRIBUTION, PROFILE, CLOSE, BLOCKED}),
    # 自环：候选 blocked 转次候选；CLOSE：非算子瓶颈；DECIDE：候选池耗尽；
    # DOMAIN_*：非算子瓶颈且有域注册在场（域接手谓词改路由，表边只管合法）
    ATTRIBUTION: frozenset(
        {OPERATOR_TUNING, ATTRIBUTION, DECIDE, DOMAIN_SERVING, DOMAIN_QUANT, CLOSE, BLOCKED}
    ),
    # 回 ATTRIBUTION：未达回灌门槛换候选（不经 E2E）
    OPERATOR_TUNING: frozenset({REDEPLOY, ATTRIBUTION, CLOSE, BLOCKED}),
    REDEPLOY: frozenset({E2E_VALIDATE, ROLLBACK, CLOSE, BLOCKED}),
    E2E_VALIDATE: frozenset({DECIDE, CLOSE, BLOCKED}),
    # 回 PROFILE：verdict=continue 开下一轮（热点分布已变，重新采集）；
    # DOMAIN_*：kernel 弧收口类 close（候选耗尽/无增益）且有域注册在场——
    # 宏周期链续走下一相位（域接手谓词改路由；目标达标/预算尽/轮数上限
    # 三类硬门 close 不接手——预算门高于任何建议）
    DECIDE: frozenset({PROFILE, ROLLBACK, DOMAIN_SERVING, DOMAIN_QUANT, CLOSE, BLOCKED}),
    ROLLBACK: frozenset({DECIDE, CLOSE, BLOCKED}),
    # 域相位：switch_domain→链内下一域（链序 serving→quant，前向不回跳）；
    # reloop_self→PROFILE＝宏周期 reloop（macro_cycle+1、周期起步重归因）；
    # CLOSE＝accept_exit（终审过 pair＋golden＋达标）或域链尽三闸关门
    DOMAIN_SERVING: frozenset({DOMAIN_QUANT, PROFILE, CLOSE, BLOCKED}),
    # 链末域：reloop 回 kernel 或收口
    DOMAIN_QUANT: frozenset({PROFILE, CLOSE, BLOCKED}),
    CLOSE: frozenset(),  # 终态
    # 解除后回到被阻塞阶段——目标由 blocked_from 决定，故允许回到任意流程阶段
    BLOCKED: frozenset(set(PHASES) - {BLOCKED}),
}


def is_legal_transition(source: str, target: str) -> bool:
    """入：``source`` 当前阶段、``target`` 目标阶段。出：该迁移是否在 ``TRANSITIONS``
    表内（表是唯一权威，表外一律非法）。
    """
    return target in TRANSITIONS.get(source, frozenset())


# ---------------------------------------------------------------- reason 词汇


class ExitReason:
    """阶段 exit reason（只进 phase_history；停止类才镜像为 stop_reason）。"""

    # INIT / PREFLIGHT
    INTENT_READY = "intent_ready"
    ENV_READY = "env_ready"
    EXTERNAL_DELIVERABLE_OK = "external_deliverable_ok"
    # BASELINE / PROFILE
    BASELINE_READY = "baseline_ready"
    PREEMPTED_RETRY = "preempted_retry"
    PROFILE_READY = "profile_ready"
    RECOLLECT = "recollect"
    # ATTRIBUTION
    CANDIDATE_SELECTED = "candidate_selected"
    NEXT_CANDIDATE = "next_candidate"
    NON_OPERATOR = "non_operator"
    CANDIDATES_EXHAUSTED = "candidates_exhausted"
    # OPERATOR_TUNING
    ACCEPT = "accept"
    REJECT_BELOW_THRESHOLD = "reject_below_threshold"
    REJECT_ENV_OR_BUILD = "reject_env_or_build"
    # critic 否决是独立于收益门槛的另一种拒（OT-8），与 op_machine 的
    # OpReason.REJECT_CRITIC 同名——两种拒的处置不同：不达标换候选，否决记档案
    REJECT_CRITIC = "reject_critic"
    # 净收益 ≤ 0 收口的正负号路由（10-30 复装，skill L0 不变式：净≤0 不合入
    # 不回灌、转次候选）。不是 OT-7 还魂——10-29 裁撤的是收益**大小区间**门槛，
    # 此处只判正负号；与 op_machine 的 OpReason.REJECT_DECLARED_NEGATIVE 不同
    # 层：那个是 agent 诚实申报负结果（declared_negative=true，11-06 分家后
    # ⑥e 唯一触发）的出口，这个是收口形态写错（终稿忘写申报、converged=true
    # 而净≤0）时的机器防线，处置同为转次候选
    REJECT_NON_POSITIVE = "reject_non_positive"
    # 判弃即收口（B①，本批）：子状态机 REJECT 终态（⑥e 如实申报负收益或轮次
    # 耗尽判弃候选）×调优结论 schema 全过 → 相位不再等 converged=true，转次
    # 候选。与 OpReason.REJECT_DECLARED_NEGATIVE 同名透传、两级各记各的账：
    # 子级 op_decision 记候选判弃，相位级 phase_history 记轮次收口。补的是 ⑥e
    # 的死锁夹角——出口曾把同一个 converged=false 读成「仍在迭代」，判弃后
    # 相位永不出（27B round-1 停泊：三发调起烧满退人工）
    REJECT_DECLARED_NEGATIVE = "reject_declared_negative"
    # ① 保底回桌（10-30 拍板）：redirect 链走到头＝非终审性死因（critic 打回
    # 重审而非实质否决），而历史轮有实测达标记录的候选不烧——恢复达标版上树、
    # 标「曾达标待裁」送 E2E 复测终审。判真自然入合入轨道；判伪由 DECIDE→
    # ROLLBACK 后处理正式毙（REJECT_E2E_FINAL）。与 ACCEPT 同路进 REDEPLOY
    # 但不共用 reason：这条 E2E 的语义是「裁决」而非「验收」，档案要分得清
    ESCORT_FINAL_REVIEW = "escort_final_review"
    # ① 的判伪终局：E2E 复测否决（verdict directive=rollback）——曾达标候选
    # 正式毙，落 rejected_ops 档案（AT-4 禁令据此禁复活）。不进 carry 触发
    # 元组：候选早已移出活池（qualified_pending_review），结转没有对象
    REJECT_E2E_FINAL = "reject_e2e_final"
    # 域相位（SB2 契约 §3 控制面四动的相位级落点）：
    # kernel 弧收口类 close（候选耗尽/无增益/非算子瓶颈）且注册域未走完 →
    # 宏周期链续走第一未访域相位（domain_handoff）
    DOMAIN_HANDOFF = "domain_handoff"
    # 域轮毕、链内还有下一域 → switch_domain（前向不回跳，链序 serving→quant）
    SWITCH_DOMAIN = "switch_domain"
    # 域链毕、三闸开着（预算够/衰减门槛值/轮数未顶）→ reloop_self＝宏周期
    # reloop（macro_cycle+1、回 PROFILE 周期起步重归因、prior_state 带回）
    RELOOP_SELF = "reloop_self"
    # （accept_exit 不立新词：Best 过 pair＋golden＋达标 → CLOSE，reason 骑
    # TARGET_REACHED 既有词——达标词汇与判定面绑定，不因域相位分叉）
    # REDEPLOY / E2E / DECIDE / ROLLBACK
    EFFECTIVE_VERIFIED = "effective_verified"
    VERIFY_FAILED = "verify_failed"
    MEASURED = "measured"
    KEEP_CONTINUE = "keep_continue"
    ROLLBACK_CONTINUE = "rollback_continue"
    ROLLED_BACK = "rolled_back"
    ROLLBACK_FAILED = "rollback_failed"
    # 终止类（镜像为 stop_reason）
    STOP_GOAL_REACHED = "stop_goal_reached"
    # objective 快速通道（v7 S2e）：tick 级纯函数判 user_goal 达标→中间相位
    # 直进 CLOSE。与 STOP_GOAL_REACHED 同义不同路——那个词绑定 DECIDE 判卷面
    # （轮边界判定），这个词绑定快速通道面（tick 头直切）；分开的价值在真机
    # 可观测：收口 reason 落哪个词，即走的是哪条路。终局四因（设计档 §4.5）
    # 的达标词，S4 轴包装后成为 CLOSE 的正式判读词表
    TARGET_REACHED = "target_reached"
    STOP_NO_GAIN = "stop_no_gain"
    STOP_EXHAUSTED = "stop_exhausted"
    STOP_MAX_ROUNDS = "stop_max_rounds"
    STOP_BUDGET = "stop_budget"
    CLOSE_NON_OPERATOR = "close_non_operator"
    STOP_OPERATOR_ABORT = "stop_operator_abort"
    CLOSE_WITH_ERROR = "close_with_error"


STOP_REASONS: frozenset[str] = frozenset(
    {
        ExitReason.STOP_GOAL_REACHED,
        ExitReason.TARGET_REACHED,
        ExitReason.STOP_NO_GAIN,
        ExitReason.STOP_EXHAUSTED,
        ExitReason.STOP_MAX_ROUNDS,
        ExitReason.STOP_BUDGET,
        ExitReason.CLOSE_NON_OPERATOR,
        ExitReason.STOP_OPERATOR_ABORT,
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
        ExitReason.STOP_BUDGET,
        ExitReason.CLOSE_NON_OPERATOR,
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
        "BLOCKED_CANDIDATE_SOURCE",
        "BLOCKED_APPROVAL",
        "BLOCKED_MEASUREMENT_MISMATCH",
        "BLOCKED_PROJECTION_PARAMS_MISSING",
        "BLOCKED_ROUND_ARTIFACT",
        "BLOCKED_ROLLBACK_FAILED",
        "BLOCKED_RECONCILE",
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
        """
        payload: dict[str, Any] = {
            "from": source,
            "to": self.target,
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
    # 宏周期号（SB2 域相位化）：PRELUDE→KERNEL→域链（serving→quant）走完算
    # 一个宏周期；reloop_self 时 +1、回 PROFILE 周期起步重归因。老 run 无此
    # 字段＝0，零行为变化（无域注册时永不递增）。
    macro_cycle: int = 0

    def to_dict(self) -> dict[str, Any]:
        """入：无。出：可序列化字典（落盘为 ``state/phase.json``）。"""
        return {
            "phase": self.phase,
            "round_no": self.round_no,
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
        """
        return cls(
            phase=data.get("phase", INIT),
            round_no=int(data.get("round_no", 1)),
            entered_at=data.get("entered_at", ""),
            history=list(data.get("history", [])),
            blocked_from=data.get("blocked_from"),
            blocked_reason=data.get("blocked_reason"),
            blocked_detail=dict(data.get("blocked_detail", {})),
            stop_reason=data.get("stop_reason"),
            macro_cycle=int(data.get("macro_cycle", 0) or 0),
        )
