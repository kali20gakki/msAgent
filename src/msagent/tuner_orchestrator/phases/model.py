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
    "DOMAIN_HYPERPARAM",
    "DOMAIN_PHASE_NAMES",
    "DOMAIN_PHASES",
    "DOMAIN_QUANT",
    "DOMAIN_SERVING",
    "KERNEL",
    "KERNEL_SLOT_KEY",
    "KERNEL_INNERS",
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
# KERNEL 内层字母轴头三相位：E′ profile 重测 / F 蒸馏 / G 计划派生。
# 旧盘面相位名的读时迁移见 state/migration.py。
E_PRIME_REPROFILE = "E_PRIME_REPROFILE"  # E′ profile 重测（入口＋候选循环两触发）
F_DISTILL = "F_DISTILL"  # F 蒸馏：热点蒸馏为域中立共享先验（hotspots_neutral.json 两档）
G_PLAN = "G_PLAN"  # G 计划派生：从候选档选定调优计划（attribution_plan.json）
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
# HYPERPARAM 链位开放（S4a-7，1112 档 §8.2 修订 v8 原案：槽位集含 HYPERPARAM、
# v1.2 §0.2 域序 SERVING→QUANT→HYPERPARAM→KERNEL 末槽位）。驱动机制（域相位
# 链）SB2 已全 slot 无关，开链位是纯机械面——零执行体（无注册件＝零流量）。
DOMAIN_HYPERPARAM = "DOMAIN_HYPERPARAM"
CLOSE = "CLOSE"
BLOCKED = "BLOCKED"

PHASES: tuple[str, ...] = (
    INIT,
    PREFLIGHT,
    BASELINE,
    PROFILE,
    E_PRIME_REPROFILE,
    F_DISTILL,
    G_PLAN,
    OPERATOR_TUNING,
    REDEPLOY,
    E2E_VALIDATE,
    DECIDE,
    ROLLBACK,
    DOMAIN_SERVING,
    DOMAIN_QUANT,
    DOMAIN_HYPERPARAM,
    CLOSE,
    BLOCKED,
)

# v1 链位开放的槽位→相位映射（用户三裁②链「PRELUDE→KERNEL/SERVING/QUANT」
# 按序缺省调；HYPERPARAM 随 S4a-7 开放）。framework 槽位在域槽位词表内、
# 链位未开（注册它会被注册件校验具名拒绝）；开链位须用户点名。注册清单
# 装载面（domains.registry）按本映射解析链序——两处词表由契约测试对账。
DOMAIN_PHASE_NAMES: dict[str, str] = {
    "serving": DOMAIN_SERVING,
    "quant": DOMAIN_QUANT,
    "hyperparam": DOMAIN_HYPERPARAM,
}
DOMAIN_PHASES: tuple[str, ...] = tuple(DOMAIN_PHASE_NAMES.values())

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

# 外层（KERNEL 槽位化方案 1112 档 §3/§6，开发计划 v8 S4a「轴包装」）：旧 12
# 相位原样降内层、**语义零改**——本块只加「包装」不加判定，advance 仍按全名
# 查 TRANSITIONS。外层四成员（PRELUDE/KERNEL/CLOSE/BLOCKED）＋域槽位相位
# （外层直驻、无内层）；SWEEP **占位不建**（裁 A：v1.2 §0.2 序的末相位出口
# 位，外层表不设边、零执行体——建它须用户点名）。
PRELUDE = "PRELUDE"
KERNEL = "KERNEL"

# PRELUDE 内层（run 级一次：INIT/PREFLIGHT/BASELINE/PROFILE；出口＝profile 完成、
# 原始画像产物在场；此后不再回 PRELUDE）
PRELUDE_INNERS: tuple[str, ...] = (INIT, PREFLIGHT, BASELINE, PROFILE)
# KERNEL 内层（E′ 重测→F 蒸馏→G 派生→OT→RD→EV→DECIDE/RB 候选闭环）
KERNEL_INNERS: tuple[str, ...] = (
    E_PRIME_REPROFILE,
    F_DISTILL,
    G_PLAN,
    OPERATOR_TUNING,
    REDEPLOY,
    E2E_VALIDATE,
    DECIDE,
    ROLLBACK,
)
# 外层直驻相位：域相位（一个槽位＝一个外层成员，11-11 域相位化三裁①）＋
# CLOSE（终态）＋BLOCKED（停车态）——无内层可言
OUTER_ONLY_PHASES: tuple[str, ...] = (
    DOMAIN_SERVING,
    DOMAIN_QUANT,
    DOMAIN_HYPERPARAM,
    CLOSE,
    BLOCKED,
)
OUTER_PHASES: tuple[str, ...] = (PRELUDE, KERNEL, *OUTER_ONLY_PHASES)

# 相位→分层分解（纯查表、盘面可判定）。S4a-5 迁移 v1 在 state/migration.py
# **冻结一份同款映射**——迁移是盘面历史的改写器，S4b 换内层词表后本活表
# 跟漂、迁移表不动（v1 戳的 run 永远按 v1 语义升格）；两处由 tests/migration
# 契约钉对账（hotspots 同纪律）。
_PHASE_LAYERS: dict[str, tuple[str, str | None]] = {
    **{name: (PRELUDE, name) for name in PRELUDE_INNERS},
    **{name: (KERNEL, name) for name in KERNEL_INNERS},
    **{name: (name, None) for name in OUTER_ONLY_PHASES},
}


def outer_of(phase: str) -> str:
    """入：``phase`` 相位名（全名）。出：其外层（PRELUDE／KERNEL／域相位／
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
    # E′/F/G：KERNEL 内层字母轴（E′ 重测／F 蒸馏／G 派生）
    E_PRIME_REPROFILE: "E′",
    F_DISTILL: "F",
    G_PLAN: "G",
    OPERATOR_TUNING: "H/I-L/L0",
    REDEPLOY: "O",
    E2E_VALIDATE: "Q/Q0",
    DECIDE: "R",
    ROLLBACK: "O 回滚",
    DOMAIN_SERVING: "DS",
    DOMAIN_QUANT: "DQ",
    DOMAIN_HYPERPARAM: "DH",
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
    # 旁路：用户已有 ascend_pt 交付件时直接进 KERNEL 蒸馏步（无基线与同口径
    # 复验能力）
    PREFLIGHT: frozenset({BASELINE, F_DISTILL, CLOSE, BLOCKED}),
    # 自环：卡被抢占时换卡重拉
    BASELINE: frozenset({PROFILE, BASELINE, CLOSE, BLOCKED}),
    # 自环：交付件缺失时同口径重采。profile 完成＝PRELUDE 出口→KERNEL E′
    # 入口重测（首入时画像刚完成、门直接放行）
    PROFILE: frozenset({E_PRIME_REPROFILE, PROFILE, CLOSE, BLOCKED}),
    # E′ 重测：入口（前序域/上轮改动在场）＋候选循环（keep 落地热点即变）
    # 两触发；是否/何时重测＝本阶段谓词自决。自环：交付件缺失时同口径重采。
    # impl=agent 占位本相位全程驻留（entry/drive/exit 三件边界面）——外部
    # kernel agent 的恰一次 result 直接判出 close／域接手／reloop，不经
    # F_DISTILL..DECIDE 内层链（单元内环自维护 Best，脊柱不 redeploy/
    # rollback）；impl A 的判定函数从不产出这三个目标，表位仅对 impl=agent
    # 的决策节点开放。
    E_PRIME_REPROFILE: frozenset(
        {
            F_DISTILL,
            E_PRIME_REPROFILE,
            DOMAIN_SERVING,
            DOMAIN_QUANT,
            DOMAIN_HYPERPARAM,
            CLOSE,
            BLOCKED,
        }
    ),
    # F 蒸馏：热点蒸馏为域中立共享先验（tick 头维持钩执行，轻量/全量两档），
    # 出口不设门
    F_DISTILL: frozenset({G_PLAN, CLOSE, BLOCKED}),
    # G 计划派生：自环＝候选 blocked 转次候选；CLOSE＝非算子瓶颈；DECIDE＝
    # 候选池耗尽；DOMAIN_*＝非算子瓶颈且有域注册在场（域接手谓词改路由，
    # 表边只管合法）
    G_PLAN: frozenset(
        {
            OPERATOR_TUNING,
            G_PLAN,
            DECIDE,
            DOMAIN_SERVING,
            DOMAIN_QUANT,
            DOMAIN_HYPERPARAM,
            CLOSE,
            BLOCKED,
        }
    ),
    # 回 F：未达回灌门槛换候选（不经 E2E）
    OPERATOR_TUNING: frozenset({REDEPLOY, F_DISTILL, CLOSE, BLOCKED}),
    REDEPLOY: frozenset({E2E_VALIDATE, ROLLBACK, CLOSE, BLOCKED}),
    E2E_VALIDATE: frozenset({DECIDE, CLOSE, BLOCKED}),
    # 回 E′：verdict=continue 开下一候选弧（热点分布已变，重测后重新归因）；
    # DOMAIN_*：kernel 弧收口类 close（候选耗尽/无增益）且有域注册在场——
    # 宏周期链续走下一相位（目标达标/预算尽/轮数上限三类硬门 close 不接手，
    # 预算门高于任何建议）
    DECIDE: frozenset(
        {E_PRIME_REPROFILE, ROLLBACK, DOMAIN_SERVING, DOMAIN_QUANT, DOMAIN_HYPERPARAM, CLOSE, BLOCKED}
    ),
    ROLLBACK: frozenset({DECIDE, CLOSE, BLOCKED}),
    # 域相位：switch_domain→链内下一域（链序 serving→quant→hyperparam，前向
    # 不回跳）；reloop_self→E′＝宏周期回边（macro_cycle+1，域改动在场、
    # 入口重画像）；CLOSE＝accept_exit 或域链尽三闸关门
    DOMAIN_SERVING: frozenset({DOMAIN_QUANT, DOMAIN_HYPERPARAM, E_PRIME_REPROFILE, CLOSE, BLOCKED}),
    # 链中域：链内还有下一域（hyperparam 未注册时域机不会选它，表边只管合法）
    DOMAIN_QUANT: frozenset({DOMAIN_HYPERPARAM, E_PRIME_REPROFILE, CLOSE, BLOCKED}),
    # 链末域：reloop 回 kernel 重画像或收口
    DOMAIN_HYPERPARAM: frozenset({E_PRIME_REPROFILE, CLOSE, BLOCKED}),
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


# 外层转移表：TRANSITIONS 在 (outer, inner) 投影下的**导出表**——逐边把
# source/target 投影到外层后聚合。合法性权威仍是上面的 TRANSITIONS（advance
# 按全名查表）；本表是外层视角的声明面，外层机（决策节点／KernelSlot）从
# 这里读边。由代码导出＝导出表性质结构性成立（tests 另以独立重算钉对账）。
#
# 跨外层边清单：
# * PRELUDE→KERNEL 前进：PROFILE→E_PRIME_REPROFILE（profile_ready）／
#   PREFLIGHT→F_DISTILL（ascend_pt 旁路）——均不换轮；
# * KERNEL 内层换轮边（不跨外层）：DECIDE→E_PRIME_REPROFILE（keep_continue，
#   候选弧 +1）／OPERATOR_TUNING→F_DISTILL（换候选，候选弧 +1）；
# * 域相位→KERNEL：reloop_self（宏周期 +1、入口重画像）＋G_PLAN/DECIDE→
#   DOMAIN_*（域接手，前进）；
# * 任意→CLOSE／任意→BLOCKED：收口／停车。无回 PRELUDE 边。
OUTER_TRANSITIONS: dict[str, frozenset[str]] = _project_transitions()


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
    # F_DISTILL（蒸馏出口）
    DISTILLED = "distilled"
    # G_PLAN（计划派生出口）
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
    # reloop（macro_cycle+1、回 E′ 入口重画像、prior_state 带回）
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
    # 宏周期号（SB2 域相位化）：PRELUDE→KERNEL→域链（serving→quant）走完算
    # 一个宏周期；reloop_self 时 +1、回 PROFILE 周期起步重归因。老 run 无此
    # 字段＝0，零行为变化（无域注册时永不递增）。
    macro_cycle: int = 0
    # 外层槽位轮（KERNEL 槽位化）：外层轮号＝槽位调用数——进域／换域／
    # reloop 回 kernel 各计一次；KERNEL 内部候选弧边（宏循环与换候选）不计
    # 外层轮（候选弧账本由 ``round_no`` 承载、驱动 round-N/ 盘面与内闸）。
    # 首入 KERNEL＝第 1 轮（初值即首次槽位调用）。槽位级外闸读本值；老 run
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
