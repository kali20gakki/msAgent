"""域弧子状态机（DOMAIN_SERVING/DOMAIN_QUANT/DOMAIN_HYPERPARAM 相位内的推进器）。

**定位**：顶层阶段机答「现在在哪个域相位」，本件答「这个域轮推进到哪一步」。
子状态常量＋迁移表**唯一权威**＋纯函数判定层＋单点冻结。协调器单写子状态
（``state/domain-r{N}.json``——每域轮占独立顶层轮号〔``rolls_round``〕故按轮
键控），每 tick 经 :func:`decide_next_domain_state` 推进，迁移经
``domain_decision`` 事件落盘（离线可复算）。

一个域轮的生命周期（子状态＝契约验账七步的机器面）：

* ``DOMAIN_YIELD`` — 让渡（发车序列第一步：停自家 serve，把卡与端口交给
  租借期内的 agent——所有 agent 均为租借型，轮初始恒从本态起）；
* ``DOMAIN_SPAWN`` — 发车（派 ``domain.spawn``；发车闸关＝收口保终报）；
* ``DOMAIN_COLLECT`` — 收账（有界轮询派 ``domain.collect``；still_running
  停留下 tick；失败形态〔验账拒/无卷退出/租约到期〕按进程纪律重试一次，
  再败＝域轮负）；
* ``DOMAIN_APPLY`` — 提案落面（config 类＝:func:`apply_proposal_to_resolved`
  合成派生 resolved 起 ``service.start``〔reuse_running=False〕；files 类＝
  v1 边界记账跳过——重建环接线前不落真实现）；
* ``DOMAIN_MEASURE`` — 同口径 pair（复用 ``bench.perf``/``bench.aggregate``/
  ``bench.golden``/``report.golden_compare``；scope＝轮号＋``measure_tag``＝
  提案 id——一轮多提案的测量件互不串，聚合/比对同 tag 取件）；
* ``DOMAIN_ADJUDICATE`` — 程序化 KEEP/REJECT（§3 ⑤：噪声带/同口径/golden
  纪律原样适用，CLAUDE.md §2 判定弧的域对应物）＋ claims/measurements 两列
  分记进 verdict ＋ 复原（serve 回到采纳面——机器离开域轮时 serve 态与账本
  一致，不把未采纳的试验配置留给下一相位当基线测）；
* ``DOMAIN_CONTROL`` — 终态（不派任务）：四动**脊柱自判**（五裁①）＋
  三闸 → 相位出口（:func:`control_decision` 产顶层 ``Decision``）。

**逐支测语义**（契约 §2 proposals 段「每支＝独立可测变更单元」）：每支提案
**独立对轮基线**测（不叠加——叠加会让 claims/measurements 两列的参照系漂移：
brief 把 ``expected_effect`` 参照系钉死在 ``baseline_reference``，脊柱的实测
列必须同参照系才可比对）；全部测完后采纳**实测最优的 keeper**。v1 不组合
（开放点二）：有交互的提案按声明顺序 greedy 逐支测、不测组合，交互性由
代理在 ``conditions`` 里声明。

**预算账本**（契约 §3 四层，纯函数面在下方）：总量 ``budget_minutes`` 全弧
共享 → 先行扣除两项保留（收尾窗＋终审测量价——域轮永远碰不到）→ 轮租约
``min(可支配余量, 域类型上限)`` → 发车闸 ``min_run_window``（可支配余量不足
最小可跑窗＝不发车、收口保终报）。**预算门高于任何推进**——预算尽即收口
（四动脊柱自判：五裁①）。

**v1 边界（呈报面，可否决）**：

1. files 类提案 apply 不落（记录跳过带具名 reason；真实现候重建环接线段）；
2. needs_input 的补料重调不自动兑现（``status_detail`` 记档进 verdict，
   终局仍照走链推进/三闸——开放点八）；
3. 让渡/收回序列全实现，真机验证归验证窗（仓内参考实现是确定性桩，
   不跑真实验）；
4. 无增益连胜 streak（连败 N 才收敛）不做——v1 单周期不过衰减门槛即收口
   （契约 §3 参考面「耐噪差异真机后可调」）；
5. 延迟轴回归判读只认 ttft/tpot/itl 三键（perf_summary 的 latency 面），
   未知轴记 unmeasured 不拦人。

**⑧ 接线契约**（协调器/谓词/规划器按此接线，本件不导执行器）：

* 派发表——YIELD: ``service.stop``；SPAWN: ``domain.spawn``；COLLECT:
  ``domain.collect``（带 ``side_effects``）；APPLY: ``service.start``
  （params 带 ``domain_apply`` 标记＋提案 id）；MEASURE: ``bench.perf``×
  N＋``bench.aggregate``＋``bench.golden``＋``report.golden_compare``（scope=
  轮号、measure_tag=提案 id）；ADJUDICATE: 复原 ``service.start``（params 带
  ``domain_restore`` 标记）；
* 迁移应用面（协调器单写 state 文件）——COLLECT→APPLY/CONTROL：抄
  result 的 status＋路径制装载出的提案账（proposal_ids/kinds/坏支拒收账）
  进 state；APPLY→MEASURE：记 ``last_started_proposal_id``；MEASURE→ADJUDICATE：
  判定 detail 里的 verdict_row 追加进 ``verdict_rows``；ADJUDICATE→APPLY：
  ``proposal_cursor`` 前移；ADJUDICATE/CONTROL：写
  ``domains/<slot>/cM-rN/domain_verdict.json``（v1.2 双锚两列＋三列对照）；
* 出相位——谓词层见子状态＝DOMAIN_CONTROL 即调 :func:`control_decision`
  （四动**脊柱自判**——五裁①：不消费插件建议，按产物状态/预算门/链位走）。

**纪律**：纯函数层不导执行器（成环）；常量复写同值
（``LATENCY_AXES`` 对 benchmark 的延迟键——两侧必须同值，改需同改）；
「尚未完成」（返回 None 停留）与「完成后不合格」（判负走 CONTROL）必须
可区分。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tuner.domains.result import load_result_proposals
from tuner.phases import model as pm
from tuner.state.decision import decaying_keep_threshold_pct

__all__ = [
    "CHAIN_ADVANCING_OUTCOMES",
    "CLOSING_RESERVE_SEC",
    "DOMAIN_ADJUDICATE",
    "DOMAIN_APPLY",
    "DOMAIN_COLLECT",
    "DOMAIN_CONTROL",
    "DOMAIN_MEASURE",
    "DOMAIN_SPAWN",
    "DOMAIN_STATES",
    "DOMAIN_TRANSITIONS",
    "DOMAIN_YIELD",
    "DomainDecision",
    "DomainReason",
    "MAX_DOMAIN_SPAWN_ATTEMPTS",
    "MEASUREMENT_ROUND_SEC",
    "ROUND_OUTCOME_BY_REASON",
    "ROUND_OUTCOMES",
    "adjudicate_proposal",
    "apply_proposal_to_resolved",
    "best_keeper_id",
    "control_decision",
    "decide_next_domain_state",
    "disposable_budget_s",
    "freeze_domain_inputs",
    "is_legal_domain_transition",
    "lease_window_for",
    "merge_serving_flags",
    "ordered_proposals",
    "reloop_gates",
    "delta_pct",
]

# ---------------------------------------------------------------- 子状态

DOMAIN_YIELD = "DOMAIN_YIELD"
DOMAIN_SPAWN = "DOMAIN_SPAWN"
DOMAIN_COLLECT = "DOMAIN_COLLECT"
DOMAIN_APPLY = "DOMAIN_APPLY"
DOMAIN_MEASURE = "DOMAIN_MEASURE"
DOMAIN_ADJUDICATE = "DOMAIN_ADJUDICATE"
DOMAIN_CONTROL = "DOMAIN_CONTROL"

DOMAIN_STATES = frozenset(
    {
        DOMAIN_YIELD,
        DOMAIN_SPAWN,
        DOMAIN_COLLECT,
        DOMAIN_APPLY,
        DOMAIN_MEASURE,
        DOMAIN_ADJUDICATE,
        DOMAIN_CONTROL,
    }
)

# 迁移表唯一权威：穷举即全覆盖——「忘了声明某条边」会在用例变红而不是
# 静默放行。APPLY 自环＝files 类跳支（游标前移、状态不动）；ADJUDICATE→
# APPLY＝下一支提案；CONTROL 终态零出边。
DOMAIN_TRANSITIONS: dict[str, frozenset[str]] = {
    DOMAIN_YIELD: frozenset({DOMAIN_SPAWN, DOMAIN_CONTROL}),
    DOMAIN_SPAWN: frozenset({DOMAIN_COLLECT, DOMAIN_CONTROL}),
    DOMAIN_COLLECT: frozenset({DOMAIN_SPAWN, DOMAIN_APPLY, DOMAIN_CONTROL}),
    DOMAIN_APPLY: frozenset({DOMAIN_MEASURE, DOMAIN_APPLY, DOMAIN_CONTROL}),
    DOMAIN_MEASURE: frozenset({DOMAIN_ADJUDICATE}),
    DOMAIN_ADJUDICATE: frozenset({DOMAIN_APPLY, DOMAIN_CONTROL}),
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
    "needs_input",  # 要补料（RESULT_NEEDS_INPUT——status_detail 记档）
    "failed",  # 重试尽＝域轮负（ROUND_FAILED——⑥e 域对应物）
    "yield_failed",  # 让渡失败（现场问题→BLOCKED）
    "spawn_busy_refused",  # 卡面未清零（现场问题→BLOCKED）
)

# 链推进可发生的终局（换域的合法前置——failed 也推进：链上其他域不该被
# 一个坏插件扣住整条链；现场类终局走 BLOCKED 不在列）
CHAIN_ADVANCING_OUTCOMES = frozenset(
    {"delivered", "no_proposals", "exhausted", "needs_input", "failed"}
)

# 现场类终局：失败原因在机器现场（serve 停不掉／卡面未清零），不在本轮工作
# 内容里。它们是唯一承诺「修好现场后 resume --unblock 续走」的出口，故
# unblock 时须把域轮退回发车前重试（Coordinator._reset_site_blocked_domain_
# round）——判定面与重置面读同一份词表，分成两处手抄必漂移。
SITE_BLOCKED_OUTCOMES = frozenset({"yield_failed", "spawn_busy_refused"})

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
    # 交卷且验账过、有提案可测
    RESULT_DELIVERED = "result_delivered"
    # 交卷且验账过、但零提案（completed 而空载／全 files 类当场跳完）
    RESULT_NO_PROPOSALS = "result_no_proposals"
    # 搜索空间扫尽（§2 表：exhausted＝域轮 declared_negative，不污染 run 级账）
    RESULT_EXHAUSTED = "result_exhausted"
    # 要补料（§2 表：status_detail 记档——补料重调 v1 不自动兑现，终局仍
    # 推进链/三闸）
    RESULT_NEEDS_INPUT = "result_needs_input"
    # 验账拒/无卷退出/租约到期——重试一次（spawn_attempts 计数）
    RESULT_REJECTED_RETRY = "result_rejected_retry"
    # 重试尽（进程纪律内一次重试后再败＝域轮负，⑥e 域对应物）
    ROUND_FAILED = "round_failed"
    # 提案落面毕（service.start 确认）
    PROPOSAL_APPLIED = "proposal_applied"
    # files 类跳支（v1 边界：重建环接线前不落真实现，逐支记账）
    PROPOSAL_SKIPPED = "proposal_skipped"
    # 同口径 pair 齐（perf×N＋aggregate＋golden＋比对全在场）
    MEASUREMENT_DONE = "measurement_done"
    # 单支判定毕、还有下一支（游标前移回 APPLY）
    VERDICT_RECORDED = "verdict_recorded"
    # 域轮收口（判定账齐＋复原毕，进 CONTROL 出相位）
    ROUND_CONTROLLED = "round_controlled"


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
# 收尾窗＝终报生成＋最终 pair；终审测量价＝起服＋pair 中位 3 跑＋golden。
# 参考面 Hyperloom closing_reserve_sec/measurement_round_sec 同款形态，
# 数值按本脊柱真机形态取缺省（起服冷加载 ~5 分钟、perf 3 跑＋golden ≈1 小时
# 量级；真域代理段装机后按实测校）
CLOSING_RESERVE_SEC = 1800
MEASUREMENT_ROUND_SEC = 3600

# 域轮 golden 采样数：1 份（对基线侧 3 份清单走底座法比对——pair 的精度
# 判读归 report.golden_compare，域轮侧单采样足判）
DOMAIN_GOLDEN_ROUNDS = 1

# 进程纪律：验账拒/无卷退出/租约到期重试一次（契约 §2 failed 路「进程纪律
# 内重试一次」）——初发＋一次重试
MAX_DOMAIN_SPAWN_ATTEMPTS = 2

# 延迟轴键：轴名＝brief 的 no_regression_axes／latency_slo 词，值键＝
# **聚合件** perf_summary.latency 的读数键（``f"{label}_median_ms"``——
# bench._latency_summary 的产出形，与 report._LATENCY_SUMMARY_KEYS 同形）。
# 坑照录：此前这里抄的是 benchmark._LATENCY_KEYS 的**轮件**键那一列
# （median_ttft_ms），而读的是聚合件——取不到值即 continue，延迟回归门
# 结构性判不出（轴有输入也白搭）。键形一致由端到端用例钉（真跑聚合产键
# →喂判读），夹具里手写的 latency 形态防不住这类漂移
LATENCY_AXES = (
    ("ttft", "ttft_median_ms"),
    ("tpot", "tpot_median_ms"),
    ("itl", "itl_median_ms"),
)


def disposable_budget_s(total_s: Any, elapsed_s: Any) -> float | None:
    """可支配余量＝总量−已耗−两项先行扣除（收尾窗＋终审测量价）。

    入：``total_s`` 预算总量秒（None＝本 run 不设预算墙——返回 None，
    门全部按开处理，调用方以 None 判「无预算面」）；``elapsed_s`` 已耗秒。
    出：可支配余量（可为负——负值＝连收尾都在吃紧，任何发车闸都关）。
    """
    if total_s is None:
        return None
    return float(total_s) - float(elapsed_s or 0.0) - (
        CLOSING_RESERVE_SEC + MEASUREMENT_ROUND_SEC
    )


def lease_window_for(remaining_disposable_s: Any, domain_cap_s: int) -> int:
    """轮租约＝min(可支配余量, 域类型上限)——账本第 3 层（契约原文公式）。

    入：``remaining_disposable_s`` 可支配余量（None＝无预算面→按上限整租）、
    ``domain_cap_s`` 域类型租约上限（registry 缺省 14400）。
    出：租约秒（负余量钳 0——闸面另行拒绝，不产负租约）。

    边界照录：租约吃满可支配余量时轮内测量（collect 后的 pair）仍会跑
    （软界）——极端角由预算墙兜底；真机后视需要把测量价并进租约公式。
    """
    if remaining_disposable_s is None:
        return int(domain_cap_s)
    return max(0, min(int(remaining_disposable_s), int(domain_cap_s)))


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


# ---------------------------------------------------------------- 提案 apply 面（纯函数）


def _flag_key(token: str) -> str:
    """入：argv 里的旗标 token（``--key``／``--key=value``）。出：键名。"""
    return token.lstrip("-").split("=", 1)[0]


def merge_serving_flags(
    serve_command: Any, flag_changes: dict[str, Any], *, replace_all: bool = False
) -> list[str]:
    """把旗标变更合并进 serve_command argv（apply 面的写侧）。

    入：``serve_command`` resolved 的完整 argv；``flag_changes`` 旗标变更
    （增量＝在位替换/缺席追加；``False``＝摘除、``True``＝裸开关、其余＝
    ``str(value)``）；``replace_all`` 整场面（config_snapshot：现有旗标全摘、
    快照旗标整体落位；位置参数〔entrypoint/模型路径〕保留）。
    出：新 argv（**逐 token 列表**——spawn 面按 list 逐项 exec，值必须是
    独立 token；不改入参）。

    与 :func:`~tuner.domains.brief.serving_flags_from_command`
    同族解析（``--key value``／裸开关两形态；``--key=value`` 按 ``=`` 前段取
    键、替换后归一成分离 token 形态）——读侧/写侧同一族解析器，改需同改。
    重复键：首个出现处替换、后续出现整体跳过（vllm 后值覆盖前值——替换
    首个＝新值生效，旧值不残留）。
    """
    if not isinstance(serve_command, list):
        return []
    args = [str(a) for a in serve_command]

    # 位置参数段＝首枚 ``--`` 之前（entrypoint 与模型路径等）
    split = 0
    while split < len(args) and not args[split].startswith("--"):
        split += 1
    positionals = args[:split]
    rest = args[split:]

    remaining = dict(flag_changes)
    replaced: set[str] = set()
    merged: list[str] = []

    def _advance(i: int, has_value: bool, inline_value: bool) -> int:
        """原旗标（含行内值/后随值 token）的跳越步长。"""
        return i + (2 if (has_value and not inline_value) else 1)

    if not replace_all:
        i = 0
        while i < len(rest):
            token = rest[i]
            if not token.startswith("--"):
                # 旗标区的游离位置参数（罕见形态）原样保位
                merged.append(token)
                i += 1
                continue
            key = _flag_key(token)
            inline_value = "=" in token.lstrip("-")
            has_value = inline_value or (
                i + 1 < len(rest) and not rest[i + 1].startswith("--")
            )
            if key in remaining:
                value = remaining.pop(key)
                replaced.add(key)
                if value is not False:  # False＝摘除：旗标（及其值）不进 merged
                    merged.append(f"--{key}")
                    if value is not True:  # True＝裸开关（无值 token）
                        merged.append(str(value))
                i = _advance(i, has_value, inline_value)
                continue
            if key in replaced:
                # 重复键的后续出现：首个已替换，旧值不残留
                i = _advance(i, has_value, inline_value)
                continue
            merged.append(token)
            if has_value and not inline_value:
                i += 1
                merged.append(rest[i])
            i += 1

    # 缺席追加（False 摘除没有在位项＝本来就缺席，不追加）
    for key, value in remaining.items():
        if value is False:
            continue
        merged.append(f"--{key}")
        if value is not True:
            merged.append(str(value))

    return positionals + merged


def apply_refusal(resolved: dict[str, Any], proposal: dict[str, Any]) -> str | None:
    """出：这支提案落不了派生 resolved 的**具名理由**；None＝可落面。

    判据单源（:func:`apply_proposal_to_resolved` 与记账面同读本函数——
    「一个字段两套契约」的老病在此同样适用）。

    ``config_snapshot`` 的完整性门（真机 115 实锤）：快照语义是「完整生效
    面整体替换」——现有旗标全摘、快照旗标整体落位。于是交一份只有增量的
    「快照」会把基线起服面毁掉：serving 桩曾只交
    ``{max-num-batched-tokens, max-model-len}`` 两键，起服 argv 随即只剩这
    两个旗标，``--port``/``--served-model-name``/``--tensor-parallel-size``
    全丢——vllm 用缺省值在 0.0.0.0:8000 健康起来了，而就绪探测打的是
    127.0.0.1:8004，900s 超时、确定性重试三次，每次复现同一个错配置。
    服务「起得来但不是我们要的那个」比起不来更难归因，故在落面前拦：
    基线在场的旗标键，快照必须逐个提到（可改值、可加新旗标，但不能
    「没说」——没说的会被整体替换摘掉）。契约无「删除旗标」语义，缺键
    一律按不完整处置。
    """
    kind = str(proposal.get("kind") or "")
    change = proposal.get("change")
    if not isinstance(change, dict):
        return "change 段缺席或不是对象"
    if resolved.get("deployment") is not None and (change.get("serving_flags") or change.get("env")):
        # Existing proposal schema cannot express role-specific PD flags. Never
        # silently change only the head command while leaving workers unchanged.
        return "多服务部署的旗标/环境变更需显式逐角色计划；当前公共 proposal 不支持该面，拒绝部分应用"
    if kind == "files":
        return "files 类提案 v1 不落面（代码件走 agent 自己的载体）"

    flags = change.get("serving_flags")
    flags = flags if isinstance(flags, dict) else None
    serve_command = resolved.get("serve_command")
    if flags and not isinstance(serve_command, list):
        # 旗标面非空但没有起服面：起服会用基线 serve 把提案测量成基线读数
        # （错配归因）——宁可不落面（记账跳过），不让错误测量发生
        return "提案带旗标面，而 resolved 没有 serve_command 可落"

    if kind == "config_snapshot" and flags and isinstance(serve_command, list):
        from tuner.domains.brief import serving_flags_from_command

        baseline_keys = set(serving_flags_from_command(serve_command))
        missing = sorted(baseline_keys - set(flags))
        if missing:
            return (
                "config_snapshot 不完整：快照须覆盖基线全部旗标（整体替换语义），"
                f"缺 {len(missing)} 个——{'、'.join('--' + k for k in missing[:8])}"
                + ("…" if len(missing) > 8 else "")
                + "；缺的旗标会被整体替换摘掉，起出来的服务不是被测的那个配置"
            )
    return None


def apply_proposal_to_resolved(
    resolved: dict[str, Any], proposal: dict[str, Any]
) -> dict[str, Any] | None:
    """把一支提案合成派生 resolved（APPLY 态的纯函数面）。

    入：``resolved`` 轮基线 resolved（brief 的 launch_recipe 同源）、
    ``proposal`` 验账过的一支提案。出：派生 resolved（供 ``service.start``
    起 serve 与 bench 同口径测量）；**None＝不可落面**（理由见
    :func:`apply_refusal`——落不了面的提案逐支记账跳过，service 层不需要
    为它起服）。

    分型语义（契约 §2 change 段）：``serving_flags``/``env`` 增量合并
    （在位替换/缺席追加）；``config_snapshot`` 两面整体替换（快照＝完整
    生效面，完整性由 :func:`apply_refusal` 把门）；``files`` v1 不落。
    一面缺席（schema 允许空面）保持不动。``resolved`` 的其余键
    （aisbench_args/npu_devices/端口面）原样携带——测量口径与基线严格
    同源（同口径 pair 的机器面保证）。
    """
    if apply_refusal(resolved, proposal) is not None:
        return None
    kind = str(proposal.get("kind") or "")
    change = proposal.get("change")
    if not isinstance(change, dict):
        return None

    flags = change.get("serving_flags")
    env_changes = change.get("env")
    if not isinstance(flags, dict):
        flags = None
    if not isinstance(env_changes, dict):
        env_changes = None

    out = dict(resolved)
    if flags:
        out["serve_command"] = merge_serving_flags(
            resolved.get("serve_command"), flags, replace_all=(kind == "config_snapshot")
        )
    if env_changes:
        if kind == "config_snapshot":
            out["env"] = dict(env_changes)
        else:
            merged_env = dict(resolved.get("env") or {})
            merged_env.update(env_changes)
            out["env"] = merged_env
    return out


def ordered_proposals(proposals: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """按 (priority, id) 稳定排序的提案列表（priority 小者先测——契约 §3 ⑤）。

    入：``proposals`` **路径制装载后的**提案产物件列表（五裁②——result 只带
    路径，装载归 :func:`domains.result.load_result_proposals`；本层纯排序不
    做 IO）。出：排序后的提案列表（浅拷贝排序，不改入参）。priority 缺席按
    大值垫底（验账已要求在场，此处兜底排序稳定性）。
    """
    items = [p for p in proposals if isinstance(p, dict)]
    items.sort(
        key=lambda p: (
            p.get("priority") if isinstance(p.get("priority"), int) else 1 << 30,
            str(p.get("id") or ""),
        )
    )
    return items


# ---------------------------------------------------------------- 判定（纯函数）


def delta_pct(measured: Any, baseline: Any) -> float | None:
    """入：两侧读数。出：相对基线百分比（缺侧/零基线＝None——量不出不冒充）。"""
    if not isinstance(measured, (int, float)) or not isinstance(baseline, (int, float)):
        return None
    if float(baseline) == 0.0:
        return None
    return (float(measured) - float(baseline)) / abs(float(baseline)) * 100.0


def adjudicate_proposal(
    *,
    measured_delta_pct: Any,
    noise_band_pct: Any,
    golden_required: bool,
    golden_pass: Any,
    regressed_axes: Any = None,
    slo_violations: Any = None,
) -> dict[str, Any]:
    """单支提案的程序化 KEEP/REJECT（§3 ⑤——CLAUDE.md §2 判定弧原样适用）。

    入：``measured_delta_pct`` 实测增量（None＝无读数）；``noise_band_pct``
    本轮实测噪声带（perf_summary 的 IQR/MAD 宽者；None＝带量不出）；
    ``golden_required`` 精度门是否在场；``golden_pass`` 精度判读（None＝
    未测）；``regressed_axes`` 回归轴点名列表（None/[]＝无回归）；
    ``slo_violations`` 延迟 SLO 超限轴点名列表（None/[]＝无超限）。
    出：判定记录 dict（outcome/reason/gates）——直接进 verdict_row 的
    measurement 半边与 ``domain_decision`` 事件。

    门序（保守侧失效）：

    * 无读数＝REJECT（nothing_measured——测量没成不算提案的账）；
    * 增益门：带在场时 **gain > 带宽才 KEEP**（带内含持平＝无增益，27B 终裁
      案例）；带缺席退回旧口径（增量 ≥ 0 即保留，不拿猜的带拦人——
      decision.py 同款降级）；
    * golden 门：要求在场而未测/未过＝REJECT（精度 FAIL 定位观察项不挡
      性能 verdict 的口径只适用于回退判决下；KEEP 是采纳，采纳必须过精度）；
    * 回归门：点名轴回归（相对基线涨超 5%）＝REJECT；
    * SLO 门：延迟绝对上限超限＝REJECT（与回归门并列而非替代——基线本身
      就踩着 SLO 时「没涨」不代表合格；反之基线很快时涨 5% 也未必破 SLO）。
    """
    gates: dict[str, bool] = {}
    if measured_delta_pct is None:
        return {
            "outcome": "reject",
            "reason": "nothing_measured",
            "gates": {},
            "measured_delta_pct": None,
        }
    if noise_band_pct is not None:
        gates["gain_above_band"] = (
            float(measured_delta_pct) > float(noise_band_pct)
        )
    else:
        gates["gain_nonnegative"] = float(measured_delta_pct) >= 0.0
    if golden_required:
        if golden_pass is None:
            # None＝未测：门键缺席由 _reject_reason 译 golden_unmeasured（与
            # 「判了且没过」的 golden_failed 可区分）；保守侧＝未测即不过。
            gates["golden_unmeasured"] = False
        else:
            gates["golden_pass"] = bool(golden_pass)
    regressed = [str(a) for a in (regressed_axes or [])]
    if regressed:
        gates["no_regression"] = False
    else:
        gates["no_regression"] = True
    violated = [str(a) for a in (slo_violations or [])]
    gates["latency_slo"] = not violated

    keep = all(gates.values())
    reason = "keep" if keep else _reject_reason(gates, golden_required)
    return {
        "outcome": "keep" if keep else "reject",
        "reason": reason,
        "gates": gates,
        "measured_delta_pct": float(measured_delta_pct),
    }


def _reject_reason(gates: dict[str, bool], golden_required: bool) -> str:
    """按第一扇关着的门给拒绝理由（门序＝判定序，先归因先报）。"""
    if "gain_above_band" in gates and not gates["gain_above_band"]:
        return "within_noise_band"
    if "gain_nonnegative" in gates and not gates["gain_nonnegative"]:
        return "negative_gain"
    if golden_required and not gates.get("golden_pass", False):
        return "golden_failed" if "golden_pass" in gates else "golden_unmeasured"
    if not gates.get("no_regression", True):
        return "axis_regression"
    if not gates.get("latency_slo", True):
        return "latency_slo_violation"
    return "gate_closed"


def best_keeper_id(verdict_rows: list[dict[str, Any]]) -> str | None:
    """实测最优 keeper 的提案 id（无 keeper＝None）。

    最优＝keep 集里 ``measured_delta_pct`` 最大者（并列取先测者——priority
    序，契约「按序测」的平局裁决）。claims（expected_effect/claimed_*）
    不参与排序——两列分记，判定只认实测列。
    """
    best: str | None = None
    best_gain: float | None = None
    for row in verdict_rows:
        if not isinstance(row, dict) or row.get("outcome") != "keep":
            continue
        gain = row.get("measured_delta_pct")
        if not isinstance(gain, (int, float)):
            continue
        if best_gain is None or float(gain) > best_gain:
            best_gain = float(gain)
            best = str(row.get("proposal_id") or "") or None
    return best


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
    ``DomainDecision``（迁移；APPLY 自环＝跳支游标前移）或 **None＝停留**
    （任务在途/门未齐——「尚未完成」，与「完成后不合格」〔判负走 CONTROL〕
    必须可区分）。

    失败处理分层：service.start/bench 任务失败**不在本层重试**——同动作同轮
    失败计数走协调器既有熔断器（3 败 blocked）；本层只管域插件进程面的
    重试（``spawn_attempts``，MAX_DOMAIN_SPAWN_ATTEMPTS 计）。
    """
    state = str(inputs.get("domain_state") or "")
    if state == DOMAIN_CONTROL or state not in DOMAIN_STATES:
        return None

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
        # 发车闸（预算门复核——派发前后各核一次，闸面同源）
        if not dispatch_gate_open(
            inputs.get("remaining_budget_s"), inputs.get("min_run_window_s")
        ):
            return _decision(
                DOMAIN_CONTROL,
                DomainReason.BUDGET_GATE_REFUSED,
                inputs,
                gates={"dispatch_gate": False},
            )
        spawn_outcome = inputs.get("spawn_outcome")
        if spawn_outcome == "busy":
            # 卡面未清零（gpus_busy_at_handoff）：外部占用不抢——跳过域轮，
            # 相位层 BLOCKED（改好现场 resume --unblock 续走）
            return _decision(
                DOMAIN_CONTROL,
                DomainReason.SPAWN_BUSY_REFUSED,
                inputs,
                gates={"cards_free": False},
            )
        if spawn_outcome in ("launched", "already_finished"):
            return _decision(DOMAIN_COLLECT, DomainReason.SPAWNED, inputs)
        return None  # 在途/失败计数走熔断器

    if state == DOMAIN_COLLECT:
        outcome = inputs.get("collect_outcome")
        if outcome == "delivered":
            status = inputs.get("result_status")
            proposal_count = int(inputs.get("proposal_count") or 0)
            if status in ("completed", "partial"):
                if proposal_count > 0:
                    return _decision(
                        DOMAIN_APPLY, DomainReason.RESULT_DELIVERED, inputs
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

    if state == DOMAIN_APPLY:
        proposal_ids = list(inputs.get("proposal_ids") or [])
        cursor = int(inputs.get("proposal_cursor") or 0)
        if cursor >= len(proposal_ids):
            # 全提案已测/已跳——收口（含「交付零支」的兜底路径）
            return _decision(
                DOMAIN_CONTROL, DomainReason.ROUND_CONTROLLED, inputs
            )
        current_id = str(proposal_ids[cursor])
        kind = str((inputs.get("proposal_kinds") or {}).get(current_id) or "")
        if kind == "files" or inputs.get("apply_unsupported"):
            # files 类跳支：游标前移（APPLY 自环），逐支记账不静默丢
            return _decision(
                DOMAIN_APPLY,
                DomainReason.PROPOSAL_SKIPPED,
                inputs,
                detail={"proposal_id": current_id, "kind": kind or "unknown"},
            )
        if inputs.get("service_start_failed"):
            return None  # 起服失败走熔断器（同动作同轮失败计数）
        if inputs.get("service_started"):
            return _decision(
                DOMAIN_MEASURE,
                DomainReason.PROPOSAL_APPLIED,
                inputs,
                detail={"proposal_id": current_id},
            )
        return None  # 起服在途

    if state == DOMAIN_MEASURE:
        golden_required = bool(inputs.get("golden_required"))
        gates = {
            "perf_rounds": int(inputs.get("perf_rounds_done") or 0)
            >= int(inputs.get("measure_rounds_target") or 0),
            "aggregate": bool(inputs.get("aggregate_present")),
            # golden 判读**在场**即齐：过/不过都是有效业务结论、进判定记档；
            # 缺席（None）＝比对未跑，继续等（比对任务失败归熔断器）。
            "golden": (
                inputs.get("golden_compare_pass") is not None
                if golden_required
                else True
            ),
        }
        if not all(gates.values()):
            return None  # 测量未齐
        # 判定随迁移算好（gate_results/detail 进事件——离线可复算）
        verdict = adjudicate_proposal(
            measured_delta_pct=inputs.get("measured_delta_pct"),
            noise_band_pct=inputs.get("noise_band_pct"),
            golden_required=golden_required,
            golden_pass=inputs.get("golden_compare_pass"),
            regressed_axes=inputs.get("regressed_axes"),
            slo_violations=inputs.get("slo_violations"),
        )
        row = {
            "proposal_id": inputs.get("current_proposal_id"),
            "kind": (inputs.get("proposal_kinds") or {}).get(
                str(inputs.get("current_proposal_id") or "")
            ),
            "claimed_delta_pct": inputs.get("claimed_delta_pct"),
            "measured_delta_pct": verdict["measured_delta_pct"],
            "noise_band_pct": inputs.get("noise_band_pct"),
            "golden_pass": inputs.get("golden_compare_pass"),
            "outcome": verdict["outcome"],
            "reason": verdict["reason"],
            "gates": verdict["gates"],
        }
        return _decision(
            DOMAIN_ADJUDICATE,
            DomainReason.MEASUREMENT_DONE,
            inputs,
            gates={f"measure_{k}": v for k, v in gates.items()},
            detail={"verdict_row": row},
        )

    if state == DOMAIN_ADJUDICATE:
        proposal_ids = list(inputs.get("proposal_ids") or [])
        cursor = int(inputs.get("proposal_cursor") or 0)
        rows_done = len(inputs.get("verdict_rows") or [])
        if rows_done < cursor + 1:
            return None  # 当前支的判定行未落（迁移应用面滞后）
        if cursor + 1 < len(proposal_ids):
            return _decision(
                DOMAIN_APPLY, DomainReason.VERDICT_RECORDED, inputs
            )
        # 全支毕：判定账齐＋复原门
        if inputs.get("restore_needed") and not inputs.get("restore_done"):
            return None  # 复原 serve 在途（协调器派 domain_restore service.start）
        adopted = best_keeper_id(list(inputs.get("verdict_rows") or []))
        return _decision(
            DOMAIN_CONTROL,
            DomainReason.ROUND_CONTROLLED,
            inputs,
            detail={
                "adopted_proposal_id": adopted,
                "verdict_rows": len(inputs.get("verdict_rows") or []),
            },
        )

    return None


def _retry_or_fail(inputs: dict[str, Any]) -> DomainDecision:
    """验账拒/无卷退出/租约到期的重试裁决（进程纪律内一次）。"""
    attempts = int(inputs.get("spawn_attempts") or 0)
    if attempts < MAX_DOMAIN_SPAWN_ATTEMPTS:
        return _decision(
            DOMAIN_SPAWN,
            DomainReason.RESULT_REJECTED_RETRY,
            inputs,
            gates={"retry_budget": True},
            detail={"spawn_attempts": attempts},
        )
    return _decision(
        DOMAIN_CONTROL,
        DomainReason.ROUND_FAILED,
        inputs,
        gates={"retry_budget": False},
        detail={"spawn_attempts": attempts},
    )


# ---------------------------------------------------------------- 四动映射（CONTROL → 相位出口）


def control_decision(inputs: dict[str, Any]) -> "pm.Decision":
    """CONTROL 终态的相位出口（四动**脊柱自判**＋三闸——五裁① 后的 §3）。

    入：``inputs`` 冻结事实（round_outcome/goal_reached/cycle_gain_pct/
    macro_cycle/remaining_budget_s/min_run_window_s/round_no/max_rounds/
    search_space_remaining/next_domain_phase/env_blocking）。出：顶层
    ``Decision``（BLOCKED/DOMAIN_<next>/KERNEL/CLOSE）。

    **四动自判**（五裁①——状态切换权＝脊柱状态机按产物状态自行判断；
    插件不再建议，本函数不消费任何插件申报的控制面字段）。判序（先硬门
    后链位——**预算门高于链位**，但目标达标是事实不是偏好）：

    1. **goal_reached** → CLOSE(TARGET_REACHED)（objective 快通道的域弧
       对应物——测量已发生，收口不费预算）；
    2. **预算门**（可支配余量撑不起下一轮最小足迹）→ CLOSE(STOP_BUDGET)
       （保终报窗——收口优先于任何推进）；
    3. **脊柱世界态 env_blocking** → BLOCKED_ENV（现场问题——五查快照面，
       修好 resume --unblock 续走；取代旧「插件申报 failure_kind＝
       environment/resource」分支：现场判定收归脊柱自有账户）；
    4. **现场类终局**（yield_failed/spawn_busy_refused——serve 停不掉/
       卡面未清零）→ BLOCKED_ENV（同上，产物状态自判）；
    5. **链推进**（本轮终局在 :data:`CHAIN_ADVANCING_OUTCOMES` 且注册链内
       还有未访域）→ DOMAIN_<next>(SWITCH_DOMAIN)（链序前向不回跳；
       failed 也推进——链上其他域不该被一个坏插件扣住整条链，宏周期
       reloop 会转回来再给它一次）；
    6. 其余（链尾／非终局入口）→ **三闸**：全开 → KERNEL(RELOOP_SELF)
       （machine.advance 域→KERNEL 自增 macro_cycle）；关门按门给 CLOSE
       理由（budget→STOP_BUDGET／decay→STOP_NO_GAIN／max_rounds→
       STOP_MAX_ROUNDS／search_space→STOP_EXHAUSTED）。

    needs_input 的补料（status_detail 自由文本）不在此消费（记档进
    verdict＋事件，补料重调 v1 不自动兑现——终局仍推进链/三闸）。
    """
    gates: dict[str, bool] = {}
    if inputs.get("goal_reached"):
        return pm.Decision(
            target=pm.CLOSE,
            reason=pm.ExitReason.TARGET_REACHED,
            gate_results={"goal_reached": True},
            predicate_inputs=inputs,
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
            "四动脊柱自判：五裁①）",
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
            "（四动脊柱自判：五裁①）",
        )

    # 三闸（链尾 reloop／needs_input 无下一域／非终局 CONTROL 入口兜底
    # ——全走同一条续走判据）
    gates = reloop_gates(
        cycle_gain_pct=inputs.get("cycle_gain_pct"),
        macro_cycle=int(inputs.get("macro_cycle") or 0),
        remaining_disposable_s=disposable,
        min_run_window_s=min_window,
        round_no=int(inputs.get("round_no") or 0),
        max_rounds=inputs.get("max_rounds"),
        search_space_remaining=inputs.get("search_space_remaining"),
    )
    if all(gates.values()):
        return pm.Decision(
            target=pm.E_PRIME_REPROFILE,
            reason=pm.ExitReason.RELOOP_SELF,
            gate_results=gates,
            predicate_inputs=inputs,
        )

    closed = [name for name, open_ in gates.items() if not open_]
    reason_by_gate = {
        "budget": pm.ExitReason.STOP_BUDGET,
        "decay": pm.ExitReason.STOP_NO_GAIN,
        "max_rounds": pm.ExitReason.STOP_MAX_ROUNDS,
        "search_space": pm.ExitReason.STOP_EXHAUSTED,
    }
    return pm.Decision(
        target=pm.CLOSE,
        reason=reason_by_gate[closed[0]],
        gate_results=gates,
        predicate_inputs=inputs,
        detail=f"关门闸：{'、'.join(closed)}",
    )


# ---------------------------------------------------------------- 冻结（唯一 IO 点）

# 子状态文件名（协调器单写；每域轮占独立顶层轮号故按轮键控——与 op-rN 同纪律）
DOMAIN_STATE_FILE = "domain-r{n}.json"

# 工作区文件名（与 executors/domain.py 的常量同值——复写同值纪律，改需同改）
_BRIEF_FILE_NAME = "handoff_brief.json"

# 派发事实标记（⑧ 派 service.start 时 params 里带的区分位；freeze 按它
# 归属行——apply 面 vs 复原面）
APPLY_MARKER = "domain_apply"
RESTORE_MARKER = "domain_restore"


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


def _count_rounds(directory: Path, pattern: str) -> int:
    """数轮件数（glob 形态；缺失＝0）。形态随 benchmark.py 落盘面钉死：
    perf 侧 ``r{N}.json``、golden 侧 ``golden.r{N}.json``——改需同改。"""
    if not directory.is_dir():
        return 0
    return sum(1 for item in directory.glob(pattern) if item.is_file())


def _latest_task(
    task_rows: list[dict[str, Any]] | None,
    kind: str,
    marker: str | None = None,
    equals: tuple[str, Any] | None = None,
) -> dict[str, Any] | None:
    """取最近一行任务（按 marker/equals 过滤 params——两过滤都 None＝不过滤）。

    ``marker``＝键真值过滤（起/复原标记行归属）；``equals``＝(键, 值) 精确
    匹配——**行键面**：spawn/collect 按 ``spawn_attempt``、apply 按
    ``domain_proposal_id`` 取「当前账面口径」的行。重试后重发车、换提案后
    重起服，都靠这个过滤器把上一次的同 kind 行从当前判定面摘掉（没有它，
    COLLECT→SPAWN 重试仍见旧 launched 行会即刻弹回 COLLECT 而从不真正
    重发车——逐 tick 推演实锤的回弹坑）。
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


def _collect_outcome_of(row: dict[str, Any] | None) -> str | None:
    """domain.collect 行 → 收账结果分型（delivered/still_running/失败形态）。"""
    if row is None:
        return None
    if not _task_succeeded(row):
        metrics = _metrics_of(row)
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
    """domain.spawn 行 → 发车结果分型（launched/already_finished/busy/闸关）。"""
    if row is None:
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
    行的 params 须带 ``spawn_attempt``（＝发车时的尝试号）、apply 行
    params 须带 ``domain_proposal_id``——freeze 按这两键取「当前账面
    口径」的行（见 `_latest_task`）。

    盘面读取（崩恢复安全——事实全在盘上）：子状态文件
    ``state/domain-r{N}.json``、工作区 brief（基线读数/量具协议/旗标面）、
    本轮测量件（``round-N/<tag>/e2e/``——按提案 tag 取件，count/golden/
    aggregate/golden_compare 全在场才算测齐）。``extra`` 后合并覆盖盘面
    推导值（运行期事实优先——``_finish_freeze`` 同纪律）。
    """
    base = Path(run_dir)
    state = _read_json(domain_state_path(base, round_no)) or {}

    inputs: dict[str, Any] = {
        "phase": phase,
        # S4a-8 分层键（与 "phase"/"round_no" 同属游标身份面、随 domain_decision
        # 事件存档）——通用键湖 freeze_predicate_inputs 同款约定；域相位恒
        # 外层直驻（inner=None），S4b 外层谓词统一读面
        "outer": pm.outer_of(phase),
        "inner": pm.inner_of(phase),
        "round_no": int(round_no),
        "domain_state": state.get("domain_state"),
        "slot": state.get("slot"),
        "macro_cycle": int(state.get("macro_cycle") or 0),
        "spawn_attempts": int(state.get("spawn_attempts") or 0),
        "proposal_ids": list(state.get("proposal_ids") or []),
        "proposal_kinds": dict(state.get("proposal_kinds") or {}),
        "proposal_cursor": int(state.get("proposal_cursor") or 0),
        "verdict_rows": list(state.get("verdict_rows") or []),
        "last_started_proposal_id": state.get("last_started_proposal_id"),
        "result_status": state.get("result_status"),
        "round_outcome": state.get("round_outcome"),
    }

    # 工作区 brief（基线读数/量具协议——判定的参照系单源）
    slot = state.get("slot")
    invocation_no = int((extra or {}).get("slot_invocation_no") or round_no)
    workspace = (
        base / "domains" / str(slot) / f"c{state.get('macro_cycle') or 0}-r{invocation_no}"
        if slot
        else None
    )
    brief = _read_json(workspace / _BRIEF_FILE_NAME) if workspace else None
    protocol = (brief or {}).get("measurement_protocol") or {}
    baseline_ref = (brief or {}).get("baseline_reference") or {}
    golden_check = bool(protocol.get("golden_check"))
    inputs["golden_required"] = golden_check and bool(extra and extra.get("custom_dataset_path"))
    inputs["measure_rounds_target"] = int(protocol.get("warmup_runs") or 0) + int(
        protocol.get("measure_runs") or 0
    )
    maximize = str(protocol.get("judge", {}).get("metric") or "")
    baseline_metrics = baseline_ref.get("metrics") or {}
    inputs["baseline_median"] = baseline_metrics.get(maximize)

    # 当前支（tag＝提案 id）先算——apply 行按它过滤（跨提案归因键：
    # 上一支提案的起服成功不是这一支的）
    proposal_ids = inputs["proposal_ids"]
    cursor = inputs["proposal_cursor"]
    tag = str(proposal_ids[cursor]) if cursor < len(proposal_ids) else None
    inputs["current_proposal_id"] = tag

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
    if collect_row is not None and _task_succeeded(collect_row):
        metrics = _metrics_of(collect_row)
        # proposals＝装载过的好提案支数（坏支在 metrics.proposals_rejected 记
        # 账——五裁② 坏一支拒一支不拦整轮，坏支不进计数不进提案账）
        inputs["proposal_count"] = int(metrics.get("proposals") or 0)
        rejected = metrics.get("proposals_rejected")
        if isinstance(rejected, list):
            inputs["proposals_rejected"] = rejected
        if not inputs.get("result_status"):
            inputs["result_status"] = metrics.get("status")

    apply_row = (
        _latest_task(
            task_rows,
            "service.start",
            APPLY_MARKER,
            equals=("domain_proposal_id", tag),
        )
        if tag
        else None
    )
    restore_row = _latest_task(task_rows, "service.start", RESTORE_MARKER)
    stop_row = _latest_task(task_rows, "service.stop")
    inputs["service_started"] = _task_succeeded(apply_row)
    inputs["service_start_failed"] = bool(apply_row) and not _task_succeeded(apply_row)
    inputs["restore_done"] = _task_succeeded(restore_row)
    inputs["service_stopped"] = _task_succeeded(stop_row)
    inputs["stop_failed"] = bool(stop_row) and not _task_succeeded(stop_row)

    # 当前支测量面（round-N/<tag>/e2e/——tag＝提案 id）
    if tag:
        measure_dir = base / f"round-{round_no}" / tag / "e2e"
        inputs["perf_rounds_done"] = _count_rounds(measure_dir / "perf", "r*.json")
        inputs["golden_rounds_done"] = _count_rounds(
            measure_dir / "accuracy", "golden.r*.json"
        )
        summary = _read_json(measure_dir / "perf_summary.json")
        inputs["aggregate_present"] = summary is not None
        if summary is not None:
            inputs["measured_median"] = summary.get("throughput_median")
            inputs["noise_band_pct"] = summary.get("noise_band_pct")
            inputs["measured_latency"] = summary.get("latency") or {}
        compare = _read_json(measure_dir / "accuracy" / "golden_compare.json")
        if compare is not None:
            # 单配对模式脚本不写 passed（115修 C 同款灰带）——文件在场＝比对
            # 跑过，「跑过但判不了」按保守侧折叠 False，不变成永远等待；
            # None 语义只留给「比对未跑」（文件缺席，继续等/重派）
            inputs["golden_compare_pass"] = (
                bool(compare["passed"]) if "passed" in compare else False
            )
        inputs["measured_delta_pct"] = delta_pct(
            inputs.get("measured_median"), inputs.get("baseline_median")
        )
        # 回归轴（延迟三键——未知轴不在此判，记 unmeasured 由调用方呈报）
        axes = (
            (brief or {}).get("objective", {}).get("constraints", {}).get(
                "no_regression_axes"
            )
            or []
        )
        regressed = _regressed_axes(axes, inputs.get("measured_latency"), base)
        if regressed is not None:
            inputs["regressed_axes"] = regressed
        # 延迟 SLO 绝对上限（objective.constraints.latency_slo）：与回归轴
        # 并列的第二道延迟门——基线本就踩线时「没涨」不等于合格
        slo = (
            (brief or {}).get("objective", {}).get("constraints", {}).get(
                "latency_slo"
            )
            or {}
        )
        violations = _slo_violations(slo, inputs.get("measured_latency"))
        if violations is not None:
            inputs["slo_violations"] = violations

    # claims 半边（两列分记——expected_effect 是 claim 非判定）
    if tag:
        inputs["claimed_delta_pct"] = _claimed_delta_for(
            workspace, tag
        )

    # 复原门：serve 停在非采纳面（最后一支起服过、且判定未收口）由迁移
    # 应用面算——此处只冻结「最后一支起服了什么」
    if extra:
        inputs.update(extra)
    return inputs


def _slo_violations(slo: Any, measured_latency: Any) -> list[str] | None:
    """延迟 SLO 绝对上限判读（``{轴: 毫秒}`` vs 本支实测延迟面）。

    出：超限轴列表（空＝全部达标）；None＝判不了（未声明 SLO／本支无延迟
    读数——量不出不拦人，与回归轴同款降级）。

    与 :func:`_regressed_axes` 的分工：那条比基线（相对，5% 带），这条比
    用户给的绝对数。两条都只认 LATENCY_AXES 的轴词；SLO 侧的未知轴在
    brief 校验器就被拒（新键一上来就封死词表），此处只做读侧兜底。
    """
    if not isinstance(slo, dict) or not slo:
        return None
    if not isinstance(measured_latency, dict):
        return None
    violated: list[str] = []
    for axis, limit in slo.items():
        key = next((k for a, k in LATENCY_AXES if a == str(axis)), None)
        if key is None:
            continue
        now = measured_latency.get(key)
        if not isinstance(now, (int, float)) or isinstance(now, bool):
            continue  # 该轴没量到：不拿缺席当违约
        if isinstance(limit, bool) or not isinstance(limit, (int, float)):
            continue
        if float(now) > float(limit):
            violated.append(str(axis))
    return violated


def _regressed_axes(
    axes: Any, measured_latency: Any, run_dir: Path
) -> list[str] | None:
    """点名轴回归判读（延迟三键；基线侧同键对照）。

    出：回归轴列表（空＝无回归）；None＝判不了（基线侧无 latency 面——
    量不出不拦人，轴面留观察）。只认 LATENCY_AXES 三键，未知轴不在此判。
    """
    if not axes or not isinstance(measured_latency, dict):
        return None
    baseline_summary = _read_json(run_dir / "baseline" / "e2e" / "perf_summary.json")
    if baseline_summary is None:
        return None
    baseline_latency = baseline_summary.get("latency")
    if not isinstance(baseline_latency, dict):
        return None
    regressed: list[str] = []
    for axis in axes:
        key = next((k for a, k in LATENCY_AXES if a == str(axis)), None)
        if key is None:
            continue  # 未知轴：v1 边界（记档不拦人）
        now = measured_latency.get(key)
        before = baseline_latency.get(key)
        if not isinstance(now, (int, float)) or not isinstance(
            before, (int, float)
        ):
            continue
        if float(now) > float(before) * 1.05:  # 延迟涨超 5%＝回归（带宽同款保守侧）
            regressed.append(str(axis))
    return regressed


def _claimed_delta_for(workspace: Path | None, proposal_id: str) -> Any:
    """从工作区 result.json **路径制装载**出该提案的 claim 值。

    v1.2 路径制（五裁②）：``result.proposals`` 是产物件路径列表，claim 经
    :func:`~tuner.domains.result.load_result_proposals`
    装载——只认装载过的好支（坏支/拒收支没有 claim 账）。
    读不到（result 已隔离/缺件/该支被拒收）＝None——claim 列缺席不挡
    判定，只影响两列对账的完整度（verdict 里显式记 null）。
    """
    if workspace is None:
        return None
    result = _read_json(workspace / "result.json")
    if not isinstance(result, dict):
        return None
    good, _rejected = load_result_proposals(workspace, result)
    for proposal in good:
        if proposal.get("id") != proposal_id:
            continue
        effect = proposal.get("expected_effect")
        if isinstance(effect, dict):
            return effect.get("delta_pct")
    return None
