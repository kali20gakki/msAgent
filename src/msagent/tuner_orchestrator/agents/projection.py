"""状态投影：把 run 当前的事实投成一份扁平数据，供提示词装配使用。

**只投事实，不作判断。** 投影读产物与控制态，整理成"当前在哪个阶段、该交什么、
手上有哪些可用的事实、历史各轮怎么裁决的"；它不决定下一步、不评价产物好坏——那是
阶段谓词与门禁的事。投影出错最多让提示词少说一句，而投影作判断会造出第二套裁决。

**为什么不复用 ``freeze_predicate_inputs``**：那是门禁的输入，形状是布尔与计数
（"交付件齐备吗"）；提示词要的是内容（"哪个负载有算子级统计、选中的算子叫什么、
它的 shape 是哪几组"）。同一批文件、两种读法，合并会让其中一方将就另一方。

**缺失的事实要显式说"没有"，不能悄悄省略。** 提示词里少一段，AI 不会知道那段本该
存在；而写上"本轮尚无采集清单"它就知道该先去取。这与控制面全篇的同一条纪律一致：
"没测到"与"测到没有"不是一件事。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from msagent.tuner_orchestrator.phases import handoff
from msagent.tuner_orchestrator.phases import model as pm
from msagent.tuner_orchestrator.policy import actions as ac

if TYPE_CHECKING:
    from msagent.tuner_orchestrator.state.store import StateStore

__all__ = ["LoadFact", "RoundFact", "StateProjection", "project"]

# 投影里每类清单的条数上限。提示词不是档案——候选池可能几十条，全渲染会把真正
# 要看的东西挤掉；超出部分给出条数，需要细节时用 REQUEST 取产物。
MAX_CANDIDATES = 12
MAX_ROUNDS = 10
MAX_DENIALS = 5

# 信箱未读条目键集（v7 S2d 冻结）：kind（窗族名，封闭词表 bench_broken／
# prof_broken／gate_refused）、op（相关算子，可空串）、summary（一句话说在等
# 什么）、tails（失败末行，元组）。S5d 收编统一信箱实体后只换生产者不换键。
INBOX_ENTRY_FIELDS: tuple[str, ...] = ("kind", "op", "summary", "tails")
# 动态任务条目键集（v7 S2d 冻结）：kind（任务族名）、summary（一句话说明）、
# since（起始事件 ts）。S2d 时点控制面尚无事件驱动的后台任务源（修复环现形态
# 即停派窗、检索是会话内同步工具），生产者诚实留空；S5d 修复环任务化后接源，
# 只填值不改键。
DYNAMIC_TASK_FIELDS: tuple[str, ...] = ("kind", "summary", "since")


@dataclass
class LoadFact:
    """一个采集负载的交付件情况。"""

    name: str
    ok: bool
    parsed: bool
    missing: tuple[str, ...] = ()
    present: tuple[str, ...] = ()
    output_dirs: tuple[str, ...] = ()
    # 刀③ 刀D：采集截断的 rank（manifest rank_completeness.truncated 名单）。
    # 截断 rank 已摘出归因输入——output_dirs 不再渲染它们；注记随 facts 投出，
    # 提示词据此告知 AI「跨 rank 计数分叉＝截断假象」，并把事实记进 hotspots.notes。
    truncated_ranks: tuple[str, ...] = ()
    rank_note: str | None = None

    @property
    def has_operator_stats(self) -> bool:
        """出：该负载**实际有没有**算子级统计（``op_statistic.csv`` 或
        ``kernel_details.csv``）。

        归因要按算子耗时占比排序，只有时间线的负载上找不到占比——**这个区分必须投给
        AI**，否则它会在一个只有 timeline 的负载上找算子占比，找不到又无从知道是自己
        找错了地方还是数据真缺。

        **判据是"在不在已落盘清单里"，不是"在不在缺失清单里"。** 被判为 prefill 型的
        负载只要求时间线级交付件，算子级统计从一开始就不在它的必需集内，故它永远不会
        出现在 ``missing`` 里——按 ``missing`` 判就会把这类负载当成"有算子级统计"，而
        AI 照着去找必然空手而归。这与控制面全篇同一条纪律一致：**"没在缺失列表里"
        不等于"存在"**。
        """
        return any(
            name in ("op_statistic.csv", "kernel_details.csv") for name in self.present
        )

    @property
    def analysis_files(self) -> tuple[str, ...]:
        """出：在场分析件，按 ``ANALYTICAL_DELIVERABLES`` 的 canon 序。

        skill 工作流直接读 raw 目录、什么在场读什么；编排线的 analyst 只看得见
        提示词渲染面——本属性把「有什么可读」原样投出去，两线视野对齐。canon
        外的落盘伴件（analyse.done、*.db）不投：那是解析痕迹不是分析输入。
        """
        from msagent.tuner_orchestrator.executors.profiling import (
            ANALYTICAL_DELIVERABLES,
        )

        return tuple(name for name in ANALYTICAL_DELIVERABLES if name in self.present)


@dataclass
class RoundFact:
    """一轮的裁决摘要。"""

    round_no: int
    op: str = ""
    gain_vs_baseline_pct: float | None = None
    gain_vs_last_effective_pct: float | None = None
    action: str | None = None
    status: str = ""


@dataclass
class StateProjection:
    """run 当前状态的扁平投影。"""

    run_dir: Path
    run_id: str
    model: str
    phase: str
    round_no: int
    phase_letters: str = ""
    # 意图与口径
    goal: dict[str, Any] = field(default_factory=dict)
    bench_lock: dict[str, Any] = field(default_factory=dict)
    baseline_throughput: float | None = None
    golden_consistency: float | None = None
    # 本阶段的交接契约
    expected_product: str = ""
    required_fields: tuple[str, ...] = ()
    product_present: bool = False
    # **本阶段期望产物**的校验错误（随阶段取产物，不是盘上随便哪份）；产物读不出
    # 或解析不了时也是这里的条目——product_present 与 schema_errors 合起来才能
    # 如实区分"没交 / 交了没过 / 交了但文件是坏的"三种盘面
    schema_errors: tuple[str, ...] = ()
    proposable: tuple[str, ...] = ()
    # 可用事实
    profile_window_seconds: Any = None
    loads: tuple[LoadFact, ...] = ()
    # 环境与资源的现场事实
    service: dict[str, Any] = field(default_factory=dict)
    noise: dict[str, Any] = field(default_factory=dict)
    cann_auto_clone: bool | None = None
    cann_clone_grant: Any = None
    candidates: tuple[dict[str, Any], ...] = ()
    candidates_total: int = 0
    selected: dict[str, Any] | None = None
    non_operator: bool | None = None
    # AT-4 准入禁令的判死清单（2026-11 真机 1.95 r3 三波实锤：判死信息此前
    # 不在 agent 初始视野——拒文教育只在撞门后出现一次，池条目里的
    # selection_rationale 又是历史记录，三个 fresh 会话先后以「占比仍最高」
    # 为据复活已判死候选，各白烧一场调起额度）。取数复用门禁的
    # ``readmission_ban_reason``（单源）：拒因不在豁免列表（env_or_build /
    # below_threshold）即禁，本 run 内 select 会被门拒。空档案留空。
    readmission_banned: tuple[dict[str, Any], ...] = ()
    rounds: tuple[RoundFact, ...] = ()
    effective: dict[str, Any] | None = None
    denials: tuple[dict[str, Any], ...] = ()
    pending_approvals: tuple[str, ...] = ()
    stop_reason: str | None = None
    blocked_reason: str | None = None
    # 控制面此刻在等什么。算子调优的子状态 + 当前待提的那一条提案（动作、缺的参数、
    # 为什么卡在这儿）。**提示词里缺这一段的代价真机付过两次**：一次 agent 跑了 62
    # 步 0 提案，一次它取了一遍 state 就收手——它从提示词里读不出控制面在等它，
    # 而控制面也不会主动说。取自 ``op_machine.pending_proposal``，与规划器同源。
    op_state: str = ""
    pending_action: str = ""
    pending_missing: tuple[str, ...] = ()
    pending_why: str = ""
    # 盘上是否已有该算子已接纳的 plan.json（11-08 件3）。有它而控制面又在等
    # op.plan＝**修订**而非首提——教育面据此渲染「整面复用改参、禁手拼字段集」
    # （真机 r2：0034 手拼丢 align_command、0036 手拼带旧判据静默覆盖回旧版）
    plan_present: bool = False
    # 上一次调起的收尾说明，以及这是第几次调起。
    #
    # **跨调起的接续只能走这条路。** 设计刻意不复用会话（调起序号进 thread_id），
    # 理由是"事实一律从状态投影拉取，跨调起的对话历史只会带来陈旧的既有事实"。那条
    # 推论的前提是**它需要的东西都在投影里**，而"我上次做到哪、下一步打算怎么做"此前
    # 不在——真机上 operator 用 66 步做完准备工作、明确写下"然后落驱动脚本并提案"
    # 就结束了，而下一次调起它看不到这句话，只能从头再来。
    last_note: str = ""
    invocations_used: int = 0
    # 被接纳但执行失败的提案。**这是被反复记为"已知缺口"的那条反馈回路。**
    # 门禁拒绝走 ``policy_denial``，带 rule 与可操作的 hint，agent 读了能改；而执行器
    # 拒绝是**任务失败**，不走那条通道——于是 agent 收到的全部反馈是"提案被接纳"，
    # 而那个动作其实一步没走。真机验出过一次：三条提案 evidence 全给对、门禁放行、
    # 执行器说"缺少算子名"，两个任务以 contract_violation 失败，agent 侧 denied: 0。
    failed_proposals: tuple[dict[str, Any], ...] = ()
    # 本阶段本会话位上被恢复的越轨写入（#31）。**必须投给下一会话**：会话结束时的
    # 隔离恢复是静默的——agent 若不知道自己上次的改动已被恢复，只会照旧认知再写
    # 一遍，然后再次被恢复，直到调起额度耗尽。路径取自 artifact_restored 事件。
    restored_artifacts: tuple[str, ...] = ()
    # 已试过的编辑与实测结果（算子调优专属）。2026-10 真机 #28：continue 后 agent
    # 对上一轮的实测一无所知——state.rounds 只有 delta_pct:-6.377，它看不出那是
    # 变慢 6.4%，于是原样重提了同一份改动。从 ``om.iteration_state`` 同源取数：
    # 提示词里各轮的数字与停止准则判据用的是同一份组装，不是两套口径。
    op_iteration: dict[str, Any] = field(default_factory=dict)
    # 跨会话信箱的未读条目（v7 S1-1 schema；**S2d 已接线**）：三停派窗
    # （#51 量具／#53 采集／#57 净树门）的现形态即信箱的三段阶梯——窗开即有
    # 信，键集 ``INBOX_ENTRY_FIELDS``。S5d 收编统一信箱实体后本字段改指实体，
    # 只换生产者不换键集。
    inbox_unread: tuple[dict[str, Any], ...] = ()
    # 控制面动态任务的在飞清单（v7 S1-1 schema；S2d 接线＝键集冻结）。
    # 与任务行（相位产物的派发账）不同源：动态任务＝修复环/检索这类事件驱动的
    # 后台任务。S2d 时点控制面尚无此类任务源（修复环现形态即上面的停派窗、
    # 检索是会话内同步工具），生产者诚实留空；键集 ``DYNAMIC_TASK_FIELDS``
    # 已冻结，S5d 修复环任务化后在此接源，只填值不改键。
    dynamic_tasks: tuple[dict[str, Any], ...] = ()
    # E′ 共享先验（v7 S3c）：脊柱持有的热点中性文件内容（读自
    # ``round-N/hotspots_neutral.json``，读侧同过词表门——坏件按无先验处理，
    # 不装作新鲜证据）。与 ``candidates``（老 candidates 形态 ``hotspots.json``，
    # G 步的产物）分源分义：先验是**程序面读数**，排序与工具链判断仍在 G。
    # 缺席时为 None；「该不该有」的判断不在投影——材料在不在场由 loads 说。
    hotspots_prior: dict[str, Any] | None = None

    @property
    def missing_facts(self) -> list[str]:
        """出：本阶段本该有、而当前确实没有的事实清单（人话描述）。

        显式列出而非省略：提示词里少一段，AI 不会知道那段本该存在。
        """
        absent: list[str] = []
        if self.baseline_throughput is None:
            absent.append("基线吞吐（baseline/baseline.json 尚未组装）")
        if not self.bench_lock:
            absent.append("度量口径锁定（baseline.json 的 bench_lock）")
        if self.phase in (pm.ATTRIBUTION,) and not self.loads:
            absent.append("本轮采集清单（round-N/profile_manifest.json）")
        # ATTRIBUTION 同列（真机 1.95 r2 实锤）：结转池 schema 合法但无
        # selected 时，归因会话从「缺失事实」里读不出「还差一个 selected」，
        # 两个 fresh 会话连判「件已齐」零提案烧掉自动调起额度。non_operator
        # =true 的池子合法无 selected——那时阶段走非算子路径，缺的不是
        # selected，不列。
        if (
            self.phase in (pm.ATTRIBUTION, pm.OPERATOR_TUNING, pm.REDEPLOY)
            and self.selected is None
            and self.non_operator is not True
        ):
            absent.append(
                "本轮选中候选（round-N/hotspots.json 里 status=selected 的那条）"
            )
        return absent


def project(
    run_dir: Path,
    *,
    phase: str,
    round_no: int,
    store: StateStore | None = None,
) -> StateProjection:
    """把 run 当前状态投成一份扁平数据。

    入：``run_dir`` run 目录、``phase`` 当前阶段、``round_no`` 轮号、``store``
    控制态（给定时补上模型名、待决审批、被拒历史等库内事实）。
    出：:class:`StateProjection`。

    **不抛异常**：产物缺失或损坏时对应字段留空，由 ``missing_facts`` 如实列出。
    投影本身失败会让交接提示整段无法生成，而那时使用者连"缺什么"都看不到。
    """
    run_dir = Path(run_dir)
    round_dir = run_dir / f"round-{round_no}"
    baseline = _json(run_dir / "baseline" / "baseline.json") or {}
    intent = _json(run_dir / "state" / "intent.json") or {}

    proj = StateProjection(
        run_dir=run_dir,
        run_id=run_dir.name,
        model=str(intent.get("model") or ""),
        phase=phase,
        round_no=round_no,
        phase_letters=pm.PHASE_LETTERS.get(phase, ""),
        goal=_goal(intent),
        bench_lock=dict(baseline.get("bench_lock") or {}),
        baseline_throughput=_number(baseline.get("throughput_median")),
        golden_consistency=_number(baseline.get("golden_baseline_consistency")),
        expected_product=handoff.product_path(phase, round_no),
        required_fields=handoff.required_fields(phase),
        proposable=tuple(m.name for m in ac.proposable_in_phase(phase)),
    )

    if proj.expected_product:
        # 产物在盘上时顺手校验（真机 #2）：三个交接产物此前只有 hotspots 的错误
        # 进得了 agent 视图，tuning_result / redeploy_result 已落回但不合规时，
        # 交付一节会照"校验通过"陈述——比不说话更糟，resume 弹回后它手里没有
        # 字段级错误。校验器经 handoff 契约表分发，与谓词层同源，两处不会各判各的。
        product = run_dir / proj.expected_product
        proj.product_present = product.exists()
        if proj.product_present:
            try:
                data = json.loads(product.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                # 读不出/解析不了的文件同样不能报"校验通过"——那等于让 agent 对着
                # 一份坏文件直接 resume 再撞一次门。ValueError 罩住 JSONDecodeError
                # 与编码错误两类。
                proj.schema_errors = (
                    f"{proj.expected_product} 无法读取或解析为 JSON：{exc}",
                )
            else:
                errors, _ = handoff.validate_product(
                    phase, data, path=proj.expected_product, round_no=round_no
                )
                proj.schema_errors = tuple(errors)

    manifest = _json(round_dir / "profile_manifest.json")
    if manifest:
        proj.profile_window_seconds = manifest.get("window_seconds")
        proj.loads = _loads(manifest, round_dir)

    # E′ 共享先验（S3c）：中性文件 IO 单源在 distill（读侧过词表门）。
    # 本地导入循 ``readmission_ban_reason``／``CALIBER_KEYS`` 前例——投影按需
    # 取执行器层的单源读取面，不在模块顶上拉依赖。
    from msagent.tuner_orchestrator.executors import distill

    proj.hotspots_prior = distill.read_neutral(run_dir, round_no)

    hotspots = _json(round_dir / "hotspots.json")
    if hotspots:
        proj.non_operator = bool(hotspots.get("non_operator"))
        all_candidates = [
            c for c in (hotspots.get("candidates") or []) if isinstance(c, dict)
        ]
        proj.candidates_total = len(all_candidates)
        proj.candidates = tuple(_candidate(c) for c in all_candidates[:MAX_CANDIDATES])
        proj.selected = next(
            (
                _candidate(c, full=True)
                for c in all_candidates
                if c.get("status") == "selected"
            ),
            None,
        )

    # AT-4 判死档案（state/rejected_ops.json，由结转单点累积）。逐 op 过门禁
    # 的 ``readmission_ban_reason`` 取禁令——投影若自己照 reason 再判一遍，
    # 豁免口径改天一改，「提示词说可复活、门禁说已判死」就各判各的（本仓
    # 单源纪律：门禁读什么、投影读什么，必须是同一个函数）。
    from msagent.tuner_orchestrator.phases.predicates import readmission_ban_reason

    banned: list[dict[str, Any]] = []
    archive = _json(run_dir / "state" / "rejected_ops.json") or {}
    for op, entry in archive.items():
        if not isinstance(entry, dict):
            continue
        reason = readmission_ban_reason(run_dir, op)
        if reason is not None:
            banned.append({"op": op, "round": entry.get("round"), "reason": reason})
    proj.readmission_banned = tuple(banned)

    proj.rounds = _rounds(run_dir, round_no)
    proj.effective = _json(run_dir / "state" / "effective_state.json")
    proj.service = _service(run_dir)
    proj.noise = _noise(run_dir)

    # 算子调优的迭代历史。edit_round 取控制面 ``state/op-r{N}.json``——那个文件是
    # 唯一事实源（真机 #28b：意图体自带 edit_round 被照收，产物写错了轮目录）；
    # goal_pct 与协调器喂冻结同源（intent.goal.target_gain_pct，用户显式收益
    # 目标，真机账 #4）——非正数在 iteration_state 里按未配置处理，脚本退回
    # 噪声带判达标
    if proj.phase == pm.OPERATOR_TUNING and proj.selected is not None:
        from msagent.tuner_orchestrator.phases import op_machine as om

        op = str(proj.selected.get("op") or "")
        op_state = _json(run_dir / "state" / f"op-r{round_no}.json") or {}
        goal_cfg = intent.get("goal")
        proj.op_iteration = om.iteration_state(
            round_dir / "tuning" / op,
            edit_round=int(op_state.get("edit_round") or 1),
            goal_pct=goal_cfg.get("target_gain_pct")
            if isinstance(goal_cfg, dict)
            else None,
        )

    # CANN 源码自动克隆的预授权状态。**现读而非让 AI 去现读**——投影本身就是现读，
    # 而"禁止凭会话记忆断言授权状态"这条规则，由控制面直接给出值比叮嘱它去查更稳。
    resolved = _json(run_dir / "baseline" / "resolved.json") or {}
    tuning = resolved.get("tuning")
    if isinstance(tuning, dict) and "cann_auto_clone" in tuning:
        proj.cann_auto_clone = bool(tuning.get("cann_auto_clone"))
    if hotspots:
        proj.cann_clone_grant = hotspots.get("cann_clone_grant")

    if store is not None:
        _from_store(proj, store)
    _pending(proj, run_dir, round_no, store)
    return proj


def _pending(
    proj: StateProjection,
    run_dir: Path,
    round_no: int,
    store: StateStore | None,
) -> None:
    """入：``proj`` 投影、``run_dir``、``round_no``、``store``。出：无（补上"在等什么"）。

    **与规划器同源**：调的是规划器自己用的那个 ``pending_proposal``，而不是在这里
    照它的条件再写一遍。写两遍的后果不是报错，是"规划器要 A 而提示词说给 B"，双方
    各自等对方。

    读的两份事实与 ``Coordinator._op_facts`` 取自同样的位置（子状态在
    ``state/op-r{N}.json``，计划在 ``round-N/tuning/<op>/plan.json``）；选不出算子时
    直接返回——那时该提的是归因那边的事，不是本函数的职责。
    """
    from msagent.tuner_orchestrator.phases import op_machine as om

    if proj.phase != pm.OPERATOR_TUNING:
        return
    op_state = _json(run_dir / "state" / f"op-r{round_no}.json") or {}
    proj.op_state = str(op_state.get("op_state") or om.OP_BASELINE)

    op = str((proj.selected or {}).get("op") or "")
    plan_path = run_dir / f"round-{round_no}" / "tuning" / op / "plan.json"
    plan = _json(plan_path) if op else None
    proj.plan_present = isinstance(plan, dict)

    refusal = None
    bench = None
    prof = None
    gate = None
    edit_refusal: dict[str, Any] | None = None
    if store is not None:
        # plan 被执行器拒收的事实与协调器同一份算法（``om.active_plan_refusal``）：
        # 规划器据它停派、这里据它渲染"在等什么"。各写一份会漂移成"规划器在等 A
        # 而提示词说提 B"——那是这条反馈回路要堵的原始缺口
        if op:
            refusal = om.active_plan_refusal(
                store.events(event_type="op_plan_refused"),
                plan_path,
                round_no=round_no,
            )
            # 量具自爆窗口（#51）同一条纪律：协调器 ``_op_facts`` 与这里共用
            # ``om.bench_failure_state``，规划器停派读冻结值、这里读盘上现场
            # ——漏了它，agent 在量具两连败时收不到「在等什么」，停泊文案与
            # 提示词各说各话
            bench = om.bench_failure_state(
                store.tasks_by_state("failed"),
                plan_path,
                op,
                round_no=round_no,
            )
            # 采集通道自爆窗口（#53）同一条纪律：``om.prof_failure_state`` 共用，
            # 规划器停派读冻结值、这里读盘上现场——漏了它，agent 在采集两连败
            # 开窗时收不到「在等什么」（r004 实锤的正是这种互等：尾行进了
            # 渲染面却无人消费）
            prof = om.prof_failure_state(
                store.tasks_by_state("failed"),
                plan_path,
                op,
                round_no=round_no,
            )
            # op.edit 拒收（#56）：同一取数口 om.last_edit_refusal，与协调器停泊文案
            # 共用——pending 面不感知拒收，下段会话照「在等 op.edit」原样重提
            edit_refusal = om.last_edit_refusal(
                store, phase=proj.phase, round_no=round_no
            )
        # 净树门拒收窗（#57）同一条纪律：``om.gate_failure_state`` 共用——
        # 协调器侧实盘复核后停派，这里不实盘（投影没有执行器依赖），有章
        # 即渲染；树已净、复测落定前的短窗内多渲染一句「等回退」，等待项
        # 文案预教了「树已净则无需动作」，无害。不设 op 守卫与协调器同形：
        # 拒收章属于轮内现场，不随选中的算子走
        gate = om.gate_failure_state(
            store.tasks_by_state("failed"),
            round_no=round_no,
        )
        # 信箱未读面（v7 S2d 接线）：三个停派窗就是 denial-inbox 的现形态——
        # 窗开即有信。与 pending 段的分工：pending 是「下一提案怎么写」的叙事
        # 面，这里是「邮箱里躺着什么」的结构面（一窗一行，键集
        # ``INBOX_ENTRY_FIELDS``），修法细节仍在 pending。S5d 收编统一信箱实体
        # 后，这里只换生产者不换键集
        mail: list[dict[str, Any]] = []
        if bench and bench["window"]:
            mail.append(
                {
                    "kind": "bench_broken",
                    "op": op,
                    "summary": f"基准量具连败 {bench['strikes']} 次，停派等修量具",
                    "tails": tuple(bench["tails"]),
                }
            )
        if prof and prof["window"]:
            mail.append(
                {
                    "kind": "prof_broken",
                    "op": op,
                    "summary": f"采集连败 {prof['strikes']} 次，停派等修 msopprof_args",
                    "tails": tuple(prof["tails"]),
                }
            )
        if gate:
            mail.append(
                {
                    "kind": "gate_refused",
                    "op": op,
                    "summary": (
                        f"净树门拒收（现场未净：{gate['site']}），停派等回退"
                    ),
                    "tails": tuple(gate["tails"]),
                }
            )
        proj.inbox_unread = tuple(mail)

    # 错通道形态的两项与冻结同一取数口（``om.profile_form_facts``，plan.json
    # mtime 纪元键控）：规划器经白名单别名读冻结值，这里读盘上现场——同一份
    # 事实两个入口。漏了这项，agent 会话在错通道停采时收不到「在等什么」，
    # 而 pending_proposal 的 docstring 记的正是这种两头互等
    present, has_pipe = (
        om.profile_form_facts(plan_path.parent) if op else (False, False)
    )
    # 机器段两锚点同理（``om.baseline_anchor_facts``）：pending 的基线段/采集段
    # 按 scope 与 baseline 读数分流，这里不读盘传过去＝读一个没人写的键——
    # 基线已齐时会话永远收不到「在等 msopprof_args」的文案
    scope_present, baseline_present = (
        om.baseline_anchor_facts(plan_path.parent) if op else (False, False)
    )
    pending = om.pending_proposal(
        {
            "op_state": proj.op_state,
            "op_plan": plan or {},
            "op_refusal": refusal,
            "scope_present": scope_present,
            "baseline_present": baseline_present,
            "op_msopprof_present": present,
            "op_profile_has_pipe_csv": has_pipe,
            "op_bench_window": bool(bench and bench["window"]),
            "op_bench_tails": tuple(bench["tails"]) if bench else (),
            "op_prof_window": bool(prof and prof["window"]),
            "op_prof_tails": tuple(prof["tails"]) if prof else (),
            # 净树门拒收窗（#57）：一败即窗（确定性失败），有章即开——与协调器
            # extra 三键同键名同语义，pending_proposal 的渲染分支从这两处取
            # 的是同一份事实
            "op_gate_window": bool(gate),
            "op_gate_trees": gate["site"] if gate else "",
            "op_gate_tails": tuple(gate["tails"]) if gate else (),
        },
        # 拒收感知（#56）：op.edit 的指纹校验在会话结束后才跑，被拒会话读不到自己
        # 的拒绝，下段会话的「控制面此刻在等什么」若无条件说等 op.edit，它会照做
        # 重提再吃同一个拒——pending 面与提交门互指成环（serial 26 实锤）。
        # 事实经 om.last_edit_refusal 取，与失败提案节同一单点
        edit_refusal=edit_refusal,
    )
    if pending is None:
        return
    proj.pending_action = pending.action
    proj.pending_missing = pending.missing
    proj.pending_why = pending.why


# ---------------------------------------------------------------- 内部


def _json(path: Path) -> dict[str, Any] | None:
    """入：``path`` 文件路径。出：解析后的 JSON 对象；不可读或非对象时为 None。"""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _number(value: Any) -> float | None:
    """入：``value`` 任意值。出：其数值；非数值（含 bool）时为 None。"""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def _goal(intent: dict[str, Any]) -> dict[str, Any]:
    """入：``intent`` 意图产物。出：目标与预算的摘要。"""
    goal = intent.get("goal") or {}
    return {
        "mode": intent.get("mode"),
        "target_gain_pct": goal.get("target_gain_pct")
        if isinstance(goal, dict)
        else None,
        "budget_minutes": intent.get("budget_minutes"),
        "max_rounds": intent.get("max_rounds"),
        "user_goal": intent.get("user_goal"),
    }


def _loads(manifest: dict[str, Any], round_dir: Path) -> tuple[LoadFact, ...]:
    """入：``manifest`` 采集清单、``round_dir`` 本轮目录。出：各负载的交付件事实。

    连 ``ASCEND_PROFILER_OUTPUT`` 的**物理路径**一并取出：rank 目录名带 PID 与
    时间戳（如 ``rank0_16047_20261019082550393_ascend_pt``），不给路径的话 AI 要
    自己 find 一阵——而这个事实投影手里本来就有。
    """
    raw = manifest.get("loads")
    if not isinstance(raw, dict):
        return ()
    facts: list[LoadFact] = []
    for name, info in sorted(raw.items()):
        if not isinstance(info, dict):
            continue
        completeness = info.get("rank_completeness")
        truncated: tuple[str, ...] = ()
        rank_note: str | None = None
        if isinstance(completeness, dict):
            truncated = tuple(
                str(r)
                for r in (completeness.get("truncated") or [])
                if isinstance(r, str)
            )
            note_value = completeness.get("note")
            rank_note = note_value if isinstance(note_value, str) else None
        facts.append(
            LoadFact(
                name=str(name),
                ok=bool(info.get("ok")),
                parsed=bool(info.get("parsed")),
                missing=tuple(str(m) for m in (info.get("missing") or [])),
                # 已落盘的交付件清单。采集校验把它同时记在每个负载条目的 present 与
                # 顶层的 deliverables_by_load 里，两处取其一即可
                present=tuple(
                    str(f)
                    for f in (
                        info.get("present")
                        or (manifest.get("deliverables_by_load") or {}).get(name)
                        or []
                    )
                ),
                # 截断 rank 摘出归因输入（刀③ 刀D）：名单来自 manifest（采集校验的
                # 判定），不在这里重算——投影与校验各判一套必漂移
                output_dirs=_output_dirs(round_dir, str(name), excluded=truncated),
                truncated_ranks=truncated,
                rank_note=rank_note,
            )
        )
    return tuple(facts)


def _output_dirs(
    round_dir: Path, load_name: str, *, excluded: tuple[str, ...] = ()
) -> tuple[str, ...]:
    """入：``round_dir`` 本轮目录、``load_name`` 负载名、``excluded`` 摘出的
    rank 目录名（采集截断名单）。
    出：该负载各 rank 的 ``ASCEND_PROFILER_OUTPUT`` 相对路径（相对 run 目录）。

    ``excluded`` 里的 rank 不渲染——它们是采集校验判定的截断 rank（TP 锁步下
    计数分叉＝截断假象），进归因视野只会把假象当发现（30B round-1 实锤）。
    数据不删：盘上仍在，manifest 的 rank_completeness 留着判定依据。
    """
    raw = round_dir / "profiling" / load_name / "raw"
    if not raw.is_dir():
        return ()
    found: list[str] = []
    try:
        for rank_dir in sorted(raw.iterdir()):
            if rank_dir.name in excluded:
                continue
            output = rank_dir / "ASCEND_PROFILER_OUTPUT"
            if output.is_dir():
                found.append(output.relative_to(round_dir.parent).as_posix())
    except OSError:
        return ()
    return tuple(found)


def _candidate(raw: dict[str, Any], *, full: bool = False) -> dict[str, Any]:
    """入：``raw`` 候选条目、``full`` 是否带全部归因字段。
    出：候选摘要；``full`` 为真时附 shape 清单与能力映射等调优所需字段。

    摘要附结转标记（#32）：``rejected_in_round`` / ``reject_reason`` 只在换轮
    结转标过的条目上出现，``located`` 只在已定位的条目上出现——提示词据此告诉
    AT 会话哪条是被拒结转（状态词之外还有"哪轮、为何"）、哪条已带着源码定位
    不必重跑 locate。env_or_build 弃掉的还带 ``reject_detail``（基准失败末行，
    #51）；杠下降级的还带 ``reject_facts``（实测读数与 patch 定位，2a 杠下
    不丢档）——真机实锤：证据不在渲染面＝不存在。
    """
    summary: dict[str, Any] = {
        "op": raw.get("op"),
        "source": raw.get("source"),
        "dsl": raw.get("dsl"),
        "status": raw.get("status"),
        "score_pct": raw.get("score_pct"),
    }
    if raw.get("rejected_in_round") is not None:
        summary["rejected_in_round"] = raw.get("rejected_in_round")
        summary["reject_reason"] = raw.get("reject_reason")
        if raw.get("reject_detail"):
            summary["reject_detail"] = raw.get("reject_detail")
        if isinstance(raw.get("reject_facts"), dict):
            summary["reject_facts"] = raw.get("reject_facts")
    if raw.get("source_path"):
        summary["located"] = True
    if not full:
        return summary
    summary.update(
        {
            "source_path": raw.get("source_path"),
            "shapes_topn": raw.get("shapes_topn"),
            "capability": raw.get("capability"),
            "suspected_bound": raw.get("suspected_bound"),
            "e2e_ceiling": raw.get("e2e_ceiling"),
            "prior_rounds": raw.get("prior_rounds"),
        }
    )
    return summary


def _rounds(run_dir: Path, round_no: int) -> tuple[RoundFact, ...]:
    """入：``run_dir`` run 目录、``round_no`` 当前轮号。出：历史各轮的裁决摘要。

    倒序取最近若干轮：历史越久参考价值越低，而提示词长度有限。
    """
    facts: list[RoundFact] = []
    for index in range(round_no, 0, -1):
        data = _json(run_dir / f"round-{index}" / f"round-{index}.json")
        if not data:
            continue
        e2e = data.get("e2e") or {}
        facts.append(
            RoundFact(
                round_no=index,
                op=str(data.get("selected_op") or ""),
                gain_vs_baseline_pct=_number(e2e.get("gain_vs_baseline_pct")),
                gain_vs_last_effective_pct=_number(
                    e2e.get("gain_vs_last_effective_pct")
                ),
                action=data.get("action"),
                status=str(data.get("status") or ""),
            )
        )
        if len(facts) >= MAX_ROUNDS:
            break
    return tuple(reversed(facts))


def _service(run_dir: Path) -> dict[str, Any]:
    """入：``run_dir`` run 目录。出：服务现场事实；未登记时为空字典。

    归因基本只读文件，但**调优与回灌会真的碰服务**——那两个阶段的提示词里没有服务
    事实是个缺口：AI 不知道服务在哪个端口、能不能发请求、能不能重启。租约由控制面
    持有，故"可以用、不要停"这件事必须说清。
    """
    lease = _json(run_dir / "baseline" / "service_lease.json")
    if not lease or not lease.get("pid"):
        return {}
    return {
        "pid": lease.get("pid"),
        "pgid": lease.get("pgid"),
        "port": lease.get("port"),
        "npu_devices": lease.get("npu_devices"),
        "stop_command": lease.get("stop_command"),
        "pid_namespace": lease.get("pid_namespace"),
    }


def _noise(run_dir: Path) -> dict[str, Any]:
    """入：``run_dir`` run 目录。出：基线侧的噪声水平；无汇总时为空字典。

    离散度决定了多大的差异才可归因。真机实测跨轮离散度可达 8.61%，意味着小于约 9%
    的 E2E 差异无法与噪声区分——**这个数不投给 AI，它就会拿 5% 的提升当收益报**。
    """
    summary = _json(run_dir / "baseline" / "e2e" / "perf_summary.json")
    if not summary:
        return {}
    spread = _number(summary.get("spread_pct"))
    data: dict[str, Any] = {"rounds": summary.get("rounds")}
    if spread is not None:
        data["spread_pct"] = spread
    loads = summary.get("host_loadavg_rounds")
    if loads:
        data["host_loadavg_rounds"] = loads
    return data


def _from_store(proj: StateProjection, store: StateStore) -> None:
    """入：``proj`` 投影、``store`` 控制态。出：无（就地补上库内事实）。"""
    run = store.get_run()
    if run:
        proj.model = str(run.get("model") or proj.model)
        proj.stop_reason = run.get("stop_reason")
    proj.pending_approvals = tuple(
        str(row.get("approval_id")) for row in store.pending_approvals()
    )
    # 被拒历史：AI 自纠的依据，只取最近几条——更早的要么已改正，要么反复撞同一道门
    denials: list[dict[str, Any]] = []
    for row in store.events(event_type="policy_denial"):
        payload = row.get("payload") or {}
        denials.append(
            {
                "rule": payload.get("rule"),
                "hint": payload.get("hint"),
                "action": payload.get("action_name"),
            }
        )
    proj.denials = tuple(denials[-MAX_DENIALS:])

    # 本阶段本轮的调起次数与上一次的收尾说明。**只取本阶段本轮的**：别的阶段留下的
    # 收尾说明与此刻无关，而无关的上下文会被当成指示。
    #
    # **次数必须按代码版本分段**，与协调器那边同一个分界点（``state/code_id.json``
    # 的 ``since``）。第一版漏了这一步，于是同一个数有了两个答案：协调器算出
    # ``attempt: 1``（分段后），而提示词渲染"第 5 次、还剩 0 次"（全部历史）——真机
    # 上 agent 因此收到"这是最后一次、不要再做准备工作"，而实际它还有两次额度。
    # 这个数会直接改变它的行为，所以不是显示问题。
    from msagent.tuner_orchestrator.state import codeid

    # #56：failed_proposals 改经 om.agent_task_failures 单点取数（与 pending
    # 拒收感知、why_denied task 层同一口）
    from msagent.tuner_orchestrator.phases import op_machine as om

    since = ""
    record = _json(codeid.state_path(proj.run_dir))
    if isinstance(record, dict):
        since = str(record.get("since") or "")
        # **装了新版之后要立刻算对，而不是等下一次 resume。** 落盘的分界点是上一次
        # 运行时记下的；``handoff-prompt`` 不构造协调器（它承诺不改动任何状态），
        # 故身份变了它读到的仍是旧分界点，于是又会多算。此处现读一次身份：不一致就
        # 按"此刻"算——这与协调器下次观察时会写下的值等价，但不落盘。
        current = codeid.compute().get("code_id")
        if current != codeid.UNKNOWN and record.get("code_id") != current:
            from datetime import datetime, timezone

            since = datetime.now(timezone.utc).isoformat()
    invoked = codeid.rows_since(
        [
            row
            for row in store.events(event_type="agent_invoked")
            if row.get("phase") == proj.phase
            and int(row.get("round_no") or 0) == proj.round_no
        ],
        since,
        keys=("ts",),
    )
    proj.invocations_used = len(invoked)
    # **收尾说明不按分界点过滤，这处不对称是有意的。** 额度是一道护栏，它要防的是
    # "同一份代码反复调起而毫无进展"，故换了代码就重新起算；而上次留下的工作计划与
    # 它写出来的文件不会因为控制面升级而消失。按分界点过滤它等于每次升级都让 agent
    # 从头再来一遍，而那恰好是这一节要消除的事。
    # 被接纳但执行失败的提案：只取本阶段本轮、且确实由提案路由出来的任务
    # （``origin`` 为 agent）。协调器直派的任务失败与提案方无关，混进来会让它去改
    # 一件它改不了的事。过滤经 ``om.agent_task_failures`` 单点取数（#56）：此处、
    # pending 的拒收感知、``why_denied`` 的 task 层补全三处共用一个过滤——各写一份
    # 会漂成「提示词说被拒、停泊文案说在等、查询面说无事发生」，serial 26 的会话
    # 正是照后两者自评「红线全守」的
    proj.failed_proposals = tuple(
        {
            "kind": row.get("kind"),
            "error": row.get("error"),
            "error_class": row.get("error_class"),
        }
        for row in om.agent_task_failures(
            store, phase=proj.phase, round_no=proj.round_no, limit=MAX_DENIALS
        )
    )
    for row in reversed(store.events(event_type="agent_finished")):
        if row.get("phase") != proj.phase:
            continue
        if int(row.get("round_no") or 0) != proj.round_no:
            continue
        note = str((row.get("payload") or {}).get("last_message") or "")
        if note.strip():
            proj.last_note = note.strip()
        break
    # UPDATE_NOTE 是 agent 刻意写的交接摘要（``intent_update_note`` 事件，内容在
    # ``handoff_memory``：旧形态纯文本／v7 S2d 起五字段结构化对象，渲染见
    # ``_render_handoff_memory``）。router 应承过"交接摘要已记录，下一轮装配时
    # 带上"，但此前没有任何代码读这类事件——摘要写了即沉底，真机 a16 想给下一轮
    # 留口径引导时踩的就是这条断路。有刻意摘要时它优先于 agent_finished 的顺带
    # 收尾语：多花一步写下的就是要被下一轮看到的，不能被最后一句"已完成"盖掉。
    for row in reversed(store.events(event_type="intent_update_note")):
        if row.get("phase") != proj.phase:
            continue
        if int(row.get("round_no") or 0) != proj.round_no:
            continue
        note = _render_handoff_memory(
            (row.get("payload") or {}).get("handoff_memory")
        )
        if note.strip():
            proj.last_note = note.strip()
        break
    # 会话结束时的越轨写入恢复（#31）：同轮同阶段的恢复记录按路径去重（同一路径
    # 多次越轨只说一次，事件流里另有全量），让下一会话知道"上次写的那些没生效"
    proj.restored_artifacts = tuple(
        dict.fromkeys(
            str((row.get("payload") or {}).get("path") or "")
            for row in store.events(event_type="artifact_restored")
            if row.get("phase") == proj.phase
            and int(row.get("round_no") or 0) == proj.round_no
            and (row.get("payload") or {}).get("path")
        )
    )


def _render_handoff_memory(memory: object) -> str:
    """入：``handoff_memory`` 原值——纯字符串（旧形态）或五字段对象（v7 S2d
    结构化回账）。出：渲染进 ``last_note`` 的文本。

    结构化形态按 ``im.HANDOFF_NOTE_FIELDS`` 固定序逐字段渲染；缺位如实标注
    「未填」而不是跳过——这份摘要写给下一轮会话，缺哪块信息比整齐更重要
    （提交门拦缺字段，能走到这里的缺口只来自门禁覆盖不到的旧档，照实呈现）。
    读侧不猜不拒：非字符串非字典的形态按 ``str()`` 呈现原样，拒收在提交门
    （``policy.gate`` 的 ``malformed_handoff_note``）。
    """
    if isinstance(memory, dict):
        from msagent.tuner_orchestrator.intents import model as im

        lines = []
        for key in im.HANDOFF_NOTE_FIELDS:
            value = memory.get(key)
            rendered = "（未填）" if value in (None, "") else str(value)
            lines.append(f"{key}: {rendered}")
        return "\n".join(lines)
    return str(memory or "")
