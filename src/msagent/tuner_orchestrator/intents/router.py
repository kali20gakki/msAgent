"""Intent 路由：把校验通过的提交转成任务，或答复只读请求。

**路由不执行。** 它只产出"该派什么任务"或"要读的那份数据"，派发仍由派发层做——
这样"AI 想做什么"与"系统实际做了什么"始终是两条可分别审计的记录，而不是一条。

四种去向：

===================  ==========================================================
``PROPOSE_ACTION``   转成一个 ``Task``，资源与副作用**取自动作目录**而非提案内容
``SUBMIT_RESULT``    登记产物（校验由阶段谓词做，此处只登记"它声称交了什么"）
``REQUEST``          就地答复只读数据，**不产生任务**
其余                 只记事件（ESCALATE / UPDATE_NOTE / ABORT）
===================  ==========================================================

**资源与副作用一律查目录，不信提案。** 提案里若能自带 ``requires_resources``，
AI 就能声明"我不需要卡"从而绕开租约互斥——那会让两个占卡任务同时跑。目录是单一
事实源，这是它存在的理由之一。

**被拒不是异常。** 软拒绝写 ``policy_denial`` 事件并返回理由，不抛、不进 BLOCKED、
不计入失败。事件被状态投影读走，下一轮装配进提示词——这条回路闭合了，AI 才能自纠。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from msagent.tuner_orchestrator.intents import model as im
from msagent.tuner_orchestrator.phases import model as pm
from msagent.tuner_orchestrator.phases import op_machine as om
from msagent.tuner_orchestrator.policy import actions as ac
from msagent.tuner_orchestrator.policy import gate as pg
from msagent.tuner_orchestrator.state.artifacts import MAX_BACKUP_BYTES
from msagent.tuner_orchestrator.tasks.model import Task, make_task_id

if TYPE_CHECKING:
    from msagent.tuner_orchestrator.state.artifacts import ArtifactStore
    from msagent.tuner_orchestrator.state.store import StateStore

__all__ = ["RouteResult", "route"]

# 由 intent 产出的任务的来源标记。派发层与审计据它区分"协调器直派"与"AI 提案"，
# 而契约测试据它核对"intent 是 AI 唯一的写路径"。
AGENT_ORIGIN = "agent"


@dataclass
class RouteResult:
    """一次路由的结果。

    四者互斥：``denial`` 非空表示被软拒绝；否则 ``task`` / ``payload`` /
    ``recorded`` 三者之一有值。``warning`` 与四者正交：接纳的同时附带的告诫
    （已登记产物有越轨改动时给记类/读类提交的——纠错通道不能被门自己堵死）。
    """

    intent_id: str
    accepted: bool
    task: Task | None = None
    payload: dict[str, Any] | None = None
    recorded: bool = False
    denial: pg.PolicyDecision | None = None
    detail: str = ""
    warning: str = ""

    @property
    def observation(self) -> str:
        """出：回灌给 AI 的文本；通过时为空串。"""
        return self.denial.observation() if self.denial is not None else ""


def route(
    intent: im.Intent,
    *,
    store: StateStore,
    round_no: int | None = None,
    available_evidence: set[str] | None = None,
    reader: Any = None,
    op_state: str | None = None,
    artifacts: ArtifactStore | None = None,
    product_errors: list[str] | None = None,
) -> RouteResult:
    """校验并路由一条 intent。

    入：``intent`` 提交内容、``store`` 控制态（记事件与登记产物）、``round_no``
    当前轮号（缺省取 intent 自带）、``available_evidence`` 当前可引用的证据字段集合、
    ``reader`` 只读数据提供者（答复 ``REQUEST``，见
    :mod:`~msagent.tuner_orchestrator.agents.context_tools`）、``op_state`` 当前
    算子子状态（OPERATOR_TUNING 专用，缺省不查）、``artifacts`` 产物库
    （给了才查已登记产物守卫，见下方；不给则保持纯路由行为）、
    ``product_errors`` 当前阶段回传产物的校验错误清单（非空=产物被拒收中，
    OPERATOR_TUNING 专用，缺省不查）。
    出：:class:`RouteResult`。

    **不抛异常。** 非法提交是常态输入，必须能被记录——"提了什么、为什么被拒"正是
    要留痕的东西。
    """
    round_no = round_no if round_no is not None else intent.round_no

    store.append_event(
        "intent_submitted",
        {
            "intent_id": intent.intent_id,
            "intent_type": intent.intent_type,
            "action_name": intent.action_name or None,
            "fingerprint": intent.fingerprint(),
        },
        phase=intent.phase,
        round_no=round_no,
    )

    # 产物拒收冻结门（真机 1.95 attempt 2）：回传产物被 schema 拒收期间，agent
    # 被调起的唯一使命是修正该产物——但它拿着拒因自由发挥去了：一发 20 分钟
    # 大脑轮+提交 op.plan（新口径触发 caliber reset，已接纳的 edit 被回退），
    # 全程没碰 tuning_result.json。提示词的「照下列字段改正即可」是软约束，
    # 这里把提案通道硬冻住，让自由发挥无路可走；产物补合规后本门自动解除。
    # SUBMIT_RESULT/REQUEST/记类不拦——纠错通道不能被这道门自己堵死。
    # 「以 intent_type=SUBMIT_RESULT 提交」半句是 10-30 真机补的（serial 4：文案
    # 只写「重新提交（SUBMIT_RESULT）」时，agent 照字面把它当动作名塞进
    # PROPOSE_ACTION 再撞目录门——两个轴同两个名，16 turns 认知税）
    if (
        product_errors
        and intent.intent_type == im.PROPOSE_ACTION
        and intent.phase == pm.OPERATOR_TUNING
    ):
        shown = product_errors[:3]
        more = len(product_errors) - len(shown)
        denial = pg.PolicyDenial(
            "product_rejected_freeze",
            f"本候选的回传产物被校验拒收（{len(product_errors)} 项错误），提案通道"
            "冻结至它补合规。你被调起的唯一使命是修正该产物，并以 "
            "intent_type=SUBMIT_RESULT 重新提交——SUBMIT_RESULT 是独立意图类型"
            "（intent_type），不是动作名（action_name），不要塞进 PROPOSE_ACTION "
            "的 action_name；payload 必填字段：artifact_type、path。此刻不要提"
            f"任何新提案：新计划会触发口径重置，把已接纳的改动回退。错误清单："
            f"{'；'.join(shown)}"
            + (f" 等 {more} 项" if more > 0 else "")
            + "（完整清单见交付要求一节与 events/events.jsonl）",
            "action_name",
        )
        frozen = pg.PolicyDecision(allowed=False, denials=(denial,))
        _record_denials(intent, frozen, store, round_no)
        return RouteResult(
            intent.intent_id,
            accepted=False,
            denial=frozen,
            detail=frozen.observation(),
        )

    # 子状态门：候选已收口（ACCEPT/REJECT 无出边）后，新提案不会被机器消费——
    # 落盘即孤儿（真机 #29：两轮 resume 的 op.edit 全部白写，还把树弄脏）。出口
    # 只有阶段层的调优结论，在这里把方向说死，让 agent 下一轮自纠。
    # **这道门放在准入层之前**（#30）：准入层的"本阶段可提案"清单是阶段口径，
    # 收口态下会列出 op.edit 等实际已被这道门挡死的动作——真机 a30 提
    # SUBMIT_RESULT 动作名，被目录拒词引向 op.edit，白撞一次。收口态里任何
    # PROPOSE_ACTION 的答案只有一个，先于目录检查给出
    if (
        intent.intent_type == im.PROPOSE_ACTION
        and intent.phase == pm.OPERATOR_TUNING
        and op_state in (om.ACCEPT, om.REJECT)
    ):
        # 字段名从 handoff 契约逐行取首词，不另立清单（与 op_machine 终态文案
        # 同一条"单源"纪律；缩进行是续述不是字段，跳过）
        from msagent.tuner_orchestrator.phases import handoff

        names = "、".join(
            line.split()[0]
            for line in handoff.required_fields(pm.OPERATOR_TUNING)
            if line and not line.startswith(" ")
        )
        denial = pg.PolicyDenial(
            "op_candidate_closed",
            f"当前候选的子状态是 {op_state}（已收口），它的任何新提案都不会被执行"
            "或判定。请提交本候选的调优结论：SUBMIT_RESULT（artifact_type="
            f"tuning_result），必填字段 {names}——逐项说明见「控制面此刻在等什么」"
            "一节（round 须等于所在目录的轮号）。控制面据此转次候选或进入回灌",
            "action_name",
        )
        closed = pg.PolicyDecision(allowed=False, denials=(denial,))
        _record_denials(intent, closed, store, round_no)
        return RouteResult(
            intent.intent_id,
            accepted=False,
            denial=closed,
            detail=closed.observation(),
        )

    # 已登记产物守卫（#31）：agent 的文件工具不经 intent 通道，改写已登记产物不会
    # 在写入时被拦——这里在它必经的下一次控制面交互上给出反馈。写类提交（提案/
    # 产物）在改动未清理前拒收，此刻它还握着笔，能照 hint 从登记副本恢复或改走
    # UPDATE_NOTE；记类（UPDATE_NOTE/ESCALATE/ABORT）与 REQUEST 放行但附
    # warning——纠错通道不能被这道门自己堵死。口径与协调器的 tamper 门同一把尺：
    # 同轮登记、同体量上限、缺失不算改动（缺失的语义归各阶段门禁）。#31 的教训
    # 正是反馈到得太晚：写入全程无拦，会话已结束门禁才在 574 拦下，agent 带着
    # 错误认知退场，op_converged=true 被自己的证据文件卡死在出口前。
    out_of_channel = _out_of_channel_notes(store, round_no, artifacts)
    warning = ""
    if out_of_channel:
        if intent.intent_type in (im.PROPOSE_ACTION, im.SUBMIT_RESULT):
            denial = pg.PolicyDenial(
                "artifact_modified_out_of_channel",
                "已登记产物与登记摘要不符，写入类提交暂不接纳："
                + "；".join(out_of_channel)
                + "。已登记产物不可改写——勘误/补充进 UPDATE_NOTE；若改动出自"
                "你手，用文件工具把登记副本（state/artifact-backup/ 下同名路径）"
                "拷回原位再重提；非你所为用 ESCALATE 报告。",
                "path",
            )
            blocked = pg.PolicyDecision(allowed=False, denials=(denial,))
            _record_denials(intent, blocked, store, round_no)
            return RouteResult(
                intent.intent_id,
                accepted=False,
                denial=blocked,
                detail=blocked.observation(),
            )
        warning = (
            "注意：已登记产物与登记摘要不符（"
            + "；".join(out_of_channel)
            + "）。已登记产物不可改写——勘误/补充进 UPDATE_NOTE；写入类提交在"
            "改动清理前会被拒收。"
        )

    decision = pg.validate_intent(intent, available_evidence=available_evidence)

    if not decision.allowed:
        _record_denials(intent, decision, store, round_no)
        return RouteResult(
            intent.intent_id,
            accepted=False,
            denial=decision,
            detail=decision.observation(),
        )

    if intent.intent_type == im.PROPOSE_ACTION:
        result = _to_task(intent, store, round_no)
    elif intent.intent_type == im.SUBMIT_RESULT:
        result = _register_product(intent, store, round_no)
    elif intent.intent_type == im.REQUEST:
        result = _answer_request(intent, store, round_no, reader)
    else:
        result = _record_only(intent, store, round_no)
    result.warning = warning
    return result


# ---------------------------------------------------------------- 分支


def _to_task(intent: im.Intent, store: StateStore, round_no: int) -> RouteResult:
    """入：``intent`` 已通过校验的提案。出：带任务的路由结果。

    资源、副作用与超时**全部取自动作目录**：提案只能决定"做什么"与"用什么参数"，
    不能决定"占什么资源"。否则 AI 声明一句"我不需要卡"就绕开了租约互斥。
    """
    meta = ac.action(intent.action_name)
    assert meta is not None  # 准入层已验过存在性
    args = intent.payload.get("args")
    params = dict(args) if isinstance(args, dict) else {}
    # 轮号由控制面绑定进参数（#32）：执行器按 ``params["round_no"]`` 定产物目录
    # （proposal.py 的 ``_round_dir`` 缺省 1——不带就写错轮），且幂等键由参数
    # 派生，注入后天然含轮——旧轮的同参成功记录不再顶新轮的派发门（#27 家族
    # 的跨轮形态）。绑定值覆盖自报值，与"阶段轮号不由 payload 自报"同一纪律
    params["round_no"] = round_no

    task = Task(
        task_id=make_task_id(round_no, meta.name, _next_seq(store, round_no)),
        kind=meta.name,
        phase=intent.phase,
        round_no=round_no,
        params=params,
        requires_resources=list(meta.requires_resources),
        side_effects=list(meta.side_effects),
        # 时间定价来自目录，用于阶段预算核算；0 表示不另设超时，由派发层默认值兜
        timeout_sec=int(meta.typical_runtime_min * 60)
        if meta.typical_runtime_min
        else 0,
        origin=AGENT_ORIGIN,
        origin_intent_id=intent.intent_id,
    )
    store.append_event(
        "intent_accepted",
        {
            "intent_id": intent.intent_id,
            "task_id": task.task_id,
            "kind": meta.name,
            "evidence": list(intent.evidence),
        },
        phase=intent.phase,
        round_no=round_no,
    )
    return RouteResult(intent.intent_id, accepted=True, task=task)


def _register_product(
    intent: im.Intent, store: StateStore, round_no: int
) -> RouteResult:
    """入：``intent`` 产物提交。出：路由结果。

    **只登记"它声称交了什么"，不在此判合规。** 产物是否合格由阶段谓词在冻结输入时
    校验——两处都判会让"谁说了算"变得不明确，而阶段谓词才是放行方。
    """
    payload = {
        "intent_id": intent.intent_id,
        "artifact_type": intent.payload.get("artifact_type"),
        "path": intent.payload.get("path"),
        "summary": intent.payload.get("summary"),
    }
    store.append_event(
        "intent_product_submitted", payload, phase=intent.phase, round_no=round_no
    )
    return RouteResult(
        intent.intent_id,
        accepted=True,
        recorded=True,
        payload=payload,
        detail=(
            f"已登记 {payload['artifact_type']} → {payload['path']}；"
            "合规性由阶段门禁在下一次判定时校验"
        ),
    )


def _answer_request(
    intent: im.Intent, store: StateStore, round_no: int, reader: Any
) -> RouteResult:
    """入：``intent`` 只读请求、``reader`` 数据提供者。出：带数据的路由结果。

    **只读通道不产生任务。** 它存在的理由是：度量类动作不可提案，但 AI 需要它们的
    结果；没有这条通道，AI 要么反复提案被拒，要么自己跑一遍度量——后者直接破坏
    度量主权。
    """
    kind = str(intent.payload.get("kind") or "")
    if reader is None:
        return RouteResult(
            intent.intent_id,
            accepted=True,
            recorded=True,
            detail=f"本次调用未接入只读数据源，无法答复 {kind}",
        )
    try:
        data = reader(kind, intent.payload)
    except Exception as exc:  # 读失败不该让提案通道崩掉
        return RouteResult(
            intent.intent_id,
            accepted=True,
            recorded=True,
            detail=f"读取 {kind} 失败：{type(exc).__name__}: {exc}",
        )
    store.append_event(
        "intent_request_served",
        {"intent_id": intent.intent_id, "kind": kind},
        phase=intent.phase,
        round_no=round_no,
    )
    return RouteResult(intent.intent_id, accepted=True, payload=data)


def _record_only(intent: im.Intent, store: StateStore, round_no: int) -> RouteResult:
    """入：``intent`` ESCALATE / UPDATE_NOTE / ABORT。出：路由结果。

    这三种只影响后续判断，不直接驱动动作：升级建议进事件流供阶段预算与人工复盘，
    交接摘要供下一轮装配，放弃声明供阶段谓词参考。**它们不改变阶段**——改阶段是
    迁移的事，而迁移只有 ``advance`` 一个写者。
    """
    store.append_event(
        f"intent_{intent.intent_type.lower()}",
        {"intent_id": intent.intent_id, **intent.payload},
        phase=intent.phase,
        round_no=round_no,
    )
    detail = {
        im.ESCALATE: "升级建议已记录；是否调整由阶段预算与人工复盘决定，不自动改阶段",
        im.UPDATE_NOTE: "交接摘要已记录，下一轮装配时带上",
        im.ABORT: "放弃声明已记录；阶段去留由出口谓词判定",
    }.get(intent.intent_type, "已记录")
    return RouteResult(intent.intent_id, accepted=True, recorded=True, detail=detail)


# ---------------------------------------------------------------- 内部


def _out_of_channel_notes(
    store: StateStore, round_no: int, artifacts: ArtifactStore | None
) -> list[str]:
    """出：本轮登记产物中与登记摘要不符者的说明列表（未接入产物库或干净时为空）。

    与协调器 ``_verify_round_artifacts`` 同一把尺：同轮登记、超 ``MAX_BACKUP_BYTES``
    者跳过（每条提交都重算 GB 级摘要不可接受）、缺失不算改动（缺失的语义归各阶段
    门禁）。口径分叉的后果是"这里放行、门禁拦下"——agent 在通道里被告知没问题，
    下一 tick 却被 BLOCKED，两道门说法不一。
    """
    if artifacts is None:
        return []
    notes: list[str] = []
    for record in store.artifacts_by_round(round_no):
        path = str(record.get("path") or "")
        if not path or not record.get("sha256"):
            continue
        if int(record.get("size_bytes") or 0) > MAX_BACKUP_BYTES:
            continue
        ok, note = artifacts.verify(path)
        if not ok and "缺失" not in note:
            notes.append(note)
    return notes


def _record_denials(
    intent: im.Intent,
    decision: pg.PolicyDecision,
    store: StateStore,
    round_no: int,
) -> None:
    """入：``intent``、``decision`` 校验结论、``store``、``round_no``。出：无。

    **逐条写事件而非合并成一条**：规则名是事后审计"AI 常撞哪道门"的分组键，合并
    会使分组失真。事件同时被状态投影读走装进下一轮提示词——这条回路闭合了，AI 才
    能自纠；此前交接边界丢弃 27 条校验错误，正是回路断在这里。
    """
    for item in decision.denials:
        store.append_event(
            "policy_denial",
            {
                "intent_id": intent.intent_id,
                "intent_type": intent.intent_type,
                "action_name": intent.action_name or None,
                **item.to_dict(),
            },
            phase=intent.phase,
            round_no=round_no,
        )


def _next_seq(store: StateStore, round_no: int) -> int:
    """入：``store`` 控制态、``round_no`` 轮号。出：本轮内下一个任务序号。

    走预留计数器（``store.next_task_seq``）：分配点在 route 期而任务行到
    drain 期才落库，按行数推算会让 pending 缓冲里的任务隐形、同批同 kind
    意图撞号（11-08 件2，真机 op.plan-0036 被 INSERT OR REPLACE 洗终态）。
    """
    return store.next_task_seq(round_no)
