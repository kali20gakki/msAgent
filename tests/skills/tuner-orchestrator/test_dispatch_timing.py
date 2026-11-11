"""时机分裂的处置契约（v7 S2c）：同步触发与批量派发同门同账。

**时机分裂的事实**：任务进入派发层的时机有两族——

* **同步阻塞、会话内**：触发工具族（``run_test`` / ``bound_analyze`` /
  ``bound_verdict`` / ``caller_scan`` / ``analysis_run`` / ``code_search``，
  ``tasks/`` 下各入口）。agent 在会话里按扳机、机器当场执行、结果当场回传
  ——改-测循环（编辑 → run_test → SUBMIT_RESULT）靠这一族成立。
* **会后统一派发**：intent 提案经 ``IntentChannel`` 缓冲（``pending``），会话
  收工后由 ``Coordinator._dispatch_agent_tasks`` 取走批量执行——通道自己
  不派发，「AI 想做什么」与「系统实际做了什么」不糊成一条记录。

**处置＝保留分裂、统一门与账**（开发计划 S2c）：同步触发**不批量化**——先测后提
契约依赖会话内测试结果（M1 假阴性教训：三方共误把好编辑判进 rejected 桶），
全量批量化会拆掉编辑-测试环；两族共用同一个 :class:`Dispatcher` 作唯一派发层，
门禁（append-only 登记／任务门禁／幂等／租约）与账面（任务行／事件／L4 熔断
账）由构造保证同源，而非由纪律约定。本文件钉的就是「由构造保证」这句话（S2
收口门的时机分裂处置验收）。

载体选 ``op.bound_verdict``：它是**两条时机都可达**的唯一动作——触发工具面
（``BoundTools.verdict``，同步）与动作目录可提案面（PROPOSE_ACTION，会后）
产出同一执行器、同一参数 schema。度量类动作（op.perf 等）只有同步面
（度量主权：不可提案），拿它们当载体钉不出「两族同门」。
"""

from __future__ import annotations

import json

from msagent.tuner_orchestrator.coordinator import TickOutcome
from msagent.tuner_orchestrator.intents import channel as ich
from msagent.tuner_orchestrator.intents import model as im
from msagent.tuner_orchestrator.phases import model as pm
from msagent.tuner_orchestrator.policy import actions as ac
from msagent.tuner_orchestrator.tasks.bound_tools import BoundTools

from test_coordinator import make_coordinator

# 判读内容（agent 的判断面，机器不代拟）：两份不同内容钉失败账合并，
# 同一份内容钉幂等账共享。
_VERDICT_A = {
    "bound": "MTE7",
    "evidence": "aiv_mte3_ratio=0.42（PipeUtilization.csv rank0）",
    "confidence": 0.8,
    "counter_evidence": "无",
    "channel": "msopprof",
    "basis": None,
}
_VERDICT_B = {
    "bound": "vector",
    "evidence": "vec_ratio=0.31",
    "confidence": 0.7,
    "counter_evidence": None,
    "channel": "msopprof",
    "basis": None,
}


def _seed_trigger_facts(coordinator) -> None:
    """摆好 BoundTools 触发要读的全部事实（子状态门＋选算子），全部是产物文件。"""
    state_dir = coordinator.run_dir / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    (state_dir / "op-r1.json").write_text(
        json.dumps({"op_state": "CANDIDATE_EDIT", "edit_round": 1}), encoding="utf-8"
    )
    round_dir = coordinator.run_dir / "round-1"
    round_dir.mkdir(parents=True, exist_ok=True)
    (round_dir / "hotspots.json").write_text(
        json.dumps(
            {
                "round": 1,
                "candidates": [
                    {"op": "demo_op", "status": "selected", "score_pct": 13.3}
                ],
            }
        ),
        encoding="utf-8",
    )


def _sync_verdict(coordinator, content: dict) -> dict:
    """同步通道：会话内触发一次 bound_verdict（agent 按扳机、机器当场执行）。"""
    tools = BoundTools(
        deps=coordinator.deps,
        store=coordinator.store,
        dispatcher=coordinator.dispatcher,
        run_dir=coordinator.run_dir,
        phase=pm.OPERATOR_TUNING,
        round_no=1,
    )
    return tools.verdict(**content)


def _intent_verdict(coordinator, content: dict) -> dict:
    """批量通道：同一动作走 intent 提案，会话收工后由派发层统一执行。

    走真通道全链：``emit`` 过意图门禁（可提案×阶段×必填参数），任务进
    ``pending`` 缓冲；``_dispatch_agent_tasks`` 取走交同一个 Dispatcher。
    """
    channel = ich.IntentChannel(
        coordinator.run_dir,
        coordinator.store,
        phase=pm.OPERATOR_TUNING,
        round_no=1,
    )
    meta = ac.action("op.bound_verdict")
    assert meta is not None
    payload = {
        "action_name": "op.bound_verdict",
        "args": {"op": "demo_op", **content},
    }
    answer = channel.emit(im.PROPOSE_ACTION, payload, list(meta.evidence_required))
    assert answer["accepted"] is True, answer
    outcome = TickOutcome(phase=pm.OPERATOR_TUNING, round_no=1)
    assert coordinator._dispatch_agent_tasks(channel, outcome) == 1  # noqa: SLF001
    return answer


def _rows(coordinator, state: str, origin: str) -> list[dict]:
    """出：op.bound_verdict 在指定状态与来源下的任务行。"""
    return [
        row
        for row in coordinator.store.tasks_by_state(state)
        if row["kind"] == "op.bound_verdict" and row["origin"] == origin
    ]


# ------------------------------------------------------------ 同账（失败面）


def test_sync_and_intent_failures_burn_the_same_l4_account(tmp_path):
    """两族的失败行进同一个 L4 熔断账，origin 不买豁免。

    时机分裂处置验收的正件：同步触发的失败（origin=coordinator）与会后派发的
    失败（origin=agent）在 ``_repeated_failures`` 的账上是同键两记。哪一族长出
    自己的豁免——按 origin 减免、或绕过任务行私记失败——这条都会红；账面经
    v7 S2b 的梯（L2/L3 摘出、L4 全计）对两族同样适用。
    """
    coordinator = make_coordinator(tmp_path)
    try:
        _seed_trigger_facts(coordinator)
        coordinator.registry.register(
            "op.bound_verdict",
            lambda ctx: {
                "status": "failed",
                "error": "合成失败（钉账面，非业务）",
                "error_class": "contract_violation",
            },
        )
        sync_answer = _sync_verdict(coordinator, _VERDICT_A)
        assert sync_answer["ok"] is False
        intent_answer = _intent_verdict(coordinator, _VERDICT_B)
        assert intent_answer["accepted"] is True

        # 两族各落一笔失败行，origin 各归各（审计面区分「谁发起」，仅此而已）
        assert len(_rows(coordinator, "failed", "coordinator")) == 1
        assert len(_rows(coordinator, "failed", "agent")) == 1
        # 同一本 L4 账：两笔都计，无 origin 豁免
        assert (
            coordinator._repeated_failures(  # noqa: SLF001
                pm.OPERATOR_TUNING, 1, "op.bound_verdict"
            )
            == 2
        )
    finally:
        coordinator.close()


# ------------------------------------------------------------ 同账（成功面）


def test_the_idempotency_ledger_is_shared_across_timing_modes(tmp_path):
    """幂等账本跨时机模式共享：同步通道的成功，批量通道同内容提案不重跑。

    这是「同账」最强的一钉——不是两套账对得齐，而是**同一本账**：幂等键由
    kind × 参数派生（``make_idempotency_key``），不含 origin；同步触发与
    intent 提案给同一份判读内容时拿到同一个键，Dispatcher 只认键不认通道。
    批量侧的执行走复用路径（``task_reused`` 事件、执行器不再真跑），任务行
    各自落账——「做过什么」两行，「真跑了什么」一次。
    """
    coordinator = make_coordinator(tmp_path)
    try:
        _seed_trigger_facts(coordinator)
        calls: list[str] = []
        coordinator.registry.register(
            "op.bound_verdict",
            lambda ctx: (calls.append(ctx.task.task_id) or {"status": "succeeded"}),
        )
        sync_answer = _sync_verdict(coordinator, _VERDICT_A)
        assert sync_answer["ok"] is True
        sync_rows = _rows(coordinator, "succeeded", "coordinator")
        assert len(sync_rows) == 1

        intent_answer = _intent_verdict(coordinator, _VERDICT_A)  # 同一份判读内容
        assert intent_answer["accepted"] is True
        reused_rows = _rows(coordinator, "succeeded", "agent")
        assert len(reused_rows) == 1
        assert reused_rows[0]["task_id"] == intent_answer["task_id"]

        # 执行器只在同步那一次真跑过；批量那条是复用，不是执行
        assert calls == [sync_rows[0]["task_id"]]
        reused_events = coordinator.store.events(event_type="task_reused")
        assert [event["payload"]["reused_from"] for event in reused_events] == [
            sync_rows[0]["task_id"]
        ]
        assert [event["payload"]["task_id"] for event in reused_events] == [
            intent_answer["task_id"]
        ]
    finally:
        coordinator.close()
