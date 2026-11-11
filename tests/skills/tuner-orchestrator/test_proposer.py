"""调起契约（v7 S2d）：``propose(projection, spec) → Proposal``。

开发计划 S2d 行文「两角色硬编码改契约实现」的验收面：analyst／operator 的
会话装配从 ``Coordinator._invoke_agent`` 提出为
:class:`~msagent.tuner_orchestrator.agents.proposer.SessionProposer`，脊柱保留
门禁与记账。本文件钉三件事——

* **契约正形**：入参一份投影＋一份调起边界，出参一份 Proposal；提示词渲染自
  投影（拉取式开卷）、边界字段进 AgentRequest、会话写进通道的意图经
  ``Proposal.intents`` 暴露（派发不在契约里）。
* **两角色同一契约**：不同 RoleSpec 声明装出不同工具面——工具面是声明出来的，
  不是角色名硬编码出来的；同门原则的门（额度、事件、越轨恢复、派发）留在
  脊柱，由 ``test_coordinator`` 的 FakeRunner 生态回归。
* **异常包裹**：runner 契约要求不抛，但不能指望它守约——抛出包成失败结果，
  让调起失败走「退回人工」而不是炸 tick。
"""

from __future__ import annotations

from msagent.tuner_orchestrator.agents import proposer as pr
from msagent.tuner_orchestrator.agents import registry as reg
from msagent.tuner_orchestrator.agents.projection import project
from msagent.tuner_orchestrator.executors.base import ExecutorDeps
from msagent.tuner_orchestrator.intents import model as im
from msagent.tuner_orchestrator.phases import model as pm
from msagent.tuner_orchestrator.policy import actions as ac
from msagent.tuner_orchestrator.state.store import StateStore


def _make_run(tmp_path):
    """出：(run_dir, store)——一个只够装配会话的最小 run。"""
    run_dir = tmp_path / "tuner-demo"
    (run_dir / "state").mkdir(parents=True)
    (run_dir / "round-1").mkdir(parents=True)
    store = StateStore(run_dir, "tuner-demo")
    store.create_run(model="demo")
    return run_dir, store


def _spec(attempt: int = 1) -> pr.InvocationSpec:
    """出：一份最小调起边界（默认值与协调器缺省同口径）。"""
    return pr.InvocationSpec(
        attempt=attempt, deadline=None, max_turns=120, approval_policy="approve"
    )


def test_propose_assembles_the_session_from_the_projection_and_spec(tmp_path):
    """契约正形：投影进提示词、边界进请求、意图经 Proposal 暴露。"""
    run_dir, store = _make_run(tmp_path)
    captured: dict = {}

    def fake_runner(request):
        captured["request"] = request
        answer = request.channel.emit(
            im.PROPOSE_ACTION,
            {
                "action_name": "attribution.analyze",
                "args": {
                    "scope": "rank0 decode",
                    "candidates": [
                        {"op": "demo_op", "source": "vllm-ascend", "score_pct": 13.3}
                    ],
                    "non_operator": False,
                    "rationale": "瓶颈在算子面，demo 候选占首",
                    "expected_leverage_pct": 5.0,
                    "facts": ["op_shape_topn.csv 排行"],
                },
            },
            list(ac.action("attribution.analyze").evidence_required),
        )
        assert answer["accepted"] is True, answer
        return reg.AgentOutcome(ok=True, turns=3, last_message="初筛完成")

    proposer = pr.SessionProposer(
        role="analyst",
        phase=pm.ATTRIBUTION,
        round_no=1,
        run_dir=run_dir,
        store=store,
        deps=ExecutorDeps(run_dir=run_dir, http_post=lambda url, timeout: 200),
        dispatcher=None,
        artifacts=None,
        runner=fake_runner,
    )
    projection = project(run_dir, phase=pm.ATTRIBUTION, round_no=1, store=store)
    proposal = proposer.propose(projection, _spec(attempt=7))

    request = captured["request"]
    # 边界字段逐项进请求——脊柱单方决定的数，代理改不了
    assert request.attempt == 7
    assert request.max_turns == 120
    assert request.deadline is None
    assert request.approval_policy == "approve"
    # 提示词渲染自投影（拉取式开卷）：会话不自带记忆，看到的一切来自这一份投影
    assert "当前阶段：ATTRIBUTION" in request.prompt
    # 工具面按 RoleSpec 声明装配：analyst 带分析沙箱、不带 run_test 触发器
    assert request.lab is not None
    assert request.tester is None
    assert proposal.outcome.ok and proposal.outcome.turns == 3
    # 设计面的 [intents]：会话写进通道的意图经 Proposal 暴露，派发归脊柱
    assert [task.kind for task in proposal.intents] == ["attribution.analyze"]
    store.close()


def test_both_roles_satisfy_the_same_contract(tmp_path):
    """两角色同一契约：工具面是 RoleSpec 声明出来的，不是角色名硬编码的。"""
    run_dir, store = _make_run(tmp_path)
    seen: dict = {}

    def fake_runner(request):
        seen[request.role] = request
        return reg.AgentOutcome(ok=True, turns=1)

    for role, phase in (
        ("analyst", pm.ATTRIBUTION),
        ("operator", pm.OPERATOR_TUNING),
    ):
        proposer = pr.SessionProposer(
            role=role,
            phase=phase,
            round_no=1,
            run_dir=run_dir,
            store=store,
            deps=ExecutorDeps(run_dir=run_dir, http_post=lambda url, timeout: 200),
            dispatcher=None,
            artifacts=None,
            runner=fake_runner,
        )
        projection = project(run_dir, phase=phase, round_no=1, store=store)
        proposal = proposer.propose(projection, _spec())
        assert proposal.role == role
        assert proposal.outcome.ok
        # 本次会话没写意图，通道如实为空——空清单也是契约的一部分
        assert proposal.intents == []

    # 同一契约装出不同的声明面：operator 带 run_test 不带沙箱，analyst 反之
    assert seen["operator"].tester is not None
    assert seen["operator"].lab is None
    assert seen["analyst"].lab is not None
    assert seen["analyst"].tester is None
    store.close()


def test_a_raising_runner_is_wrapped_into_a_failed_outcome(tmp_path):
    """runner 抛出不炸 propose：包成失败结果，调起失败走「退回人工」。"""
    run_dir, store = _make_run(tmp_path)

    def bad_runner(request):
        raise RuntimeError("网关抖动")

    proposer = pr.SessionProposer(
        role="analyst",
        phase=pm.ATTRIBUTION,
        round_no=1,
        run_dir=run_dir,
        store=store,
        deps=ExecutorDeps(run_dir=run_dir, http_post=lambda url, timeout: 200),
        dispatcher=None,
        artifacts=None,
        runner=bad_runner,
    )
    projection = project(run_dir, phase=pm.ATTRIBUTION, round_no=1, store=store)
    proposal = proposer.propose(projection, _spec())
    assert proposal.outcome.ok is False
    assert "RuntimeError" in (proposal.outcome.error or "")
    assert proposal.intents == []
    store.close()


def test_the_spine_keeps_gates_and_the_contract_owns_assembly():
    """分工边界的结构钉：脊柱不再内联装配，契约实现不判门不记账。

    可达性检查的分工版：装配搬走后，「脊柱还留着一份手拼会话」与「契约实现
    自己写事件绕过账本」是两头的漂移方向，各钉一头。
    """
    import inspect

    from msagent.tuner_orchestrator import coordinator as co

    spine = inspect.getsource(co.Coordinator._invoke_agent)  # noqa: SLF001
    assert "proposer.propose(" in spine, "脊柱没有经契约调起会话"
    assert "AgentRequest(" not in spine, "脊柱还留着一份内联装配"
    assert "IntentChannel(" not in spine, "通道构造应随装配进契约实现"

    session = inspect.getsource(pr.SessionProposer.propose)
    assert "AgentRequest(" in session, "契约实现没有装出会话载体"
    assert "append_event" not in session, "契约实现不得自己写事件——账在脊柱"
