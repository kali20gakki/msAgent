"""KERNEL impl=agent（P0）：注册面 kernel 槧位＋impl 开关、spawn/collect
派发、决策节点（close／域接手／reloop）、exit 钩对外部 agent 交卷的让路。

四件事对齐 1112 设计档：①注册面认 kernel 槧位且不走链位门、impl 缺省
internal／可选 agent；②E_PRIME_REPROFILE 驻留态下规划器按「交卷了吗」
派 domain.spawn/domain.collect（复用域执行器，slot=kernel）；③决策节点
（_kernel_agent_decide）读 kernel_result 的 status/proposals，三路由
（reloop／域接手／close）——脊柱不 redeploy/rollback（§3.2「候选级
keep/rollback 全在单元内」）；④impl=agent 时协调器的 adapter 出口钩
（_materialize_kernel_result_at_exit）让路，不覆写外部 agent 的真卷。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from msagent.tuner_orchestrator.domains import kernel_slot
from msagent.tuner_orchestrator.domains.brief import kernel_round_dir
from msagent.tuner_orchestrator.domains.registry import (
    BUILTIN_AGENTS,
    IMPL_VALUES,
    builtin_registry,
)
from msagent.tuner_orchestrator.phases import handlers
from msagent.tuner_orchestrator.phases import model as pm
from msagent.tuner_orchestrator.phases import predicates
from test_kernel_slot import _RESOLVED, _apply, _coordinator_at, _seed_run


# ---------------------------------------------------------------- 登记表


def test_builtin_table_kernel_entry_is_the_agent_impl() -> None:
    """登记表 kernel 条目＝外部 agent 形态（模板占位符三件齐全、impl=agent）；
    kernel 不是链成员（链序只含域槧位）。"""
    registry = builtin_registry()
    entry = registry.entry_for("kernel")
    assert entry is not None
    assert entry.impl == "agent"
    assert "{python}" in entry.invocation[0]
    assert any("{brief}" in a for a in entry.invocation)
    assert any("{run_root}" in a for a in entry.invocation)
    assert entry.slot not in registry.slots_in_order()


def test_builtin_table_skip_list_filters_domains_not_kernel() -> None:
    """跳过名单：指定域被滤除、kernel 不受影响；全跳＝空登记表。"""
    registry = builtin_registry(skip={"serving"})
    assert registry.entry_for("serving") is None
    assert registry.entry_for("kernel") is not None
    assert list(IMPL_VALUES) == ["internal", "agent"]
    assert "kernel" in BUILTIN_AGENTS


# ---------------------------------------------------------------- 规划面


def _enter_kernel_as_agent(tmp_path: Path, *, with_serving: bool = False):
    """出：停于 E_PRIME_REPROFILE 的协调器（登记表 kernel 条目缺省 impl=agent，
    已走一次 PROFILE→E_PRIME_REPROFILE 的真迁移，entry 钩已物化 brief；
    让渡（service.stop）已确认——登记表当前默认 leased，spawn 前必过这步，
    与域链共用同一检查函数 ``_yield_service_task``）。"""
    run_dir = _seed_run(tmp_path)
    coordinator = _coordinator_at(run_dir, pm.PROFILE, params={"skip_domains": ()})
    _apply(coordinator, pm.PROFILE, pm.E_PRIME_REPROFILE, pm.ExitReason.PROFILE_READY)
    assert coordinator.machine.phase == pm.E_PRIME_REPROFILE
    _seed_kernel_task(coordinator, "service.stop", 1, "succeeded")
    return coordinator, run_dir


def test_freeze_flags_kernel_impl_agent_and_reads_the_brief(tmp_path: Path) -> None:
    coordinator, run_dir = _enter_kernel_as_agent(tmp_path)
    try:
        inputs = coordinator._freeze(pm.E_PRIME_REPROFILE, 1)  # noqa: SLF001
        assert inputs["kernel_impl_agent"] is True
        assert inputs["kernel_agent_brief"]["domain"] == "kernel"
        assert inputs["kernel_agent_result"] is None
    finally:
        coordinator.close()


def test_kernel_leased_handoff_active_gates_on_phase_impl_and_form(
    tmp_path: Path,
) -> None:
    """让渡窗判据三件套（outer phase==KERNEL ∧ impl=agent ∧ form=leased）：
    登记表当前默认 leased，进了 KERNEL 即为 True；离开 KERNEL 或分型不是
    leased 都该是 False（真机实锤：端口检查误把 leased 自测当外部占用，
    需要这个判据精确识别"该不该探端口"的窗口）。"""
    from msagent.tuner_orchestrator.domains import registry as dreg

    coordinator, run_dir = _enter_kernel_as_agent(tmp_path)
    try:
        assert coordinator._kernel_leased_handoff_active() is True  # noqa: SLF001
    finally:
        coordinator.close()

    # 负腿①：不在 KERNEL 外层相位——即便登记表仍是 leased，判 False
    other_run_dir = _seed_run(tmp_path / "other")
    other_coordinator = _coordinator_at(other_run_dir, pm.PROFILE)
    try:
        assert other_coordinator.machine.phase == pm.PROFILE
        assert (
            other_coordinator._kernel_leased_handoff_active() is False  # noqa: SLF001
        )
    finally:
        other_coordinator.close()

    # 负腿②：登记表分型若是 propositional（A↔B 回退/历史配方），同样判 False
    monkeypatch = pytest.MonkeyPatch()
    try:
        monkeypatch.setitem(
            dreg.BUILTIN_AGENTS[pm.KERNEL_SLOT_KEY], "form", "propositional"
        )
        prop_coordinator, _ = _enter_kernel_as_agent(tmp_path / "prop")
        try:
            assert (
                prop_coordinator._kernel_leased_handoff_active() is False  # noqa: SLF001
            )
        finally:
            prop_coordinator.close()
    finally:
        monkeypatch.undo()


def test_old_run_without_skip_key_uses_the_internal_face(tmp_path: Path) -> None:
    """老 run（skip_domains 键缺席＝全跳过）：登记表空、kernel 判 internal——
    impl A 的判定不受扰动，决策走原 _profile_decide 路径（画像交付件）。
    方案 §3.3：键缺席当作全部跳过，升级代码后续跑行为与改造前一致。"""
    run_dir = _seed_run(tmp_path)
    coordinator = _coordinator_at(run_dir, pm.PROFILE)
    try:
        _apply(
            coordinator, pm.PROFILE, pm.E_PRIME_REPROFILE, pm.ExitReason.PROFILE_READY
        )
        inputs = coordinator._freeze(pm.E_PRIME_REPROFILE, 1)  # noqa: SLF001
        assert inputs["kernel_impl_agent"] is False
        assert "kernel_agent_brief" not in inputs
    finally:
        coordinator.close()


def test_planner_yields_the_service_before_spawning_when_leased(
    tmp_path: Path,
) -> None:
    """让渡检查未过（service.stop 尚无成功行）：规划器派 service.stop，不派
    domain.spawn——与域链共用 ``_yield_service_task``，不是独立复刻一份
    （此前 KERNEL 独立复刻的简化规划器就漏了这一步，leased 切换后真机会
    撞服务/卡冲突）。"""
    run_dir = _seed_run(tmp_path)
    coordinator = _coordinator_at(run_dir, pm.PROFILE, params={"skip_domains": ()})
    _apply(coordinator, pm.PROFILE, pm.E_PRIME_REPROFILE, pm.ExitReason.PROFILE_READY)
    try:
        inputs = coordinator._freeze(pm.E_PRIME_REPROFILE, 1)  # noqa: SLF001
        context = coordinator._plan_context(  # noqa: SLF001
            pm.E_PRIME_REPROFILE, 1, inputs
        )
        tasks = handlers.plan_tasks(context)
        assert [t.kind for t in tasks] == ["service.stop"]
        assert tasks[0].params == {"timeout_sec": 30}
    finally:
        coordinator.close()


def test_planner_spawns_then_collects_then_stops_once_delivered(
    tmp_path: Path,
) -> None:
    coordinator, run_dir = _enter_kernel_as_agent(tmp_path)
    try:
        # 第一拍：未发车——规划 domain.spawn（slot=kernel）
        inputs = coordinator._freeze(pm.E_PRIME_REPROFILE, 1)  # noqa: SLF001
        context = coordinator._plan_context(  # noqa: SLF001
            pm.E_PRIME_REPROFILE, 1, inputs
        )
        tasks = handlers.plan_tasks(context)
        assert [t.kind for t in tasks] == ["domain.spawn"]
        assert tasks[0].params["slot"] == pm.KERNEL_SLOT_KEY
        assert tasks[0].params["brief"]["domain"] == "kernel"
        # 租约单源＝brief 的 deadline_wall_clock_s＋flush 让位（agent 自停
        # 预算同源，不与注册件缺省错位）
        from msagent.tuner_orchestrator.executors.domain import FLUSH_GRACE_S

        deadline = tasks[0].params["brief"]["process"]["deadline_wall_clock_s"]
        assert tasks[0].params["lease_window_s"] == deadline + FLUSH_GRACE_S

        # 落一行发车成功——第二拍该派 domain.collect
        coordinator.store.insert_task(
            {
                "task_id": "r001-domain.spawn-0001",
                "kind": "domain.spawn",
                "phase": pm.E_PRIME_REPROFILE,
                "round_no": 1,
                "state": "queued",
                "idempotency_key": "r001-domain.spawn-0001",
                "params": {"spawn_attempt": 1, "slot": pm.KERNEL_SLOT_KEY},
            }
        )
        coordinator.store.update_task(
            "r001-domain.spawn-0001",
            state="succeeded",
            finished_at="2020-01-01T00:00:00+00:00",
        )
        inputs = coordinator._freeze(pm.E_PRIME_REPROFILE, 1)  # noqa: SLF001
        context = coordinator._plan_context(  # noqa: SLF001
            pm.E_PRIME_REPROFILE, 1, inputs
        )
        tasks = handlers.plan_tasks(context)
        assert [t.kind for t in tasks] == ["domain.collect"]
        assert tasks[0].params["slot"] == pm.KERNEL_SLOT_KEY

        # 盘上落一份外部 agent 的真卷——规划器无可派（出口判定节点消化）
        workspace = kernel_round_dir(run_dir, 0, 1)
        (workspace / kernel_slot.KERNEL_RESULT_NAME).write_text(
            json.dumps({"status": "completed", "proposals": []}),
            encoding="utf-8",
        )
        inputs = coordinator._freeze(pm.E_PRIME_REPROFILE, 1)  # noqa: SLF001
        context = coordinator._plan_context(  # noqa: SLF001
            pm.E_PRIME_REPROFILE, 1, inputs
        )
        assert handlers.plan_tasks(context) == []
    finally:
        coordinator.close()


def test_self_loop_reentry_gets_a_fresh_brief_and_invocation(tmp_path: Path) -> None:
    """KEEP_CONTINUE 自环（_kernel_agent_decide 的「再独立调一次」）是一次
    新调起——新 invocation_no、新工作区、新 kernel_brief.json；不是这一次
    的话，规划器会在旧工作区见到旧 kernel_agent_result 永远判「交卷毕」、
    决策节点永远判「再来一轮」，死循环在 predicates/handlers 内部打转。"""
    coordinator, run_dir = _enter_kernel_as_agent(tmp_path)
    try:
        assert coordinator._slot_invocation_count(pm.KERNEL_SLOT_KEY) == 1  # noqa: SLF001

        _apply(
            coordinator,
            pm.E_PRIME_REPROFILE,
            pm.E_PRIME_REPROFILE,
            pm.ExitReason.KEEP_CONTINUE,
        )

        assert coordinator.machine.phase == pm.E_PRIME_REPROFILE
        assert coordinator._slot_invocation_count(pm.KERNEL_SLOT_KEY) == 2  # noqa: SLF001
        new_brief_path = kernel_round_dir(run_dir, 0, 2) / "kernel_brief.json"
        assert new_brief_path.is_file()
        events = coordinator.store.events(event_type="kernel_brief_materialized")
        assert [e["payload"]["invocation_no"] for e in events] == [1, 2]
        assert events[1]["payload"]["entry"] == "reloop"

        # 新一拍：新工作区没有结果——规划器该重新派 domain.spawn（不是
        # 永远 [] 卡死）
        inputs = coordinator._freeze(pm.E_PRIME_REPROFILE, 1)  # noqa: SLF001
        assert inputs["kernel_agent_invocation_no"] == 2
        assert inputs["kernel_agent_result"] is None
        context = coordinator._plan_context(  # noqa: SLF001
            pm.E_PRIME_REPROFILE, 1, inputs
        )
        tasks = handlers.plan_tasks(context)
        assert [t.kind for t in tasks] == ["domain.spawn"]
    finally:
        coordinator.close()


def test_impl_internal_self_loop_does_not_rematerialize(tmp_path: Path) -> None:
    """对照腿：impl A 自己的同对相位自环（reason=recollect，画像不完整
    重采）不是新调起——没有外部进程，不该多物化一份 brief。"""
    run_dir = _seed_run(tmp_path)
    coordinator = _coordinator_at(run_dir, pm.PROFILE)
    try:
        _apply(
            coordinator, pm.PROFILE, pm.E_PRIME_REPROFILE, pm.ExitReason.PROFILE_READY
        )
        assert coordinator._slot_invocation_count(pm.KERNEL_SLOT_KEY) == 1  # noqa: SLF001
        _apply(
            coordinator,
            pm.E_PRIME_REPROFILE,
            pm.E_PRIME_REPROFILE,
            pm.ExitReason.RECOLLECT,
        )
        assert coordinator._slot_invocation_count(pm.KERNEL_SLOT_KEY) == 1  # noqa: SLF001
        assert not (kernel_round_dir(run_dir, 0, 2) / "kernel_brief.json").exists()
    finally:
        coordinator.close()


# ---------------------------------------------------------------- 决策节点


def _inputs(result, **routing) -> dict:
    base = {
        "kernel_impl_agent": True,
        "kernel_agent_result": result,
        "kernel_agent_invocation_no": 1,
    }
    base.update(routing)
    return base


def test_decide_stays_when_not_yet_delivered() -> None:
    assert predicates._kernel_agent_decide(_inputs(None)) is None  # noqa: SLF001


def test_decide_parks_needs_input_as_blocked() -> None:
    """needs_input＝缺料没开工，不是终局——BLOCKED 可解除停车（人补料后
    resume --unblock），停车 detail 带处置指路（含移走旧卷，spawn 闸①
    见卷在场即不重跑）。"""
    result = {"status": "needs_input", "proposals": [], "status_detail": "缺 kernel_context"}
    decision = predicates._kernel_agent_decide(_inputs(result))  # noqa: SLF001
    assert decision is not None
    assert decision.target == pm.BLOCKED
    assert decision.blocked_reason == "BLOCKED_KERNEL_NEEDS_INPUT"
    assert "kernel_context" in (decision.detail or "")
    assert "resume --unblock" in (decision.detail or "")


def test_decide_is_claim_agnostic_partial_never_reloops_without_measured_input() -> None:
    """claims 永不进门（§9.1）：衰减闸输入恒 None（实测列唯一写入面＝重测窗，
    未接前无合法输入即关门）——partial 无论 claimed 增益报多少，判定与
    不报完全一致（双腿对照），收口 STOP_NO_GAIN（首关闸＝decay）。"""
    rich = {
        "status": "partial",
        "proposals": ["proposals/kernel-best.json"],
        "claimed_summary": {"claimed_e2e_delta_pct": 5.0},
    }
    bare = {"status": "partial", "proposals": [], "claimed_summary": {}}
    rich_decision = predicates._kernel_agent_decide(_inputs(rich))  # noqa: SLF001
    bare_decision = predicates._kernel_agent_decide(_inputs(bare))  # noqa: SLF001
    for decision in (rich_decision, bare_decision):
        assert decision is not None
        assert decision.target == pm.CLOSE
        assert decision.reason == pm.ExitReason.STOP_NO_GAIN
    assert rich_decision.reason == bare_decision.reason
    assert rich_decision.target == bare_decision.target


def test_decide_does_not_reloop_on_completed_even_with_a_proposal() -> None:
    """status=completed（agent 自己的内环已走完、Best 已定）——再调一次
    agent 挖不出更多东西，search_space 门关，不 reloop（即便带着提案）。"""
    result = {
        "status": "completed",
        "proposals": ["proposals/kernel-best.json"],
        "claimed_summary": {"claimed_e2e_delta_pct": 99.0},
    }
    decision = predicates._kernel_agent_decide(_inputs(result))  # noqa: SLF001
    assert decision is not None
    assert decision.target == pm.CLOSE
    assert decision.reason == pm.ExitReason.STOP_EXHAUSTED


def test_decide_hands_off_to_the_next_domain_when_proposals_are_empty() -> None:
    result = {"status": "exhausted", "proposals": []}
    decision = predicates._kernel_agent_decide(  # noqa: SLF001
        _inputs(
            result,
            domain_registry_active=True,
            domain_registry_errors=[],
            domain_next_phase=pm.DOMAIN_SERVING,
        )
    )
    assert decision is not None
    assert decision.target == pm.DOMAIN_SERVING
    assert decision.reason == pm.ExitReason.DOMAIN_HANDOFF


def test_decide_hands_off_even_when_partial_qualifies_for_reloop() -> None:
    """域接手优先于「值得再独立调一次」——链上还有未访域就改道，不管本次
    KERNEL 账算得值不值（镜像 control_decision 的链推进优先序）。"""
    result = {
        "status": "partial",
        "proposals": ["proposals/kernel-best.json"],
        "claimed_summary": {"claimed_e2e_delta_pct": 5.0},
    }
    decision = predicates._kernel_agent_decide(  # noqa: SLF001
        _inputs(
            result,
            domain_registry_active=True,
            domain_registry_errors=[],
            domain_next_phase=pm.DOMAIN_SERVING,
        )
    )
    assert decision is not None
    assert decision.target == pm.DOMAIN_SERVING
    assert decision.reason == pm.ExitReason.DOMAIN_HANDOFF


def test_decide_closes_exhausted_when_no_domain_is_registered() -> None:
    result = {"status": "exhausted", "proposals": []}
    decision = predicates._kernel_agent_decide(_inputs(result))  # noqa: SLF001
    assert decision is not None
    assert decision.target == pm.CLOSE
    assert decision.reason == pm.ExitReason.STOP_EXHAUSTED


def test_decide_closes_max_rounds_when_the_slot_call_cap_is_hit() -> None:
    """槧位调起数达帽＝max_rounds 闸真关（gate_results 里点名），不 reloop；
    关闸理由取首关闸 decay（无实测输入恒关），max_rounds 的独立理由要等
    实测列接上才轮得到报。"""
    result = {
        "status": "partial",
        "proposals": ["proposals/kernel-best.json"],
        "claimed_summary": {"claimed_e2e_delta_pct": 50.0},
    }
    decision = predicates._kernel_agent_decide(  # noqa: SLF001
        _inputs(result, kernel_agent_invocation_no=3, kernel_max_rounds=3)
    )
    assert decision is not None
    assert decision.target == pm.CLOSE
    assert decision.reason == pm.ExitReason.STOP_NO_GAIN
    assert decision.gate_results["max_rounds"] is False
    assert decision.gate_results["search_space"] is True


def test_decide_closes_budget_when_the_run_wall_clock_is_insufficient() -> None:
    """运行级墙钟预算门——即便 claimed 增益很大、三闸其余全开，可支配余量
    撑不起最小可跑窗也直接收口（预算门高于任何建议，不走域接手）。"""
    result = {
        "status": "partial",
        "proposals": ["proposals/kernel-best.json"],
        "claimed_summary": {"claimed_e2e_delta_pct": 50.0},
    }
    decision = predicates._kernel_agent_decide(  # noqa: SLF001
        _inputs(
            result,
            remaining_budget_s=10.0,
            kernel_min_run_window_s=3600,
            domain_registry_active=True,
            domain_registry_errors=[],
            domain_next_phase=pm.DOMAIN_SERVING,
        )
    )
    assert decision is not None
    assert decision.target == pm.CLOSE
    assert decision.reason == pm.ExitReason.STOP_BUDGET


def test_decide_closes_failed_with_error_reason() -> None:
    result = {"status": "failed", "proposals": [], "status_detail": "崩了"}
    decision = predicates._kernel_agent_decide(_inputs(result))  # noqa: SLF001
    assert decision is not None
    assert decision.target == pm.CLOSE
    assert decision.reason == pm.ExitReason.CLOSE_WITH_ERROR
    assert decision.detail == "崩了"


def test_decide_next_phase_dispatches_to_the_kernel_agent_decider() -> None:
    """集成面：decide_next_phase(inputs) 按 phase+kernel_impl_agent 两键
    路由到 _kernel_agent_decide，不是巧合的手拼结果。needs_input 形走停车
    分支（BLOCKED 面）恰好也经同一条路。"""
    result = {"status": "needs_input", "proposals": [], "status_detail": "缺料"}
    inputs = {
        "phase": pm.E_PRIME_REPROFILE,
        "kernel_impl_agent": True,
        "kernel_agent_result": result,
        "kernel_agent_invocation_no": 1,
        "artifact_tamper": False,
        "artifacts_unverified": [],
        "env_blocking": None,
    }
    decision = predicates.decide_next_phase(inputs)
    assert decision is not None
    assert decision.target == pm.BLOCKED
    assert decision.blocked_reason == "BLOCKED_KERNEL_NEEDS_INPUT"


# ---------------------------------------------------------------- 迁移表


def test_e_prime_reprofile_gained_handoff_and_close_edges() -> None:
    """impl=agent 需要的三个新目标在表内；impl A 的既有自环/前进边不受影响。"""
    targets = pm.TRANSITIONS[pm.E_PRIME_REPROFILE]
    assert targets == frozenset(
        {
            pm.F_DISTILL,
            pm.E_PRIME_REPROFILE,
            pm.DOMAIN_SERVING,
            pm.DOMAIN_QUANT,
            pm.DOMAIN_HYPERPARAM,
            pm.CLOSE,
            pm.BLOCKED,
        }
    )


# ---------------------------------------------------------------- 出口钩让路


def test_exit_hook_skips_materialization_when_impl_is_agent(tmp_path: Path) -> None:
    """impl=agent 时协调器不代写 kernel_result.json——外部 agent 的真卷
    原样保留，adapter 出口钩完全不动它（也不落 kernel_result_materialized
    事件）。"""
    coordinator, run_dir = _enter_kernel_as_agent(tmp_path)
    try:
        workspace = kernel_round_dir(run_dir, 0, 1)
        real_result = {
            "schema_version": "1.3",
            "status": "completed",
            "proposals": [],
            "status_detail": "外部 agent 真卷",
        }
        result_path = workspace / kernel_slot.KERNEL_RESULT_NAME
        result_path.write_text(json.dumps(real_result), encoding="utf-8")

        _apply(
            coordinator,
            pm.E_PRIME_REPROFILE,
            pm.CLOSE,
            pm.ExitReason.STOP_EXHAUSTED,
        )

        on_disk = json.loads(result_path.read_text(encoding="utf-8"))
        assert on_disk == real_result
        assert (
            coordinator.store.events(event_type="kernel_result_materialized") == []
        )
    finally:
        coordinator.close()


def test_exit_hook_still_fires_for_impl_internal(tmp_path: Path) -> None:
    """对照腿：impl A（无注册/缺省 internal）出口仍由 adapter 物化——
    让路只对 impl=agent 生效，不是把整个钩子关掉。"""
    run_dir = _seed_run(tmp_path)
    coordinator = _coordinator_at(run_dir, pm.PROFILE)
    try:
        _apply(
            coordinator, pm.PROFILE, pm.E_PRIME_REPROFILE, pm.ExitReason.PROFILE_READY
        )
        _apply(
            coordinator,
            pm.E_PRIME_REPROFILE,
            pm.CLOSE,
            pm.ExitReason.STOP_EXHAUSTED,
        )
        assert (
            coordinator.store.events(event_type="kernel_result_materialized") != []
        )
    finally:
        coordinator.close()


# ---------------------------------------------------------------- 策展与审查


def test_kernel_brief_picks_up_the_curated_context_dir(tmp_path: Path) -> None:
    """策展目录（run 根/kernel_context/）：每文件同时进 shared_evidence.
    prior_artifacts 与 read_only_paths（kernel agent 的 evidence_reference
    两面都查）；目录缺席＝零注入（agent 走 needs_input 停车等补料）。"""
    run_dir = _seed_run(tmp_path)
    curated = run_dir / "kernel_context"
    (curated / "plans").mkdir(parents=True)
    plan_file = curated / "plans" / "kernel_context.json"
    plan_file.write_text(json.dumps({"local_profile": "kernel-local-v0.2"}), encoding="utf-8")
    reference = curated / "reference.py"
    reference.write_text("# reference\n", encoding="utf-8")

    path = kernel_slot.materialize_kernel_brief(
        run_dir=run_dir,
        resolved=_RESOLVED,
        params={},
        macro_cycle=0,
        invocation_no=1,
        entry="first",
        code_id="test",
    )
    brief = json.loads(path.read_text(encoding="utf-8"))
    expected = {str(plan_file), str(reference)}
    assert expected <= set(brief["shared_evidence"]["prior_artifacts"])
    assert expected <= set(brief["process"]["read_only_paths"])

    # 对照腿：目录缺席＝零注入
    bare_run = _seed_run(tmp_path / "second")
    bare_path = kernel_slot.materialize_kernel_brief(
        run_dir=bare_run,
        resolved=_RESOLVED,
        params={},
        macro_cycle=0,
        invocation_no=1,
        entry="first",
        code_id="test",
    )
    bare = json.loads(bare_path.read_text(encoding="utf-8"))
    assert bare["shared_evidence"]["prior_artifacts"] == []


def test_spine_review_approves_a_valid_delivery_and_rejects_a_broken_one(
    tmp_path: Path,
) -> None:
    """独立审查回调＝脊柱验账器：参考插件真件过验＝approve；表外键污染＝
    reject 且逐字段点名（launcher 按非零退出处置）。"""
    import asyncio

    from msagent.tuner_orchestrator.domains.brief import build_domain_brief
    from msagent.tuner_orchestrator.domains.kernel_agent_entry import spine_review
    from test_domain_reference_plugin import (
        RESOLVED_BOTH_AXES,
        _load,
        _run_stub,
        _sources,
    )

    brief = build_domain_brief(_sources(tmp_path, RESOLVED_BOTH_AXES))
    assert _run_stub(tmp_path, brief) == 0
    result = _load(tmp_path, "result.json")

    approved = asyncio.run(spine_review(brief, result))
    assert approved["verdict"] == "approve"

    poisoned = dict(result)
    poisoned["approved"] = True
    rejected = asyncio.run(spine_review(brief, poisoned))
    assert rejected["verdict"] == "reject"
    assert any("approved" in line for line in rejected["errors"])


def test_resolve_config_path_prefers_cli_then_env_then_fails_loud(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--config 路径解析序：CLI 显式值优先；CLI 缺席落 TUNER_KERNEL_AGENT_CONFIG
    环境变量；两者都缺席 fail-loud（装机口子没接好时不猜路径）。"""
    from msagent.tuner_orchestrator.domains.kernel_agent_entry import (
        CONFIG_ENV_VAR,
        resolve_config_path,
    )

    monkeypatch.setenv(CONFIG_ENV_VAR, "/env/agent-sdk.yaml")
    assert resolve_config_path("/cli/agent-sdk.yaml") == "/cli/agent-sdk.yaml"

    assert resolve_config_path(None) == "/env/agent-sdk.yaml"

    monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)
    with pytest.raises(RuntimeError, match=CONFIG_ENV_VAR):
        resolve_config_path(None)


def test_builtin_table_kernel_invocation_has_no_absolute_config_path() -> None:
    """登记表回归钉：kernel 条目的 invocation 不得把 --config 写成机器绝对
    路径——那个值是装机面环境变量的事实，不是模板字面量（见发现⑥教训：
    手写 domain_plugins.json 时代的绝对路径形态不得抄回代码内置模板）。"""
    from msagent.tuner_orchestrator.domains.registry import BUILTIN_AGENTS

    invocation = BUILTIN_AGENTS[pm.KERNEL_SLOT_KEY]["invocation"]
    assert "--config" not in invocation


# ---------------------------------------------------------------- 重发与冻结


def _seed_kernel_task(
    coordinator, kind: str, attempt: int, state: str, *, slot: str = "kernel"
) -> str:
    """落一行终态已定的任务行（kernel spawn/collect 的行键面）。"""
    task_id = f"r001-{kind}-{attempt:04d}-{state}"
    coordinator.store.insert_task(
        {
            "task_id": task_id,
            "kind": kind,
            "phase": pm.E_PRIME_REPROFILE,
            "round_no": 1,
            "state": "queued",
            "idempotency_key": task_id,
            "params": {
                "slot": slot,
                "macro_cycle": 0,
                "round_no": 1,
                "spawn_attempt": attempt,
            },
        }
    )
    coordinator.store.update_task(
        task_id,
        state=state,
        finished_at="2020-01-01T00:00:00+00:00",
    )
    return task_id


def test_planner_respawns_with_next_attempt_after_a_failed_collect(
    tmp_path: Path,
) -> None:
    """收账失败烧发车：spawn(1) 成功＋collect(1) 失败（进程死了没交卷）→
    冻结面推出尝试号 2 → 规划器重发 spawn（不是对死进程反复收账直到
    熔断）。"""
    coordinator, run_dir = _enter_kernel_as_agent(tmp_path)
    try:
        _seed_kernel_task(coordinator, "domain.spawn", 1, "succeeded")
        _seed_kernel_task(coordinator, "domain.collect", 1, "failed")

        inputs = coordinator._freeze(pm.E_PRIME_REPROFILE, 1)  # noqa: SLF001
        assert inputs["kernel_spawn_attempts"] == 2
        context = coordinator._plan_context(  # noqa: SLF001
            pm.E_PRIME_REPROFILE, 1, inputs
        )
        tasks = handlers.plan_tasks(context)
        assert [t.kind for t in tasks] == ["domain.spawn"]
        assert tasks[0].params["spawn_attempt"] == 2
    finally:
        coordinator.close()


def test_needs_input_park_then_recovery_respawns_after_result_removal(
    tmp_path: Path,
) -> None:
    """needs_input 恢复全链：交卷→决策停车 BLOCKED；操作者补料＋移走旧卷
    resume 后，首拍 collect 确认旧进程无可收（失败）→ 尝试号递增 →
    重发 spawn。没有这步，恢复路径会卡死在对死进程的三连败熔断上。"""
    from msagent.tuner_orchestrator.phases import predicates

    coordinator, run_dir = _enter_kernel_as_agent(tmp_path)
    try:
        workspace = kernel_round_dir(run_dir, 0, 1)
        result_path = workspace / kernel_slot.KERNEL_RESULT_NAME
        result_path.write_text(
            json.dumps(
                {
                    "schema_version": "1.3",
                    "brief_id": "brief-kernel-c0-r1",
                    "status": "needs_input",
                    "status_detail": "缺 kernel_context",
                    "identity_echo": {},
                    "proposals": [],
                    "claimed_summary": {},
                    "provenance": {
                        "agent": {"name": "a", "version": "0", "runtime": "t"},
                        "timing": {
                            "started": "t",
                            "ended": "t",
                            "wall_clock_s": 1,
                            "turns_used": 1,
                        },
                        "budget_exhausted": False,
                    },
                }
            ),
            encoding="utf-8",
        )
        _seed_kernel_task(coordinator, "domain.spawn", 1, "succeeded")
        _seed_kernel_task(coordinator, "domain.collect", 1, "succeeded")

        # 交卷在场 → 决策停车（BLOCKED_KERNEL_NEEDS_INPUT）
        inputs = coordinator._freeze(pm.E_PRIME_REPROFILE, 1)  # noqa: SLF001
        decision = predicates.decide_next_phase(
            {**inputs, "phase": pm.E_PRIME_REPROFILE}
        )
        assert decision is not None
        assert decision.target == pm.BLOCKED

        # 操作者处置：移走旧卷；resume 后首拍 collect 失败（死进程、无卷）
        result_path.unlink()
        _seed_kernel_task(coordinator, "domain.collect", 2, "failed")

        inputs = coordinator._freeze(pm.E_PRIME_REPROFILE, 1)  # noqa: SLF001
        assert inputs["kernel_agent_result"] is None
        assert inputs["kernel_spawn_attempts"] == 2
        context = coordinator._plan_context(  # noqa: SLF001
            pm.E_PRIME_REPROFILE, 1, inputs
        )
        tasks = handlers.plan_tasks(context)
        assert [t.kind for t in tasks] == ["domain.spawn"]
        assert tasks[0].params["spawn_attempt"] == 2
    finally:
        coordinator.close()


def test_frozen_internal_impl_announces_itself_on_kernel_entry(
    tmp_path: Path,
) -> None:
    """冻结政策可观测：internal 路径进场自报 kernel_impl_notice（新 run 误走
    冻结路径当场可辨）；impl=agent 进场不报。"""
    run_dir = _seed_run(tmp_path)
    coordinator = _coordinator_at(run_dir, pm.PROFILE)
    try:
        _apply(
            coordinator, pm.PROFILE, pm.E_PRIME_REPROFILE, pm.ExitReason.PROFILE_READY
        )
        events = coordinator.store.events(event_type="kernel_impl_notice")
        assert events and events[0]["payload"]["impl"] == "internal"
    finally:
        coordinator.close()

    coordinator, run_dir = _enter_kernel_as_agent(tmp_path / "agent-leg")
    try:
        assert (
            coordinator.store.events(event_type="kernel_impl_notice") == []
        )
    finally:
        coordinator.close()


def test_env_versions_alias_maps_executor_key_names(tmp_path: Path) -> None:
    """发现④半 B：env.versions 执行器写盘键名 cann_version 归一进 brief 的
    schema 键名——机器自写快照（cann_version 形）与人工快照（cann 形）两侧
    都过四键校验。"""
    from msagent.tuner_orchestrator.domains import brief as dbrief

    aliases = dbrief._VERSION_KEY_ALIASES  # noqa: SLF001 - 单源对账面
    assert aliases["cann_version"] == "cann"
    assert aliases["cann"] == "cann"
    assert aliases["CANN"] == "cann"


def test_preflight_gate_requires_the_versions_snapshot() -> None:
    """发现④半 A：PF 门纳入 env.versions 完成态（PF-10）——快照缺席时
    PREFLIGHT 不放行（handler 链尾任务有派发机会），在场才进 BASELINE。"""
    base = {
        "phase": "PREFLIGHT",
        "intent_mode": "full_loop",
        "profiler_enabled": True,
        "torch_npu_available": True,
        "dataset_present": True,
        "resolved_present": True,
        "preflight_checked": True,
        "aisbench_env_ok": True,
        "model_path_exists": True,
        "tools_available": True,
        "port_available": True,
        "resolved_npu_devices": "4,5,6,7",
        "resolved_has_serve_command": True,
        "artifact_tamper": False,
        "artifacts_unverified": [],
        "env_blocking": None,
    }
    without = dict(base, versions_snapshot_present=False)
    decision = predicates.decide_next_phase(without)
    assert decision is None or decision.target != "BASELINE", (
        "快照缺席＝不进 BASELINE（versions 任务将派发后重判）"
    )

    with_snapshot = dict(base, versions_snapshot_present=True)
    decision2 = predicates.decide_next_phase(with_snapshot)
    assert decision2 is not None
    assert decision2.target == "BASELINE"
    assert decision2.gate_results["PF-10"] is True

    bypass = dict(base, versions_snapshot_present=False,
                  external_deliverable_validated=True)
    decision3 = predicates.decide_next_phase(bypass)
    assert decision3 is not None and decision3.target == "F_DISTILL"


def test_unblock_into_kernel_rematerializes_the_brief(tmp_path: Path) -> None:
    """发现⑤：BLOCKED→KERNEL 的解除路径补 fire 入口钩——unblock 是 advance
    直调（不经过 _apply_decision 的钩段），漏挂则 brief 不重物化、规划器
    停摆（005059 run 074849 实锤：kernel_brief.json 缺席→3 tick 停滞）。"""
    coordinator, run_dir = _enter_kernel_as_agent(tmp_path)
    try:
        # 交卷→needs_input 停车（BLOCKED）
        workspace = kernel_round_dir(run_dir, 0, 1)
        (workspace / kernel_slot.KERNEL_RESULT_NAME).write_text(
            json.dumps(
                {
                    "schema_version": "1.3",
                    "brief_id": "brief-kernel-c0-r1",
                    "status": "needs_input",
                    "status_detail": "缺料",
                    "identity_echo": {},
                    "proposals": [],
                    "claimed_summary": {},
                    "provenance": {
                        "agent": {"name": "a", "version": "0", "runtime": "t"},
                        "timing": {"started": "t", "ended": "t",
                                    "wall_clock_s": 1, "turns_used": 1},
                        "budget_exhausted": False,
                    },
                }
            ),
            encoding="utf-8",
        )
        _seed_kernel_task(coordinator, "domain.spawn", 1, "succeeded")
        _seed_kernel_task(coordinator, "domain.collect", 1, "succeeded")
        inputs = coordinator._freeze(pm.E_PRIME_REPROFILE, 1)  # noqa: SLF001
        from msagent.tuner_orchestrator.phases.predicates import decide_next_phase

        decision = decide_next_phase({**inputs, "phase": pm.E_PRIME_REPROFILE})
        assert decision is not None and decision.target == pm.BLOCKED
        from msagent.tuner_orchestrator.coordinator import TickOutcome

        coordinator._apply_decision(  # noqa: SLF001 - 停车入 BLOCKED
            TickOutcome(phase=pm.E_PRIME_REPROFILE, round_no=1),
            decision,
            pm.E_PRIME_REPROFILE,
        )
        assert coordinator.machine.phase == pm.BLOCKED

        # 处置：移走旧卷→unblock——入口钩须在解除路径上重物化 brief
        (workspace / kernel_slot.KERNEL_RESULT_NAME).unlink()
        brief_path = workspace / "kernel_brief.json"
        brief_path.unlink()

        coordinator.unblock(detail="补料毕")

        assert coordinator.machine.phase == pm.E_PRIME_REPROFILE
        assert brief_path.is_file(), "解除路径补 fire 入口钩（brief 重物化）"
        events = coordinator.store.events(event_type="kernel_brief_materialized")
        # 解除是恢复同一次调用（非新调起）：invocation_no 两条事件都是 1——
        # BLOCKED→E′ 的解除边本身不计入调起计数（_entry_slot_name 对
        # source=BLOCKED 恒 None，否则会被误记成第 2 次调起、brief 写进
        # 错的工作区，这正是本测试要钉死的回归）
        assert [e["payload"]["invocation_no"] for e in events] == [1, 1]
    finally:
        coordinator.close()


def test_unblock_not_into_kernel_does_not_materialize(tmp_path: Path) -> None:
    """对照腿：解除回非 KERNEL 相位（如 OPERATOR_TUNING）不触发 brief 物化
    ——钩条件＝「跨外层进 KERNEL」，老弧 unblock 零多余动作。"""
    from msagent.tuner_orchestrator.phases import model as pm2

    run_dir = _seed_run(tmp_path)
    coordinator = _coordinator_at(
        run_dir, pm.OPERATOR_TUNING, params={"skip_domains": None}
    )
    try:
        coordinator.machine.advance(
            __import__(
                "msagent.tuner_orchestrator.phases.model", fromlist=["Decision"]
            ).Decision(target=pm2.BLOCKED, reason="test_park")
        )
        assert coordinator.machine.phase == pm2.BLOCKED
        coordinator.unblock(detail="test")
        assert coordinator.machine.phase == pm2.OPERATOR_TUNING
        assert (
            coordinator.store.events(event_type="kernel_brief_materialized") == []
        )
    finally:
        coordinator.close()


def test_entry_slot_name_excludes_blocked_source_for_domain_and_kernel(
    tmp_path: Path,
) -> None:
    """_entry_slot_name 对 source=BLOCKED 恒 None（通用修复，不止 kernel）：
    解除（unblock）恒回到 blocked_from 记的那个相位，从未代表「跨外层进
    某槧位」的新调起——域相位同样会撞这个坑（BLOCKED→DOMAIN_SERVING 的
    解除边若被误计，域轮的 invocation_no/工作区路径会跟 kernel 同样错位）。
    非 BLOCKED 来源的真实跨外层边不受影响（对照腿）。"""
    run_dir = _seed_run(tmp_path)
    coordinator = _coordinator_at(run_dir, pm.PROFILE, params={"skip_domains": ()})
    try:
        assert (
            coordinator._entry_slot_name(  # noqa: SLF001
                {"from": pm.BLOCKED, "to": pm.DOMAIN_SERVING}
            )
            is None
        )
        assert (
            coordinator._entry_slot_name(  # noqa: SLF001
                {"from": pm.BLOCKED, "to": pm.E_PRIME_REPROFILE}
            )
            is None
        )
        # 对照腿：真实跨外层边（非 BLOCKED 来源）照旧判为新调起
        assert (
            coordinator._entry_slot_name(  # noqa: SLF001
                {"from": pm.G_PLAN, "to": pm.DOMAIN_SERVING}
            )
            == "serving"
        )
        assert (
            coordinator._entry_slot_name(  # noqa: SLF001
                {"from": pm.PROFILE, "to": pm.E_PRIME_REPROFILE}
            )
            == "kernel"
        )
    finally:
        coordinator.close()
