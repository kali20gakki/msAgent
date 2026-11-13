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

from msagent.tuner_orchestrator.domains import kernel_slot
from msagent.tuner_orchestrator.domains.brief import kernel_round_dir
from msagent.tuner_orchestrator.domains.registry import (
    DEFAULT_IMPL,
    IMPL_VALUES,
    load_domain_plugins,
    registry_path,
)
from msagent.tuner_orchestrator.phases import handlers
from msagent.tuner_orchestrator.phases import model as pm
from msagent.tuner_orchestrator.phases import predicates
from test_kernel_slot import _apply, _coordinator_at, _seed_run

_KERNEL_AGENT_ENTRY = {
    "entry": "kernel-agent-probe",
    "invocation": ["probe-runner", "--brief", "{brief}"],
    "form": "propositional",
    "impl": "agent",
}


# ---------------------------------------------------------------- 注册面


def test_registry_accepts_kernel_slot_outside_the_chain(tmp_path: Path) -> None:
    """kernel 槧位注册过词表门但不走链位门（它不是域链成员）。"""
    registry_path(tmp_path).write_text(
        json.dumps({"kernel": _KERNEL_AGENT_ENTRY}), encoding="utf-8"
    )
    registry, errors = load_domain_plugins(tmp_path)
    assert errors == []
    assert registry is not None
    entry = registry.entry_for("kernel")
    assert entry is not None
    assert entry.impl == "agent"
    assert entry.slot not in registry.slots_in_order()  # 链序只含域槧位


def test_registry_impl_defaults_to_internal(tmp_path: Path) -> None:
    """缺 impl 键＝缺省 internal——老注册件（不带此键）零破坏。"""
    entry_without_impl = {k: v for k, v in _KERNEL_AGENT_ENTRY.items() if k != "impl"}
    registry_path(tmp_path).write_text(
        json.dumps({"kernel": entry_without_impl}), encoding="utf-8"
    )
    registry, errors = load_domain_plugins(tmp_path)
    assert errors == []
    assert registry is not None
    entry = registry.entry_for("kernel")
    assert entry is not None and entry.impl == DEFAULT_IMPL == "internal"


def test_registry_rejects_unknown_impl_value(tmp_path: Path) -> None:
    """impl 词表封闭——表外值具名拒收（fail-closed）。"""
    bad = dict(_KERNEL_AGENT_ENTRY, impl="leased_runner")
    registry_path(tmp_path).write_text(
        json.dumps({"kernel": bad}), encoding="utf-8"
    )
    registry, errors = load_domain_plugins(tmp_path)
    assert registry is None
    assert any("kernel.impl" in e.field for e in errors)
    assert list(IMPL_VALUES) == ["internal", "agent"]


# ---------------------------------------------------------------- 规划面


def _enter_kernel_as_agent(tmp_path: Path, *, with_serving: bool = False):
    """出：停于 E_PRIME_REPROFILE、注册 kernel impl=agent 的协调器
    （已走一次 PROFILE→E_PRIME_REPROFILE 的真迁移，entry 钩已物化 brief）。"""
    run_dir = _seed_run(tmp_path)
    plugins = {"kernel": _KERNEL_AGENT_ENTRY}
    if with_serving:
        plugins["serving"] = {
            "entry": "serving-stub",
            "invocation": ["probe", "--brief", "{brief}"],
            "form": "propositional",
        }
    registry_path(run_dir).write_text(json.dumps(plugins), encoding="utf-8")
    coordinator = _coordinator_at(run_dir, pm.PROFILE)
    _apply(coordinator, pm.PROFILE, pm.E_PRIME_REPROFILE, pm.ExitReason.PROFILE_READY)
    assert coordinator.machine.phase == pm.E_PRIME_REPROFILE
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


def test_impl_internal_is_the_default_zero_injection(tmp_path: Path) -> None:
    """未注册 kernel（或注册但 impl=internal）：impl A 的判定不受扰动——
    kernel_impl_agent=False，决策走原 _profile_decide 路径（画像交付件）。"""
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


def test_decide_reloops_when_partial_with_sufficient_claimed_gain() -> None:
    """status=partial（agent 自家预算/会话尽、报 Best-so-far）＋claimed 增益
    过衰减门槛（首轮门槛 1.0%）——三闸全开，再独立调一次 agent。"""
    result = {
        "status": "partial",
        "proposals": ["proposals/kernel-best.json"],
        "claimed_summary": {"claimed_e2e_delta_pct": 5.0},
    }
    decision = predicates._kernel_agent_decide(_inputs(result))  # noqa: SLF001
    assert decision is not None
    assert decision.target == pm.E_PRIME_REPROFILE
    assert decision.reason == pm.ExitReason.KEEP_CONTINUE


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


def test_decide_closes_no_gain_when_partial_but_claimed_gain_misses_threshold() -> None:
    """status=partial 但 claimed 增益不到衰减门槛（首轮 1.0%）——不值得再
    调一次，收口 STOP_NO_GAIN（不是 budget：agent 自家预算尽≠run 墙钟尽）。"""
    result = {
        "status": "partial",
        "proposals": ["proposals/kernel-best.json"],
        "claimed_summary": {"claimed_e2e_delta_pct": 0.2},
    }
    decision = predicates._kernel_agent_decide(_inputs(result))  # noqa: SLF001
    assert decision is not None
    assert decision.target == pm.CLOSE
    assert decision.reason == pm.ExitReason.STOP_NO_GAIN


def test_decide_closes_no_gain_when_partial_without_a_claimed_number() -> None:
    """无证据（没给 claimed_e2e_delta_pct）＝保守侧关门——不猜增益。"""
    result = {"status": "partial", "proposals": []}
    decision = predicates._kernel_agent_decide(_inputs(result))  # noqa: SLF001
    assert decision is not None
    assert decision.target == pm.CLOSE
    assert decision.reason == pm.ExitReason.STOP_NO_GAIN


def test_decide_closes_max_rounds_when_the_slot_call_cap_is_hit() -> None:
    """decay 开（claimed 增益够）但槧位调起数已达上限——STOP_MAX_ROUNDS。"""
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
    assert decision.reason == pm.ExitReason.STOP_MAX_ROUNDS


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
    路由到 _kernel_agent_decide，不是巧合的手拼结果。"""
    result = {
        "status": "partial",
        "proposals": ["proposals/x.json"],
        "claimed_summary": {"claimed_e2e_delta_pct": 5.0},
    }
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
    assert decision.target == pm.E_PRIME_REPROFILE
    assert decision.reason == pm.ExitReason.KEEP_CONTINUE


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
