"""KERNEL impl=agent（P0）：注册面 kernel 槧位＋impl 开关、spawn/collect
派发、决策节点（close／域接手／reloop）、exit 钩对外部 agent 交卷的让路。

四件事对齐 1112 设计档：①注册面认 kernel 槧位且不走链位门、impl 缺省
internal／可选 agent；②DOMAIN_KERNEL 驻留态下规划器按「交卷了吗」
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

from tuner.domains import kernel_slot
from tuner.domains.brief import kernel_round_dir
from tuner.domains.registry import (
    BUILTIN_AGENTS,
    builtin_registry,
)
from tuner.phases import handlers
from tuner.phases import model as pm
from tuner.phases import domain_machine as dm
from tuner.phases import predicates
from test_kernel_slot import _RESOLVED, _apply, _coordinator_at, _seed_run


# ---------------------------------------------------------------- 登记表


def test_builtin_table_kernel_entry_is_the_agent_impl() -> None:
    """登记表 kernel 条目＝外部 agent 形态（模板占位符三件齐全）；
    11-19 收归后 kernel 是链首位成员（链序 kernel→serving→…）。"""
    registry = builtin_registry()
    entry = registry.entry_for("kernel")
    assert entry is not None
    assert "{python}" in entry.invocation[0]
    assert any("{brief}" in a for a in entry.invocation)
    assert any("{run_root}" in a for a in entry.invocation)
    assert entry.slot in registry.slots_in_order()
    assert registry.slots_in_order()[0] == "quant"


def test_builtin_table_skip_list_filters_domains_not_kernel() -> None:
    """跳过名单：指定域被滤除、kernel 不受影响；全跳＝空登记表。"""
    registry = builtin_registry(skip={"serving"})
    assert registry.entry_for("serving") is None
    assert registry.entry_for("kernel") is not None
    assert "kernel" in BUILTIN_AGENTS


# ---------------------------------------------------------------- 规划面


def _enter_kernel_as_agent(tmp_path: Path, *, with_serving: bool = False):
    """出：停于 DOMAIN_KERNEL 的协调器（登记表 kernel 条目缺省 impl=agent，
    已走一次 PROFILE→DOMAIN_KERNEL 的真迁移，entry 钩已物化 brief；
    让渡（service.stop）已确认——登记表当前默认 leased，spawn 前必过这步，
    与域链共用同一检查函数 ``_yield_service_task``）。"""
    run_dir = _seed_run(tmp_path)
    coordinator = _coordinator_at(run_dir, pm.PROFILE, params={"skip_domains": ()})
    _apply(coordinator, pm.PROFILE, pm.DOMAIN_KERNEL, pm.ExitReason.PROFILE_READY)
    assert coordinator.machine.phase == pm.DOMAIN_KERNEL
    # 裁②「包含」：kernel 调起占一轮——PROFILE→DOMAIN_KERNEL 换轮（round 1→2）
    round_no = coordinator.machine.round_no
    assert round_no == 2
    # kernel 相位同走域子状态机：起笔＋推进到 SPAWN（service.stop 已确认）
    coordinator._ensure_domain_state(round_no, pm.DOMAIN_KERNEL)  # noqa: SLF001
    _seed_kernel_task(coordinator, "service.stop", 1, "succeeded")
    coordinator._advance_domain_state(round_no, pm.DOMAIN_KERNEL)  # noqa: SLF001
    return coordinator, run_dir


def test_freeze_flags_kernel_impl_agent_and_reads_the_brief(tmp_path: Path) -> None:
    """冻结面＝域面单 IO 点（11-19 收归域链）：slot=kernel、子状态走域机；
    brief 物化归规划时，冻结面不再携带 kernel_agent_* 键。"""
    coordinator, run_dir = _enter_kernel_as_agent(tmp_path)
    try:
        inputs = coordinator._freeze(pm.DOMAIN_KERNEL, coordinator.machine.round_no)  # noqa: SLF001
        assert inputs["slot"] == pm.KERNEL_SLOT_KEY
        assert inputs["domain_state"] == "DOMAIN_SPAWN"
        assert "kernel_agent_brief" not in inputs
        assert "kernel_agent_result" not in inputs
        # 规划器物化面：brief 落在本次调用坐标的工作区（kernel_brief.json）
        from tuner.monitor import RunMonitor
        from tuner.phases import handlers as h

        context = coordinator._plan_context(  # noqa: SLF001
            pm.DOMAIN_KERNEL, coordinator.machine.round_no, inputs
        )
        assert h._kernel_brief_at_plan(context)["domain"] == "kernel"  # noqa: SLF001
        assert (kernel_round_dir(run_dir, 0, 1) / "kernel_brief.json").is_file()
        h._kernel_brief_at_plan(context)  # noqa: SLF001 - a retry reuses the same brief
        published = coordinator.store.events(event_type="kernel_brief_materialized")
        assert len(published) == 1
        frame = RunMonitor(run_dir).poll()
        assert Path(frame.kernel.workspace) == Path("kernel/c0-r1")
        assert frame.kernel.invocation_no == 1
    finally:
        coordinator.close()


def test_kernel_leased_handoff_active_gates_on_phase_and_impl(
    tmp_path: Path,
) -> None:
    """让渡窗判据（域机相位——kernel 相位同样豁免端口探测，11-19 顺带
    正确化：任何域租借窗内不探，避免把 agent 自测误判为外部占用）。"""
    coordinator, run_dir = _enter_kernel_as_agent(tmp_path)
    try:
        assert coordinator._leased_handoff_active() is True  # noqa: SLF001
    finally:
        coordinator.close()

    # 负腿：不在 KERNEL 外层相位——判 False
    other_run_dir = _seed_run(tmp_path / "other")
    other_coordinator = _coordinator_at(other_run_dir, pm.PROFILE)
    try:
        assert other_coordinator.machine.phase == pm.PROFILE
        assert (
            other_coordinator._leased_handoff_active() is False  # noqa: SLF001
        )
    finally:
        other_coordinator.close()


def test_planner_yields_the_service_before_spawning_when_leased(
    tmp_path: Path,
) -> None:
    """让渡检查未过（service.stop 尚无成功行）：规划器派 service.stop，不派
    domain.spawn——与域链共用 ``_yield_service_task``，不是独立复刻一份
    （此前 KERNEL 独立复刻的简化规划器就漏了这一步，leased 切换后真机会
    撞服务/卡冲突）。"""
    run_dir = _seed_run(tmp_path)
    coordinator = _coordinator_at(run_dir, pm.PROFILE, params={"skip_domains": ()})
    _apply(coordinator, pm.PROFILE, pm.DOMAIN_KERNEL, pm.ExitReason.PROFILE_READY)
    try:
        coordinator._ensure_domain_state(coordinator.machine.round_no, pm.DOMAIN_KERNEL)  # noqa: SLF001
        inputs = coordinator._freeze(pm.DOMAIN_KERNEL, coordinator.machine.round_no)  # noqa: SLF001
        context = coordinator._plan_context(  # noqa: SLF001
            pm.DOMAIN_KERNEL, coordinator.machine.round_no, inputs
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
        inputs = coordinator._freeze(pm.DOMAIN_KERNEL, coordinator.machine.round_no)  # noqa: SLF001
        context = coordinator._plan_context(  # noqa: SLF001
            pm.DOMAIN_KERNEL, coordinator.machine.round_no, inputs
        )
        tasks = handlers.plan_tasks(context)
        assert [t.kind for t in tasks] == ["domain.spawn"]
        assert tasks[0].params["slot"] == pm.KERNEL_SLOT_KEY
        assert tasks[0].params["brief"]["domain"] == "kernel"
        # 不设租约上限（11-26）：lease 与 brief 的 deadline 同为 None，
        # 不再有「deadline＋flush 让位」的租约换算
        assert tasks[0].params["lease_window_s"] is None
        assert tasks[0].params["brief"]["process"]["deadline_wall_clock_s"] is None
        assert tasks[0].params["brief"]["resource_grant"]["lease_window_s"] is None

        # 落一行发车成功——第二拍该派 domain.collect
        _seed_kernel_task(coordinator, "domain.spawn", 1, "succeeded")
        coordinator._advance_domain_state(coordinator.machine.round_no, pm.DOMAIN_KERNEL)  # noqa: SLF001
        inputs = coordinator._freeze(pm.DOMAIN_KERNEL, coordinator.machine.round_no)  # noqa: SLF001
        context = coordinator._plan_context(  # noqa: SLF001
            pm.DOMAIN_KERNEL, coordinator.machine.round_no, inputs
        )
        tasks = handlers.plan_tasks(context)
        assert [t.kind for t in tasks] == ["domain.collect"]
        assert tasks[0].params["slot"] == pm.KERNEL_SLOT_KEY

        # A file alone cannot skip collect, even if a child finishes between ticks.
        workspace = kernel_round_dir(run_dir, 0, 1)
        workspace.mkdir(parents=True, exist_ok=True)
        (workspace / kernel_slot.KERNEL_RESULT_NAME).write_text(
            json.dumps({"status": "completed", "proposals": []}),
            encoding="utf-8",
        )
        inputs = coordinator._freeze(pm.DOMAIN_KERNEL, coordinator.machine.round_no)  # noqa: SLF001
        context = coordinator._plan_context(  # noqa: SLF001
            pm.DOMAIN_KERNEL, coordinator.machine.round_no, inputs
        )
        assert [task.kind for task in handlers.plan_tasks(context)] == ["domain.collect"]
    finally:
        coordinator.close()


# ---------------------------------------------------------------- 决策节点


def _inputs(result_status, **routing) -> dict:
    """CONTROL 出口的域面冻结基座（11-19 收归：kernel 与域同判 control_decision）。

    旧 kernel 键（kernel_agent_result/kernel_agent_invocation_no）已退役；
    result_status/round_outcome 由子状态机收账写入。"""
    base = {
        "domain_state": "DOMAIN_CONTROL",
        "slot": pm.KERNEL_SLOT_KEY,
        "macro_cycle": 0,
        "slot_invocation_no": 1,
        "result_status": result_status,
        "round_outcome": "delivered",
        "goal_reached": False,
        "cycle_gain_pct": None,
        "remaining_budget_s": 20_000.0,
        "min_run_window_s": 3600,
        "round_no": 1,
        "max_rounds": None,
        "search_space_remaining": True,
        "next_domain_phase": None,
        "env_blocking": False,
    }
    base.update(routing)
    return base


def test_decide_stays_when_not_yet_delivered() -> None:
    """未交卷（子状态未到 CONTROL）＝相位出口停留，规划器继续派 spawn/collect。"""
    assert predicates._domain_phase(_inputs("partial", domain_state="DOMAIN_COLLECT")) is None  # noqa: SLF001


def test_decide_parks_needs_input_as_blocked() -> None:
    """needs_input＝缺料没开工，不是终局——BLOCKED 可解除停车（人补料后
    resume --unblock），停车 detail 带处置指路（含移走旧卷，spawn 闸①
    见卷在场即不重跑）。裁③「都停车等人」对 kernel 与域同判。"""
    decision = predicates.decide_next_phase(
        {**_inputs("needs_input", round_outcome="needs_input",
                   status_detail="缺 kernel_context"),
         "phase": pm.DOMAIN_KERNEL}
    )
    assert decision is not None
    assert decision.target == pm.BLOCKED
    assert decision.blocked_reason == "BLOCKED_KERNEL_NEEDS_INPUT"
    assert "kernel_context" in (decision.detail or "")
    assert "resume --unblock" in (decision.detail or "")


def test_decide_is_claim_agnostic_partial_never_reloops_without_measured_input() -> None:
    """claims 永不进门（§9.1）：衰减闸输入恒 None（实测列唯一写入面＝重测窗，
    未接前无合法输入即关门）——partial 无论 claimed 增益报多少，判定与
    不报完全一致（双腿对照），收口 STOP_NO_GAIN（首关闸＝decay）。"""
    with_claims = _inputs(
        "partial", claimed_summary={"claimed_e2e_delta_pct": 5.0}
    )
    bare = _inputs("partial")
    rich_decision = dm.control_decision(with_claims)
    bare_decision = dm.control_decision(bare)
    for decision in (rich_decision, bare_decision):
        assert decision is not None
        assert decision.target == pm.FINAL_BENCH
        assert decision.reason == pm.ExitReason.STOP_NO_GAIN
    assert rich_decision.reason == bare_decision.reason
    assert rich_decision.target == bare_decision.target


def test_decide_does_not_reloop_on_completed_even_with_a_proposal() -> None:
    """status=completed（agent 自己的内环已走完、Best 已定）——再调一次
    agent 挖不出更多东西，status 终局语义优先于占位闸——链走尽且末域交
    completed 是**正常收口**（11-25 裁 D6），不是「没料可挖」。"""
    decision = dm.control_decision(_inputs("completed"))
    assert decision is not None
    assert decision.target == pm.FINAL_BENCH
    assert decision.reason == pm.ExitReason.STOP_CHAIN_COMPLETED


def test_decide_hands_off_to_the_next_domain_when_proposals_are_empty() -> None:
    decision = dm.control_decision(
        _inputs("exhausted", round_outcome="exhausted",
                next_domain_phase=pm.DOMAIN_HYPERPARAM)
    )
    assert decision is not None
    assert decision.target == pm.DOMAIN_HYPERPARAM
    assert decision.reason == pm.ExitReason.SWITCH_DOMAIN


def test_decide_hands_off_even_when_partial_qualifies_for_reloop() -> None:
    """域接手优先于「值得再独立调一次」——链上还有未访域就改道，不管本次
    KERNEL 账算得值不值（链推进优先于三闸，control_decision 判序）。"""
    decision = dm.control_decision(
        _inputs("partial", round_outcome="delivered",
                next_domain_phase=pm.DOMAIN_HYPERPARAM)
    )
    assert decision is not None
    assert decision.target == pm.DOMAIN_HYPERPARAM
    assert decision.reason == pm.ExitReason.SWITCH_DOMAIN


def test_decide_closes_exhausted_when_no_domain_is_registered() -> None:
    decision = dm.control_decision(
        _inputs("exhausted", round_outcome="exhausted")
    )
    assert decision is not None
    assert decision.target == pm.FINAL_BENCH
    assert decision.reason == pm.ExitReason.STOP_EXHAUSTED


def test_decide_closes_max_rounds_when_the_slot_call_cap_is_hit() -> None:
    """轮帽达帽＝max_rounds 闸真关（gate_results 里点名）；关闸理由取首关闸
    decay（无实测输入恒关），max_rounds 的独立理由要等实测列接上才轮到报。"""
    decision = dm.control_decision(
        _inputs("partial", round_no=3, max_rounds=3)
    )
    assert decision is not None
    assert decision.target == pm.FINAL_BENCH
    assert decision.reason == pm.ExitReason.STOP_NO_GAIN
    assert decision.gate_results["max_rounds"] is False
    assert decision.gate_results["search_space"] is True


def test_decide_closes_budget_when_the_run_wall_clock_is_insufficient() -> None:
    """运行级墙钟预算门——即便其余闸全开、链上有未访域，可支配余量撑不起
    最小可跑窗也直接收口（预算门高于任何建议，不走域接手）。"""
    decision = dm.control_decision(
        _inputs("partial", remaining_budget_s=10.0,
                next_domain_phase=pm.DOMAIN_HYPERPARAM)
    )
    assert decision is not None
    assert decision.target == pm.CLOSE
    assert decision.reason == pm.ExitReason.STOP_BUDGET


def test_decide_closes_failed_with_error_reason() -> None:
    decision = dm.control_decision(
        _inputs("failed", round_outcome="failed", status_detail="崩了")
    )
    assert decision is not None
    assert decision.target == pm.CLOSE
    assert decision.reason == pm.ExitReason.CLOSE_WITH_ERROR
    assert decision.detail.startswith("崩了")


def test_decide_next_phase_dispatches_to_the_kernel_agent_decider() -> None:
    """集成面：decide_next_phase 按 phase 路由到 _domain_phase（E′ 相位的
    出口判定＝子状态机 CONTROL 的 control_decision），不是巧合的手拼结果。
    needs_input 形走停车分支（BLOCKED 面）恰好也经同一条路。"""
    inputs = {
        "phase": pm.DOMAIN_KERNEL,
        "domain_state": "DOMAIN_CONTROL",
        "slot": pm.KERNEL_SLOT_KEY,
        "result_status": "needs_input",
        "round_outcome": "needs_input",
        "status_detail": "缺料",
        "run_dir": ".",
        "macro_cycle": 0,
        "slot_invocation_no": 1,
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
    """kernel 槽的出边＝部署链位置决定：前向到 hyperparam、回边到链首 quant；
    终局三出口（FINAL_BENCH/CLOSE/BLOCKED）由编排器管理。宏周期回链首。"""
    targets = pm.TRANSITIONS[pm.DOMAIN_KERNEL]
    assert targets == frozenset(
        {
            pm.DOMAIN_QUANT,
            pm.DOMAIN_HYPERPARAM,
            pm.FINAL_BENCH,
            pm.CLOSE,
            pm.BLOCKED,
        }
    )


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

    from tuner.domains.brief import build_domain_brief
    from domain_agents.kernel.kernel_agent_entry import spine_review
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


def test_resolve_config_path_defaults_to_the_packaged_profile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """解析序＝CLI 显式值 > 环境变量 > **随包那份**。

    配置文件跟着代码走（resources 进 wheel 的 packages），所以缺省零配置
    ——此前要求每台机器 export 一次 TUNER_KERNEL_AGENT_CONFIG 是凭空多加
    一道装机工序，忘了就起不来；环境变量降级为「换 profile 的覆盖口」。
    """
    from domain_agents.kernel.kernel_agent_entry import (
        CONFIG_ENV_VAR,
        packaged_config_path,
        resolve_config_path,
    )

    monkeypatch.setenv(CONFIG_ENV_VAR, "/env/agent-sdk.yaml")
    assert resolve_config_path("/cli/agent-sdk.yaml") == "/cli/agent-sdk.yaml"
    assert resolve_config_path(None) == "/env/agent-sdk.yaml"

    # 零配置：两个覆盖口都不给，落随包那份（真在场、可读）
    monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)
    packaged = packaged_config_path()
    assert packaged is not None and packaged.is_file()
    assert resolve_config_path(None) == str(packaged)
    assert "roles" in packaged.read_text(encoding="utf-8")

    # 连包资源都定位不到才 fail-loud（装机不完整）
    monkeypatch.setattr(
        "domain_agents.kernel.kernel_agent_entry.packaged_config_path",
        lambda: None,
    )
    with pytest.raises(RuntimeError, match="定位不到随包"):
        resolve_config_path(None)


def test_builtin_table_kernel_invocation_has_no_absolute_config_path() -> None:
    """登记表回归钉：kernel 条目的 invocation 不得把 --config 写成机器绝对
    路径——那个值是装机面环境变量的事实，不是模板字面量（见发现⑥教训：
    手写 domain_plugins.json 时代的绝对路径形态不得抄回代码内置模板）。"""
    from tuner.domains.registry import BUILTIN_AGENTS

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
            "phase": pm.DOMAIN_KERNEL,
            "round_no": coordinator.machine.round_no,
            "state": "queued",
            "idempotency_key": task_id,
            "params": {
                "slot": slot,
                "macro_cycle": 0,
                # 调用坐标的轮分量＝槽位调用数（与 kernel_round_dir 同源），
                # 不是盘面轮号——裁②后两者分家，行键面仍按调用坐标对表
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
    if kind == "domain.collect" and state == "succeeded":
        coordinator.store.record_task_metrics(task_id, {"status": "needs_input"})
    if kind == "domain.spawn" and state == "succeeded":
        coordinator.store.record_task_metrics(task_id, {"pid": 4242})
    return task_id


def test_planner_respawns_with_next_attempt_after_a_failed_collect(
    tmp_path: Path,
) -> None:
    """收账失败烧发车：spawn(1) 成功＋collect(1) 失败（进程死了没交卷）→
    判定层判重试（RESULT_REJECTED_RETRY，尝试号 2）→ 规划器重发 spawn
    （不是对死进程反复收账直到熔断）。"""
    coordinator, run_dir = _enter_kernel_as_agent(tmp_path)
    try:
        _seed_kernel_task(coordinator, "domain.spawn", 1, "succeeded")
        coordinator._advance_domain_state(coordinator.machine.round_no, pm.DOMAIN_KERNEL)  # noqa: SLF001 - SPAWN→COLLECT
        _seed_kernel_task(coordinator, "domain.collect", 1, "failed")
        coordinator._advance_domain_state(coordinator.machine.round_no, pm.DOMAIN_KERNEL)  # noqa: SLF001 - COLLECT→重试

        inputs = coordinator._freeze(pm.DOMAIN_KERNEL, coordinator.machine.round_no)  # noqa: SLF001
        assert inputs["spawn_attempts"] == 2
        assert inputs["domain_state"] == "DOMAIN_SPAWN"
        context = coordinator._plan_context(  # noqa: SLF001
            pm.DOMAIN_KERNEL, coordinator.machine.round_no, inputs
        )
        tasks = handlers.plan_tasks(context)
        assert [t.kind for t in tasks] == ["domain.spawn"]
        assert tasks[0].params["spawn_attempt"] == 2
    finally:
        coordinator.close()


def test_needs_input_park_then_recovery_respawns_after_result_removal(
    tmp_path: Path,
) -> None:
    """needs_input 恢复全链（裁③停车＋unblock 重整装）：交卷→CONTROL 停车
    BLOCKED；操作者补料＋移走旧卷后 resume --unblock——重整装烧掉旧发车
    （尝试号＋1、旧 spawn/collect 成功行按号键出判定面）→ 规划器对新尝试
    号重发 spawn。没有这步，恢复路径会一直读到「已交卷」当场再停车。"""
    coordinator, run_dir = _enter_kernel_as_agent(tmp_path)
    try:
        workspace = kernel_round_dir(run_dir, 0, 1)
        workspace.mkdir(parents=True, exist_ok=True)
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
        coordinator._advance_domain_state(coordinator.machine.round_no, pm.DOMAIN_KERNEL)  # noqa: SLF001
        _seed_kernel_task(coordinator, "domain.collect", 1, "succeeded")
        coordinator._advance_domain_state(coordinator.machine.round_no, pm.DOMAIN_KERNEL)  # noqa: SLF001 - COLLECT→CONTROL(needs_input)

        # 交卷在场 → 出口停车（BLOCKED_KERNEL_NEEDS_INPUT）
        inputs = coordinator._freeze(pm.DOMAIN_KERNEL, coordinator.machine.round_no)  # noqa: SLF001
        decision = predicates.decide_next_phase(
            {**inputs, "phase": pm.DOMAIN_KERNEL}
        )
        assert decision is not None
        assert decision.target == pm.BLOCKED

        # 操作者处置：移走旧卷；unblock → 重整装（退回 YIELD＋烧发车）
        result_path.unlink()
        from tuner.coordinator import TickOutcome

        coordinator._apply_decision(  # noqa: SLF001 - 停车入 BLOCKED
            TickOutcome(phase=pm.DOMAIN_KERNEL, round_no=coordinator.machine.round_no),
            decision,
            pm.DOMAIN_KERNEL,
        )
        coordinator.unblock(detail="补料毕")
        assert coordinator.machine.phase == pm.DOMAIN_KERNEL

        inputs = coordinator._freeze(pm.DOMAIN_KERNEL, coordinator.machine.round_no)  # noqa: SLF001
        assert inputs["domain_state"] == "DOMAIN_YIELD"
        assert inputs["spawn_attempts"] == 2
        coordinator._advance_domain_state(coordinator.machine.round_no, pm.DOMAIN_KERNEL)  # noqa: SLF001 - YIELD→SPAWN
        inputs = coordinator._freeze(pm.DOMAIN_KERNEL, coordinator.machine.round_no)  # noqa: SLF001
        context = coordinator._plan_context(  # noqa: SLF001
            pm.DOMAIN_KERNEL, coordinator.machine.round_no, inputs
        )
        tasks = handlers.plan_tasks(context)
        assert [t.kind for t in tasks] == ["domain.spawn"]
        assert tasks[0].params["spawn_attempt"] == 2
    finally:
        coordinator.close()


def test_env_versions_alias_maps_executor_key_names(tmp_path: Path) -> None:
    """发现④半 B：env.versions 执行器写盘键名 cann_version 归一进 brief 的
    schema 键名——机器自写快照（cann_version 形）与人工快照（cann 形）两侧
    都过四键校验。"""
    from tuner.domains import brief as dbrief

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
        "gpqa_dataset_present": True,
        "resolved_present": True,
        "preflight_checked": True,
        "aisbench_env_ok": True,
        "environment_contract_ok": True,
        "model_path_exists": True,
        "tools_available": True,
        "port_available": True,
        "resolved_npu_devices": "4,5,6,7",
        "resolved_has_serve_command": True,
        "artifact_tamper": False,
        "artifacts_unverified": [],
        "env_blocking": None,
        # PF-13/PF-14 满绿：本用例钉的是 PF-10 的语义，agent 后端链按通供给
        "agent_sdk_importable": True,
        "claude_cli_path": "/usr/local/bin/claude",
        "claude_version": "1.0.0",
        "gateway_reachable": True,
        "anthropic_key_set": True,
        "agent_runtime_missing": [],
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
    assert decision3 is None or decision3.target != pm.DOMAIN_KERNEL


def test_unblock_into_kernel_rearms_and_plan_refires_the_brief(tmp_path: Path) -> None:
    """解除回 kernel 相位的恢复面（005059 实锤的批1 形态）：unblock 重整装
    （退回 YIELD＋烧发车）——brief 不在 unblock 时物化（入口钩已退役），
    规划器在 SPAWN 态按需物化（在场即读，缺席即写）。"""
    coordinator, run_dir = _enter_kernel_as_agent(tmp_path)
    try:
        workspace = kernel_round_dir(run_dir, 0, 1)
        workspace.mkdir(parents=True, exist_ok=True)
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
        coordinator._advance_domain_state(coordinator.machine.round_no, pm.DOMAIN_KERNEL)  # noqa: SLF001
        _seed_kernel_task(coordinator, "domain.collect", 1, "succeeded")
        coordinator._advance_domain_state(coordinator.machine.round_no, pm.DOMAIN_KERNEL)  # noqa: SLF001 - COLLECT→CONTROL
        inputs = coordinator._freeze(pm.DOMAIN_KERNEL, coordinator.machine.round_no)  # noqa: SLF001
        from tuner.phases.predicates import decide_next_phase

        decision = decide_next_phase({**inputs, "phase": pm.DOMAIN_KERNEL})
        assert decision is not None and decision.target == pm.BLOCKED
        from tuner.coordinator import TickOutcome

        coordinator._apply_decision(  # noqa: SLF001 - 停车入 BLOCKED
            TickOutcome(phase=pm.DOMAIN_KERNEL, round_no=coordinator.machine.round_no),
            decision,
            pm.DOMAIN_KERNEL,
        )
        assert coordinator.machine.phase == pm.BLOCKED

        # 处置：移走旧卷＋删 brief→unblock——重整装不物化（规划时物化）
        (workspace / kernel_slot.KERNEL_RESULT_NAME).unlink()
        brief_path = workspace / "kernel_brief.json"
        brief_path.unlink(missing_ok=True)  # 批1 起规划时物化——可能从未在场

        coordinator.unblock(detail="补料毕")
        assert coordinator.machine.phase == pm.DOMAIN_KERNEL
        assert not brief_path.is_file(), "unblock 本身不物化（规划时按需）"
        state = json.loads(
            (run_dir / "state" / f"domain-r{coordinator.machine.round_no}.json").read_text("utf-8")
        )
        assert state["domain_state"] == "DOMAIN_YIELD"
        assert state["spawn_attempts"] == 2
        assert "round_outcome" not in state

        # 规划器在发车前按需物化——brief 重现，同一调用坐标（invocation 1）
        coordinator._advance_domain_state(coordinator.machine.round_no, pm.DOMAIN_KERNEL)  # noqa: SLF001 - YIELD→SPAWN
        inputs = coordinator._freeze(pm.DOMAIN_KERNEL, coordinator.machine.round_no)  # noqa: SLF001
        context = coordinator._plan_context(  # noqa: SLF001
            pm.DOMAIN_KERNEL, coordinator.machine.round_no, inputs
        )
        tasks = handlers.plan_tasks(context)
        assert [t.kind for t in tasks] == ["domain.spawn"]
        assert brief_path.is_file(), "规划时物化按需补 fire"
    finally:
        coordinator.close()


def test_unblock_not_into_kernel_does_not_materialize(tmp_path: Path) -> None:
    """解除回 PRELUDE 阶段不触发 KERNEL brief 物化。"""
    run_dir = _seed_run(tmp_path)
    coordinator = _coordinator_at(run_dir, pm.PROFILE, params={"skip_domains": ()})
    try:
        coordinator.machine.advance(
            pm.Decision(target=pm.BLOCKED, reason="test_park")
        )
        assert coordinator.machine.phase == pm.BLOCKED
        coordinator.unblock(detail="test")
        assert coordinator.machine.phase == pm.PROFILE
        assert coordinator.store.events(event_type="kernel_brief_materialized") == []
    finally:
        coordinator.close()


def test_entry_slot_name_excludes_blocked_source_for_domain_and_kernel(
    tmp_path: Path,
) -> None:
    """_entry_slot_name 对 source=BLOCKED 恒 None（通用修复，不止 kernel）：
    解除（unblock）恒回到 blocked_from 记的那个相位，从未代表「跨外层进
    某槧位」的新调起——域相位同样会撞这个坑（BLOCKED→DOMAIN_HYPERPARAM 的
    解除边若被误计，域轮的 invocation_no/工作区路径会跟 kernel 同样错位）。
    非 BLOCKED 来源的真实跨外层边不受影响（对照腿）。"""
    run_dir = _seed_run(tmp_path)
    coordinator = _coordinator_at(run_dir, pm.PROFILE, params={"skip_domains": ()})
    try:
        assert (
            coordinator._entry_slot_name(  # noqa: SLF001
                {"from": pm.BLOCKED, "to": pm.DOMAIN_HYPERPARAM}
            )
            is None
        )
        assert (
            coordinator._entry_slot_name(  # noqa: SLF001
                {"from": pm.BLOCKED, "to": pm.DOMAIN_KERNEL}
            )
            is None
        )
        # 对照腿：真实跨外层边（非 BLOCKED 来源）照旧判为新调起
        assert (
            coordinator._entry_slot_name(  # noqa: SLF001
                {"from": pm.DOMAIN_KERNEL, "to": pm.DOMAIN_HYPERPARAM}
            )
            == "hyperparam"
        )
        assert (
            coordinator._entry_slot_name(  # noqa: SLF001
                {"from": pm.PROFILE, "to": pm.DOMAIN_KERNEL}
            )
            == "kernel"
        )
    finally:
        coordinator.close()
