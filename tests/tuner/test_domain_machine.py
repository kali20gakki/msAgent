"""域弧子状态机的测试（DOMAIN_KERNEL/DOMAIN_HYPERPARAM 相位的推进器）。

六面钉：

* **迁移表**——唯一权威穷举（CONTROL 终态零出边）＋分型初始态（租借让渡
  起步、提议直接发车）；
* **预算账本纯函数**——可支配余量（None 总量＝无预算面）、轮租约
  min(余量,上限)、发车闸、reloop 三闸（衰减阈值表 cycle0→1.0%/cycle1→
  0.55%——与模型级 keep 阈值同一衰减函数换周期键）；
* **apply 面**——旗标合并（在位替换/缺席追加/False 摘除/True 裸开关/
  快照整场面/位置参数保留/= 形态归一/重复键不残留）、派生 resolved 合成
  （files 类 v1 边界返 None、旗标面无起服面不落——宁跳不测错配置）；
* **判定**——adjudicate 门序（带内＝无增益、带缺席旧口径、golden 必过、
  回归轴、无读数）、best keeper 只认实测列（claims 不参与排序）；
* **decide 矩阵**——七子状态逐态（停留 None＝「尚未完成」与判负走
  CONTROL 可区分；重试一次再败＝域轮负；files 跳支自环；判定行随
  MEASUREMENT_DONE 决议进 detail——离线可复算）；
* **control 四动映射**——目标达标优先于预算门、预算门高于任何建议、
  environment/resource 走 BLOCKED_ENV、switch_domain 链内前向、三闸
  全开 reloop／按关门闸给 CLOSE 理由。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


from tuner.phases import domain_machine as dm
from tuner.phases import model as pm

# ---------------------------------------------------------------- 迁移表


def test_transitions_table_is_total_and_control_terminal():
    """迁移表唯一权威：四态全声明、CONTROL 终态零出边、其余态非空出边。"""
    assert dm.DOMAIN_STATES == frozenset(dm.DOMAIN_TRANSITIONS)
    assert dm.DOMAIN_TRANSITIONS[dm.DOMAIN_CONTROL] == frozenset()
    for state, targets in dm.DOMAIN_TRANSITIONS.items():
        if state != dm.DOMAIN_CONTROL:
            assert targets, f"{state} 零出边＝死态"
        assert targets <= dm.DOMAIN_STATES
    # 交卷直通：COLLECT→CONTROL 合法；三态退役后不再有 APPLY/MEASURE/ADJUDICATE
    assert dm.is_legal_domain_transition(dm.DOMAIN_COLLECT, dm.DOMAIN_CONTROL)
    assert not hasattr(dm, "DOMAIN_APPLY")
    assert not hasattr(dm, "DOMAIN_MEASURE")
    assert not hasattr(dm, "DOMAIN_ADJUDICATE")


# ---------------------------------------------------------------- 预算账本


def test_disposable_budget_deducts_reserves():
    """可支配余量＝总量−已耗−两项先行扣除（收尾窗＋终审测量价）。"""
    closing = dm.CLOSING_RESERVE_SEC
    meas = dm.MEASUREMENT_ROUND_SEC
    total = closing + meas + 1000.0
    assert dm.disposable_budget_s(total, 0.0) == 1000.0
    # 负值不钳——负＝连收尾都吃紧，闸面按关处理
    assert dm.disposable_budget_s(closing, 0.0) == -meas


def test_disposable_budget_none_total_is_none():
    """无预算墙（None 总量）＝无预算面——下游门全部按开处理。"""
    assert dm.disposable_budget_s(None, 12345.0) is None


def test_lease_window_is_always_none():
    """轮租约恒为 None（不设上限）：函数与签名保留，任何入参都回 None。"""
    assert dm.lease_window_for(20000, 14400) is None
    assert dm.lease_window_for(5000, 14400) is None
    assert dm.lease_window_for(-100, 14400) is None
    assert dm.lease_window_for(None, 14400) is None
    assert dm.lease_window_for(None, None) is None


def test_dispatch_gate_threshold():
    """发车闸：可支配余量 ≥ 最小可跑窗才开；无预算面恒开。"""
    assert dm.dispatch_gate_open(3600, 3600) is True
    assert dm.dispatch_gate_open(3599.9, 3600) is False
    assert dm.dispatch_gate_open(None, 3600) is True


def test_reloop_gates_threshold_schedule():
    """衰减门槛按周期键走同一衰减函数：cycle0→1.0%、cycle1→0.55%。"""
    gates = dm.reloop_gates(
        cycle_gain_pct=1.0,
        macro_cycle=0,
        remaining_disposable_s=10_000.0,
        min_run_window_s=3600,
        round_no=3,
        max_rounds=None,
        search_space_remaining=True,
    )
    assert gates["decay"] is True  # 恰达 1.0%＝值（>= 口径）
    gates = dm.reloop_gates(
        cycle_gain_pct=0.99,
        macro_cycle=0,
        remaining_disposable_s=10_000.0,
        min_run_window_s=3600,
        round_no=3,
        max_rounds=None,
        search_space_remaining=True,
    )
    assert gates["decay"] is False
    gates = dm.reloop_gates(
        cycle_gain_pct=0.55,
        macro_cycle=1,
        remaining_disposable_s=10_000.0,
        min_run_window_s=3600,
        round_no=3,
        max_rounds=None,
        search_space_remaining=True,
    )
    assert gates["decay"] is True  # 第二周期门槛放宽到 0.55%
    # 增益 None（整周期零测量）＝关门——无证据不续走
    gates = dm.reloop_gates(
        cycle_gain_pct=None,
        macro_cycle=0,
        remaining_disposable_s=10_000.0,
        min_run_window_s=3600,
        round_no=3,
        max_rounds=None,
        search_space_remaining=True,
    )
    assert gates["decay"] is False


def test_reloop_gates_each_dimension():
    """三闸＋搜索空间各自独立关门：预算（余量须 ≥ 最小窗＋测量价）、轮数、
    搜索空间；None 预算/None 上限按开。"""
    common = dict(
        cycle_gain_pct=5.0,
        macro_cycle=0,
    )
    # 预算门：余量撑不起最小窗＋测量价
    gates = dm.reloop_gates(
        **common,
        remaining_disposable_s=4700.0,
        min_run_window_s=3600,
        round_no=3,
        max_rounds=None,
        search_space_remaining=True,
    )
    assert gates["budget"] is False and gates["decay"] is True
    # 无预算面按开
    gates = dm.reloop_gates(
        **common,
        remaining_disposable_s=None,
        min_run_window_s=3600,
        round_no=3,
        max_rounds=None,
        search_space_remaining=True,
    )
    assert gates["budget"] is True
    # 轮数上限：round_no 已达＝关；None＝不设上限（90f10ca 口径）
    gates = dm.reloop_gates(
        **common,
        remaining_disposable_s=10_000.0,
        min_run_window_s=3600,
        round_no=5,
        max_rounds=5,
        search_space_remaining=True,
    )
    assert gates["max_rounds"] is False
    gates = dm.reloop_gates(
        **common,
        remaining_disposable_s=10_000.0,
        min_run_window_s=3600,
        round_no=5,
        max_rounds=None,
        search_space_remaining=True,
    )
    assert gates["max_rounds"] is True
    # 搜索空间尽＝关
    gates = dm.reloop_gates(
        **common,
        remaining_disposable_s=10_000.0,
        min_run_window_s=3600,
        round_no=3,
        max_rounds=None,
        search_space_remaining=False,
    )
    assert gates["search_space"] is False


# ---------------------------------------------------------------- decide 矩阵


def _inputs(**overrides) -> dict[str, Any]:
    """出：一份在 DOMAIN_COLLECT 语境下的基底输入（逐测试覆写）。"""
    base: dict[str, Any] = {
        "domain_state": dm.DOMAIN_COLLECT,
        "slot": "hyperparam",
        "macro_cycle": 0,
        "spawn_attempts": 1,
        "result_status": "partial",
        "collect_outcome": "delivered",
        "proposal_count": 2,
    }
    base.update(overrides)
    return base


def test_decide_yield_paths():
    """停服失败留痕后发车，尚在执行则等待。"""
    d = dm.decide_next_domain_state(
        _inputs(domain_state=dm.DOMAIN_YIELD, service_stopped=True)
    )
    assert d.target == dm.DOMAIN_SPAWN and d.reason == dm.DomainReason.YIELD_DONE
    d = dm.decide_next_domain_state(
        _inputs(domain_state=dm.DOMAIN_YIELD, stop_failed=True)
    )
    assert d.target == dm.DOMAIN_SPAWN and d.gate_results["service_stopped"] is False
    assert (
        dm.decide_next_domain_state(_inputs(domain_state=dm.DOMAIN_YIELD)) is None
    )


def test_decide_spawn_paths():
    """SPAWN：发车闸关→CONTROL（收口保终报）；卡忙→CONTROL（不抢）；
    launched/already_finished→COLLECT；在途→None。"""
    d = dm.decide_next_domain_state(
        _inputs(
            domain_state=dm.DOMAIN_SPAWN,
            remaining_budget_s=100.0,
            min_run_window_s=3600,
        )
    )
    assert d.target == dm.DOMAIN_CONTROL
    assert d.reason == dm.DomainReason.BUDGET_GATE_REFUSED
    d = dm.decide_next_domain_state(
        _inputs(domain_state=dm.DOMAIN_SPAWN, spawn_outcome="busy")
    )
    assert d.target == dm.DOMAIN_CONTROL
    assert d.reason == dm.DomainReason.SPAWN_BUSY_REFUSED
    for outcome in ("launched", "already_finished"):
        d = dm.decide_next_domain_state(
            _inputs(domain_state=dm.DOMAIN_SPAWN, spawn_outcome=outcome)
        )
        assert d.target == dm.DOMAIN_COLLECT and d.reason == dm.DomainReason.SPAWNED
    assert (
        dm.decide_next_domain_state(_inputs(domain_state=dm.DOMAIN_SPAWN)) is None
    )


def test_decide_collect_status_routing():
    """COLLECT 交卷分流：completed/partial＋有提案→APPLY；零提案→CONTROL；
    exhausted→CONTROL（域轮 declared_negative）；needs_input→CONTROL；
    still_running→None。"""
    d = dm.decide_next_domain_state(_inputs())
    assert (
        d.target == dm.DOMAIN_CONTROL and d.reason == dm.DomainReason.RESULT_DELIVERED
    )
    d = dm.decide_next_domain_state(
        _inputs(result_status="completed", proposal_count=0)
    )
    assert d.target == dm.DOMAIN_CONTROL
    assert d.reason == dm.DomainReason.RESULT_NO_PROPOSALS
    d = dm.decide_next_domain_state(_inputs(result_status="exhausted"))
    assert d.target == dm.DOMAIN_CONTROL
    assert d.reason == dm.DomainReason.RESULT_EXHAUSTED
    d = dm.decide_next_domain_state(_inputs(result_status="needs_input"))
    assert d.target == dm.DOMAIN_CONTROL
    assert d.reason == dm.DomainReason.RESULT_NEEDS_INPUT
    assert (
        dm.decide_next_domain_state(_inputs(collect_outcome="still_running")) is None
    )


def test_decide_holds_on_in_flight_outcomes():
    """121 刀 2b：在途行不分型（outcome=None）→ 判定层停留——即便出现
    双写者，判定面也不把在途执行判成失败迁移（此前在途 collect 行落
    missing，agent 活着就被 round_failed）。"""
    assert dm.decide_next_domain_state(_inputs(collect_outcome=None)) is None
    assert (
        dm.decide_next_domain_state(
            _inputs(domain_state=dm.DOMAIN_SPAWN, spawn_outcome=None)
        )
        is None
    )


def test_outcome_of_in_flight_rows_is_none():
    """121 刀 2b 的分型面双向对照：queued/running 行不分型（None）；
    终态失败行（无 metrics）维持 missing——真失败仍要看得见，在途与
    失败的分界是 state，不是 metrics 缺席这种偶然。"""
    for state in ("queued", "running"):
        row: dict[str, Any] = {
            "kind": "domain.collect",
            "state": state,
            "params": {},
            "metrics": {},
        }
        assert dm._collect_outcome_of(row) is None
        assert dm._spawn_outcome_of(row) is None
    failed_row = {
        "kind": "domain.collect",
        "state": "failed",
        "params": {},
        "metrics": {},
    }
    assert dm._collect_outcome_of(failed_row) == "missing"
    assert dm._spawn_outcome_of(failed_row) == "failed"


def test_freeze_holds_judgment_on_in_flight_collect(tmp_path):
    """freeze→decide 端到端：在途 collect 行进判定面，outcome=None、
    decide 停留（不产迁移）——双驱动下第二进程不再把在途收账判成
    missing 触发 round_failed。"""
    run_dir = tmp_path / "tuner-demo"
    (run_dir / "state").mkdir(parents=True)
    (run_dir / "state" / "domain-r1.json").write_text(
        json.dumps(
            {"domain_state": dm.DOMAIN_COLLECT, "slot": "hyperparam", "spawn_attempts": 1}
        ),
        encoding="utf-8",
    )
    rows = [
        {
            "kind": "domain.collect",
            "state": "running",
            "params": {"spawn_attempt": 1},
            "metrics": {},
        }
    ]
    inputs = dm.freeze_domain_inputs(
        run_dir, phase="DOMAIN_HYPERPARAM", round_no=1, task_rows=rows
    )
    assert inputs["collect_outcome"] is None
    assert dm.decide_next_domain_state(inputs) is None


def test_decide_collect_failure_retry_once():
    """失败形态（验账拒/无卷退出/租约到期）：重试一次（→SPAWN）；
    再败＝域轮负（→CONTROL）——进程纪律内一次重试。"""
    for outcome in ("verify_rejected", "crashed", "expired", "missing"):
        d = dm.decide_next_domain_state(_inputs(collect_outcome=outcome))
        assert d.target == dm.DOMAIN_SPAWN, outcome
        assert d.reason == dm.DomainReason.RESULT_REJECTED_RETRY
        d = dm.decide_next_domain_state(
            _inputs(collect_outcome=outcome, spawn_attempts=2)
        )
        assert d.target == dm.DOMAIN_CONTROL, outcome
        assert d.reason == dm.DomainReason.ROUND_FAILED
    # 明确失败的交卷不能当作新的尝试反复读回。
    d = dm.decide_next_domain_state(_inputs(result_status="failed"))
    assert d.target == dm.DOMAIN_CONTROL and d.reason == dm.DomainReason.ROUND_FAILED


def test_decide_control_terminal():
    """CONTROL 终态：decide 恒 None（出相位归 control_decision）。"""
    assert dm.decide_next_domain_state(_inputs(domain_state=dm.DOMAIN_CONTROL)) is None


# ---------------------------------------------------------------- control 四动映射


def _control(**overrides) -> dict[str, Any]:
    """CONTROL 出口的冻结事实基座（v1.2——五裁① 后插件零控制面申报，
    recommendation/failure_kind/requests 已出输入词表；env_blocking＝
    脊柱世界态五查面）。"""
    base: dict[str, Any] = {
        "round_outcome": "delivered",
        "goal_reached": False,
        "cycle_gain_pct": 3.0,
        "macro_cycle": 0,
        "remaining_budget_s": 20_000.0,
        "min_run_window_s": 3600,
        "round_no": 5,
        "max_rounds": None,
        "search_space_remaining": True,
        "next_domain_phase": None,
        "env_blocking": False,
    }
    base.update(overrides)
    return base


def test_control_budget_gate_closes():
    """预算门高于链位（判序第 2 层）：可支配余量不足最小可跑窗＝收口保终报
    ——即使本轮交卷且链内还有未访域也不推进（保终报窗优先于任何推进）。"""
    decision = dm.control_decision(
        _control(remaining_budget_s=100.0, next_domain_phase=pm.DOMAIN_HYPERPARAM)
    )
    assert decision.target == pm.CLOSE
    assert decision.reason == pm.ExitReason.STOP_BUDGET
    assert decision.gate_results == {"dispatch_gate": False}
    assert "脊柱自判" in decision.detail  # 五裁①：不再回显插件建议


def test_control_env_blocking_beats_chain_advance():
    """脊柱世界态 env_blocking（五查面）→ BLOCKED_ENV——现场判定收归脊柱
    自有账户（五裁①，取代旧「插件申报 failure_kind」分支）：即使本轮
    delivered 且链内还有未访域，现场阻塞先于链推进。"""
    decision = dm.control_decision(
        _control(
            env_blocking=True,
            next_domain_phase=pm.DOMAIN_HYPERPARAM,
        )
    )
    assert decision.target == pm.BLOCKED
    assert decision.blocked_reason == "BLOCKED_ENV"
    assert "resume --unblock" in decision.detail


def test_control_yield_and_busy_outcomes_only_end_the_current_role():
    for outcome in ("yield_failed", "spawn_busy_refused"):
        decision = dm.control_decision(_control(round_outcome=outcome))
        assert decision.target == pm.FINAL_BENCH
        decision = dm.control_decision(_control(round_outcome=outcome, next_domain_phase=pm.DOMAIN_KERNEL))
        assert decision.target == pm.DOMAIN_KERNEL


def test_control_switch_domain_to_next_slot():
    """链推进自判（五裁①）：终局 delivered＋链内还有下一域 → DOMAIN_HYPERPARAM
    （链序前向不回跳——不消费任何插件建议）。"""
    decision = dm.control_decision(
        _control(next_domain_phase=pm.DOMAIN_HYPERPARAM)
    )
    assert decision.target == pm.DOMAIN_HYPERPARAM
    assert decision.reason == pm.ExitReason.SWITCH_DOMAIN
    assert "delivered" in decision.detail  # 终局随判走档


def test_control_reloop_all_open():
    """三闸全开 → E′(RELOOP_SELF)（域→E′＝宏周期回边，advance 自增
    macro_cycle）——此前目标误写 PROFILE（TRANSITIONS 表上不存在的边，
    链尾真到三闸全开会撞 IllegalTransition），收敛后钉死回边目标。"""
    decision = dm.control_decision(_control())
    assert decision.target == pm.DOMAIN_KERNEL
    assert decision.reason == pm.ExitReason.RELOOP_SELF
    assert all(decision.gate_results.values())


def test_control_reloop_gate_closed_reasons():
    """按关门闸给出口理由：decay→STOP_NO_GAIN／max_rounds→STOP_MAX_ROUNDS
    ／search_space→STOP_EXHAUSTED／budget→STOP_BUDGET。"""
    decision = dm.control_decision(_control(cycle_gain_pct=0.2))
    assert decision.target == pm.FINAL_BENCH
    assert decision.reason == pm.ExitReason.STOP_NO_GAIN
    decision = dm.control_decision(_control(max_rounds=5))
    assert decision.reason == pm.ExitReason.STOP_MAX_ROUNDS
    decision = dm.control_decision(_control(search_space_remaining=False))
    assert decision.reason == pm.ExitReason.STOP_EXHAUSTED
    decision = dm.control_decision(
        _control(remaining_budget_s=4700.0)  # < 3600+1200
    )
    assert decision.target == pm.CLOSE
    assert decision.reason == pm.ExitReason.STOP_BUDGET


def test_control_explicit_failure_blocks_even_with_a_proposal():
    decision = dm.control_decision(
        _control(round_outcome="failed", result_status="failed", proposal_count=1)
    )
    assert decision.target == pm.BLOCKED
    assert decision.blocked_reason == "BLOCKED_AGENT"
    assert "resume --unblock" in decision.detail


def test_control_missing_delivery_beats_switch_budget_and_final_bench():
    for facts in ({"next_domain_phase": pm.DOMAIN_KERNEL}, {"budget_caps_active": True},
                  {"round_budget_active": True}, {"remaining_budget_s": 0}, {}):
        for collect in ("crashed", "expired", "missing"):
            decision = dm.control_decision(_control(
                round_outcome="failed", collect_outcome=collect, spawn_attempts=2, **facts))
            assert decision.target == pm.BLOCKED
        decision = dm.control_decision(_control(round_outcome="no_proposals", **facts))
        assert decision.target == pm.BLOCKED


def test_control_usable_alternative_and_installation_failure_do_not_park():
    for facts in ({"round_outcome": "no_proposals", "result_status": "completed", "has_delivery": True},
                  {"round_outcome": "failed", "collect_outcome": "verify_rejected"}):
        assert dm.control_decision(_control(**facts)).target == pm.FINAL_BENCH
        assert dm.control_decision(_control(**facts, next_domain_phase=pm.DOMAIN_HYPERPARAM)
                                   ).target == pm.DOMAIN_HYPERPARAM


def test_control_status_terminal_priority_beats_placeholder_gates():
    """status 自申报终局优先于占位闸：exhausted→STOP_EXHAUSTED；
    completed 在链尾→STOP_CHAIN_COMPLETED（11-25 D6："活干完了"）。
    partial 不算完成（agent 自认没跑完），仍按首关闸报。"""
    exhausted = dm.control_decision(
        _control(result_status="exhausted", cycle_gain_pct=None)
    )
    assert exhausted.target == pm.FINAL_BENCH
    assert exhausted.reason == pm.ExitReason.STOP_EXHAUSTED
    completed = dm.control_decision(
        _control(result_status="completed", cycle_gain_pct=None)
    )
    assert completed.target == pm.FINAL_BENCH
    assert completed.reason == pm.ExitReason.STOP_CHAIN_COMPLETED
    partial = dm.control_decision(
        _control(result_status="partial", cycle_gain_pct=None)
    )
    assert partial.target == pm.FINAL_BENCH
    assert partial.reason == pm.ExitReason.STOP_NO_GAIN


def test_control_partial_at_chain_end_still_reports_the_closed_gate():
    """partial＋链尾：不能借"链尽完成"吞掉真实关门理由（max_rounds 关着就报它）。"""
    decision = dm.control_decision(
        _control(result_status="partial", cycle_gain_pct=3.0, round_no=3, max_rounds=3)
    )
    assert decision.target == pm.FINAL_BENCH
    assert decision.gate_results["max_rounds"] is False
    assert decision.reason == pm.ExitReason.STOP_MAX_ROUNDS


def test_control_host_failure_advances_the_chain():
    """宿主失败仍允许下一个角色执行。"""
    decision = dm.control_decision(
        _control(round_outcome="failed", next_domain_phase=pm.DOMAIN_HYPERPARAM)
    )
    assert decision.target == pm.DOMAIN_HYPERPARAM
    assert decision.reason == pm.ExitReason.SWITCH_DOMAIN


def test_control_needs_input_blocks_before_final_bench():
    decision = dm.control_decision(
        _control(
            round_outcome="needs_input",
            result_status="needs_input",
            slot="hyperparam",
            status_detail="缺 golden 数据集",
            run_dir=str(Path("t")),
            macro_cycle=0,
            slot_invocation_no=2,
        )
    )
    assert decision.target == pm.BLOCKED
    assert "缺 golden 数据集" in decision.detail


def test_control_quant_needs_input_preserves_the_current_role():
    decision = dm.control_decision(
        _control(
            round_outcome="needs_input",
            result_status="needs_input",
            slot="quant",
            status_detail="agfsm 不可用",
            run_dir=str(Path("t")),
            macro_cycle=0,
            slot_invocation_no=1,
            next_domain_phase=pm.DOMAIN_KERNEL,
        )
    )
    assert decision.target == pm.BLOCKED
    assert "agfsm 不可用" in decision.detail

    final = dm.control_decision(
        _control(
            round_outcome="needs_input",
            result_status="needs_input",
            slot="quant",
            status_detail="agfsm 不可用",
            run_dir=str(Path("t")),
            macro_cycle=0,
            slot_invocation_no=1,
            next_domain_phase=None,
        )
    )
    assert final.target == pm.BLOCKED


def test_control_kernel_needs_input_keeps_diagnostics():
    decision = dm.control_decision(
        _control(
            round_outcome="needs_input",
            result_status="needs_input",
            slot="kernel",
            status_detail="缺策展目录",
            run_dir=str(Path("t")),
            macro_cycle=1,
            slot_invocation_no=3,
        )
    )
    assert decision.target == pm.BLOCKED
    assert "缺策展目录" in decision.detail


# ---------------------------------------------------------------- 冻结（IO 点）


def _write_state(run_dir: Path, **overrides) -> None:
    state: dict[str, Any] = {
        "domain_state": dm.DOMAIN_COLLECT,
        "slot": "hyperparam",
        "macro_cycle": 0,
        "spawn_attempts": 1,
        "result_status": "partial",
        "round_outcome": None,
    }
    state.update(overrides)
    state_dir = run_dir / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    (state_dir / "domain-r7.json").write_text(
        json.dumps(state), encoding="utf-8"
    )


def test_freeze_reads_state_and_status_detail(tmp_path):
    """冻结面：子状态文件（status/status_detail/round_outcome）＝单源。"""
    run_dir = tmp_path / "tuner-demo"
    _write_state(run_dir, status_detail="请补 golden 数据集")
    inputs = dm.freeze_domain_inputs(run_dir, phase=pm.DOMAIN_HYPERPARAM, round_no=7)
    assert inputs["domain_state"] == dm.DOMAIN_COLLECT
    assert inputs["slot"] == "hyperparam"
    assert inputs["result_status"] == "partial"
    assert inputs["status_detail"] == "请补 golden 数据集"
    assert inputs["round_outcome"] is None
    assert inputs["run_dir"] == str(run_dir)


def test_freeze_task_rows_dispatch_facts(tmp_path):
    """冻结面：任务行 → 派发事实（collect 分型/spawn 分型）；collect 成功行
    的 metrics 补位 result 事实；spawn/collect 按尝试号行键化（重试回弹坑
    的钉死面）。"""
    run_dir = tmp_path / "tuner-demo"
    _write_state(run_dir)
    rows = [
        {
            "kind": "domain.spawn",
            "state": "succeeded",
            "params": {"spawn_attempt": 1},
            "metrics": {"pid": 4242, "lease_window_s": 3600},
        },
        {
            "kind": "domain.collect",
            "state": "succeeded",
            "params": {"spawn_attempt": 1},
            "metrics": {"status": "partial", "proposals": 1},
        },
    ]
    inputs = dm.freeze_domain_inputs(
        run_dir, phase=pm.DOMAIN_HYPERPARAM, round_no=7, task_rows=rows
    )
    assert inputs["spawn_outcome"] == "launched"
    assert inputs["collect_outcome"] == "delivered"
    assert inputs["proposal_count"] == 1

    # 行键面（重试回弹坑）：尝试号翻到 2 后，attempt-1 的旧成功行
    # （含 launched/收集结果）必须不可见——否则 COLLECT→SPAWN 重试会
    # 即刻弹回 COLLECT 而从不真正重发车
    _write_state(run_dir, domain_state=dm.DOMAIN_SPAWN, spawn_attempts=2)
    inputs = dm.freeze_domain_inputs(
        run_dir, phase=pm.DOMAIN_HYPERPARAM, round_no=7, task_rows=rows
    )
    assert inputs["spawn_outcome"] is None
    assert inputs["collect_outcome"] is None
    assert "proposal_count" not in inputs  # 旧 collect 行整体不可见

    # 失败行分型：验账拒/无卷退出/租约到期
    def _row(**metrics):
        return {"kind": "domain.collect", "state": "failed", "metrics": metrics}

    assert (
        dm._collect_outcome_of(_row(validation_errors=["x"])) == "verify_rejected"
    )
    assert dm._collect_outcome_of(_row(exit_without_result=True)) == "crashed"
    assert dm._collect_outcome_of(_row(lease_expired=True)) == "expired"
    assert dm._collect_outcome_of(_row()) == "missing"
    assert (
        dm._collect_outcome_of(
            {"kind": "domain.collect", "state": "succeeded", "metrics": {"still_running": True}}
        )
        == "still_running"
    )
    assert (
        dm._spawn_outcome_of(
            {
                "kind": "domain.spawn",
                "state": "failed",
                "metrics": {"gpus_busy_at_handoff": [4]},
            }
        )
        == "busy"
    )


def test_freeze_extra_overrides_and_missing_state(tmp_path):
    """extra 后合并覆盖盘面推导值（运行期事实优先）；状态文件缺失＝
    「未完成」分支（domain_state None，decide 停留）——不炸。"""
    run_dir = tmp_path / "tuner-demo"
    inputs = dm.freeze_domain_inputs(
        run_dir,
        phase=pm.DOMAIN_HYPERPARAM,
        round_no=9,
        extra={"remaining_budget_s": 123.0, "search_space_remaining": True},
    )
    assert inputs["domain_state"] is None
    assert inputs["remaining_budget_s"] == 123.0
    assert dm.decide_next_domain_state(inputs) is None

    run_dir2 = tmp_path / "tuner-demo2"
    _write_state(run_dir2)
    inputs = dm.freeze_domain_inputs(
        run_dir2,
        phase=pm.DOMAIN_HYPERPARAM,
        round_no=7,
        extra={"result_status": "completed"},  # 覆盖 state 的 partial
    )
    assert inputs["result_status"] == "completed"
