"""已声明目标达标时，协调器从现役相位快速收口。"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from tuner.phases import model as pm
from tuner.state import decision as sd

from test_coordinator import make_coordinator


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _seed_attained_run(run_dir: Path, *, goal: float | None) -> None:
    """出：声明目标 ``goal``（``None``＝不声明）×round-1 keep +6% 已落账的盘面。

    轮摘要按 schema 合法形状落（round/status/action/candidates_remaining/e2e
    七键），不带 producer 戳——无戳不核（判据单源 codeid 的既有口径），夹具
    不掺代码身份变量。gain 6% 对 goal 5% 严格大于＝达标面；candidates_remaining
    给 3 避免 stop_exhausted 抢道（① 在 ③ 之前，但纯函数测试要干净的 continue
    对照面）。
    """
    (run_dir / "baseline").mkdir(parents=True, exist_ok=True)
    baseline: dict = {"throughput_median": 100.0, "bench_lock": {"seed": 0}}
    if goal is not None:
        baseline["user_goal"] = {"goal_throughput_pct": goal}
    (run_dir / "baseline" / "baseline.json").write_text(
        json.dumps(baseline), encoding="utf-8"
    )
    round_dir = run_dir / "round-1"
    round_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "round": 1,
        "status": "active",
        "action": "keep",
        "candidates_remaining": 3,
        "bench_lock": {"seed": 0},
        "e2e": {
            "throughput_median": 106.0,
            "gain_vs_baseline_pct": 6.0,
            "gain_vs_last_effective_pct": 6.0,
            "precision_pass": True,
            "service_stable": True,
            "comparable": True,
        },
    }
    (round_dir / "round-1.json").write_text(json.dumps(payload), encoding="utf-8")


# ------------------------------------------------------------- 纯函数（判据面）


def test_declared_goal_pct_reads_only_the_user_goal_keys():
    """声明门：只认 user_goal 两键（与 _resolve_loop_params 同键序），坏值
    按未声明处理（fail-closed，处置归判卷面 schema）。"""
    assert sd.declared_goal_pct(None) is None
    assert sd.declared_goal_pct({}) is None
    assert sd.declared_goal_pct({"user_goal": {}}) is None
    assert sd.declared_goal_pct({"user_goal": {"goal_throughput_pct": 5}}) == 5.0
    assert sd.declared_goal_pct({"user_goal": {"throughput_pct": 7.5}}) == 7.5
    # goal_throughput_pct 优先于 throughput_pct——键序与判卷解析同源
    assert (
        sd.declared_goal_pct(
            {"user_goal": {"goal_throughput_pct": 5, "throughput_pct": 9}}
        )
        == 5.0
    )
    # 布尔与非数值字符串＝坏值：快速通道不替 schema 报错，按未声明关门
    assert sd.declared_goal_pct({"user_goal": {"goal_throughput_pct": True}}) is None
    assert sd.declared_goal_pct({"user_goal": {"goal_throughput_pct": "abc"}}) is None
    assert sd.declared_goal_pct({"user_goal": 5}) is None


def test_declared_latency_slo_reads_the_limit_keys():
    """延迟 SLO 声明门：只认 ``<轴>_limit_ms`` 两键，轴名用 brief 与判卷
    同一套词（ttft/tpot）；坏值/非正数按未声明处理（fail-closed 读侧兜底，
    落盘期已有 validate_baseline 拦）。"""
    assert sd.declared_latency_slo(None) == {}
    assert sd.declared_latency_slo({"user_goal": {}}) == {}
    assert sd.declared_latency_slo(
        {"user_goal": {"ttft_limit_ms": 2500, "tpot_limit_ms": 90.5}}
    ) == {"ttft": 2500.0, "tpot": 90.5}
    # 单轴声明＝只约束那一轴（另一轴不凭空补）
    assert sd.declared_latency_slo({"user_goal": {"tpot_limit_ms": 60}}) == {
        "tpot": 60.0
    }
    for bad in (True, "abc", 0, -5, None):
        assert sd.declared_latency_slo({"user_goal": {"ttft_limit_ms": bad}}) == {}
    assert sd.declared_latency_slo({"user_goal": 5}) == {}


def test_objective_attained_reuses_the_decide_verdict(tmp_path):
    """判据单源：达标时返回的就是判卷 verdict（action/reason/derived_state
    原样）——快速通道不另立判据，DECIDE 怎么算它就怎么说。"""
    run_dir = tmp_path / "tuner-demo"
    run_dir.mkdir()
    _seed_attained_run(run_dir, goal=5.0)

    verdict = sd.objective_attained(run_dir)

    assert verdict is not None
    assert verdict.action == "stop_goal_reached"
    assert verdict.round_directive is None
    assert verdict.derived_state["cumulative_gain_vs_baseline_pct"] == 6.0
    assert verdict.derived_state["user_goal_pct"] == 5.0


def test_objective_attained_stays_dormant_on_the_fail_closed_faces(tmp_path):
    """不达标的三张脸：未声明（缺省 5% 兜底也不火——门控条款）、未达标
    （4% < 5% 判 continue）、待决轮（action=null、处置未落账——DE-4 同族
    不变式，处置权在轮边界）。"""
    # 未声明：同盘面去掉 user_goal——判卷层缺省会拿 5% 兜底判达标，快速
    # 通道必须不火（「未声明＝零行为差异」）
    undeclared = tmp_path / "undeclared"
    undeclared.mkdir()
    _seed_attained_run(undeclared, goal=None)
    assert sd.objective_attained(undeclared) is None

    # 未达标：4% < 5% → 判卷 continue，快速通道 None
    below = tmp_path / "below"
    below.mkdir()
    _seed_attained_run(below, goal=5.0)
    payload = json.loads(
        (below / "round-1" / "round-1.json").read_text(encoding="utf-8")
    )
    payload["e2e"]["gain_vs_baseline_pct"] = 4.0
    payload["e2e"]["gain_vs_last_effective_pct"] = 4.0
    (below / "round-1" / "round-1.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )
    assert sd.objective_attained(below) is None

    # 待决轮：action 翻回 null（处置未落账）——即使读数达标也不火
    pending = tmp_path / "pending"
    pending.mkdir()
    _seed_attained_run(pending, goal=5.0)
    payload = json.loads(
        (pending / "round-1" / "round-1.json").read_text(encoding="utf-8")
    )
    payload["action"] = None
    (pending / "round-1" / "round-1.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )
    assert sd.objective_attained(pending) is None


# ------------------------------------------------------- tick 面（收口门三面）


def test_fast_lane_closes_from_a_mid_phase_skipping_the_rest(tmp_path):
    """跳段：声明×达标×已落账——OPERATOR_TUNING 一个 tick 直进 CLOSE
    （target_reached），迁移史只有这一笔，剩余优化段（REDEPLOY→E2E→DECIDE）
    与 OT 自己的交接弧全数不走。"""
    coordinator = make_coordinator(tmp_path)
    try:
        _seed_attained_run(coordinator.run_dir, goal=5.0)
        coordinator.machine.state.phase = pm.E_PRIME_REPROFILE

        outcome = coordinator.run(max_ticks=2)

        assert outcome.stop_reason == "closed"
        assert coordinator.machine.state.phase == pm.CLOSE
        assert coordinator.machine.state.phase == pm.CLOSE
        # 停止类 reason 镜像进 run 级 stop_reason（词表两集合都要认）
        assert coordinator.machine.state.stop_reason == "target_reached"
        # 跳段：迁移史仅一笔 OT→CLOSE，中间相位一步未走
        assert [
            (entry["from"], entry["to"]) for entry in coordinator.machine.state.history
        ] == [(pm.E_PRIME_REPROFILE, pm.CLOSE)]
        events = coordinator.store.events(event_type="phase_decision")
        assert events[-1]["payload"]["reason"] == "target_reached"
        assert events[-1]["payload"]["from"] == pm.E_PRIME_REPROFILE
        assert (
            events[-1]["payload"]["predicate_inputs"]["fast_lane"]
            == "objective_attained"
        )
        stopped = coordinator.store.events(event_type="run_stopped")
        assert stopped[-1]["payload"]["reason"] == "closed"
        assert "target_reached" in stopped[-1]["payload"]["detail"]
    finally:
        coordinator.close()


def test_fast_lane_waits_for_inflight_then_closes_with_the_books_settled(tmp_path):
    """在飞落账：达标而任务在飞——本 tick 只持有（不迁移、不派新活）；
    在飞跑完（结果行留账）后下一 tick 收口；排队任务在收口栅栏里取消。"""
    coordinator = make_coordinator(tmp_path)
    try:
        _seed_attained_run(coordinator.run_dir, goal=5.0)
        coordinator.machine.state.phase = pm.E_PRIME_REPROFILE
        for task_id in ("r001-x-0001", "r001-x-0002"):
            coordinator.store.insert_task(
                {
                    "task_id": task_id,
                    "kind": "op.perf",
                    "phase": pm.E_PRIME_REPROFILE,
                    "round_no": 1,
                    "params": {"op": "demo_op"},
                    "state": "queued",
                    "idempotency_key": task_id,
                }
            )
        # 一笔在飞（跑完落账的账面目）、一笔排队（剩余段，收口栅栏取消）。
        # started_at 按真机通道补（dispatcher 起跑时写）——自跑判死规则按行寿命
        # 判无租约行，缺起跑时刻的老形态行会被当 TTL 已满收尸（reconciler 新规）
        coordinator.store.update_task(
            "r001-x-0001",
            state="running",
            started_at=_now_iso(),
        )

        held = coordinator.tick()

        assert held.stop_reason is None
        assert held.phase == pm.E_PRIME_REPROFILE
        assert "在飞" in (held.detail or "")
        # 持有期不派新活：排队面不增
        assert len(coordinator.store.tasks_by_state("queued")) == 1
        assert len(coordinator.store.tasks_by_state("running")) == 1

        # 在飞跑完落账（结果行终态留在账上）
        coordinator.store.update_task(
            "r001-x-0001", state="succeeded", finished_at="2026-11-11T00:00:00"
        )
        closed = coordinator.tick()

        assert closed.stop_reason == "closed"
        assert coordinator.machine.state.phase == pm.CLOSE
        # 落账保留：在飞任务的成功行不被收口洗掉
        assert [row["task_id"] for row in coordinator.store.tasks_by_state("succeeded")] == [
            "r001-x-0001"
        ]
        # 剩余段跳过的账面目：排队任务被收口栅栏取消
        assert [
            row["state"] for row in coordinator.store.tasks_by_state("cancelled")
        ] == ["cancelled"]
    finally:
        coordinator.close()


def test_undeclared_goal_is_zero_behavior_difference(tmp_path):
    """未声明目标时，已落盘收益也不能触发目标达标快速收口。"""
    coordinator = make_coordinator(tmp_path)
    try:
        _seed_attained_run(coordinator.run_dir, goal=None)
        coordinator.machine.state.phase = pm.E_PRIME_REPROFILE

        outcome = coordinator.run(max_ticks=2)

        assert outcome.stop_reason != "closed"
        assert coordinator.machine.state.phase == pm.E_PRIME_REPROFILE
        decisions = coordinator.store.events(event_type="phase_decision")
        assert all(
            event["payload"].get("reason") != "target_reached" for event in decisions
        )
    finally:
        coordinator.close()


def test_target_reached_joins_the_stop_vocabularies():
    """达标原因属于停止与成功词表；现役可运行相位均有 CLOSE 边。"""
    assert pm.ExitReason.TARGET_REACHED in pm.STOP_REASONS
    assert pm.ExitReason.TARGET_REACHED in pm.SUCCESS_STOP_REASONS
    for phase in pm.PHASES:
        if phase in (pm.CLOSE, pm.BLOCKED):
            continue
        assert pm.CLOSE in pm.TRANSITIONS[phase], f"{phase} 缺快速通道 CLOSE 边"
