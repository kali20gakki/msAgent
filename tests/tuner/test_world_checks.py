"""五查（世界重推导）的契约测试（v7 S2a）。

钉四件事：

1. **采集与判定分离**：``run_world_checks`` 一个 tick 一次、只落
   state/world_checks.json；freeze 读产物落 additive 扁平键——C4：老 run
   无件＝键缺席＝新门 inert，行为与装前一致。
2. **查3 判定语义**：``held_by_other`` ＝绑定失败 × 本 run 持有者不活。
   持有者判活用 pid 活性而非健康（冷启动期自己绑住的口不误判）；
   租借让渡期间不探端口；探针自身故障 fail-open 不拦。
3. **fail-soft**：任一探失败只记该查 ``error``，不拖垮其余查；服务面失明时
   端口门不点火（探针故障≠世界故障）。
4. **门**：decide_next_phase 预相位段读 ``port_held_by_other`` → BLOCKED_ENV
   （可解除停车），紧随 env_blocking 之后；缺席/为假＝零行为差异。

本目录 conftest 已把 checks.port_bind_available 钉成恒真（世界面确定性）；
本文件的用例在其之上按需重钉。
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pytest

from tuner.phases import model as pm
from tuner.phases import predicates
from tuner.state import checks
from tuner.state.reconcile import ReconcileReport

from test_coordinator import make_coordinator


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _resolved_run(tmp_path: Path, port: int = 18930) -> Path:
    """出：带 resolved.json（指定端口）的 run 目录——查3 的事实源。"""
    run = tmp_path / "tuner-demo"
    _write_json(run / "baseline" / "resolved.json", {"port": port})
    return run


@pytest.fixture
def cards_unprobed(monkeypatch):
    """钉卡面＝探不到（开发机形态）：非卡面断言不受真探针影响。"""
    monkeypatch.setattr(
        checks,
        "probe_cards",
        lambda runner=None: {
            "available": False,
            "reason": "npu-smi 不在 PATH 上，卡面未探到",
            "devices": [],
            "count": 0,
        },
    )


# ------------------------------------------------------------------ 查1/查2/查4


def test_service_face_reads_serve_pid(tmp_path, cards_unprobed):
    """查1：pid 与活性入快照（判定面＝既有 service_healthy，不重复落键）。"""
    run = tmp_path / "run"
    (run / "baseline").mkdir(parents=True)
    (run / "baseline" / "serve.pid").write_text("12345\n", encoding="utf-8")
    world = checks.run_world_checks(
        run,
        intent_mode="full_loop",
        pid_alive=lambda pid: pid == 12345,
        monotonic=lambda: 0.0,
    )
    assert world["service"] == {"pid": 12345, "alive": True}

    # 无 serve.pid＝无持有者（None），不是「死了」——两者处置相反
    world = checks.run_world_checks(
        tmp_path / "empty", intent_mode="full_loop", monotonic=lambda: 0.0
    )
    assert world["service"] == {"pid": None, "alive": None}


def test_inflight_and_tree_faces(tmp_path, cards_unprobed):
    """查2 转记校准判过的僵死在飞；查4 转记生效态对账结论（都是可见性）。"""
    run = tmp_path / "run"
    report = ReconcileReport(failed_tasks=["op.plan-0036", "op.baseline-0039"])
    _write_json(
        run / "state" / "effective_reconcile.json",
        {"status": "undecidable", "detail": "patch 半应用"},
    )
    world = checks.run_world_checks(
        run,
        intent_mode="full_loop",
        reconcile_report=report,
        monotonic=lambda: 0.0,
    )
    assert world["inflight"] == {"dead_failed": ["op.plan-0036", "op.baseline-0039"]}
    assert world["tree"] == {"effective_status": "undecidable"}

    # 无报告／无对账件：空名单／None——「没有」不是「坏」
    world = checks.run_world_checks(
        tmp_path / "bare", intent_mode="full_loop", monotonic=lambda: 0.0
    )
    assert world["inflight"] == {"dead_failed": []}
    assert world["tree"] == {"effective_status": None}


# ---------------------------------------------------------------------- 查3


def test_held_by_other_needs_binding_failure_and_dead_holder(
    tmp_path, monkeypatch, cards_unprobed
):
    """查3 核心判据：绑定失败 × 持有者不活＝他人占；其余组合都不是。"""
    run = _resolved_run(tmp_path)
    monkeypatch.setattr(checks, "port_bind_available", lambda port: False)
    (run / "baseline" / "serve.pid").write_text("12345\n", encoding="utf-8")

    # 持有者活着（我们自己绑住的——vllm 冷启动期端口已占而健康未过）→ 不是他人占
    world = checks.run_world_checks(
        run,
        intent_mode="full_loop",
        pid_alive=lambda pid: True,
        monotonic=lambda: 0.0,
    )
    assert world["port"]["bindable"] is False
    assert world["port"]["held_by_other"] is False

    # 持有者死了 → 他人占（校准下个 tick 会收尸 PID 文件，端口仍不是我们的）
    world = checks.run_world_checks(
        run,
        intent_mode="full_loop",
        pid_alive=lambda pid: False,
        monotonic=lambda: 0.0,
    )
    assert world["port"]["held_by_other"] is True

    # 无 serve.pid（服务从未起／已释放）＋端口被绑 → 他人占（yk 撞车主场景）
    (run / "baseline" / "serve.pid").unlink()
    world = checks.run_world_checks(run, intent_mode="full_loop", monotonic=lambda: 0.0)
    assert world["port"]["held_by_other"] is True

    # 端口可绑 → 永远不是他人占
    monkeypatch.setattr(checks, "port_bind_available", lambda port: True)
    world = checks.run_world_checks(run, intent_mode="full_loop", monotonic=lambda: 0.0)
    assert world["port"]["bindable"] is True
    assert world["port"]["held_by_other"] is False


@pytest.mark.parametrize(
    ("endpoint_port", "marked", "released", "conflict"),
    [(18930, True, False, False), (18930, False, False, True),
     (18931, True, False, True), (18930, True, True, True)],
)
def test_aisbench_baseline_port_ownership(
    tmp_path, monkeypatch, cards_unprobed, endpoint_port, marked, released, conflict,
):
    from tuner.resources import aisbench_process
    from tuner.resources.service import baseline_task_id

    run = _resolved_run(tmp_path)
    task_id = baseline_task_id(run)
    runtime = run / "a" / task_id
    _write_json(runtime / "service.json", {
        "ownership": "owned", "service_id": "baseline-service",
        "endpoint": f"http://127.0.0.1:{endpoint_port}",
    })
    if released:
        _write_json(runtime / "tuner-release-confirmed.json", {
            "service_id": "baseline-service", "task_state": "RELEASED",
        })
    monkeypatch.setattr(aisbench_process, "marked_groups",
                        lambda task: {12345} if marked and task == task_id else set())
    monkeypatch.setattr(checks, "port_bind_available", lambda port: False)

    world = checks.run_world_checks(run, intent_mode="full_loop", monotonic=lambda: 0.0)

    assert world["port"]["bindable"] is False
    assert world["port"]["held_by_other"] is conflict


class _StoppedDeployment:
    """替身：遗留 deployment registry 已 stopped（服务早退场）。"""

    def __init__(self, *args, **kwargs) -> None:
        pass

    def read(self):
        return {"state": "stopped"}

    def status(self):
        return {"state": "stopped", "receipts": {"model": {"state": "stopped"}}}


def test_stopped_deployment_does_not_mask_live_aisbench_service(
    tmp_path, monkeypatch, cards_unprobed
):
    """查1 选"此刻的服务"，不是"先读到的登记"。

    真机实锤：FINAL_BENCH ``on_idle=keep_service`` 留下 AISBench 服务占着
    18080，而 baseline 遗留的 deployment registry 是 stopped；旧逻辑在
    deployment 分支早退（alive=False），端口面看不到"本 run 自己的活服务"，
    把自家端口判成外人占用 → BLOCKED_ENV。这里钉：stopped registry 不得
    遮住活着的 AISBench 服务，端口面判"自家持有"。
    """
    from domain_agents.common import model_service
    from tuner.resources import aisbench_process
    from tuner.resources.service import baseline_task_id

    run = _resolved_run(tmp_path)
    task_id = baseline_task_id(run)
    _write_json(run / "a" / task_id / "service.json", {
        "ownership": "owned", "service_id": "svc-live",
        "endpoint": "http://127.0.0.1:18930", "health_path": "/v1/models",
    })
    monkeypatch.setattr(model_service, "DeploymentManager", _StoppedDeployment)
    monkeypatch.setattr(aisbench_process, "marked_groups", lambda task: {4242})
    monkeypatch.setattr(checks, "port_bind_available", lambda port: False)

    world = checks.run_world_checks(run, intent_mode="full_loop", monotonic=lambda: 0.0)

    assert world["service"]["aisbench_task_id"] == task_id
    assert world["service"]["alive"] is True
    # 诊断面保留：确实还有一个 stopped 的 deployment registry
    assert world["service"]["deployment_state"] == "stopped"
    assert world["port"]["bindable"] is False
    assert world["port"]["held_by_other"] is False


def test_stopped_deployment_without_aisbench_service_keeps_old_face(
    tmp_path, monkeypatch, cards_unprobed
):
    """无 AISBench 登记时行为不变：stopped registry 照旧是"服务已停"。"""
    from domain_agents.common import model_service

    run = _resolved_run(tmp_path)
    monkeypatch.setattr(model_service, "DeploymentManager", _StoppedDeployment)
    monkeypatch.setattr(checks, "port_bind_available", lambda port: False)

    world = checks.run_world_checks(run, intent_mode="full_loop", monotonic=lambda: 0.0)

    assert world["service"]["alive"] is False
    assert world["service"]["deployment_state"] == "stopped"
    assert "aisbench_task_id" not in world["service"]
    # 自家没活服务 → 端口被绑仍是他人占（原有语义不变）
    assert world["port"]["held_by_other"] is True


def test_dead_aisbench_service_behind_stopped_registry_is_foreign(
    tmp_path, monkeypatch, cards_unprobed
):
    """登记在、服务已死：不能因为"有登记"就把外人端口认成自己的。"""
    from domain_agents.common import model_service
    from tuner.resources import aisbench_process
    from tuner.resources.service import baseline_task_id

    run = _resolved_run(tmp_path)
    task_id = baseline_task_id(run)
    _write_json(run / "a" / task_id / "service.json", {
        "ownership": "owned", "service_id": "svc-dead",
        "endpoint": "http://127.0.0.1:18930",
    })
    monkeypatch.setattr(model_service, "DeploymentManager", _StoppedDeployment)
    monkeypatch.setattr(aisbench_process, "marked_groups", lambda task: set())
    monkeypatch.setattr(checks, "_endpoint_alive", lambda endpoint, path: False)
    monkeypatch.setattr(checks, "port_bind_available", lambda port: False)

    world = checks.run_world_checks(run, intent_mode="full_loop", monotonic=lambda: 0.0)

    assert world["service"]["alive"] is False
    assert world["port"]["held_by_other"] is True



# ---------------------------------------------------------------- 租借让渡时的端口门
def test_leased_handoff_active_does_not_probe_the_port(
    tmp_path, monkeypatch, cards_unprobed
):
    """KERNEL leased 让渡窗期间同理不探——脊柱自己的 serve.pid 按设计已停，
    端口可能正被当前租借对象合法占用（真机实锤：两机各复现一次，agent 真在
    自测，协调器把「baseline serve 不活＋端口绑不上」误判成被外部占用）。"""
    run = _resolved_run(tmp_path)
    calls: list[int] = []
    monkeypatch.setattr(
        checks, "port_bind_available", lambda port: calls.append(port) or False
    )
    world = checks.run_world_checks(
        run,
        intent_mode="full_loop",
        leased_handoff_active=True,
        monotonic=lambda: 0.0,
    )
    assert world["port"]["probed"] is False
    assert world["port"]["held_by_other"] is False
    assert calls == []
    assert world["port"]["service_expected"] is False
    assert world["leased_handoff_active"] is True


def test_port_without_resolved_config_is_not_probed(tmp_path, cards_unprobed):
    """resolved.json 缺席（发车首 tick）＝没有端口号可探：不猜。"""
    world = checks.run_world_checks(
        tmp_path / "run", intent_mode="full_loop", monotonic=lambda: 0.0
    )
    assert world["port"]["port"] is None
    assert world["port"]["probed"] is False
    assert world["port"]["held_by_other"] is False


def test_port_probe_failure_is_fail_open(tmp_path, monkeypatch, cards_unprobed):
    """探针炸了＝「没探到」，不是「被占」——探针故障不得伪装成世界故障。"""

    def boom(port: int) -> bool:
        raise RuntimeError("wsaenum panic")

    monkeypatch.setattr(checks, "port_bind_available", boom)
    world = checks.run_world_checks(
        _resolved_run(tmp_path), intent_mode="full_loop", monotonic=lambda: 0.0
    )
    assert world["port"]["bindable"] is None
    assert "wsaenum" in world["port"]["error"]
    assert world["port"]["held_by_other"] is False


def test_blind_service_face_never_parks(tmp_path, monkeypatch, cards_unprobed):
    """服务面失明（查1 抛异常）时端口门不点火：无法排除「是我们自己绑的」。"""
    run = _resolved_run(tmp_path)
    # serve.pid 在场才会真调 pid_alive（无 PID 文件时根本不判活、也无从失明）
    (run / "baseline" / "serve.pid").write_text("12345\n", encoding="utf-8")
    monkeypatch.setattr(checks, "port_bind_available", lambda port: False)

    def boom(pid: int) -> bool:
        raise RuntimeError("procfs gone")

    world = checks.run_world_checks(
        run, intent_mode="full_loop", pid_alive=boom, monotonic=lambda: 0.0
    )
    assert "error" in world["service"]
    assert world["port"]["bindable"] is False
    assert world["port"]["held_by_other"] is False


def test_cards_face_mirrors_probe_and_is_guarded(tmp_path, monkeypatch):
    """查3 卡面＝刀A probe_cards 的原样转记；它炸了只记 error 不拖垮其余查。"""
    run = tmp_path / "run"
    monkeypatch.setattr(
        checks,
        "probe_cards",
        lambda runner=None: {
            "available": True,
            "reason": None,
            "devices": [{"npu": 0, "health": "OK"}],
            "count": 1,
        },
    )
    world = checks.run_world_checks(run, intent_mode="full_loop", monotonic=lambda: 0.0)
    assert world["cards"]["available"] is True
    assert world["cards"]["count"] == 1

    def boom(runner=None):
        raise OSError("fork: retry")

    monkeypatch.setattr(checks, "probe_cards", boom)
    world = checks.run_world_checks(run, intent_mode="full_loop", monotonic=lambda: 0.0)
    assert "OSError" in world["cards"]["error"]
    # 单查失明不拖垮整份报告
    assert world["port"] is not None and world["budget"] is not None


# ---------------------------------------------------------------------- 查5


def test_budget_faces_are_accounting_not_stopping(tmp_path, cards_unprobed):
    """查5＝对账事实：deadline 缺席／未到／已过三态；停机语义在 run() 顶。"""
    run = tmp_path / "run"
    world = checks.run_world_checks(
        run, intent_mode="full_loop", monotonic=lambda: 100.0
    )
    assert world["budget"] == {
        "deadline_set": False,
        "exhausted": False,
        "remaining_sec": None,
    }

    world = checks.run_world_checks(
        run, intent_mode="full_loop", deadline=250.0, monotonic=lambda: 100.0
    )
    assert world["budget"]["deadline_set"] is True
    assert world["budget"]["exhausted"] is False
    assert world["budget"]["remaining_sec"] == 150.0

    world = checks.run_world_checks(
        run, intent_mode="full_loop", deadline=50.0, monotonic=lambda: 100.0
    )
    assert world["budget"]["exhausted"] is True
    assert world["budget"]["remaining_sec"] == 0.0


# ------------------------------------------------------------------ 快照形状


def test_artifact_written_with_expected_shape(tmp_path, cards_unprobed):
    """快照覆盖写 state/world_checks.json：五查各一段＋时刻＋模式，可解析。"""
    run = _resolved_run(tmp_path)
    checks.run_world_checks(run, intent_mode="full_loop", monotonic=lambda: 0.0)
    data = json.loads(
        (run / "state" / "world_checks.json").read_text(encoding="utf-8")
    )
    assert set(data) == {
        "checked_at",
        "leased_handoff_active",
        "intent_mode",
        "service",
        "inflight",
        "cards",
        "port",
        "tree",
        "budget",
        "token",
    }
    datetime.fromisoformat(data["checked_at"])
    assert data["intent_mode"] == "full_loop"


# ------------------------------------------------------- freeze 读产物（C4）


def test_freeze_reads_world_checks_into_flat_keys(tmp_path, monkeypatch, cards_unprobed):
    """五查结果入 predicate_inputs（S2 验证公式）：扁平键逐个对上采集面。"""
    run = _resolved_run(tmp_path)
    monkeypatch.setattr(checks, "port_bind_available", lambda port: False)
    checks.run_world_checks(run, intent_mode="full_loop", monotonic=lambda: 0.0)
    inputs = predicates.freeze_predicate_inputs(run, pm.BASELINE, 1)
    assert inputs["world_checks_present"] is True
    assert inputs["port_held_by_other"] is True
    assert inputs["port_bindable"] is False
    assert inputs["cards_available"] is False
    assert inputs["cards_probe_reason"] == "npu-smi 不在 PATH 上，卡面未探到"
    assert inputs["card_count"] == 0
    assert inputs["inflight_dead"] == []
    assert inputs["budget_deadline_set"] is False
    assert inputs["budget_exhausted"] is False
    assert inputs["budget_remaining_sec"] is None


def test_freeze_without_artifact_is_c4_inert(tmp_path):
    """C4：装前老 run（无 world_checks.json）＝新事实键全部缺席＝门 inert。

    ``world_checks_present`` 是在场旗标（与 resolved_present 同款，恒落键、
    老 run 为 False）——它本身不进任何判定，缺席的是事实键。"""
    run = tmp_path / "old-run"
    (run / "baseline").mkdir(parents=True)
    inputs = predicates.freeze_predicate_inputs(run, pm.BASELINE, 1)
    assert inputs["world_checks_present"] is False
    for key in (
        "cards_available",
        "cards_probe_reason",
        "card_count",
        "port_bindable",
        "port_held_by_other",
        "inflight_dead",
        "budget_deadline_set",
        "budget_exhausted",
        "budget_remaining_sec",
    ):
        assert key not in inputs


# ----------------------------------------------------------------- 门（查3）


def _gate_inputs(**overrides):
    base = {
        "phase": pm.BASELINE,
        "round_no": 1,
        "run_dir_exists": True,
        "resolved_port": 8000,
    }
    base.update(overrides)
    return base


def test_held_port_blocks_with_env_reason_and_remedy():
    """门本体：他人占口 → BLOCKED_ENV，明细带端口号与 resume --unblock 指路。"""
    decision = predicates.decide_next_phase(_gate_inputs(port_held_by_other=True))
    assert decision is not None
    assert decision.target == pm.BLOCKED
    assert decision.blocked_reason == "BLOCKED_ENV"
    assert "8000" in decision.detail
    assert "unblock" in decision.detail


@pytest.mark.parametrize(
    "phase", [pm.PREFLIGHT, pm.BASELINE, pm.PROFILE, pm.DOMAIN_KERNEL]
)
def test_held_port_blocks_across_phases(phase):
    """端口占用在现役前置与 kernel 相位均须停车。"""
    decision = predicates.decide_next_phase(
        _gate_inputs(phase=phase, port_held_by_other=True)
    )
    assert decision is not None
    assert decision.target == pm.BLOCKED
    assert decision.blocked_reason == "BLOCKED_ENV"


def test_gate_inert_when_absent_or_free():
    """缺席（老事件回放）与 False（端口闲）都零行为差异——不拦。"""
    for overrides in ({}, {"port_held_by_other": False}):
        decision = predicates.decide_next_phase(_gate_inputs(**overrides))
        assert decision is None or decision.blocked_reason != "BLOCKED_ENV"


def test_env_blocking_takes_priority_over_held_port():
    """与既有预相位门的次序：env_blocking 在前（同族先到先判），钉住不漂。"""
    decision = predicates.decide_next_phase(
        _gate_inputs(env_blocking=["温度超硬上限"], port_held_by_other=True)
    )
    assert decision.blocked_reason == "BLOCKED_ENV"
    assert "温度" in decision.detail
    assert "端口" not in decision.detail


# ------------------------------------------------------------ 协调器接线


def test_tick_head_writes_world_checks(tmp_path):
    """接线：tick 头部落快照——首 tick（resolved 未产）也写，五查各一段。"""
    coordinator = make_coordinator(tmp_path)
    coordinator.tick()
    data = json.loads(
        (coordinator.run_dir / "state" / "world_checks.json").read_text(
            encoding="utf-8"
        )
    )
    assert set(data) == {
        "checked_at",
        "leased_handoff_active",
        "intent_mode",
        "service",
        "inflight",
        "cards",
        "port",
        "tree",
        "budget",
        "token",
    }
    # 首 tick 无 resolved.json：端口面不探（conftest 钉恒真也不改这一事实）
    assert data["port"]["probed"] is False
    assert data["budget"]["deadline_set"] is False  # 直接驱动 tick 无 run() 预算


def test_held_port_parks_the_run(tmp_path, monkeypatch):
    """端到端：resolved 落盘后端口被他人绑住 → run 停泊 blocked（BLOCKED_ENV），
    resume --unblock 可解除——「误判代价＝人工解锁，非 run 死亡」的机器兑现。"""
    coordinator = make_coordinator(tmp_path)
    monkeypatch.setattr(checks, "port_bind_available", lambda port: False)
    outcome = None
    for _ in range(6):
        outcome = coordinator.tick()
        if outcome.stop_reason:
            break
    assert outcome is not None and outcome.stop_reason == "blocked"
    assert coordinator.machine.state.blocked_reason == "BLOCKED_ENV"
    # 判定依据进了事件流：decision 带的 predicate_inputs 里旗标在场（离线可查）
    world = json.loads(
        (coordinator.run_dir / "state" / "world_checks.json").read_text(
            encoding="utf-8"
        )
    )
    assert world["port"]["held_by_other"] is True
