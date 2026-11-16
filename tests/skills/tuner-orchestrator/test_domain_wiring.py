"""域相位接入协调器的接线测试。

domain_machine 与 brief/verify 各自模块绿不代表脊柱会用它们。本文件钉
「接上之后」的那条链：

* **路由与起笔**——G_PLAN/DECIDE 冻结注入注册面三键、注册件缺席零
  注入（老 run 退化形）；域轮初始子状态按形态落笔（leased→YIELD、
  propositional→SPAWN），注册面失活不起笔（停车的戏不抢）；
* **迁移与记账**——经真实冻结路径推一格（非手搭 inputs，夹具不保真那一
  类），每类迁移原因的状态变更/事件/判定件落盘正确：交账按 priority 稳定
  序收 proposals、跳支记账不静默丢、判定行随迁移算好、CONTROL 落域轮
  判定件（采纳面 detail 优先、best_keeper 兜底）；
* **派发面**——每个子状态派对应任务：让渡停服、发车带 brief（装配
  fail-closed＝派必败任务而非炸 tick）、收账有界轮询、apply 真起服＋标记
  键控、同口径测量链按支 tag 的盘面件计数（一轮多支不串账）、复原起服；
  CONTROL 与判定停摆格零派发；
* **相位出口**——非算子瓶颈改道域弧（DOMAIN_HANDOFF）、注册件坏具名
  停车（BLOCKED_DOMAIN_REGISTRY）、CONTROL 才有出口（四动映射接线）。

不重复 domain_machine 已钉的纯函数面（adjudicate/control_decision/reloop 闸）——
这里只测「协调器把它们串对了」。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from msagent.tuner_orchestrator.coordinator import Coordinator
from msagent.tuner_orchestrator.executors.base import ExecutorDeps
from msagent.tuner_orchestrator.phases import domain_machine as dm
from msagent.tuner_orchestrator.phases import handlers
from msagent.tuner_orchestrator.phases import model as pm
from msagent.tuner_orchestrator.phases.predicates import decide_next_phase
from msagent.tuner_orchestrator.state.store import StateStore

from domain_test_support import FakeService


@pytest.fixture(autouse=True)
def _clean_builtin_table():
    """登记表补丁隔离：每个用例毕还原 seed_run 打进 BUILTIN_AGENTS 的条目，
    防测试条目（quant 等）泄进其他用例的登记面。"""
    yield
    _restore_builtin_table()

# ------------------------------------------------- 夹具常量（盘面形态）

# 两槽登记条目（链序 serving→quant；所有 agent 均为租借型）
PLUGINS_TWO = {
    "serving": {
        "entry": "serving-probe",
        "invocation": ["python", "-m", "serving_probe", "--brief", "{brief}"],
    },
    "quant": {
        "entry": "quant-probe",
        "invocation": ["python", "-m", "quant_probe", "--brief", "{brief}"],
    },
}

PLUGINS_LEASED_ONLY = {"serving": dict(PLUGINS_TWO["serving"])}

RESOLVED = {
    "serve_command": [
        "vllm",
        "serve",
        "/data/models/Qwen3-30B-A3B",
        "--port",
        "8008",
        "--max-num-batched-tokens",
        "8192",
        "--enable-prefix-caching",
        "--tensor-parallel-size",
        "4",
    ],
    "port": 8008,
    "npu_devices": "4,5,6,7",
    "model_path": "/data/models/Qwen3-30B-A3B",
    "served_model_name": "Qwen3-30B-A3B",
    "env": {"VLLM_USE_V1": "1"},
    "aisbench_args": {"perf": {"num_prompts": 512}},
}

# 真实落盘形态（executors/env.py::versions() 的产物）：版本键嵌在 values
# 子层、带后缀（夹具此前喂顶层无后缀形态掩盖了生产面装配必炸的真 bug，
# 1114 外部复核定谳；brief.py 的 _versions_from_snapshot 现读侧容两形）。
ENV_VERSIONS_DISK = {
    "captured_at": "2026-11-14T00:00:00+00:00",
    "values": {
        "torch_npu_version": "2.5.1",
        "vllm_version": "0.10.1",
        "vllm_ascend_version": "0.10.1rc1",
        "cann_version": "8.2.RC1",
    },
    "unknown": [],
}

HEALTH = {
    "latest": {
        "values": {
            "npu_devices": [
                {"id": 4, "name": "910B4", "health": "OK", "power_w": 96.0,
                 "temp_c": 42.0},
            ]
        }
    }
}


def _brief(**protocol_overrides) -> dict[str, Any]:
    """出：工作区 handoff_brief.json 的判定参照面（freeze 的协议半边）。

    缺省 target＝1 warmup＋2 measure＝3 轮、golden 不要求、judge 轴
    throughput_qps、基线 4000——与测量链用例的盘面件配套。
    """
    protocol = {
        "judge": {"metric": "throughput_qps", "op": ">", "value": 4000.0},
        "warmup_runs": 1,
        "measure_runs": 2,
        "golden_check": False,
    }
    protocol.update(protocol_overrides)
    return {
        "measurement_protocol": protocol,
        "baseline_reference": {"metrics": {"throughput_qps": 4000.0}},
    }


def _proposal_artifact(
    proposal_id: str, *, kind: str, priority: int, change: dict[str, Any]
) -> dict[str, Any]:
    """出：一支契约 §2.1 形态的合法提案产物件（wiring 家族通用底样）。"""
    return {
        "id": proposal_id,
        "priority": priority,
        "title": f"{proposal_id}（wiring 夹具提案）",
        "kind": kind,
        "change": change,
        "rationale": "接线夹具手拼底样（非插件产出，只为喂饱路径制装载）",
        "evidence_refs": [],
        "expected_effect": {
            "metric": "throughput_qps",
            "delta_pct": 3.0,
            "confidence": "medium",
            "conditions": "夹具",
        },
        "internal_validation": {
            "self_tested": False,
            "protocol": None,
            "observed": None,
        },
        "reversible": True,
        "artifacts": [],
    }


def _result(run_dir: Path) -> dict[str, Any]:
    """出：工作区 result.json＋两支提案产物件（路径制——五裁②）。

    p-flags（serving_flags、priority 1）先测、p-files（files、priority 5）
    次之；产物件按契约 §2.1 全形落盘，result.json 只带相对路径（装载/
    校验/priority 稳定序归 load_result_proposals＋ordered_proposals——
    result 里故意乱序摆，盘上乱序正是排序面的靶子）。调用即落盘
    （含 result.json 本体）。
    """
    workspace = _workspace(run_dir)
    _write(
        workspace / "proposals" / "p-files.json",
        _proposal_artifact(
            "p-files",
            kind="files",
            priority=5,
            change={
                "serving_flags": {},
                "env": {},
                "files": [
                    {
                        "path": "x.py",
                        "sha256": hashlib.sha256(b"# x").hexdigest(),
                        "content": "# x",
                    }
                ],
            },
        ),
    )
    _write(
        workspace / "proposals" / "p-flags.json",
        _proposal_artifact(
            "p-flags",
            kind="serving_flags",
            priority=1,
            change={
                "serving_flags": {"max-num-batched-tokens": "16384"},
                "env": {},
                "files": [],
            },
        ),
    )
    result = {
        "schema_version": "1.3",
        "status": "completed",
        "proposals": ["proposals/p-files.json", "proposals/p-flags.json"],
    }
    _write(workspace / "result.json", result)
    return result


KEEP_ROW = {
    "proposal_id": "p-flags",
    "kind": "serving_flags",
    "claimed_delta_pct": 6.0,
    "measured_delta_pct": 5.0,
    "noise_band_pct": 0.8,
    "golden_pass": None,
    "outcome": "keep",
    "reason": "keep",
    "gates": {"gain_above_band": True, "no_regression": True},
}


def _state(**overrides) -> dict[str, Any]:
    """出：state/domain-r1.json 的底样（SPAWN/serving/propositional 起笔形）。"""
    base = {
        "domain_state": dm.DOMAIN_SPAWN,
        "slot": "serving",
        "macro_cycle": 0,
        "spawn_attempts": 1,
        "proposal_ids": [],
        "proposal_kinds": {},
        "proposal_cursor": 0,
        "verdict_rows": [],
    }
    base.update(overrides)
    return base


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


_PLUGINS_PATCH: dict[str, dict | None] = {}


def seed_run(
    tmp_path: Path,
    *,
    plugins: dict[str, Any] | None = None,
    state: dict[str, Any] | None = None,
    resolved: bool = False,
    hotspots: dict[str, Any] | None = None,
) -> Path:
    """出：预置好盘面的 run 目录（登记表条目/子状态/resolved/热点按需摆）。

    登记表时代（方案 1114）：``plugins`` 参数改义＝把该 dict **打进进程内
    登记表**（BUILTIN_AGENTS 的测试期补丁，条目形不变）而非写盘上文件——
    本族夹具的语义＝「已接入这些 agent」，与登记表自带的 serving 条目合并；
    None＝只用登记表自带条目。进程内补丁随模块还原（测试隔离面）。
    """
    from msagent.tuner_orchestrator.domains import registry as dreg

    _PLUGINS_PATCH.clear()
    if plugins is not None:
        for slot, payload in plugins.items():
            name = str(slot)
            if name not in _PLUGINS_PATCH:
                existing = dreg.BUILTIN_AGENTS.get(name)
                _PLUGINS_PATCH[name] = dict(existing) if existing is not None else None
            dreg.BUILTIN_AGENTS[name] = dict(payload)
    run_dir = tmp_path / "tuner-demo"
    (run_dir / "state").mkdir(parents=True, exist_ok=True)
    if state is not None:
        _write(dm.domain_state_path(run_dir, 1), state)
    if resolved:
        _write(run_dir / "baseline" / "resolved.json", RESOLVED)
    if hotspots is not None:
        _write(run_dir / "round-1" / "hotspots.json", hotspots)
    store = StateStore(run_dir, "tuner-demo")
    store.create_run(model="demo")
    store.close()
    return run_dir


def _restore_builtin_table() -> None:
    from msagent.tuner_orchestrator.domains import registry as dreg

    for slot, original in _PLUGINS_PATCH.items():
        if original is None:
            dreg.BUILTIN_AGENTS.pop(slot, None)
        else:
            dreg.BUILTIN_AGENTS[slot] = original
    _PLUGINS_PATCH.clear()


def coordinator_for(
    run_dir: Path, *, extra_params: dict[str, Any] | None = None
) -> Coordinator:
    """出：接好假依赖的协调器（域相位冻结不触服务面，FakeService 仅占位）。"""
    service = FakeService(run_dir=run_dir)
    service.running = False
    return Coordinator(
        run_dir,
        "tuner-demo",
        params={
            "intent": {"mode": "full_loop"},
            # 新 run 标记：跳过名单键在场（空＝全跑）——老 run（键缺席）的
            # 对照腿自行覆盖该键为 None
            "skip_domains": (),
            **(extra_params or {}),
        },
        deps=ExecutorDeps(
            run_dir=run_dir,
            http_post=lambda url, timeout: 200,
            services=service,
        ),
    )


def _planning_context(
    coordinator: Coordinator, *, phase: str = pm.DOMAIN_SERVING
) -> handlers.PlanContext:
    """出：经真实冻结与协调器同款构造的规划上下文（产物入账后须重建）。"""
    inputs = coordinator._freeze(phase, 1)  # noqa: SLF001
    return coordinator._plan_context(phase, 1, inputs)  # noqa: SLF001


def _seed_task(
    coordinator: Coordinator,
    kind: str,
    params: dict[str, Any],
    *,
    task_state: str = "succeeded",
    metrics: dict[str, Any] | None = None,
) -> str:
    """入：任务类型/参数/终态/metrics 章。出：task_id（已置终态的任务行）。"""
    store = coordinator.store
    task_id = f"r001-{kind}-{len(store.tasks_by_round(1)) + 1:04d}"
    store.insert_task(
        {
            "task_id": task_id,
            "kind": kind,
            "phase": pm.DOMAIN_SERVING,
            "round_no": 1,
            "state": "queued",
            "idempotency_key": task_id,
            "params": params,
        }
    )
    if task_state == "succeeded":
        store.update_task(
            task_id, state="succeeded", finished_at="2020-01-01T00:00:00+00:00"
        )
    else:
        store.update_task(task_id, state=task_state)
    if metrics:
        store.record_task_metrics(task_id, metrics)
    return task_id


def _read_state(run_dir: Path) -> dict[str, Any]:
    return json.loads(
        dm.domain_state_path(run_dir, 1).read_text(encoding="utf-8")
    )


def _workspace(run_dir: Path, *, slot: str = "serving") -> Path:
    ws = run_dir / "domains" / slot / "c0-r1"
    ws.mkdir(parents=True, exist_ok=True)
    return ws


def _spawn_ready(run_dir: Path) -> None:
    """摆齐 brief 装配面（基线读数/噪声带/版本/卡型/码面）——SPAWN 派发的地基。"""
    _write(
        run_dir / "baseline" / "e2e" / "perf_summary.json",
        {"throughput_median": 4000.0, "noise_band_pct": 0.8},
    )
    _write(run_dir / "baseline" / "env_versions.json", ENV_VERSIONS_DISK)
    _write(run_dir / "state" / "health.json", HEALTH)
    _write(run_dir / "state" / "code_id.json", {"code_id": "cafe42"})


# ------------------------------------------------- 注册面路由三键


def test_missing_skip_key_defaults_to_registered_domain_route(tmp_path):
    """新实现缺少跳过名单时仍由内置登记表路由，kernel 不会被跳过。"""
    run_dir = seed_run(tmp_path)
    coordinator = coordinator_for(run_dir, extra_params={"skip_domains": None})
    try:
        assert coordinator._domain_routing_keys() == {  # noqa: SLF001
            "domain_registry_active": True,
            "domain_registry_errors": [],
            "domain_next_phase": pm.DOMAIN_SERVING,
        }
        registry, errors = coordinator._domain_registry()  # noqa: SLF001
        assert not errors
        assert registry.entry_for("kernel") is not None
    finally:
        coordinator.close()


def test_routing_keys_name_the_first_unvisited_domain(tmp_path):
    """链序缺省调（三裁②）：首未访域=serving；serving 已访→指向 quant。"""
    run_dir = seed_run(tmp_path, plugins=PLUGINS_TWO)
    coordinator = coordinator_for(run_dir)
    try:
        keys = coordinator._domain_routing_keys()  # noqa: SLF001
        assert keys == {
            "domain_registry_active": True,
            "domain_registry_errors": [],
            "domain_next_phase": pm.DOMAIN_SERVING,
        }
        coordinator.machine.state.history.append(
            {"from": pm.E_PRIME_REPROFILE, "to": pm.DOMAIN_SERVING}
        )
        assert (
            coordinator._domain_routing_keys()["domain_next_phase"]  # noqa: SLF001
            == pm.DOMAIN_QUANT
        )
        # 两域皆访（同周期内前向不回跳）＝本宏周期域链走完
        coordinator.machine.state.history.append(
            {"from": pm.DOMAIN_SERVING, "to": pm.DOMAIN_QUANT}
        )
        assert (
            coordinator._domain_routing_keys()["domain_next_phase"] is None  # noqa: SLF001
        )
    finally:
        coordinator.close()


def test_visited_slots_stop_at_the_macro_cycle_boundary(tmp_path):
    """宏周期边界＝「域相位→E′」的 reloop 边——上一周期的访位不顶账。"""
    run_dir = seed_run(tmp_path, plugins=PLUGINS_TWO)
    coordinator = coordinator_for(run_dir)
    try:
        coordinator.machine.state.history.extend(
            [
                {"from": pm.E_PRIME_REPROFILE, "to": pm.DOMAIN_QUANT},
                {"from": pm.DOMAIN_QUANT, "to": pm.E_PRIME_REPROFILE},
                {"from": pm.E_PRIME_REPROFILE, "to": pm.DOMAIN_SERVING},
            ]
        )
        # 上一周期的 quant 不算本周期访位：下一个该走的仍是 quant
        assert coordinator._domain_visited_slots() == {"serving"}  # noqa: SLF001
        assert (
            coordinator._domain_routing_keys()["domain_next_phase"]  # noqa: SLF001
            == pm.DOMAIN_QUANT
        )
    finally:
        coordinator.close()


def test_leftover_registry_file_is_ignored_not_parsed(tmp_path):
    """机器上遗留的 domain_plugins.json 不再读取（方案 §3.4：退役不清理）——
    坏 JSON 文件对行为零影响，登记表时代「配置文件写错」这类运行期故障不存在。"""
    run_dir = seed_run(tmp_path)
    (run_dir / "domain_plugins.json").write_text("{ not json", encoding="utf-8")
    coordinator = coordinator_for(run_dir)
    try:
        keys = coordinator._domain_routing_keys()  # noqa: SLF001
        assert keys is not None
        assert keys["domain_registry_active"] is True
        assert keys["domain_registry_errors"] == []
    finally:
        coordinator.close()


# ------------------------------------------------- 起笔（初始子状态）


def test_ensure_state_starts_leased_at_yield(tmp_path):
    """租借型从让渡起步（§3.2 发车序列：先停自家 serve 再发车）。"""
    run_dir = seed_run(tmp_path, plugins=PLUGINS_LEASED_ONLY)
    coordinator = coordinator_for(run_dir)
    try:
        coordinator._ensure_domain_state(1, pm.DOMAIN_SERVING)  # noqa: SLF001
        state = _read_state(run_dir)
        assert state["domain_state"] == dm.DOMAIN_YIELD
        assert state["slot"] == "serving"
        assert state["spawn_attempts"] == 1
    finally:
        coordinator.close()


def test_ensure_state_starts_without_explicit_form_at_yield(tmp_path):
    """分型退役后，即使旧状态字典缺形态键也从让渡起步。"""
    run_dir = seed_run(tmp_path, plugins=PLUGINS_TWO)
    coordinator = coordinator_for(run_dir)
    try:
        coordinator._ensure_domain_state(1, pm.DOMAIN_SERVING)  # noqa: SLF001
        state = _read_state(run_dir)
        assert state["domain_state"] == dm.DOMAIN_YIELD
    finally:
        coordinator.close()


def test_ensure_state_is_idempotent(tmp_path):
    """文件在场即跳过——推进到一半的域轮不被起笔覆盖。"""
    run_dir = seed_run(
        tmp_path,
        plugins=PLUGINS_TWO,
        state=_state(domain_state=dm.DOMAIN_COLLECT, spawn_attempts=2),
    )
    coordinator = coordinator_for(run_dir)
    try:
        coordinator._ensure_domain_state(1, pm.DOMAIN_SERVING)  # noqa: SLF001
        state = _read_state(run_dir)
        assert state["domain_state"] == dm.DOMAIN_COLLECT
        assert state["spawn_attempts"] == 2
    finally:
        coordinator.close()


def test_ensure_state_uses_builtin_registry_by_default(tmp_path):
    """缺省注册表仍含内置 serving，进域时须起笔。"""
    run_dir = seed_run(tmp_path)
    coordinator = coordinator_for(run_dir)
    try:
        coordinator._ensure_domain_state(1, pm.DOMAIN_SERVING)  # noqa: SLF001
        assert _read_state(run_dir)["domain_state"] == dm.DOMAIN_YIELD
    finally:
        coordinator.close()


def test_ensure_state_writes_nothing_for_a_fully_skipped_run(tmp_path):
    """全跳过（--skip-domains 指定全部域）＝域相位不存在——起笔不落，
    spawn/谓词全部按无域形态走（行为与「未接入」一致）。"""
    run_dir = seed_run(tmp_path)
    coordinator = coordinator_for(
        run_dir, extra_params={"skip_domains": ("serving",)}
    )
    try:
        coordinator._ensure_domain_state(1, pm.DOMAIN_SERVING)  # noqa: SLF001
        assert not dm.domain_state_path(run_dir, 1).is_file()
    finally:
        coordinator.close()


def test_ensure_state_writes_nothing_for_an_unregistered_slot(tmp_path):
    """相位槽位未注册（只注册了 quant 却走到 serving 相位）＝结构性异常，
    不落笔——同「起笔不抢停车」纪律。"""
    run_dir = seed_run(tmp_path, plugins={"quant": PLUGINS_TWO["quant"]})
    from msagent.tuner_orchestrator.domains import registry as dreg

    builtin_serving = dreg.BUILTIN_AGENTS.pop("serving")
    try:
        coordinator = coordinator_for(run_dir)
        try:
            coordinator._ensure_domain_state(1, pm.DOMAIN_SERVING)  # noqa: SLF001
            assert not dm.domain_state_path(run_dir, 1).is_file()
        finally:
            coordinator.close()
    finally:
        dreg.BUILTIN_AGENTS["serving"] = builtin_serving


# ------------------------------------------------- 迁移与记账（真实冻结路径）


def test_yield_advances_to_spawn_once_stopped(tmp_path):
    """让渡毕（stop 行成功）→ SPAWN；迁移落 domain_decision 事件可离线复算。"""
    run_dir = seed_run(
        tmp_path,
        plugins=PLUGINS_LEASED_ONLY,
        state=_state(domain_state=dm.DOMAIN_YIELD),
    )
    coordinator = coordinator_for(run_dir)
    try:
        _seed_task(coordinator, "service.stop", {"timeout_sec": 30})
        coordinator._advance_domain_state(1, pm.DOMAIN_SERVING)  # noqa: SLF001
        assert _read_state(run_dir)["domain_state"] == dm.DOMAIN_SPAWN
        events = coordinator.store.events(event_type="domain_decision")
        assert events
        payload = events[-1]["payload"]
        assert payload["from"] == dm.DOMAIN_YIELD
        assert payload["to"] == dm.DOMAIN_SPAWN
        assert payload["reason"] == dm.DomainReason.YIELD_DONE
        assert "domain_inputs" in payload
    finally:
        coordinator.close()


def test_yield_without_a_confirmed_stop_stays(tmp_path):
    """停服未确认＝停留（None 迁移），不落事件——「在途」与「毕」可区分。"""
    run_dir = seed_run(
        tmp_path,
        plugins=PLUGINS_LEASED_ONLY,
        state=_state(domain_state=dm.DOMAIN_YIELD),
    )
    coordinator = coordinator_for(run_dir)
    try:
        coordinator._advance_domain_state(1, pm.DOMAIN_SERVING)  # noqa: SLF001
        assert _read_state(run_dir)["domain_state"] == dm.DOMAIN_YIELD
        assert coordinator.store.events(event_type="domain_decision") == []
    finally:
        coordinator.close()


def test_collect_delivered_absorbs_proposals_in_priority_order(tmp_path):
    """交账收 proposals：priority 稳定序进 proposal_ids/kinds，申报面抄进
    子状态文件（freeze 的单源），round_outcome=delivered 进审计。"""
    run_dir = seed_run(
        tmp_path,
        plugins=PLUGINS_TWO,
        state=_state(domain_state=dm.DOMAIN_COLLECT),
    )
    _result(run_dir)
    coordinator = coordinator_for(run_dir)
    try:
        _seed_task(
            coordinator,
            "domain.collect",
            {"slot": "serving", "spawn_attempt": 1},
            metrics={"status": "completed", "proposals": 2},
        )
        coordinator._advance_domain_state(1, pm.DOMAIN_SERVING)  # noqa: SLF001
        state = _read_state(run_dir)
        assert state["domain_state"] == dm.DOMAIN_APPLY
        # priority 1 的 p-flags 先测、5 的 p-files 次之（盘上乱序不影响）
        assert state["proposal_ids"] == ["p-flags", "p-files"]
        assert state["proposal_kinds"] == {
            "p-flags": "serving_flags",
            "p-files": "files",
        }
        assert state["result_status"] == "completed"
        # 五裁①：控制面建议不进脊柱账户——recommendation 键整个不在
        assert "recommendation" not in state
        assert state["round_outcome"] == "delivered"
        payload = coordinator.store.events(event_type="domain_decision")[-1][
            "payload"
        ]
        assert payload["reason"] == dm.DomainReason.RESULT_DELIVERED
        assert payload["result_absorbed"] == ["result_json", "proposals"]
    finally:
        coordinator.close()


def test_collect_expired_retries_once_bumping_the_attempt(tmp_path):
    """租约到期＝进程纪律内重试一次：spawn_attempts 翻号（freeze 的行键面
    随之切档——旧尝试的 collect 行整体不可见，回弹坑由行键过滤堵住）。"""
    run_dir = seed_run(
        tmp_path,
        plugins=PLUGINS_TWO,
        state=_state(domain_state=dm.DOMAIN_COLLECT),
    )
    coordinator = coordinator_for(run_dir)
    try:
        _seed_task(
            coordinator,
            "domain.collect",
            {"slot": "serving", "spawn_attempt": 1},
            task_state="failed",
            metrics={"lease_expired": True},
        )
        coordinator._advance_domain_state(1, pm.DOMAIN_SERVING)  # noqa: SLF001
        state = _read_state(run_dir)
        assert state["domain_state"] == dm.DOMAIN_SPAWN
        assert state["spawn_attempts"] == 2
        assert "round_outcome" not in state
        payload = coordinator.store.events(event_type="domain_decision")[-1][
            "payload"
        ]
        assert payload["reason"] == dm.DomainReason.RESULT_REJECTED_RETRY
    finally:
        coordinator.close()


def test_round_failed_after_the_retry_budget_is_spent(tmp_path):
    """重试尽＝域轮负（⑥e 域对应物）：CONTROL＋round_outcome=failed＋判定件
    落盘；result.json 隔离时按 collect 指标兜底收账（best-effort 两源）。"""
    run_dir = seed_run(
        tmp_path,
        plugins=PLUGINS_TWO,
        state=_state(domain_state=dm.DOMAIN_COLLECT, spawn_attempts=2),
    )
    coordinator = coordinator_for(run_dir)
    try:
        _seed_task(
            coordinator,
            "domain.collect",
            {"slot": "serving", "spawn_attempt": 2},
            task_state="failed",
            metrics={"lease_expired": True},
        )
        coordinator._advance_domain_state(1, pm.DOMAIN_SERVING)  # noqa: SLF001
        state = _read_state(run_dir)
        assert state["domain_state"] == dm.DOMAIN_CONTROL
        assert state["round_outcome"] == "failed"
        payload = coordinator.store.events(event_type="domain_decision")[-1][
            "payload"
        ]
        assert payload["reason"] == dm.DomainReason.ROUND_FAILED
        assert payload["result_absorbed"] == ["collect_metrics_fallback"]
        verdict = json.loads(
            (_workspace(run_dir) / "domain_verdict.json").read_text(
                encoding="utf-8"
            )
        )
        # 两个轮号各自具名：目录坐标走 slot_invocation_no、落账时的外层
        # 相位轮号走 outer_round_no（同一文件里两个口径不再挤一个键）
        assert verdict["slot_invocation_no"] == 1
        assert verdict["outer_round_no"] == 1
        assert "round_no" not in verdict
        assert verdict["adopted_proposal_id"] is None  # 无 keeper＝无采纳
        assert verdict["verdict_rows"] == []
    finally:
        coordinator.close()


def test_files_proposal_is_skipped_with_an_audit_row(tmp_path):
    """files 类跳支（v1 边界）：APPLY 自环、游标前移、**跳支也记账**——
    ADJUDICATE 的 rows_done 不变式靠 skip 行撑住，不记会死锁在
    「判定行未落」。"""
    run_dir = seed_run(
        tmp_path,
        plugins=PLUGINS_TWO,
        state=_state(
            domain_state=dm.DOMAIN_APPLY,
            proposal_ids=["p-files", "p-flags"],
            proposal_kinds={"p-files": "files", "p-flags": "serving_flags"},
        ),
    )
    _result(run_dir)
    coordinator = coordinator_for(run_dir)
    try:
        coordinator._advance_domain_state(1, pm.DOMAIN_SERVING)  # noqa: SLF001
        state = _read_state(run_dir)
        assert state["domain_state"] == dm.DOMAIN_APPLY  # 自环
        assert state["proposal_cursor"] == 1
        assert state["verdict_rows"] == [
            {
                "proposal_id": "p-files",
                "outcome": "skip",
                "reason": "files_kind_unsupported_v1",
            }
        ]
        payload = coordinator.store.events(event_type="domain_decision")[-1][
            "payload"
        ]
        assert payload["reason"] == dm.DomainReason.PROPOSAL_SKIPPED
        assert payload["detail"] == {"proposal_id": "p-files", "kind": "files"}
    finally:
        coordinator.close()


def test_apply_unsupported_branch_is_skipped_then_closes_the_round(tmp_path):
    """落不了派生面的支（旗标面非空而 serve_command 缺位）同样逐支记账跳过
    （reason=apply_unsupported_v1）；全支毕从 APPLY 收口 CONTROL、判定件
    从判定账现算采纳面（无 keeper＝None）。"""
    run_dir = seed_run(
        tmp_path,
        plugins=PLUGINS_TWO,
        state=_state(
            domain_state=dm.DOMAIN_APPLY,
            proposal_ids=["p-flags"],
            proposal_kinds={"p-flags": "serving_flags"},
        ),
    )
    _result(run_dir)
    # 不摆 baseline/resolved.json：resolved 空 → 旗标提案落不了派生面
    coordinator = coordinator_for(run_dir)
    try:
        coordinator._advance_domain_state(1, pm.DOMAIN_SERVING)  # noqa: SLF001
        state = _read_state(run_dir)
        assert state["domain_state"] == dm.DOMAIN_APPLY
        assert state["verdict_rows"][0]["reason"] == "apply_unsupported_v1"
        # 第二格：全支毕 → ROUND_CONTROLLED → CONTROL＋判定件
        coordinator._advance_domain_state(1, pm.DOMAIN_SERVING)  # noqa: SLF001
        state = _read_state(run_dir)
        assert state["domain_state"] == dm.DOMAIN_CONTROL
        verdict = json.loads(
            (_workspace(run_dir) / "domain_verdict.json").read_text(
                encoding="utf-8"
            )
        )
        assert verdict["adopted_proposal_id"] is None
        assert [row["reason"] for row in verdict["verdict_rows"]] == [
            "apply_unsupported_v1"
        ]
    finally:
        coordinator.close()


def test_proposal_applied_reaches_measure(tmp_path):
    """本支起服确认（标记键控的 service.start 成功行）→ MEASURE，
    last_started_proposal_id 记账（复原门的输入）。"""
    run_dir = seed_run(
        tmp_path,
        plugins=PLUGINS_TWO,
        state=_state(
            domain_state=dm.DOMAIN_APPLY,
            proposal_ids=["p-flags"],
            proposal_kinds={"p-flags": "serving_flags"},
        ),
        resolved=True,
    )
    _result(run_dir)
    coordinator = coordinator_for(run_dir)
    try:
        _seed_task(
            coordinator,
            "service.start",
            {dm.APPLY_MARKER: True, "domain_proposal_id": "p-flags"},
        )
        coordinator._advance_domain_state(1, pm.DOMAIN_SERVING)  # noqa: SLF001
        state = _read_state(run_dir)
        assert state["domain_state"] == dm.DOMAIN_MEASURE
        assert state["last_started_proposal_id"] == "p-flags"
        payload = coordinator.store.events(event_type="domain_decision")[-1][
            "payload"
        ]
        assert payload["reason"] == dm.DomainReason.PROPOSAL_APPLIED
        assert payload["detail"] == {"proposal_id": "p-flags"}
    finally:
        coordinator.close()


def test_measurement_done_records_the_verdict_row(tmp_path):
    """测齐（perf×N＋aggregate）→ 判定随迁移算好进 verdict_rows（KEEP 门：
    增量 5% > 带宽 0.8%），门禁进事件 gate_results 可离线复算。"""
    run_dir = seed_run(
        tmp_path,
        plugins=PLUGINS_TWO,
        state=_state(
            domain_state=dm.DOMAIN_MEASURE,
            proposal_ids=["p-flags"],
            proposal_kinds={"p-flags": "serving_flags"},
        ),
    )
    _write(_workspace(run_dir) / "handoff_brief.json", _brief())
    measure = run_dir / "round-1" / "p-flags" / "e2e"
    for round_no in (1, 2, 3):
        _write(measure / "perf" / f"r{round_no}.json", {"x": round_no})
    _write(
        measure / "perf_summary.json",
        {"throughput_median": 4200.0, "noise_band_pct": 0.8, "latency": {}},
    )
    coordinator = coordinator_for(run_dir)
    try:
        coordinator._advance_domain_state(1, pm.DOMAIN_SERVING)  # noqa: SLF001
        state = _read_state(run_dir)
        assert state["domain_state"] == dm.DOMAIN_ADJUDICATE
        row = state["verdict_rows"][0]
        assert row["proposal_id"] == "p-flags"
        assert row["outcome"] == "keep"
        assert row["measured_delta_pct"] == pytest.approx(5.0)
        payload = coordinator.store.events(event_type="domain_decision")[-1][
            "payload"
        ]
        assert payload["reason"] == dm.DomainReason.MEASUREMENT_DONE
        assert payload["gate_results"] == {
            "measure_perf_rounds": True,
            "measure_aggregate": True,
            "measure_golden": True,
        }
    finally:
        coordinator.close()


def test_verdict_recorded_returns_to_apply_for_the_next_proposal(tmp_path):
    """单支判定毕而还有下一支 → 游标前移回 APPLY（ADJUDICATE→APPLY 边）。"""
    run_dir = seed_run(
        tmp_path,
        plugins=PLUGINS_TWO,
        state=_state(
            domain_state=dm.DOMAIN_ADJUDICATE,
            proposal_ids=["p-flags", "p-files"],
            proposal_kinds={"p-flags": "serving_flags", "p-files": "files"},
            verdict_rows=[dict(KEEP_ROW)],
        ),
    )
    coordinator = coordinator_for(run_dir)
    try:
        coordinator._advance_domain_state(1, pm.DOMAIN_SERVING)  # noqa: SLF001
        state = _read_state(run_dir)
        assert state["domain_state"] == dm.DOMAIN_APPLY
        assert state["proposal_cursor"] == 1
        payload = coordinator.store.events(event_type="domain_decision")[-1][
            "payload"
        ]
        assert payload["reason"] == dm.DomainReason.VERDICT_RECORDED
    finally:
        coordinator.close()


def test_control_lands_the_domain_verdict_file(tmp_path):
    """全支毕收口 CONTROL：判定件落工作区（采纳面取判定产物 detail）、
    消费方＝宏周期衰减门/终报/人工复盘。"""
    run_dir = seed_run(
        tmp_path,
        plugins=PLUGINS_TWO,
        state=_state(
            domain_state=dm.DOMAIN_ADJUDICATE,
            proposal_ids=["p-flags"],
            proposal_kinds={"p-flags": "serving_flags"},
            verdict_rows=[dict(KEEP_ROW)],
            last_started_proposal_id="p-flags",
        ),
    )
    coordinator = coordinator_for(run_dir)
    try:
        coordinator._advance_domain_state(1, pm.DOMAIN_SERVING)  # noqa: SLF001
        assert _read_state(run_dir)["domain_state"] == dm.DOMAIN_CONTROL
        verdict = json.loads(
            (_workspace(run_dir) / "domain_verdict.json").read_text(
                encoding="utf-8"
            )
        )
        assert verdict["slot"] == "serving"
        assert verdict["macro_cycle"] == 0
        # 两个轮号各自具名：目录坐标走 slot_invocation_no、落账时的外层
        # 相位轮号走 outer_round_no（同一文件里两个口径不再挤一个键）
        assert verdict["slot_invocation_no"] == 1
        assert verdict["outer_round_no"] == 1
        assert "round_no" not in verdict
        assert verdict["adopted_proposal_id"] == "p-flags"
        assert verdict["verdict_rows"] == [KEEP_ROW]
        payload = coordinator.store.events(event_type="domain_decision")[-1][
            "payload"
        ]
        assert payload["reason"] == dm.DomainReason.ROUND_CONTROLLED
        assert payload["detail"]["adopted_proposal_id"] == "p-flags"
    finally:
        coordinator.close()


# ------------------------------------------------- 派发面（每子状态派什么）


def test_yield_plans_the_stop(tmp_path):
    """YIELD：确认停毕才发车——先把停服任务派出去。"""
    run_dir = seed_run(
        tmp_path,
        plugins=PLUGINS_LEASED_ONLY,
        state=_state(domain_state=dm.DOMAIN_YIELD),
    )
    coordinator = coordinator_for(run_dir)
    try:
        tasks = handlers.plan_tasks(_planning_context(coordinator))
        assert [task.kind for task in tasks] == ["service.stop"]
        assert tasks[0].params == {"timeout_sec": 30}
    finally:
        coordinator.close()


def test_yield_waits_once_stopped(tmp_path):
    """停服成功行在场＝YIELD 零派发（迁移归判定层）。"""
    run_dir = seed_run(
        tmp_path,
        plugins=PLUGINS_LEASED_ONLY,
        state=_state(domain_state=dm.DOMAIN_YIELD),
    )
    coordinator = coordinator_for(run_dir)
    try:
        _seed_task(coordinator, "service.stop", {"timeout_sec": 30})
        assert handlers.plan_tasks(_planning_context(coordinator)) == []
    finally:
        coordinator.close()


def test_spawn_dispatches_the_brief(tmp_path):
    """SPAWN：装配 handoff_brief 派 domain.spawn——参数面带注册条目的
    invocation/租约窗/最小可跑窗/尝试号，brief 是装配好的完整件。"""
    run_dir = seed_run(
        tmp_path, plugins=PLUGINS_TWO, state=_state(), resolved=True
    )
    _spawn_ready(run_dir)
    coordinator = coordinator_for(run_dir)
    try:
        tasks = handlers.plan_tasks(_planning_context(coordinator))
        assert [task.kind for task in tasks] == ["domain.spawn"]
        params = tasks[0].params
        assert params["slot"] == "serving"
        assert params["invocation"] == PLUGINS_TWO["serving"]["invocation"]
        assert params["lease_window_s"] == 14400  # 无预算面＝按上限整租
        assert params["min_run_window_s"] == 3600
        assert params["spawn_attempt"] == 1
        assert params["brief"]["brief_id"] == "brief-serving-c0-r1"
        assert "assembly_error" not in params["brief"]
        assert params["grant_cards"] == [4, 5, 6, 7]  # 租借凭证恒在场
    finally:
        coordinator.close()


def test_prior_watermark_uses_history_across_independent_slot_counters(tmp_path):
    """quant 首次调用须承接 serving 第二次调用的水位，不能比较 r1 与 r2。"""
    run_dir = seed_run(tmp_path, plugins=PLUGINS_TWO, state=_state(), resolved=True)
    coordinator = coordinator_for(run_dir)
    try:
        coordinator.machine.state.history.extend([
            {"from": pm.E_PRIME_REPROFILE, "to": pm.DOMAIN_SERVING, "macro_cycle": 0},
            {"from": pm.DOMAIN_SERVING, "to": pm.E_PRIME_REPROFILE, "macro_cycle": 0},
            {"from": pm.E_PRIME_REPROFILE, "to": pm.DOMAIN_SERVING, "macro_cycle": 1},
            {"from": pm.DOMAIN_SERVING, "to": pm.DOMAIN_QUANT, "macro_cycle": 1},
        ])
        coordinator.machine.state.phase = pm.DOMAIN_QUANT
        _write(run_dir / "domains" / "serving" / "c0-r1" / "domain_verdict.json", {"watermark_median": 10.0})
        _write(run_dir / "domains" / "serving" / "c1-r2" / "domain_verdict.json", {"watermark_median": 20.0})
        assert coordinator._domain_prior_watermark() == 20.0  # noqa: SLF001
    finally:
        coordinator.close()


def test_unblock_rearms_a_site_blocked_domain_round(tmp_path):
    """现场类终局经 unblock 必须退回发车前真的再试一次。

    真机 115 实锤的死循环：spawn 被卡忙闸拒 → round_outcome 持久化为
    spawn_busy_refused → CONTROL 判 BLOCKED_ENV（detail 承诺「修好现场后
    resume --unblock 续走」）→ unblock 只翻相位、不清 outcome → 下一 tick
    读到同一个 outcome 再判 BLOCKED。卡已释放也出不来，spawn_attempts 恒 1、
    事件流无新 domain.spawn。
    """
    run_dir = seed_run(
        tmp_path,
        plugins=PLUGINS_TWO,
        state=_state(
            domain_state=dm.DOMAIN_CONTROL, round_outcome="spawn_busy_refused"
        ),
        resolved=True,
    )
    coordinator = coordinator_for(run_dir)
    try:
        coordinator.machine.state.phase = pm.BLOCKED
        coordinator.machine.state.blocked_from = pm.DOMAIN_SERVING
        coordinator.machine.state.blocked_reason = "BLOCKED_ENV"

        coordinator.unblock(detail="卡已释放")

        assert coordinator.machine.phase == pm.DOMAIN_SERVING
        state = _read_state(run_dir)
        assert state["domain_state"] == dm.DOMAIN_YIELD
        assert "round_outcome" not in state, "现场类 outcome 没被清掉＝下一拍原地再 BLOCKED"
        rearmed = [
            e for e in coordinator.store.events() if e["type"] == "domain_round_rearmed"
        ]
        assert len(rearmed) == 1 and rearmed[0]["payload"]["slot"] == "serving"

        # 真的能再发车：YIELD 的派发面回来了（而不是零派发停在 CONTROL）
        tasks = handlers.plan_tasks(_planning_context(coordinator))
        assert [t.kind for t in tasks] == ["service.stop"]
    finally:
        coordinator.close()


def test_unblock_does_not_wipe_a_real_round_verdict(tmp_path):
    """负向腿：非现场类终局是本轮工作的真实结论，unblock 不得洗掉它。"""
    run_dir = seed_run(
        tmp_path,
        plugins=PLUGINS_TWO,
        state=_state(domain_state=dm.DOMAIN_CONTROL, round_outcome="delivered"),
        resolved=True,
    )
    coordinator = coordinator_for(run_dir)
    try:
        coordinator.machine.state.phase = pm.BLOCKED
        coordinator.machine.state.blocked_from = pm.DOMAIN_SERVING
        coordinator.unblock(detail="人工解除")

        state = _read_state(run_dir)
        assert state["domain_state"] == dm.DOMAIN_CONTROL
        assert state["round_outcome"] == "delivered"
        assert not [
            e for e in coordinator.store.events() if e["type"] == "domain_round_rearmed"
        ]
    finally:
        coordinator.close()


def test_domain_freeze_uses_slot_brief_when_outer_round_differs(tmp_path):
    """冻结判定输入要读 r1 任务书，而不是外层第 4 轮同名目录。"""
    from msagent.tuner_orchestrator.domains.brief import build_domain_brief
    from test_domain_brief_and_verify import _sources

    state = _state()
    run_dir = seed_run(tmp_path, plugins=PLUGINS_TWO, state=state, resolved=True)
    _write(dm.domain_state_path(run_dir, 4), state)
    workspace = _workspace(run_dir)
    brief = build_domain_brief(_sources(run_dir=str(run_dir)))
    _write(workspace / "handoff_brief.json", brief)
    frozen = dm.freeze_domain_inputs(
        run_dir,
        phase=pm.DOMAIN_SERVING,
        round_no=4,
        extra={"slot_invocation_no": 1},
    )
    assert frozen["baseline_median"] == brief["baseline_reference"]["metrics"]["throughput_qps"]


def test_domain_result_reads_slot_workspace_when_outer_round_differs(tmp_path):
    """域结果与提案的读侧须与发车、收账使用相同的槽位调用次数。"""
    run_dir = seed_run(tmp_path, plugins=PLUGINS_TWO, state=_state(), resolved=True)
    coordinator = coordinator_for(run_dir)
    try:
        coordinator.machine.state.history.append(
            {"from": pm.E_PRIME_REPROFILE, "to": pm.DOMAIN_SERVING}
        )
        state = {"slot": "serving", "macro_cycle": 0}
        workspace = run_dir / "domains" / "serving" / "c0-r1"
        _write(workspace / "result.json", {"status": "completed", "proposals": []})
        assert coordinator._read_domain_result(state, 4) == {  # noqa: SLF001
            "status": "completed", "proposals": []
        }
    finally:
        coordinator.close()


def test_apply_reads_proposal_using_slot_invocation_number(tmp_path):
    """外层第 4 轮应用域第 1 次调用的提案，不读取不存在的 r4。"""
    run_dir = seed_run(
        tmp_path,
        plugins=PLUGINS_TWO,
        state=_state(
            domain_state=dm.DOMAIN_APPLY,
            proposal_ids=["p-flags"],
            proposal_kinds={"p-flags": "serving_flags"},
        ),
        resolved=True,
    )
    _result(run_dir)
    coordinator = coordinator_for(run_dir)
    try:
        coordinator.machine.state.history.append(
            {"from": pm.E_PRIME_REPROFILE, "to": pm.DOMAIN_SERVING}
        )
        context = handlers.PlanContext(
            coordinator.store,
            phase=pm.DOMAIN_SERVING,
            round_no=4,
            inputs={
                "slot": "serving",
                "macro_cycle": 0,
                "slot_invocation_no": 1,
                "current_proposal_id": "p-flags",
                "proposal_kinds": {"p-flags": "serving_flags"},
            },
            resolved=RESOLVED,
            params=coordinator.params,
        )
        assert handlers._domain_proposal(context, "p-flags")["id"] == "p-flags"  # noqa: SLF001
    finally:
        coordinator.close()


def test_domain_spawn_and_collect_use_the_slot_invocation_number(tmp_path):
    """外层轮号不等于域调用次数时，发车和收账仍指向同一工作区。"""
    run_dir = seed_run(
        tmp_path, plugins=PLUGINS_TWO, state=_state(), resolved=True
    )
    _spawn_ready(run_dir)
    coordinator = coordinator_for(run_dir)
    try:
        coordinator.machine.state.history.append(
            {"from": pm.E_PRIME_REPROFILE, "to": pm.DOMAIN_SERVING}
        )
        spawn_context = handlers.PlanContext(
            coordinator.store,
            phase=pm.DOMAIN_SERVING,
            round_no=4,
            inputs={
                **coordinator._freeze(pm.DOMAIN_SERVING, 1),  # noqa: SLF001
                "domain_state": dm.DOMAIN_SPAWN,
                "slot_invocation_no": 1,
            },
            resolved=RESOLVED,
            params=coordinator.params,
        )
        spawn = handlers.plan_tasks(spawn_context)
        assert [task.kind for task in spawn] == ["domain.spawn"]
        assert spawn[0].params["round_no"] == 1
        assert spawn[0].params["brief"]["brief_id"] == "brief-serving-c0-r1"

        collect_context = handlers.PlanContext(
            coordinator.store,
            phase=pm.DOMAIN_SERVING,
            round_no=4,
            inputs={**spawn_context.inputs, "domain_state": dm.DOMAIN_COLLECT},
            resolved=RESOLVED,
            params=coordinator.params,
        )
        collect = handlers.plan_tasks(collect_context)
        assert [task.kind for task in collect] == ["domain.collect"]
        assert collect[0].params["round_no"] == 1
    finally:
        coordinator.close()



def test_leased_spawn_carries_the_card_grant(tmp_path):
    """发车带卡号坐标：从装配好的 brief 取（hardware.cards 与
    resource_grant 同源——派发面不第二次解析）。"""
    run_dir = seed_run(
        tmp_path,
        plugins=PLUGINS_LEASED_ONLY,
        state=_state(),
        resolved=True,
    )
    _spawn_ready(run_dir)
    coordinator = coordinator_for(run_dir)
    try:
        tasks = handlers.plan_tasks(_planning_context(coordinator))
        assert [task.kind for task in tasks] == ["domain.spawn"]
        params = tasks[0].params
        assert params["grant_cards"] == [4, 5, 6, 7]
        # v1.2④ 多机拓扑 schema：卡面在 nodes[0]（host＝装配机缺省名，不钉值）
        nodes = params["brief"]["resource_grant"]["nodes"]
        assert len(nodes) == 1
        assert isinstance(nodes[0]["host"], str) and nodes[0]["host"]
        assert nodes[0]["cards"] == [4, 5, 6, 7]
    finally:
        coordinator.close()


def test_spawn_assembly_failure_is_a_doomed_task_not_a_crash(tmp_path):
    """装配 fail-closed：基线读数缺＝brief 带 assembly_error 照派——planner
    异常会炸 tick（plan_tasks 裸调无兜底），装配错误随任务行落账、熔断
    三轮带因停车，比进程崩溃诚实。"""
    run_dir = seed_run(
        tmp_path, plugins=PLUGINS_TWO, state=_state(), resolved=True
    )
    # 不摆 baseline/e2e/perf_summary.json：装配缺判定参照系
    coordinator = coordinator_for(run_dir)
    try:
        tasks = handlers.plan_tasks(_planning_context(coordinator))
        assert [task.kind for task in tasks] == ["domain.spawn"]
        brief = tasks[0].params["brief"]
        assert brief.keys() == {"assembly_error"}
        assert "throughput_median" in brief["assembly_error"]
    finally:
        coordinator.close()


def test_spawn_is_attempt_keyed(tmp_path):
    """发车按尝试号键控：本尝试号的成功行在场＝零派发（收账归 COLLECT）；
    旧尝试号的行不挡重发（行键过滤＝freeze 同一份纪律）。"""
    run_dir = seed_run(
        tmp_path,
        plugins=PLUGINS_TWO,
        state=_state(spawn_attempts=2),
        resolved=True,
    )
    _spawn_ready(run_dir)
    coordinator = coordinator_for(run_dir)
    try:
        _seed_task(
            coordinator,
            "domain.spawn",
            {"slot": "serving", "spawn_attempt": 1},
            metrics={"pid": 424242},
        )
        assert [task.kind for task in handlers.plan_tasks(_planning_context(coordinator))] == [
            "domain.spawn"
        ]
        _seed_task(
            coordinator,
            "domain.spawn",
            {"slot": "serving", "spawn_attempt": 2},
            metrics={"pid": 424243},
        )
        assert handlers.plan_tasks(_planning_context(coordinator)) == []
    finally:
        coordinator.close()


def test_collect_repolls_while_still_running(tmp_path):
    """collect 交还 still_running＝有界轮询：下 tick 再派一次（done_with 只认
    成功行，靠 collect_outcome 区分「收完了」与「还在跑」）。"""
    run_dir = seed_run(
        tmp_path, plugins=PLUGINS_TWO, state=_state(domain_state=dm.DOMAIN_COLLECT)
    )
    coordinator = coordinator_for(run_dir)
    try:
        _seed_task(
            coordinator,
            "domain.collect",
            {"slot": "serving", "spawn_attempt": 1},
            metrics={"still_running": True},
        )
        tasks = handlers.plan_tasks(_planning_context(coordinator))
        assert [task.kind for task in tasks] == ["domain.collect"]
        assert tasks[0].params["spawn_attempt"] == 1
    finally:
        coordinator.close()


def test_collect_parks_after_a_delivered_result(tmp_path):
    """收账毕（delivered）＝COLLECT 零派发——迁移归判定层。"""
    run_dir = seed_run(
        tmp_path, plugins=PLUGINS_TWO, state=_state(domain_state=dm.DOMAIN_COLLECT)
    )
    coordinator = coordinator_for(run_dir)
    try:
        _seed_task(
            coordinator,
            "domain.collect",
            {"slot": "serving", "spawn_attempt": 1},
            metrics={"status": "completed", "proposals": 2},
        )
        assert handlers.plan_tasks(_planning_context(coordinator)) == []
    finally:
        coordinator.close()


def test_apply_starts_the_service_with_the_derived_config(tmp_path):
    """APPLY：当前支提案落进派生 resolved、真起服——reuse_running=False
    （在跑的服带的是上一支/基线的配置，查活复用会把旧配置测成本支读数）。"""
    run_dir = seed_run(
        tmp_path,
        plugins=PLUGINS_TWO,
        state=_state(
            domain_state=dm.DOMAIN_APPLY,
            proposal_ids=["p-flags"],
            proposal_kinds={"p-flags": "serving_flags"},
        ),
        resolved=True,
    )
    _result(run_dir)
    coordinator = coordinator_for(run_dir)
    try:
        tasks = handlers.plan_tasks(_planning_context(coordinator))
        assert [task.kind for task in tasks] == ["service.start"]
        params = tasks[0].params
        assert params[dm.APPLY_MARKER] is True
        assert params["domain_proposal_id"] == "p-flags"
        assert params["reuse_running"] is False
        assert "health_timeout_sec" in params
        command = params["resolved"]["serve_command"]
        assert "16384" in command  # 旗标在位替换
        assert "8192" not in command
        assert params["resolved"]["env"] == {"VLLM_USE_V1": "1"}  # 其余键携带
    finally:
        coordinator.close()


def test_apply_waits_for_its_own_start(tmp_path):
    """本支起服在途/已确认＝零派发——迁移归判定层（标记＋提案 id 双键控，
    上一支的起服成功不算这一支的）。"""
    run_dir = seed_run(
        tmp_path,
        plugins=PLUGINS_TWO,
        state=_state(
            domain_state=dm.DOMAIN_APPLY,
            proposal_ids=["p-flags"],
            proposal_kinds={"p-flags": "serving_flags"},
        ),
        resolved=True,
    )
    _result(run_dir)
    coordinator = coordinator_for(run_dir)
    try:
        _seed_task(
            coordinator,
            "service.start",
            {dm.APPLY_MARKER: True, "domain_proposal_id": "p-flags"},
        )
        assert handlers.plan_tasks(_planning_context(coordinator)) == []
    finally:
        coordinator.close()


def test_apply_skips_files_and_unsupported_branches(tmp_path):
    """files 类与落不了派生面的支＝APPLY 零派发（跳支迁移是判定层的账，
    派发面不抢戏）。"""
    run_dir = seed_run(
        tmp_path,
        plugins=PLUGINS_TWO,
        state=_state(
            domain_state=dm.DOMAIN_APPLY,
            proposal_ids=["p-files"],
            proposal_kinds={"p-files": "files"},
        ),
        resolved=True,
    )
    _result(run_dir)
    coordinator = coordinator_for(run_dir)
    try:
        assert handlers.plan_tasks(_planning_context(coordinator)) == []
        # 提案体缺（result.json 隔离——子状态有 id、工作区无提案）同形零派发
        (_workspace(run_dir) / "result.json").unlink()
        _write(
            dm.domain_state_path(run_dir, 1),
            _state(
                domain_state=dm.DOMAIN_APPLY,
                proposal_ids=["p-flags"],
                proposal_kinds={"p-flags": "serving_flags"},
            ),
        )
        assert handlers.plan_tasks(_planning_context(coordinator)) == []
    finally:
        coordinator.close()


def test_measure_counts_rounds_from_the_proposal_scope(tmp_path):
    """MEASURE 计数键＝当前支 tag 的盘面件（round-N/<tag>/e2e/——一轮多支
    共享轮号，context.count 会串支，此处照读 freeze 数好的账）。"""
    run_dir = seed_run(
        tmp_path,
        plugins=PLUGINS_TWO,
        state=_state(
            domain_state=dm.DOMAIN_MEASURE,
            proposal_ids=["p-flags"],
            proposal_kinds={"p-flags": "serving_flags"},
        ),
        resolved=True,
    )
    _write(_workspace(run_dir) / "handoff_brief.json", _brief())
    measure = run_dir / "round-1" / "p-flags" / "e2e"
    coordinator = coordinator_for(run_dir)
    try:
        # 0/3 轮 → 首轮 perf（repeat=1、tag 键控、resolved 同口径）
        tasks = handlers.plan_tasks(_planning_context(coordinator))
        assert [task.kind for task in tasks] == ["bench.perf"]
        assert tasks[0].params["repeat"] == 1
        assert tasks[0].params["measure_tag"] == "p-flags"
        assert tasks[0].params["scope"] == 1
        assert tasks[0].params["resolved"] == RESOLVED
        # 2/3 轮 → 第三轮 perf
        for round_no in (1, 2):
            _write(measure / "perf" / f"r{round_no}.json", {"x": round_no})
        tasks = handlers.plan_tasks(_planning_context(coordinator))
        assert [task.kind for task in tasks] == ["bench.perf"]
        assert tasks[0].params["repeat"] == 3
        # 3/3 轮＋无汇总 → aggregate
        _write(measure / "perf" / "r3.json", {"x": 3})
        tasks = handlers.plan_tasks(_planning_context(coordinator))
        assert [task.kind for task in tasks] == ["bench.aggregate"]
        assert tasks[0].params == {"scope": 1, "measure_tag": "p-flags"}
        # 汇总落盘＋golden 不要求 → 测量链收尾（判定归判定层）
        _write(
            measure / "perf_summary.json",
            {"throughput_median": 4200.0, "noise_band_pct": 0.8, "latency": {}},
        )
        _seed_task(
            coordinator, "bench.aggregate", {"scope": 1, "measure_tag": "p-flags"}
        )
        assert handlers.plan_tasks(_planning_context(coordinator)) == []
    finally:
        coordinator.close()


def test_measure_runs_the_golden_chain_when_required(tmp_path):
    """golden 链（golden_required＝brief 协议 ∧ run 级 dataset）：perf 齐＋
    aggregate 齐 → bench.golden（DOMAIN_GOLDEN_ROUNDS=1）；golden 采样落盘 →
    report.golden_compare（scope 按支 tag、基线清单从盘上推算）。"""
    run_dir = seed_run(
        tmp_path,
        plugins=PLUGINS_TWO,
        state=_state(
            domain_state=dm.DOMAIN_MEASURE,
            proposal_ids=["p-flags"],
            proposal_kinds={"p-flags": "serving_flags"},
        ),
        resolved=True,
    )
    _write(_workspace(run_dir) / "handoff_brief.json", _brief(golden_check=True))
    measure = run_dir / "round-1" / "p-flags" / "e2e"
    for round_no in (1, 2, 3):
        _write(measure / "perf" / f"r{round_no}.json", {"x": round_no})
    _write(
        measure / "perf_summary.json",
        {"throughput_median": 4200.0, "noise_band_pct": 0.8, "latency": {}},
    )
    _write(run_dir / "baseline" / "e2e" / "accuracy" / "golden.json", {})
    coordinator = coordinator_for(
        run_dir, extra_params={"custom_dataset_path": "/data/golden.json"}
    )
    try:
        _seed_task(
            coordinator, "bench.aggregate", {"scope": 1, "measure_tag": "p-flags"}
        )
        tasks = handlers.plan_tasks(_planning_context(coordinator))
        assert [task.kind for task in tasks] == ["bench.golden"]
        assert tasks[0].params["custom_dataset_path"] == "/data/golden.json"
        assert tasks[0].params["repeat"] == 1
        # golden 采样落盘 → 比对（基线/优化侧清单都从盘上推算）
        _write(measure / "accuracy" / "golden.r1.json", {})
        tasks = handlers.plan_tasks(_planning_context(coordinator))
        assert [task.kind for task in tasks] == ["report.golden_compare"]
        params = tasks[0].params
        assert params["scope"] == "round-1/p-flags"
        assert params["baseline"] == [
            str(run_dir / "baseline" / "e2e" / "accuracy" / "golden.json")
        ]
        assert params["optimized"] == [
            str(run_dir / "round-1" / "p-flags" / "e2e" / "accuracy"
                / "golden.r1.json")
        ]
    finally:
        coordinator.close()


def test_adjudicate_restores_the_adopted_configuration(tmp_path):
    """ADJUDICATE 复原门：serve 停在非采纳面（最后一支≠best keeper）→ 起
    服回采纳支的派生 resolved（RESTORE_MARKER 键控、不复用旧服）——不复原
    就收口，下一相位起跑量的是上一支的配置。"""
    run_dir = seed_run(
        tmp_path,
        plugins=PLUGINS_TWO,
        state=_state(
            domain_state=dm.DOMAIN_ADJUDICATE,
            proposal_ids=["p-flags", "p-env"],
            proposal_kinds={"p-flags": "serving_flags", "p-env": "serving_flags"},
            proposal_cursor=1,
            verdict_rows=[
                dict(KEEP_ROW),
                {
                    "proposal_id": "p-env",
                    "kind": "serving_flags",
                    "measured_delta_pct": -1.0,
                    "outcome": "reject",
                    "reason": "within_noise_band",
                },
            ],
            last_started_proposal_id="p-env",
        ),
        resolved=True,
    )
    workspace = _workspace(run_dir)
    _write(
        workspace / "proposals" / "p-flags.json",
        _proposal_artifact(
            "p-flags",
            kind="serving_flags",
            priority=1,
            change={
                "serving_flags": {"max-num-batched-tokens": "16384"},
                "env": {},
                "files": [],
            },
        ),
    )
    _write(
        workspace / "proposals" / "p-env.json",
        _proposal_artifact(
            "p-env",
            kind="serving_flags",
            priority=2,
            change={
                "serving_flags": {"enable-prefix-caching": False},
                "env": {},
                "files": [],
            },
        ),
    )
    _write(
        workspace / "result.json",
        {
            "schema_version": "1.3",
            "status": "completed",
            "proposals": ["proposals/p-flags.json", "proposals/p-env.json"],
        },
    )
    coordinator = coordinator_for(run_dir)
    try:
        tasks = handlers.plan_tasks(_planning_context(coordinator))
        assert [task.kind for task in tasks] == ["service.start"]
        params = tasks[0].params
        assert params[dm.RESTORE_MARKER] is True
        assert params["reuse_running"] is False
        assert "16384" in params["resolved"]["serve_command"]  # 采纳支的配置
        # 复原确认后零派发（相位出口归谓词）
        _seed_task(coordinator, "service.start", {dm.RESTORE_MARKER: True})
        assert handlers.plan_tasks(_planning_context(coordinator)) == []
    finally:
        coordinator.close()


def test_control_and_unknown_states_plan_nothing(tmp_path):
    """CONTROL（与未知形态）零派发——相位出口是谓词的戏。"""
    run_dir = seed_run(
        tmp_path,
        plugins=PLUGINS_TWO,
        state=_state(domain_state=dm.DOMAIN_CONTROL),
    )
    coordinator = coordinator_for(run_dir)
    try:
        assert handlers.plan_tasks(_planning_context(coordinator)) == []
    finally:
        coordinator.close()


# ------------------------------------------------- 相位出口（谓词接线）


def test_domain_phase_exits_only_from_control(tmp_path):
    """子状态未到 CONTROL 恒 None（域轮推进中——「派什么」归子状态机的派
    发表，相位层不越权）；到 CONTROL 才走四动映射（switch_domain＝链内
    下一域前向不回跳）。"""
    run_dir = seed_run(
        tmp_path,
        plugins=PLUGINS_TWO,
        state=_state(
            domain_state=dm.DOMAIN_MEASURE,
            proposal_ids=["p-flags"],
            proposal_kinds={"p-flags": "serving_flags"},
        ),
    )
    coordinator = coordinator_for(run_dir)
    try:
        assert decide_next_phase(coordinator._freeze(pm.DOMAIN_SERVING, 1)) is None  # noqa: SLF001
        # CONTROL＋链推进终局（round_outcome=delivered）＋链内还有下一域
        # → DOMAIN_QUANT（四动脊柱自判：五裁①，迁移原因单源映射 outcome）
        coordinator.machine.state.history.append(
            {"from": pm.E_PRIME_REPROFILE, "to": pm.DOMAIN_SERVING}
        )
        _write(
            dm.domain_state_path(run_dir, 1),
            _state(
                domain_state=dm.DOMAIN_CONTROL,
                round_outcome="delivered",
            ),
        )
        decision = decide_next_phase(coordinator._freeze(pm.DOMAIN_SERVING, 1))  # noqa: SLF001
        assert decision is not None
        assert decision.target == pm.DOMAIN_QUANT
        assert decision.reason == pm.ExitReason.SWITCH_DOMAIN
    finally:
        coordinator.close()


def test_domain_phase_skipped_slot_has_no_control_exit(tmp_path):
    """登记表时代：跳过的域槽位没有注册条目＝域相位对它不存在——CONTROL
    子态的冻结输入照读，但 routing 键不注入、无域可接，谓词按无域形态 None
    （改盘改行为的运行期面已随文件注册退役，登记表随代码版本走）。"""
    run_dir = seed_run(
        tmp_path,
        state=_state(domain_state=dm.DOMAIN_CONTROL),
    )
    coordinator = coordinator_for(
        run_dir, extra_params={"skip_domains": ("serving",)}
    )
    try:
        decision = decide_next_phase(coordinator._freeze(pm.DOMAIN_SERVING, 1))  # noqa: SLF001
        # 无域可接（跳过）＝CONTROL 三闸兜底收口，不停车不接手
        assert decision is not None
        assert decision.target == pm.CLOSE
    finally:
        coordinator.close()


def _push_entry(coordinator: Coordinator, to: str, *, macro_cycle: int = 0) -> None:
    """入：目标相位名、该条迁移所属宏周期。出：无——向 history 直接追加一条
    「跨外层进某槧位」记录（绕过 advance 的合法性校验，纯粹摆史表给
    history 回溯函数读；本文件钉的是回溯逻辑本身，不是迁移表合法性）。
    """
    coordinator.machine.state.history.append(
        {"from": "G_PLAN", "to": to, "macro_cycle": macro_cycle}
    )


def test_own_prior_result_is_same_slot_latest_and_unchecked(tmp_path):
    """``Coordinator._own_prior_result`` 回溯单源（history 替代按轮号跨树
    比较）：五面——同槧位只认自己（跨槧位不递入——单消费者铁律）；最新
    同槧位调用胜出（一跳语义，不向更早调用回捞）；相对指针锚该次调用的
    工作区、绝对指针原样直通（锚定责任在 handlers 侧）；无私载/非串指针
    /无更早调用＝None（容错读，合法形态）。
    """
    from msagent.tuner_orchestrator.domains.brief import domain_round_dir

    run_dir = tmp_path / "tuner-demo"
    coordinator = coordinator_for(run_dir)
    try:
        serving_c0_r1 = domain_round_dir(run_dir, "serving", 0, 1)
        serving_c1_r2 = domain_round_dir(run_dir, "serving", 1, 2)
        quant_c1_r1 = domain_round_dir(run_dir, "quant", 1, 1)
        absolute_pointer = str(tmp_path / "elsewhere" / "_state.json")
        _write(serving_c0_r1 / "result.json", {"private_state": "evidence/_state.json"})
        _write(serving_c1_r2 / "result.json", {"private_state": absolute_pointer})
        _write(quant_c1_r1 / "result.json", {"private_state": "evidence/quant-state.json"})

        # 调起序列：serving 第 1 次（c0-r1）→ serving 第 2 次（c1-r2，reloop
        # 重入，各槧位名独立计数——quant 的调起不影响 serving 的计数）→
        # quant 第 1 次（c1-r1）→「本次」即将发生的第 3 次 serving 调用
        _push_entry(coordinator, pm.DOMAIN_SERVING, macro_cycle=0)
        _push_entry(coordinator, pm.DOMAIN_SERVING, macro_cycle=1)
        _push_entry(coordinator, pm.DOMAIN_QUANT, macro_cycle=1)
        _push_entry(coordinator, pm.DOMAIN_SERVING, macro_cycle=1)  # 「本次」

        # 最新同槧位调用胜出：serving 的上一次是 c1-r2（绝对指针原样直通）
        own = coordinator._own_prior_result("serving")  # noqa: SLF001
        assert own is not None
        workspace, result = own
        assert workspace == str(serving_c1_r2)
        assert result["private_state"] == absolute_pointer

        # 单消费者铁律：quant 只认 quant 自己的最近一次（第 1 次，c1-r1），
        # 不越界读 serving；quant 的独立计数不受 serving 调起次数干扰
        own_quant = coordinator._own_prior_result("quant")  # noqa: SLF001
        assert own_quant is not None
        assert own_quant[0] == str(quant_c1_r1)

        # 无更早调用＝None（hyperparam 从未被调起过）
        assert coordinator._own_prior_result("hyperparam") is None  # noqa: SLF001
        # 截掉 history 只留 serving 自己最早那条——没有「更早的一次」可回看
        coordinator.machine.state.history = coordinator.machine.state.history[:1]
        assert coordinator._own_prior_result("serving") is None  # noqa: SLF001
    finally:
        coordinator.close()


def test_anchor_prior_private_state_covers_all_five_forms(tmp_path):
    """``handlers._anchor_prior_private_state``：相对指针锚该次调用的工作区，
    绝对指针原样直通，非串指针/缺席键/无上一次调用＝None（容错读，不拦
    终审）。
    """
    from msagent.tuner_orchestrator.domains.brief import domain_round_dir

    run_dir = tmp_path / "tuner-demo"
    prior_workspace = domain_round_dir(run_dir, "serving", 0, 1)
    absolute_pointer = str(tmp_path / "elsewhere" / "_state.json")

    cases = [
        (
            {"private_state": "evidence/_state.json"},
            str(prior_workspace),
            str(prior_workspace / "evidence" / "_state.json"),
        ),
        ({"private_state": absolute_pointer}, str(prior_workspace), absolute_pointer),
        ({"private_state": 7}, str(prior_workspace), None),  # 非串指针
        ({}, str(prior_workspace), None),  # 缺私载键
        (None, None, None),  # 无上一次调用
    ]
    for prior_own, workspace, expected in cases:
        assert (
            handlers._anchor_prior_private_state(prior_own, workspace)  # noqa: SLF001
            == expected
        ), (prior_own, workspace, expected)


def test_first_domain_after_kernel_reads_the_kernel_best_proposal(tmp_path):
    """b11 的靶面：KERNEL 退出到首个域槧位时，域读得到 KERNEL 刚产出的
    Best 提案——跨槧位类型续链（KERNEL 与域各自独立计数，不再按轮号跨树
    比较）单源于 ``Coordinator._prior_slot_artifacts``。
    """
    from msagent.tuner_orchestrator.domains import kernel_slot as kslot
    from msagent.tuner_orchestrator.domains.brief import kernel_round_dir

    run_dir = tmp_path / "tuner-demo"
    workspace = kernel_round_dir(run_dir, 0, 1)
    workspace.mkdir(parents=True)
    (workspace / "kernel_brief.json").write_text(
        json.dumps({"brief_id": "brief-kernel-c0-r1"}), encoding="utf-8"
    )
    proposals_dir = workspace / "proposals"
    proposals_dir.mkdir()
    (proposals_dir / "kernel-best-config-snapshot.json").write_text(
        json.dumps({"id": "kernel-best-config-snapshot", "kind": "config_snapshot"}),
        encoding="utf-8",
    )
    (workspace / kslot.KERNEL_RESULT_NAME).write_text(
        json.dumps(
            {"proposals": ["proposals/kernel-best-config-snapshot.json"]}
        ),
        encoding="utf-8",
    )

    coordinator = coordinator_for(run_dir)
    try:
        # KERNEL 第 1 次调用（唯一的「跨外层进 KERNEL」记录）→「本次」即将
        # 发生的 serving 首入
        _push_entry(coordinator, pm.E_PRIME_REPROFILE, macro_cycle=0)
        coordinator.machine.state.history[-1]["from"] = pm.PROFILE  # 真实首入边
        _push_entry(coordinator, pm.DOMAIN_SERVING, macro_cycle=0)  # 「本次」

        artifacts, result_path = coordinator._prior_slot_artifacts("serving")  # noqa: SLF001
        assert result_path == str(workspace / kslot.KERNEL_RESULT_NAME)
        assert artifacts == (
            str(proposals_dir / "kernel-best-config-snapshot.json"),
        )

        _write(
            dm.domain_state_path(run_dir, 1),
            _state(slot="serving", macro_cycle=0),
        )
        extras = coordinator._domain_runtime_extras(pm.DOMAIN_SERVING, 1)  # noqa: SLF001
        assert extras["prior_slot_result_path"] == result_path
        assert extras["prior_slot_artifacts"] == list(artifacts)
        assert extras["slot_invocation_no"] == 1  # serving 自己的第 1 次
    finally:
        coordinator.close()

