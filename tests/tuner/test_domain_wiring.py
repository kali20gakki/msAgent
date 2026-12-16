"""域相位接入协调器的接线测试。

domain_machine 与 brief/verify 各自模块绿不代表脊柱会用它们。本文件钉
「接上之后」的那条链：

* **路由与起笔**——冻结注入注册面三键、注册件缺席零注入（老 run 退化
  形）；域轮初始子状态从让渡起步（分型退役后所有 agent 均为租借型），
  注册面失活不起笔（停车的戏不抢）；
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

from tuner.coordinator import Coordinator
from tuner.executors.base import ExecutorDeps
from tuner.phases import domain_machine as dm
from tuner.phases import handlers
from tuner.phases import model as pm
from tuner.phases import predicates
from tuner.phases.predicates import decide_next_phase
from tuner.state.store import StateStore

from domain_test_support import FakeService


@pytest.fixture(autouse=True)
def _clean_builtin_table():
    """登记表补丁隔离：每个用例毕还原 seed_run 打进 BUILTIN_AGENTS 的条目，
    防探针条目（hyperparam 等）泄进其他用例的登记面。"""
    yield
    _restore_builtin_table()

# ------------------------------------------------- 夹具常量（盘面形态）

# 探针登记条目：挂在链上开放的非 kernel 槽位（SLOT_CHAIN_ORDER＝
# kernel→hyperparam；seed_run 把它打进进程内登记表、替换 hyperparam 槽的
# 内置 OptiX 条目）。serving/quant 仍在槽位词表内但链位未开——挂上去永
# 不被派发；所有 agent 均为租借型（分型退役）。
PLUGINS_PROBE = {
    "hyperparam": {
        "entry": "hyperparam-probe",
        "invocation": ["python", "-m", "hyperparam_probe", "--brief", "{brief}"],
    },
}

# 让渡序列腿（YIELD 先行）用的同款探针——分型退役后与 PLUGINS_PROBE 是
# 同一条目，名单独名字以示用例族（让渡序列腿 vs 一般腿）。
PLUGINS_LEASED_PROBE = {"hyperparam": dict(PLUGINS_PROBE["hyperparam"])}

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
    """出：state/domain-r1.json 的底样（SPAWN 起笔形）。

    缺省 ``slot``＝hyperparam（链上开放的非 kernel 槽位——11-19 收归后
    链序 kernel→hyperparam，域相位用例的 phase 与 state 槽位须同一词表
    层级）；不落链的槽位（serving/quant）只在链位回开的形态下才显式改挂。
    """
    base = {
        "domain_state": dm.DOMAIN_SPAWN,
        "slot": "hyperparam",
        "macro_cycle": 0,
        "spawn_attempts": 1,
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
    本族夹具的语义＝「已接入这些 agent」；按槽位合流，同槽位即替换内置
    条目（如 hyperparam 槽的 OptiX）、内置无此槽位则增补；None＝只用
    登记表自带条目。进程内补丁随模块还原（测试隔离面）。
    """
    from tuner.domains import registry as dreg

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
    from tuner.domains import registry as dreg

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
    coordinator: Coordinator, *, phase: str = pm.DOMAIN_HYPERPARAM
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
            "phase": pm.DOMAIN_HYPERPARAM,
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


def _workspace(run_dir: Path, *, slot: str = "hyperparam") -> Path:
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
            # 11-25 量化前置：链首是 quant——首个未访即它
            "domain_next_phase": pm.DOMAIN_QUANT,
        }
        registry, errors = coordinator._domain_registry()  # noqa: SLF001
        assert not errors
        assert registry.entry_for("kernel") is not None
    finally:
        coordinator.close()


def test_routing_keys_name_the_first_unvisited_domain(tmp_path):
    """链序缺省调：11-25 量化前置后链序 quant→kernel→hyperparam——首未访＝
    quant；quant 已访→kernel；kernel 已访→hyperparam；全访→None（本宏周期链尽）。"""
    run_dir = seed_run(tmp_path, plugins=PLUGINS_PROBE)
    coordinator = coordinator_for(run_dir)
    try:
        keys = coordinator._domain_routing_keys()  # noqa: SLF001
        assert keys == {
            "domain_registry_active": True,
            "domain_registry_errors": [],
            "domain_next_phase": pm.DOMAIN_QUANT,
        }
        coordinator.machine.state.history.extend(
            [{"from": pm.PROFILE, "to": pm.DOMAIN_QUANT}]
        )
        assert (
            coordinator._domain_routing_keys()["domain_next_phase"]  # noqa: SLF001
            == pm.DOMAIN_KERNEL
        )
        coordinator.machine.state.history.append(
            {"from": pm.DOMAIN_QUANT, "to": pm.DOMAIN_KERNEL}
        )
        assert (
            coordinator._domain_routing_keys()["domain_next_phase"]  # noqa: SLF001
            == pm.DOMAIN_HYPERPARAM
        )
        # hyperparam 也访过后＝本宏周期无下一域，next 键为 None
        coordinator.machine.state.history.append(
            {"from": pm.DOMAIN_KERNEL, "to": pm.DOMAIN_HYPERPARAM}
        )
        assert (
            coordinator._domain_routing_keys()["domain_next_phase"] is None  # noqa: SLF001
        )
    finally:
        coordinator.close()


def test_visited_slots_stop_at_the_macro_cycle_boundary(tmp_path):
    """宏周期边界＝「域相位 → DOMAIN_KERNEL」的 reloop 边——上一周期的访位
    不顶账（``_domain_visited_slots`` 倒查：reloop 边上先收 kernel 的访位
    再断，更早的边属上一周期，一概不收）。"""
    run_dir = seed_run(tmp_path, plugins=PLUGINS_PROBE)
    coordinator = coordinator_for(run_dir)
    try:
        coordinator.machine.state.history.extend(
            [
                {"from": pm.DOMAIN_KERNEL, "to": pm.DOMAIN_HYPERPARAM},
                {"from": pm.DOMAIN_HYPERPARAM, "to": pm.DOMAIN_KERNEL, "reason": pm.ExitReason.RELOOP_SELF},
            ]
        )
        # 上一周期的 hyperparam 不算本周期访位；kernel 的访位落在 reloop 边上
        # （它既是周期边界、也是 kernel 的进槽边——先收槽位再断边界），
        # 本周期已访只剩 kernel，下一个该走的是 hyperparam
        assert coordinator._domain_visited_slots() == {"kernel"}  # noqa: SLF001
        # 量化前置后链首是 quant：新宏周期重画像前，链首的未访域是 quant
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
    run_dir = seed_run(tmp_path, plugins=PLUGINS_LEASED_PROBE)
    coordinator = coordinator_for(run_dir)
    try:
        coordinator._ensure_domain_state(1, pm.DOMAIN_HYPERPARAM)  # noqa: SLF001
        state = _read_state(run_dir)
        assert state["domain_state"] == dm.DOMAIN_YIELD
        assert state["slot"] == "hyperparam"
        assert state["spawn_attempts"] == 1
    finally:
        coordinator.close()


def test_ensure_state_starts_without_explicit_form_at_yield(tmp_path):
    """分型退役后，即使旧状态字典缺形态键也从让渡起步。"""
    run_dir = seed_run(tmp_path, plugins=PLUGINS_PROBE)
    coordinator = coordinator_for(run_dir)
    try:
        coordinator._ensure_domain_state(1, pm.DOMAIN_HYPERPARAM)  # noqa: SLF001
        state = _read_state(run_dir)
        assert state["domain_state"] == dm.DOMAIN_YIELD
    finally:
        coordinator.close()


def test_ensure_state_is_idempotent(tmp_path):
    """文件在场即跳过——推进到一半的域轮不被起笔覆盖。"""
    run_dir = seed_run(
        tmp_path,
        plugins=PLUGINS_PROBE,
        state=_state(domain_state=dm.DOMAIN_COLLECT, spawn_attempts=2),
    )
    coordinator = coordinator_for(run_dir)
    try:
        coordinator._ensure_domain_state(1, pm.DOMAIN_HYPERPARAM)  # noqa: SLF001
        state = _read_state(run_dir)
        assert state["domain_state"] == dm.DOMAIN_COLLECT
        assert state["spawn_attempts"] == 2
    finally:
        coordinator.close()


def test_ensure_state_uses_builtin_registry_by_default(tmp_path):
    """缺省注册表仍含内置 hyperparam（OptiX 条目），进域时须起笔。"""
    run_dir = seed_run(tmp_path)
    coordinator = coordinator_for(run_dir)
    try:
        coordinator._ensure_domain_state(1, pm.DOMAIN_HYPERPARAM)  # noqa: SLF001
        assert _read_state(run_dir)["domain_state"] == dm.DOMAIN_YIELD
    finally:
        coordinator.close()


def test_ensure_state_writes_nothing_for_a_fully_skipped_run(tmp_path):
    """全跳过（--skip-domains 指定全部可跳域——kernel 不可跳是 CLI 核验的
    src 不变式，serving 槽位链位未开但仍是登记表键）＝域相位不存在——
    起笔不落，spawn/谓词全部按无域形态走（行为与「未接入」一致）。"""
    run_dir = seed_run(tmp_path)
    coordinator = coordinator_for(
        run_dir, extra_params={"skip_domains": ("serving", "hyperparam")}
    )
    try:
        coordinator._ensure_domain_state(1, pm.DOMAIN_HYPERPARAM)  # noqa: SLF001
        assert not dm.domain_state_path(run_dir, 1).is_file()
    finally:
        coordinator.close()


def test_ensure_state_writes_nothing_for_an_unregistered_slot(tmp_path):
    """相位槽位未注册（登记表里只剩 kernel/serving——serving 槽位链位未开
    只作对照，hyperparam 相位的槽位无条目）＝结构性异常，不落笔——同
    「起笔不抢停车」纪律。"""
    run_dir = seed_run(tmp_path)
    from tuner.domains import registry as dreg

    builtin_hyperparam = dreg.BUILTIN_AGENTS.pop("hyperparam")
    try:
        coordinator = coordinator_for(run_dir)
        try:
            coordinator._ensure_domain_state(1, pm.DOMAIN_HYPERPARAM)  # noqa: SLF001
            assert not dm.domain_state_path(run_dir, 1).is_file()
        finally:
            coordinator.close()
    finally:
        dreg.BUILTIN_AGENTS["hyperparam"] = builtin_hyperparam


# ------------------------------------------------- 迁移与记账（真实冻结路径）


def test_yield_advances_to_spawn_once_stopped(tmp_path):
    """让渡毕（stop 行成功）→ SPAWN；迁移落 domain_decision 事件可离线复算。"""
    run_dir = seed_run(
        tmp_path,
        plugins=PLUGINS_LEASED_PROBE,
        state=_state(domain_state=dm.DOMAIN_YIELD),
    )
    coordinator = coordinator_for(run_dir)
    try:
        _seed_task(coordinator, "service.stop", {"timeout_sec": 30})
        coordinator._advance_domain_state(1, pm.DOMAIN_HYPERPARAM)  # noqa: SLF001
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
        plugins=PLUGINS_LEASED_PROBE,
        state=_state(domain_state=dm.DOMAIN_YIELD),
    )
    coordinator = coordinator_for(run_dir)
    try:
        coordinator._advance_domain_state(1, pm.DOMAIN_HYPERPARAM)  # noqa: SLF001
        assert _read_state(run_dir)["domain_state"] == dm.DOMAIN_YIELD
        assert coordinator.store.events(event_type="domain_decision") == []
    finally:
        coordinator.close()


def test_collect_expired_retries_once_bumping_the_attempt(tmp_path):
    """租约到期＝进程纪律内重试一次：spawn_attempts 翻号（freeze 的行键面
    随之切档——旧尝试的 collect 行整体不可见，回弹坑由行键过滤堵住）。"""
    run_dir = seed_run(
        tmp_path,
        plugins=PLUGINS_PROBE,
        state=_state(domain_state=dm.DOMAIN_COLLECT),
    )
    coordinator = coordinator_for(run_dir)
    try:
        _seed_task(
            coordinator,
            "domain.collect",
            {"slot": "hyperparam", "spawn_attempt": 1},
            task_state="failed",
            metrics={"lease_expired": True},
        )
        coordinator._advance_domain_state(1, pm.DOMAIN_HYPERPARAM)  # noqa: SLF001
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
        plugins=PLUGINS_PROBE,
        state=_state(domain_state=dm.DOMAIN_COLLECT, spawn_attempts=2),
    )
    coordinator = coordinator_for(run_dir)
    try:
        _seed_task(
            coordinator,
            "domain.collect",
            {"slot": "hyperparam", "spawn_attempt": 2},
            task_state="failed",
            metrics={"lease_expired": True},
        )
        coordinator._advance_domain_state(1, pm.DOMAIN_HYPERPARAM)  # noqa: SLF001
        state = _read_state(run_dir)
        assert state["domain_state"] == dm.DOMAIN_CONTROL
        assert state["round_outcome"] == "failed"
        payload = coordinator.store.events(event_type="domain_decision")[-1][
            "payload"
        ]
        assert payload["reason"] == dm.DomainReason.ROUND_FAILED
        assert payload["result_absorbed"] == ["collect_metrics_fallback"]
    finally:
        coordinator.close()


# ------------------------------------------------- 派发面（每子状态派什么）


def test_yield_plans_the_stop(tmp_path):
    """YIELD：确认停毕才发车——先把停服任务派出去。"""
    run_dir = seed_run(
        tmp_path,
        plugins=PLUGINS_LEASED_PROBE,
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
        plugins=PLUGINS_LEASED_PROBE,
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
        tmp_path, plugins=PLUGINS_PROBE, state=_state(), resolved=True
    )
    _spawn_ready(run_dir)
    coordinator = coordinator_for(run_dir)
    try:
        tasks = handlers.plan_tasks(_planning_context(coordinator))
        assert [task.kind for task in tasks] == ["domain.spawn"]
        params = tasks[0].params
        assert params["slot"] == "hyperparam"
        assert params["invocation"] == PLUGINS_PROBE["hyperparam"]["invocation"]
        assert params["lease_window_s"] is None  # 无预算面＝按上限整租
        assert params["min_run_window_s"] == 3600
        assert params["spawn_attempt"] == 1
        assert params["brief"]["brief_id"] == "brief-hyperparam-c0-r1"
        assert "assembly_error" not in params["brief"]
        # brief 里两个墙钟键保留、值为 null
        assert params["brief"]["resource_grant"]["lease_window_s"] is None
        assert params["brief"]["process"]["deadline_wall_clock_s"] is None
        assert params["grant_cards"] == [4, 5, 6, 7]  # 租借凭证恒在场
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
        plugins=PLUGINS_PROBE,
        state=_state(
            domain_state=dm.DOMAIN_CONTROL, round_outcome="spawn_busy_refused"
        ),
        resolved=True,
    )
    coordinator = coordinator_for(run_dir)
    try:
        coordinator.machine.state.phase = pm.BLOCKED
        coordinator.machine.state.blocked_from = pm.DOMAIN_HYPERPARAM
        coordinator.machine.state.blocked_reason = "BLOCKED_ENV"

        coordinator.unblock(detail="卡已释放")

        assert coordinator.machine.phase == pm.DOMAIN_HYPERPARAM
        state = _read_state(run_dir)
        assert state["domain_state"] == dm.DOMAIN_YIELD
        assert "round_outcome" not in state, "现场类 outcome 没被清掉＝下一拍原地再 BLOCKED"
        rearmed = [
            e for e in coordinator.store.events() if e["type"] == "domain_round_rearmed"
        ]
        assert len(rearmed) == 1 and rearmed[0]["payload"]["slot"] == "hyperparam"

        # 真的能再发车：YIELD 的派发面回来了（而不是零派发停在 CONTROL）
        tasks = handlers.plan_tasks(_planning_context(coordinator))
        assert [t.kind for t in tasks] == ["service.stop"]
    finally:
        coordinator.close()


def test_unblock_does_not_wipe_a_real_round_verdict(tmp_path):
    """负向腿：非现场类终局是本轮工作的真实结论，unblock 不得洗掉它。"""
    run_dir = seed_run(
        tmp_path,
        plugins=PLUGINS_PROBE,
        state=_state(domain_state=dm.DOMAIN_CONTROL, round_outcome="delivered"),
        resolved=True,
    )
    coordinator = coordinator_for(run_dir)
    try:
        coordinator.machine.state.phase = pm.BLOCKED
        coordinator.machine.state.blocked_from = pm.DOMAIN_HYPERPARAM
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
    state = _state()
    run_dir = seed_run(tmp_path, plugins=PLUGINS_PROBE, state=state, resolved=True)
    _write(dm.domain_state_path(run_dir, 4), state)
    frozen = dm.freeze_domain_inputs(
        run_dir,
        phase=pm.DOMAIN_HYPERPARAM,
        round_no=4,
        extra={"slot_invocation_no": 1},
    )
    # 11-19 收归后冻结面不再读工作区 brief（测量在 agent 单元内）；本钉
    # 转为锚定「判定面按盘上状态文件取数」：外层第 4 轮读 domain-r4.json
    # （不是 r1），槽位/调用号随 extras 透传
    assert frozen["slot"] == "hyperparam"
    assert frozen["round_no"] == 4
    assert frozen["slot_invocation_no"] == 1


def test_domain_result_reads_slot_workspace_when_outer_round_differs(tmp_path):
    """域结果与提案的读侧须与发车、收账使用相同的槽位调用次数。"""
    run_dir = seed_run(tmp_path, plugins=PLUGINS_PROBE, state=_state(), resolved=True)
    coordinator = coordinator_for(run_dir)
    try:
        coordinator.machine.state.history.append(
            {"from": pm.DOMAIN_KERNEL, "to": pm.DOMAIN_HYPERPARAM}
        )
        state = {"slot": "hyperparam", "macro_cycle": 0}
        workspace = run_dir / "domains" / "hyperparam" / "c0-r1"
        _write(workspace / "result.json", {"status": "completed", "proposals": []})
        assert coordinator._read_domain_result(state, 4) == {  # noqa: SLF001
            "status": "completed", "proposals": []
        }
    finally:
        coordinator.close()


def test_domain_spawn_and_collect_use_the_slot_invocation_number(tmp_path):
    """外层轮号不等于域调用次数时，发车和收账仍指向同一工作区。"""
    run_dir = seed_run(
        tmp_path, plugins=PLUGINS_PROBE, state=_state(), resolved=True
    )
    _spawn_ready(run_dir)
    coordinator = coordinator_for(run_dir)
    try:
        coordinator.machine.state.history.append(
            {"from": pm.DOMAIN_KERNEL, "to": pm.DOMAIN_HYPERPARAM}
        )
        spawn_context = handlers.PlanContext(
            coordinator.store,
            phase=pm.DOMAIN_HYPERPARAM,
            round_no=4,
            inputs={
                **coordinator._freeze(pm.DOMAIN_HYPERPARAM, 1),  # noqa: SLF001
                "domain_state": dm.DOMAIN_SPAWN,
                "slot_invocation_no": 1,
            },
            resolved=RESOLVED,
            params=coordinator.params,
        )
        spawn = handlers.plan_tasks(spawn_context)
        assert [task.kind for task in spawn] == ["domain.spawn"]
        assert spawn[0].params["round_no"] == 1
        assert spawn[0].params["brief"]["brief_id"] == "brief-hyperparam-c0-r1"

        collect_context = handlers.PlanContext(
            coordinator.store,
            phase=pm.DOMAIN_HYPERPARAM,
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
        plugins=PLUGINS_LEASED_PROBE,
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
        tmp_path, plugins=PLUGINS_PROBE, state=_state(), resolved=True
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
        plugins=PLUGINS_PROBE,
        state=_state(spawn_attempts=2),
        resolved=True,
    )
    _spawn_ready(run_dir)
    coordinator = coordinator_for(run_dir)
    try:
        _seed_task(
            coordinator,
            "domain.spawn",
            {"slot": "hyperparam", "spawn_attempt": 1},
            metrics={"pid": 424242},
        )
        assert [task.kind for task in handlers.plan_tasks(_planning_context(coordinator))] == [
            "domain.spawn"
        ]
        _seed_task(
            coordinator,
            "domain.spawn",
            {"slot": "hyperparam", "spawn_attempt": 2},
            metrics={"pid": 424243},
        )
        assert handlers.plan_tasks(_planning_context(coordinator)) == []
    finally:
        coordinator.close()


def test_collect_repolls_while_still_running(tmp_path):
    """collect 交还 still_running＝有界轮询：下 tick 再派一次（done_with 只认
    成功行，靠 collect_outcome 区分「收完了」与「还在跑」）。"""
    run_dir = seed_run(
        tmp_path, plugins=PLUGINS_PROBE, state=_state(domain_state=dm.DOMAIN_COLLECT)
    )
    coordinator = coordinator_for(run_dir)
    try:
        _seed_task(
            coordinator,
            "domain.collect",
            {"slot": "hyperparam", "spawn_attempt": 1},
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
        tmp_path, plugins=PLUGINS_PROBE, state=_state(domain_state=dm.DOMAIN_COLLECT)
    )
    coordinator = coordinator_for(run_dir)
    try:
        _seed_task(
            coordinator,
            "domain.collect",
            {"slot": "hyperparam", "spawn_attempt": 1},
            metrics={"status": "completed", "proposals": 2},
        )
        assert handlers.plan_tasks(_planning_context(coordinator)) == []
    finally:
        coordinator.close()


def test_control_and_unknown_states_plan_nothing(tmp_path):
    """CONTROL（与未知形态）零派发——相位出口是谓词的戏。"""
    run_dir = seed_run(
        tmp_path,
        plugins=PLUGINS_PROBE,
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
    下一域前向不回跳）。用 kernel 相位走本钉——链序 kernel→hyperparam 上
    只有它有前向邻居（hyperparam 是链末，链尽后 switch 结构性不存在）。"""
    run_dir = seed_run(
        tmp_path,
        plugins=PLUGINS_PROBE,
        state=_state(slot="kernel", domain_state=dm.DOMAIN_COLLECT),
    )
    coordinator = coordinator_for(run_dir)
    try:
        assert decide_next_phase(coordinator._freeze(pm.DOMAIN_KERNEL, 1)) is None  # noqa: SLF001
        # CONTROL＋链推进终局（round_outcome=delivered）＋链内还有下一域
        # （kernel 已访、hyperparam 未访）→ DOMAIN_HYPERPARAM（四动脊柱自判：
        # 五裁①，迁移原因单源映射 outcome）
        coordinator.machine.state.history.extend(
            [
                {"from": pm.PROFILE, "to": pm.DOMAIN_KERNEL},
            ]
        )
        _write(
            dm.domain_state_path(run_dir, 1),
            _state(
                slot="kernel",
                domain_state=dm.DOMAIN_CONTROL,
                round_outcome="delivered",
            ),
        )
        decision = decide_next_phase(coordinator._freeze(pm.DOMAIN_KERNEL, 1))  # noqa: SLF001
        assert decision is not None
        assert decision.target == pm.DOMAIN_HYPERPARAM
        assert decision.reason == pm.ExitReason.SWITCH_DOMAIN
    finally:
        coordinator.close()


def test_domain_phase_skipped_slot_has_no_control_exit(tmp_path):
    """登记表时代：跳过的域槽位（skip_domains 含 hyperparam——本例 state
    的 slot 即它）没有注册条目＝域相位对它不存在——CONTROL 子态的冻结
    输入照读（盘上状态文件不因跳过而消失），无链推进终局时谓词按三闸
    兜底进入优化后复测，不停车不接手（改盘改行为的运行期面已随文件注册
    退役，登记表随代码版本走）。"""
    run_dir = seed_run(
        tmp_path,
        state=_state(domain_state=dm.DOMAIN_CONTROL),
    )
    coordinator = coordinator_for(
        run_dir, extra_params={"skip_domains": ("hyperparam",)}
    )
    try:
        decision = decide_next_phase(coordinator._freeze(pm.DOMAIN_HYPERPARAM, 1))  # noqa: SLF001
        # 槽位被跳过＝CONTROL 无链推进终局，三闸兜底复测，不停车不接手
        assert decision is not None
        assert decision.target == pm.FINAL_BENCH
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
    比较）：五面——同槽位只认自己（跨槽位不递入——单消费者铁律）；最新
    同槽位调用胜出（一跳语义，不向更早调用回捞）；相对指针锚该次调用的
    工作区、绝对指针原样直通（锚定责任在 handlers 侧）；无私载/非串指针
    /无更早调用＝None（容错读，合法形态）。11-19 后能落进 history 进槽边
    的槽位只有 kernel/hyperparam（``domain_slot_of`` 的词表），离链槽位
    （serving）结构性没有进槽边＝「从未被调起」的活体形态。
    """
    from tuner.domains import kernel_slot as kslot
    from tuner.domains.brief import domain_round_dir, kernel_round_dir

    run_dir = tmp_path / "tuner-demo"
    coordinator = coordinator_for(run_dir)
    try:
        hyperparam_c0_r1 = domain_round_dir(run_dir, "hyperparam", 0, 1)
        hyperparam_c1_r2 = domain_round_dir(run_dir, "hyperparam", 1, 2)
        kernel_c1_r1 = kernel_round_dir(run_dir, 1, 1)
        absolute_pointer = str(tmp_path / "elsewhere" / "_state.json")
        _write(hyperparam_c0_r1 / "result.json", {"private_state": "evidence/_state.json"})
        _write(hyperparam_c1_r2 / "result.json", {"private_state": absolute_pointer})
        _write(
            kernel_c1_r1 / kslot.KERNEL_RESULT_NAME,
            {"private_state": "evidence/kernel-state.json"},
        )

        # 调起序列：hyperparam 第 1 次（c0-r1）→ kernel 第 1 次（c1-r1）→
        # hyperparam 第 2 次（c1-r2，reloop 重入，各槽位名独立计数——kernel
        # 的调起不影响 hyperparam 的计数）→「本次」即将发生的第 3 次
        # hyperparam 调用
        _push_entry(coordinator, pm.DOMAIN_HYPERPARAM, macro_cycle=0)
        _push_entry(coordinator, pm.DOMAIN_KERNEL, macro_cycle=1)
        _push_entry(coordinator, pm.DOMAIN_HYPERPARAM, macro_cycle=1)
        _push_entry(coordinator, pm.DOMAIN_HYPERPARAM, macro_cycle=1)  # 「本次」

        # 最新同槽位调用胜出：hyperparam 的上一次是 c1-r2（绝对指针原样直通）
        own = coordinator._own_prior_result("hyperparam")  # noqa: SLF001
        assert own is not None
        workspace, result = own
        assert workspace == str(hyperparam_c1_r2)
        assert result["private_state"] == absolute_pointer

        # 单消费者铁律：kernel 只认 kernel 自己的最近一次（第 1 次，c1-r1，
        # kernel 树布局——result 件名是 KERNEL_RESULT_NAME 而非 result.json），
        # 不越界读 hyperparam；kernel 的独立计数不受 hyperparam 调起次数干扰
        own_kernel = coordinator._own_prior_result("kernel")  # noqa: SLF001
        assert own_kernel is not None
        assert own_kernel[0] == str(kernel_c1_r1)
        assert own_kernel[1]["private_state"] == "evidence/kernel-state.json"

        # 无更早调用＝None（serving 链位未开：domain_slot_of 无对应相位，
        # history 结构性不存在 serving 进槽边）
        assert coordinator._own_prior_result("serving") is None  # noqa: SLF001
        # 截掉 history 只留 hyperparam 自己最早那条——它成了「本次」，
        # 没有「更早的一次」可回看
        coordinator.machine.state.history = coordinator.machine.state.history[:1]
        assert coordinator._own_prior_result("hyperparam") is None  # noqa: SLF001
    finally:
        coordinator.close()


def test_anchor_prior_private_state_covers_all_five_forms(tmp_path):
    """``handlers._anchor_prior_private_state``：相对指针锚该次调用的工作区，
    绝对指针原样直通，非串指针/缺席键/无上一次调用＝None（容错读，不拦
    终审）。
    """
    from tuner.domains.brief import domain_round_dir

    run_dir = tmp_path / "tuner-demo"
    prior_workspace = domain_round_dir(run_dir, "hyperparam", 0, 1)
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
    """b11 的靶面：KERNEL 退出到首个域槽位（链序 kernel→hyperparam——
    hyperparam 即首域）时，域读得到 KERNEL 刚产出的 Best 提案——跨槽位
    类型续链（KERNEL 与域各自独立计数，不再按轮号跨树比较）单源于
    ``Coordinator._prior_slot_artifacts``。
    """
    from tuner.domains import kernel_slot as kslot
    from tuner.domains.brief import kernel_round_dir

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
        # 发生的 hyperparam 首入
        _push_entry(coordinator, pm.DOMAIN_KERNEL, macro_cycle=0)
        coordinator.machine.state.history[-1]["from"] = pm.PROFILE  # 真实首入边
        _push_entry(coordinator, pm.DOMAIN_HYPERPARAM, macro_cycle=0)  # 「本次」

        artifacts, result_path = coordinator._prior_slot_artifacts("hyperparam")  # noqa: SLF001
        assert result_path == str(workspace / kslot.KERNEL_RESULT_NAME)
        assert artifacts == (
            str(proposals_dir / "kernel-best-config-snapshot.json"),
        )

        _write(
            dm.domain_state_path(run_dir, 1),
            _state(slot="hyperparam", macro_cycle=0),
        )
        extras = coordinator._domain_runtime_extras(pm.DOMAIN_HYPERPARAM, 1)  # noqa: SLF001
        assert extras["prior_slot_result_path"] == result_path
        assert extras["prior_slot_artifacts"] == list(artifacts)
        assert extras["slot_invocation_no"] == 1  # hyperparam 自己的第 1 次
    finally:
        coordinator.close()



def test_every_domain_slot_can_be_planned_and_left() -> None:
    """每个域相位都必须有规划器入口与出口谓词。

    这条钉的来历是它缺席的代价：DOMAIN_QUANT 的相位常量与链序都回来了，
    但 ``handlers._HANDLERS``/``predicates._HANDLERS`` 的注册没跟上。缺规划器
    ＝ ``plan_tasks`` 返 ``[]``（本相位啥也不派），缺谓词＝ ``decide_next_phase``
    返 ``None``（永远出不去）——两条一起就是 run 一进量化槽位即静默卡死，
    且没有任何一处会报错。相位表是词表、注册表才是脊柱，两者对不上要当场红。
    """
    missing_plan = [p for p in pm.DOMAIN_PHASES if p not in handlers._HANDLERS]  # noqa: SLF001
    missing_exit = [p for p in pm.DOMAIN_PHASES if p not in predicates._HANDLERS]  # noqa: SLF001

    assert pm.DOMAIN_QUANT in pm.DOMAIN_PHASES, "量化槽位必须在相位表里"
    assert missing_plan == [], f"域相位缺规划器：{missing_plan}"
    assert missing_exit == [], f"域相位缺出口谓词：{missing_exit}"
