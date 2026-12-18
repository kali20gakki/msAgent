"""KERNEL 槽位边界（entry 件）的测试：brief 物化、入口语义与 fail-closed。

钉四件事——KERNEL brief 复用十段生成器且过词表门（domain="kernel"、grant
恒 null、entry=first|reloop、交卷件名 kernel_result.json）；工作区＝
kernel/c{cycle}-r{invocation_no} 树（KERNEL 这个槧位名自己被调起的第几
次，与域槧位各自独立计数同一把尺）；入口
钩只挂跨外层进 KERNEL 的边（内部候选弧边不触发）；装配失败＝具名停车。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from domain_agents.kernel.contracts import check_brief
from tuner.domains import kernel_slot
from tuner.domains.brief import (
    domain_round_dir,
    DomainBriefSources,
    kernel_round_dir,
)
from tuner.domains.handoff import validate_domain_brief
from tuner.phases import handlers, model as pm
from test_domain_brief_and_verify import _sources


def _seed_run(tmp_path: Path) -> Path:
    """出：备齐 KERNEL brief 单源面的 run 目录（基线读数/噪声带/版本快照）。"""
    run_dir = tmp_path / "tuner-demo"
    (run_dir / "baseline" / "e2e").mkdir(parents=True)
    (run_dir / "baseline" / "e2e" / "perf_summary.json").write_text(
        json.dumps({"throughput_median": 4012.3, "noise_band_pct": 0.76}),
        encoding="utf-8",
    )
    # 真实落盘形态（executors/env.py::versions() 的产物）：版本键嵌在
    # values 子层、带后缀——此前喂顶层无后缀形态掩盖了 kernel brief 装配
    # 必炸的真 bug（1114 外部复核定谳，kernel 同病同函数同文件）
    (run_dir / "baseline" / "env_versions.json").write_text(
        json.dumps(
            {
                "captured_at": "2026-11-14T00:00:00+00:00",
                "values": {
                    "torch_npu_version": "2.5.1",
                    "vllm_version": "0.10.1",
                    "vllm_ascend_version": "0.10.1rc1",
                    "cann_version": "8.2.RC1",
                },
                "unknown": [],
            }
        ),
        encoding="utf-8",
    )
    return run_dir


def test_kernel_brief_numeric_profiles_source_access_and_recovery(tmp_path):
    run_dir = _seed_run(tmp_path)
    for n in (2, 9, 10):
        directory = run_dir / f"round-{n}"
        directory.mkdir()
        (directory / "profile_manifest.json").write_text("{}", encoding="utf-8")
    prior = str(run_dir / "kernel/c0-r1")
    resolved = {**_RESOLVED, "vllm_root": "/source/vllm",
                "vllm_ascend_root": "/source/vllm-ascend"}
    path = kernel_slot.materialize_kernel_brief(
        run_dir=run_dir, resolved=resolved, params={}, macro_cycle=1,
        invocation_no=2, entry="reloop", code_id="current",
        prior_state=prior + "/kernel_result.json", prior_workspace=prior,
        prior_private_state=prior + "/evidence/workflow/summary.json",
        prior_artifacts=("/prior/quantization/proposal.json",))
    brief = json.loads(path.read_text(encoding="utf-8"))
    assert brief["measurement_protocol"]["golden_check"] is True
    assert brief["objective"]["constraints"]["golden_pass_required"] is True
    reads = brief["process"]["read_only_paths"]
    assert "/source/vllm" in reads and "/source/vllm-ascend" in reads
    assert "/models/demo" in reads
    assert prior in reads and prior + "/kernel_result.json" in reads
    assert prior + "/evidence/workflow/summary.json" in reads
    assert "/prior/quantization/proposal.json" in reads
    artifacts = brief["shared_evidence"]["prior_artifacts"]
    assert str(run_dir / "round-10/profile_manifest.json") not in artifacts
    assert str(run_dir / "round-9/profile_manifest.json") not in artifacts
    assert validate_domain_brief(brief, path=str(path)) == []


_RESOLVED = {
    "serve_command": ["vllm", "serve", "/models/demo", "--port", "8008"],
    "port": 8008,
    "npu_devices": "4,5,6,7",
    "model_path": "/models/demo",
    "served_model_name": "demo",
    "env": {},
    "aisbench_args": {
        "host": "127.0.0.1",
        "port": 8008,
        "perf": {
            "num_prompts": 512,
            "batch_size": 32,
            "input_len": 8192,
            "output_len": 1024,
            "seed": 42,
        },
    },
}


def test_kernel_brief_ignores_latency_slo_and_carries_time_budget(tmp_path: Path):
    """kernel 不感知延迟 SLO：旧 baseline 里残留的 latency_slo 也不得进 brief。

    延迟上限只作用于 hyperparam（e2e_config.optix）；kernel 的 constraints
    .latency_slo 必须为空、no_regression_axes 必须为空——否则 kernel 评估器
    会因 TPOT/TTFT 上限把有吞吐收益的候选判 rollback。仍钉：①无吞吐目标时
    declared=false；②延迟基线读数进 baseline_reference.metrics；③process
    .time_budget 三键。
    """
    run_dir = _seed_run(tmp_path)
    (run_dir / "baseline" / "e2e" / "perf_summary.json").write_text(
        json.dumps(
            {
                "throughput_median": 4012.3,
                "noise_band_pct": 0.76,
                # 聚合件真键形（``<轴>_median_ms``——bench._latency_summary
                # 的产出形）；键形一致性由 test_domain_machine 的端到端腿钉
                "latency": {
                    "ttft_median_ms": 1800.0,
                    "tpot_median_ms": 42.5,
                    "itl_median_ms": 41.0,
                },
            }
        ),
        encoding="utf-8",
    )
    # 存量 run 可能带着旧声明——kernel 仍不感知
    (run_dir / "baseline" / "baseline.json").write_text(
        json.dumps(
            {
                "latency_slo": {
                    "ttft_limit_ms": 2500.0,
                    "tpot_limit_ms": 50.0,
                }
            }
        ),
        encoding="utf-8",
    )
    path = kernel_slot.materialize_kernel_brief(
        run_dir=run_dir,
        resolved=dict(_RESOLVED),
        params={},
        macro_cycle=0,
        invocation_no=1,
        entry="first",
        code_id="ecf43482",
        time_budget={
            "total_s": 28800.0,
            "elapsed_s": 9000.0,
            "remaining_disposable_s": 19200.0,
        },
    )
    brief = json.loads(path.read_text(encoding="utf-8"))
    # ① 无吞吐目标
    assert brief["objective"]["user_goal"] == {"declared": False}
    assert "judge" not in brief["measurement_protocol"]
    # ② kernel 不感知延迟 SLO（旧 baseline 残留也不进）
    constraints = brief["objective"]["constraints"]
    assert constraints["latency_slo"] == {}
    assert constraints["no_regression_axes"] == []
    # ③ 基线延迟读数在场（轴名自带单位）
    metrics = brief["baseline_reference"]["metrics"]
    assert metrics["throughput_qps"] == pytest.approx(4012.3)
    assert metrics["ttft_ms"] == pytest.approx(1800.0)
    assert metrics["tpot_ms"] == pytest.approx(42.5)
    assert metrics["itl_ms"] == pytest.approx(41.0)
    # ④ run 级时间账
    assert brief["process"]["time_budget"] == {
        "total_s": 28800.0,
        "elapsed_s": 9000.0,
        "remaining_disposable_s": 19200.0,
    }
    assert validate_domain_brief(brief, path=str(path)) == []


def test_kernel_brief_undeclared_goals_stay_empty_and_valid(tmp_path: Path):
    """未声明＝空约束＋null 时间账，照样过校验（零声明零行为差异）。"""
    run_dir = _seed_run(tmp_path)
    path = kernel_slot.materialize_kernel_brief(
        run_dir=run_dir,
        resolved=dict(_RESOLVED),
        params={},
        macro_cycle=0,
        invocation_no=1,
        entry="first",
        code_id="ecf43482",
    )
    brief = json.loads(path.read_text(encoding="utf-8"))
    assert brief["objective"]["constraints"]["latency_slo"] == {}
    assert brief["objective"]["constraints"]["no_regression_axes"] == []
    assert brief["process"]["time_budget"] is None
    # 基线无 latency 面＝只有吞吐轴（不凭空补零）
    assert list(brief["baseline_reference"]["metrics"]) == ["throughput_qps"]
    assert validate_domain_brief(brief, path=str(path)) == []


def test_kernel_brief_does_not_auto_import_legacy_profile_artifacts(tmp_path: Path):
    """旧采集目录不自动授权给角色；仅显式提供的证据进入 brief。"""
    run_dir = _seed_run(tmp_path)
    raw = run_dir / "round-1" / "profiling" / "decode_128" / "raw"
    raw.mkdir(parents=True)
    (raw / "probe.txt").write_text("x", encoding="utf-8")
    (run_dir / "round-1" / "profile_manifest.json").write_text(
        json.dumps({"loads": ["decode_128"]}), encoding="utf-8"
    )
    path = kernel_slot.materialize_kernel_brief(
        run_dir=run_dir,
        resolved=dict(_RESOLVED),
        params={},
        macro_cycle=0,
        invocation_no=1,
        entry="first",
        code_id="ecf43482",
    )
    brief = json.loads(path.read_text(encoding="utf-8"))
    manifest = str(run_dir / "round-1" / "profile_manifest.json")
    profiling = str(run_dir / "round-1" / "profiling")
    assert manifest not in brief["shared_evidence"]["prior_artifacts"]
    assert profiling not in brief["shared_evidence"]["prior_artifacts"]
    assert manifest not in brief["process"]["read_only_paths"]
    assert profiling not in brief["process"]["read_only_paths"]
    assert validate_domain_brief(brief, path=str(path)) == []


def test_kernel_brief_ignores_all_legacy_profile_rounds(tmp_path: Path):
    """多轮旧画像在场也不推断其中任一轮是本次任务输入。"""
    run_dir = _seed_run(tmp_path)
    for no in (1, 2):
        (run_dir / f"round-{no}").mkdir(parents=True, exist_ok=True)
        (run_dir / f"round-{no}" / "profile_manifest.json").write_text(
            json.dumps({"round": no}), encoding="utf-8"
        )
    path = kernel_slot.materialize_kernel_brief(
        run_dir=run_dir,
        resolved=dict(_RESOLVED),
        params={},
        macro_cycle=0,
        invocation_no=1,
        entry="first",
        code_id="ecf43482",
    )
    brief = json.loads(path.read_text(encoding="utf-8"))
    arts = brief["shared_evidence"]["prior_artifacts"]
    assert str(run_dir / "round-2" / "profile_manifest.json") not in arts
    assert not any("round-1" in a for a in arts)


def test_kernel_brief_materializes_and_passes_the_validator(tmp_path: Path):
    """KERNEL brief＝十段生成器 KERNEL 特化形：domain="kernel"、entry 携带、
    result_path 尾段 kernel_result.json；词表门全过。登记表当前形态＝
    leased（登记表裁⑤），grant 随之非空、卡号/端口复用 resolved 单源。"""
    run_dir = _seed_run(tmp_path)
    path = kernel_slot.materialize_kernel_brief(
        run_dir=run_dir,
        resolved=dict(_RESOLVED),
        params={},
        macro_cycle=0,
        invocation_no=1,
        entry="first",
        code_id="ecf43482",
    )
    assert path == kernel_round_dir(run_dir, 0, 1) / "kernel_brief.json"
    brief = json.loads(path.read_text(encoding="utf-8"))
    assert brief["domain"] == "kernel"
    assert brief["entry"] == "first"
    assert brief["brief_id"] == "brief-kernel-c0-r1"
    assert brief["cycle"] == {"macro_cycle": 0, "round": 1}
    # 租借型分型（登记表当前默认）：卡号/端口复用 resolved 单源解析器
    grant = brief["resource_grant"]
    assert grant is not None
    assert grant["nodes"][0]["cards"] == [4, 5, 6, 7]
    assert grant["service_ports"] == {grant["nodes"][0]["host"]: [8008]}
    # 交卷件名＝边界面出口件名
    assert brief["process"]["result_path"].replace("\\", "/").endswith(
        "kernel_result.json"
    )
    assert brief["process"]["workspace_dir"].replace("\\", "/").endswith(
        "kernel/c0-r1"
    )
    assert validate_domain_brief(brief, path=str(path)) == []


def test_kernel_brief_max_turns_defaults_to_250_without_an_override(
    tmp_path: Path,
) -> None:
    """``agent_max_turns`` 缺省为 None（不限制轮次）；显式 run 级参数仍可覆盖。"""
    run_dir = _seed_run(tmp_path)
    path = kernel_slot.materialize_kernel_brief(
        run_dir=run_dir,
        resolved=dict(_RESOLVED),
        params={},
        macro_cycle=0,
        invocation_no=1,
        entry="first",
        code_id="ecf43482",
    )
    brief = json.loads(path.read_text(encoding="utf-8"))
    assert brief["process"]["budget"]["max_turns"] is None

    overridden = kernel_slot.materialize_kernel_brief(
        run_dir=run_dir,
        resolved=dict(_RESOLVED),
        params={"agent_max_turns": 400},
        macro_cycle=0,
        invocation_no=2,
        entry="reloop",
        code_id="ecf43482",
    )
    assert json.loads(overridden.read_text(encoding="utf-8"))["process"]["budget"][
        "max_turns"
    ] == 400


def test_kernel_brief_reloop_entry_and_invocation_key(tmp_path: Path):
    """重入形态 entry=reloop；工作区轮键＝KERNEL 自己的调起次数（宏周期
    重入后计一次，与 macro_cycle 独立）。"""
    run_dir = _seed_run(tmp_path)
    path = kernel_slot.materialize_kernel_brief(
        run_dir=run_dir,
        resolved=dict(_RESOLVED),
        params={},
        macro_cycle=2,
        invocation_no=5,
        entry="reloop",
        code_id="ecf43482",
    )
    assert path == kernel_round_dir(run_dir, 2, 5) / "kernel_brief.json"
    brief = json.loads(path.read_text(encoding="utf-8"))
    assert brief["entry"] == "reloop"
    assert brief["cycle"] == {"macro_cycle": 2, "round": 5}


def test_kernel_brief_does_not_expose_retired_hotspot_summary(tmp_path: Path):
    """旧摘要文件即使遗留在盘上，也不进入新 agent 的只读白名单。"""
    run_dir = _seed_run(tmp_path)
    (run_dir / "round-1").mkdir()
    (run_dir / "round-1" / "hotspots_neutral.json").write_text(
        json.dumps({"mode": "lightweight", "top_n": []}), encoding="utf-8"
    )
    path = kernel_slot.materialize_kernel_brief(
        run_dir=run_dir,
        resolved=dict(_RESOLVED),
        params={},
        macro_cycle=0,
        invocation_no=1,
        entry="first",
        code_id="x",
    )
    brief = json.loads(path.read_text(encoding="utf-8"))
    assert not any(
        "hotspots_neutral" in entry for entry in brief["process"]["read_only_paths"]
    )


@pytest.mark.parametrize("raw", [b"{", b"[]", b"\xff", b'{"throughput_median":NaN}', b'{"throughput_median":false}'])
def test_unreadable_kernel_perf_is_optional(tmp_path, raw):
    run_dir = _seed_run(tmp_path)
    (run_dir / "baseline/e2e/perf_summary.json").write_bytes(raw)
    path = kernel_slot.materialize_kernel_brief(
        run_dir=run_dir, resolved=dict(_RESOLVED), params={}, macro_cycle=0,
        invocation_no=1, entry="first", code_id="x",
    )
    brief = json.loads(path.read_text(encoding="utf-8"))
    assert brief["baseline_reference"]["noise_band_pct"] == 2.0
    assert brief["baseline_reference"]["metrics"] == {}
    assert "judge" not in brief["measurement_protocol"]
    assert not validate_domain_brief(brief, path=str(path))
    check_brief(brief)


@pytest.mark.parametrize(
    "ttft, tpot, itl, expected_latency",
    [
        (-1, 8, 0, {"tpot_ms": 8, "itl_ms": 0}),
        (42, -0.5, -1, {"ttft_ms": 42}),
        (-1, -1, -1, {}),
        (float("nan"), float("inf"), False, {}),
    ],
)
def test_kernel_brief_omits_only_invalid_latency(tmp_path, ttft, tpot, itl, expected_latency):
    run_dir = _seed_run(tmp_path)
    latency = {"ttft_median_ms": ttft, "tpot_median_ms": tpot, "itl_median_ms": itl}
    (run_dir / "baseline/e2e/perf_summary.json").write_text(
        json.dumps({"throughput_median": 100, "latency": latency}), encoding="utf-8"
    )
    path = kernel_slot.materialize_kernel_brief(
        run_dir=run_dir, resolved=dict(_RESOLVED), params={}, macro_cycle=0,
        invocation_no=1, entry="first", code_id="x", previous_phase=pm.BASELINE,
    )
    brief = json.loads(path.read_text(encoding="utf-8"))
    assert brief["baseline_reference"]["metrics"] == {"throughput_qps": 100, **expected_latency}
    assert not validate_domain_brief(brief, path=str(path))
    check_brief(brief)


def test_entry_is_optional_for_domain_briefs_and_validated_when_present():
    """entry 键：域 brief 缺席合法；带了则词表 first|reloop 钉死。"""
    brief = _sources().run_dir and None  # noqa: B018 - 占位防误用
    sources = _sources()
    payload = {
        "schema_version": "1.3",
        "brief_id": "b",
        "run_id": "r",
        "domain": "serving",
        "cycle": {"macro_cycle": 0, "round": 1},
        "caller": "spine:x",
        "identity": {},
        "objective": {},
        "workload": {},
        "baseline_reference": {},
        "measurement_protocol": {},
        "resource_grant": None,
        "shared_evidence": {},
        "process": {},
    }
    assert "entry" not in payload
    assert validate_domain_brief(payload, path="p") != []  # 段内必有错，但非 entry
    bad = {**payload, "entry": "unexpected"}
    errors = validate_domain_brief(bad, path="p")
    assert any(e.field == "entry" for e in errors)
    good = {**payload, "entry": "reloop"}
    errors = validate_domain_brief(good, path="p")
    assert not any(e.field == "entry" for e in errors)
    del brief, sources


def test_kernel_sources_slot_rejected_for_domains():
    """域词表仍封闭：kernel 之外的未知槽名在装配期照旧拒绝（KERNEL 走特化分支）。"""
    from tuner.domains.brief import build_domain_brief

    with pytest.raises(ValueError, match="不在域相位词表内"):
        build_domain_brief(
            DomainBriefSources(
                run_dir="/tmp/r",
                slot="unknown-slot",
                macro_cycle=0,
                round_no=1,
                resolved=dict(_RESOLVED),
                env_versions={},
                npu_type="unknown",
                baseline_metrics={"throughput_qps": 1.0},
                noise_band_pct=1.0,
                deadline_wall_clock_s=60,
                max_turns=10,
                code_id="x",
            )
        )


# ---------------------------------------------------------------- 入口钩


def _coordinator_at(run_dir: Path, phase: str, *, params: dict | None = None):
    """出：停于 ``phase`` 的协调器（真 store；resolved 已落盘）。缺省
    params={}＝老 run 形态（skip_domains 键缺席＝全跳过＝internal 面）。"""
    from tuner.coordinator import Coordinator
    from tuner.state.store import StateStore

    (run_dir / "baseline" / "resolved.json").write_text(
        json.dumps(dict(_RESOLVED), ensure_ascii=False), encoding="utf-8"
    )
    store = StateStore(run_dir, run_dir.name)
    store.create_run(model="demo")
    store.update_run(current_phase=phase, round_no=1)
    store.close()
    return Coordinator(run_dir, run_dir.name, params=params or {})


def _apply(coordinator, source: str, target: str, reason: str):
    """直接执行一次迁移（走 _apply_decision——入口钩在其内）。"""
    from tuner.coordinator import TickOutcome
    from tuner.phases.model import Decision

    return coordinator._apply_decision(  # noqa: SLF001 - 契约面：入口钩
        TickOutcome(phase=source, round_no=coordinator.machine.round_no),
        Decision(target=target, reason=reason),
        source,
    )


@pytest.mark.parametrize(
    "prior, proposed, expected",
    [
        (pm.BASELINE, None, 4012.3),
        (pm.DOMAIN_QUANT, None, None),
        (pm.DOMAIN_HYPERPARAM, None, None),
        (pm.DOMAIN_HYPERPARAM, True, 122.0),
        (pm.DOMAIN_HYPERPARAM, False, None),
        (pm.DOMAIN_KERNEL, None, None),
    ],
)
def test_kernel_reference_uses_actual_predecessor_after_unblock(tmp_path, prior, proposed, expected):
    run = _seed_run(tmp_path)
    coordinator = _coordinator_at(run, pm.DOMAIN_KERNEL, params={"skip_domains": ("quant",) if prior == pm.BASELINE else ()})
    try:
        history = coordinator.machine.state.history
        if prior != pm.BASELINE:
            history.append({"from": pm.BASELINE, "to": prior, "macro_cycle": 0})
        history.extend([
            {"from": prior, "to": pm.DOMAIN_KERNEL, "macro_cycle": 0},
            {"from": pm.DOMAIN_KERNEL, "to": pm.BLOCKED},
            {"from": pm.BLOCKED, "to": pm.DOMAIN_KERNEL},
        ])
        if proposed is not None:
            workspace = domain_round_dir(run, "hyperparam", 0, 1)
            decision = workspace / "evidence/workflow/decision.json"
            decision.parent.mkdir(parents=True)
            (workspace / "result.json").write_text(json.dumps({
                "status": "completed", "proposals": ["proposals/best.json"],
            }), encoding="utf-8")
            decision.write_text(json.dumps({
                "selected": proposed, "proposal": "proposals/best.json",
                "judge": {"baseline": 99, "value": 122, "gain_pct": 23},
            }), encoding="utf-8")
        round_no = coordinator.machine.round_no
        coordinator._ensure_domain_state(round_no, pm.DOMAIN_KERNEL)
        inputs = coordinator._freeze(pm.DOMAIN_KERNEL, round_no)
        context = coordinator._plan_context(pm.DOMAIN_KERNEL, round_no, inputs)
        brief = handlers._kernel_brief_at_plan(context)
        assert not validate_domain_brief(brief, path="kernel_brief.json")
        reference = brief["baseline_reference"]
        assert reference["metrics"] == ({} if expected is None else {"throughput_qps": expected})
        assert "judge" not in brief["measurement_protocol"]
        check_brief(brief)
        assert reference["launch"]["recipe_ref"] == str(run / "baseline/resolved.json")
        if proposed is not None:
            decision.write_text("{}", encoding="utf-8")
            assert handlers._kernel_brief_at_plan(context) == brief
    finally:
        coordinator.close()


@pytest.mark.parametrize("axis", ["generate_speed", "winner"])
def test_kernel_optix_fallback_uses_only_selected_output_throughput(tmp_path, axis):
    result = tmp_path / "result.json"
    decision = tmp_path / "evidence/workflow/decision.json"
    decision.parent.mkdir(parents=True)
    result.write_text(json.dumps({"status": "partial", "proposals": ["a.json", "b.json"]}), encoding="utf-8")
    decision.write_text(json.dumps({"selected": True, "proposal": "b.json"}), encoding="utf-8")
    (tmp_path / "b.json").write_text(json.dumps({
        "internal_validation": {"observed": {axis: 78.0, "throughput": 9.0}},
    }), encoding="utf-8")
    assert kernel_slot._optix_throughput(result) == 78.0
    decision.write_text("{", encoding="utf-8")
    assert kernel_slot._optix_throughput(result) is None


def test_kernel_brief_materializes_at_plan_time_on_first_spawn(tmp_path: Path):
    """首入 kernel 相位：brief 在 SPAWN 态规划时物化（11-19 收归域链——
    物化时机与域统一；入口钩已退役），同一调用坐标幂等（在场即读）。"""
    from tuner.phases import handlers, model as pm

    run_dir = _seed_run(tmp_path)
    coordinator = _coordinator_at(run_dir, pm.PROFILE)
    try:
        _apply(
            coordinator, pm.PROFILE, pm.DOMAIN_KERNEL, pm.ExitReason.PROFILE_READY
        )
        assert coordinator.machine.phase == pm.DOMAIN_KERNEL
        brief_path = kernel_round_dir(run_dir, 0, 1) / "kernel_brief.json"
        assert not brief_path.is_file()  # 规划前不物化（入口钩已退役）

        coordinator._ensure_domain_state(coordinator.machine.round_no, pm.DOMAIN_KERNEL)  # noqa: SLF001
        context = coordinator._plan_context(  # noqa: SLF001
            pm.DOMAIN_KERNEL,
            coordinator.machine.round_no,
            coordinator._freeze(pm.DOMAIN_KERNEL, coordinator.machine.round_no),  # noqa: SLF001
        )
        tasks = handlers.plan_tasks(context)
        assert [t.kind for t in tasks] == ["service.stop"]  # YIELD 态先让渡
        assert not brief_path.is_file()

        from tests.tuner.test_kernel_agent import _seed_kernel_task

        _seed_kernel_task(coordinator, "service.stop", 1, "succeeded")
        coordinator._advance_domain_state(coordinator.machine.round_no, pm.DOMAIN_KERNEL)  # noqa: SLF001
        context = coordinator._plan_context(  # noqa: SLF001
            pm.DOMAIN_KERNEL,
            coordinator.machine.round_no,
            coordinator._freeze(pm.DOMAIN_KERNEL, coordinator.machine.round_no),  # noqa: SLF001
        )
        tasks = handlers.plan_tasks(context)
        assert [t.kind for t in tasks] == ["domain.spawn"]
        assert brief_path.is_file()
        brief = json.loads(brief_path.read_text(encoding="utf-8"))
        assert brief["entry"] == "first"
    finally:
        coordinator.close()


def test_kernel_spawn_with_missing_performance(tmp_path: Path):
    """缺少性能文件时仍应派发完整的 Kernel brief。"""
    from tuner.phases import handlers, model as pm

    run_dir = _seed_run(tmp_path)
    (run_dir / "baseline/e2e/perf_summary.json").unlink()
    coordinator = _coordinator_at(run_dir, pm.BASELINE, params={"skip_domains": ("quant",)})
    try:
        _apply(
            coordinator, pm.BASELINE, pm.DOMAIN_KERNEL, pm.ExitReason.BASELINE_READY
        )
        coordinator._ensure_domain_state(coordinator.machine.round_no, pm.DOMAIN_KERNEL)  # noqa: SLF001
        from tests.tuner.test_kernel_agent import _seed_kernel_task

        _seed_kernel_task(coordinator, "service.stop", 1, "succeeded")
        coordinator._advance_domain_state(coordinator.machine.round_no, pm.DOMAIN_KERNEL)  # noqa: SLF001
        context = coordinator._plan_context(  # noqa: SLF001
            pm.DOMAIN_KERNEL,
            coordinator.machine.round_no,
            coordinator._freeze(pm.DOMAIN_KERNEL, coordinator.machine.round_no),  # noqa: SLF001
        )
        tasks = handlers.plan_tasks(context)
        assert [t.kind for t in tasks] == ["domain.spawn"]
        brief = tasks[0].params["brief"]
        assert brief["baseline_reference"]["metrics"] == {}
        assert "judge" not in brief["measurement_protocol"]
        check_brief(brief)
        assert not validate_domain_brief(brief, path="kernel_brief.json")
    finally:
        coordinator.close()


def test_kernel_brief_at_plan_forwards_same_slot_recovery_and_cross_slot_evidence(
    tmp_path: Path,
):
    """跨槽续链（他线入口钩语义的规划时移植——11-19 收归后物化在规划时）：
    serving 跑完 reloop 回 kernel 再调起时，新 brief 须带上一次 kernel
    调用的工作区只读面（result＋其 private_state 证据）与 prior_state 指针。"""
    from tuner.phases import handlers, model as pm

    run_dir = _seed_run(tmp_path)
    coordinator = _coordinator_at(run_dir, pm.DOMAIN_HYPERPARAM)
    old = kernel_round_dir(run_dir, 0, 1)
    old.mkdir(parents=True)
    (old / "kernel_result.json").write_text(
        json.dumps(
            {"private_state": "evidence/workflow/summary.json", "proposals": []}
        ),
        encoding="utf-8",
    )
    coordinator.machine.state.history = [
        {"from": pm.PROFILE, "to": pm.DOMAIN_KERNEL, "macro_cycle": 0},
        {"from": pm.DOMAIN_KERNEL, "to": pm.DOMAIN_HYPERPARAM, "macro_cycle": 0},
        {"from": pm.DOMAIN_HYPERPARAM, "to": pm.DOMAIN_KERNEL, "macro_cycle": 1},
    ]
    coordinator.machine.state.macro_cycle = 1
    coordinator.machine.state.phase = pm.DOMAIN_KERNEL
    try:
        coordinator._ensure_domain_state(  # noqa: SLF001
            coordinator.machine.round_no, pm.DOMAIN_KERNEL
        )
        # 冻结面（续链坐标重建的单源）→ 规划时物化
        inputs = coordinator._freeze(pm.DOMAIN_KERNEL, coordinator.machine.round_no)  # noqa: SLF001
        assert inputs["slot"] == "kernel"
        assert inputs["prior_own_workspace"] == str(old)
        context = coordinator._plan_context(  # noqa: SLF001
            pm.DOMAIN_KERNEL, coordinator.machine.round_no, inputs
        )
        brief = handlers._kernel_brief_at_plan(context)  # noqa: SLF001
        new = kernel_round_dir(run_dir, 1, 2)
        assert (new / "kernel_brief.json").is_file()
        assert str(old) in brief["process"]["read_only_paths"]
        assert brief["process"]["prior_state"] == str(old / "kernel_result.json")
        assert str(old / "evidence/workflow/summary.json") in brief["process"][
            "read_only_paths"
        ]
    finally:
        coordinator.close()


# ---------------------------------------------------------------- exit 件


def test_kernel_brief_freezes_knowledge_adapter_code(tmp_path):
    run_dir = _seed_run(tmp_path)
    checker = Path(kernel_slot.__file__).resolve().parents[3] / "knowledge/operator_kb/selfcheck.py"
    resolved = {**_RESOLVED, "kernel": {"knowledge": {"required": True, "selfcheck": str(checker)}}}
    path = kernel_slot.materialize_kernel_brief(
        run_dir=run_dir, resolved=resolved, params={}, macro_cycle=0,
        invocation_no=1, entry="first", code_id="current")
    brief = json.loads(path.read_text(encoding="utf-8"))
    assert str(checker.parent) in brief["process"]["read_only_paths"]


def test_invalid_optional_knowledge_does_not_block_brief(tmp_path):
    run_dir = _seed_run(tmp_path)
    resolved = {**_RESOLVED, "kernel": {"knowledge": {"enabled": True, "selfcheck": "relative.py"}}}
    path = kernel_slot.materialize_kernel_brief(
        run_dir=run_dir, resolved=resolved, params={}, macro_cycle=0,
        invocation_no=1, entry="first", code_id="current")
    brief = json.loads(path.read_text(encoding="utf-8"))
    assert "relative.py" not in brief["process"]["read_only_paths"]
