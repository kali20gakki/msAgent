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

from msagent.tuner_orchestrator.domains import kernel_slot
from msagent.tuner_orchestrator.domains.brief import (
    DomainBriefSources,
    kernel_round_dir,
)
from msagent.tuner_orchestrator.domains.handoff import validate_domain_brief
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
    """``agent_max_turns`` 缺省 250（11-15 用户直令：真机两机多次撞 120
    上限，深度 profiling→源码调研→融合内核→精度验证这种量级明显偏紧）；
    显式 run 级参数仍可覆盖。"""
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
    assert brief["process"]["budget"]["max_turns"] == 250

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


def test_kernel_brief_is_propositional_when_registry_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """分型单源＝登记表：registry 条目若标 propositional，grant 恒 null
    （A↔B 回退/历史配方照旧跑得通——分型不是写死的，是读登记表来的）。"""
    from msagent.tuner_orchestrator.domains import registry as dreg
    from msagent.tuner_orchestrator.phases import model as pm

    monkeypatch.setitem(
        dreg.BUILTIN_AGENTS[pm.KERNEL_SLOT_KEY], "form", "propositional"
    )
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
    assert brief["resource_grant"] is None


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


def test_kernel_brief_reads_the_prelude_neutral_prior(tmp_path: Path):
    """首入读侧带 PRELUDE E 蒸馏产物（在场才带；缺席不臆造）。"""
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
    assert any(
        entry.replace("\\", "/").endswith("round-1/hotspots_neutral.json")
        for entry in brief["process"]["read_only_paths"]
    )

    bare = _seed_run(tmp_path / "second")
    path = kernel_slot.materialize_kernel_brief(
        run_dir=bare,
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


def test_kernel_brief_fails_closed_without_the_baseline_face(tmp_path: Path):
    """基线读数/噪声带缺＝装配期 ValueError——不带半份接口进槽。"""
    run_dir = tmp_path / "tuner-demo"
    run_dir.mkdir()
    with pytest.raises(ValueError, match="throughput_median"):
        kernel_slot.materialize_kernel_brief(
            run_dir=run_dir,
            resolved=dict(_RESOLVED),
            params={},
            macro_cycle=0,
            invocation_no=1,
            entry="first",
            code_id="x",
        )
    perf_dir = run_dir / "baseline" / "e2e"
    perf_dir.mkdir(parents=True)
    (perf_dir / "perf_summary.json").write_text(
        json.dumps({"throughput_median": 100.0}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="noise_band_pct"):
        kernel_slot.materialize_kernel_brief(
            run_dir=run_dir,
            resolved=dict(_RESOLVED),
            params={},
            macro_cycle=0,
            invocation_no=1,
            entry="first",
            code_id="x",
        )


def test_kernel_brief_declared_goal_becomes_the_judge(tmp_path: Path):
    """run 级增量目标折算进判式；未声明＝判式回落「打过基线读数」。"""
    run_dir = _seed_run(tmp_path)
    (run_dir / "baseline" / "baseline.json").write_text(
        json.dumps({"user_goal": {"goal_throughput_pct": 5.0}}), encoding="utf-8"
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
    assert brief["objective"]["user_goal"] == {
        "metric": "throughput_qps",
        "op": ">",
        "value": pytest.approx(4012.3 * 1.05),
        "declared": True,
    }
    assert brief["measurement_protocol"]["judge"] == {
        "metric": "throughput_qps",
        "op": ">",
        "value": pytest.approx(4012.3 * 1.05),
    }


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
    from msagent.tuner_orchestrator.domains.brief import build_domain_brief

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
    from msagent.tuner_orchestrator.coordinator import Coordinator
    from msagent.tuner_orchestrator.state.store import StateStore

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
    from msagent.tuner_orchestrator.coordinator import TickOutcome
    from msagent.tuner_orchestrator.phases.model import Decision

    return coordinator._apply_decision(  # noqa: SLF001 - 契约面：入口钩
        TickOutcome(phase=source, round_no=coordinator.machine.round_no),
        Decision(target=target, reason=reason),
        source,
    )


def test_kernel_entry_hook_materializes_the_brief_on_prelude_exit(tmp_path: Path):
    """PRELUDE 出口进 KERNEL＝首入：brief 物化＋事件落账。"""
    from msagent.tuner_orchestrator.phases import model as pm

    run_dir = _seed_run(tmp_path)
    coordinator = _coordinator_at(run_dir, pm.PROFILE)
    try:
        _apply(
            coordinator, pm.PROFILE, pm.E_PRIME_REPROFILE, pm.ExitReason.PROFILE_READY
        )
        assert coordinator.machine.phase == pm.E_PRIME_REPROFILE
        brief_path = kernel_round_dir(run_dir, 0, 1) / "kernel_brief.json"
        assert brief_path.is_file()
        brief = json.loads(brief_path.read_text(encoding="utf-8"))
        assert brief["entry"] == "first"
        events = coordinator.store.events(event_type="kernel_brief_materialized")
        assert events and events[0]["payload"]["entry"] == "first"
        assert events[0]["payload"]["invocation_no"] == 1
    finally:
        coordinator.close()


def test_kernel_internal_edges_do_not_rematerialize(tmp_path: Path):
    """KERNEL 内部边（如 DECIDE→E′ 宏循环）不触发入口物化——只有跨外层
    进槽才算一次槽位调用。"""
    from msagent.tuner_orchestrator.phases import model as pm

    run_dir = _seed_run(tmp_path)
    coordinator = _coordinator_at(run_dir, pm.DECIDE)
    try:
        _apply(
            coordinator, pm.DECIDE, pm.E_PRIME_REPROFILE, pm.ExitReason.KEEP_CONTINUE
        )
        assert coordinator.machine.phase == pm.E_PRIME_REPROFILE
        assert not (kernel_round_dir(run_dir, 0, 1) / "kernel_brief.json").exists()
        assert coordinator.store.events(event_type="kernel_brief_materialized") == []
    finally:
        coordinator.close()


def test_kernel_entry_hook_blocks_named_on_assembly_failure(tmp_path: Path):
    """装配失败（基线读数缺）＝具名 BLOCKED——不带半份接口进槽；解除后再
    入槽自会重试装配（BLOCKED→KERNEL 也是跨外层入槽边）。"""
    from msagent.tuner_orchestrator.phases import model as pm

    run_dir = tmp_path / "tuner-demo"
    (run_dir / "baseline").mkdir(parents=True)
    coordinator = _coordinator_at(run_dir, pm.PROFILE)
    try:
        _apply(
            coordinator, pm.PROFILE, pm.E_PRIME_REPROFILE, pm.ExitReason.PROFILE_READY
        )
        assert coordinator.machine.phase == pm.BLOCKED
        assert coordinator.machine.state.blocked_reason == "BLOCKED_ROUND_ARTIFACT"
        assert "装配失败" in (coordinator.machine.state.blocked_detail or {}).get(
            "detail", ""
        )
    finally:
        coordinator.close()


# ---------------------------------------------------------------- exit 件


def _seed_kernel_invocation(tmp_path: Path, *, verdicts: list[dict] | None = None,
                            best: dict | None = None) -> Path:
    """出：备齐出口件账面的 run（brief 已物化＋verdict 链＋effective-keep）。"""
    run_dir = _seed_run(tmp_path)
    kernel_slot.materialize_kernel_brief(
        run_dir=run_dir,
        resolved=dict(_RESOLVED),
        params={},
        macro_cycle=0,
        invocation_no=1,
        entry="first",
        code_id="ecf43482",
    )
    for index, verdict in enumerate(verdicts or [], start=1):
        (run_dir / "state").mkdir(exist_ok=True)
        (run_dir / "state" / f"verdict-{index}.json").write_text(
            json.dumps(verdict, ensure_ascii=False), encoding="utf-8"
        )
    if best is not None:
        (run_dir / "state" / "effective-r2-keep.json").write_text(
            json.dumps(best, ensure_ascii=False), encoding="utf-8"
        )
    return run_dir


def test_kernel_result_status_routing(tmp_path: Path):
    """adapter 分流：goal_reached→completed、exhausted 族→exhausted、
    budget/max_rounds→partial、未知/error→failed。"""
    run_dir = _seed_kernel_invocation(tmp_path)
    cases = {
        "stop_goal_reached": "completed",
        "target_reached": "completed",
        "domain_handoff": "completed",
        "stop_exhausted": "exhausted",
        "stop_no_gain": "exhausted",
        "close_non_operator": "exhausted",
        "stop_budget": "partial",
        "stop_max_rounds": "partial",
        "close_with_error": "failed",
        "mystery_reason": "failed",
    }
    for reason, expected in cases.items():
        path = kernel_slot.materialize_kernel_result(
            run_dir=run_dir,
            macro_cycle=0,
            invocation_no=1,
            exit_reason=reason,
            exit_detail="",
            code_id="x",
        )
        result = json.loads(path.read_text(encoding="utf-8"))
        assert result["status"] == expected, reason
        assert result["schema_version"] == "1.3"
        assert result["brief_id"] == "brief-kernel-c0-r1"
        assert result["provenance"]["agent"]["runtime"] == "internal-impl-a"


def test_kernel_result_iteration_log_diffs_the_verdict_chain(tmp_path: Path):
    """iteration_log＝verdict 链差分：每弧一条、kept_internally 按 directive、
    弧间增量＝累计增益差分、best_round＝最大增量弧。"""
    run_dir = _seed_kernel_invocation(
        tmp_path,
        verdicts=[
            {
                "reason": "round-1 正收益",
                "round_directive": {"directive": "keep", "note": "保留"},
                "derived_state": {"cumulative_gain_vs_baseline_pct": 2.0},
            },
            {
                "reason": "round-2 更高",
                "round_directive": {"directive": "keep", "note": "保留"},
                "derived_state": {"cumulative_gain_vs_baseline_pct": 5.0},
            },
            {
                "reason": "round-3 回退",
                "round_directive": {"directive": "rollback", "note": "回退"},
                "derived_state": {"cumulative_gain_vs_baseline_pct": 5.0},
            },
        ],
    )
    path = kernel_slot.materialize_kernel_result(
        run_dir=run_dir,
        macro_cycle=0,
        invocation_no=1,
        exit_reason="stop_goal_reached",
        exit_detail="",
        code_id="x",
    )
    result = json.loads(path.read_text(encoding="utf-8"))
    log_path = path.parent / result["iteration_log"]
    log = json.loads(log_path.read_text(encoding="utf-8"))
    assert [e["claimed_e2e_delta_pct"] for e in log["rounds"]] == [2.0, 3.0, 0.0]
    assert [e["kept_internally"] for e in log["rounds"]] == [True, True, False]
    assert log["best_round"] == 2


def test_kernel_result_best_face_and_claimed_summary(tmp_path: Path):
    """Best 面（effective-keep）在场且状态非失败：config_snapshot 提案恰一支
    ＋claimed_summary（best_round＝生效轮、claimed＝累计增益）。"""
    run_dir = _seed_kernel_invocation(
        tmp_path,
        verdicts=[
            {
                "reason": "r1",
                "round_directive": {"directive": "keep"},
                "derived_state": {"cumulative_gain_vs_baseline_pct": 3.0},
            }
        ],
        best={
            "effective_round": 2,
            "cumulative_gain_vs_baseline_pct": 3.0,
            "evidence": ["round-2/redeploy_result.json"],
        },
    )
    path = kernel_slot.materialize_kernel_result(
        run_dir=run_dir,
        macro_cycle=0,
        invocation_no=1,
        exit_reason="stop_goal_reached",
        exit_detail="达标收口",
        code_id="x",
    )
    result = json.loads(path.read_text(encoding="utf-8"))
    assert result["proposals"] == ["proposals/kernel-best-config-snapshot.json"]
    proposal = json.loads(
        (path.parent / result["proposals"][0]).read_text(encoding="utf-8")
    )
    assert proposal["kind"] == "config_snapshot"
    # evidence 是证据引用（裸路径），不是 file-change 条目（path+sha256 对象
    # 形）——两套形状不同，files[] 恒空，证据面走 evidence_refs 单源承载
    assert proposal["change"]["files"] == []
    assert proposal["evidence_refs"] == ["round-2/redeploy_result.json"]
    assert result["claimed_summary"] == {
        "best_proposal_id": "kernel-best-config-snapshot",
        "best_round": 2,
        "claimed_e2e_delta_pct": 3.0,
        "claimed_vs": "baseline_reference",
    }
    assert result["status_detail"] == "达标收口"
    # 失败态不带 Best（无提案、无声明汇总）
    path = kernel_slot.materialize_kernel_result(
        run_dir=run_dir,
        macro_cycle=0,
        invocation_no=1,
        exit_reason="close_with_error",
        exit_detail="",
        code_id="x",
    )
    result = json.loads(path.read_text(encoding="utf-8"))
    assert result["proposals"] == [] and result["claimed_summary"] is None


def test_kernel_exit_hook_materializes_on_kernel_departure(tmp_path: Path):
    """KERNEL→CLOSE（跨外层出槽）触发出口物化＋事件；KERNEL 内部边不触发。"""
    from msagent.tuner_orchestrator.phases import model as pm

    run_dir = _seed_kernel_invocation(
        tmp_path,
        verdicts=[
            {
                "reason": "r1",
                "round_directive": {"directive": "keep"},
                "derived_state": {"cumulative_gain_vs_baseline_pct": 3.0},
            }
        ],
    )
    coordinator = _coordinator_at(run_dir, pm.PROFILE)
    try:
        # 先走一次真实的「跨外层进 KERNEL」边，让 history 里有这次调起的
        # 记录（_slot_invocation_count 单源于 history，不能直接起手就在
        # KERNEL 内层——那样一次调起都没记，计数会是 0 不是 1）；随后手摆
        # phase 到 DECIDE，模拟内层机已经自己跑到了终态（内层边不动计数，
        # 不需要逐条真走）
        _apply(
            coordinator, pm.PROFILE, pm.E_PRIME_REPROFILE, pm.ExitReason.PROFILE_READY
        )
        coordinator.machine.state.phase = pm.DECIDE
        _apply(coordinator, pm.DECIDE, pm.CLOSE, pm.ExitReason.STOP_GOAL_REACHED)
        assert coordinator.machine.phase == pm.CLOSE
        result_path = kernel_round_dir(run_dir, 0, 1) / "kernel_result.json"
        assert result_path.is_file()
        events = coordinator.store.events(event_type="kernel_result_materialized")
        assert events and events[0]["payload"]["status"] == "completed"
        assert events[0]["payload"]["exit_reason"] == "stop_goal_reached"
    finally:
        coordinator.close()

    # KERNEL 内部边（E′→F）不出槽——零物化
    run_dir2 = _seed_kernel_invocation(tmp_path / "second")
    coordinator = _coordinator_at(run_dir2, pm.E_PRIME_REPROFILE)
    try:
        _apply(coordinator, pm.E_PRIME_REPROFILE, pm.F_DISTILL, pm.ExitReason.DISTILLED)
        assert not (
            kernel_round_dir(run_dir2, 0, 1) / "kernel_result.json"
        ).exists()
        assert coordinator.store.events(event_type="kernel_result_materialized") == []
    finally:
        coordinator.close()


# ------------------------------------------------ b10：一份契约的往返证明


def test_kernel_result_round_trips_the_domain_result_validator(tmp_path: Path):
    """多 agent 一份契约（不变式：槽位族共用 schema）——impl A 物化的
    kernel result 过域侧验账器词表门（schema 面＋分型纪律：KERNEL＝
    提议型 grant null，回账不带拆支面）。"""
    from msagent.tuner_orchestrator.domains.verify import verify_domain_result

    run_dir = _seed_kernel_invocation(
        tmp_path,
        verdicts=[
            {
                "reason": "r1",
                "round_directive": {"directive": "keep"},
                "derived_state": {"cumulative_gain_vs_baseline_pct": 3.0},
            }
        ],
        best={
            "effective_round": 1,
            "cumulative_gain_vs_baseline_pct": 3.0,
            "evidence": ["round-1/redeploy_result.json"],
        },
    )
    result_path = kernel_slot.materialize_kernel_result(
        run_dir=run_dir,
        macro_cycle=0,
        invocation_no=1,
        exit_reason="stop_goal_reached",
        exit_detail="达标收口",
        code_id="x",
    )
    brief = json.loads(
        (kernel_round_dir(run_dir, 0, 1) / "kernel_brief.json").read_text(
            encoding="utf-8"
        )
    )
    result = json.loads(result_path.read_text(encoding="utf-8"))
    errors = verify_domain_result(brief, result)
    assert errors == [], [f"{e.path}.{e.field}: {e.message}" for e in errors]
