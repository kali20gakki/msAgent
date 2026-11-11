"""状态投影与提示词装配测试。

覆盖 `agents/projection.py`（把产物与控制态投成扁平事实）、`agents/prompts.py`
（渲染成交给 AI 会话的文本）与 `tuner handoff-prompt` 子命令。

两类用例：

* **投影取对了事实**——尤其"实际有没有算子级统计"这类**不能按缺失清单反推**的判据，
  以及缺失事实必须被显式列出而不是悄悄省略。
* **渲染给出了可操作的东西**——期望产物、必填字段、下一步命令、本阶段红线齐备；
  非交接阶段也要给出有意义的回答而不是报错。

投影与渲染都是纯函数（投影只读、渲染不读盘），故用例只需在临时目录摆好产物。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from msagent.tuner_orchestrator.agents import context_tools as ct
from msagent.tuner_orchestrator.agents.projection import LoadFact, project
from msagent.tuner_orchestrator.agents.prompts import (
    ROLE_BY_PHASE,
    render_handoff,
    render_role,
)
from msagent.tuner_orchestrator.phases import model as pm
from msagent.tuner_orchestrator.phases import op_machine as om
from msagent.tuner_orchestrator.state.store import StateStore

BASELINE = {
    "throughput_median": 182.4,
    "golden_baseline_consistency": 0.97,
    "bench_lock": {
        "num_prompts": 200,
        "batch_size": 16,
        "input_len": 128,
        "output_len": 32,
        "metric": "output_throughput",
    },
}

INTENT = {
    "mode": "full_loop",
    "goal": {"target_gain_pct": 5.0},
    "budget_minutes": 480,
    "max_rounds": 20,
    "user_goal": "吞吐提升 5%",
}

SELECTED = {
    "op": "token_bin_counts_and_mask_kernel",
    "source": "vllm-ascend",
    "dsl": "triton",
    "status": "selected",
    "score_pct": 13.26,
    "source_path": "/vllm-workspace/vllm-ascend/vllm_ascend/ops/triton/bincount.py",
    "shapes_topn": [["8,157;8,151936", "int64"]],
    "capability": "operator:ops-performance-tuning",
    "suspected_bound": "memory",
}

# 过校验的 tuning_result.json 实样（字段清单与 handoff.HANDOFF_REQUIRED_FIELDS
# 同源；comparison 只查路径形态，文件存在性由谓词层另查）
TUNING_RESULT = {
    "round": 1,
    "op": SELECTED["op"],
    "converged": True,
    "build_failed": False,
    "precision_pass": True,
    "declared_negative": False,
    "op_speedup_pct": 12.5,
    "gain_threshold_pct": 5.0,
    "critic_verdict": "approve",
    "comparison": "round-1/tuning/comparison.md",
}


def make_run(
    tmp_path: Path,
    *,
    baseline: dict | None = None,
    manifest: dict | None = None,
    hotspots: dict | None = None,
    rounds: dict[int, dict] | None = None,
    round_no: int = 1,
) -> Path:
    """入：各产物内容（None 表示该产物不存在）。出：run 目录路径。

    产物按真实落盘位置摆放。**不提供哪份就真的不摆**——投影的价值一半在于如实说出
    缺什么，用例若一律摆齐就验不到那半。
    """
    run_dir = tmp_path / "tuner-demo"
    (run_dir / "state").mkdir(parents=True, exist_ok=True)
    (run_dir / f"round-{round_no}").mkdir(parents=True, exist_ok=True)
    _write(run_dir / "state" / "intent.json", INTENT)
    if baseline is not None:
        (run_dir / "baseline").mkdir(parents=True, exist_ok=True)
        _write(run_dir / "baseline" / "baseline.json", baseline)
    if manifest is not None:
        _write(run_dir / f"round-{round_no}" / "profile_manifest.json", manifest)
    if hotspots is not None:
        _write(run_dir / f"round-{round_no}" / "hotspots.json", hotspots)
    for index, payload in (rounds or {}).items():
        (run_dir / f"round-{index}").mkdir(parents=True, exist_ok=True)
        _write(run_dir / f"round-{index}" / f"round-{index}.json", payload)
    return run_dir


def _write(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _write_nested(path: Path, payload: dict) -> None:
    """``_write`` 的建父目录版——tuning/redeploy 产物在 round 目录的子目录里。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    _write(path, payload)


def manifest_with(loads: dict[str, dict], window: int = 60) -> dict:
    """入：``loads`` 各负载条目。出：采集清单，形态与 profile.validate 落盘一致。"""
    return {
        "round_no": 1,
        "window_seconds": window,
        "code_state_matches": True,
        "loads": loads,
        "deliverables_by_load": {
            name: info.get("present", []) for name, info in loads.items()
        },
    }


# ------------------------------------------------------- 投影取对了事实


def test_projection_reads_baseline_and_intent(tmp_path):
    """基线口径与意图被投进来——它们是后续一切比对的参照。"""
    run_dir = make_run(tmp_path, baseline=BASELINE)
    proj = project(run_dir, phase=pm.ATTRIBUTION, round_no=1)
    assert proj.baseline_throughput == 182.4
    assert proj.golden_consistency == 0.97
    assert proj.bench_lock["batch_size"] == 16
    assert proj.goal["target_gain_pct"] == 5.0


def test_projection_carries_the_unwired_s2d_fields_by_default(tmp_path):
    """v7 S1-1 schema 先落：信箱未读与动态任务清单两字段在投影与 ``get_state``
    序列化面都在场（缺省恒空）。接线窗（S2d 调起契约正式化）只填数据不改契约
    ——投影是唯一开卷文档，schema 若到接线日才补，就要同时动 schema、序列化与
    提示词三处；现在先钉「缺省在场」这一半。"""
    run_dir = make_run(tmp_path, baseline=BASELINE)
    proj = project(run_dir, phase=pm.ATTRIBUTION, round_no=1)
    assert proj.inbox_unread == ()
    assert proj.dynamic_tasks == ()
    state = ct.get_state(run_dir, phase=pm.ATTRIBUTION, round_no=1)
    assert state["inbox_unread"] == []
    assert state["dynamic_tasks"] == []


def test_operator_stats_judged_by_present_not_missing(tmp_path):
    """ "实际有没有算子级统计"按已落盘清单判，不按缺失清单反推。

    被判为 prefill 型的负载只要求时间线级交付件，算子级统计从一开始就不在它的必需集
    内，故永远不会出现在 `missing` 里。按 `missing` 判会把它当成"有算子级统计"，
    而 AI 照着去找必然空手而归——**"没在缺失列表里"不等于"存在"**。
    """
    manifest = manifest_with(
        {
            "decode_128": {
                "ok": True,
                "parsed": True,
                "missing": [],
                "present": [
                    "trace_view.json",
                    "op_statistic.csv",
                    "kernel_details.csv",
                ],
            },
            "prefill_2048": {
                "ok": True,
                "parsed": True,
                "missing": [],
                "present": ["trace_view.json", "api_statistic.csv", "task_time.csv"],
            },
        }
    )
    run_dir = make_run(tmp_path, baseline=BASELINE, manifest=manifest)
    proj = project(run_dir, phase=pm.ATTRIBUTION, round_no=1)
    by_name = {load.name: load for load in proj.loads}
    assert by_name["decode_128"].has_operator_stats is True
    assert by_name["prefill_2048"].has_operator_stats is False
    # 两者的 missing 都是空——这正是不能按它判的原因
    assert by_name["prefill_2048"].missing == ()


def test_operator_stats_falls_back_to_deliverables_by_load(tmp_path):
    """负载条目没有 present 字段时，退回顶层的 deliverables_by_load。

    两处同源，取其一即可；缺一处不该让判据失效。
    """
    loads = {
        "decode_128": {"ok": True, "parsed": True, "missing": []},
    }
    manifest = manifest_with(loads)
    manifest["deliverables_by_load"] = {"decode_128": ["op_statistic.csv"]}
    run_dir = make_run(tmp_path, baseline=BASELINE, manifest=manifest)
    proj = project(run_dir, phase=pm.ATTRIBUTION, round_no=1)
    assert proj.loads[0].has_operator_stats is True


def test_projection_extracts_selected_candidate_in_full(tmp_path):
    """选中候选带全部调优所需字段（shape 清单、能力映射、疑似 Bound）。"""
    hotspots = {"round": 1, "non_operator": False, "candidates": [SELECTED]}
    run_dir = make_run(tmp_path, baseline=BASELINE, hotspots=hotspots)
    proj = project(run_dir, phase=pm.OPERATOR_TUNING, round_no=1)
    assert proj.selected is not None
    assert proj.selected["op"] == SELECTED["op"]
    assert proj.selected["shapes_topn"] == SELECTED["shapes_topn"]
    assert proj.selected["capability"] == SELECTED["capability"]


def test_projection_lists_candidate_pool_when_nothing_selected(tmp_path):
    """尚未选中时投候选池摘要——归因正要在这份清单上排序。"""
    hotspots = {
        "round": 1,
        "non_operator": False,
        "candidates": [
            {
                "op": f"op{i}",
                "source": "vllm-ascend",
                "dsl": "triton",
                "status": "pending",
                "score_pct": float(20 - i),
            }
            for i in range(20)
        ],
    }
    run_dir = make_run(tmp_path, baseline=BASELINE, hotspots=hotspots)
    proj = project(run_dir, phase=pm.ATTRIBUTION, round_no=1)
    assert proj.selected is None
    assert proj.candidates_total == 20
    # 提示词不是档案：超出上限的给条数，细节由 AI 按需拉取
    assert len(proj.candidates) < 20


def test_carried_pool_renders_reject_provenance_and_ready_pendings(tmp_path):
    """结转候选池的投影与渲染（#32）：exhausted 带"哪轮、为何"，已定位的 pending
    有指引。

    AT 会话没有前轮记忆——只看到一个 exhausted 状态词，它会当成普通的
    "已试过"，无从判断该选谁、哪个不必重定位。渲染必须把出处与下一步说全。
    """
    hotspots = {
        "round": 2,
        "non_operator": False,
        "candidates": [
            {
                "op": "demo_op",
                "source": "vllm-ascend",
                "dsl": "triton",
                "status": "exhausted",
                "score_pct": 13.3,
                "rejected_in_round": 1,
                "reject_reason": "reject_below_threshold",
                "source_path": "/src/demo.py",
                "shapes_topn": [["8,157", "int64"]],
            },
            {
                "op": "other_op",
                "source": "vllm-ascend",
                "status": "pending",
                "score_pct": 9.1,
                "source_path": "/src/other.py",
                "shapes_topn": [["4,64", "int32"]],
            },
        ],
    }
    run_dir = make_run(tmp_path, baseline=BASELINE, hotspots=hotspots, round_no=2)
    proj = project(run_dir, phase=pm.ATTRIBUTION, round_no=2)
    assert proj.candidates[0]["rejected_in_round"] == 1
    assert proj.candidates[0]["reject_reason"] == "reject_below_threshold"
    assert proj.candidates[1]["located"] is True
    text = render_role(proj, "analyst")
    # 被拒出处：状态词之外还有"哪轮、为何"
    assert "第 1 轮调优后被拒：reject_below_threshold" in text
    # 已定位的 pending 直接可辨，指引说全"不重选谁、怎么选下一个"
    assert "已定位" in text
    assert "不要重选" in text
    assert "round-2/hotspots.json" in text


def test_carried_env_or_build_rejection_renders_the_failure_tail(tmp_path):
    """env_or_build 结转条目渲染失败末行与复活指引（#51）。

    真机 AT round-3 实测零语义追究：标签躺在它读过的池条目里而渲染面没有
    ——证据不在渲染面＝不存在。渲染必须把病灶末行与「量具修好即新证据」
    一起给，复活判断才有据可依。
    """
    hotspots = {
        "round": 2,
        "non_operator": False,
        "candidates": [
            {
                "op": "demo_op",
                "source": "vllm-ascend",
                "dsl": "triton",
                "status": "exhausted",
                "score_pct": 11.5,
                "rejected_in_round": 1,
                "reject_reason": "reject_env_or_build",
                "reject_detail": "RuntimeError: ERR02007 kDouble not supported",
                "source_path": "/src/demo.py",
                "shapes_topn": [["8,157", "int64"]],
            }
        ],
    }
    run_dir = make_run(tmp_path, baseline=BASELINE, hotspots=hotspots, round_no=2)
    proj = project(run_dir, phase=pm.ATTRIBUTION, round_no=2)
    text = render_role(proj, "analyst")
    assert "第 1 轮调优后被拒：reject_env_or_build" in text
    assert "失败尾行：RuntimeError: ERR02007 kDouble not supported" in text
    # 软闸的证据定义扩到量具侧：修好量具即新证据，复活配方随渲染给出
    assert "量具修好" in text
    assert "benchmark_files" in text


def test_carried_under_threshold_renders_reading_and_revival_guide(tmp_path):
    """杠下降级条目渲染实测读数与 patch 定位＋复活指引（2a 杠下不丢档）。

    基线失真误杀的甄别（1.95 serial 28：+10.318% 被漂移基线毙掉）靠的就是
    条目里这组数字——读数不在渲染面＝不存在，复活判断无从谈起。
    """
    hotspots = {
        "round": 2,
        "non_operator": False,
        "candidates": [
            {
                "op": "demo_op",
                "source": "vllm-ascend",
                "dsl": "triton",
                "status": "under_threshold",
                "score_pct": 11.5,
                "rejected_in_round": 1,
                "reject_reason": "reject_below_threshold",
                "reject_facts": {
                    "speedup_pct": 10.318,
                    "baseline_us": 630.674,
                    "after_us": 565.601,
                    "edit_round": 2,
                    "patch": "round-1/tuning/demo_op/rounds/2/patch.diff",
                },
                "source_path": "/src/demo.py",
                "shapes_topn": [["8,157", "int64"]],
            }
        ],
    }
    run_dir = make_run(tmp_path, baseline=BASELINE, hotspots=hotspots, round_no=2)
    proj = project(run_dir, phase=pm.ATTRIBUTION, round_no=2)
    assert proj.candidates[0]["reject_facts"]["speedup_pct"] == 10.318
    text = render_role(proj, "analyst")
    assert "under_threshold" in text
    assert "第 1 轮调优后被拒：reject_below_threshold" in text
    assert "实测 10.318%" in text
    assert "基线 630.674µs → 改后 565.601µs" in text
    assert "patch 在 round-1/tuning/demo_op/rounds/2/patch.diff" in text
    # 复活配方随渲染给出：基线重建/占比变化/新 shape 即新证据
    assert "基线重建" in text
    assert "可直接 select 复活重测" in text


def test_rejected_archive_bans_only_non_exempt_candidates(tmp_path):
    """AT-4 判死档案进投影：非豁免拒因逐 op 带轮号与拒因，豁免两类不入。

    真机 1.95 r3 三波复活实锤：判死信息不在初始视野，池条目的
    selection_rationale 是历史记录——agent 以「占比仍最高」为据复活已判死
    候选，select 撞门白烧一场调起额度。投影把禁令清单摆进事实节，取数
    复用门禁的 readmission_ban_reason——口径与门禁永不分叉。
    """
    run_dir = make_run(tmp_path, baseline=BASELINE)
    _write(
        run_dir / "state" / "rejected_ops.json",
        {
            "MatMulV2": {"round": 1, "reason": "reject_declared_negative"},
            "demo_op": {"round": 1, "reason": "reject_env_or_build"},
            "bar_op": {"round": 2, "reason": "reject_below_threshold"},
        },
    )
    proj = project(run_dir, phase=pm.ATTRIBUTION, round_no=2)
    # 豁免两类（env_or_build / below_threshold）可复活，不进禁令清单
    assert [item["op"] for item in proj.readmission_banned] == ["MatMulV2"]
    assert proj.readmission_banned[0]["round"] == 1
    assert proj.readmission_banned[0]["reason"] == "reject_declared_negative"


def test_ban_rendering_is_silent_without_a_non_exempt_archive(tmp_path):
    """档案缺或全豁免时投影留空、渲染面零噪声——禁令条不出场。

    复用「缺失事实要说破、多余事实不出声」的本文件纪律：没有判死候选时
    提示词多一段禁令说明只会稀释真正要看的东西。
    """
    run_dir = make_run(tmp_path, baseline=BASELINE)
    proj = project(run_dir, phase=pm.ATTRIBUTION, round_no=1)
    assert proj.readmission_banned == ()
    assert "已判死" not in render_role(proj, "analyst")
    _write(
        run_dir / "state" / "rejected_ops.json",
        {"demo_op": {"round": 1, "reason": "reject_env_or_build"}},
    )
    proj = project(run_dir, phase=pm.ATTRIBUTION, round_no=2)
    assert proj.readmission_banned == ()
    assert "已判死" not in render_role(proj, "analyst")


def test_banned_candidates_render_as_a_hard_no_on_both_faces(tmp_path):
    """禁令清单在 role 与 handoff 两个渲染面都说破硬禁——新证据救不回。

    两个面共用事实节：b 路径人工交接与 auto 会话拿到同一份禁令，谁都不
    会在撞门后才第一次听说判死；「历史记录不构成复活依据」直接中和
    池条目里陈旧 selection_rationale 的误导面（三波复活都是拿它当证据）。
    """
    run_dir = make_run(tmp_path, baseline=BASELINE)
    _write(
        run_dir / "state" / "rejected_ops.json",
        {"MatMulV2": {"round": 1, "reason": "reject_declared_negative"}},
    )
    proj = project(run_dir, phase=pm.ATTRIBUTION, round_no=2)
    for text in (render_role(proj, "analyst"), render_handoff(proj)):
        assert "`MatMulV2`（第 1 轮被拒：reject_declared_negative）" in text
        # 硬禁说破：豁免外拒因不认新证据，历史 rationale 不构成复活依据
        assert "本 run 内不得再 select" in text
        assert "历史记录" in text
        assert "翻案只能开新 run" in text


def test_bans_render_even_with_a_selected_candidate(tmp_path):
    """有 selected 时结转池整节不渲染，禁令清单仍须在场。

    reject 后的换选型发生在还有 selected 残留的语境里——operator 拿
    「下一候选选谁」的取舍同样要撞 AT-4 门，不能只在撞门后的拒文里
    第一次听说。
    """
    hotspots = {"round": 2, "non_operator": False, "candidates": [SELECTED]}
    run_dir = make_run(tmp_path, baseline=BASELINE, hotspots=hotspots, round_no=2)
    _write(
        run_dir / "state" / "rejected_ops.json",
        {"MatMulV2": {"round": 1, "reason": "reject_declared_negative"}},
    )
    proj = project(run_dir, phase=pm.OPERATOR_TUNING, round_no=2)
    assert proj.selected is not None
    text = render_role(proj, "operator")
    assert "`MatMulV2`（第 1 轮被拒：reject_declared_negative）" in text
    assert "本 run 内不得再 select" in text


def test_pending_proposal_renders_the_gauge_window():
    """量具自爆窗的等待项（#51）：说破「自爆非判决」、带失败末行与修法。

    规划器停派与提示词文案同一函数——窗开时两边都在等修量具，等的东西
    必须长一个样；缺 benchmark_command 的缺参分支不得抢先（窗是更具体
    的等待，先说窗）。
    """
    pending = om.pending_proposal(
        {
            "op_state": om.OP_BASELINE,
            "op_plan": {
                "benchmark_command": ["python", "bench.py"],
                "timing_regex": r"kernel_avg_us=([0-9.]+)",
            },
            "op_bench_window": True,
            "op_bench_tails": (
                "RuntimeError: ERR02007 kDouble not supported",
            ),
        },
        edit_refusal=None,
    )
    assert pending is not None
    assert pending.action == "op.plan"
    assert pending.missing == ("修好的量具（基准命令或其脚本文件）",)
    assert "量具自爆" in pending.why
    assert "ERR02007" in pending.why
    assert "benchmark_files" in pending.why
    # 教的放弃通道：量具修不好时走产物门换次候选，窗不能是死等
    assert "tuning_result" in pending.why
    assert "build_failed" in pending.why


def test_pending_proposal_renders_the_gate_window():
    """净树门拒收窗的等待项（#57）：说破「拒收非判决、树不净重派无用」。

    规划器停派与提示词文案同一函数——窗开时两边都在等回退，等的东西必须
    长一个样；缺 benchmark_command 的缺参分支不得抢先（门没过根本没测到
    量具，窗是更具体的等待，先说窗）。
    """
    pending = om.pending_proposal(
        {
            "op_state": om.OP_BASELINE,
            "op_plan": {
                "benchmark_command": ["python", "bench.py"],
                "timing_regex": r"kernel_avg_us=([0-9.]+)",
            },
            "op_gate_window": True,
            "op_gate_trees": "/va（1 个已跟踪改动：vllm_ascend/utils.py）",
            "op_gate_tails": (
                "基线要求未改动的实现，而工作树 /va 上还有 1 个已跟踪改动",
            ),
        },
        edit_refusal=None,
    )
    assert pending is not None
    assert pending.action == "回退工作树上的已跟踪改动（净树门拒收）"
    assert pending.missing == ("净树",)
    assert "净树门" in pending.why
    assert "edited vs edited" in pending.why
    assert "vllm_ascend/utils.py" in pending.why
    assert "git checkout --" in pending.why
    # 解锁的产出方是树面本身：修完不用再提任何提案，控制面自动重派复测
    assert "自动重派" in pending.why
    # 投影侧不实盘（有章即渲染）的预教：树已净则无需动作——短窗期多渲染
    # 一句「等回退」无害的关键就在这句
    assert "已经干净" in pending.why


def test_projection_renders_the_gate_window_wait_from_the_stamp(tmp_path):
    """投影侧从失败行的章读出净树门窗（#57）——有章即渲染、不实盘。

    「回退」这件事的等待项若只在协调器侧可见，agent 会话收到的还是「在等
    op.plan」：两边互指成环（#51 当年的原始缺口同形）。本用例经真投影链
    （``_pending`` → ``om.gate_failure_state`` → ``pending_proposal``）钉
    键的接线；无章的旧行（装刀前拒收）不渲染。
    """
    from msagent.tuner_orchestrator.state.store import StateStore

    plan = {"benchmark_command": ["python", "bench.py"], "timing_regex": "x=1"}
    run_dir = _seed_operator_run(tmp_path, op_state=om.OP_BASELINE, plan=plan)
    store = StateStore(run_dir, run_dir.name)
    store.create_run(model="demo")
    try:
        _seed_failed_proposal(
            store,
            kind="op.baseline",
            error="基线要求未改动的实现，而工作树 /va 上还有 1 个已跟踪改动",
            error_class="environment",
            origin="coordinator",
            metrics={
                "dirty_tree": "/va",
                "dirty_modified": ["vllm_ascend/utils.py"],
            },
        )
        proj = project(run_dir, phase=pm.OPERATOR_TUNING, round_no=1, store=store)
        text = render_role(proj, "operator")
        assert "净树门" in text
        assert "回退" in text
        assert "vllm_ascend/utils.py" in text
    finally:
        store.close()

    # 无章的旧行（装刀前的 environment 拒收）不入账：等待项回到缺参常态
    run_dir = _seed_operator_run(tmp_path / "neg", op_state=om.OP_BASELINE, plan=plan)
    store = StateStore(run_dir, run_dir.name)
    store.create_run(model="demo")
    try:
        _seed_failed_proposal(
            store,
            kind="op.baseline",
            error="基线要求未改动的实现，而工作树上有已跟踪改动",
            error_class="environment",
            origin="coordinator",
        )
        proj = project(run_dir, phase=pm.OPERATOR_TUNING, round_no=1, store=store)
        text = render_role(proj, "operator")
        assert "净树门" not in text
    finally:
        store.close()


def test_projection_surfaces_schema_errors_of_existing_product(tmp_path):
    """产物已落回但不合规时，投影带上具体字段错误。

    否则提示词只会说"仍在等你"，与真机丢弃 27 条校验错误是同一个问题。
    """
    hotspots = {"candidates": [{"name": "wrong_field"}]}  # 缺 round、op 写成 name
    run_dir = make_run(tmp_path, baseline=BASELINE, hotspots=hotspots)
    proj = project(run_dir, phase=pm.ATTRIBUTION, round_no=1)
    assert proj.product_present is True
    assert proj.schema_errors
    assert any("round" in e for e in proj.schema_errors)
    assert any("op" in e for e in proj.schema_errors)


# ----------------- 交接产物校验错误进 agent 视图（真机 #2：推广 hotspots 先例）
#
# 谓词层早就把三个交接产物的校验错误读进冻结输入；agent 视图却只有 hotspots
# 一条通路——tuning_result / redeploy_result 已落回但不合规时，交付一节照
# "校验通过"陈述，agent 对着坏产物直接 resume、门禁弹回，它手里没有字段级错误。


def test_tuning_phase_surfaces_its_own_products_schema_errors(tmp_path):
    """OT 阶段的校验错误来自 tuning_result.json，字段级可见。"""
    run_dir = make_run(
        tmp_path,
        baseline=BASELINE,
        hotspots={"round": 1, "non_operator": False, "candidates": [SELECTED]},
    )
    _write_nested(
        run_dir / "round-1" / "tuning" / "tuning_result.json",
        {  # round 写错、critic_verdict 与 comparison 缺失
            "round": 2,
            "op": SELECTED["op"],
            "converged": False,
            "build_failed": False,
            "precision_pass": True,
            "op_speedup_pct": 0.0,
            "gain_threshold_pct": 5.0,
        },
    )
    proj = project(run_dir, phase=pm.OPERATOR_TUNING, round_no=1)
    assert proj.product_present is True
    assert any("round" in e for e in proj.schema_errors)
    assert any("critic_verdict" in e for e in proj.schema_errors)


def test_redeploy_phase_surfaces_its_own_products_schema_errors(tmp_path):
    """RD 阶段同理——回灌产物缺项时错误进视图，不静默。"""
    run_dir = make_run(
        tmp_path,
        baseline=BASELINE,
        hotspots={"round": 1, "non_operator": False, "candidates": [SELECTED]},
    )
    _write_nested(run_dir / "round-1" / "redeploy_result.json", {"round": 1})
    proj = project(run_dir, phase=pm.REDEPLOY, round_no=1)
    assert proj.product_present is True
    assert any("rollback_path" in e for e in proj.schema_errors)
    assert any("verification" in e for e in proj.schema_errors)


def test_hotspots_errors_do_not_leak_into_the_tuning_phase(tmp_path):
    """错误随阶段取产物：OT 阶段不把 hotspots 的错误当成自己产物的错误。

    旧通路无差别读 hotspots 进 schema_errors——阶段错了等于把别家产物的字段错误
    摆在"该产物已存在但校验未通过"名下，agent 照着改也过不了门。
    """
    run_dir = make_run(
        tmp_path, baseline=BASELINE, hotspots={"candidates": [{"name": "x"}]}
    )
    _write_nested(run_dir / "round-1" / "tuning" / "tuning_result.json", TUNING_RESULT)
    proj = project(run_dir, phase=pm.OPERATOR_TUNING, round_no=1)
    assert proj.schema_errors == ()


def test_an_unparseable_product_is_not_declared_passing(tmp_path):
    """产物文件在但读不出/解析不了：报"校验未通过"并带上读文件错误。

    照"校验通过"陈述等于让 agent 对着坏文件直接 resume 再撞一次门。
    """
    run_dir = make_run(
        tmp_path,
        baseline=BASELINE,
        hotspots={"round": 1, "non_operator": False, "candidates": [SELECTED]},
    )
    (run_dir / "round-1" / "tuning").mkdir(parents=True, exist_ok=True)
    (run_dir / "round-1" / "tuning" / "tuning_result.json").write_text(
        "{ 坏的", encoding="utf-8"
    )
    proj = project(run_dir, phase=pm.OPERATOR_TUNING, round_no=1)
    assert proj.product_present is True
    assert any("无法读取或解析" in e for e in proj.schema_errors)
    text = render_handoff(proj)
    assert "校验未通过" in text
    assert "校验通过" not in text


def test_a_corrupt_hotspots_file_is_not_declared_passing(tmp_path):
    """hotspots 撞的是同一个洞：解析不了时此前也照"校验通过"陈述。"""
    run_dir = make_run(tmp_path, baseline=BASELINE)
    (run_dir / "round-1" / "hotspots.json").write_text("{ 坏的", encoding="utf-8")
    proj = project(run_dir, phase=pm.ATTRIBUTION, round_no=1)
    assert proj.product_present is True
    assert any("无法读取或解析" in e for e in proj.schema_errors)
    text = render_handoff(proj)
    assert "校验通过" not in text


def test_missing_facts_are_listed_explicitly(tmp_path):
    """本该有而确实没有的事实要被列出，不是悄悄省略。

    提示词里少一段，AI 不会知道那段本该存在；写上"本轮尚无采集清单"它才知道该先取。
    """
    run_dir = make_run(tmp_path)  # 既无基线也无采集清单
    proj = project(run_dir, phase=pm.ATTRIBUTION, round_no=1)
    missing = proj.missing_facts
    assert any("基线吞吐" in item for item in missing)
    assert any("度量口径" in item for item in missing)
    assert any("采集清单" in item for item in missing)


def test_missing_selected_is_reported_in_tuning_phase(tmp_path):
    """调优阶段缺选中候选时要说出来——那是本阶段唯一的输入。"""
    run_dir = make_run(tmp_path, baseline=BASELINE)
    proj = project(run_dir, phase=pm.OPERATOR_TUNING, round_no=1)
    assert any("选中候选" in item for item in proj.missing_facts)


def test_missing_selected_is_reported_in_attribution_too(tmp_path):
    """归因阶段同样要说（真机 1.95 r2 实锤）。

    判死候选被结转标 exhausted 后，池子 schema 合法但无 selected——「缺失事实」
    若不说破，fresh 会话读不出「还差一个 selected」，连判「件已齐」零提案，
    烧掉两个自动调起额度（serial 2/3：24/14 turns 零动作）。
    """
    hotspots = {
        "round": 2,
        "non_operator": False,
        "candidates": [
            {
                "op": "demo_op",
                "source": "vllm-ascend",
                "status": "exhausted",
                "score_pct": 13.3,
                "rejected_in_round": 1,
                "reject_reason": "reject_declared_negative",
            }
        ],
    }
    run_dir = make_run(tmp_path, baseline=BASELINE, hotspots=hotspots, round_no=2)
    proj = project(run_dir, phase=pm.ATTRIBUTION, round_no=2)
    assert proj.selected is None
    assert any("选中候选" in item for item in proj.missing_facts)


def test_non_operator_pool_is_not_missing_a_selection(tmp_path):
    """non_operator=true 的池子合法无 selected——那不是缺件，不得误报。"""
    hotspots = {
        "round": 1,
        "non_operator": True,
        "candidates": [
            {"op": "demo_op", "source": "vllm", "status": "pending", "score_pct": 9.9}
        ],
    }
    run_dir = make_run(tmp_path, baseline=BASELINE, hotspots=hotspots)
    proj = project(run_dir, phase=pm.ATTRIBUTION, round_no=1)
    assert proj.non_operator is True
    assert not any("选中候选" in item for item in proj.missing_facts)
    # 交接提示词面同样放行：非算子瓶颈的合法产物走「直接 resume」原句
    text = render_handoff(proj)
    assert "直接执行下方 resume 即可" in text


def test_attribution_prompt_says_a_valid_pool_still_needs_a_selection(tmp_path):
    """schema 合法 ≠ 阶段完成（真机 1.95 r2 实锤）。

    无 selected 的归因池若照旧教 agent「直接 resume 即可」，它就照做收工零提案
    ——交付一节必须把 AT-3 缺口说破，并指明该干什么（select 一个 pending 或
    按复活条款重选）。
    """
    hotspots = {
        "round": 2,
        "non_operator": False,
        "candidates": [
            {
                "op": "demo_op",
                "source": "vllm-ascend",
                "status": "exhausted",
                "score_pct": 13.3,
                "rejected_in_round": 1,
                "reject_reason": "reject_declared_negative",
            },
            {
                "op": "other_op",
                "source": "vllm-ascend",
                "status": "pending",
                "score_pct": 9.1,
                "source_path": "/src/other.py",
                "shapes_topn": [["4,64", "int32"]],
            },
        ],
    }
    run_dir = make_run(tmp_path, baseline=BASELINE, hotspots=hotspots, round_no=2)
    proj = project(run_dir, phase=pm.ATTRIBUTION, round_no=2)
    # auto 会话面（render_role）：缺失事实直达事实节——serial 4 读得到「还差
    # 一个 selected」这一现在时真相，不再被上一场的收尾说明带偏
    role_text = render_role(proj, "analyst")
    assert "本轮选中候选" in role_text
    # 交接面（render_handoff）：不得再教「直接 resume 即可」
    text = render_handoff(proj)
    assert "尚无 selected 候选" in text
    assert "控制面在等 selected" in text
    assert "直接执行下方 resume 即可" not in text


def test_attribution_prompt_with_a_selection_keeps_the_passing_line(tmp_path):
    """有 selected 的合法池照旧——反向对照，防把正常重入也拦下。"""
    hotspots = {"round": 2, "non_operator": False, "candidates": [SELECTED]}
    run_dir = make_run(tmp_path, baseline=BASELINE, hotspots=hotspots, round_no=2)
    proj = project(run_dir, phase=pm.ATTRIBUTION, round_no=2)
    text = render_handoff(proj)
    assert "直接执行下方 resume 即可" in text
    assert "尚无 selected 候选" not in text
    role_text = render_role(proj, "analyst")
    assert "本轮选中候选" not in role_text


def test_projection_collects_round_history(tmp_path):
    """历史各轮的收益与裁决被投进来，且按轮号升序。"""
    rounds = {
        1: {
            "round": 1,
            "selected_op": "opA",
            "action": "keep",
            "status": "active",
            "e2e": {"gain_vs_baseline_pct": 7.3, "gain_vs_last_effective_pct": 7.3},
        },
        2: {
            "round": 2,
            "selected_op": "opB",
            "action": "rollback",
            "status": "active",
            "e2e": {"gain_vs_baseline_pct": 5.1, "gain_vs_last_effective_pct": -2.0},
        },
    }
    run_dir = make_run(tmp_path, baseline=BASELINE, rounds=rounds, round_no=2)
    proj = project(run_dir, phase=pm.ATTRIBUTION, round_no=2)
    assert [r.round_no for r in proj.rounds] == [1, 2]
    assert proj.rounds[1].action == "rollback"
    assert proj.rounds[1].gain_vs_last_effective_pct == -2.0


def test_projection_tolerates_corrupt_products(tmp_path):
    """产物损坏时对应字段留空而不抛异常。

    投影失败会让整段提示词无法生成，那时使用者连"缺什么"都看不到。
    """
    run_dir = make_run(tmp_path)
    (run_dir / "baseline").mkdir(parents=True, exist_ok=True)
    (run_dir / "baseline" / "baseline.json").write_text("{ 坏的", encoding="utf-8")
    proj = project(run_dir, phase=pm.ATTRIBUTION, round_no=1)
    assert proj.baseline_throughput is None


def test_projection_reads_store_facts(tmp_path):
    """给了控制态时补上模型名与待决审批。"""
    run_dir = make_run(tmp_path, baseline=BASELINE)
    store = StateStore(run_dir, "tuner-demo")
    store.create_run(model="Qwen2.5-Coder-0.5B")
    store.request_approval("ap-1", "CANN_CLONE", {"repo": "cann-ops"})
    try:
        proj = project(run_dir, phase=pm.ATTRIBUTION, round_no=1, store=store)
    finally:
        store.close()
    assert proj.model == "Qwen2.5-Coder-0.5B"
    assert proj.pending_approvals


def test_projection_reads_denial_history(tmp_path):
    """被拒历史被投进来——它是 AI 自纠的依据。"""
    run_dir = make_run(tmp_path, baseline=BASELINE)
    store = StateStore(run_dir, "tuner-demo")
    store.create_run(model="demo")
    store.append_event(
        "policy_denial",
        {
            "rule": "coordinator_managed_action",
            "hint": "用 REQUEST",
            "action_name": "bench.perf",
        },
    )
    try:
        proj = project(run_dir, phase=pm.ATTRIBUTION, round_no=1, store=store)
    finally:
        store.close()
    assert proj.denials and proj.denials[-1]["rule"] == "coordinator_managed_action"


# ------------------------------------------------------- 渲染给出可操作的东西


def _handoff(tmp_path, phase, **kwargs) -> str:
    run_dir = make_run(tmp_path, baseline=BASELINE, **kwargs)
    return render_handoff(project(run_dir, phase=phase, round_no=1))


def test_handoff_prompt_states_product_fields_and_next_command(tmp_path):
    """交接提示词三件齐备：期望产物、必填字段、下一步命令。

    缺任一件，使用者就得回去翻文档——而契约放错地方正是真机 27 条字段名错误的根因。
    """
    text = _handoff(
        tmp_path,
        pm.OPERATOR_TUNING,
        hotspots={"round": 1, "non_operator": False, "candidates": [SELECTED]},
    )
    assert "round-1/tuning/tuning_result.json" in text
    assert "critic_verdict" in text and "converged" in text
    assert "msagent tuner resume" in text


def test_handoff_prompt_names_the_role_and_its_file(tmp_path):
    """指明角色并指向角色说明——纪律在那边，本提示词只给本轮事实。"""
    text = _handoff(tmp_path, pm.ATTRIBUTION)
    assert "analyst" in text
    assert "roles/analyst.md" in text


def test_handoff_prompt_warns_which_load_lacks_operator_stats(tmp_path):
    """只有时间线产物的负载要明确标出，别让 AI 在那里找算子占比。"""
    manifest = manifest_with(
        {
            "decode_128": {
                "ok": True,
                "parsed": True,
                "missing": [],
                "present": ["op_statistic.csv", "kernel_details.csv"],
            },
            "prefill_2048": {
                "ok": True,
                "parsed": True,
                "missing": [],
                "present": ["trace_view.json", "task_time.csv"],
            },
        }
    )
    text = _handoff(tmp_path, pm.ATTRIBUTION, manifest=manifest)
    assert "只有时间线级产物" in text
    assert "别在这里找算子占比" in text


def test_handoff_prompt_shows_schema_errors_and_says_not_to_redo(tmp_path):
    """产物不合规时列出字段错误，并说明不必重做分析。

    照字段改正与重做一遍分析，代价差一个数量级。
    """
    text = _handoff(tmp_path, pm.ATTRIBUTION, hotspots={"candidates": [{"name": "x"}]})
    assert "校验未通过" in text
    assert "不必重做分析" in text


def test_handoff_prompt_truncates_long_error_lists(tmp_path):
    """错误条数多时截断并指向事件流，不把命令行冲掉。"""
    candidates = [{"name": f"op{i}"} for i in range(20)]
    text = _handoff(tmp_path, pm.ATTRIBUTION, hotspots={"candidates": candidates})
    assert "另有" in text and "events/events.jsonl" in text


def test_handoff_prompt_shows_tuning_result_errors_in_the_tuning_phase(tmp_path):
    """OT 阶段的字段错误进交接提示词——与 hotspots 同一条反馈通路（真机 #2）。"""
    run_dir = make_run(
        tmp_path,
        baseline=BASELINE,
        hotspots={"round": 1, "non_operator": False, "candidates": [SELECTED]},
    )
    _write_nested(
        run_dir / "round-1" / "tuning" / "tuning_result.json",
        {  # 缺 critic_verdict 与 comparison
            "round": 1,
            "op": SELECTED["op"],
            "converged": False,
            "build_failed": False,
            "precision_pass": True,
            "op_speedup_pct": 0.0,
            "gain_threshold_pct": 5.0,
        },
    )
    text = render_handoff(project(run_dir, phase=pm.OPERATOR_TUNING, round_no=1))
    assert "校验未通过" in text
    assert "校验通过" not in text
    assert "critic_verdict" in text
    assert "不必重做分析" in text


def test_handoff_prompt_declares_a_valid_tuning_result_passing(tmp_path):
    """产物过了校验才陈述"校验通过"——OT 阶段此前从未校验过自己的产物。"""
    run_dir = make_run(
        tmp_path,
        baseline=BASELINE,
        hotspots={"round": 1, "non_operator": False, "candidates": [SELECTED]},
    )
    _write_nested(run_dir / "round-1" / "tuning" / "tuning_result.json", TUNING_RESULT)
    text = render_handoff(project(run_dir, phase=pm.OPERATOR_TUNING, round_no=1))
    assert "校验通过" in text
    assert "校验未通过" not in text


def test_handoff_prompt_lists_missing_facts(tmp_path):
    """缺失的事实在提示词里被明说是"确实没有"，而非留白。"""
    run_dir = make_run(tmp_path)
    text = render_handoff(project(run_dir, phase=pm.ATTRIBUTION, round_no=1))
    assert "确实没有" in text
    assert "不是漏写" in text


def test_handoff_prompt_carries_phase_specific_redlines(tmp_path):
    """红线按阶段给：调优阶段提 converged 与改动落在哪，回灌阶段提防自杀纪律。

    这条用例原本断言调优红线里出现 "worktree"。**那个 worktree 不存在**——全仓没有
    任何代码创建它，也没有任何地方告诉 agent 它在哪，而实际改动落在配置解析出的
    工程仓里。于是这条断言守住的是一句不真的话：它只保证那个词还在，不保证它指向
    任何东西。批次 4 把这件事定成"原地改 + 可靠撤销"，断言随之改成验真正的约束。
    """
    tuning = _handoff(tmp_path / "a", pm.OPERATOR_TUNING)
    assert "converged" in tuning
    assert "工程仓原地" in tuning, "要说清改动落在哪棵树上"
    assert "git diff" in tuning, "要说清本轮 patch 由控制面从那棵树生成"
    redeploy = _handoff(tmp_path / "b", pm.REDEPLOY)
    assert "pkill -f" in redeploy and "verification" in redeploy


def test_handoff_prompt_mentions_pending_approvals(tmp_path):
    """有待决审批时要说——相关动作在批准前不会执行。"""
    run_dir = make_run(tmp_path, baseline=BASELINE)
    store = StateStore(run_dir, "tuner-demo")
    store.create_run(model="demo")
    store.request_approval("ap-2", "GLOBAL_INSTALL", {})
    try:
        text = render_handoff(
            project(run_dir, phase=pm.REDEPLOY, round_no=1, store=store)
        )
    finally:
        store.close()
    assert "待决审批" in text


@pytest.mark.parametrize("phase", [pm.PREFLIGHT, pm.BASELINE, pm.PROFILE, pm.DECIDE])
def test_non_handoff_phase_gets_a_meaningful_answer(tmp_path, phase):
    """非交接阶段也给有意义的回答，不是报错。

    使用者在任意时刻敲这个命令都该得到答案——"该阶段由控制面执行"本身就是答案。
    """
    text = _handoff(tmp_path, phase)
    assert "由控制面执行" in text
    assert "msagent tuner resume" in text


def test_role_prompt_renders_proposable_actions(tmp_path):
    """循环内角色的提示词渲染可提案动作与证据要求。

    只渲染当前够得着的——提示词里出现一个不可提案的动作，它就会去提然后被拒。
    """
    run_dir = make_run(tmp_path, baseline=BASELINE)
    text = render_role(project(run_dir, phase=pm.ATTRIBUTION, round_no=1), "analyst")
    assert "attribution.select" in text
    assert "score_pct" in text  # 证据要求
    assert "bench.perf" not in text  # 不可提案的不渲染
    assert "REQUEST" in text  # 但要告诉它怎么取度量结果


def test_eprime_segment_renders_the_distillation_face(tmp_path):
    """E′ 段（segment="eprime"）的任务句与 skill 节换副面孔（v7 S3d）。

    任务句蒸**证据**（结构判读蒸馏→``attribution.distill``），skill 节从
    「按其微流程严格执行」翻成「G 段微流程参考、本段不执行」——同一角色
    两段各自看到自己的活，谁也不会顺手把对面那份干了。
    """
    run_dir = make_run(tmp_path, baseline=BASELINE)
    proj = project(run_dir, phase=pm.ATTRIBUTION, round_no=1)
    text = render_role(proj, "analyst", segment="eprime")
    assert "结构判读蒸馏" in text
    assert "attribution.distill" in text
    assert "你的活是蒸馏不是判断" in text
    assert "skill 参考（G 段微流程，本段不按它执行）" in text
    assert "本段不执行" in text
    # G 段的执行指令不进 E′ 段——微流程是 G 的判断面，不是 E′ 的执行清单
    assert "按其微流程严格执行" not in text
    assert "能力映射是硬要求" not in text


def test_g_segment_prompt_face_is_unchanged_by_segmentation(tmp_path):
    """缺省段（None）＝G 段：判断句与 skill 执行指令原样——分段不回染既有面。

    ``attribution.distill`` 会出现在 G 段的可提案动作表里（相位动作表两段
    共用）——已照录的容忍面：任务句导向已把两段分开，动作本身过 schema 门、
    可审计；S4b-7 相位迁移时自然收口。
    """
    run_dir = make_run(tmp_path, baseline=BASELINE)
    proj = project(run_dir, phase=pm.ATTRIBUTION, round_no=1)
    text = render_role(proj, "analyst")
    # E′ 任务句不进 G 段——「轻量程序档已跑过」是 E′ 句独有片段；「结构判读
    # 蒸馏」字样会经动作表里的 distill 描述出现（相位动作表两段共用，合法）
    assert "轻量程序档已跑过" not in text
    assert "判断瓶颈在哪" in text, "G 段判断句照旧开场"
    assert "attribution.select" in text, "G 段判断面原样"
    assert "按其微流程严格执行" in text
    assert "能力映射是硬要求" in text


def test_eprime_segment_falls_back_to_g_sentence_off_table(tmp_path):
    """段键拼错的防御面：eprime 段打在没上 E′ 表的相位上，任务句回 G 句
    而不是空任务或崩溃——回退不吞错，值得一眼看出（v1 只有 ATTRIBUTION
    有 E′ 段）。"""
    run_dir = make_run(
        tmp_path,
        baseline=BASELINE,
        hotspots={"round": 1, "non_operator": False, "candidates": [SELECTED]},
    )
    proj = project(run_dir, phase=pm.OPERATOR_TUNING, round_no=1)
    text = render_role(proj, "operator", segment="eprime")
    assert "结构判读蒸馏" not in text, "E′ 句不上表即不渲染"
    assert "对选中的那一个算子做调优" in text, "回退到 G 段任务句"


def test_role_prompt_renders_denial_history(tmp_path):
    """被拒历史进角色提示词，供自纠。"""
    run_dir = make_run(tmp_path, baseline=BASELINE)
    store = StateStore(run_dir, "tuner-demo")
    store.create_run(model="demo")
    store.append_event(
        "policy_denial",
        {"rule": "action_not_in_phase", "hint": "本阶段可提案：attribution.select"},
    )
    try:
        text = render_role(
            project(run_dir, phase=pm.ATTRIBUTION, round_no=1, store=store), "analyst"
        )
    finally:
        store.close()
    assert "action_not_in_phase" in text


def test_role_and_handoff_share_the_same_facts(tmp_path):
    """两种渲染共用同一份投影，故"人看到的契约"与"agent 收到的契约"不会分叉。"""
    run_dir = make_run(
        tmp_path,
        baseline=BASELINE,
        hotspots={"round": 1, "non_operator": False, "candidates": [SELECTED]},
    )
    proj = project(run_dir, phase=pm.OPERATOR_TUNING, round_no=1)
    handoff_text = render_handoff(proj)
    role_text = render_role(proj, "operator")
    for fragment in (SELECTED["op"], "182.4", SELECTED["source_path"]):
        assert fragment in handoff_text and fragment in role_text


def test_every_handoff_phase_has_a_role_and_task(tmp_path):
    """每个交接阶段都要有角色与一句话任务，否则提示词开头是空的。"""
    from msagent.tuner_orchestrator.agents.prompts import TASK_BY_PHASE
    from msagent.tuner_orchestrator.phases import handlers

    assert handlers.HANDOFF_PHASES <= set(ROLE_BY_PHASE)
    assert handlers.HANDOFF_PHASES <= set(TASK_BY_PHASE)


def test_load_fact_has_operator_stats_is_pure():
    """判据只看 present，不看 ok/parsed——交付件齐备与有算子级统计是两件事。"""
    timeline_only = LoadFact(
        name="prefill", ok=True, parsed=True, present=("trace_view.json",)
    )
    assert timeline_only.has_operator_stats is False
    with_stats = LoadFact(
        name="decode", ok=False, parsed=False, present=("kernel_details.csv",)
    )
    assert with_stats.has_operator_stats is True


def test_load_fact_analysis_files_follow_canon_and_skip_byproducts():
    """在场分析件按 canon 序投出；解析伴件（analyse.done、*.db）不投。

    skill 线直接读 raw 目录、什么在场读什么；编排线 analyst 只看得见渲染面——
    ``analysis_files`` 是两线视野对齐的载体，伴件混进去会引导 agent 去啃原始 db。
    """
    from msagent.tuner_orchestrator.executors.profiling import ANALYTICAL_DELIVERABLES

    # 必需集必须是 canon 的子集——canon 缺了必需件就不是「视野对齐」是「放水」
    required = {
        "trace_view.json",
        "op_statistic.csv",
        "kernel_details.csv",
        "api_statistic.csv",
        "task_time.csv",
    }
    assert required <= set(ANALYTICAL_DELIVERABLES)
    # 通信数据源三件必须在 canon 里——27B 教训的正面修复对象
    assert "communication.json" in ANALYTICAL_DELIVERABLES
    assert "communication_matrix.json" in ANALYTICAL_DELIVERABLES
    assert "step_trace_time.csv" in ANALYTICAL_DELIVERABLES

    # present 取 1.95 真机 decode 窗 raw 目录实录（含伴件）
    load = LoadFact(
        name="decode_128",
        ok=True,
        parsed=True,
        present=(
            "analyse.done",
            "analysis.db",
            "api_statistic.csv",
            "ascend_pytorch_profiler_0.db",
            "communication.json",
            "communication_matrix.json",
            "kernel_details.csv",
            "operator_details.csv",
            "op_statistic.csv",
            "step_trace_time.csv",
            "task_time.csv",
            "trace_view.json",
        ),
    )
    assert load.analysis_files == (
        "trace_view.json",
        "op_statistic.csv",
        "kernel_details.csv",
        "operator_details.csv",
        "communication.json",
        "communication_matrix.json",
        "step_trace_time.csv",
        "api_statistic.csv",
        "task_time.csv",
    )


def test_attribution_prompt_pins_multi_source_ranking_and_lists_files(tmp_path):
    """归因提示词钉死多源排行口径，并投出各负载的在场分析件清单。

    27B 真机教训：机器渲染面只提 op_statistic/kernel_details（「按它排算子耗时
    占比」）时，agent 守「op_statistic 为唯一依据」窄口径，通信热点整族缺席
    （top-12 门槛仅 1.07%，decode 窗 hcom 实传约 3.3% 本可排次席）。修后面必须
    同时带三样：多源口径注记、通信数据源语义、在场文件清单。
    """
    manifest = manifest_with(
        {
            "decode_128": {
                "ok": True,
                "parsed": True,
                "missing": [],
                "present": [
                    "communication.json",
                    "communication_matrix.json",
                    "kernel_details.csv",
                    "op_statistic.csv",
                    "step_trace_time.csv",
                    "trace_view.json",
                ],
            },
            "prefill_2048": {
                "ok": True,
                "parsed": True,
                "missing": [],
                "present": ["trace_view.json", "api_statistic.csv", "task_time.csv"],
            },
        }
    )
    run_dir = make_run(tmp_path, baseline=BASELINE, manifest=manifest)
    text = render_role(project(run_dir, phase=pm.ATTRIBUTION, round_no=1), "analyst")

    # 多源口径注记与通信数据源语义进渲染面
    assert "零通信行" in text
    assert "COMMUNICATION" in text
    assert "不得以 op_statistic 单源排行" in text
    # 在场分析件清单投出：communication 件必须可见（此前不在渲染面＝27B 缺席根因）
    assert "在场分析件" in text
    assert "communication.json" in text
    # prefill 型注记保留原判据，并补时间线可定性一条
    assert "别在这里找算子占比" in text

    # 任务句（交接/提案两形态）同带口径 pin——机器面与任务面一条纪律
    from msagent.tuner_orchestrator.agents.prompts import (
        ROLE_TASK_BY_PHASE,
        TASK_BY_PHASE,
    )

    assert "零通信行" in TASK_BY_PHASE[pm.ATTRIBUTION]
    assert "不得单源排行" in TASK_BY_PHASE[pm.ATTRIBUTION]
    assert "零通信行" in ROLE_TASK_BY_PHASE[pm.ATTRIBUTION]
    assert "不得单源排行" in ROLE_TASK_BY_PHASE[pm.ATTRIBUTION]


# ------------------------------------------- S3c E′ 共享先验进 G 的视野


def _seed_neutral(run_dir: Path) -> None:
    """经 :func:`distill.write_neutral` 落一份过门的中性文件——合成件不绕
    写侧词表门（与真机脊柱同一落盘路径）。"""
    from msagent.tuner_orchestrator.executors import distill

    distill.write_neutral(
        run_dir,
        1,
        {
            "mode": "lightweight",
            "top_n": [
                {
                    "name": "GroupedMatmul",
                    "score_pct": 40.0,
                    "evidence": [
                        "decode_128·rank0_1_ascend_pt: AI_Core 占比 40.00%"
                        "（op_shape_topn.csv 跨 shape 聚合：总耗时 400.0ms、"
                        "调用 1000 次）"
                    ],
                },
                {
                    "name": "hcom_all_reduce_and_all_gather",
                    "score_pct": 20.0,
                    "evidence": [
                        "decode_128·rank0_1_ascend_pt: 通信占比 20.00%"
                        "（kernel_details.csv 通信行聚合：busy 1000.0ms）"
                    ],
                },
            ],
            "notes": ["披露一：方法面"],
        },
    )


def test_neutral_prior_is_projected_and_rendered_for_attribution(tmp_path):
    """S3c：E′ 共享先验进投影与交接/提案两形态提示词——先验读数、逐面证据
    行、方法披露全渲染；「不是选型结论」的框与读数同场（共享先验不共享
    判断权——框丢了，先验就会被当成答案）。"""
    manifest = manifest_with(
        {
            "decode_128": {
                "ok": True,
                "parsed": True,
                "missing": [],
                "present": ["op_statistic.csv", "kernel_details.csv"],
            }
        }
    )
    run_dir = make_run(tmp_path, baseline=BASELINE, manifest=manifest)
    _seed_neutral(run_dir)

    proj = project(run_dir, phase=pm.ATTRIBUTION, round_no=1)
    assert proj.hotspots_prior is not None
    assert proj.hotspots_prior["mode"] == "lightweight"
    assert proj.hotspots_prior["top_n"][0]["name"] == "GroupedMatmul"

    for rendered in (
        render_handoff(proj),
        render_role(proj, "analyst"),
    ):
        assert "E′ 共享先验" in rendered
        assert "不是选型结论" in rendered
        assert "GroupedMatmul" in rendered
        assert "hcom_all_reduce_and_all_gather" in rendered
        # 证据行带来源（负载·rank 与账本文件）——判读者据此可回查原料
        assert "op_shape_topn.csv" in rendered
        assert "披露一：方法面" in rendered


def test_neutral_prior_and_candidates_flow_coexist(tmp_path):
    """双写期一致性：老 candidates 形态 ``hotspots.json`` 与新中性文件并存，
    分源分义——selected/candidates 投影与渲染不受先验在场影响（既有消费者
    零改动）。"""
    run_dir = make_run(
        tmp_path,
        baseline=BASELINE,
        hotspots={"candidates": [SELECTED]},
    )
    _seed_neutral(run_dir)

    proj = project(run_dir, phase=pm.ATTRIBUTION, round_no=1)
    assert proj.candidates_total == 1
    assert proj.selected is not None and proj.selected["op"] == SELECTED["op"]
    assert proj.hotspots_prior is not None

    text = render_handoff(proj)
    assert "本轮选中的算子" in text
    assert "E′ 共享先验" in text, "selected 在场不挤掉先验节"


def test_neutral_prior_absence_is_explicit_for_attribution_only(tmp_path):
    """缺席说缺席（「显式列出而非省略」）：无中性文件的 run，归因提示词带
    显式缺席行——AI 才知道先验本该在场、该回到原料自判；非归因相不渲染
    该节（先验是归因相的共享证据）。"""
    run_dir = make_run(tmp_path, baseline=BASELINE)

    proj = project(run_dir, phase=pm.ATTRIBUTION, round_no=1)
    assert proj.hotspots_prior is None
    text = render_handoff(proj)
    assert "E′ 共享先验" in text
    assert "无中性热点先验" in text

    other = project(run_dir, phase=pm.REDEPLOY, round_no=1)
    assert "E′ 共享先验" not in render_handoff(other)


# ------------------------------------------- 真机反馈补齐的五类事实


def test_projection_gives_physical_paths_of_deliverables(tmp_path):
    """交付件的物理路径要给出——rank 目录名带 PID 与时间戳，不给路径 AI 得自己 find。"""
    run_dir = tmp_path / "tuner-demo"
    rank = (
        run_dir
        / "round-1"
        / "profiling"
        / "decode_128"
        / "raw"
        / "rank0_16047_20261019082550393_ascend_pt"
        / "ASCEND_PROFILER_OUTPUT"
    )
    rank.mkdir(parents=True)
    make_run(
        tmp_path,
        baseline=BASELINE,
        manifest=manifest_with(
            {
                "decode_128": {
                    "ok": True,
                    "parsed": True,
                    "missing": [],
                    "present": ["op_statistic.csv"],
                }
            }
        ),
    )
    proj = project(run_dir, phase=pm.ATTRIBUTION, round_no=1)
    assert proj.loads[0].output_dirs
    assert "rank0_16047" in proj.loads[0].output_dirs[0]
    assert "ASCEND_PROFILER_OUTPUT" in render_handoff(proj)


def test_truncated_ranks_are_dropped_from_attribution_input(tmp_path):
    """【刀③ 刀D】截断 rank 摘出归因输入：output_dirs 不渲染、截断事实进提示词。

    名单来自 manifest（采集校验的判定），投影不重算——两处各判一套必漂移。
    数据不删：盘上仍在，manifest 的 rank_completeness 留判定依据。
    """
    run_dir = tmp_path / "tuner-demo"
    ranks = [
        "rank0_16047_20261019082550393_ascend_pt",
        "rank1_16048_20261019082550393_ascend_pt",
        "rank2_16049_20261019082550393_ascend_pt",
    ]
    for rank in ranks:
        (
            run_dir
            / "round-1"
            / "profiling"
            / "decode_128"
            / "raw"
            / rank
            / "ASCEND_PROFILER_OUTPUT"
        ).mkdir(parents=True)
    manifest = manifest_with(
        {
            "decode_128": {
                "ok": True,
                "parsed": True,
                "missing": [],
                "present": [
                    "trace_view.json",
                    "op_statistic.csv",
                    "kernel_details.csv",
                ],
                "rank_completeness": {
                    "basis": "kernel_details.csv:rows",
                    "signals": {ranks[0]: 517, ranks[1]: 512, ranks[2]: 139},
                    "truncated": [ranks[2]],
                    "note": "跨 rank 信号分叉——rank2 记 truncated",
                },
            }
        }
    )
    make_run(tmp_path, baseline=BASELINE, manifest=manifest)
    proj = project(run_dir, phase=pm.ATTRIBUTION, round_no=1)
    load = proj.loads[0]
    assert load.truncated_ranks == (ranks[2],)
    assert load.rank_note
    # 摘出＝归因输入面不再给出被摘 rank 的交付件路径
    assert load.output_dirs == (
        f"round-1/profiling/decode_128/raw/{ranks[0]}/ASCEND_PROFILER_OUTPUT",
        f"round-1/profiling/decode_128/raw/{ranks[1]}/ASCEND_PROFILER_OUTPUT",
    )
    text = render_role(proj, "analyst")
    assert "采集截断" in text
    assert ranks[2] in text
    # 提示词要 AI 把截断事实转录进 hotspots.json 的 notes 段（机器不代写产物）
    assert "notes" in text


def test_clean_manifest_renders_all_ranks_without_truncation_warning(tmp_path):
    """双向对照：无截断块的清单照旧渲染全部 rank，提示词无截断告警——
    门只对真截断出生，齐整数据不被搅扰。"""
    run_dir = tmp_path / "tuner-demo"
    ranks = [
        "rank0_16047_20261019082550393_ascend_pt",
        "rank1_16048_20261019082550393_ascend_pt",
        "rank2_16049_20261019082550393_ascend_pt",
    ]
    for rank in ranks:
        (
            run_dir
            / "round-1"
            / "profiling"
            / "decode_128"
            / "raw"
            / rank
            / "ASCEND_PROFILER_OUTPUT"
        ).mkdir(parents=True)
    manifest = manifest_with(
        {
            "decode_128": {
                "ok": True,
                "parsed": True,
                "missing": [],
                "present": ["op_statistic.csv", "kernel_details.csv"],
            }
        }
    )
    make_run(tmp_path, baseline=BASELINE, manifest=manifest)
    proj = project(run_dir, phase=pm.ATTRIBUTION, round_no=1)
    load = proj.loads[0]
    assert load.truncated_ranks == ()
    assert load.rank_note is None
    assert len(load.output_dirs) == 3
    assert "采集截断" not in render_role(proj, "analyst")


def test_op_shape_summary_is_visible_in_analysis_files_and_prompt(tmp_path):
    """【刀④ 刀E】预聚合摘要进双通道可见面：canon 收录（analysis_files 投出）
    ＋提示词直读指引——写盘了而 AI 不知道它存在等于没写（c5b7416 教训）；
    不在场的负载不渲染指引（present-if-present，旧 run 兼容）。"""
    from msagent.tuner_orchestrator.executors.profiling import (
        ANALYTICAL_DELIVERABLES,
    )

    assert "op_shape_topn.csv" in ANALYTICAL_DELIVERABLES
    run_dir = tmp_path / "tuner-demo"
    (run_dir / "round-1" / "profiling" / "decode_128" / "raw").mkdir(parents=True)
    make_run(
        tmp_path,
        baseline=BASELINE,
        manifest=manifest_with(
            {
                "decode_128": {
                    "ok": True,
                    "parsed": True,
                    "missing": [],
                    "present": [
                        "trace_view.json",
                        "op_statistic.csv",
                        "kernel_details.csv",
                        "operator_details.csv",
                        "op_shape_topn.csv",
                    ],
                }
            }
        ),
    )
    proj = project(run_dir, phase=pm.ATTRIBUTION, round_no=1)
    assert "op_shape_topn.csv" in proj.loads[0].analysis_files
    text = render_role(proj, "analyst")
    assert "预聚合摘要" in text
    assert "op_shape_topn.csv" in text

    # 双向对照：本刀之前解析的负载（无摘要件）不渲染指引
    make_run(
        tmp_path,
        baseline=BASELINE,
        manifest=manifest_with(
            {
                "decode_128": {
                    "ok": True,
                    "parsed": True,
                    "missing": [],
                    "present": ["op_statistic.csv", "kernel_details.csv"],
                }
            }
        ),
    )
    old_proj = project(run_dir, phase=pm.ATTRIBUTION, round_no=1)
    assert "op_shape_topn.csv" not in old_proj.loads[0].analysis_files
    assert "预聚合摘要" not in render_role(old_proj, "analyst")


def test_projection_reads_service_lease(tmp_path):
    """服务现场进投影——调优与回灌会真的碰服务。"""
    run_dir = make_run(tmp_path, baseline=BASELINE)
    _write(
        run_dir / "baseline" / "service_lease.json",
        {
            "pid": 15987,
            "pgid": 15987,
            "port": 8004,
            "npu_devices": "0,1",
            "stop_command": "docker exec c1 kill -- -15987",
        },
    )
    proj = project(run_dir, phase=pm.REDEPLOY, round_no=1)
    assert proj.service["port"] == 8004
    text = render_handoff(proj)
    assert "8004" in text
    assert "不要重启或停止它" in text
    assert "docker exec" in text


def test_projection_renders_noise_floor(tmp_path):
    """离散度要投给 AI——不给这个数，它会拿 5% 的提升当收益报。"""
    run_dir = make_run(tmp_path, baseline=BASELINE)
    (run_dir / "baseline" / "e2e").mkdir(parents=True, exist_ok=True)
    _write(
        run_dir / "baseline" / "e2e" / "perf_summary.json",
        {
            "throughput_median": 182.4,
            "rounds": 3,
            "spread_pct": 8.61,
            "host_loadavg_rounds": [11.35, 9.2, 10.1],
        },
    )
    proj = project(run_dir, phase=pm.OPERATOR_TUNING, round_no=1)
    assert proj.noise["spread_pct"] == 8.61
    text = render_handoff(proj)
    assert "8.61%" in text and "不得归因" in text


def test_projection_reads_cann_preauthorization(tmp_path):
    """预授权状态由投影现读并渲染，而不是叮嘱 AI 自己去现读。

    投影本身就是现读；给出值比给出"请你去查"更稳。
    """
    run_dir = make_run(tmp_path, baseline=BASELINE)
    _write(
        run_dir / "baseline" / "resolved.json",
        {"tuning": {"cann_auto_clone": False}},
    )
    proj = project(run_dir, phase=pm.ATTRIBUTION, round_no=1)
    assert proj.cann_auto_clone is False
    text = render_handoff(proj)
    assert "未预授权" in text and "cann_auto_clone" in text
    # ② grant 停点（10-30 晚拍板）：机器停泊契约与拒绝措辞纪律进渲染面
    # ——会话无人值守时把现场留给机器，不静默跳候选
    assert "BLOCKED_CANN_GRANT_MISSING" in text
    assert "needs_external_source" in text
    assert "已询问，用户拒绝/克隆失败" in text
    assert "无重试" in text


def test_preauthorization_absent_is_not_rendered_as_false(tmp_path):
    """配置里没有该字段时不渲染——"没配"与"配成 false"是两件事。"""
    run_dir = make_run(tmp_path, baseline=BASELINE)
    _write(run_dir / "baseline" / "resolved.json", {"tuning": {}})
    proj = project(run_dir, phase=pm.ATTRIBUTION, round_no=1)
    assert proj.cann_auto_clone is None
    assert "cann_auto_clone" not in render_handoff(proj)


def test_incomplete_bench_lock_is_flagged(tmp_path):
    """口径字段不全时要说清，别让 AI 以为锁全了。

    老 run 的 baseline.json 可能只锁了模型标识；照写"已锁定"是 bench_lock 当初守不住
    口径那个缺陷在人机边界上的翻版。
    """
    partial = {**BASELINE, "bench_lock": {"model_name": "demo", "model_path": "/m"}}
    run_dir = make_run(tmp_path, baseline=partial)
    text = render_handoff(project(run_dir, phase=pm.ATTRIBUTION, round_no=1))
    assert "只锁了这些" in text and "batch_size" in text
    assert "已锁定，不得改动" not in text


def test_complete_bench_lock_is_not_flagged(tmp_path):
    """口径齐备时照常写"已锁定"，不加无谓的警告。"""
    text = _handoff(tmp_path, pm.ATTRIBUTION)
    assert "已锁定，不得改动" in text and "只锁了这些" not in text


def test_prompt_names_the_required_skill(tmp_path):
    """必读 skill 的入口要给出——微流程在 skill 里，漏了入口等于没有流程。

    claude 底座（SB1-3）的入口形态＝**名字＋物化路径**：skill 已物化进会话
    工作目录的 ``.claude/skills/``，教路径是给 Read 直读兜底——skill 机制在
    headless 会话的装载行为不成为单点依赖。
    """
    attribution = _handoff(tmp_path / "a", pm.ATTRIBUTION)
    assert "先读 skill「hotspot-op-attribution」" in attribution
    assert ".claude/skills/hotspot-op-attribution/SKILL.md" in attribution
    assert "三来源能力映射是硬要求" in attribution
    tuning = _handoff(tmp_path / "b", pm.OPERATOR_TUNING)
    assert "先读 skill「ops-performance-tuning」" in tuning
    # Tuner 自有机制两 skill（三来源第二来源）：指针与入口一并钉住
    assert "先读 skill「glue-waste-elimination」" in tuning
    assert "先读 skill「triton-pattern-cards」" in tuning
    redeploy = _handoff(tmp_path / "c", pm.REDEPLOY)
    assert "先读 skill「ascend-op-rebuild」" in redeploy


def test_role_prompt_files_name_their_skill():
    """角色说明里也要有 skill 入口——两处都给，AI 从哪条路进来都能看到。"""
    base = Path(__file__).resolve().parents[3] / "resources" / "configs" / "default"
    analyst = (base / "prompts" / "roles" / "analyst.md").read_text(encoding="utf-8")
    operator = (base / "prompts" / "roles" / "operator.md").read_text(encoding="utf-8")
    assert "hotspot-op-attribution" in analyst
    assert "ops-performance-tuning" in operator and "ascend-op-rebuild" in operator
    # 三来源第二来源的两个机制 skill 也要在 operator 角色说明里（与
    # SKILL_BY_PHASE 的指针一致性由 test_artifact_contracts 那条全量核对）
    assert "glue-waste-elimination" in operator and "triton-pattern-cards" in operator


def test_operator_role_file_teaches_the_probe_not_abstinence():
    """资源侧角色说明与新开场句同口径（#56，serial 26）。

    serial 26 的角色说明全篇零 run_test、「你不跑测量」压过提示词循环节——
    资源随包分发，装机前在此钉住口径：禁的是 shell 自跑（自跑数字与基线不同
    口径、不可比），不是测量本身；run_test 的调用形态与指纹校验教导都要在。
    """
    base = Path(__file__).resolve().parents[3] / "resources" / "configs" / "default"
    operator = (base / "prompts" / "roles" / "operator.md").read_text(encoding="utf-8")
    assert "run_test" in operator, "会话内测量的触发形态必须在角色说明里"
    assert "测量**由控制面执行**" in operator
    assert "指纹校验拒回" in operator
    assert "仍不要的是 shell 自跑" in operator
    # 旧句不再出现——「不要自己跑」把 run_test 也一并禁了，serial 26 的
    # 0 次 run_test 正是照这个口径走的
    assert "不要自己跑" not in operator
    assert "你不自己跑测量" not in operator


def test_next_handoff_phase_is_computed_from_the_transition_table(tmp_path):
    """ "下一个要接管的阶段"按迁移表算，不是静态列举三个。

    答案取决于当前位置：PROFILE 之后直接是 ATTRIBUTION，E2E_VALIDATE 之后要先过
    DECIDE 才回到 ATTRIBUTION。
    """
    assert "ATTRIBUTION" in _handoff(tmp_path / "a", pm.PROFILE)
    assert "ATTRIBUTION" in _handoff(tmp_path / "b", pm.E2E_VALIDATE)


def test_close_phase_says_no_handoff_ahead(tmp_path):
    """终态之后到不了任何交接阶段，就该这么说。"""
    text = _handoff(tmp_path, pm.CLOSE)
    assert "到不了任何交接阶段" in text


def test_prompt_lists_every_required_arg_including_either_or(tmp_path):
    """提示词必须把动作的全部必填项说出来，含"任选其一"那组。

    **这是"契约有没有真的到达 agent"那一类检查。** 真机验过一次它的反面：动作参数
    这件事在人机边界上整个缺位（路由从 payload.args 取，而提示词只列了 evidence），
    于是 agent 三条提案的 evidence 全给对、参数一个没给——它不是忘了，是没人告诉它。

    渲染漏一项的代价是**一轮往返**：被拒一次才补上，而那次拒绝本可以不发生。
    """
    from msagent.tuner_orchestrator.policy import actions as ac

    run_dir = tmp_path / "tuner-demo"
    (run_dir / "state").mkdir(parents=True)
    (run_dir / "round-1").mkdir(parents=True)
    store = StateStore(run_dir, "tuner-demo")
    store.create_run(model="demo")
    try:
        for phase, role in (
            (pm.ATTRIBUTION, "analyst"),
            (pm.OPERATOR_TUNING, "operator"),
        ):
            proj = project(run_dir, phase=phase, round_no=1, store=store)
            text = render_role(proj, role)
            for name in proj.proposable:
                meta = ac.action(name)
                assert meta is not None
                for key in meta.args_required:
                    assert key in text, f"{phase}/{name}：提示词里没有必填参数 {key}"
                for group in meta.args_any_of:
                    assert any(key in text for key in group), (
                        f"{phase}/{name}：提示词里没有任选其一组 {group}"
                    )
    finally:
        store.close()


def test_proposal_prompt_does_not_tell_it_to_hand_write_the_product(tmp_path):
    """提案式提示词不得要求 agent 自己把结论文件写出来。

    **真机验出的第二撞。** operator 收到的提示词里既有可提案动作清单、又有任务那句
    "然后把调优结论落盘"（那句与交接模式共用），于是它跑了 62 步、**0 提案**——按更
    具体的那条指令做了。它不是不会提，是被告知了另一件事。

    analyst 没出问题是巧合：归因那句"把候选池落盘"恰好与 attribution.analyze 的职责
    一致，而算子调优那句指向的是交接产物 tuning_result.json。
    """
    run_dir = tmp_path / "tuner-demo"
    (run_dir / "state").mkdir(parents=True)
    (run_dir / "round-1").mkdir(parents=True)
    store = StateStore(run_dir, "tuner-demo")
    store.create_run(model="demo")
    try:
        proj = project(run_dir, phase=pm.OPERATOR_TUNING, round_no=1, store=store)
        text = render_role(proj, "operator")
        assert "tuning_result.json" not in text, (
            "提案式提示词里出现了交接产物的落点——agent 会去手写它而不提案"
        )
        assert "emit_intent" in text
        # #56：正面钉「谁执行测量」——旧 OR 的第一臂（「不自己跑测量」）是与
        # 改-测循环节自相矛盾的旧口径，serial 26 的会话照它走了 0 次 run_test
        assert "测量由控制面执行" in text
        # 红线节的测量句同口径（#56 补）：教触发形态，不再只说「不要自己跑＋
        # REQUEST」——serial 26 的会话正是读那条线得出「查 op_metrics 就够」
        # （SB1-3 起句式＝claude 底座直接调）
        assert "直接调 `run_test` 触发" in text
        assert "不要自己跑；" not in text
    finally:
        store.close()


def test_role_task_opening_teaches_the_probe_not_abstinence():
    """开场任务句与改-测循环节同口径（#56，serial 26）。

    serial 26 实锤：开场句说「你不自己跑测量…都由控制面执行」，同份提示词的
    改-测循环节却说「每步用 run_test」——会话按最先读到的口径走：0 次
    run_test 直提被拒后还自评「红线全守」。开场句必须自己教 run_test；两个
    口径之间的调和不该是读者的活。渲染只是把本常量插进提示词
    （``render_role``），故钉常量即钉会话读到的开场句。
    """
    from msagent.tuner_orchestrator.agents import prompts

    text = prompts.ROLE_TASK_BY_PHASE[pm.OPERATOR_TUNING]
    assert "run_test" in text, "开场句必须教测量怎么触发，不是只教不做什么"
    assert "测量由控制面执行" in text
    assert "你不自己跑测量" not in text
    assert "不要自己跑" not in text


def test_handoff_prompt_still_names_the_product_for_manual_takeover(tmp_path):
    """交接模式仍要给出产物落点——人工接管那条路没撤。

    钉住上面那条不是靠"到处删掉产物名"实现的：**两种模式要说两件不同的事**，
    而此前它们共用同一句任务说明。
    """
    from msagent.tuner_orchestrator.agents.prompts import render_handoff

    run_dir = tmp_path / "tuner-demo"
    (run_dir / "state").mkdir(parents=True)
    (run_dir / "round-1").mkdir(parents=True)
    store = StateStore(run_dir, "tuner-demo")
    store.create_run(model="demo")
    try:
        proj = project(run_dir, phase=pm.OPERATOR_TUNING, round_no=1, store=store)
        assert "tuning_result.json" in render_handoff(proj)
    finally:
        store.close()


def test_proposal_prompt_states_how_to_call_the_write_tool(tmp_path):
    """提示词要写明**怎么调** emit_intent，而不只是"用它"。

    **真机验出的第三撞。** operator 读懂了要提案（推理里写着"Propose via
    emit_intent — first op.plan"），但卡在调用方式上：它的自述是
    "presumably via a tool `run_tool` or `fetch_tools` — let me check available
    tools"，然后 `get_tool` 被调了 61 次、提案 0 次。工具是可达的（not found 为 0），
    它只是在反复确认怎么调。

    这与"参数放哪"那次同形：**契约写了"要什么"没写"怎么给"**。靠 agent 自己摸出来
    的那一环，摸不出来时不会报错——只表现为一次调起白跑。
    """
    run_dir = tmp_path / "tuner-demo"
    (run_dir / "state").mkdir(parents=True)
    (run_dir / "round-1").mkdir(parents=True)
    store = StateStore(run_dir, "tuner-demo")
    store.create_run(model="demo")
    try:
        for phase, role in (
            (pm.ATTRIBUTION, "analyst"),
            (pm.OPERATOR_TUNING, "operator"),
        ):
            text = render_role(
                project(run_dir, phase=phase, round_no=1, store=store), role
            )
            # claude 底座（SB1-3）：工具经脊柱 MCP server 直挂会话，「怎么调」
            # ＝可照抄的直接调用形式。旧底座的转发层（run_tool）已亡——名字
            # 再被教等于让 agent 去找一个不存在的工具，正是 61 次探工具的形状
            assert "直接按名调用" in text, f"{phase}：没写明直接按名调用"
            assert "run_tool" not in text, f"{phase}：旧转发层的名字还在被教"
            assert 'intent_type="PROPOSE_ACTION"' in text, (
                f"{phase}：没给出可照抄的 emit_intent 调用形式"
            )
            assert '"action_name"' in text, f"{phase}：没给出 payload 的动作键"
            assert "evidence" in text, f"{phase}：没给出 evidence 这一层"
    finally:
        store.close()


# ------------------------------------------------- 控制面在等什么


def _seed_operator_run(tmp_path, *, plan: dict | None = None, op_state: str = ""):
    """入：``tmp_path``、``plan`` 落盘的计划、``op_state`` 子状态。
    出：已预置选中候选的 run 目录。
    """
    import json

    run_dir = tmp_path / "run-ot"
    (run_dir / "round-1").mkdir(parents=True, exist_ok=True)
    (run_dir / "state").mkdir(parents=True, exist_ok=True)
    (run_dir / "round-1" / "hotspots.json").write_text(
        json.dumps(
            {
                "candidates": [
                    {
                        "op": "AscendMLA",
                        "source": "vllm-ascend",
                        "dsl": "triton",
                        "score_pct": 31.2,
                        "status": "selected",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    if op_state:
        (run_dir / "state" / "op-r1.json").write_text(
            json.dumps({"op_state": op_state}), encoding="utf-8"
        )
    if plan is not None:
        tuning = run_dir / "round-1" / "tuning" / "AscendMLA"
        tuning.mkdir(parents=True, exist_ok=True)
        (tuning / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    return run_dir


def test_projection_reports_what_the_control_plane_awaits(tmp_path):
    """没有 plan 时投影要指出控制面在等 op.plan，并列出缺的参数。

    真机上 operator 取了一遍 state 就收手（`turns: 11`、`ok: true`、无 error）：
    它读得到"本阶段可提案的动作有哪三个"，读不到"控制面此刻正等其中哪一条"。
    可提案清单回答的是**权限**，而它需要的是**下一步**。
    """
    proj = project(_seed_operator_run(tmp_path), phase=pm.OPERATOR_TUNING, round_no=1)
    assert proj.op_state == "OP_BASELINE"
    assert proj.pending_action == "op.plan"
    assert "benchmark_command" in proj.pending_missing
    assert any("timing_regex" in item for item in proj.pending_missing)
    assert proj.pending_why


def test_projection_awaits_nothing_once_the_plan_is_complete(tmp_path):
    """计划齐备后就不再说"在等提案"——此时该派的是确定性任务。"""
    run_dir = _seed_operator_run(
        tmp_path, plan={"benchmark_command": "pytest -q", "timing_regex": r"(\d+)us"}
    )
    proj = project(run_dir, phase=pm.OPERATOR_TUNING, round_no=1)
    assert proj.pending_action == ""


def test_projection_awaits_a_reproposal_when_the_plan_is_refused(tmp_path):
    """plan 被执行器拒收时，"在等什么"说的是修正重提并带上拒收原因。

    这是反馈回路的出口侧：门禁拒绝有 denials 一节、提案路由的执行失败有
    failed_proposals 一节，而协调器直派的 plan 源任务（op.baseline 等）被
    拒收时只有这条路能到 agent 手上——拒收原因必须在"在等什么"里，不能
    只剩"提案被接纳"（真机：卡钉门拦下基线四连败，agent 侧 denied: 0）。
    """
    import hashlib

    from msagent.tuner_orchestrator.phases import op_machine as om

    run_dir = _seed_operator_run(
        tmp_path,
        plan={"benchmark_command": "pytest -q", "timing_regex": r"(\d+)us"},
        op_state=om.OP_BASELINE,
    )
    plan_path = run_dir / "round-1" / "tuning" / "AscendMLA" / "plan.json"
    store = StateStore(run_dir, "run-ot")
    store.create_run(model="demo")
    store.append_event(
        "op_plan_refused",
        {
            "kind": "op.baseline",
            "error": "基准命令把可见卡钉在 4，而本 run 分到的是 2,3",
            "plan_sha256": hashlib.sha256(plan_path.read_bytes()).hexdigest(),
        },
        phase=pm.OPERATOR_TUNING,
        round_no=1,
    )
    try:
        proj = project(run_dir, phase=pm.OPERATOR_TUNING, round_no=1, store=store)
    finally:
        store.close()
    assert proj.pending_action == "op.plan"
    assert "op.baseline" in proj.pending_why
    assert "钉" in proj.pending_why, "拒收原因必须原文到 agent 手上"


def test_agent_task_failures_is_the_one_intake_for_all_three_consumers(tmp_path):
    """agent 起源失败任务的统一取数口：维度过滤与截断长度都在一处定。

    三个消费方（pending 拒收感知、failed_proposals 节、``why_denied`` 的 task
    层）共用本口——各写一份过滤会漂成「提示词说被拒、停泊文案说在等、查询面
    说无事发生」，serial 26 的会话正是照后两者自评「红线全守」的。error 截
    400 与失败提案节同长：拒绝文案的可执行指引段必须完整在内。
    """
    from msagent.tuner_orchestrator.phases import op_machine as om

    def _fail(store, *, task_id, kind, phase, round_no, origin, error):
        store.insert_task(
            {
                "task_id": task_id,
                "kind": kind,
                "phase": phase,
                "round_no": round_no,
                "origin": origin,
                "origin_intent_id": f"i-{task_id}",
            }
        )
        store.update_task(
            task_id, state="failed", error=error, error_class="contract_violation"
        )

    run_dir = _seed_operator_run(tmp_path)
    store = StateStore(run_dir, "run-ot")
    store.create_run(model="demo")
    _fail(
        store,
        task_id="r001-op.edit-0045",
        kind="op.edit",
        phase=pm.OPERATOR_TUNING,
        round_no=1,
        origin="agent",
        error="旧一笔：方向词表外",
    )
    _fail(
        store,
        task_id="r001-op.plan-0009",
        kind="op.plan",
        phase=pm.OPERATOR_TUNING,
        round_no=1,
        origin="agent",
        error="缺 timing_direction",
    )
    _fail(
        store,
        task_id="r002-op.edit-0001",
        kind="op.edit",
        phase=pm.OPERATOR_TUNING,
        round_no=2,
        origin="agent",
        error="下一轮的拒收",
    )
    # 直派任务失败与提案方无关，混进来会让它去改一件它改不了的事
    _fail(
        store,
        task_id="r001-op.edit-0500",
        kind="op.edit",
        phase=pm.OPERATOR_TUNING,
        round_no=1,
        origin="coordinator",
        error="直派任务的失败",
    )
    try:
        # 轮内不过滤 kind；只认 agent 起源；别轮的行不混进来
        assert [r["task_id"] for r in om.agent_task_failures(
            store, phase=pm.OPERATOR_TUNING, round_no=1
        )] == ["r001-op.edit-0045", "r001-op.plan-0009"]
        # phase / 全量不过滤（why_denied 走的形态）
        assert om.agent_task_failures(store, phase=pm.ATTRIBUTION) == []
        assert len(om.agent_task_failures(store)) == 3
        # limit=1 取本轮末笔；跨轮不携带：上轮的拒收不说给下轮的新现场
        last = om.last_edit_refusal(store, phase=pm.OPERATOR_TUNING, round_no=1)
        assert last is not None and last["task_id"] == "r001-op.edit-0045"
        assert (
            om.last_edit_refusal(store, phase=pm.OPERATOR_TUNING, round_no=2)["task_id"]
            == "r002-op.edit-0001"
        )
        assert om.last_edit_refusal(store, phase=pm.OPERATOR_TUNING, round_no=3) is None
        # error 截 400：拒绝文案的指引段必须完整在内
        _fail(
            store,
            task_id="r001-op.edit-0046",
            kind="op.edit",
            phase=pm.OPERATOR_TUNING,
            round_no=1,
            origin="agent",
            error="x" * 500,
        )
        rows = om.agent_task_failures(
            store, phase=pm.OPERATOR_TUNING, round_no=1, kind="op.edit"
        )
        assert [r["task_id"] for r in rows] == ["r001-op.edit-0045", "r001-op.edit-0046"]
        assert len(rows[-1]["error"]) == 400
    finally:
        store.close()


def test_projection_awaits_a_retest_when_the_last_edit_was_refused(tmp_path):
    """上一笔 op.edit 被拒收时，「在等什么」先说拒收与重测，failed_proposals 带原文。

    serial 26 实锤（预期链一格没走）：提交会话读不到自己的 task 层拒收（指纹
    校验在会话结束后的派发层才跑），下段会话读到的 pending 面又说无条件
    「等 op.edit（diff、variable）」——它合规地原样重提，0 次 run_test，同一个
    拒绝 0.1s 再到账。修的是下段会话的读取面：pending 说「先重测再提」、
    failed_proposals 节带拒绝文案原文，同一取数口、两个渲染面。
    """
    from msagent.tuner_orchestrator.phases import op_machine as om

    run_dir = _seed_operator_run(
        tmp_path,
        plan={"benchmark_command": "pytest -q", "timing_regex": r"(\d+)us"},
        op_state=om.CANDIDATE_EDIT,
    )
    store = StateStore(run_dir, "run-ot")
    store.create_run(model="demo")
    store.insert_task(
        {
            "task_id": "r001-op.edit-0048",
            "kind": "op.edit",
            "phase": pm.OPERATOR_TUNING,
            "round_no": 1,
            "origin": "agent",
            "origin_intent_id": "i-r001-0048",
        }
    )
    store.update_task(
        "r001-op.edit-0048",
        state="failed",
        error="测量指纹与工作树不一致：perf.json 的读数属于改动前的树，"
        "提交时树已变——按本文案重测刷新读数后重提",
        error_class="contract_violation",
    )
    try:
        proj = project(run_dir, phase=pm.OPERATOR_TUNING, round_no=1, store=store)
    finally:
        store.close()
    assert proj.pending_action == "op.edit"
    assert "上一笔 op.edit 被拒收" in proj.pending_why
    assert "原样重提吃同一个拒绝" in proj.pending_why
    # 指路到失败提案节；拒绝文案原文走那一节，pending 不复制第二份
    assert "这些执行失败了" in proj.pending_why
    assert "perf.json 的读数属于改动前的树" not in proj.pending_why
    assert proj.failed_proposals, "拒绝文案必须在失败提案节里原文到 agent 手上"
    row = proj.failed_proposals[-1]
    assert row["kind"] == "op.edit"
    assert "perf.json 的读数属于改动前的树" in row["error"]
    assert row["error_class"] == "contract_violation"


def test_a_refusal_beats_the_missing_parameter_wait():
    """拒收优先于缺参判断：内容不合法时说"修正重提"，不再说"缺 benchmark_command"。

    两类等待同一个出口（op.plan），但含义不同：缺参是"没给"，拒收是"给了但
    不合法"——后者必须带上拒收原因，否则 agent 只会原样再提一遍。
    """
    from msagent.tuner_orchestrator.phases import op_machine as om

    pending = om.pending_proposal(
        {
            "op_state": om.OP_BASELINE,
            "op_plan": {"benchmark_command": "ASCEND_RT_VISIBLE_DEVICES=4 bench"},
            "op_refusal": {"kind": "op.baseline", "error": "词表外方向"},
        },
        edit_refusal=None,
    )
    assert pending is not None and pending.action == "op.plan"
    assert "op.baseline" in pending.why and "词表外方向" in pending.why


def test_the_refusal_keys_on_plan_content_not_time(tmp_path):
    """拒收键控 plan 内容摘要：同一份内容仍拒、换了内容即解除、别轮不跟过来。

    不比时间戳——事件与提案各写各的，时钟对不齐时"先后"这个依据本身就会
    说谎；plan 不在则无从键控，让缺参门去要新提案。
    """
    import hashlib

    from msagent.tuner_orchestrator.phases import op_machine as om

    plan = tmp_path / "plan.json"
    plan.write_text('{"benchmark_command": "a"}', encoding="utf-8")
    events = [
        {
            "round_no": 1,
            "payload": {
                "kind": "op.perf",
                "error": "钉卡",
                "plan_sha256": hashlib.sha256(plan.read_bytes()).hexdigest(),
            },
        }
    ]
    assert om.active_plan_refusal(events, plan, round_no=1) == {
        "kind": "op.perf",
        "error": "钉卡",
    }
    # 别轮的拒收不跟过来：新一轮是新的 plan 文件、新的事实
    assert om.active_plan_refusal(events, plan, round_no=2) is None
    # 换了内容即解除——这就是"重提"能解开的全部机制，没有任何清除动作
    plan.write_text('{"benchmark_command": "b"}', encoding="utf-8")
    assert om.active_plan_refusal(events, plan, round_no=1) is None
    # plan 不在：拒收无从键控
    assert om.active_plan_refusal(events, tmp_path / "absent.json", round_no=1) is None


def test_pending_section_is_rendered_before_the_action_list(tmp_path):
    """"在等什么"要排在可提案清单之前——它是本次调起的目标，不是补充说明。"""
    proj = project(_seed_operator_run(tmp_path), phase=pm.OPERATOR_TUNING, round_no=1)
    text = render_role(proj, "operator")
    assert "控制面此刻在等什么" in text
    assert text.index("控制面此刻在等什么") < text.index("本阶段可提案的动作")


def test_pending_edit_warns_about_caliber_fit():
    """op.edit 的"在等什么"要先核口径——真机 a15/a16 连着两次拿 E2E 整网读数判
    单 kernel 改动，收益淹在噪声里白烧一轮。自动拨回只在 agent 重提 plan 时触发，
    这句提醒就是让核口径发生在每一次 op.edit 之前。"""
    from msagent.tuner_orchestrator.phases import op_machine as om

    pending = om.pending_proposal({"op_state": om.CANDIDATE_EDIT}, edit_refusal=None)
    assert pending is not None and pending.action == "op.edit"
    assert "先核一眼口径" in pending.why
    assert "算子级 microbench" in pending.why
    assert "timing_direction=higher" in pending.why
    # 渲染层要原样带出（"在等什么"一节就是 agent 读到的任务说明）
    assert "先核一眼口径" in _section_pending_text_for(om.CANDIDATE_EDIT)


def test_pending_edit_teaches_the_materials_declaration_channel():
    """op.edit 的"在等什么"要教 materials 声明通道（B'，第五案）：redirect 补证
    材料曾只能旁挂自由文本、写「供重审直接取用」审查者读不到——27B r002
    redirect #2 写×读不相交实锤。教学句让「怎么把材料送进证据面」发生在每一
    次 op.edit 之前。"""
    from msagent.tuner_orchestrator.phases import op_machine as om

    pending = om.pending_proposal({"op_state": om.CANDIDATE_EDIT}, edit_refusal=None)
    assert pending is not None and pending.action == "op.edit"
    assert "materials" in pending.why
    assert "相对 run 目录" in pending.why
    assert "写×读不相交" in pending.why
    # 渲染层原样带出
    assert "materials" in _section_pending_text_for(om.CANDIDATE_EDIT)


def _section_pending_text_for(op_state: str) -> str:
    """入：``op_state``。出：该子状态下渲染的"在等什么"节全文（供上面断言）。"""
    from types import SimpleNamespace

    from msagent.tuner_orchestrator.agents import prompts as ap
    from msagent.tuner_orchestrator.phases import op_machine as om

    pending = om.pending_proposal({"op_state": op_state}, edit_refusal=None)
    proj = SimpleNamespace(
        pending_action=pending.action if pending else "",
        pending_missing=pending.missing if pending else (),
        pending_why=pending.why if pending else "",
        op_state=op_state,
        plan_present=False,  # 假投影跟随真接口字段（修订教育板判据面）
    )
    return "\n".join(ap._section_pending(proj))


def test_pending_section_says_a_request_alone_is_not_progress(tmp_path):
    """必须写明"只取事实不提案等于没有进展"——那正是真机那次早停的形状。"""
    proj = project(_seed_operator_run(tmp_path), phase=pm.OPERATOR_TUNING, round_no=1)
    text = render_role(proj, "operator")
    assert "没有进展" in text
    assert "REQUEST" in text


def test_pending_section_absent_outside_operator_tuning(tmp_path):
    """归因阶段不渲染这一节：那条待提案判断是算子子状态机的，不是通用的。"""
    proj = project(_seed_operator_run(tmp_path), phase=pm.ATTRIBUTION, round_no=1)
    assert proj.pending_action == ""
    assert "控制面此刻在等什么" not in render_role(proj, "analyst")


def test_planner_and_prompt_read_the_same_judgement(tmp_path):
    """**规划器与提示词同源**：同一份输入下，规划器派空等价于提示词说"在等提案"。

    写两遍的后果不报错——"规划器要 A 而提示词说给 B"会让双方各自等对方，而这正是
    真机连撞两次的那个形状。
    """
    from msagent.tuner_orchestrator.phases import op_machine as om

    incomplete = {"op_state": "OP_BASELINE", "op_plan": {}}
    complete = {
        "op_state": "OP_BASELINE",
        "op_plan": {"benchmark_command": "x", "timing_json_field": "us"},
    }
    assert om.pending_proposal(incomplete, edit_refusal=None) is not None
    assert om.pending_proposal(complete, edit_refusal=None) is None


def test_pending_covers_every_proposal_awaiting_substate():
    """每个"等提案"的子状态都要能说出在等谁——缺一个就是那一步上没有提示。

    四段收敛后等提案的只剩两段：基线＋采集同段等 op.plan（量具与采集参数都由
    agent 给、控制面执行），编辑段等 op.edit。终态（ACCEPT/REJECT）等的
    tuning_result 有专门用例；CRITIC_GATE 与机器段的其余时刻是确定性任务，
    由 test_pending_says_nothing_for_deterministic_substates 盯着。
    """
    from msagent.tuner_orchestrator.phases import op_machine as om

    cases = {
        om.OP_BASELINE: "op.plan",
        om.CANDIDATE_EDIT: "op.edit",
    }
    for state, expected in cases.items():
        pending = om.pending_proposal({"op_state": state}, edit_refusal=None)
        assert pending is not None, f"{state} 说不出在等什么"
        assert pending.action == expected
        assert pending.missing and pending.why


def test_pending_says_nothing_for_deterministic_substates():
    """纯确定性的子状态不该冒出一条"在等提案"——那会让 agent 去提它提不了的东西。

    四段收敛后机器确定性段只剩结论门禁（CRITIC_GATE）：critic 裁定由控制面
    落盘与消费，agent 没有可提案的入口。终态（ACCEPT/REJECT）不在此列：它们
    等的恰是一条交付（调优结论）。真机 #29 之前把它俩归进这里——agent 得不到
    "该交什么"的提示而即兴提 op.edit，两轮 resume 全部白烧。"""
    from msagent.tuner_orchestrator.phases import op_machine as om

    assert om.pending_proposal({"op_state": om.CRITIC_GATE}, edit_refusal=None) is None


def test_pending_for_a_rejected_candidate_points_to_the_phase_exit():
    """REJECT 后"在等什么"指向阶段层出口——终态无出边，出路只有调优结论。

    子状态机 REJECT 后机器不再消费本候选的任何提案；不把出口说死，agent 只能
    即兴（真机 #29：两轮 resume 各提一个 op.edit，全被意图层收下、落盘成孤儿，
    机器停在 REJECT 一步不动）。指引要说到可执行：文件落点、必填字段、登记
    动作，缺一段 agent 就得猜一段。
    """
    from msagent.tuner_orchestrator.phases import handoff
    from msagent.tuner_orchestrator.phases import op_machine as om

    pending = om.pending_proposal({"op_state": om.REJECT}, edit_refusal=None)
    assert pending is not None
    assert "SUBMIT_RESULT" in pending.action and "tuning_result" in pending.action
    assert "tuning_result.json" in pending.why
    assert "build_failed=true" in pending.why
    assert "ATTRIBUTION" in pending.why
    # 字段清单与 handoff 契约逐行同步（#30）：手抄清单漏了 round/op，真机 a30
    # 一字不差按单交付、被 handoff 拒掉两个必填——agent 给出的每个字都照做了，
    # 缺的字单上说没有
    for line in handoff.required_fields(pm.OPERATOR_TUNING):
        assert line in pending.why, f"终态指引缺契约行：{line}"
    # 终态优先于拒收：候选都弃了，修 plan 无从救起——别把指引让给拒收文案
    with_refusal = om.pending_proposal(
        {
            "op_state": om.REJECT,
            "op_refusal": {"kind": "op.baseline", "error": "词表外方向"},
        },
        edit_refusal=None,
    )
    assert with_refusal is not None and with_refusal.action != "op.plan"
    # 渲染层原样带出——agent 读到的就是"在等什么"这一节
    assert "tuning_result.json" in _section_pending_text_for(om.REJECT)


def test_pending_for_an_accepted_candidate_asks_for_the_final_report():
    """ACCEPT 后等的是回灌判定要的调优结论——终态两头都指向同一份交付。

    收口侧守卫（11-04 批）：现场按真机 ACCEPT 前提给全「已测已审」事实
    （critic_verdict＝OT-8 已过、perf_measured＝读数有章）——扣压分支拦的
    是「没测过/没审过/没收账」的欠账形态，全清的正常交卷等待照旧。"""
    from msagent.tuner_orchestrator.phases import handoff
    from msagent.tuner_orchestrator.phases import op_machine as om

    pending = om.pending_proposal(
        {"op_state": om.ACCEPT, "critic_verdict": "approve", "perf_measured": True},
        edit_refusal=None,
    )
    assert pending is not None
    assert "tuning_result" in pending.action
    assert "REDEPLOY" in pending.why
    assert "tuning_result.json" in pending.why
    for line in handoff.required_fields(pm.OPERATOR_TUNING):
        assert line in pending.why, f"终态指引缺契约行：{line}"


def test_proposable_section_yields_to_the_exit_in_a_closed_state():
    """收口态下可提案清单整节让位（#30）。

    这一节按阶段口径列 op.edit 等动作，而收口后它们全部被子状态门拒收——
    与「在等什么」一节自相矛盾，真机 a30 就是被目录拒词引去再提 op.edit 的
    一步之差。收口态不列清单，改说唯一出口；迭代中的子状态照常列。
    """
    from types import SimpleNamespace

    from msagent.tuner_orchestrator.agents import prompts as ap
    from msagent.tuner_orchestrator.phases import op_machine as om

    def text_for(op_state: str) -> str:
        proj = SimpleNamespace(proposable=("op.edit", "op.plan"), op_state=op_state)
        return "\n".join(ap._section_proposable(proj))

    for closed in (om.REJECT, om.ACCEPT):
        text = text_for(closed)
        assert "不再消费任何新提案" in text
        assert "SUBMIT_RESULT" in text
        assert "op.edit" not in text
    # 迭代中的子状态不受影响——清单照常渲染
    assert "op.edit" in text_for(om.CANDIDATE_EDIT)


# ------------------------------------------------- 跨调起接续


def _with_invocations(run_dir, notes: list[str], phase=pm.OPERATOR_TUNING):
    """入：``run_dir``、``notes`` 各次调起的收尾说明、``phase`` 阶段。
    出：已写入调起记录的控制态。
    """
    from msagent.tuner_orchestrator.state.store import StateStore

    store = StateStore(run_dir, run_dir.name)
    store.create_run(model="demo")
    for note in notes:
        store.append_event("agent_invoked", {"role": "operator"}, phase=phase, round_no=1)
        store.append_event(
            "agent_finished", {"last_message": note}, phase=phase, round_no=1
        )
    return store


def test_prompt_carries_the_previous_closing_note(tmp_path):
    """上次调起的收尾说明要进提示词——**跨调起的接续只有这一条路**。

    会话刻意不复用（调起序号进 thread_id），而那条设计的前提是"它需要的东西都在
    投影里"。真机验出前提当时不成立：operator 用 66 步做完准备工作、写下"然后落
    驱动脚本并提案"就结束，下一次调起看不到这句话，只能从头再来——**而从头再来会
    再花 66 步**。
    """
    run_dir = _seed_operator_run(tmp_path)
    note = "先补齐三个事实：调用链、运行环境指纹、模块可导入性，然后落驱动脚本并提案。"
    store = _with_invocations(run_dir, [note])
    try:
        proj = project(run_dir, phase=pm.OPERATOR_TUNING, round_no=1, store=store)
        assert proj.last_note == note
        assert proj.invocations_used == 1
        text = render_role(proj, "operator")
        assert note in text
        assert "接着做，不要重做" in text
    finally:
        store.close()


def test_update_note_is_the_handoff_not_the_afterthought(tmp_path):
    """UPDATE_NOTE 刻意写的交接摘要要进提示词，且优先于 agent_finished 的顺带收尾语。

    router 对 UPDATE_NOTE 的应承是"下一轮装配时带上"，而此前没有任何代码读
    ``intent_update_note`` 事件——摘要写了即沉底。真机 a16 想给下一轮留口径
    引导时踩的就是这条断路（引导从此改走提示词正文，见 pending 一侧的用例）。
    """
    run_dir = _seed_operator_run(tmp_path)
    store = _with_invocations(run_dir, ["已提 op.edit，等控制面跑对比。"])
    store.append_event(
        "intent_update_note",
        {"handoff_memory": "对比口径仍是 E2E；下一轮先重提 op.plan 换算子级 microbench 再提 op.edit。"},
        phase=pm.OPERATOR_TUNING,
        round_no=1,
    )
    try:
        proj = project(run_dir, phase=pm.OPERATOR_TUNING, round_no=1, store=store)
        assert "microbench" in proj.last_note
        text = render_role(proj, "operator")
        assert "先重提 op.plan" in text
        assert "接着做，不要重做" in text
    finally:
        store.close()


def test_structured_handoff_memory_renders_by_field_into_last_note(tmp_path):
    """结构化回账（v7 S2d）：五字段对象逐字段渲染进 last_note，不被糊成文本。

    读侧不猜不拒（拒收在提交门）：投影拿到 dict 时按 ``HANDOFF_NOTE_FIELDS``
    固定序成行——下一轮会话按字段读到「做到哪／试过什么／下一步」，而不是
    一份没法对账的自由文本。结构化摘要仍优先于 agent_finished 的顺带收尾语
    （与旧形态同一条优先级）。
    """
    run_dir = _seed_operator_run(tmp_path)
    store = _with_invocations(run_dir, ["已提 op.edit，等控制面跑对比。"])
    store.append_event(
        "intent_update_note",
        {
            "handoff_memory": {
                "phase": "OPERATOR_TUNING",
                "task_summary": "ConcatD 定 bound=MTE7，初筛两轮",
                "attempts": 2,
                "failure_evidence": "attempt-1 basis 缺被 bound_verdict 拒",
                "conclusion": "下一轮直接提 op.plan",
            }
        },
        phase=pm.OPERATOR_TUNING,
        round_no=1,
    )
    try:
        proj = project(run_dir, phase=pm.OPERATOR_TUNING, round_no=1, store=store)
        assert "task_summary: ConcatD 定 bound=MTE7，初筛两轮" in proj.last_note
        assert "attempts: 2" in proj.last_note
        assert "conclusion: 下一轮直接提 op.plan" in proj.last_note
        text = render_role(proj, "operator")
        # 渲染出的字段行进提示词，且结构化写法被教出来（S1-4 接线面）
        assert "下一轮直接提 op.plan" in text
        assert "五字段对象" in text
    finally:
        store.close()


def test_the_inbox_reads_the_three_dispatch_windows(tmp_path):
    """信箱未读面（v7 S2d 接线）：停派窗开即有信，键集冻结、一行一窗。

    经真投影链（``_pending`` → ``om.gate_failure_state``）钉生产者接线——
    净树窗一败即开（确定性失败），是最易播种的一窗；bench／prof 两分支与它
    同一取数口同一形状（窗键＝``window`` 布尔）。动态任务在此刻诚实为空：
    键集已冻结、生产者留待 S5d 修复环任务化接源——空清单本身是接线状态的
    一部分，不是「忘了写」。
    """
    from msagent.tuner_orchestrator.agents import projection as pp

    plan = {"benchmark_command": ["python", "bench.py"], "timing_regex": "x=1"}
    run_dir = _seed_operator_run(tmp_path, op_state=om.OP_BASELINE, plan=plan)
    store = StateStore(run_dir, run_dir.name)
    store.create_run(model="demo")
    try:
        _seed_failed_proposal(
            store,
            kind="op.baseline",
            error="基线要求未改动的实现，而工作树 /va 上还有 1 个已跟踪改动",
            error_class="environment",
            origin="coordinator",
            metrics={
                "dirty_tree": "/va",
                "dirty_modified": ["vllm_ascend/utils.py"],
            },
        )
        proj = project(run_dir, phase=pm.OPERATOR_TUNING, round_no=1, store=store)
        assert len(proj.inbox_unread) == 1
        entry = proj.inbox_unread[0]
        assert tuple(sorted(entry)) == tuple(sorted(pp.INBOX_ENTRY_FIELDS))
        assert entry["kind"] == "gate_refused"
        assert "净树门拒收" in entry["summary"]
        assert entry["tails"]  # 失败末行在场——信要带现场，不只带结论
        # 动态任务：键集冻结、生产者留空（S2d 时点无事件驱动后台任务源）
        assert proj.dynamic_tasks == ()
        assert pp.DYNAMIC_TASK_FIELDS == ("kind", "summary", "since")
        # 提示词侧：信箱一节渲染（结构面），与等什么一节（叙事面）同时在场的分工
        text = render_role(proj, "operator")
        assert "未读信箱" in text
        assert "gate_refused" in text
        assert "窗未关时重派同类任务只会再吃一次拒收" in text
    finally:
        store.close()


def test_the_inbox_stays_empty_when_no_window_is_open(tmp_path):
    """无窗即无信：信箱不渲染占位噪声，投影字段如实为空。"""
    run_dir = _seed_operator_run(tmp_path)
    store = StateStore(run_dir, run_dir.name)
    store.create_run(model="demo")
    try:
        proj = project(run_dir, phase=pm.OPERATOR_TUNING, round_no=1, store=store)
        assert proj.inbox_unread == ()
        text = render_role(proj, "operator")
        assert "未读信箱" not in text
    finally:
        store.close()


def test_prompt_states_the_remaining_invocation_budget(tmp_path, monkeypatch):
    """剩余调起次数要给出——它是决策相关的，不说它就只能按"时间无限"安排。

    序数按"事件面已含本次"算：协调器在起会话**之前**就把本次的 agent_invoked
    落盘，会话内的渲染读到的 used 恰是本次的序数。真机 1.95 r3 实锤：serial 5
    事件面 attempt=2、烧完仍剩一发，旧公式 used+1 却渲染"第 3 次、还剩 0"。
    默认不设上限（11-05 用户直令一次跑到底），本用例设回 3 钉「还剩 N 次」机制；
    None 口径由 test_uncapped_default_renders_session_budget_not_invocations 钉。
    """
    monkeypatch.setattr(
        "msagent.tuner_orchestrator.coordinator.MAX_AGENT_INVOCATIONS", 3
    )
    run_dir = _seed_operator_run(tmp_path)
    store = _with_invocations(run_dir, ["第一次"])
    try:
        proj = project(run_dir, phase=pm.OPERATOR_TUNING, round_no=1, store=store)
        text = render_role(proj, "operator")
        assert "第 1 次调起" in text
        assert "还剩 2 次" in text
    finally:
        store.close()


def test_second_invocation_is_not_told_it_is_the_last(tmp_path, monkeypatch):
    """烧到倒数第二发时不得渲染"最后一次"——旧公式双计把它提前了一发。

    真机后果（1.95 r3）：serial 5 事件面 attempt=2、额度还剩一发，却被告知
    "这是最后一次、不要再做准备工作"，于是放弃排查走保守硬提——它本来
    还有一发可以用来验证修复。默认不设上限（11-05 用户直令），本用例设回 3。
    """
    monkeypatch.setattr(
        "msagent.tuner_orchestrator.coordinator.MAX_AGENT_INVOCATIONS", 3
    )
    run_dir = _seed_operator_run(tmp_path)
    store = _with_invocations(
        run_dir, [f"第 {i + 1} 次" for i in range(3 - 1)]
    )
    try:
        proj = project(run_dir, phase=pm.OPERATOR_TUNING, round_no=1, store=store)
        text = render_role(proj, "operator")
        assert "这是最后一次" not in text
        assert "第 2 次调起" in text
        assert "还剩 1 次" in text
    finally:
        store.close()


def test_last_invocation_is_told_to_stop_preparing(tmp_path, monkeypatch):
    """真最后一发（used=上限）明确要求别再做准备——宁可参数保守也要有提案。

    默认不设上限（11-05 用户直令一次跑到底），本用例设回 3 钉「最后一次」分支。
    """
    monkeypatch.setattr(
        "msagent.tuner_orchestrator.coordinator.MAX_AGENT_INVOCATIONS", 3
    )
    run_dir = _seed_operator_run(tmp_path)
    store = _with_invocations(
        run_dir, [f"第 {i + 1} 次" for i in range(3)]
    )
    try:
        proj = project(run_dir, phase=pm.OPERATOR_TUNING, round_no=1, store=store)
        text = render_role(proj, "operator")
        assert "这是最后一次" in text
        assert "还剩 0 次" in text
        assert "不要再做准备工作" in text
    finally:
        store.close()


def test_fresh_round_face_states_budget_not_started(tmp_path, monkeypatch):
    """used=0 的交接面（b 路径人工/结转产物在场而本段未烧额度）不得渲染"第 0 次"。

    默认不设上限（11-05 用户直令），本用例设回 3 钉「尚未消耗」口径。
    """
    monkeypatch.setattr(
        "msagent.tuner_orchestrator.coordinator.MAX_AGENT_INVOCATIONS", 3
    )
    run_dir = _seed_operator_run(tmp_path)
    store = _with_invocations(run_dir, ["第一次"])
    try:
        proj = project(run_dir, phase=pm.OPERATOR_TUNING, round_no=1, store=store)
        proj.invocations_used = 0
        proj.restored_artifacts = ("plan.json",)
        text = render_role(proj, "operator")
        assert "尚未消耗" in text
        assert "第 0 次" not in text
    finally:
        store.close()


def test_uncapped_default_renders_session_budget_not_invocations(tmp_path):
    """默认不设上限时，决策相关信息换成会话步预算——不再渲染"还剩 N 次/最后一次"。

    11-05 用户直令取消调起额度（编排器一次跑到底）。次数无限但会话不延续，
    agent 的真预算变成每次调起的步限（agent_max_turns）——不把这个说清，它
    就只能按"时间无限"安排，与当年不告诉它剩余次数是同一种盲。
    """
    run_dir = _seed_operator_run(tmp_path)
    store = _with_invocations(run_dir, ["第一次"])
    try:
        proj = project(run_dir, phase=pm.OPERATOR_TUNING, round_no=1, store=store)
        text = render_role(proj, "operator")
        assert "不再设上限" in text
        assert "会话不延续" in text
        assert "agent_max_turns" in text
        assert "还剩" not in text
        assert "这是最后一次" not in text
    finally:
        store.close()


def test_uncapped_default_used_zero_does_not_render_ordinal(tmp_path):
    """None 下 used=0 的交接面渲染"不设上限"口径，不渲染"第 0 次"。"""
    run_dir = _seed_operator_run(tmp_path)
    store = _with_invocations(run_dir, ["第一次"])
    try:
        proj = project(run_dir, phase=pm.OPERATOR_TUNING, round_no=1, store=store)
        proj.invocations_used = 0
        proj.restored_artifacts = ("plan.json",)
        text = render_role(proj, "operator")
        assert "不设上限" in text
        assert "第 0 次" not in text
    finally:
        store.close()


def test_continuation_only_reads_this_phase_and_round(tmp_path):
    """只取本阶段本轮的收尾说明——别的位置留下的说明与此刻无关。

    无关的上下文不是中性的：它会被当成指示。
    """
    run_dir = _seed_operator_run(tmp_path)
    store = _with_invocations(run_dir, ["归因阶段的话"], phase=pm.ATTRIBUTION)
    try:
        proj = project(run_dir, phase=pm.OPERATOR_TUNING, round_no=1, store=store)
        assert proj.last_note == ""
        assert proj.invocations_used == 0
    finally:
        store.close()


def test_continuation_section_absent_on_the_first_invocation(tmp_path):
    """首次调起不渲染这一节：没有"上次"可接。"""
    run_dir = _seed_operator_run(tmp_path)
    store = _with_invocations(run_dir, [])
    try:
        proj = project(run_dir, phase=pm.OPERATOR_TUNING, round_no=1, store=store)
        assert "上次调起你做到哪" not in render_role(proj, "operator")
    finally:
        store.close()


def test_harness_scripts_belong_in_the_run_dir(tmp_path):
    """要说清自己写的驱动脚本放哪——真机上 operator 判断要先造一个 harness
    （工程里现成的那个用 torch.equal 比对，是精度测试、不测耗时），而**没有任何
    地方说它该放哪**。放进工程仓会混进 patch 与回退范围。
    """
    proj = project(_seed_operator_run(tmp_path), phase=pm.OPERATOR_TUNING, round_no=1)
    text = render_role(proj, "operator")
    assert "不要写进工程仓" in text
    assert "run 目录" in text


# ------------------------------------------------- 被接纳但执行失败


def _seed_failed_proposal(
    store, *, kind: str, error: str, error_class: str, origin="agent", metrics=None
):
    """入：``store`` 控制态、``kind``/``error``/``error_class``/``origin``、
    ``metrics`` 结构化诊断章（可缺）。
    出：无（直接写一条失败任务行）。

    ``metrics`` 落 ``metrics_json`` 列——净树门拒收章（#57）走这里：
    ``dirty_tree``/``dirty_modified``，投影 ``_pending`` 的
    ``om.gate_failure_state`` 读它开窗。
    """
    store._conn.execute(
        "INSERT INTO tasks (task_id, run_id, phase, round_no, kind, state, error,"
        " error_class, origin, created_at, metrics_json)"
        " VALUES (?,?,?,?,?,'failed',?,?,?,?,?)",
        (
            f"t-{kind}-{origin}-{error_class}",
            store.run_id,
            pm.OPERATOR_TUNING,
            1,
            kind,
            error,
            error_class,
            origin,
            "2026-10-22T08:00:00+00:00",
            json.dumps(metrics, ensure_ascii=False) if metrics else None,
        ),
    )
    store._conn.commit()


def test_prompt_reports_accepted_proposals_that_failed(tmp_path):
    """被接纳但执行失败的提案要反馈给提案方——**这是一条此前断开的回路**。

    门禁拒绝走 policy_denial，带 rule 与 hint，agent 读了能改；执行器拒绝是任务失败，
    不走那条通道。真机验出过：三条提案 evidence 全给对、门禁放行、执行器说"缺少算子
    名"，两个任务以 contract_violation 失败，而 agent 侧 `denied: 0`——它收到的全部
    反馈是"提案被接纳"。
    """
    from msagent.tuner_orchestrator.state.store import StateStore

    run_dir = _seed_operator_run(tmp_path)
    store = StateStore(run_dir, run_dir.name)
    store.create_run(model="demo")
    try:
        _seed_failed_proposal(
            store,
            kind="attribution.locate",
            error="缺少算子名，不知道把定位结果写回哪个候选",
            error_class="contract_violation",
        )
        proj = project(run_dir, phase=pm.OPERATOR_TUNING, round_no=1, store=store)
        assert len(proj.failed_proposals) == 1
        text = render_role(proj, "operator")
        assert "被接纳的提案里，这些执行失败了" in text
        assert "缺少算子名" in text
        assert "接纳只说明门禁放行" in text
    finally:
        store.close()


def test_coordinator_dispatched_failures_are_not_blamed_on_the_agent(tmp_path):
    """协调器直派的任务失败不进这一节——它改不了那件事。

    混进来的代价是让它去改一件自己管不着的事，而那会消耗它本就有限的调起额度。
    """
    from msagent.tuner_orchestrator.state.store import StateStore

    run_dir = _seed_operator_run(tmp_path)
    store = StateStore(run_dir, run_dir.name)
    store.create_run(model="demo")
    try:
        _seed_failed_proposal(
            store,
            kind="op.baseline",
            error="基准命令跑失败",
            error_class="script_failed",
            origin="coordinator",
        )
        proj = project(run_dir, phase=pm.OPERATOR_TUNING, round_no=1, store=store)
        assert proj.failed_proposals == ()
    finally:
        store.close()


def test_environment_failures_are_marked_as_not_the_proposals_fault(tmp_path):
    """environment 类要说明"重提同样参数仍会失败"——否则它会白耗额度反复重提。"""
    from msagent.tuner_orchestrator.state.store import StateStore

    run_dir = _seed_operator_run(tmp_path)
    store = StateStore(run_dir, run_dir.name)
    store.create_run(model="demo")
    try:
        _seed_failed_proposal(
            store,
            kind="op.edit",
            error="工程仓没有版本控制",
            error_class="environment",
        )
        proj = project(run_dir, phase=pm.OPERATOR_TUNING, round_no=1, store=store)
        text = render_role(proj, "operator")
        assert "environment" in text
        assert "重提同样" in text
    finally:
        store.close()


def test_count_is_right_immediately_after_an_install(tmp_path):
    """装了新版之后立刻就要算对，不必等下一次 resume 落新分界点。

    `handoff-prompt` 不构造协调器（它承诺不改动任何状态），故它读到的是上一次运行
    记下的分界点。真机上就是这么多算的：装完之后渲染出"第 5 次、还剩 0 次"，而协调器
    真实调起时是 `attempt: 1`。
    """
    import json as _json_mod

    from msagent.tuner_orchestrator.state import codeid
    from msagent.tuner_orchestrator.state.store import StateStore

    run_dir = _seed_operator_run(tmp_path)
    # 落一份"上一版代码"的身份记录，分界点在很久以前
    path = codeid.state_path(run_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        _json_mod.dumps({"code_id": "oldoldoldoldold", "since": "2026-01-01T00:00:00+00:00"}),
        encoding="utf-8",
    )
    store = StateStore(run_dir, run_dir.name)
    store.create_run(model="demo")
    try:
        for _ in range(5):
            store._conn.execute(
                "INSERT INTO events (run_id, ts, type, phase, round_no, payload_json)"
                " VALUES (?,?,?,?,?,?)",
                (
                    store.run_id,
                    "2026-02-01T00:00:00+00:00",
                    "agent_invoked",
                    pm.OPERATOR_TUNING,
                    1,
                    "{}",
                ),
            )
        store._conn.commit()
        proj = project(run_dir, phase=pm.OPERATOR_TUNING, round_no=1, store=store)
        assert proj.invocations_used == 0, "身份已变，旧账不该计入"
        # 且没有写盘——那个命令承诺不改动状态
        assert _json_mod.loads(path.read_text(encoding="utf-8"))["code_id"] == (
            "oldoldoldoldold"
        )
    finally:
        store.close()


# ------------------------------------------------- 算子迭代历史的投影与渲染


def _tuning_run(tmp_path: Path, *, round1_us: float = 266.0) -> Path:
    """摆一个有两轮实测的算子调优 run（round1 缺省劣化，round2 改善）。

    读数形态按 result_saver 落盘的实样（``{variant}_event_*.json`` +
    ``kernel_avg_us``）——投影走 ``om.iteration_state`` 同源组装，摆错形态
    读到的就是 None，用例会以"读数缺失"而非"断言失败"暴露。
    """
    run_dir = make_run(
        tmp_path,
        baseline=BASELINE,
        hotspots={"round": 1, "non_operator": False, "candidates": [SELECTED]},
    )
    op = SELECTED["op"]
    base = run_dir / "round-1" / "tuning" / op
    base.mkdir(parents=True, exist_ok=True)
    _write(
        run_dir / "state" / "op-r1.json",
        {"op_state": "CANDIDATE_EDIT", "edit_round": 2, "profile_retries": 0},
    )
    _write(base / "scope.json", {"op": op, "timing_direction": "lower"})
    (base / "baseline").mkdir(exist_ok=True)
    _write(
        base / "baseline" / "baseline_event_20261021T010000Z.json",
        {"op": op, "variant": "baseline", "kernel_avg_us": 250.053, "status": "ok"},
    )
    for index, us in ((1, round1_us), (2, 230.0)):
        round_dir = base / "rounds" / str(index)
        round_dir.mkdir(parents=True, exist_ok=True)
        _write(
            round_dir / f"round{index}_event_20261021T02000{index}Z.json",
            {"op": op, "variant": f"round{index}", "kernel_avg_us": us, "status": "ok"},
        )
        # 可归属产物集（真机 #1）：patch+edit 定指纹、实测产物带同章——缺章的
        # 读数在 iteration_state 里按"未测到"处理，after_us 断言会翻 None
        (round_dir / "patch.diff").write_text(
            f"diff --git a/ops/{op}.py b/ops/{op}.py\n", encoding="utf-8"
        )
        _write(round_dir / "edit.json", {"tree": "/x", "variable": f"变量{index}"})
        stamp = om.round_edit_fingerprint(round_dir)
        _write(
            round_dir / "accuracy.json",
            {"pass": True, "exit_code": 0, "measured_diff_sha256": stamp},
        )
        _write(
            round_dir / "perf.json",
            {"measured": True, "measured_diff_sha256": stamp},
        )
    return run_dir


def test_projection_carries_the_iteration_history(tmp_path):
    """算子调优阶段投影带出迭代历史（真机 #28a）：continue 后 agent 得看得到
    上一轮实测了什么、方向如何。"""
    proj = project(_tuning_run(tmp_path), phase=pm.OPERATOR_TUNING, round_no=1)
    assert proj.op_iteration["baseline_us"] == 250.053
    rounds = proj.op_iteration["rounds"]
    assert [r["round"] for r in rounds] == [1, 2]
    assert rounds[0]["after_us"] == 266.0
    assert rounds[0]["speedup_pct"] == -6.377  # 250.053 → 266.0：变慢 6.4%
    assert rounds[1]["speedup_pct"] > 0


def test_other_phases_carry_no_iteration_history(tmp_path):
    """非算子调优阶段不组装迭代历史——那节的数字只对当前候选有意义。"""
    proj = project(_tuning_run(tmp_path), phase=pm.ATTRIBUTION, round_no=1)
    assert proj.op_iteration == {}


def test_projection_carries_the_run_goal_into_the_iteration_state(tmp_path):
    """intent.goal.target_gain_pct 同源进迭代状态——投影与协调器喂冻结的口径
    一致（真机账 #4：用户显式收益目标没进停止判据）。

    投影这一份喂给提示词：agent 看到的达标线得和机器判的停止准则是同一条，
    两条线不一致时它的编辑策略（何时乘胜追击、何时收手）就是错的。
    """
    run_dir = _tuning_run(tmp_path)
    _write(
        run_dir / "state" / "intent.json",
        {**INTENT, "goal": {"target_gain_pct": 20.0}},
    )
    proj = project(run_dir, phase=pm.OPERATOR_TUNING, round_no=1)
    assert proj.op_iteration["goal"]["goal_pct"] == 20.0


def test_projection_leaves_the_goal_unset_without_one_in_intent(tmp_path):
    """意图没带目标时维持现状——不造缺省值，脚本按噪声带判达标。"""
    run_dir = _tuning_run(tmp_path)
    _write(
        run_dir / "state" / "intent.json",
        {k: v for k, v in INTENT.items() if k != "goal"},
    )
    proj = project(run_dir, phase=pm.OPERATOR_TUNING, round_no=1)
    assert proj.op_iteration["goal"]["goal_pct"] is None


def test_role_prompt_states_the_goal_line_when_set(tmp_path):
    """显式目标时提示词写明达标线按目标判——agent 得知道"多好才算够"。

    只渲染噪声带的话，agent 会按噪声带的线预期收手，而机器按 20% 的目标判：
    它在 6% 改善时就停手提案，机器却判 continue 继续派活——两边预期脱节。
    """
    run_dir = _tuning_run(tmp_path)
    _write(
        run_dir / "state" / "intent.json",
        {**INTENT, "goal": {"target_gain_pct": 20.0}},
    )
    text = render_role(
        project(run_dir, phase=pm.OPERATOR_TUNING, round_no=1), "operator"
    )
    assert "用户目标收益 20.0%" in text
    assert "达标线按它判" in text


def test_role_prompt_renders_edit_history_with_direction_words(tmp_path):
    """角色提示词渲染迭代历史，方向写成人话（真机 #28：-6.377% 的 delta 在
    agent 眼里与"6.377% 的变化量"无法区分，它原样重提了同一份改动）。"""
    text = render_role(
        project(_tuning_run(tmp_path), phase=pm.OPERATOR_TUNING, round_no=1), "operator"
    )
    assert "已试过的编辑与实测结果" in text
    assert "250.053" in text  # 基线绝对读数
    assert "变慢 6.377%" in text  # 劣化轮的方向化结论，不是裸 delta
    assert "变快" in text
    # 轮间回退（0e56bd9 记账②）：劣化轮由控制面自动回退，回退未成才落在 agent 头上
    assert "自动回退" in text
    assert "单变量归因" in text


def test_role_prompt_omits_revert_guidance_without_a_worse_round(tmp_path):
    """没有负收益轮时不渲染回退引导——引导须与事实相符，空喊会稀释可信度。"""
    text = render_role(
        project(
            _tuning_run(tmp_path, round1_us=240.0), phase=pm.OPERATOR_TUNING, round_no=1
        ),
        "operator",
    )
    assert "已试过的编辑与实测结果" in text
    assert "自动回退" not in text


# ----------------- op.plan 修订教育（11-08 件3：整面复用，禁手拼字段集）


def test_projection_flags_whether_a_plan_is_on_disk(tmp_path):
    """投影带出 plan_present：盘上该算子有 plan.json 即真、没有即假。

    教育面据此区分「首提」与「修订」——修订才渲染整面复用纪律。
    """
    run_dir = make_run(
        tmp_path,
        baseline=BASELINE,
        hotspots={"round": 1, "non_operator": False, "candidates": [SELECTED]},
    )
    proj = project(run_dir, phase=pm.OPERATOR_TUNING, round_no=1)
    assert proj.plan_present is False
    _write_nested(
        run_dir / "round-1" / "tuning" / SELECTED["op"] / "plan.json",
        {"op": SELECTED["op"], "benchmark_command": ["python", "bench.py"]},
    )
    proj = project(run_dir, phase=pm.OPERATOR_TUNING, round_no=1)
    assert proj.plan_present is True


def test_op_plan_revision_education_renders_only_for_revisions(tmp_path):
    """等 op.plan 且盘上已有 plan.json（修订形态）→ 渲染「整面复用」教育板；
    首提（盘上没有 plan.json）不渲染。

    真机 r2 三连形态的对面拦截：0034 手拼丢 align_command、0036 手拼带旧判据
    静默覆盖回旧版——修订的正确形态只有一种：整面复用盘上那份改参。
    """
    run_dir = make_run(
        tmp_path,
        baseline=BASELINE,
        hotspots={"round": 1, "non_operator": False, "candidates": [SELECTED]},
    )
    proj = project(run_dir, phase=pm.OPERATOR_TUNING, round_no=1)
    proj.pending_action = "op.plan"
    proj.plan_present = False
    assert "修订 op.plan＝整面复用盘上那份" not in render_role(proj, "operator")
    _write_nested(
        run_dir / "round-1" / "tuning" / SELECTED["op"] / "plan.json",
        {"op": SELECTED["op"], "benchmark_command": ["python", "bench.py"]},
    )
    proj = project(run_dir, phase=pm.OPERATOR_TUNING, round_no=1)
    proj.pending_action = "op.plan"
    assert proj.plan_present is True
    text = render_role(proj, "operator")
    assert "修订 op.plan＝整面复用盘上那份" in text
    assert "手拼" in text
