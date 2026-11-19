"""域弧子状态机的测试（SB2-4 ⑦：DOMAIN_SERVING/DOMAIN_QUANT 相位的推进器）。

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

import pytest

from tuner.domains.brief import (
    DomainBriefSources,
    LeaseGrant,
    build_domain_brief,
)
from tuner.phases import domain_machine as dm
from tuner.phases import model as pm

# ---------------------------------------------------------------- 迁移表


def test_transitions_table_is_total_and_control_terminal():
    """迁移表唯一权威：七态全声明、CONTROL 终态零出边、其余态非空出边。"""
    assert dm.DOMAIN_STATES == frozenset(dm.DOMAIN_TRANSITIONS)
    assert dm.DOMAIN_TRANSITIONS[dm.DOMAIN_CONTROL] == frozenset()
    for state, targets in dm.DOMAIN_TRANSITIONS.items():
        if state != dm.DOMAIN_CONTROL:
            assert targets, f"{state} 零出边＝死态"
        assert targets <= dm.DOMAIN_STATES
    # 环路必须经既有边（APPLY 自环＝跳支；ADJUDICATE→APPLY＝下一支）
    assert dm.DOMAIN_APPLY in dm.DOMAIN_TRANSITIONS[dm.DOMAIN_APPLY]
    assert dm.DOMAIN_APPLY in dm.DOMAIN_TRANSITIONS[dm.DOMAIN_ADJUDICATE]
    assert dm.is_legal_domain_transition(dm.DOMAIN_COLLECT, dm.DOMAIN_SPAWN)
    assert not dm.is_legal_domain_transition(dm.DOMAIN_MEASURE, dm.DOMAIN_APPLY)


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


def test_lease_window_min_of_disposable_and_cap():
    """轮租约＝min(可支配余量, 域类型上限)；负余量钳 0；无预算面按上限整租。"""
    assert dm.lease_window_for(20000, 14400) == 14400
    assert dm.lease_window_for(5000, 14400) == 5000
    assert dm.lease_window_for(-100, 14400) == 0
    assert dm.lease_window_for(None, 14400) == 14400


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
        remaining_disposable_s=5000.0,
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


# ---------------------------------------------------------------- apply 面

ARGV = [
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
]


def test_merge_serving_flags_replace_add_remove():
    """增量合并三形态：在位替换（值 token 独立）、缺席追加、False 摘除；
    True＝裸开关。位置参数段（entrypoint/模型路径）原样保留。"""
    merged = dm.merge_serving_flags(
        ARGV,
        {
            "max-num-batched-tokens": 16384,  # 替换
            "gpu-memory-utilization": 0.92,  # 追加
            "enable-prefix-caching": False,  # 摘除
            "enable-expert-parallel": True,  # 裸开关追加
        },
    )
    assert merged[:3] == ["vllm", "serve", "/data/models/Qwen3-30B-A3B"]
    i = merged.index("--max-num-batched-tokens")
    assert merged[i + 1] == "16384"  # 值是独立 token（spawn 面逐项 exec）
    assert merged[i + 2] == "--tensor-parallel-size"  # 旧值 8192 被替换、被摘除的开关不挡道
    assert "8192" not in merged
    assert "--enable-prefix-caching" not in merged
    j = merged.index("--gpu-memory-utilization")
    assert merged[j + 1] == "0.92"
    k = merged.index("--enable-expert-parallel")
    assert k == len(merged) - 1  # 裸开关表尾收束＝无值 token 跟随
    assert "--port" in merged and "8008" in merged  # 未提及的照旧


def test_merge_serving_flags_replace_all_snapshot():
    """整场面（config_snapshot）：现有旗标全摘、快照旗标整体落位；
    位置参数保留。"""
    merged = dm.merge_serving_flags(
        ARGV, {"port": 9001, "tensor-parallel-size": 8}, replace_all=True
    )
    assert merged[:3] == ["vllm", "serve", "/data/models/Qwen3-30B-A3B"]
    assert merged[3:] == [
        "--port",
        "9001",
        "--tensor-parallel-size",
        "8",
    ]
    assert "8192" not in merged and "--enable-prefix-caching" not in merged


def test_merge_serving_flags_normalizes_equals_and_duplicates():
    """``--key=value`` 形态按 ``=`` 前段取键、替换归一成分离 token；
    重复键首个替换、后续出现（含旧值）不残留。"""
    argv = ["vllm", "serve", "/m", "--block-size=128", "--seed", "1", "--seed", "2"]
    merged = dm.merge_serving_flags(argv, {"block-size": 64, "seed": 42})
    assert merged == ["vllm", "serve", "/m", "--block-size", "64", "--seed", "42"]
    assert "2" not in merged and "1" not in merged and "128" not in merged


def test_merge_serving_flags_non_list_returns_empty():
    """无起服面＝无合并面（调用方按不可落面处置——apply 返回 None）。"""
    assert dm.merge_serving_flags(None, {"port": 9001}) == []


def test_apply_proposal_serving_flags_and_env():
    """serving_flags/env 增量合并进派生 resolved；其余键（量具口径/
    设备面）原样携带——同口径 pair 的机器面保证。"""
    resolved = {
        "serve_command": list(ARGV),
        "env": {"VLLM_USE_V1": "1"},
        "aisbench_args": {"perf": {"num_prompts": 512}},
        "npu_devices": "4,5,6,7",
    }
    proposal = {
        "id": "prop-001",
        "kind": "serving_flags",
        "change": {
            "serving_flags": {"max-num-batched-tokens": 16384},
            "env": {"VLLM_CHUNKED_PREFILL": "1"},
            "files": [],
        },
    }
    derived = dm.apply_proposal_to_resolved(resolved, proposal)
    assert derived is not None
    i = derived["serve_command"].index("--max-num-batched-tokens")
    assert derived["serve_command"][i + 1] == "16384"
    assert derived["env"] == {"VLLM_USE_V1": "1", "VLLM_CHUNKED_PREFILL": "1"}
    assert derived["aisbench_args"] == resolved["aisbench_args"]
    assert derived["npu_devices"] == resolved["npu_devices"]
    assert resolved["serve_command"][i + 1] == "8192"  # 入参不改


def test_apply_proposal_snapshot_replaces_faces():
    """config_snapshot：旗标/环境两面整体替换（快照＝完整生效面）。

    快照必须覆盖基线全部旗标——整体替换语义下「没提到」等于「摘掉」，
    故完整性是落面前提（不完整的另见下一腿）。
    """
    resolved = {"serve_command": list(ARGV), "env": {"OLD": "1"}}
    proposal = {
        "id": "snap-001",
        "kind": "config_snapshot",
        "change": {
            "serving_flags": {
                "port": 9001,
                "max-num-batched-tokens": 16384,
                "enable-prefix-caching": True,
                "tensor-parallel-size": 4,
            },
            "env": {"NEW": "2"},
            "files": [],
        },
    }
    derived = dm.apply_proposal_to_resolved(resolved, proposal)
    assert derived is not None
    assert derived["serve_command"] == [
        "vllm",
        "serve",
        "/data/models/Qwen3-30B-A3B",
        "--port",
        "9001",
        "--max-num-batched-tokens",
        "16384",
        "--enable-prefix-caching",
        "--tensor-parallel-size",
        "4",
    ]
    assert derived["env"] == {"NEW": "2"}


def test_incomplete_snapshot_is_refused_before_it_can_break_the_launch():
    """不完整的 config_snapshot 落不了面，且理由点名缺了哪些旗标。

    真机 115 实锤：serving 桩交了只含两个增量键的「快照」，整体替换把
    `--port`/`--served-model-name`/`--tensor-parallel-size` 全摘掉——vllm
    用缺省值在 0.0.0.0:8000 健康起来了，而就绪探测打 127.0.0.1:8004，900s
    超时、确定性重试三次，每次复现同一个错配置。服务「起得来但不是我们要
    的那个」比起不来更难归因，故在落面前拦下并具名。
    """
    resolved = {"serve_command": list(ARGV), "env": {}}
    partial = {
        "id": "stub-serving-snapshot",
        "kind": "config_snapshot",
        "change": {
            "serving_flags": {"max-num-batched-tokens": 16384},
            "env": {},
            "files": [],
        },
    }
    assert dm.apply_proposal_to_resolved(resolved, partial) is None
    reason = dm.apply_refusal(resolved, partial)
    assert reason is not None
    assert "config_snapshot 不完整" in reason
    for flag in ("--port", "--enable-prefix-caching", "--tensor-parallel-size"):
        assert flag in reason

    # 增量类（kind=serving_flags）不受完整性门约束——它的语义本就是增量
    delta = {**partial, "kind": "serving_flags"}
    derived = dm.apply_proposal_to_resolved(resolved, delta)
    assert derived is not None
    assert "--port" in derived["serve_command"]  # 基线旗标留在原位
    assert dm.apply_refusal(resolved, delta) is None


def test_apply_proposal_files_unsupported():
    """files 类 v1 边界：返 None（不可落面——逐支记账跳过，不静默丢）。"""
    assert (
        dm.apply_proposal_to_resolved(
            {"serve_command": list(ARGV)},
            {"id": "f1", "kind": "files", "change": {"serving_flags": {}, "env": {}, "files": [{"path": "x"}]}},
        )
        is None
    )


def test_apply_proposal_flags_without_serve_command_none():
    """旗标面非空但 resolved 无起服面＝不落面——起服会拿基线 serve 测提案
    （错配归因），宁跳不错测。"""
    assert (
        dm.apply_proposal_to_resolved(
            {"env": {}},
            {
                "id": "p1",
                "kind": "serving_flags",
                "change": {"serving_flags": {"port": 9001}, "env": {}, "files": []},
            },
        )
        is None
    )


def test_ordered_proposals_by_priority():
    """按 (priority, id) 稳定排序（priority 小者先测）；缺席 priority 垫底。

    v1.2 路径制（五裁②）：入参＝装载器出的**好提案列表**（本层纯排序
    零 IO——装载归 load_result_proposals，往返钉在 test_domain_handoff）。"""
    proposals = [
        {"id": "b", "priority": 2},
        {"id": "a", "priority": 1},
        {"id": "d", "priority": 2},
        {"id": "c"},  # 缺 priority
    ]
    assert [p["id"] for p in dm.ordered_proposals(proposals)] == ["a", "b", "d", "c"]
    assert dm.ordered_proposals([]) == []


# ---------------------------------------------------------------- 判定


def test_adjudicate_keep_above_band():
    """增益超带＋golden 过＝KEEP（带内含持平＝无增益的对照面在下一钉）。"""
    verdict = dm.adjudicate_proposal(
        measured_delta_pct=3.0,
        noise_band_pct=1.2,
        golden_required=True,
        golden_pass=True,
    )
    assert verdict["outcome"] == "keep"
    assert verdict["gates"]["gain_above_band"] is True


def test_adjudicate_reject_within_band():
    """带内增益＝无增益（27B 终裁案例：-0.96%≈噪声带内判无增益的同族）。"""
    verdict = dm.adjudicate_proposal(
        measured_delta_pct=0.9,
        noise_band_pct=1.2,
        golden_required=True,
        golden_pass=True,
    )
    assert verdict["outcome"] == "reject"
    assert verdict["reason"] == "within_noise_band"


def test_adjudicate_band_absent_old_rule():
    """带缺席退回旧口径（增量 ≥ 0 即保留）——不拿猜的带拦人。"""
    verdict = dm.adjudicate_proposal(
        measured_delta_pct=0.0,
        noise_band_pct=None,
        golden_required=False,
        golden_pass=None,
    )
    assert verdict["outcome"] == "keep"
    verdict = dm.adjudicate_proposal(
        measured_delta_pct=-0.1,
        noise_band_pct=None,
        golden_required=False,
        golden_pass=None,
    )
    assert verdict["outcome"] == "reject"
    assert verdict["reason"] == "negative_gain"


def test_adjudicate_golden_required_unmeasured():
    """golden 要求在场而未测＝REJECT（golden_unmeasured）——采纳必须过精度；
    未过＝golden_failed（区分「判负」与「没判」）。"""
    verdict = dm.adjudicate_proposal(
        measured_delta_pct=3.0,
        noise_band_pct=1.0,
        golden_required=True,
        golden_pass=None,
    )
    assert verdict["outcome"] == "reject"
    assert verdict["reason"] == "golden_unmeasured"
    verdict = dm.adjudicate_proposal(
        measured_delta_pct=3.0,
        noise_band_pct=1.0,
        golden_required=True,
        golden_pass=False,
    )
    assert verdict["reason"] == "golden_failed"


def test_adjudicate_regressed_axis():
    """点名轴回归＝REJECT（延迟涨超 5% 带宽）。"""
    verdict = dm.adjudicate_proposal(
        measured_delta_pct=3.0,
        noise_band_pct=1.0,
        golden_required=False,
        golden_pass=None,
        regressed_axes=["ttft"],
    )
    assert verdict["outcome"] == "reject"
    assert verdict["reason"] == "axis_regression"


def test_latency_axes_read_the_keys_the_aggregator_actually_writes():
    """端到端键形：真跑聚合产出延迟面，再喂两道延迟门判读。

    这条腿的由来是一个结构性盲区：``LATENCY_AXES`` 的值键此前抄的是
    ``benchmark._LATENCY_KEYS`` 的**轮件**键（``median_ttft_ms``），而判读
    读的是**聚合件** ``perf_summary.latency``（键形 ``ttft_median_ms``）
    ——取不到值就 continue，于是延迟回归门即便有轴输入也恒判「无回归」。
    手写 latency 夹具防不住：夹具用什么键，判读就读得到什么键。故此处
    不手写键名，直接拿聚合器的真实产物当输入。
    """
    from tuner.executors.benchmark import _latency_summary

    latency, _ = _latency_summary(  # noqa: SLF001
        [
            {
                "data": {
                    "median_ttft_ms": 2000.0,
                    "median_tpot_ms": 40.0,
                    "median_itl_ms": 38.0,
                }
            }
        ]
    )
    # 轴词→值键的映射必须能在真实产物里取到每一个轴
    for axis, key in dm.LATENCY_AXES:
        assert key in latency, f"{axis} 轴的值键 {key} 不在聚合产物里"
        assert latency[key] is not None

    # SLO 门：2000ms 实测 vs 1500ms 上限＝超限（键形对不上时这里会是 []）
    assert dm._slo_violations({"ttft": 1500.0}, latency) == ["ttft"]  # noqa: SLF001
    assert dm._slo_violations({"ttft": 2500.0}, latency) == []  # noqa: SLF001


def test_regressed_axes_reads_the_aggregated_latency_keys(tmp_path):
    """相对回归门同一条键形腿：基线侧与候选侧都走聚合件真键。

    1800ms 基线 → 2000ms 候选＝涨 11.1%（> 5% 带）判回归；1850ms＝涨 2.8%
    不判。键形对不上时两种输入都会得到 []（门静默失效）。
    """
    from tuner.executors.benchmark import _latency_summary

    def agg(ttft_ms: float) -> dict:
        latency, _ = _latency_summary(  # noqa: SLF001
            [{"data": {"median_ttft_ms": ttft_ms, "median_tpot_ms": 40.0,
                       "median_itl_ms": 38.0}}]
        )
        return latency

    baseline_dir = tmp_path / "baseline" / "e2e"
    baseline_dir.mkdir(parents=True)
    (baseline_dir / "perf_summary.json").write_text(
        json.dumps({"throughput_median": 100.0, "latency": agg(1800.0)}),
        encoding="utf-8",
    )
    assert dm._regressed_axes(["ttft"], agg(2000.0), tmp_path) == ["ttft"]  # noqa: SLF001
    assert dm._regressed_axes(["ttft"], agg(1850.0), tmp_path) == []  # noqa: SLF001


def test_adjudicate_latency_slo_violation():
    """延迟 SLO 绝对上限超限＝REJECT——与回归门并列的第二道延迟门。

    为什么不能只有回归门：基线本身就踩着 SLO 时「相对基线没涨」不代表
    合格（用户要的是绝对数达标）；反过来基线很快时涨 5% 也未必破 SLO。
    增益达标、精度在场、无相对回归，仅 SLO 超限也必须 REJECT。
    """
    verdict = dm.adjudicate_proposal(
        measured_delta_pct=9.0,
        noise_band_pct=1.0,
        golden_required=False,
        golden_pass=None,
        regressed_axes=[],
        slo_violations=["ttft"],
    )
    assert verdict["outcome"] == "reject"
    assert verdict["reason"] == "latency_slo_violation"
    assert verdict["gates"]["latency_slo"] is False
    # 未声明/未超限＝门开，且门键常驻（账面可见「这道门判过」）
    clean = dm.adjudicate_proposal(
        measured_delta_pct=9.0,
        noise_band_pct=1.0,
        golden_required=False,
        golden_pass=None,
    )
    assert clean["outcome"] == "keep"
    assert clean["gates"]["latency_slo"] is True


def test_slo_violations_only_judges_what_it_can_read():
    """SLO 判读的降级纪律：未声明/无读数＝None（判不了，不拦人）；
    轴没量到不算违约；轴词只认 LATENCY_AXES（ttft/tpot/itl）。"""
    assert dm._slo_violations({}, {"ttft_median_ms": 9999}) is None  # noqa: SLF001
    assert dm._slo_violations({"ttft": 100}, None) is None  # noqa: SLF001
    # 该轴没量到：缺席不当违约（量不出不拦人，与回归轴同款）
    assert dm._slo_violations(  # noqa: SLF001
        {"ttft": 100.0}, {"tpot_median_ms": 50.0}
    ) == []
    # 达标与超限
    assert dm._slo_violations(  # noqa: SLF001
        {"ttft": 100.0, "tpot": 50.0},
        {"ttft_median_ms": 99.9, "tpot_median_ms": 50.1},
    ) == ["tpot"]
    # 未知轴：读侧兜底跳过（brief 校验器已在落盘期封死词表）
    assert dm._slo_violations(  # noqa: SLF001
        {"nope": 1.0}, {"ttft_median_ms": 10.0}
    ) == []


def test_adjudicate_nothing_measured():
    """无读数＝REJECT（nothing_measured）——测量没成不算提案的账。"""
    verdict = dm.adjudicate_proposal(
        measured_delta_pct=None,
        noise_band_pct=1.0,
        golden_required=False,
        golden_pass=None,
    )
    assert verdict["outcome"] == "reject"
    assert verdict["reason"] == "nothing_measured"


def test_best_keeper_id_picks_max_measured():
    """最优 keeper＝keep 集实测增量最大者；claims（expected_effect）不参与
    排序——两列分记，判定只认实测列。"""
    rows = [
        {"proposal_id": "p1", "outcome": "keep", "measured_delta_pct": 0.4},
        {"proposal_id": "p2", "outcome": "keep", "measured_delta_pct": 2.5},
        {"proposal_id": "p3", "outcome": "reject", "measured_delta_pct": 9.9},
        {"proposal_id": "p4", "outcome": "skip", "measured_delta_pct": None},
    ]
    assert dm.best_keeper_id(rows) == "p2"
    assert dm.best_keeper_id(rows[:1] + rows[2:]) == "p1"
    assert dm.best_keeper_id(rows[2:]) is None


def test_delta_pct_guards():
    """缺侧/零基线＝None（量不出不冒充）；负基线走绝对值分母。"""
    assert dm.delta_pct(110.0, 100.0) == 10.0
    assert dm.delta_pct(None, 100.0) is None
    assert dm.delta_pct(110.0, None) is None
    assert dm.delta_pct(110.0, 0.0) is None
    assert dm.delta_pct(90.0, -100.0) == 190.0  # (90-(-100))/|-100|


# ---------------------------------------------------------------- decide 矩阵


def _inputs(**overrides) -> dict[str, Any]:
    """出：一份在 DOMAIN_COLLECT 语境下的基底输入（逐测试覆写）。"""
    base: dict[str, Any] = {
        "domain_state": dm.DOMAIN_COLLECT,
        "slot": "serving",
        "macro_cycle": 0,
        "spawn_attempts": 1,
        "proposal_ids": ["prop-001", "prop-002"],
        "proposal_kinds": {"prop-001": "serving_flags", "prop-002": "env"},
        "proposal_cursor": 0,
        "verdict_rows": [],
        "result_status": "partial",
        "recommendation": "reloop_self",
        "collect_outcome": "delivered",
        "proposal_count": 2,
    }
    base.update(overrides)
    return base


def test_decide_yield_paths():
    """YIELD：停毕→SPAWN；停不掉→CONTROL（现场问题）；在途→None 停留。"""
    d = dm.decide_next_domain_state(
        _inputs(domain_state=dm.DOMAIN_YIELD, service_stopped=True)
    )
    assert d.target == dm.DOMAIN_SPAWN and d.reason == dm.DomainReason.YIELD_DONE
    d = dm.decide_next_domain_state(
        _inputs(domain_state=dm.DOMAIN_YIELD, stop_failed=True)
    )
    assert d.target == dm.DOMAIN_CONTROL and d.reason == dm.DomainReason.YIELD_FAILED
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
    assert d.target == dm.DOMAIN_APPLY and d.reason == dm.DomainReason.RESULT_DELIVERED
    d = dm.decide_next_domain_state(
        _inputs(result_status="completed", proposal_count=0, proposal_ids=[])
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
    # status=failed 的交卷同样走重试面
    d = dm.decide_next_domain_state(_inputs(result_status="failed"))
    assert d.target == dm.DOMAIN_SPAWN


def test_decide_apply_paths():
    """APPLY：files 类跳支自环（detail 点名提案）；起服毕→MEASURE；
    起服失败/在途→None（走熔断器）；游标越界→CONTROL（全跳兜底）。"""
    d = dm.decide_next_domain_state(
        _inputs(
            domain_state=dm.DOMAIN_APPLY,
            proposal_kinds={"prop-001": "files", "prop-002": "env"},
        )
    )
    assert d.target == dm.DOMAIN_APPLY  # 自环＝跳支
    assert d.reason == dm.DomainReason.PROPOSAL_SKIPPED
    assert d.detail["proposal_id"] == "prop-001"
    d = dm.decide_next_domain_state(
        _inputs(domain_state=dm.DOMAIN_APPLY, service_started=True)
    )
    assert d.target == dm.DOMAIN_MEASURE
    assert d.reason == dm.DomainReason.PROPOSAL_APPLIED
    assert d.detail["proposal_id"] == "prop-001"
    assert (
        dm.decide_next_domain_state(
            _inputs(domain_state=dm.DOMAIN_APPLY, service_start_failed=True)
        )
        is None
    )
    assert dm.decide_next_domain_state(_inputs(domain_state=dm.DOMAIN_APPLY)) is None
    d = dm.decide_next_domain_state(
        _inputs(domain_state=dm.DOMAIN_APPLY, proposal_cursor=2)
    )
    assert d.target == dm.DOMAIN_CONTROL


def test_decide_measure_paths():
    """MEASURE：测量未齐→None；齐→ADJUDICATE 且 verdict_row 随决议进
    detail（离线可复算）；golden 未过是有效业务结论照进判定。"""
    pending = _inputs(
        domain_state=dm.DOMAIN_MEASURE,
        golden_required=True,
        perf_rounds_done=2,
        measure_rounds_target=4,
    )
    assert dm.decide_next_domain_state(pending) is None
    ready = _inputs(
        domain_state=dm.DOMAIN_MEASURE,
        golden_required=True,
        perf_rounds_done=4,
        measure_rounds_target=4,
        aggregate_present=True,
        golden_compare_pass=True,
        measured_delta_pct=3.0,
        noise_band_pct=1.0,
        claimed_delta_pct=5.0,
        current_proposal_id="prop-001",
    )
    d = dm.decide_next_domain_state(ready)
    assert d.target == dm.DOMAIN_ADJUDICATE
    assert d.reason == dm.DomainReason.MEASUREMENT_DONE
    row = d.detail["verdict_row"]
    assert row["outcome"] == "keep"
    assert row["proposal_id"] == "prop-001"
    assert row["measured_delta_pct"] == 3.0  # 实测列
    assert row["claimed_delta_pct"] == 5.0  # claim 列（分记不混）
    # golden 判负＝有效业务结论：测量齐（比对件在场）照进判定 → reject 行
    d = dm.decide_next_domain_state(
        _inputs(
            domain_state=dm.DOMAIN_MEASURE,
            golden_required=True,
            perf_rounds_done=4,
            measure_rounds_target=4,
            aggregate_present=True,
            golden_compare_pass=False,
            measured_delta_pct=3.0,
            noise_band_pct=1.0,
            current_proposal_id="prop-001",
        )
    )
    assert d.detail["verdict_row"]["outcome"] == "reject"
    assert d.detail["verdict_row"]["reason"] == "golden_failed"


def test_decide_adjudicate_paths():
    """ADJUDICATE：判定行滞后→None；还有下一支→APPLY；末支＋复原在途→
    None；末支＋复原毕→CONTROL（detail 带采纳面）。"""
    assert (
        dm.decide_next_domain_state(
            _inputs(domain_state=dm.DOMAIN_ADJUDICATE, verdict_rows=[])
        )
        is None
    )
    d = dm.decide_next_domain_state(
        _inputs(
            domain_state=dm.DOMAIN_ADJUDICATE,
            verdict_rows=[
                {"proposal_id": "prop-001", "outcome": "reject"}
            ],
        )
    )
    assert d.target == dm.DOMAIN_APPLY
    assert d.reason == dm.DomainReason.VERDICT_RECORDED
    last = _inputs(
        domain_state=dm.DOMAIN_ADJUDICATE,
        proposal_cursor=1,
        verdict_rows=[
            {"proposal_id": "prop-001", "outcome": "keep", "measured_delta_pct": 2.5},
            {"proposal_id": "prop-002", "outcome": "reject"},
        ],
    )
    d = dm.decide_next_domain_state(dict(last, restore_needed=True))
    assert d is None  # 复原 serve 在途
    d = dm.decide_next_domain_state(dict(last, restore_needed=True, restore_done=True))
    assert d.target == dm.DOMAIN_CONTROL
    assert d.reason == dm.DomainReason.ROUND_CONTROLLED
    assert d.detail["adopted_proposal_id"] == "prop-001"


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


def test_control_goal_reached_closes():
    """目标达标优先于预算门（测量已发生，收口不费预算——事实非建议）。"""
    decision = dm.control_decision(_control(goal_reached=True, remaining_budget_s=0.0))
    assert decision.target == pm.CLOSE
    assert decision.reason == pm.ExitReason.TARGET_REACHED


def test_control_budget_gate_closes():
    """预算门高于链位（判序第 2 层）：可支配余量不足最小可跑窗＝收口保终报
    ——即使本轮交卷且链内还有未访域也不推进（保终报窗优先于任何推进）。"""
    decision = dm.control_decision(
        _control(remaining_budget_s=100.0, next_domain_phase=pm.DOMAIN_QUANT)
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
            next_domain_phase=pm.DOMAIN_QUANT,
        )
    )
    assert decision.target == pm.BLOCKED
    assert decision.blocked_reason == "BLOCKED_ENV"
    assert "resume --unblock" in decision.detail


def test_control_yield_and_busy_outcomes_block():
    """让渡失败/卡面未清零的轮结局走 BLOCKED_ENV（不进四动映射）。"""
    for outcome in ("yield_failed", "spawn_busy_refused"):
        decision = dm.control_decision(_control(round_outcome=outcome))
        assert decision.target == pm.BLOCKED, outcome
        assert decision.blocked_reason == "BLOCKED_ENV"


def test_control_switch_domain_to_next_slot():
    """链推进自判（五裁①）：终局 delivered＋链内还有下一域 → DOMAIN_QUANT
    （链序前向不回跳——不消费任何插件建议）。"""
    decision = dm.control_decision(
        _control(next_domain_phase=pm.DOMAIN_QUANT)
    )
    assert decision.target == pm.DOMAIN_QUANT
    assert decision.reason == pm.ExitReason.SWITCH_DOMAIN
    assert "delivered" in decision.detail  # 终局随判走档


def test_control_reloop_all_open():
    """三闸全开 → PROFILE(RELOOP_SELF)（machine.advance 自增 macro_cycle）。"""
    decision = dm.control_decision(_control())
    assert decision.target == pm.E_PRIME_REPROFILE
    assert decision.reason == pm.ExitReason.RELOOP_SELF
    assert all(decision.gate_results.values())


def test_control_reloop_gate_closed_reasons():
    """按关门闸给 CLOSE 理由：decay→STOP_NO_GAIN／max_rounds→STOP_MAX_ROUNDS
    ／search_space→STOP_EXHAUSTED／budget→STOP_BUDGET。"""
    decision = dm.control_decision(_control(cycle_gain_pct=0.2))
    assert decision.target == pm.CLOSE
    assert decision.reason == pm.ExitReason.STOP_NO_GAIN
    decision = dm.control_decision(_control(max_rounds=5))
    assert decision.reason == pm.ExitReason.STOP_MAX_ROUNDS
    decision = dm.control_decision(_control(search_space_remaining=False))
    assert decision.reason == pm.ExitReason.STOP_EXHAUSTED
    decision = dm.control_decision(
        _control(remaining_budget_s=5000.0)  # < 3600+3600
    )
    assert decision.reason == pm.ExitReason.STOP_BUDGET


def test_control_internal_failure_falls_to_reloop():
    """failed 轮（重试尽＝域轮 declared_negative，⑥e 域对应物）无下一域时
    照走三闸——不污染 run 级账；有下一域则推进（链不被坏插件扣住，另钉）。"""
    decision = dm.control_decision(_control(round_outcome="failed"))
    assert decision.target == pm.E_PRIME_REPROFILE
    assert decision.reason == pm.ExitReason.RELOOP_SELF


def test_control_failed_outcome_advances_the_chain():
    """failed 也推进链（CHAIN_ADVANCING）：链上其他域不该被一个坏插件扣住
    整条链——宏周期 reloop 会转回来再给它一次。"""
    decision = dm.control_decision(
        _control(round_outcome="failed", next_domain_phase=pm.DOMAIN_QUANT)
    )
    assert decision.target == pm.DOMAIN_QUANT
    assert decision.reason == pm.ExitReason.SWITCH_DOMAIN


def test_control_needs_input_falls_to_reloop():
    """needs_input（要补料）不自动兑现（v1 边界）：status_detail 只记档，
    终局仍走三闸——补料重调是 v2 的事。"""
    decision = dm.control_decision(_control(round_outcome="needs_input"))
    assert decision.target == pm.E_PRIME_REPROFILE
    assert decision.reason == pm.ExitReason.RELOOP_SELF


# ---------------------------------------------------------------- 冻结（IO 点）

RESOLVED = {
    "serve_command": list(ARGV),
    "port": 8008,
    "npu_devices": "4,5,6,7",
    "model_path": "/data/models/Qwen3-30B-A3B",
    "served_model_name": "Qwen3-30B-A3B",
    "env": {"VLLM_USE_V1": "1"},
    "aisbench_args": {
        "perf": {
            "num_prompts": 512,
            "batch_size": 32,
            "input_len": 8192,
            "output_len": 1024,
            "seed": 42,
            "temperature": 0,
        }
    },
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


def _write_brief(run_dir: Path) -> dict[str, Any]:
    """在工作区铺一份合法 brief（freeze 的参照系单源）。"""
    brief = build_domain_brief(
        DomainBriefSources(
            run_dir=run_dir,
            slot="serving",
            macro_cycle=0,
            round_no=7,
            resolved=RESOLVED,
            env_versions=ENV_VERSIONS_DISK,
            npu_type="Ascend910B4",
            baseline_metrics={"throughput_qps": 4000.0},
            noise_band_pct=0.76,
            deadline_wall_clock_s=7200,
            max_turns=80,
            code_id="deadbeef",
            grant=LeaseGrant(
                cards=(4, 5, 6, 7), service_ports=(8008,), lease_window_s=7200
            ),
        )
    )
    workspace = run_dir / "domains" / "serving" / "c0-r7"
    workspace.mkdir(parents=True, exist_ok=True)
    (workspace / "handoff_brief.json").write_text(
        json.dumps(brief), encoding="utf-8"
    )
    return brief


def _write_state(run_dir: Path, **overrides) -> None:
    state: dict[str, Any] = {
        "domain_state": dm.DOMAIN_MEASURE,
        "slot": "serving",
        "macro_cycle": 0,
        "spawn_attempts": 1,
        "proposal_ids": ["prop-001"],
        "proposal_kinds": {"prop-001": "serving_flags"},
        "proposal_cursor": 0,
        "verdict_rows": [],
        "result_status": "partial",
        "recommendation": "reloop_self",
        "failure_kind": None,
        "round_outcome": None,
        "requests": [],
    }
    state.update(overrides)
    state_dir = run_dir / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    (state_dir / "domain-r7.json").write_text(
        json.dumps(state), encoding="utf-8"
    )


def test_freeze_reads_state_brief_and_measurements(tmp_path):
    """冻结面：子状态文件＋工作区 brief（量具协议/基线读数）＋本轮测量件
    （round-N/<tag>/e2e 计数与中位/带/精度判读）一并入账。"""
    run_dir = tmp_path / "tuner-demo"
    _write_brief(run_dir)
    _write_state(run_dir)
    # 铺两轮 perf（未齐——target＝1 warmup＋3 measure＝4）
    perf = run_dir / "round-7" / "prop-001" / "e2e" / "perf"
    perf.mkdir(parents=True)
    for i in (1, 2):
        (perf / f"r{i}.json").write_text("{}", encoding="utf-8")

    inputs = dm.freeze_domain_inputs(run_dir, phase=pm.DOMAIN_SERVING, round_no=7)

    assert inputs["domain_state"] == dm.DOMAIN_MEASURE
    assert inputs["slot"] == "serving"
    assert inputs["measure_rounds_target"] == 4  # warmup 1＋measure 3（brief）
    assert inputs["perf_rounds_done"] == 2
    assert inputs["aggregate_present"] is False
    assert inputs["golden_required"] is False  # 无 extra.custom_dataset_path
    assert inputs["baseline_median"] == 4000.0
    assert inputs["current_proposal_id"] == "prop-001"

    # 补齐测量面（aggregate＋golden_compare）后带/判读/增量入账
    (run_dir / "round-7" / "prop-001" / "e2e" / "perf_summary.json").write_text(
        json.dumps({"throughput_median": 4120.0, "noise_band_pct": 0.76}),
        encoding="utf-8",
    )
    accuracy = run_dir / "round-7" / "prop-001" / "e2e" / "accuracy"
    accuracy.mkdir(parents=True)
    (accuracy / "golden_compare.json").write_text(
        json.dumps({"passed": True}), encoding="utf-8"
    )
    inputs = dm.freeze_domain_inputs(
        run_dir,
        phase=pm.DOMAIN_SERVING,
        round_no=7,
        extra={"custom_dataset_path": "/data/golden.jsonl"},
    )
    assert inputs["aggregate_present"] is True
    assert inputs["measured_median"] == 4120.0
    assert inputs["noise_band_pct"] == 0.76
    assert inputs["golden_compare_pass"] is True
    assert inputs["golden_required"] is True
    assert inputs["measured_delta_pct"] == pytest.approx(3.0)  # (4120-4000)/4000


def test_freeze_task_rows_dispatch_facts(tmp_path):
    """冻结面：任务行 → 派发事实（collect 分型/spawn 分型/起服与复原标记
    归属）；collect 成功行的 metrics 补位 result 事实；spawn/collect 按尝试
    号、apply 按提案 id 行键化（重试回弹/跨提案误串两坑的钉死面）。"""
    run_dir = tmp_path / "tuner-demo"
    _write_brief(run_dir)
    _write_state(run_dir, domain_state=dm.DOMAIN_APPLY)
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
            "metrics": {
                "status": "partial",
                "recommendation": "reloop_self",
                "proposals": 1,
            },
        },
        {
            "kind": "service.start",
            "state": "succeeded",
            "params": {dm.APPLY_MARKER: True, "domain_proposal_id": "prop-001"},
            "metrics": {"pid": 999},
        },
        {
            "kind": "service.start",
            "state": "failed",
            "params": {dm.RESTORE_MARKER: True},
            "metrics": {},
        },
    ]
    inputs = dm.freeze_domain_inputs(
        run_dir, phase=pm.DOMAIN_SERVING, round_no=7, task_rows=rows
    )
    assert inputs["spawn_outcome"] == "launched"
    assert inputs["collect_outcome"] == "delivered"
    assert inputs["service_started"] is True  # apply 标记行（当前提案）
    assert inputs["restore_done"] is False  # restore 标记行失败不串 apply 面

    # 行键面①（重试回弹坑）：尝试号翻到 2 后，attempt-1 的旧成功行
    # （含 launched/收集结果）必须不可见——否则 COLLECT→SPAWN 重试会
    # 即刻弹回 COLLECT 而从不真正重发车
    _write_state(run_dir, domain_state=dm.DOMAIN_SPAWN, spawn_attempts=2)
    inputs = dm.freeze_domain_inputs(
        run_dir, phase=pm.DOMAIN_SERVING, round_no=7, task_rows=rows
    )
    assert inputs["spawn_outcome"] is None
    assert inputs["collect_outcome"] is None
    assert "proposal_count" not in inputs  # 旧 collect 行整体不可见

    # 行键面②（跨提案误串坑）：cursor 指到 prop-002 后，prop-001 的
    # apply 成功行不是 prop-002 的起服事实
    _write_state(
        run_dir,
        domain_state=dm.DOMAIN_APPLY,
        proposal_ids=["prop-001", "prop-002"],
        proposal_kinds={
            "prop-001": "serving_flags",
            "prop-002": "serving_flags",
        },
        proposal_cursor=1,
    )
    inputs = dm.freeze_domain_inputs(
        run_dir, phase=pm.DOMAIN_SERVING, round_no=7, task_rows=rows
    )
    assert inputs["current_proposal_id"] == "prop-002"
    assert inputs["service_started"] is False
    assert inputs["service_start_failed"] is False  # 旧行整体不可见，非「失败」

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
        phase=pm.DOMAIN_SERVING,
        round_no=9,
        extra={"remaining_budget_s": 123.0, "search_space_remaining": True},
    )
    assert inputs["domain_state"] is None
    assert inputs["remaining_budget_s"] == 123.0
    assert dm.decide_next_domain_state(inputs) is None

    run_dir2 = tmp_path / "tuner-demo2"
    _write_brief(run_dir2)
    _write_state(run_dir2)
    inputs = dm.freeze_domain_inputs(
        run_dir2,
        phase=pm.DOMAIN_SERVING,
        round_no=7,
        extra={"result_status": "completed"},  # 覆盖 state 的 partial
    )
    assert inputs["result_status"] == "completed"
