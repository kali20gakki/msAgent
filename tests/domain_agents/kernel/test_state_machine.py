"""T1–T8：kernel 声明式状态机纯 CPU Mock 验收测试（设计文档 §10.1）。

tmp_path 构造假源码树与假 profiling/压测证据，模拟 Agent 直接驱动
status/check/next/abort/resume 五个 CLI 完成全链路。
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from domain_agents.kernel.state_machine.cli import main as cli_main
from domain_agents.kernel.state_machine.snapshots import file_sha256

ISOLATED = "scratch/vllm_ascend_work"
SRC_A = "vllm_ascend/ops/linear.py"
SRC_B = "vllm_ascend/worker.py"
A_V1, A_V2 = "# linear v1\n", "# linear v2 allreduce fused\n"
B_V1, B_V2 = "# worker v1\n", "# worker v2 cached\n"
BASELINE = 218.5
NOISE = 2.0


# ------------------------------------------------------------------ 基础工具

def make_ws(tmp_path: Path, *, assigned: int = 5, deadline: float | None = None, tag: int = 0):
    ws = tmp_path / f"ws{tag or ''}"
    isolated = ws / ISOLATED
    (isolated / "vllm_ascend/ops").mkdir(parents=True)
    (isolated / SRC_A).write_text(A_V1)
    (isolated / SRC_B).write_text(B_V1)
    (ws / "evidence").mkdir(parents=True)
    brief = {
        "brief_id": "b1",
        "run_id": "run1",
        "process": {
            "workspace_dir": str(ws),
            "round_budget": {"plan_id": "p", "plan_sha256": "s", "allocation_id": "a1",
                             "unit": "kernel_operator_e2e/v1", "assigned_rounds": assigned},
            "budget_control": {"started_epoch": time.time(), "deadline_epoch": deadline},
        },
        "resource_grant": {"nodes": [{"host": "h", "cards": [0]}], "service_ports": {}},
    }
    brief_path = tmp_path / "brief.json"
    brief_path.write_text(json.dumps(brief))
    return ws, brief_path


def cli(capsys, ws: Path, *args: str, brief: Path | None = None):
    argv = [args[0], "--workspace", str(ws)]
    if brief is not None:
        argv += ["--brief", str(brief)]
    argv += list(args[1:])
    code = cli_main(argv)
    out = json.loads(capsys.readouterr().out)
    return code, out


def ev(ws: Path, rel: str, content: str = "ok") -> str:
    path = ws / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    return rel


def _merge(dst: dict, patch: dict) -> None:
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(dst.get(key), dict):
            _merge(dst[key], value)
        else:
            dst[key] = value


def fill(ws: Path, name: str, **sections: dict) -> dict:
    path = ws / "states" / name
    data = json.loads(path.read_text())
    for section, patch in sections.items():
        _merge(data[section], patch)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    return data


def meta_of(ws: Path, name: str) -> dict:
    return json.loads((ws / "states" / name).read_text())["meta"]


def snap_manifest(ws: Path, name: str) -> dict:
    return json.loads((ws / "states/snapshots" / f"{name}.manifest.json").read_text())["files"]


def mutate(ws: Path, rel: str, content: str) -> None:
    (ws / ISOLATED / rel).write_text(content)


def fields(out: dict) -> list[str]:
    return [e["field"] for e in out["errors"]]


# ------------------------------------------------------------------ 各状态填充

def do_setup(capsys, ws: Path, brief: Path) -> None:
    code, out = cli(capsys, ws, "resume")
    assert code == 0 and out["digest"]["situation"] == "initialized_fresh"
    fill(ws, "setup.json",
         thinking={"objective_understanding": "吞吐最大化，延迟 SLO 不破",
                   "environment_assessment": "8 卡单机，容器版本已核对",
                   "baseline_strategy_rationale": "无 PRELUDE 基线，重新实测 3 样本"},
         results={"brief_verified": True,
                  "isolated_source_root": ISOLATED,
                  "tracked_source_package": "vllm_ascend",
                  "original_fingerprint": "",
                  "baseline_source_mode": "measured_fresh",
                  "baseline_metrics": {"throughput_qps_median": BASELINE,
                                       "throughput_samples": [217.9, 218.5, 219.1],
                                       "ttft_ms_median": 42.3, "tpot_ms_median": 18.7,
                                       "noise_band_pct": NOISE},
                  "evidence_refs": [ev(ws, "evidence/setup/env.log"),
                                    ev(ws, "evidence/setup/baseline.json")]},
         decision={"next_state": "plan", "handoff_notes": "首轮关注通信占比"})
    code, out = cli(capsys, ws, "next", "--to", "plan", brief=brief)
    assert code == 0, out
    assert out["next_draft"] == "states/r01_plan.json"


def plan_sections(ws: Path, name: str, *, opp_id: str, target: str, profiling: str,
                  next_state: str, stop_reason: str | None = None,
                  amdahl_low: float = 4.0, rejected_basis: str = "实测探测无收益",
                  selected_disposition: str = "selected",
                  profiled: str | None = None) -> dict:
    meta = meta_of(ws, name)
    if profiled is None:
        if profiling == "reused_previous_profile":
            # 复用首轮归因：如实引用 r01 已提交 plan 的画像指纹
            profiled = json.loads((ws / "states/r01_plan.json").read_text())[
                "results"]["profiled_fingerprint"]
        else:
            profiled = meta["working_fingerprint"]
    ev(ws, f"evidence/{name[:-5]}/op_statistic.csv")
    ev(ws, f"evidence/{name[:-5]}/release.log")
    ev(ws, f"evidence/{name[:-5]}/probe_hs02.log")
    reuse = profiling == "reused_previous_profile"
    return {
        "thinking": {
            "profile_diagnosis": {
                "summary": "通信占比 24.6% 为首要瓶颈",
                "prefill_vs_decode_insight": "Decode 受通信限制更明显",
                "profile_decision": "reuse_previous_profile" if reuse else "fresh_profile",
                "profile_decision_basis": (
                    "代码改动未改变前序画像覆盖的热点与负载，沿用旧画像"
                    if reuse else "本轮基于当前代码重新采集画像"),
            },
            "exploration_sources": ["vllm_ascend 源码检视", "torch_npu API 探测"],
            "opportunities": [
                {"opportunity_id": opp_id, "hotspot_id": "hs-01", "title": "AllReduce 融合",
                 "category": "comm_overlap", "mechanism": "RowParallelLinear 接 npu_mm_all_reduce_base",
                 "target_files": [target],
                 "benefit_estimation": {"hotspot_e2e_share_pct": 24.6,
                                        "estimated_op_speedup_range": [1.2, 1.5],
                                        "amdahl_e2e_gain_pct_range": [amdahl_low, 6.2],
                                        "assumptions_and_limits": "协同收益计入 1.25x 缓冲"},
                 "disposition": selected_disposition, "rationale": "占比最高且 API 可用",
                 "rejection_basis": None, "evidence_refs": []},
                {"opportunity_id": f"{opp_id}-x", "hotspot_id": "hs-02", "title": "layout 转换消除",
                 "category": "layout_copy", "mechanism": "减少 format 转换",
                 "target_files": [SRC_B],
                 "benefit_estimation": {"hotspot_e2e_share_pct": 8.0,
                                        "estimated_op_speedup_range": [1.1, 1.3],
                                        "amdahl_e2e_gain_pct_range": [1.0, 2.4],
                                        "assumptions_and_limits": "收益有限"},
                 "disposition": "rejected", "rationale": "优先级不足",
                 "rejection_basis": rejected_basis,
                 "evidence_refs": [f"evidence/{name[:-5]}/probe_hs02.log"]},
            ],
            "selection_tradeoff": "先攻 24.6% 通信热点，放弃低收益 layout 项",
        },
        "results": {
            "profiled_fingerprint": profiled,
            "profiling_source": profiling,
            "coverage": {"nodes_profiled": ["h"], "ranks_profiled": [0], "coverage_complete": True},
            "bottleneck_breakdown": {"compute_pct": 30.0, "communication_pct": 25.0,
                                     "memory_copy_pct": 20.0, "host_scheduling_pct": 15.0,
                                     "other_pct": 10.0},
            "top_hotspots": [
                {"hotspot_id": "hs-01", "name": "hccl_allreduce_tp", "category": "communication",
                 "device_time_pct": 24.6, "shapes_summary": "hidden=4096",
                 "source_location": SRC_A, "evidence_ref": f"evidence/{name[:-5]}/op_statistic.csv"},
                {"hotspot_id": "hs-02", "name": "transdata", "category": "layout_copy",
                 "device_time_pct": 8.0, "shapes_summary": "bs=1",
                 "source_location": SRC_B, "evidence_ref": f"evidence/{name[:-5]}/op_statistic.csv"},
            ],
            "verification_plan": {"local_accuracy_plan": "对照 eager 参考实现 max_abs_error",
                                  "local_perf_criterion": "算子级 speedup > 1.0",
                                  "planned_e2e_mode": "verify_this_round",
                                  "e2e_accept_criterion": "3 轮中位提升 > 噪声带 2%"},
            "service_disposition": "released",
            "release_receipt_ref": f"evidence/{name[:-5]}/release.log",
            "evidence_refs": [f"evidence/{name[:-5]}/op_statistic.csv"],
        },
        "decision": {"next_state": next_state,
                     "selected_opportunity_id": opp_id if next_state == "implement" else None,
                     "stop_reason": stop_reason, "handoff_notes": "按验证计划推进"},
    }


def do_plan(capsys, ws: Path, brief: Path, name: str, *, opp_id: str, target: str,
            profiling: str = "profile_agent", next_state: str = "implement",
            expect_fail: bool = False, **kwargs) -> dict:
    fill(ws, name, **plan_sections(ws, name, opp_id=opp_id, target=target,
                                   profiling=profiling, next_state=next_state, **kwargs))
    code, out = cli(capsys, ws, "next", "--to",
                    "implement" if next_state == "implement" else next_state, brief=brief)
    if not expect_fail:
        assert code == 0, out
    return out


def implement_sections(ws: Path, name: str, *, opp_id: str, outcome: str,
                       changes: dict[str, str] | None = None, next_state: str,
                       perf_ok: bool = True, accuracy_ok: bool = True,
                       candidate_us: float | None = None) -> dict:
    meta = meta_of(ws, name)
    stem = name[:-5]
    ev(ws, f"evidence/{stem}/patch.diff")
    ev(ws, f"evidence/{stem}/load.log")
    ev(ws, f"evidence/{stem}/accuracy.json")
    ev(ws, f"evidence/{stem}/perf.json")
    modified = []
    manifest = snap_manifest(ws, "working")
    for rel, content in (changes or {}).items():
        before = manifest.get(rel)
        mutate(ws, rel, content)
        modified.append({"path": rel, "before_sha256": before,
                         "after_sha256": file_sha256(ws / ISOLATED / rel)})
    candidate = candidate_us if candidate_us is not None else (100.0 if perf_ok else 130.0)
    return {
        "thinking": {"opportunity_id": opp_id,
                     "implementation_design": "替换 AllReduce 实现并保留 fallback 开关",
                     "iterations_and_dead_ends": [
                         {"attempt": 1, "idea": "直接 monkeypatch", "result": "未生效",
                          "lesson": "必须走配置入口注入"}],
                     "local_result_analysis": "精度全过，算子提速 1.2x"},
        "results": {"base_fingerprint": meta["working_fingerprint"],
                    "candidate_fingerprint": "",
                    "modified_files": modified,
                    "diff_ref": f"evidence/{stem}/patch.diff",
                    "effective_load_check": {"verified": True, "no_fallback": True,
                                             "evidence_ref": f"evidence/{stem}/load.log"},
                    "local_accuracy": {"passed": accuracy_ok, "cases_total": 3,
                                       "cases_passed": 3 if accuracy_ok else 2,
                                       "max_abs_error": 1e-6,
                                       "reference_description": "eager 参考实现",
                                       "evidence_ref": f"evidence/{stem}/accuracy.json"},
                    "local_performance": {"measured": True, "baseline_us": 120.0,
                                          "candidate_us": candidate,
                                          "speedup": 120.0 / candidate,
                                          "evidence_ref": f"evidence/{stem}/perf.json"}},
        "decision": {"next_state": next_state, "outcome": outcome,
                     "defer_e2e_rationale": "改动低风险，叠加下一轮统一末轮 E2E" if outcome == "local_accepted_defer_e2e" else None,
                     "rollback_verified": True if outcome == "local_failed_rollback" else None,
                     "handoff_notes": "继续"},
    }


def do_implement(capsys, ws: Path, brief: Path, name: str, *, opp_id: str, outcome: str,
                 changes: dict[str, str] | None, next_state: str,
                 expect_fail: bool = False, **kwargs) -> dict:
    fill(ws, name, **implement_sections(ws, name, opp_id=opp_id, outcome=outcome,
                                        changes=changes, next_state=next_state, **kwargs))
    code, out = cli(capsys, ws, "next", "--to", next_state, brief=brief)
    if not expect_fail:
        assert code == 0, out
    return out


def verify_sections(ws: Path, name: str, *, outcome: str, median: float = 232.0,
                    prev_median: float = BASELINE, next_state: str = "deliver",
                    stop_reason: str | None = "candidates_exhausted",
                    covered: list[int] | None = None, opp_ids: tuple[str, ...] = ("op1",)) -> dict:
    meta = meta_of(ws, name)
    stem = name[:-5]
    for rel in ("runtime_binding.log", "precheck.log", "pair.json", "post_state.log"):
        ev(ws, f"evidence/{stem}/{rel}")
    samples = [median - 0.1, median, median + 0.1]
    effective = (meta["working_fingerprint"] if outcome == "keep"
                 else meta["verified_best_fingerprint"])
    return {
        "thinking": {"verified_opportunity_ids": list(opp_ids),
                     "estimated_vs_actual_review": "预估 4-6.2%，实测吻合",
                     "tradeoff_and_adoption_reasoning": "实测正收益且无回归，保留" if outcome == "keep" else "增益非正，回退",
                     "next_step_reasoning": "交付"},
        "results": {"verified_rounds_covered": covered if covered is not None else meta["unverified_rounds"],
                    "measured_fingerprint": meta["working_fingerprint"],
                    "runtime_source_binding_ref": f"evidence/{stem}/runtime_binding.log",
                    "service_stability": {"healthy": True, "integration_smoke_passed": True,
                                          "e2e_accuracy_tested": True, "accuracy_disclosure": "",
                                          "deploy_wait_s": 30.0,
                                          "precheck_ref": f"evidence/{stem}/precheck.log"},
                    "metrics": {"throughput_samples": samples,
                                "throughput_qps_median": median,
                                "ttft_ms_median": 42.0, "tpot_ms_median": 18.5,
                                "delta_vs_original_pct": (median - BASELINE) / BASELINE * 100,
                                "delta_vs_prev_verified_best_pct": (median - prev_median) / prev_median * 100,
                                "ttft_delta_vs_prev_verified_best_pct": 0.7,
                                "tpot_delta_vs_prev_verified_best_pct": 1.0},
                    "slo_check": {"passed": True, "violations": []},
                    "post_decision_state": {"effective_fingerprint": effective,
                                            "state_verified": True,
                                            "evidence_ref": f"evidence/{stem}/post_state.log"},
                    "evidence_refs": [f"evidence/{stem}/pair.json"]},
        "decision": {"round_outcome": outcome, "next_state": next_state,
                     "stop_reason": stop_reason, "handoff_notes": "进入交付"},
    }


def do_verify(capsys, ws: Path, brief: Path, name: str, *, outcome: str,
              expect_fail: bool = False, **kwargs) -> dict:
    fill(ws, name, **verify_sections(ws, name, outcome=outcome, **kwargs))
    code, out = cli(capsys, ws, "next", "--to",
                    kwargs.get("next_state", "deliver"), brief=brief)
    if not expect_fail:
        assert code == 0, out
    return out


def kernel_result(ws: Path, *, status: str, completed: int, assigned: int,
                  proposals: list[str]) -> dict:
    return {"schema_version": "1.4", "brief_id": "b1", "status": status,
            "identity_echo": {"model_name": "m", "framework_name": "f",
                              "framework_version": "1", "nodes": [{"host": "h", "cards": [0]}]},
            "proposals": proposals,
            "claimed_summary": {"best_proposal_id": "p1" if proposals else None,
                                "claimed_e2e_delta_pct": 6.18 if proposals else None,
                                "claimed_vs": "baseline"},
            "provenance": {"agent": {"name": "kernel", "version": "0.1", "runtime": "test"},
                           "timing": {"started": "2026-12-12T00:00:00Z",
                                      "ended": "2026-12-12T00:10:00Z",
                                      "wall_clock_s": 600, "turns_used": 10},
                           "budget_exhausted": False},
            "round_usage": {"allocation_id": "a1", "assigned_rounds": assigned,
                            "completed_rounds": completed,
                            "quota_status": "fulfilled" if completed == assigned else "unfulfilled",
                            "shortfall_reason": None if completed == assigned else "candidates_exhausted",
                            "state_ref": "states/"}}


def do_deliver(capsys, ws: Path, brief: Path, *, verify_ref: str, changed: list[str],
               assigned: int = 5, domain_status: str = "completed",
               expect_fail: bool = False, artifacts: list[str] | None = None) -> dict:
    meta = meta_of(ws, "deliver.json")
    _, out = cli(capsys, ws, "status", brief=brief)
    completed = out["ledger"]["completed_rounds"]
    manifest = snap_manifest(ws, "verified_best")
    ev(ws, "evidence/deliver/cleanup.log")
    ev(ws, "evidence/final_report.md")
    proposal = None
    if changed:
        proposal = {"id": "p1", "priority": 1, "title": "最终源码快照", "kind": "config_snapshot",
                    "change": {"serving_flags": {}, "env": {},
                               "files": [{"path": rel, "sha256": manifest[rel]} for rel in changed]},
                    "rationale": "整网验收通过的累积改动",
                    "evidence_refs": ["evidence/final_report.md"],
                    "expected_effect": {"metric": "throughput_qps", "delta_pct": 6.18,
                                        "confidence": "high", "conditions": ""},
                    "internal_validation": {"self_tested": True, "protocol": "AISBench 3 轮",
                                            "observed": "+6.18%"},
                    "reversible": True,
                    "artifacts": ["final_report.md"] if artifacts is None else artifacts}
        ev(ws, "proposals/final_snapshot.json", json.dumps(proposal))
    ev(ws, "kernel_result.json", json.dumps(
        kernel_result(ws, status=domain_status, completed=completed, assigned=assigned,
                      proposals=["proposals/final_snapshot.json"] if changed else [])))
    fill(ws, "deliver.json",
         thinking={"executive_summary": "2 轮累积 +6.18%，已整网验收",
                   "remaining_opportunities_for_other_domains": "量化空间未探索",
                   "limitations_and_disclosures": ["仅单并发档实测"]},
         results={"cleanup": {"services_released": True, "background_processes_stopped": True,
                              "evidence_ref": "evidence/deliver/cleanup.log"},
                  "final_fingerprint": meta["verified_best_fingerprint"],
                  "final_e2e_verify_ref": verify_ref if changed else None,
                  "has_retained_changes": bool(changed),
                  "delivered_files": changed,
                  "kernel_result_ref": "kernel_result.json",
                  "proposal_ref": "proposals/final_snapshot.json" if changed else None,
                  "final_report_ref": "evidence/final_report.md",
                  "final_e2e_delta_vs_original_pct": 6.18 if changed else 0.0},
         decision={"domain_status": domain_status, "stop_reason": "candidates_exhausted"})
    code, out = cli(capsys, ws, "next", "--to", "deliver", brief=brief)
    if not expect_fail:
        assert code == 0, out
    return out


# ------------------------------------------------------------------ setup 基线来源

@pytest.mark.parametrize("latency,noise", [
    ({"ttft_ms": 42.3, "tpot_ms": 18.7}, NOISE),
    ({"tpot_ms": 18.7}, NOISE),
    ({}, 0),
])
def test_setup_reused_prelude_direct_reuse(tmp_path, capsys, latency, noise):
    """复用前序已有读数，缺失的延迟轴可留空。"""
    ws, brief = make_ws(tmp_path)
    payload = json.loads(brief.read_text())
    payload["baseline_reference"] = {
        "metrics": {"throughput_qps": BASELINE, **latency}, "noise_band_pct": noise,
    }
    brief.write_text(json.dumps(payload))
    code, out = cli(capsys, ws, "resume")
    assert code == 0 and out["digest"]["situation"] == "initialized_fresh"
    fill(ws, "setup.json",
         thinking={"objective_understanding": "吞吐最大化，延迟 SLO 不破",
                   "environment_assessment": "8 卡单机，容器版本已核对",
                   "baseline_strategy_rationale": "tuner PRELUDE 已给基线，直接复用零补测"},
         results={"brief_verified": True,
                  "isolated_source_root": ISOLATED,
                  "tracked_source_package": "vllm_ascend",
                  "original_fingerprint": "",
                  "baseline_source_mode": "reused_prelude",
                  "baseline_metrics": {"throughput_qps_median": BASELINE,
                                       "throughput_samples": [],
                                       "ttft_ms_median": latency.get("ttft_ms"),
                                       "tpot_ms_median": latency.get("tpot_ms"),
                                       "noise_band_pct": noise},
                  "evidence_refs": [ev(ws, "evidence/setup/env.log"),
                                    ev(ws, "evidence/setup/prelude_perf_summary.json")]},
         decision={"next_state": "plan", "handoff_notes": "复用 tuner 基线"})
    fill(ws, "setup.json", results={"baseline_metrics": {"throughput_qps_median": BASELINE + 1}})
    code, out = cli(capsys, ws, "check", brief=brief)
    assert code == 1 and "results.baseline_metrics.throughput_qps_median" in fields(out)
    fill(ws, "setup.json", results={"baseline_metrics": {"throughput_qps_median": BASELINE}})
    payload["baseline_reference"]["metrics"] = {}
    empty = tmp_path / "empty.json"
    empty.write_text(json.dumps(payload))
    code, out = cli(capsys, ws, "check", brief=empty)
    assert code == 1 and "results.baseline_source_mode" in fields(out)
    code, out = cli(capsys, ws, "next", "--to", "plan", brief=brief)
    assert code == 0, out
    assert out["next_draft"] == "states/r01_plan.json"

    do_plan(capsys, ws, brief, "r01_plan.json", opp_id="op1", target=SRC_A)
    do_implement(capsys, ws, brief, "r01_implement.json", opp_id="op1",
                 outcome="ready_for_verify", changes={SRC_A: A_V2}, next_state="verify")
    verify = verify_sections(ws, "r01_verify.json", outcome="keep")
    metrics = verify["results"]["metrics"]
    for axis in ("ttft", "tpot"):
        if f"{axis}_ms" not in latency:
            metrics[f"{axis}_delta_vs_prev_verified_best_pct"] = None
    fill(ws, "r01_verify.json", **verify)
    code, out = cli(capsys, ws, "next", "--to", "deliver", brief=brief)
    assert code == 0, out


def test_setup_measured_fresh_still_requires_three_samples(tmp_path, capsys):
    """brief 未带基线：measured_fresh 仍需本地实测 >=3 样本。"""
    ws, brief = make_ws(tmp_path)
    payload = json.loads(brief.read_text())
    payload["baseline_reference"] = {"metrics": {}, "noise_band_pct": NOISE}
    brief.write_text(json.dumps(payload))
    code, out = cli(capsys, ws, "resume")
    assert code == 0 and out["digest"]["situation"] == "initialized_fresh"
    fill(ws, "setup.json",
         thinking={"objective_understanding": "吞吐最大化",
                   "environment_assessment": "8 卡单机",
                   "baseline_strategy_rationale": "brief 未带基线，本地实测"},
         results={"brief_verified": True,
                  "isolated_source_root": ISOLATED,
                  "tracked_source_package": "vllm_ascend",
                  "original_fingerprint": "",
                  "baseline_source_mode": "measured_fresh",
                  "baseline_metrics": {"throughput_qps_median": BASELINE,
                                       "throughput_samples": [217.9, 219.1],
                                       "ttft_ms_median": 42.3, "tpot_ms_median": 18.7,
                                       "noise_band_pct": NOISE},
                  "evidence_refs": [ev(ws, "evidence/setup/env.log"),
                                    ev(ws, "evidence/setup/baseline.json")]},
         decision={"next_state": "plan", "handoff_notes": "使用当前模型的实测基线"})
    code, out = cli(capsys, ws, "check", brief=brief)
    assert code == 1
    assert "results.baseline_metrics.throughput_samples" in fields(out)
    fill(ws, "setup.json", results={"baseline_metrics": {
        "throughput_samples": [217.9, 218.5, 219.1], "ttft_ms_median": None, "tpot_ms_median": None,
    }})
    code, out = cli(capsys, ws, "check", brief=brief)
    assert code == 1
    assert "results.baseline_metrics.ttft_ms_median" in fields(out)
    assert "results.baseline_metrics.tpot_ms_median" in fields(out)

    # Quant 后没有可复用的吞吐。三次实测完全相同时噪声带可以为零。
    fill(ws, "setup.json", results={"baseline_metrics": {
        "throughput_samples": [BASELINE] * 3, "ttft_ms_median": 42.3,
        "tpot_ms_median": 18.7, "noise_band_pct": -0.01,
    }})
    code, out = cli(capsys, ws, "check", brief=brief)
    assert code == 1 and "results.baseline_metrics.noise_band_pct" in fields(out)
    fill(ws, "setup.json", results={"baseline_metrics": {"noise_band_pct": 0.0}})
    code, out = cli(capsys, ws, "next", "--to", "plan", brief=brief)
    assert code == 0, out


# ------------------------------------------------------------------ T1

def test_t1_defer_e2e_and_final_forced_verify(tmp_path, capsys):
    """T1：前两轮 defer_e2e 叠加、末轮强制 verify + keep，交付双文件。"""
    ws, brief = make_ws(tmp_path)
    do_setup(capsys, ws, brief)
    do_plan(capsys, ws, brief, "r01_plan.json", opp_id="op1", target=SRC_A)
    do_implement(capsys, ws, brief, "r01_implement.json", opp_id="op1",
                 outcome="local_accepted_defer_e2e", changes={SRC_A: A_V2}, next_state="plan")
    _, out = cli(capsys, ws, "status", brief=brief)
    assert out["ledger"]["unverified_rounds"] == [1]
    assert out["fingerprints"]["working"] != out["fingerprints"]["verified_best"]

    do_plan(capsys, ws, brief, "r02_plan.json", opp_id="op2", target=SRC_B,
            profiling="reused_previous_profile")
    do_implement(capsys, ws, brief, "r02_implement.json", opp_id="op2",
                 outcome="ready_for_verify", changes={SRC_B: B_V2}, next_state="verify")
    do_verify(capsys, ws, brief, "r02_verify.json", outcome="keep",
              covered=[1, 2], opp_ids=("op1", "op2"))
    _, out = cli(capsys, ws, "status", brief=brief)
    assert out["ledger"]["completed_rounds"] == 2
    assert out["fingerprints"]["working"] == out["fingerprints"]["verified_best"]

    do_deliver(capsys, ws, brief, verify_ref="states/r02_verify.json", changed=[SRC_A, SRC_B])
    # 提案与 verified_best 逐文件一致；round_usage 与链同步
    manifest = snap_manifest(ws, "verified_best")
    proposal = json.loads((ws / "proposals/final_snapshot.json").read_text())
    assert {f["path"]: f["sha256"] for f in proposal["change"]["files"]} == {
        SRC_A: manifest[SRC_A], SRC_B: manifest[SRC_B]}
    result = json.loads((ws / "kernel_result.json").read_text())
    assert result["round_usage"]["completed_rounds"] == 2
    assert (ws / "evidence/invocation_receipt.json").is_file()
    projection = json.loads((ws / "state.json").read_text())
    assert projection["current_stage"] == "delivery"
    assert projection["workflow"] == "kernel/v1"


def test_deliver_rejects_workspace_relative_artifact(tmp_path, capsys):
    ws, brief = make_ws(tmp_path)
    do_setup(capsys, ws, brief)
    do_plan(capsys, ws, brief, "r01_plan.json", opp_id="op1", target=SRC_A)
    do_implement(capsys, ws, brief, "r01_implement.json", opp_id="op1",
                 outcome="ready_for_verify", changes={SRC_A: A_V2}, next_state="verify")
    do_verify(capsys, ws, brief, "r01_verify.json", outcome="keep")
    out = do_deliver(
        capsys, ws, brief, verify_ref="states/r01_verify.json", changed=[SRC_A],
        artifacts=["evidence/final_report.md"], expect_fail=True,
    )
    assert fields(out) == ["results.proposal_ref.artifacts[0]"]
    error = out["errors"][0]["location"]
    assert "relative to evidence/" in error
    assert "final_report.md" in error


# ------------------------------------------------------------------ T2

def test_t2_plan_cannot_deliver_with_unverified_changes(tmp_path, capsys):
    """T2：plan 收手遇未测改动被硬拒，强制转 verify 后方可交付。"""
    ws, brief = make_ws(tmp_path)
    do_setup(capsys, ws, brief)
    do_plan(capsys, ws, brief, "r01_plan.json", opp_id="op1", target=SRC_A)
    do_implement(capsys, ws, brief, "r01_implement.json", opp_id="op1",
                 outcome="local_accepted_defer_e2e", changes={SRC_A: A_V2}, next_state="plan")
    # r02_plan：无新机会，试图直达 deliver → 被末轮 E2E 闸门硬拒
    out = do_plan(capsys, ws, brief, "r02_plan.json", opp_id="op2", target=SRC_B,
                  profiling="reused_previous_profile", next_state="deliver",
                  stop_reason="no_gain", selected_disposition="staged_in_working",
                  expect_fail=True)
    assert fields(out) == ["decision.next_state"]
    assert "禁止直达 deliver" in out["errors"][0]["location"]
    # 改判 verify → 放行
    fill(ws, "r02_plan.json", decision={"next_state": "verify", "selected_opportunity_id": None,
                                        "stop_reason": None})
    code, out = cli(capsys, ws, "next", "--to", "verify", brief=brief)
    assert code == 0, out
    do_verify(capsys, ws, brief, "r02_verify.json", outcome="keep", covered=[1], opp_ids=("op1",))
    do_deliver(capsys, ws, brief, verify_ref="states/r02_verify.json", changed=[SRC_A])


# ------------------------------------------------------------------ T3

def test_t3_keep_allows_traceable_profile_reuse(tmp_path, capsys):
    """T3：verify keep 后 r02 可复用首轮画像（不再强制重测），但复用必须可追溯。"""
    ws, brief = make_ws(tmp_path)
    do_setup(capsys, ws, brief)
    do_plan(capsys, ws, brief, "r01_plan.json", opp_id="op1", target=SRC_A)
    do_implement(capsys, ws, brief, "r01_implement.json", opp_id="op1",
                 outcome="ready_for_verify", changes={SRC_A: A_V2}, next_state="verify")
    do_verify(capsys, ws, brief, "r01_verify.json", outcome="keep",
              next_state="plan", stop_reason=None)
    r01_profiled = json.loads((ws / "states/r01_plan.json").read_text())[
        "results"]["profiled_fingerprint"]
    current = meta_of(ws, "r02_plan.json")["working_fingerprint"]
    assert current != r01_profiled  # keep 后 working 已切到候选
    # 复用名义但指纹不指向任何前序 plan（伪装成新画像）→ 拒
    out = do_plan(capsys, ws, brief, "r02_plan.json", opp_id="op2", target=SRC_B,
                  profiling="reused_previous_profile", profiled=current,
                  expect_fail=True)
    assert "results.profiled_fingerprint" in fields(out)
    # 如实引用首轮画像 → 放行（keep 后无需重新 profile）
    fill(ws, "r02_plan.json", results={"profiled_fingerprint": r01_profiled})
    code, out = cli(capsys, ws, "next", "--to", "implement", brief=brief)
    assert code == 0, out


def test_plan_profile_decision_recorded_and_consistent(tmp_path, capsys):
    """画像决策记录在 thinking.profile_diagnosis，状态机只校验字段和来源一致性。"""
    ws, brief = make_ws(tmp_path)
    do_setup(capsys, ws, brief)
    sections = plan_sections(ws, "r01_plan.json", opp_id="op1", target=SRC_A,
                             profiling="profile_agent", next_state="implement")
    diagnosis = sections["thinking"]["profile_diagnosis"]
    diagnosis["profile_decision"] = None
    diagnosis["profile_decision_basis"] = " "
    fill(ws, "r01_plan.json", **sections)
    code, out = cli(capsys, ws, "check", brief=brief)
    assert code == 1
    assert "thinking.profile_diagnosis.profile_decision" in fields(out)
    assert "thinking.profile_diagnosis.profile_decision_basis" in fields(out)
    diagnosis["profile_decision"] = "reuse_previous_profile"
    diagnosis["profile_decision_basis"] = "沿用前序画像"
    fill(ws, "r01_plan.json", **sections)
    code, out = cli(capsys, ws, "check", brief=brief)
    assert code == 1
    assert any(e["field"] == "thinking.profile_diagnosis.profile_decision"
               and "profiling_source" in e["location"] for e in out["errors"])
    diagnosis["profile_decision"] = "fresh_profile"
    diagnosis["profile_decision_basis"] = "本轮基于当前代码重新采集画像"
    fill(ws, "r01_plan.json", **sections)
    code, out = cli(capsys, ws, "next", "--to", "implement", brief=brief)
    assert code == 0, out


# ------------------------------------------------------------------ T4

def test_t4_local_failure_preserves_working(tmp_path, capsys):
    """T4：单轮局部失败精确回退本轮改动，完好保留前序已暂存的 working。"""
    ws, brief = make_ws(tmp_path)
    do_setup(capsys, ws, brief)
    do_plan(capsys, ws, brief, "r01_plan.json", opp_id="op1", target=SRC_A)
    do_implement(capsys, ws, brief, "r01_implement.json", opp_id="op1",
                 outcome="local_accepted_defer_e2e", changes={SRC_A: A_V2}, next_state="plan")
    do_plan(capsys, ws, brief, "r02_plan.json", opp_id="op2", target=SRC_B,
            profiling="reused_previous_profile")
    # Agent 改坏 B 后自行恢复（脚本逐文件核对），前序 A 的暂存原样保留
    mutate(ws, SRC_B, "# broken experiment\n")
    mutate(ws, SRC_B, B_V1)
    out = do_implement(capsys, ws, brief, "r02_implement.json", opp_id="op2",
                       outcome="local_failed_rollback", changes=None, next_state="plan")
    assert out["next_draft"] == "states/r03_plan.json"
    _, out = cli(capsys, ws, "status", brief=brief)
    assert out["ledger"]["completed_rounds"] == 1  # 失败轮不计入
    assert out["ledger"]["attempts_started"] == 1
    assert out["ledger"]["unverified_rounds"] == [1]
    assert (ws / ISOLATED / SRC_A).read_text() == A_V2  # 前序暂存改动保住


# ------------------------------------------------------------------ T5

def test_t5_multi_round_rollback_double_revert(tmp_path, capsys):
    """T5：多轮 defer 后 verify rollback，working 与 isolated 双回退到 verified_best。"""
    ws, brief = make_ws(tmp_path)
    do_setup(capsys, ws, brief)
    do_plan(capsys, ws, brief, "r01_plan.json", opp_id="op1", target=SRC_A)
    do_implement(capsys, ws, brief, "r01_implement.json", opp_id="op1",
                 outcome="local_accepted_defer_e2e", changes={SRC_A: A_V2}, next_state="plan")
    do_plan(capsys, ws, brief, "r02_plan.json", opp_id="op2", target=SRC_B,
            profiling="reused_previous_profile")
    do_implement(capsys, ws, brief, "r02_implement.json", opp_id="op2",
                 outcome="ready_for_verify", changes={SRC_B: B_V2}, next_state="verify")
    # rollback 前 Agent 须先把隔离源码恢复到 verified_best（原始态）
    mutate(ws, SRC_A, A_V1)
    mutate(ws, SRC_B, B_V1)
    do_verify(capsys, ws, brief, "r02_verify.json", outcome="rollback", median=217.0,
              covered=[1, 2], opp_ids=("op1", "op2"), stop_reason="no_gain")
    _, out = cli(capsys, ws, "status", brief=brief)
    assert out["ledger"]["unverified_rounds"] == []
    assert out["fingerprints"]["working"] == out["fingerprints"]["verified_best"]
    assert out["fingerprints"]["working"] == out["fingerprints"]["original"]
    # 中途产物不污染快照，diff 证据留档
    assert (ws / "evidence/r01_implement/patch.diff").is_file()
    assert (ws / "evidence/r02_implement/patch.diff").is_file()
    do_deliver(capsys, ws, brief, verify_ref="", changed=[], domain_status="exhausted")


# ------------------------------------------------------------------ T6

def test_t6_round_and_time_hard_limits(tmp_path, capsys):
    """T6：最后一轮配额严禁 defer_e2e；时间收尾窗禁止带未测改动开新 implement。"""
    # ① 轮次硬防线
    ws, brief = make_ws(tmp_path, assigned=2)
    do_setup(capsys, ws, brief)
    do_plan(capsys, ws, brief, "r01_plan.json", opp_id="op1", target=SRC_A)
    do_implement(capsys, ws, brief, "r01_implement.json", opp_id="op1",
                 outcome="local_accepted_defer_e2e", changes={SRC_A: A_V2}, next_state="plan")
    do_plan(capsys, ws, brief, "r02_plan.json", opp_id="op2", target=SRC_B,
            profiling="reused_previous_profile")
    out = do_implement(capsys, ws, brief, "r02_implement.json", opp_id="op2",
                       outcome="local_accepted_defer_e2e", changes={SRC_B: B_V2},
                       next_state="plan", expect_fail=True)
    assert "decision.outcome" in fields(out)
    assert any("最后一轮" in e["location"] for e in out["errors"])
    # 改走 ready_for_verify → verify 后被强制 deliver + max_rounds
    do_implement(capsys, ws, brief, "r02_implement.json", opp_id="op2",
                 outcome="ready_for_verify", changes={SRC_B: B_V2}, next_state="verify")
    out = do_verify(capsys, ws, brief, "r02_verify.json", outcome="keep",
                    covered=[1, 2], opp_ids=("op1", "op2"),
                    next_state="plan", stop_reason=None, expect_fail=True)
    assert any("max_rounds" in e["location"] for e in out["errors"])
    do_verify(capsys, ws, brief, "r02_verify.json", outcome="keep",
              covered=[1, 2], opp_ids=("op1", "op2"), stop_reason="max_rounds")
    do_deliver(capsys, ws, brief, verify_ref="states/r02_verify.json",
               changed=[SRC_A, SRC_B], assigned=2)

    # ② 时间硬防线：收尾窗内禁止带未测改动开 implement
    ws, brief = make_ws(tmp_path, deadline=time.time() - 1, tag=2)
    do_setup(capsys, ws, brief)
    do_plan(capsys, ws, brief, "r01_plan.json", opp_id="op1", target=SRC_A)
    out = do_implement(capsys, ws, brief, "r01_implement.json", opp_id="op1",
                       outcome="local_accepted_defer_e2e", changes={SRC_A: A_V2},
                       next_state="plan", expect_fail=True)
    assert any("e2e_reserve_s" in e["location"] for e in out["errors"])


# ------------------------------------------------------------------ T7

def test_t7_fail_closed_anti_cheat(tmp_path, capsys):
    """T7：高占比热点弃权、Amdahl 夸大、精度未过、非正收益 keep、meta/链篡改逐项 fail-closed。"""
    # ① 高占比热点标 rejected 但无证伪依据
    ws, brief = make_ws(tmp_path, tag=1)
    do_setup(capsys, ws, brief)
    out = do_plan(capsys, ws, brief, "r01_plan.json", opp_id="op1", target=SRC_A,
                  rejected_basis="", expect_fail=True)
    assert any("rejection_basis" in f for f in fields(out))

    # ② Amdahl 申报下界超过理论上界
    ws, brief = make_ws(tmp_path, tag=2)
    do_setup(capsys, ws, brief)
    out = do_plan(capsys, ws, brief, "r01_plan.json", opp_id="op1", target=SRC_A,
                  amdahl_low=20.0, expect_fail=True)
    assert any("Amdahl" in e["location"] for e in out["errors"])

    # ③ 局部精度未过却申报 ready_for_verify
    ws, brief = make_ws(tmp_path, tag=3)
    do_setup(capsys, ws, brief)
    do_plan(capsys, ws, brief, "r01_plan.json", opp_id="op1", target=SRC_A)
    out = do_implement(capsys, ws, brief, "r01_implement.json", opp_id="op1",
                       outcome="ready_for_verify", changes={SRC_A: A_V2},
                       next_state="verify", accuracy_ok=False, expect_fail=True)
    assert "results.local_accuracy.passed" in fields(out)

    # ④ 整网层无噪声带：非正收益禁止 keep，任意正收益（含旧噪声带内）放行
    ws, brief = make_ws(tmp_path, tag=4)
    do_setup(capsys, ws, brief)
    do_plan(capsys, ws, brief, "r01_plan.json", opp_id="op1", target=SRC_A)
    do_implement(capsys, ws, brief, "r01_implement.json", opp_id="op1",
                 outcome="ready_for_verify", changes={SRC_A: A_V2}, next_state="verify")
    out = do_verify(capsys, ws, brief, "r01_verify.json", outcome="keep", median=218.5,
                    expect_fail=True)
    assert any("非正" in e["location"] for e in out["errors"])
    # 修正为正收益（旧噪声带 2% 内）→ keep 放行
    do_verify(capsys, ws, brief, "r01_verify.json", outcome="keep", median=220.0)

    # ⑤ 篡改 draft meta 只读区
    ws, brief = make_ws(tmp_path, tag=5)
    do_setup(capsys, ws, brief)
    path = ws / "states/r01_plan.json"
    data = json.loads(path.read_text())
    data["meta"]["budget_snapshot"]["completed_rounds"] = 99
    path.write_text(json.dumps(data))
    fill(ws, "r01_plan.json", **plan_sections(ws, "r01_plan.json", opp_id="op1",
                                              target=SRC_A, profiling="profile_agent",
                                              next_state="implement"))
    code, out = cli(capsys, ws, "check", brief=brief)
    assert code == 1
    assert any(f.startswith("meta.") for f in fields(out))

    # ⑥ 篡改已 committed 历史文件 → 哈希链 fail-closed
    ws, brief = make_ws(tmp_path, tag=6)
    do_setup(capsys, ws, brief)
    setup_path = ws / "states/setup.json"
    setup_path.write_text(setup_path.read_text().replace("通信占比", "篡改内容"))
    code, out = cli(capsys, ws, "status", brief=brief)
    assert code == 2
    assert any("篡改" in e["location"] or "prev_sha256" in e["location"] for e in out["errors"])

    # ⑦ 局部收益 <= 5% 禁止 ready_for_verify 进整网（强制门槛），达标后放行
    ws, brief = make_ws(tmp_path, tag=7)
    do_setup(capsys, ws, brief)
    do_plan(capsys, ws, brief, "r01_plan.json", opp_id="op1", target=SRC_A)
    out = do_implement(capsys, ws, brief, "r01_implement.json", opp_id="op1",
                       outcome="ready_for_verify", changes={SRC_A: A_V2},
                       next_state="verify", candidate_us=115.0, expect_fail=True)
    assert "results.local_performance.candidate_us" in fields(out)
    assert any("> 5%" in e["location"] for e in out["errors"])
    # 达标（120/114 ≈ 1.0526x > 1.05）→ 放行
    do_implement(capsys, ws, brief, "r01_implement.json", opp_id="op1",
                 outcome="ready_for_verify", changes={SRC_A: A_V2},
                 next_state="verify", candidate_us=114.0)


# ------------------------------------------------------------------ T8

def _advance_to_r02_plan(capsys, ws, brief):
    do_setup(capsys, ws, brief)
    do_plan(capsys, ws, brief, "r01_plan.json", opp_id="op1", target=SRC_A)
    do_implement(capsys, ws, brief, "r01_implement.json", opp_id="op1",
                 outcome="local_accepted_defer_e2e", changes={SRC_A: A_V2}, next_state="plan")


def test_t8a_resume_from_committed_tip(tmp_path, capsys):
    """T8a：崩溃于 committed 之后、draft 生成丢失 → resume 按 next_state 重建 draft。"""
    ws, brief = make_ws(tmp_path)
    _advance_to_r02_plan(capsys, ws, brief)
    (ws / "states/r02_plan.json").unlink()  # 模拟崩溃丢稿
    code, out = cli(capsys, ws, "resume", brief=brief)
    assert code == 0
    digest = out["digest"]
    assert digest["situation"] == "resumed_from_committed"
    assert digest["draft"] == "states/r02_plan.json"
    assert digest["working"]["unverified_rounds"] == [1]
    assert digest["budget"]["completed_rounds"] == 1
    assert "服务已回收" in digest["service_notice"]


def test_t8b_resume_keeps_plan_draft(tmp_path, capsys):
    """T8b：plan draft 半途崩溃 → resume 保留草稿并核对 isolated==working。"""
    ws, brief = make_ws(tmp_path)
    _advance_to_r02_plan(capsys, ws, brief)
    fill(ws, "r02_plan.json", thinking={"selection_tradeoff": "半途笔记"})
    code, out = cli(capsys, ws, "resume", brief=brief)
    digest = out["digest"]
    assert digest["situation"] == "resume_draft"
    assert digest["draft"] == "states/r02_plan.json"
    assert json.loads((ws / "states/r02_plan.json").read_text())["thinking"]["selection_tradeoff"] == "半途笔记"


def test_t8c_resume_implement_draft_restores_working(tmp_path, capsys):
    """T8c：implement draft 脏树崩溃 → 备份 diff 并精确还原到 working。"""
    ws, brief = make_ws(tmp_path)
    _advance_to_r02_plan(capsys, ws, brief)
    do_plan(capsys, ws, brief, "r02_plan.json", opp_id="op2", target=SRC_B,
            profiling="reused_previous_profile")
    mutate(ws, SRC_B, "# half-done broken change\n")
    code, out = cli(capsys, ws, "resume", brief=brief)
    digest = out["digest"]
    assert digest["situation"] == "recovered_implement_draft"
    assert digest["partial_diff"] == "evidence/crash_recovery/r02_partial.diff"
    assert (ws / digest["partial_diff"]).is_file()
    assert (ws / ISOLATED / SRC_B).read_text() == B_V1  # 还原至 working
    assert (ws / ISOLATED / SRC_A).read_text() == A_V2  # 前序暂存不动


def test_t8d_resume_verify_draft_restores_candidate(tmp_path, capsys):
    """T8d：verify draft 崩溃 → 恢复 isolated 至 working（候选代码）继续实测。"""
    ws, brief = make_ws(tmp_path)
    _advance_to_r02_plan(capsys, ws, brief)
    do_plan(capsys, ws, brief, "r02_plan.json", opp_id="op2", target=SRC_B,
            profiling="reused_previous_profile")
    do_implement(capsys, ws, brief, "r02_implement.json", opp_id="op2",
                 outcome="ready_for_verify", changes={SRC_B: B_V2}, next_state="verify")
    mutate(ws, SRC_B, "# accidental mess\n")
    code, out = cli(capsys, ws, "resume", brief=brief)
    digest = out["digest"]
    assert digest["situation"] == "recovered_verify_draft"
    assert (ws / ISOLATED / SRC_B).read_text() == B_V2  # 恢复为候选代码
    assert digest["draft"] == "states/r02_verify.json"


def test_t8_abort_flow(tmp_path, capsys):
    """abort 两段式：生成负结果草稿 → 补全后提交终态。"""
    ws, brief = make_ws(tmp_path)
    do_setup(capsys, ws, brief)
    code, out = cli(capsys, ws, "abort", "--reason", "整网起服失败不可恢复", brief=brief)
    assert code == 0 and out["draft_created"] == "states/aborted.json"
    ev(ws, "evidence/abort/cleanup.log")
    ev(ws, "evidence/abort/crash.log")
    ev(ws, "kernel_result.json", json.dumps(
        kernel_result(ws, status="failed", completed=0, assigned=5, proposals=[])))
    fill(ws, "aborted.json",
         thinking={"root_cause": "整网起服失败不可恢复"},
         results={"cleanup": {"services_released": True, "background_processes_stopped": True,
                              "evidence_ref": "evidence/abort/cleanup.log"},
                  "rollback_to_verified_best": True,
                  "evidence_refs": ["evidence/abort/crash.log"],
                  "kernel_result_ref": "kernel_result.json"},
         decision={"domain_status": "failed"})
    code, out = cli(capsys, ws, "abort", brief=brief)
    assert code == 0, out
    assert out["committed"] == "states/aborted.json"
    _, out = cli(capsys, ws, "status", brief=brief)
    assert out["tip"] == "states/aborted.json"


# ------------------------------------------------------------------ T9

def _deferred_big_opp() -> dict:
    """剩余收益上限 9% 的 deferred 候选（moe grouped matmul 一类的大头）。"""
    return {"opportunity_id": "op-big", "hotspot_id": "hs-03", "title": "MoE grouped matmul",
            "category": "kernel_opt", "mechanism": "tiling 优化", "target_files": [SRC_A],
            "benefit_estimation": {"hotspot_e2e_share_pct": 26.6,
                                   "estimated_op_speedup_range": [1.2, 1.6],
                                   "amdahl_e2e_gain_pct_range": [3.0, 9.0],
                                   "assumptions_and_limits": "EP8 行密度固定"},
            "disposition": "deferred", "rationale": "跨切面改造，后续轮再做",
            "rejection_basis": None, "evidence_refs": []}


def _plan_with_big_opp(capsys, ws: Path, brief: Path) -> None:
    """r01：op1 selected 之外挂一个 deferred 的高收益候选 op-big。"""
    sections = plan_sections(ws, "r01_plan.json", opp_id="op1", target=SRC_A,
                             profiling="profile_agent", next_state="implement")
    sections["thinking"]["opportunities"].append(_deferred_big_opp())
    fill(ws, "r01_plan.json", **sections)
    code, out = cli(capsys, ws, "next", "--to", "implement", brief=brief)
    assert code == 0, out


def test_t9a_candidates_exhausted_blocked_with_deferred_big_opp(tmp_path, capsys):
    """T9a：剩余收益为正的候选仅标 deferred 时，verify→deliver 禁止 candidates_exhausted；
    后续 plan 带证据 rejected 后放行（hotspot 级排除可追溯）。"""
    ws, brief = make_ws(tmp_path)
    do_setup(capsys, ws, brief)
    _plan_with_big_opp(capsys, ws, brief)
    do_implement(capsys, ws, brief, "r01_implement.json", opp_id="op1",
                 outcome="ready_for_verify", changes={SRC_A: A_V2}, next_state="verify")
    # op-big（上限 9%）仅 deferred——verify→deliver fail-fast 硬拒
    out = do_verify(capsys, ws, brief, "r01_verify.json", outcome="keep",
                    covered=[1], opp_ids=("op1",), stop_reason="candidates_exhausted",
                    expect_fail=True)
    assert "decision.stop_reason" in fields(out)
    assert any("op-big" in e["location"] for e in out["errors"])
    # 转回 plan 继续迭代
    do_verify(capsys, ws, brief, "r01_verify.json", outcome="keep",
              covered=[1], opp_ids=("op1",), next_state="plan", stop_reason=None)
    # r02：对 op-big 给出显式排除证据（rejected + rejection_basis + 证据文件）
    ev(ws, "evidence/r02_plan/probe_big.log")
    sections = plan_sections(ws, "r02_plan.json", opp_id="op-big", target=SRC_A,
                             profiling="reused_previous_profile",
                             next_state="deliver", stop_reason="candidates_exhausted")
    opp = _deferred_big_opp()
    opp["disposition"] = "rejected"
    opp["rationale"] = "复测证伪"
    opp["rejection_basis"] = "r01 后复测热点占比已跌至 5% 以下，剩余收益不足"
    opp["evidence_refs"] = ["evidence/r02_plan/probe_big.log"]
    sections["thinking"]["opportunities"] = [opp]
    sections["results"]["top_hotspots"] = [
        {"hotspot_id": "hs-03", "name": "grouped_matmul", "category": "compute",
         "device_time_pct": 26.6, "shapes_summary": "ep8",
         "source_location": SRC_A, "evidence_ref": "evidence/r02_plan/op_statistic.csv"}]
    fill(ws, "r02_plan.json", **sections)
    code, out = cli(capsys, ws, "next", "--to", "deliver", brief=brief)
    assert code == 0, out
    do_deliver(capsys, ws, brief, verify_ref="states/r01_verify.json", changed=[SRC_A])


def test_t9b_deliver_gate_blocks_unresolved_big_opp(tmp_path, capsys):
    """T9b：verify 转 plan 绕过 fail-fast 后，deliver 终闸仍拦截未闭环的高收益候选。"""
    ws, brief = make_ws(tmp_path)
    do_setup(capsys, ws, brief)
    _plan_with_big_opp(capsys, ws, brief)
    do_implement(capsys, ws, brief, "r01_implement.json", opp_id="op1",
                 outcome="ready_for_verify", changes={SRC_A: A_V2}, next_state="verify")
    do_verify(capsys, ws, brief, "r01_verify.json", outcome="keep",
              covered=[1], opp_ids=("op1",), next_state="plan", stop_reason=None)
    # r02_plan 回避 op-big（不引用、不证伪），直达 deliver；
    # hs-09 尾巴热点以零收益 rejected 显式排除（热点覆盖不设占比门槛）
    sections = plan_sections(ws, "r02_plan.json", opp_id="op-none", target=SRC_A,
                             profiling="reused_previous_profile",
                             next_state="deliver", stop_reason="candidates_exhausted")
    sections["thinking"]["opportunities"] = [
        {"opportunity_id": "op-tail", "hotspot_id": "hs-09", "title": "tail 小算子",
         "category": "kernel_opt", "mechanism": "tail", "target_files": [SRC_B],
         "benefit_estimation": {"hotspot_e2e_share_pct": 3.0,
                                "estimated_op_speedup_range": [1.0, 1.01],
                                "amdahl_e2e_gain_pct_range": [0.0, 0.0],
                                "assumptions_and_limits": "收益为零"},
         "disposition": "rejected", "rationale": "零收益",
         "rejection_basis": "实测探测无收益",
         "evidence_refs": ["evidence/r02_plan/op_statistic.csv"]}]
    sections["results"]["top_hotspots"] = [
        {"hotspot_id": "hs-09", "name": "tail", "category": "other",
         "device_time_pct": 3.0, "shapes_summary": "tail",
         "source_location": SRC_B, "evidence_ref": "evidence/r02_plan/op_statistic.csv"}]
    fill(ws, "r02_plan.json", **sections)
    code, out = cli(capsys, ws, "next", "--to", "deliver", brief=brief)
    assert code == 0, out
    # deliver 终闸：r01 遗留的 deferred op-big 未闭环，candidates_exhausted 不成立
    out = do_deliver(capsys, ws, brief, verify_ref="states/r01_verify.json",
                     changed=[SRC_A], expect_fail=True)
    assert "decision.stop_reason" in fields(out)
    assert any("op-big" in e["location"] for e in out["errors"])


def test_t9c_rejected_sibling_on_same_hotspot_does_not_close_big_opp(tmp_path, capsys):
    """T9c：同 hotspot 的另一个机会 rejected 不能替遗留高收益机会 op-big 闭环。"""
    ws, brief = make_ws(tmp_path)
    do_setup(capsys, ws, brief)
    _plan_with_big_opp(capsys, ws, brief)
    do_implement(capsys, ws, brief, "r01_implement.json", opp_id="op1",
                 outcome="ready_for_verify", changes={SRC_A: A_V2}, next_state="verify")
    do_verify(capsys, ws, brief, "r01_verify.json", outcome="keep",
              covered=[1], opp_ids=("op1",), next_state="plan", stop_reason=None)
    ev(ws, "evidence/r02_plan/probe_sibling.log")
    sections = plan_sections(ws, "r02_plan.json", opp_id="op-other", target=SRC_A,
                             profiling="reused_previous_profile",
                             next_state="deliver", stop_reason="candidates_exhausted")
    sections["thinking"]["opportunities"] = [
        {"opportunity_id": "op-other", "hotspot_id": "hs-03", "title": "同热点低收益机会",
         "category": "kernel_opt", "mechanism": "tiling", "target_files": [SRC_A],
         "benefit_estimation": {"hotspot_e2e_share_pct": 26.6,
                                "estimated_op_speedup_range": [1.0, 1.05],
                                "amdahl_e2e_gain_pct_range": [0.1, 1.0],
                                "assumptions_and_limits": "收益有限"},
         "disposition": "rejected", "rationale": "实测无收益",
         "rejection_basis": "同热点另一个机会探测无收益，不代表 op-big 已排除",
         "evidence_refs": ["evidence/r02_plan/probe_sibling.log"]}]
    sections["results"]["top_hotspots"] = [
        {"hotspot_id": "hs-03", "name": "grouped_matmul", "category": "compute",
         "device_time_pct": 26.6, "shapes_summary": "ep8",
         "source_location": SRC_A, "evidence_ref": "evidence/r02_plan/op_statistic.csv"}]
    fill(ws, "r02_plan.json", **sections)
    code, out = cli(capsys, ws, "next", "--to", "deliver", brief=brief)
    assert code == 0, out
    out = do_deliver(capsys, ws, brief, verify_ref="states/r01_verify.json",
                     changed=[SRC_A], expect_fail=True)
    assert "decision.stop_reason" in fields(out)
    assert any("op-big" in e["location"] for e in out["errors"])
