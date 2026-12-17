"""Exercise fusion registration, measurement and replay through the state CLI."""

import json
import runpy

import pytest

from domain_agents.kernel.state_machine.fusion import SCRIPTS
from test_state_machine import (
    A_V2, B_V2, SRC_A, SRC_B, cli, do_implement, do_setup, do_verify, ev, fill,
    implement_sections, make_ws, plan_sections,
)

PLAN = "r01_plan.json"
IMPLEMENT = "r01_implement.json"


def _plan(tmp_path, capsys, *, estimate=False):
    ws, brief = make_ws(tmp_path)
    do_setup(capsys, ws, brief)
    sections = plan_sections(ws, PLAN, opp_id="H1", target=SRC_A,
                             profiling="profile_agent", next_state="implement")
    selected = sections["thinking"]["opportunities"][0]
    selected["category"] = "fusion"
    root = ws / "evidence"
    for name in ("baseline.json", "cost-model.md", "source-and-tiling-review.md"):
        ev(root, f"example-only/{name}")
    chain = json.loads((SCRIPTS.parent / "assets/chain.example.json").read_text(encoding="utf-8"))
    if not estimate:
        chain.pop("estimate")
        chain.pop("baseline")
    evaluator = runpy.run_path(str(SCRIPTS / "fusion_candidate.py"))
    assessment = evaluator["analyze"](chain)
    assessment["evidence_files"] = evaluator["check_evidence_files"](chain, root)
    selected["pre_edit_analysis"] = {
        "route": "fusion", "implementation": sections["results"]["profiled_fingerprint"],
        "source_evidence": "example-only/source-and-tiling-review.md",
        "development_brief": ev(root, "brief.md"),
        "chain": ev(root, "chain.json", json.dumps(chain)),
        "assessment": ev(root, "candidate.json", json.dumps(assessment)),
    }
    fill(ws, PLAN, **sections)
    return ws, brief, sections


R2_PLAN = "r02_plan.json"


def _kept_r01(capsys, tmp_path):
    """r01 非融合改 SRC_A 并 keep：working 前进到候选，original 快照留在原地。"""
    ws, brief = make_ws(tmp_path)
    do_setup(capsys, ws, brief)
    sections = plan_sections(ws, PLAN, opp_id="op1", target=SRC_A,
                             profiling="profile_agent", next_state="implement")
    fill(ws, PLAN, **sections)
    assert cli(capsys, ws, "next", "--to", "implement", brief=brief)[0] == 0
    do_implement(capsys, ws, brief, IMPLEMENT, opp_id="op1",
                 outcome="ready_for_verify", changes={SRC_A: A_V2}, next_state="verify")
    do_verify(capsys, ws, brief, "r01_verify.json", outcome="keep",
              next_state="plan", stop_reason=None)
    return ws, brief


def _fusion_r02_sections(ws):
    """r02 复用 r01 画像选融合机会（融合证据锚定画像树 = original）。"""
    sections = plan_sections(ws, R2_PLAN, opp_id="H2", target=SRC_B,
                             profiling="reused_previous_profile",
                             next_state="implement")
    selected = sections["thinking"]["opportunities"][0]
    selected["category"] = "fusion"
    root = ws / "evidence"
    for name in ("baseline.json", "cost-model.md", "source-and-tiling-review.md"):
        ev(root, f"example-only/{name}")
    chain = json.loads((SCRIPTS.parent / "assets/chain.example.json").read_text(encoding="utf-8"))
    chain.pop("estimate")
    chain.pop("baseline")
    evaluator = runpy.run_path(str(SCRIPTS / "fusion_candidate.py"))
    assessment = evaluator["analyze"](chain)
    assessment["evidence_files"] = evaluator["check_evidence_files"](chain, root)
    selected["pre_edit_analysis"] = {
        "route": "fusion", "implementation": sections["results"]["profiled_fingerprint"],
        "source_evidence": "example-only/source-and-tiling-review.md",
        "development_brief": ev(root, "brief.md"),
        "chain": ev(root, "chain.json", json.dumps(chain)),
        "assessment": ev(root, "candidate.json", json.dumps(assessment)),
    }
    return sections


def test_fusion_reuse_profile_follows_agent_decision(tmp_path, capsys):
    """复用旧画像做融合由 Agent 决策说明，不要求 dependency_files 或引擎 diff 判定。"""
    ws, brief = _kept_r01(capsys, tmp_path)
    fill(ws, R2_PLAN, **_fusion_r02_sections(ws))
    code, out = cli(capsys, ws, "next", "--to", "implement", brief=brief)
    assert code == 0, out
    plan = json.loads((ws / "states" / R2_PLAN).read_text())
    receipt = plan["results"]["fusion_receipt"]
    assert receipt["decision"] == "measure-first"
    assert set(receipt) == {"decision", "evidence_sha256"}
    assert "reuse_disjoint" not in receipt
    assert plan["thinking"]["profile_diagnosis"]["profile_decision"] == "reuse_previous_profile"
    assert plan["thinking"]["profile_diagnosis"]["profile_decision_basis"]
    assert cli(capsys, ws, "status", brief=brief)[0] == 0


def test_fusion_reuse_replay_survives_later_working_change(tmp_path, capsys):
    """回归：r02 复用画像 plan 提交后继续 implement/verify 推进 working，
    状态链重放 r02 plan 仍须通过。"""
    ws, brief = _kept_r01(capsys, tmp_path)
    fill(ws, R2_PLAN, **_fusion_r02_sections(ws))
    assert cli(capsys, ws, "next", "--to", "implement", brief=brief)[0] == 0
    sections = implement_sections(
        ws, "r02_implement.json", opp_id="H2", changes={SRC_B: B_V2},
        outcome="ready_for_verify", next_state="verify")
    perf = sections["results"]["local_performance"]
    perf["paired_performance"] = "paired.json"
    protocol = {"hardware": "910B4", "software": "CANN9.1", "shape": [8, 5120],
                "dtype": "bf16", "stride": [8192, 1], "graph_mode": "graph",
                "timing_method": "npu_event", "scope": "full chain", "warmup": 10,
                "repeats": 100, "allocation": "capture", "synchronization": "same stream"}
    spec = {"schema_version": 1, "candidate_id": "H2"}
    for side in ("baseline", "candidate"):
        value = perf[side + "_us"]
        spec[side] = {"implementation": side, "protocol": dict(protocol),
                      "samples_us": [value - 1, value + 1],
                      "evidence_refs": [ev(ws / "evidence", side + ".log")]}
    ev(ws, "evidence/paired.json", json.dumps(spec))
    fill(ws, "r02_implement.json", **sections)
    code, out = cli(capsys, ws, "next", "--to", "verify", brief=brief)
    assert code == 0, out
    code, out = cli(capsys, ws, "status", brief=brief)
    assert code == 0, out
    do_verify(capsys, ws, brief, "r02_verify.json", outcome="keep",
              median=240.0, prev_median=232.0, covered=[2], opp_ids=("H2",),
              next_state="deliver", stop_reason="candidates_exhausted")
    code, out = cli(capsys, ws, "status", brief=brief)
    assert code == 0, out
    assert out["tip"] == "states/deliver.json" and out["tip_status"] == "draft"


def test_fusion_reuse_receipt_replay_rejects_evidence_change(tmp_path, capsys):
    """复用画像的融合收据重放仍校验证据哈希，篡改证据被拒。"""
    ws, brief = _kept_r01(capsys, tmp_path)
    fill(ws, R2_PLAN, **_fusion_r02_sections(ws))
    assert cli(capsys, ws, "next", "--to", "implement", brief=brief)[0] == 0
    ev(ws, "evidence/brief.md", "changed after commit")
    code, out = cli(capsys, ws, "status", brief=brief)
    assert code == 2 and "哈希不一致" in out["errors"][0]["location"], out


def test_non_fusion_plan_needs_no_assessment(tmp_path, capsys):
    ws, brief, sections = _plan(tmp_path, capsys)
    selected = sections["thinking"]["opportunities"][0]
    selected.update(category="layout_copy", pre_edit_analysis={"route": "cache"})
    fill(ws, PLAN, **sections)
    code, out = cli(capsys, ws, "next", "--to", "implement", brief=brief)
    assert code == 0, out
    assert "fusion_receipt" not in json.loads((ws / "states" / PLAN).read_text())["results"]


def test_fusion_requires_current_verified_evidence(tmp_path, capsys):
    ws, brief, sections = _plan(tmp_path, capsys)
    selected = sections["thinking"]["opportunities"][0]
    analysis = selected.pop("pre_edit_analysis")
    root = ws / "evidence"

    def rejected(reason):
        fill(ws, PLAN, **sections)
        code, out = cli(capsys, ws, "next", "--to", "implement", brief=brief)
        assert code == 1 and reason in out["errors"][0]["location"], out
        assert not (ws / "states" / IMPLEMENT).exists()

    rejected("pre_edit_analysis")
    selected["pre_edit_analysis"] = dict(analysis, implementation="stale")
    rejected("profiled_fingerprint")
    selected["pre_edit_analysis"] = dict(analysis, source_evidence="../brief.json")
    rejected("escapes")
    selected["pre_edit_analysis"] = analysis
    original = (root / "chain.json").read_text()
    escaped = json.loads(original)
    escaped["verification"]["evidence_refs"] = ["../brief.json"]
    ev(root, "chain.json", json.dumps(escaped))
    rejected("escapes evidence root")
    ev(root, "chain.json", original)
    ev(root, "example-only/source-and-tiling-review.md", "changed")
    rejected("不一致")
    chain = {"operators": [{"name": "producer"}, {"name": "consumer"}]}
    evaluator = runpy.run_path(str(SCRIPTS / "fusion_candidate.py"))
    ev(root, "chain.json", json.dumps(chain))
    ev(root, "candidate.json", json.dumps(dict(evaluator["analyze"](chain), evidence_files={})))
    rejected("needs-evidence")
    (root / "candidate.json").unlink()
    rejected("不存在")


@pytest.mark.parametrize("estimate", [False, True])
def test_fusion_plan_receipt_and_replay(tmp_path, capsys, estimate):
    ws, brief, _ = _plan(tmp_path, capsys, estimate=estimate)
    code, out = cli(capsys, ws, "next", "--to", "implement", brief=brief)
    assert code == 0, out
    receipt = json.loads((ws / "states" / PLAN).read_text())["results"]["fusion_receipt"]
    assert receipt["decision"] == ("high-priority" if estimate else "measure-first")
    assert "candidate.json" in receipt["evidence_sha256"]
    ev(ws, "evidence/brief.md", "changed after commit")
    code, out = cli(capsys, ws, "status", brief=brief)
    assert code == 2 and "哈希不一致" in out["errors"][0]["location"]


@pytest.mark.parametrize("gain", [True, False])
def test_paired_measurements_on_acceptance_and_rollback(tmp_path, capsys, gain):
    ws, brief, _ = _plan(tmp_path, capsys)
    code, out = cli(capsys, ws, "next", "--to", "implement", brief=brief)
    assert code == 0, out
    target = "verify" if gain else "plan"
    sections = implement_sections(
        ws, IMPLEMENT, opp_id="H1", changes={SRC_A: A_V2} if gain else None,
        outcome="ready_for_verify" if gain else "local_failed_rollback",
        next_state=target, perf_ok=gain,
    )
    fill(ws, IMPLEMENT, **sections)
    code, out = cli(capsys, ws, "check", brief=brief)
    assert code == 1 and "paired_performance" in out["errors"][0]["field"], out
    perf = sections["results"]["local_performance"]
    perf["paired_performance"] = "paired.json"
    fill(ws, IMPLEMENT, **sections)
    protocol = {"hardware": "910B4", "software": "CANN9.1", "shape": [8, 5120],
                "dtype": "bf16", "stride": [8192, 1], "graph_mode": "graph",
                "timing_method": "npu_event", "scope": "full chain", "warmup": 10,
                "repeats": 100, "allocation": "capture", "synchronization": "same stream"}
    spec = {"schema_version": 1, "candidate_id": "wrong"}
    for side in ("baseline", "candidate"):
        value = perf[side + "_us"]
        spec[side] = {"implementation": side, "protocol": dict(protocol),
                      "samples_us": [value - 1, value + 1],
                      "evidence_refs": [ev(ws / "evidence", side + ".log")]}

    def submit(expected):
        ev(ws, "evidence/paired.json", json.dumps(spec))
        code, out = cli(capsys, ws, "next", "--to", target, brief=brief)
        if expected:
            assert code == 1 and expected in out["errors"][0]["location"], out
        else:
            assert code == 0, out

    submit("candidate_id")
    spec["candidate_id"] = "H1"
    spec["candidate"]["protocol"]["timing_method"] = "replay"
    submit("protocols differ")
    spec["candidate"]["protocol"] = protocol
    spec["candidate"]["samples_us"][0] += 2
    submit("中位数")
    spec["candidate"]["samples_us"][0] -= 2
    submit(None)
    assert cli(capsys, ws, "status", brief=brief)[0] == 0
    ev(ws, "evidence/baseline.log", "changed")
    code, out = cli(capsys, ws, "status", brief=brief)
    assert code == 2 and "哈希不一致" in out["errors"][0]["location"]
