import json

import pytest

from domain_agents.optix import pd_delivery
from tuner.domains.result import validate_domain_proposal


def test_verified_delta_proposal_contains_only_changes_and_claim(tmp_path, monkeypatch):
    brief = {
        "objective": {"maximize": "throughput_qps", "constraints": {"forbidden_changes": ["tp_degree"]}},
        "measurement_protocol": {},
        "process": {"workspace_dir": str(tmp_path)},
    }
    brief_path = tmp_path / "brief.json"
    brief_path.write_text(json.dumps(brief), encoding="utf-8")
    report_path = tmp_path / "optix-pd-delta.json"
    report_path.write_text(
        json.dumps(
            {
                "layout_change": None,
                "parameter_changes": {"MAX_NUM_SEQS_prefill": {"baseline": 8, "winner": 16}},
                "optix_verified_effect": {"delta_pct": 5, "tuner_verdict": "not_assessed"},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(pd_delivery, "write_report", lambda *_: report_path)
    from tests.tuner.test_multi_node_deployment import pd_plan

    baseline = pd_plan()
    baseline["services"][0]["argv"] += ["--max-num-seqs", "8"]
    monkeypatch.setattr(pd_delivery, "load_pd_baseline", lambda _: baseline)
    monkeypatch.setattr(pd_delivery, "extract_verified_target_positions", lambda _: {"MAX_NUM_SEQS_prefill": "run"})
    retest_path = tmp_path / "trial.json"
    retest_path.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        pd_delivery,
        "_tuner_retest",
        lambda *_: ({"eligible": True, "effect": {"delta_pct": 7}, "golden_pass": None}, retest_path),
    )
    path = pd_delivery.write_proposal(brief_path, tmp_path / "run")
    proposal = json.loads(path.read_text(encoding="utf-8"))
    assert not validate_domain_proposal(proposal, path="proposal")
    assert proposal["change"]["pd_parameter_delta"]["MAX_NUM_SEQS_prefill"]["winner"] == 16
    assert proposal["change"]["files"] == []
    assert proposal["expected_effect"]["delta_pct"] == 7
    assert proposal["internal_validation"]["observed"]["optix"]["delta_pct"] == 5


def test_forbidden_tp_change_is_not_delivered(tmp_path, monkeypatch):
    brief = {
        "objective": {"maximize": "throughput_qps", "constraints": {"forbidden_changes": ["tp_degree"]}},
        "measurement_protocol": {},
        "process": {"workspace_dir": str(tmp_path)},
    }
    brief_path = tmp_path / "brief.json"
    brief_path.write_text(json.dumps(brief), encoding="utf-8")
    report_path = tmp_path / "optix-pd-delta.json"
    report_path.write_text(
        json.dumps(
            {
                "layout_change": None,
                "parameter_changes": {"TENSOR_PARALLEL_SIZE_prefill": {"baseline": 1, "winner": 2}},
                "optix_verified_effect": {"delta_pct": 5},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(pd_delivery, "write_report", lambda *_: report_path)
    with pytest.raises(ValueError, match="forbidden TP"):
        pd_delivery.write_proposal(brief_path, tmp_path / "run")


def test_unverified_golden_never_produces_proposal(tmp_path, monkeypatch):
    brief = {
        "objective": {"maximize": "throughput_qps", "constraints": {"golden_pass_required": True}},
        "measurement_protocol": {},
        "process": {"workspace_dir": str(tmp_path)},
    }
    path = tmp_path / "brief.json"
    path.write_text(json.dumps(brief), encoding="utf-8")
    report = tmp_path / "report.json"
    report.write_text(
        json.dumps(
            {
                "layout_change": None,
                "parameter_changes": {"MAX_NUM_SEQS_prefill": {"baseline": 8, "winner": 16}},
                "optix_verified_effect": {"delta_pct": 5},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(pd_delivery, "write_report", lambda *_: report)
    monkeypatch.setattr(pd_delivery, "extract_verified_target_positions", lambda _: {"MAX_NUM_SEQS_prefill": "run"})
    monkeypatch.setattr(pd_delivery, "load_pd_baseline", lambda _: {})
    monkeypatch.setattr(pd_delivery, "apply_pd_parameter_delta", lambda *args: {})
    monkeypatch.setattr(
        pd_delivery, "_tuner_retest", lambda *_: ({"eligible": True, "golden_pass": False}, tmp_path / "trial.json")
    )
    with pytest.raises(ValueError, match="golden verification"):
        pd_delivery.write_proposal(path, tmp_path / "run")
    assert not (tmp_path / "proposals").exists()
