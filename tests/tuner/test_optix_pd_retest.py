import pytest
import json

from domain_agents.optix.pd_retest import retest_verified_delta
from domain_agents.optix import pd_delivery
from domain_agents.common.model_service.plan import fingerprint
from tests.tuner.test_optix_pd_search import setup
from tuner.domains.verify import _check_delivery_discipline


def test_tuner_retests_optix_delta_with_golden_and_releases_all_services(tmp_path, monkeypatch):
    search, transport, benchmark = setup(tmp_path, monkeypatch, golden=True)
    changes = {
        "MAX_NUM_SEQS_prefill": {"baseline": 16, "winner": 32},
        "MAX_NUM_SEQS_decode": {"baseline": 16, "winner": 32},
    }
    result = retest_verified_delta(search, changes, {name: "run" for name in changes})
    assert result["eligible"] and result["golden_pass"]
    assert result["effect"]["delta_pct"] == pytest.approx(20)
    assert len(benchmark.calls) == 8
    assert not transport.started


def test_tuner_retest_refuses_wrong_baseline_without_starting_services(tmp_path, monkeypatch):
    search, transport, _ = setup(tmp_path, monkeypatch)
    changes = {"MAX_NUM_SEQS_prefill": {"baseline": 8, "winner": 32}}
    with pytest.raises(ValueError, match="baseline differs"):
        retest_verified_delta(search, changes, {"MAX_NUM_SEQS_prefill": "run"})
    assert not transport.calls


def test_tuner_retest_rejects_golden_mismatch_and_stops_services(tmp_path, monkeypatch):
    search, transport, benchmark = setup(tmp_path, monkeypatch, golden=True)
    benchmark.prediction = "different"
    changes = {"MAX_NUM_SEQS_prefill": {"baseline": 16, "winner": 32}}
    result = retest_verified_delta(search, changes, {"MAX_NUM_SEQS_prefill": "run"})
    assert not result["eligible"]
    assert result["golden_pass"] is False
    assert not transport.started


def test_pd_delivery_proposal_passes_tuner_discipline_after_managed_retest(tmp_path, monkeypatch):
    search, transport, _ = setup(tmp_path, monkeypatch, golden=True)
    brief = search.brief
    path = tmp_path / "handoff_brief.json"
    path.write_text(json.dumps(brief), encoding="utf-8")
    changes = {"MAX_NUM_SEQS_prefill": {"baseline": 16, "winner": 32}}
    report = tmp_path / "optix-pd-delta.json"
    report.write_text(
        json.dumps({"layout_change": None, "parameter_changes": changes, "optix_verified_effect": {"delta_pct": 15}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(pd_delivery, "write_report", lambda *_: report)
    monkeypatch.setattr(pd_delivery, "load_pd_baseline", lambda _: search.context["baseline"])
    monkeypatch.setattr(pd_delivery, "extract_verified_target_positions", lambda _: {name: "run" for name in changes})

    def retest(_brief, delta, positions):
        result = retest_verified_delta(search, delta, positions)
        return result, search.directory / ("trial-" + fingerprint(result["deployment"])[:16]) / "trial.json"

    monkeypatch.setattr(pd_delivery, "_tuner_retest", retest)
    proposal_path = pd_delivery.write_proposal(path, tmp_path / "run")
    proposal = json.loads(proposal_path.read_text(encoding="utf-8"))
    assert proposal["change"]["pd_parameter_delta"] == changes
    assert proposal["internal_validation"]["observed"]["golden_pass"] is True
    errors = []
    _check_delivery_discipline(
        brief, {"status": "completed", "proposals": [str(proposal_path.relative_to(tmp_path))]}, errors=errors
    )
    assert not errors
    assert not transport.started
