import pytest

from domain_agents.optix.pd_retest import retest_verified_delta
from tests.tuner.test_optix_pd_search import setup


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
