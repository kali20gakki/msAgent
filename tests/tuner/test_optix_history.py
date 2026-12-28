"""OptiX method history derived from the existing trial archives."""

import json
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from domain_agents.optix.history import refresh_history
from domain_agents.optix.trial import Tuning


def write_trial(output, identity, candidate, trial=None):
    folder = output / identity
    folder.mkdir()
    (folder / "candidate.json").write_text(json.dumps(candidate), encoding="utf-8")
    if trial is not None:
        (folder / "trial.json").write_text(json.dumps(trial), encoding="utf-8")
    return folder


def test_history_preserves_combinations_measurements_and_interrupted_trials(tmp_path, monkeypatch):
    knowledge_root = {"configured": "/knowledge", "resolved": "/actual/knowledge"}
    monkeypatch.setenv("TUNER_OPTIX_KNOWLEDGE", "/ignored")
    write_trial(tmp_path, "base", {"phase": "baseline"}, {
        "phase": "baseline", "status": "measured", "cleanup": "stopped",
        "concurrency": 16, "metrics": {"throughput_median": 100},
    })
    write_trial(tmp_path, "search-01", {
        "phase": "search", "method_cards": ["/knowledge/methods/a.md", "methods/b.md"],
        "reason": "Joint hypothesis", "changes": {"model": {"flags": {"some-flag": 1}}},
    }, {
        "phase": "search", "status": "measured", "cleanup": "stopped", "started": True,
        "concurrency": 20, "metrics": {"throughput_median": 120, "latency": {"tpot_median_ms": 20}},
        "meets_slo": True,
    })
    write_trial(tmp_path, "search-02", {
        "phase": "search", "method_cards": ["methods/a.md"], "reason": "Alternative hypothesis",
    }, {"phase": "search", "status": "failed", "cleanup": "stopped", "error": "Startup failed"})
    write_trial(tmp_path, "search-03", {"phase": "search", "method_cards": ["methods/c.md"]})

    observation = tmp_path / "search-01" / "observability"
    observation.mkdir()
    (observation / "summary.json").write_text(json.dumps({"status": "captured", "targets": [{"id": "model"}]}), encoding="utf-8")
    history = refresh_history(tmp_path, knowledge_root=knowledge_root)
    assert history["methods"] == {
        "methods/a.md": ["search-01", "search-02"],
        "methods/b.md": ["search-01"],
        "methods/c.md": ["search-03"],
    }
    rows = {row["id"]: row for row in history["trials"]}
    assert rows["search-01"]["observation_ref"] == "trials/search-01/observability/summary.json"
    assert rows["search-01"]["method_cards"] == ["methods/a.md", "methods/b.md"]
    assert rows["search-01"]["throughput_gain_vs_baseline_pct"] == pytest.approx(20)
    assert rows["search-01"]["same_concurrency_as_baseline"] is False
    assert rows["search-02"]["error"] == "Startup failed"
    assert rows["search-03"]["status"] == "unrecorded"
    assert rows["search-03"]["metrics"] is None
    monkeypatch.setenv("TUNER_OPTIX_KNOWLEDGE", "/changed")
    assert refresh_history(tmp_path, knowledge_root=knowledge_root) == history


def test_measure_updates_history_even_when_trial_fails(tmp_path, monkeypatch):
    tuning = object.__new__(Tuning)
    tuning.output = tmp_path
    tuning.binding = "bound"
    tuning.inputs = {}
    tuning.trial_lock = SimpleNamespace(exclusive=nullcontext)
    tuning.workspace = tuning.run_root = tmp_path
    monkeypatch.setattr("domain_agents.optix.trial.cleanup_workspace", lambda *_: None)

    def fail(*_args):
        raise RuntimeError("failed measurement")

    monkeypatch.setattr(tuning, "_dispatch", fail)
    with pytest.raises(RuntimeError, match="failed measurement"):
        tuning.dispatch({"id": "search-01", "phase": "search", "changes": {},
                        "reason": "hypothesis", "method_cards": ["new-method.md"]})
    result = json.loads((tmp_path / "method-history.json").read_text(encoding="utf-8"))
    assert result["methods"] == {"new-method.md": ["search-01"]}
    assert result["trials"][0]["error"] == "failed measurement"

def test_corrupt_candidate_does_not_hide_valid_trial_or_other_history(tmp_path):
    folder = write_trial(tmp_path, "broken-candidate", {"phase": "search"}, {
        "phase": "search", "status": "measured", "cleanup": "stopped",
        "metrics": {"throughput_median": 100}, "concurrency": 16})
    (folder / "candidate.json").write_text("{", encoding="utf-8")
    folder = write_trial(tmp_path, "broken-trial", {
        "phase": "search", "method_cards": ["methods/a.md"]})
    (folder / "trial.json").write_text("{", encoding="utf-8")
    observation = folder / "observability"
    observation.mkdir()
    (observation / "summary.json").write_text(json.dumps({"status": "unverified", "targets": []}))
    history = refresh_history(tmp_path)
    rows = {row["id"]: row for row in history["trials"]}
    assert rows["broken-candidate"]["status"] == "measured"
    assert "candidate.json" in rows["broken-candidate"]["source_errors"]
    assert rows["broken-trial"]["status"] == "unreadable"
    assert rows["broken-trial"]["observation_ref"] is None
    assert history["methods"] == {"methods/a.md": ["broken-trial"]}


def test_failed_history_publication_does_not_mask_trial_error(tmp_path, monkeypatch):
    from domain_agents.optix import history

    tuning = object.__new__(Tuning)
    tuning.output = tmp_path
    tuning.binding = "bound"
    tuning.inputs = {}
    tuning.trial_lock = SimpleNamespace(exclusive=nullcontext)
    tuning.workspace = tuning.run_root = tmp_path
    monkeypatch.setattr("domain_agents.optix.trial.cleanup_workspace", lambda *_: None)

    def fail(*_args):
        raise RuntimeError("original failure")

    def disk_error(*_args):
        raise OSError("history write failed")

    monkeypatch.setattr(tuning, "_dispatch", fail)
    monkeypatch.setattr(history, "save", disk_error)
    with pytest.raises(RuntimeError, match="original failure"):
        tuning.dispatch({"id": "search", "phase": "search", "changes": {},
                        "reason": "hypothesis", "method_cards": ["methods/a.md"]})
    trial = json.loads((tmp_path / "search/trial.json").read_text())
    assert trial["error"] == "original failure"
    assert refresh_history(tmp_path) is None


def test_frozen_knowledge_aliases_yield_deterministic_method_ids(tmp_path, monkeypatch):
    write_trial(tmp_path, "search", {"phase": "search", "method_cards": [
        "/alias/methods/a.md", "/resolved/methods/a.md", "methods/a.md"]})
    root = {"configured": "/alias", "resolved": "/resolved"}
    monkeypatch.setenv("TUNER_OPTIX_KNOWLEDGE", "/another-location")
    first = refresh_history(tmp_path, knowledge_root=root)
    monkeypatch.delenv("TUNER_OPTIX_KNOWLEDGE")
    assert refresh_history(tmp_path, knowledge_root=root) == first
    assert first["methods"] == {"methods/a.md": ["search"]}
