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
    monkeypatch.setenv("TUNER_OPTIX_KNOWLEDGE", "/knowledge")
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
    (observation / "summary.json").write_text("{}", encoding="utf-8")
    history = refresh_history(tmp_path)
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
    assert refresh_history(tmp_path) == history


def test_measure_updates_history_even_when_trial_fails(tmp_path, monkeypatch):
    tuning = object.__new__(Tuning)
    tuning.output = tmp_path
    tuning.binding = "bound"
    tuning.trial_lock = SimpleNamespace(exclusive=nullcontext)
    tuning.manager = SimpleNamespace(read=lambda: None)

    def fail(*_args):
        raise RuntimeError("failed measurement")

    monkeypatch.setattr(tuning, "_measure", fail)
    with pytest.raises(RuntimeError, match="failed measurement"):
        tuning.measure({"id": "search-01", "phase": "search", "changes": {},
                        "reason": "hypothesis", "method_cards": ["new-method.md"]})
    result = json.loads((tmp_path / "method-history.json").read_text(encoding="utf-8"))
    assert result["methods"] == {"new-method.md": ["search-01"]}
    assert result["trials"][0]["error"] == "failed measurement"
