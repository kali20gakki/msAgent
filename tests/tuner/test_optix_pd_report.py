import json

import pytest

from domain_agents.optix import pd_report


def test_compact_report_requires_verified_evidence_and_preserves_existing(tmp_path, monkeypatch):
    brief = tmp_path / "brief.json"
    brief.write_text(
        json.dumps({"domain": "hyperparam", "process": {"workspace_dir": str(tmp_path)}}), encoding="utf-8"
    )
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    monkeypatch.setattr(pd_report, "validate_domain_brief", lambda *args, **kwargs: [])
    monkeypatch.setattr(
        pd_report,
        "extract_measured_changes",
        lambda *_: {
            "baseline_ref": "baseline.json",
            "winner_ref": "results.round-1.json#trials[0]",
            "parameter_changes": {"P": {"baseline": 8, "winner": 16}},
            "layout_change": None,
        },
    )
    monkeypatch.setattr(
        pd_report, "extract_verified_gain", lambda *_: {"delta_pct": 10, "tuner_verdict": "not_assessed"}
    )
    path = pd_report.write_report(brief, run_dir)
    result = json.loads(path.read_text(encoding="utf-8"))
    assert result["parameter_changes"]["P"]["winner"] == 16
    assert result["optix_verified_effect"]["delta_pct"] == 10
    assert result["tuner_verdict"] == "not_assessed"
    assert pd_report.write_report(brief, run_dir) == path
    path.write_text("modified", encoding="utf-8")
    with pytest.raises(ValueError, match="preserve prior evidence"):
        pd_report.write_report(brief, run_dir)
