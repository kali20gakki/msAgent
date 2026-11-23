import json
import sys
from types import ModuleType

import pytest

from domain_agents.optix.pd_delivery import build_proposal
from tests.tuner.test_optix_benchmark_spec import _input, _make


def test_pd_delivery_exports_only_changed_parameters_and_real_gain(tmp_path, monkeypatch):
    brief, raw = _make(_input())
    brief["objective"] = {"maximize": "throughput_qps"}
    spec = tmp_path / "spec.json"
    spec.write_bytes(raw)
    brief["measurement_protocol"]["bench_protocol"]["spec_file"]["path"] = str(spec)
    brief["process"] = {"read_only_paths": [str(spec)]}
    run = tmp_path / "run"
    run.mkdir()
    benchmark = {
        "input_len_avg": 128,
        "output_len_avg": 32,
        "num_requests": 48,
        "concurrency": 4,
        "concurrency_range": None,
    }
    anchors = {
        "baseline": {
            "expected": {"params": {"MAX_NUM_SEQS_prefill": 8, "STATIC_decode": 4}, "benchmark_spec": benchmark},
            "launch_plan": {"layout": {"P": 1}},
        },
        "winner": {
            "expected": {
                "params": {"MAX_NUM_SEQS_prefill": 16, "STATIC_decode": 4},
                "benchmark_spec": benchmark,
                "config_sha256": "winner",
            },
            "launch_plan": {"layout": {"P": 1}},
        },
    }
    module = ModuleType("optix.optimizer.agentic.pd_evidence")
    module.verification_anchor = lambda root, side: anchors[side]
    for name in ("optix", "optix.optimizer", "optix.optimizer.agentic"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setitem(sys.modules, "optix.optimizer.agentic.pd_evidence", module)
    verification = {
        "status": "verified",
        "winner_params": anchors["winner"]["expected"]["params"],
        "winner_config_sha256": "winner",
        "benchmark_spec": benchmark,
        "sides": {
            side: {
                "status": "verified",
                "measurements": [
                    {"performance": {"generate_speed": value}},
                    {"performance": {"generate_speed": value}},
                ],
            }
            for side, value in (("baseline", 100), ("winner", 120))
        },
    }
    (run / "pd_search_summary.json").write_text(json.dumps({"verification": verification}), encoding="utf-8")
    proposal = build_proposal(brief, tmp_path, run)
    assert proposal["change"]["pd_parameter_delta"] == {"MAX_NUM_SEQS_prefill": {"baseline": 8, "winner": 16}}
    assert proposal["expected_effect"]["delta_pct"] == pytest.approx(20)
    assert proposal["expected_effect"]["metric"] == "output_tokens_per_second"
    assert proposal["internal_validation"]["observed"]["metric"] == "output_tokens_per_second"
    assert "Tuner 尚未验收" in proposal["expected_effect"]["conditions"]
    verification["status"] = "pending"
    (run / "pd_search_summary.json").write_text(json.dumps({"verification": verification}), encoding="utf-8")
    with pytest.raises(ValueError, match="verification is incomplete"):
        build_proposal(brief, tmp_path, run)
