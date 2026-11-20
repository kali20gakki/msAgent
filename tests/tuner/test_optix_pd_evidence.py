import sys
import json
import hashlib
from types import ModuleType

import pytest
from tests.tuner.test_optix_benchmark_spec import _input, _make

from domain_agents.optix.pd_evidence import extract_measured_changes, extract_verified_gain


def test_export_classifier_can_import_its_sibling_helper(tmp_path, monkeypatch):
    from domain_agents.optix.pd_evidence import _is_optix_optimization_trial

    scripts = tmp_path / ".agents/skills/optix-assistant/scripts"
    scripts.mkdir(parents=True)
    (scripts / "optix_assistant_common.py").write_text("MARKER = 17\n", encoding="utf-8")
    (scripts / "export_best_config.py").write_text(
        "from optix_assistant_common import MARKER\n"
        "def _candidate_trial_types(path): return MARKER\n"
        "def _is_optimization_trial(trial, types, path): return types == 17\n",
        encoding="utf-8",
    )
    (tmp_path / "candidates.round-1.json").write_text("{}", encoding="utf-8")
    monkeypatch.setenv("MSMODELING_ROOT", str(tmp_path))
    assert _is_optix_optimization_trial(tmp_path, "results.round-1.json", {})


def test_change_report_requires_matching_measured_benchmark(tmp_path, monkeypatch):
    before = {
        "reference": "baseline.json",
        "expected": {"params": {"MAX_NUM_SEQS_prefill": 8}, "benchmark_spec": {"requests": 48}},
        "launch_plan": {"layout": {"P": 1}},
    }
    after = {
        "reference": "results.round-1.json#trials[0]",
        "expected": {"params": {"MAX_NUM_SEQS_prefill": 16}, "benchmark_spec": {"requests": 48}},
        "launch_plan": {"layout": {"P": 1}},
    }
    modules = {
        name: ModuleType(name)
        for name in ("optix", "optix.optimizer", "optix.optimizer.agentic", "optix.optimizer.agentic.pd_evidence")
    }
    modules["optix.optimizer.agentic.pd_evidence"].verification_anchor = (
        lambda root, side: before if side == "baseline" else after
    )
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    report = extract_measured_changes(tmp_path)
    assert report["parameter_changes"] == {"MAX_NUM_SEQS_prefill": {"baseline": 8, "winner": 16}}
    assert report["verification_status"] == "not_assessed"
    after["expected"]["benchmark_spec"]["requests"] = 10
    with pytest.raises(ValueError, match="benchmark"):
        extract_measured_changes(tmp_path)


def test_verified_gain_uses_independent_archived_output_throughput(tmp_path, monkeypatch):
    from domain_agents.optix import pd_benchmark_config
    from domain_agents.optix import pd_evidence

    brief, raw = _make(_input())
    brief["objective"] = {"constraints": {"latency_slo": {"ttft": 2000, "tpot": 50}}}
    spec_path = tmp_path / "bench.json"
    spec_path.write_bytes(raw)
    brief["measurement_protocol"]["bench_protocol"]["spec_file"]["path"] = str(spec_path)
    brief["process"] = {"read_only_paths": [str(spec_path)]}
    spec = {"input_len_avg": 128, "output_len_avg": 32, "num_requests": 48, "concurrency": 4, "concurrency_range": None}
    config = (
        'ttft_slo=2\ntpot_slo=0.05\nttft_penalty=1\ntpot_penalty=1\n'
        '[ais_bench.command]\nmodels="frozen"\nmode="perf"\nothers="--datasets frozen"\n'
        '[[vllm_pd.target_field]]\nname="MAX_NUM_SEQS_prefill"\nconfig_position="run"\n'
    )
    digest = hashlib.sha256(config.encode()).hexdigest()
    monkeypatch.setattr(
        pd_benchmark_config,
        "prepare_benchmark",
        lambda _: {
            "models": "frozen",
            "others": "--datasets frozen",
            "frozen_concurrency": 4,
            "frozen_request_rate": 0,
        },
    )
    monkeypatch.setattr(pd_evidence, "_is_optix_optimization_trial", lambda *args: True)
    (tmp_path / "pd_verification_budget.frozen.json").write_text(
        json.dumps({"required_repetitions": 2, "aggregation": "median_fitness"}), encoding="utf-8"
    )
    anchors = {
        side: {
            "expected": {
                "params": {"x": side},
                "benchmark_spec": spec,
                "config_sha256": digest,
                "purpose": "verification_" + side,
            }
        }
        for side in ("baseline", "winner")
    }
    modules = {
        name: ModuleType(name)
        for name in ("optix", "optix.optimizer", "optix.optimizer.agentic", "optix.optimizer.agentic.pd_evidence")
    }
    modules["optix.optimizer.agentic.pd_evidence"].verification_anchor = lambda root, side: anchors[side]
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    sides = {}
    for number, side in enumerate(("baseline", "winner"), start=1):
        rows = []
        measurements = []
        for index in range(2):
            performance = {
                "generate_speed": 100 if side == "baseline" else 110,
                "time_to_first_token": 0.2,
                "time_per_output_token": 0.02,
            }
            rows.append(
                {
                    "params": {"x": side},
                    "slo_violated": False,
                    "performance": performance,
                    "metadata": {
                        "launch_plan": {"config_sha256": digest, "config_toml": config},
                        "deployment_proposal": {"purpose": "verification_" + side},
                    },
                }
            )
            measurements.append(
                {"reference": f"results.round-{number}.json#trials[{index}]", "performance": performance}
            )
        (tmp_path / f"results.round-{number}.json").write_text(json.dumps({"trials": rows}), encoding="utf-8")
        (tmp_path / f"context.round-{number}.json").write_text(json.dumps({"benchmark_spec": spec}), encoding="utf-8")
        sides[side] = {"required_repetitions": 2, "measurements": measurements}
    (tmp_path / "pd_search_summary.json").write_text(
        json.dumps({"verification": {"status": "verified", "sides": sides}}), encoding="utf-8"
    )
    result = extract_verified_gain(tmp_path, brief)
    assert pd_evidence.extract_verified_target_positions(tmp_path) == {"MAX_NUM_SEQS_prefill": "run"}
    assert result["delta_pct"] == pytest.approx(10)
    assert result["latency_median_ms"]["baseline"] == {"ttft": 200, "tpot": 20}
    assert result["tuner_verdict"] == "not_assessed"
    sides["winner"]["measurements"][0]["performance"]["generate_speed"] = 999
    (tmp_path / "pd_search_summary.json").write_text(
        json.dumps({"verification": {"status": "verified", "sides": sides}}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="does not match"):
        extract_verified_gain(tmp_path, brief)
