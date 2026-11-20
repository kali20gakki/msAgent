import copy

import pytest

from domain_agents.optix.pd_delta import measured_throughput_effect, pd_parameter_delta
from tests.tuner.test_multi_node_deployment import pd_plan


def test_reports_only_changed_pd_parameters():
    base = pd_plan()
    winner = copy.deepcopy(base)
    winner["services"][0]["argv"] += ["--max-num-seqs", "16"]
    winner["services"][1]["argv"] += ["--max-num-seqs", "32"]
    assert pd_parameter_delta(base, winner) == {
        "prefill": {"role": "prefill", "serving_flags": {"max-num-seqs": "16"}, "env": {}},
        "decode": {"role": "decode", "serving_flags": {"max-num-seqs": "32"}, "env": {}},
    }


def test_rejects_network_or_topology_changes():
    base = pd_plan()
    winner = copy.deepcopy(base)
    winner["services"][0]["argv"][-1] = "8102"
    with pytest.raises(ValueError, match="identity or connection"):
        pd_parameter_delta(base, winner)
    winner = copy.deepcopy(base)
    winner["nodes"][0]["workspace"] = "/work/another/dir"
    with pytest.raises(ValueError, match="topology"):
        pd_parameter_delta(base, winner)


def test_effect_requires_same_workload_and_real_positive_measurements():
    base = {"benchmark_spec": {"requests": 48}, "output_tokens_per_second": 100}
    winner = {"benchmark_spec": {"requests": 48}, "output_tokens_per_second": 110}
    assert measured_throughput_effect(base, winner)["delta_pct"] == pytest.approx(10)
    winner["benchmark_spec"] = {"requests": 10}
    with pytest.raises(ValueError, match="benchmark"):
        measured_throughput_effect(base, winner)
