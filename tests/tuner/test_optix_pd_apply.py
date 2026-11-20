import copy

import pytest

from domain_agents.optix.pd_apply import apply_pd_parameter_delta
from tests.tuner.test_multi_node_deployment import pd_plan


def _baseline():
    plan = pd_plan()
    for service in plan["services"][:2]:
        service["argv"] += ["--max-num-seqs", "16", "--max-num-batched-tokens", "4096"]
    return plan


def test_role_changes_preserve_frozen_deployment_and_baseline():
    baseline = _baseline()
    original = copy.deepcopy(baseline)
    delta = {
        "MAX_NUM_SEQS_prefill": {"baseline": 16, "winner": 32},
        "MAX_NUM_BATCHED_TOKENS_decode": {"baseline": 4096, "winner": 8192},
    }
    candidate = apply_pd_parameter_delta(baseline, delta, {}, {key: "run" for key in delta})
    assert baseline == original
    assert candidate["services"][0]["argv"][-3] == "32"
    assert candidate["services"][1]["argv"][-1] == "8192"
    assert candidate["services"][2] == original["services"][2]
    assert candidate["nodes"] == original["nodes"]


@pytest.mark.parametrize(
    ("name", "values", "positions", "constraints"),
    [
        ("MAX_NUM_SEQS_prefill", {"baseline": 8, "winner": 32}, {"MAX_NUM_SEQS_prefill": "run"}, {}),
        ("MAX_NUM_SEQS_prefill", {"baseline": 16, "winner": 32}, {"MAX_NUM_SEQS_prefill": "env"}, {}),
        ("MAX_NUM_SEQS_prefill", {"baseline": 16, "winner": 32}, {}, {}),
        (
            "MAX_NUM_SEQS_prefill",
            {"baseline": 16, "winner": 32},
            {"MAX_NUM_SEQS_prefill": "run"},
            {"forbidden_changes": ["max-num-seqs"]},
        ),
        ("MAX_NUM_SEQS_prefill", {"baseline": 16, "winner": 1.5}, {"MAX_NUM_SEQS_prefill": "run"}, {}),
        (
            "GPU_MEMORY_UTILIZATION_prefill",
            {"baseline": 0.8, "winner": 0.9},
            {"GPU_MEMORY_UTILIZATION_prefill": "env"},
            {},
        ),
        ("TENSOR_PARALLEL_SIZE_prefill", {"baseline": 1, "winner": 2}, {"TENSOR_PARALLEL_SIZE_prefill": "run"}, {}),
    ],
)
def test_unmapped_or_ambiguous_changes_are_rejected(name, values, positions, constraints):
    with pytest.raises(ValueError):
        apply_pd_parameter_delta(_baseline(), {name: values}, constraints, positions)
