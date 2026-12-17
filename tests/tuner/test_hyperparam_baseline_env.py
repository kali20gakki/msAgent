"""Baseline environment and hardware facts exposed to hyperparam/OptiX."""

import json

from domain_agents.optix.prepare import _baseline_facts
from tuner.domains.brief import build_domain_brief, serving_env_from_resolved
from tuner.executors.domain import _is_serving_env, spawn_env_table
from tuner.phases.handlers import _memory_gb_per_card

_PROFILE_ENV = {
    "HCCL_OP_EXPANSION_MODE": "AIV",
    "HCCL_BUFFSIZE": "512",
    "OMP_NUM_THREADS": "1",
    "OMP_PROC_BIND": "false",
    "TASK_QUEUE_ENABLE": "1",
    "TIKTOKEN_ENCODINGS_BASE": "/models/tiktoken_encodings",
}


def test_serving_env_from_resolved_merges_profile_and_device_env():
    resolved = {
        "environment": {"profiles": {"aisbench_env": {"environment": dict(_PROFILE_ENV)}}},
        "env": {"ASCEND_RT_VISIBLE_DEVICES": "0,1,2,3", "OMP_NUM_THREADS": "2"},
    }
    env = serving_env_from_resolved(resolved)
    assert env["HCCL_OP_EXPANSION_MODE"] == "AIV"
    assert env["HCCL_BUFFSIZE"] == "512"
    assert env["ASCEND_RT_VISIBLE_DEVICES"] == "0,1,2,3"
    # resolved["env"] (device visibility) wins over the profile.
    assert env["OMP_NUM_THREADS"] == "2"
    assert serving_env_from_resolved({}) == {}


def test_brief_exposes_profile_serving_env(tmp_path):
    from test_domain_reference_plugin import RESOLVED_BOTH_AXES, _sources

    resolved = json.loads(json.dumps(RESOLVED_BOTH_AXES))
    resolved["environment"] = {"profiles": {"aisbench_env": {"environment": dict(_PROFILE_ENV)}}}
    resolved["env"] = {"ASCEND_RT_VISIBLE_DEVICES": "4,5,6,7"}
    brief = build_domain_brief(_sources(tmp_path, resolved))
    for section in (
        brief["baseline_reference"]["launch"]["env"],
        brief["baseline_reference"]["effective_config"]["env"],
    ):
        assert section["HCCL_OP_EXPANSION_MODE"] == "AIV"
        assert section["HCCL_BUFFSIZE"] == "512"
        assert section["OMP_NUM_THREADS"] == "1"
        assert section["OMP_PROC_BIND"] == "false"
        assert section["TASK_QUEUE_ENABLE"] == "1"
        assert section["TIKTOKEN_ENCODINGS_BASE"] == "/models/tiktoken_encodings"
        assert section["ASCEND_RT_VISIBLE_DEVICES"] == "4,5,6,7"


def test_single_service_brief_includes_only_frozen_network_bindings(tmp_path):
    from test_domain_reference_plugin import RESOLVED_BOTH_AXES, _sources
    from tuner.domains.brief import baseline_network_env

    path = tmp_path / "baseline/aisbench/perf/deploy-plan.json"
    path.parent.mkdir(parents=True)
    env = {"HCCL_IF_IP": "192.0.2.1", "HCCL_IF_BASE_PORT": "64023", "UNRELATED": "value"}
    instance = {"role": "mixed", "launch": {"env": env}}
    path.write_text(json.dumps({"deployment": {"topology": "colocated", "instances": [instance]}}))
    brief = build_domain_brief(_sources(tmp_path, RESOLVED_BOTH_AXES))
    for section in ("launch", "effective_config"):
        exposed = brief["baseline_reference"][section]["env"]
        assert exposed["HCCL_IF_IP"] == "192.0.2.1"
        assert exposed["HCCL_IF_BASE_PORT"] == "64023"
        assert "UNRELATED" not in exposed
    assert baseline_network_env(tmp_path, {"deployment": {"mechanism": "pd_disaggregated"}}) == {}


def test_spawn_env_table_scrubs_serving_namespace_and_overlays_baseline():
    base = {
        "PATH": "/usr/bin",
        "OMP_NUM_THREADS": "10",
        "OMP_PROC_BIND": "false",
        "HCCL_OP_EXPANSION_MODE": "AIV",
        "HCCL_BUFFSIZE": "1024",
        "TASK_QUEUE_ENABLE": "1",
        "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
        "VLLM_ASCEND_ENABLE_FLASHCOMM1": "1",
        "HCCL_SOCKET_IFNAME": "enp67s0f5",
        "HCCL_IF_IP": "192.168.0.68",
        "HCCL_IF_BASE_PORT": "64023",
        "GLOO_SOCKET_IFNAME": "enp67s0f5",
        "TP_SOCKET_IFNAME": "enp67s0f5",
    }
    overlay = {
        "HCCL_OP_EXPANSION_MODE": "AIV",
        "HCCL_BUFFSIZE": "512",
        "OMP_NUM_THREADS": "1",
        "OMP_PROC_BIND": "false",
        "TASK_QUEUE_ENABLE": "1",
        "TIKTOKEN_ENCODINGS_BASE": "/models/tiktoken_encodings",
    }
    table = spawn_env_table(
        self_stop_s=None, reap_mark="m", component="domain:hyperparam:c0-r1",
        cards=(0, 1), base=base, drop_serving_env=True, serving_env_overlay=overlay,
    )
    assert table["OMP_NUM_THREADS"] == "1"
    assert table["HCCL_BUFFSIZE"] == "512"
    assert table["HCCL_OP_EXPANSION_MODE"] == "AIV"
    assert table["TIKTOKEN_ENCODINGS_BASE"] == "/models/tiktoken_encodings"
    assert "PYTORCH_NPU_ALLOC_CONF" not in table
    assert "VLLM_ASCEND_ENABLE_FLASHCOMM1" not in table
    for key in ("HCCL_SOCKET_IFNAME", "HCCL_IF_IP", "HCCL_IF_BASE_PORT",
                "GLOO_SOCKET_IFNAME", "TP_SOCKET_IFNAME"):
        assert table[key] == base[key]
    assert table["ASCEND_RT_VISIBLE_DEVICES"] == "0,1"
    assert _is_serving_env("VLLM_ASCEND_ANY_NEW_KNOB") is True
    assert _is_serving_env("HCCL_IF_IP") is False
    # Without drop_serving_env the table is unchanged for other slots.
    raw = spawn_env_table(self_stop_s=None, reap_mark="m", component="c", base=base)
    assert raw["OMP_NUM_THREADS"] == "10"
    assert raw["VLLM_ASCEND_ENABLE_FLASHCOMM1"] == "1"


def test_prepare_baseline_facts_include_env_and_memory():
    brief = {
        "baseline_reference": {"launch": {"env": {"HCCL_OP_EXPANSION_MODE": "AIV", "OMP_NUM_THREADS": "1"}}},
        "identity": {"hardware": {"topology": "single_node", "nodes": [
            {"host": "npu", "cards": [0, 1], "memory_gb_per_card": 64.0},
        ]}},
    }
    facts = _baseline_facts(brief)
    assert facts["baseline_env"] == {"HCCL_OP_EXPANSION_MODE": "AIV", "OMP_NUM_THREADS": "1"}
    assert facts["hardware"]["single_card_memory_gb"] == 64.0
    assert facts["hardware"]["topology"] == "single_node"


def test_memory_gb_per_card_reads_health_snapshot():
    devices = [
        {"id": 0, "hbm_total_mb": 65536},
        {"id": 1, "hbm_total_mb": 65536},
        {"id": 2, "hbm_total_mb": None},
    ]
    assert _memory_gb_per_card(devices) == 64.0
    assert _memory_gb_per_card([]) is None
    assert _memory_gb_per_card([{"hbm_total_mb": True}]) is None
