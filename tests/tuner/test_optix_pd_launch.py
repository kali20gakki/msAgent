from types import SimpleNamespace

import pytest

from domain_agents.optix.pd_launch import validate_optix_compute_launches, validate_rendered_compute_script
from tests.tuner.test_multi_node_deployment import pd_plan


def test_rendered_launch_checks_static_flags_and_environment():
    service = {
        "argv": [
            "vllm",
            "serve",
            "/model",
            "--port",
            "8000",
            "--max-num-seqs",
            "16",
            "--kv-transfer-config",
            '{"kv_role":"kv_producer","kv_port":9000}',
        ],
        "env": {"HCCL_IF_IP": "10.0.0.1"},
    }
    script = """#!/bin/bash
export HCCL_IF_IP=10.0.0.1
ASCEND_RT_VISIBLE_DEVICES=0 vllm serve /model \\
  --port 8000 --max-num-seqs 32 \\
  --kv-transfer-config '{"kv_port": 9000, "kv_role": "kv_producer"}'
"""
    validate_rendered_compute_script(script, service)
    with pytest.raises(ValueError, match="static flag"):
        validate_rendered_compute_script(script.replace("--port 8000", "--port 8001"), service)
    with pytest.raises(ValueError, match="environment differs"):
        validate_rendered_compute_script(script.replace("10.0.0.1", "10.0.0.2"), service)
    with pytest.raises(ValueError, match="flags differ"):
        validate_rendered_compute_script(script.replace("--port 8000", "--port 8000 --extra 1"), service)


def test_compute_renderer_runs_without_remote_io_and_restores_others():
    plan = pd_plan()
    p = SimpleNamespace(ssh_ip="compute-a", gpu_ids=[0])
    d = SimpleNamespace(ssh_ip="compute-b", gpu_ids=[1])
    config = SimpleNamespace(prefill_groups=[SimpleNamespace(nodes=[p])], decode_groups=[SimpleNamespace(nodes=[d])])
    sim = SimpleNamespace(
        config=config,
        vllm_others="--original",
        _prefill_tp_size=1,
        _prefill_dp_size=1,
        _decode_tp_size=1,
        _decode_dp_size=1,
    )
    sim._calc_process_resources = lambda role, node, rank: {
        "gpu_ids": node.gpu_ids,
        "port": 8100 if role == "P" else 8101,
        "kv_port": 9000,
        "rpc_port": 9001,
    }
    sim._build_run_shell = (
        lambda role, node, **kwargs: (
            "ASCEND_RT_VISIBLE_DEVICES=0 vllm serve /models/model --port " + str(kwargs["port"])
        )
        if sim.vllm_others == ""
        else "incorrect state"
    )
    validate_optix_compute_launches(sim, plan)
    assert sim.vllm_others == "--original"
    plan["services"][0]["argv"] += ["--dtype", "float16"]
    with pytest.raises(ValueError, match="flags differ"):
        validate_optix_compute_launches(sim, plan)
    assert sim.vllm_others == "--original"
