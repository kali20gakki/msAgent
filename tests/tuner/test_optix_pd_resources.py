import pytest
from types import SimpleNamespace

from domain_agents.optix.pd_resources import (
    pd_nodes_from_plan,
    validate_optix_devices,
    validate_optix_model_identity,
    validate_optix_ports,
    validate_optix_service_endpoints,
)
from tests.tuner.test_multi_node_deployment import grant, pd_plan


def test_pd_nodes_preserve_runtime_device_mapping_and_roles():
    plan = pd_plan()
    plan["nodes"][1]["ssh"] = {"destination": "user@compute-b"}
    nodes = pd_nodes_from_plan(plan, grant(plan))
    assert [(node["role"], node["runtime_device_ids"]) for node in nodes] == [
        ("prefill", [0]),
        ("decode", [1]),
        ("proxy", []),
    ]


def test_pd_nodes_refuse_unleased_port():
    plan = pd_plan()
    plan["nodes"][1]["ssh"] = {"destination": "user@compute-b"}
    lease = grant(plan)
    lease["service_ports"]["compute-a"] = [8100]
    with pytest.raises(ValueError, match="resources differ"):
        pd_nodes_from_plan(plan, lease)


def test_pd_nodes_require_unambiguous_ssh_identity():
    plan = pd_plan()
    with pytest.raises(ValueError, match="explicit user@host"):
        pd_nodes_from_plan(plan, grant(plan))


def test_optix_checks_all_actual_transport_ports_against_lease():
    p = SimpleNamespace(ssh_ip="p", gpu_ids=[0], ascend_base_port=20000)
    d = SimpleNamespace(ssh_ip="d", gpu_ids=[0], ascend_base_port=20000)
    sim = SimpleNamespace(
        config=SimpleNamespace(
            prefill_groups=[SimpleNamespace(nodes=[p], dp_rpc_port=12001)],
            decode_groups=[SimpleNamespace(nodes=[d], dp_rpc_port=12002)],
            proxy=SimpleNamespace(ssh_ip="p", service_port=8200),
        ),
        _prefill_tp_size=1,
        _prefill_dp_size=1,
        _decode_tp_size=1,
        _decode_dp_size=1,
        _calc_process_resources=lambda role, node, rank: {
            "gpu_ids": [0],
            "port": 8100,
            "kv_port": 30100,
            "rpc_port": 29500,
        },
    )
    lease = {"service_ports": {"p": [12001, 20000, 8100, 30100, 29500, 8200], "d": [12002, 20000, 8100, 30100, 29500]}}
    assert len(validate_optix_ports(sim, lease)) == 11
    lease["service_ports"]["p"].remove(30100)
    with pytest.raises(ValueError, match="outside the Tuner lease"):
        validate_optix_ports(sim, lease)


def test_existing_tuner_pd_example_does_not_reserve_transport_ports():
    plan = pd_plan()
    p = SimpleNamespace(ssh_ip="compute-a", gpu_ids=[0], ascend_base_port=20000)
    d = SimpleNamespace(ssh_ip="compute-b", gpu_ids=[1], ascend_base_port=20000)
    sim = SimpleNamespace(
        config=SimpleNamespace(
            prefill_groups=[SimpleNamespace(nodes=[p], dp_rpc_port=12345)],
            decode_groups=[SimpleNamespace(nodes=[d], dp_rpc_port=12345)],
            proxy=SimpleNamespace(ssh_ip="compute-a", service_port=8200),
        ),
        _prefill_tp_size=1,
        _prefill_dp_size=1,
        _decode_tp_size=1,
        _decode_dp_size=1,
        _calc_process_resources=lambda role, node, rank: {
            "gpu_ids": node.gpu_ids,
            "port": 8100,
            "kv_port": 30100,
            "rpc_port": 29500,
        },
    )
    with pytest.raises(ValueError, match="outside the Tuner lease"):
        validate_optix_ports(sim, grant(plan))


def test_device_bindings_use_runtime_ids_and_container_identity():
    plan = pd_plan()
    p = SimpleNamespace(ssh_ip="compute-a", docker_container_id="a" * 64, gpu_ids=[0])
    d = SimpleNamespace(ssh_ip="compute-b", docker_container_id="b" * 64, gpu_ids=[1])
    sim = SimpleNamespace(
        config=SimpleNamespace(prefill_groups=[SimpleNamespace(nodes=[p])], decode_groups=[SimpleNamespace(nodes=[d])])
    )
    assert len(validate_optix_devices(sim, plan)) == 2
    d.gpu_ids = [7]
    with pytest.raises(ValueError, match="runtime devices differ"):
        validate_optix_devices(sim, plan)


def test_actual_service_endpoints_cannot_swap_roles_or_ssh_identity():
    plan = pd_plan()
    plan["nodes"][1]["ssh"] = {"destination": "user@compute-b"}

    def actual(role, host, cid, port, devices):
        return {
            "role": role,
            "port": port,
            "devices": devices,
            "node_config": {"ssh_ip": host, "ssh_user": "user", "ssh_port": 22, "docker_container_id": cid * 64},
        }

    planned = [
        actual("prefill", "compute-a", "a", 8100, [0]),
        actual("decode", "compute-b", "b", 8101, [1]),
        actual("proxy", "compute-a", "a", 8200, []),
    ]
    assert len(validate_optix_service_endpoints(planned, plan, grant(plan))) == 3
    planned[0]["port"] = 8200
    with pytest.raises(ValueError, match="differ from frozen"):
        validate_optix_service_endpoints(planned, plan, grant(plan))
    planned[0]["port"] = 8100
    planned[0]["node_config"]["ssh_user"] = "other"
    with pytest.raises(ValueError, match="differ from frozen"):
        validate_optix_service_endpoints(planned, plan, grant(plan))


def test_optix_model_identity_must_match_both_tuner_services():
    plan = pd_plan()
    sim = SimpleNamespace(model_path="/models/model", served_model_name="model")
    validate_optix_model_identity(sim, plan)
    sim.served_model_name = "other"
    with pytest.raises(ValueError, match="served model name"):
        validate_optix_model_identity(sim, plan)
    sim.served_model_name = "model"
    plan["services"][1]["argv"][2] = "/different/model"
    with pytest.raises(ValueError, match="model path"):
        validate_optix_model_identity(sim, plan)
