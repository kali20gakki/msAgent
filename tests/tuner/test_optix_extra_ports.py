from types import SimpleNamespace

import pytest

from domain_agents.common.model_service.plan import resources, validate_plan
from domain_agents.optix.pd_resources import validate_optix_devices, validate_optix_ports, validate_pd_grant
from tuner.domains.brief import lease_from_resolved
from tests.tuner.test_multi_node_deployment import pd_plan


def test_multicard_pd_preserves_granted_cards_and_ports():
    plan = pd_plan()
    plan["nodes"][0]["cards"] = [4, 5]
    plan["nodes"][0]["runtime_device_ids"] = [0, 1]
    plan["nodes"][1]["cards"] = [6, 7]
    plan["nodes"][1]["runtime_device_ids"] = [2, 3]
    plan["nodes"][0]["ports"] += [12345, 20000, 20001, 30100, 29500]
    plan["nodes"][1]["ports"] += [13345, 20000, 20001, 30101, 29501]
    validated = validate_plan(plan)
    nodes, ports = resources(validated)
    grant = lease_from_resolved({"deployment": plan}, 300)
    assert list(grant.nodes) == nodes
    assert grant.ports_by_host == ports
    resource_grant = {"nodes": nodes, "service_ports": ports, "lease_window_s": 300}
    validate_pd_grant(validated, resource_grant)

    p = SimpleNamespace(ssh_ip="compute-a", docker_container_id="a" * 64, gpu_ids=[0, 1], ascend_base_port=20000)
    d = SimpleNamespace(ssh_ip="compute-b", docker_container_id="b" * 64, gpu_ids=[2, 3], ascend_base_port=20000)
    simulator = SimpleNamespace(
        config=SimpleNamespace(
            prefill_groups=[SimpleNamespace(nodes=[p], dp_rpc_port=12345)],
            decode_groups=[SimpleNamespace(nodes=[d], dp_rpc_port=13345)],
            proxy=SimpleNamespace(ssh_ip="compute-a", service_port=8200),
        ),
        _prefill_tp_size=2,
        _prefill_dp_size=1,
        _decode_tp_size=2,
        _decode_dp_size=1,
        _calc_process_resources=lambda role, node, rank: {
            "gpu_ids": node.gpu_ids,
            "port": 8100 if role == "P" else 8101,
            "kv_port": 30100 if role == "P" else 30101,
            "rpc_port": 29500 if role == "P" else 29501,
        },
    )
    assert len(validate_optix_devices(simulator, validated)) == 4
    assert len(validate_optix_ports(simulator, resource_grant)) == 13
    resource_grant["service_ports"]["compute-b"].remove(13345)
    with pytest.raises(ValueError, match="compute-b:13345.*outside"):
        validate_optix_ports(simulator, resource_grant)
