"""Dynamic OptiX ports retain host/device boundaries and busy-port checks."""
from copy import deepcopy
from types import SimpleNamespace

import pytest

from domain_agents.optix.pd_resources import (
    assign_pd_rpc_ports, check_optix_port_availability, port_allowed,
    validate_optix_ports, validate_pd_grant,
)
from tuner.domains.brief import build_domain_brief
from tuner.domains.handoff import validate_domain_brief
from tests.tuner.test_domain_brief_and_verify import _sources
from tests.tuner.test_multi_node_deployment import pd_plan, grant


def test_only_hyperparam_defaults_to_all_ports_and_passes_schema():
    brief = build_domain_brief(_sources(slot="hyperparam"))
    assert brief["resource_grant"]["port_policy"] == "all"
    assert validate_domain_brief(brief, path="brief") == []
    other = build_domain_brief(_sources(slot="hyperparam"))
    assert "port_policy" not in other["resource_grant"]
    other["resource_grant"]["port_policy"] = "all"
    assert validate_domain_brief(other, path="brief")
    brief["resource_grant"]["port_policy"] = "unknown"
    assert validate_domain_brief(brief, path="brief")


def test_dynamic_ports_cannot_escape_host_or_valid_port_range():
    lease = {"nodes": [{"host": "p", "cards": [0]}],
             "service_ports": {"p": [8100]}, "port_policy": "all"}
    assert port_allowed(lease, "p", 29500)
    assert port_allowed(lease, "p", 1) and port_allowed(lease, "p", 65535)
    for port in (0, 65536, True, "29500"):
        assert not port_allowed(lease, "p", port)
    assert not port_allowed(lease, "other", 29500)
    lease.pop("port_policy")
    assert not port_allowed(lease, "p", 29500)


def test_all_ports_keeps_physical_device_lease():
    plan = pd_plan()
    lease = grant(plan)
    lease["port_policy"] = "all"
    lease["service_ports"] = {host: [1] for host in lease["service_ports"]}
    validate_pd_grant(plan, lease)
    lease["nodes"][0]["cards"] = [7]
    with pytest.raises(ValueError, match="resources differ"):
        validate_pd_grant(plan, lease)


def test_all_ports_can_allocate_rpc_without_extra_config_reservations():
    nodes = [{"role": "prefill", "host": "p", "runtime_device_ids": [0, 1, 2, 3], "ports": [8100]},
             {"role": "decode", "host": "p", "runtime_device_ids": [4, 5, 6, 7], "ports": [8200]}]
    lease = {"nodes": [{"host": "p", "cards": list(range(8))}],
             "service_ports": {"p": [8100, 8200]}, "port_policy": "all"}
    mapped = assign_pd_rpc_ports(nodes, lease)
    assert mapped[0]["rpc_port"] + 4 <= mapped[1]["rpc_port"]
    assert all("rpc_port" not in n for n in nodes)


def test_dynamic_placement_still_rejects_candidate_port_collisions():
    p = SimpleNamespace(ssh_ip="p", gpu_ids=[0], ascend_base_port=20000)
    d = SimpleNamespace(ssh_ip="d", gpu_ids=[0], ascend_base_port=20000)
    sim = SimpleNamespace(config=SimpleNamespace(
        prefill_groups=[SimpleNamespace(nodes=[p], dp_rpc_port=12345)],
        decode_groups=[SimpleNamespace(nodes=[d], dp_rpc_port=13345)],
        proxy=SimpleNamespace(ssh_ip="p", service_port=8200)),
        _prefill_tp_size=1, _prefill_dp_size=1, _decode_tp_size=1, _decode_dp_size=1,
        _calc_process_resources=lambda *args: {"gpu_ids": [0], "port": 8100, "kv_port": 30100, "rpc_port": 29500})
    lease = {"nodes": [{"host": h, "cards": [0]} for h in ("p", "d")],
             "service_ports": {"p": [8200], "d": [8100]}, "port_policy": "all"}
    assert len(validate_optix_ports(sim, lease)) == 11
    sim.config.proxy.service_port = 29500
    with pytest.raises(ValueError, match="collision"):
        validate_optix_ports(sim, lease)
    sim.config.proxy.ssh_ip = "other"
    with pytest.raises(ValueError, match="outside"):
        validate_optix_ports(sim, lease)


def test_busy_dynamic_port_rejected_and_baseline_not_modified(tmp_path, monkeypatch):
    from domain_agents.common.model_service import DeploymentManager
    from domain_agents.common.model_service.plan import validate_plan
    plan = pd_plan()
    before = deepcopy(plan)
    busy = {"value": False}

    def probe(self, candidate):
        validate_plan(candidate)
        return {"nodes": {node["id"]: {"ports": {str(p): (not busy["value"] or p != 29500)
                                                for p in node["ports"]}} for node in candidate["nodes"]}}

    monkeypatch.setattr(DeploymentManager, "probe", probe)
    check_optix_port_availability(plan, {("compute-a", 29500)}, tmp_path)
    busy["value"] = True
    with pytest.raises(ValueError, match="unavailable.*29500"):
        check_optix_port_availability(plan, {("compute-a", 29500)}, tmp_path)
    assert plan == before


def test_all_port_guard_checks_availability_before_optix_can_launch(monkeypatch):
    import sys
    from types import ModuleType
    from domain_agents.optix import pd_guard

    adapter = ModuleType("optix.optimizer.pd_adapter")
    original = lambda simulator: ["placement"]
    adapter.validate_runtime_placement = original
    optimizer = ModuleType("optix.optimizer")
    optimizer.pd_adapter = adapter
    package = ModuleType("optix")
    package.optimizer = optimizer
    for name, module in (("optix", package), ("optix.optimizer", optimizer),
                         ("optix.optimizer.pd_adapter", adapter)):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(pd_guard, "validate_optix_devices", lambda *args: None)
    monkeypatch.setattr(pd_guard, "baseline_connector", lambda *args: "MooncakeConnectorV1")
    monkeypatch.setattr(pd_guard, "validate_optix_ports", lambda *args: {("p", 29500)})
    calls = []

    def busy(deployment, used, directory):
        calls.append(used)
        raise ValueError("ports unavailable")

    monkeypatch.setattr(pd_guard, "check_optix_port_availability", busy)
    monkeypatch.setattr(pd_guard.runpy, "run_module", lambda *args, **kwargs: adapter.validate_runtime_placement(None))
    with pytest.raises(ValueError, match="unavailable"):
        pd_guard.run_guarded({"grant": {"port_policy": "all"}, "deployment": {}}, [])
    assert calls == [{("p", 29500)}]
    assert adapter.validate_runtime_placement is original
