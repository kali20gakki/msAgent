"""PD adapter must bind OptiX transport ports to the declared resource lease."""
from pathlib import Path
import sys

import pytest


from domain_agents.optix.pd_resources import assign_pd_rpc_ports


def inputs():
    nodes = [
        {"role": "prefill", "host": "host", "runtime_device_ids": [0, 1, 2, 3],
         "ports": [18100, *range(24100, 24104), *range(33000, 33004)]},
        {"role": "decode", "host": "host", "runtime_device_ids": [4, 5, 6, 7],
         "ports": [18200, *range(24200, 24204), *range(33100, 33104)]},
        {"role": "proxy", "host": "host", "runtime_device_ids": [], "ports": [18000]},
    ]
    ports = [p for n in nodes for p in n["ports"]]
    return nodes, {"service_ports": {"host": ports + [12345, 13345, *range(34300, 34304), *range(34400, 34404)]}}


def test_same_host_tp4_allocates_disjoint_rpc_blocks_without_mutating_baseline():
    nodes, grant = inputs()
    mapped = assign_pd_rpc_ports(nodes, grant)
    assert [n.get("rpc_port") for n in mapped] == [34300, 34400, None]
    assert all("rpc_port" not in n for n in nodes)
    assert [n["ports"] for n in mapped] == [n["ports"] for n in nodes]


def test_original_nineteen_port_lease_fails_early_with_missing_coordinator():
    nodes, grant = inputs()
    grant["service_ports"]["host"] = [p for n in nodes for p in n["ports"]]
    with pytest.raises(ValueError, match="coordinator port host:12345"):
        assign_pd_rpc_ports(nodes, grant)


def test_fragmented_ports_cannot_substitute_for_device_wide_rpc_block():
    nodes, grant = inputs()
    grant["service_ports"]["host"].remove(34302)
    grant["service_ports"]["host"].remove(34402)
    with pytest.raises(ValueError, match="reserved 4-port RPC block"):
        assign_pd_rpc_ports(nodes, grant)
