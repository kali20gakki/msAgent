import copy

import pytest

from domain_agents.optix.pd_resources import validate_pd_grant
from tuner.domains.brief import lease_from_resolved
from tests.tuner.test_multi_node_deployment import grant, pd_plan


def test_extra_ports_are_only_given_to_hyperparam():
    plan = pd_plan()
    resolved = {"deployment": plan}
    before = copy.deepcopy(plan)
    normal = lease_from_resolved(resolved, 300, slot="serving")
    optix = lease_from_resolved(resolved, 300, slot="hyperparam")
    assert normal.ports_by_host == {"compute-a": [8100, 8200], "compute-b": [8101]}
    assert optix.ports_by_host == {"compute-a": [8100, 8200, 12345], "compute-b": [8101, 13345]}
    assert plan == before
    lease = grant(plan)
    lease["service_ports"] = optix.ports_by_host
    validate_pd_grant(plan, lease)
    lease["service_ports"]["compute-b"].append(4444)
    with pytest.raises(ValueError, match="resources differ"):
        validate_pd_grant(plan, lease)


def test_unhandled_layout_fails_closed():
    plan = pd_plan()
    plan["nodes"][1]["cards"] = [7, 8]
    plan["nodes"][1]["runtime_device_ids"] = [1, 2]
    with pytest.raises(ValueError, match="single-card"):
        lease_from_resolved({"deployment": plan}, 300, slot="hyperparam")
