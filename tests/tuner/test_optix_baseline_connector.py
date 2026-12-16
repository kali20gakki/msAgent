import json

import pytest

from domain_agents.optix.settings import baseline_connector


def plan(p="MooncakeConnectorV1", d="MooncakeConnectorV1", escaped=False):
    services = []
    for role, value in (("prefill", p), ("decode", d)):
        raw = json.dumps({"kv_connector": value})
        if escaped:
            raw = raw.replace('"', '\\"')
        services.append({"role": role, "argv": ["vllm", "serve", "model", "--kv-transfer-config", raw]})
    services.append({"role": "router", "argv": ["proxy"]})
    return {"services": services}


@pytest.mark.parametrize("escaped", [False, True])
def test_frozen_connector_handles_resolved_recipes(escaped):
    assert baseline_connector(plan(escaped=escaped)) == "MooncakeConnectorV1"
    assert baseline_connector(plan("MooncakeLayerwiseConnector", "MooncakeLayerwiseConnector", escaped)) == "MooncakeLayerwiseConnector"


def test_mismatch_and_missing_configuration_are_rejected():
    with pytest.raises(ValueError, match="same KV connector"):
        baseline_connector(plan(d="MooncakeLayerwiseConnector"))
    value = plan()
    value["services"][0]["argv"] = ["vllm", "serve", "model"]
    with pytest.raises(ValueError, match="lacks KV transfer"):
        baseline_connector(value)


def test_connector_accepts_equals_form():
    deployment = plan()
    for service in deployment["services"][:2]:
        service["argv"][-2:] = ["--kv-transfer-config=" + service["argv"][-1]]
    assert baseline_connector(deployment) == "MooncakeConnectorV1"
