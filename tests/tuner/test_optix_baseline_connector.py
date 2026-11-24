import json

import pytest

from domain_agents.optix.pd_guard import baseline_connector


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


@pytest.mark.parametrize("previous", [None, "original-connector"])
@pytest.mark.parametrize("failure", [False, True])
def test_native_launch_inherits_baseline_and_restores_environment(monkeypatch, previous, failure):
    import os
    import sys
    from types import ModuleType
    from domain_agents.optix import pd_guard

    adapter = ModuleType("optix.optimizer.pd_adapter")
    original = lambda simulator: []
    adapter.validate_runtime_placement = original
    optimizer = ModuleType("optix.optimizer")
    optimizer.pd_adapter = adapter
    package = ModuleType("optix")
    package.optimizer = optimizer
    for name, module in (("optix", package), ("optix.optimizer", optimizer),
                         ("optix.optimizer.pd_adapter", adapter)):
        monkeypatch.setitem(sys.modules, name, module)
    if previous is None:
        monkeypatch.delenv("PD_KV_CONNECTOR", raising=False)
    else:
        monkeypatch.setenv("PD_KV_CONNECTOR", previous)
    seen = []
    def launch(*args, **kwargs):
        seen.append(os.environ["PD_KV_CONNECTOR"])
        if failure:
            raise RuntimeError("native launch failed")
        return {"launched": True}
    monkeypatch.setattr(pd_guard.runpy, "run_module", launch)
    binding = {"deployment": plan("custom-connector", "custom-connector"), "grant": {}}
    if failure:
        with pytest.raises(RuntimeError, match="native launch failed"):
            pd_guard.run_guarded(binding, [])
    else:
        assert pd_guard.run_guarded(binding, []) == {"launched": True}
    assert seen == ["custom-connector"]
    assert os.environ.get("PD_KV_CONNECTOR") == previous
    assert adapter.validate_runtime_placement is original
