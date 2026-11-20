import sys
from types import ModuleType, SimpleNamespace

import pytest

from domain_agents.optix import pd_guard


def test_guard_checks_actual_simulator_before_return_and_restores(monkeypatch):
    adapter = ModuleType("optix.optimizer.pd_adapter")

    def original(simulator):
        return ["original placement"]

    adapter.validate_runtime_placement = original
    optimizer = ModuleType("optix.optimizer")
    optimizer.pd_adapter = adapter
    optix = ModuleType("optix")
    optix.optimizer = optimizer
    monkeypatch.setitem(sys.modules, "optix", optix)
    monkeypatch.setitem(sys.modules, "optix.optimizer", optimizer)
    monkeypatch.setitem(sys.modules, "optix.optimizer.pd_adapter", adapter)
    seen = []
    monkeypatch.setattr(pd_guard, "validate_optix_ports", lambda simulator, grant: seen.append((simulator, grant)))
    monkeypatch.setattr(pd_guard, "validate_optix_devices", lambda simulator, deployment: None)
    monkeypatch.setattr(pd_guard, "validate_optix_service_endpoints", lambda *args: None)
    monkeypatch.setattr(pd_guard, "validate_optix_model_identity", lambda *args: None)
    monkeypatch.setattr(pd_guard, "validate_optix_compute_launches", lambda *args: None)
    sim = SimpleNamespace()
    monkeypatch.setattr(pd_guard.runpy, "run_module", lambda *args, **kwargs: adapter.validate_runtime_placement(sim))
    grant = {"service_ports": {"host": [8000]}}
    assert pd_guard.run_guarded({"grant": grant, "deployment": {}}, ["-e", "vllm_pd"]) == ["original placement"]
    assert seen == [(sim, grant)]
    assert adapter.validate_runtime_placement is original


def test_guard_failure_prevents_placement_return(monkeypatch):
    adapter = ModuleType("optix.optimizer.pd_adapter")

    def original(simulator):
        return ["original placement"]

    adapter.validate_runtime_placement = original
    optimizer = ModuleType("optix.optimizer")
    optimizer.pd_adapter = adapter
    optix = ModuleType("optix")
    optix.optimizer = optimizer
    monkeypatch.setitem(sys.modules, "optix", optix)
    monkeypatch.setitem(sys.modules, "optix.optimizer", optimizer)
    monkeypatch.setitem(sys.modules, "optix.optimizer.pd_adapter", adapter)

    def reject(*args):
        raise ValueError("outside lease")

    monkeypatch.setattr(pd_guard, "validate_optix_ports", reject)
    monkeypatch.setattr(pd_guard, "validate_optix_devices", lambda simulator, deployment: None)
    monkeypatch.setattr(pd_guard, "validate_optix_service_endpoints", lambda *args: None)
    monkeypatch.setattr(pd_guard, "validate_optix_model_identity", lambda *args: None)
    monkeypatch.setattr(pd_guard, "validate_optix_compute_launches", lambda *args: None)
    monkeypatch.setattr(pd_guard.runpy, "run_module", lambda *args, **kwargs: adapter.validate_runtime_placement(None))
    with pytest.raises(ValueError, match="outside lease"):
        pd_guard.run_guarded({"grant": {}, "deployment": {}}, [])
    assert adapter.validate_runtime_placement is original


def test_guard_rejects_changed_grant_file(tmp_path, monkeypatch):
    grant = tmp_path / "grant.json"
    grant.write_text('{}', encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["pd_guard", "--grant", str(grant), "--grant-sha256", "0" * 64, "-e"])
    with pytest.raises(ValueError, match="grant changed"):
        pd_guard.main()
