import sys
from types import ModuleType, SimpleNamespace

import pytest

from domain_agents.optix import pd_guard


def test_guard_checks_actual_simulator_before_return_and_restores(monkeypatch):
    monkeypatch.setattr(pd_guard, "baseline_connector", lambda _: "MooncakeConnectorV1")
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
    sim = SimpleNamespace()
    monkeypatch.setattr(pd_guard.runpy, "run_module", lambda *args, **kwargs: adapter.validate_runtime_placement(sim))
    grant = {"service_ports": {"host": [8000]}}
    assert pd_guard.run_guarded({"grant": grant, "deployment": {}}, ["-e", "vllm_pd"]) == ["original placement"]
    assert seen == [(sim, grant)]
    assert adapter.validate_runtime_placement is original


def test_guard_failure_prevents_placement_return(monkeypatch):
    monkeypatch.setattr(pd_guard, "baseline_connector", lambda _: "MooncakeConnectorV1")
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


def test_cleanup_entry_keeps_marker_when_recovery_fails(tmp_path, monkeypatch):
    marker = tmp_path / "tuner-pd-inflight.json"
    marker.write_text("{}", encoding="utf-8")
    (tmp_path / "tuner-pd-resources.json").write_text("[]", encoding="utf-8")
    monkeypatch.setenv("OPTIX_PYTHON", "python")
    monkeypatch.setattr(pd_guard.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(
        returncode=1, stderr="cleanup failed"))
    with pytest.raises(ValueError, match="cleanup remains unconfirmed"):
        pd_guard.require_native_pd_cleanup(tmp_path)
    assert marker.exists()
