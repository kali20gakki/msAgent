import json
import sys
from types import ModuleType, SimpleNamespace

import pytest

from domain_agents.optix import pd_recovery


def setup_marker(tmp_path):
    (tmp_path / "spawn.json").write_text(json.dumps({"pid": 100}), encoding="utf-8")
    marker = tmp_path / "tuner-pd-inflight.json"
    marker.write_text(json.dumps({"controller_pid": 101}), encoding="utf-8")
    record = [{"pid": 102, "remote_dir": "/tmp/vllm_pd_0", "nodes": [{
        "config": {"ssh_ip": "host", "ssh_port": 22, "ssh_user": "user", "gpu_ids": [0, 1]},
        "ports": [18100, 33000],
    }]}]
    marker.with_name("tuner-pd-resources.json").write_text(json.dumps(record), encoding="utf-8")
    return marker


def test_record_placement_uses_validated_runtime_ports(tmp_path):
    node = SimpleNamespace(ssh_ip="host", model_dump=lambda **kw: {"ssh_ip": "host", "gpu_ids": [0, 1]})
    simulator = SimpleNamespace(_all_nodes=lambda: [node], _remote_dir="/tmp/vllm_pd_0")
    path = tmp_path / "resources.json"
    pd_recovery.record_placement(path, simulator, {("host", 18100), ("host", 33000)})
    record = json.loads(path.read_text(encoding="utf-8"))[0]
    assert record["nodes"][0]["ports"] == [18100, 33000]
    assert record["nodes"][0]["config"]["gpu_ids"] == [0, 1]


def test_recorded_resources_must_match_grant(tmp_path, monkeypatch):
    from domain_agents.optix import pd_baseline, pd_resources

    marker = setup_marker(tmp_path)
    grant = {"nodes": [{"host": "host"}], "service_ports": {"host": [18100, 33000]}}
    deployment = {"name": "deployment"}
    (tmp_path / "handoff_brief.json").write_text(json.dumps({"resource_grant": grant}), encoding="utf-8")
    (tmp_path / "tuner-resource-grant.json").write_text(json.dumps({"grant": grant, "deployment": deployment}),
                                                       encoding="utf-8")
    monkeypatch.setattr(pd_baseline, "load_pd_baseline", lambda brief: deployment)
    monkeypatch.setattr(pd_resources, "pd_nodes_from_plan", lambda *args: [{
        "host": "host", "container": None, "ssh_port": 22, "ssh_user": "user", "runtime_device_ids": [0, 1],
    }])
    records = json.loads((tmp_path / "tuner-pd-resources.json").read_text(encoding="utf-8"))
    pd_recovery.validate_resources(tmp_path, marker, records)
    records[0]["nodes"][0]["ports"].append(9999)
    with pytest.raises(ValueError, match="exceed"):
        pd_recovery.validate_resources(tmp_path, marker, records)


def test_live_controller_keeps_marker(tmp_path, monkeypatch):
    marker = setup_marker(tmp_path)
    monkeypatch.setattr(pd_recovery, "_alive", lambda pid: pid == 101)
    with pytest.raises(ValueError, match="still running"):
        pd_recovery.cleanup(tmp_path, marker, lambda config: pytest.fail("must not stop a live trial"))
    assert marker.exists()


def test_legacy_marker_without_placement_remains_blocked(tmp_path):
    marker = tmp_path / "tuner-pd-inflight.json"
    marker.write_text('{"round": 1}', encoding="utf-8")
    (tmp_path / "spawn.json").write_text('{"pid": 100}', encoding="utf-8")
    with pytest.raises(ValueError, match="resource record is unavailable"):
        pd_recovery.cleanup(tmp_path, marker)
    assert marker.exists()


def test_cleanup_requires_all_checks_before_removing_marker(tmp_path, monkeypatch):
    marker = setup_marker(tmp_path)
    monkeypatch.setattr(pd_recovery, "_alive", lambda pid: False)
    monkeypatch.setattr(pd_recovery, "validate_resources", lambda *args: None)
    calls = []

    class Executor:
        def run(self, command, **kwargs):
            calls.append(command)
            return SimpleNamespace(ok=True, stdout="", stderr="")

        def close(self):
            pass

    state = ModuleType("optix.optimizer.agentic.pd_state")
    state.read_attempts = lambda path: []
    state.finish_interrupted_attempt = lambda record: record
    adapter = ModuleType("optix.optimizer.pd_adapter")
    adapter.verify_saved_shutdown = lambda record: None
    for name in ("optix", "optix.optimizer", "optix.optimizer.agentic"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setitem(sys.modules, state.__name__, state)
    monkeypatch.setitem(sys.modules, adapter.__name__, adapter)
    pd_recovery.cleanup(tmp_path, marker, lambda config: Executor())
    assert not marker.exists()
    assert len(calls) == 3 and "stop_pd_process.sh" in calls[1] and "check_pd_process.sh" in calls[2]
    assert "--gpus 0,1" in calls[1] and "--port 18100,33000" in calls[1]


def test_failed_check_keeps_marker(tmp_path, monkeypatch):
    marker = setup_marker(tmp_path)
    monkeypatch.setattr(pd_recovery, "_alive", lambda pid: False)
    monkeypatch.setattr(pd_recovery, "validate_resources", lambda *args: None)

    class Executor:
        def run(self, command, **kwargs):
            return SimpleNamespace(ok="check_pd_process" not in command, stdout="", stderr="")

        def close(self):
            pass

    with pytest.raises(ValueError, match="unconfirmed"):
        pd_recovery.cleanup(tmp_path, marker, lambda config: Executor())
    assert marker.exists()


def test_invocation_still_alive_keeps_marker(tmp_path, monkeypatch):
    marker = setup_marker(tmp_path)
    monkeypatch.setattr(pd_recovery, "_alive", lambda pid: pid == 100)
    with pytest.raises(ValueError, match="still running"):
        pd_recovery.cleanup(tmp_path, marker, lambda config: pytest.fail("must not stop a live invocation"))
    assert marker.exists()


def test_incomplete_device_visibility_keeps_marker(tmp_path, monkeypatch):
    marker = setup_marker(tmp_path)
    monkeypatch.setattr(pd_recovery, "_alive", lambda pid: False)
    monkeypatch.setattr(pd_recovery, "validate_resources", lambda *args: None)

    class Executor:
        def run(self, command, **kwargs):
            warning = "[WARN] npu-smi parsed 0 cards" if "check_pd_process" in command else ""
            return SimpleNamespace(ok=True, stdout="", stderr=warning)

        def close(self):
            pass

    with pytest.raises(ValueError, match="unconfirmed"):
        pd_recovery.cleanup(tmp_path, marker, lambda config: Executor())
    assert marker.exists()
