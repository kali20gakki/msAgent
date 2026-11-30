import json
from types import SimpleNamespace

import pytest

from tuner.coordinator import Coordinator
from tuner.executors import domain
from tuner.phases import domain_machine as dm
from tuner.phases import model as pm


def test_recovery_preserves_marker_and_reports_cleanup_failure(tmp_path, monkeypatch):
    (tmp_path / "spawn.json").write_text(json.dumps({"pid": 123, "reap_mark": "old"}))
    marker = tmp_path / "tuner-pd-inflight.json"
    marker.write_text('{"round": 1}')
    monkeypatch.setattr(domain, "_pid_alive", lambda pid: False)
    monkeypatch.setattr(domain, "_reap_candidate_pids", lambda: [])
    from domain_agents.common.model_service import manager
    def fail(_):
        raise ValueError("service cleanup failed")
    monkeypatch.setattr(manager, "cleanup_workspace", fail)

    result = domain.recover_interrupted_optix(tmp_path)
    assert not marker.exists()
    assert len(result["markers"]) == 1
    assert json.loads((tmp_path / result["markers"][0]).read_text()) == {"round": 1}
    assert result["cleanup_error"] == "service cleanup failed"


def test_recovery_rejects_running_invocation(tmp_path, monkeypatch):
    (tmp_path / "spawn.json").write_text(json.dumps({"pid": 123, "reap_mark": "old"}))
    marker = tmp_path / "tuner-pd-inflight.json"
    marker.write_text('{}')
    monkeypatch.setattr(domain, "_pid_alive", lambda pid: True)
    with pytest.raises(ValueError, match="still running"):
        domain.recover_interrupted_optix(tmp_path)
    assert marker.exists()


def test_recovery_rejects_marked_descendant(tmp_path, monkeypatch):
    (tmp_path / "spawn.json").write_text(json.dumps({"pid": 123, "reap_mark": "old"}))
    marker = tmp_path / "tuner-pd-inflight.json"
    marker.write_text('{}')
    monkeypatch.setattr(domain, "_pid_alive", lambda pid: pid == 456)
    monkeypatch.setattr(domain, "_reap_candidate_pids", lambda: [456])
    monkeypatch.setattr(domain, "_proc_environ", lambda pid: {domain.ENV_REAP_MARK: "old"})
    with pytest.raises(ValueError, match="still running"):
        domain.recover_interrupted_optix(tmp_path)
    assert marker.exists()


def test_unblock_rearms_only_interrupted_hyperparam(tmp_path, monkeypatch):
    state = {"domain_state": dm.DOMAIN_COLLECT, "slot": "hyperparam", "spawn_attempts": 1}
    row = {"kind": "domain.collect", "params": {"slot": "hyperparam", "spawn_attempt": 1},
           "state": "failed", "metrics": {"human_required": "post_run_cleanup_pending"}}
    events = []
    fake = SimpleNamespace(machine=SimpleNamespace(phase=pm.DOMAIN_HYPERPARAM, round_no=1),
        _read_domain_state=lambda _: state, _domain_task_rows=lambda _: [row],
        _domain_workspace=lambda *_: tmp_path, _write_domain_state=lambda *_: None,
        store=SimpleNamespace(append_event=lambda *args, **kwargs: events.append(args[0])))
    monkeypatch.setattr(domain, "recover_interrupted_optix", lambda _: {"markers": [], "cleanup_error": None})
    Coordinator._reset_parked_domain_round(fake, resume_human_block=True)
    assert state["domain_state"] == dm.DOMAIN_YIELD
    assert state["spawn_attempts"] == 2
    assert events == ["optix_interrupted_cleanup", "domain_round_rearmed"]
