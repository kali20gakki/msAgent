"""Stopping a shared model service must confirm the whole process group."""
import errno

import pytest

from domain_agents.common.model_service import worker
from domain_agents.common.model_service.manager import DeploymentManager


@pytest.mark.parametrize("error, expected", [
    (None, "unknown"),
    (ProcessLookupError(errno.ESRCH, "gone"), "stopped"),
    (PermissionError(errno.EPERM, "denied"), "unknown"),
    (OSError(errno.EIO, "probe failed"), "unknown"),
])
def test_unknown_stop_requires_group_to_be_absent(tmp_path, monkeypatch, error, expected):
    calls = []
    def killpg(pgid, sig):
        calls.append((pgid, sig))
        if error:
            raise error
    monkeypatch.setattr(worker.os, "killpg", killpg, raising=False)
    state = {"state": "unknown", "pid": 101, "pgid": 101}
    assert worker._normalize_stop(tmp_path, state)["state"] == expected
    assert calls == [(101, 0)]


def test_no_group_identity_never_confirms_stop(tmp_path, monkeypatch):
    def unexpected(*args):
        raise AssertionError("must not probe an invalid process group")
    monkeypatch.setattr(worker.os, "killpg", unexpected, raising=False)
    assert worker._normalize_stop(tmp_path, {"state": "unknown", "pid": 101})["state"] == "unknown"
    assert worker._normalize_stop(tmp_path, {"state": "running", "pgid": 101})["state"] == "running"


def test_stop_request_outlasts_grace_and_force_kill(tmp_path):
    calls = []
    manager = DeploymentManager(tmp_path, transport=lambda node, request: calls.append(request))
    node = {"id": "n", "cards": [1], "runtime_device_ids": [1], "workspace": "/tmp"}
    service = {"id": "s", "node": "n", "cards": [1], "argv": ["vllm"], "readiness": {"kind": "http"}}
    state = {"deployment": {"nodes": [node]}, "session_id": "sid", "deadline_epoch": 100}
    manager._request(state, service, "start")
    manager._request(state, service, "stop")
    assert calls[0]["spec"]["stop_grace"] == 30
    assert calls[1]["timeout"] >= calls[0]["spec"]["stop_grace"] + 5
