"""Stopping a shared model service must confirm the whole process group."""
import errno
import json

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


# ---------------------------------------------------------------- AISBench 登记的崩溃兜底


def _aisbench_task(workspace, task_id, *, released=False):
    entry = workspace / "a" / task_id
    entry.mkdir(parents=True)
    name = "service.released.json" if released else "service.json"
    (entry / name).write_text(json.dumps({"ownership": "owned", "service_id": "svc-" + task_id}), encoding="utf-8")
    return entry


def test_cleanup_lists_only_unreleased_owned_aisbench_tasks(tmp_path):
    from domain_agents.common.model_service.manager import aisbench_deployed_tasks

    _aisbench_task(tmp_path, "d-o0")
    _aisbench_task(tmp_path, "d-c3", released=True)
    external = tmp_path / "a" / "x"
    external.mkdir(parents=True)
    (external / "service.json").write_text(json.dumps({"ownership": "external"}), encoding="utf-8")
    assert aisbench_deployed_tasks(tmp_path) == ["d-o0"]


def test_cleanup_stops_aisbench_services_by_marker_and_marks_released(tmp_path, monkeypatch):
    """AISBench 起的服不在 model-service registry 里：兜底按 BENCH_TASK_ID 收队。"""
    from domain_agents.common.model_service import manager, marked_process

    stopped = []
    monkeypatch.setattr(marked_process, "stop_marked_groups", lambda task_id: stopped.append(task_id))
    _aisbench_task(tmp_path, "d-o0")
    result = manager.cleanup_workspace(tmp_path)
    assert stopped == ["d-o0"], "每个未释放的 owned 任务都要按标记收一次"
    assert result == {"stopped": True, "aisbench_tasks": ["d-o0"]}
    assert not (tmp_path / "a" / "d-o0" / "service.json").exists()
    assert (tmp_path / "a" / "d-o0" / "service.released.json").is_file(), "兜底后要标记已释放，否则下次 cleanup 还会扫它"
    assert manager.aisbench_deployed_tasks(tmp_path) == [], "幂等：第二次 cleanup 不再当活服务"


def test_cleanup_without_any_registry_is_a_noop(tmp_path):
    from domain_agents.common.model_service.manager import cleanup_workspace

    assert cleanup_workspace(tmp_path) == {"stopped": True, "aisbench_tasks": []}


def test_cleanup_still_stops_model_service_registry_alongside_aisbench(tmp_path, monkeypatch):
    """两条登记并存时都收：一个死登记不能挡住另一个活服务。"""
    from domain_agents.common.model_service import manager

    calls = []

    class _Registry:
        def __init__(self, registry):
            self.registry = registry

        def stop(self):
            calls.append(str(self.registry))

    monkeypatch.setattr(manager, "DeploymentManager", _Registry)
    _aisbench_task(tmp_path, "d-o0")
    (tmp_path / "evidence" / "model-service").mkdir(parents=True)
    manager.cleanup_workspace(tmp_path)
    assert calls == [str(tmp_path / "evidence" / "model-service")]


@pytest.mark.parametrize('released', [True, False])
def test_cleanup_pd_uses_owning_runtime_and_accepts_release(tmp_path, monkeypatch, released):
    from domain_agents.common.model_service import manager, marked_process
    from tuner.resources import aisbench_release

    entry = _aisbench_task(tmp_path, 'k-dual')
    service = {'ownership': 'owned', 'service_id': 'svc-k-dual', 'containers': {'p': {}, 'd': {}}}
    (entry / 'service.json').write_text(json.dumps(service), encoding='utf-8')
    if released:
        (entry / 'state.json').write_text(json.dumps({
            'task_id': entry.name, 'service_id': service['service_id'], 'state': 'RELEASED',
        }), encoding='utf-8')
    calls = []
    monkeypatch.setattr(aisbench_release, 'stop', lambda *args: calls.append(args))
    monkeypatch.setattr(marked_process, 'stop_marked_groups', lambda _: pytest.fail('PD requires its remote runtime'))
    manager.cleanup_workspace(tmp_path)
    assert calls == ([] if released else [(entry, service, 180.0)])
    assert (entry / 'service.json').exists()


def test_cleanup_pd_runtime_unavailable_does_not_claim_release(tmp_path, monkeypatch):
    from domain_agents.common.model_service import manager
    from tuner.resources import aisbench_release

    entry = _aisbench_task(tmp_path, 'k-dual')
    service = {'ownership': 'owned', 'service_id': 'svc-k-dual', 'containers': {'p': {}, 'd': {}}}
    (entry / 'service.json').write_text(json.dumps(service), encoding='utf-8')

    def offline(*_):
        raise OSError('AISBench runtime unavailable')

    monkeypatch.setattr(aisbench_release, 'stop', offline)
    with pytest.raises(ValueError, match='AISBench runtime unavailable'):
        manager.cleanup_workspace(tmp_path)
    assert manager.aisbench_deployed_tasks(tmp_path) == [entry.name]
