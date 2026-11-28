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


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


def _deployment(workspace, root, task='d-o0', *, snapshot=False, report=True, sequence='01'):
    from domain_agents.common.model_service.aisbench_cleanup import DISPATCH

    runtime = root / task
    service = {'schema_version': '1.0', 'ownership': 'owned', 'task_id': task,
               'service_id': 'svc-' + task, 'containers': {'control/model': {'container_id': 'a' * 64}}}
    _write(runtime / 'service.json', service)
    folder = workspace / DISPATCH / sequence
    _write(folder / 'top_input.json', {
        'task': {'id': task, 'action': 'deploy_and_eval', 'control_node': 'control'},
        'nodes': {'control': {'host': 'local', 'allowed_root': str(root),
                              'container': {'id': 'a' * 64, 'self': True}}},
    })
    _write(folder / 'aisbench-task.json', {'top_input': str(folder / 'top_input.json')})
    if report:
        _write(folder / 'aisbench-report.json', {'task_id': task, 'service': {
            'service_id': service['service_id'], 'service_json': str(runtime / 'service.json')}})
    if snapshot:
        _write(workspace / 'evidence/model-service/service.json', service)
    return runtime, service


@pytest.mark.parametrize('snapshot', [False, True])
def test_kernel_cleanup_releases_only_the_dispatch_owned_service(tmp_path, monkeypatch, snapshot):
    from domain_agents.common.model_service import manager
    from tuner.kernel_stop import stop_workspace_services
    from tuner.resources import aisbench_release

    kernel = tmp_path / 'kernel/c0-r1'
    runtime, service = _deployment(kernel, tmp_path / 'a', snapshot=snapshot)
    other, _ = _deployment(tmp_path / 'kernel/c0-r2', tmp_path / 'a', 'other')
    stopped = []
    monkeypatch.setattr(aisbench_release, 'stop_owned', lambda *args: stopped.append(args))
    monkeypatch.setattr(manager.DeploymentManager, 'stop', lambda _: pytest.fail('AISBench is not a legacy service'))
    assert stop_workspace_services(kernel, tmp_path) == {'stopped': True}
    assert stopped == [(runtime, service)]
    assert runtime.joinpath('service.json').is_file()  # profiling and later evidence still refer to it
    assert other.joinpath('service.json').is_file()
    if snapshot:
        assert json.loads((kernel / 'evidence/model-service/service.json').read_text()) == service


@pytest.mark.parametrize('action', ['release_only', 'eval_only'])
def test_relative_non_deployment_dispatch_does_not_block_cleanup(tmp_path, monkeypatch, action):
    from domain_agents.common.model_service.aisbench_cleanup import DISPATCH
    from domain_agents.common.model_service.manager import cleanup_workspace
    from tuner.resources import aisbench_release

    kernel = tmp_path / 'kernel/c0-r1'
    # Sort the non-deployment dispatch first, as it must not hide a later deployment.
    folder = kernel / DISPATCH / 'r0'
    top = folder / 'top_input.json'
    _write(top, {'task': {'action': action}})
    _write(folder / 'aisbench-task.json', {'top_input': top.relative_to(kernel).as_posix()})
    runtime, service = _deployment(kernel, tmp_path / 'a', sequence='z0')
    stopped = []
    monkeypatch.setattr(aisbench_release, 'stop_owned', lambda *args: stopped.append(args))

    assert cleanup_workspace(kernel, tmp_path)['aisbench_tasks'] == [runtime.name]
    assert stopped == [(runtime, service)]


@pytest.mark.parametrize('ref', ['other/top_input.json', 'r0/../r0/top_input.json', None])
def test_cleanup_rejects_invalid_top_input_reference(tmp_path, monkeypatch, ref):
    from domain_agents.common.model_service.aisbench_cleanup import AISBenchCleanupError, DISPATCH
    from domain_agents.common.model_service.manager import cleanup_workspace
    from tuner.resources import aisbench_release

    kernel = tmp_path / 'kernel/c0-r1'
    _deployment(kernel, kernel / 'a', sequence='r0')
    _write(kernel / DISPATCH / 'r0' / 'aisbench-task.json', {
        'top_input': (DISPATCH / ref).as_posix() if ref is not None else None,
    })
    monkeypatch.setattr(aisbench_release, 'stop_owned', lambda *_: pytest.fail('invalid dispatch'))

    with pytest.raises(AISBenchCleanupError, match='top_input differs from its dispatch'):
        cleanup_workspace(kernel, tmp_path)


def test_kernel_shared_root_crash_before_report_uses_workspace_task_identity(tmp_path, monkeypatch):
    from domain_agents.common.model_service.aisbench_cleanup import kernel_task_id
    from domain_agents.common.model_service.manager import cleanup_workspace
    from tuner.resources import aisbench_release

    kernel = tmp_path / 'kernel/c0-r1'
    task = kernel_task_id(kernel, 'o0', shared=True)
    runtime, service = _deployment(kernel, tmp_path / 'a', task, report=False, sequence='o0')
    stopped = []
    monkeypatch.setattr(aisbench_release, 'stop_owned', lambda *args: stopped.append(args))
    assert cleanup_workspace(kernel, tmp_path)['aisbench_tasks'] == [task]
    assert stopped == [(runtime, service)]


@pytest.mark.parametrize('valid', [True, False])
def test_new_kernel_dispatch_uses_original_control_without_an_agent_report(tmp_path, monkeypatch, valid):
    from domain_agents.common.model_service.aisbench_cleanup import DELIVERY, DISPATCH, kernel_task_id
    from domain_agents.common.model_service.manager import cleanup_workspace
    from tuner.resources import aisbench_release

    kernel = tmp_path / 'kernel/c0-r1'
    other = tmp_path / 'kernel/c0-r2'
    task = kernel_task_id(kernel, 'o0', shared=True)
    runtime, service = _deployment(kernel, tmp_path / 'a', task, report=False, sequence='o0')
    unrelated, _ = _deployment(other, tmp_path / 'a', kernel_task_id(other, 'o0', shared=True), sequence='o0')
    folder = kernel / DISPATCH / 'o0'
    (folder / 'aisbench-task.json').unlink()
    top = folder / 'top_input.json'
    request = json.loads(top.read_text(encoding='utf-8'))
    request['deliverables'] = {'local_dir': str(kernel / DELIVERY)}
    request['nodes']['control'].update(host='real-host', python='/venv/bin/python')
    _write(top, request)
    config = kernel / DELIVERY / task / 'control.json'
    _write(config, {'tasks': {task: {
        'self': True, 'root': str(runtime if valid else unrelated), 'task_root': str(config.parent),
        'allowed_root': str(runtime.parent), 'host': 'real-host', 'python': '/venv/bin/python',
    }}})
    calls = []
    monkeypatch.setattr(aisbench_release, 'stop_owned', lambda *args, **kwargs: calls.append((args, kwargs)))

    if valid:
        assert cleanup_workspace(kernel, tmp_path)['aisbench_tasks'] == [task]
        assert calls == [((runtime, service), {'config': config})]
    else:
        with pytest.raises(ValueError, match='control binding differs'):
            cleanup_workspace(kernel, tmp_path)
        assert not calls
    assert (unrelated / 'service.json').is_file()


def test_kernel_rejects_unlinked_shared_task_and_never_releases_it(tmp_path, monkeypatch):
    from domain_agents.common.model_service.manager import cleanup_workspace
    from tuner.resources import aisbench_release

    kernel = tmp_path / 'kernel/c0-r1'
    _deployment(kernel, tmp_path / 'a', 'unrelated', report=False)
    monkeypatch.setattr(aisbench_release, 'stop_owned', lambda *_: pytest.fail('not owned by this dispatch'))
    with pytest.raises(ValueError, match='ownership evidence'):
        cleanup_workspace(kernel, tmp_path)


def test_cleanup_still_stops_a_live_legacy_registry(tmp_path, monkeypatch):
    from domain_agents.common.model_service.manager import DeploymentManager, cleanup_workspace

    record = tmp_path / 'evidence/model-service/service.json'
    _write(record, {'schema_version': 'model-service-v1', 'state': 'ready',
                    'attempted': ['s'], 'receipts': {},
                    'deployment': {'nodes': [{'id': 'n'}], 'services': [{'id': 's', 'node': 'n'}]}})
    requests = []

    def stop_service(self, state, service, action):
        requests.append((state['state'], service['id'], action))
        return {'state': 'stopped'}

    monkeypatch.setattr(DeploymentManager, '_request', stop_service)
    assert cleanup_workspace(tmp_path) == {'stopped': True, 'aisbench_tasks': []}
    assert requests == [('stopping', 's', 'stop')]
    assert json.loads(record.read_text())['state'] == 'stopped'


@pytest.mark.parametrize('status', ['RELEASED', 'EVALUATED'])
def test_confirmed_release_is_not_repeated(tmp_path, monkeypatch, status):
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2 import process_io
    from tuner.resources import aisbench_release

    runtime, identity, service = _release_records(tmp_path, status=status)
    monkeypatch.setattr(aisbench_release, '_identity', lambda _: identity)
    monkeypatch.setattr(process_io, 'probe_identity', lambda *_a, **_kw: {'identity': identity})
    calls = []
    monkeypatch.setattr(aisbench_release, 'stop', lambda *args: calls.append(args))
    aisbench_release.stop_owned(runtime, service)
    assert calls == ([(runtime, service, 180.0)] if status == 'EVALUATED' else [])


def _release_records(tmp_path, status='EVALUATED'):
    runtime = tmp_path / 'd-o0'
    identity = {'task_id': runtime.name, 'node_root': str(runtime), 'runtime_sha256': 'a' * 64,
                'bundle_sha256': 'b' * 64, 'nonce': 'c' * 64, 'protocol_version': '1.0'}
    service = {'service_id': 'owned-service', 'ownership': 'owned',
               **{key: identity[key] for key in ('task_id', 'runtime_sha256', 'bundle_sha256')}}
    _write(runtime / '.runtime/launch-identity.json', identity)
    _write(runtime / 'state.json', {'task_id': runtime.name, 'service_id': service['service_id'],
                                    'state': status, 'operation_id': None, 'next_cursor': 1})
    return runtime, identity, service


@pytest.mark.parametrize('verified', [True, False])
def test_kernel_crash_uses_frozen_aisbench_release_and_requires_confirmation(tmp_path, monkeypatch, verified):
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2 import executor_factory, process_io
    from tuner.resources import aisbench_release

    runtime, identity, service = _release_records(tmp_path)
    monkeypatch.setattr(aisbench_release, '_identity', lambda _: identity)
    monkeypatch.setattr(aisbench_release, '_events', lambda _: [{'type': 'evaluation.completed'}])
    monkeypatch.setattr(aisbench_release, '_require_self_container', lambda cid: calls.append(cid))

    def offline(*_a, **_kw):
        raise ConnectionRefusedError('socket is down')

    monkeypatch.setattr(process_io, 'probe_identity', offline)
    calls = []

    class Executor:
        self_container = '1' * 64

        def service(self):
            return service

        def __call__(self, command, operation, cancelled):
            calls.append(command)
            return ('release.completed', 'RELEASED', {}) if verified else ('release.unverified', 'RECOVERY_REQUIRED', {})

    def build(root, owner):
        assert (root, owner) == (runtime, identity)
        return Executor()

    monkeypatch.setattr(executor_factory, 'build_executor', build)
    receipt = runtime / 'tuner-release-confirmed.json'
    if verified:
        aisbench_release.stop_owned(runtime, service)
        aisbench_release.stop_owned(runtime, service)
        assert json.loads(receipt.read_text())['task_state'] == 'RELEASED'
    else:
        with pytest.raises(ValueError, match='did not confirm offline resource release'):
            aisbench_release.stop_owned(runtime, service)
        assert not receipt.exists()
    assert calls == ['1' * 64, {'kind': 'release', 'task_id': runtime.name, 'service_id': service['service_id']}]


def test_kernel_offline_cleanup_does_not_run_with_unfinished_operation(tmp_path, monkeypatch):
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2 import executor_factory
    from tuner.resources import aisbench_release

    runtime, identity, service = _release_records(tmp_path)
    state = runtime / 'state.json'
    _write(state, {**json.loads(state.read_text()), 'operation_id': 'active-deployment'})
    monkeypatch.setattr(aisbench_release, '_events', lambda _: [{'type': 'command.accepted'}])
    monkeypatch.setattr(executor_factory, 'build_executor', lambda *_: pytest.fail('operation outcome is unknown'))
    receipt = runtime / 'tuner-release-confirmed.json'
    with pytest.raises(ValueError, match='unfinished operation'):
        aisbench_release._release_offline(runtime, identity, service, receipt)
    assert not receipt.exists()


def test_kernel_cleanup_preserves_aisbench_owner_on_unknown_release(tmp_path, monkeypatch):
    import asyncio
    from types import SimpleNamespace

    from domain_agents.common.model_service.aisbench_cleanup import AISBenchCleanupError
    from domain_agents.common.model_service import manager
    from domain_agents.kernel.kernel_agent_entry import kernel_cleanup
    from tuner.executors import domain

    def unverified(*_):
        raise AISBenchCleanupError('NPU still busy')

    monkeypatch.setenv(domain.ENV_REAP_MARK, 'assigned-mark')
    monkeypatch.setattr(domain, 'reap_by_mark', lambda _: pytest.fail('preserve the AISBench owner for recovery'))
    monkeypatch.setattr(manager, 'cleanup_workspace', unverified)
    with pytest.raises(AISBenchCleanupError, match='NPU still busy'):
        asyncio.run(kernel_cleanup(SimpleNamespace(workspace=tmp_path, run_root=tmp_path)))
