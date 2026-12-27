"""Release an AISBench-owned service using its persisted task identity."""

import json
import logging
import re
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

from tuner.state.artifacts import atomic_write_json


def _read(path):
    return json.loads(path.read_bytes())


def _cli(config, deadline, *args):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise ValueError('AISBench release timed out')
    result = subprocess.run(['deploy-eval-v2', '--config', str(config), *args],
                            capture_output=True, encoding='utf-8', timeout=remaining, check=False)
    try:
        reply = json.loads(result.stdout)
    except ValueError:
        raise ValueError(f'AISBench {args[0]} did not return a JSON result') from None
    if not isinstance(reply, dict):
        raise ValueError(f'AISBench {args[0]} did not return a JSON object')
    if result.returncode or reply.get('status') == 'ERROR':
        raise ValueError(f'AISBench {args[0]}: {reply.get("error", "unknown outcome")}')
    return reply


def _released_receipt(path, service):
    try:
        receipt = _read(path)
    except FileNotFoundError:
        return False
    except (OSError, ValueError, RecursionError) as exc:
        logging.getLogger(__name__).warning("释放回执不可读，改用原生任务状态：%s", exc)
        return False
    return (isinstance(receipt, dict) and receipt.get('service_id') == service['service_id']
            and receipt.get('task_state') == 'RELEASED')


def stop(runtime: Path, service: dict, timeout_sec: float, *, config: Path | None = None) -> bool:
    """Use the public CLI and keep receipts; never fall back to a local kill for PD."""
    task = runtime.name
    state = runtime / 'tuner-release.json'
    completed = runtime / 'tuner-release-confirmed.json'
    if _released_receipt(completed, service):
        return False
    deadline = time.monotonic() + timeout_sec
    if config is None:
        # Compatibility for callers which have no persisted control binding.
        config = runtime / 'tuner-release-control.json'
        atomic_write_json(config, {'tasks': {task: {'host': 'local', 'self': True, 'root': str(runtime),
                                                   'allowed_root': str(runtime.parent), 'python': sys.executable}}})
    else:
        binding = _read(config)['tasks'][task]
        if (binding.get('self') is not True or Path(binding['root']) != runtime
                or binding.get('task_root') != str(config.parent)
                or service.get('task_id') != task):
            raise ValueError('AISBench release config does not own the baseline task')

    def status():
        result = _cli(config, deadline, 'get-status', '--task-ref', task)
        if result.get('task_id') != task or result.get('service_id') != service['service_id']:
            raise ValueError('AISBench release runtime does not own the registered service')
        return result

    current = status()
    if current['task_state'] != 'RELEASED':
        if current['task_state'] not in {'READY', 'EVALUATED'} and not current.get('operation_id'):
            raise ValueError(f'AISBench release requires recovery: {current["task_state"]}')
        if not state.is_file():
            if current.get('operation_id'):
                raise ValueError('AISBench runtime still has an active operation; recover it before releasing')
            atomic_write_json(state, {'task_ref': task, 'service_id': service['service_id'],
                                      'request_id': 'tuner-baseline-release',
                                      'expected_version': current['task_version'], 'wait_ms': 0})
        elif _read(state).get('service_id') != service['service_id']:
            raise ValueError('AISBench release request belongs to a different service')
        _cli(config, deadline, 'release', '--request', str(state))
        while current['task_state'] != 'RELEASED':
            current = status()
            if current['task_state'] in {'FAILED', 'RECOVERY_REQUIRED', 'CANCELLED'}:
                raise ValueError(f'AISBench release was not verified: {current["task_state"]}')
            if current['task_state'] == 'RELEASED':
                break
            wait = max(0, min(1000, int((deadline - time.monotonic() - 0.5) * 1000)))
            _cli(config, deadline, 'wait-event', '--task-ref', task, '--after-seq', str(current['next_cursor']),
                 '--wait-ms', str(wait))
    atomic_write_json(completed, {'service_id': service['service_id'], 'task_state': current['task_state']})
    try:
        identity = _read(runtime / '.runtime/launch-identity.json')
        if not isinstance(identity, dict) or identity.get('task_id') != task:
            raise ValueError('AISBench runtime nonce belongs to a different task')
        request = runtime / 'tuner-stop-runtime.json'
        atomic_write_json(request, {'task_ref': task, 'nonce': identity['nonce']})
        if _cli(config, deadline, 'stop-runtime', '--request', str(request)).get('runtime_stopped') is not True:
            raise ValueError('AISBench did not confirm runtime stop')
    except (OSError, KeyError, ValueError, subprocess.SubprocessError) as exc:
        logging.getLogger(__name__).warning('AISBench service released; runtime stop failed (%s): %s', runtime, exc)
    return True


def _identity(runtime):
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.launcher import validate_identity

    identity_file = runtime / '.runtime/launch-identity.json'
    if identity_file.resolve() != identity_file:
        raise ValueError(f'AISBench launch identity contains a symlink: {runtime}')
    identity = _read(identity_file)
    validate_identity(identity)
    if identity['task_id'] != runtime.name or Path(identity['node_root']) != runtime:
        raise ValueError(f'AISBench launch identity belongs to another task: {runtime}')
    return identity


def _events(runtime):
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.event_journal import Journal

    return Journal(runtime, runtime.name).events


def require_no_unregistered_resources(runtime):
    """A published task without a service can still have an interrupted deployment."""
    _identity(runtime)
    events = _events(runtime)
    if not any(e['type'] == 'command.accepted' and e['data'].get('kind') == 'deploy' for e in events):
        # Runtime may still be live. There is no deployed service to release.
        return
    last = events[-1]
    if last['type'] in {'operation.failed', 'operation.cancelled'} and last['data'].get('cleanup_status') == 'VERIFIED':
        return
    raise ValueError(f'AISBench deployment has no service record or verified cleanup: {runtime}')


def recover_owned_task(runtime, config, timeout_sec=180.0):
    """Cancel an unfinished owned task via its original authenticated runtime."""
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.process_io import probe_identity
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.task_snapshot import runtime_stopped

    identity = _identity(runtime)
    task = identity["task_id"]
    binding = _read(config)["tasks"][task]
    if binding.get("self") is not True or Path(binding["root"]) != runtime:
        raise ValueError("AISBench recovery binding differs from task identity")
    deadline = time.monotonic() + timeout_sec
    events = _events(runtime)
    terminal = events[-1] if events else {}
    verified = (terminal.get("type") == "release.completed"
                or terminal.get("type") == "operation.cancelled"
                and terminal.get("data", {}).get("cleanup_status") == "VERIFIED")
    if verified and runtime_stopped(runtime):
        return
    live = probe_identity(runtime, task, timeout=2)
    if live.get("identity") != identity:
        raise ValueError("AISBench recovery socket belongs to another task")

    def status():
        result = _cli(config, deadline, "get-status", "--task-ref", task)
        if result.get("task_id") != task:
            raise ValueError("AISBench recovery status belongs to another task")
        return result

    current = status()
    if current["task_state"] not in {"RELEASED", "CANCELLED"}:
        request = runtime / "tuner-cancel-task.json"
        # Reuse a submitted request after a retry; the runtime deduplicates request IDs.
        if not request.exists():
            atomic_write_json(request, {"task_ref": task, "request_id": "tuner-cancel-task",
                                        "expected_version": current["task_version"], "wait_ms": 0,
                                        "scope": "task"})
        _cli(config, deadline, "cancel", "--request", str(request))
        while True:
            current = status()
            if not current.get("operation_id"):
                break
            _cli(config, deadline, "wait-event", "--task-ref", task,
                 "--after-seq", str(current["next_cursor"]), "--wait-ms", "1000")
    events = _events(runtime)
    terminal = events[-1] if events else {}
    if (current.get("operation_id") or not (
            current["task_state"] == "RELEASED" and terminal.get("type") == "release.completed"
            or current["task_state"] == "CANCELLED" and terminal.get("type") == "operation.cancelled"
            and terminal.get("data", {}).get("cleanup_status") == "VERIFIED")):
        raise ValueError("AISBench recovery did not verify resource cleanup")
    request = runtime / "tuner-stop-runtime.json"
    atomic_write_json(request, {"task_ref": task, "nonce": identity["nonce"]})
    if _cli(config, deadline, "stop-runtime", "--request", str(request)).get("runtime_stopped") is not True:
        raise ValueError("AISBench recovery did not confirm runtime stop")


def release_confirmed(runtime, service, *, identity=None):
    """Check existing release evidence without probing or stopping a service."""
    if identity is None:
        identity = _identity(runtime)
    if any(service.get(key) != identity[key] for key in ('task_id', 'bundle_sha256', 'runtime_sha256')):
        raise ValueError(f'AISBench service and launch identity differ: {runtime}')
    if _released_receipt(runtime / 'tuner-release-confirmed.json', service):
        return True
    state = _read(runtime / 'state.json')
    if state.get('task_id') != identity['task_id'] or state.get('service_id') != service['service_id']:
        raise ValueError(f'AISBench state does not match the registered service: {runtime}')
    if state.get('state') == 'RELEASED':
        return True
    if state.get('state') == 'CANCELLED':
        from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.task_snapshot import runtime_stopped
        events = _events(runtime)
        if (events and events[-1]['type'] == 'operation.cancelled'
                and events[-1]['data'].get('cleanup_status') == 'VERIFIED'
                and not state.get('operation_id') and runtime_stopped(runtime)):
            return True
    return False


def stop_owned(runtime, service, *, config=None):
    """Use normal release if reachable, or the frozen AISBench executor after a crash."""
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.process_io import probe_identity

    identity = _identity(runtime)
    if release_confirmed(runtime, service, identity=identity):
        return
    try:
        live = probe_identity(runtime, identity['task_id'], timeout=2)
    except (FileNotFoundError, ConnectionRefusedError):
        _release_offline(runtime, identity, service, runtime / 'tuner-release-confirmed.json')
        return
    if live.get('identity') != identity:
        raise ValueError(f'AISBench socket belongs to another task: {runtime}')
    if config is None:
        stop(runtime, service, 180.0)
    else:
        stop(runtime, service, 180.0, config=config)


def _require_self_container(bindings):
    """离线释放前确认仍在原控制容器：有 ID 时核对 cgroup，无 ID 时只认 /.dockerenv。"""
    nodes = (bindings or {}).get('nodes') or {}
    self_container = next(
        (node.get('container') for node in nodes.values()
         if isinstance(node, dict) and isinstance(node.get('container'), dict)
         and node['container'].get('self') is True),
        None,
    )
    if self_container is None:
        # owned_container 模式没有 self 节点，释放就在控制宿主本地执行。
        return
    container_id = self_container.get('id')
    if not container_id:
        if not Path('/.dockerenv').exists():
            raise ValueError('AISBench offline release requires the original control container')
        return
    cgroup = Path('/proc/self/cgroup').read_text(encoding='ascii')
    if container_id not in re.findall(r'[0-9a-f]{64}', cgroup):
        raise ValueError('AISBench offline release requires the original control container')


def _release_offline(runtime, identity, service, receipt):
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.executor_factory import build_executor
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.remote_guard import exclusive

    # Use the same lock as AISBench's server. A live runtime may be unreachable
    # temporarily, and only one release path may operate on its frozen inventory.
    with exclusive(runtime / '.runtime/task.lock'):
        if _released_receipt(receipt, service):
            return
        events = _events(runtime)
        state = _read(runtime / 'state.json')
        if (state.get('next_cursor') != len(events) or state.get('operation_id')
                or state.get('task_id') != identity['task_id'] or state.get('service_id') != service['service_id']):
            raise ValueError(f'AISBench has an unfinished operation or inconsistent journal: {runtime}')
        if state.get('state') == 'RELEASED':
            return
        # No socket is needed to release: the original runtime bundle supplies
        # the container IDs, task marker, resource inventory and guard nonce.
        executor = build_executor(runtime, identity)
        _require_self_container(executor.inputs()['bindings.json'])
        if executor.service() != service:
            raise ValueError(f'AISBench frozen service identity differs: {runtime}')
        command = {'kind': 'release', 'task_id': identity['task_id'], 'service_id': service['service_id']}
        event, outcome, _ = executor(command, 'tuner-' + uuid.uuid4().hex, threading.Event())
        if (event, outcome) != ('release.completed', 'RELEASED'):
            raise ValueError(f'AISBench did not confirm offline resource release: {runtime}')
        atomic_write_json(receipt, {'service_id': service['service_id'], 'task_state': outcome})
