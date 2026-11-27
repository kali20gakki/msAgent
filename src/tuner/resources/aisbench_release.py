"""Release an AISBench-owned baseline through its original runtime."""

import json
import logging
import subprocess
import sys
import time
from pathlib import Path

from tuner.state.artifacts import atomic_write_json


def _read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _cli(config, deadline, *args):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise ValueError('AISBench release timed out')
    result = subprocess.run(['deploy-eval-v2', '--config', str(config), *args],
                            capture_output=True, text=True, timeout=remaining, check=False)
    try:
        reply = json.loads(result.stdout)
    except ValueError:
        raise ValueError(f'AISBench {args[0]} did not return a JSON result') from None
    if not isinstance(reply, dict):
        raise ValueError(f'AISBench {args[0]} did not return a JSON object')
    if result.returncode or reply.get('status') == 'ERROR':
        raise ValueError(f'AISBench {args[0]}: {reply.get("error", "unknown outcome")}')
    return reply


def stop(runtime: Path, service: dict, timeout_sec: float) -> bool:
    """Use the public CLI and keep receipts; never fall back to a local kill for PD."""
    task = runtime.name
    state = runtime / 'tuner-release.json'
    completed = runtime / 'tuner-release-confirmed.json'
    if completed.is_file():
        receipt = _read(completed)
        if receipt.get('service_id') == service['service_id'] and receipt.get('task_state') == 'RELEASED':
            return False
    deadline = time.monotonic() + timeout_sec
    config = runtime / 'tuner-release-control.json'
    # The runtime was published to this exact local self task. No agent output
    # or remote path is needed to discover its control address.
    atomic_write_json(config, {'tasks': {task: {'host': 'local', 'self': True, 'root': str(runtime),
                                               'allowed_root': str(runtime.parent), 'python': sys.executable}}})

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
