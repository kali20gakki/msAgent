"""Locate AISBench deployments from the owning domain's persisted dispatches."""

import json
import re
import subprocess
from base64 import urlsafe_b64encode
from hashlib import sha256
from pathlib import Path

from .plan import PlanError

DISPATCH = Path('evidence/workflow/aisbench/dispatch')


class AISBenchCleanupError(PlanError):
    """The owner may still need its runtime and tagged workers for recovery."""


def kernel_task_id(workspace, sequence, *, shared=False):
    digest = sha256(f'{workspace}/{sequence}'.encode())
    suffix = urlsafe_b64encode(digest.digest()[:6]).decode('ascii') if shared else digest.hexdigest()[:12]
    return 'k' + suffix


def read_record(path):
    if path.is_symlink():
        raise PlanError(f'Service record is a symlink: {path}')
    try:
        value = json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError:
        return None
    if not isinstance(value, dict):
        raise PlanError(f'Invalid service record: {path}')
    return value


def _dispatches(workspace, run_root, snapshot):
    dispatch = workspace / DISPATCH
    if dispatch.resolve() != dispatch:
        raise PlanError(f'AISBench dispatch directory contains a symlink: {dispatch}')
    allowed_roots = {workspace / 'a', run_root / 'a'}
    matched_snapshot = False
    for envelope_path in sorted(dispatch.glob('*/aisbench-task.json')):
        folder = envelope_path.parent
        if folder.is_symlink():
            raise PlanError(f'AISBench dispatch directory is a symlink: {folder}')
        envelope = read_record(envelope_path)
        if envelope is None:
            continue
        top_path = folder / 'top_input.json'
        ref = envelope.get('top_input')
        ref_path = Path(ref) if isinstance(ref, str) and ref else None
        # Historical dispatches may spell this path relative to the Kernel workspace.
        # Compare to the one expected file without following aliases or `..`.
        if ref_path is not None and not ref_path.anchor:
            ref_path = workspace / ref_path
        if ref_path != top_path:
            raise PlanError(f'AISBench top_input differs from its dispatch: {envelope_path}')
        top = read_record(top_path)
        if top is None:
            raise PlanError(f'AISBench dispatch is missing its top_input: {envelope_path}')
        task = top.get('task') or {}
        if task.get('action') not in {'deploy_only', 'deploy_and_eval'}:
            continue
        task_id = task.get('id')
        if not isinstance(task_id, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}', task_id):
            raise PlanError(f'Invalid AISBench deployment task ID: {top_path}')
        control = top['nodes'][task['control_node']]
        if control.get('host') != 'local' or control.get('container', {}).get('self') is not True:
            raise PlanError(f'AISBench deployment lacks an owned local control task: {top_path}')
        root = Path(control['allowed_root'])
        runtime = root / task_id
        if root not in allowed_roots or runtime.resolve() != runtime:
            raise PlanError(f'AISBench deployment root is outside its allowed task directories: {runtime}')
        service = read_record(runtime / 'service.json')
        if service is None:
            if (runtime / '.runtime/launch-identity.json').exists() or (runtime / 'state.json').exists():
                from tuner.resources.aisbench_release import require_no_unregistered_resources

                require_no_unregistered_resources(runtime)
            continue
        if service.get('ownership') != 'owned' or service.get('task_id') != task_id or not service.get('service_id'):
            raise PlanError(f'AISBench service identity differs from the deployment dispatch: {runtime}')
        if control['container'].get('id') not in {
            container.get('container_id') for container in service.get('containers', {}).values()
        }:
            raise PlanError(f'AISBench control container differs from the service record: {runtime}')
        report = read_record(folder / 'aisbench-report.json') or {}
        reported = report.get('service') or {}
        from_report = (report.get('task_id') == task_id and reported.get('service_id') == service['service_id']
                       and reported.get('service_json') == str(runtime / 'service.json'))
        from_snapshot = service == snapshot
        matched_snapshot |= from_snapshot
        if root != workspace / 'a' and not (from_report or from_snapshot or
                                            task_id == kernel_task_id(workspace, folder.name, shared=True)):
            raise PlanError(f'AISBench task in the run root lacks this workspace\'s ownership evidence: {runtime}')
        yield runtime, service
    if snapshot is not None and not matched_snapshot:
        raise PlanError('AISBench service reference has no matching deployment dispatch')


def release_deployments(workspace, run_root, snapshot):
    from tuner.resources.aisbench_release import stop_owned

    tasks = {}
    error = None
    try:
        for runtime, service in _dispatches(workspace, run_root, snapshot):
            tasks[runtime] = service
    except (OSError, KeyError, TypeError, ValueError) as exc:
        error = exc
    for runtime, service in tasks.items():
        try:
            stop_owned(runtime, service)
        except (OSError, KeyError, TypeError, ValueError, subprocess.SubprocessError) as exc:
            error = error or exc
    if error is not None:
        raise AISBenchCleanupError(f'AISBench cleanup: {error}') from error
    return [runtime.name for runtime in tasks]
