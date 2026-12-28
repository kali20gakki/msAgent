"""Locate AISBench deployments from the owning domain's persisted dispatches."""

import json
import logging
import re
import subprocess
from base64 import urlsafe_b64encode
from hashlib import sha256
from pathlib import Path

from .plan import PlanError

DISPATCH = Path('evidence/workflow/aisbench/dispatch')
DELIVERY = Path('evidence/workflow/aisbench/deliverables')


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
        value = json.loads(path.read_bytes())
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
    folders = {path.parent for pattern in ('*/top_input.json', '*/aisbench-task.json')
               for path in dispatch.glob(pattern)}
    error = None
    for folder in sorted(folders):
        try:
            deployment = _dispatch(workspace, run_root, snapshot, folder, allowed_roots)
        except (OSError, KeyError, TypeError, ValueError, AttributeError, RuntimeError) as exc:
            # A broken record must not strand other, independently owned services.
            error = error or exc
            continue
        if deployment is not None:
            matched_snapshot |= deployment[1] == snapshot
            if deployment[0] is not None:
                yield deployment
    if error is not None:
        raise error
    if snapshot is not None and not matched_snapshot:
        raise PlanError('AISBench service reference has no matching deployment dispatch')


def _dispatch(workspace, run_root, snapshot, folder, allowed_roots):
    if folder.is_symlink():
        raise PlanError(f'AISBench dispatch directory is a symlink: {folder}')
    top_path = folder / 'top_input.json'
    envelope = read_record(folder / 'aisbench-task.json')
    if envelope is not None:
        ref = envelope.get('top_input')
        ref_path = Path(ref) if isinstance(ref, str) and ref else None
        if ref_path is not None and not ref_path.anchor:
            ref_path = workspace / ref_path
        if ref_path != top_path:
            raise PlanError(f'AISBench top_input differs from its dispatch: {folder}')
    top = read_record(top_path)
    if top is None:
        raise PlanError(f'AISBench dispatch is missing its top_input: {folder}')
    task = top.get('task') or {}
    if task.get('action') not in {'deploy_only', 'deploy_and_eval'}:
        return None
    task_id = task.get('id')
    if not isinstance(task_id, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}', task_id):
        raise PlanError(f'Invalid AISBench deployment task ID: {top_path}')
    control = top['nodes'][task['control_node']]
    if control.get('container', {}).get('self') is not True or (envelope is not None and control.get('host') != 'local'):
        raise PlanError(f'AISBench deployment lacks an owned local control task: {top_path}')
    root = Path(control['allowed_root'])
    runtime = root / task_id
    # Long run names can force OptiX/Kernel to place the control socket in
    # the shared sibling a/. Only native dispatches bind the workspace ID
    # and the original control.json below. Legacy envelopes cannot use it.
    shared = envelope is None and root == run_root.parent / 'a'
    if (root not in allowed_roots and not shared) or runtime.resolve() != runtime:
        raise PlanError(f'AISBench deployment root is outside its allowed task directories: {runtime}')
    config = None
    if envelope is None and task_id != kernel_task_id(workspace, folder.name, shared=root != workspace / 'a'):
        raise PlanError(f'AISBench task ID does not belong to this workspace dispatch: {top_path}')
    service = read_record(runtime / 'service.json')
    if service is None:
        if (runtime / '.runtime/launch-identity.json').exists() or (runtime / 'state.json').exists():
            from tuner.resources.aisbench_release import require_no_unregistered_resources

            require_no_unregistered_resources(runtime)
        return None
    if service.get('ownership') != 'owned' or service.get('task_id') != task_id or not service.get('service_id'):
        raise PlanError(f'AISBench service identity differs from the deployment dispatch: {runtime}')
    try:
        if control['container'].get('id') not in {
            container.get('container_id') for container in service.get('containers', {}).values()
        }:
            raise PlanError(f'AISBench control container differs from the service record: {runtime}')
        if envelope is None:
            config = _control_path(workspace, runtime, top, control)
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        # Never issue a release with a mismatched control binding. Native
        # dispatches can still prove that there is nothing left to stop.
        if envelope is not None:
            raise
        from tuner.resources.aisbench_release import release_confirmed
        try:
            released = release_confirmed(runtime, service)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            released = False
        if not released:
            raise
        logging.getLogger(__name__).warning('AISBench 任务已释放，忽略过期控制记录：%s', exc)
        return None, service, None  # still matches a historical service snapshot
    if shared:
        logging.getLogger(__name__).warning(
            'AISBench 使用上级共享任务目录，按原派单和控制记录清理 %s', runtime)
    # A report is only one possible proof of ownership. An unreadable
    # optional copy must not invalidate a bound task or an exact snapshot.
    try:
        report = read_record(folder / 'aisbench-report.json') or {}
    except (OSError, ValueError, RecursionError) as exc:
        logging.getLogger(__name__).warning('AISBench 清理忽略不可读的报告副本：%s', exc)
        report = {}
    reported = report.get('service') if isinstance(report.get('service'), dict) else {}
    from_report = (report.get('task_id') == task_id and reported.get('service_id') == service['service_id']
                   and reported.get('service_json') == str(runtime / 'service.json'))
    from_snapshot = service == snapshot
    if root != workspace / 'a' and not (from_report or from_snapshot or
                                        task_id == kernel_task_id(workspace, folder.name, shared=True)):
        raise PlanError(f'AISBench task in the run root lacks this workspace\'s ownership evidence: {runtime}')
    return runtime, service, config


def _control_path(workspace, runtime, top, control):
    task_id, root = runtime.name, runtime.parent
    delivery = workspace / DELIVERY / task_id
    config = delivery / 'control.json'
    if Path(top['deliverables']['local_dir']) != delivery.parent or config.resolve() != config:
        raise PlanError(f'AISBench delivery is outside this workspace: {config}')
    entry = (read_record(config) or {}).get('tasks', {}).get(task_id, {})
    if (entry.get('self') is not True or entry.get('root') != str(runtime)
            or entry.get('task_root') != str(delivery) or entry.get('allowed_root') != str(root)
            or entry.get('host') != control['host']
            or (control.get('python') and entry.get('python') != control['python'])):
        raise PlanError(f'AISBench control binding differs from its dispatch: {config}')
    return config


def release_deployments(workspace, run_root, snapshot):
    from tuner.resources.aisbench_release import stop_owned

    tasks = {}
    error = None
    try:
        for runtime, service, config in _dispatches(workspace, run_root, snapshot):
            tasks[runtime] = service, config
    except (OSError, KeyError, TypeError, ValueError, AttributeError, RuntimeError) as exc:
        error = exc
    for runtime, (service, config) in tasks.items():
        try:
            if config is None:
                stop_owned(runtime, service)
            else:
                stop_owned(runtime, service, config=config)
        except (OSError, KeyError, TypeError, ValueError, AttributeError, RuntimeError, subprocess.SubprocessError) as exc:
            error = error or exc
    if error is not None:
        raise AISBenchCleanupError(f'AISBench cleanup: {error}') from error
    return [runtime.name for runtime in tasks]
