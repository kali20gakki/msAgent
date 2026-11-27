"""Prepare a Kernel deployment/perf order for the AISBench subagent."""

from __future__ import annotations

import copy
import os
import re
import shlex
from pathlib import Path

from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.deployment_compiler import compile_bound_deployment
from domain_agents.common.model_service.aisbench_cleanup import DISPATCH, kernel_task_id
from domain_agents.common.model_service.plan import candidate_overlay, from_resolved, validate_plan
from tuner.executors import aisbench_deploy, aisbench_pd
from tuner.executors.aisbench_baseline import _site

from .context import KernelContext, contained
from .contracts import ContractError, atomic_json, read_json


def _read_frozen(context, reference):
    path = Path(reference)
    path = path.resolve() if path.is_absolute() else contained(context.run_root, path)
    if not any(path == root or path.is_relative_to(root) for root in context.read_only):
        raise ContractError(f'AISBench input is not covered by read_only_paths: {path}')
    return read_json(path)


def _apply_overlay(base, changes):
    candidate = copy.deepcopy(base)
    services = {item['id']: item for item in candidate['services']}
    for key, override in changes.items():
        if key not in services or not isinstance(override, dict) or set(override) - {'env', 'cwd'}:
            raise ContractError(f'Invalid Kernel deployment overlay for service: {key}')
        service = services[key]
        if 'cwd' in override:
            service['cwd'] = override['cwd']
        if 'env' in override:
            if not isinstance(override['env'], dict):
                raise ContractError(f'Kernel deployment overlay env must be an object: {key}')
            service.setdefault('env', {}).update(override['env'])
    return candidate_overlay(base, candidate)


def _deployment_location(context, sequence):
    for root, shared in ((context.workspace, False), (context.run_root, True)):
        task_id = kernel_task_id(context.workspace, sequence, shared=shared)
        if len(os.fsencode(root / 'a' / task_id / '.runtime/control.sock')) <= 107:
            return root, task_id
    raise ContractError('Kernel run directory is too deep for the AISBench control socket')


def prepare(context: KernelContext, sequence: str, overlay: Path | None = None):
    if not re.fullmatch(r'[a-z0-9-]{1,16}', sequence):
        raise ContractError('AISBench sequence must be 1–16 lowercase letters, digits or hyphens')
    folder = context.writable(context.workspace / DISPATCH / sequence)
    envelope = folder / 'aisbench-task.json'
    if envelope.exists():
        raise ContractError(f'AISBench sequence already prepared: {envelope}; reuse the existing order')
    baseline = context.brief['baseline_reference']
    resolved = _read_frozen(context, baseline['launch']['recipe_ref'])
    grant = context.brief['resource_grant']
    if not grant:
        raise ContractError('Kernel AISBench deployment requires resource_grant')
    remaining = min(context.remaining(allow_expired=True), grant['lease_window_s'])
    if remaining < 1:
        raise ContractError('Kernel deployment budget has expired')
    pd = resolved.get('deployment') is not None
    if not pd:
        if len(grant['nodes']) != 1:
            raise ContractError('Colocated deployment requires a single granted node')
        cards = grant['nodes'][0]['cards']
        resolved['npu_devices'] = ','.join(map(str, cards))
    base = from_resolved(resolved, host=grant['nodes'][0]['host'],
                         workspace=str(context.scratch), lease_seconds=grant['lease_window_s'])
    service_plan = base
    if overlay is not None:
        service_plan = _apply_overlay(base, read_json(context.writable(overlay)))
    service_plan['lease_seconds'] = min(service_plan['lease_seconds'], int(remaining))
    service_plan = validate_plan(service_plan, grant)

    root, task_id = _deployment_location(context, sequence)
    site = _site(root, resolved)
    if (root / 'a' / task_id).exists():
        raise ContractError('AISBench task directory already exists; use the original dispatch')
    site['guard_root'] = str(context.writable(context.workspace / 'a-guard'))
    site['deliverables_dir'] = str(context.writable(context.evidence / 'workflow/aisbench/deliverables'))
    if len(os.fsencode(f"{site['work_root']}/{task_id}/.runtime/control.sock")) > 107:
        raise ContractError('Kernel workspace is too deep for the AISBench control socket')
    if pd:
        request, plan, bindings = aisbench_pd.prepare({**resolved, 'deployment': service_plan}, site, task_id)
    else:
        request = aisbench_deploy.translate(resolved, task_id=task_id, site=site)
        node, = service_plan['nodes']
        service, = service_plan['services']
        env = {**node.get('env', {}), **service.get('env', {})}
        if 'HCCL_IF_BASE_PORT' in env:
            request['deployment']['hccl_base_port'] = int(env['HCCL_IF_BASE_PORT'])
        plan, bindings = aisbench_deploy.to_plan(request, site)
        instance, = plan['deployment']['instances']
        instance['launch']['env'].update(env)
        if service.get('cwd'):
            instance['launch']['bootstrap'] = 'cd ' + shlex.quote(service['cwd'])
        plan['policy']['idle_timeout_seconds'] = service_plan['lease_seconds']
        compile_bound_deployment(plan, bindings)

    control = request['nodes'][request['task']['control_node']]
    perf = Path(baseline['artifacts_dir']) / 'aisbench/perf/top_input.json'
    evaluation = copy.deepcopy(_read_frozen(context, perf)['evaluation'])
    evaluation.pop('service', None)
    tester = evaluation['tester']
    tester.update(work_root=site['work_root'], machine_id=site['machine_id'])
    tester.update(container={'id': control['container']['id']},
                  container_work_root=control['container_work_root'])
    if evaluation.get('params', {}).get('shared_prefix_ratio'):
        raise ContractError('AISBench Kernel perf does not support shared_prefix_ratio > 0')
    request['evaluation'] = evaluation
    request['task']['eval_mode'] = 'perf'
    validation = aisbench_deploy.validate(request)
    if not validation['valid']:
        raise ContractError(f"Invalid AISBench order: {validation['issues']}")

    inputs = {'top_input': request, 'deploy-plan': plan, 'deploy-bindings': bindings}
    paths = {name: folder / f'{name}.json' for name in inputs}
    for name, value in inputs.items():
        atomic_json(paths[name], value)
    atomic_json(envelope, {'schema_version': 1, 'purpose': f'Kernel deployment and perf {sequence}',
                           'top_input': str(paths['top_input']),
                           'deployment_inputs': {name: str(paths[f'deploy-{name}']) for name in ('plan', 'bindings')},
                           'measurement': {'repeats': 3, 'case_id_prefix': task_id},
                           'output': {'report': str(folder / 'aisbench-report.json')}})
    return {'task_id': task_id, 'envelope': str(envelope), 'scenario': validation['scenario']}
