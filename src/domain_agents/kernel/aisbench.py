"""Prepare a Kernel deployment/perf order for the AISBench subagent."""

from __future__ import annotations

import copy
import base64
import hashlib
import json
import os
import re
import shlex
import subprocess
import time
from importlib.resources import files
from pathlib import Path

from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.deployment_compiler import compile_bound_deployment
from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.owned_eval import owned_eval_inputs
from domain_agents.common.model_service.aisbench_cleanup import DELIVERY, DISPATCH, kernel_task_id
from domain_agents.common.model_service.plan import candidate_overlay, from_resolved, validate_plan
from tuner.executors import aisbench_baseline_result, aisbench_deploy, aisbench_pd
from tuner.executors.aisbench_baseline import _site

from .context import KernelContext, contained
from .contracts import ContractError, atomic_json, read_json


def _source_binding(context, service_plan):
    """Probe the exact interpreter/environment used by each model service."""
    from .runtime_install import capture_runtime
    from .context import digest
    from domain_agents.common.model_service.manager import host_command, run
    worker = """import hashlib,importlib.util,json,os,sys
from pathlib import Path
q=json.load(sys.stdin)
os.chdir(q['cwd']) if q['cwd'] else None
os.environ.update(q['env'])
sys.path[:0]=[p for p in q['env'].get('PYTHONPATH','').split(os.pathsep) if p]
s=importlib.util.find_spec('vllm_ascend')
if not s or not s.origin: raise RuntimeError('vllm_ascend import unavailable')
root=Path(s.origin).resolve().parent
files={}
names=q['files'] or [p.relative_to(root.parent).as_posix() for p in root.rglob('*.py') if p.is_file()]
for name in names:
 p=(root.parent/name).resolve()
 if not p.is_relative_to(root):raise RuntimeError('source outside imported package')
 files[name]=hashlib.sha256(p.read_bytes()).hexdigest()
print(json.dumps({'root':str(root),'files':files}))
"""
    command_code = 'import base64;exec(base64.b64decode(' + repr(base64.b64encode(worker.encode()).decode()) + '))'
    targets = {}
    for service in service_plan['services']:
        if service['role'] == 'router':
            continue
        node = next(n for n in service_plan['nodes'] if n['id'] == service['node'])
        env = {**node.get('env', {}), **service.get('env', {})}
        serving_python = str(node.get('serving_python') or '').strip()
        if not serving_python:
            raise ContractError('model service node '+node['id']+' missing serving_python')
        command = [serving_python, '-B', '-c', command_code]
        if node.get('container'):
            container = node['container']
            command = ['docker', 'exec', '-i', container.get('id') or container['name'], *command]
        output = run(host_command(node, command), payload=json.dumps({'env': env,
                     'cwd': service.get('cwd'), 'files': []}), timeout=60)
        targets[service['id']] = json.loads(output)
    manifests = [row['files'] for row in targets.values()]
    if not manifests or any(row != manifests[0] for row in manifests):
        raise ContractError('model service targets use different source files')
    capture_runtime(context, list(manifests[0]))
    return {'brief_sha256': digest(context.brief), 'files': manifests[0], 'targets': targets,
            'service_plan': service_plan, 'service_plan_sha256': digest(service_plan)}


def verify_binding(context, output):
    """Verify persisted before/after probes and native evidence after service cleanup."""
    from .context import digest
    from .artifacts import relative_path
    binding = output.get('source_binding')
    if not isinstance(binding, dict) or binding.get('brief_sha256') != digest(context.brief):
        raise ContractError('model source binding missing or belongs to another brief')
    if (binding.get('service_plan_sha256') != digest(binding['service_plan'])
            or binding.get('before') != binding.get('after') or not binding.get('before')):
        raise ContractError('model source changed during measurement')
    for row in binding['before'].values():
        if row['files'] != binding['files']:
            raise ContractError('model target source differs from delivered binding')
    for ref, sha in binding['native_artifacts'].items():
        if hashlib.sha256(relative_path(context.run_root, ref).read_bytes()).hexdigest() != sha:
            raise ContractError('native measurement artifact changed')
    if not binding['native_artifacts']:
        raise ContractError('native model measurement artifacts missing')
    sequence = output.get('sequence')
    folder = _folder(context, sequence)
    before = read_json(folder / 'source-binding.json')
    if (before['targets'] != binding['before'] or before['service_plan'] != binding['service_plan']
            or read_json(folder / 'perf-results.json') != {k: v for k, v in output.items() if k != 'result'}):
        raise ContractError('model binding differs from its dispatch')
    doc = read_json(contained(context.run_root, output['task_summary']))
    request = read_json(folder / 'top_input.json')
    runtime = contained(context.run_root, output['service_json']).parent
    _verify_deployed_inputs(folder, runtime, doc, read_json(runtime / 'service.json'))
    operations = [op for op in doc['summary']['operations'] if op['kind'] == 'eval']
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.event_journal import Journal
    events = {e['operation_id']: e for e in Journal(runtime, output['task_id']).events
              if e['type'] == 'evaluation.completed'}
    rows = []
    service = read_json(runtime / 'service.json')
    delivery = context.workspace / DELIVERY / output['task_id']
    by_case = {op['summary']['case_id']: op for op in operations}
    if set(by_case) != {'perf-1', 'perf-2', 'perf-3'} or len(operations) != 3:
        raise ContractError('native model measurement cases differ from dispatch')
    for case_id in ('perf-1', 'perf-2', 'perf-3'):
        op = by_case[case_id]
        boundary = events[op['operation_id']]
        native_path = aisbench_baseline_result._path(
            runtime, boundary['data'].get('result_ref') or '')
        metrics, _ = aisbench_baseline_result._case_result(boundary, native_path, delivery,
                    runtime, 'perf', output['task_id'], service, request['evaluation']['params'])
        rows.append(metrics)
    if len(rows) != len(output['measurements']) or any(
            any(row.get(k) != v for k, v in metrics.items()) for row, metrics in zip(output['measurements'], rows)):
        raise ContractError('model measurements differ from native results')


def _verify_deployed_inputs(folder, runtime, doc, registration):
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.compiler import verify_frozen
    frozen_name = doc['summary']['task']['frozen']['directory']
    if not isinstance(frozen_name, str) or Path(frozen_name).name != frozen_name:
        raise ContractError('invalid native frozen input directory')
    values = verify_frozen(runtime / frozen_name, registration['bundle_sha256'], registration['runtime_sha256'])
    if (values['plan.json'] != read_json(folder / 'deploy-plan.json')
            or values['bindings.json'] != read_json(folder / 'deploy-bindings.json')):
        raise ContractError('native deployment differs from the source-probed plan')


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


def _folder(context, sequence):
    if not re.fullmatch(r'[a-z0-9-]{1,16}', sequence):
        raise ContractError('AISBench sequence must be 1–16 lowercase letters, digits or hyphens')
    return context.writable(context.workspace / DISPATCH / sequence)


def prepare(context: KernelContext, sequence: str, overlay: Path | None = None):
    folder = _folder(context, sequence)
    top = folder / 'top_input.json'
    if top.exists():
        raise ContractError(f'AISBench sequence already prepared: {top}; reuse the existing order')
    baseline = context.brief['baseline_reference']
    resolved = _read_frozen(context, baseline['launch']['recipe_ref'])
    grant = context.brief['resource_grant']
    if not grant:
        raise ContractError('Kernel AISBench deployment requires resource_grant')
    if context.remaining(allow_expired=True) < 1:
        raise ContractError('Kernel deployment budget has expired')
    pd = resolved.get('deployment') is not None
    if not pd:
        if len(grant['nodes']) != 1:
            raise ContractError('Colocated deployment requires a single granted node')
        cards = grant['nodes'][0]['cards']
        resolved['npu_devices'] = ','.join(map(str, cards))
    base = from_resolved(resolved, host=grant['nodes'][0]['host'], workspace=str(context.scratch))
    service_plan = base
    if overlay is not None:
        service_plan = _apply_overlay(base, read_json(context.writable(overlay)))
    service_plan = validate_plan(service_plan, grant)
    source_binding = _source_binding(context, service_plan)
    if source_binding is not None:
        atomic_json(folder / 'source-binding.json', source_binding)

    root, task_id = _deployment_location(context, sequence)
    site = _site(root, resolved)
    site['guard_root'] = str(context.writable(context.workspace / 'a-guard'))
    site['deliverables_dir'] = str(context.writable(context.workspace / DELIVERY))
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

    # Freeze profiling support before dispatch. The child must not edit the
    # plan after its source/environment identity has been recorded.
    profiler = {'profiler': 'torch', 'torch_profiler_dir': './vllm_profile',
                'torch_profiler_with_stack': False}
    for instance in plan['deployment']['instances']:
        if instance['role'] != 'proxy':
            instance['launch']['args'].setdefault('profiler-config', copy.deepcopy(profiler))
    for instance in request['deployment']['instances']:
        if instance['role'] != 'proxy':
            instance['args'].setdefault('profiler-config', copy.deepcopy(profiler))
    control = request['nodes'][request['task']['control_node']]
    perf = Path(baseline['artifacts_dir']) / 'aisbench/perf/top_input.json'
    evaluation = copy.deepcopy(_read_frozen(context, perf)['evaluation'])
    evaluation.pop('service', None)
    tester = evaluation['tester']
    for moved in ('host_python', 'python', 'aisbench', 'environment'):
        tester.pop(moved, None)
    tester.update(host=control['host'], work_root=control['allowed_root'], machine_id=site['machine_id'])
    tester.update(container={'id': control['container']['id']},
                  container_work_root=control['container_work_root'])
    if evaluation.get('params', {}).get('shared_prefix_ratio'):
        raise ContractError('AISBench Kernel perf does not support shared_prefix_ratio > 0')
    params = evaluation['params']
    params.pop('shared_prefix_ratio', None)
    plan['evaluation'] = {'test_binding': 'kernel', 'cases': [
        {'case_id': f'perf-{i}', 'dataset_id': 'synthetic', 'reset_cache': False, **params}
        for i in range(1, 4)
    ]}
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2 import environments

    bindings['testers'] = {'kernel': environments.tester_binding(request['envs'], tester)}
    compiled = compile_bound_deployment(plan, bindings)
    owned_eval_inputs(plan, bindings, {'service_id': 'reviewed-service', 'endpoint': compiled['endpoint'],
                                       'model': plan['deployment']['model']['served_name'],
                                       'metrics': compiled['metric_instances']})
    request['evaluation'] = evaluation
    request['task']['eval_mode'] = 'perf'
    validation = aisbench_deploy.validate(request)
    if not validation['valid']:
        raise ContractError(f"Invalid AISBench order: {validation['issues']}")

    delivery = Path(request['deliverables']['local_dir']) / task_id
    runtime = Path(control['allowed_root']) / task_id
    config = delivery / 'control.json'
    if runtime.is_symlink() or runtime.exists() or config.is_symlink() or config.exists():
        raise ContractError('AISBench task already exists; use the original dispatch')

    control_id = request['task']['control_node']

    def target(name, node):
        return {'host': node['host'], 'root': str(Path(node['allowed_root']) / task_id),
                'allowed_root': node['allowed_root'],
                'python': environments.node_python(request['envs'], name, control_id)}

    entry = {**target(control_id, control), 'task_root': str(delivery), 'self': True}
    if len(request['nodes']) > 1:
        entry['nodes'] = {name: {**target(name, node), 'container': node['container']}
                          for name, node in request['nodes'].items() if name != control_id}
    plan_path, bindings_path = folder / 'deploy-plan.json', folder / 'deploy-bindings.json'
    atomic_json(plan_path, plan)
    atomic_json(bindings_path, bindings)
    atomic_json(config, {'tasks': {task_id: entry}})
    atomic_json(top, request)
    package = files('domain_agents.aisbench')
    return {'task_id': task_id, 'scenario': validation['scenario'], 'top_input': str(top),
            'plan': str(plan_path), 'bindings': str(bindings_path), 'control': str(config),
            'service_json': str(runtime / 'service.json'),
            'prompt': f'AISBench package root: {package}. Follow AGENTS.md and the router. '
                      f'Use frozen top_input {top}, control config {config}, and freeze {plan_path} with '
                      f'{bindings_path} as written. Use the installed CLI; do not install during this run. '
                      'Profiling support is already frozen in the model launch arguments. '
                      'Deploy once and evaluate the three frozen cases sequentially on the same service. '
                      'Resume by the original requests, status and nonce; do not repeat completed operations. '
                      'Keep the service and runtime. For each stage save its native status and identity, '
                      'node_root, artifact_ref and native sha256 in the delivery stage summary, then collect '
                      'task-summary. Do not change task ID, paths or authorization.'}


def collect(context: KernelContext, sequence: str):
    folder = _folder(context, sequence)
    request = read_json(folder / 'top_input.json')
    task = request['task']
    task_id = task['id']
    node = request['nodes'][task['control_node']]
    root = Path(node['allowed_root'])
    if (task.get('action') != 'deploy_and_eval'
            or task_id != kernel_task_id(context.workspace, sequence, shared=root != context.workspace / 'a')):
        raise ContractError('AISBench order does not belong to this Kernel dispatch')
    runtime = root / task_id
    if root not in {context.workspace / 'a', context.run_root / 'a'} or runtime.resolve() != runtime:
        raise ContractError('AISBench runtime is outside the Kernel task roots')
    delivery = context.writable(context.workspace / DELIVERY / task_id)
    if Path(request['deliverables']['local_dir']) != delivery.parent:
        raise ContractError('AISBench delivery differs from the original order')
    registration = read_json(runtime / 'service.json')
    if registration.get('task_id') != task_id or registration.get('ownership') != 'owned':
        raise ContractError('AISBench service does not belong to this Kernel deployment')
    case_ids = [f'perf-{i}' for i in range(1, 4)]
    try:
        doc, measurements, refs = aisbench_baseline_result.collect_cases(
            delivery / 'control.json', time.monotonic() + min(30, context.remaining()),
            delivery, runtime, node, 'perf', task_id, registration, request['evaluation']['params'],
            retain=True, case_ids=case_ids,
        )
    except (OSError, KeyError, TypeError, ValueError, subprocess.SubprocessError) as exc:
        raise ContractError(f'AISBench Kernel result unavailable: {exc}') from exc
    summary = folder / 'task-summary.json'
    result = folder / 'perf-results.json'
    atomic_json(summary, doc)
    if (folder / 'source-binding.json').is_file():
        _verify_deployed_inputs(folder, runtime, doc, registration)
    output = {'task_id': task_id, 'service_json': str(runtime / 'service.json'),
              'sequence': sequence,
              'task_summary': str(summary), 'measurements': measurements,
              'evidence_refs': [str(path) for path in dict.fromkeys(refs)]}
    binding_path = folder / 'source-binding.json'
    if binding_path.is_file():
        before = read_json(binding_path)
        after = _source_binding(context, before['service_plan'])
        if after is None or before['targets'] != after['targets']:
            raise ContractError('model source changed during measurement')
        # Cleanup appends to task.jsonl; validate its completed events natively,
        # rather than requiring the entire lifecycle journal to stay unchanged.
        artifacts = [summary, *(p for p in dict.fromkeys(refs) if p != runtime / 'task.jsonl'),
                     folder / 'deploy-plan.json', folder / 'deploy-bindings.json']
        output['source_binding'] = {**before, 'before': before['targets'], 'after': after['targets'],
            'native_artifacts': {str(path.resolve().relative_to(context.run_root)): hashlib.sha256(path.read_bytes()).hexdigest()
                                 for path in artifacts}}
    atomic_json(result, output)
    return {**output, 'result': str(result)}
