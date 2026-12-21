"""Promote a reviewed Python operator patch to the frozen deployment's install.

Experiments remain isolated. Capture default imports before editing; promote only
the delivered best after cleanup/review, with per-node compare-and-swap and undo.
"""
from __future__ import annotations

import base64
import hashlib
import json
import sys
from pathlib import Path, PurePosixPath

from .context import digest
from .contracts import ContractError, atomic_json, read_json


WORKER = r'''
import base64,hashlib,importlib.util,json,os,sys
from pathlib import Path
q=json.load(sys.stdin)
spec=importlib.util.find_spec('vllm_ascend')
if spec is None or not spec.origin: raise RuntimeError('default vllm_ascend import is unavailable')
root=Path(spec.origin).resolve().parent
backup=Path(q['backup'])
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
paths={}
for name in q['files']:
 p=(root.parent/name).resolve()
 if not p.is_relative_to(root) or p.suffix!='.py' or not p.is_file():
  raise RuntimeError('only existing Python files inside default vllm_ascend are supported: '+name)
 paths[name]=p
if q['action']=='capture':
 print(json.dumps({'root':str(root),'files':{n:sha(p) for n,p in paths.items()}}));sys.exit()
if str(root)!=q['root']:raise RuntimeError('default package import root changed')
if q['action']=='prepare':
 for n,p in paths.items():
  if sha(p)!=q['files'][n]['baseline_sha256']:raise RuntimeError('installed source changed: '+n)
  data=base64.b64decode(q['files'][n]['data'],validate=True)
  if hashlib.sha256(data).hexdigest()!=q['files'][n]['sha256']:raise RuntimeError('patch hash mismatch')
  compile(data,str(p),'exec')
 backup.mkdir(parents=True,exist_ok=True)
 for n,p in paths.items():
  dest=backup/n;dest.parent.mkdir(parents=True,exist_ok=True)
  if dest.exists() and sha(dest)!=q['files'][n]['baseline_sha256']:raise RuntimeError('backup conflict')
  if not dest.exists():dest.write_bytes(p.read_bytes())
elif q['action'] in ('install','rollback'):
 for n,p in paths.items():
  f=q['files'][n]; original=backup/n
  if sha(original)!=f['baseline_sha256']:raise RuntimeError('backup hash mismatch')
  if sha(p) not in (f['baseline_sha256'],f['sha256']):raise RuntimeError('concurrent source change: '+n)
 for n,p in paths.items():
  f=q['files'][n]
  data=(backup/n).read_bytes() if q['action']=='rollback' else base64.b64decode(f['data'],validate=True)
  if hashlib.sha256(data).hexdigest()!=(f['baseline_sha256'] if q['action']=='rollback' else f['sha256']):
   raise RuntimeError('write content hash mismatch')
  tmp=p.with_name(p.name+'.msagent-'+q['token']+'.tmp')
  with tmp.open('wb') as stream:stream.write(data);stream.flush();os.fsync(stream.fileno())
  os.chmod(tmp,p.stat().st_mode);os.replace(tmp,p)
  # Timestamp-based Python bytecode can otherwise reuse a same-size old file.
  cache=p.parent/'__pycache__'
  for cached in cache.glob(p.stem+'.*.pyc'):cached.unlink()
else:raise RuntimeError('unknown runtime installation action')
print(json.dumps({'root':str(root),'files':{n:sha(p) for n,p in paths.items()},'backup':str(backup)}))
'''


def _envs_serving_python(config):
    """Prefer envs.aisbench_env.python as the recorded serving environment."""
    if not isinstance(config, dict):
        return None
    envs = config.get('envs')
    aisbench = envs.get('aisbench_env') if isinstance(envs, dict) else None
    python = aisbench.get('python') if isinstance(aisbench, dict) else None
    return python.strip() if isinstance(python, str) and python.strip() else None


def _torch_npu_serving_python(config):
    if not isinstance(config, dict):
        return None
    python = config.get('torch_npu_python')
    return python.strip() if isinstance(python, str) and python.strip() else None


def _legacy_serving_python(config):
    """Resolve legacy single-node recipe keys used before environment/2."""
    return _envs_serving_python(config) or _torch_npu_serving_python(config)


def _serving_python(config):
    """Resolve the local serving environment from the recorded recipe.

    Prefer the explicit ``envs.aisbench_env`` entry, then try older
    environment/2 profiles and finally the legacy torch_npu hint. Missing or
    malformed values fall back to ``sys.executable`` instead of aborting the
    run.
    """
    envs_python = _envs_serving_python(config)
    if envs_python:
        return envs_python
    environment = config.get('environment') if isinstance(config, dict) else None
    profiles = environment.get('profiles') if isinstance(environment, dict) else None
    if isinstance(profiles, dict):
        for name in ('aisbench_env', 'cli_runtime'):
            profile = profiles.get(name)
            if isinstance(profile, dict):
                python = profile.get('python')
                if isinstance(python, str) and python.strip():
                    return python.strip()
    return _torch_npu_serving_python(config) or sys.executable


def _plan(context):
    from domain_agents.common.model_service.plan import from_resolved, resources, validate_plan
    config = read_json(Path(context.brief['baseline_reference']['launch']['recipe_ref']))
    grant = context.brief['resource_grant']
    legacy_python = _legacy_serving_python(config)
    serving_python = _serving_python(config)
    if config.get('deployment') is None:
        plan = from_resolved(config, host=grant['nodes'][0]['host'],
                             workspace=str(context.scratch / 'model-service'),
                             lease_seconds=grant['lease_window_s'])
    else:
        plan = validate_plan(config['deployment'])
    nodes, _ = resources(plan)
    if nodes != grant['nodes']:
        raise ContractError('runtime install deployment differs from granted nodes/cards')
    used = {s['node'] for s in plan['services'] if s['role'] != 'router'}
    targets = []
    for node in plan['nodes']:
        if node['id'] not in used:
            continue
        if config.get('deployment') is None:
            node = {**node, 'serving_python': serving_python}
            if legacy_python:
                node['python'] = legacy_python
        targets.append(node)
    if not targets:
        raise ContractError('runtime installation requires a model service target')
    # Promoting an overlay would reproduce the original inheritance bug. A
    # non-default deployment needs an explicit integration before publication.
    for service in plan['services']:
        if service['role'] == 'router':
            continue
        node = next(n for n in targets if n['id'] == service['node'])
        env = {**node.get('env', {}), **service.get('env', {})}
        if env.get('PYTHONPATH'):
            raise ContractError('frozen model service uses PYTHONPATH; default-source promotion is ambiguous')
    return targets


def _rpc(context, node, request):
    from domain_agents.common.model_service.manager import host_command, run
    code = 'import base64;exec(base64.b64decode(' + repr(base64.b64encode(WORKER.encode()).decode()) + '))'
    command = [node.get('serving_python') or node['python'], '-B', '-c', code]
    container = node.get('container')
    if container:
        command = ['docker', 'exec', '-i', container.get('id') or container['name'], *command]
    output = run(host_command(node, command), payload=json.dumps(request), timeout=60)
    return json.loads(output)


def _name(value):
    path = PurePosixPath(value)
    if path.is_absolute() or '..' in path.parts or path.suffix != '.py' or path.parts[0] != 'vllm_ascend':
        raise ContractError('runtime files must be relative vllm_ascend/*.py source paths')
    return path.as_posix()


def capture_runtime(context, files):
    """Freeze each target's actual installed source before isolated experiments."""
    if not isinstance(files, list) or not files or len(set(files)) != len(files):
        raise ContractError('runtime capture requires unique source filenames')
    files = [_name(n) for n in files]
    path = context.writable(context.evidence / 'workflow/runtime-baseline.json')
    old = read_json(path) if path.exists() else {'brief_sha256': digest(context.brief), 'nodes': {}}
    if old['brief_sha256'] != digest(context.brief):
        raise ContractError('runtime baseline belongs to another invocation')
    nodes = _plan(context)
    for node in nodes:
        request = {'action': 'capture', 'files': files, 'backup': node['workspace']}
        found = _rpc(context, node, request)
        previous = old['nodes'].get(node['id'])
        if previous and (previous['root'] != found['root'] or any(
                n in previous['files'] and previous['files'][n] != v for n,v in found['files'].items())):
            raise ContractError('runtime baseline changed; refusing to overwrite original fingerprint')
        old['nodes'][node['id']] = {**found, 'files': {**(previous or {}).get('files', {}), **found['files']}}
    atomic_json(path, old)
    return old


def capture_plan(context, plan):
    """Capture only supported default-package files, before isolated deployment."""
    names = [n for n in plan["files"] if n.startswith("vllm_ascend/") and n.endswith(".py")]
    if names and context.brief.get("resource_grant"):
        return capture_runtime(context, names)


def _jobs(context, result):
    from .artifacts import relative_path
    proposal = read_json(relative_path(context.workspace, result['proposals'][0]))
    baseline = read_json(context.evidence / 'workflow/runtime-baseline.json')
    if baseline['brief_sha256'] != digest(context.brief):
        raise ContractError('runtime installation baseline differs from this brief')
    files = {}
    for entry in proposal['change']['files']:
        parts = PurePosixPath(entry['path']).parts
        if 'vllm_ascend' not in parts:
            raise ContractError('runtime install needs an explicit vllm_ascend source path')
        name = _name('/'.join(parts[parts.index('vllm_ascend'):]))
        if name in files:
            raise ContractError('duplicate runtime install destination')
        data = (entry['content'].encode() if 'content' in entry else
                relative_path(context.workspace, entry['path']).read_bytes())
        if hashlib.sha256(data).hexdigest() != entry['sha256']:
            raise ContractError('delivered runtime file hash differs from proposal')
        files[name] = {'data': base64.b64encode(data).decode(), 'sha256': entry['sha256']}
    jobs = []
    for node in _plan(context):
        original = baseline['nodes'][node['id']]
        request = {'files': {n: {**f, 'baseline_sha256': original['files'][n]} for n,f in files.items()},
                   'root': original['root'], 'token': digest(context.brief)[:16],
                   'backup': str(PurePosixPath(node['workspace']) / 'kernel-install-backups' / digest(context.brief))}
        jobs.append((node, request))
    return proposal, jobs, files


def install_best(context, result, *, rpc=None, completion=None):
    """Publish a validated positive delivery to every default install, or undo it."""
    if not context.brief.get('resource_grant') or result.get('status') not in {'partial','completed'}:
        return None
    from .artifacts import relative_path
    proposal = read_json(relative_path(context.workspace, result['proposals'][0]))
    entries = proposal['change']['files']
    if not entries:
        return None
    proposal, jobs, files = _jobs(context, result)
    call = rpc or (lambda node, req: _rpc(context, node, req))
    receipt = {'brief_sha256': digest(context.brief), 'result_sha256': digest(result),
               'proposal_sha256': digest(proposal), 'state': 'preparing', 'nodes': {},
               'completion': completion, 'writing_nodes': []}
    path = context.writable(context.evidence / 'workflow/runtime-install.json')
    if path.exists():
        previous = read_json(path)
        if previous.get('state') in {'preparing', 'rollback_failed'}:
            raise ContractError('unfinished runtime installation; recover it before another promotion')
        if previous.get('state') == 'installed':
            if any(previous.get(k) != receipt[k] for k in ('brief_sha256','result_sha256','proposal_sha256')):
                raise ContractError('an earlier installed delivery differs; restore it before promoting another result')
            for node, req in jobs:
                observed = call(node, {**req, 'action': 'capture'})
                if observed['root'] != req['root'] or observed['files'] != {n:f['sha256'] for n,f in files.items()}:
                    raise ContractError('previous installed delivery was modified')
            return previous
    atomic_json(path, receipt)
    installed = []
    try:
        # Preflight/backup every target before modifying any target.
        for node, req in jobs:
            call(node, {**req, 'action': 'prepare'})
        for node, req in jobs:
            receipt['writing_nodes'].append(node['id'])
            atomic_json(path, receipt)  # Persist intent before an unknown transport outcome.
            installed.append((node, req))  # Include unknown transport outcomes in undo.
            observed = call(node, {**req, 'action': 'install'})
            if observed['root'] != req['root'] or observed['files'] != {n:f['sha256'] for n,f in files.items()}:
                raise ContractError('installed runtime fingerprint mismatch')
            receipt['nodes'][node['id']] = observed
            atomic_json(path, receipt)
        receipt['state'] = 'installed'
        atomic_json(path, receipt)
    except Exception as exc:
        errors = {}
        for node, req in reversed(installed):
            try:
                restored = call(node, {**req, 'action': 'rollback'})
                if restored['root'] != req['root'] or restored['files'] != {n:f['baseline_sha256'] for n,f in req['files'].items()}:
                    raise ContractError('rollback fingerprint mismatch')
            except Exception as undo:
                errors[node['id']] = str(undo)
        receipt.update(state='rollback_failed' if errors else 'rolled_back', error=str(exc), rollback_errors=errors)
        atomic_json(path, receipt)
        raise ContractError(f'runtime promotion failed; inspect {path}: {exc}; rollback={errors}') from exc
    return receipt


def recover_install(context, *, attempt_id=None, rpc=None):
    """Finish a committed install or undo an interrupted write before checkpoint restore.

    Caller owns the Kernel workspace lock. Never invokes a model or restores source.
    """
    path = context.evidence / 'workflow/runtime-install.json'
    if not path.exists():
        return None
    saved = read_json(path)
    if saved.get('state') == 'rolled_back':
        return None
    if saved.get('state') == 'rollback_failed':
        raise ContractError('runtime rollback failed; automatic checkpoint restore is blocked')
    if saved.get('state') not in {'installed', 'preparing'}:
        raise ContractError('unknown runtime installation state')
    result = read_json(context.result_path)
    proposal, jobs, files = _jobs(context, result)
    expected = {'brief_sha256': digest(context.brief), 'result_sha256': digest(result),
                'proposal_sha256': digest(proposal)}
    if any(saved.get(k) != v for k, v in expected.items()):
        raise ContractError('runtime installation record differs from frozen delivery')
    call = rpc or (lambda node, req: _rpc(context, node, req))
    if saved['state'] == 'installed':
        completion = saved.get('completion')
        # Old installed records can only be recovered with their existing final receipt.
        final = context.evidence / 'invocation_receipt.json'
        if completion is None and final.is_file():
            completion = read_json(final)
        if (not isinstance(completion, dict) or completion.get('result_sha256') != digest(result)
                or completion.get('sdk_status') != 'completed'
                or not completion.get('attempt_id')
                or attempt_id is not None and completion['attempt_id'] != attempt_id):
            raise ContractError('installed delivery lacks a matching successful invocation')
        for node, req in jobs:
            observed = call(node, {**req, 'action': 'capture'})
            if observed['root'] != req['root'] or observed['files'] != {n:f['sha256'] for n,f in files.items()}:
                raise ContractError('installed delivery was modified; checkpoint restore is blocked')
        atomic_json(final, completion)
        return completion
    writing = saved.get('writing_nodes')
    if not isinstance(writing, list) or any(n not in {node['id'] for node, _ in jobs} for n in writing):
        raise ContractError('interrupted installation has no reliable write intent')
    errors = {}
    for node, req in reversed(jobs):
        try:
            observed = call(node, {**req, 'action': 'rollback' if node['id'] in writing else 'capture'})
            if observed['root'] != req['root'] or observed['files'] != {n:f['baseline_sha256'] for n,f in req['files'].items()}:
                raise ContractError('interrupted installation baseline mismatch')
        except Exception as exc:
            errors[node['id']] = str(exc)
    saved.update(state='rollback_failed' if errors else 'rolled_back', rollback_errors=errors)
    atomic_json(path, saved)
    if errors:
        raise ContractError(f'interrupted runtime installation rollback failed: {errors}')
    return None


def verify_installed(context, result, proposal):
    """Read-only verification of an installed runtime receipt and live files."""
    path = context.evidence / 'workflow/runtime-install.json'
    if not path.is_file():
        raise ContractError(
            'kernel delivery has file changes but workflow/runtime-install.json is missing'
        )
    saved = read_json(path)
    expected = {'brief_sha256': digest(context.brief), 'result_sha256': digest(result),
                'proposal_sha256': digest(proposal), 'state': 'installed'}
    if any(saved.get(k) != v for k, v in expected.items()):
        raise ContractError('runtime installation receipt does not match the frozen delivery')
    files = {}
    for entry in (proposal.get('change') or {}).get('files') or []:
        parts = PurePosixPath(entry['path']).parts
        if 'vllm_ascend' not in parts:
            raise ContractError('verification requires an explicit vllm_ascend file path')
        name = _name('/'.join(parts[parts.index('vllm_ascend'):]))
        if name in files:
            raise ContractError('duplicate runtime install destination')
        files[name] = entry['sha256']
    targets = _plan(context)
    nodes = saved.get('nodes')
    if not isinstance(nodes, dict) or set(nodes) != {n['id'] for n in targets}:
        raise ContractError('installation receipt does not cover the deployment')
    for node in targets:
        saved_node = nodes[node['id']]
        if not isinstance(saved_node, dict) or not isinstance(saved_node.get('backup'), str):
            raise ContractError('runtime installation receipt node is incomplete')
        observed = _rpc(context, node, {'action': 'capture', 'files': files,
                                        'backup': saved_node['backup']})
        if (observed.get('root') != saved_node.get('root')
                or observed.get('files') != files or saved_node.get('files') != files):
            raise ContractError('installed candidate fingerprint changed')
    return saved


def validate_delivery(brief, result, run_root):
    """Require installed runtime patches for positive Kernel deliveries."""
    if result.get("status") not in {"completed", "partial"} or not result.get("proposals"):
        return
    from .artifacts import relative_path
    from .context import KernelContext

    context = KernelContext.from_brief(brief, run_root)
    for ref in result["proposals"]:
        proposal = read_json(relative_path(context.workspace, ref))
        if (proposal.get("change") or {}).get("files"):
            verify_installed(context, result, proposal)
