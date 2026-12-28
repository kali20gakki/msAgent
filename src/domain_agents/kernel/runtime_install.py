"""Promote a reviewed Python operator patch to the frozen deployment's install.

Experiments remain isolated. Capture default imports before editing; promote only
the delivered best after cleanup/review, with per-node compare-and-swap and undo.
"""
from __future__ import annotations

import base64
import hashlib
import json
import logging
import re
import sys
from pathlib import Path, PurePosixPath

from tuner.domains.result import delivery_status

from .context import digest
from .contracts import ContractError, atomic_json, read_json

log = logging.getLogger(__name__)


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
                             lease_seconds=grant.get('lease_window_s'))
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


def _runtime_name(path):
    parts = PurePosixPath(path).parts
    if 'vllm_ascend' not in parts:
        raise ContractError('runtime install needs an explicit vllm_ascend source path')
    return _name('/'.join(parts[parts.index('vllm_ascend'):]))


def _jobs(context, proposal):
    from .artifacts import relative_path
    from .state_machine.snapshots import SnapshotStore

    snapshots = SnapshotStore(context.workspace / 'states')
    try:
        best = snapshots.manifest('verified_best') if snapshots.exists('verified_best') else None
    except (OSError, ContractError) as exc:
        log.warning("无法读取 verified_best，继续使用实际交付文件：%s", exc)
        best = None
    path = context.evidence / 'workflow/runtime-baseline.json'
    baseline = read_json(path) if path.exists() else {'brief_sha256': digest(context.brief), 'nodes': {}}
    if baseline['brief_sha256'] != digest(context.brief):
        raise ContractError('runtime installation baseline differs from this brief')
    files = {}
    for entry in proposal['change']['files']:
        name = _runtime_name(entry['path'])
        if name in files:
            raise ContractError('duplicate runtime install destination')
        data = (entry['content'].encode() if 'content' in entry else
                relative_path(context.workspace, entry['path']).read_bytes())
        checksum = hashlib.sha256(data).hexdigest()
        if checksum != str(entry.get('sha256')).lower():
            log.warning("%s 交付 sha256 缺失或不一致，使用实算值 %s 安装", name, checksum)
        if best is not None and best.get(entry['path'], best.get(name)) != checksum:
            log.warning("%s 实际内容与 verified_best 不一致或未在快照内，按实际内容 %s 安装", name, checksum)
        files[name] = {'data': base64.b64encode(data).decode(), 'sha256': checksum}
    jobs = []
    recovered = False
    for node in _plan(context):
        original = baseline['nodes'].get(node['id'])
        known = original['files'] if original else {}
        missing = files.keys() - known.keys()
        if missing:
            # The isolated original predates optimization. Never use the live
            # hash as the expected value: prepare still checks each node.
            manifest = snapshots.manifest('original')
            print(f"kernel install warning: {node['id']} missing runtime baseline for "
                  f"{sorted(missing)}, using original snapshot", file=sys.stderr)
            if not original:
                original = _rpc(context, node, {'action': 'capture', 'files': list(files),
                                                 'backup': node['workspace']})
            original = {**original, 'files': {**known, **{n: manifest[n] for n in missing}}}
            baseline['nodes'][node['id']] = original
            recovered = True
        request = {'files': {n: {**f, 'baseline_sha256': original['files'][n]} for n,f in files.items()},
                   'root': original['root'], 'token': digest(context.brief)[:16],
                   'backup': str(PurePosixPath(node['workspace']) / 'kernel-install-backups' / digest(context.brief))}
        jobs.append((node, request))
    if recovered:
        atomic_json(context.writable(path), baseline)
    return jobs, files


def install_best(context, result, *, rpc=None, completion=None):
    """Publish a validated positive delivery to every default install, or undo it."""
    if not context.brief.get('resource_grant') or delivery_status(result) not in {'partial','completed'}:
        return None
    from .artifacts import delivery_refs, relative_path
    proposal = read_json(relative_path(context.workspace, delivery_refs(context, result)[0]))
    entries = proposal['change'].get('files')
    if not entries:
        return None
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
            _check_installed(context, result, proposal, previous, rpc=rpc)
            return previous
    jobs, files = _jobs(context, proposal)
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
    from .artifacts import delivery_refs, relative_path
    proposal = read_json(relative_path(context.workspace, delivery_refs(context, result)[0]))
    call = rpc or (lambda node, req: _rpc(context, node, req))
    if saved['state'] == 'installed':
        completion = saved.get('completion')
        # Old installed records can only be recovered with their existing final receipt.
        final = context.evidence / 'invocation_receipt.json'
        if completion is None and final.is_file():
            completion = read_json(final)
        if (not isinstance(completion, dict) or completion.get('sdk_status') != 'completed'
                or not completion.get('attempt_id')
                or attempt_id is not None and completion['attempt_id'] != attempt_id):
            raise ContractError('installed delivery lacks a matching successful invocation')
        if completion.get('result_sha256') != digest(result):
            log.warning("已安装，调用回执 result_sha256 与当前结果不一致，保留成功记录")
        _check_installed(context, result, proposal, saved, rpc=rpc)
        atomic_json(final, completion)
        return completion
    # An interrupted write still needs the exact original job for rollback.
    if _receipt_differences(context, result, proposal, saved):
        raise ContractError('runtime installation record differs from frozen delivery')
    jobs, _ = _jobs(context, proposal)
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


def _receipt_differences(context, result, proposal, saved):
    expected = {'brief_sha256': digest(context.brief), 'result_sha256': digest(result),
                'proposal_sha256': digest(proposal)}
    return [key for key, value in expected.items() if saved.get(key) != value]


def _check_installed(context, result, proposal, saved, *, rpc=None):
    """Already installed. Only positive evidence of changed deployed code invalidates it."""
    differences = _receipt_differences(context, result, proposal, saved)
    if differences:
        log.warning("已安装，回执摘要 %s 不一致，按安装时记录的文件实算值复核", differences)
    try:
        targets = _plan(context)
    except Exception as exc:
        log.warning("已安装，无法读取部署计划进行复核：%s", exc)
        return
    nodes = saved.get('nodes')
    if not isinstance(nodes, dict):
        nodes = {}
    if set(nodes) != {node['id'] for node in targets}:
        log.warning("已安装，回执节点信息不完整，仅核对有记录的节点")
    for node in targets:
        node_id = node['id']
        recorded = nodes.get(node_id)
        files = recorded.get('files') if isinstance(recorded, dict) else None
        if not isinstance(files, dict) or not files:
            log.warning("已安装，节点 %s 缺少安装时的实算哈希，无法复核", node_id)
            continue
        # A capture is read-only. Use only the node's installed hashes, never
        # the proposal's claimed hashes or a potentially cleaned-up workspace.
        backup = recorded.get('backup')
        if not isinstance(backup, str) or not backup:
            log.warning("节点 %s 安装回执缺少备份路径，按实际安装目录和文件哈希复核", node_id)
            backup = node.get('workspace') or '.'
        try:
            request = {'action': 'capture', 'files': {_name(k): v for k, v in files.items()}, 'backup': backup}
            observed = rpc(node, request) if rpc else _rpc(context, node, request)
        except Exception as exc:
            log.warning("已安装，节点 %s 只读复核未完成：%s", node_id, exc)
            continue
        actual = observed.get('files') if isinstance(observed, dict) else None
        if not isinstance(actual, dict):
            log.warning("已安装，节点 %s 未返回可核实的文件信息", node_id)
            continue
        if not recorded.get('root') or observed.get('root') != recorded.get('root'):
            log.warning("已安装，节点 %s 回执目录与当前环境不一致，继续核对文件内容", node_id)
        for name, expected in files.items():
            current = actual.get(name)
            # An incomplete echo is not evidence that the installed code changed.
            if not all(isinstance(v, str) and re.fullmatch(r'[0-9a-fA-F]{64}', v) for v in (current, expected)):
                log.warning("已安装，节点 %s 的 %s 哈希信息不完整，无法确认是否变化", node_id, name)
            elif current.lower() != expected.lower():
                raise ContractError(f'installed candidate fingerprint changed: {node_id}/{name} was modified')


def verify_installed(context, result, proposal):
    """Read-only verification of an installed runtime receipt and live files."""
    path = context.evidence / 'workflow/runtime-install.json'
    if not path.is_file():
        raise ContractError(
            'kernel delivery has file changes but workflow/runtime-install.json is missing'
        )
    saved = read_json(path)
    if saved.get('state') != 'installed':
        raise ContractError('runtime installation receipt does not confirm installation')
    _check_installed(context, result, proposal, saved)
    return saved


def validate_delivery(brief, result, run_root):
    """Require installed runtime patches for positive Kernel deliveries."""
    if delivery_status(result) not in {"completed", "partial"} or not result.get("proposals"):
        return
    from .artifacts import delivery_refs, relative_path
    from .context import KernelContext

    context = KernelContext.from_brief(brief, run_root)
    for ref in delivery_refs(context, result):
        proposal = read_json(relative_path(context.workspace, ref))
        if (proposal.get("change") or {}).get("files"):
            verify_installed(context, result, proposal)
