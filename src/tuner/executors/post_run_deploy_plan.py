"""Convert the accepted candidate recipe to AISBench deploy-only plan and bindings."""

import re
import shlex
from itertools import product
from pathlib import Path, PurePosixPath

from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.device_map import validate_device_map
from domain_agents.common.model_service.manager import host_command, run
from tuner.executors import aisbench_baseline, aisbench_pd
from tuner.executors.aisbench_deploy import (
    DEFAULT_DEPENDENCY_TIMEOUT_SEC,
    DEFAULT_IDLE_TIMEOUT_SEC,
    DEFAULT_SMOKE_TIMEOUT_SEC,
    DEFAULT_STARTUP_TIMEOUT_SEC,
    TRUSTED_MODEL_ID,
    _parse_extra_args,
)

_MODEL_COMMAND = re.compile(r'^\s*(?:ASCEND_RT_VISIBLE_DEVICES=[0-9,]+\s+)?(?:exec\s+)?vllm\s+serve\s+', re.M)
_PROXY_COMMAND = re.compile(r'^\s*(?:exec\s+)?python3\s+\$\{PROXY_SCRIPT\}\s+', re.M)
_CONNECTOR = '${PD_KV_CONNECTOR:-MooncakeLayerwiseConnector}'
_PROXY_SELECTOR = '''PD_KV_CONNECTOR="${PD_KV_CONNECTOR:-MooncakeLayerwiseConnector}"
if [ "$PD_KV_CONNECTOR" = "MooncakeLayerwiseConnector" ]; then
    PROXY_SCRIPT="${SCRIPTS_DIR}/load_balance_proxy_layerwise_server_example.py"
else
    PROXY_SCRIPT="${SCRIPTS_DIR}/load_balance_proxy_server_example.py"
fi'''
_WRITE_ASSET = '''import sys
from pathlib import Path
p = Path(sys.argv[1])
if any(part.is_symlink() for part in (p, *p.parents)):
    raise ValueError('archived proxy asset path contains a symlink')
p.parent.mkdir(parents=True, exist_ok=True)
content = sys.stdin.buffer.read()
try:
    with p.open('xb') as stream:
        stream.write(content)
except FileExistsError:
    if p.is_symlink() or p.read_bytes() != content:
        raise ValueError('archived proxy asset changed')
'''


def _archived_command(text, pattern, connector):
    """Split the rendered OptiX template; never evaluate a shell to find argv."""
    matches = list(pattern.finditer(text))
    if len(matches) != 1:
        raise ValueError('Archived OptiX launch has no unique supported model/proxy command')
    match = matches[0]
    bootstrap = text[:match.start()].strip()
    command = text[match.end():].replace('\\\r\n', '').replace('\\\n', '').replace(_CONNECTOR, connector)
    if any(ch in command for ch in ('$', '`', '<%', '{{')):
        raise ValueError('Archived OptiX argv contains unresolved shell expressions')
    # Multiline quoted KV JSON stays a single argument. Unquoted operators or
    # extra commands must not become part of the candidate argv.
    lexer = shlex.shlex(command, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    args = list(lexer)
    if not args or any(arg and set(arg) <= set('();<>|&') for arg in args):
        raise ValueError('Archived OptiX argv contains an unsupported shell operation')
    return bootstrap, args


def _proxy_routes(tokens, peers):
    for role, prefix in [('prefill', 'prefiller'), ('decode', 'decoder')]:
        routes = []
        for suffix in ('hosts', 'ports'):
            flag = f'--{prefix}-{suffix}'
            if tokens.count(flag) != 1:
                raise ValueError(f'Archived OptiX proxy requires {flag}')
            first = tokens.index(flag)
            end = next((i for i in range(first + 1, len(tokens)) if tokens[i].startswith('--')), len(tokens))
            routes.append(tokens[first + 1:end])
            del tokens[first:end]
        route = list(zip(*routes, strict=True))
        expected = {(p['ip'], str(p['port'])): p['id'] for p in peers if p['role'] == role}
        if sorted(route) != sorted(expected):
            raise ValueError(f'Archived OptiX {role} routes do not match AISBench container endpoints')
        yield [expected[pair] for pair in route]


def _binding(target, site, task, local, guard, devices):
    # 对端 worker 没有 msagent，统一用 aisbench_env 探测；与本机 serving 同一入口。
    probe_python = site.get('aisbench_python') or site.get('serving_python') or target.get('python')
    facts = site if local else aisbench_pd._remote_site(target, probe_python)
    work = site['work_root'] if local else target['workspace']
    # self 节点允许不带容器 ID；远端节点必须带完整 ID 与镜像摘要。
    if local:
        container = {'self': True}
        if facts.get('container_id'):
            container['id'] = facts['container_id']
    else:
        container = {'id': facts['container_id'], 'image': facts['image']}
    frozen_map = dict(zip(target['cards'], target['runtime_device_ids'], strict=True))
    mapping = {str(card): frozen_map[card] for card in sorted(devices)}
    if any(int(card) != logical for card, logical in mapping.items()):
        validate_device_map(mapping, devices)
        container['device_id_map'] = mapping
    serving = _serving_python(site, target, local)
    return {
        'host': site.get('host', 'local') if local else target.get('ssh', {}).get('destination', target['host']),
        'work_dir': work, 'container_work_root': work, 'machine_id': facts['machine_id'],
        'guard_root': guard, 'model_paths': {TRUSTED_MODEL_ID: target['model_path']},
        'container': container, **({} if local else {'python': target['python']}),
        **({'serving_python': serving} if serving else {}),
        'deployments': {task: {'network': aisbench_pd._address(facts), 'ports': {}}},
    }


def _serving_python(site, target, local):
    # 两入口是唯一来源：所有节点的 serving 都是 envs.aisbench_env。
    value = str(site.get('aisbench_python') or site.get('serving_python') or '').strip()
    return value if PurePosixPath(value).is_absolute() else ''


def _login_bootstrap(bootstrap, env):
    # OptiX ran the archived setup in bash -l, with the recipe environment
    # inherited before the profile and the archived setup could change it.
    if any(not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', key) for key in env):
        raise ValueError('Candidate environment contains an invalid shell variable name')
    exports = ''.join(f'export {key}={shlex.quote(value)}\n' for key, value in env.items())
    return (exports + 'source /etc/profile\n'
            'for f in ~/.bash_profile ~/.bash_login ~/.profile; do '
            '[ ! -r "$f" ] || { source "$f"; break; }; done\n' + bootstrap)


def _model(service, node, binding, endpoint, connector, files):
    bootstrap = ''
    if files:
        name = PurePosixPath(service['argv'][-1]).name
        bootstrap, argv = _archived_command(files[name], _MODEL_COMMAND, connector)
    else:
        _, argv = aisbench_pd._args(service, ['vllm', 'serve'])
        argv = [service['argv'][2], *argv]
    model, *tokens = argv
    if model != node['model_path']:
        raise ValueError('Candidate model path differs from its frozen target')
    args = _parse_extra_args(tokens, reject_duplicates=True)
    network = binding['deployments'][next(iter(binding['deployments']))]['network']
    aisbench_pd._bind_host(args.pop('host', None), {'network': network}, service)
    http = aisbench_pd._port(args.pop('port', endpoint['port'] if not connector else None), service)
    if (http not in service['ports'] or (not connector and http != endpoint['port'])
            or args.pop('served-model-name', endpoint['model']) != endpoint['model']):
        raise ValueError('Candidate launch differs from its frozen model or HTTP port')
    env = aisbench_pd._launch_env(node, service)
    inherited_env = env
    if service.get('cwd'):
        bootstrap = 'cd ' + shlex.quote(service['cwd']) + '\n' + bootstrap
    if files:
        bootstrap = _login_bootstrap(bootstrap, env)
        env = {}
    devices = service['cards']
    args.setdefault('tensor-parallel-size', 1)
    launch = {'program': 'vllm serve', 'preserve_reference': True, 'args': args, 'env': env,
              'bootstrap': bootstrap}
    ports = {'http': http}
    if connector:
        kv = args.pop('kv-transfer-config', None)
        if (not isinstance(kv, dict) or kv.get('kv_connector') != connector or not kv.get('engine_id')
                or kv.get('kv_role') != ('kv_producer' if service['role'] == 'prefill' else 'kv_consumer')):
            raise ValueError('Candidate KV transfer differs from its frozen PD role or connector')
        launch.update(kv_transfer_config=kv, engine_id=kv['engine_id'])
        ports['kv'] = aisbench_pd._port(kv.get('kv_port'), service)
    reserved = set(ports.values())
    for key in ('HCCL_IF_BASE_PORT', 'ASCEND_BASE_PORT'):
        value = inherited_env.get(key)
        if files:
            literals = re.findall(rf'^export {key}=[\'\"]?(\d+)[\'\"]?\s*$', bootstrap, re.M)
            if literals:
                value = literals[-1]
        if value is not None:
            base = aisbench_pd._port(value, service)
            reserved.update(range(base, base + (len(devices) if key == 'ASCEND_BASE_PORT' else 1)))
    if 'data-parallel-rpc-port' in args:
        reserved.add(aisbench_pd._port(args['data-parallel-rpc-port'], service))
    if not reserved <= set(node['ports']):
        raise ValueError('Candidate launch uses a port outside the frozen grant')
    return launch, devices, ports, reserved


def prepare(root, resolved, payloads, connector, task):
    """Build a bound deployment for the accepted candidate, without starting it."""
    site = aisbench_baseline._site(root, resolved)
    recipe = resolved['deployment']
    if recipe['mechanism'] == 'distributed':
        if payloads:
            raise ValueError('Distributed verification does not support archived launch overrides')
        from tuner.executors import aisbench_colocated

        plan, bindings = aisbench_colocated.build_plan_bindings(resolved, site, task)
        node_bindings = bindings['nodes']
        control = next(key for key, bound in node_bindings.items()
                       if (bound.get('container') or {}).get('self') is True)
        control_targets = {key: {'host': bound['host'], 'allowed_root': bound['work_dir'],
                                 'root': str(PurePosixPath(bound['work_dir']) / task),
                                 'python': (site.get('cli_runtime_python') or site.get('python'))
                                           if key == control
                                           else (site.get('aisbench_python') or site.get('serving_python')),
                                 **({} if key == control else {'container': bound['container']})}
                           for key, bound in node_bindings.items()}
        control_config = {'tasks': {task: {**control_targets.pop(control), 'self': True, 'nodes': control_targets}}}
        return plan, bindings, control_config, []
    pd = recipe['mechanism'] == 'pd_disaggregated'
    targets = {node['id']: node for node in recipe['nodes']}
    models = [s for s in recipe['services'] if s['role'] != 'router']
    if not pd and (recipe['mechanism'] != 'single' or len(targets) != 1 or len(models) != 1):
        raise ValueError('Verification deployment must be single, PD or dual-host distributed')
    if pd and ({m['role'] for m in models} != {'prefill', 'decode'} or not connector):
        raise ValueError('Verification PD requires Prefill, Decode and a frozen KV connector')
    endpoint = recipe['endpoint']
    public = next(s for s in recipe['services'] if s['id'] == endpoint['service'])
    try:
        control = aisbench_pd.local_node_id(targets, site, resolved.get('deployment_probe_hosts'))
    except aisbench_pd.TranslateError as error:
        raise ValueError(str(error)) from error
    guard = resolved['aisbench_args'].get('pd_guard_root', '/var/lib/deploy-eval-v2/guard') if pd else site['guard_root']
    placed = {key: {card for service in models if service['node'] == key for card in service['cards']}
              for key in targets}
    bindings = {key: _binding(node, site, task, key == control, guard, placed[key])
                for key, node in targets.items()}
    control_targets = {key: {'host': bound['host'], 'allowed_root': bound['work_dir'],
                             'root': str(PurePosixPath(bound['work_dir']) / task),
                             'python': (site.get('cli_runtime_python') or site.get('python'))
                                       if key == control
                                       else (site.get('aisbench_python') or site.get('serving_python')),
                             **({} if key == control else {'container': bound['container']})}
                       for key, bound in bindings.items()}
    control_config = {'tasks': {task: {**control_targets.pop(control), 'self': True, 'nodes': control_targets}}}
    instances, peers, assets, connections = [], [], [], {}
    allocated = {key: set() for key in targets}

    def add(service, role, launch, devices, ports, reserved):
        key, node = service['id'], service['node']
        # Shared TCP knobs (for example one DP RPC endpoint) are claimed once
        # per node. HTTP/KV remain named, per-instance ports in the AISBench plan.
        if set(ports.values()) & allocated[node] or len(set(ports.values())) != len(ports):
            raise ValueError('Candidate instances overlap on an HTTP or KV port')
        ports.update({f'extra-{port}': port for port in sorted(reserved - set(ports.values()) - allocated[node])})
        allocated[node].update(ports.values())
        bindings[node]['deployments'][task]['ports'][key] = ports
        checks = {'health': aisbench_pd._health_path(service, ports['http'])}
        if role != 'proxy':
            checks.update(metrics='/metrics', prefix_cache_reset='/reset_prefix_cache')
        instances.append({'id': key, 'role': role, 'placement': {'node': node, 'devices': devices},
                          'launch': launch, 'ports': dict.fromkeys(ports, 1), 'checks': checks})

    for service in models:
        node = service['node']
        role = service['role'] if pd else 'mixed'
        launch, devices, ports, reserved = _model(service, targets[node], bindings[node], endpoint,
                                                  connector, payloads.get(service['id']))
        peers.append({'id': service['id'], 'role': role, 'port': ports['http'],
                      'ip': bindings[node]['deployments'][task]['network']['ip']})
        add(service, role, launch, devices, ports, reserved)
    if pd:
        node = public['node']
        files = payloads.get(public['id'])
        if files:
            name = PurePosixPath(public['argv'][-1]).name
            bootstrap, tokens = _archived_command(files[name], _PROXY_COMMAND, connector)
            bootstrap, marker, selector = bootstrap.rpartition('\nSCRIPTS_DIR=')
            directory, _, selector = selector.partition('\n')
            if (not marker or directory.strip() != '"$(cd "$(dirname "$0")" && pwd)"'
                    or selector.split() != _PROXY_SELECTOR.split()):
                raise ValueError('Archived OptiX proxy does not select its packaged Python program')
            proxy = ('load_balance_proxy_layerwise_server_example.py' if connector == 'MooncakeLayerwiseConnector'
                     else 'load_balance_proxy_server_example.py')
            path = str(PurePosixPath(bindings[node]['container_work_root']) / task / 'proxy' / proxy)
            assets.append((targets[node], node == control, path, files[proxy]))
        else:
            path, tokens = aisbench_pd._args(public, ['python3'])
            bootstrap = 'cd ' + shlex.quote(public['cwd']) if public.get('cwd') else ''
        prefill, decode = _proxy_routes(tokens, peers)
        args = _parse_extra_args(tokens, reject_duplicates=True)
        aisbench_pd._bind_host(args.pop('host', None), {'network': bindings[node]['deployments'][task]['network']}, public)
        if aisbench_pd._port(args.pop('port', None), public) != endpoint['port']:
            raise ValueError('Candidate proxy port differs from its frozen endpoint')
        bindings[node]['paths'] = {'proxy_program': path}
        env = aisbench_pd._launch_env(targets[node], public)
        if files:
            bootstrap, env = _login_bootstrap(bootstrap, env), {}
        launch = {'adapter': 'external_pd_proxy', 'args': args, 'bootstrap': bootstrap, 'env': env}
        serving = _serving_python(site, targets[node], node == control)
        if serving:
            launch['python'] = serving
        add(public, 'proxy', launch, [], {'http': endpoint['port']}, set())
        connections = {'routing': [{'proxy': public['id'], 'prefillers': prefill, 'decoders': decode}],
                       'kv_transfer': [{'producer': p, 'consumer': d, 'connector': connector}
                                       for p, d in product(prefill, decode)]}
    plan = {'schema_version': '1.0', 'task_id': task, 'intent': 'deploy', 'unresolved': [],
            'deployment': {'id': task, 'topology': 'pd' if pd else 'colocated',
                           'model': {'id': TRUSTED_MODEL_ID, 'served_name': endpoint['model']},
                           'runtime': {'mode': 'existing_container'}, 'instances': instances,
                           'connections': connections, 'endpoint': {'instance': public['id'], 'port': 'http'}},
            'policy': {'idle_timeout_seconds': DEFAULT_IDLE_TIMEOUT_SEC, 'on_idle': 'keep_service',
                       'on_failure': 'release_owned'},
            'execution': {'startup_timeout_seconds': int(recipe.get('health_timeout_seconds') or
                          resolved.get('kernel', {}).get('health_timeout_sec') or DEFAULT_STARTUP_TIMEOUT_SEC),
                          'smoke_timeout_seconds': DEFAULT_SMOKE_TIMEOUT_SEC,
                          'dependency_timeout_seconds': DEFAULT_DEPENDENCY_TIMEOUT_SEC,
                          'proxy_start_after_models_healthy': True, 'enable_cache_reset_api': False, 'max_retries': 0}}
    return plan, {'schema_version': '1.0', 'task_id': task, 'nodes': bindings}, control_config, assets


def stage_assets(assets, *, timeout):
    # AISBench binds a pre-existing proxy program; the verifier supplies the
    # exact archived asset at that path. No service is started by this transfer.
    for node, local, path, content in assets:
        if local:
            target = Path(path)
            if any(part.is_symlink() for part in (target, *target.parents)):
                raise ValueError('Archived proxy asset path contains a symlink')
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                with target.open('xb') as stream:
                    stream.write(content.encode())
            except FileExistsError:
                if target.is_symlink() or target.read_bytes() != content.encode():
                    raise ValueError('Archived proxy asset changed') from None
        else:
            command = ['docker', 'exec', '-i', node['container']['id'], node['python'], '-c', _WRITE_ASSET, path]
            run(host_command(node, command), payload=content, timeout=timeout)
