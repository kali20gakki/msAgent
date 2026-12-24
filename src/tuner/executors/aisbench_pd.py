"""Translate an explicit Tuner PD recipe without executing its service commands."""

from __future__ import annotations

import copy
import ipaddress
import json
import posixpath
import re
import shlex
from pathlib import PurePosixPath
from urllib.parse import urlsplit

from domain_agents.common.model_service.manager import host_command, run
from domain_agents.common.model_service.plan import validate_plan
from tuner.executors.aisbench_deploy import (
    DEFAULT_DEPENDENCY_TIMEOUT_SEC,
    DEFAULT_IDLE_TIMEOUT_SEC,
    DEFAULT_SMOKE_TIMEOUT_SEC,
    DEFAULT_STARTUP_TIMEOUT_SEC,
    TRUSTED_MODEL_ID,
    TranslateError,
    _parse_extra_args,
)

# Read the default interface and its IPv4 from the same container namespace.
_NETWORK_PROBE = """
import fcntl, json, socket, struct
with open('/proc/net/route') as routes:
    interface = next(row.split()[0] for row in routes.readlines()[1:] if row.split()[1] == '00000000')
with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
    ip = socket.inet_ntoa(fcntl.ioctl(sock.fileno(), 0x8915, struct.pack('256s', interface.encode()))[20:24])
try:
    with open('/etc/machine-id', encoding='ascii') as source:
        machine_id = source.read().strip()
except (OSError, UnicodeError):
    machine_id = ''
from jsonschema import Draft202012Validator
print(json.dumps(dict(ip=ip, interface=interface, machine_id=machine_id, hostname=socket.gethostname())))
"""


def validate_recipe(resolved):
    """Check the PD topology and command shape without probing or compiling."""
    plan = validate_plan(resolved['deployment'])
    if plan['mechanism'] != 'pd_disaggregated':
        raise TranslateError('AISBench BASELINE 只支持单机混部或 PD；无法转换 ' + plan['mechanism'])
    models = [s for s in plan['services'] if s['role'] in {'prefill', 'decode'}]
    routers = [s for s in plan['services'] if s['role'] == 'router']
    if (len(plan['nodes']) not in (1, 2) or len(models) != 2 or len(routers) != 1
            or len(plan['services']) != 3 or {s['role'] for s in models} != {'prefill', 'decode'}):
        raise TranslateError('当前 AISBench PD 适配要求一组 Prefill、Decode、router，分布在一台或两台机器')
    for model in models:
        _args(model, ['vllm', 'serve'])
    _router_args(routers[0])
    return plan, models, routers[0]


_PYTHON_BIN_RE = re.compile(r"^python(?:\d+(?:\.\d+)*)?$")


def _args(service, prefix):
    values = service['argv']
    if values[:len(prefix)] != prefix or len(values) <= len(prefix):
        raise TranslateError(f"{service['id']}: 请提供显式启动 argv，不能转换 shell 包装脚本")
    return values[len(prefix)], values[len(prefix) + 1:]


def _router_args(service):
    values = service['argv']
    if len(values) < 2 or not _PYTHON_BIN_RE.fullmatch(PurePosixPath(str(values[0])).name):
        raise TranslateError(f"{service['id']}: 请提供显式启动 argv，不能转换 shell 包装脚本")
    return values[1], values[2:]


def local_node_id(targets, site, probe_hosts=None, *, label='PD'):
    """Find the frozen target whose container hosts this process.

    The self node is never re-entered through docker, so it needs no container
    ID. Identify it by explicit ID when available, then a single-target recipe,
    then the hostname probed inside each node container during preflight.
    """
    container_id = str((site or {}).get('container_id') or '').strip()
    if container_id:
        matched = [key for key, node in targets.items()
                   if (node.get('container') or {}).get('id') == container_id]
        if len(matched) == 1:
            return matched[0]
        # 目标声明了容器 ID 却都与现场不符，说明配方与当前容器不是同一套，
        # 不能靠单目标/hostname 回退掩盖；目标完全未声明 ID 时才允许继续回退。
        if any((node.get('container') or {}).get('id') for node in targets.values()):
            raise TranslateError(f'当前容器 ID 不在 {label} 目标中，无法确定控制节点')
    if len(targets) == 1:
        return next(iter(targets))
    host = str((site or {}).get('host') or '').strip()
    hosts = probe_hosts or {}
    matched = [key for key in targets if host and hosts.get(key) == host]
    if len(matched) == 1:
        return matched[0]
    raise TranslateError(f'无法确定 Tuner 所在的 {label} 目标容器：容器 ID 缺失且 hostname 不唯一')


def _remote_site(node, python):
    if node['transport'] != 'ssh' or node.get('ssh', {}).get('port', 22) != 22:
        raise TranslateError(f"{node['id']}: AISBench 远端要求 SSH；非默认端口请用 SSH 配置别名")
    container = node.get('container') or {}
    if not container.get('id'):
        raise TranslateError(f"{node['id']}: 缺少预检冻结的容器 ID")
    docker = ['docker', 'inspect', '--type', 'container', container['id']]
    info, = json.loads(run(host_command(node, docker)))
    if info['Id'] != container['id'] or not info['State']['Running']:
        raise TranslateError(f"{node['id']}: 预检容器身份已变或未运行")
    facts = json.loads(run(host_command(node, [
        'docker', 'exec', container['id'], python, '-c', _NETWORK_PROBE,
    ])))
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.identity import derive_hostname_id

    machine_id = facts['machine_id']
    if not re.fullmatch('[a-f0-9]{32}', machine_id):
        if not facts['hostname'].strip():
            raise TranslateError(f"{node['id']}: 容器 machine-id 和 hostname 均不可用")
        machine_id = derive_hostname_id(facts['hostname'].strip())
    return {**facts, 'container_id': info['Id'], 'image': info['Image'], 'machine_id': machine_id}


def _address(facts):
    ip = ipaddress.IPv4Address(facts['ip'])
    if (ip.is_loopback or ip.is_unspecified or ip.is_multicast or ip.is_link_local
            or not facts['interface'] or facts['interface'] == 'docker0'
            or not re.fullmatch(r'[0-9a-f]{32}', facts['machine_id'])):
        raise TranslateError('PD 部署缺少可用的容器 IPv4、网卡或 machine-id')
    return {'ip': str(ip), 'interface': facts['interface']}


def _health_path(service, http):
    readiness = service['readiness']
    url = urlsplit(readiness.get('url', ''))
    if readiness['kind'] != 'http' or url.port != http or url.query or url.fragment or not url.path:
        raise TranslateError(f"{service['id']}: 需要指向其 HTTP 端口的明确健康检查 URL")
    return url.path


def _port(value, service):
    if isinstance(value, bool) or not re.fullmatch(r'[1-9][0-9]*', str(value)) or not 1 <= int(value) <= 65535:
        raise TranslateError(f"{service['id']}: 无法确定 HTTP/KV 端口")
    return int(value)


def _launch_env(node, service):
    return {**node.get('env', {}), **service.get('env', {})}


def _launch_cwd(launch, service):
    if service.get('cwd'):
        launch['bootstrap'] = 'cd ' + shlex.quote(service['cwd'])


def _bind_host(value, node, service):
    if value not in (None, '0.0.0.0', '127.0.0.1', node['network']['ip']):
        raise TranslateError(f"{service['id']}: 冻结监听地址与 AISBench 容器 IP 不一致")


def _model_instance(service, node, target, served):
    model, tokens = _args(service, ['vllm', 'serve'])
    if model != node['model_paths'][TRUSTED_MODEL_ID]:
        raise TranslateError(f"{service['id']}: 模型路径与节点冻结配置不一致")
    args = _parse_extra_args(tokens, reject_duplicates=True)
    _bind_host(args.pop('host', None), node, service)
    http = _port(args.pop('port', None), service)
    if args.pop('served-model-name', model) != served:
        raise TranslateError(f"{service['id']}: served-model-name 与公共端点不一致")
    kv = args.pop('kv-transfer-config', None)
    role = service['role']
    if (not isinstance(kv, dict) or kv.get('kv_role') != ('kv_producer' if role == 'prefill' else 'kv_consumer')
            or not isinstance(kv.get('kv_connector'), str) or not kv['kv_connector']
            or not isinstance(kv.get('engine_id'), str) or not kv['engine_id']):
        raise TranslateError(f"{service['id']}: 需要显式的 KV connector、角色、端口和 engine_id")
    ports = {'http': http, 'kv': _port(kv.get('kv_port'), service)}
    if 'data-parallel-rpc-port' in args:
        ports['rpc'] = _port(args['data-parallel-rpc-port'], service)
    env = _launch_env(target, service)
    # preserve_reference 下 AISBench 编译器不会补网络环境；多网卡宿主上 HCCL
    # 自动选网卡会失败，必须按节点网络显式绑定。显式冲突值直接拒绝。
    network = node['network']
    binding = {'HCCL_IF_IP': network['ip'], 'VLLM_HOST_IP': network['ip'],
               'GLOO_SOCKET_IFNAME': network['interface'],
               'TP_SOCKET_IFNAME': network['interface'],
               'HCCL_SOCKET_IFNAME': network['interface']}
    for key, value in binding.items():
        if key in env and str(env[key]) != value:
            raise TranslateError(f"{service['id']}: {key} 与节点网络绑定不一致")
        env[key] = value
    if 'HCCL_IF_BASE_PORT' in env:
        ports['hccl'] = _port(env['HCCL_IF_BASE_PORT'], service)
    if len(set(ports.values())) != len(ports) or set(ports.values()) != set(service['ports']):
        raise TranslateError(f"{service['id']}: 启动端口与冻结的服务端口不一致")
    devices = service['cards']
    tp = args.pop('tensor-parallel-size', 1)
    dp = args.get('data-parallel-size', 1)
    pcp = args.get('prefill-context-parallel-size', 1)
    if any(type(value) is not int or value < 1 for value in (tp, dp, pcp)) or tp * dp * pcp != len(devices):
        raise TranslateError(f"{service['id']}: TP × DP × PCP 必须等于实例获配的容器卡数")
    if service.get('depends_on'):
        raise TranslateError(f"{service['id']}: AISBench 不支持模型实例的自定义启动依赖")
    legacy_readiness_model = service['readiness'].get('model', served)
    if legacy_readiness_model != served:
        raise TranslateError(f"{service['id']}: 健康检查的模型名与公共端点不一致")
    launch = {'program': 'vllm serve', 'preserve_reference': True, 'engine_id': kv['engine_id'],
              'kv_transfer_config': kv, 'args': {**args, 'tensor-parallel-size': tp}, 'env': env}
    _launch_cwd(launch, service)
    checks = {'health': _health_path(service, http), 'metrics': '/metrics',
              'prefix_cache_reset': '/reset_prefix_cache'}
    return args, devices, ports, launch, checks, kv['kv_connector']


def _proxy_instance(service, node, target, peers, endpoint):
    script, tokens = _router_args(service)
    if not PurePosixPath(script).is_absolute() and service.get('cwd'):
        script = posixpath.normpath(f"{service['cwd']}/{script}")
    if not PurePosixPath(script).is_absolute() or not script.endswith('.py'):
        raise TranslateError(f"{service['id']}: 需要 AISBench 兼容的绝对 Python proxy 程序路径")
    args = _parse_extra_args(tokens, reject_duplicates=True)
    _bind_host(args.pop('host', None), node, service)
    http = _port(args.pop('port', None), service)
    if (service['cards'] or service['ports'] != [http] or endpoint['port'] != http
            or endpoint['service'] != service['id'] or set(service.get('depends_on', [])) != {p['id'] for p in peers}):
        raise TranslateError('PD router 必须是无卡的公共端点，并依赖 Prefill 和 Decode')
    for peer in peers:
        prefix = 'prefiller' if peer['role'] == 'prefill' else 'decoder'
        source_host = peer['ip']
        if (str(args.pop(prefix + '-hosts', None)) != source_host
                or args.pop(prefix + '-ports', None) != peer['port']):
            raise TranslateError(f"{service['id']}: {prefix} 地址与 AISBench 实际绑定不一致")
    node['paths'] = {'proxy_program': script}
    launch = {'adapter': 'external_pd_proxy', 'args': args, 'env': _launch_env(target, service)}
    _launch_cwd(launch, service)
    checks = {'health': _health_path(service, http)}
    if endpoint.get('health_path', checks['health']) != checks['health']:
        raise TranslateError('PD 入口健康路径与 router 配方不一致')
    return args, [], {'http': http}, launch, checks


def prepare(resolved, site, task_id):
    """Return the PD top-input and exact deployment plan/bindings for the agent."""
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.device_map import validate_device_map

    plan, models, router = validate_recipe(resolved)
    targets = {n['id']: n for n in plan['nodes']}
    control = local_node_id(targets, site, resolved.get('deployment_probe_hosts'))
    settings = resolved.get('aisbench_args', {})
    guard_root = settings.get('pd_guard_root', '/var/lib/deploy-eval-v2/guard')
    if (not isinstance(guard_root, str) or not PurePosixPath(guard_root).is_absolute()
            or guard_root == '/' or '..' in PurePosixPath(guard_root).parts):
        raise TranslateError('aisbench.pd_guard_root 必须是部署现场共享的绝对守卫目录')
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2 import environments

    profiles = (resolved.get('environment') or {}).get('profiles') or {}
    # top_input.envs 只承载解释器与 environment；profiles 里的 aisbench 由调用方派生。
    envs = {}
    for name in environments.PROFILE_NAMES:
        entry = dict(profiles.get(name) or {})
        allowed = {'python'} if name == environments.CLI_RUNTIME else {'python', 'environment'}
        envs[name] = {key: value for key, value in entry.items() if key in allowed}
    cli_python = environments.python(envs, environments.CLI_RUNTIME)
    aisbench_python = environments.python(envs, environments.AISBENCH_ENV)
    if not cli_python or not aisbench_python:
        raise TranslateError('PD 派单缺少 envs.cli_runtime / envs.aisbench_env 解释器')
    for name, value in (('cli_runtime', cli_python), ('aisbench_env', aisbench_python)):
        if not PurePosixPath(value).is_absolute():
            raise TranslateError(f'{name} python 必须是容器内绝对路径')
    nodes, bindings = {}, {}
    for key, target in targets.items():
        local = key == control
        # 控制节点 worker 复用 msagent（cli_runtime）；对端没有 msagent，统一用 aisbench_env。
        node_python = environments.node_python(envs, key, control)
        facts = site if local else _remote_site(target, node_python)
        host = site.get('host', 'local') if local else target.get('ssh', {}).get('destination', target['host'])
        root = site['work_root'] if local else target['workspace']
        container_root = root
        # self 节点允许不带容器 ID；远端节点必须带完整 ID 与镜像摘要。
        if local:
            container = {'self': True}
            if facts.get('container_id'):
                container['id'] = facts['container_id']
        else:
            container = {'id': facts['container_id'], 'image': facts['image']}
        if target['cards'] != target['runtime_device_ids']:
            device_map = dict(zip(map(str, target['cards']), target['runtime_device_ids'], strict=True))
            try:
                validate_device_map(device_map, target['cards'])
            except ValueError as exc:
                raise TranslateError(f'{key}: 宿主与容器卡号映射无法交给 AISBench: {exc}') from exc
            container['device_id_map'] = device_map
        if PurePosixPath(guard_root).is_relative_to(root):
            raise TranslateError(f'{key}: 守卫目录不能放在任务工作根内')
        paths = {TRUSTED_MODEL_ID: target['model_path']}
        network = _address(facts)
        nodes[key] = {'host': host, 'allowed_root': root, 'guard_root': guard_root,
                      'model_paths': paths,
                      'container': container, 'container_work_root': container_root, 'network': network,
                      'machine_id': facts['machine_id'],
                      'authorization': {'preempt_other_processes': False, 'create_work_root': True}}
        bindings[key] = {'host': host, 'work_dir': root, 'guard_root': guard_root,
                         'model_paths': paths, 'container': container, 'container_work_root': container_root,
                         'python': node_python, 'serving_python': aisbench_python,
                         'machine_id': facts['machine_id'],
                         'deployments': {task_id: {'network': network, 'ports': {}}}}
    if len({node['machine_id'] for node in bindings.values()}) != len(nodes):
        raise TranslateError('PD 两个目标不能使用相同的 machine-id')
    if len({node['network']['ip'] for node in nodes.values()}) != len(nodes):
        raise TranslateError('PD 两侧容器 IP 必须不同且互通')

    top_instances, instances, peers, connectors = [], [], [], set()
    served = plan['endpoint']['model']
    for service in (*models, router):
        node_id, key = service['node'], service['id']
        node = nodes[node_id]
        role = 'proxy' if service is router else service['role']
        if role == 'proxy':
            args, devices, ports, launch, checks = _proxy_instance(service, node, targets[node_id], peers, plan['endpoint'])
            # Proxy runs in aisbench_env (the serving unit), not the node runtime venv.
            launch['python'] = aisbench_python
            bindings[node_id]['paths'] = node['paths']
        else:
            args, devices, ports, launch, checks, connector = _model_instance(service, node, targets[node_id], served)
            connectors.add(connector)
            peers.append({'id': key, 'role': role, 'ip': node['network']['ip'], 'port': ports['http']})
        top = {'id': key, 'node': node_id, 'role': role, 'args': args,
               'ports': {name: value for name, value in ports.items() if name != 'hccl'}}
        if devices:
            top['devices'] = devices
        top_instances.append(top)
        instances.append({'id': key, 'role': role, 'placement': {'node': node_id, 'devices': devices},
                          'launch': launch, 'ports': dict.fromkeys(ports, 1), 'checks': checks})
        bindings[node_id]['deployments'][task_id]['ports'][key] = ports
    for key, target in targets.items():
        claimed = [device for item in top_instances if item['node'] == key for device in item.get('devices', [])]
        if sorted(claimed) != sorted(target['cards']):
            raise TranslateError(f'{key}: AISBench 实例设备与冻结节点卡分配不一致')
    if len(connectors) != 1:
        raise TranslateError('PD Prefill 与 Decode 必须使用同一个 KV connector')
    widths = {len(item['devices']) for item in top_instances if item['role'] != 'proxy'}
    if len(widths) != 1:
        raise TranslateError('PD Prefill 与 Decode 必须使用相同数量的卡')
    connector, = connectors
    prefill = next(p['id'] for p in peers if p['role'] == 'prefill')
    decode = next(p['id'] for p in peers if p['role'] == 'decode')
    common = {'id': task_id, 'topology': 'pd', 'model': {'id': TRUSTED_MODEL_ID, 'served_name': served},
              'endpoint': {'instance': router['id'], 'port': 'http'}}
    # 同步策略由 AISBench 解释；tuner 只原样透传用户显式配置。
    if settings.get('model_sync') is not None:
        common['model_sync'] = settings['model_sync']
    request = {'schema_version': 'top-input/3',
               'task': {'id': task_id, 'action': 'deploy_and_eval', 'control_node': control, 'on_idle': 'keep_service'},
               'envs': envs,
               'nodes': nodes, 'deployment': {**common, 'instances': top_instances,
                                             'kv_transfer': {'connector': connector}},
               'deliverables': {'local_dir': site['deliverables_dir']}, 'constraints': []}
    deploy_plan = {'schema_version': '1.0', 'task_id': task_id, 'intent': 'deploy',
                   'deployment': {**copy.deepcopy(common), 'runtime': {'mode': 'existing_container'},
                                  'instances': instances, 'connections': {
                                      'kv_transfer': [{'producer': prefill, 'consumer': decode, 'connector': connector}],
                                      'routing': [{'proxy': router['id'], 'prefillers': [prefill], 'decoders': [decode]}]}},
                   'policy': {'idle_timeout_seconds': DEFAULT_IDLE_TIMEOUT_SEC, 'on_idle': 'keep_service',
                              'on_failure': 'release_owned'},
                   'execution': {'startup_timeout_seconds': plan.get('health_timeout_seconds') or
                                 resolved.get('kernel', {}).get('health_timeout_sec') or DEFAULT_STARTUP_TIMEOUT_SEC,
                                 'smoke_timeout_seconds': DEFAULT_SMOKE_TIMEOUT_SEC,
                                 'dependency_timeout_seconds': DEFAULT_DEPENDENCY_TIMEOUT_SEC,
                                 'proxy_start_after_models_healthy': True, 'enable_cache_reset_api': False,
                                 'max_retries': 0}, 'unresolved': []}
    deploy_bindings = {'schema_version': '1.0', 'task_id': task_id, 'nodes': bindings}
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.deployment_compiler import compile_bound_deployment

    compile_bound_deployment(deploy_plan, deploy_bindings)
    return request, deploy_plan, deploy_bindings
