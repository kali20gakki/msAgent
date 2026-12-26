"""Translate a Tuner dual-node colocated recipe into the AISBench deploy contract.

One logical ``mixed`` instance spans two nodes via native vLLM multi-node TP
(``--nnodes/--node-rank/--master-addr/--master-port``). The local (control)
node is rank 0 (serving leader); the peer is rank 1 (headless worker).
"""

from __future__ import annotations

import copy
from pathlib import PurePosixPath

from domain_agents.common.model_service.plan import validate_plan
from tuner.executors import aisbench_pd
from tuner.executors.aisbench_deploy import (
    DEFAULT_DEPENDENCY_TIMEOUT_SEC,
    DEFAULT_IDLE_TIMEOUT_SEC,
    DEFAULT_SMOKE_TIMEOUT_SEC,
    DEFAULT_STARTUP_TIMEOUT_SEC,
    GENERATED_ARGS,
    TRUSTED_MODEL_ID,
    TranslateError,
    _parse_extra_args,
)

__all__ = ["build_plan_bindings", "prepare", "validate_recipe"]

_NETWORK_BINDING = ("HCCL_IF_IP", "VLLM_HOST_IP", "GLOO_SOCKET_IFNAME",
                    "TP_SOCKET_IFNAME", "HCCL_SOCKET_IFNAME")
_DERIVED_ARGS = ("nnodes", "node-rank", "master-addr", "master-port",
                 "distributed-executor-backend", "kv-transfer-config", "headless")


def validate_recipe(resolved):
    """Validate the dual-node colocated recipe shape without probing hosts."""
    plan = validate_plan(resolved['deployment'])
    if plan['mechanism'] != 'distributed':
        raise TranslateError('AISBench 双机混部适配要求 mechanism=distributed；实际 ' + plan['mechanism'])
    services = plan['services']
    node_ids = {n['id'] for n in plan['nodes']}
    if len(plan['nodes']) != 2 or len(services) != 2:
        raise TranslateError('双机混部要求两台机器、每台一个服务')
    if any(s['role'] != 'mixed' for s in services) or {s['node'] for s in services} != node_ids:
        raise TranslateError('双机混部要求两个 mixed 服务分别落在两个节点上')
    for service in services:
        aisbench_pd._args(service, ['vllm', 'serve'])
    return plan, services


def _envs(resolved):
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2 import environments

    profiles = (resolved.get('environment') or {}).get('profiles') or {}
    envs = {}
    for name in environments.PROFILE_NAMES:
        entry = dict(profiles.get(name) or {})
        allowed = {'python'} if name == environments.CLI_RUNTIME else {'python', 'environment'}
        envs[name] = {key: value for key, value in entry.items() if key in allowed}
    cli_python = environments.python(envs, environments.CLI_RUNTIME)
    aisbench_python = environments.python(envs, environments.AISBENCH_ENV)
    if not cli_python or not aisbench_python:
        raise TranslateError('双机混部派单缺少 envs.cli_runtime / envs.aisbench_env 解释器')
    for name, value in (('cli_runtime', cli_python), ('aisbench_env', aisbench_python)):
        if not PurePosixPath(value).is_absolute():
            raise TranslateError(f'{name} python 必须是容器内绝对路径')
    return envs


def _node_facts(plan, site, control, envs, task_id, guard_root):
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2 import environments
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.device_map import validate_device_map

    aisbench_python = environments.python(envs, environments.AISBENCH_ENV)
    targets = {node['id']: node for node in plan['nodes']}
    top_nodes, bindings = {}, {}
    for key, target in targets.items():
        local = key == control
        node_python = environments.node_python(envs, key, control)
        facts = site if local else aisbench_pd._remote_site(target, node_python)
        host = site.get('host', 'local') if local else target.get('ssh', {}).get('destination', target['host'])
        root = site['work_root'] if local else target['workspace']
        container_root = root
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
        network = aisbench_pd._address(facts)
        top_nodes[key] = {'host': host, 'allowed_root': root, 'guard_root': guard_root,
                          'model_paths': paths, 'container': container,
                          'container_work_root': container_root, 'network': network,
                          'machine_id': facts['machine_id'],
                          'authorization': {'preempt_other_processes': False, 'create_work_root': True}}
        bindings[key] = {'host': host, 'work_dir': root, 'guard_root': guard_root,
                         'model_paths': paths, 'container': container,
                         'container_work_root': container_root, 'python': node_python,
                         'serving_python': aisbench_python, 'machine_id': facts['machine_id'],
                         'deployments': {task_id: {'network': network, 'ports': {}}}}
    if len({node['machine_id'] for node in bindings.values()}) != len(bindings):
        raise TranslateError('双机混部两个目标不能使用相同的 machine-id')
    if len({node['network']['ip'] for node in top_nodes.values()}) != len(top_nodes):
        raise TranslateError('双机混部两侧容器 IP 必须不同且互通')
    return top_nodes, bindings


def _service(service, top_node, target, served):
    model, tokens = aisbench_pd._args(service, ['vllm', 'serve'])
    if model != top_node['model_paths'][TRUSTED_MODEL_ID]:
        raise TranslateError(f"{service['id']}: 模型路径与节点冻结配置不一致")
    args = _parse_extra_args(tokens, reject_duplicates=True)
    aisbench_pd._bind_host(args.pop('host', None), top_node, service)
    http = aisbench_pd._port(args.pop('port', None), service)
    if args.pop('served-model-name', model) != served:
        raise TranslateError(f"{service['id']}: served-model-name 与公共端点不一致")
    for key in _DERIVED_ARGS:
        if key in args:
            raise TranslateError(f"{service['id']}: {key} 由双机混部结构派生，不能显式给出")
    tp = args.pop('tensor-parallel-size', 1)
    if type(tp) is not int or tp < 1:
        raise TranslateError(f"{service['id']}: tensor-parallel-size 非法")
    env = aisbench_pd._launch_env(target, service)
    network = top_node['network']
    binding = {'HCCL_IF_IP': network['ip'], 'VLLM_HOST_IP': network['ip'],
               'GLOO_SOCKET_IFNAME': network['interface'], 'TP_SOCKET_IFNAME': network['interface'],
               'HCCL_SOCKET_IFNAME': network['interface']}
    for key, value in binding.items():
        if key in env and str(env[key]) != value:
            raise TranslateError(f"{service['id']}: {key} 与节点网络绑定不一致")
    # The compiler injects per-node network values; only common env stays shared.
    common_env = {key: value for key, value in env.items() if key not in _NETWORK_BINDING}
    hccl = None
    if 'HCCL_IF_BASE_PORT' in common_env:
        hccl = aisbench_pd._port(common_env['HCCL_IF_BASE_PORT'], service)
    required = {http} | ({hccl} if hccl is not None else set())
    remaining = sorted(set(service['ports']) - required)
    if len(remaining) != 1:
        raise TranslateError(f"{service['id']}: 服务端口除 http/HCCL 外必须恰好预留一个 master 端口")
    master = remaining[0]
    ports = {'http': http, 'master': master}
    if hccl is not None:
        ports['hccl'] = hccl
    if set(ports.values()) != set(service['ports']):
        raise TranslateError(f"{service['id']}: 启动端口与冻结的服务端口不一致")
    health = aisbench_pd._health_path(service, http)
    devices = service['cards']
    return {'args': args, 'tp': tp, 'env': common_env, 'ports': ports,
            'health': health, 'devices': devices}


def _build(resolved, site, task_id):
    plan, services = validate_recipe(resolved)
    targets = {node['id']: node for node in plan['nodes']}
    control = aisbench_pd.local_node_id(targets, site, resolved.get('deployment_probe_hosts'),
                                        label='双机混部')
    settings = resolved.get('aisbench_args', {})
    guard_root = settings.get('pd_guard_root', '/var/lib/deploy-eval-v2/guard')
    if (not isinstance(guard_root, str) or not PurePosixPath(guard_root).is_absolute()
            or guard_root == '/' or '..' in PurePosixPath(guard_root).parts):
        raise TranslateError('aisbench.pd_guard_root 必须是部署现场共享的绝对守卫目录')
    envs = _envs(resolved)
    top_nodes, bindings = _node_facts(plan, site, control, envs, task_id, guard_root)
    served = plan['endpoint']['model']
    profiles = {}
    for service in services:
        key = service['node']
        profiles[key] = _service(service, top_nodes[key], targets[key], served)
    peer_service = next(s for s in services if s['node'] != control)
    leader = profiles[control]
    peer = profiles[peer_service['node']]
    if leader['ports'] != peer['ports']:
        raise TranslateError('双机混部两台机器的端口集合必须一致（top_input 只声明一组端口）')
    if leader['args'] != peer['args'] or leader['tp'] != peer['tp'] or leader['env'] != peer['env']:
        raise TranslateError('双机混部两个 mixed 服务的启动参数、TP 与环境必须一致')
    if leader['health'] != peer['health']:
        raise TranslateError('双机混部两个节点的健康检查路径必须一致')
    endpoint = plan['endpoint']
    control_service = next(s for s in services if s['node'] == control)
    if endpoint['service'] != control_service['id']:
        raise TranslateError('endpoint.service 必须指向 control 节点的 mixed 服务（TP leader）')
    if str(endpoint['host']) != str(targets[control]['host']):
        raise TranslateError('endpoint.host 必须与 control 节点 host 一致')
    if endpoint['port'] != leader['ports']['http']:
        raise TranslateError('endpoint.port 必须是 leader 的 http 端口')
    for key, target in targets.items():
        service = next(s for s in services if s['node'] == key)
        claimed = sorted(service['cards'])
        if claimed != sorted(target['cards']):
            raise TranslateError(f'{key}: AISBench 实例设备与冻结节点卡分配不一致')
    widths = {len(leader['devices']), len(peer['devices'])}
    total = len(leader['devices']) + len(peer['devices'])
    if len(widths) != 1:
        raise TranslateError('双机混部两台机器的设备数必须相同')
    args = leader['args']
    dp = args.get('data-parallel-size', 1)
    pcp = args.get('prefill-context-parallel-size', 1)
    if (type(dp) is not int or type(pcp) is not int or dp != 1 or pcp < 1
            or total % (dp * pcp) or leader['tp'] != total // (dp * pcp)):
        raise TranslateError('双机混部要求 data-parallel-size=1 且 TP 等于两节点设备总数（含 PCP 折算）')
    ports = leader['ports']
    instance_id = 'main'
    placement = {'nodes': [
        {'node': control, 'devices': list(leader['devices'])},
        {'node': peer_service['node'], 'devices': list(peer['devices'])},
    ]}
    common = {'id': task_id, 'topology': 'colocated',
              'model': {'id': TRUSTED_MODEL_ID, 'served_name': served},
              'endpoint': {'instance': instance_id, 'port': 'http'}}
    if settings.get('model_sync') is not None:
        common['model_sync'] = settings['model_sync']
    launch = {'program': 'vllm serve', 'preserve_reference': True,
              'args': {**copy.deepcopy(args), 'tensor-parallel-size': leader['tp']},
              'env': dict(leader['env'])}
    cwds = {service.get('cwd') for service in services}
    if len(cwds) == 1 and next(iter(cwds)):
        aisbench_pd._launch_cwd(launch, {'cwd': next(iter(cwds))})
    plan_doc = {
        'schema_version': '1.0', 'task_id': task_id, 'intent': 'deploy',
        'deployment': {**copy.deepcopy(common),
                       'runtime': {'mode': 'existing_container'},
                       'instances': [{
                           'id': instance_id, 'role': 'mixed', 'placement': placement,
                           'launch': launch, 'ports': dict.fromkeys(ports, 1),
                           'checks': {'health': leader['health'],
                                      'prefix_cache_reset': '/reset_prefix_cache',
                                      'metrics': '/metrics'},
                       }],
                       'connections': {}},
        'policy': {'idle_timeout_seconds': DEFAULT_IDLE_TIMEOUT_SEC,
                   'on_idle': 'keep_service', 'on_failure': 'release_owned'},
        'execution': {'startup_timeout_seconds': plan.get('health_timeout_seconds') or
                      resolved.get('kernel', {}).get('health_timeout_sec') or DEFAULT_STARTUP_TIMEOUT_SEC,
                      'smoke_timeout_seconds': DEFAULT_SMOKE_TIMEOUT_SEC,
                      'dependency_timeout_seconds': DEFAULT_DEPENDENCY_TIMEOUT_SEC,
                      'proxy_start_after_models_healthy': True,
                      'enable_cache_reset_api': False, 'max_retries': 0},
        'unresolved': [],
    }
    for key in (control, peer_service['node']):
        bindings[key]['deployments'][task_id]['ports'][instance_id] = dict(ports)
    top_args = {key: value for key, value in {**args, 'tensor-parallel-size': leader['tp']}.items()
                if key not in GENERATED_ARGS}
    request = {
        'schema_version': 'top-input/3',
        'task': {'id': task_id, 'action': 'deploy_and_eval',
                 'control_node': control, 'on_idle': 'keep_service'},
        'envs': envs,
        'nodes': top_nodes,
        'deployment': {**copy.deepcopy(common),
                       'instances': [{
                           'id': instance_id, 'role': 'mixed', 'nodes': placement['nodes'],
                           'args': top_args,
                           'ports': {name: value for name, value in ports.items() if name != 'hccl'},
                       }]},
        'deliverables': {'local_dir': site['deliverables_dir']},
        'constraints': [],
    }
    return {'control': control, 'request': request, 'plan': plan_doc,
            'bindings': {'schema_version': '1.0', 'task_id': task_id, 'nodes': bindings}}


def build_plan_bindings(resolved, site, task_id):
    """Return ``(plan, bindings)`` for post-run verification (no top_input)."""
    built = _build(resolved, site, task_id)
    return built['plan'], built['bindings']


def prepare(resolved, site, task_id):
    """Return the dual-node colocated top-input and exact deploy plan/bindings."""
    built = _build(resolved, site, task_id)
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.deployment_compiler import (
        compile_bound_deployment,
    )

    compile_bound_deployment(built['plan'], built['bindings'])
    return built['request'], built['plan'], built['bindings']
