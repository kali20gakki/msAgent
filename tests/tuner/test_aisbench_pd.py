"""Exercise both the Tuner and the AISBench sides of the frozen PD contract."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.deployment_compiler import compile_bound_deployment
from tuner.executors import aisbench_baseline as baseline
from tuner.executors import aisbench_deploy, aisbench_pd
from tuner.resources import aisbench_release
from tuner.resources.service import owned_aisbench_service, pd_task_id
from tuner.state.artifacts import atomic_write_json
from tuner.tasks.model import RunnerContext, Task


@pytest.fixture
def pd_recipe(monkeypatch):
    sites = {
        'prefill': {'container_id': 'a' * 64, 'machine_id': 'a' * 32, 'ip': '192.0.2.10', 'interface': 'eth0'},
        'decode': {'container_id': 'b' * 64, 'machine_id': 'b' * 32, 'ip': '192.0.2.11', 'interface': 'eth0',
                   'image': 'sha256:' + 'b' * 64},
    }
    nodes, services = [], []
    model = '/models/model'
    for index, (role, facts) in enumerate(sites.items()):
        http, kv = 8100 + index, 8300 + index
        nodes.append({'id': role, 'host': 'compute-' + role, 'transport': 'ssh', 'python': '/venv/bin/python',
                      'serving_python': '/usr/local/bin/python3',
                      'workspace': '/work/tuner/' + role, 'container': {'id': facts['container_id']},
                      'cards': [index + 4], 'runtime_device_ids': [0], 'ports': [http, kv], 'model_path': model})
        transfer = {'kv_connector': 'MooncakeConnectorV2', 'kv_port': str(kv), 'engine_id': 'engine-' + role,
                    'kv_role': 'kv_producer' if role == 'prefill' else 'kv_consumer',
                    'kv_connector_extra_config': {'preserve_this': [1, 2]}}
        services.append({'id': role, 'role': role, 'node': role, 'ports': [http, kv], 'cwd': '/work/source tree',
                         'env': {'PYTHONPATH': '/work/source tree'},
                         'argv': ['vllm', 'serve', model, '--host', '0.0.0.0', '--port', str(http),
                                  '--served-model-name', 'model', '--max-model-len', '4096',
                                  '--kv-transfer-config', json.dumps(transfer)],
                         'readiness': {'kind': 'http', 'url': f'http://127.0.0.1:{http}/v1/models'}})
    nodes[1]['runtime_device_ids'] = [5]
    nodes[0]['ports'].append(8200)
    services.append({'id': 'router', 'role': 'router', 'node': 'prefill', 'ports': [8200], 'cards': [],
                     'argv': ['python3', '/work/proxy.py', '--port', '8200',
                              '--prefiller-hosts', sites['prefill']['ip'], '--prefiller-ports', '8100',
                              '--decoder-hosts', sites['decode']['ip'], '--decoder-ports', '8101'],
                     'depends_on': ['prefill', 'decode'],
                     'readiness': {'kind': 'http', 'url': 'http://127.0.0.1:8200/health'}})
    recipe = {'environment': {'schema_version': 'environment/2', 'source': 'yaml', 'unverified': [],
                              'profiles': {
                                  'cli_runtime': {'python': '/venv/bin/python'},
                                  'aisbench_env': {'python': '/usr/local/bin/python3',
                                                   'aisbench': '/usr/local/bin/ais_bench'}}},
              'deployment': {'schema_version': 'model-service-v1', 'mechanism': 'pd_disaggregated',
                             'lease_seconds': 3600, 'nodes': nodes, 'services': services,
                             'endpoint': {'service': 'router', 'host': 'compute-prefill', 'port': 8200, 'model': 'model'}}}
    local = {**sites['prefill'], 'work_root': '/srv/work', 'guard_root': '/srv/guard',
             'deliverables_dir': '/srv/delivery', 'cli_runtime_python': '/venv/bin/python',
             'aisbench_python': '/usr/local/bin/python3'}
    monkeypatch.setattr(aisbench_pd, '_remote_site', lambda node, python: sites[node['id']])
    return recipe, local


def _add_perf(order):
    order['task']['eval_mode'] = 'perf'
    control = order['nodes'][order['task']['control_node']]
    tester = {'host': control['host'], 'work_root': control['allowed_root'],
              'machine_id': control['machine_id'], 'container': {},
              'container_work_root': control['container_work_root'],
              'model_path': '/models/model',
              'datasets': {'synthetic': {'type': 'aisbench_synthetic'}}}
    if control['container'].get('id'):
        tester['container'] = {'id': control['container']['id']}
    order['evaluation'] = {'tester': tester,
                           'params': {'concurrency': 1, 'input_tokens': 32, 'output_tokens': 16,
                                      'steady_state': False, 'formal_requests': 20, 'num_warmups': 1,
                                      'timeout_seconds': 120}}


def test_setup_timeout_respects_explicit_pd_setting(pd_recipe):
    resolved, site = pd_recipe
    resolved["kernel"] = {"health_timeout_sec": 3600}
    resolved["deployment"].pop("health_timeout_seconds", None)
    assert aisbench_pd.prepare(resolved, site, "bd")[1]["execution"]["startup_timeout_seconds"] == 3600
    resolved["deployment"]["health_timeout_seconds"] = 1200
    assert aisbench_pd.prepare(resolved, site, "bd")[1]["execution"]["startup_timeout_seconds"] == 1200


def test_dual_host_pd_passes_native_validation_and_preserves_launch(pd_recipe):
    resolved, site = pd_recipe
    order, plan, bindings = aisbench_pd.prepare(resolved, site, 'bd')
    _add_perf(order)
    assert aisbench_deploy.validate(order) == {'valid': True, 'scenario': 'pd-dual-host-existing-deploy-eval-perf', 'issues': []}
    compiled = compile_bound_deployment(plan, bindings)
    assert compiled['endpoint'] == 'http://192.0.2.10:8200'
    assert compiled['groups']['prefill/model']['self'] is True
    assert 'self' not in compiled['groups']['decode/model']
    assert compiled['groups']['decode/model']['host'] == 'compute-decode'
    assert compiled['groups']['decode/model']['npu_ids'] == [5]
    command = compiled['groups']['decode/model']['commands'][0]
    argv = command['argv']
    assert argv[argv.index('--host') + 1] == '0.0.0.0'
    original = resolved['deployment']['services'][1]['argv']
    assert json.loads(argv[argv.index('--kv-transfer-config') + 1]) == json.loads(original[-1])
    assert command['env']['PYTHONPATH'] == '/work/source tree'
    # 每个节点按自己的 network 绑定 HCCL/VLLM，避免多网卡自动选择失败。
    assert compiled['groups']['prefill/model']['commands'][0]['env']['HCCL_IF_IP'] == '192.0.2.10'
    assert command['env']['HCCL_IF_IP'] == '192.0.2.11'
    for key in ('VLLM_HOST_IP', 'GLOO_SOCKET_IFNAME', 'TP_SOCKET_IFNAME', 'HCCL_SOCKET_IFNAME'):
        assert command['env'][key] == ('192.0.2.11' if key == 'VLLM_HOST_IP' else 'eth0')
    assert command['bootstrap'] == "cd '/work/source tree'"
    assert plan['policy']['idle_timeout_seconds'] == aisbench_pd.DEFAULT_IDLE_TIMEOUT_SEC
    assert plan['policy']['on_idle'] == 'keep_service'


def test_final_bench_compiles_optix_changes_only_for_target_role(pd_recipe, tmp_path):
    from tuner.final_compose import compose_final_resolved

    base, site = pd_recipe
    workspace = tmp_path / 'domains/hyperparam/c0-r1'
    proposal = {
        'id': 'optix-pd-delta', 'kind': 'pd_parameter_delta', 'title': 'PD', 'priority': 1,
        'change': {'serving_flags': {}, 'env': {}, 'files': [], 'pd_parameter_delta': {
            'MAX_NUM_SEQS_prefill': {'baseline': 8, 'winner': 16},
            'MAX_NUM_BATCHED_TOKENS_decode': {'operation': 'add', 'winner': 4096},
        }},
        'rationale': 'test', 'evidence_refs': [], 'reversible': True, 'artifacts': [],
        'expected_effect': {'metric': 'throughput_qps', 'delta_pct': 1, 'confidence': 'low', 'conditions': ''},
        'internal_validation': {'self_tested': False, 'protocol': None, 'observed': None},
    }
    atomic_write_json(workspace / 'result.json', {'status': 'completed', 'proposals': ['pd.json']})
    atomic_write_json(workspace / 'pd.json', proposal)
    resolved, _ = compose_final_resolved(tmp_path, base)
    _, plan, bindings = aisbench_pd.prepare(resolved, site, 'fb')
    groups = compile_bound_deployment(plan, bindings)['groups']
    prefill = groups['prefill/model']['commands'][0]['argv']
    decode = groups['decode/model']['commands'][0]['argv']
    assert prefill[prefill.index('--max-num-seqs') + 1] == '16'
    assert decode[decode.index('--max-num-batched-tokens') + 1] == '4096'
    assert '--max-num-seqs' not in decode and '--max-num-batched-tokens' not in prefill
    proposal['change']['pd_parameter_delta']['deployment.layout'] = {'baseline': 'a', 'winner': 'b'}
    atomic_write_json(workspace / 'pd.json', proposal)
    recovered, book = compose_final_resolved(tmp_path, base)
    assert recovered == resolved
    assert 'deployment.layout' in str(book['warnings'])


def test_dual_host_pd_leaves_model_sync_to_aisbench(pd_recipe):
    resolved, site = pd_recipe
    order, plan, bindings = aisbench_pd.prepare(resolved, site, 'bd')
    _add_perf(order)
    assert 'model_sync' not in order['deployment']
    assert 'model_sync' not in plan['deployment']
    assert aisbench_deploy.validate(order)['valid'] is True


def _with_model_sync(resolved, setting):
    settings = dict(resolved.get('aisbench_args') or {})
    settings['model_sync'] = setting
    return {**resolved, 'aisbench_args': settings}


def test_dual_host_pd_passes_explicit_model_sync_through(pd_recipe):
    resolved, site = pd_recipe
    resolved = _with_model_sync(resolved, {'mode': 'off'})
    order, plan, bindings = aisbench_pd.prepare(resolved, site, 'bd')
    _add_perf(order)
    assert order['deployment']['model_sync'] == {'mode': 'off'}
    assert plan['deployment']['model_sync'] == {'mode': 'off'}


def test_model_sync_shape_is_validated_by_aisbench(pd_recipe):
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.protocol import ProtocolError
    resolved, site = pd_recipe
    resolved = _with_model_sync(resolved, {'mode': 'banana'})
    with pytest.raises(ProtocolError, match='deploy plan schema'):
        aisbench_pd.prepare(resolved, site, 'bd')


def test_top_level_model_sync_is_ignored(pd_recipe):
    """规范入口只有 aisbench.model_sync；旧的顶层写法不再生效。"""
    resolved, site = pd_recipe
    resolved = {**resolved, 'model_sync': {'mode': 'off'}}
    order, plan, bindings = aisbench_pd.prepare(resolved, site, 'bd')
    _add_perf(order)
    assert 'model_sync' not in order['deployment']
    assert 'model_sync' not in plan['deployment']


def test_dual_host_pd_without_container_id_uses_probe_hostname(pd_recipe):
    """self 节点无容器 ID：用预检 hostname 识别本地节点，远端仍要求完整 ID。"""
    resolved, site = pd_recipe
    site = {**site, 'container_id': None, 'host': 'ai-node-prefill'}
    resolved['deployment_probe_hosts'] = {'prefill': 'ai-node-prefill', 'decode': 'ai-node-decode'}
    order, plan, bindings = aisbench_pd.prepare(resolved, site, 'bd')
    assert order['nodes']['prefill']['container']['self'] is True
    assert 'id' not in order['nodes']['prefill']['container']
    assert order['nodes']['decode']['container']['id'] == 'b' * 64
    assert order['nodes']['decode']['container']['image'] == 'sha256:' + 'b' * 64
    _add_perf(order)
    assert aisbench_deploy.validate(order)['valid']
    compiled = compile_bound_deployment(plan, bindings)
    assert compiled['groups']['prefill/model']['self'] is True
    assert 'self' not in compiled['groups']['decode/model']


def test_single_node_pd_without_container_id_uses_the_only_target(pd_recipe):
    """单机 PD 只有一个目标节点，无需容器 ID 即可认定 self。"""
    resolved, site = pd_recipe
    recipe = resolved['deployment']
    prefill, decode = recipe['nodes']
    prefill['cards'] = [4, 5]
    prefill['runtime_device_ids'] = [4, 5]
    prefill['ports'] = sorted(set(prefill['ports']) | set(decode['ports']))
    recipe['nodes'] = [prefill]
    for service in recipe['services']:
        if service['role'] == 'prefill':
            service['cards'] = [4]
        elif service['role'] == 'decode':
            service['cards'] = [5]
        if service['node'] == 'decode':
            service['node'] = 'prefill'
    # 同容器后 prefill/decode 共用本机 IP，router 的 decoder 地址同步。
    router = next(service for service in recipe['services'] if service['role'] == 'router')
    router['argv'][router['argv'].index('--decoder-hosts') + 1] = '192.0.2.10'
    site = {**site, 'container_id': None, 'host': 'ai-node'}
    order, plan, bindings = aisbench_pd.prepare(resolved, site, 'bd')
    assert order['nodes']['prefill']['container'] == {'self': True}
    assert 'model_sync' not in order['deployment']
    compiled = compile_bound_deployment(plan, bindings)
    assert compiled['groups']['prefill/model']['self'] is True


def test_local_node_id_falls_back_to_hostname_then_rejects_ambiguity():
    assert aisbench_pd.local_node_id({'only': {'container': {'name': 'c'}}}, {'host': 'any'}) == 'only'
    two = {'a': {}, 'b': {}}
    with pytest.raises(aisbench_pd.TranslateError):
        aisbench_pd.local_node_id(two, {'host': 'same'}, {'a': 'same', 'b': 'same'})


def test_local_node_id_rejects_explicit_id_not_in_targets():
    with pytest.raises(aisbench_pd.TranslateError, match='不在 PD 目标'):
        aisbench_pd.local_node_id({'only': {'container': {'id': 'a' * 64}}},
                                  {'container_id': 'c' * 64})
    two = {'a': {'container': {'id': 'a' * 64}}, 'b': {'container': {'id': 'b' * 64}}}
    with pytest.raises(aisbench_pd.TranslateError, match='不在 PD 目标'):
        aisbench_pd.local_node_id(two, {'container_id': 'c' * 64})


def test_remote_target_still_requires_a_full_container_id():
    node = {'id': 'decode', 'transport': 'ssh', 'host': 'compute-decode', 'container': {}}
    with pytest.raises(aisbench_pd.TranslateError, match='容器 ID'):
        aisbench_pd._remote_site(node, '/usr/local/bin/python3')


def test_pd_preserves_physical_claims_when_container_renumbers_devices(pd_recipe):
    resolved, site = pd_recipe
    resolved['deployment']['nodes'][1]['runtime_device_ids'] = [0]
    order, plan, bindings = aisbench_pd.prepare(resolved, site, 'bd')
    _add_perf(order)
    assert aisbench_deploy.validate(order)['valid']
    compiled = compile_bound_deployment(plan, bindings)
    for node, physical in (('prefill', 4), ('decode', 5)):
        assert order['nodes'][node]['container']['device_id_map'] == {str(physical): 0}
        group = compiled['groups'][f'{node}/model']
        assert group['npu_ids'] == [physical]
        assert group['commands'][0]['env']['ASCEND_RT_VISIBLE_DEVICES'] == '0'


def test_rejects_conflicting_explicit_hccl_binding(pd_recipe):
    """显式 HCCL 绑定与节点网络冲突时拒绝，不静默改写用户配置。"""
    resolved, site = pd_recipe
    resolved['deployment']['services'][0]['env']['HCCL_IF_IP'] = '192.0.2.99'
    with pytest.raises(aisbench_pd.TranslateError, match='HCCL_IF_IP'):
        aisbench_pd.prepare(resolved, site, 'bd')


@pytest.mark.parametrize('mutation, message', [
    ('topology', 'distributed'), ('shell', 'argv'), ('route', 'decoder'),
    ('port', 'reservation'), ('remap', '卡号'),
])
def test_rejects_pd_recipes_it_cannot_preserve(pd_recipe, mutation, message):
    resolved, site = pd_recipe
    if mutation == 'topology':
        resolved['deployment']['mechanism'] = 'distributed'
    elif mutation == 'shell':
        resolved['deployment']['services'][0]['argv'] = ['bash', '/work/start.sh']
    elif mutation == 'route':
        resolved['deployment']['services'][2]['argv'][-3] = '192.0.2.99'
    elif mutation == 'remap':
        resolved['deployment']['nodes'][1]['runtime_device_ids'] = [2]
    else:
        resolved['deployment']['nodes'][1]['ports'].remove(8301)
    with pytest.raises(ValueError) as error:
        aisbench_pd.prepare(resolved, site, 'bd')
    assert message in str(error.value)


@pytest.mark.parametrize('python_exe', ['/usr/local/python3.12.16/bin/python3', 'python', 'python3.12'])
def test_accepts_explicit_python_paths_for_router(pd_recipe, python_exe):
    resolved, site = pd_recipe
    resolved['deployment']['services'][2]['argv'][0] = python_exe
    _, plan, bindings = aisbench_pd.prepare(resolved, site, 'bd')
    compiled = compile_bound_deployment(plan, bindings)
    assert compiled['endpoint'] == 'http://192.0.2.10:8200'


def test_rejects_shell_wrapper_for_router(pd_recipe):
    resolved, site = pd_recipe
    resolved['deployment']['services'][2]['argv'] = ['bash', '-c', 'python3 /opt/proxy.py']
    with pytest.raises(ValueError, match='shell 包装脚本'):
        aisbench_pd.prepare(resolved, site, 'bd')


def test_accepts_single_local_node_without_container_field(pd_recipe):
    resolved, site = pd_recipe
    nodes = resolved['deployment']['nodes']
    node = dict(nodes[0])
    node['transport'] = 'local'
    node.pop('ssh', None)
    node.pop('container', None)
    node['cards'] = list(nodes[0]['cards']) + list(nodes[1]['cards'])
    node['runtime_device_ids'] = list(node['cards'])
    node['ports'] = list(nodes[0]['ports']) + list(nodes[1]['ports'])
    resolved['deployment']['nodes'] = [node]
    resolved['deployment']['services'][0]['cards'] = list(nodes[0]['cards'])
    resolved['deployment']['services'][1]['cards'] = list(nodes[1]['cards'])
    for svc in resolved['deployment']['services']:
        svc['node'] = node['id']
    router_argv = resolved['deployment']['services'][2]['argv']
    router_argv[router_argv.index('--decoder-hosts') + 1] = site['ip']
    order, plan, bindings = aisbench_pd.prepare(resolved, site, 'bd')
    assert order['task']['control_node'] == node['id']
    assert bindings['nodes'][node['id']]['container']['self'] is True
    assert bindings['nodes'][node['id']]['python'] == node['python']


def test_resolves_relative_router_script_against_cwd(pd_recipe):
    resolved, site = pd_recipe
    router = resolved['deployment']['services'][2]
    router['cwd'] = '/vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1'
    router['argv'][1] = 'load_balance_proxy_server_example.py'
    _, _, bindings = aisbench_pd.prepare(resolved, site, 'bd')
    proxy_node = next(n for n in bindings['nodes'].values() if 'proxy_program' in n.get('paths', {}))
    assert proxy_node['paths']['proxy_program'] == (
        '/vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py'
    )


def test_baseline_dispatches_pd_and_gpqa_uses_registered_endpoint(tmp_path, pd_recipe, monkeypatch):
    resolved, site = pd_recipe
    resolved.update(aisbench_args={'port': 8200, 'host': 'compute-prefill', 'model_name': 'model',
                                   'accuracy_max_out_len': 1024},
                    serve_args={'max_model_len': 4096})
    monkeypatch.setattr(baseline, '_site', lambda *_, **__: site)
    real_request = baseline._request
    (tmp_path / 'delivery').mkdir()
    registered = {'ownership': 'owned', 'service_id': 'deployed-1', 'endpoint': 'http://192.0.2.10:8200',
                  'model': 'model', 'health_path': '/health'}
    task_id = pd_task_id(tmp_path)
    runtime = tmp_path / 'a' / task_id

    def request(root, mode, resolved, session, **kwargs):
        if kwargs['pd_order']:
            order, *_ = kwargs['pd_order']
            _add_perf(order)
            order['deliverables']['local_dir'] = str(tmp_path / 'delivery')
            order['nodes']['prefill']['allowed_root'] = str(tmp_path / 'a')
            return order
        return real_request(root, mode, resolved, session, **kwargs)

    async def dispatch(_config, _root, folder, prompt, task, _timeout):
        assert task == task_id and 'deploy-plan.json' in prompt and 'deploy-bindings.json' in prompt
        order = baseline.read(folder / 'top_input.json')
        assert order['task']['action'] == 'deploy_and_eval' and 'service' not in order['evaluation']
        assert baseline.read(folder / 'deploy-plan.json')['deployment']['topology'] == 'pd'
        assert not (folder / 'aisbench-task.json').exists()
        atomic_write_json(runtime / 'service.json', registered)

    monkeypatch.setattr(baseline, '_request', request)
    monkeypatch.setattr(baseline, '_run_role', dispatch)
    def collect(config, _deadline, _delivery, actual, _node, mode, task, expected, _params, *, retain):
        assert task == task_id and actual == runtime and mode == 'perf' and retain
        assert expected['service_id'] == 'deployed-1'
        control = baseline.read(config)['tasks'][task]
        assert control['nodes']['decode']['container']['id'] == 'b' * 64
        return {'schema_version': 'task-summary/1'}, {'throughput_median': 20}, []

    monkeypatch.setattr(baseline.aisbench_baseline_result, 'collect', collect)
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2 import top_input

    # The contract requires Linux paths; feed the unmodified native validator the POSIX equivalent.
    validate = top_input.validate
    monkeypatch.setattr(top_input, 'validate', lambda order: validate({**order, 'deliverables': {'local_dir': '/srv/delivery'},
        'nodes': {k: {**v, 'allowed_root': '/srv/work', 'container_work_root': '/srv/work'}
                  for k, v in order['nodes'].items()}}))
    context = RunnerContext(Task('perf', baseline.PERF, 'BASELINE', 1, {'resolved': resolved}), tmp_path)
    deps = SimpleNamespace(run_dir=tmp_path, service_ok=lambda _: True)
    result = baseline.execute(context, deps, 'perf')
    assert result.ok, result.error
    session = baseline._service_session(deps, resolved, root=tmp_path)
    assert session == result.metrics['service_session'] == {'id': 'deployed-1', 'deployment': None}
    python = tmp_path / 'python'
    python.touch()
    (tmp_path / 'ais_bench.exe').touch()
    (tmp_path / 'ais_bench').touch()
    (tmp_path / 'gpqa_diamond.csv').touch()
    resolved['aisbench_args'].update(python=str(python), model_path='/models/model', gpqa_dataset_dir=str(tmp_path))
    resolved['environment']['profiles']['aisbench_env'] = {
        'python': str(python),
        'aisbench': str(python.with_name('ais_bench.exe' if os.name == 'nt' else 'ais_bench')),
    }
    old_exists, old_read = Path.exists, Path.read_text
    monkeypatch.setattr(Path, 'exists', lambda path: path == Path('/.dockerenv') or old_exists(path))
    monkeypatch.setattr(Path, 'read_text', lambda path, *a, **kw: 'a' * 32 if path == Path('/etc/machine-id') else old_read(path, *a, **kw))
    monkeypatch.setattr(baseline.os, 'fsencode', lambda value: b'/short/socket')
    order = real_request(tmp_path, 'acc', resolved, session, spec={'concurrency': 1})
    assert order['task']['action'] == 'eval_only'
    assert order['evaluation']['service'] == {k: v for k, v in registered.items() if k != 'ownership'}


@pytest.mark.parametrize('task_state,stop_ok', [('RELEASED', True), ('RELEASED', False), ('RECOVERY_REQUIRED', False)])
def test_pd_release_uses_aisbench_terminal_status(tmp_path, monkeypatch, caplog, task_state, stop_ok):
    runtime = tmp_path / 'bd'
    service = {'service_id': 'deployed-1', 'ownership': 'owned'}
    atomic_write_json(runtime / 'service.json', service)
    atomic_write_json(runtime / '.runtime/launch-identity.json', {'task_id': 'bd', 'nonce': 'original'})
    commands = []

    def call(_config, _deadline, action, *args):
        commands.append(action)
        if action == 'get-status':
            return {'task_id': 'bd', 'service_id': 'deployed-1', 'task_version': 4,
                    'task_state': task_state if 'release' in commands else 'EVALUATED'}
        payload = baseline.read(Path(args[-1]))
        if action == 'release':
            assert payload['service_id'] == 'deployed-1' and payload['expected_version'] == 4
        if action == 'stop-runtime':
            assert payload['nonce'] == 'original'
            assert owned_aisbench_service(runtime) is None
            if not stop_ok:
                raise ValueError('stop timed out')
            return {'runtime_stopped': True}
        return {}

    monkeypatch.setattr(aisbench_release, '_cli', call)
    receipt = runtime / 'tuner-release-confirmed.json'
    if task_state == 'RELEASED':
        # A terminal success is sufficient, even with no local per-node evidence.
        assert aisbench_release.stop(runtime, service, 60) is True
        assert aisbench_release.stop(runtime, service, 60) is False
        assert commands == ['get-status', 'release', 'get-status', 'stop-runtime']
        assert baseline.read(receipt)['task_state'] == 'RELEASED'
        assert owned_aisbench_service(runtime) is None
        assert ('runtime stop failed' in caplog.text) is not stop_ok
    else:
        with pytest.raises(ValueError, match='RECOVERY_REQUIRED'):
            aisbench_release.stop(runtime, service, 60)
        assert 'stop-runtime' not in commands
        assert not receipt.exists()
        assert owned_aisbench_service(runtime) == service


def test_pd_owned_perf_passes_native_freeze_and_readiness(pd_recipe, tmp_path, monkeypatch):
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2 import compiler, publication, readiness

    resolved, site = pd_recipe
    order, plan, bindings = aisbench_pd.prepare(resolved, site, 'bd')
    _add_perf(order)
    plan, bindings = baseline._deployment_inputs(order, site, (order, plan, bindings))
    archive = tmp_path / 'runtime.zip'
    runtime_digest = publication.build_archive(Path(publication.__file__).parent, archive)['runtime_sha256']
    review = {'schema_version': '1.0', 'status': 'APPROVED', 'evidence_refs': ['offline-test'],
              'inputs': compiler.review_inputs(plan, bindings, runtime_digest), 'unresolved': []}
    folder = tmp_path / 'frozen'
    digest = compiler.freeze_inputs(folder, plan, bindings, review, runtime_digest)['sha256']
    envs, control = order['envs'], order['task']['control_node']
    targets = {key: {'host': node['host'], 'root': node['allowed_root'] + '/bd',
                     'allowed_root': node['allowed_root'],
                     'python': envs['cli_runtime']['python'] if key == control else envs['aisbench_env']['python'],
                     'container': node['container']}
               for key, node in order['nodes'].items()}
    config = {'tasks': {'bd': {**targets['prefill'], 'self': True, 'task_root': str(tmp_path / 'delivery/bd'),
                               'nodes': {'decode': targets['decode']}}}}
    monkeypatch.setattr(readiness, 'control_is_posix', lambda: True)
    monkeypatch.setattr(readiness, 'local_machine_id', lambda: site['machine_id'])
    monkeypatch.setattr(readiness, 'read_local_chip_logic_map', lambda: {4: 0})
    result = readiness.check_ready({'task_ref': 'bd', 'runtime_archive': str(archive), 'input_directory': str(folder),
                                    'runtime_sha256': runtime_digest, 'bundle_sha256': digest}, config)
    assert result['readiness']['blockers'] == []
    assert result['readiness']['publication_targets'] == 2
    from domain_agents.kernel.aisbench import _verify_deployed_inputs
    from domain_agents.kernel.contracts import ContractError
    atomic_write_json(tmp_path / 'deploy-plan.json', plan)
    atomic_write_json(tmp_path / 'deploy-bindings.json', bindings)
    doc = {'summary': {'task': {'frozen': {'directory': 'frozen'}}}}
    registration = {'bundle_sha256': digest, 'runtime_sha256': runtime_digest}
    _verify_deployed_inputs(tmp_path, tmp_path, doc, registration)
    atomic_write_json(tmp_path / 'deploy-plan.json', {**plan, 'task_id': 'other'})
    with pytest.raises(ContractError, match='deployment differs'):
        _verify_deployed_inputs(tmp_path, tmp_path, doc, registration)


def _kernel_context(tmp_path, recipe, grant, site, monkeypatch):
    from domain_agents.kernel import aisbench as kernel_order

    root = tmp_path / 'baseline'
    launch = root / 'resolved.json'
    atomic_write_json(launch, recipe)
    perf = {'service': {'service_id': 'baseline-old'}, 'params': {'concurrency': 2, 'steady_state': False, 'formal_requests': 20,
                                                            'input_tokens': 32, 'output_tokens': 16,
                                                            'num_warmups': 1, 'timeout_seconds': 120},
            'tester': {'host': 'local', 'work_root': '/srv/old', 'python': '/venv/bin/python',
                       'aisbench': '/venv/bin/ais_bench', 'model_path': '/models/model',
                       'datasets': {'synthetic': {'type': 'aisbench_synthetic'}}}}
    atomic_write_json(root / 'aisbench/perf/top_input.json', {'evaluation': perf})
    context = SimpleNamespace(brief={'baseline_reference': {'launch': {'recipe_ref': str(launch)},
                                     'artifacts_dir': str(root)}, 'resource_grant': grant},
                              run_root=tmp_path, read_only=(root,), workspace=tmp_path / 'kernel',
                              evidence=tmp_path / 'kernel/evidence', scratch='/work/kernel/scratch',
                              writable=lambda path: path, remaining=lambda **_: float('inf'))
    validate = aisbench_deploy.validate
    def portable_validate(order):
        # Keep output in tmp_path on Windows; only pass a POSIX spelling to the native validator.
        return validate({**order, 'deliverables': {'local_dir': '/srv/delivery'}})
    if getattr(aisbench_deploy.validate, '__name__', '') != 'portable_validate':
        monkeypatch.setattr(aisbench_deploy, 'validate', portable_validate)
    monkeypatch.setattr(kernel_order, '_site', lambda *_: site.copy())
    # Deployment translation uses virtual Linux nodes. Source probing executes
    # real interpreters and has separate local-package coverage.
    monkeypatch.setattr(kernel_order, '_source_binding', lambda *_: None)
    monkeypatch.setattr(kernel_order, '_deployment_location', lambda ctx, sequence: (ctx.workspace, sequence))
    context.writable = lambda path: '/srv/' + path.name if path.name == 'a-guard' else path
    return kernel_order, context, perf


def _kernel_outputs(result):
    request, plan, bindings = (json.loads(Path(result[key]).read_text(encoding='utf-8'))
                               for key in ('top_input', 'plan', 'bindings'))
    return request, plan, compile_bound_deployment(plan, bindings)


def test_kernel_single_and_pd_share_one_aisbench_dispatch(tmp_path, pd_recipe, monkeypatch):
    pd, site = pd_recipe
    single = {'model_path': '/models/model', 'port': 8100, 'tensor_parallel_size': 1,
              'served_model_name': 'model', 'npu_devices': '7', 'serve_args': {'max_model_len': 4096},
              'serve_command': ['vllm', 'serve', '/models/model', '--max-model-len', '4096']}
    node = pd['deployment']['nodes'][0]
    cases = [
        (single, [{'host': node['host'], 'cards': [4]}], {node['host']: [8100]}, 'model',
         '/work/kernel/scratch/candidate', 'control/model', 'colocated'),
        (pd, [{'host': n['host'], 'cards': n['cards']} for n in pd['deployment']['nodes']],
         {n['host']: n['ports'] for n in pd['deployment']['nodes']}, 'decode',
         '/work/tuner/decode/candidate', 'decode/model', 'pd-dual-host'),
    ]
    for recipe, nodes, ports, service, cwd, group, topology in cases:
        kernel, context, perf = _kernel_context(tmp_path / topology, recipe, {
            'nodes': nodes, 'service_ports': ports, 'lease_window_s': None}, site, monkeypatch)
        overlay = context.workspace / 'candidate.json'
        atomic_write_json(overlay, {service: {'cwd': cwd, 'env': {'PYTHONPATH': cwd}}})
        original = kernel.prepare(context, 'o0')
        result = kernel.prepare(context, 'c1', overlay)
        assert result['task_id'] != original['task_id']
        assert result['scenario'] == f'{topology}-existing-deploy-eval-perf'
        request, plan, compiled = _kernel_outputs(result)
        assert request['task']['action'] == 'deploy_and_eval'
        assert request['task']['on_idle'] == 'keep_service'
        assert plan['policy']['on_idle'] == 'keep_service'
        assert request['evaluation']['params'] == perf['params']
        assert 'service' not in request['evaluation']
        assert plan['evaluation']['cases'] == [
            {'case_id': f'perf-{i}', 'dataset_id': 'synthetic', 'reset_cache': False, **perf['params']}
            for i in range(1, 4)
        ]
        assert not (Path(result['top_input']).parent / 'aisbench-task.json').exists()
        for key in ('top_input', 'plan', 'bindings', 'control'):
            assert result[key] in result['prompt']
        binding = json.loads(Path(result['control']).read_text())['tasks'][result['task_id']]
        assert binding['self'] is True
        assert binding['root'] == str(Path(result['service_json']).parent)
        if topology != 'colocated':
            assert binding['nodes']['decode']['container']['id'] == 'b' * 64
        command = compiled['groups'][group]['commands'][0]
        assert '--profiler-config' in command['argv']
        assert command['env']['PYTHONPATH'] == cwd
        assert command['bootstrap'] == f'cd {cwd}'
        assert request['evaluation']['tester']['container'] == {'id': site['container_id']}
        if topology == 'colocated':
            assert request['deployment']['instances'][0]['devices'] == [4]
        else:
            assert compiled['groups']['decode/model']['host'] == 'compute-decode'
            argv = command['argv']
            assert json.loads(argv[argv.index('--kv-transfer-config') + 1]) == json.loads(pd['deployment']['services'][1]['argv'][-1])
            assert compiled['endpoint'] == 'http://192.0.2.10:8200'
        with pytest.raises(ValueError, match='already prepared'):
            kernel.prepare(context, 'c1')


def test_kernel_pd_rejects_changes_outside_candidate_scope_and_grant(tmp_path, pd_recipe, monkeypatch):
    recipe, site = pd_recipe
    nodes = recipe['deployment']['nodes']
    grant = {'nodes': [{'host': n['host'], 'cards': n['cards']} for n in nodes],
             'service_ports': {n['host']: list(n['ports']) for n in nodes}, 'lease_window_s': 1800}
    kernel, context, _ = _kernel_context(tmp_path, recipe, grant, site, monkeypatch)
    overlay = context.workspace / 'candidate.json'
    atomic_write_json(overlay, {'decode': {'env': {'PYTHONPATH': '/work/tuner/prefill/wrong-host'}}})
    with pytest.raises(ValueError, match='inside the target workspace'):
        kernel.prepare(context, 'c1', overlay)
    grant['service_ports'][nodes[1]['host']].pop()
    with pytest.raises(ValueError, match='ports exceed resource_grant'):
        kernel.prepare(context, 'o0')


def test_kernel_uses_short_root_for_reported_socket_length():
    from pathlib import PurePosixPath

    from domain_agents.kernel.aisbench import _deployment_location

    run = PurePosixPath('/workspace/msagent/artifacts/plugin-runs/tuner-Qwen3-0.6B-20261127-130829')
    context = SimpleNamespace(run_root=run, workspace=run / 'kernel/c0-r1')
    root, task = _deployment_location(context, 'o0')
    assert root == run
    assert len(str(root / 'a' / task / '.runtime/control.sock').encode()) <= 107
    context.workspace = run / 'kernel/c0-r2'
    assert _deployment_location(context, 'o0') != (root, task)


@pytest.mark.parametrize("topology", ["mixed", "single_node_pd", "dual_node_pd"])
def test_optix_aisbench_order_preserves_candidate(tmp_path, pd_recipe, monkeypatch, topology):
    from domain_agents.optix import aisbench as optix
    from domain_agents.common.model_service.plan import from_resolved, validate_plan
    from types import SimpleNamespace
    from copy import deepcopy

    recipe, site = deepcopy(pd_recipe)
    if topology == "mixed":
        recipe.pop("deployment")
        recipe.update(model_path="/models/model", port=8100, tensor_parallel_size=2,
                      served_model_name="model", npu_devices="4,5", serve_args={"max_model_len": 4096},
                      serve_command=["vllm", "serve", "/models/model", "--max-model-len", "4096", "--tensor-parallel-size", "2"],
                      env={"REMOVE_ME": "old"})
    elif topology == "single_node_pd":
        deployment = recipe["deployment"]
        prefill, decode = deployment["nodes"]
        prefill["cards"] = [4, 5]
        prefill["runtime_device_ids"] = [4, 5]
        prefill["ports"] = sorted(set(prefill["ports"]) | set(decode["ports"]))
        deployment["nodes"] = [prefill]
        for service in deployment["services"]:
            if service["role"] == "prefill":
                service["cards"] = [4]
            elif service["role"] == "decode":
                service["cards"] = [5]
                service["node"] = "prefill"
        router = deployment["services"][-1]
        router["argv"][router["argv"].index("--decoder-hosts") + 1] = site["ip"]
    baseline = from_resolved(recipe, host="compute-prefill", workspace="/work/tuner/optix")
    execution = deepcopy(baseline)
    model = next(s for s in execution["services"] if s["role"] != "router")
    model["argv"].extend(["--api-server-count", "2"])
    model.setdefault("env", {})["TEST_CANDIDATE"] = "on"
    if topology == "mixed":
        execution["nodes"][0]["env"].pop("REMOVE_ME")
        model["argv"][model["argv"].index("--tensor-parallel-size") + 1] = "1"
        model["argv"].extend(["--data-parallel-size", "2"])
        structured = {
            "compilation-config": {"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1, 2, 4]},
            "speculative-config": {"method": "mtp", "num_speculative_tokens": 2},
            "cudagraph-capture-sizes": [1, 2, 4],
        }
        for key, value in structured.items():
            model["argv"].extend([f"--{key}", json.dumps(value)])
    launch = tmp_path / "resolved.json"
    atomic_write_json(launch, recipe)
    workspace = tmp_path / "domain"
    workspace.mkdir()
    tuning = SimpleNamespace(workspace=workspace, run_root=tmp_path, baseline=baseline,
                             brief={"process": {"read_only_paths": [str(launch)]},
                                    "baseline_reference": {"launch": {"recipe_ref": str(launch)}}})
    case = {"concurrency": 4, "input_tokens": 32, "output_tokens": 16, "formal_requests": 20,
            "steady_state": False, "num_warmups": 1, "timeout_seconds": 120}
    def site_for(root, resolved, **kwargs):
        return {**site, **kwargs, "serving_env_delta": resolved.get("serving_env_delta", {})}
    def request(root, mode, resolved, session, *, task_id, delivery, spec, deploy_site, pd_order):
        order = pd_order[0] if pd_order else aisbench_deploy.translate(resolved, task_id=task_id, site=deploy_site)
        order["task"]["eval_mode"] = "perf"
        _add_perf(order)
        order["evaluation"]["params"] = case
        return order
    monkeypatch.setattr(optix.ais, "_site", site_for)
    monkeypatch.setattr(optix.ais, "_request", request)
    monkeypatch.setattr(optix.os, "fsencode", lambda _: b"short")
    native_validate = aisbench_deploy.validate
    monkeypatch.setattr(aisbench_deploy, "validate", lambda order: native_validate({**order, "deliverables": {"local_dir": "/srv/delivery"}}))
    prepared = optix.prepare_order(tuning, execution, workspace / "trial", case)
    dispatch, order, plan, runtime, delivery, config, control = prepared
    bindings = json.loads((dispatch / "deploy-bindings.json").read_text(encoding="utf-8"))
    actual = compile_bound_deployment(plan, bindings)
    group = "control/model" if topology == "mixed" else "prefill/model"
    command = actual["groups"][group]["commands"][0]
    assert command["argv"][command["argv"].index("--api-server-count") + 1] == "2"
    assert command["env"]["TEST_CANDIDATE"] == "on"
    assert plan["evaluation"]["cases"][0]["concurrency"] == 4
    if topology == "mixed":
        assert "REMOVE_ME" not in command["env"]
        assert command["argv"][command["argv"].index("--tensor-parallel-size") + 1] == "1"
        assert command["argv"][command["argv"].index("--data-parallel-size") + 1] == "2"
        launch_args = plan["deployment"]["instances"][0]["launch"]["args"]
        for key, expected in structured.items():
            assert launch_args[key] == expected
            assert json.loads(command["argv"][command["argv"].index(f"--{key}") + 1]) == expected

    # Drive the same dispatch through the real OptiX agent adapter with a fake SDK and native receipt.
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2 import compiler
    task = order["task"]["id"]
    native = runtime / "results/operation/stage-result.json"
    evidence = native.parent / "benchmark/summary.json"
    calls = []
    def invoke(prompt):
        calls.append(prompt)
        if len(calls) == 1:
            runtime_digest = "a" * 64
            review = {"schema_version": "1.0", "status": "APPROVED",
                      "inputs": compiler.review_inputs(plan, bindings, runtime_digest),
                      "unresolved": [], "evidence_refs": ["deploy-plan.json"]}
            bundle = compiler.freeze_inputs(delivery / "frozen", plan, bindings, review, runtime_digest)
            atomic_write_json(runtime / "service.json", {"task_id": task, "ownership": "owned", "service_id": "service",
                                                        "bundle_sha256": bundle["sha256"], "runtime_sha256": runtime_digest})
            atomic_write_json(native, {"performance_validity": "VERIFIED"})
            atomic_write_json(evidence, {"native": True})
        return SimpleNamespace(status="completed", error=None)
    monkeypatch.setattr(optix, "prepare_order", lambda *_: prepared)
    monkeypatch.setattr(optix, "Journal", lambda *_: SimpleNamespace(events=[
        {"type": "evaluation.completed", "data": {"result_ref": "results/operation/stage-result.json"}}]))
    monkeypatch.setattr(optix, "collect_released", lambda *_a, **_k: (
        {"summary": {"task": {"frozen": {"directory": "frozen"}}}},
        {"throughput_median": 100, "latency": {}}, [evidence]))
    tuning.settings = {"metrics_enabled": False}
    tuning.inputs = {}
    folder = workspace / "trial"
    folder.mkdir()
    receipt = optix.dispatch_trial(tuning, execution, folder, case)
    invoke(receipt["prompt"])
    result = optix.collect_trial(tuning, folder, receipt)
    assert result[0] == "service" and result[1]["throughput_median"] == 100
    assert len(calls) == 1 and "Deploy and evaluate" in calls[0] and "Release the owned service" in calls[0]
    assert folder / "task-summary.json" in result[2]
    assert (folder / "benchmark/result.json").read_bytes() == native.read_bytes()
    assert (folder / "benchmark/benchmark/summary.json").read_bytes() == evidence.read_bytes()
    with pytest.raises(ValueError, match="dispatch changed"):
        optix.collect_trial(tuning, folder, {**receipt, "dispatch_sha256": "invalid"})
