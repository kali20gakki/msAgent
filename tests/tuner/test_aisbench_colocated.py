"""Exercise the Tuner/AISBench dual-node colocated (distributed) contract."""

import json
from pathlib import Path

import pytest

from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.deployment_compiler import (
    compile_bound_deployment,
)
from tuner.executors import aisbench_baseline as baseline
from tuner.executors import aisbench_colocated, aisbench_deploy, aisbench_pd, post_run_deploy_plan


def _sites():
    return {
        'n1': {'container_id': 'a' * 64, 'machine_id': 'a' * 32,
               'ip': '192.0.2.10', 'interface': 'eth0'},
        'n2': {'container_id': 'b' * 64, 'machine_id': 'b' * 32,
               'ip': '192.0.2.11', 'interface': 'eth0',
               'image': 'sha256:' + 'b' * 64},
    }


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
                                      'steady_state': False, 'formal_requests': 20,
                                      'num_warmups': 1, 'timeout_seconds': 120}}


@pytest.fixture
def colocated_recipe(monkeypatch):
    sites = _sites()
    model = '/models/model'
    nodes, services = [], []
    for key, facts in sites.items():
        nodes.append({'id': key, 'host': 'compute-' + key, 'transport': 'ssh',
                      'python': '/venv/bin/python', 'serving_python': '/usr/local/bin/python3',
                      'workspace': '/work/tuner/' + key,
                      'container': {'id': facts['container_id']},
                      'cards': [6], 'runtime_device_ids': [0],
                      'ports': [8100, 64023, 29501], 'model_path': model,
                      'env': {'HCCL_IF_IP': facts['ip'], 'VLLM_HOST_IP': facts['ip'],
                              'GLOO_SOCKET_IFNAME': facts['interface'],
                              'TP_SOCKET_IFNAME': facts['interface'],
                              'HCCL_SOCKET_IFNAME': facts['interface']}})
        services.append({'id': 'model-' + key, 'role': 'mixed', 'node': key,
                         'ports': [8100, 64023, 29501], 'cards': [6],
                         'env': {'HCCL_IF_BASE_PORT': '64023'},
                         'argv': ['vllm', 'serve', model, '--host', '0.0.0.0',
                                  '--port', '8100', '--served-model-name', 'model',
                                  '--max-model-len', '4096', '--tensor-parallel-size', '2',
                                  '--enable-prefix-caching'],
                         'readiness': {'kind': 'http',
                                       'url': 'http://127.0.0.1:8100/v1/models'}})
    recipe = {'environment': {'schema_version': 'environment/2', 'source': 'yaml',
                              'unverified': [],
                              'profiles': {
                                  'cli_runtime': {'python': '/venv/bin/python'},
                                  'aisbench_env': {'python': '/usr/local/bin/python3',
                                                   'aisbench': '/usr/local/bin/ais_bench'}}},
              'deployment': {'schema_version': 'model-service-v1',
                             'mechanism': 'distributed',
                             'nodes': nodes, 'services': services,
                             'endpoint': {'service': 'model-n1', 'host': 'compute-n1',
                                          'port': 8100, 'model': 'model'}}}
    local = {**sites['n1'], 'work_root': '/srv/work', 'guard_root': '/srv/guard',
             'deliverables_dir': '/srv/delivery', 'cli_runtime_python': '/venv/bin/python',
             'aisbench_python': '/usr/local/bin/python3'}
    monkeypatch.setattr(aisbench_pd, '_remote_site', lambda node, python: sites[node['id']])
    return recipe, local


def test_prepare_produces_valid_dual_host_colocated_order(colocated_recipe):
    resolved, site = colocated_recipe
    order, plan, bindings = aisbench_colocated.prepare(resolved, site, 'cd')
    _add_perf(order)
    report = aisbench_deploy.validate(order)
    assert report['valid'], report['issues']
    assert report['scenario'] == 'colocated-dual-host-existing-deploy-eval-perf'
    assert order['task']['control_node'] == 'n1'
    assert order['nodes']['n1']['container']['self'] is True
    assert order['nodes']['n2']['container']['id'] == 'b' * 64
    instance = order['deployment']['instances'][0]
    assert list(instance['ports']) == ['http', 'master']
    assert [entry['node'] for entry in instance['nodes']] == ['n1', 'n2']
    compiled = compile_bound_deployment(plan, bindings)
    assert list(compiled['groups']) == ['n1/model', 'n2/model']
    assert compiled['endpoint'] == 'http://192.0.2.10:8100'
    assert compiled['groups']['n1/model']['self'] is True
    assert 'self' not in compiled['groups']['n2/model']
    leader = compiled['groups']['n1/model']['commands'][0]
    peer = compiled['groups']['n2/model']['commands'][0]
    for command, rank in ((leader, '0'), (peer, '1')):
        argv = command['argv']
        assert argv[argv.index('--nnodes') + 1] == '2'
        assert argv[argv.index('--node-rank') + 1] == rank
        assert argv[argv.index('--master-addr') + 1] == '192.0.2.10'
        assert argv[argv.index('--master-port') + 1] == '29501'
        assert argv[argv.index('--distributed-executor-backend') + 1] == 'mp'
        assert argv[argv.index('--tensor-parallel-size') + 1] == '2'
        assert '--enable-prefix-caching' in argv
        assert argv[argv.index('--enable-prefix-caching') + 1].startswith('--')
        assert command['env']['ASCEND_RT_VISIBLE_DEVICES'] == '0'
    assert leader['env']['HCCL_IF_IP'] == '192.0.2.10'
    assert peer['env']['HCCL_IF_IP'] == '192.0.2.11'
    assert compiled['groups']['n2/model']['health_urls'] == []


def test_model_sync_is_passed_through(colocated_recipe):
    resolved, site = colocated_recipe
    settings = dict(resolved.get('aisbench_args') or {})
    settings['model_sync'] = {'mode': 'off'}
    resolved = {**resolved, 'aisbench_args': settings}
    order, plan, _ = aisbench_colocated.prepare(resolved, site, 'cd')
    assert order['deployment']['model_sync'] == {'mode': 'off'}
    assert plan['deployment']['model_sync'] == {'mode': 'off'}


def test_model_sync_auto_derives_source_and_target(colocated_recipe):
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.model_sync import derive_spec

    resolved, site = colocated_recipe
    settings = dict(resolved.get('aisbench_args') or {})
    settings['model_sync'] = {'mode': 'auto'}
    resolved = {**resolved, 'aisbench_args': settings}
    _, plan, bindings = aisbench_colocated.prepare(resolved, site, 'cd')
    spec = derive_spec(plan, bindings)
    assert spec['source']['node'] == 'n1'
    assert spec['target']['node'] == 'n2'
    assert spec['source']['path'] == spec['target']['path'] == '/models/model'


def test_quantized_model_path_binds_both_nodes_and_sync_source(colocated_recipe):
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.model_sync import derive_spec
    from domain_agents.common.model_service.inputs import bind_model

    resolved, site = colocated_recipe
    bound = bind_model(resolved, {'model_path': '/models/quant', 'quantization': 'w8a8'})
    assert [node['model_path'] for node in bound['deployment']['nodes']] == ['/models/quant'] * 2
    settings = dict(bound.get('aisbench_args') or {})
    settings['model_sync'] = {'mode': 'auto'}
    bound = {**bound, 'aisbench_args': settings}
    _, plan, bindings = aisbench_colocated.prepare(bound, site, 'cd')
    spec = derive_spec(plan, bindings)
    assert spec['source']['path'] == '/models/quant'
    assert spec['target']['path'] == '/models/quant'
    assert plan['deployment']['instances'][0]['launch']['args']['quantization'] == 'w8a8'


@pytest.mark.parametrize('mutation, message', [
    ('mechanism', 'mechanism=distributed'),
    ('services', 'participate'),
    ('roles', 'mixed 服务'),
    ('ports', 'master 端口'),
    ('width', '设备数必须相同'),
    ('tp', 'TP 等于两节点设备总数'),
    ('env', '与节点网络绑定不一致'),
    ('endpoint_service', 'endpoint.service'),
    ('endpoint_host', 'endpoint.host'),
    ('endpoint_port', 'endpoint.port'),
    ('headless', '由双机混部结构派生'),
])
def test_rejects_recipes_it_cannot_preserve(colocated_recipe, mutation, message):
    resolved, site = colocated_recipe
    deployment = resolved['deployment']
    if mutation == 'mechanism':
        deployment['mechanism'] = 'single'
    elif mutation == 'services':
        deployment['services'].pop()
    elif mutation == 'roles':
        deployment['services'][0]['role'] = 'prefill'
    elif mutation == 'ports':
        deployment['services'][0]['ports'] = [8100, 64023]
        deployment['nodes'][0]['ports'] = [8100, 64023]
    elif mutation == 'width':
        deployment['nodes'][1]['cards'] = [6, 7]
        deployment['nodes'][1]['runtime_device_ids'] = [0, 1]
        deployment['services'][1]['cards'] = [6, 7]
        argv = deployment['services'][1]['argv']
        argv[argv.index('--tensor-parallel-size') + 1] = '3'
        argv = deployment['services'][0]['argv']
        argv[argv.index('--tensor-parallel-size') + 1] = '3'
    elif mutation == 'tp':
        for service in deployment['services']:
            argv = service['argv']
            argv[argv.index('--tensor-parallel-size') + 1] = '1'
    elif mutation == 'env':
        deployment['nodes'][1]['env']['HCCL_IF_IP'] = '192.0.2.99'
    elif mutation == 'endpoint_service':
        deployment['endpoint']['service'] = 'model-n2'
    elif mutation == 'endpoint_host':
        deployment['endpoint']['host'] = 'compute-n2'
    elif mutation == 'headless':
        for service in deployment['services']:
            service['argv'].append('--headless')
    else:
        deployment['endpoint']['port'] = 29601
    with pytest.raises(ValueError) as error:
        aisbench_colocated.prepare(resolved, site, 'cd')
    assert message in str(error.value)


def test_dispatch_uses_colocated_adapter(colocated_recipe):
    resolved, site = colocated_recipe
    order, plan, bindings = baseline._deployment_prepare(resolved, site, 'cd')
    assert plan['deployment']['topology'] == 'colocated'
    assert [entry['node'] for entry in plan['deployment']['instances'][0]['placement']['nodes']] == ['n1', 'n2']
    assert baseline._deployment_prepare({'model_path': '/m'}, site, 'cd') is None
    with pytest.raises(ValueError, match='Unsupported AISBench deployment mechanism'):
        baseline._deployment_prepare({**resolved, 'deployment': {'mechanism': 'replicated'}}, site, 'cd')


def test_post_run_deploy_plan_supports_distributed(colocated_recipe, tmp_path, monkeypatch):
    resolved, site = colocated_recipe
    monkeypatch.setattr(baseline, '_site', lambda *_, **__: site)
    plan, bindings, config, assets = post_run_deploy_plan.prepare(tmp_path, resolved, {}, None, 'vd')
    assert assets == []
    assert plan['deployment']['topology'] == 'colocated'
    assert plan['task_id'] == 'vd'
    binding = config['tasks']['vd']
    assert binding['self'] is True
    assert binding['nodes']['n2']['container']['id'] == 'b' * 64
    compiled = compile_bound_deployment(plan, bindings)
    assert list(compiled['groups']) == ['n1/model', 'n2/model']
    with pytest.raises(ValueError, match='archived launch overrides'):
        post_run_deploy_plan.prepare(tmp_path, resolved, {'model-n1': {}}, None, 'vd')
