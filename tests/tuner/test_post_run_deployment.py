"""Offline checks of candidate plan translation and the AISBench lifecycle seam."""

import json
import time
from pathlib import Path

import pytest

from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.deployment_compiler import compile_bound_deployment
from tuner.executors import post_run_deploy_plan as plans, post_run_deployment as deploy
from tuner.state.artifacts import atomic_write_json


@pytest.fixture
def site(monkeypatch):
    local = {'work_root': '/work/run/a', 'container_id': 'a' * 64, 'machine_id': 'a' * 32,
             'ip': '192.0.2.1', 'interface': 'eth0', 'guard_root': '/work/run/a-guard',
             'cli_runtime_python': '/bin/python3', 'aisbench_python': '/opt/aisbench/bin/python'}
    monkeypatch.setattr(plans.aisbench_baseline, '_site', lambda *_: local)
    remote = {**local, 'container_id': 'b' * 64, 'machine_id': 'b' * 32, 'ip': '192.0.2.2', 'image': 'sha256:' + 'c' * 64}
    monkeypatch.setattr(plans.aisbench_pd, '_remote_site', lambda node, python: remote)
    return local


def _node(key, host, ports, cards, container=None):
    return {'id': key, 'host': host, 'workspace': f'/work/nodes/{key}', 'cards': cards,
            'runtime_device_ids': cards, 'ports': ports, 'python': '/bin/python3', 'model_path': '/models/model',
            **({'transport': 'ssh', 'container': {'id': container}} if container else {'transport': 'local'})}


def _service(key, role, node, argv, port, cards, health='/health'):
    return {'id': key, 'role': role, 'node': node, 'argv': argv, 'ports': [port], 'cards': cards,
            'readiness': {'kind': 'http', 'url': f'http://127.0.0.1:{port}{health}'}}


def test_single_candidate_compiles_the_delivered_flags_and_env(site):
    service = _service('model', 'model', 'local', ['vllm', 'serve', '/models/model', '--port', '8100',
                        '--max-model-len', '4096', '--max-num-seqs=16', '--tensor-parallel-size', '2'], 8100, [0, 1])
    service['env'] = {'CANDIDATE': 'enabled'}
    service['cwd'] = '/work/candidate'
    recipe = {'mechanism': 'single', 'lease_seconds': 800, 'nodes': [_node('local', 'local', [8100], [0, 1])],
              'services': [service], 'endpoint': {'service': 'model', 'model': '/models/model', 'port': 8100}}
    plan, bindings, config, assets = plans.prepare(None, {'deployment': recipe, 'aisbench_args': {}}, {}, None, 'vd1')
    compiled = compile_bound_deployment(plan, bindings)
    assert compiled['endpoint'] == 'http://192.0.2.1:8100'
    command, = compiled['groups']['local/model']['commands']
    assert command['argv'][command['argv'].index('--max-num-seqs') + 1] == '16'
    assert command['env'] == {'CANDIDATE': 'enabled', 'ASCEND_RT_VISIBLE_DEVICES': '0,1'}
    assert command['bootstrap'].strip() == 'cd /work/candidate'
    assert not assets and config['tasks']['vd1']['self'] is True


def _pd_archive():
    connector = 'MooncakeLayerwiseConnector'
    recipe = {'mechanism': 'pd_disaggregated', 'lease_seconds': 1200,
              'nodes': [_node('p', 'p-host', [8100, 8102, 8300, 8302, 20000, 20001], [0, 1], 'a' * 64),
                        _node('d', 'd-host', [8101, 8301, 20100], [0], 'b' * 64)],
              'services': [], 'endpoint': {'service': 'proxy', 'model': 'model', 'port': 8102}}
    files = {}
    for key, role, node, port, cards, base in [('p1', 'prefill', 'p', 8100, [0], 20000),
                                                ('p2', 'prefill', 'p', 8102, [1], 20001),
                                                ('d', 'decode', 'd', 8101, [0], 20100)]:
        if key == 'p2':
            port = 8103
            recipe['nodes'][0]['ports'].append(port)
        script = f'{key}.sh'
        recipe['services'].append(_service(key, role, node, ['bash', '-l', f'./{script}'], port, cards))
        kv = json.dumps({'kv_connector': connector, 'kv_role': 'kv_producer' if role == 'prefill' else 'kv_consumer',
                         'engine_id': key, 'kv_port': 8302 if key == 'p2' else port + 200,
                         'kv_connector_extra_config': {'preserve': True}}, indent=4)
        kv = kv.replace(connector, "'${PD_KV_CONNECTOR:-MooncakeLayerwiseConnector}'")
        files[key] = {script: f'#!/bin/bash\nexport ASCEND_BASE_PORT={base}\nexport CANDIDATE=on\n'
                      f'ASCEND_RT_VISIBLE_DEVICES={cards[0]} vllm serve /models/model \\\n'
                      f' --host 0.0.0.0 --port {port} --served-model-name model \\\n'
                      f" --max-model-len 4096 --kv-transfer-config '{kv}'\n"}
    proxy = _service('proxy', 'router', 'p', ['bash', '-l', './proxy.sh'], 8102, [], '/healthcheck')
    recipe['services'].append(proxy)
    files['proxy'] = {'proxy.sh': '#!/bin/bash\nexport CANDIDATE=proxy\nSCRIPTS_DIR="$(cd "$(dirname "$0")" && pwd)"\n'
                      + plans._PROXY_SELECTOR + '\n'
                      'python3 ${PROXY_SCRIPT} --host 0.0.0.0 --port 8102 \\\n'
                      ' --prefiller-hosts 192.0.2.1 192.0.2.1 --prefiller-ports 8103 8100 \\\n'
                      ' --decoder-hosts 192.0.2.2 --decoder-ports 8101\n',
                      'load_balance_proxy_layerwise_server_example.py': '# archived proxy\n'}
    return {'deployment': recipe, 'aisbench_args': {}}, files, connector


def test_pd_candidate_compiles_the_archived_kv_env_ports_and_proxy_order(site):
    resolved, files, connector = _pd_archive()
    plan, bindings, config, assets = plans.prepare(None, resolved, files, connector, 'vd1')
    compiled = compile_bound_deployment(plan, bindings)
    assert compiled['endpoint'] == 'http://192.0.2.1:8102'
    assert set(compiled['groups']['p/model']['ports']) == {8100, 8102, 8103, 8300, 8302, 20000, 20001}
    decode, = compiled['groups']['d/model']['commands']
    argv = decode['argv']
    kv = json.loads(argv[argv.index('--kv-transfer-config') + 1])
    assert kv == {'kv_connector': connector, 'kv_role': 'kv_consumer', 'engine_id': 'd', 'kv_port': 8301,
                  'kv_connector_extra_config': {'preserve': True}}
    assert 'export CANDIDATE=on' in decode['bootstrap'] and 'vllm serve' not in decode['bootstrap']
    proxy = next(c for c in compiled['groups']['p/model']['commands'] if c['role'] == 'proxy')
    assert proxy['argv'][proxy['argv'].index('--prefiller-ports') + 1:][:2] == ['8103', '8100']
    assert assets[0][2:] == (proxy['argv'][1], '# archived proxy\n')
    assert config['tasks']['vd1']['nodes']['d']['host'] == 'd-host'


def test_pd_local_node_without_container_id_uses_probe_hostname(monkeypatch):
    local = {'work_root': '/work/run/a', 'machine_id': 'a' * 32, 'ip': '192.0.2.1',
             'interface': 'eth0', 'guard_root': '/work/run/a-guard',
             'cli_runtime_python': '/bin/python3', 'aisbench_python': '/opt/aisbench/bin/python',
             'host': 'p-host'}
    remote = {**local, 'container_id': 'b' * 64, 'machine_id': 'b' * 32,
              'ip': '192.0.2.2', 'image': 'sha256:' + 'c' * 64}
    monkeypatch.setattr(plans.aisbench_baseline, '_site', lambda *_: local)
    monkeypatch.setattr(plans.aisbench_pd, '_remote_site', lambda node, python: remote)
    resolved, files, connector = _pd_archive()
    resolved['deployment_probe_hosts'] = {'p': 'p-host', 'd': 'd-host'}
    plan, bindings, config, assets = plans.prepare(None, resolved, files, connector, 'vd1')
    assert bindings['nodes']['p']['container'] == {'self': True}
    assert bindings['nodes']['d']['container']['id'] == 'b' * 64
    compiled = compile_bound_deployment(plan, bindings)
    assert compiled['groups']['p/model']['self'] is True


def test_unresolved_optix_shell_argument_is_not_guessed(site):
    resolved, files, connector = _pd_archive()
    files['d']['d.sh'] = files['d']['d.sh'].replace('--max-model-len 4096', '--max-model-len $UNKNOWN')
    with pytest.raises(ValueError, match='unresolved shell expressions'):
        plans.prepare(None, resolved, files, connector, 'vd1')


def test_candidate_deploy_is_submitted_once_then_reused_and_released(tmp_path, monkeypatch):
    lifecycle = deploy.CandidateDeployment(tmp_path, tmp_path / 'verify', {'invocation_id': 'invoke'})
    calls = []
    state = {'task_state': 'NEW', 'task_version': 0}
    service = {'task_id': lifecycle.task, 'ownership': 'owned', 'service_id': 'native-candidate'}
    monkeypatch.setattr(deploy.post_run_deploy_plan, 'prepare', lambda *_: (
        {'execution': {'startup_timeout_seconds': 900}}, {}, {'tasks': {lifecycle.task: {}}}, []))

    def command(_deadline, action, *args):
        calls.append(action)
        if action == 'prepare-inputs':
            return {'plan': '/prepared/plan.json', 'bindings': '/prepared/bindings.json'}
        if action == 'package-runtime':
            return {'runtime_package': {'runtime_sha256': 'r' * 64}}
        if action == 'draft-review':
            data = json.loads(Path(args[-1]).read_text(encoding='utf-8'))
            atomic_write_json(Path(data['destination']) / 'review.json', {'status': 'DRAFT'})
        if action == 'freeze-inputs':
            return {'input_bundle': {'path': '/inputs', 'sha256': 'b' * 64}}
        if action == 'check-ready':
            return {'readiness': {'status': 'READY_FOR_HOST_PREFLIGHT'}}
        if action == 'start-task':
            atomic_write_json(lifecycle.runtime / '.runtime/launch-identity.json', {'task_id': lifecycle.task})
        if action == 'deploy':
            data = json.loads(Path(args[-1]).read_text(encoding='utf-8'))
            assert data['plan_ref'] == 'b' * 64
            atomic_write_json(lifecycle.runtime / 'service.json', service)
            state.update(task_state='READY', service_id='native-candidate')
        if action == 'get-status':
            return dict(state)
        return {}

    monkeypatch.setattr(lifecycle, '_command', command)
    stopped = []
    monkeypatch.setattr(deploy.aisbench_release, 'stop', lambda runtime, result, _, *, config: stopped.append((runtime, result, config)))
    deadline = time.time() + 1500
    assert lifecycle.ready({}, {}, None, deadline_epoch=deadline, existing=False)['session_id'] == service['service_id']
    assert lifecycle.ready({}, {}, None, deadline_epoch=deadline, existing=True)['service'] == service
    assert calls.count('deploy') == calls.count('start-task') == 1
    lifecycle.stop()
    assert stopped == [(lifecycle.runtime, service, lifecycle.config)]


def test_resuming_an_accepted_deploy_does_not_submit_it_again(tmp_path, monkeypatch):
    lifecycle = deploy.CandidateDeployment(tmp_path, tmp_path / 'verify', {'invocation_id': 'invoke'})
    atomic_write_json(lifecycle.order, {'task_ref': lifecycle.task})
    service = {'task_id': lifecycle.task, 'ownership': 'owned', 'service_id': 'native-candidate'}
    atomic_write_json(lifecycle.runtime / 'service.json', service)
    states = iter([{'task_state': 'NEW', 'operation_id': 'active', 'next_cursor': 1},
                   {'task_state': 'READY', 'service_id': service['service_id']}])
    monkeypatch.setattr(lifecycle, '_status', lambda _: next(states))
    commands = []
    monkeypatch.setattr(lifecycle, '_command', lambda _, action, *args: commands.append(action))
    assert lifecycle.ready({}, {}, None, deadline_epoch=time.time() + 600, existing=False)['service'] == service
    assert commands == ['wait-event']


@pytest.mark.parametrize('pd', [False, True], ids=['single', 'archived-pd'])
def test_candidate_passes_native_freeze_and_readiness(site, tmp_path, monkeypatch, pd):
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2 import compiler, publication_cli, readiness, stage_inputs

    if pd:
        resolved, payloads, connector = _pd_archive()
        decode = resolved['deployment']['nodes'][1]
        decode['cards'] = [4, 5]  # The archived command uses only the container's logical card 0.
        decode['runtime_device_ids'] = [0, 1]
        resolved['deployment']['services'][2]['cards'] = [4]
    else:
        service = _service('model', 'model', 'local',
                           ['vllm', 'serve', '/models/model', '--port', '8100', '--max-model-len', '4096'], 8100, [0])
        resolved = {'aisbench_args': {}, 'deployment': {'mechanism': 'single', 'lease_seconds': 800,
                    'nodes': [_node('local', 'local', [8100], [0])], 'services': [service],
                    'endpoint': {'service': 'model', 'model': 'model', 'port': 8100}}}
        payloads, connector = {}, None
    lifecycle = deploy.CandidateDeployment(tmp_path, tmp_path / 'verify', {'invocation_id': 'invoke'})
    monkeypatch.setattr(readiness, 'control_is_posix', lambda: True)
    monkeypatch.setattr(readiness, 'local_machine_id', lambda: site['machine_id'])
    monkeypatch.setattr(readiness, 'read_local_chip_logic_map', lambda: {0: 0, 1: 1})
    monkeypatch.setattr(readiness.shutil, 'which', lambda _: 'ssh')
    monkeypatch.setattr(plans, 'stage_assets', lambda *_a, **_kw: None)
    published = []
    prepared = {}

    def command(_deadline, action, _, request_path):
        request = json.loads(Path(request_path).read_text(encoding='utf-8'))
        if action == 'prepare-inputs':
            prepared.update(stage_inputs.prepare(request))
            return prepared
        if action == 'package-runtime':
            return publication_cli.package_runtime(request)
        if action in {'draft-review', 'freeze-inputs'}:
            return compiler.local_command(action, request)
        config = json.loads(lifecycle.config.read_text(encoding='utf-8'))
        if action == 'check-ready':
            result = readiness.check_ready(request, config)
            assert result['readiness']['blockers'] == []
            assert result['readiness']['publication_targets'] == (2 if pd else 1)
            return result
        assert action == 'publish-task'
        published.append(config['tasks'][lifecycle.task])
        return {}

    monkeypatch.setattr(lifecycle, '_command', command)
    lifecycle._prepare(resolved, payloads, connector, time.monotonic() + 60)
    binding, = published
    assert binding['task_root'] == str(lifecycle.config.parent)
    if pd:
        remote = binding['nodes']['d']
        assert remote['container']['id'] == 'b' * 64
        assert remote['container']['device_id_map'] == {'4': 0}
        assert remote['python'] == '/opt/aisbench/bin/python'
        assert publication_cli.target_link(remote) == ('container', 'b' * 64)
        compiled = compile_bound_deployment(deploy.ais.read(Path(prepared['plan'])),
                                            deploy.ais.read(Path(prepared['bindings'])))
        assert compiled['groups']['d/model']['commands'][0]['env']['ASCEND_RT_VISIBLE_DEVICES'] == '0'
