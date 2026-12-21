"""Exercise default Python imports, patch promotion and multi-node compensation."""
import hashlib
import json
from pathlib import Path, PurePosixPath
import subprocess
import sys
from types import SimpleNamespace

import pytest

if sys.version_info < (3, 11):
    pytest.skip('bundled Kernel requires Python 3.11+', allow_module_level=True)


from domain_agents.kernel import runtime_install as install
from domain_agents.kernel.context import digest
from domain_agents.kernel.contracts import ContractError, atomic_json


def test_plan_prefers_serving_python_from_environment(tmp_path):
    recipe = tmp_path / 'baseline/resolved.json'
    resolved = {
        'serve_command': ['vllm', 'serve', '/data/models/test'], 'model_path': '/data/models/test',
        'served_model_name': 'test', 'npu_devices': '0,1', 'port': 8017,
        'environment': {
            'schema_version': 'environment/2', 'source': 'test', 'unverified': [],
            'profiles': {
                'cli_runtime': {'python': '/orchestrator/python'},
                'aisbench_env': {'python': '/serving/python'},
            },
        },
    }
    atomic_json(recipe, resolved)
    ctx = SimpleNamespace(
        evidence=tmp_path / 'evidence', scratch=PurePosixPath('/tmp/kernel/scratch'),
        writable=lambda path: path,
        brief={
            'baseline_reference': {'launch': {'recipe_ref': str(recipe)}},
            'resource_grant': {'nodes': [{'host': 'tester', 'cards': [0, 1]}],
                               'lease_window_s': 3600},
        },
    )
    nodes = install._plan(ctx)
    assert nodes[0]['python'] == sys.executable
    assert nodes[0]['serving_python'] == '/serving/python'


def test_serving_python_prefers_envs_over_environment_and_torch():
    assert install._serving_python({
        'envs': {'aisbench_env': {'python': '/envs/serving/python'}},
        'environment': {'profiles': {'aisbench_env': {'python': '/profile/serving/python'}}},
        'torch_npu_python': '/torch/serving/python',
    }) == '/envs/serving/python'


def test_serving_python_falls_back_when_envs_is_missing_or_malformed():
    assert install._serving_python({
        'environment': {'profiles': {'aisbench_env': {'python': '/profile/serving/python'}}},
    }) == '/profile/serving/python'
    assert install._serving_python({'torch_npu_python': '/torch/serving/python'}) == '/torch/serving/python'
    assert install._serving_python({
        'envs': {'aisbench_env': {'python': '   '}},
        'torch_npu_python': '/torch/serving/python',
    }) == '/torch/serving/python'
    assert install._serving_python({}) == sys.executable


def test_legacy_plan_prefers_envs_serving_python(tmp_path):
    recipe = tmp_path / 'baseline/resolved.json'
    resolved = {'serve_command': ['vllm', 'serve', '/data/models/test'], 'model_path': '/data/models/test',
                'served_model_name': 'test', 'npu_devices': '0,1', 'port': 8017,
                'envs': {'aisbench_env': {'python': '/envs/serving/python'}},
                'torch_npu_python': '/torch/serving/python'}
    atomic_json(recipe, resolved)
    ctx = SimpleNamespace(scratch=PurePosixPath('/tmp/kernel/scratch'), brief={
        'baseline_reference': {'launch': {'recipe_ref': str(recipe)}},
        'resource_grant': {'nodes': [{'host': 'tester', 'cards': [0, 1]}], 'lease_window_s': 3600},
    })
    nodes = install._plan(ctx)
    assert nodes[0]['serving_python'] == '/envs/serving/python'
    assert nodes[0]['python'] == '/envs/serving/python'


@pytest.mark.parametrize("serving_python", [None, "/container/serving/python"])
def test_explicit_container_python_is_preserved(tmp_path, monkeypatch, serving_python):
    from domain_agents.common.model_service import plan

    node = {"id": "local", "host": "tester", "transport": "local",
            "container": {"name": "serving"}, "python": "/container/runtime/python"}
    if serving_python:
        node["serving_python"] = serving_python
    deployment = {"nodes": [node], "services": [{"node": "local", "role": "model"}]}
    grant = {"nodes": [{"host": "tester", "cards": [0, 1]}]}
    recipe = tmp_path / "resolved.json"
    atomic_json(recipe, {"deployment": deployment, "environment": {"profiles": {
        "aisbench_env": {"python": "/host/serving/python"}}}})
    context = SimpleNamespace(brief={"baseline_reference": {"launch": {"recipe_ref": str(recipe)}},
                                     "resource_grant": grant})
    monkeypatch.setattr(plan, "validate_plan", lambda value: value)
    monkeypatch.setattr(plan, "resources", lambda _: (grant["nodes"], {}))
    assert install._plan(context) == [node]


def test_capture_runtime_accepts_single_container_recipe(tmp_path, monkeypatch):
    recipe = tmp_path / 'baseline/resolved.json'
    resolved = {'serve_command': ['vllm', 'serve', '/data/models/test'], 'model_path': '/data/models/test',
                'served_model_name': 'test', 'npu_devices': '0,1', 'port': 8017}
    atomic_json(recipe, resolved)
    ctx = SimpleNamespace(evidence=tmp_path / 'evidence', scratch=PurePosixPath('/tmp/kernel/scratch'),
                          writable=lambda path: path, brief={
                              'baseline_reference': {'launch': {'recipe_ref': str(recipe)}},
                              'resource_grant': {'nodes': [{'host': 'tester', 'cards': [0, 1]}],
                                                 'lease_window_s': 3600},
                          })
    file = 'vllm_ascend/op.py'
    captured = {'root': '/opt/runtime/vllm_ascend', 'files': {file: hashlib.sha256(b'VALUE = 1').hexdigest()}}

    def rpc(context, node, request):
        assert node['transport'] == 'local' and node['host'] == 'tester'
        assert node['python'] == sys.executable and node['cards'] == [0, 1]
        assert request['action'] == 'capture' and request['files'] == [file]
        return captured

    monkeypatch.setattr(install, '_rpc', rpc)
    install.capture_runtime(ctx, [file])
    receipt = json.loads((ctx.evidence / 'workflow/runtime-baseline.json').read_text(encoding='utf-8'))
    assert receipt['nodes'] == {'local': captured}
    assert json.loads(recipe.read_text(encoding='utf-8')) == resolved


def setup_install(tmp_path, monkeypatch):
    roots = {}
    for node in ['prefill', 'decode']:
        root = tmp_path / node / 'vllm_ascend'
        root.mkdir(parents=True)
        (root / '__init__.py').write_text('')
        (root / 'op.py').write_text('VALUE = 1\n')
        roots[node] = root
    workspace = tmp_path / 'kernel'
    workspace.mkdir()
    ctx = SimpleNamespace(workspace=workspace, evidence=workspace/'evidence',
                          brief={'resource_grant': {'nodes': []}})
    ctx.writable = lambda p: p
    nodes = [{'id': n, 'workspace': str(tmp_path/n)} for n in roots]
    monkeypatch.setattr(install, '_plan', lambda _: nodes)
    def rpc(context, node, request):
        env = __import__('os').environ.copy()
        env['PYTHONPATH'] = str(roots[node['id']].parent)
        result = subprocess.run([sys.executable, '-B', '-c', install.WORKER],
                                input=json.dumps(request), text=True, capture_output=True,
                                cwd=tmp_path, env=env)
        if result.returncode:
            raise RuntimeError(result.stderr)
        return json.loads(result.stdout)
    monkeypatch.setattr(install, '_rpc', rpc)
    install.capture_runtime(ctx, ['vllm_ascend/op.py'])
    content = 'VALUE = 2\n'
    proposal = {'change': {'files': [{'path': 'carrier/vllm_ascend/op.py',
        'content': content, 'sha256': hashlib.sha256(content.encode()).hexdigest()}]}}
    atomic_json(workspace/'proposals/best.json', proposal)
    result = {'status': 'partial', 'proposals': ['proposals/best.json']}
    return ctx, nodes, roots, result, rpc


def test_promoted_patch_is_imported_without_overlay_and_is_idempotent(tmp_path, monkeypatch):
    ctx, nodes, roots, result, rpc = setup_install(tmp_path, monkeypatch)
    receipt = install.install_best(ctx, result)
    assert receipt['state'] == 'installed'
    assert install.install_best(ctx, result) == receipt
    for root in roots.values():
        env = __import__('os').environ.copy()
        env['PYTHONPATH'] = str(root.parent)
        value = subprocess.check_output([sys.executable, '-c', 'from vllm_ascend.op import VALUE;print(VALUE)'],
                                        env=env, cwd=tmp_path, text=True)
        assert value.strip() == '2'
        assert list(root.parent.glob('kernel-install-backups/**/op.py'))[0].read_text() == 'VALUE = 1\n'


def test_second_node_failure_rolls_back_first_node_and_unknown_second(tmp_path, monkeypatch):
    ctx, nodes, roots, result, rpc = setup_install(tmp_path, monkeypatch)
    def fail(node, req):
        observed = rpc(ctx, node, req)
        if node['id'] == 'decode' and req['action'] == 'install':
            raise RuntimeError('SSH lost after write')
        return observed
    with pytest.raises(ContractError, match='runtime promotion failed'):
        install.install_best(ctx, result, rpc=fail)
    assert all((r/'op.py').read_text() == 'VALUE = 1\n' for r in roots.values())
    assert json.loads((ctx.evidence/'workflow/runtime-install.json').read_text())['state'] == 'rolled_back'


def test_concurrent_edit_is_preserved_and_no_other_node_is_modified(tmp_path, monkeypatch):
    ctx, nodes, roots, result, rpc = setup_install(tmp_path, monkeypatch)
    (roots['decode']/'op.py').write_text('VALUE = 99\n')
    with pytest.raises(ContractError, match='installed source changed'):
        install.install_best(ctx, result)
    assert (roots['prefill']/'op.py').read_text() == 'VALUE = 1\n'
    assert (roots['decode']/'op.py').read_text() == 'VALUE = 99\n'


def test_missing_baseline_or_tampered_delivery_cannot_be_installed(tmp_path, monkeypatch):
    ctx, nodes, roots, result, rpc = setup_install(tmp_path, monkeypatch)
    p=ctx.workspace/'proposals/best.json'
    d=json.loads(p.read_text());d['change']['files'][0]['content']='VALUE = 3\n'
    atomic_json(p,d)
    with pytest.raises(ContractError, match='hash differs'):
        install.install_best(ctx,result)
    assert all((r/'op.py').read_text() == 'VALUE = 1\n' for r in roots.values())


def test_installed_delivery_recovers_before_final_receipt_and_rejects_tampering(tmp_path, monkeypatch):
    ctx, nodes, roots, result, rpc = setup_install(tmp_path, monkeypatch)
    ctx.result_path = ctx.workspace / 'result.json'
    atomic_json(ctx.result_path, result)
    completion = {'attempt_id': 'attempt', 'result_sha256': digest(result), 'sdk_status': 'completed'}
    install.install_best(ctx, result, completion=completion)
    assert install.recover_install(ctx, attempt_id='attempt') == completion
    assert install.recover_install(ctx, attempt_id='attempt') == completion
    from domain_agents.kernel import lifecycle
    monkeypatch.setattr(lifecycle.KernelContext, 'load', lambda *_: ctx)
    observed = lifecycle.observe_exit(tmp_path / 'brief.json', tmp_path, pid=1234,
                                     attempt_id='attempt', returncode=-9)
    assert observed['state'] == 'succeeded'
    with monkeypatch.context() as normal_collect:
        normal_collect.setattr(install, '_rpc', lambda *_: pytest.fail('normal collection must not probe targets'))
        assert lifecycle.observe_exit(tmp_path / 'brief.json', tmp_path, pid=1234,
                                      attempt_id='attempt')['state'] == 'succeeded'
    assert lifecycle.run_attempt(ctx, lambda _: pytest.fail('must not rerun model'), resume=True) == 0
    assert json.loads(ctx.result_path.read_text()) == result
    with pytest.raises(ContractError, match='matching successful invocation'):
        install.recover_install(ctx, attempt_id='other')
    (roots['decode'] / 'op.py').write_text('VALUE = 99\n')
    with pytest.raises(ContractError, match='modified'):
        install.recover_install(ctx, attempt_id='attempt')


def test_verify_installed_requires_receipt_and_matching_files(tmp_path, monkeypatch):
    ctx, nodes, roots, result, rpc = setup_install(tmp_path, monkeypatch)
    proposal = json.loads((ctx.workspace / 'proposals/best.json').read_text())
    with pytest.raises(ContractError, match='runtime-install.json is missing'):
        install.verify_installed(ctx, result, proposal)
    completion = {'attempt_id': 'attempt', 'result_sha256': digest(result), 'sdk_status': 'completed'}
    install.install_best(ctx, result, completion=completion)
    assert install.verify_installed(ctx, result, proposal)['state'] == 'installed'
    (roots['decode'] / 'op.py').write_text('VALUE = 99\n')
    with pytest.raises(ContractError, match='installed candidate fingerprint changed'):
        install.verify_installed(ctx, result, proposal)


@pytest.mark.parametrize('stop_node', ['prefill', 'decode'])
def test_preparing_crash_rolls_back_even_after_last_write(tmp_path, monkeypatch, stop_node):
    ctx, nodes, roots, result, rpc = setup_install(tmp_path, monkeypatch)
    ctx.result_path = ctx.workspace / 'result.json'
    atomic_json(ctx.result_path, result)
    def crash(node, request):
        value = rpc(ctx, node, request)
        if node['id'] == stop_node and request['action'] == 'install':
            raise KeyboardInterrupt('process lost after write')
        return value
    with pytest.raises(KeyboardInterrupt):
        install.install_best(ctx, result, rpc=crash)
    assert install.recover_install(ctx) is None
    assert all((r/'op.py').read_text() == 'VALUE = 1\n' for r in roots.values())
    assert install.recover_install(ctx) is None


def test_interrupted_install_with_concurrent_edit_blocks_retry(tmp_path, monkeypatch):
    ctx, nodes, roots, result, rpc = setup_install(tmp_path, monkeypatch)
    ctx.result_path = ctx.workspace / 'result.json'
    atomic_json(ctx.result_path, result)
    def crash(node, request):
        value = rpc(ctx, node, request)
        if request['action'] == 'install':
            raise KeyboardInterrupt()
        return value
    with pytest.raises(KeyboardInterrupt):
        install.install_best(ctx, result, rpc=crash)
    (roots['prefill'] / 'op.py').write_text('VALUE = 99\n')
    with pytest.raises(ContractError, match='rollback failed'):
        install.recover_install(ctx)
    assert (roots['prefill'] / 'op.py').read_text() == 'VALUE = 99\n'
    with pytest.raises(ContractError, match='rollback failed'):
        install.recover_install(ctx)


def test_legacy_plan_uses_serving_python(tmp_path):
    recipe = tmp_path / 'baseline/resolved.json'
    resolved = {'serve_command': ['vllm', 'serve', '/data/models/test'], 'model_path': '/data/models/test',
                'served_model_name': 'test', 'npu_devices': '0,1', 'port': 8017,
                'torch_npu_python': '/usr/local/python3.12.16/bin/python3'}
    atomic_json(recipe, resolved)
    ctx = SimpleNamespace(scratch=PurePosixPath('/tmp/kernel/scratch'), brief={
        'baseline_reference': {'launch': {'recipe_ref': str(recipe)}},
        'resource_grant': {'nodes': [{'host': 'tester', 'cards': [0, 1]}], 'lease_window_s': 3600},
    })
    nodes = install._plan(ctx)
    assert nodes[0]['python'] == '/usr/local/python3.12.16/bin/python3'


def test_rpc_uses_serving_python(monkeypatch):
    from domain_agents.common.model_service import manager
    seen = {}
    monkeypatch.setattr(manager, 'host_command', lambda node, command: command)
    monkeypatch.setattr(manager, 'run', lambda command, **kwargs: seen.setdefault('command', command) and '{}')
    install._rpc(None, {'python': '/control/python', 'serving_python': '/vllm/python',
                        'host': 'tester', 'transport': 'local'}, {})
    assert seen['command'][0] == '/vllm/python'
