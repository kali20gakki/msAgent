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


def test_install_and_verify_use_same_declared_winner_after_stale_reference(tmp_path, monkeypatch):
    ctx, _, _, result, _ = setup_install(tmp_path, monkeypatch)
    path = ctx.workspace / result["proposals"][0]
    proposal = json.loads(path.read_bytes())
    proposal.update(id="best", kind="config_snapshot")
    file = proposal["change"]["files"][0]
    file["sha256"] = file["sha256"].upper()
    atomic_json(path, proposal)
    result.update(claimed_summary={"best_proposal_id": "best"})
    result["proposals"].insert(0, "proposals/old.json")
    receipt = install.install_best(ctx, result)
    assert receipt["state"] == "installed"
    assert install.verify_installed(ctx, result, proposal) == receipt


@pytest.mark.parametrize("copies", [1, 2])
def test_promoted_patch_is_imported_without_overlay_and_is_idempotent(tmp_path, monkeypatch, copies):
    ctx, nodes, roots, result, rpc = setup_install(tmp_path, monkeypatch)
    result["proposals"] *= copies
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


def test_missing_runtime_capture_uses_original_on_every_node(tmp_path, monkeypatch):
    ctx, nodes, roots, result, rpc = setup_install(tmp_path, monkeypatch)
    path = ctx.evidence / "workflow/runtime-baseline.json"
    baseline = json.loads(path.read_bytes())
    path.unlink()
    atomic_json(ctx.workspace / "states/snapshots/original.manifest.json",
                {"files": baseline["nodes"]["prefill"]["files"]})
    result["proposals"] = result["proposals"][0]
    receipt = install.install_best(ctx, result)
    assert receipt["state"] == "installed"
    for root in roots.values():
        assert (root / "op.py").read_text().strip() == "VALUE = 2"
    assert install.install_best(ctx, result) == receipt


def test_missing_capture_never_uses_live_change_as_original(tmp_path, monkeypatch):
    ctx, nodes, roots, result, rpc = setup_install(tmp_path, monkeypatch)
    path = ctx.evidence / "workflow/runtime-baseline.json"
    baseline = json.loads(path.read_bytes())
    path.unlink()
    atomic_json(ctx.workspace / "states/snapshots/original.manifest.json",
                {"files": baseline["nodes"]["prefill"]["files"]})
    (roots["decode"] / "op.py").write_text("VALUE = 3")
    with pytest.raises(ContractError, match="installed source changed"):
        install.install_best(ctx, result)
    assert (roots["decode"] / "op.py").read_text() == "VALUE = 3"
    assert (roots["prefill"] / "op.py").read_text().strip() == "VALUE = 1"


@pytest.mark.parametrize("inline,declared", [(True, "0" * 64), (False, "bad"), (True, None), (False, "actual")])
def test_install_uses_delivered_bytes_despite_claim_or_snapshot_drift(tmp_path, monkeypatch, caplog,
                                                                    inline, declared):
    ctx, _, roots, result, _ = setup_install(tmp_path, monkeypatch)
    path = ctx.workspace / result["proposals"][0]
    proposal = json.loads(path.read_bytes())
    file = proposal["change"]["files"][0]
    name = "vllm_ascend/op.py"
    atomic_json(ctx.workspace / "states/snapshots/verified_best.manifest.json",
                {"files": {name: file["sha256"]}})
    content = b"VALUE = 3\n"
    actual = hashlib.sha256(content).hexdigest()
    if inline:
        file["content"] = content.decode()
    else:
        file.pop("content")
        carrier = ctx.workspace / file["path"]
        carrier.parent.mkdir(parents=True)
        carrier.write_bytes(content)
    if declared is None:
        file.pop("sha256")
    else:
        file["sha256"] = actual if declared == "actual" else declared
    atomic_json(path, proposal)
    receipt = install.install_best(ctx, result)
    assert receipt["state"] == "installed" and "verified_best" in caplog.text
    if declared != "actual":
        assert "sha256" in caplog.text and actual in caplog.text
    for key, root in roots.items():
        assert (root / "op.py").read_bytes() == content
        assert receipt["nodes"][key]["files"][name] == actual
    assert json.loads(path.read_bytes()) == proposal
    if not inline:
        carrier.unlink()  # host collection must not depend on a temporary carrier
    assert install.verify_installed(ctx, result, proposal) == receipt
    assert install.install_best(ctx, result) == receipt


def test_installed_receipt_notes_and_read_only_errors_are_warnings(tmp_path, monkeypatch, caplog):
    ctx, _, roots, result, rpc = setup_install(tmp_path, monkeypatch)
    ctx.result_path = ctx.workspace / "result.json"
    atomic_json(ctx.result_path, result)
    proposal = json.loads((ctx.workspace / result["proposals"][0]).read_bytes())
    completion = {"attempt_id": "attempt", "result_sha256": "old", "sdk_status": "completed"}
    saved = install.install_best(ctx, result, completion=completion)
    saved.pop("brief_sha256")
    saved.update(result_sha256="old", proposal_sha256="old")
    saved["nodes"]["prefill"].pop("backup")
    saved["nodes"]["prefill"]["files"]["vllm_ascend/op.py"] = "incomplete"
    saved["nodes"]["decode"].pop("root")
    path = ctx.evidence / "workflow/runtime-install.json"
    atomic_json(path, saved)
    assert install.verify_installed(ctx, result, proposal) == saved
    assert install.install_best(ctx, result) == saved
    assert install.recover_install(ctx, attempt_id="attempt") == completion
    assert "proposal_sha256" in caplog.text and "备份路径" in caplog.text
    assert "哈希信息不完整" in caplog.text

    def unavailable(context, node, request):
        assert request["action"] == "capture"
        if node["id"] == "prefill":
            raise TimeoutError("read-only timeout")
        return rpc(context, node, request)

    monkeypatch.setattr(install, "_rpc", unavailable)
    assert install.verify_installed(ctx, result, proposal) == saved
    assert "read-only timeout" in caplog.text
    (roots["decode"] / "op.py").write_text("VALUE = 99\n")
    with pytest.raises(ContractError, match="installed candidate fingerprint changed"):
        install.verify_installed(ctx, result, proposal)
    saved["state"] = "rolled_back"
    atomic_json(path, saved)
    with pytest.raises(ContractError, match="does not confirm installation"):
        install.verify_installed(ctx, result, proposal)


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
