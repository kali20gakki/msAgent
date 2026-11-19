import json
import pytest
from domain_agents.optix import prepare as mod


@pytest.mark.parametrize('raw', ['0', '-1', 'abc', '2.5', ''])
def test_invalid_round_count_rejected(monkeypatch, raw):
    monkeypatch.setenv('TUNER_OPTIX_MAX_ROUNDS', raw)
    with pytest.raises(ValueError, match='positive integer'):
        mod._round_budget(14220)


def test_round_budget_defaults_and_rejects_insufficient_time(monkeypatch):
    monkeypatch.delenv('TUNER_OPTIX_MAX_ROUNDS', raising=False)
    assert mod._round_budget(14220) == (2, 116)
    monkeypatch.setenv('TUNER_OPTIX_MAX_ROUNDS', '10')
    assert mod._round_budget(14220) == (10, 23)
    with pytest.raises(ValueError, match='insufficient lease'):
        mod._round_budget(899)


def test_requested_rounds_reach_config_and_context(tmp_path, monkeypatch):
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    root = tmp_path / 'msmodeling'
    (root / 'optix').mkdir(parents=True)
    (root / 'optix/config.toml').write_text('[agent_optimizer]\nrun_id="test"\n')
    spec = tmp_path / 'bench_spec.json'
    spec.write_text(
        json.dumps({'perf': {'input_tokens': 128, 'output_tokens': 32, 'concurrency': 2, 'formal_requests': 48}})
    )
    brief = {
        'domain': 'hyperparam',
        'process': {'workspace_dir': str(workspace), 'read_only_paths': [str(spec)]},
        'resource_grant': {'nodes': [{'host': 'local', 'cards': [8, 9]}], 'service_ports': {'local': [18004]}},
        'baseline_reference': {'launch': {'argv': ['vllm', 'serve', '/model'], 'env': {}}},
        'identity': {'model': {'path': '/model', 'name': 'model'}},
        'measurement_protocol': {'bench_protocol': {'spec_file': {'path': str(spec)}}},
        'objective': {'constraints': {'forbidden_changes': ['tp_degree'], 'no_regression_axes': []}},
    }
    brief_path = workspace / 'handoff_brief.json'
    brief_path.write_text(json.dumps(brief))
    monkeypatch.setattr(mod, 'validate_domain_brief', lambda *a, **k: [])
    monkeypatch.setattr(
        mod,
        '_flags',
        lambda argv: {
            'host': '127.0.0.1',
            'port': 18004,
            'tensor-parallel-size': 2,
            'max-num-batched-tokens': 4096,
            'max-num-seqs': 8,
        },
    )
    monkeypatch.setattr(
        mod,
        'install_named_configs',
        lambda *a: {'models': 'test', 'others': '--config-dir test', 'frozen_concurrency': 2, 'frozen_request_rate': 0},
    )
    calls = []
    monkeypatch.setattr(mod, '_run', lambda args, workspace, env: calls.append(args) or '')
    for key, value in {
        'TUNER_OPTIX_MAX_ROUNDS': '10',
        'TUNER_DOMAIN_E2E_TIMEOUT_S': '14220',
        'MSMODELING_ROOT': str(root),
        'OPTIX_PYTHON': 'python',
        'OPTIX_DEPLOY_PATH': str(tmp_path),
        'TUNER_OPTIX_TTFT_SLO': '2',
        'TUNER_OPTIX_TPOT_SLO': '0.05',
    }.items():
        monkeypatch.setenv(key, value)
    result = mod.prepare(brief_path)
    preflight = next(args for args in calls if '--set-agent-mode' in args)
    collect = next(args for args in calls if 'collect_context.py' in args[1])
    assert preflight[preflight.index('--set-max-rounds') + 1] == '10'
    assert collect[collect.index('--max-rounds') + 1] == '10'
    assert result['max_rounds'] == 10 and result['per_round_time_limit_minutes'] == 23
