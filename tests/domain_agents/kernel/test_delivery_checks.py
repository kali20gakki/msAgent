"""Patch proof stays mandatory when search/progress records are incomplete."""
import hashlib
import json
import sys
from types import SimpleNamespace

import pytest

from domain_agents.kernel import aisbench, delivery_checks
from domain_agents.kernel.artifacts import commit_result
from domain_agents.kernel.checkpoints import begin_attempt
from domain_agents.kernel.context import KernelContext, digest
from domain_agents.kernel.contracts import ContractError, atomic_json, read_json
from domain_agents.kernel.delivery import result_object
from domain_agents.kernel.source_git import SourceGit
from test_support import create_fixture


@pytest.fixture
def measured(tmp_path, monkeypatch):
    brief, _ = create_fixture(tmp_path)
    context = KernelContext.load(brief, tmp_path)
    context.brief['resource_grant'] = {'nodes': [{'host': 'localhost', 'cards': [0]}]}
    context.brief['baseline_reference']['metrics'] = {'throughput_qps': 100}
    context.brief['baseline_reference']['noise_band_pct'] = 1
    context.brief['measurement_protocol']['judge']['value'] = 120
    begin_attempt(context, resume=False)
    files = {}
    for name in ('op.py', 'other.py'):
        source = 'vllm_ascend/' + name
        content = 'VALUE = 2\n'
        sha = hashlib.sha256(content.encode()).hexdigest()
        files[source] = sha
        directory = context.evidence / 'tests' / name
        (directory / 'files/vllm_ascend').mkdir(parents=True)
        (directory / 'files' / source).write_text(content, encoding='utf-8', newline='')
        atomic_json(directory / 'validation.json', {'brief_id': context.brief['brief_id'],
                    'ok': True, 'precision_pass': True, 'label': name,
                    'plan_sha256': 'fixture-plan', 'source_files': {source: sha}})
    entries = [{'path': name, 'content': 'VALUE = 2\n', 'sha256': sha} for name, sha in files.items()]
    proposal = {'id': 'best', 'priority': 1, 'title': 'measured patch', 'kind': 'config_snapshot',
                'change': {'serving_flags': {}, 'env': {}, 'files': entries}, 'rationale': 'measured',
                'evidence_refs': [], 'expected_effect': {'metric': 'latency', 'delta_pct': -10,
                    'confidence': 'low', 'conditions': 'same workload'},
                'internal_validation': {'self_tested': False, 'protocol': None, 'observed': None},
                'reversible': True, 'artifacts': []}
    atomic_json(context.workspace / 'proposal.json', proposal)
    perf = {'source_binding': {'brief_sha256': digest(context.brief), 'files': files},
            'measurements': [{'throughput_median': value} for value in (109, 110, 111)]}
    history = [{'round': 1, 'metrics': {'throughput_qps': 110}, 'precision_pass': True,
                'service_stable': True, 'comparable': True, 'load_verified': True,
                'measurement_ref': 'workflow/perf-results.json', 'source_files': files,
                'correctness_ref': ['tests/op.py/validation.json', 'tests/other.py/validation.json']}]
    atomic_json(context.evidence / 'workflow/perf-results.json', perf)
    atomic_json(context.evidence / 'workflow/model-history.json', history)
    atomic_json(context.evidence / 'workflow/runtime-baseline.json', {'brief_sha256': digest(context.brief),
                'nodes': {'local': {'files': {name: 'original' for name in files}}}})
    # Native deployment replay has independent coverage below. Here exercise
    # selection, cumulative correctness, patch bytes, and process classification.
    monkeypatch.setattr(aisbench, 'verify_binding', lambda *_: None)
    result = result_object(context, status='completed', detail='measured', proposals=['proposal.json'],
                           turns_used=1, runtime='fixture', budget_exhausted=False)
    return context, result


def test_valid_cumulative_patch_can_deliver_without_git_or_stop_receipt(measured):
    context, result = measured
    commit_result(context, result)
    assert result['status'] == 'partial'
    assert read_json(context.result_path) == result
    normalized, report = delivery_checks.normalize_delivery(context, result)
    assert normalized == result
    assert {row['code'] for row in report['warnings']} == {'source_history_incomplete', 'search_incomplete'}
    assert report['patch']['best_round'] == 1


@pytest.mark.parametrize('fault,match', [('accuracy', 'correctness'), ('source', 'source'),
    ('metrics', 'native measurements'), ('no_gain', 'retained gain'),
    ('omitted', 'cumulative'), ('snapshot', 'modified'), ('coverage', 'cover')])
def test_process_fallback_never_hides_invalid_patch(measured, fault, match):
    context, result = measured
    history_path = context.evidence / 'workflow/model-history.json'
    history = json.loads(history_path.read_text(encoding='utf-8'))
    if fault in {'accuracy', 'snapshot'}:
        path = context.evidence / 'tests/op.py/validation.json'
        if fault == 'accuracy':
            value = read_json(path)
            value['precision_pass'] = False
            atomic_json(path, value)
        else:
            (path.parent / 'files/vllm_ascend/op.py').write_text('VALUE = 3\n')
    elif fault == 'coverage':
        history[0]['correctness_ref'].pop()
    elif fault == 'metrics':
        history[0]['metrics']['throughput_qps'] = 115
    elif fault == 'no_gain':
        history[0]['metrics']['throughput_qps'] = 100
    elif fault == 'omitted':
        path = context.workspace / 'proposal.json'
        proposal = read_json(path)
        proposal['change']['files'].pop()
        atomic_json(path, proposal)
    else:
        history[0]['source_files'] = {}
    atomic_json(history_path, history)
    with pytest.raises(ContractError, match=match):
        delivery_checks.normalize_delivery(context, result)
    assert not context.result_path.exists()


def test_source_probe_records_actual_overlay_and_detects_divergent_targets(tmp_path, monkeypatch):
    from domain_agents.kernel import runtime_install
    roots = []
    for index in range(2):
        root = tmp_path / str(index)
        (root / 'vllm_ascend').mkdir(parents=True)
        (root / 'vllm_ascend/__init__.py').write_text('')
        (root / 'vllm_ascend/op.py').write_bytes(b'VALUE = 2\n')
        roots.append(root)
    plan = {'nodes': [{'id': str(i), 'python': sys.executable, 'workspace': str(root),
                       'transport': 'local'} for i, root in enumerate(roots)],
            'services': [{'id': str(i), 'node': str(i), 'role': 'model',
                          'env': {'PYTHONPATH': str(root)}} for i, root in enumerate(roots)]}
    captured = []
    monkeypatch.setattr(runtime_install, 'capture_runtime', lambda _, names: captured.append(names))
    context = SimpleNamespace(brief={'brief_id': 'probe'})
    bound = aisbench._source_binding(context, plan)
    assert set(bound['files']) == {'vllm_ascend/__init__.py', 'vllm_ascend/op.py'}
    assert len(bound['targets']) == 2 and captured == [list(bound['files'])]
    assert bound['targets']['0']['root'] == str((roots[0] / 'vllm_ascend').resolve())
    (roots[1] / 'vllm_ascend/op.py').write_text('VALUE = 3\n')
    with pytest.raises(ContractError, match='different source'):
        aisbench._source_binding(context, plan)


def test_pending_git_conflict_is_not_treated_as_missing_history(tmp_path):
    brief, _ = create_fixture(tmp_path)
    context = KernelContext.load(brief, tmp_path)
    history = SourceGit(context, 'source', ['kernel.py'])
    history.init()
    (history.source / 'kernel.py').write_text('VALUE = 2\n')
    revision = history.attempt('candidate-001')
    atomic_json(context.evidence / 'selection.json', {'best_label': 'candidate-001'})
    atomic_json(context.evidence / 'tests/candidate-001/validation.json',
                {'source_commit': revision, 'source_files': {'kernel.py': 'wrong hash'}})
    atomic_json(context.workspace / 'proposal.json', {'id': 'best', 'change': {'files': []}})
    from domain_agents.kernel.artifacts import verify_source_history
    with pytest.raises(ContractError, match='Git revision differs'):
        verify_source_history(context, {'proposals': ['proposal.json']}, patch={'kind': 'measured'})


@pytest.mark.parametrize('fault', [None, 'error', 'case', 'source', 'reference', 'modified', 'boolean_only'])
def test_engineering_script_accuracy_without_kernel_context(measured, fault):
    context, result = measured
    directory = context.evidence / 'tests/op.py'
    path = directory / 'validation.json'
    manifest = read_json(path)
    manifest.pop('plan_sha256')
    manifest.update(kind='script_accuracy', cases=[
        {'id': 'shape-a', 'shape': [2], 'dtype': 'float32', 'atol': 0.001, 'rtol': 0.001}])
    reference = directory / 'reference.py'
    reference.write_bytes(b'VALUE = 2\n')
    sha = hashlib.sha256(reference.read_bytes()).hexdigest()
    manifest['reference'] = {'path': 'tests/op.py/reference.py', 'sha256': sha}
    report = {'precision': 'pass', 'reference_sha256': sha,
              'implementation': {'source_files': manifest['source_files'], 'fallback': False},
              'cases': [{'id': 'shape-a', 'shape': [2], 'dtype': 'float32', 'precision': 'pass',
                         'max_abs_error': 0.0, 'reference_abs_max': 2.0}]}
    if fault == 'error':
        report['cases'][0]['max_abs_error'] = 1
    elif fault == 'case':
        report['cases'] = []
    elif fault == 'source':
        report['implementation']['source_files'] = {}
    elif fault == 'reference':
        report['reference_sha256'] = 'another reference'
    elif fault == 'boolean_only':
        manifest.pop('kind')
    atomic_json(directory / 'accuracy.json', report)
    manifest['accuracy_report'] = {'path': 'tests/op.py/accuracy.json',
        'sha256': hashlib.sha256((directory / 'accuracy.json').read_bytes()).hexdigest()}
    atomic_json(path, manifest)
    if fault == 'modified':
        atomic_json(directory / 'accuracy.json', {'precision': 'pass'})
    if fault is None:
        value, check = delivery_checks.normalize_delivery(context, result)
        assert value['status'] == 'partial' and check['patch']['kind'] == 'model_measurement'
    else:
        with pytest.raises(ContractError, match='correctness|case|accuracy'):
            delivery_checks.normalize_delivery(context, result)
