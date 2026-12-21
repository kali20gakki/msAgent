"""AISBench external-eval adapter. Caller binds execution to the verified tester.

Performance and accuracy are peer benchmark modes: both share the health,
preflight, execution and result envelope, and each owns its native evidence
pipeline. The mode never falls back to another mode.
"""
import json
import os
from pathlib import Path
import time
from urllib.parse import urlsplit
from . import aisbench_cli, accuracy_evidence
from domain_agents.common.model_service.trust_remote import resolve_trust_remote_code
from .plan_model import normalize_external_plan, validate_eval_bindings
from .process_guard import remaining, run_logged
from .protocol import ProtocolError, now
from .http_probe import wait_health_any
from .native_results import validate_native_result
from .durable import atomic_json
from .json_io import load_json
from . import metric_evidence


def require_linux():
    if __import__('sys').platform != 'linux':
        raise ProtocolError('INVALID_INPUT: production evaluator requires Linux')


def _tester_trust_remote_code(tester):
    value = resolve_trust_remote_code(
        (tester or {}).get('trust_remote_code', 'auto'),
        model_path=(tester or {}).get('model_path'),
    )
    return value['trust_remote_code']


def prepare_case(plan, bindings, case_id, folder, check_files=True):
    normalized, derived = normalize_external_plan(plan)
    validate_eval_bindings(plan, bindings)
    if derived or plan['unresolved']:
        raise ProtocolError('INVALID_INPUT: case must be normalized and reviewed')
    cases = [case for case in normalized['cases'] if case['case_id'] == case_id]
    if len(cases) != 1:
        raise ProtocolError('INVALID_INPUT: unknown case')
    case = cases[0]
    tester = bindings['testers'][plan['test_binding']]
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    spec = dict(model={'path': tester['model_path'], 'served_name': plan['service']['model'],
                       'trust_remote_code': _tester_trust_remote_code(tester)},
                benchmark={'datasets': tester['datasets']})
    config = aisbench_cli.write_config(spec, case, plan['service'], folder, check_files=check_files)
    if aisbench_cli.task_mode(case) == aisbench_cli.ACC_MODE:
        dataset = aisbench_cli.accuracy_dataset_for(tester['datasets'][case['dataset_id']])
        expectations = [[aisbench_cli.MODEL_ABBR, dataset['dataset_abbr']]]
    else:
        expectations = [['service', 'dataset']]
    (folder/'native-expectations.json').write_text(json.dumps(expectations), encoding='utf-8')
    argv = aisbench_cli.commands(tester['aisbench'], config, case, folder)[0][1]
    return case, tester, argv


def matches_prefix_target(observation, case):
    """Gate only on measured prefix coverage.

    Synthetic length is a tool target, not a promise: random token ids decoded
    to text and re-tokenized by the service never reproduce the exact count, so
    exact_match is diagnostic evidence and must not decide pass/fail.
    """
    from .aisbench_cli import synthetic_config
    minimum = synthetic_config(case)['TokenIdConfig']['PrefixLen']
    common = observation.get('common_prefix_tokens')
    return (observation.get('status') == 'MEASURED'
            and (minimum == 0 or isinstance(common, int) and common >= minimum))


def select_runner(tester, folder, deadline):
    """The caller guarantees locality: a container tester executes inside its
    container (self locally, remote via RemoteEvaluation), so no docker is used.
    """
    if not Path(tester['aisbench']).is_file() or not Path(tester['model_path']).is_dir():
        raise ProtocolError('INVALID_INPUT: AISBench or tokenizer assets unavailable')
    return run_logged


def execute_external_case(plan, bindings, case_id, folder, cancelled, *,
                          verified_local_host):
    """Must run on the explicitly verified tester; never choose local by hostname guess."""
    normalized, derived = normalize_external_plan(plan)
    validate_eval_bindings(plan, bindings)
    if derived or plan['unresolved']:
        raise ProtocolError('INVALID_INPUT: reviewed normalized plan required')
    if cancelled.is_set():
        from .process_guard import Cancelled
        raise Cancelled('Operation cancelled')
    tester = bindings['testers'][plan['test_binding']]
    if tester['host'] != verified_local_host:
        raise ProtocolError('INVALID_INPUT: tester identity mismatch')
    require_linux()
    case = next((c for c in plan['cases'] if c['case_id'] == case_id), None)
    if case is None:
        raise ProtocolError('INVALID_INPUT: unknown case')
    deadline = time.monotonic()+case['timeout_seconds']
    # Health is rechecked now; no previous deployment health claim is reused.
    # When the caller did not pin a path, accept plain vLLM (/health) and the
    # proxy variant (/healthcheck) instead of assuming /health exists.
    service = plan['service']
    health_paths = [service['health_path']] if service.get('health_path') else ['/health', '/healthcheck']
    health_evidence = wait_health_any([service['endpoint'].rstrip('/')+path for path in health_paths],
                                      deadline,cancelled)
    resolved_health_path = urlsplit(health_evidence[-1]['url']).path
    # Imports and dataset checks execute in the bound tester interpreter, under
    # the same stage deadline, rather than in the coordinator's Python environment.
    case, tester, argv = prepare_case(plan, bindings, case_id, folder,check_files=False)
    folder = Path(folder)
    (folder/'health.json').write_text(json.dumps(health_evidence), encoding='utf-8')
    runner = select_runner(tester, folder, deadline)
    environment = dict(os.environ)
    environment.update(tester.get('environment', {}))
    atomic_json(folder/'tester-environment.json', tester.get('environment', {}))
    preflight_request=folder/'preflight-request.json'
    atomic_json(preflight_request,dict(tester=tester,case=case,config=str(folder/'aisbench-config.py'), endpoint=plan['service']['endpoint'], health_path=resolved_health_path))
    bootstrap='import sys; sys.path.insert(0, '+repr(str(Path(__file__).parent.parent))+'); from deploy_eval_v2.benchmark_preflight import main; main()'
    preflight=runner([tester['python'],'-B','-c',bootstrap,'--request',str(preflight_request),
                         '--result',str(folder/'preflight.json')],folder/'preflight.log',deadline,cancelled,env=environment)
    if preflight or load_json(folder/'preflight.json').get('status')!='VERIFIED':
        raise ProtocolError('INVALID_INPUT: benchmark environment preflight failed')
    if aisbench_cli.task_mode(case) == aisbench_cli.ACC_MODE:
        result = run_accuracy_case(plan, tester, case, folder, argv, runner, environment,
                                   deadline, cancelled, verified_local_host)
    else:
        result = run_performance_case(plan, tester, case, folder, argv, runner, environment,
                                      deadline, cancelled, verified_local_host)
    (folder/'result.json').write_text(json.dumps(result, ensure_ascii=False), encoding='utf-8')
    return result


def run_performance_case(plan, tester, case, folder, argv, runner, environment,
                         deadline, cancelled, verified_local_host):
    """Perf evidence: request timing/throughput, plus optional prefix routing."""
    if case['reset_cache']:
        from .cache_reset import reset_instances
        reset_instances(plan['service'],folder,deadline,cancelled)
    metrics=plan['service'].get('metrics',[])
    metric_evidence.capture(metrics,folder,'before',deadline,cancelled)
    returncode = runner(argv, folder/'aisbench.log', deadline, cancelled,env=environment)
    metric_evidence.capture(metrics,folder,'after',deadline,cancelled)
    prefix=metric_evidence.summarize(folder,case)
    (folder/'execution.json').write_text(json.dumps({'returncode': returncode}), encoding='utf-8')
    native=validate_native_result(folder, case,deadline=deadline,cancelled=cancelled)
    synthetic=None
    if tester['datasets'][case['dataset_id']]['type']=='aisbench_synthetic':
        postflight=folder/'postflight-request.json'
        atomic_json(postflight,dict(folder=str(folder),case=case,model_path=tester['model_path'],
                                    trust_remote_code=_tester_trust_remote_code(tester)))
        script='import sys; sys.path.insert(0, '+repr(str(Path(__file__).parent.parent))+'); from deploy_eval_v2.native_postflight import main; main()'
        code=runner([tester['python'],'-B','-c',script,'--request',str(postflight)],folder/'postflight.log',deadline,cancelled,env=environment)
        if not code and (folder/'synthetic-evidence.json').exists():
            synthetic=load_json(folder/'synthetic-evidence.json')
        else:
            synthetic=dict(status='UNVERIFIED',reason='POSTFLIGHT_PROCESS_FAILED')
            atomic_json(folder/'synthetic-evidence.json',synthetic)
    from .performance_evidence import summarize
    performance=summarize(folder,case,native,deadline=deadline,cancelled=cancelled)
    verified=performance['status']=='VERIFIED'
    limitations=list(performance.get('limitations') or [])
    # Prefix routing coverage is separate from native request performance.
    # A zero ratio means no prefix is shared, so nothing needs verification.
    if case.get('shared_prefix_ratio', 0) > 0:
        if synthetic is None:
            dataset_verified = tester['datasets'][case['dataset_id']].get('generation_manifest') is not None
        else:
            dataset_verified = matches_prefix_target(synthetic, case)
        # Synthetic length is a target, not a promise; a shortfall is advisory.
        # Warmup routing limits already arrive from prefix evidence, so they are
        # not duplicated here. Only captured counters and measured query traffic
        # decide validity.
        if not dataset_verified:
            limitations.append('PREFIX_DATASET_UNVERIFIED')
        limitations.extend(prefix.get('limitations') or [])
        verified=verified and prefix['status']=='VERIFIED' and prefix['routing_coverage']=='VERIFIED'
    # Measured input length prefers native details, where AISBench reports the
    # service prompt_tokens when available and only falls back to its tokenizer.
    observed=None
    if synthetic is not None:
        observed={k: synthetic[k] for k in ('request_count','input_tokens','common_prefix_tokens') if k in synthetic}
        groups=native.get('request_groups') or []
        stats=(groups[0].get('observed_tokens') or {}).get('input_tokens') if len(groups)==1 else None
        if 'input_tokens' in observed and stats and stats['count']:
            observed['input_tokens']=dict(min=stats['min'],max=stats['max'],
                                          mean=round(stats['total']/stats['count'],3))
    result = dict(schema_version='1.0', evaluation_type='perf', service_id=plan['service']['service_id'],
                  case_id=case['case_id'], execution_status='SUCCEEDED', evidence_status='COMPLETE' if verified else 'PARTIAL',
                  performance_validity='VERIFIED' if verified else 'UNVERIFIED',
                  # The evaluation adapter has no service-release authority; deploy,
                  # release or failure paths carry the actual cleanup evidence.
                  cleanup_status='NOT_REQUESTED',
                  performance=performance,
                  performance_evidence=dict(host=verified_local_host,path=str(folder/'performance-evidence.json')),
                  prefix_metric_status=prefix['status'],prefix_evidence=dict(host=verified_local_host,path=str(folder/'prefix-evidence.json')),
                  reason='Native request performance evidence verified' if verified else 'See performance and prefix evidence for unverified conditions',
                  limitations=sorted(set(limitations)),
                  time=now(), actual_load=dict(planned=case, observed=observed))
    if synthetic is not None:
        result['synthetic_evidence']=dict(status=synthetic['status'],host=verified_local_host,path=str(folder/'synthetic-evidence.json'))
    return result


def run_accuracy_case(plan, tester, case, folder, argv, runner, environment,
                      deadline, cancelled, verified_local_host):
    """Accuracy evidence: native predictions/results; no metrics or cache reset."""
    dataset = aisbench_cli.accuracy_dataset_for(tester['datasets'][case['dataset_id']])
    # Keep the effective protocol chosen by write_accuracy_config (the
    # requested 'auto' mode may have resolved to chat/completion there).
    try:
        prepared = load_json(Path(folder)/'dataset.json', 1 << 20)
        if isinstance(prepared, dict) and prepared.get('task') == dataset.get('task') \
                and isinstance(prepared.get('api_mode'), str):
            dataset = {**dataset, 'api_mode': prepared['api_mode']}
    except (OSError, ValueError, TypeError):
        pass
    # Preflight counted the bound data in the tester namespace; reuse that
    # runtime count instead of trusting a static catalog constant.
    dataset['samples'] = load_json(Path(folder)/'preflight.json', 1 << 20)['dataset']['samples']
    returncode = runner(argv, folder/'aisbench.log', deadline, cancelled, env=environment)
    (folder/'execution.json').write_text(json.dumps({'returncode': returncode}), encoding='utf-8')
    validated = accuracy_evidence.validate_accuracy_result(folder, case, dataset,
                                                            deadline=deadline, cancelled=cancelled)
    accuracy = accuracy_evidence.summarize(folder, case, dataset, validated,
                                            deadline=deadline, cancelled=cancelled)
    verified = accuracy['status'] == 'VERIFIED'
    complete = accuracy.get('evidence_complete', verified)
    return dict(schema_version='1.0', evaluation_type='acc', service_id=plan['service']['service_id'],
                case_id=case['case_id'], execution_status='SUCCEEDED',
                evidence_status='COMPLETE' if complete else 'PARTIAL',
                accuracy_validity='VERIFIED' if verified else 'UNVERIFIED',
                # The evaluation adapter has no service-release authority; deploy,
                # release or failure paths carry the actual cleanup evidence.
                cleanup_status='NOT_REQUESTED',
                accuracy=accuracy,
                accuracy_evidence=dict(host=verified_local_host,path=str(folder/'accuracy-evidence.json')),
                limitations=list(accuracy.get('limitations') or []),
                reason='Native accuracy evidence verified' if verified else
                       'See accuracy evidence for unverified conditions',
                time=now(), actual_load=dict(case))
