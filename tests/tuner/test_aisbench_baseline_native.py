import time
from hashlib import sha256
from types import SimpleNamespace

import pytest

from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.durable import atomic_json
from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.event_journal import Journal
from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.task_summary import summarize
from tuner.executors import aisbench_baseline_result, service
from tuner.resources import aisbench_release
from tuner.resources.service import ServiceManager, baseline_task_id, pd_task_id
from tuner.tasks.model import RunnerContext, Task


@pytest.mark.parametrize(('mode', 'problem'), [
    ('acc', 'invalid_truncation_reason'), ('perf', 'missing_summary_id'),
    ('acc', 'missing_phases'), ('acc', 'missing_phases_still_running'),
    ('perf', None), ('perf', 'owned_released'), ('perf', 'owned_wrong_service'),
    ('perf', 'owned_not_stopped'), ('perf', 'wrong_window'), ('perf', 'wrong_service'), ('perf', 'offline'),
    ('perf', 'different_workload'), ('perf', 'request_count'), ('perf', 'tampered'), ('perf', 'summary_without_service_id'),
    ('perf', 'nested_native_status_service_id'), ('perf', 'contradicting_native_status_service_id'),
    ('acc', None), ('acc', 'subset'), ('acc', 'cleanup'), ('acc', 'unverified'),
    ('acc', 'renamed_handle'), ('acc', 'renamed_handle_wrong_endpoint'),
    ('acc', 'renamed_handle_loopback_alias'), ('acc', 'default_generation_kwargs'),
    ('acc', 'changed_generation_kwargs'),
    ('acc', 'generation_extra_default'), ('acc', 'generation_configured_missing'),
    ('acc', 'generation_configured_changed'),
])
def test_collects_only_matching_native_baseline_results(tmp_path, monkeypatch, mode, problem):
    task = 'base'
    runtime, delivery = tmp_path / 'a' / task, tmp_path / 'delivery' / task
    config = delivery / 'control.json'
    node = {'host': 'worker', 'python': '/usr/bin/python3', 'allowed_root': str(runtime.parent)}
    binding = {**node, 'self': True, 'root': str(runtime), 'task_root': str(delivery)}
    atomic_json(config, {'tasks': {task: binding}})
    owned = mode == 'perf'
    original = {'service_id': 'svc-original', 'endpoint': 'http://192.0.2.10:8000', 'model': 'model'}
    if owned:
        atomic_json(delivery / 'results/deploy/stage-result.json', {
            'execution_status': 'SUCCEEDED', 'endpoint': original['endpoint'], 'cleanup_status': 'NOT_REQUESTED',
        })
    else:
        (delivery / 'progress.log').write_text('PHASE stop-runtime 0 0.1 2026-11-28T03:00:00Z\n', encoding='utf-8')
    validity = 'performance_validity' if owned else 'accuracy_validity'
    identity = dict(task_id=task, operation_id='eval', service_id=original['service_id'], case_id=mode,
                    evaluation_type=mode)
    if problem == 'wrong_service':
        identity['service_id'] = 'unrelated'
    elif problem in ('renamed_handle', 'renamed_handle_wrong_endpoint'):
        # 柄重命名形态：评测任务按 CLI 外部命名空间登记（svc-external），
        # 派单柄仍是部署方 service.json 的 svc-original——物理等价与否由
        # 冻结 plan 的 endpoint+model 决定。
        identity['service_id'] = 'svc-external'
    result = {**identity, 'execution_status': 'SUCCEEDED', 'evidence_status': 'COMPLETE',
              validity: 'UNVERIFIED' if problem == 'unverified' else 'VERIFIED'}
    # 交付根目录按 agent 的 <kind>-<operation_id> 约定命名（真机 1.95 实证）：
    # task-summary 的 operation_id 是目录名（eval-eval），journal 事件是裸值（eval）——
    # 比对真源是摘要内嵌字段，外壳前缀不参与判定。
    native_path = runtime / 'results/eval/stage-result.json'
    benchmark = native_path.parent / 'benchmark'
    if owned:
        params = dict(steady_state=False, concurrency=4, formal_requests=40)
        # The verified total window must be used even if the JSON also has stable values.
        atomic_json(benchmark / 'outputs/run/performances/service/dataset.json', {
            'Output Token Throughput': {'stable': '13 token/s', 'total': '21 token/s'},
        })
        groups = [dict(stage='stable' if problem == 'wrong_window' else 'total', status='VERIFIED', requests=42 if problem == 'request_count' else 40,
                       summary_ref='outputs/run/performances/service/dataset.json')]
        evidence = benchmark / 'performance-evidence.json'
        atomic_json(evidence, {'groups': groups})
        result.update(performance={'groups': groups}, performance_evidence={'path': str(evidence)},
                      actual_load={'planned': {**params, 'concurrency': 8 if problem == 'different_workload' else 4}})
    else:
        params = dict(concurrency=4, max_out_len=512, generation_kwargs={'temperature': 0})
        load = dict(params)
        if problem == 'default_generation_kwargs':
            load['generation_kwargs'] = {'temperature': 0, 'top_p': 0.95}
        elif problem == 'changed_generation_kwargs':
            load['generation_kwargs'] = {'temperature': 0, 'top_p': 0.5}
        elif problem == 'generation_extra_default':
            load['generation_kwargs'] = {'temperature': 0, 'top_p': 0.95}
        elif problem == 'generation_configured_missing':
            params['generation_kwargs'] = {'temperature': 0, 'top_p': 0.95}
            load['generation_kwargs'] = {'temperature': 0}
        elif problem == 'generation_configured_changed':
            params['generation_kwargs'] = {'temperature': 0, 'top_p': 0.95}
            load['generation_kwargs'] = {'temperature': 0, 'top_p': 0.9}
        evidence = benchmark / 'accuracy-evidence.json'
        atomic_json(evidence, {})
        atomic_json(benchmark / 'validated.json', {'predictions_ref': 'native/predictions.jsonl'})
        atomic_json(benchmark / 'native/predictions.jsonl', {})
        result.update(actual_load=load, accuracy_evidence={'path': str(evidence)},
                      accuracy=dict(dataset='gpqa_diamond', dataset_samples=198,
                                    task='gpqa_gen_0_shot_cot_chat_prompt',
                                    num_samples=30 if problem == 'subset' else 198, value=22.0,
                                    subset=problem == 'subset', unit='percent'))
    if problem == 'invalid_truncation_reason':
        result['accuracy']['validity_reasons'] = 42
    atomic_json(native_path, result)
    artifact_ref = native_path.relative_to(runtime).as_posix()
    checksum = sha256(native_path.read_bytes()).hexdigest()
    # 交付摘要落在 kind- 前缀目录下（外壳）——刀④后收集器不读外壳，留场验证
    # 「外壳形态漂移不影响收账」
    delivery_ref = 'results/eval-eval/stage-result.json'
    receipt = {**result, 'artifact_ref': artifact_ref, 'node_root': str(runtime), 'sha256': checksum}
    if problem in ('summary_without_service_id', 'nested_native_status_service_id', 'contradicting_native_status_service_id'):
        receipt.pop('service_id')
    if problem == 'nested_native_status_service_id':
        receipt['native_status'] = {'service_id': identity['service_id']}
    elif problem == 'contradicting_native_status_service_id':
        receipt['native_status'] = {'service_id': 'unrelated'}
    atomic_json(delivery / delivery_ref, receipt)
    if owned:
        # runtime 侧服务登记（保留面真源）：service.json + 无 release 回执
        atomic_json(runtime / 'service.json', {'task_id': task, 'ownership': 'owned',
                                               **original})
    journal = Journal(runtime, task)
    journal.append('evaluation.completed', 'eval', 1, 'EVALUATED', dict(
        service_id=identity['service_id'], case_id=mode, result_ref=artifact_ref, result_sha256=checksum,
        execution_status='SUCCEEDED', evidence_status='COMPLETE', evaluation_type=mode,
        **{validity: result[validity]},
    ))
    owned_release = problem in ('owned_released', 'owned_wrong_service', 'owned_not_stopped')
    if owned_release:
        journal.append('release.completed', 'release', 2, 'RELEASED', {
            'service_id': 'unrelated' if problem == 'owned_wrong_service' else original['service_id'],
            'resource_results_ref': 'results/release/stage-result.json', 'result_sha256': 'a' * 64,
        })
        if problem != 'owned_not_stopped':
            (delivery / 'progress.log').write_text('PHASE stop-runtime 0 0.1 2026-11-28T03:00:00Z\n', encoding='utf-8')
    if not owned:
        journal.append('operation.cancelled', 'cancel', 2, 'CANCELLED', {
            'cleanup_status': 'UNVERIFIED' if problem == 'cleanup' else 'VERIFIED',
            'evidence_ref': 'results/terminal/cancel.json',
        })
    if problem == 'tampered':
        atomic_json(native_path, {**result, 'other': 'modified'})
    if problem in ('renamed_handle', 'renamed_handle_wrong_endpoint', 'renamed_handle_loopback_alias'):
        # 柄重命名调和面：派单柄与评测任务登记柄不同（部署方 service.json 柄 vs
        # CLI 外部柄），冻结 plan 登记的物理身份决定能否放行——endpoint+model
        # 全等＝同一物理服务放行；endpoint 不同＝物理漂移照拒。loopback alias
        # 形态（真机实锤）：派单面 127.0.0.1 与 plan 面容器 IP 是同一 vllm 的
        # 两个监听地址，端口+模型全等即同一服务放行。
        atomic_json(delivery / 'prepare-inputs/plan.json', {'service': {
            'service_id': 'svc-external', 'model': original['model'],
            'endpoint': {'renamed_handle': original['endpoint'],
                         'renamed_handle_wrong_endpoint': 'http://192.0.2.99:9999',
                         'renamed_handle_loopback_alias': 'http://192.0.2.10:8000'}[problem]}})
    status = {'task_state': 'EVALUATED' if owned else 'CANCELLED', 'offline': not owned or problem == 'offline'}

    if owned_release:
        from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2 import task_snapshot
        monkeypatch.setattr(task_snapshot, 'runtime_stopped', lambda _: problem != 'owned_not_stopped')
        status = {'task_state': 'RELEASED', 'offline': True}

    def cli(bound, _deadline, action, *args):
        assert bound == config and action == 'task-summary' and args == ('--task-ref', task)
        doc = summarize(binding, task, status=status)
        if problem == 'missing_summary_id':
            doc['summary']['task'].pop('id')
        if problem in ('missing_phases', 'missing_phases_still_running'):
            from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2 import task_snapshot
            doc['summary'].pop('phases', None)
            monkeypatch.setattr(task_snapshot, 'runtime_stopped', lambda _: problem == 'missing_phases')
        return doc

    monkeypatch.setattr(aisbench_baseline_result, '_cli', cli)
    args = (config, time.monotonic() + 10, delivery, runtime, node, mode, task, original, params)
    if owned_release:
        from domain_agents.optix.aisbench import collect_released

        def collect_result():
            return collect_released(*args)
    else:
        def collect_result():
            return aisbench_baseline_result.collect(*args, retain=owned)

    advisory = ('offline', 'cleanup', 'missing_phases_still_running',
                'different_workload', 'request_count', 'contradicting_native_status_service_id',
                'changed_generation_kwargs', 'generation_configured_missing', 'generation_configured_changed')
    if problem and problem not in advisory and problem not in ('summary_without_service_id', 'nested_native_status_service_id',
                                   'renamed_handle', 'renamed_handle_loopback_alias',
                                   'invalid_truncation_reason', 'missing_summary_id', 'missing_phases',
                                   'default_generation_kwargs', 'generation_extra_default', 'owned_released'):
        with pytest.raises(ValueError):
            collect_result()
    else:
        _, metrics, refs = collect_result()
        assert native_path in refs
        if problem in advisory and problem != 'contradicting_native_status_service_id':
            assert metrics["warnings"]
        assert metrics['throughput_median' if owned else 'accuracy_pct'] == (21.0 if owned else 22.0)


@pytest.mark.parametrize('problem', [None, 'missing_case', 'wrong_service', 'duplicate_case'])
@pytest.mark.parametrize('source_bound', [False, True])
def test_kernel_collects_three_native_cases_for_one_service(tmp_path, monkeypatch, problem, source_bound):
    from domain_agents.common.model_service.aisbench_cleanup import DELIVERY, DISPATCH, kernel_task_id
    from domain_agents.kernel import aisbench
    from domain_agents.kernel.aisbench import collect
    from domain_agents.kernel.context import digest

    workspace = tmp_path / 'kernel/c0-r1'
    task = kernel_task_id(workspace, 'o0', shared=True)
    runtime = tmp_path / 'a' / task
    delivery = workspace / DELIVERY / task
    folder = workspace / DISPATCH / 'o0'
    config = delivery / 'control.json'
    node = {'host': 'worker', 'python': '/usr/bin/python3', 'allowed_root': str(runtime.parent)}
    binding = {**node, 'self': True, 'root': str(runtime), 'task_root': str(delivery)}
    params = {'steady_state': False, 'formal_requests': 40}
    atomic_json(folder / 'top_input.json', {
        'task': {'id': task, 'control_node': 'control', 'action': 'deploy_and_eval'},
        'nodes': {'control': node}, 'deliverables': {'local_dir': str(delivery.parent)},
        'evaluation': {'params': params},
    })
    atomic_json(config, {'tasks': {task: binding}})
    atomic_json(runtime / 'service.json', {
        'task_id': task, 'ownership': 'owned', 'service_id': 'original',
        'endpoint': 'http://192.0.2.10:8000', 'model': 'model',
    })
    atomic_json(delivery / 'results/deploy/stage-result.json', {
        'execution_status': 'SUCCEEDED', 'endpoint': 'http://192.0.2.10:8000', 'cleanup_status': 'NOT_REQUESTED',
    })
    journal = Journal(runtime, task)
    # Write in a different order; filesystem iteration must not dictate the result order.
    for serial, index in enumerate((3, 1, 2), 1):
        if index == 3 and problem == 'missing_case':
            continue
        operation, case = f'op-{serial}', f'perf-{index}'
        if index == 3 and problem == 'duplicate_case':
            case = 'perf-2'
        service_id = 'other' if index == 3 and problem == 'wrong_service' else 'original'
        ref = f'results/{operation}/stage-result.json'
        native = runtime / ref
        benchmark = native.parent / 'benchmark'
        atomic_json(benchmark / 'dataset.json', {'Output Token Throughput': {'total': f'{20 + index} token/s'}})
        evidence = benchmark / 'performance-evidence.json'
        group = {'stage': 'total', 'status': 'VERIFIED', 'requests': 40, 'summary_ref': 'dataset.json'}
        atomic_json(evidence, {'groups': [group]})
        stage = dict(task_id=task, operation_id=operation, service_id=service_id, case_id=case,
                     evaluation_type='perf', execution_status='SUCCEEDED', evidence_status='COMPLETE',
                     performance_validity='VERIFIED', performance={'groups': [group]},
                     performance_evidence={'path': str(evidence)}, actual_load={'planned': params})
        atomic_json(native, stage)
        checksum = sha256(native.read_bytes()).hexdigest()
        atomic_json(delivery / ref, {**stage, 'artifact_ref': ref, 'node_root': str(runtime), 'sha256': checksum})
        journal.append('evaluation.completed', operation, serial, 'EVALUATED', dict(
            service_id=service_id, case_id=case, result_ref=ref, result_sha256=checksum,
            execution_status='SUCCEEDED', evidence_status='COMPLETE', evaluation_type='perf',
            performance_validity='VERIFIED',
        ))

    def cli(actual, _deadline, verb, *args):
        assert (actual, verb, args) == (config, 'task-summary', ('--task-ref', task))
        return summarize(binding, task, status={'task_state': 'EVALUATED'})

    monkeypatch.setattr(aisbench_baseline_result, '_cli', cli)
    context = SimpleNamespace(workspace=workspace, run_root=tmp_path, brief={'brief_id': 'native'},
                              writable=lambda p: p, remaining=lambda: 60)
    if source_bound:
        source_binding = {'brief_sha256': digest(context.brief), 'files': {'vllm_ascend/op.py': 'measured'},
                   'targets': {'worker': {'root': '/package', 'files': {'vllm_ascend/op.py': 'measured'}}},
                   'service_plan': {'identity': 'frozen'}}
        source_binding['service_plan_sha256'] = digest(source_binding['service_plan'])
        atomic_json(folder / 'source-binding.json', source_binding)
        atomic_json(folder / 'deploy-plan.json', {'plan': 'frozen'})
        atomic_json(folder / 'deploy-bindings.json', {'bindings': 'frozen'})
        # Real native frozen verification has its own PD deployment test.
        monkeypatch.setattr(aisbench, '_verify_deployed_inputs', lambda *_: None)
        monkeypatch.setattr(aisbench, '_source_binding', lambda *_: source_binding)
    if problem:
        with pytest.raises(ValueError, match='frozen evaluation cases|original service'):
            collect(context, 'o0')
        assert not (folder / 'perf-results.json').exists()
    else:
        output = collect(context, 'o0')
        assert output['service_json'] == str(runtime / 'service.json')
        assert [(m['case_id'], m['throughput_median']) for m in output['measurements']] == [
            ('perf-1', 21.0), ('perf-2', 22.0), ('perf-3', 23.0),
        ]
        assert (folder / 'perf-results.json').is_file()
        if source_bound:
            aisbench.verify_binding(context, output)
            # Cleanup grows the lifecycle journal without changing measurement evidence.
            journal.append('operation.cancelled', 'cleanup', 4, 'CANCELLED', {
                'request_id': 'cleanup', 'kind': 'cancel', 'cleanup_status': 'VERIFIED',
                'evidence_ref': 'results/cleanup.json'})
            aisbench.verify_binding(context, output)
            atomic_json(runtime / 'results/op-1/stage-result.json', {'modified': True})
            with pytest.raises(ValueError, match='artifact changed'):
                aisbench.verify_binding(context, output)


@pytest.mark.parametrize('task_id', [baseline_task_id, pd_task_id], ids=['single', 'pd'])
@pytest.mark.parametrize('released', [True, False])
def test_baseline_handoff_uses_original_release_without_extra_probe(tmp_path, monkeypatch, task_id, released):
    task = task_id(tmp_path)
    runtime = tmp_path / 'a' / task
    config = tmp_path / 'baseline/aisbench/delivery' / task / 'control.json'
    registration = {'task_id': task, 'service_id': 'svc-original', 'ownership': 'owned'}
    atomic_json(runtime / 'service.json', registration)
    atomic_json(runtime / '.runtime/launch-identity.json', {'task_id': task, 'nonce': 'baseline-original'})
    atomic_json(config, {'tasks': {task: {'self': True, 'root': str(runtime), 'task_root': str(config.parent)}}})
    manager = ServiceManager(tmp_path)
    monkeypatch.setattr(manager, 'is_running', lambda: pytest.fail('Tuner should trust the release verdict'))
    commands = []

    def cli(actual, _deadline, action, *args):
        assert actual == config
        if action == 'get-status':
            state = ('RELEASED' if released else 'RECOVERY_REQUIRED') if 'release' in commands else 'EVALUATED'
            reply = dict(task_id=task, service_id='svc-original', task_version=5, task_state=state)
        elif action == 'release':
            assert aisbench_release._read(runtime / 'tuner-release.json')['task_ref'] == task
            reply = {}
        elif action == 'stop-runtime':
            assert aisbench_release._read(runtime / 'tuner-stop-runtime.json')['nonce'] == 'baseline-original'
            reply = {'runtime_stopped': True}
        else:
            pytest.fail(action)
        commands.append(action)
        return reply

    monkeypatch.setattr(aisbench_release, '_cli', cli)
    context = RunnerContext(Task('stop', 'service.stop', 'CLOSE', 0, {}), tmp_path)
    result = service.stop(context, SimpleNamespace(service_manager=lambda: manager))
    assert result.ok is released
    assert ('stop-runtime' in commands) is released
    assert (manager.deployed_service() is None) is released
    assert (runtime / 'service.json').is_file()


def test_accuracy_truncation_fields_and_progress_summary(tmp_path):
    import json
    from tuner.executors.aisbench_baseline_result import accuracy_truncation_fields
    from tuner.state.progress import _summarize_baseline

    fields = accuracy_truncation_fields({
        "num_samples": 198,
        "truncated_samples": 125,
        "truncation_ratio": 0.631313,
        "validity_reasons": ["ACC_OUTPUT_TRUNCATED"],
    })
    assert fields["truncation_ratio"] == 0.631313
    assert fields["truncated_samples"] == 125
    assert "aisbench.accuracy_max_out_len" in fields["truncation_warning"]

    (tmp_path / "baseline").mkdir()
    (tmp_path / "baseline" / "baseline.json").write_text(json.dumps({
        "throughput_median": 199.4,
        "gpqa": {"accuracy_pct": 21.21, **fields},
    }), encoding="utf-8")
    summary, metrics = _summarize_baseline(tmp_path, None)
    assert "5%以上case输出被截断无效" in summary
    assert "aisbench.accuracy_max_out_len" in summary
    assert metrics["gpqa_truncation_ratio"] == 0.631313


def test_collect_waits_for_a_running_task_instead_of_contract_error(tmp_path, monkeypatch):
    """RUNNING 且还没有 completed 事件＝评测仍在跑，不是“没有 case”。"""
    task = "base"
    runtime, delivery = tmp_path / "a" / task, tmp_path / "delivery" / task
    config = delivery / "control.json"
    node = {"host": "worker", "python": "/usr/bin/python3", "allowed_root": str(runtime.parent)}
    binding = {**node, "self": True, "root": str(runtime), "task_root": str(delivery)}
    atomic_json(config, {"tasks": {task: binding}})
    runtime.mkdir(parents=True)
    (runtime / "task.jsonl").write_text("", encoding="utf-8")

    monkeypatch.setattr(
        aisbench_baseline_result, "_cli",
        lambda *_args, **_kwargs: summarize(binding, task, status={"task_state": "RUNNING"}),
    )
    args = (config, time.monotonic() - 1, delivery, runtime, node, "acc", task, {}, {})
    with pytest.raises(TimeoutError, match="did not reach a terminal state"):
        aisbench_baseline_result.collect_cases(*args, retain=False)


def test_collect_waits_for_a_new_task_instead_of_contract_error(tmp_path, monkeypatch):
    """NEW 且还没有 completed 事件＝任务刚创建、尚未 accept 命令，不是“没有 case”。"""
    task = "base"
    runtime, delivery = tmp_path / "a" / task, tmp_path / "delivery" / task
    config = delivery / "control.json"
    node = {"host": "worker", "python": "/usr/bin/python3", "allowed_root": str(runtime.parent)}
    binding = {**node, "self": True, "root": str(runtime), "task_root": str(delivery)}
    atomic_json(config, {"tasks": {task: binding}})
    runtime.mkdir(parents=True)
    (runtime / "task.jsonl").write_text("", encoding="utf-8")

    monkeypatch.setattr(
        aisbench_baseline_result, "_cli",
        lambda *_args, **_kwargs: summarize(binding, task, status={"task_state": "NEW"}),
    )
    args = (config, time.monotonic() - 1, delivery, runtime, node, "acc", task, {}, {})
    with pytest.raises(TimeoutError, match="did not reach a terminal state"):
        aisbench_baseline_result.collect_cases(*args, retain=False)


@pytest.mark.parametrize("state, verified", [("RUNNING", True), ("RELEASED", True), ("RUNNING", False)])
def test_owned_task_recovery_cancels_and_confirms_runtime(tmp_path, monkeypatch, state, verified):
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2 import process_io, task_snapshot

    runtime = tmp_path / "task"
    runtime.mkdir()
    config = tmp_path / "control.json"
    atomic_json(config, {"tasks": {"task": {"self": True, "root": str(runtime)}}})
    identity = {"task_id": "task", "nonce": "original"}
    monkeypatch.setattr(aisbench_release, "_identity", lambda _: identity)
    monkeypatch.setattr(process_io, "probe_identity", lambda *_a, **_k: {"identity": identity})
    monkeypatch.setattr(task_snapshot, "runtime_stopped", lambda _: False)
    current = {"task_id": "task", "task_state": state, "task_version": 1,
               "operation_id": "eval" if state == "RUNNING" else None, "next_cursor": 1}
    events = [{"type": "release.completed", "data": {}}] if state == "RELEASED" else []
    monkeypatch.setattr(aisbench_release, "_events", lambda _: events)
    calls = []

    def cli(_config, _deadline, action, *args):
        calls.append(action)
        if action == "get-status":
            return dict(current)
        if action == "cancel":
            request = aisbench_release._read(runtime / "tuner-cancel-task.json")
            assert request["scope"] == "task" and request["expected_version"] == 1
            current.update(task_state="CANCELLED", operation_id=None)
            events.append({"type": "operation.cancelled", "data": {
                "cleanup_status": "VERIFIED" if verified else "UNVERIFIED"}})
            return {}
        if action == "stop-runtime":
            assert aisbench_release._read(runtime / "tuner-stop-runtime.json")["nonce"] == "original"
            return {"runtime_stopped": True}
        raise AssertionError(action)

    monkeypatch.setattr(aisbench_release, "_cli", cli)
    if verified:
        aisbench_release.recover_owned_task(runtime, config)
        assert calls[-1] == "stop-runtime"
        assert ("cancel" in calls) == (state == "RUNNING")
    else:
        with pytest.raises(ValueError, match="did not verify"):
            aisbench_release.recover_owned_task(runtime, config)
        assert "stop-runtime" not in calls
