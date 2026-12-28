"""Additional handler-level tests for FINAL_BENCH composition handoff."""
from __future__ import annotations

from types import SimpleNamespace

from tuner.phases.handlers import _final_bench


class _Ctx:
    def __init__(self, run_dir, resolved, done=()):
        self.store = SimpleNamespace(run_dir=run_dir, all_artifacts=lambda: [], tasks_by_state=lambda _: [])
        self.resolved = resolved
        self._done = set(done)

    def measurement_failed(self, kind, number=None):
        return False

    def done(self, kind):
        return kind in self._done

    def task(self, kind, params=None, **kwargs):
        return {"kind": kind, "params": params, **kwargs}


def test_final_bench_requests_composition_first(tmp_path):
    ctx = _Ctx(tmp_path, {"serve_command": ["vllm", "serve", "/m"]})
    tasks = _final_bench(ctx)
    assert [task["kind"] for task in tasks] == ["final.compose"]


def test_final_bench_only_hands_off_collected_deliveries(tmp_path):
    ctx = _Ctx(tmp_path, {})
    ctx.store.all_artifacts = lambda: [
        dict(type="domain_result", produced_by_task=task, path=f"{task}/result.json", sha256=task)
        for task in ("first", "winner", "rejected")
    ]
    ctx.store.tasks_by_state = lambda _: [
        dict(task_id=task, kind="domain.collect", params_json={"slot": "hyperparam"})
        for task in ("first", "winner", "rejected", "poll")
    ]
    ctx.store.task_metrics = lambda task: {
        "first": {"status": "completed", "proposals": 1},
        "winner": {"status": "partial", "proposals": 1},
        "rejected": {"status": "completed", "proposals": 0},
        "poll": {"still_running": True},
    }[task]
    assert _final_bench(ctx)[0]["params"]["accepted"] == {
        "hyperparam": {"path": "winner/result.json"}
    }


def test_final_bench_uses_composed_resolved(tmp_path):
    composed = {"serve_command": ["vllm", "serve", "/m"], "marker": "composed"}
    path = tmp_path / "final_bench" / "resolved.json"
    path.parent.mkdir(parents=True)
    path.write_text('{"serve_command": ["vllm", "serve", "/m"], "marker": "composed"}', encoding="utf-8")
    ctx = _Ctx(tmp_path, {"serve_command": ["vllm", "serve", "/m"]}, done={"final.compose"})
    tasks = _final_bench(ctx)
    assert tasks[0]["kind"] == "baseline.aisbench_perf"
    assert tasks[0]["params"]["resolved"] == composed


def test_final_bench_uses_collect_decision_when_one_proposal_was_rejected(tmp_path):
    import json
    from tuner.executors.final_compose import run

    ctx = _Ctx(tmp_path, {"serve_command": ["vllm", "serve", "/m", "--max-model-len", "8192"]})
    ctx.store.all_artifacts = lambda: [
        dict(type="domain_result", produced_by_task="collect", path="result.json")
    ]
    ctx.store.tasks_by_state = lambda _: [
        dict(task_id="collect", kind="domain.collect", params_json={"slot": "hyperparam"})
    ]
    ctx.store.task_metrics = lambda _: {
        "status": "completed", "proposals": 1, "proposals_rejected": [{"path": "bad.json"}],
    }
    (tmp_path / "result.json").write_text(json.dumps({
        "proposals": ["bad.json", "good.json"], "claimed_summary": {"best_proposal_id": "bad"},
    }))
    for name, size in (("bad", 9), ("good", 64)):
        (tmp_path / f"{name}.json").write_text(json.dumps({
            "id": name, "kind": "config_snapshot", "change": {"serving_flags": {"max-num-seqs": size}},
        }))
    task = SimpleNamespace(**_final_bench(ctx)[0])
    assert run(SimpleNamespace(task=task), SimpleNamespace(run_dir=tmp_path)).ok
    ctx._done.add("final.compose")
    perf, = _final_bench(ctx)
    assert perf["params"]["resolved"]["serve_args"]["max_num_seqs"] == 64


def test_final_bench_legacy_does_not_retrofit(tmp_path):
    legacy = tmp_path / "final_bench" / "e2e" / "perf_summary.json"
    legacy.parent.mkdir(parents=True)
    legacy.write_text("{}", encoding="utf-8")
    baseline = {"serve_command": ["vllm", "serve", "/m"], "marker": "baseline"}
    ctx = _Ctx(tmp_path, baseline)
    tasks = _final_bench(ctx)
    assert tasks[0]["kind"] == "baseline.aisbench_perf"
    assert tasks[0]["params"]["resolved"] == baseline


def test_final_bench_missing_registration_and_lost_resolved_still_dispatch(tmp_path, caplog):
    from tuner.executors.final_compose import run

    base = {"serve_command": ["vllm", "serve", "/m"]}
    ctx = _Ctx(tmp_path, base)
    ctx.store.tasks_by_state = lambda _: [
        dict(task_id=slot, kind="domain.collect", params_json={"slot": slot})
        for slot in ("kernel", "hyperparam")
    ]
    ctx.store.task_metrics = lambda _: {"status": "completed", "proposals": 1}
    task = SimpleNamespace(**_final_bench(ctx)[0])
    result = run(SimpleNamespace(task=task), SimpleNamespace(run_dir=tmp_path))
    assert result.ok and "hyperparam" in str(result.metrics["warnings"])
    assert result.metrics["roles"]["kernel"] == "collected"
    ctx._done.add("final.compose")
    (tmp_path / "final_bench/resolved.json").write_text("{")
    perf, = _final_bench(ctx)
    assert perf["kind"] == "baseline.aisbench_perf"
    assert perf["params"]["resolved"] == base
    assert "重新合成" in caplog.text


def test_final_bench_hands_off_only_collected_workload(tmp_path):
    ctx = _Ctx(tmp_path, {})
    ctx.store.all_artifacts = lambda: [
        dict(type="domain_result", produced_by_task=task, path=f"{task}/result.json")
        for task in ("selected", "failed", "empty")
    ]
    ctx.store.tasks_by_state = lambda _: [
        dict(task_id=task, kind="domain.collect", params_json={"slot": "hyperparam"})
        for task in ("selected", "failed", "empty")
    ]
    workload = {"concurrency": 20, "requires_proposal": False}
    ctx.store.task_metrics = lambda task: {
        "selected": {"status": "exhausted", "proposals": 0, "workload_recommendation": workload},
        "failed": {"status": "failed", "proposals": 0, "workload_recommendation": {"concurrency": 24}},
        "empty": {"status": "exhausted", "proposals": 0},
    }[task]
    assert _final_bench(ctx)[0]["params"]["accepted"] == {
        "hyperparam": {"workload": workload, "workload_result": "selected/result.json"}
    }


def test_final_bench_recomposition_restores_accepted_workload(tmp_path):
    import json
    from hashlib import sha256
    from tuner.executors.final_workload import recommendation_for

    spec_path = tmp_path / "bench_spec.json"
    spec_path.write_text(json.dumps({"perf": {"concurrency": 16, "formal_requests": 80}}))
    base = {"serve_command": ["vllm", "serve", "/m"]}
    ctx = _Ctx(tmp_path, base, done={"final.compose"})
    workload = {"ref": "domains/hyperparam/c0-r1/workload-recommendation.json", "concurrency": 20,
                "requires_proposal": False, "bench_spec_sha256": sha256(spec_path.read_bytes()).hexdigest()}
    ctx.store.all_artifacts = lambda: [dict(type="domain_result", produced_by_task="collect",
                                           path="domains/hyperparam/c0-r1/result.json")]
    ctx.store.tasks_by_state = lambda _: [dict(task_id="collect", kind="domain.collect",
                                               params_json={"slot": "hyperparam"})]
    ctx.store.task_metrics = lambda _: {"status": "exhausted", "proposals": 0, "workload_recommendation": workload}
    perf, = _final_bench(ctx)
    assert perf["params"]["resolved"] == base
    assert json.loads((tmp_path / "final_bench/resolved.json").read_bytes()) == base
    assert recommendation_for(tmp_path)[1]["concurrency"] == 20


def test_final_workload_recomputes_requests_and_warmups_for_recommended_concurrency(tmp_path):
    import json
    from hashlib import sha256
    from tuner.executors.final_workload import recommendation_for

    spec_path = tmp_path / "bench_spec.json"
    spec_path.write_text(json.dumps({
        "perf": {"concurrency": 16, "formal_requests": 240, "num_warmups": 16}
    }))
    composition = tmp_path / "final_bench" / "composition.json"
    composition.parent.mkdir(parents=True)
    composition.write_text(json.dumps({"roles": {"hyperparam": {"workload": {
        "ref": "domains/hyperparam/c0-r1/workload-recommendation.json",
        "concurrency": 192,
        "bench_spec_sha256": sha256(spec_path.read_bytes()).hexdigest(),
    }}}}))

    perf = recommendation_for(tmp_path)[1]
    assert perf["concurrency"] == 192
    assert perf["formal_requests"] == 192 * 15
    assert perf["num_warmups"] == 192


def test_final_workload_preserves_larger_explicit_requests(tmp_path):
    import json
    from hashlib import sha256
    from tuner.executors.final_workload import recommendation_for

    spec_path = tmp_path / "bench_spec.json"
    spec_path.write_text(json.dumps({
        "perf": {"concurrency": 16, "formal_requests": 4000, "num_warmups": 500}
    }))
    composition = tmp_path / "final_bench" / "composition.json"
    composition.parent.mkdir(parents=True)
    composition.write_text(json.dumps({"roles": {"hyperparam": {"workload": {
        "ref": "domains/hyperparam/c0-r1/workload-recommendation.json",
        "concurrency": 192,
        "bench_spec_sha256": sha256(spec_path.read_bytes()).hexdigest(),
    }}}}))

    perf = recommendation_for(tmp_path)[1]
    assert perf["formal_requests"] == 4000
    assert perf["num_warmups"] == 500


def test_final_workload_invalid_concurrency_falls_back_to_frozen_spec(tmp_path):
    import json
    from hashlib import sha256
    from tuner.executors.final_workload import recommendation_for

    frozen = {"concurrency": 16, "formal_requests": 240, "num_warmups": 16}
    spec_path = tmp_path / "bench_spec.json"
    spec_path.write_text(json.dumps({"perf": frozen}))
    composition = tmp_path / "final_bench" / "composition.json"
    composition.parent.mkdir(parents=True)
    composition.write_text(json.dumps({"roles": {"hyperparam": {"workload": {
        "ref": "domains/hyperparam/c0-r1/workload-recommendation.json",
        "concurrency": "not-an-int",
        "bench_spec_sha256": sha256(spec_path.read_bytes()).hexdigest(),
    }}}}))

    assert recommendation_for(tmp_path)[1] == frozen


def test_final_workload_stale_or_malformed_recommendation_is_optional(tmp_path, caplog):
    import json
    from tuner.executors.final_workload import performance_spec_for

    (tmp_path / "bench_spec.json").write_text('{"perf":{"concurrency":16}}')
    composition = tmp_path / "final_bench/composition.json"
    composition.parent.mkdir()
    for workload in ({"bench_spec_sha256": "stale"}, ["malformed"]):
        composition.write_text(json.dumps({"roles": {"hyperparam": {"workload": workload}}}))
        assert performance_spec_for(tmp_path) == (None, None)
    assert "沿用冻结负载" in caplog.text
