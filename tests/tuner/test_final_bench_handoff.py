"""Additional handler-level tests for FINAL_BENCH composition handoff."""
from __future__ import annotations

from types import SimpleNamespace

from tuner.phases.handlers import _final_bench


class _Ctx:
    def __init__(self, run_dir, resolved, done=()):
        self.store = SimpleNamespace(run_dir=run_dir, all_artifacts=lambda: [], tasks_by_state=lambda _: [])
        self.resolved = resolved
        self._done = set(done)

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
        "hyperparam": {"path": "winner/result.json", "sha256": "winner"}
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


def test_final_bench_legacy_does_not_retrofit(tmp_path):
    legacy = tmp_path / "final_bench" / "e2e" / "perf_summary.json"
    legacy.parent.mkdir(parents=True)
    legacy.write_text("{}", encoding="utf-8")
    baseline = {"serve_command": ["vllm", "serve", "/m"], "marker": "baseline"}
    ctx = _Ctx(tmp_path, baseline)
    tasks = _final_bench(ctx)
    assert tasks[0]["kind"] == "baseline.aisbench_perf"
    assert tasks[0]["params"]["resolved"] == baseline
