"""Additional handler-level tests for FINAL_BENCH composition handoff."""
from __future__ import annotations

from types import SimpleNamespace

from tuner.phases.handlers import _final_bench


class _Ctx:
    def __init__(self, run_dir, resolved, done=()):
        self.store = SimpleNamespace(run_dir=run_dir)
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
