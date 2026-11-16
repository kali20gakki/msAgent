"""现役任务失败分级与熔断账测试。"""

from __future__ import annotations

from msagent.tuner_orchestrator import ladder
from msagent.tuner_orchestrator.phases import model as pm
from msagent.tuner_orchestrator.resources.leases import ResourceManager
from msagent.tuner_orchestrator.state.artifacts import ArtifactStore
from msagent.tuner_orchestrator.state.store import StateStore
from msagent.tuner_orchestrator.tasks.dispatcher import Dispatcher, ExecutorRegistry
from msagent.tuner_orchestrator.tasks.model import Task

from test_coordinator import make_coordinator


def _row(kind: str, error_class: str, timestamp: str = "2026-11-11T00:00:00") -> dict:
    return {"kind": kind, "error_class": error_class, "finished_at": timestamp}


def test_dead_holder_is_l2_for_any_task():
    assert ladder.classify_failure(_row("profile.collect", "dead_holder")) == ladder.L2_CLEAN_REBUILD
    assert ladder.classify_failure(_row("domain.collect", "dead_holder")) == ladder.L2_CLEAN_REBUILD


def test_other_failures_are_l4():
    assert ladder.classify_failure(_row("bench.perf", "build_failed")) == ladder.L4_BLOCKED
    assert ladder.classify_failure(_row("service.start", "timeout")) == ladder.L4_BLOCKED


def test_l2_cluster_exempts_only_the_first_failure():
    rows = [_row("profile.collect", "dead_holder", f"2026-11-11T00:00:0{i}") for i in (1, 2, 3)]
    assert ladder.breaker_rows(rows) == rows[1:]


def test_l4_breaks_l2_cluster():
    rows = [
        _row("bench.perf", "dead_holder", "2026-11-11T00:00:01"),
        _row("bench.perf", "timeout", "2026-11-11T00:00:02"),
        _row("bench.perf", "dead_holder", "2026-11-11T00:00:03"),
    ]
    assert ladder.breaker_rows(rows) == [rows[1]]


def test_breaker_sorts_before_clustering():
    first = _row("bench.perf", "dead_holder", "2026-11-11T00:00:01")
    second = _row("bench.perf", "dead_holder", "2026-11-11T00:00:02")
    third = _row("bench.perf", "dead_holder", "2026-11-11T00:00:03")
    assert ladder.breaker_rows([third, first, second]) == [second, third]


def test_coordinator_counts_l2_after_first_retry(tmp_path):
    coordinator = make_coordinator(tmp_path)
    try:
        for i in (1, 2, 3):
            task_id = f"r001-bench.perf-{i:04d}"
            coordinator.store.insert_task({
                "task_id": task_id, "kind": "bench.perf", "phase": pm.BASELINE,
                "round_no": 1, "state": "queued", "idempotency_key": task_id,
            })
            coordinator.store.update_task(
                task_id, state="failed", error="process exited", error_class="dead_holder",
                finished_at=f"2099-01-01T00:00:0{i}+00:00",
            )
        assert coordinator._repeated_failures(pm.BASELINE, 1, "bench.perf") == 2  # noqa: SLF001
    finally:
        coordinator.close()


def test_resource_deferral_does_not_create_a_failed_row(tmp_path):
    run_dir = tmp_path / "tuner-demo"
    run_dir.mkdir()
    store = StateStore(run_dir, "tuner-demo")
    store.create_run(model="demo")
    try:
        registry = ExecutorRegistry()
        resources = ResourceManager()
        artifacts = ArtifactStore(run_dir, store)
        dispatcher = Dispatcher(run_dir, store, resources, registry, artifacts=artifacts)
        resources.acquire("other", ["service"])
        registry.register("demo", lambda ctx: {"status": "succeeded"})
        task = Task(task_id="t1", kind="demo", requires_resources=["service"])
        assert dispatcher.submit(task)
        result = dispatcher.execute(task)
        assert result.status == "blocked"
        assert store.tasks_by_state("failed") == []
        assert ladder.breaker_rows([]) == []
    finally:
        store.close()
