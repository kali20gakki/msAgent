"""任务层与资源层测试：状态机、租约互斥、派发全流程、服务生命周期。"""

from __future__ import annotations

import os
import signal
import sys
from pathlib import Path

import pytest

from msagent.tuner_orchestrator.resources.leases import (
    CONFLICTS,
    KNOWN_RESOURCES,
    LeaseBusy,
    ResourceManager,
)
from msagent.tuner_orchestrator.resources.service import ServiceManager
from msagent.tuner_orchestrator.state.artifacts import ArtifactStore
from msagent.tuner_orchestrator.state.store import StateStore
from msagent.tuner_orchestrator.tasks.dispatcher import Dispatcher, ExecutorRegistry
from msagent.tuner_orchestrator.tasks.model import (
    TASK_STATES,
    TERMINAL_STATES,
    Task,
    TaskResult,
    is_legal_task_transition,
    make_idempotency_key,
    make_task_id,
)


@pytest.fixture
def store(tmp_path: Path):
    run_dir = tmp_path / "tuner-demo"
    run_dir.mkdir()
    instance = StateStore(run_dir, "tuner-demo")
    instance.create_run(model="demo")
    yield instance
    instance.close()


@pytest.fixture
def dispatcher(store):
    registry = ExecutorRegistry()
    resources = ResourceManager()
    artifacts = ArtifactStore(store.run_dir, store)
    return Dispatcher(store.run_dir, store, resources, registry, artifacts=artifacts)


# ---------------------------------------------------------------- 任务状态机


@pytest.mark.parametrize("source", TASK_STATES)
@pytest.mark.parametrize("target", TASK_STATES)
def test_task_transition_table(source, target):
    """以状态机表为用例源穷举：终态不可再变更。"""
    from msagent.tuner_orchestrator.tasks.model import TRANSITIONS

    expected = target in TRANSITIONS.get(source, frozenset())
    assert is_legal_task_transition(source, target) is expected


def test_terminal_states_have_no_successor():
    from msagent.tuner_orchestrator.tasks.model import TRANSITIONS

    for state in TERMINAL_STATES:
        assert TRANSITIONS[state] == frozenset(), f"{state} 是终态，不应有后继"


def test_task_id_includes_round_for_locating():
    assert make_task_id(1, "env.resolve", 1) == "r001-env.resolve-0001"
    assert make_task_id(12, "op.edit", 42) == "r012-op.edit-0042"


def test_idempotency_key_ignores_param_order():
    """参数书写顺序不应影响幂等键，否则同一次执行会被判为两次。"""
    a = make_idempotency_key("bench", {"rounds": 3, "mode": "perf"})
    b = make_idempotency_key("bench", {"mode": "perf", "rounds": 3})
    assert a == b


def test_idempotency_key_differs_by_params():
    a = make_idempotency_key("bench", {"mode": "perf"})
    b = make_idempotency_key("bench", {"mode": "golden"})
    assert a != b


def test_task_auto_generates_idempotency_key():
    task = Task(task_id="t1", kind="bench.perf", params={"rounds": 3})
    assert task.idempotency_key.startswith("bench.perf:")


def test_task_roundtrip_through_row(store):
    task = Task(
        task_id="t1",
        kind="env.resolve",
        params={"config": "a.yaml"},
        phase="PREFLIGHT",
        round_no=2,
        origin="llm",
        origin_intent_id="i1",
    )
    store.insert_task(task.to_dict())
    restored = Task.from_row(store.get_task("t1"))
    assert restored.kind == "env.resolve"
    assert restored.params == {"config": "a.yaml"}
    assert restored.origin == "llm"
    assert restored.origin_intent_id == "i1"


def test_task_result_from_dict_tolerates_missing_fields():
    """执行器可只返回关心的字段，其余取默认。"""
    result = TaskResult.from_dict({"status": "succeeded"})
    assert result.ok and result.exit_code == 0 and result.artifacts == []


# ---------------------------------------------------------------- 租约


def test_known_resources_all_have_conflict_entry():
    for resource in KNOWN_RESOURCES:
        assert resource in CONFLICTS, f"{resource} 缺互斥关系声明"


def test_acquire_and_release():
    manager = ResourceManager()
    lease = manager.acquire("t1", ["port"])
    assert manager.holder_of("port") == "t1"
    assert manager.release(lease) is True
    assert manager.holder_of("port") is None
    assert manager.release(lease) is False, "重复释放应返回 False"


def test_service_and_npu_are_mutually_exclusive():
    """benchmark 与 profiling 不能并行——否则互相干扰，测出的数字都不可信。"""
    manager = ResourceManager()
    manager.acquire("bench", ["service"])
    assert manager.try_acquire("profile", ["npu"]) is None
    with pytest.raises(LeaseBusy):
        manager.acquire("profile", ["npu"])


def test_worktree_allows_concurrent_holders():
    """不同算子各持一份代码副本，可以并行。"""
    manager = ResourceManager()
    assert manager.acquire("t1", ["worktree"]) is not None
    assert manager.try_acquire("t2", ["worktree"]) is None, "同名资源仍互斥"
    # 互斥表中 worktree 不与其他资源冲突
    assert manager.try_acquire("t3", ["port"]) is not None


def test_release_by_task_frees_all_its_leases():
    manager = ResourceManager()
    manager.acquire("t1", ["service"])
    manager.acquire("t1", ["port"])
    assert manager.release_by_task("t1") == 2
    assert manager.is_available(["service", "port"]) is True


def test_unknown_resource_names_are_ignored():
    manager = ResourceManager()
    lease = manager.acquire("t1", ["port", "unknown_thing"])
    assert lease.resources == ["port"]


def test_reap_expired_releases_timed_out_leases():
    """持有者异常退出时租约不会永久占用——由 Reconciler 每 tick 回收。"""
    import datetime as dt

    manager = ResourceManager()
    lease = manager.acquire("t1", ["service"], ttl_sec=60)
    lease.expires_at = dt.datetime.now(dt.timezone.utc) - dt.timedelta(seconds=1)
    reaped = manager.reap_expired()
    assert reaped == [lease]
    assert manager.is_available(["service"]) is True


def test_unlimited_lease_never_expires():
    """TTL 为 0 表示不限时（如长时间的算子编译）。"""
    manager = ResourceManager()
    manager.acquire("t1", ["worktree"], ttl_sec=0)
    assert manager.reap_expired() == []


# ---------------------------------------------------------------- 派发


def test_execute_runs_registered_executor(dispatcher, store):
    calls: list[str] = []

    def _executor(context):
        calls.append(context.task.task_id)
        return {"status": "succeeded", "metrics": {"ok": True}}

    dispatcher.registry.register("demo", _executor)
    task = Task(task_id="t1", kind="demo")
    dispatcher.submit(task)
    result = dispatcher.execute(task)

    assert result.ok and calls == ["t1"]
    assert store.get_task("t1")["state"] == "succeeded"
    assert any(e["type"] == "task_done" for e in store.events())


def test_missing_executor_fails_cleanly(dispatcher, store):
    """未注册执行器时给出明确失败，而非抛异常中断 tick。"""
    task = Task(task_id="t1", kind="nope")
    dispatcher.submit(task)
    result = dispatcher.execute(task)
    assert result.status == "failed"
    assert result.error_class == "no_executor"
    assert store.get_task("t1")["state"] == "failed"


def test_executor_exception_is_contained(dispatcher, store):
    """执行器内部异常不应中断整个 tick。"""

    def _boom(context):
        raise ValueError("模拟故障")

    dispatcher.registry.register("boom", _boom)
    task = Task(task_id="t1", kind="boom")
    dispatcher.submit(task)
    result = dispatcher.execute(task)
    assert result.status == "failed"
    assert result.error_class == "crash"
    assert "模拟故障" in (result.error or "")


def test_idempotency_reuses_successful_result(dispatcher, store):
    """同幂等键的已成功任务直接复用——恢复后重跑不会重做已完成的工作。"""
    runs: list[str] = []

    def _executor(context):
        runs.append(context.task.task_id)
        return {"status": "succeeded"}

    dispatcher.registry.register("demo", _executor)
    first = Task(task_id="t1", kind="demo", params={"x": 1})
    dispatcher.submit(first)
    dispatcher.execute(first)

    second = Task(task_id="t2", kind="demo", params={"x": 1})
    dispatcher.submit(second)
    result = dispatcher.execute(second)

    assert runs == ["t1"], "第二次不应真正执行"
    assert result.ok
    assert result.metrics["reused_from"] == "t1"
    assert any(e["type"] == "task_reused" for e in store.events())


def test_failed_task_is_not_reused(dispatcher, store):
    """失败结果不得被复用，否则故障会被永久固化。"""
    runs: list[str] = []

    def _executor(context):
        runs.append(context.task.task_id)
        return {"status": "failed", "error": "x", "error_class": "business"}

    dispatcher.registry.register("demo", _executor)
    for task_id in ("t1", "t2"):
        task = Task(task_id=task_id, kind="demo", params={"x": 1})
        dispatcher.submit(task)
        dispatcher.execute(task)
    assert runs == ["t1", "t2"], "失败后第二次应重新执行"


def test_busy_resource_defers_task(dispatcher):
    """资源被占用时本 tick 跳过，下一 tick 重试，不阻塞等待。"""
    dispatcher.resources.acquire("other", ["service"])
    dispatcher.registry.register("demo", lambda ctx: {"status": "succeeded"})
    task = Task(task_id="t1", kind="demo", requires_resources=["service"])
    dispatcher.submit(task)
    result = dispatcher.execute(task)
    assert result.status == "blocked"
    assert result.error_class == "resource_busy"
    assert dispatcher.reset_deferred() == ["t1"]


def test_lease_is_released_after_execution(dispatcher):
    dispatcher.registry.register("demo", lambda ctx: {"status": "succeeded"})
    task = Task(task_id="t1", kind="demo", requires_resources=["service"])
    dispatcher.submit(task)
    dispatcher.execute(task)
    assert dispatcher.resources.is_available(["service"]) is True


def test_lease_released_even_on_failure(dispatcher):
    def _boom(context):
        raise RuntimeError("x")

    dispatcher.registry.register("boom", _boom)
    task = Task(task_id="t1", kind="boom", requires_resources=["npu"])
    dispatcher.submit(task)
    dispatcher.execute(task)
    assert dispatcher.resources.is_available(["npu"]) is True


def test_retry_only_for_infrastructure_failures(dispatcher, store):
    """基础设施失败重试；业务失败不重试——那需要换方案而非重跑。"""
    attempts: list[int] = []

    def _timeout(context):
        attempts.append(context.task.attempt)
        return {"status": "failed", "error": "慢", "error_class": "timeout"}

    dispatcher.registry.register("slow", _timeout)
    task = Task(task_id="t1", kind="slow")
    dispatcher.submit(task)
    dispatcher.execute(task)
    assert attempts == [1, 2], "超时应重试一次"

    business: list[int] = []

    def _precision_fail(context):
        business.append(context.task.attempt)
        return {"status": "failed", "error": "精度不过", "error_class": "precision"}

    dispatcher.registry.register("prec", _precision_fail)
    task2 = Task(task_id="t2", kind="prec")
    dispatcher.submit(task2)
    dispatcher.execute(task2)
    assert business == [1], "业务失败不应重试"


def test_declared_but_missing_artifact_fails_task(dispatcher, store):
    """执行器声明了产物但文件不存在 → 判失败，避免后续基于空产物判定。"""

    def _executor(context):
        return {"status": "succeeded", "artifacts": [{"path": "round-1/missing.json"}]}

    dispatcher.registry.register("demo", _executor)
    task = Task(task_id="t1", kind="demo")
    dispatcher.submit(task)
    result = dispatcher.execute(task)
    assert result.status == "failed"
    assert "不存在" in (result.error or "")


def test_artifact_is_registered_on_success(dispatcher, store):
    def _executor(context):
        target = context.run_dir / "round-1" / "out.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text('{"ok": true}', encoding="utf-8")
        return {"status": "succeeded", "artifacts": [{"path": "round-1/out.json"}]}

    dispatcher.registry.register("demo", _executor)
    task = Task(task_id="t1", kind="demo")
    dispatcher.submit(task)
    assert dispatcher.execute(task).ok
    record = store.get_artifact("round-1/out.json")
    assert record is not None and record["produced_by_task"] == "t1"


def test_cancel_queued_respects_allowed_kinds(dispatcher, store):
    """迁移栅栏：取消目标阶段不接纳的排队任务，保留接纳的。"""
    for task_id, kind in (("t1", "profile.collect"), ("t2", "attribution.analyze")):
        dispatcher.submit(Task(task_id=task_id, kind=kind))
    cancelled = dispatcher.cancel_queued(
        "phase_transition:PROFILE->ATTRIBUTION", frozenset({"attribution.analyze"})
    )
    assert cancelled == 1
    assert store.get_task("t1")["state"] == "cancelled"
    assert store.get_task("t2")["state"] == "queued"


def test_running_count_reflects_inflight(dispatcher, store):
    dispatcher.submit(Task(task_id="t1", kind="demo"))
    assert dispatcher.running_count() == 0
    store.update_task("t1", state="running")
    assert dispatcher.running_count() == 1


def test_executor_receives_context_with_run_dir(dispatcher):
    seen: dict = {}

    def _executor(context):
        seen["run_dir"] = context.run_dir
        seen["extra_keys"] = sorted(context.extra)
        return {"status": "succeeded"}

    dispatcher.registry.register("demo", _executor)
    task = Task(task_id="t1", kind="demo")
    dispatcher.submit(task)
    dispatcher.execute(task, extra={"resolved": {"port": 8000}})
    assert seen["run_dir"] == dispatcher.run_dir
    assert "artifacts" in seen["extra_keys"] and "resolved" in seen["extra_keys"]


def test_registry_lists_registered_kinds(dispatcher):
    dispatcher.registry.register("b", lambda ctx: {})
    dispatcher.registry.register("a", lambda ctx: {})
    assert dispatcher.registry.kinds() == ["a", "b"]


# ---------------------------------------------------------------- 服务生命周期


def test_service_manager_paths(tmp_path):
    manager = ServiceManager(tmp_path / "run")
    assert manager.pid_path.name == "serve.pid"
    assert manager.log_path.name == "serve.log"
    assert manager.pid_path.parent.name == "baseline"


def test_read_pid_handles_missing_and_malformed(tmp_path):
    manager = ServiceManager(tmp_path / "run")
    assert manager.read_pid() is None
    manager.pid_path.parent.mkdir(parents=True)
    manager.pid_path.write_text("not-a-number", encoding="utf-8")
    assert manager.read_pid() is None


def test_is_running_reflects_pid_state(tmp_path):
    manager = ServiceManager(tmp_path / "run")
    manager.pid_path.parent.mkdir(parents=True)
    manager.pid_path.write_text(str(os.getpid()), encoding="utf-8")
    assert manager.is_running() is True
    manager.pid_path.write_text("999999", encoding="utf-8")
    assert manager.is_running() is False


def test_stop_clears_pid_file_for_dead_process(tmp_path):
    """进程已退出时清理 PID 文件，避免后续误判服务仍在运行。"""
    manager = ServiceManager(tmp_path / "run")
    manager.pid_path.parent.mkdir(parents=True)
    manager.pid_path.write_text("999999", encoding="utf-8")
    assert manager.stop() is False
    assert not manager.pid_path.exists()


def test_stop_without_pid_file_is_noop(tmp_path):
    assert ServiceManager(tmp_path / "run").stop() is False


def test_start_writes_pid_and_log(tmp_path):
    """启动后 PID 与启动命令须落盘——停止与审计都依赖它们。"""
    manager = ServiceManager(tmp_path / "run")
    command = [sys.executable, "-c", "import time; time.sleep(30)"]
    handle = manager.start(command, port=18000)
    try:
        assert manager.read_pid() == handle.pid
        assert manager.is_running() is True
        log = manager.log_path.read_text(encoding="utf-8")
        assert "command:" in log
    finally:
        manager.stop(timeout_sec=5)
    assert manager.is_running() is False


@pytest.mark.skipif(os.name == "nt", reason="进程组语义为 POSIX 特性（目标主平台）")
def test_start_creates_new_process_group(tmp_path):
    """服务须自成进程组：停止时按组终止才不会漏掉派生的 worker 子进程。"""
    manager = ServiceManager(tmp_path / "run")
    handle = manager.start(
        [sys.executable, "-c", "import time; time.sleep(30)"], port=18001
    )
    try:
        assert handle.pgid == handle.pid, "服务进程应是新进程组的组长"
        assert handle.pgid != os.getpgid(os.getpid()), "不应与 Tuner 同组"
    finally:
        manager.stop(timeout_sec=5)


@pytest.mark.skipif(os.name == "nt", reason="需要 POSIX 的 fork 与进程组")
def test_stop_kills_whole_process_group(tmp_path):
    """只杀主进程会留下孤儿继续占用显存与端口，故按组终止。"""
    manager = ServiceManager(tmp_path / "run")
    script = (
        "import os, time, sys;"
        "pid = os.fork();"
        "open(sys.argv[1], 'w').write(str(pid)) if pid else None;"
        "time.sleep(30)"
    )
    child_file = tmp_path / "child.pid"
    manager.start([sys.executable, "-c", script, str(child_file)], port=18002)
    try:
        import time as _time

        for _ in range(20):
            if child_file.exists():
                break
            _time.sleep(0.1)
        child_pid = int(child_file.read_text(encoding="utf-8").strip())
        manager.stop(timeout_sec=5)

        from msagent.tuner_orchestrator.state.reconcile import _pid_alive

        for _ in range(20):
            if not _pid_alive(child_pid):
                break
            _time.sleep(0.1)
        assert _pid_alive(child_pid) is False, "子进程应随进程组一同终止"
    finally:
        manager.stop(timeout_sec=5)


def test_wait_healthy_uses_injected_check(tmp_path):
    """健康检查可替换，便于测试与适配不同服务框架。"""
    calls: list[int] = []

    def _check(port: int) -> bool:
        calls.append(port)
        return len(calls) >= 2

    manager = ServiceManager(tmp_path / "run", health_check=_check)
    import msagent.tuner_orchestrator.resources.service as service_module

    original = service_module.HEALTH_POLL_INTERVAL_SEC
    service_module.HEALTH_POLL_INTERVAL_SEC = 0.01
    try:
        assert manager.wait_healthy(8000, timeout_sec=5) is True
    finally:
        service_module.HEALTH_POLL_INTERVAL_SEC = original
    assert calls == [8000, 8000]


def test_wait_healthy_times_out(tmp_path):
    manager = ServiceManager(tmp_path / "run", health_check=lambda port: False)
    import msagent.tuner_orchestrator.resources.service as service_module

    original = service_module.HEALTH_POLL_INTERVAL_SEC
    service_module.HEALTH_POLL_INTERVAL_SEC = 0.01
    try:
        assert manager.wait_healthy(8000, timeout_sec=0.05) is False
    finally:
        service_module.HEALTH_POLL_INTERVAL_SEC = original


def test_signal_group_tolerates_dead_process():
    """向已退出的进程发信号不应抛异常。"""
    from msagent.tuner_orchestrator.resources.service import _signal_group

    _signal_group(999999, signal.SIGTERM)  # 不抛即通过
