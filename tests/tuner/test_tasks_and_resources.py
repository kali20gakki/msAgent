"""任务层与资源层测试：状态机、租约互斥、派发全流程、服务生命周期。

覆盖 `tasks/model.py`（任务状态机与幂等键）、`tasks/dispatcher.py`（派发流程）、
`resources/leases.py`（资源租约）、`resources/service.py`（服务进程启停）。

派发流程以假执行器驱动，故无需真实的昇腾环境即可验证全链路：幂等复用、租约
分配、选择性重试、产物校验与结果落库。涉及进程组语义的用例在 Windows 跳过，
由 Linux 真机执行。
"""

from __future__ import annotations

import json
import os
import signal
import sys
from pathlib import Path

import pytest

from tuner.resources.leases import (
    CONFLICTS,
    KNOWN_RESOURCES,
    LeaseBusy,
    ResourceManager,
)
from tuner.resources.service import ServiceManager
from tuner.state.artifacts import ArtifactStore
from tuner.state.store import StateStore
from tuner.tasks.dispatcher import Dispatcher, ExecutorRegistry
from tuner.tasks.model import (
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
    """出：绑定临时 run 目录、已建 run 记录的 :class:`StateStore`。"""
    run_dir = tmp_path / "tuner-demo"
    run_dir.mkdir()
    instance = StateStore(run_dir, "tuner-demo")
    instance.create_run(model="demo")
    yield instance
    instance.close()


@pytest.fixture
def dispatcher(store):
    """出：接好空执行器注册表、独立资源管理器与产物写入器的 :class:`Dispatcher`。

    各用例按需向 ``dispatcher.registry`` 注册假执行器，以此驱动派发流程。
    """
    registry = ExecutorRegistry()
    resources = ResourceManager()
    artifacts = ArtifactStore(store.run_dir, store)
    return Dispatcher(store.run_dir, store, resources, registry, artifacts=artifacts)


# ---------------------------------------------------------------- 任务状态机


@pytest.mark.parametrize("source", TASK_STATES)
@pytest.mark.parametrize("target", TASK_STATES)
def test_task_transition_table(source, target):
    """以状态机表为用例源穷举：终态不可再变更。"""
    from tuner.tasks.model import TRANSITIONS

    expected = target in TRANSITIONS.get(source, frozenset())
    assert is_legal_task_transition(source, target) is expected


def test_terminal_states_have_no_successor():
    """三个终态均无后继：任务一经定论即不可再变更，已验收的结果不会被后续重试覆盖。"""
    from tuner.tasks.model import TRANSITIONS

    for state in TERMINAL_STATES:
        assert TRANSITIONS[state] == frozenset(), f"{state} 是终态，不应有后继"


def test_task_id_includes_round_for_locating():
    """任务标识含补零的轮号与序号，使其按字典序排列即为执行顺序，便于定位归档产物。"""
    assert make_task_id(1, "env.resolve", 1) == "r001-env.resolve-0001"
    assert make_task_id(12, "op.edit", 42) == "r012-op.edit-0042"


def test_idempotency_key_ignores_param_order():
    """参数书写顺序不应影响幂等键，否则同一次执行会被判为两次。"""
    a = make_idempotency_key("bench", {"rounds": 3, "mode": "perf"})
    b = make_idempotency_key("bench", {"mode": "perf", "rounds": 3})
    assert a == b


def test_idempotency_key_differs_by_params():
    """参数不同即为不同的执行，幂等键须随之不同，否则跑 golden 的结果会被当作
    perf 的结果复用。"""
    a = make_idempotency_key("bench", {"mode": "perf"})
    b = make_idempotency_key("bench", {"mode": "golden"})
    assert a != b


def test_task_auto_generates_idempotency_key():
    """未显式给定时自动按类型与参数生成幂等键，使所有任务默认具备可复用标识。"""
    task = Task(task_id="t1", kind="bench.perf", params={"rounds": 3})
    assert task.idempotency_key.startswith("bench.perf:")


def test_task_roundtrip_through_row(store):
    """任务入库后可完整还原，其中参数字典与来源信息（提议方及其提案号）不得丢失——
    恢复后的审计追溯依赖这两项。"""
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
    """每类资源都须在互斥表中有条目，漏写会使该资源的冲突检查被静默跳过。"""
    for resource in KNOWN_RESOURCES:
        assert resource in CONFLICTS, f"{resource} 缺互斥关系声明"


def test_acquire_and_release():
    """租约申请后可查到持有者，释放后资源回到空闲；重复释放返回 False 而不报错
    （失败路径与正常路径都会调用释放，须幂等）。"""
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


def test_worktree_is_a_single_exclusive_slot():
    """worktree 是**一个独占槽位**，不是"每个算子一份"。

    这个用例此前叫 `test_worktree_allows_concurrent_holders`，文档字符串写的是
    "不同算子各持一份代码副本，可以并行"——而第二条断言写的恰好是反面。写名字的人
    按意图命名，写断言时才发现实现不是那样，于是就地补了断言却没改名字。于是
    `CONFLICTS["worktree"] = frozenset()` 旁边的注释、这个用例名、这段文档三处说
    "可并行"，只有一条断言说"互斥"——**而会被人读到的是名字**。

    实现语义：``_first_conflict`` 先查 ``holder_of(resource)`` 本身，故**任何**声明
    过的资源名同时只能有一个任务持有。空互斥集的含义只是"持有 worktree 不额外阻塞
    别的资源"，与自身是否可并发无关。

    独占是对的、也是要依赖的：它把 ``op.edit`` 与 ``rollback.execute`` 串起来，
    而"patch 打了一半时回滚"正是 ``state/observe.py`` 的 ``patch_half_applied``
    要善后的那种局面。
    """
    manager = ResourceManager()
    assert manager.acquire("t1", ["worktree"]) is not None
    assert manager.try_acquire("t2", ["worktree"]) is None, "同名资源仍互斥"
    # 空互斥集的实际含义：持有 worktree 不阻塞无关资源
    assert manager.try_acquire("t3", ["port"]) is not None


def test_every_known_resource_is_self_exclusive():
    """逐个钉住"同名即独占"——这是上面那条误解的根源，值得对全部资源名都写明。

    不这样写的话，下一个人仍会从空互斥集推出"这个资源可并发"。
    """
    from tuner.resources.leases import KNOWN_RESOURCES

    for name in KNOWN_RESOURCES:
        manager = ResourceManager()
        assert manager.acquire("first", [name]) is not None
        assert manager.try_acquire("second", [name]) is None, f"{name} 应自身独占"


def test_release_by_task_frees_all_its_leases():
    """按任务释放须清空其全部租约。任务异常终止时逐一释放并不可靠，
    故提供按持有者整体回收的入口。"""
    manager = ResourceManager()
    manager.acquire("t1", ["service"])
    manager.acquire("t1", ["port"])
    assert manager.release_by_task("t1") == 2
    assert manager.is_available(["service", "port"]) is True


def test_unknown_resource_names_are_ignored():
    """未知资源名被忽略而非报错，但已知资源照常分配——避免因拼写错误导致
    整个任务无法派发，同时保证有效声明仍然生效。"""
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
    """派发成功路径：调用对应执行器、任务状态转为成功、并落下一条完成事件。"""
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


def test_executor_crash_writes_traceback_to_failure_log(dispatcher, store):
    """执行器崩溃时 traceback 必须落盘——``str(exc)`` 只有一行，钉不住帧。

    真机实锤：``domain.collect`` 抛 ``AttributeError: 'function' object has
    no attribute 'get'``，事件里只有这一行，几千行执行器代码里无法定位。
    这里钉两件事：日志在 ``logs/task-failures.log``；内容是完整 traceback
    （含 "Traceback (most recent call last)" 与任务身份）。
    """

    def _boom(context):
        def helper():
            raise AttributeError("'function' object has no attribute 'get'")

        helper()

    dispatcher.registry.register("boom", _boom)
    task = Task(task_id="t-crash", kind="boom")
    dispatcher.submit(task)
    result = dispatcher.execute(task)

    assert result.error_class == "crash"
    log = store.run_dir / "logs" / "task-failures.log"
    assert log.is_file(), "执行器崩溃应写 logs/task-failures.log"
    text = log.read_text(encoding="utf-8")
    assert "Traceback (most recent call last)" in text
    assert "AttributeError: 'function' object has no attribute 'get'" in text
    assert "task=t-crash" in text and "kind=boom" in text
    # 诊断面不改变判定：仍是 failed/crash
    assert result.status == "failed"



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


def test_stale_success_judged_by_old_code_is_not_reused(dispatcher, store):
    """代码分界点之前的成功不复用——判定的代码换了，旧结论就不是这份代码的账。

    真机第五次阻塞的后半段：msprof 对键名序列报错却退出 0，旧代码把空交付件记
    成成功；修复装上后同参数重派，幂等键命中旧成功行——"复用"了一个新代码会判
    失败的结果，修复形同虚设。分界点在装→验→起三步纪律下于进程起动前落盘，
    故旧行必在分界之前。
    """
    runs: list[str] = []

    def _executor(context):
        runs.append(context.task.task_id)
        return {"status": "succeeded"}

    dispatcher.registry.register("demo", _executor)
    first = Task(task_id="t1", kind="demo", params={"x": 1})
    dispatcher.submit(first)
    dispatcher.execute(first)
    assert runs == ["t1"]

    # 分界点放在旧成功之后：旧账不算这份代码的
    dispatcher.code_boundary = "2099-01-01T00:00:00+00:00"
    second = Task(task_id="t2", kind="demo", params={"x": 1})
    dispatcher.submit(second)
    result = dispatcher.execute(second)

    assert runs == ["t1", "t2"], "分界点前的成功必须真执行，不能复用旧结论"
    assert result.ok
    assert store.get_task("t2")["state"] == "succeeded"


def test_success_judged_after_the_boundary_is_still_reused(dispatcher, store):
    """分界点之后的成功照常复用——分界只赦免旧代码的账，不拆幂等本身。"""
    runs: list[str] = []

    def _executor(context):
        runs.append(context.task.task_id)
        return {"status": "succeeded"}

    dispatcher.registry.register("demo", _executor)
    first = Task(task_id="t1", kind="demo", params={"x": 1})
    dispatcher.submit(first)
    dispatcher.execute(first)

    dispatcher.code_boundary = "2000-01-01T00:00:00+00:00"
    second = Task(task_id="t2", kind="demo", params={"x": 1})
    dispatcher.submit(second)
    result = dispatcher.execute(second)

    assert runs == ["t1"], "分界点后的成功照常复用"
    assert result.ok
    assert result.metrics["reused_from"] == "t1"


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
    """执行完成后释放租约，后续任务方可取得同一资源。"""
    dispatcher.registry.register("demo", lambda ctx: {"status": "succeeded"})
    task = Task(task_id="t1", kind="demo", requires_resources=["service"])
    dispatcher.submit(task)
    dispatcher.execute(task)
    assert dispatcher.resources.is_available(["service"]) is True


def test_lease_released_even_on_failure(dispatcher):
    """执行器抛异常时租约同样须释放，否则一次崩溃会使该资源永久不可用。"""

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
    """执行器声明的产物须登记入产物索引，并记录其产出任务，以建立结论到证据的追溯链。"""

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
        "phase_transition:F_DISTILL->G_PLAN", frozenset({"attribution.analyze"})
    )
    assert cancelled == 1
    assert store.get_task("t1")["state"] == "cancelled"
    assert store.get_task("t2")["state"] == "queued"


def test_running_count_reflects_inflight(dispatcher, store):
    """在执行任务数须如实反映，迁移栅栏据此决定是否推迟阶段迁移。"""
    dispatcher.submit(Task(task_id="t1", kind="demo"))
    assert dispatcher.running_count() == 0
    store.update_task("t1", state="running")
    assert dispatcher.running_count() == 1


def test_executor_receives_context_with_run_dir(dispatcher):
    """执行器只经上下文对象取得 run 目录、产物写入器与调用方注入的运行期信息，
    不直接访问控制态——故可单独测试，也便于以假执行器替换。"""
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
    """注册表按名称有序列出已注册类型，供启动自检核对执行器是否齐备。"""
    dispatcher.registry.register("b", lambda ctx: {})
    dispatcher.registry.register("a", lambda ctx: {})
    assert dispatcher.registry.kinds() == ["a", "b"]


# ---------------------------------------------------------------- 服务生命周期


def test_service_manager_paths(tmp_path):
    """PID 文件与日志固定位于 run 目录的 baseline 子目录下。

    位置固定是孤儿回收的前提：Reconciler 只据此路径定位本 run 的服务进程，
    不扫描进程表。
    """
    manager = ServiceManager(tmp_path / "run")
    assert manager.pid_path.name == "serve.pid"
    assert manager.log_path.name == "serve.log"
    assert manager.pid_path.parent.name == "baseline"


def test_read_pid_handles_missing_and_malformed(tmp_path):
    """PID 文件缺失或内容非法时返回 None 而非抛错：上次异常退出可能留下空文件
    或半截内容，读取环节不应因此中断。"""
    manager = ServiceManager(tmp_path / "run")
    assert manager.read_pid() is None
    manager.pid_path.parent.mkdir(parents=True)
    manager.pid_path.write_text("not-a-number", encoding="utf-8")
    assert manager.read_pid() is None


def test_is_running_reflects_pid_state(tmp_path):
    """服务存活判断以 PID 文件记录的进程是否存在为准：记录本进程号时判为运行中，
    记录不存在的进程号时判为已停止。"""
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
    """无 PID 文件时停止操作直接返回，不报错——服务尚未启动即触发清理
    （如预检阶段失败）属正常情形。"""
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

        from tuner.state.reconcile import _pid_alive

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
    import tuner.resources.service as service_module

    original = service_module.HEALTH_POLL_INTERVAL_SEC
    service_module.HEALTH_POLL_INTERVAL_SEC = 0.01
    try:
        assert manager.wait_healthy(8000, timeout_sec=5) is True
    finally:
        service_module.HEALTH_POLL_INTERVAL_SEC = original
    assert calls == [8000, 8000]


def test_wait_healthy_times_out(tmp_path):
    """健康检查始终不通过时在超时后返回 False，而非无限等待。

    模型加载失败或端口被占用时，服务永远不会就绪，须让上层得以进入阻塞处置。
    """
    manager = ServiceManager(tmp_path / "run", health_check=lambda port: False)
    import tuner.resources.service as service_module

    original = service_module.HEALTH_POLL_INTERVAL_SEC
    service_module.HEALTH_POLL_INTERVAL_SEC = 0.01
    try:
        assert manager.wait_healthy(8000, timeout_sec=0.05) is False
    finally:
        service_module.HEALTH_POLL_INTERVAL_SEC = original


def test_signal_group_tolerates_dead_process():
    """向已退出的进程发信号不应抛异常。"""
    from tuner.resources.service import _signal_group

    _signal_group(999999, signal.SIGTERM)  # 不抛即通过


# --------------------------------- 任务行 append-only 与重放拒收（11-08 件2）


def test_submit_refuses_replay_and_never_reexecutes(dispatcher, store):
    """同 task_id 重放：submit 拒收留痕，不覆盖、不执行。

    真机 r2 实锤：op.plan-0036 于 13:00 succeeded 落终稿，13:09 同号重放带
    旧判据——INSERT OR REPLACE 洗终态＋重执行，判据面静默回退到旧版，
    attempt-9 才自诊出来。append-only 后重放在 submit 就被弹回：
    ``task_submit_refused`` 事件带两侧参数指纹供审计比对，执行器零调用，
    原行原样。
    """
    calls: list[str] = []

    def _executor(context):
        calls.append(context.task.task_id)
        return {"status": "succeeded"}

    dispatcher.registry.register("op.plan", _executor)
    task = Task(
        task_id="r001-op.plan-0036",
        kind="op.plan",
        params={"criterion": "libcust_opapi.so"},
    )
    assert dispatcher.submit(task) is True
    assert dispatcher.execute(task).ok
    assert calls == ["r001-op.plan-0036"]

    replay = Task(
        task_id="r001-op.plan-0036",
        kind="op.plan",
        params={"criterion": "libopapi_nn.so"},
    )
    assert dispatcher.submit(replay) is False
    # 执行器没被第二次调到；原行参数与终态未被洗
    assert calls == ["r001-op.plan-0036"]
    row = store.get_task("r001-op.plan-0036")
    assert row["state"] == "succeeded"
    assert json.loads(row["params_json"])["criterion"] == "libcust_opapi.so"

    refused = store.events(event_type="task_submit_refused")
    assert len(refused) == 1
    payload = refused[0]["payload"]
    assert payload["reason"] == "duplicate_task_id"
    assert payload["existing_state"] == "succeeded"
    # 旧侧整段、新侧指纹——审计能定位「谁带着哪版参数来重放」
    assert "libcust_opapi.so" in str(payload["existing_params"])
    assert payload["incoming_params"]


def test_dispatched_tasks_get_distinct_ids_across_the_pending_gap(dispatcher, store):
    """同一通道缓冲期内两条同 kind 任务：id 不同、都登记、都执行。

    这是撞号根因的正面回归：序号在 route 期分配、行到 drain 期才落库，
    预留计数器把「已分配」与「已落库」解耦后，pending 里第二条不再隐形。
    """
    calls: list[str] = []

    def _executor(context):
        calls.append(context.task.task_id)
        return {"status": "succeeded"}

    dispatcher.registry.register("op.plan", _executor)
    pending = [
        Task(
            task_id=make_task_id(1, "op.plan", store.next_task_seq(1)),
            kind="op.plan",
            params={"criterion": f"lib-{index}"},
        )
        for index in range(2)
    ]
    assert pending[0].task_id != pending[1].task_id
    for task in pending:
        assert dispatcher.submit(task) is True
        assert dispatcher.execute(task).ok
    assert sorted(calls) == sorted([t.task_id for t in pending])
