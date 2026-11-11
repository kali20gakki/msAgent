"""四级异常梯的契约测试（v7 S2b）。

钉四件事（S2 收口门「L1–L4 各注入一例分级正确＋熔断只计 L4」）：

1. **分级**：``classify_failure`` 按判据不按位置——L2＝``dead_holder``（崩溃
   残留）；L3＝停派窗族（bench/prof 按 ``kind × error_class``，gate 整笔复用
   ``om.gate_failure_state`` 的现场章判据）；其余＝L4。L1 不产生失败行，
   无级可分（用例钉的是它**进不了账**）。
2. **窗认领 ⟹ L3**（反漂移契约）：被 ``bench_failure_state``／
   ``prof_failure_state``／``gate_failure_state`` 实际认领的行必须分类 L3
   ——窗的行过滤改了判据而梯没跟上的那天，这条会红。
3. **熔断账**：``breaker_rows`` 只留 L4——L3 族整族摘出；L2 连簇摘首笔
   （清理重建的重试凭据），同簇第 2 笔起照烧；簇被任何非 L2 行打断即重开。
4. **接线**：``Coordinator._repeated_failures`` 过梯（协调器级 L4 账）；
   Reconciler 判死的行（真 L2 注入）在协调器账面上兑现首笔免计。
"""

from __future__ import annotations

import json
from pathlib import Path

from msagent.tuner_orchestrator import ladder
from msagent.tuner_orchestrator.phases import model as pm
from msagent.tuner_orchestrator.phases import op_machine as om
from msagent.tuner_orchestrator.resources.leases import ResourceManager
from msagent.tuner_orchestrator.state.artifacts import ArtifactStore
from msagent.tuner_orchestrator.state.store import StateStore
from msagent.tuner_orchestrator.tasks.dispatcher import Dispatcher, ExecutorRegistry
from msagent.tuner_orchestrator.tasks.model import Task

from test_coordinator import make_coordinator


def _row(
    kind: str,
    error_class: str,
    *,
    finished_at: str = "2026-11-11T00:00:00",
    metrics: dict | None = None,
    params: dict | None = None,
    round_no: int = 1,
    task_id: str = "r001-x-0001",
) -> dict:
    """出：失败任务行的最小形状（分类与账面只读这些键）。"""
    row: dict = {
        "task_id": task_id,
        "kind": kind,
        "error_class": error_class,
        "phase": pm.OPERATOR_TUNING,
        "round_no": round_no,
        "finished_at": finished_at,
    }
    if metrics is not None:
        row["metrics_json"] = json.dumps(metrics)
    if params is not None:
        row["params_json"] = json.dumps(params)
    return row


# ------------------------------------------------------------------ 分级（L2-L4）


def test_dead_holder_classifies_clean_rebuild():
    """L2 判据＝error_class 单键（Reconciler 判死＝崩溃残留），不挑 kind。"""
    assert (
        ladder.classify_failure(_row("op.baseline", "dead_holder"))
        == ladder.L2_CLEAN_REBUILD
    )
    assert (
        ladder.classify_failure(_row("bench.perf", "dead_holder"))
        == ladder.L2_CLEAN_REBUILD
    )


def test_window_families_classify_repair_loop():
    """L3 族：bench／prof 按 kind × error_class；gate 须带现场章。"""
    assert (
        ladder.classify_failure(_row("op.baseline", "build_failed"))
        == ladder.L3_REPAIR_LOOP
    )
    assert (
        ladder.classify_failure(_row("op.msopprof", "script_failed"))
        == ladder.L3_REPAIR_LOOP
    )
    stamped = _row(
        "op.baseline",
        "environment",
        metrics={"dirty_tree": "/repo/x", "dirty_modified": ["a.py"]},
    )
    assert ladder.classify_failure(stamped) == ladder.L3_REPAIR_LOOP


def test_unclaimed_failures_default_to_blocked():
    """没有低级认领的＝L4：无章 environment、他 kind 的 build_failed、超时、
    契约违规——熔断护栏的既有管辖面（service.start 超时三连停泊由
    test_loop_blocks_after_repeated_failures 钉着，此处钉分类面）。"""
    assert (
        ladder.classify_failure(_row("op.baseline", "environment")) == ladder.L4_BLOCKED
    )
    assert (
        ladder.classify_failure(_row("rebuild.execute", "build_failed"))
        == ladder.L4_BLOCKED
    )
    assert (
        ladder.classify_failure(_row("service.start", "timeout")) == ladder.L4_BLOCKED
    )
    assert (
        ladder.classify_failure(_row("op.edit", "contract_violation"))
        == ladder.L4_BLOCKED
    )


# ------------------------------------------------- 窗认领 ⟹ L3（反漂移契约）


def _tuning_dir(tmp_path: Path) -> Path:
    run = tmp_path / "tuner-demo"
    directory = run / "round-1" / "tuning" / "demo_op"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "plan.json").write_text(
        json.dumps({"op": "demo_op", "command": ["bench", "--x"]}),
        encoding="utf-8",
    )
    return directory / "plan.json"


def test_bench_window_claimed_rows_are_l3(tmp_path):
    """#51 量具窗实际认领的行（身份章对上）必须分类 L3——窗改判据梯必跟。"""
    plan_path = _tuning_dir(tmp_path)
    gauge = om.bench_failure_state([], plan_path, "demo_op", round_no=1)["gauge"]
    rows = [
        _row(
            "op.baseline",
            "build_failed",
            params={"op": "demo_op", "bench_gauge": gauge},
            finished_at=f"2026-11-11T00:00:0{i}",
        )
        for i in range(2)
    ]
    # 前提自证：窗确实认领这两行（身份章对上、两连败开窗）
    state = om.bench_failure_state(rows, plan_path, "demo_op", round_no=1)
    assert state is not None and state["strikes"] == 2
    for row in rows:
        assert ladder.classify_failure(row) == ladder.L3_REPAIR_LOOP


def test_prof_window_claimed_rows_are_l3(tmp_path):
    """#53 采集窗实际认领的行必须分类 L3（同上反漂移）。"""
    plan_path = _tuning_dir(tmp_path)
    gauge = om.prof_failure_state([], plan_path, "demo_op", round_no=1)["gauge"]
    rows = [
        _row(
            "op.msopprof",
            "script_failed",
            params={"op": "demo_op", "prof_gauge": gauge},
            finished_at=f"2026-11-11T00:00:0{i}",
        )
        for i in range(2)
    ]
    state = om.prof_failure_state(rows, plan_path, "demo_op", round_no=1)
    assert state is not None and state["strikes"] == 2
    for row in rows:
        assert ladder.classify_failure(row) == ladder.L3_REPAIR_LOOP


def test_gate_window_claimed_rows_are_l3():
    """#57 净树门窗认领的行必须分类 L3——gate 族判据整笔复用窗函数，本条
    同时钉「复用没接错线」。"""
    stamped = _row(
        "op.baseline",
        "environment",
        metrics={"dirty_tree": "/repo/x", "dirty_modified": ["a.py", "b.py"]},
    )
    assert om.gate_failure_state([stamped], round_no=1) is not None
    assert ladder.classify_failure(stamped) == ladder.L3_REPAIR_LOOP
    # 反面：无章的 environment 行窗不认领，梯也不认
    unstamped = _row("op.baseline", "environment")
    assert om.gate_failure_state([unstamped], round_no=1) is None
    assert ladder.classify_failure(unstamped) == ladder.L4_BLOCKED


# ---------------------------------------------------------------- 熔断账（梯）


def test_l2_cluster_first_row_is_free_second_onward_counts():
    """连簇摘首笔：首笔＝清理重建的重试凭据；同簇第 2 笔起照烧。"""
    rows = [
        _row("op.baseline", "dead_holder", finished_at="2026-11-11T00:00:01"),
        _row("op.baseline", "dead_holder", finished_at="2026-11-11T00:00:02"),
        _row("op.baseline", "dead_holder", finished_at="2026-11-11T00:00:03"),
    ]
    kept = ladder.breaker_rows(rows)
    assert [row["finished_at"] for row in kept] == [
        "2026-11-11T00:00:02",
        "2026-11-11T00:00:03",
    ]


def test_l2_cluster_reopens_after_any_non_l2_row():
    """簇被任何非 L2 行打断即重开：上一簇的重试已兑现过，新簇各有新凭据。"""
    rows = [
        _row("op.baseline", "dead_holder", finished_at="2026-11-11T00:00:01"),
        _row("op.baseline", "timeout", finished_at="2026-11-11T00:00:02"),
        _row("op.baseline", "dead_holder", finished_at="2026-11-11T00:00:03"),
    ]
    kept = ladder.breaker_rows(rows)
    # 两次崩溃各是簇首（免计），只有中间那笔 timeout 计入
    assert [row["error_class"] for row in kept] == ["timeout"]


def test_breaker_rows_sorts_by_time_before_clustering():
    """入参顺序不作数——按 finished_at 排序后算簇（与三个停派窗同约定）。"""
    rows = [
        _row("op.baseline", "dead_holder", finished_at="2026-11-11T00:00:03"),
        _row("op.baseline", "dead_holder", finished_at="2026-11-11T00:00:01"),
        _row("op.baseline", "build_failed", finished_at="2026-11-11T00:00:00"),
        _row("op.baseline", "dead_holder", finished_at="2026-11-11T00:00:02"),
    ]
    kept = ladder.breaker_rows(rows)
    # 排序后：build_failed（L3 摘出）→ dead#1（簇首免计）→ dead#2、dead#3 照烧
    assert [row["finished_at"] for row in kept] == [
        "2026-11-11T00:00:02",
        "2026-11-11T00:00:03",
    ]


def test_l3_family_leaves_the_run_breaker_alone():
    """L3 族整族摘出：三笔窗族失败在 run 级账上是零（各窗按自身身份键控）。"""
    rows = [
        _row("op.baseline", "build_failed", finished_at=f"2026-11-11T00:00:0{i}")
        for i in range(3)
    ]
    assert ladder.breaker_rows(rows) == []


def test_l4_failures_all_count():
    """L4 行一笔不漏——护栏管辖面不因梯收窄。"""
    rows = [
        _row("service.start", "timeout", finished_at=f"2026-11-11T00:00:0{i}")
        for i in range(3)
    ]
    assert len(ladder.breaker_rows(rows)) == 3


# ------------------------------------------------------------ 接线（协调器账）


def _seed_failed(
    coordinator,
    task_id: str,
    kind: str,
    error_class: str,
    *,
    finished_at: str = "2099-01-01T00:00:00+00:00",
) -> None:
    coordinator.store.insert_task(
        {
            "task_id": task_id,
            "kind": kind,
            "phase": pm.OPERATOR_TUNING,
            "round_no": 1,
            "params": {"op": "demo_op"},
            "state": "queued",
            "idempotency_key": task_id,
        }
    )
    coordinator.store.update_task(
        task_id,
        state="failed",
        error="x",
        error_class=error_class,
        finished_at=finished_at,
    )


def test_repeated_failures_passes_through_the_ladder(tmp_path):
    """协调器 L4 账过梯：窗族行零计、崩溃残留簇首免计、L4 行全计。

    时刻有意分层（窗族在前、崩溃簇在后）——梯按 ``finished_at`` 排序算簇，
    同刻交错会把每笔崩溃都变成簇首。"""
    coordinator = make_coordinator(tmp_path)
    try:
        for index in range(3):
            _seed_failed(
                coordinator,
                f"bench-{index}",
                "op.baseline",
                "build_failed",
                finished_at=f"2099-01-01T00:00:0{index}+00:00",
            )
        for index in range(3):
            _seed_failed(
                coordinator,
                f"dead-{index}",
                "op.baseline",
                "dead_holder",
                finished_at=f"2099-01-01T00:01:0{index}+00:00",
            )
        for index in range(3):
            _seed_failed(
                coordinator,
                f"svc-{index}",
                "service.start",
                "timeout",
                finished_at=f"2099-01-01T00:02:0{index}+00:00",
            )
        account = coordinator._repeated_failures(  # noqa: SLF001
            pm.OPERATOR_TUNING, 1, "op.baseline"
        )
        assert account == 2, "三笔窗族全摘、三笔崩溃残留只烧同簇第 2、3 笔"
        assert (
            coordinator._repeated_failures(  # noqa: SLF001
                pm.OPERATOR_TUNING, 1, "service.start"
            )
            == 3
        )
    finally:
        coordinator.close()


def test_reconciler_dead_verdict_is_the_real_l2_injection(tmp_path):
    """L2 真注入：running 行的执行进程已死 → Reconciler 判死落 ``dead_holder``
    → 协调器账面首笔免计（清理重建的重试凭据）。"""
    coordinator = make_coordinator(tmp_path)
    try:
        coordinator.machine.state.phase = pm.OPERATOR_TUNING
        coordinator.store.insert_task(
            {
                "task_id": "r001-op.baseline-0001",
                "kind": "op.baseline",
                "phase": pm.OPERATOR_TUNING,
                "round_no": 1,
                "params": {"op": "demo_op"},
                "state": "queued",
                "idempotency_key": "r001-op.baseline-0001",
            }
        )
        coordinator.store.update_task(
            "r001-op.baseline-0001",
            state="running",
            lease_id="pid:412812759",  # 不存在的进程号——判死路径各平台一致
        )
        coordinator.tick()
        failed_baselines = [
            row
            for row in coordinator.store.tasks_by_state("failed")
            if row["kind"] == "op.baseline"
        ]
        # 只允许有判死这一笔（规划器若另派失败的 op.baseline，本测试会如实红）
        assert [row["task_id"] for row in failed_baselines] == [
            "r001-op.baseline-0001"
        ]
        assert failed_baselines[0]["error_class"] == "dead_holder"
        assert (
            coordinator._repeated_failures(  # noqa: SLF001
                pm.OPERATOR_TUNING, 1, "op.baseline"
            )
            == 0
        ), "崩溃残留不烧熔断：清理重建后规划器自然重派＝重试一次"
    finally:
        coordinator.close()


# ------------------------------------------------------- L1 注入（无账可摘）


def test_l1_deferral_never_lands_as_a_failure_row(tmp_path):
    """L1 注入：资源占用走 blocked 结果、行留队列——不产生失败行，熔断账上
    无账可摘（「L1 不烧熔断」的形式化钉）。"""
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
        assert result.error_class == "resource_busy"
        assert dispatcher.reset_deferred() == ["t1"]
        assert store.tasks_by_state("failed") == []
        assert ladder.breaker_rows([]) == []
    finally:
        store.close()
