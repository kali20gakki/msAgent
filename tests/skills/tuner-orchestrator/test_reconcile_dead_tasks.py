"""自跑任务（无租约行）判死规则的回归测试。

真机形态（005059 run 053749，11-14 验证窗取证）：协调器被 SIGTERM 时
profile.parse-0021 正在 running 且无租约（coordinator 自跑类任务无子进程、
无 pid 句柄）——旧判据只认 ``pid:N`` 形 lease_id，该行结构性判死不了，
running_count 恒 1 → phase_barrier_hold 永久死锁（460+ 条 hold 事件）。

修法＝无租约行按 running 寿命判死（INPROCESS_TASK_TTL_SEC）；
双向对照：短寿命在跑行不误杀、超寿行判死、pid 形照旧。
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from msagent.tuner_orchestrator.state.reconcile import (
    INPROCESS_TASK_TTL_SEC,
    Reconciler,
)
from msagent.tuner_orchestrator.state.store import StateStore


def _run_dir(tmp_path: Path) -> Path:
    run_dir = tmp_path / "tuner-demo"
    (run_dir / "state").mkdir(parents=True)
    (run_dir / "events").mkdir(parents=True)
    return run_dir


def _store_with_task(
    run_dir: Path, *, lease_id: str | None, started_at: str | None
) -> StateStore:
    store = StateStore(run_dir, run_dir.name)
    store.create_run(model="demo")
    task_id = "r001-profile.parse-0001"
    store.insert_task(
        {
            "task_id": task_id,
            "kind": "profile.parse",
            "phase": "PROFILE",
            "round_no": 1,
            "state": "queued",
            "idempotency_key": task_id,
            "params": {},
        }
    )
    # started_at 只在 update_task 通道（dispatcher 起跑时写）——真机形态
    # 恰是「update_task 落 running 后协调器被杀」，fixture 按同通道写
    updates: dict = {"state": "running"}
    if started_at:
        updates["started_at"] = started_at
    if lease_id:
        updates["lease_id"] = lease_id
    store.update_task(task_id, **updates)
    return store


def test_stale_inprocess_running_row_is_failed_by_age(tmp_path: Path) -> None:
    """正腿：无租约行 running 超过 TTL → 判死（barrier 解锁）。"""
    run_dir = _run_dir(tmp_path)
    stale = (
        datetime.now(timezone.utc) - timedelta(seconds=INPROCESS_TASK_TTL_SEC + 60)
    ).isoformat()
    store = _store_with_task(run_dir, lease_id=None, started_at=stale)
    reconciler = Reconciler(run_dir, store, enable_health_sampling=False)
    report = reconciler.run()
    assert "r001-profile.parse-0001" in report.failed_tasks
    row = store.tasks_by_state("failed")[0]
    assert row["error_class"] == "dead_holder"


def test_fresh_inprocess_running_row_is_not_reaped(tmp_path: Path) -> None:
    """对照腿：刚起跑的无租约行（正常执行中，秒级寿命）不误杀。"""
    run_dir = _run_dir(tmp_path)
    fresh = datetime.now(timezone.utc).isoformat()
    store = _store_with_task(run_dir, lease_id=None, started_at=fresh)
    reconciler = Reconciler(run_dir, store, enable_health_sampling=False)
    report = reconciler.run()
    assert report.failed_tasks == []
    assert len(store.tasks_by_state("running")) == 1


def test_leaseless_row_without_started_at_is_reaped(tmp_path: Path) -> None:
    """老形态兜底：running 行无租约也无起跑时刻（无从计寿）→ 按 TTL 已满
    判死——宁可误判重派（幂等与熔断接住），不留永久 barrier。"""
    run_dir = _run_dir(tmp_path)
    store = _store_with_task(run_dir, lease_id=None, started_at=None)
    reconciler = Reconciler(run_dir, store, enable_health_sampling=False)
    report = reconciler.run()
    assert "r001-profile.parse-0001" in report.failed_tasks


def test_pid_lease_row_keeps_its_own_death_rule(tmp_path: Path) -> None:
    """pid 形照旧：租约行仍按 PID 存活判死，寿命规则不越权接管。"""
    run_dir = _run_dir(tmp_path)
    fresh = datetime.now(timezone.utc).isoformat()
    # pid:1 在 Windows 测试进程组内恒活（init/系统进程）；用 pid:<本进程> 验活分支
    import os

    store = _store_with_task(
        run_dir, lease_id=f"pid:{os.getpid()}", started_at=fresh
    )
    reconciler = Reconciler(run_dir, store, enable_health_sampling=False)
    report = reconciler.run()
    assert report.failed_tasks == []

    dead = _store_with_task(run_dir / "second", lease_id="pid:99999999", started_at=fresh)
    reconciler2 = Reconciler(run_dir / "second", dead, enable_health_sampling=False)
    report2 = reconciler2.run()
    assert "r001-profile.parse-0001" in report2.failed_tasks


def test_lease_handle_row_is_reaped_by_age(tmp_path: Path) -> None:
    """第三形态（005059 run 062749 实锤）：lease-XXXX 租约句柄形——进程内
    ResourceManager 的内存租约随协调器死亡蒸发，DB 行成幽灵（查表查不到持者）。
    按 TTL 兜底判死；新鲜行不误杀。"""
    from datetime import datetime, timedelta, timezone as _tz

    run_dir = _run_dir(tmp_path)
    stale = (
        datetime.now(_tz.utc) - timedelta(seconds=INPROCESS_TASK_TTL_SEC + 120)
    ).isoformat()
    store = _store_with_task(run_dir, lease_id="lease-0002", started_at=stale)
    report = Reconciler(run_dir, store, enable_health_sampling=False).run()
    assert "r001-profile.parse-0001" in report.failed_tasks

    fresh_run = _run_dir(tmp_path / "fresh")
    fresh = datetime.now(_tz.utc).isoformat()
    fresh_store = _store_with_task(fresh_run, lease_id="lease-0002", started_at=fresh)
    report2 = Reconciler(fresh_run, fresh_store, enable_health_sampling=False).run()
    assert report2.failed_tasks == []
