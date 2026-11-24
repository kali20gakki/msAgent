"""统一收队（档 2）的回归面。

钉四件事——收队梯对活插件的真子进程端到端终止；归属复核拒杀 PID 复用
（双向对照的另一半：refused 的必须活着离开）；死 pid 幂等（no-op 不炸）；
stopped 收口经协调器把 ``children_swept`` 落事件（先于停服）、停泊路径
不清场（不变式 2）。POSIX 归属复核的 /proc 环境面在 Windows 开发机
不可端到端——平台分支写法，POSIX 分支留给 Linux CI/真机（照录）。
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from test_coordinator import make_coordinator
from tuner.executors.domain import ENV_REAP_MARK, SPAWN_FILE_NAME
from tuner.graceful_stop import StopRequested
from tuner.kernel_stop import stop_domain_attempts, stop_spawned_children


def _spawn_child(workspace: Path, mark: str, *, matching: bool = True):
    """起一个真子进程。出：``(Popen, 记账用 started_epoch)``。

    平台分支：POSIX 带环境标记＋新会话＋cwd=workspace（归属复核消费的就是
    这三件）；Windows 裸起（归属复核走 started_epoch＋进程创建时间窗）。
    ``matching=False`` 起「不属于自己的」进程——POSIX 给错环境标记、
    Windows 给未来 started_epoch（创建时间早于记账窗下界），模拟 PID 被
    无关进程复用。
    """
    workspace.mkdir(parents=True, exist_ok=True)
    started_epoch = time.time()
    if os.name == "nt":
        child = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return child, (started_epoch if matching else started_epoch + 3600)
    env = {**os.environ, ENV_REAP_MARK: mark if matching else f"other-{mark}"}
    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        env=env,
        cwd=workspace,
        start_new_session=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return child, started_epoch


def _write_spawn_record(
    workspace: Path, pid: int, mark: str, *, started_epoch: float
) -> None:
    workspace.mkdir(parents=True, exist_ok=True)
    (workspace / SPAWN_FILE_NAME).write_text(
        json.dumps(
            {
                "pid": pid,
                "reap_mark": mark,
                "slot": workspace.parent.name,
                "started_epoch": started_epoch,
            }
        ),
        encoding="utf-8",
    )


def _terminate(child) -> None:
    """测试收尾：确保真子进程不泄漏（收队失败时也杀干净）。"""
    if child.poll() is None:
        child.kill()
        child.wait(timeout=10)


# ---------------------------------------------------------------- 收队梯


def test_stop_domain_attempts_terminates_live_child(tmp_path):
    run_dir = tmp_path / "tuner-demo"
    workspace = run_dir / "domains" / "serving" / "c0-r1"
    child, started = _spawn_child(workspace, "sweep-terminate-mark", matching=True)
    try:
        _write_spawn_record(workspace, child.pid, "sweep-terminate-mark", started_epoch=started)
        reports = stop_domain_attempts(run_dir, source="单测")
        assert len(reports) == 1
        entry = reports[0]
        assert entry["slot"] == "serving"
        assert entry["state"] == "terminated"
        assert child.poll() is not None, "收队梯须把活插件终止"
    finally:
        _terminate(child)


def test_stop_domain_attempts_refuses_recycled_pid(tmp_path):
    """归属复核：记账与现场不匹配（PID 复用形态）时拒杀主 pid——对方必须活。"""
    run_dir = tmp_path / "tuner-demo"
    workspace = run_dir / "domains" / "serving" / "c0-r1"
    child, started = _spawn_child(workspace, "sweep-refuse-mark", matching=False)
    try:
        _write_spawn_record(workspace, child.pid, "sweep-refuse-mark", started_epoch=started)
        reports = stop_domain_attempts(run_dir, source="单测")
        assert len(reports) == 1
        assert reports[0]["state"] == "refused"
        assert child.poll() is None, "拒杀＝无关进程活着离开"
    finally:
        _terminate(child)


def test_stop_domain_attempts_already_dead_is_noop(tmp_path):
    run_dir = tmp_path / "tuner-demo"
    workspace = run_dir / "domains" / "quant" / "c1-r2"
    short = subprocess.Popen(
        [sys.executable, "-c", "pass"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    short.wait(timeout=10)
    _write_spawn_record(workspace, short.pid, "dead-mark", started_epoch=time.time())
    reports = stop_domain_attempts(run_dir, source="单测")
    assert [r["state"] for r in reports] == ["already_dead"]


def test_stop_spawned_children_combines_domain_and_kernel_faces(tmp_path):
    """统一入口＝域面＋kernel 面；kernel 空账面（无 spawn.json）不产报告、
    不炸——_stop_attempt 的 read_json 缺文件归并 ContractError 路径。"""
    run_dir = tmp_path / "tuner-demo"
    (run_dir / "kernel" / "c0-r1").mkdir(parents=True, exist_ok=True)
    workspace = run_dir / "domains" / "serving" / "c0-r1"
    short = subprocess.Popen(
        [sys.executable, "-c", "pass"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    short.wait(timeout=10)
    _write_spawn_record(workspace, short.pid, "combo-mark", started_epoch=time.time())
    reports = stop_spawned_children(run_dir, source="单测")
    assert [r["slot"] for r in reports] == ["serving"]
    assert reports[0]["state"] == "already_dead"


# ---------------------------------------------------------------- 协调器接线


def test_stopped_run_sweeps_children_and_emits_event(tmp_path, monkeypatch):
    """stopped 收口把统一收队夹在记账与停服之间（次序即预算），报告落
    ``children_swept`` 事件——事件流是人工硬停执行面的第一手。"""
    run_dir = tmp_path / "tuner-demo"
    workspace = run_dir / "domains" / "serving" / "c0-r1"
    short = subprocess.Popen(
        [sys.executable, "-c", "pass"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    short.wait(timeout=10)
    _write_spawn_record(workspace, short.pid, "coord-mark", started_epoch=time.time())

    coordinator = make_coordinator(tmp_path)
    try:

        def _raise_stop(**_kwargs):
            raise StopRequested(signal.SIGTERM)

        monkeypatch.setattr(coordinator, "_run_loop", _raise_stop)
        outcome = coordinator.run()

        assert outcome.stop_reason == "stopped"
        events = coordinator.store.events()
        swept = [e for e in events if e["type"] == "children_swept"]
        assert swept and swept[-1]["payload"]["source"] == "stop_signal"
        assert [
            r["state"] for r in swept[-1]["payload"]["reports"]
        ] == ["already_dead"]
        # 次序钉：run_stopped（关键账）先于 children_swept（收队段）
        stopped_ix = [
            i for i, e in enumerate(events) if e["type"] == "run_stopped"
        ][-1]
        assert stopped_ix < events.index(swept[-1])
    finally:
        coordinator.close()


def test_parking_paths_do_not_sweep(tmp_path):
    """不变式 2 双向对照的另一半：停泊不清场——_record_stop('paused')
    不收队（resume 接管在飞子进程）。"""
    coordinator = make_coordinator(tmp_path)
    try:
        coordinator._record_stop("paused", "停泊不清场钉")  # noqa: SLF001
        assert not [
            e for e in coordinator.store.events() if e["type"] == "children_swept"
        ]
    finally:
        coordinator.close()


# ---------------------------------------------------------------- CLI 接线


def test_cli_stop_dead_holder_sweeps_and_reports_child_exits(tmp_path, capsys):
    """死 holder 分支：统一收队（域＋kernel）＋as_json 出 child_exits
    （kernel_exits 字段随统一入口改名）。"""
    from tuner import cli

    run_dir = tmp_path / "tuner-demo"
    workspace = run_dir / "domains" / "serving" / "c0-r1"
    short = subprocess.Popen(
        [sys.executable, "-c", "pass"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    short.wait(timeout=10)
    _write_spawn_record(workspace, short.pid, "cli-mark", started_epoch=time.time())

    coordinator = make_coordinator(tmp_path)
    coordinator.close()  # 借夹具建真控制态（runs 表），CLI 侧自开自关

    args = argparse.Namespace(run_dir=str(run_dir), as_json=True, grace=5.0)
    rc = cli._stop(args)  # noqa: SLF001
    assert rc == 0
    payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert payload["terminated"] is True
    assert [r["state"] for r in payload["child_exits"]] == ["already_dead"]


# ---------------------------------------------------------------- 步 3：孤儿服与宽限缺省


def test_cli_stop_dead_holder_stops_orphan_service(tmp_path, capsys):
    """修 2b：编排器已死而 serve.pid 还活＝占卡占端口的孤儿，stop 照停释放。
    keep_service_on_stop 不豁免 CLI 侧孤儿服停（停泊排查口径 vs 人明确说拆）。"""
    from tuner import cli
    from tuner.resources.service import ServiceManager

    run_dir = tmp_path / "tuner-demo"
    manager = ServiceManager(run_dir)
    manager.start(
        [sys.executable, "-c", "import time; time.sleep(30)"], port=18987
    )
    assert manager.is_running()
    try:
        coordinator = make_coordinator(tmp_path)
        coordinator.close()

        args = argparse.Namespace(run_dir=str(run_dir), as_json=True, grace=5.0)
        rc = cli._stop(args)  # noqa: SLF001
        assert rc == 0
        payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
        assert payload["terminated"] is True
        assert payload["service_stopped"] is True
        assert not manager.is_running(), "孤儿服须被停（卡与端口释放）"
    finally:
        if manager.is_running():
            manager.stop()


def test_stop_grace_default_covers_shutdown_budget():
    """--grace 缺省 40s：落账（亚秒）＋收队（5s）＋停服梯（30s）的预算上界
    ——TERM 第一击即时送达，本参数只决定等多久才 SIGKILL（v2 §6）。"""
    from tuner.bootstrap.legacy import create_legacy_parser

    parser = create_legacy_parser()
    args = parser.parse_args(["tuner", "stop", "/tmp/r"])
    assert args.grace == 40.0
