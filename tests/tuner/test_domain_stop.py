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

import pytest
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
        # GetProcessTimes and time.time() can round the same clock tick
        # differently. Place the test child inside the recorded interval.
        return child, (started_epoch - 1 if matching else started_epoch + 3600)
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
    if os.name == "nt":
        recorded = time.time() + 1
        os.utime(workspace / SPAWN_FILE_NAME, (recorded, recorded))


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


def test_stop_domain_attempts_reaps_owned_direct_child(tmp_path):
    """收尸刀双向对照（修前 fail / 修后 pass 的 bug-fix 用例）：

    * **亲生＋已登记**：收队梯杀掉子进程后由本进程 wait 掉退出状态——
      child.poll() 给出真实退出码（POSIX 上等价于 waitpid 已执行），报告带
      ``exit_code``；没有收尸刀时退出状态无人取，子进程留 Z。
    * **亲生但未登记**（恢复后接管的孩子）：无收尸权，报告不带
      ``exit_code``——不假报、不报错，退出状态留给 PID 1/容器 init。

    POSIX 分支是真收尸（本进程是生父）；Windows poll() 走句柄面，收尸权
    语义等价（Popen 抽象内消化），同样断言。"""
    run_dir = tmp_path / "tuner-demo"
    workspace = run_dir / "domains" / "serving" / "c0-r1"
    from tuner.executors import domain as domain_exec

    # 亲生＋登记：spawn 真面同款登记（Popen 塞进进程内登记表）
    child, started = _spawn_child(workspace, "sweep-reap-mark", matching=True)
    domain_exec._CHILD_PROCS[child.pid] = child
    try:
        _write_spawn_record(workspace, child.pid, "sweep-reap-mark", started_epoch=started)
        reports = stop_domain_attempts(run_dir, source="单测")
        entry = reports[0]
        assert entry["state"] == "terminated"
        assert child.poll() is not None
        assert entry["exit_code"] == child.poll(), (
            "亲生子须被 wait 收尸（退出码进报告）——修前此处 KeyError＝无收尸刀"
        )
        assert child.pid not in domain_exec._CHILD_PROCS, "收尸后登记条目须出表"
    finally:
        _terminate(child)
        domain_exec._CHILD_PROCS.pop(child.pid, None)

    # 亲生但未登记（接管的孤儿形态）：不报错、无 exit_code
    orphan, started = _spawn_child(workspace, "sweep-orphan-mark", matching=True)
    try:
        _write_spawn_record(workspace, orphan.pid, "sweep-orphan-mark", started_epoch=started)
        reports = stop_domain_attempts(run_dir, source="单测")
        assert reports[0]["state"] == "terminated"
        assert "exit_code" not in reports[0], "无收尸权不得假报退出码"
        assert orphan.poll() is not None
    finally:
        _terminate(orphan)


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

# ---------------------------------------------------------------- 人工停不占预算
# （停机收队统一化的补充面：stop_source/stopped-by.json 来源标记让
#   人工硬停的死亡不占发车预算、不进熔断账——所有者操作不受故障护栏配给。）


def test_kernel_human_required_exempt_for_human_stops(tmp_path):
    """带 stop_source 的退出报告不判人工类：死因是人的动作，不是 agent 的
    失败模式——两次 stop 的报告逐键一样，「同死因复现」对它必然成立。"""
    from tuner.executors.domain import kernel_human_required

    report = {
        "reason": "interrupted",
        "message": "kernel stopped by tuner stop",
        "stop_source": "tuner stop",
        "exit_code": None,
        "signal": None,
    }
    assert (
        kernel_human_required(
            report, workspace=tmp_path, spawn_attempt=2, error_class=""
        )
        == ""
    )
    # 双向对照：同形报告去掉 stop_source、归档件在场时仍按同死因判人工类
    (tmp_path / "kernel-exit-attempt-1.json").write_text(
        json.dumps({k: v for k, v in report.items() if k != "stop_source"}),
        encoding="utf-8",
    )
    assert (
        kernel_human_required(
            {k: v for k, v in report.items() if k != "stop_source"},
            workspace=tmp_path,
            spawn_attempt=2,
            error_class="",
        )
        != ""
    )


def test_retry_gate_refunds_human_stops():
    """预算门按「发车数 − 人工死退款」计：纯人工序列永不顶格；真实失败
    仍共享 MAX_DOMAIN_SPAWN_ATTEMPTS；当笔人工死直通（退款在迁移应用面
    才落账，这里兜住时序）；老状态无退款键＝与旧面行为一致。"""
    from tuner.phases.domain_machine import (
        DOMAIN_SPAWN,
        DomainReason,
        _retry_or_fail,
    )

    d = _retry_or_fail({"spawn_attempts": 4, "human_stopped_deaths": 3})
    assert d.reason == DomainReason.RESULT_REJECTED_RETRY
    assert d.target == DOMAIN_SPAWN
    assert d.detail["human_stopped_deaths"] == 3

    d = _retry_or_fail({"spawn_attempts": 2, "human_stopped_deaths": 0})
    assert d.reason == DomainReason.ROUND_FAILED

    d = _retry_or_fail(
        {
            "spawn_attempts": 3,
            "human_stopped_deaths": 1,
            "death_stopped_by_human": "tuner stop",
        }
    )
    assert d.reason == DomainReason.RESULT_REJECTED_RETRY

    d = _retry_or_fail({"spawn_attempts": 1})
    assert d.reason == DomainReason.RESULT_REJECTED_RETRY


def test_mutate_domain_state_refunds_only_human_stops(tmp_path):
    """RESULT_REJECTED_RETRY 的迁移应用面：发车号照常递增（行过滤/归档
    依赖单调），人工死额外落退款账；真实失败只递增发车号。"""
    from types import SimpleNamespace

    from tuner.phases import domain_machine as dm

    coordinator = make_coordinator(tmp_path)
    try:
        decision = SimpleNamespace(
            reason=dm.DomainReason.RESULT_REJECTED_RETRY, target=dm.DOMAIN_SPAWN
        )
        state = {"slot": "kernel", "spawn_attempts": 2}
        coordinator._mutate_domain_state(  # noqa: SLF001
            state, decision, 2, {"death_stopped_by_human": "tuner stop"}, {}
        )
        assert state["spawn_attempts"] == 3
        assert state["human_stopped_deaths"] == 1

        state2 = {"slot": "kernel", "spawn_attempts": 1}
        coordinator._mutate_domain_state(state2, decision, 2, {}, {})  # noqa: SLF001
        assert state2["spawn_attempts"] == 2
        assert "human_stopped_deaths" not in state2
    finally:
        coordinator.close()


def test_repeated_failures_ignores_human_stopped_rows(tmp_path):
    """L4 熔断账豁免：人工停产生的失败行（metrics 带 stopped_by_human）
    不计数——三次手动停不该被当成「同一种失败烧三次」熔断。"""
    coordinator = make_coordinator(tmp_path)
    try:
        store = coordinator.store
        store.create_run(model="demo")
        seq = 0
        for stopped in (True, True, False):
            seq += 1
            task_id = f"r002-domain.collect-{seq:04d}"
            store.insert_task(
                {
                    "task_id": task_id,
                    "kind": "domain.collect",
                    "phase": "DOMAIN_KERNEL",
                    "round_no": 2,
                    "state": "queued",
                    "idempotency_key": task_id,
                }
            )
            store.update_task(task_id, state="failed")
            if stopped:
                store.record_task_metrics(
                    task_id, {"stopped_by_human": "tuner stop"}
                )
        assert coordinator._repeated_failures(  # noqa: SLF001
            "DOMAIN_KERNEL", 2, "domain.collect"
        ) == 1
    finally:
        coordinator.close()


def test_stop_domain_attempts_writes_human_stop_marker(tmp_path):
    """收队动手前落来源标记（reap_mark 锚定）：collect 据此豁免预算/熔断；
    重试换号后旧标记靠 reap_mark 失配自然失效。"""
    from tuner.executors.domain import read_stop_marker

    run_dir = tmp_path / "tuner-demo"
    workspace = run_dir / "domains" / "serving" / "c0-r1"
    child, started = _spawn_child(workspace, "marker-mark", matching=True)
    try:
        _write_spawn_record(
            workspace, child.pid, "marker-mark", started_epoch=started
        )
        reports = stop_domain_attempts(run_dir, source="单测标记")
        assert [r["state"] for r in reports] == ["terminated"]
        marker = json.loads(
            (workspace / "stopped-by.json").read_text(encoding="utf-8")
        )
        assert marker["source"] == "单测标记"
        assert marker["reap_mark"] == "marker-mark"
        # 读取面双向：reap_mark 对上＝读出；对不上（旧尝试的标记）＝None
        assert read_stop_marker(workspace, {"reap_mark": "marker-mark"}) == marker
        assert read_stop_marker(workspace, {"reap_mark": "other-mark"}) is None
        assert read_stop_marker(tmp_path / "no-such-workspace", {}) is None
    finally:
        _terminate(child)


def test_collect_reports_human_stop_from_marker(tmp_path, monkeypatch):
    """非 kernel 域的无卷退出分支消费标记：对上 reap_mark 时 metrics 带
    stopped_by_human（豁免依据）；对不上时不带（不冒充）。"""
    from test_domain_spawn_collect import (
        _collect,
        _spawn_for_collect,
        _spawned_workspace,
    )
    from tuner.executors.domain import read_spawn_record

    deps, run_dir, _ = _spawn_for_collect(tmp_path)
    workspace = _spawned_workspace(run_dir)
    record = read_spawn_record(workspace) or {}
    reap_mark = str(record.get("reap_mark"))

    # 标记对上：metrics 带 stopped_by_human
    (workspace / "stopped-by.json").write_text(
        json.dumps({"source": "tuner stop", "reap_mark": reap_mark, "ts": 1.0}),
        encoding="utf-8",
    )
    result = _collect(deps, run_dir, monkeypatch=monkeypatch, pid_alive=False)
    assert result.status == "failed"
    assert result.metrics["stopped_by_human"] == "tuner stop"

    # 标记对不上（旧尝试的 reap_mark）：不冒充人工来源
    (workspace / "stopped-by.json").write_text(
        json.dumps({"source": "tuner stop", "reap_mark": "stale-mark", "ts": 1.0}),
        encoding="utf-8",
    )
    result = _collect(deps, run_dir, monkeypatch=monkeypatch, pid_alive=False)
    assert result.status == "failed"
    assert "stopped_by_human" not in result.metrics


def test_freeze_exposes_death_provenance(tmp_path):
    """freeze 暴露退款账（state）与当笔死因来源（最新失败 collect 行的
    stopped_by_human 指标）——判定面与迁移应用面共用的两个键。"""
    from tuner.phases.domain_machine import freeze_domain_inputs

    run_dir = tmp_path / "tuner-demo"
    run_dir.mkdir(parents=True)
    state_dir = run_dir / "state"
    state_dir.mkdir()
    (state_dir / "domain-r2.json").write_text(
        json.dumps(
            {
                "domain_state": "DOMAIN_COLLECT",
                "slot": "kernel",
                "spawn_attempts": 3,
                "human_stopped_deaths": 2,
            }
        ),
        encoding="utf-8",
    )
    rows = [
        {
            "kind": "domain.collect",
            "state": "failed",
            "params": {"spawn_attempt": 3},
            "metrics": {"stopped_by_human": "stop_signal"},
        }
    ]
    inputs = freeze_domain_inputs(
        run_dir, phase="DOMAIN_KERNEL", round_no=2, task_rows=rows
    )
    assert inputs["human_stopped_deaths"] == 2
    assert inputs["death_stopped_by_human"] == "stop_signal"

    # 无失败行时：退款账照读（state 单源），来源键缺席（豁免不冒充）
    inputs = freeze_domain_inputs(
        run_dir, phase="DOMAIN_KERNEL", round_no=2, task_rows=[]
    )
    assert inputs["human_stopped_deaths"] == 2
    assert "death_stopped_by_human" not in inputs


def test_stopped_by_human_source_reads_written_report(tmp_path):
    """kernel 的人工来源读盘上已写的退出报告（_stop_attempt 落盘那份）——
    fresh 的 observe_exit 不含 stop_source，此函数是 collect 侧的唯一
    取数点；attempt_id 对不上（旧尝试的报告）不冒充。"""
    from domain_agents.kernel.lifecycle import REPORT_NAME
    from tuner.executors.domain import stopped_by_human_source

    # 无报告＝None
    assert stopped_by_human_source(tmp_path, {"reap_mark": "m1"}) is None
    # 报告带 stop_source 且 attempt_id 匹配＝读出
    (tmp_path / REPORT_NAME).write_text(
        json.dumps(
            {
                "attempt_id": "m1",
                "state": "failed",
                "reason": "interrupted",
                "stop_source": "stop_signal",
            }
        ),
        encoding="utf-8",
    )
    assert stopped_by_human_source(tmp_path, {"reap_mark": "m1"}) == "stop_signal"
    # attempt_id 对不上（旧尝试的报告）＝None
    assert stopped_by_human_source(tmp_path, {"reap_mark": "m2"}) is None
    # 报告无 stop_source（自然死亡）＝None
    (tmp_path / REPORT_NAME).write_text(
        json.dumps({"attempt_id": "m1", "state": "failed", "reason": "process_lost"}),
        encoding="utf-8",
    )
    assert stopped_by_human_source(tmp_path, {"reap_mark": "m1"}) is None


def test_domain_freeze_disk_fallback_for_reconciled_rows(tmp_path):
    """编排器死在 collect 执行中途（行被 reconciler 裸标、无 metrics）时，
    人工来源退读盘上证据——停机收队落的标记/报告按本次发车锚定；换号后
    旧证据失配不冒充。"""
    from domain_agents.kernel.lifecycle import REPORT_NAME

    coordinator = make_coordinator(tmp_path)
    try:
        run_dir = coordinator.run_dir
        # kernel 工作区：spawn 记账＋停机收队落的退出报告（带 stop_source）
        workspace = run_dir / "kernel" / "c0-r1"
        workspace.mkdir(parents=True)
        (workspace / "spawn.json").write_text(
            json.dumps(
                {
                    "pid": 123,
                    "reap_mark": "rm-current",
                    "slot": "kernel",
                    "spawn_attempt": 1,
                }
            ),
            encoding="utf-8",
        )
        (workspace / REPORT_NAME).write_text(
            json.dumps(
                {
                    "attempt_id": "rm-current",
                    "state": "failed",
                    "reason": "interrupted",
                    "stop_source": "stop_signal",
                }
            ),
            encoding="utf-8",
        )
        (run_dir / "state").mkdir(exist_ok=True)
        (run_dir / "state" / "domain-r2.json").write_text(
            json.dumps(
                {
                    "domain_state": "DOMAIN_COLLECT",
                    "slot": "kernel",
                    "macro_cycle": 0,
                    "spawn_attempts": 1,
                }
            ),
            encoding="utf-8",
        )
        inputs = coordinator._domain_freeze("DOMAIN_KERNEL", 2)  # noqa: SLF001
        assert inputs["death_stopped_by_human"] == "stop_signal"

        # 换发车换号（reap_mark 变了）：旧证据失配，不冒充人工来源
        (workspace / "spawn.json").write_text(
            json.dumps(
                {
                    "pid": 456,
                    "reap_mark": "rm-next",
                    "slot": "kernel",
                    "spawn_attempt": 2,
                }
            ),
            encoding="utf-8",
        )
        inputs = coordinator._domain_freeze("DOMAIN_KERNEL", 2)  # noqa: SLF001
        assert "death_stopped_by_human" not in inputs
    finally:
        coordinator.close()


# ---------------------------------------------------------------- 121 刀 1/4a


def _write_service_registry(workspace: Path, content: str | None = None) -> None:
    """工作区落一个最小远端服务注册表（cleanup_workspace/stop_workspace_services
    的消费面）。content 缺省＝已停形态；给烂 JSON＝停服失败形态。"""
    registry = workspace / "evidence" / "model-service"
    registry.mkdir(parents=True, exist_ok=True)
    (registry / "service.json").write_text(
        content if content is not None else json.dumps({"state": "stopped"}),
        encoding="utf-8",
    )


def test_stop_domain_attempts_stops_workspace_services(tmp_path):
    """121 刀 1b：收队梯在进程收割后同趟停工作区注册表里的远端服务，回执
    进报告 services 键；双向对照——无注册表的工作区不产回执（空账面不进
    报告，报告保持只记动手面）。"""
    run_dir = tmp_path / "tuner-demo"
    short = subprocess.Popen(
        [sys.executable, "-c", "pass"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    short.wait(timeout=10)
    with_reg = run_dir / "domains" / "serving" / "c0-r1"
    _write_spawn_record(with_reg, short.pid, "svc-mark", started_epoch=time.time())
    _write_service_registry(with_reg)
    bare = run_dir / "domains" / "quant" / "c0-r2"
    _write_spawn_record(bare, short.pid, "bare-mark", started_epoch=time.time())

    reports = stop_domain_attempts(run_dir, source="单测")
    by_slot = {r["slot"]: r for r in reports}
    assert by_slot["serving"]["services"] == {"stopped": True}
    assert "services" not in by_slot["quant"]


def test_stop_domain_attempts_reports_service_stop_failure(tmp_path, monkeypatch):
    """自动收口时无法确认工作区服务清理，不强杀遗留进程，回执保留错误。"""
    monkeypatch.setattr("tuner.kernel_stop.reap_by_mark", lambda *_: pytest.fail("unknown service ownership"))
    run_dir = tmp_path / "tuner-demo"
    short = subprocess.Popen(
        [sys.executable, "-c", "pass"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    short.wait(timeout=10)
    workspace = run_dir / "domains" / "serving" / "c0-r1"
    _write_spawn_record(workspace, short.pid, "bad-reg-mark", started_epoch=time.time())
    _write_service_registry(workspace, content='{"state": "run')

    reports = stop_domain_attempts(run_dir, source="run_closed")
    assert reports[0]["state"] == "already_dead"
    assert reports[0]["services"]["stopped"] is False
    assert reports[0]["services"]["error"]


def test_stop_kernel_attempts_services_only_entry(tmp_path):
    """kernel 面：exit-report 缺席（Windows 无 spawn 账＝_stop_orphans 的
    非 Linux 分支返回 None）但服务注册表在场——服务面照收，回执单独成条
    （121 刀 1b：kernel 工作区的部署回执同样要收）。"""
    from tuner.kernel_stop import stop_kernel_attempts

    run_dir = tmp_path / "tuner-demo"
    workspace = run_dir / "kernel" / "c0-r1"
    workspace.mkdir(parents=True)
    _write_service_registry(workspace)

    reports = stop_kernel_attempts(run_dir, source="单测")
    assert reports == [
        {
            "slot": "kernel",
            "source": "单测",
            "workspace": str(workspace),
            "services": {"stopped": True},
        }
    ]


def test_closed_run_sweeps_domain_workspaces(tmp_path):
    """121 刀 1c：closed 收口在 _release_service 之外追加全域扫荡
    （source=run_closed），children_swept 报告带服务回执；双向对照——
    blocked 停泊不清场（resume 接管在飞子进程的不变式）。"""
    run_dir = tmp_path / "tuner-demo"
    workspace = run_dir / "domains" / "serving" / "c0-r1"
    short = subprocess.Popen(
        [sys.executable, "-c", "pass"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    short.wait(timeout=10)
    _write_spawn_record(workspace, short.pid, "closed-mark", started_epoch=time.time())
    _write_service_registry(workspace)

    coordinator = make_coordinator(tmp_path)
    try:
        coordinator._record_stop("closed", "单测收口")  # noqa: SLF001
        events = coordinator.store.events()
        swept = [e for e in events if e["type"] == "children_swept"]
        assert swept and swept[-1]["payload"]["source"] == "run_closed"
        assert swept[-1]["payload"]["reports"][0]["services"] == {"stopped": True}
        # 停泊对照：blocked 不产生新的扫荡事件（seq 面比对——events() 每次
        # 返回新构造的 dict，同一性断言在此不成立）
        swept_seqs = [e["seq"] for e in coordinator.store.events() if e["type"] == "children_swept"]
        coordinator._record_stop("blocked", "单测停泊")  # noqa: SLF001
        assert [
            e["seq"] for e in coordinator.store.events() if e["type"] == "children_swept"
        ] == swept_seqs
    finally:
        coordinator.close()


def test_closed_sweep_failure_does_not_block_close(tmp_path, monkeypatch):
    """fail-soft：扫荡抛异常（RuntimeError 形——_stop_attempt 对杀不死的
    kernel pid 会 raise）不拦收口本体，children_sweep_failed 落痕。"""
    run_dir = tmp_path / "tuner-demo"
    workspace = run_dir / "domains" / "serving" / "c0-r1"
    short = subprocess.Popen(
        [sys.executable, "-c", "pass"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    short.wait(timeout=10)
    _write_spawn_record(workspace, short.pid, "sweep-fail-mark", started_epoch=time.time())

    def _boom(*_args, **_kwargs):
        raise RuntimeError("kernel pid 杀不死")

    monkeypatch.setattr("tuner.kernel_stop.stop_spawned_children", _boom)
    coordinator = make_coordinator(tmp_path)
    try:
        coordinator._record_stop("closed", "单测收口")  # noqa: SLF001
        events = coordinator.store.events()
        types = [e["type"] for e in events]
        assert types.count("children_sweep_failed") == 1
        assert types.count("run_stopped") >= 1  # 收口本体（关键账）没被拦
    finally:
        monkeypatch.undo()
        coordinator.close()


def test_live_spawned_children_counts_only_owned_live_processes(tmp_path):
    """121 刀 4a 的清点面：活且归属对上的进名单；死 pid 不进——收口退场窗
    不为陈账白等。"""
    from tuner.kernel_stop import live_spawned_children

    run_dir = tmp_path / "tuner-demo"
    workspace = run_dir / "domains" / "serving" / "c0-r1"
    child, started = _spawn_child(workspace, "census-live-mark", matching=True)
    try:
        _write_spawn_record(workspace, child.pid, "census-live-mark", started_epoch=started)
        dead = subprocess.Popen(
            [sys.executable, "-c", "pass"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        dead.wait(timeout=10)
        dead_ws = run_dir / "domains" / "quant" / "c0-r1"
        _write_spawn_record(dead_ws, dead.pid, "census-dead-mark", started_epoch=time.time())

        entries = live_spawned_children(run_dir)
        assert [(e["slot"], e["pid"]) for e in entries] == [("serving", child.pid)]
    finally:
        _terminate(child)


def test_agent_retreat_window_waits_and_records_event(tmp_path, monkeypatch):
    """退场窗双向对照之一：有活 agent 时窗内轮询、窗尽落
    agent_retreat_window（window_expired，余员点名）；窗长可被
    close_agent_grace_s 覆写（不受缺省 40s 拖累）。"""
    run_dir = tmp_path / "tuner-demo"
    workspace = run_dir / "domains" / "serving" / "c0-r1"
    child, started = _spawn_child(workspace, "retreat-live-mark", matching=True)
    try:
        _write_spawn_record(workspace, child.pid, "retreat-live-mark", started_epoch=started)
        coordinator = make_coordinator(tmp_path, params={"close_agent_grace_s": 0.3})
        try:
            coordinator._await_agent_retreat_on_close()  # noqa: SLF001
            events = coordinator.store.events()
            window = [e for e in events if e["type"] == "agent_retreat_window"]
            assert window and window[-1]["payload"]["outcome"] == "window_expired"
            assert window[-1]["payload"]["remaining_pids"] == [child.pid]
            assert window[-1]["payload"]["waited_s"] >= 0.3
        finally:
            coordinator.close()
    finally:
        _terminate(child)


def test_agent_retreat_window_zero_cost_without_live_agents(tmp_path, monkeypatch):
    """退场窗双向对照之另一半：无活 agent 零成本——不等待、不落事件
    （常态收口不被拖慢）。"""
    coordinator = make_coordinator(tmp_path)
    try:
        monkeypatch.setattr("tuner.kernel_stop.live_spawned_children", lambda _run_dir: [])
        coordinator._await_agent_retreat_on_close()  # noqa: SLF001
        assert not [
            e for e in coordinator.store.events() if e["type"] == "agent_retreat_window"
        ]
    finally:
        monkeypatch.undo()
        coordinator.close()


def test_cli_stop_live_holder_killed_mid_task_stops_orphan_service(tmp_path, capsys):
    """1127 插件验证复实锤的缝：活 holder 正卡在长任务里收 SIGTERM，宽限内
    走不到收口第一步，被 SIGKILL 截断——编排器没停成服。CLI 活路在
    terminate_run 之后补孤儿服停（此前只有死路有），serve.pid 的 vllm 不再
    在「界面显示已停、卡还占着」的形态里存活。双向对照：编排器优雅停毕
    （服已不在场）时补刀是无害空转（service_stopped 不出场）。"""
    import json as _json
    from unittest import mock

    from tuner import cli
    from tuner.resources.service import ServiceManager

    run_dir = tmp_path / "tuner-demo"
    manager = ServiceManager(run_dir)
    manager.start(
        [sys.executable, "-c", "import time; time.sleep(30)"], port=18993
    )
    try:
        coordinator = make_coordinator(tmp_path)
        try:
            # 驱动进程在场（活 holder 形态），terminate_run 注入为「已终止」
            # ——模拟 SIGKILL 截断后 CLI 从 terminate_run 返回 True 的时刻。
            with mock.patch.object(cli.process, "run_process_alive", return_value=True), \
                 mock.patch.object(cli.process, "terminate_run", return_value=True), \
                 mock.patch.object(cli.process, "read_pid", return_value=424242):
                args = argparse.Namespace(run_dir=str(run_dir), as_json=True, grace=5.0)
                rc = cli._stop(args)  # noqa: SLF001
            assert rc == 0
            payload = _json.loads(capsys.readouterr().out.strip().splitlines()[-1])
            assert payload["terminated"] is True
            assert payload["service_stopped"] is True
            assert not manager.is_running(), "截断形态下孤儿服须被 CLI 补刀停掉"
        finally:
            coordinator.close()
    finally:
        if manager.is_running():
            manager.stop()


def test_cli_stop_live_holder_graceful_stop_no_double_service_stop(tmp_path, capsys):
    """对照：编排器优雅停毕（无孤儿服在场）时，补刀是空转——as_json 出参
    不带 service_stopped（诚实：没有停任何东西），rc 仍 0。"""
    from unittest import mock

    from tuner import cli

    run_dir = tmp_path / "tuner-demo"
    coordinator = make_coordinator(tmp_path)
    try:
        with mock.patch.object(cli.process, "run_process_alive", return_value=True), \
             mock.patch.object(cli.process, "terminate_run", return_value=True), \
             mock.patch.object(cli.process, "read_pid", return_value=424242):
            args = argparse.Namespace(run_dir=str(run_dir), as_json=True, grace=5.0)
            rc = cli._stop(args)  # noqa: SLF001
        assert rc == 0
        payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
        assert payload["terminated"] is True
        assert "service_stopped" not in payload
    finally:
        coordinator.close()


def test_stop_orphan_service_covers_domain_workspace_registries(tmp_path):
    """1128 场景 1:死 holder 孤儿服停扩到域工作区注册表——域 agent 的
    vllm 记在 domains/*/c*-r*/evidence/model-service,不在 serve.pid 账上,
    只停脊柱服务等于没停 agent 的卡。双向对照:无注册表的工作区不产
    stopped 信号(空账面 no-op)。"""
    from tuner import cli

    run_dir = tmp_path / "tuner-demo"
    run_dir.mkdir(parents=True)
    ws_with = run_dir / "domains" / "kernel" / "c0-r1"
    (ws_with / "evidence" / "model-service").mkdir(parents=True)
    (ws_with / "evidence" / "model-service" / "service.json").write_text(
        json.dumps({"state": "running"}), encoding="utf-8"
    )
    ws_bare = run_dir / "domains" / "quant" / "c0-r2"
    ws_bare.mkdir(parents=True)
    ws_symlink = run_dir / "domains" / "serving" / "c0-r3"
    ws_symlink.mkdir(parents=True)

    # 域工作区用真注册表走 cleanup_workspace 的真实读账路径:
    # stopped 态注册表→记账 stopped True;无注册表→no-op;烂账→fail-soft False。
    run_dir2 = tmp_path / "tuner-demo2"
    run_dir2.mkdir(parents=True)
    (run_dir2 / "baseline").mkdir()
    ws2 = run_dir2 / "domains" / "kernel" / "c0-r1"
    (ws2 / "evidence" / "model-service").mkdir(parents=True)
    (ws2 / "evidence" / "model-service" / "service.json").write_text(
        json.dumps({"state": "stopped"}), encoding="utf-8"
    )
    assert cli._stop_orphan_service(run_dir2) is True  # noqa: SLF001

    # 无任何注册表:全 no-op → False
    run_dir3 = tmp_path / "tuner-demo3"
    run_dir3.mkdir()
    assert cli._stop_orphan_service(run_dir3) is False  # noqa: SLF001

    # running 态注册表但账面烂(停服读账炸)→ fail-soft 回 False 不抛
    run_dir4 = tmp_path / "tuner-demo4"
    (run_dir4 / "baseline").mkdir(parents=True)
    ws4 = run_dir4 / "domains" / "kernel" / "c0-r1"
    (ws4 / "evidence" / "model-service").mkdir(parents=True)
    (ws4 / "evidence" / "model-service" / "service.json").write_text(
        '{"state": "run', encoding="utf-8"
    )
    assert cli._stop_orphan_service(run_dir4) is False  # noqa: SLF001


@pytest.mark.parametrize("baseline_released", [False, True])
def test_orphan_cleanup_checks_registered_aisbench_and_domain_workspace(tmp_path, monkeypatch, baseline_released):
    from tuner import cli, kernel_stop
    from tuner.resources.service import ServiceManager

    workspace = tmp_path / "domains/kernel/c0-r1"
    workspace.mkdir(parents=True)
    calls = []

    def stop_baseline(_):
        calls.append("baseline")
        return baseline_released

    def stop_domain(path, run_root):
        assert (path, run_root) == (workspace, tmp_path)
        calls.append("domain")
        return {"stopped": True}

    monkeypatch.setattr(ServiceManager, "is_running", lambda _: False)
    monkeypatch.setattr(ServiceManager, "deployed_service", lambda _: {"service_id": "baseline"})
    monkeypatch.setattr(ServiceManager, "stop", stop_baseline)
    monkeypatch.setattr(kernel_stop, "stop_workspace_services", stop_domain)
    assert cli._stop_orphan_service(tmp_path)
    assert calls == ["baseline", "domain"]
