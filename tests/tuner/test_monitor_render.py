"""渲染层冒烟：snapshot→rich 可渲染体不炸、关键信息在场（文本级断言，
不验排版美学——那是人眼调的）。"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from rich.console import Console

from tuner.monitor import ProgressSnapshot, KernelFlow
from tuner.monitor_render import snapshot_renderable


def _render_text(frame: ProgressSnapshot) -> str:
    console = Console(record=True, width=120, force_terminal=False)
    console.print(snapshot_renderable(frame))
    return console.export_text()


def test_frame_without_kernel_renders_header_and_timeline() -> None:
    """无 kernel 帧：头部相位＋时间线，不炸不出空面板。"""
    frame = ProgressSnapshot(
        run_dir="/tmp/run",
        phase="BASELINE",
        round_no=1,
        events=[
            {
                "seq": 1,
                "ts": "2026-11-14T00:00:01Z",
                "type": "phase_decision",
                "payload": {"to": "BASELINE", "reason": "env_ready"},
            }
        ],
    )
    text = _render_text(frame)
    assert "BASELINE" in text
    assert "phase_decision → BASELINE" in text
    assert "KERNEL" not in text


def test_kernel_panel_renders_flow(tmp_path: Path) -> None:
    """kernel 主秀场：五段（brief/spawn/baseline/candidates/selection/stop/
    交卷）逐环节在场。"""
    frame = ProgressSnapshot(
        run_dir=str(tmp_path),
        phase="DOMAIN_KERNEL",
        kernel=KernelFlow(
            workspace="kernel/c0-r1",
            invocation_no=1,
            macro_cycle=0,
            brief_materialized=True,
            spawned=True,
            baseline_us=78.2,
            candidates=[
                {"label": "baseline", "ok": True, "kernel_avg_us": 78.2, "precision_pass": True},
                {"label": "candidate-001", "ok": True, "kernel_avg_us": 61.5, "precision_pass": True},
            ],
            best_label="candidate-001",
            consecutive_no_gain=0,
            stop_action="continue",
            turns_seen=23,
            last_tool="Bash",
            delivered={"status": "completed", "status_detail": "done"},
        ),
    )
    text = _render_text(frame)
    assert "KERNEL agent · c0-r1" in text
    assert "brief ✓" in text
    assert "78.2" in text
    assert "candidate-001" in text
    assert "best=candidate-001" in text
    assert "continue" in text
    assert "23 turns" in text
    assert "delivered: completed" in text


def test_stopped_run_shows_red_stop(tmp_path: Path) -> None:
    frame = ProgressSnapshot(
        run_dir=str(tmp_path),
        phase="CLOSE",
        stopped="stop_exhausted",
    )
    text = _render_text(frame)
    assert "stop_exhausted" in text


def test_timeline_carries_the_stop_detail_folded(tmp_path: Path) -> None:
    """停泊文案进时间线：run_stopped 此前只渲染 reason，detail 被丢掉——而
    detail 正是人接手时要的那段（算子 agent 中断的人话块）。多行块逐行折成
    单行截断保版面（一行一条事件是时间线的形态），全文在 status 与事件件里。
    """
    detail = """算子优化 agent 第 2 次尝试中断：角色进程抛异常
已完成到第 3 轮（该轮代码与证据在检查点里）
工作区（证据与现场）：/data1/xm/run/kernel/c0-r1"""
    frame = ProgressSnapshot(
        run_dir=str(tmp_path),
        phase="E_PRIME_REPROFILE",
        stopped="blocked",
        events=[
            {
                "seq": 7,
                "ts": "2026-11-18T09:30:00Z",
                "type": "run_stopped",
                "payload": {"reason": "blocked", "detail": detail},
            }
        ],
    )
    text = _render_text(frame)
    assert "run_stopped: blocked" in text
    assert "第 2 次尝试中断" in text
    assert "已完成到第 3 轮" in text
    assert " / 已完成到第 3 轮" in text, "多行 detail 须折成单行（版面按一行一条事件算）"


def test_kernel_panel_shows_attempt_checkpoint_and_interruption(tmp_path: Path) -> None:
    """③监控面的渲染半边：第几次发车、检查点发布到第几轮、上次怎么死的。

    盯守面看到这三行才分得出「又重发了一次」与「从第 N 轮续上了」；中断行
    带续跑接点，人不必回头算 N+1。
    """
    frame = ProgressSnapshot(
        run_dir=str(tmp_path),
        phase="E_PRIME_REPROFILE",
        kernel=KernelFlow(
            workspace="kernel/c0-r1",
            invocation_no=1,
            brief_materialized=True,
            spawned=True,
            spawn_attempt=2,
            published_round=3,
            interrupted={
                "reason": "interrupted",
                "message": "kernel stopped by tuner stop",
                "last_completed_round": 3,
                "stop_source": "tuner stop",
            },
        ),
    )
    text = _render_text(frame)
    assert "第 2 次发车" in text
    assert "第 3 轮" in text
    assert "interrupted" in text and "tuner stop" in text
    assert "续跑接第 4 轮" in text


def test_timeline_renders_kernel_attempt_events(tmp_path: Path) -> None:
    """③事件面的渲染半边：中断与续跑在时间线上分得开，且各带点名字段。"""
    frame = ProgressSnapshot(
        run_dir=str(tmp_path),
        phase="E_PRIME_REPROFILE",
        events=[
            {
                "seq": 3,
                "ts": "2026-11-18T09:00:00Z",
                "type": "kernel_attempt_interrupted",
                "payload": {
                    "spawn_attempt": 1,
                    "reason": "oom",
                    "last_completed_round": 2,
                    "human_required": "检查点读不出——续跑的依据已坏",
                },
            },
            {
                "seq": 4,
                "ts": "2026-11-18T09:01:00Z",
                "type": "kernel_attempt_resumed",
                "payload": {"spawn_attempt": 2, "resumed_from_round": 2, "pid": 4242},
            },
        ],
    )
    text = _render_text(frame)
    assert "kernel_attempt_interrupted: oom (attempt 1)" in text
    assert "已完成第 2 轮" in text
    assert "需人工" in text
    assert "kernel_attempt_resumed: attempt 2 · 接第 3 轮" in text


def test_prelude_panel_renders_baseline(tmp_path: Path) -> None:
    """PRELUDE 面板显示基线读数和噪声带。"""
    from tuner.monitor import PreludeFacts

    frame = ProgressSnapshot(
        run_dir=str(tmp_path),
        phase="BASELINE",
        prelude=PreludeFacts(baseline_median=79.12, noise_band_pct=1.3),
    )
    text = _render_text(frame)
    assert "PRELUDE · baseline" in text
    assert "baseline / profile" not in text
    assert "79.12 qps" in text
    assert "±1.3%" in text


def test_timeline_shows_gate_miss_when_no_detail_text() -> None:
    """recollect 类自环（无 detail 文案）：timeline 补渲 gate_results 里没过
    的门名——填补"只知道在重采、不知道卡在哪个门"的信息空洞。"""
    frame = ProgressSnapshot(
        run_dir="/tmp/run",
        events=[
            {
                "seq": 1,
                "ts": "2026-11-14T00:00:01Z",
                "type": "phase_decision",
                "payload": {
                    "to": "PROFILE",
                    "reason": "recollect",
                    "gate_results": {"PR-1": True, "PR-2": False, "PR-3": False},
                },
            }
        ],
    )
    text = _render_text(frame)
    assert "recollect" in text
    assert "gate miss: PR-2, PR-3" in text


def test_timeline_shows_detail_text_when_present() -> None:
    """BLOCKED 类决策：detail 人读诊断文案优先于 gate_results 摘要展示
    （detail 本就是给人看的句子，不需要再摘 gate 名）。"""
    frame = ProgressSnapshot(
        run_dir="/tmp/run",
        events=[
            {
                "seq": 1,
                "ts": "2026-11-14T00:00:01Z",
                "type": "phase_decision",
                "payload": {
                    "to": "BLOCKED",
                    "reason": "blocked_env",
                    "gate_results": {"PF-6": False},
                    "detail": "环境预检未通过：PF-6",
                },
            }
        ],
    )
    text = _render_text(frame)
    assert "环境预检未通过：PF-6" in text
    assert "gate miss" not in text


def test_running_tasks_panel_renders_kind_and_elapsed(tmp_path: Path) -> None:
    """运行中任务卡：DB 直读的任务行渲染出种类/attempt/耗时——填补长阶段
    事件流静默窗的可见度缺口。"""
    from tuner.monitor import RunningTask

    started = (datetime.now(timezone.utc) - timedelta(minutes=14, seconds=32)).isoformat()
    frame = ProgressSnapshot(
        run_dir=str(tmp_path),
        phase="BASELINE",
        running_tasks=[
            RunningTask(
                task_id="r001-bench.perf-0001",
                kind="bench.perf",
                phase="BASELINE",
                round_no=1,
                attempt=2,
                started_at=started,
            )
        ],
    )
    text = _render_text(frame)
    assert "running now" in text
    assert "bench.perf" in text
    assert "attempt 2" in text
    assert "14m" in text


def test_timeline_shows_a_finished_task_that_running_now_already_dropped() -> None:
    """用户真机实锤：running now 绿框能看到进展，task 一终结那一行就消失，
    timeline 却看不到它——任务级起止没有里程碑事件，task_history 补的就是
    这段空窗。排序贴时间：事件与任务历史按时间戳合并渲染，不是两段互不
    相关的列表。"""
    from tuner.monitor import TaskHistoryEntry

    frame = ProgressSnapshot(
        run_dir="/tmp/run",
        phase="DOMAIN_KERNEL",
        events=[
            {
                "seq": 1,
                "ts": "2026-11-15T10:00:00+00:00",
                "type": "phase_decision",
                "payload": {"to": "DOMAIN_KERNEL", "reason": "profile_ready"},
            }
        ],
        task_history=[
            TaskHistoryEntry(
                task_id="r001-service.stop-0001",
                kind="service.stop",
                phase="DOMAIN_KERNEL",
                round_no=1,
                attempt=1,
                state="succeeded",
                finished_at="2026-11-15T10:01:30+00:00",
            ),
            TaskHistoryEntry(
                task_id="r001-domain.spawn-0001",
                kind="domain.spawn",
                phase="DOMAIN_KERNEL",
                round_no=1,
                attempt=1,
                state="failed",
                error="端口 8008 被其他进程占用",
                finished_at="2026-11-15T10:02:15+00:00",
            ),
        ],
    )
    text = _render_text(frame)
    assert "task ✓ service.stop" in text
    assert "task ✗ domain.spawn" in text
    assert "端口 8008 被其他进程占用" in text
    # 时间线顺序＝合并后按时间戳排（phase_decision 10:00 在最前，
    # service.stop 10:01 居中，domain.spawn 10:02 在最后）
    assert text.find("phase_decision") < text.find("service.stop") < text.find(
        "domain.spawn"
    )


def _overloaded_frame() -> ProgressSnapshot:
    """各面板都塞满的帧（真机 KERNEL 迭代中期的形态）。"""
    from tuner.monitor import (
        PreludeFacts,
        RunningTask,
        TaskHistoryEntry,
    )

    return ProgressSnapshot(
        run_dir="/data1/xm/orch-smoke/tuner-Qwen2.5-Coder-0.5B-20261115121710",
        phase="DOMAIN_KERNEL",
        round_no=1,
        running_tasks=[
            RunningTask(
                kind="domain.collect",
                attempt=1,
                started_at="2026-11-15T10:00:00+00:00",
            )
        ],
        prelude=PreludeFacts(
            baseline_median=260.5,
            noise_band_pct=3.33,
        ),
        kernel=KernelFlow(
            workspace="kernel/c0-r1",
            invocation_no=1,
            baseline_us=110.7,
            candidates=[
                {
                    "label": f"candidate-{i}",
                    "ok": True,
                    "kernel_avg_us": 90.0,
                    "precision_pass": True,
                }
                for i in range(4)
            ],
            best_label="candidate-3",
            consecutive_no_gain=1,
            stop_action="continue",
            turns_seen=42,
            last_tool="Bash",
            recent_activity=[
                f'tool_use Bash {{"command": "a long command number {i} with args"}}'
                for i in range(20)
            ],
            delivered={"status": "partial", "status_detail": "best so far"},
        ),
        events=[
            {
                "seq": i,
                "ts": f"2026-11-15T10:{i:02d}:00+00:00",
                "type": "phase_decision",
                "payload": {
                    "to": "PROFILE",
                    "reason": "recollect",
                    "gate_results": {"PR-2": False, "PR-3": False},
                },
            }
            for i in range(12)
        ],
        task_history=[
            TaskHistoryEntry(
                kind=f"task.kind.{i}",
                state="failed",
                error="a fairly long failure reason explaining what went wrong",
                finished_at=f"2026-11-15T11:{i:02d}:00+00:00",
                attempt=1,
            )
            for i in range(8)
        ],
    )


def test_overloaded_frame_fits_the_terminal_height() -> None:
    """满载帧压进终端高度——不靠 rich 的 vertical_overflow 裁。

    真机实锤：90×40 窗口抓屏正好 40 行、末行是 `...`，往下滚什么都没有
    （Live 原地重绘，被裁的内容根本没写出来）。验证窗的真实窗口就是 90×40。
    """
    frame = _overloaded_frame()
    for width, height in ((90, 40), (90, 30), (120, 50), (100, 60)):
        console = Console(
            width=width,
            height=height,
            force_terminal=True,
            legacy_windows=False,
            color_system=None,
            record=True,
        )
        console.print(snapshot_renderable(frame, console=console))
        rendered = len(console.export_text().rstrip("\n").splitlines())
        assert rendered <= height, f"{width}x{height} 渲染 {rendered} 行仍溢出"


def test_overloaded_frame_keeps_the_timeline_and_reports_what_it_dropped() -> None:
    """压帧时时间线优先保留（看全貌主要靠它），略去的条数显式可见——
    只给一个省略号等于让人对着翻不动的屏幕猜还有多少。"""
    console = Console(
        width=90,
        height=40,
        force_terminal=True,
        legacy_windows=False,
        color_system=None,
        record=True,
    )
    console.print(snapshot_renderable(_overloaded_frame(), console=console))
    text = console.export_text()
    assert "timeline" in text
    assert "更早" in text  # 略去提示在场（不是静默裁掉）
    # 时间线仍有真实条目（没被压成空壳）
    assert "task" in text or "phase_decision" in text


def test_light_frame_is_not_cropped_and_shows_no_false_hint() -> None:
    """轻载帧不该被过度裁、也不该出现"还有更多"的假提示。"""
    frame = ProgressSnapshot(
        run_dir="/tmp/run",
        phase="BASELINE",
        round_no=1,
        events=[
            {
                "seq": 1,
                "ts": "2026-11-15T10:00:00+00:00",
                "type": "phase_decision",
                "payload": {"to": "BASELINE", "reason": "env_ready"},
            }
        ],
    )
    console = Console(
        width=90,
        height=40,
        force_terminal=True,
        legacy_windows=False,
        color_system=None,
        record=True,
    )
    console.print(snapshot_renderable(frame, console=console))
    text = console.export_text()
    assert "phase_decision → BASELINE" in text
    assert "更早" not in text
    assert "还有" not in text


def test_fitted_frame_leaves_headroom_below_terminal_height() -> None:
    """压帧必须**严格低于**终端高度，不能压到"正好等于"。

    rich 的 LiveRender 只在严格高于终端高度时才裁
    （``if height > options.size.height``）——压到正好等于它不裁、整帧写满
    全屏，此时任何一次光标换行都让终端滚一行，上面的面板被顶出屏幕、只剩
    最后一段（时间线）留着闪，且**不会有省略号**（rich 认为没超）。真机
    实锤就是这个形态。
    """
    frame = _overloaded_frame()
    for height in (28, 30, 35, 40, 50, 60):
        console = Console(
            width=90,
            height=height,
            force_terminal=True,
            legacy_windows=False,
            color_system=None,
            record=True,
        )
        console.print(snapshot_renderable(frame, console=console))
        rendered = len(console.export_text().rstrip("\n").splitlines())
        assert rendered < height, (
            f"终端 {height} 行渲染了 {rendered} 行——压到等高会触发 Live 滚动"
        )


def test_sdk_session_row_shows_completed_over_budget() -> None:
    """轮次进度＝已完成/预算（用户直裁的显示形态）：分母在场时 `42/250`，
    brief 缺席（老 run/未物化）退回裸计数——分母不在时别假装进度条。"""
    kernel = KernelFlow(
        workspace="kernel/c0-r1",
        invocation_no=1,
        brief_materialized=True,
        spawned=True,
        turns_seen=42,
        last_tool="Bash",
        max_turns=250,
    )
    text = _render_text(ProgressSnapshot(run_dir="/tmp/run", kernel=kernel))
    assert "42/250 turns" in text
    assert "last tool: Bash" in text

    bare = KernelFlow(
        workspace="kernel/c0-r1",
        invocation_no=1,
        turns_seen=42,
        last_tool="Bash",
    )
    text = _render_text(ProgressSnapshot(run_dir="/tmp/run", kernel=bare))
    assert "42 turns" in text
    assert "42/" not in text


def test_agent_answers_render_full_text_and_literal_markup() -> None:
    answer = "The detailed answer " * 25 + "[bold]literal[/bold] END"
    text = _render_text(ProgressSnapshot(kernel=KernelFlow(recent_output=[
        {"role": "kernel:abc", "text": answer}])))
    assert "Agent output" in text
    assert "kernel:abc" in text
    assert "[bold]literal[/bold] END" in text
    assert text.count("detailed") == 25 and text.count("answer") == 25


def test_live_frame_fits_with_roles_and_long_agent_output() -> None:
    frame = _overloaded_frame()
    frame.kernel.sdk_roles = [
        {"role": "kernel", "invocation_id": "root", "status": "running"},
        {"role": "reviewer", "invocation_id": "child", "status": "completed",
         "parent_invocation_id": "root"},
    ]
    frame.kernel.recent_output = [
        {"role": "reviewer:child", "text": "Long answer with literal [bold] text. " * 200 + "END"}
    ]
    for width, height in ((90, 35), (90, 40), (120, 50), (100, 60)):
        console = Console(width=width, height=height, record=True, color_system=None)
        console.print(snapshot_renderable(frame, console=console))
        text = console.export_text()
        assert len(text.rstrip("\n").splitlines()) < height
        assert "Agent output" in text and "timeline" in text
        assert "reviewer:child" in text
        assert "省略" in text and "END" in text
