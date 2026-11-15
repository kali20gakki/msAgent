"""渲染层冒烟：snapshot→rich 可渲染体不炸、关键信息在场（文本级断言，
不验排版美学——那是人眼调的）。"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from rich.console import Console

from msagent.tuner_orchestrator.monitor import ProgressSnapshot, KernelFlow
from msagent.tuner_orchestrator.monitor_render import snapshot_renderable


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
        phase="E_PRIME_REPROFILE",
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


def test_impl_notice_is_a_red_flag(tmp_path: Path) -> None:
    """冻结面进场＝红色提示行（配置异常的观察位）。"""
    frame = ProgressSnapshot(
        run_dir=str(tmp_path),
        events=[
            {
                "seq": 1,
                "ts": "2026-11-14T00:00:01Z",
                "type": "kernel_impl_notice",
                "payload": {"impl": "internal"},
            }
        ],
    )
    text = _render_text(frame)
    assert "kernel_impl_notice" in text
    assert "impl=agent" in text


def test_stopped_run_shows_red_stop(tmp_path: Path) -> None:
    frame = ProgressSnapshot(
        run_dir=str(tmp_path),
        phase="CLOSE",
        stopped="stop_exhausted",
    )
    text = _render_text(frame)
    assert "stop_exhausted" in text


def test_prelude_panel_renders_baseline_and_hotspots(tmp_path: Path) -> None:
    """PRELUDE 面板卡：baseline 读数＋噪声带＋热点 Top-N 逐条在场。"""
    from msagent.tuner_orchestrator.monitor import PreludeFacts

    frame = ProgressSnapshot(
        run_dir=str(tmp_path),
        phase="PROFILE",
        prelude=PreludeFacts(
            baseline_median=79.12,
            noise_band_pct=1.3,
            hotspots=[
                {"name": "MatMulV2", "score_pct": 73.67},
                {"name": "Transpose", "score_pct": 2.55},
            ],
            hotspots_round=1,
        ),
    )
    text = _render_text(frame)
    assert "PRELUDE · baseline / profile" in text
    assert "79.12 qps" in text
    assert "±1.3%" in text
    assert "MatMulV2" in text
    assert "73.67%" in text


def test_old_arc_signals_are_dim_tagged(tmp_path: Path) -> None:
    """op_baseline_result/op_decision 渲染为「老弧信号」弱化态——新形态 run
    （impl=agent）里永不出现，不占主形态视觉权重。"""
    frame = ProgressSnapshot(
        run_dir=str(tmp_path),
        events=[
            {
                "seq": 1,
                "ts": "2026-11-14T00:00:01Z",
                "type": "op_baseline_result",
                "payload": {"op": "MatMulV2", "baseline_us": 110.7},
            }
        ],
    )
    text = _render_text(frame)
    assert "老弧信号" in text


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
    from msagent.tuner_orchestrator.monitor import RunningTask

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
    from msagent.tuner_orchestrator.monitor import TaskHistoryEntry

    frame = ProgressSnapshot(
        run_dir="/tmp/run",
        phase="E_PRIME_REPROFILE",
        events=[
            {
                "seq": 1,
                "ts": "2026-11-15T10:00:00+00:00",
                "type": "phase_decision",
                "payload": {"to": "E_PRIME_REPROFILE", "reason": "profile_ready"},
            }
        ],
        task_history=[
            TaskHistoryEntry(
                task_id="r001-service.stop-0001",
                kind="service.stop",
                phase="E_PRIME_REPROFILE",
                round_no=1,
                attempt=1,
                state="succeeded",
                finished_at="2026-11-15T10:01:30+00:00",
            ),
            TaskHistoryEntry(
                task_id="r001-domain.spawn-0001",
                kind="domain.spawn",
                phase="E_PRIME_REPROFILE",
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
