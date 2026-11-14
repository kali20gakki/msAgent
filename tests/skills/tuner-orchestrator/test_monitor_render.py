"""渲染层冒烟：snapshot→rich 可渲染体不炸、关键信息在场（文本级断言，
不验排版美学——那是人眼调的）。"""

from __future__ import annotations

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
                "payload": {"target": "BASELINE", "reason": "env_ready"},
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
