"""RunMonitor 解析/关联层的单测：合成 run 目录（真事件形态）→ snapshot 断言。

夹具纪律：事件行形态逐字对齐 store.append_event 的 jsonl 落盘面
（seq/ts/type/phase/round_no/payload）；内环产物形态对齐 kernel_agent 包
自身的落盘件（validation/selection/stop-verdict/kernel_result）。
"""

from __future__ import annotations

import json
from pathlib import Path

from msagent.tuner_orchestrator.monitor import RunMonitor


def _emit(run_dir: Path, events: list[dict], start_seq: int = 1) -> None:
    path = run_dir / "events" / "events.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for offset, event in enumerate(events):
        record = {
            "seq": start_seq + offset,
            "ts": f"2026-11-14T00:00:{offset:02d}Z",
            "type": event["type"],
            "phase": event.get("phase", ""),
            "round_no": event.get("round_no"),
            "payload": event.get("payload", {}),
        }
        lines.append(json.dumps(record, ensure_ascii=False))
    with path.open("a", encoding="utf-8") as handle:
        for line in lines:
            handle.write(line + "\n")


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def test_poll_replays_history_and_tracks_phase(tmp_path: Path) -> None:
    """历史事件一次全吸收：相位/轮号随 phase_decision 走、CLOSE 落停机。"""
    run_dir = tmp_path / "run"
    _emit(
        run_dir,
        [
            {"type": "phase_decision", "payload": {"target": "PREFLIGHT"}},
            {"type": "phase_decision", "payload": {"target": "BASELINE"}},
            {
                "type": "phase_decision",
                "payload": {"target": "CLOSE", "reason": "stop_exhausted"},
                "round_no": 2,
            },
        ],
    )
    monitor = RunMonitor(run_dir)
    frame = monitor.poll()
    assert frame.phase == "CLOSE"
    assert frame.round_no == 2
    assert frame.stopped == "stop_exhausted"
    assert len(frame.events) == 3


def test_poll_is_incremental_across_calls(tmp_path: Path) -> None:
    """游标续读：第二次 poll 只吸收新增行（末条是新事件、旧 seq 不重算相位），
    snapshot.events 是「最近 200 条」窗口语义——断言末尾推进与相位不回退。"""
    run_dir = tmp_path / "run"
    _emit(run_dir, [{"type": "phase_decision", "payload": {"target": "BASELINE"}}])
    monitor = RunMonitor(run_dir)
    first = monitor.poll()
    assert len(first.events) == 1
    assert monitor._seq_cursor == 1  # noqa: SLF001 - 游标语义即断言面
    _emit(
        run_dir,
        [{"type": "task_done", "payload": {"kind": "bench.perf"}}],
        start_seq=2,
    )
    second = monitor.poll()
    assert monitor._seq_cursor == 2  # noqa: SLF001
    assert second.events[-1]["type"] == "task_done"
    assert second.phase == "BASELINE"


def test_agent_sessions_lifecycle(tmp_path: Path) -> None:
    """agent_invoked/finished 折叠成会话行：running→finished 带 turns。"""
    run_dir = tmp_path / "run"
    _emit(
        run_dir,
        [
            {
                "type": "agent_invoked",
                "phase": "ATTRIBUTION",
                "payload": {"role": "analyst", "segment": "attribution"},
            },
            {
                "type": "agent_finished",
                "phase": "ATTRIBUTION",
                "payload": {
                    "role": "analyst",
                    "segment": "attribution",
                    "turns": 94,
                },
            },
        ],
    )
    frame = RunMonitor(run_dir).poll()
    assert len(frame.agent_sessions) == 1
    assert frame.agent_sessions[0]["role"] == "analyst"
    assert frame.agent_sessions[0]["state"] == "finished"
    assert frame.agent_sessions[0]["turns"] == 94


def test_kernel_flow_from_events_and_evidence(tmp_path: Path) -> None:
    """kernel 主秀场全链：brief 物化事件定位工作区→内环产物逐段摊开→交卷。"""
    run_dir = tmp_path / "run"
    workspace_rel = "kernel/c0-r1"
    _emit(
        run_dir,
        [
            {
                "type": "kernel_brief_materialized",
                "payload": {
                    "path": f"{workspace_rel}/kernel_brief.json",
                    "entry": "first",
                    "macro_cycle": 0,
                    "invocation_no": 1,
                },
            },
        ],
    )
    workspace = run_dir / workspace_rel
    evidence = workspace / "evidence"
    _write(workspace / "spawn.json", {"pid": 4242})
    _write(
        evidence / "tests" / "baseline" / "validation.json",
        {"label": "baseline", "ok": True, "kernel_avg_us": 78.2, "precision_pass": True},
    )
    _write(
        evidence / "tests" / "candidate-001" / "validation.json",
        {"label": "candidate-001", "ok": True, "kernel_avg_us": 61.5, "precision_pass": True},
    )
    _write(
        evidence / "tests" / "candidate-001" / "stop-verdict.json",
        {"action": "continue"},
    )
    _write(evidence / "selection.json", {"best_label": "candidate-001", "consecutive_no_gain": 0})
    _write(
        workspace / "kernel_result.json",
        {"status": "completed", "proposals": ["proposals/kernel-best.json"]},
    )

    frame = RunMonitor(run_dir).poll()
    kernel = frame.kernel
    assert kernel.brief_materialized is True
    assert kernel.invocation_no == 1
    assert kernel.spawned is True
    assert kernel.baseline_us == 78.2
    assert [c["label"] for c in kernel.candidates] == ["baseline", "candidate-001"]
    assert kernel.candidates[-1]["kernel_avg_us"] == 61.5
    assert kernel.best_label == "candidate-001"
    assert kernel.stop_action == "continue"
    assert kernel.delivered is not None
    assert kernel.delivered["status"] == "completed"

    lines = frame.key_lines()
    assert any("kernel: c0-r1" in line for line in lines)
    assert any("delivered:completed" in line for line in lines)


def test_kernel_flow_without_artifacts_is_a_waiting_state(tmp_path: Path) -> None:
    """brief 物化但内环未起：产物探测全部降级、帧不炸（等待态）。"""
    run_dir = tmp_path / "run"
    _emit(
        run_dir,
        [
            {
                "type": "kernel_brief_materialized",
                "payload": {
                    "path": "kernel/c0-r1/kernel_brief.json",
                    "macro_cycle": 0,
                    "invocation_no": 1,
                },
            },
        ],
    )
    frame = RunMonitor(run_dir).poll()
    assert frame.kernel.brief_materialized is True
    assert frame.kernel.spawned is False
    assert frame.kernel.candidates == []
    assert frame.kernel.delivered is None


def test_kernel_impl_notice_resets_the_frame(tmp_path: Path) -> None:
    """internal 冻结面进场＝清帧（新 run 误走冻结路径的观察位）。"""
    run_dir = tmp_path / "run"
    _emit(
        run_dir,
        [
            {
                "type": "kernel_brief_materialized",
                "payload": {
                    "path": "kernel/c0-r1/kernel_brief.json",
                    "invocation_no": 1,
                },
            },
            {"type": "kernel_impl_notice", "payload": {"impl": "internal"}},
        ],
    )
    frame = RunMonitor(run_dir).poll()
    assert frame.kernel.brief_materialized is False


def test_sdk_trace_tail_yields_turns_and_last_tool(tmp_path: Path) -> None:
    """SDK 会话 trace 存在性自适应：取最新 invocation 目录尾读工具序列。"""
    run_dir = tmp_path / "run"
    _emit(
        run_dir,
        [
            {
                "type": "kernel_brief_materialized",
                "payload": {
                    "path": "kernel/c0-r1/kernel_brief.json",
                    "invocation_no": 1,
                },
            },
        ],
    )
    (run_dir / "kernel" / "c0-r1").mkdir(parents=True)  # 工作区在场才进探测分支
    trace = run_dir / "agent-sdk" / "invocations" / "abc123" / "events.jsonl"
    trace.parent.mkdir(parents=True)
    trace.write_text(
        "\n".join(
            [
                json.dumps({"type": "AssistantMessage", "value": {"text": "hi"}}),
                json.dumps({"type": "tool_request", "value": {"name": "Bash", "input": {}}}),
                json.dumps({"type": "tool_request", "value": {"name": "Edit", "input": {}}}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    frame = RunMonitor(run_dir).poll()
    assert frame.kernel.turns_seen == 3
    assert frame.kernel.last_tool == "Edit"


def test_bad_lines_and_missing_files_do_not_crash(tmp_path: Path) -> None:
    """坏 JSON 行/缺文件＝跳过与降级，观察器永不因现场脏而炸。"""
    run_dir = tmp_path / "run"
    path = run_dir / "events" / "events.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text("not json\n\n", encoding="utf-8")
    frame = RunMonitor(run_dir).poll()
    assert frame.events == []

    _emit(
        run_dir,
        [
            {
                "type": "kernel_brief_materialized",
                "payload": {"path": "kernel/c9-r9/kernel_brief.json"},
            },
        ],
        start_seq=1,
    )
    frame = RunMonitor(run_dir).poll()
    assert frame.kernel.brief_materialized is True
    assert frame.kernel.candidates == []
