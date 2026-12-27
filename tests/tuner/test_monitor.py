"""RunMonitor 解析/关联层的单测：合成 run 目录（真事件形态）→ snapshot 断言。

夹具纪律：事件行形态逐字对齐 store.append_event 的 jsonl 落盘面
（seq/ts/type/phase/round_no/payload）；内环产物形态对齐 kernel_agent 包
自身的落盘件（validation/selection/stop-verdict/kernel_result）。
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from tuner.monitor import RunMonitor
from tuner.state.store import StateStore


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
            {"type": "phase_decision", "payload": {"to": "PREFLIGHT"}},
            {"type": "phase_decision", "payload": {"to": "BASELINE"}},
            {
                "type": "phase_decision",
                "payload": {"to": "CLOSE", "reason": "stop_exhausted"},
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


def test_run_unblocked_clears_the_stopped_marker(tmp_path: Path) -> None:
    """blocked 是停泊而非终局：run_unblocked 到场清空 stopped，续观已重跑的
    run（B25 真机实锤的另一半——不清空会让 observe-only 续跑后仍显示
    卡在 blocked）。同一 monitor 实例跨两次 poll，贴着真实 follow 循环的
    增量读取形态。"""
    run_dir = tmp_path / "run"
    _emit(
        run_dir,
        [
            {"type": "run_stopped", "payload": {"reason": "blocked"}},
        ],
    )
    monitor = RunMonitor(run_dir)
    blocked_frame = monitor.poll()
    assert blocked_frame.stopped == "blocked"

    _emit(
        run_dir,
        [{"type": "run_unblocked", "payload": {}}],
        start_seq=2,
    )
    frame = monitor.poll()
    assert frame.stopped == ""


def test_poll_is_incremental_across_calls(tmp_path: Path) -> None:
    """游标续读：第二次 poll 只吸收新增行（末条是新事件、旧 seq 不重算相位），
    snapshot.events 是「最近 200 条」窗口语义——断言末尾推进与相位不回退。"""
    run_dir = tmp_path / "run"
    _emit(run_dir, [{"type": "phase_decision", "payload": {"to": "BASELINE"}}])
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
                # 真实落盘形（claude_agent_sdk.AssistantMessage 的 asdict()）：
                # 顶层无 text 键，内容在 content 块列——旧夹具喂的顶层 text
                # 是合成形态，真机永不出现（夹具盲区同族）
                json.dumps(
                    {
                        "type": "AssistantMessage",
                        "value": {"content": [{"text": "looking at the profile"}]},
                    }
                ),
                json.dumps({"type": "tool_request", "value": {"name": "Bash", "input": {}}}),
                json.dumps({"type": "tool_request", "value": {"name": "Edit", "input": {}}}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    frame = RunMonitor(run_dir).poll()
    # 轮次只数消息族：tool_request 是 PreToolUse 钩子（每个工具调用一条），
    # 把它也计进轮次＝每次工具调用虚报一轮（此前断言 3 就是在钉这个虚报——
    # 同一次调用的 AssistantMessage 已经计过了）
    assert frame.kernel.turns_seen == 1
    # last_tool 仍从 tool_request 的 value.name 取（它是最后动过的工具名，
    # 与"算不算一轮"是两件事）
    assert frame.kernel.last_tool == "Edit"


def test_sdk_trace_expands_tool_use_and_text_blocks_into_activity(
    tmp_path: Path,
) -> None:
    """AssistantMessage 的 content 块（ToolUseBlock/TextBlock）逐块展开进
    recent_activity——这是"agent 内部每一步"真正的落点，不是顶层 text 键
    （真实 asdict() 形态经 claude_agent_sdk 构造件核对，非手猜）。"""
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
    (run_dir / "kernel" / "c0-r1").mkdir(parents=True)
    trace = run_dir / "agent-sdk" / "invocations" / "abc123" / "events.jsonl"
    trace.parent.mkdir(parents=True)
    trace.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "type": "AssistantMessage",
                        "value": {
                            "content": [
                                {"text": "running msopprof on the candidate"},
                                {
                                    "id": "t1",
                                    "name": "Bash",
                                    "input": {"command": "msopprof --op MatMulV2"},
                                },
                            ]
                        },
                    }
                ),
                json.dumps(
                    {
                        "type": "UserMessage",
                        "value": {
                            "content": [
                                {
                                    "tool_use_id": "t1",
                                    "content": "latency=12.3us",
                                    "is_error": False,
                                }
                            ]
                        },
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    frame = RunMonitor(run_dir).poll()
    activity = frame.kernel.recent_activity
    assert any("running msopprof" in line for line in activity)
    assert any("tool_use Bash" in line and "msopprof" in line for line in activity)
    assert any("tool_result ok" in line and "latency=12.3us" in line for line in activity)
    assert frame.kernel.last_tool == "Bash"


def test_same_tool_call_logged_twice_renders_once(tmp_path: Path) -> None:
    """同一次工具调用在 events.jsonl 里出现两遍（PreToolUse 钩子发
    tool_request ＋ AssistantMessage 的 ToolUseBlock），活动feed 只渲染一遍
    ——真机实锤：验证窗抓屏里连续两行完全相同，是双源重复渲染不是 agent
    真调了两次。工具调用单源＝ToolUseBlock。"""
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
    (run_dir / "kernel" / "c0-r1").mkdir(parents=True)
    trace = run_dir / "agent-sdk" / "invocations" / "abc123" / "events.jsonl"
    trace.parent.mkdir(parents=True)
    call_input = {"command": "msopprof --op MatMulV2"}
    trace.write_text(
        "\n".join(
            [
                # 真机顺序：模型先发 AssistantMessage（含 ToolUseBlock），
                # 工具执行前 PreToolUse 钩子再发一条同内容的 tool_request
                json.dumps(
                    {
                        "type": "AssistantMessage",
                        "value": {
                            "content": [
                                {"id": "t1", "name": "Bash", "input": call_input}
                            ]
                        },
                    }
                ),
                json.dumps(
                    {"type": "tool_request", "value": {"name": "Bash", "input": call_input}}
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    frame = RunMonitor(run_dir).poll()
    tool_lines = [
        line for line in frame.kernel.recent_activity if line.startswith("tool_use ")
    ]
    assert len(tool_lines) == 1, tool_lines
    assert "msopprof --op MatMulV2" in tool_lines[0]
    # last_tool 仍认得这次调用（两源都带工具名，取名不受单源化影响）
    assert frame.kernel.last_tool == "Bash"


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


def test_prelude_reads_baseline_without_legacy_hotspots(tmp_path: Path) -> None:
    """基线读数进入监控帧，退役的中性热点文件不参与展示。"""
    run_dir = tmp_path / "run"
    _write(
        run_dir / "baseline" / "e2e" / "perf_summary.json",
        {"throughput_median": 79.12, "noise_band_pct": 1.3},
    )
    _write(
        run_dir / "round-1" / "hotspots_neutral.json",
        {"hotspots": [{"name": "MatMulV2", "score_pct": 73.67}]},
    )
    frame = RunMonitor(run_dir).poll()
    assert frame.prelude.baseline_median == 79.12
    assert frame.prelude.noise_band_pct == 1.3
    lines = frame.key_lines()
    assert any("baseline: 79.12" in line for line in lines)
    assert not any("MatMulV2" in line for line in lines)


def test_prelude_absent_artifacts_stay_empty(tmp_path: Path) -> None:
    """没有基线读数时监控帧仍可生成。"""
    run_dir = tmp_path / "run"
    frame = RunMonitor(run_dir).poll()
    assert frame.prelude.baseline_median is None


def test_running_tasks_reads_the_live_db_row(tmp_path: Path) -> None:
    """只读 tap coordinator.db：running 态任务行在场即进帧（填补长阶段
    事件流静默窗——写者连接保持打开，验证 WAL 并发读不冲突）。"""
    run_dir = tmp_path / "run"
    (run_dir / "state").mkdir(parents=True)
    (run_dir / "events").mkdir(parents=True)
    store = StateStore(run_dir, run_dir.name)
    store.create_run(model="demo")
    task_id = "r001-bench.perf-0001"
    store.insert_task(
        {
            "task_id": task_id,
            "kind": "bench.perf",
            "phase": "BASELINE",
            "round_no": 1,
            "state": "queued",
            "idempotency_key": task_id,
            "params": {},
        }
    )
    started = datetime.now(timezone.utc).isoformat()
    store.update_task(task_id, state="running", started_at=started)

    frame = RunMonitor(run_dir).poll()
    assert len(frame.running_tasks) == 1
    row = frame.running_tasks[0]
    assert row.kind == "bench.perf"
    assert row.phase == "BASELINE"
    assert row.round_no == 1
    assert row.attempt == 1
    assert row.started_at == started
    assert any("running: bench.perf" in line for line in frame.key_lines())


def test_running_tasks_excludes_non_running_rows(tmp_path: Path) -> None:
    """负腿：succeeded 行不进 running_tasks（词表只认 state='running'）。"""
    run_dir = tmp_path / "run"
    (run_dir / "state").mkdir(parents=True)
    (run_dir / "events").mkdir(parents=True)
    store = StateStore(run_dir, run_dir.name)
    store.create_run(model="demo")
    task_id = "r001-bench.perf-0001"
    store.insert_task(
        {
            "task_id": task_id,
            "kind": "bench.perf",
            "phase": "BASELINE",
            "round_no": 1,
            "state": "queued",
            "idempotency_key": task_id,
            "params": {},
        }
    )
    store.update_task(task_id, state="succeeded", finished_at=_now_iso())

    frame = RunMonitor(run_dir).poll()
    assert frame.running_tasks == []


def test_running_tasks_absent_db_stays_empty(tmp_path: Path) -> None:
    """库缺席（PRELUDE 之前，coordinator.db 还没建出来）：降级空列表不炸。"""
    run_dir = tmp_path / "run"
    frame = RunMonitor(run_dir).poll()
    assert frame.running_tasks == []


def test_task_history_reads_recently_finished_rows(tmp_path: Path) -> None:
    """任务终结没有里程碑事件——running now 消失的那一刻，task_history 是
    timeline 唯一能补上"刚跑完的是什么、结果如何"的来源（B 真机实锤：
    用户反馈 running now 能看到进展、timeline 却看不到）。"""
    run_dir = tmp_path / "run"
    (run_dir / "state").mkdir(parents=True)
    (run_dir / "events").mkdir(parents=True)
    store = StateStore(run_dir, run_dir.name)
    store.create_run(model="demo")
    task_id = "r001-service.stop-0001"
    store.insert_task(
        {
            "task_id": task_id,
            "kind": "service.stop",
            "phase": "DOMAIN_KERNEL",
            "round_no": 1,
            "state": "queued",
            "idempotency_key": task_id,
            "params": {},
        }
    )
    finished = _now_iso()
    store.update_task(task_id, state="succeeded", finished_at=finished)

    frame = RunMonitor(run_dir).poll()
    assert len(frame.task_history) == 1
    entry = frame.task_history[0]
    assert entry.kind == "service.stop"
    assert entry.state == "succeeded"
    assert entry.finished_at == finished
    assert any("done[ok]: service.stop" in line for line in frame.key_lines())


def test_task_history_includes_failed_rows_with_error(tmp_path: Path) -> None:
    """负腿交付：failed 行也进场、带 error 原文（排障不用猜）。"""
    run_dir = tmp_path / "run"
    (run_dir / "state").mkdir(parents=True)
    (run_dir / "events").mkdir(parents=True)
    store = StateStore(run_dir, run_dir.name)
    store.create_run(model="demo")
    task_id = "r001-domain.spawn-0001"
    store.insert_task(
        {
            "task_id": task_id,
            "kind": "domain.spawn",
            "phase": "DOMAIN_KERNEL",
            "round_no": 1,
            "state": "queued",
            "idempotency_key": task_id,
            "params": {},
        }
    )
    store.update_task(
        task_id,
        state="failed",
        error="端口 8008 被其他进程占用",
        finished_at=_now_iso(),
    )

    frame = RunMonitor(run_dir).poll()
    assert len(frame.task_history) == 1
    assert frame.task_history[0].state == "failed"
    assert frame.task_history[0].error == "端口 8008 被其他进程占用"


def test_task_history_excludes_running_rows(tmp_path: Path) -> None:
    """负腿：running 态不进 task_history（词表只认 succeeded/failed——
    与 running_tasks 的词表互斥，两边不重叠不漏项）。"""
    run_dir = tmp_path / "run"
    (run_dir / "state").mkdir(parents=True)
    (run_dir / "events").mkdir(parents=True)
    store = StateStore(run_dir, run_dir.name)
    store.create_run(model="demo")
    task_id = "r001-bench.perf-0001"
    store.insert_task(
        {
            "task_id": task_id,
            "kind": "bench.perf",
            "phase": "BASELINE",
            "round_no": 1,
            "state": "queued",
            "idempotency_key": task_id,
            "params": {},
        }
    )
    store.update_task(task_id, state="running", started_at=_now_iso())

    frame = RunMonitor(run_dir).poll()
    assert frame.task_history == []
    assert len(frame.running_tasks) == 1


def test_task_history_absent_db_stays_empty(tmp_path: Path) -> None:
    """库缺席：降级空列表不炸（与 running_tasks 同降级纪律）。"""
    run_dir = tmp_path / "run"
    frame = RunMonitor(run_dir).poll()
    assert frame.task_history == []


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _trace_with_messages(run_dir: Path, count: int) -> Path:
    """出：写好 count 条 AssistantMessage 的 trace 文件路径。"""
    trace = run_dir / "agent-sdk" / "invocations" / "abc123" / "events.jsonl"
    trace.parent.mkdir(parents=True, exist_ok=True)
    with trace.open("a", encoding="utf-8") as handle:
        for index in range(count):
            handle.write(
                json.dumps(
                    {
                        "type": "AssistantMessage",
                        "value": {"content": [{"text": f"step {index}"}]},
                    }
                )
                + "\n"
            )
    return trace


def _kernel_monitor_with_workspace(run_dir: Path) -> RunMonitor:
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
    (run_dir / "kernel" / "c0-r1").mkdir(parents=True, exist_ok=True)
    return RunMonitor(run_dir)


def test_turns_grow_monotonically_under_stderr_flood(tmp_path: Path) -> None:
    """轮次必须随时间增加、不得倒退。

    真机实锤：agent 跑重工具阶段时 stderr 逐行落 trace（每条一条事件），
    旧实现只数末尾 500 行——洪峰把旧 AssistantMessage 挤出显示窗，面板上
    的轮次**持续变小**。trace 只追加不重写，全文件计数必然单调。
    """
    run_dir = tmp_path / "run"
    monitor = _kernel_monitor_with_workspace(run_dir)
    trace = _trace_with_messages(run_dir, 3)
    first = monitor.poll()
    assert first.kernel.turns_seen == 3

    # 洪峰：800 条 stderr 事件挤爆任何 500 行窗口，然后再来 2 条新消息
    with trace.open("a", encoding="utf-8") as handle:
        for index in range(800):
            handle.write(
                json.dumps({"type": "stderr", "value": f"noise line {index}"}) + "\n"
            )
    _trace_with_messages(run_dir, 0)  # 追加路径同文件，写出 2 条新 AssistantMessage
    with trace.open("a", encoding="utf-8") as handle:
        for index in range(2):
            handle.write(
                json.dumps(
                    {
                        "type": "AssistantMessage",
                        "value": {"content": [{"text": f"late {index}"}]},
                    }
                )
                + "\n"
            )
    second = monitor.poll()
    assert second.kernel.turns_seen == 5  # 3 → 5，绝不倒退


def test_turns_count_only_assistant_messages(tmp_path: Path) -> None:
    """一轮＝一次完整的"想-输出"循环＝恰一条 AssistantMessage。

    UserMessage（工具结果回喂）/ SystemMessage（初始化）不是新轮——数进去
    会把轮次虚报约一倍（此前数全部消息族就是这个问题）。
    """
    run_dir = tmp_path / "run"
    monitor = _kernel_monitor_with_workspace(run_dir)
    trace = run_dir / "agent-sdk" / "invocations" / "abc123" / "events.jsonl"
    trace.parent.mkdir(parents=True, exist_ok=True)
    trace.write_text(
        "\n".join(
            [
                json.dumps({"type": "SystemMessage", "value": {"subtype": "init"}}),
                json.dumps(
                    {"type": "AssistantMessage", "value": {"content": [{"text": "go"}]}}
                ),
                json.dumps(
                    {
                        "type": "UserMessage",
                        "value": {
                            "content": [
                                {"tool_use_id": "t1", "content": "ok", "is_error": False}
                            ]
                        },
                    }
                ),
                json.dumps({"type": "ResultMessage", "value": {"result": "done"}}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    frame = monitor.poll()
    assert frame.kernel.turns_seen == 1


def test_kernel_budget_read_from_the_brief(tmp_path: Path) -> None:
    """分母＝brief 的 process.budget.max_turns（轮次进度条的两半之一）。"""
    run_dir = tmp_path / "run"
    monitor = _kernel_monitor_with_workspace(run_dir)
    (run_dir / "kernel" / "c0-r1" / "kernel_brief.json").write_text(
        json.dumps({"process": {"budget": {"max_turns": 250}}}), encoding="utf-8"
    )
    _trace_with_messages(run_dir, 2)
    frame = monitor.poll()
    assert frame.kernel.max_turns == 250
    assert frame.kernel.turns_seen == 2


def test_turns_reset_when_a_new_invocation_takes_over(tmp_path: Path) -> None:
    """换新调起（新 trace 目录）轮次归零——预算本就按调起重置，这是合法
    归零不是倒退；面板标题（c0-rN）让归零可读。"""
    run_dir = tmp_path / "run"
    monitor = _kernel_monitor_with_workspace(run_dir)
    first_dir = run_dir / "agent-sdk" / "invocations" / "aaa-first"
    (first_dir / "events.jsonl").parent.mkdir(parents=True, exist_ok=True)
    (first_dir / "events.jsonl").write_text(
        json.dumps({"type": "AssistantMessage", "value": {"content": [{"text": "1"}]}})
        + "\n"
        * 1,
        encoding="utf-8",
    )
    assert monitor.poll().kernel.turns_seen == 1
    with (first_dir / "events.jsonl").open("a", encoding="utf-8") as handle:
        for index in range(4):
            handle.write(
                json.dumps(
                    {
                        "type": "AssistantMessage",
                        "value": {"content": [{"text": f"m{index}"}]},
                    }
                )
                + "\n"
            )
    assert monitor.poll().kernel.turns_seen == 5

    # 新调起：后建的目录 mtime 更新，接管显示
    second_dir = run_dir / "agent-sdk" / "invocations" / "zzz-second"
    (second_dir / "events.jsonl").parent.mkdir(parents=True, exist_ok=True)
    (second_dir / "events.jsonl").write_text(
        json.dumps(
            {"type": "AssistantMessage", "value": {"content": [{"text": "new"}]}}
        )
        + "\n",
        encoding="utf-8",
    )
    # Windows can assign both files the same mtime in a fast test.
    import os
    stamp = (first_dir / "events.jsonl").stat().st_mtime_ns + 1_000_000_000
    os.utime(second_dir / "events.jsonl", ns=(stamp, stamp))
    assert monitor.poll().kernel.turns_seen == 1


def test_sdk_role_tree_merges_hooks_answers_and_partial_lines(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    workspace = run_dir / "kernel/c0-r1"
    _emit(run_dir, [{"type": "kernel_brief_materialized", "payload": {
        "path": str(workspace / "kernel_brief.json"), "invocation_no": 1}}])
    root = workspace / "role-run/agent-sdk/invocations"

    def invocation(identifier, parent, role, events):
        folder = root / identifier
        _write(folder / "input.json", {"invocation_id": identifier,
               "parent_invocation_id": parent, "role_id": role})
        (folder / "events.jsonl").write_text(
            "".join(json.dumps(event) + "\n" for event in events), encoding="utf-8")
        return folder

    main = invocation("main", None, "kernel", [
        {"time": "2026-11-15T00:00:01Z", "type": "tool_request",
         "value": {"name": "Agent", "tool_use_id": "t1", "input": {}}},
        {"time": "2026-11-15T00:00:01Z", "type": "AssistantMessage",
         "value": {"content": [{"id": "t1", "name": "Agent", "input": {}}]}},
        {"time": "2026-11-15T00:00:02Z", "type": "AssistantMessage",
         "value": {"parent_tool_use_id": "t1", "content": [{"text": "mirrored"}]}},
    ])
    answer = "Full answer " * 40 + "[literal] END"
    child = invocation("child", "main", "reviewer", [
        {"time": "2026-11-15T00:00:02Z", "type": "tool_request",
         "value": {"name": "get_fixture", "tool_use_id": "t2", "input": {}}},
        {"time": "2026-11-15T00:00:03Z", "type": "native_subagent_stop",
         "value": {"last_assistant_message": json.dumps({"text": answer})}},
    ])
    _write(main / "result.json", {"status": "completed", "text": "main final"})
    _write(child / "result.json", {"status": "completed", "text": answer})
    monitor = RunMonitor(run_dir)
    frame = monitor.poll()
    assert len(frame.kernel.sdk_roles) == 2
    assert frame.kernel.turns_seen == 1  # Mirrored child messages do not consume root turns.
    assert all(role["status"] == "completed" for role in frame.kernel.sdk_roles)
    assert sum("tool_use Agent" in line for line in frame.kernel.recent_activity) == 1
    assert any("[reviewer:child] tool_use get_fixture" in line
               for line in frame.kernel.recent_activity)
    assert [entry["text"] for entry in frame.kernel.recent_output].count(answer) == 1
    assert not any("mirrored" in line for line in frame.kernel.recent_activity)
    assert frame.kernel.recent_output[-1]["text"] == "main final"
    trace = child / "events.jsonl"
    partial = json.dumps({"type": "tool_request", "value": {"name": "late", "input": {}}})
    with trace.open("a", encoding="utf-8") as handle:
        handle.write(partial)
    assert monitor.poll().kernel.last_tool == "get_fixture"
    with trace.open("a", encoding="utf-8") as handle:
        handle.write("\n")
    assert any("tool_use late" in line for line in monitor.poll().kernel.recent_activity)


def test_sdk_trace_keeps_legacy_messages_with_input_metadata(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    workspace = run_dir / "kernel/c0-r1"
    _emit(run_dir, [{"type": "kernel_brief_materialized", "payload": {
        "path": str(workspace / "kernel_brief.json")}}])
    workspace.mkdir(parents=True)
    folder = run_dir / "agent-sdk/invocations/old"
    _write(folder / "input.json", {"role_id": "kernel", "invocation_id": "old"})
    (folder / "events.jsonl").write_text(json.dumps({"type": "AssistantMessage",
        "value": {"content": [{"id": "t1", "name": "Bash", "input": {}}]}})
        + "\n", encoding="utf-8")
    assert RunMonitor(run_dir).poll().kernel.last_tool == "Bash"


def test_sdk_retry_selects_latest_root_not_latest_child_update(tmp_path: Path) -> None:
    import os

    run_dir = tmp_path / "run"
    workspace = run_dir / "kernel/c0-r1"
    _emit(run_dir, [{"type": "kernel_brief_materialized", "payload": {
        "path": str(workspace / "kernel_brief.json")}}])

    def call(directory, identifier, parent, stamp):
        folder = workspace / directory / "agent-sdk/invocations" / identifier
        _write(folder / "input.json", {"invocation_id": identifier,
               "role_id": identifier, "parent_invocation_id": parent})
        os.utime(folder / "input.json", (stamp, stamp))
        (folder / "events.jsonl").write_text("{}\n", encoding="utf-8")
        return folder

    call("role-run", "old", None, 100)
    call("role-run", "old-child", "old", 500)
    call("role-run-attempt-2", "retry", None, 200)
    call("role-run-attempt-2", "retry-child", "retry", 201)
    malformed = workspace / "role-run-attempt-3/agent-sdk/invocations/bad"
    _write(malformed / "input.json", ["incomplete metadata"])
    (malformed / "events.jsonl").write_text("not json\n", encoding="utf-8")
    os.utime(malformed / "input.json", (1, 1))
    frame = RunMonitor(run_dir).poll()
    assert {role["role"] for role in frame.kernel.sdk_roles} == {"retry", "retry-child"}


def test_kernel_attempt_facts_enter_the_frame(tmp_path: Path) -> None:
    """③监控面：尝试号／已发布轮次／上次中断三件盘上事实进帧。

    此前面板一件都不认——看一次重发与看一次续跑长得一模一样，中断理由只能
    翻 DB。检查点只取 round（校验归 kernel 包）；``kernel_exit.json`` 判
    succeeded 时不算中断（对照半边）。
    """
    run_dir = tmp_path / "run"
    workspace_rel = "kernel/c0-r1"
    _emit(
        run_dir,
        [
            {
                "type": "kernel_brief_materialized",
                "payload": {
                    "path": f"{workspace_rel}/kernel_brief.json",
                    "macro_cycle": 0,
                    "invocation_no": 1,
                },
            },
        ],
    )
    workspace = run_dir / workspace_rel
    _write(workspace / "spawn.json", {"pid": 4242, "spawn_attempt": 2})
    _write(workspace / "states" / "r03_verify.json",
           {"meta": {"state": "verify", "round": 3, "status": "committed"}})
    _write(
        workspace / "kernel_exit.json",
        {
            "state": "failed",
            "reason": "interrupted",
            "message": "kernel stopped by tuner stop",
            "last_completed_round": 3,
            "stop_source": "tuner stop",
        },
    )
    frame = RunMonitor(run_dir).poll()
    assert frame.kernel.spawn_attempt == 2
    assert frame.kernel.published_round == 3
    assert frame.kernel.interrupted == {
        "reason": "interrupted",
        "message": "kernel stopped by tuner stop",
        "last_completed_round": 3,
        "stop_source": "tuner stop",
    }

    _write(workspace / "kernel_exit.json", {"state": "succeeded", "reason": None})
    assert RunMonitor(run_dir).poll().kernel.interrupted is None


def test_kernel_monitor_hides_legacy_max_turns_with_budget_control(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    monitor = _kernel_monitor_with_workspace(run_dir)
    workspace = run_dir / "domains" / "kernel" / "c0-r1"
    workspace.mkdir(parents=True, exist_ok=True)
    (workspace / "kernel_brief.json").write_text(
        json.dumps({"process": {"budget": {"max_turns": 250}, "budget_control": {}}}),
        encoding="utf-8",
    )
    monitor._kernel.max_turns = 250
    monitor._read_kernel_budget(workspace)
    assert monitor._kernel.max_turns is None


def test_token_usage_lines_when_ledger_present(tmp_path: Path) -> None:
    """token 账面在场:key_lines/渲染源给出预算行;缺账零打扰(老 run 同形)。"""
    from tuner import token_budget, token_meter

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    token_budget.ensure(run_dir, {"token_budget": {"total_tokens": 10_000}}, {})
    trace = run_dir / token_meter.INVOCATIONS / "d1" / "events.jsonl"
    trace.parent.mkdir(parents=True)
    row = {"time": "t", "type": "AssistantMessage",
           "value": {"session_id": "s1", "message_id": "m1",
                     "usage": {"input_tokens": 1234}, "content": [{"type": "text", "text": "hi"}]}}
    trace.write_text(json.dumps(row) + "\n", encoding="utf-8")
    token_meter.finalize(run_dir, now=1000)

    monitor = RunMonitor(run_dir)
    frame = monitor.poll()
    assert frame.token_usage is not None
    lines = frame.key_lines()
    assert any("Token 预算" in line and "12%" in line for line in lines)
    # 口径标注只留账面 JSON 的 accounting_scope,不上界面文字
    assert all("按估算口径" not in line for line in lines)
    assert frame.token_usage["accounting_scope"] == "output_estimated"

    from tuner.token_meter import display_lines

    token_lines = display_lines(frame.token_usage)
    assert token_lines and all(line in lines for line in token_lines)


def test_token_usage_absent_keeps_frame_shape(tmp_path: Path) -> None:
    """无账面(未跑 agent/老 run):token_usage=None,key_lines 不多一行。"""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    monitor = RunMonitor(run_dir)
    frame = monitor.poll()
    assert frame.token_usage is None
    assert not any("Token" in line for line in frame.key_lines())
