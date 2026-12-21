"""The whole bridge over one fixture: a run, its agents, their work, its end."""

from __future__ import annotations

import io
import json
import os
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest

from bridge.discovery import project_dir_from_cwd, transcript_paths
from bridge.protocol import Emitter
from bridge.watcher import Watcher
from conftest import FIXTURE_RUN

ROOT_ID = "25a0da5bfb7b46eb9ab6f25b56393b84"
NESTED_REVIEWER = "f4ccc86e6606434ab2f5125f78a18f40"
FINAL_REVIEWER = "4e2656286dfb4082be34bc205140f8e6"


def _replay(run_dir: Path = FIXTURE_RUN) -> list[dict]:
    buffer = io.StringIO()
    watcher = Watcher(run_dir, Emitter(buffer), fresh=True, poll_seconds=0.01, transcript_grace=0.0)

    assert watcher.run() == 0

    return [json.loads(line) for line in buffer.getvalue().splitlines() if line.strip()]


def _of(rows: list[dict], *kinds: str) -> list[dict]:
    return [row for row in rows if row["kind"] in kinds]


def test_a_recorded_run_streams_from_its_start_to_its_end() -> None:
    rows = _replay()
    kinds = [row["kind"] for row in rows]

    assert kinds[0] == "run_started"
    assert kinds[-1] == "run_completed"
    assert "agent_discovered" in kinds


def test_the_five_invocations_arrive_with_their_parents() -> None:
    discovered = _of(_replay(), "agent_discovered")

    assert len(discovered) == 5
    by_id = {row["invocationId"]: row for row in discovered}

    assert by_id[ROOT_ID]["parentInvocationId"] is None
    assert by_id[ROOT_ID]["role"] == "test-main"
    assert by_id[NESTED_REVIEWER]["parentInvocationId"] != by_id[FINAL_REVIEWER]["parentInvocationId"]


def test_every_agent_says_which_stream_it_is_read_from() -> None:
    sources = {row["invocationId"]: row["source"] for row in _of(_replay(), "agent_source")}

    assert set(sources) == {row["invocationId"] for row in _of(_replay(), "agent_discovered")}
    assert set(sources.values()) == {"claude-transcript"}, "the fixture ships the native transcripts"


def test_an_agent_tool_call_is_one_started_and_one_finished() -> None:
    rows = _replay()
    started = {row["toolUseId"] for row in _of(rows, "tool_started")}
    finished = {row["toolUseId"] for row in _of(rows, "tool_finished")}

    assert started
    assert started == finished


def test_the_finished_agents_carry_their_final_words() -> None:
    completed = _of(_replay(), "agent_completed")

    assert len(completed) == 5
    assert all(row["status"] == "completed" for row in completed)
    assert all(row["finalText"] for row in completed)


def test_the_final_report_is_named_when_the_run_closes() -> None:
    rows = _replay()
    completed = _of(rows, "run_completed")[0]

    assert completed["reportPath"] is not None
    assert completed["reportPath"].endswith("final_report.md")


def test_the_run_state_counts_what_the_control_plane_said() -> None:
    states = _of(_replay(), "run_state")
    last = states[-1]

    assert last["phase"] == "CLOSE"
    assert last["stopped"] == "closed"
    assert last["done"]["succeeded"] == 4
    assert last["running"] == []


def test_a_transcript_that_lands_late_takes_over_from_the_trace(tmp_path: Path, monkeypatch) -> None:
    """The trace is redacted event log; the transcript is the run's own account.

    A subagent's transcript is written a moment after its invocation starts, and
    the pane used to keep the trace it had already chosen -- which is why an MCP
    answer arrived as one long redacted line instead of the rows it holds. A
    transcript that appears later is read from its first byte, and the pane is
    told to drop what the trace had said.
    """
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude-home"))
    cwd = tmp_path / "run" / "kernel" / "c0-r1" / "tuner-test" / "workspace"
    cwd.mkdir(parents=True)

    transcript = transcript_paths(project_dir_from_cwd(str(cwd)), "s1")
    _invocation_dir(
        tmp_path / "run",
        records=[
            {"type": "SystemMessage", "value": {"subtype": "init", "data": {"cwd": str(cwd)}}},
            {"type": "AssistantMessage", "value": {"content": [{"text": "from the trace"}]}},
        ],
    )

    buffer = io.StringIO()
    watcher = Watcher(tmp_path / "run", Emitter(buffer), fresh=True, poll_seconds=0.01, transcript_grace=0.0)
    watcher.emitter.emit("run_started")
    watcher._poll()

    assert _of(_rows(buffer), "agent_source")[0]["source"] == "msagent-trace"
    assert [row["text"] for row in _of(_rows(buffer), "agent_text")] == ["from the trace"]

    transcript.parent.mkdir(parents=True, exist_ok=True)
    transcript.write_text(
        json.dumps({"type": "assistant", "message": {"content": [{"type": "text", "text": "from the transcript"}]}}) + "\n"
    )
    watcher._poll()

    rows = _rows(buffer)
    replayed = rows[rows.index(_of(rows, "agent_reset")[0]) :]

    assert [row["kind"] for row in replayed][:3] == ["agent_reset", "agent_source", "agent_text"]
    assert replayed[1]["source"] == "claude-transcript"
    assert replayed[2]["text"] == "from the transcript", "the transcript is read from its first byte"


def test_a_run_without_transcripts_falls_back_to_the_trace_and_says_so(tmp_path: Path) -> None:
    directory = tmp_path / "agent-sdk" / "invocations" / "h1"
    directory.mkdir(parents=True)
    (directory / "input.json").write_text(
        json.dumps({"invocation_id": "i1", "role_id": "test-analyst", "parent_invocation_id": None})
    )
    (directory / "events.jsonl").write_text(
        json.dumps({"type": "AssistantMessage", "value": {"content": [{"text": "reading the hotspot"}]}}) + "\n"
    )

    buffer = io.StringIO()
    watcher = Watcher(tmp_path, Emitter(buffer), fresh=True, poll_seconds=0.01, transcript_grace=0.0)
    watcher.emitter.emit("run_started")
    watcher._poll()
    rows = [json.loads(line) for line in buffer.getvalue().splitlines() if line.strip()]

    assert _of(rows, "agent_source")[0]["source"] == "msagent-trace"
    assert _of(rows, "agent_text")[0]["text"] == "reading the hotspot"


def _write_reaped_stage(run_dir: Path, *, status: str, summary: str) -> None:
    """The run root's state.json, kernel-shaped account: the kernel stage's
    own status and summary is the fact a pane closes on."""
    (run_dir / "state.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "current_stage": "DOMAIN_HYPERPARAM",
                "status": "running",
                "updated_at": "2026-11-18T11:00:00+00:00",
                "stages": [
                    {
                        "id": "DOMAIN_KERNEL",
                        "status": status,
                        "visit": 1,
                        "started_at": None,
                        "finished_at": None,
                        "reason": None,
                        "summary": summary or None,
                        "metrics": None,
                        "steps": [],
                        "outputs": [],
                    },
                    {
                        "id": "DOMAIN_HYPERPARAM",
                        "status": "running",
                        "visit": 1,
                        "started_at": None,
                        "finished_at": None,
                        "reason": None,
                        "summary": None,
                        "metrics": None,
                        "steps": [],
                        "outputs": [],
                    },
                ],
            }
        )
    )


def _reaped_kernel(run_dir: Path, *, status: str, summary: str) -> None:
    """An invocation the reaper closed before the SDK wrote its result file."""
    directory = run_dir / "agent-sdk" / "invocations" / "h1"
    directory.mkdir(parents=True)
    (directory / "input.json").write_text(
        json.dumps({"invocation_id": "i1", "role_id": "kernel", "parent_invocation_id": None})
    )
    (directory / "events.jsonl").write_text(
        json.dumps({"type": "AssistantMessage", "value": {"content": [{"text": "the proposal is in"}]}}) + "\n"
    )
    _write_reaped_stage(run_dir, status=status, summary=summary)


def test_an_agent_the_reaper_closed_is_completed_by_the_runs_own_account(tmp_path: Path) -> None:
    """The reaper that collects a domain round kills the agent's process in the
    moment between its delivery and the SDK's closing write: the invocation
    directory then never holds a result.json, and a pane that waits on that
    file alone shows a finished agent as working forever. The run's own
    progress file is the other fact: the kernel step finished, and its summary
    is the closing account the result file would have carried."""
    _reaped_kernel(
        tmp_path,
        status="done",
        summary="agent completed · 提案 1 支 · 声明增量 +79.64% · （c0-r1）",
    )

    buffer = io.StringIO()
    watcher = Watcher(tmp_path, Emitter(buffer), fresh=True, poll_seconds=0.01, transcript_grace=0.0)
    watcher.emitter.emit("run_started")
    watcher._poll()

    completed = _of(_rows(buffer), "agent_completed")
    assert completed, "the account closes the agent the result file never did"
    assert completed[0]["finalText"] == "agent completed · 提案 1 支 · 声明增量 +79.64% · （c0-r1）"

    watcher._poll()
    assert len(_of(_rows(buffer), "agent_completed")) == 1, "the verdict is said once"


def test_a_step_still_running_closes_no_agent_and_a_failed_verdict_is_said_as_failed(tmp_path: Path) -> None:
    _reaped_kernel(tmp_path, status="running", summary="")

    buffer = io.StringIO()
    watcher = Watcher(tmp_path, Emitter(buffer), fresh=True, poll_seconds=0.01, transcript_grace=0.0)
    watcher.emitter.emit("run_started")
    watcher._poll()

    assert _of(_rows(buffer), "agent_completed") == [], "a step the run re-entered re-opens, and its earlier agent is not closed by it"

    _write_reaped_stage(tmp_path, status="done", summary="agent failed · 交卷未成 · （c0-r1）")
    watcher._poll()

    failed = _of(_rows(buffer), "agent_failed")
    assert failed, "the summary's own first word is the outcome"
    assert failed[0]["error"] == "agent failed · 交卷未成 · （c0-r1）"


def test_an_attach_reads_no_history_and_reports_the_state_it_found(tmp_path: Path) -> None:
    (tmp_path / "events").mkdir()
    (tmp_path / "events" / "events.jsonl").write_text(
        json.dumps({"seq": 1, "type": "phase_decision", "phase": "KERNEL", "round_no": 2, "payload": {"to": "KERNEL"}})
        + "\n"
        + json.dumps({"seq": 2, "type": "run_stopped", "payload": {"reason": "closed"}})
        + "\n"
    )

    buffer = io.StringIO()
    watcher = Watcher(tmp_path, Emitter(buffer), fresh=False, poll_seconds=0.01, transcript_grace=0.0)
    watcher.run()
    rows = [json.loads(line) for line in buffer.getvalue().splitlines() if line.strip()]

    assert _of(rows, "run_phase") == [], "a history is not replayed into a pane that just opened"
    assert _of(rows, "run_state")[0]["phase"] == "KERNEL"
    assert _of(rows, "run_completed"), "a run attached to after it closed ends the watch at once"


def test_an_attach_to_a_running_run_still_reads_the_agents_it_missed(tmp_path: Path) -> None:
    """挂到一个仍在跑的 run：任务流水不重放，但 agent 的会话史照读。
    """
    run = tmp_path / "run"
    shutil.copytree(FIXTURE_RUN, run)
    events = run / "events" / "events.jsonl"
    # A live run has neither reached CLOSE nor recorded a stop.
    kept = [
        line
        for line in events.read_text(encoding="utf-8").splitlines()
        if line.strip() and '"run_stopped"' not in line and '"phase": "CLOSE"' not in line
    ]
    events.write_text("\n".join(kept) + "\n", encoding="utf-8")

    buffer = io.StringIO()
    watcher = Watcher(run, Emitter(buffer), fresh=False, poll_seconds=0.01, transcript_grace=0.0)
    watcher._poll()

    rows = [json.loads(line) for line in buffer.getvalue().splitlines() if line.strip()]

    assert _of(rows, "agent_text"), "a late pane still reads what the agents said"
    assert _of(rows, "tool_started"), "and the tools they ran"
    assert _of(rows, "run_phase") == [], "the run's own task lines are still not replayed"


def test_attaching_to_a_run_that_already_stopped_reads_its_whole_history() -> None:
    buffer = io.StringIO()
    watcher = Watcher(FIXTURE_RUN, Emitter(buffer), fresh=False, poll_seconds=0.01, transcript_grace=0.0)

    assert watcher.run() == 0

    rows = [json.loads(line) for line in buffer.getvalue().splitlines() if line.strip()]

    assert _of(rows, "agent_discovered"), "the agents are there"
    assert _of(rows, "agent_text"), "a finished run is read from its first byte, not its last"
    assert _of(rows, "tool_started")


def test_a_broken_line_does_not_end_the_watch(tmp_path: Path) -> None:
    (tmp_path / "events").mkdir()
    path = tmp_path / "events" / "events.jsonl"
    path.write_text(
        '{"seq": 1, "type": "phase_decision", "phase": "INIT", "payload": {"to": "INIT"}}\n'
        "not json at all\n"
        '{"seq": 3, "type": "run_stopped", "payload": {"reason": "closed"}}\n'
    )

    buffer = io.StringIO()
    watcher = Watcher(tmp_path, Emitter(buffer), fresh=True, poll_seconds=0.01, transcript_grace=0.0)
    watcher.run()
    rows = [json.loads(line) for line in buffer.getvalue().splitlines() if line.strip()]

    assert _of(rows, "bridge_warning")
    assert _of(rows, "run_completed")[0]["reason"] == "closed"


def test_a_blocked_run_is_not_an_end(tmp_path: Path) -> None:
    (tmp_path / "events").mkdir()
    (tmp_path / "events" / "events.jsonl").write_text(
        json.dumps({"seq": 1, "type": "run_stopped", "payload": {"reason": "blocked"}}) + "\n"
    )

    buffer = io.StringIO()
    watcher = Watcher(tmp_path, Emitter(buffer), fresh=True, poll_seconds=0.01, transcript_grace=0.0)
    watcher.emitter.emit("run_started")
    watcher._poll()

    rows = [json.loads(line) for line in buffer.getvalue().splitlines() if line.strip()]

    assert _of(rows, "run_stopped")[0]["reason"] == "blocked"
    assert _of(rows, "run_completed") == [], "a blocked run can be resumed: the watch stays"


def test_a_run_that_exits_without_saying_so_ends_the_watch(tmp_path: Path) -> None:
    (tmp_path / "events").mkdir()
    (tmp_path / "events" / "events.jsonl").write_text(
        json.dumps({"seq": 1, "type": "run_format_migrated", "payload": {"to_version": 4}}) + "\n"
    )

    buffer = io.StringIO()
    watcher = Watcher(tmp_path, Emitter(buffer), fresh=True, poll_seconds=0.01, transcript_grace=0.0)
    asked: list[int] = []

    def is_gone() -> str:
        asked.append(1)

        # A run is only called gone once its log has stopped changing.
        return "" if len(asked) < 2 else "exited"

    assert watcher.run(on_idle=is_gone) == 0

    rows = [json.loads(line) for line in buffer.getvalue().splitlines() if line.strip()]

    assert _of(rows, "run_completed")[0]["reason"] == "exited"
    assert len(asked) >= 2


def test_the_started_process_exit_preserves_its_reported_blocker(tmp_path: Path) -> None:
    (tmp_path / "events").mkdir()
    (tmp_path / "events" / "events.jsonl").write_text(
        _phase(1, "PREFLIGHT", 1) + "\n"
        + json.dumps({"seq": 2, "type": "run_stopped", "payload": {"reason": "blocked"}}) + "\n"
    )
    buffer = io.StringIO()
    watcher = Watcher(tmp_path, Emitter(buffer), fresh=True, poll_seconds=0.01)

    assert watcher.run(on_idle=lambda: "exited") == 0

    assert _of(_rows(buffer), "run_state")[-1]["stopped"] == "blocked"
    assert _of(_rows(buffer), "run_completed")[-1]["reason"] == "blocked"


def test_a_running_task_is_said_again_on_a_heartbeat(tmp_path: Path) -> None:
    """A long task writes nothing between its start and its end.

    The pane times a running task by the clock each burst refreshes; with no
    rows and no heartbeat that clock would freeze at the last event, and the
    row would sit still for as long as the task runs. While anything runs, the
    unchanged state is said again on a slow beat -- and once nothing does, the
    beats stop with it.
    """
    (tmp_path / "events").mkdir()
    path = tmp_path / "events" / "events.jsonl"
    path.write_text(
        json.dumps(
            {"seq": 1, "type": "phase_decision", "phase": "BASELINE", "round_no": 1, "payload": {"to": "BASELINE", "reason": "env_ready"}}
        )
        + "\n"
        + json.dumps(
            {
                "seq": 2,
                "type": "task_submitted",
                "phase": "BASELINE",
                "round_no": 1,
                "payload": {"task_id": "r001-bench.golden-0006", "kind": "bench.golden", "origin": "coordinator"},
            }
        )
        + "\n"
    )

    now = [0.0]
    buffer = io.StringIO()
    watcher = Watcher(tmp_path, Emitter(buffer), fresh=True, poll_seconds=0.01, transcript_grace=0.0, clock=lambda: now[0])
    watcher.emitter.emit("run_started")
    watcher._poll()

    assert len(_of(_rows(buffer), "run_state")) == 1

    now[0] += 2.0
    watcher._poll()

    states = _of(_rows(buffer), "run_state")

    assert len(states) == 2, "nothing changed, and the state was said again anyway"
    assert states[-1]["running"] == [{"taskId": "r001-bench.golden-0006", "taskKind": "bench.golden"}]

    now[0] += 1.0
    watcher._poll()

    assert len(_of(_rows(buffer), "run_state")) == 2, "a beat is a beat: a poll inside the window says nothing"

    with path.open("a") as log:
        log.write(
            json.dumps(
                {
                    "seq": 3,
                    "type": "task_done",
                    "phase": "BASELINE",
                    "round_no": 1,
                    "payload": {
                        "task_id": "r001-bench.golden-0006",
                        "kind": "bench.golden",
                        "status": "succeeded",
                        "elapsed_sec": 12.0,
                    },
                }
            )
            + "\n"
        )

    now[0] += 10.0
    watcher._poll()
    watcher._poll()

    assert len(_of(_rows(buffer), "run_state")) == 3, "the finish is news; with nothing running, no beat follows it"


def _invocation_dir(run_dir: Path, *, session_id: str = "s1", records: list[dict] | None = None) -> Path:
    directory = run_dir / "agent-sdk" / "invocations" / "h1"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "input.json").write_text(
        json.dumps({"invocation_id": "i1", "role_id": "test-main", "parent_invocation_id": None})
    )
    (directory / "session.json").write_text(json.dumps({"backend_session_id": session_id}))
    (directory / "events.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in records or [])
    )

    return directory


def _rows(buffer: io.StringIO) -> list[dict]:
    return [json.loads(line) for line in buffer.getvalue().splitlines() if line.strip()]


def test_a_redacted_trace_path_still_finds_the_transcript_by_the_runs_own_name(tmp_path: Path, monkeypatch) -> None:
    """The trace is redacted heuristics going back: `…-2[REDACTED]26…` is no path.

    A run recorded before that was fixed names a project directory that never
    existed, and the pane stayed on the trace -- the redacted account -- for every
    agent. The run's own name is in the project directory it files, so the directory
    is found without the trace having to spell it.
    """
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude-home"))
    run_dir = tmp_path / "artifacts" / "plugin-runs" / "tuner-tuner-test-20261117-161250"
    run_dir.mkdir(parents=True)

    project = (
        tmp_path / "claude-home" / "projects" / f"-tmp-artifacts-plugin-runs-{run_dir.name}-kernel-c0-r1-tuner-test-workspace"
    )
    (project / "s1" / "subagents").mkdir(parents=True)
    (project / "s1.jsonl").write_text(
        json.dumps({"type": "assistant", "message": {"content": [{"type": "text", "text": "from the transcript"}]}}) + "\n"
    )
    (project / "s1" / "subagents" / "agent-abc123.jsonl").write_text(
        json.dumps(
            {
                "type": "user",
                "message": {"role": "user", "content": "You are `test-analyst` in a synthetic tuner test."},
            }
        )
        + "\n"
    )

    directory = _invocation_dir(
        run_dir,
        session_id="s[REDACTED]",
        records=[
            {
                "type": "native_subagent_start",
                "value": {
                    "session_id": "s[REDACTED]",
                    "transcript_path": str(project) + "/s[REDACTED].jsonl",
                    "cwd": "/nowhere/with/[REDACTED]",
                },
            }
        ],
    )

    buffer = io.StringIO()
    watcher = Watcher(run_dir, Emitter(buffer), fresh=True, poll_seconds=0.01, transcript_grace=0.0)
    watcher.emitter.emit("run_started")
    watcher._poll()

    assert _of(_rows(buffer), "agent_source")[0]["source"] == "claude-transcript"
    assert [row["text"] for row in _of(_rows(buffer), "agent_text")] == ["from the transcript"]
    assert directory.exists()


def test_a_subagent_transcript_is_matched_by_the_role_its_prompt_opens_with(tmp_path: Path, monkeypatch) -> None:
    """Two children of one role must not be given one account, or each other's."""
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude-home"))
    run_dir = tmp_path / "artifacts" / "plugin-runs" / "tuner-tuner-test-20261117-161251"
    run_dir.mkdir(parents=True)

    project = (
        tmp_path / "claude-home" / "projects" / f"-tmp-artifacts-plugin-runs-{run_dir.name}-kernel-c0-r1-tuner-test-workspace"
    )
    (project / "s1" / "subagents").mkdir(parents=True)
    (project / "s1.jsonl").write_text("")

    children = {"agent-a1.jsonl": "test-reviewer", "agent-a2.jsonl": "test-reviewer"}

    # Anonymous reviewers are claimed in transcript mtime order.
    for mtime, (name, role) in enumerate(children.items(), start=1_700_000_000):
        transcript = project / "s1" / "subagents" / name
        transcript.write_text(
            json.dumps({"type": "user", "message": {"role": "user", "content": f"You are `{role}` here."}}) + "\n"
        )
        os.utime(transcript, (mtime, mtime))

    (project / "s1" / "subagents" / "agent-b1.jsonl").write_text(
        json.dumps({"type": "user", "message": {"role": "user", "content": "You are `test-analyst` here."}}) + "\n"
    )

    buffer = io.StringIO()
    watcher = Watcher(run_dir, Emitter(buffer), fresh=True, poll_seconds=0.01, transcript_grace=0.0)
    watcher.emitter.emit("run_started")
    watcher._poll()

    from bridge.discovery import Invocation

    def invocation(role: str, invocation_id: str) -> Invocation:
        return Invocation(
            invocation_id=invocation_id,
            parent_invocation_id="parent",
            role=role,
            trace_dir=run_dir,
            session_id=None,
            agent_id=None,
            status=None,
            final_text="",
            error=None,
            data={},
        )

    watcher._learn_run_project()
    # Two invocations of one role: the claim is the watch's own bookkeeping now,
    # so the second reviewer gets the second account without anyone adding it.
    first = watcher._transcript_path(invocation("test-reviewer", "rev-1"))
    second = watcher._transcript_path(invocation("test-reviewer", "rev-2"))
    analyst = watcher._transcript_path(invocation("test-analyst", "ana-1"))

    assert first != second, "two reviewers are two accounts"
    assert first.name == "agent-a1.jsonl" and second.name == "agent-a2.jsonl"
    assert analyst.name == "agent-b1.jsonl"


def test_a_respawned_slot_reads_its_own_transcript_not_the_newest_file(tmp_path: Path, monkeypatch) -> None:
    """The run redacts every digit; the skeletons still tell the attempts apart.

    A slot whose delivery was refused is re-spawned as a second SDK session in the
    same project directory. Both session ids arrive digit-redacted in the run's
    own files, and the first attempt's file is the one a late poll would call the
    newest (it is touched again when the second session starts) -- matching by the
    skeleton of each invocation's own id is what keeps the second attempt from
    reading the first one's conversation, and the first's subagent is found the
    same way.
    """
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude-home"))
    run_dir = tmp_path / "artifacts" / "plugin-runs" / "tuner-Qwen3-0-6B-20261120-122212"
    run_dir.mkdir(parents=True)

    project = (
        tmp_path / "claude-home" / "projects"
        / "-tmp-artifacts-plugin-runs-tuner-Qwen3-0-6B-20261120-122212-kernel-c0-r1"
    )
    (project / "5c5b40f4-c1a1-4a29-afd7-86741732d77e" / "subagents").mkdir(parents=True)
    (project / "5c5b40f4-c1a1-4a29-afd7-86741732d77e.jsonl").write_text("")
    (project / "f7fa402e-0dbb-4e6f-81a2-b8c735aa2014.jsonl").write_text("")
    (project / "5c5b40f4-c1a1-4a29-afd7-86741732d77e" / "subagents" / "agent-a8f8df55f71576f25.jsonl").write_text("")

    # The first attempt's file is the newer by mtime -- the situation a
    # newest-file answer gets backwards.
    now = time.time()
    os.utime(project / "5c5b40f4-c1a1-4a29-afd7-86741732d77e.jsonl", (now, now))
    os.utime(project / "f7fa402e-0dbb-4e6f-81a2-b8c735aa2014.jsonl", (now - 60, now - 60))

    buffer = io.StringIO()
    watcher = Watcher(run_dir, Emitter(buffer), fresh=True, poll_seconds=0.01, transcript_grace=0.0)
    watcher._learn_run_project()

    from bridge.discovery import Invocation

    def invocation(invocation_id: str, role: str, session_id: str, agent_id: str | None, parent: str | None) -> Invocation:
        return Invocation(
            invocation_id=invocation_id,
            parent_invocation_id=parent,
            role=role,
            trace_dir=run_dir,
            session_id=session_id,
            agent_id=agent_id,
            status=None,
            final_text="",
            error=None,
            data={},
        )

    first = watcher._transcript_path(invocation(
        "inv-1", "kernel", "5c5b4[REDACTED]f4-c[REDACTED]a[REDACTED]-4a29-afd7-8674[REDACTED]732d77e", None, None
    ))
    second = watcher._transcript_path(invocation(
        "inv-2", "kernel", "f7fa4[REDACTED]2e-[REDACTED]dbb-4e6f-8[REDACTED]a2-b8c735aa2[REDACTED][REDACTED]4", None, None
    ))
    child = watcher._transcript_path(invocation(
        "inv-3", "profile-agent", "5c5b4[REDACTED]f4-c[REDACTED]a[REDACTED]-4a29-afd7-8674[REDACTED]732d77e",
        "a8f8df55f7[REDACTED]576f25", "inv-1",
    ))

    assert first is not None and first.name == "5c5b40f4-c1a1-4a29-afd7-86741732d77e.jsonl"
    assert second is not None and second.name == "f7fa402e-0dbb-4e6f-81a2-b8c735aa2014.jsonl"
    assert first != second, "a re-spawned attempt is its own conversation"
    assert child is not None and child.name == "agent-a8f8df55f71576f25.jsonl"
    """The root makes its first tool call long after it starts: it is still native.

    Its trace names no ``transcript_path`` until that first tool result lands, so
    waiting for one demoted the root to the trace for the rest of the run. The
    session's own ``init`` record names the cwd before any model turn, and that is
    what this reads.
    """
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude-home"))
    cwd = tmp_path / "run" / "kernel" / "c0-r1" / "tuner-test" / "workspace"
    cwd.mkdir(parents=True)

    project = project_dir_from_cwd(str(cwd))
    transcript = transcript_paths(project, "s1")
    transcript.parent.mkdir(parents=True)
    transcript.write_text(json.dumps({"type": "assistant", "message": {"content": []}}) + "\n")

    _invocation_dir(
        tmp_path / "run",
        records=[{"type": "SystemMessage", "value": {"subtype": "init", "data": {"cwd": str(cwd)}}}],
    )

    buffer = io.StringIO()
    watcher = Watcher(tmp_path / "run", Emitter(buffer), fresh=True, poll_seconds=0.01, transcript_grace=0.0)
    watcher.emitter.emit("run_started")
    watcher._poll()

    assert _of(_rows(buffer), "agent_source")[0]["source"] == "claude-transcript"


def test_a_cwd_that_names_no_existing_project_falls_back_to_the_trace(tmp_path: Path, monkeypatch) -> None:
    """The encoding is used to find a directory, never to claim one."""
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude-home"))

    _invocation_dir(
        tmp_path / "run",
        records=[{"type": "SystemMessage", "value": {"subtype": "init", "data": {"cwd": str(tmp_path / "nowhere")}}}],
    )

    buffer = io.StringIO()
    watcher = Watcher(tmp_path / "run", Emitter(buffer), fresh=True, poll_seconds=0.01, transcript_grace=0.0)
    watcher.emitter.emit("run_started")
    watcher._poll()

    assert _of(_rows(buffer), "agent_source")[0]["source"] == "msagent-trace"


def test_a_cwd_that_arrives_after_discovery_is_still_read(tmp_path: Path, monkeypatch) -> None:
    """The invocation directory exists a moment before the session writes its init.

    Two project directories whose names both contain the run's name are no answer
    for the run's single sticky directory -- and until the session names its cwd
    or its transcript lands, none of them holds a file this invocation's own
    session id can name, so the agent waits. The cwd the session then writes
    names the directory, and the transcript is read through it.
    """
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude-home"))
    cwd = tmp_path / "run" / "kernel" / "c0-r1" / "tuner-test" / "workspace"
    cwd.mkdir(parents=True)

    transcript = transcript_paths(project_dir_from_cwd(str(cwd)), "s1")
    (transcript.parent.parent / "-elsewhere-this-run-2").mkdir(parents=True)

    directory = _invocation_dir(tmp_path / "run")

    buffer = io.StringIO()
    watcher = Watcher(tmp_path / "run", Emitter(buffer), fresh=True, poll_seconds=0.01, transcript_grace=8.0)
    watcher.emitter.emit("run_started")
    watcher._poll()

    assert _of(_rows(buffer), "agent_source") == []

    (directory / "events.jsonl").write_text(
        json.dumps({"type": "SystemMessage", "value": {"subtype": "init", "data": {"cwd": str(cwd)}}}) + "\n"
    )
    transcript.parent.mkdir(parents=True)
    transcript.write_text(json.dumps({"type": "assistant", "message": {"content": []}}) + "\n")
    watcher._poll()

    assert _of(_rows(buffer), "agent_source")[0]["source"] == "claude-transcript"


def test_waiting_for_the_source_does_not_eat_the_rows_it_waited_for(tmp_path: Path) -> None:
    """A row read while undecided is read again, whole, once the source is chosen."""
    directory = _invocation_dir(
        tmp_path / "run",
        records=[{"type": "AssistantMessage", "value": {"content": [{"text": "reading the hotspot"}]}}],
    )

    buffer = io.StringIO()
    watcher = Watcher(tmp_path / "run", Emitter(buffer), fresh=True, poll_seconds=0.01, transcript_grace=8.0)
    watcher.emitter.emit("run_started")
    watcher._poll()

    assert _of(_rows(buffer), "agent_text") == []

    watcher.transcript_grace = 0.0
    watcher._poll()

    assert _of(_rows(buffer), "agent_source")[0]["source"] == "msagent-trace"
    assert _of(_rows(buffer), "agent_text")[0]["text"] == "reading the hotspot"


def test_an_empty_trace_is_waited_for_rather_than_demoted(tmp_path: Path) -> None:
    """Nothing has been said yet: the grace buys nothing by expiring here."""
    _invocation_dir(tmp_path / "run")

    buffer = io.StringIO()
    watcher = Watcher(tmp_path / "run", Emitter(buffer), fresh=True, poll_seconds=0.01, transcript_grace=0.0)
    watcher.emitter.emit("run_started")
    watcher._poll()

    assert _of(_rows(buffer), "agent_source") == []


# ----------------------------------------------------- the phase line


def _phase(seq: int, phase: str, round_no: int, **payload: object) -> str:
    return json.dumps(
        {
            "seq": seq,
            "type": "phase_decision",
            "phase": phase,
            "round_no": round_no,
            "payload": {"to": phase, "outer": "PRELUDE", "inner": phase, **payload},
        }
    )


def _task_done(seq: int, task_id: str, kind: str, status: str = "succeeded", **metrics: object) -> str:
    return json.dumps(
        {
            "seq": seq,
            "type": "task_done",
            "payload": {"task_id": task_id, "kind": kind, "status": status, "metrics": metrics},
        }
    )


def _watch_once(run_dir: Path, lines: list[str], *, fresh: bool = True) -> list[dict]:
    (run_dir / "events").mkdir(parents=True, exist_ok=True)
    (run_dir / "events" / "events.jsonl").write_text("\n".join(lines) + "\n")

    buffer = io.StringIO()
    watcher = Watcher(run_dir, Emitter(buffer), fresh=fresh, poll_seconds=0.01, transcript_grace=0.0)
    watcher.emitter.emit("run_started")
    watcher._poll()

    return _rows(buffer)


def test_aisbench_progress_is_known_as_soon_as_the_performance_task_starts(tmp_path: Path) -> None:
    task = json.dumps({
        "seq": 2,
        "type": "task_submitted",
        "payload": {"task_id": "perf", "kind": "baseline.aisbench_perf"},
    })
    events = [_phase(1, "BASELINE", 1), task]
    for fresh in (True, False):
        rows = _watch_once(tmp_path / str(fresh), events, fresh=fresh)
        assert _of(rows, "run_state")[-1]["bench"] == {
            "aisbench": True, "perf": 0, "perfTotal": 1, "golden": 0, "goldenTotal": 1,
        }


def test_an_attached_pane_clears_a_previous_manual_stop_when_a_run_resumes(tmp_path: Path) -> None:
    history = [
        _phase(1, "DOMAIN_QUANT", 2),
        json.dumps({"seq": 2, "type": "run_stopped", "payload": {"reason": "stopped"}}),
    ]
    assert _of(_watch_once(tmp_path / "stopped", history, fresh=False), "run_state")[-1]["stopped"] == "stopped"
    for resumed in (
        {"type": "run_resumed", "payload": {"previous_stop_reason": "stopped"}},
        {"type": "task_submitted", "payload": {"task_id": "spawn", "kind": "domain.spawn"}},
    ):
        rows = _watch_once(tmp_path / resumed["type"], [*history, json.dumps({"seq": 3, **resumed})], fresh=False)
        assert _of(rows, "run_state")[-1]["stopped"] == ""


@pytest.mark.parametrize("old_stop_at", ("2026-12-11T05:59:59Z", None))
def test_resuming_waits_past_the_previous_drivers_stop(tmp_path: Path, old_stop_at: str | None) -> None:
    events = tmp_path / "events"
    events.mkdir()
    log = events / "events.jsonl"
    log.write_text(_phase(1, "DOMAIN_QUANT", 2) + "\n" + json.dumps({
        "seq": 2, "ts": old_stop_at, "type": "run_stopped", "payload": {"reason": "crashed"},
    }) + "\n")
    buffer = io.StringIO()
    watcher = Watcher(
        tmp_path, Emitter(buffer),
        resume_started_at=datetime(2026, 12, 11, 6, tzinfo=timezone.utc),
    )
    watcher._poll()
    assert _of(_rows(buffer), "run_completed") == []

    with log.open("a") as stream:
        stream.write(json.dumps({
            "seq": 3, "ts": "2026-12-11T06:00:01Z", "type": "task_submitted",
            "payload": {"task_id": "spawn", "kind": "domain.spawn"},
        }) + "\n")
    watcher._poll()
    assert _of(_rows(buffer), "run_state")[-1]["stopped"] == ""

    with log.open("a") as stream:
        stream.write(json.dumps({
            "seq": 4, "ts": "2026-12-11T06:00:02Z", "type": "run_stopped",
            "payload": {"reason": "failed"},
        }) + "\n")
    watcher._settle_end = lambda: None  # type: ignore[method-assign]
    watcher._poll()
    assert _of(_rows(buffer), "run_completed")[-1]["reason"] == "failed"


def test_resuming_uses_current_driver_progress_before_the_next_dispatch(tmp_path: Path) -> None:
    events = tmp_path / "events"
    events.mkdir()
    (events / "events.jsonl").write_text(_phase(1, "DOMAIN_QUANT", 2) + "\n" + json.dumps({
        "seq": 2, "ts": "2026-12-11T05:59:59Z", "type": "run_stopped", "payload": {"reason": "crashed"},
    }) + "\n")
    buffer = io.StringIO()
    watcher = Watcher(
        tmp_path, Emitter(buffer),
        resume_started_at=datetime(2026, 12, 11, 6, tzinfo=timezone.utc),
    )
    progress = {"current_stage": "DOMAIN_QUANT", "status": "running", "stages": []}
    _write_progress(tmp_path, {**progress, "updated_at": "2026-12-11T05:59:58Z"})
    watcher._poll()
    assert _of(_rows(buffer), "run_state")[-1]["stopped"] == "crashed"
    assert _of(_rows(buffer), "run_completed") == []

    _write_progress(tmp_path, {**progress, "updated_at": "2026-12-11T06:00:01Z"})
    watcher._poll()
    assert _of(_rows(buffer), "run_state")[-1]["stopped"] == ""


def test_domain_chain_tracks_actual_visits_in_started_and_attached_runs(tmp_path: Path) -> None:
    state = tmp_path / "state"
    state.mkdir()
    (state / "domain_chain.json").write_text(json.dumps({"chain_order": ["kernel", "quant", "hyperparam"]}))
    (state / "intent.json").write_text(json.dumps({"skip_domains": ["quant"]}))
    events = tmp_path / "events"
    events.mkdir()
    log = events / "events.jsonl"
    log.write_text("\n".join([
        _phase(1, "PREFLIGHT", 1, **{"from": "INIT"}),
        _phase(2, "BASELINE", 1),
        _phase(3, "DOMAIN_KERNEL", 2),
        _phase(4, "DOMAIN_HYPERPARAM", 3),
        _phase(5, "DOMAIN_KERNEL", 4, reason="reloop_self"),
        _phase(6, "BLOCKED", 4),
    ]) + "\n")
    expected = {
        "order": ["kernel", "quant", "hyperparam"], "skipped": ["quant"],
        "visited": ["INIT", "PREFLIGHT", "BASELINE", "DOMAIN_KERNEL", "DOMAIN_HYPERPARAM"],
        "completed": ["INIT", "PREFLIGHT", "BASELINE", "DOMAIN_HYPERPARAM"],
        "active": "DOMAIN_KERNEL",
    }
    for fresh in (False, True):
        buffer = io.StringIO()
        watcher = Watcher(tmp_path, Emitter(buffer), fresh=fresh)
        watcher._poll()
        last = _of(_rows(buffer), "run_state")[-1]
        assert (last["phase"], last["round"], last["domainChain"]) == ("BLOCKED", 4, expected)
        assert bool(_of(_rows(buffer), "run_phase")) is fresh
    with log.open("a") as stream:
        stream.write(_phase(7, "DOMAIN_KERNEL", 4, reason="unblocked") + "\n")
        stream.write(_phase(8, "FINAL_BENCH", 4) + "\n")
        stream.write(_phase(9, "CLOSE", 4) + "\n")
        stream.write(json.dumps({"seq": 10, "type": "run_stopped", "payload": {"reason": "closed"}}) + "\n")
    watcher._poll()
    final = _of(_rows(buffer), "run_state")[-1]["domainChain"]
    assert final["completed"] == [*expected["completed"], "DOMAIN_KERNEL", "FINAL_BENCH", "CLOSE"]
    assert final["active"] == "CLOSE"


def test_close_is_running_until_the_driver_records_its_completion(tmp_path: Path) -> None:
    events = tmp_path / "events"
    events.mkdir()
    log = events / "events.jsonl"
    log.write_text(_phase(1, "CLOSE", 2, **{"from": "FINAL_BENCH"}) + "\n")
    buffer = io.StringIO()
    watcher = Watcher(tmp_path, Emitter(buffer))
    watcher._poll()
    entered = _of(_rows(buffer), "run_state")[-1]
    assert entered["phase"] == "CLOSE"
    assert entered["stopped"] == ""
    assert "CLOSE" not in entered["domainChain"]["completed"]
    assert _of(_rows(buffer), "run_completed") == []

    with log.open("a") as stream:
        stream.write(json.dumps({"seq": 2, "type": "run_stopped", "payload": {"reason": "closed"}}) + "\n")
    _write_progress(tmp_path, {
        "current_stage": "CLOSE",
        "status": "closed",
        "stages": [{"id": "CLOSE", "visit": 1, "status": "done"}],
    })
    watcher._poll()
    closed = _of(_rows(buffer), "run_state")[-1]
    assert closed["stopped"] == "closed"
    assert closed["domainChain"]["completed"] == ["FINAL_BENCH", "CLOSE"]
    assert _of(_rows(buffer), "run_completed")[-1]["reason"] == "closed"


def test_an_archive_can_confirm_close_using_the_persisted_progress(tmp_path: Path) -> None:
    state = tmp_path / "state"
    state.mkdir()
    (state / "phase.json").write_text(json.dumps({
        "phase": "CLOSE",
        "stop_reason": "stop_budget",
        "history": [{"from": "FINAL_BENCH", "to": "CLOSE"}],
    }))
    buffer = io.StringIO()
    watcher = Watcher(tmp_path, Emitter(buffer))
    watcher._poll()
    assert _of(_rows(buffer), "run_completed") == []

    _write_progress(tmp_path, {
        "current_stage": "CLOSE",
        "status": "closed",
        "stages": [{"id": "CLOSE", "visit": 1, "status": "done"}],
    })
    watcher._poll()
    closed = _of(_rows(buffer), "run_state")[-1]
    assert closed["stopped"] == "closed"
    assert closed["domainChain"]["completed"] == ["FINAL_BENCH", "CLOSE"]
    assert _of(_rows(buffer), "run_completed")[-1]["reason"] == "closed"


def test_handoff_retains_failed_domain_until_it_is_reentered(tmp_path: Path) -> None:
    events = [
        _phase(1, "DOMAIN_QUANT", 1, **{"from": "BASELINE"}),
        _phase(2, "DOMAIN_KERNEL", 2, **{
            "from": "DOMAIN_QUANT", "reason": "switch_domain",
            "predicate_inputs": {"round_outcome": "failed"},
        }),
    ]
    rows = _watch_once(tmp_path / "handoff", events, fresh=False)
    chain = _of(rows, "run_state")[-1]["domainChain"]
    assert chain["active"] == "DOMAIN_KERNEL"
    assert chain["failed"] == ["DOMAIN_QUANT"]

    events.append(_phase(3, "DOMAIN_QUANT", 3, reason="reloop_self"))
    rows = _watch_once(tmp_path / "retry", events, fresh=False)
    chain = _of(rows, "run_state")[-1]["domainChain"]
    assert chain["active"] == "DOMAIN_QUANT"
    assert chain.get("failed", []) == []


def test_late_domain_chain_and_legacy_phase_snapshot_without_events(tmp_path: Path) -> None:
    state = tmp_path / "state"
    state.mkdir()
    (state / "phase.json").write_text(json.dumps({
        "phase": "BLOCKED", "round_no": 2, "blocked_from": "DOMAIN_KERNEL",
        "history": [{"from": "BASELINE", "to": "DOMAIN_KERNEL"}, {"from": "DOMAIN_KERNEL", "to": "BLOCKED"}],
    }))
    buffer = io.StringIO()
    watcher = Watcher(tmp_path, Emitter(buffer))
    watcher._poll()
    last = _of(_rows(buffer), "run_state")[-1]
    assert last["phase"] == "BLOCKED"
    assert last["domainChain"] == {
        "order": None, "skipped": [], "visited": ["BASELINE", "DOMAIN_KERNEL"],
        "completed": ["BASELINE"], "active": "DOMAIN_KERNEL",
    }
    for invalid in ([], ["quant", "quant"], ["BAD"], [None], "quant"):
        (state / "domain_chain.json").write_text(json.dumps({"chain_order": invalid}))
        watcher._poll()
        assert len(_of(_rows(buffer), "run_state")) == 1
    (state / "domain_chain.json").write_bytes(b'{"chain_order":["\xff"]}')
    watcher._poll()
    assert len(_of(_rows(buffer), "run_state")) == 1
    (state / "domain_chain.json").write_text(json.dumps({"chain_order": ["kernel", "quant"]}))
    (state / "intent.json").write_text(json.dumps({"skip_domains": ["quant"]}))
    watcher._poll()
    rows = _of(_rows(buffer), "run_state")
    assert len(rows) == 2
    assert rows[-1]["domainChain"] == dict(last["domainChain"], order=["kernel", "quant"], skipped=["quant"])


def test_replacing_the_event_log_discards_visits_and_reloads_the_run_intent(tmp_path: Path) -> None:
    state = tmp_path / "state"
    state.mkdir()
    (state / "domain_chain.json").write_text(json.dumps({"chain_order": ["kernel", "quant"]}))
    (tmp_path / "events").mkdir()
    log = tmp_path / "events" / "events.jsonl"
    log.write_text(_phase(12, "DOMAIN_KERNEL", 2, **{"from": "BASELINE"}) + "\n" +
                   json.dumps({"seq": 13, "type": "domain_agent_skipped", "payload": {"slot": "quant"}}) + "\n")
    buffer = io.StringIO()
    watcher = Watcher(tmp_path, Emitter(buffer))
    watcher._poll()
    assert _of(_rows(buffer), "run_state")[-1]["domainChain"]["skipped"] == ["quant"]
    (state / "intent.json").write_text(json.dumps({"skip_domains": ["kernel"]}))
    log.write_text(_phase(1, "PREFLIGHT", 1, **{"from": "INIT"}) + "\n")
    watcher._poll()
    assert _of(_rows(buffer), "run_state")[-1]["domainChain"] == {
        "order": ["kernel", "quant"], "skipped": ["kernel"], "visited": ["INIT", "PREFLIGHT"],
        "completed": ["INIT"], "active": "PREFLIGHT",
    }


def test_progress_keeps_a_domain_stage_without_a_pane_specific_label(tmp_path: Path) -> None:
    (tmp_path / "state.json").write_text(json.dumps({
        "current_stage": "DOMAIN_SERVING",
        "stages": [{"id": "DOMAIN_SERVING", "visit": 1, "status": "running"}],
    }))
    rows = _of(_watch_progress(tmp_path)[0], "run_progress")
    assert rows[-1]["currentPhase"] == "serving"
    assert rows[-1]["steps"]["serving"]["phase"] == "DOMAIN_SERVING"


def test_the_bench_line_counts_the_rounds_the_machine_gates_by(tmp_path: Path) -> None:
    """Golden then perf; a failed round is the same round again, not the next.

    The machine's own progress is the count of succeeded tasks in the phase and
    round they ran in (`PlanContext.done_counts` in src/tuner), so the pane's
    phase line quotes that count: a failed round does not move it, and the
    re-run of the same round does not double it.
    """
    rows = _watch_once(
        tmp_path,
        [
            _phase(1, "BASELINE", 1),
            _task_done(2, "r001-bench.golden-0001", "bench.golden"),
            _task_done(3, "r001-bench.golden-0002", "bench.golden"),
            _task_done(4, "r001-bench.perf-0003", "bench.perf", status="failed"),
            _task_done(5, "r001-bench.perf-0004", "bench.perf", repeat=1, throughput=941.2),
            _task_done(6, "r001-bench.perf-0005", "bench.perf", repeat=2, throughput=952.7),
        ],
    )

    last = _of(rows, "run_state")[-1]

    assert last["bench"] == {"perf": 2, "perfTotal": 5, "golden": 2, "goldenTotal": 3}


def test_the_bench_denominator_comes_from_the_progress_account(tmp_path: Path) -> None:
    """3×3：基线是 4 轮性能（预热 + 3 计量）与 3 轮精度，分母取 ``expect`` 预置的
    ``rounds``，不再是单轮时代的常量 1（候选轮仍按 5/3 的老口径）。"""
    (tmp_path / "events").mkdir()
    (tmp_path / "events" / "events.jsonl").write_text(
        "\n".join(
            [
                _phase(1, "BASELINE", 1),
                _task_done(2, "r001-baseline.aisbench_perf-0001", "baseline.aisbench_perf", repeat=1),
                _task_done(3, "r001-baseline.aisbench_perf-0002", "baseline.aisbench_perf", repeat=2),
            ]
        )
        + "\n"
    )
    (tmp_path / "state.json").write_text(
        json.dumps(
            {
                "current_stage": "BASELINE",
                "status": "running",
                "updated_at": 1,
                "stages": [
                    {
                        "id": "BASELINE",
                        "visit": 1,
                        "status": "running",
                        "steps": [
                            {"id": "baseline.aisbench_perf", "status": "running", "rounds": 4,
                             "rounds_done": 1},
                            {"id": "baseline.aisbench_gpqa", "status": "pending", "rounds": 3,
                             "rounds_done": 0},
                        ],
                    }
                ],
            }
        )
    )

    buffer = io.StringIO()
    watcher = Watcher(tmp_path, Emitter(buffer), fresh=True, poll_seconds=0.01, transcript_grace=0.0)
    watcher.emitter.emit("run_started")
    watcher._poll()

    last = _of(_rows(buffer), "run_state")[-1]

    assert last["bench"] == {"aisbench": True, "perf": 2, "perfTotal": 4, "golden": 0, "goldenTotal": 3}


def test_the_profile_line_starts_over_when_the_kernel_slot_remeasures(tmp_path: Path) -> None:
    """E' re-measures what PROFILE measured, and the machine counts them apart.

    The profile chain runs in both phases (one handler in src/tuner), keyed by
    (phase, round): entering the KERNEL slot's phase starts the count over --
    plan and all, because the slot's re-measure is the whole chain again, not a
    continuation of the measure before it.
    """
    (tmp_path / "events").mkdir()
    path = tmp_path / "events" / "events.jsonl"
    path.write_text(
        "\n".join(
            [
                _phase(1, "PROFILE", 1),
                _task_done(2, "r001-profile.plan-0010", "profile.plan", loads=2),
                _task_done(3, "r001-profile.collect-0011", "profile.collect", load="decode_128"),
                _task_done(4, "r001-profile.collect-0012", "profile.collect", load="prefill_4k"),
                _task_done(5, "r001-profile.parse-0013", "profile.parse", output_dir="/r/profiling/decode_128/raw/rank0/ASCEND_PROFILER_OUTPUT"),
            ]
        )
        + "\n"
    )

    buffer = io.StringIO()
    watcher = Watcher(tmp_path, Emitter(buffer), fresh=True, poll_seconds=0.01, transcript_grace=0.0)
    watcher.emitter.emit("run_started")
    watcher._poll()

    measured = _of(_rows(buffer), "run_state")[-1]
    assert measured["profile"] == {"collected": 2, "parsed": 1, "loads": 2}

    with path.open("a") as log:
        log.write(
            "\n".join(
                [
                    _phase(6, "E_PRIME_REPROFILE", 1, outer="KERNEL", inner="E_PRIME_REPROFILE"),
                    _task_done(7, "r001-profile.plan-0014", "profile.plan", loads=2),
                    _task_done(8, "r001-profile.collect-0015", "profile.collect", load="decode_128"),
                ]
            )
            + "\n"
        )
    watcher._poll()

    assert _of(_rows(buffer), "run_state")[-1]["profile"] == {"collected": 1, "parsed": 0, "loads": 2}, (
        "the slot's own re-measure starts the count over, with the same loads"
    )


def test_a_blocked_round_trip_keeps_the_counts_it_had(tmp_path: Path) -> None:
    """BLOCKED is a stop wherever the run was: unblocking resumes the same round.

    The machine keys its count by (phase, round), and a BLOCKED round-trip
    keeps both (`rolls_round` returns False off BLOCKED), so the line the pane
    shows keeps what it counted too.
    """
    rows = _watch_once(
        tmp_path,
        [
            _phase(1, "PROFILE", 1),
            _task_done(2, "r001-profile.plan-0010", "profile.plan", loads=2),
            _task_done(3, "r001-profile.collect-0011", "profile.collect", load="decode_128"),
            _phase(4, "BLOCKED", 1, reason="service_down"),
            _phase(5, "PROFILE", 1, reason="unblocked"),
            _task_done(6, "r001-profile.collect-0012", "profile.collect", load="prefill_4k"),
        ],
    )

    assert _of(rows, "run_state")[-1]["profile"] == {"collected": 2, "parsed": 0, "loads": 2}


def test_a_measure_that_finishes_outside_its_phase_moves_no_line(tmp_path: Path) -> None:
    """A candidate retest inside KERNEL is not the BASELINE line's business.

    The machine counts a chain's rounds by the phase they ran in; a bench round
    that finishes in the KERNEL slot is a retest of a candidate, not one of
    the baseline's own rounds.
    """
    rows = _watch_once(
        tmp_path,
        [
            _phase(1, "BASELINE", 1),
            _task_done(2, "r001-bench.perf-0003", "bench.perf", repeat=1, throughput=941.2),
            _phase(3, "PROFILE", 1),
            _task_done(4, "r002-bench.perf-0004", "bench.perf", repeat=1, throughput=1200.0),
        ],
    )
    states = _of(rows, "run_state")

    assert states[-1]["bench"]["perf"] == 1, "the retest is counted by no line the pane draws"
    assert states[-1]["phase"] == "PROFILE"


# --------------------------------------------------- the round's live count


def _task_submitted(seq: int, task_id: str, kind: str) -> str:
    return json.dumps(
        {
            "seq": seq,
            "type": "task_submitted",
            "phase": "BASELINE",
            "round_no": 1,
            "payload": {"task_id": task_id, "kind": kind, "origin": "coordinator"},
        }
    )


def _bench_status(run_dir: Path, family: str, *, requests: int, total: int, old_round: bool = False) -> None:
    """AISBench's own status, as one round under baseline/e2e/<family>/raw.

    `old_round` writes the round an hour older, so a test that wants a newer
    round standing beside it has two mtimes to pick from.
    """
    round_dir = run_dir / "baseline" / "e2e" / family / "raw" / ("20261118100000" if old_round else "20261118110000")
    status = round_dir / "status_tmp"
    status.mkdir(parents=True, exist_ok=True)

    (status / "tmp_backend.json").write_text(
        json.dumps(
            [
                {
                    "task_name": f"backend/{family}",
                    "status": "inferencing",
                    "other_kwargs": {"POST": requests + 1, "RECV": requests, "FINISH": requests, "FAIL": 0},
                    "total_count": total,
                    "finish_count": requests,
                    "progress_description": "[0.2 it/s]",
                }
            ]
        )
    )


def _write_events(run_dir: Path, lines: list[str]) -> None:
    (run_dir / "events").mkdir(parents=True, exist_ok=True)
    (run_dir / "events" / "events.jsonl").write_text("\n".join(lines) + "\n")


def _watch_bench(run_dir: Path) -> list[dict]:
    buffer = io.StringIO()
    watcher = Watcher(run_dir, Emitter(buffer), fresh=True, poll_seconds=0.01, transcript_grace=0.0)
    watcher.emitter.emit("run_started")
    watcher._poll()

    return _rows(buffer)


def test_a_running_bench_round_says_its_own_live_count(tmp_path: Path) -> None:
    """The control plane is quiet while a round runs; AISBench's status is not.

    The round's own count -- the requests it has finished out of the ones it
    was asked for -- is read from the tool's own status file under the family's
    raw/ directory, and rides the run's state so the row it belongs to can say
    it. The heartbeat test pins the no-status shape: a task with no status
    behind it keeps the two-key entry it always had.
    """
    _write_events(
        tmp_path,
        [
            _phase(1, "BASELINE", 1),
            _task_submitted(2, "r001-bench.perf-0012", "bench.perf"),
        ],
    )
    _bench_status(tmp_path, "perf", requests=42, total=240)

    state = _of(_watch_bench(tmp_path), "run_state")[-1]

    assert state["running"] == [
        {"taskId": "r001-bench.perf-0012", "taskKind": "bench.perf", "requests": 42, "total": 240}
    ]


def test_aisbench_live_count_comes_from_the_current_scope(tmp_path: Path) -> None:
    for scope, task_id, operation, count in (
        ("baseline", "ba", "a" * 32, 21),
        ("final_bench", "fba", "b" * 32, 9),
    ):
        status = _write_quant_eval(tmp_path, task_id, operation, "2026-12-11T05:48:00+00:00", count)
        envelope = tmp_path / scope / "aisbench/acc/top_input.json"
        envelope.parent.mkdir(parents=True)
        envelope.write_text(json.dumps({"task": {"id": task_id, "eval_mode": "acc"}}))
    watcher = Watcher(tmp_path, Emitter(io.StringIO()), fresh=True)
    watcher.state.running = {"coord-accuracy": "baseline.aisbench_gpqa"}

    watcher.state.phase = "BASELINE"
    watcher._refresh_bench_live()
    assert watcher.state.bench_live["coord-accuracy"] == {"requests": 21, "total": 198}

    watcher.state.phase = "FINAL_BENCH"
    watcher._refresh_bench_live()
    assert watcher.state.bench_live["coord-accuracy"] == {"requests": 9, "total": 198}
    status.write_text("[]")
    watcher._refresh_bench_live()
    assert watcher.state.bench_live["coord-accuracy"] == {"requests": 9, "total": 198}

    index_path = tmp_path / "a/fba/results/operation-index.json"
    index = json.loads(index_path.read_text())
    index["operations"]["b" * 32]["status"] = "EVALUATED"
    index_path.write_text(json.dumps(index))
    (tmp_path / "a/fba/state.json").write_text(json.dumps({
        "task_id": "fba", "operation_id": None, "task_cancelled": True,
    }))
    watcher._refresh_bench_live()
    assert watcher.state.bench_live["coord-accuracy"] == {"requests": 9, "total": 198}

    watcher.state.running.clear()
    watcher._refresh_bench_live()
    assert watcher.state.bench_live == {}


def test_the_live_count_takes_the_newest_round_only(tmp_path: Path) -> None:
    """A finished round's status is cleaned; the older one must not speak.

    The rounds are told apart by their directories' mtime, the same signal the
    tool itself leaves behind: the newest timestamped round is the one running.
    """
    _write_events(
        tmp_path,
        [
            _phase(1, "BASELINE", 1),
            _task_submitted(2, "r001-bench.perf-0012", "bench.perf"),
        ],
    )
    # The older round still holds a stale status (a crash before the clean),
    # the newer one is empty: the newest round says nothing, and nothing is
    # said.
    _bench_status(tmp_path, "perf", requests=99, total=240, old_round=True)
    (tmp_path / "baseline" / "e2e" / "perf" / "raw" / "20261118110000").mkdir(parents=True)

    state = _of(_watch_bench(tmp_path), "run_state")[-1]

    assert state["running"] == [{"taskId": "r001-bench.perf-0012", "taskKind": "bench.perf"}]


def test_a_half_written_status_holds_the_last_count_rather_than_blinking(tmp_path: Path) -> None:
    """AISBench rewrites its status file in place; a poll can land on half of it.

    The read fails, and the row's count must not vanish for one poll and come
    back the next -- a number that blinks is worse than one that waits. The
    last count that was really read stands in until a real read succeeds, and a
    round that ends does not leave its count behind for the next one.
    """
    _write_events(
        tmp_path,
        [
            _phase(1, "BASELINE", 1),
            _task_submitted(2, "r001-bench.golden-0006", "bench.golden"),
        ],
    )
    _bench_status(tmp_path, "accuracy", requests=3, total=5)

    buffer = io.StringIO()
    watcher = Watcher(tmp_path, Emitter(buffer), fresh=True, poll_seconds=0.01, transcript_grace=0.0)
    watcher.emitter.emit("run_started")
    watcher._poll()

    # The tool rewrites the file in place: this poll lands on half of it.
    status_dir = tmp_path / "baseline" / "e2e" / "accuracy" / "raw" / "20261118110000" / "status_tmp"
    (status_dir / "tmp_backend.json").write_text('{"finish_count": 3, "tot')

    watcher._poll()

    last = _of(_rows(buffer), "run_state")[-1]
    assert last["running"] == [
        {"taskId": "r001-bench.golden-0006", "taskKind": "bench.golden", "requests": 3, "total": 5}
    ], "a failed read holds the last count; the line does not blink"

    # The round is over and the next one has no status of its own yet: the old
    # count belongs to a task that is gone, and must not speak for this one.
    watcher.state.running.pop("r001-bench.golden-0006")
    watcher.state.running["r001-bench.perf-0007"] = "bench.perf"
    (status_dir / "tmp_backend.json").unlink()
    watcher._poll()

    last = _of(_rows(buffer), "run_state")[-1]
    assert last["running"] == [{"taskId": "r001-bench.perf-0007", "taskKind": "bench.perf"}]


def test_the_live_count_is_a_baseline_promise_only(tmp_path: Path) -> None:
    """The status is read for the phase that runs the baseline's own rounds.

    A candidate retest in the KERNEL slot runs the same tool, but the line it
    would move is not the baseline's -- and a watch that carried a stale count
    from a phase it left would be worse than one that said nothing.
    """
    _write_events(
        tmp_path,
        [
            _phase(1, "BASELINE", 1),
            _task_submitted(2, "r001-bench.perf-0012", "bench.perf"),
        ],
    )
    _bench_status(tmp_path, "perf", requests=42, total=240)

    buffer = io.StringIO()
    watcher = Watcher(tmp_path, Emitter(buffer), fresh=True, poll_seconds=0.01, transcript_grace=0.0)
    watcher.emitter.emit("run_started")
    watcher._poll()
    watcher.state.phase = "PROFILE"
    watcher._emit_state(force=True)

    state = [row for row in _of(_rows(buffer), "run_state") if row["phase"] == "PROFILE"][-1]

    assert state["running"] == [{"taskId": "r001-bench.perf-0012", "taskKind": "bench.perf"}]


def test_the_recorded_run_says_its_own_account_of_its_steps() -> None:
    """The fixture's state.json rides along whole, as the run's own words.

    The closed demo run: six phases in the order the run walked them (the
    three domains it never entered stay home, visit 0), the close phase last
    and named as current, and every finished phase carrying the summary and
    the numbers it ended with.
    """
    rows = _of(_replay(), "run_progress")

    assert len(rows) == 1, "the file never changed during the watch"
    progress = rows[0]

    assert progress["currentPhase"] == "close"
    assert progress["status"] == "closed"
    assert list(progress["steps"]) == [
        "initialization",
        "preflight",
        "baseline",
        "profile",
        "kernel",
        "close",
    ]
    assert progress["steps"]["baseline"]["summary"] == (
        "基线：吞吐 941 tok/s · TTFT 45.6 ms · TPOT 12.3 ms · 精度一致 98.7%"
    )
    assert progress["steps"]["baseline"]["metrics"]["throughput_median"] == 941.2882
    assert progress["steps"]["profile"]["runs"] == 2, "the recollect self-loop re-entered the step"
    assert progress["steps"]["close"]["summary"] == "终报已生成"


# ------------------------------------------------------ the progress file


def _watch_progress(run_dir: Path, polls: int = 1) -> tuple[list[dict], io.StringIO]:
    buffer = io.StringIO()
    watcher = Watcher(run_dir, Emitter(buffer), fresh=True, poll_seconds=0.01, transcript_grace=0.0)
    watcher.emitter.emit("run_started")

    for _ in range(polls):
        watcher._poll()

    return _rows(buffer), buffer


def _write_progress(run_dir: Path, doc: object) -> None:
    """The progress account, where the coordinator writes it: the ``stages``
    array at the run root's state.json top level. A string writes a broken
    file; a dict without ``stages`` writes a wrongly-shaped one -- neither is
    an error, the run simply says nothing."""
    path = run_dir / "state.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        doc if isinstance(doc, str) else json.dumps(doc, ensure_ascii=False),
        encoding="utf-8",
    )


def _stages_doc() -> dict:
    """The account in its kernel-shaped home: the ``stages`` array at the run
    root's state.json top level, one item per phase, each item carrying that
    phase's own step list (``visit`` counts entries, ``finished_at`` closes
    them, a step item's ``id`` is its task kind)."""
    return {
        "schema_version": 1,
        "current_stage": "BASELINE",
        "status": "running",
        "updated_at": "2026-11-18T10:05:00+00:00",
        "stages": [
            {
                "id": "INIT",
                "status": "done",
                "visit": 1,
                "started_at": "2026-11-18T09:59:30+00:00",
                "finished_at": "2026-11-18T09:59:31+00:00",
                "reason": "intent_ready",
                "summary": "目标吞吐 +30%",
                "metrics": {"goal_throughput_pct": 30},
                "steps": [],
                "outputs": [],
            },
            {
                "id": "BASELINE",
                "status": "running",
                "visit": 1,
                "started_at": "2026-11-18T10:00:00+00:00",
                "finished_at": None,
                "reason": None,
                "summary": None,
                "metrics": None,
                "steps": [
                    {
                        "id": "service.start",
                        "status": "done",
                        "result": "vLLM 服务已起",
                        "metrics": None,
                        "rounds": None,
                        "rounds_done": 0,
                        "rounds_detail": [],
                    },
                    {
                        "id": "bench.golden",
                        "status": "running",
                        "result": None,
                        "metrics": None,
                        "rounds": 3,
                        "rounds_done": 1,
                        "rounds_detail": [
                            {"no": 1, "label": None, "status": "done",
                             "result": "golden 第 1 轮 · 采样 240 条"},
                            {"no": 2, "label": None, "status": "running", "result": None},
                            {"no": 3, "label": None, "status": "pending", "result": None},
                        ],
                    },
                ],
                "outputs": [],
            },
        ],
    }


def test_the_stages_home_is_translated_into_the_pane_account(tmp_path: Path) -> None:
    """The kernel-shaped home is read and translated into the account shape the
    pane has always consumed: same fields, same spellings -- ``visit`` becomes
    ``runs``, ``finished_at`` becomes ``ended_at``, a step item's ``id``
    becomes its ``key`` while its ``title`` is the projection's own word. The
    pane's contract is unchanged by the move."""
    _write_progress(tmp_path, _stages_doc())

    rows = _of(_watch_progress(tmp_path)[0], "run_progress")

    assert len(rows) == 1
    assert rows[0]["currentPhase"] == "baseline"
    assert rows[0]["status"] == "running"
    steps = rows[0]["steps"]
    assert steps["initialization"]["phase"] == "INIT"
    assert steps["initialization"]["letter"] == "A"
    assert steps["initialization"]["runs"] == 1
    assert steps["initialization"]["ended_at"] == "2026-11-18T09:59:31+00:00"
    assert steps["initialization"]["summary"] == "目标吞吐 +30%"
    assert steps["baseline"]["status"] == "running"
    item = steps["baseline"]["checklist"][0]
    assert item["key"] == "service.start"
    assert item["title"] == "起 vLLM 服务"
    golden = steps["baseline"]["checklist"][1]
    assert golden["rounds"] == 3
    assert golden["rounds_done"] == 1
    assert golden["rounds_detail"][0]["result"] == "golden 第 1 轮 · 采样 240 条"


def test_a_retired_progress_file_is_never_read(tmp_path: Path) -> None:
    """The retired homes are not read back: not as a fallback, not beside the
    live one.

    A run that walked through the old homes can carry a ``state/progress.json``
    the current code never wrote. The pane hears only the account the
    coordinator keeps writing -- the ``stages`` array at the run root's
    state.json -- and never a mix of the two.
    """
    _write_progress(tmp_path, _stages_doc())
    (tmp_path / "state" / "progress.json").parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / "state" / "progress.json").write_text(
        json.dumps({"current_phase": "profile", "status": "running", "steps": {}}, ensure_ascii=False),
        encoding="utf-8",
    )

    rows = _of(_watch_progress(tmp_path)[0], "run_progress")

    assert len(rows) == 1
    assert rows[0]["currentPhase"] == "baseline"


def test_a_run_with_only_the_retired_progress_files_says_nothing(tmp_path: Path) -> None:
    """A run recorded before the move is watched exactly as a run that never
    wrote an account: the retired homes are not read back, so holding them
    alone says nothing.
    """
    _write_progress(tmp_path, {"current_phase": "baseline", "status": "running", "steps": {}})
    (tmp_path / "state" / "progress.json").parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / "state" / "progress.json").write_text(
        json.dumps({"current_phase": "profile", "status": "running", "steps": {}}, ensure_ascii=False),
        encoding="utf-8",
    )

    assert _of(_watch_progress(tmp_path)[0], "run_progress") == []


def test_domain_stage_names_are_available_without_role_state_files(tmp_path: Path) -> None:
    doc = _stages_doc()
    for phase in ("DOMAIN_QUANT", "DOMAIN_KERNEL", "DOMAIN_HYPERPARAM"):
        doc["stages"].append({
            "id": phase, "visit": 1, "status": "done",
            "outputs": [{"kind": "domain.collect", "data": {"status": "partial"}}],
        })
    _write_progress(tmp_path, doc)

    events, _ = _watch_progress(tmp_path)
    steps = _of(events, "run_progress")[0]["steps"]
    assert steps["kernel"]["roleStages"] == ["接单", "定位热点", "基线量测", "归因分析", "候选优化", "整网复验", "交卷"]
    assert steps["quant"]["roleStages"] == ["定目标", "备量化环境", "FP 基线", "定量化策略", "适配登记", "执行量化", "评测", "收口"]
    assert steps["hyperparam"]["roleStages"] == ["准备", "OptiX 基线", "候选寻优", "独立复测", "交付"]
    assert not any(event["kind"] in {"kernel_progress", "quant_progress", "optix_progress"} for event in events)


def test_an_unchanged_progress_file_is_not_said_again(tmp_path: Path) -> None:
    """The file moves its ``updated_at`` with every save the coordinator makes.

    A file that did not change does not say itself again: three polls, one row.
    """
    _write_progress(tmp_path, _stages_doc())

    rows = _of(_watch_progress(tmp_path, polls=3)[0], "run_progress")

    assert len(rows) == 1


def test_a_changed_progress_file_is_said_again(tmp_path: Path) -> None:
    """A phase that finished says its summary; the next one is entered.

    The row replaces the last whole: the pane's steps are always the file's,
    never a mix of two reads.
    """
    _write_progress(tmp_path, _stages_doc())
    buffer = io.StringIO()
    watcher = Watcher(tmp_path, Emitter(buffer), fresh=True, poll_seconds=0.01, transcript_grace=0.0)
    watcher.emitter.emit("run_started")
    watcher._poll()

    changed = _stages_doc()
    changed["current_stage"] = "PROFILE"
    changed["updated_at"] = "2026-11-18T10:06:00+00:00"
    baseline = next(stage for stage in changed["stages"] if stage["id"] == "BASELINE")
    baseline["status"] = "done"
    baseline["finished_at"] = "2026-11-18T10:05:00+00:00"
    baseline["reason"] = "baseline_locked"
    baseline["summary"] = "基线：吞吐 941 tok/s"
    baseline["metrics"] = {"throughput_median": 941.0}
    changed["stages"].append(
        {
            "id": "PROFILE",
            "status": "running",
            "visit": 1,
            "started_at": "2026-11-18T10:05:30+00:00",
            "finished_at": None,
            "reason": None,
            "summary": None,
            "metrics": None,
            "steps": [],
            "outputs": [],
        }
    )
    _write_progress(tmp_path, changed)
    watcher._poll()

    rows = _of(_rows(buffer), "run_progress")

    assert len(rows) == 2
    assert rows[-1]["currentPhase"] == "profile"
    assert rows[-1]["steps"]["baseline"]["status"] == "done"
    assert rows[-1]["steps"]["baseline"]["summary"] == "基线：吞吐 941 tok/s"


def test_a_missing_or_unreadable_progress_file_says_nothing(tmp_path: Path) -> None:
    """A run from before the file existed is watched exactly as before.

    Missing, unparseable, or wrongly shaped (``stages`` not a list): none of
    them is an error the pane would be helped by -- the events alone still say
    what they have always said.
    """
    _write_progress(tmp_path, "{not json")
    assert _of(_watch_progress(tmp_path)[0], "run_progress") == []

    _write_progress(tmp_path, {"current_phase": "baseline", "steps": []})
    rows, _ = _watch_progress(tmp_path)

    assert _of(rows, "run_progress") == []


# ------------------------------------------- the kernel agent's own account


def _kernel_doc(**overrides: object) -> dict:
    """A kernel workspace state.json as the role runtime writes it."""
    doc: dict = {
        "schema_version": "1.0",
        "workflow": "kernel/v1",
        "run_id": "r001",
        "role_id": "kernel",
        "brief_id": "b1",
        "execution_id": "e1",
        "cycle": {"macro_cycle": 0, "invocation_no": 1},
        "attempt": 1,
        "revision": 3,
        "execution_status": "running",
        "started_at": "2026-11-23T09:00:00+00:00",
        "updated_at": "2026-11-23T10:00:00+00:00",
        "heartbeat_at": "2026-11-23T10:00:00+00:00",
        "current_stage": "optimization",
        "current_step": "plan",
        "iteration": None,
        "candidate_id": "gmm",
        "best_candidate_id": None,
        "message": "",
        "stages": [
            {"id": "intake", "status": "completed", "visit": 1, "verification": "observed"},
            {"id": "optimization", "status": "running", "visit": 1, "verification": "observed"},
            {"id": "delivery", "status": "pending", "visit": 0},
        ],
        "finalization": {"cleanup": "pending", "delivery_check": "pending"},
        "error": None,
    }
    doc.update(overrides)
    return doc


def _write_kernel_account(run_dir: Path, invocation: str, doc: object) -> None:
    workspace = run_dir / "kernel" / invocation
    workspace.mkdir(parents=True, exist_ok=True)
    (workspace / "state.json").write_text(json.dumps(doc), encoding="utf-8")


def test_the_kernel_account_is_said_whole_when_it_changes(tmp_path: Path) -> None:
    """The kernel agent's own words for its work, taken where the role runtime
    writes them: one row, whole, carrying the stages of the invocation that is
    live, its current step and candidate, and the beat it last made."""
    _write_kernel_account(tmp_path, "c0-r1", _kernel_doc())

    rows = _of(_watch_progress(tmp_path)[0], "kernel_progress")

    assert len(rows) == 1
    row = rows[0]
    assert row["invocation"] == "c0-r1"
    assert row["executionStatus"] == "running"
    assert row["stage"] == "optimization"
    assert row["stages"][1]["key"] == row["stage"]
    assert row["startedAt"] == "2026-11-23T09:00:00+00:00"
    assert row["deliveryCheck"] == "pending"
    assert row["step"] == "plan"
    assert row["candidateId"] == "gmm"
    assert row["heartbeatAt"] == "2026-11-23T10:00:00+00:00"
    # The runtime's own stage ids are the machine's words; the pane reads the
    # projection's words for them, and the disk keeps what the runtime wrote.
    assert [stage["id"] for stage in row["stages"]] == ["接单", "候选优化", "交卷"]
    assert row["stages"][1]["status"] == "running"
    # The disk keeps the kernel runtime's own word (``completed``); the pane
    # reads one vocabulary for both accounts, so it arrives as ``done`` -- the
    # word the run's own account uses for a stage it finished.
    assert row["stages"][0]["status"] == "done"


def test_a_kernel_stage_the_projection_has_not_met_shows_its_own_word(tmp_path: Path) -> None:
    """The projection names the stages the runtime writes today; a stage it has
    not met keeps the runtime's own word -- never dropped, never made blank."""
    _write_kernel_account(
        tmp_path,
        "c0-r1",
        _kernel_doc(stages=[{"id": "some_new_stage", "status": "running", "visit": 1}]),
    )

    rows = _of(_watch_progress(tmp_path)[0], "kernel_progress")

    assert [stage["id"] for stage in rows[0]["stages"]] == ["some_new_stage"]


def test_an_unchanged_kernel_account_is_not_said_again(tmp_path: Path) -> None:
    """The runtime beats every ten seconds; an account that has not changed does
    not say itself again: three polls, one row."""
    _write_kernel_account(tmp_path, "c0-r1", _kernel_doc())

    rows = _of(_watch_progress(tmp_path, polls=3)[0], "kernel_progress")

    assert len(rows) == 1


def test_the_invocation_with_the_freshest_heartbeat_is_the_one_said(tmp_path: Path) -> None:
    """A run of several invocations holds several accounts; the one that is
    live now -- the freshest heartbeat -- is the one the pane hears."""
    _write_kernel_account(
        tmp_path,
        "c0-r1",
        _kernel_doc(current_stage="analysis", heartbeat_at="2026-11-23T08:00:00+00:00"),
    )
    _write_kernel_account(tmp_path, "c0-r2", _kernel_doc())

    rows = _of(_watch_progress(tmp_path)[0], "kernel_progress")

    assert len(rows) == 1
    assert rows[0]["invocation"] == "c0-r2"


def test_a_missing_or_unreadable_kernel_account_says_nothing(tmp_path: Path) -> None:
    """A run before the kernel phase has no workspace to read, and a workspace
    with a broken file is passed over -- neither is the pane's business."""
    workspace = tmp_path / "kernel" / "c0-r1"
    workspace.mkdir(parents=True)
    (workspace / "state.json").write_text("{not json", encoding="utf-8")

    assert _of(_watch_progress(tmp_path)[0], "kernel_progress") == []


def _slot_invocation(run_dir: Path, name: str, invocation_id: str, role: str, session_id: str, records: list[dict]) -> None:
    """One root invocation of a slot, as the SDK files it."""
    directory = run_dir / "agent-sdk" / "invocations" / name
    directory.mkdir(parents=True)
    (directory / "input.json").write_text(json.dumps({"invocation_id": invocation_id, "role_id": role, "parent_invocation_id": None}))
    (directory / "session.json").write_text(json.dumps({"backend_session_id": session_id}))
    (directory / "events.jsonl").write_text("".join(json.dumps(record) + "\n" for record in records))


def test_a_later_slot_finds_its_transcript_where_the_runs_first_directory_does_not_hold_it(
    tmp_path: Path, monkeypatch
) -> None:
    """A run of several slots files one project directory per slot.

    Each slot's session runs in its own workspace, so the kernel's transcript
    and the hyperparam slot's sit in different directories; the run's sticky
    project_dir is whichever was found first (the kernel's). A later slot used
    to stay on the trace for that -- and the trace is the redacted account, cut
    off before the agent's own closing write, so its thinking rows never
    settled and the pane said the agent was thinking forever. The invocation's
    own session id names its file in the directory the run's own name files,
    which is where it is read from instead.
    """
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude-home"))
    run_dir = tmp_path / "artifacts" / "plugin-runs" / "tuner-tuner-test-20261117-161252"
    run_dir.mkdir(parents=True)

    kernel_cwd = run_dir / "kernel" / "c0-r1" / "tuner-test" / "workspace"
    kernel_cwd.mkdir(parents=True)
    kernel_project = (
        tmp_path / "claude-home" / "projects" / f"-tmp-artifacts-plugin-runs-{run_dir.name}-kernel-c0-r1-tuner-test-workspace"
    )
    (kernel_project / "s-kernel.jsonl").parent.mkdir(parents=True)
    (kernel_project / "s-kernel.jsonl").write_text(
        json.dumps({"type": "assistant", "message": {"content": [{"type": "text", "text": "the kernel's own account"}]}}) + "\n"
    )

    _slot_invocation(
        run_dir,
        "k1",
        "47a4f8d945ff1c73c9b5abfd",
        "kernel",
        "s-kernel",
        [{"type": "SystemMessage", "value": {"subtype": "init", "data": {"cwd": str(kernel_cwd)}}}],
    )

    buffer = io.StringIO()
    watcher = Watcher(run_dir, Emitter(buffer), fresh=True, poll_seconds=0.01, transcript_grace=0.0)
    watcher.emitter.emit("run_started")
    watcher._poll()

    sources = {row["invocationId"]: row["source"] for row in _of(_rows(buffer), "agent_source")}
    assert sources == {"47a4f8d945ff1c73c9b5abfd": "claude-transcript"}, "the kernel is read from its own transcript"

    # The hyperparam slot arrives later: its own workspace, its own project
    # directory, and a trace whose hints are redacted digits -- no usable cwd,
    # no usable transcript path, exactly as a live run writes them.
    hyperparam_project = (
        tmp_path / "claude-home" / "projects" / f"-tmp-artifacts-plugin-runs-{run_dir.name}-domains-hyperparam-c0-r1"
    )
    (hyperparam_project / "s-hyper.jsonl").parent.mkdir(parents=True)
    (hyperparam_project / "s-hyper.jsonl").write_text(
        json.dumps(
            {
                "type": "assistant",
                "thinkingDurationMs": 1500,
                "message": {"content": [{"type": "thinking", "thinking": "the settled words of a finished block"}]},
            }
        )
        + "\n"
    )

    _slot_invocation(
        run_dir,
        "h2",
        "brief-hyperparam-c[REDACTED]-r[REDACTED]:9bef2c0a9bf84d75",
        "optix",
        "s-hyper",
        [
            {
                "type": "SystemMessage",
                "value": {"subtype": "init", "data": {"cwd": str(run_dir) + "/doma[REDACTED]/hyperparam/c[REDACTED]-r[REDACTED]"}},
            },
            {"type": "AssistantMessage", "value": {"content": [{"thinking": "the words the trace streamed"}]}},
        ],
    )
    watcher._poll()

    rows = _rows(buffer)
    sources = {row["invocationId"]: row["source"] for row in _of(rows, "agent_source")}
    assert sources["brief-hyperparam-c[REDACTED]-r[REDACTED]:9bef2c0a9bf84d75"] == "claude-transcript", (
        "the later slot is read from its own transcript, not the trace the first slot's directory hid it from"
    )

    thinking = _of(rows, "agent_thinking")
    assert thinking, "the transcript's thinking row is drawn"
    assert thinking[0]["durationMs"] == 1500, "the transcript settles the thinking row with the time it took"
    assert thinking[0]["text"] == "the settled words of a finished block"

    # One account per agent: the kernel's rows still stand, none of them reset.
    texts = [row["text"] for row in _of(rows, "agent_text")]
    assert "the kernel's own account" in texts
    assert _of(rows, "agent_reset") == []


def test_an_agent_whose_role_names_another_word_is_closed_by_its_slot(tmp_path: Path) -> None:
    """The account's steps are keyed by the slot, not the role that served it.

    The hyperparam slot is served by the ``optix`` role, and a reaper that
    collects the round can close the agent before the SDK writes its result
    file -- a pane that asks the account for ``optix`` waits forever, because
    the account filed the step under ``hyperparam``. The invocation's own id
    carries the slot, and that is the word the account answers to.
    """
    run_dir = tmp_path / "run"
    _slot_invocation(run_dir, "h1", "brief-hyperparam-c[REDACTED]-r[REDACTED]:9bef2c0a9bf84d75", "optix", "s-hyper", [])
    _write_progress(
        run_dir,
        {
            "schema_version": 1,
            "current_stage": "CLOSE",
            "status": "running",
            "updated_at": "2026-11-18T11:00:00+00:00",
            "stages": [
                {
                    "id": "DOMAIN_HYPERPARAM",
                    "status": "done",
                    "visit": 1,
                    "started_at": "2026-11-18T10:40:00+00:00",
                    "finished_at": "2026-11-18T10:59:00+00:00",
                    "reason": "switch_domain",
                    "summary": "agent completed · 提案 1 支 · 声明增量 +52.60% · （c0-r1）",
                    "metrics": {},
                    "steps": [],
                    "outputs": [],
                },
            ],
        },
    )

    buffer = io.StringIO()
    watcher = Watcher(run_dir, Emitter(buffer), fresh=True, poll_seconds=0.01, transcript_grace=0.0)
    watcher.emitter.emit("run_started")
    watcher._poll()

    completed = _of(_rows(buffer), "agent_completed")
    assert completed, "the account closes the agent the result file never did"
    assert completed[0]["finalText"] == "agent completed · 提案 1 支 · 声明增量 +52.60% · （c0-r1）"


def test_the_closing_step_is_said_even_when_it_lands_after_the_stop(tmp_path: Path) -> None:
    """A closed run writes CLOSE and its stop together at the very end, and the
    stop is what a watch sees first -- the account is a second file and can be
    read a beat too early. The last pass therefore reads until the account
    names CLOSE, then says it: a finished run keeps its closing step."""
    buffer = io.StringIO()
    watcher = Watcher(tmp_path, Emitter(buffer), fresh=True, poll_seconds=0.01, transcript_grace=0.0)

    early = {"current_phase": "hyperparam", "status": "closed", "steps": {"hyperparam": {}}}
    late = {
        "current_phase": "close",
        "status": "closed",
        "steps": {"hyperparam": {}, "close": {"phase": "CLOSE"}},
    }
    reads = [early, early, late]

    def read():
        return reads.pop(0) if reads else late

    watcher._read_progress = read  # type: ignore[method-assign]
    watcher._settle_end(attempts=5, pause=0.0)

    rows = _of(_rows(buffer), "run_progress")

    assert len(rows) == 1, "the account is said once, not once per read"
    assert rows[0]["currentPhase"] == "close"
    assert "close" in rows[0]["steps"]
    assert reads == [], "the reads stop as soon as the account names CLOSE"


def test_a_run_that_never_names_a_closing_step_is_still_said_within_the_bound(tmp_path: Path) -> None:
    """The wait is bounded: a run that ends without a CLOSE stage (a blocked
    stop, a run from before the stage existed) says its last account at once
    rather than holding the watch open."""
    buffer = io.StringIO()
    watcher = Watcher(tmp_path, Emitter(buffer), fresh=True, poll_seconds=0.01, transcript_grace=0.0)

    reads: list[int] = []

    def read():
        reads.append(1)
        return {"current_phase": "baseline", "status": "blocked", "steps": {"baseline": {}}}

    watcher._read_progress = read  # type: ignore[method-assign]
    watcher._settle_end(attempts=3, pause=0.0)

    rows = _of(_rows(buffer), "run_progress")

    assert len(reads) == 4, "bounded: the attempts, plus the read that says it"
    assert len(rows) == 1
    assert rows[0]["status"] == "blocked"


def _quant_doc(**overrides: object) -> dict:
    """A quant workspace state.json as its protocol writes it (quant/v1): the
    same walk the role runtime keeps, rewritten whole after every move, with the
    slot's own two numbers in ``metrics`` and no heartbeat."""
    doc: dict = {
        "schema_version": "1.0",
        "workflow": "quant/v1",
        "run_id": "r001",
        "role_id": "quant",
        "brief_id": "b1",
        "execution_id": "e1",
        "cycle": {"macro_cycle": 0, "invocation_no": 0},
        "attempt": 1,
        "revision": 7,
        "execution_status": "running",
        "domain_status": "round_1 未过门槛，继续 k=12",
        "started_at": "2026-11-28T09:00:00+00:00",
        "updated_at": "2026-11-28T10:00:00+00:00",
        "current_stage": "fp_eval",
        "current_step": "fp_baseline",
        "iteration": 0,
        "candidate_id": "r0-k0-1a2b3c4d",
        "best_candidate_id": None,
        "message": "FP 基线 25.76",
        "stages": [
            {"id": "goal", "status": "completed", "visit": 1},
            {"id": "fp_eval", "status": "running", "visit": 1},
            {"id": "quantize", "status": "pending", "visit": 0},
        ],
        "step_progress": None,
        "metrics": {"baseline": 25.76, "score": None, "best": None, "best_round": None,
                    "loss_pp": None, "layers_total": 24, "layers_reverted": None, "bytes": None},
        "last_command": {"at": "2026-11-28T10:00:00+00:00", "command": "agfsm advance", "exit_code": 0},
        "finalization": {"cleanup": "pending", "delivery_check": "pending"},
        "error": None,
    }
    doc.update(overrides)
    return doc


def _write_quant_account(run_dir: Path, invocation: str, doc: object) -> None:
    workspace = run_dir / "domains" / "quant" / invocation
    workspace.mkdir(parents=True, exist_ok=True)
    (workspace / "state.json").write_text(json.dumps(doc), encoding="utf-8")


def test_the_quant_account_is_said_with_its_own_stages_and_numbers(tmp_path: Path) -> None:
    """The quant agent's own words, taken where its protocol writes them: one
    row, whole, carrying the stages it walked in the projection's words and the
    two numbers the slot is about."""
    _write_quant_account(tmp_path, "c0-r0", _quant_doc())

    rows = _of(_watch_progress(tmp_path)[0], "quant_progress")

    assert len(rows) == 1
    row = rows[0]
    assert row["invocation"] == "c0-r0"
    assert row["executionStatus"] == "running"
    assert row["stage"] == "fp_eval"
    assert row["stages"][1]["key"] == row["stage"]
    assert row["domainStatus"] == "round_1 未过门槛，继续 k=12"
    assert row["step"] == "fp_baseline"
    assert row["heartbeatAt"] == "2026-11-28T10:00:00+00:00"
    assert [stage["id"] for stage in row["stages"]] == ["定目标", "FP 基线", "执行量化"]
    # The protocol says ``completed``; the pane reads the run account's word.
    assert row["stages"][0]["status"] == "done"
    assert row["baseline"] == 25.76
    assert row["best"] is None, "a number or nothing -- a null is its own not-measured-yet"


def test_a_quant_account_without_numbers_says_none_of_them(tmp_path: Path) -> None:
    """``metrics`` may be missing, empty, or hold something that is not a
    number; none of those is a reading, and none of them is an error."""
    _write_quant_account(tmp_path, "c0-r0", _quant_doc(metrics=None))

    row = _of(_watch_progress(tmp_path)[0], "quant_progress")[0]

    assert row["baseline"] is None
    assert row["best"] is None


@pytest.mark.parametrize("runs_dir", ("runs", ".agfsm-runs"))
def test_a_newer_native_quant_stage_updates_the_pane_before_the_role_reports_it(
    tmp_path: Path, runs_dir: str,
) -> None:
    stages = [
        {"id": "adapt", "status": "running", "visit": 1},
        {"id": "quantize", "status": "completed", "visit": 1},
        {"id": "evaluate", "status": "pending", "visit": 0},
    ]
    doc = _quant_doc(current_stage="adapt", current_step="adapt", stages=stages,
                     started_at="2026-11-28T09:00:00",
                     step_progress={"completed": 2, "total": 3, "unit": "files"})
    _write_quant_account(tmp_path, "c0-r1", doc)
    outer = tmp_path / "domains/quant/c0-r1/state.json"
    native = outer.parent / runs_dir / "quant-c0-r1/state.json"
    native.parent.mkdir(parents=True)
    buffer = io.StringIO()
    watcher = Watcher(tmp_path, Emitter(buffer))
    watcher.state.phase = "DOMAIN_QUANT"
    watcher._emit_quant_state()
    base_mtime = outer.stat().st_mtime_ns

    for run_id, offset in (("another-run", 2), ("quant-c0-r1", -2), ("quant-c0-r1", 2)):
        native.write_text(json.dumps({"flow": "model_quantization", "run_id": run_id, "state": "QUANTIZE"}))
        os.utime(native, ns=(base_mtime, base_mtime + offset * 10**9))
        watcher._emit_quant_state()

    rows = _of(_rows(buffer), "quant_progress")
    assert [row["stage"] for row in rows] == ["adapt", "quantize"]
    live = rows[-1]
    assert live["step"] == "quantize" and live["stages"][1]["status"] == "running"
    assert live["baseline"] == 25.76 and live["best"] is None
    assert live["stepProgress"] is None and live["message"] is None

    _write_quant_account(tmp_path, "c0-r1", {**doc, "current_stage": "evaluate"})
    os.utime(outer, ns=(base_mtime, base_mtime + 3 * 10**9))
    watcher._emit_quant_state()
    assert _of(_rows(buffer), "quant_progress")[-1]["stage"] == "evaluate"


def test_native_quant_stage_can_be_older_than_the_role_report_in_the_current_attempt(tmp_path: Path) -> None:
    started_at = datetime(2026, 12, 11, 6, 16, 46, tzinfo=timezone.utc)
    started_ns = int(started_at.timestamp()) * 10**9
    doc = _quant_doc(
        attempt=2, current_stage="env_quant", current_step="prepare",
        started_at=started_at.isoformat(), updated_at="2026-12-11T06:29:45+00:00",
    )
    _write_quant_account(tmp_path, "c0-r1", doc)
    outer = tmp_path / "domains/quant/c0-r1/state.json"
    outer_ns = started_ns + 20 * 10**9
    os.utime(outer, ns=(outer_ns, outer_ns))
    native = outer.parent / ".agfsm-runs/quant/state.json"
    native.parent.mkdir(parents=True)
    native.write_text(json.dumps({"flow": "model_quantization", "run_id": "quant", "state": "FP_EVAL"}))

    buffer = io.StringIO()
    watcher = Watcher(tmp_path, Emitter(buffer))
    watcher.state.phase = "DOMAIN_QUANT"
    for saved_ns in (started_ns - 1, started_ns):
        os.utime(native, ns=(saved_ns, saved_ns))
        watcher._emit_quant_state()

    rows = _of(_rows(buffer), "quant_progress")
    assert [row["stage"] for row in rows] == ["env_quant", "fp_eval"]
    assert rows[-1]["attempt"] == 2
    assert rows[-1]["heartbeatAt"] == doc["updated_at"]


def _write_quant_eval(
    workspace: Path, task_id: str, operation_id: str, accepted_at: str, progress: int,
) -> Path:
    dispatch = workspace / "evidence/workflow/aisbench/dispatch" / task_id
    dispatch.mkdir(parents=True, exist_ok=True)
    (dispatch / "top_input.json").write_text(json.dumps({
        "task": {"id": task_id, "action": "eval_only"},
    }))
    task = workspace / "a" / task_id
    status = task / "results" / operation_id / "benchmark/outputs/20261211_054853/status_tmp/tmp_gpqa.json"
    status.parent.mkdir(parents=True)
    status.write_text(json.dumps([{"finish_count": progress, "total_count": 198}]))
    (task / "state.json").write_text(json.dumps({
        "task_id": task_id, "operation_id": operation_id, "state": "EXTERNAL_READY", "task_cancelled": False,
    }))
    (task / "results/operation-index.json").write_text(json.dumps({
        "task_id": task_id,
        "operations": {operation_id: {
            "operation_id": operation_id, "kind": "eval", "status": "RUNNING", "time": accepted_at,
        }},
    }))
    return status


def _active_quant_eval_watcher(
    tmp_path: Path, *, step_progress: dict | None = None,
) -> tuple[Path, Watcher, io.StringIO]:
    _write_quant_account(tmp_path, "c0-r1", _quant_doc(
        started_at="2026-12-11T05:00:00Z", current_stage="evaluate",
        step_progress=step_progress,
    ))
    workspace = tmp_path / "domains/quant/c0-r1"
    native = workspace / ".agfsm-runs/quant/state.json"
    native.parent.mkdir(parents=True)
    native.write_text(json.dumps({"flow": "model_quantization", "run_id": "quant", "state": "EVALUATE"}))
    entered = datetime(2026, 12, 11, 5, 44, 18, tzinfo=timezone.utc).timestamp()
    os.utime(native, (entered, entered))
    buffer = io.StringIO()
    watcher = Watcher(tmp_path, Emitter(buffer))
    watcher.state.phase = "DOMAIN_QUANT"
    return workspace, watcher, buffer


def test_quant_progress_counts_the_active_eval_and_holds_it_during_partial_writes(tmp_path: Path) -> None:
    workspace, watcher, buffer = _active_quant_eval_watcher(tmp_path)
    first = _write_quant_eval(workspace, "q3-acc1", "a" * 32, "2026-12-11T05:48:36Z", 195)
    watcher._emit_quant_state()
    for partial in ("[", '[{"finish_count":true,"total_count":198}]', '[{"finish_count":199,"total_count":198}]'):
        first.write_text(partial)
        watcher._emit_quant_state()
    first.write_text('[{"finish_count":196,"total_count":198}]')
    watcher._emit_quant_state()

    # A new operation on the same task has no count until it writes its own.
    next_eval = _write_quant_eval(workspace, "q3-acc1", "b" * 32, "2026-12-11T06:48:36Z", 0)
    next_eval.unlink()
    watcher._emit_quant_state()

    rows = _of(_rows(buffer), "quant_progress")
    assert [row["stepProgress"] for row in rows] == [
        {"completed": 195, "total": 198, "unit": "samples"},
        {"completed": 196, "total": 198, "unit": "samples"},
        None,
    ]
    assert all(row["stage"] == "evaluate" and row["baseline"] == 25.76 for row in rows)


def test_quant_progress_excludes_previous_stage_and_rejects_ambiguous_active_evals(tmp_path: Path) -> None:
    workspace, watcher, buffer = _active_quant_eval_watcher(tmp_path)
    _write_quant_eval(workspace, "q2-acc1", "a" * 32, "2026-12-11T05:00:00Z", 198)
    _write_quant_eval(workspace, "q3-acc1", "b" * 32, "2026-12-11T05:48:36Z", 5)
    watcher._emit_quant_state()
    _write_quant_eval(workspace, "q4-acc1", "c" * 32, "2026-12-11T05:50:00Z", 0)
    watcher._emit_quant_state()

    rows = _of(_rows(buffer), "quant_progress")
    assert [row["stepProgress"] for row in rows] == [
        {"completed": 5, "total": 198, "unit": "samples"},
        None,
    ]


def test_quant_progress_keeps_same_stage_protocol_progress_without_a_native_count(tmp_path: Path) -> None:
    progress = {"completed": 23, "total": 198, "unit": "samples"}
    _, watcher, buffer = _active_quant_eval_watcher(tmp_path, step_progress=progress)
    watcher._emit_quant_state()
    assert _of(_rows(buffer), "quant_progress")[-1]["stepProgress"] == progress


def test_only_the_quant_protocols_own_file_is_said(tmp_path: Path) -> None:
    """The workspace may hold another account's file; the workflow stamp is the
    word that says whose it is, and only quant's own is this channel's."""
    foreign = _quant_doc(workflow="kernel/v1")
    _write_quant_account(tmp_path, "c0-r0", foreign)

    assert _of(_watch_progress(tmp_path)[0], "quant_progress") == []


def test_the_quant_invocation_that_wrote_last_is_the_one_said(tmp_path: Path) -> None:
    """Its protocol keeps no heartbeat: ``updated_at`` is the liveness word, so
    the freshest write is the invocation the pane reads."""
    _write_quant_account(
        tmp_path,
        "c0-r0",
        _quant_doc(current_stage="quantize", updated_at="2026-11-28T09:30:00+00:00"),
    )
    _write_quant_account(tmp_path, "c0-r1", _quant_doc())

    rows = _of(_watch_progress(tmp_path)[0], "quant_progress")

    assert len(rows) == 1
    assert rows[0]["invocation"] == "c0-r1"


def test_a_run_with_no_quant_workspace_says_nothing(tmp_path: Path) -> None:
    assert _of(_watch_progress(tmp_path)[0], "quant_progress") == []


def test_final_compose_warnings_reach_pane_without_marking_failure(tmp_path: Path) -> None:
    rows = _watch_once(tmp_path, [
        _task_done(1, "t1", "final.compose", warnings=["hyperparam：已忽略 HCCL_IF_IP", "quant：已忽略 NPU_VISIBLE_DEVICES"]),
        _task_done(2, "t2", "final.compose", warnings=[]),
    ])
    assert [row["message"] for row in _of(rows, "bridge_warning")] == [
        "FINAL_BENCH hyperparam：已忽略 HCCL_IF_IP", "FINAL_BENCH quant：已忽略 NPU_VISIBLE_DEVICES",
    ]
    assert [r["status"] for r in _of(rows, "task_finished")] == ["succeeded", "succeeded"]


def test_accuracy_truncation_warning_emits_bridge_warning(tmp_path: Path) -> None:
    from bridge.projection import control_event

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    events = control_event(
        {
            "seq": 10,
            "type": "task_done",
            "phase": "BASELINE",
            "round_no": 1,
            "payload": {
                "task_id": "r001-baseline.aisbench_gpqa-0007",
                "kind": "baseline.aisbench_gpqa",
                "status": "succeeded",
                "elapsed_sec": 12.0,
                "metrics": {
                    "accuracy_pct": 21.21,
                    "truncation_ratio": 0.631313,
                    "truncation_warning": "精度评测有 63.1%（125/198）的case输出被截断，5%以上的case是无效的，应该提高YAML中 aisbench.accuracy_max_out_len 的值",
                },
            },
        }
    )
    assert events[0]["truncationWarning"].startswith("精度评测有 63.1%")

    buffer = io.StringIO()
    watcher = Watcher(run_dir, Emitter(buffer), fresh=True, poll_seconds=0.01)
    watcher._absorb(events[0])
    emitted = [json.loads(line) for line in buffer.getvalue().splitlines() if line.strip()]
    warnings = [item for item in emitted if item.get("kind") == "bridge_warning"]
    assert len(warnings) == 1
    assert "aisbench.accuracy_max_out_len" in warnings[0]["message"]


def test_token_budget_is_said_whole_and_only_on_change(tmp_path: Path) -> None:
    """token 账面:缺账零打扰;落账一行 kind=token_budget;内容未变不重发。"""
    buffer = io.StringIO()
    watcher = Watcher(tmp_path, Emitter(buffer), fresh=True, poll_seconds=0.0)

    # 老 run(无账面):一行不发
    watcher._emit_token_budget()
    assert buffer.getvalue() == ""

    # 落账:整档一行,字段与 meter 账面对齐
    state = tmp_path / "state"
    state.mkdir(parents=True)
    (state / "token-usage.json").write_text(json.dumps({
        "version": 1,
        "budget": {"effective_tokens": 10000, "spent_tokens": 1234,
                   "remaining_tokens": 8766, "exhausted": False},
        "inflight_tokens": 0, "accounting_scope": "output_estimated",
        "meter_error": None, "per_role": {"kernel": 1234},
        "sessions": {}, "files": {}, "pending_thinking": {},
        "calibration": {"output_chars_per_token": 2.6, "samples": 0},
        "updated_at": "2026-12-10T00:16:40+00:00",
    }), encoding="utf-8")
    watcher._emit_token_budget()
    rows = [json.loads(line) for line in buffer.getvalue().splitlines() if line.strip()]
    assert len(rows) == 1
    row = rows[0]
    assert row["kind"] == "token_budget"
    assert row["spentTokens"] == 1234
    assert row["effectiveTokens"] == 10000
    assert row["remainingTokens"] == 8766
    assert row["exhausted"] is False
    assert row["accountingScope"] == "output_estimated"
    assert row["perRole"] == {"kernel": 1234}

    # 内容未变:不重发(整档去重,同 _emit_quant_state 纪律)
    watcher._emit_token_budget()
    assert len(buffer.getvalue().splitlines()) == 1

    # 账面变化:整档重发
    data = json.loads((state / "token-usage.json").read_text(encoding="utf-8"))
    data["budget"]["spent_tokens"] = 2468
    (state / "token-usage.json").write_text(json.dumps(data), encoding="utf-8")
    watcher._emit_token_budget()
    rows = [json.loads(line) for line in buffer.getvalue().splitlines() if line.strip()]
    assert len(rows) == 2
    assert rows[-1]["spentTokens"] == 2468


def test_token_budget_bad_shapes_are_silence_not_errors(tmp_path: Path) -> None:
    """坏 JSON/坏形状/缺键:安静跳过,不炸 watcher(观察面 fail-open)。"""
    state = tmp_path / "state"
    state.mkdir(parents=True)
    for content in ("not-json", '{"version": 2}', '{"version": 1, "budget": null}',
                    '{"version": 1, "budget": {"spent_tokens": null}}'):
        (state / "token-usage.json").write_text(content, encoding="utf-8")
        buffer = io.StringIO()
        watcher = Watcher(tmp_path, Emitter(buffer), fresh=True, poll_seconds=0.0)
        watcher._emit_token_budget()
        assert buffer.getvalue() == ""
# ----------------------------------------------------- the slot ledger


def _write_ledger(run_dir: Path, doc: object) -> None:
    """The slot ledger, where the executors write it: ``state/agent-runtime.json``
    at the run root. A string writes a broken file -- never an error, the run
    simply says nothing."""
    path = run_dir / "state" / "agent-runtime.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        doc if isinstance(doc, str) else json.dumps(doc, ensure_ascii=False),
        encoding="utf-8",
    )


def _ledger_doc(**overrides: object) -> dict:
    doc: dict = {
        "run": "tuner-x",
        "updated_at": "2026-12-08T10:00:00+00:00",
        "slots": {
            "quant": {
                "slot": "quant",
                "phase": "delivered",
                "attempt": 1,
                "agent_status": "completed",
                "detail": "agent 交卷（completed） · 提案 1 支",
                "proposals": 1,
                "workspace": "domains/quant/c0-r1",
                "updated_at": "2026-12-02T18:07:41+00:00",
            },
        },
    }
    doc.update(overrides)
    return doc


def _quant_workspace_state(run_dir: Path, doc: dict) -> None:
    workspace = run_dir / "domains" / "quant" / "c0-r1"
    workspace.mkdir(parents=True, exist_ok=True)
    (workspace / "state.json").write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")


def test_the_slot_ledger_is_said_one_row_per_slot(tmp_path: Path) -> None:
    """The executors' ledger, said whole: one row per slot, the coarse phase,
    the attempt, and the words the entry carries."""
    _write_ledger(tmp_path, _ledger_doc())

    rows = _of(_watch_progress(tmp_path)[0], "runtime_ledger")

    assert len(rows) == 1
    row = rows[0]
    assert row["updatedAt"] == "2026-12-08T10:00:00+00:00"
    assert len(row["slots"]) == 1
    slot = row["slots"][0]
    assert slot["slot"] == "quant"
    assert slot["phase"] == "delivered"
    assert slot["attempt"] == 1
    assert slot["agentStatus"] == "completed"
    assert slot["detail"] == "agent 交卷（completed） · 提案 1 支"
    assert slot["proposals"] == 1


def test_the_ledger_row_carries_the_agents_own_progress(tmp_path: Path) -> None:
    """When the slot's agent keeps an account of its own (the workspace
    state.json its protocol writes), the row says its summary: the stages
    walked, the step it stands on, its own words. This is the "做到哪一步"
    the ledger row exists for."""
    _write_ledger(tmp_path, _ledger_doc())
    _quant_workspace_state(
        tmp_path,
        {
            "workflow": "quant/v1",
            "execution_status": "completed",
            "current_stage": "summary",
            "message": "round_1 W8A8 量化达标（loss 0.0pp）",
            "stages": [
                {"id": "goal", "status": "completed", "visit": 1},
                {"id": "quantize", "status": "completed", "visit": 1},
                {"id": "summary", "status": "completed", "visit": 1},
            ],
        },
    )

    row = _of(_watch_progress(tmp_path)[0], "runtime_ledger")[0]
    progress = row["slots"][0]["agentProgress"]

    assert progress["done"] == 3
    assert progress["total"] == 3
    assert progress["stage"] == "summary"
    assert progress["status"] == "completed"
    assert progress["message"] == "round_1 W8A8 量化达标（loss 0.0pp）"


def test_a_ledger_without_a_protocol_workspace_says_no_progress(tmp_path: Path) -> None:
    """A slot the ledger points at a workspace that keeps no account (a
    non-protocol domain, an agent dead before its first move) says the slot
    and nothing beside it -- missing is not an error."""
    _write_ledger(tmp_path, _ledger_doc())

    row = _of(_watch_progress(tmp_path)[0], "runtime_ledger")[0]

    assert row["slots"][0]["agentProgress"] is None


def test_a_failed_ledger_slot_carries_its_death(tmp_path: Path) -> None:
    """A failed slot's row carries the error class and the words: the pane
    reads the why from the row, not by opening files."""
    _write_ledger(
        tmp_path,
        _ledger_doc(slots={
            "kernel": {
                "slot": "kernel",
                "phase": "failed",
                "attempt": 2,
                "error_class": "script_failed",
                "error": "插件进程退出但未交回账件（pid=555，result.json 不在场）",
                "updated_at": "2026-12-02T15:30:00+00:00",
            },
        }),
    )

    row = _of(_watch_progress(tmp_path)[0], "runtime_ledger")[0]
    slot = row["slots"][0]

    assert slot["phase"] == "failed"
    assert slot["errorClass"] == "script_failed"
    assert "pid=555" in slot["error"]


def test_a_run_without_a_ledger_says_nothing(tmp_path: Path) -> None:
    """Executors older than the ledger write no file: the watch is exactly as
    before -- no row, no error."""
    assert _of(_watch_progress(tmp_path)[0], "runtime_ledger") == []


def test_a_broken_ledger_file_says_nothing(tmp_path: Path) -> None:
    _write_ledger(tmp_path, "{not json")

    assert _of(_watch_progress(tmp_path)[0], "runtime_ledger") == []


def test_an_unchanged_ledger_is_not_said_twice(tmp_path: Path) -> None:
    """The ledger is said whole on every change, and only on a change: two
    polls over one file say it once, the same discipline the progress
    account lives by."""
    _write_ledger(tmp_path, _ledger_doc())
    events, _ = _watch_progress(tmp_path, polls=2)

    assert len(_of(events, "runtime_ledger")) == 1


def test_runtime_decisions_survive_attach_and_reset_on_quant_reentry(tmp_path: Path) -> None:
    from bridge.projection import control_event

    watcher = Watcher(tmp_path, Emitter(io.StringIO()), fresh=False)

    def apply(kind: str, **payload: object) -> None:
        for row in control_event({'type': kind, 'payload': payload}):
            watcher._absorb(row)

    apply('domain_agent_skipped', slot='hyperparam', reason='user_specified')
    decision = {'from': 'DOMAIN_QUANT', 'to': 'DOMAIN_KERNEL', 'reason': 'switch_domain'}
    apply('phase_decision', **decision)
    assert not watcher.state.as_event().get('quantFallback')
    apply('phase_decision', **decision, predicate_inputs={'result_status': 'needs_input'})
    assert watcher.state.as_event()['quantFallback'] == 'DOMAIN_KERNEL'
    assert watcher.state.as_event()['skippedDomains'] == ['hyperparam']
    assert watcher.state.as_event()['domainChain']['skipped'] == ['hyperparam']
    apply('phase_decision', to='DOMAIN_QUANT')
    assert not watcher.state.as_event().get('quantFallback')
    apply('phase_decision', to='BLOCKED')
    assert watcher.state.as_event()['blockedFrom'] == 'DOMAIN_QUANT'
    assert watcher.state.as_event()['domainChain']['active'] == 'DOMAIN_QUANT'
