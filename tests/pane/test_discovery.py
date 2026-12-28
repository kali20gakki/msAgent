"""Who an invocation is, and where its transcript lives -- without guessing either."""

from __future__ import annotations

import json
from pathlib import Path

from bridge.discovery import (
    InvocationIndex,
    is_trace_writing,
    project_dir_from,
    project_dir_from_cwd,
    project_dir_of_run,
    redacted_skeleton,
    scan_cwd_hint,
    scan_transcript_hint,
    transcript_by_skeleton,
    transcript_of,
    transcript_paths,
)
from conftest import FIXTURE_RUN

ROOT_ID = "25a0da5bfb7b46eb9ab6f25b56393b84"
NESTED_REVIEWER = "f4ccc86e6606434ab2f5125f78a18f40"
FINAL_REVIEWER = "4e2656286dfb4082be34bc205140f8e6"


def test_the_fixture_holds_five_invocations_with_one_root() -> None:
    found = InvocationIndex(FIXTURE_RUN).refresh()

    assert len(found) == 5
    roots = [item for item in found if item.is_root]
    assert [item.invocation_id for item in roots] == [ROOT_ID]
    assert roots[0].role == "test-main"


def test_two_reviewers_with_the_same_role_stay_two_instances() -> None:
    found = {item.invocation_id: item for item in InvocationIndex(FIXTURE_RUN).refresh()}

    first = found[FINAL_REVIEWER]
    nested = found[NESTED_REVIEWER]

    assert first.role == nested.role == "test-reviewer"
    assert first.invocation_id != nested.invocation_id
    assert nested.parent_invocation_id != first.parent_invocation_id, "a role name is not an instance key"


def test_the_nested_reviewer_hangs_under_the_optimizer() -> None:
    found = {item.invocation_id: item for item in InvocationIndex(FIXTURE_RUN).refresh()}
    nested = found[NESTED_REVIEWER]
    parent = found[nested.parent_invocation_id or ""]

    assert parent.role == "test-optimizer"
    assert parent.parent_invocation_id == ROOT_ID


def test_a_session_name_and_agent_id_come_from_session_json() -> None:
    found = {item.invocation_id: item for item in InvocationIndex(FIXTURE_RUN).refresh()}

    assert found[ROOT_ID].session_id == "11446093-7899-4eed-a1eb-fa00c13c14e1"
    assert found[ROOT_ID].agent_id is None, "the root runs as the session itself"
    assert found[FINAL_REVIEWER].agent_id == "a0f9bf2c72ca097c4"


def test_a_finished_invocation_carries_its_verdict_text() -> None:
    found = {item.invocation_id: item for item in InvocationIndex(FIXTURE_RUN).refresh()}

    assert found[ROOT_ID].status == "completed"
    assert "synthetic" in found[ROOT_ID].final_text.lower() or found[ROOT_ID].final_text


def test_the_transcript_path_is_the_one_the_trace_names() -> None:
    found = {item.invocation_id: item for item in InvocationIndex(FIXTURE_RUN).refresh()}
    hint = scan_transcript_hint(found[FINAL_REVIEWER].trace_dir / "events.jsonl")

    assert hint is not None
    path, session = hint
    assert path.endswith("transcripts/11446093-7899-4eed-a1eb-fa00c13c14e1.jsonl")
    assert session == "11446093-7899-4eed-a1eb-fa00c13c14e1"


def test_the_project_directory_is_read_off_the_root_transcript_path() -> None:
    project = project_dir_from("/home/x/.claude/projects/-p-abc/1144.jsonl", "1144")

    assert project == Path("/home/x/.claude/projects/-p-abc")


def test_a_subagent_transcript_sits_under_its_session() -> None:
    path = transcript_paths("/projects/p", "1144", "a0f9")

    assert path == Path("/projects/p/1144/subagents/agent-a0f9.jsonl")
    assert transcript_paths("/projects/p", "1144") == Path("/projects/p/1144.jsonl")


def test_a_subagent_transcript_path_implies_the_project_directory() -> None:
    path = "/home/x/.claude/projects/-p-abc/1144/subagents/agent-a0f9.jsonl"

    assert project_dir_from(path, "1144") == Path("/home/x/.claude/projects/-p-abc")


def test_only_a_record_that_names_a_transcript_is_a_hint() -> None:
    assert transcript_of({"type": "tool_request", "value": {"name": "Read"}}) is None

    hint = transcript_of(
        {
            "type": "tool_result",
            "value": {"transcript_path": "/p/1144.jsonl", "session_id": "1144"},
        }
    )

    assert hint == ("/p/1144.jsonl", "1144")


def test_an_invocation_without_input_json_is_not_an_invocation(tmp_path: Path) -> None:
    empty = tmp_path / "kernel" / "c0-r1" / "slot" / "agent-sdk" / "invocations" / "deadbeef"
    empty.mkdir(parents=True)
    (empty / "session.json").write_text("{}")

    assert InvocationIndex(tmp_path).refresh() == []


def test_an_index_reads_a_changed_invocation_again(tmp_path: Path) -> None:
    directory = tmp_path / "agent-sdk" / "invocations" / "h1"
    directory.mkdir(parents=True)
    (directory / "input.json").write_text(
        json.dumps({"invocation_id": "i1", "role_id": "test-main", "parent_invocation_id": None})
    )

    index = InvocationIndex(tmp_path)
    assert index.refresh()[0].status is None

    (directory / "result.json").write_text(json.dumps({"status": "completed", "text": "done"}))

    refreshed = index.refresh()
    assert refreshed[0].status == "completed"
    assert refreshed[0].final_text == "done"


def _init_record(cwd: str) -> dict:
    return {"type": "SystemMessage", "value": {"subtype": "init", "data": {"cwd": cwd}}}


def test_a_run_id_with_dots_is_encoded_before_it_is_looked_for(tmp_path: Path) -> None:
    """A run id like `tuner-Qwen3-0.6B-…` is not in the filed name as itself.

    Claude Code files the session under the encoding of its cwd, and that turns
    the dot into a dash: the directory the run really made is
    `…-tuner-Qwen3-0-6B-…-kernel-c0-r1`, which the raw run id never matches --
    and every pane read the redacted trace instead of the transcript.
    """
    run_dir = tmp_path / "artifacts" / "plugin-runs" / "tuner-Qwen3-0.6B-20261118-081454"
    run_dir.mkdir(parents=True)
    projects = tmp_path / "claude-home" / "projects"
    filed = projects / "-workspace-msagent-artifacts-plugin-runs-tuner-Qwen3-0-6B-20261118-081454-kernel-c0-r1"
    filed.mkdir(parents=True)

    assert project_dir_of_run(run_dir, root=projects) == filed


def test_a_run_name_two_projects_share_is_no_answer(tmp_path: Path) -> None:
    run_dir = tmp_path / "artifacts" / "plugin-runs" / "tuner-Qwen3-0.6B-20261118-081454"
    run_dir.mkdir(parents=True)
    projects = tmp_path / "claude-home" / "projects"
    for suffix in ("kernel-c0-r1", "kernel-c1-r1"):
        (projects / f"-path-tuner-Qwen3-0-6B-20261118-081454-{suffix}").mkdir(parents=True)

    assert project_dir_of_run(run_dir, root=projects) is None


def test_a_run_without_a_project_directory_finds_none(tmp_path: Path) -> None:
    run_dir = tmp_path / "artifacts" / "plugin-runs" / "tuner-Qwen3-0.6B-20261118-081454"
    run_dir.mkdir(parents=True)

    assert project_dir_of_run(run_dir, root=tmp_path / "claude-home" / "projects") is None
    assert project_dir_of_run(run_dir, root=tmp_path / "not-there") is None


def test_a_cwd_is_encoded_the_way_claude_code_files_it(tmp_path: Path) -> None:
    assert project_dir_from_cwd("/Users/x/Desktop/msagent-plugin/msagent", root=tmp_path) == (
        tmp_path / "-Users-x-Desktop-msagent-plugin-msagent"
    )

    # A dot in the path is its own `-`, which is why `~/.claude/...` reads `--claude`.
    assert project_dir_from_cwd("/Users/x/.claude/skills", root=tmp_path) == (
        tmp_path / "-Users-x--claude-skills"
    )


def test_the_cwd_hint_is_the_sessions_own_init_record(tmp_path: Path) -> None:
    trace = tmp_path / "events.jsonl"
    trace.write_text(
        json.dumps({"type": "AssistantMessage", "value": {"content": [{"text": "hi"}]}})
        + "\n"
        + json.dumps(_init_record("/work/here"))
        + "\n"
    )

    assert scan_cwd_hint(trace) == "/work/here"


def test_a_trace_without_an_init_record_names_no_cwd(tmp_path: Path) -> None:
    trace = tmp_path / "events.jsonl"
    trace.write_text(json.dumps({"type": "tool_request", "value": {"name": "Skill"}}) + "\n")

    assert scan_cwd_hint(trace) is None
    assert is_trace_writing(trace) is True


def test_an_empty_trace_is_not_writing_yet(tmp_path: Path) -> None:
    trace = tmp_path / "events.jsonl"
    trace.write_text("")

    assert is_trace_writing(trace) is False


def test_a_trace_that_is_not_there_names_nothing(tmp_path: Path) -> None:
    assert scan_cwd_hint(tmp_path / "absent.jsonl") is None


def test_a_redacted_id_is_a_skeleton_of_the_real_one() -> None:
    """The run's own copies redact each digit; the letters and layout survive."""
    skeleton = redacted_skeleton("5c5b4[REDACTED]f4-c[REDACTED]a[REDACTED]-4a29-afd7-8674[REDACTED]732d77e")

    assert skeleton is not None
    assert skeleton.fullmatch("5c5b40f4-c1a1-4a29-afd7-86741732d77e")
    assert skeleton.fullmatch("5c5b49f4-c7a7-4a29-afd7-86749732d77e"), "digits are free"
    assert skeleton.fullmatch("f7fa402e-0dbb-4e6f-81a2-b8c735aa2014") is None, "letters are not"
    assert skeleton.fullmatch("5c5b40f4-c1a1-4a29-afd7-86741732d77ee") is None, "length is not"

    assert redacted_skeleton("5c5b40f4-c1a1") is None, "a real id names itself"
    assert redacted_skeleton(None) is None
    assert redacted_skeleton("") is None


def test_a_skeleton_finds_the_transcript_it_stands_for(tmp_path: Path) -> None:
    project = tmp_path / "projects" / "-tmp-run-kernel-c0-r1"
    session = "5c5b40f4-c1a1-4a29-afd7-86741732d77e"
    other = "f7fa402e-0dbb-4e6f-81a2-b8c735aa2014"
    (project / session / "subagents").mkdir(parents=True)
    (project / f"{session}.jsonl").write_text("")
    (project / f"{other}.jsonl").write_text("")
    (project / session / "subagents" / "agent-a8f8df55f71576f25.jsonl").write_text("")

    root = transcript_by_skeleton(project, "5c5b4[REDACTED]f4-c[REDACTED]a[REDACTED]-4a29-afd7-8674[REDACTED]732d77e")

    assert root is not None and root.name == f"{session}.jsonl"

    child = transcript_by_skeleton(
        project,
        "5c5b4[REDACTED]f4-c[REDACTED]a[REDACTED]-4a29-afd7-8674[REDACTED]732d77e",
        "a8f8df55f7[REDACTED]576f25",
    )

    assert child is not None and child.name == "agent-a8f8df55f71576f25.jsonl"

    assert transcript_by_skeleton(project, "no-such[REDACTED]id") is None
    assert transcript_by_skeleton(project, "5c5b40f4-c1a1-4a29-afd7-86741732d77e") is None, "a real id is matched exactly, not by skeleton"
    assert is_trace_writing(tmp_path / "absent.jsonl") is False
