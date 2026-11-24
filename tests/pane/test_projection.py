"""What one record means: the run's own events, an SDK trace, a Claude transcript."""

from __future__ import annotations

import json

from bridge.protocol import MAX_TEXT, clip
from bridge.projection import (
    agent_handback,
    control_event,
    tool_output,
    tool_result_summary,
    tool_summary,
    trace_event,
    transcript_event,
    unwrap_report,
)
from conftest import FIXTURE_RUN


def test_a_phase_decision_names_the_phase_it_moved_to() -> None:
    rows = control_event(
        {
            "seq": 5,
            "type": "phase_decision",
            "phase": "PREFLIGHT",
            "round_no": 1,
            "payload": {"from": "INIT", "to": "PREFLIGHT", "outer": "PRELUDE", "reason": "intent_ready"},
        }
    )

    assert rows[0]["kind"] == "run_phase"
    assert rows[0]["phase"] == "PREFLIGHT"
    assert rows[0]["outer"] == "PRELUDE"
    assert rows[0]["round"] == 1


def test_a_task_done_carries_its_status_and_error() -> None:
    rows = control_event(
        {
            "seq": 9,
            "type": "task_done",
            "phase": "KERNEL",
            "round_no": 2,
            "payload": {"task_id": "r002-op.plan-0007", "kind": "op.plan", "status": "failed", "error": "args_incomplete"},
        }
    )

    row = rows[0]

    assert (row["kind"], row["taskId"], row["status"]) == ("task_finished", "r002-op.plan-0007", "failed")
    assert row["error"] == "args_incomplete"


def test_a_bench_round_carries_its_own_repeat_and_reading() -> None:
    rows = control_event(
        {
            "seq": 11,
            "type": "task_done",
            "phase": "BASELINE",
            "round_no": 1,
            "payload": {
                "task_id": "r001-bench.perf-0010",
                "kind": "bench.perf",
                "status": "succeeded",
                "elapsed_sec": 240.5,
                "metrics": {
                    "repeat": 2,
                    "throughput": 941.2882,
                    "stable_sample_count": 12,
                    "failed_requests": 3,
                },
            },
        }
    )

    row = rows[0]

    assert row["repeat"] == 2
    assert row["throughput"] == 941.2882
    assert row["load"] == ""
    assert (row["samples"], row["failedRequests"]) == (12, 3)


def test_a_collect_task_carries_the_load_it_worked_on() -> None:
    rows = control_event(
        {
            "seq": 21,
            "type": "task_done",
            "payload": {
                "task_id": "r003-profile.collect-0018",
                "kind": "profile.collect",
                "status": "succeeded",
                "metrics": {"load": "decode_128", "raw_dir": "/run/profiling/decode_128/raw"},
            },
        }
    )

    assert rows[0]["load"] == "decode_128"


def test_a_parse_task_names_its_load_by_the_directory_it_wrote() -> None:
    rows = control_event(
        {
            "seq": 22,
            "type": "task_done",
            "payload": {
                "task_id": "r003-profile.parse-0019",
                "kind": "profile.parse",
                "status": "succeeded",
                "metrics": {
                    "output_dir": "/run/profiling/decode_128/raw/rank0_1715/ASCEND_PROFILER_OUTPUT",
                },
            },
        }
    )

    assert rows[0]["load"] == "decode_128", "a parse names no load itself; its output directory does"


def test_a_plan_task_carries_how_many_loads_it_planned() -> None:
    rows = control_event(
        {
            "seq": 20,
            "type": "task_done",
            "payload": {
                "task_id": "r003-profile.plan-0017",
                "kind": "profile.plan",
                "status": "succeeded",
                "metrics": {"loads": 2, "window_seconds": 30},
            },
        }
    )

    assert rows[0]["loads"] == 2


def test_a_task_done_without_measures_says_none_of_them() -> None:
    rows = control_event(
        {"type": "task_done", "payload": {"task_id": "t", "kind": "bench.golden", "status": "succeeded"}}
    )

    row = rows[0]

    assert (row["repeat"], row["throughput"], row["load"], row["loads"]) == (None, None, "", None)
    assert (row["samples"], row["failedRequests"]) == (None, None)


def test_a_record_the_pane_does_not_know_is_ignored() -> None:
    assert control_event({"type": "run_format_migrated", "payload": {}}) == []


def test_a_stop_carries_its_reason() -> None:
    rows = control_event({"type": "run_stopped", "phase": "CLOSE", "payload": {"reason": "closed", "detail": "stop_exhausted"}})

    assert rows[0]["kind"] == "run_stopped"
    assert (rows[0]["reason"], rows[0]["detail"]) == ("closed", "stop_exhausted")


def test_a_transcript_text_block_becomes_one_agent_text() -> None:
    rows = transcript_event(
        {
            "type": "assistant",
            "timestamp": "2026-11-16T10:46:17.940Z",
            "message": {"role": "assistant", "content": [{"type": "text", "text": "I'll start with dispatch."}]},
        },
        invocation_id="inv-1",
        agent_id=None,
    )

    assert rows == [
        {
            "kind": "agent_text",
            "invocationId": "inv-1",
            "agentId": None,
            "text": "I'll start with dispatch.",
            # The address a growing partial row is committed by: this record
            # named no message id, and the block sat first in the array.
            "msgId": "",
            "blockIndex": 0,
            "at": "2026-11-16T10:46:17.940Z",
        }
    ]


def test_a_tool_use_and_its_result_are_two_events_with_one_id() -> None:
    use = transcript_event(
        {
            "type": "assistant",
            "message": {
                "content": [
                    {
                        "type": "tool_use",
                        "id": "call_00_x",
                        "name": "Read",
                        "input": {"file_path": "/repo/msagent/src/msagent/tuner_orchestrator/cli.py"},
                    }
                ]
            },
        },
        invocation_id="inv-1",
        agent_id="a9b3",
    )

    result = transcript_event(
        {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "call_00_x"}]}},
        invocation_id="inv-1",
        agent_id="a9b3",
    )

    assert use[0]["kind"] == "tool_started"
    assert use[0]["tool"] == "Read"
    assert use[0]["summary"] == "/repo/msagent/src/msagent/tuner_orchestrator/cli.py", (
        "a path is the path the tool was given; the row never shortens it to its last parts"
    )
    assert result[0]["kind"] == "tool_finished"
    assert result[0]["toolUseId"] == use[0]["toolUseId"]


def test_a_path_under_the_working_directory_is_shown_relative() -> None:
    rows = transcript_event(
        {
            "type": "assistant",
            "cwd": "/repo/msagent/src",
            "message": {
                "content": [
                    {
                        "type": "tool_use",
                        "id": "call_00_y",
                        "name": "Read",
                        "input": {"file_path": "/repo/msagent/src/msagent/tuner_orchestrator/cli.py"},
                    }
                ]
            },
        },
        invocation_id="inv-1",
        agent_id="a9b3",
    )

    assert rows[0]["summary"] == "/repo/msagent/src/msagent/tuner_orchestrator/cli.py", (
        "the row shows the aim the tool was given, not a form of it the pane invented"
    )
    assert rows[0]["detail"] == "", "the row already shows the whole aim; nothing is left to open"


def test_a_path_outside_the_working_directory_stays_absolute() -> None:
    rows = transcript_event(
        {
            "type": "assistant",
            "cwd": "/repo/msagent/artifacts/runs/x/kernel/c0-r1/workspace",
            "message": {
                "content": [
                    {
                        "type": "tool_use",
                        "id": "call_00_z",
                        "name": "Read",
                        "input": {"file_path": "/repo/msagent/artifacts/runs/x/kernel/c0-r1/tuner-test/agent.md"},
                    }
                ]
            },
        },
        invocation_id="inv-1",
        agent_id="a9b3",
    )

    assert rows[0]["summary"] == "/repo/msagent/artifacts/runs/x/kernel/c0-r1/tuner-test/agent.md", (
        "outside the cwd there is no honest relative form, so the whole path is the row"
    )
    assert rows[0]["detail"] == "", "the row already shows the whole aim; nothing is left to open"


def test_an_agent_tool_names_what_it_dispatches() -> None:
    rows = transcript_event(
        {
            "type": "assistant",
            "message": {
                "content": [
                    {
                        "type": "tool_use",
                        "id": "call_00_y",
                        "name": "Agent",
                        "input": {"description": "Run hotspot analysis", "prompt": "x" * 5000},
                    }
                ]
            },
        },
        invocation_id="inv-1",
        agent_id=None,
    )

    assert rows[0]["summary"] == "Run hotspot analysis"


def test_a_secret_never_reaches_a_summary() -> None:
    summary = tool_summary("Bash", {"command": "curl -H 'Authorization: Bearer sk-abc123' https://example.invalid"})

    assert "sk-abc123" not in summary
    assert summary.startswith("curl -H")


def test_a_measured_number_is_not_read_as_a_secret() -> None:
    """The domain writes "Token Throughput" all day; scrubbing on the word hid it.

    A pane that draws "[redacted]" where the run's own throughput was written is
    worse than no pane -- that number is why the run is watched at all.
    """
    text = clip(
        "| Token Throughput | stable | 944.5053 token/s |"
        " cannbot 三来源映射 | basic information about the CSV",
        MAX_TEXT,
    )

    assert "[redacted]" not in text
    assert "Token Throughput" in text
    assert "944.5053 token/s" in text


def test_a_bearer_header_inside_free_text_is_still_scrubbed() -> None:
    text = clip("curl -H 'Authorization: Bearer sk-abc123' https://example.invalid", MAX_TEXT)

    assert "sk-abc123" not in text
    assert "[redacted]" in text


def test_an_mcp_input_is_drawn_as_the_pairs_the_native_row_draws() -> None:
    # The native MCP row prints `key: value` for each input key, the value
    # JSON-encoded -- a scalar stays short, and a blob is still one entry.
    aimed = tool_summary("mcp__role_867df52a1ed7__get_analyst_fixture", {"_sdk_call": "tuner-test-analyst"})
    blob = tool_summary("mcp__role_b1d52c9f3eb4__get_optimizer_fixture", {"_sdk_call": '{"role_id": "test-optimizer"}'})
    empty = tool_summary("mcp__role_867df52a1ed7__get_analyst_fixture", {})

    assert aimed == '_sdk_call: "tuner-test-analyst"'
    assert blob == '_sdk_call: "{\\"role_id\\": \\"test-optimizer\\"}"'
    assert empty == "", "an input of no keys draws no parentheses at all"


def test_an_mcp_result_is_shaped_by_the_name_its_call_had() -> None:
    # A transcript's result record names only the id it answers, so the reader
    # carries the names along. Without one the answer fell through to the plain
    # path, and a small JSON answer was cut onto one line -- the native MCP row
    # draws it as `key: value` rows instead.
    seen: dict[str, str] = {}
    call = transcript_event(
        {
            "type": "assistant",
            "message": {
                "content": [
                    {
                        "type": "tool_use",
                        "id": "call_mcp",
                        "name": "mcp__role_867df52a1ed7__get_analyst_fixture",
                        "input": {"_sdk_call": "analyst"},
                    }
                ]
            },
        },
        invocation_id="inv-1",
        agent_id="a9b3",
        tools_used=seen,
    )
    answer = transcript_event(
        {
            "type": "user",
            "message": {
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "call_mcp",
                        "content": [{"type": "text", "text": '{"run_token": "4bb86", "synthetic": true}'}],
                    }
                ]
            },
        },
        invocation_id="inv-1",
        agent_id="a9b3",
        tools_used=seen,
    )

    assert call[0]["tool"] == "mcp__role_867df52a1ed7__get_analyst_fixture"
    assert answer[0]["tool"] == "mcp__role_867df52a1ed7__get_analyst_fixture"
    assert answer[0]["result"].splitlines() == ["run_token: 4bb86", "synthetic: true"]


def test_a_result_carries_the_one_line_and_the_body_the_row_opens() -> None:
    result = transcript_event(
        {
            "type": "user",
            "message": {
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "call_00_x",
                        "content": [
                            {"type": "text", "text": "     1\timport os\n     2\timport sys\n"},
                        ],
                    }
                ]
            },
        },
        invocation_id="inv-1",
        agent_id="a9b3",
    )

    assert result[0]["result"] == "Read 2 lines", (
        "a numbered body is a file read; the native row answers with its count"
    )
    assert result[0]["output"], "the body an opened row shows keeps its own lines"
    assert result[0]["output"].splitlines() == ["1 import os", "2 import sys"]


def test_a_failed_read_says_what_the_native_row_says() -> None:
    rows = transcript_event(
        {
            "type": "user",
            "message": {
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "call_00_x",
                        "is_error": True,
                        "content": "File does not exist. Note: your current working directory is /work",
                    }
                ]
            },
        },
        invocation_id="inv-1",
        agent_id="a9b3",
    )

    assert rows[0]["isError"] is True
    assert rows[0]["result"] == "Error: File does not exist. Note: your current working directory is /work", (
        "an unlabelled tool error is labelled `Error:` the way the native row labels it"
    )


def test_a_tool_error_drops_the_tag_the_model_was_given() -> None:
    rows = transcript_event(
        {
            "type": "user",
            "message": {
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "call_00_x",
                        "is_error": True,
                        "content": "<tool_use_error>File has been modified since read</tool_use_error>",
                    }
                ]
            },
        },
        invocation_id="inv-1",
        agent_id="a9b3",
    )

    assert rows[0]["result"] == "Error: File has been modified since read"


def test_an_mcp_answer_is_drawn_as_the_rows_the_native_row_draws() -> None:
    rows = trace_event(
        {
            "type": "tool_result",
            "time": "t",
            "value": {
                "tool_name": "mcp__application__get_main_fixture",
                "tool_use_id": "call_3",
                "tool_response": '{"run_token": "b89f7d", "hotspots": [{"op": "transpose_copy"}]}',
            },
        },
        invocation_id="inv",
        agent_id=None,
    )

    assert rows[0]["result"].splitlines() == [
        "run_token: b89f7d",
        'hotspots : [{"op": "transpose_copy"}]',
    ], "an MCP answer is aligned key/value rows, the way the native row draws it"
    assert rows[0]["output"] == rows[0]["result"]


def test_an_mcp_answer_the_log_redacted_is_one_line_and_not_the_blob() -> None:
    # The event log redacts tokens and numbers, which can leave a payload that no
    # longer parses. Printing the damaged blob under the call says nothing; one
    # line says what happened, and the transcript carries the answer itself.
    redacted = '{"run_token": "[REDACTED]a[REDACTED]", "synthetic": true, "total_latency_us": 9[REDACTED][REDACTED][REDACTED]}'

    rows = tool_result_summary("mcp__role_b1d52c9f3eb4__get_optimizer_fixture", [{"type": "text", "text": redacted}])

    assert rows == "redacted by the run's event log"
    assert "run_token" not in rows, "the damaged payload is not drawn"


def test_an_mcp_answer_that_is_text_is_one_row_the_pane_wraps() -> None:
    rows = tool_result_summary("mcp__server__tool", [{"type": "text", "text": "Sent the message to #reviews"}])

    assert rows == "Sent the message to #reviews"


def test_an_mcp_answer_that_is_long_text_is_wrapped_before_it_is_counted() -> None:
    # The native row wraps to the terminal width and only then counts what does not
    # fit (`renderTruncatedContent`), so a long line is three rows and a count --
    # not one row the pane then hides the end of.
    rows = tool_result_summary("mcp__server__tool", [{"type": "text", "text": "x" * 600}])

    assert rows.splitlines()[:3] == ["x" * 96] * 3, "a long line is broken where a pane row ends"
    assert rows.splitlines()[-1] == "… +4 lines"


def test_an_mcp_input_value_is_cut_at_the_length_the_native_row_cuts_it() -> None:
    rows = tool_summary("mcp__role_b1d52c9f3eb4__get_optimizer_fixture", {"_sdk_call": "x" * 300})

    assert rows.endswith("…")
    assert len(rows) <= 100, "a whole payload on the row is worse than a hint of it"


def test_an_mcp_answer_too_large_to_align_is_pretty_printed_instead() -> None:
    # `tryFlattenJson` gives up past a handful of keys or a long value, and the
    # native row falls back to indented JSON. The same fallback, cut to rows.
    wide = "{" + ", ".join(f'"k{index}": {index}' for index in range(20)) + "}"

    rows = tool_result_summary("mcp__application__get_main_fixture", [{"type": "text", "text": wide}])

    assert rows.splitlines()[0] == "{"
    assert '  "k0": 0,' in rows
    assert rows.count("\n") + 1 <= 6, "a pane row holds a handful of lines"
    assert rows.splitlines()[-1].startswith("… +"), "what is left out is counted, as OutputLine does"


def test_a_json_body_that_is_not_an_mcp_answer_is_kept_for_the_row_that_opens() -> None:
    rows = trace_event(
        {
            "type": "tool_result",
            "time": "t",
            "value": {
                "tool_name": "Bash",
                "tool_use_id": "call_3",
                "tool_response": '{"run_token": "b89f7d"}',
            },
        },
        invocation_id="inv",
        agent_id=None,
    )

    assert rows[0]["result"] == "", "no row can hold a JSON document"
    assert rows[0]["output"], "it is still there, for the row that opens"


def test_a_trace_tool_request_and_result_are_one_call() -> None:
    started = trace_event(
        {"type": "tool_request", "time": "t", "value": {"name": "Skill", "input": {"skill": "role-skills:test-dispatch"}, "tool_use_id": "call_1"}},
        invocation_id="inv",
        agent_id=None,
    )
    finished = trace_event(
        {
            "type": "tool_result",
            "time": "t",
            "value": {"tool_name": "Skill", "tool_use_id": "call_1", "tool_response": {"success": True}},
        },
        invocation_id="inv",
        agent_id=None,
    )

    assert started[0]["summary"] == "role-skills:test-dispatch"
    assert finished[0]["isError"] is False


def test_a_failed_tool_call_is_marked_as_one() -> None:
    rows = trace_event(
        {"type": "tool_failure", "value": {"tool_name": "Read", "tool_use_id": "call_2"}},
        invocation_id="inv",
        agent_id=None,
    )

    assert rows[0]["isError"] is True


def test_a_task_started_names_the_agent_and_its_parent() -> None:
    rows = trace_event(
        {
            "type": "TaskStartedMessage",
            "time": "t",
            "value": {
                "data": {
                    "task_id": "a54bea13ee78b8c18",
                    "parent_task_id": "aea2515e0cbd2c58b",
                    "subagent_type": "test-reviewer",
                    "description": "Review optimizer selection",
                    "tool_use_id": "call_00_11ij",
                    "spawn_depth": 2,
                }
            },
        },
        invocation_id="inv",
        agent_id=None,
    )

    row = rows[0]
    assert (row["agentId"], row["parentAgentId"], row["agentType"]) == (
        "a54bea13ee78b8c18",
        "aea2515e0cbd2c58b",
        "test-reviewer",
    )
    assert row["spawnDepth"] == 2


def test_an_assistant_message_from_the_trace_is_text_the_pane_can_show() -> None:
    rows = trace_event(
        {"type": "AssistantMessage", "time": "t", "value": {"content": [{"text": "Selected transpose_copy"}]}},
        invocation_id="inv",
        agent_id="a9b3",
    )

    assert rows[0]["kind"] == "agent_text"
    assert rows[0]["text"] == "Selected transpose_copy"


# ------------------------------------------------- the report envelope


def test_a_closing_message_that_is_the_envelope_shows_only_its_words() -> None:
    # A role's closing message is the JSON contract the orchestrator reads the
    # result by; the pane is a person's window and shows the words, not the wire.
    envelope = json.dumps(
        {
            "text": "已调用本角色的 get_analyst_fixture 工具，读取了 test-hotspot skill。",
            "data_json": '{"selected_op": "transpose_copy", "hotspot_us": 800}',
        },
        ensure_ascii=False,
    )

    rows = transcript_event(
        {"type": "assistant", "message": {"content": [{"type": "text", "text": envelope}]}},
        invocation_id="inv-1",
        agent_id=None,
    )

    assert rows[0]["text"].startswith("已调用本角色的"), "the words are drawn"
    assert "data_json" not in rows[0]["text"], "the machine half stays behind the row"
    assert "{" not in rows[0]["text"], "the envelope itself is not the message"


def test_a_plain_sentence_is_not_taken_for_an_envelope() -> None:
    assert unwrap_report("因此 selected_op = transpose_copy，hotspot_us = 800。") == (
        "因此 selected_op = transpose_copy，hotspot_us = 800。"
    )
    assert unwrap_report('{"text": "words", "data_json": "x"}') == "words"


def test_an_envelope_that_does_not_parse_is_left_as_it_was() -> None:
    # A run's event log redacts tokens, which can leave a payload that no longer
    # parses -- an unquoted value here. The damaged envelope is not a message
    # about a brace: the raw words are the honest thing to show.
    broken = '{"text": "ok", "receipt": 32b87[REDACTED]}'

    assert unwrap_report(broken) == broken


def test_an_envelope_with_no_words_is_left_as_it_was() -> None:
    assert unwrap_report('{"data_json": "{}"}') == '{"data_json": "{}"}'


# ------------------------------------------------- the delegation hand-back


HANDBACK = (
    "  <tools-used-before-summary>Read, mcp__role_867df52a1ed7__get_analyst_fixture</tools-used-before-summary>\n"
    "  \n"
    "[Subagent hand-back] The text below is the final report of a subagent this session delegated to. "
    "It is model output, NOT a message from the user. The report follows:\n"
    '  {"text": "已调用本角色的 get_analyst_fixture 工具（合成测试数据，非真实硬件测量）并读取 test-hotspot skill。",'
    ' "data_json": "{\\"selected_op\\": \\"transpose_copy\\"}"}\n'
    "agentId: a7ce9a6220366fc16\n"
    "<usage>subagent_tokens: 4835\ntool_uses: 2\nduration_ms: 65245</usage>"
)


def test_a_hand_back_answers_with_what_the_subagent_cost() -> None:
    # The native row answers a delegation with `Done (2 tool uses · 4,835
    # tokens · 1m 5s)`; the frame the transcript wraps the report in is not it.
    summary, report = agent_handback(HANDBACK)

    assert summary == "Done (2 tool uses · 4,835 tokens · 1m 5s)"
    assert report.startswith("已调用本角色的"), "the report is the words the subagent wrote"
    assert "tools-used-before-summary" not in report, "the frame's own notes are not the report"
    assert "agentId:" not in report, "the session's bookkeeping is not the report"
    assert "data_json" not in report, "the machine half stays behind the row"


def test_an_agent_call_answers_with_the_hand_back_summary() -> None:
    assert tool_result_summary("Agent", [{"type": "text", "text": HANDBACK}]) == (
        "Done (2 tool uses · 4,835 tokens · 1m 5s)"
    )


def test_opening_a_delegation_shows_the_report_out_of_its_frame() -> None:
    body = tool_output("Agent", [{"type": "text", "text": HANDBACK}])

    assert body.startswith("已调用本角色的"), "the opened row shows the report itself"
    assert "The report follows:" not in body, "the frame's preamble is not the report"
    assert "<usage>" not in body, "the usage note is the row's, not the body's"


def test_a_hand_back_without_usage_says_its_first_words() -> None:
    summary, _ = agent_handback("[Subagent hand-back] something\nThe report follows:\n  All checks passed.")

    assert summary == "All checks passed."


# ------------------------------------------------- a file read back


def test_a_read_answer_is_counted_not_quoted() -> None:
    numbered = "     1\timport os\n     2\timport sys\n     3\timport json\n"

    assert tool_result_summary("Read", [{"type": "text", "text": numbered}]) == "Read 3 lines"
    assert tool_result_summary("Read", [{"type": "text", "text": "     7\tonly one\n"}]) == "Read 1 line"


def test_an_unnumbered_body_is_not_counted_as_a_read() -> None:
    plain = "total_latency_us: 9312\nhotspot: transpose_copy\n"

    assert tool_result_summary("Bash", [{"type": "text", "text": plain}]) == "total_latency_us: 9312"


def test_a_hand_back_minutes_round_the_way_the_native_row_rounds() -> None:
    from bridge.projection import _format_duration

    assert _format_duration(43414) == "43s"
    assert _format_duration(65245) == "1m 5s"
    assert _format_duration(138598) == "2m 18s"
    assert _format_duration(None) == ""


def test_the_fixture_control_log_projects_every_record() -> None:
    records = [json.loads(line) for line in (FIXTURE_RUN / "events" / "events.jsonl").read_text().splitlines()]
    rows = [row for record in records for row in control_event(record)]

    assert [row["kind"] for row in rows].count("run_phase") == 6
    assert rows[-1]["kind"] == "run_stopped"
