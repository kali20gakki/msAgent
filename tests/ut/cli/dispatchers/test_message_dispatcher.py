#!/usr/bin/python3
# -------------------------------------------------------------------------
# This file is part of the MindStudio project.
# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
#
# MindStudio is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#
#          http://license.coscl.org.cn/MulanPSL2
#
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
# -------------------------------------------------------------------------

from __future__ import annotations

import logging
import time
from types import MethodType, SimpleNamespace
from pathlib import Path
from typing import Any

import httpx
import pytest
from langchain_core.messages import AIMessage, AIMessageChunk
from langgraph.types import Overwrite
from openai import APIConnectionError
from rich.console import Console

from msagent.agents.context import RetryNotice
from msagent.cli.dispatchers import messages as message_module
from msagent.cli.dispatchers.messages import MessageDispatcher
from msagent.cli.theme import theme
from msagent.configs import ApprovalMode, LLMConfig, LLMProvider
from msagent.core.constants import CONFIG_LOG_DIR
from msagent.core.logging import configure_logging
from msagent.utils.render import TOOL_TIMING_RESPONSE_METADATA_KEY


def _build_session(tmp_path: Path) -> SimpleNamespace:
    session = SimpleNamespace(
        prefilled_reference_mapping={},
        current_stream_task=None,
        context=SimpleNamespace(
            approval_mode=ApprovalMode.ACTIVE,
            working_dir=tmp_path,
            thread_id="thread-1",
            recursion_limit=80,
            tool_output_max_tokens=None,
            stream_output=False,
            agent="msagent",
            model="default",
            current_input_tokens=None,
            current_output_tokens=None,
            context_window=128000,
        ),
        graph=SimpleNamespace(),
        prompt=SimpleNamespace(reset_interrupt_state=lambda: None),
        renderer=SimpleNamespace(
            render_assistant_message=lambda *args, **kwargs: None,
            render_tool_call=lambda *args, **kwargs: None,
            render_tool_message=lambda *args, **kwargs: None,
        ),
        subagent_audit=SimpleNamespace(
            begin_run=lambda *args, **kwargs: None,
            observe=lambda *args, **kwargs: None,
            run_id=None,
        ),
    )

    def update_context(**kwargs: Any) -> None:
        for key, value in kwargs.items():
            setattr(session.context, key, value)

    session.update_context = update_context
    return session


def _patch_dispatch_to_raise_connection_error(
    dispatcher: MessageDispatcher,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        dispatcher.message_builder,
        "build",
        lambda content: (content, {}),
    )

    async def fake_load_user_memory(_working_dir: Path) -> str:
        return ""

    async def fake_load_llm_config(_model: str, _working_dir: Path) -> LLMConfig:
        return LLMConfig(
            provider=LLMProvider.OPENAI,
            model="deepseek-chat",
            alias="default",
            base_url="https://api.deepseek.com/v1",
            max_tokens=4096,
            temperature=0.0,
        )

    async def fake_refresh_cached_skills(*, agent: str | None, working_dir: Path) -> list[Any]:
        del agent, working_dir
        return []

    async def fake_invoke_without_stream(self, *_args, **_kwargs) -> None:
        request = httpx.Request(
            "POST",
            "https://api.deepseek.com/v1/chat/completions",
        )
        try:
            raise httpx.ConnectError("all connection attempts failed", request=request)
        except httpx.ConnectError as err:
            raise APIConnectionError(request=request) from err

    monkeypatch.setattr(
        message_module.initializer,
        "load_user_memory",
        fake_load_user_memory,
    )
    monkeypatch.setattr(
        message_module.initializer,
        "load_llm_config",
        fake_load_llm_config,
    )
    monkeypatch.setattr(
        message_module.initializer,
        "refresh_cached_skills",
        fake_refresh_cached_skills,
    )
    monkeypatch.setattr(
        dispatcher,
        "_invoke_without_stream",
        MethodType(fake_invoke_without_stream, dispatcher),
    )


@pytest.mark.asyncio
async def test_invoke_without_stream_resumes_interrupts(tmp_path: Path) -> None:
    session = _build_session(tmp_path)
    dispatcher = MessageDispatcher(session)
    calls: list[Any] = []

    async def fake_ainvoke(input_data, config, *, context):
        del config, context
        calls.append(input_data)
        if len(calls) == 1:
            return {"__interrupt__": [SimpleNamespace(id="interrupt-1")]}
        return {
            "messages": [
                AIMessage(
                    id="final-message",
                    content="done",
                    usage_metadata={
                        "input_tokens": 10,
                        "output_tokens": 2,
                        "total_tokens": 12,
                    },
                )
            ]
        }

    async def fake_handle(interrupts):
        assert interrupts[0].id == "interrupt-1"
        return {"decisions": [{"type": "approve"}]}

    rendered: list[Any] = []
    session.graph.ainvoke = fake_ainvoke
    session.renderer.render_message = rendered.append
    dispatcher.interrupt_handler.handle = fake_handle

    await dispatcher._invoke_without_stream(
        {"messages": []},
        {},
        message_module.AgentContext(),
    )

    assert len(calls) == 2
    assert rendered and isinstance(rendered[0], AIMessage)
    assert session.context.current_input_tokens == 10
    assert session.context.current_output_tokens == 2


@pytest.mark.asyncio
async def test_invoke_without_stream_limits_interrupt_resume_iterations(
    tmp_path: Path,
) -> None:
    session = _build_session(tmp_path)
    dispatcher = MessageDispatcher(session)
    calls: list[Any] = []

    async def fake_ainvoke(input_data, config, *, context):
        del config, context
        calls.append(input_data)
        return {"__interrupt__": [SimpleNamespace(id=f"interrupt-{len(calls)}")]}

    async def fake_handle(_interrupts):
        return {"decisions": [{"type": "approve"}]}

    session.graph.ainvoke = fake_ainvoke
    dispatcher.interrupt_handler.handle = fake_handle

    with pytest.raises(RuntimeError, match="exceeded 50 interrupt/resume iterations"):
        await dispatcher._invoke_without_stream(
            {"messages": []},
            {},
            message_module.AgentContext(),
        )

    assert len(calls) == 50


@pytest.mark.asyncio
async def test_dispatch_logs_detailed_connection_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    session = _build_session(tmp_path)
    dispatcher = MessageDispatcher(session)
    printed_errors: list[str] = []
    _patch_dispatch_to_raise_connection_error(dispatcher, monkeypatch)
    monkeypatch.setattr(message_module.console, "print_error", printed_errors.append)
    monkeypatch.setattr(message_module.console, "print", lambda *args, **kwargs: None)

    with caplog.at_level(logging.ERROR, logger=message_module.logger.name):
        await dispatcher.dispatch("hello")

    assert printed_errors == [
        "Error processing message: Connection error. Cause: ConnectError: all connection attempts failed"
    ]
    assert "Message processing error [thread_id=thread-1" in caplog.text
    assert "console_error=Connection error. Cause: ConnectError: all connection attempts failed" in caplog.text
    assert "exception_type=APIConnectionError" in caplog.text
    assert "exception_message=Connection error." in caplog.text
    assert "exception_repr=APIConnectionError('Connection error.')" in caplog.text
    assert "provider=openai" in caplog.text
    assert "resolved_model=deepseek-chat" in caplog.text
    assert "base_url=https://api.deepseek.com/v1" in caplog.text
    assert "request=POST https://api.deepseek.com/v1/chat/completions" in caplog.text
    assert (
        "exception_chain=APIConnectionError: Connection error. <- ConnectError: all connection attempts failed"
    ) in caplog.text


@pytest.mark.asyncio
async def test_dispatch_propagates_errors_for_one_shot_callers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dispatcher = MessageDispatcher(_build_session(tmp_path))
    _patch_dispatch_to_raise_connection_error(dispatcher, monkeypatch)
    error_messages: list[str] = []
    monkeypatch.setattr(message_module.console, "print_error", error_messages.append)

    with pytest.raises(APIConnectionError):
        await dispatcher.dispatch("hello", propagate_errors=True)

    assert error_messages == []


@pytest.mark.asyncio
async def test_dispatch_propagates_errors_after_structured_logging(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dispatcher = MessageDispatcher(_build_session(tmp_path))
    _patch_dispatch_to_raise_connection_error(dispatcher, monkeypatch)
    logged: list[Exception] = []

    async def _log_processing_error(error: Exception) -> None:
        logged.append(error)

    monkeypatch.setattr(dispatcher, "_log_processing_error", _log_processing_error)

    with pytest.raises(APIConnectionError):
        await dispatcher.dispatch("hello", propagate_errors=True)

    assert len(logged) == 1


@pytest.mark.asyncio
async def test_dispatch_refreshes_skill_cache_before_building_context(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _build_session(tmp_path)
    dispatcher = MessageDispatcher(session)
    call_order: list[str] = []

    monkeypatch.setattr(
        dispatcher.message_builder,
        "build",
        lambda content: (content, {}),
    )

    async def fake_refresh_cached_skills(*, agent: str | None, working_dir: Path):
        assert agent == "msagent"
        assert working_dir == tmp_path
        call_order.append("refresh")
        return []

    async def fake_build_agent_context():
        call_order.append("build_context")
        return message_module.AgentContext()

    async def fake_invoke_without_stream(*_args, **_kwargs):
        call_order.append("invoke")

    async def fake_resolve_prior_agent_prompt(*_args, **_kwargs):
        return None

    monkeypatch.setattr(message_module.initializer, "refresh_cached_skills", fake_refresh_cached_skills)
    monkeypatch.setattr(dispatcher, "_build_agent_context", fake_build_agent_context)
    monkeypatch.setattr(dispatcher, "_resolve_prior_agent_prompt", fake_resolve_prior_agent_prompt)
    monkeypatch.setattr(dispatcher, "_invoke_without_stream", fake_invoke_without_stream)

    await dispatcher.dispatch("hello")

    assert call_order == ["refresh", "build_context", "invoke"]


@pytest.mark.asyncio
async def test_dispatch_writes_detailed_processing_errors_to_verbose_log(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root_logger = logging.getLogger()
    original_handlers = root_logger.handlers[:]
    original_level = root_logger.level

    try:
        configure_logging(show_logs=True, working_dir=tmp_path)

        session = _build_session(tmp_path)
        dispatcher = MessageDispatcher(session)
        _patch_dispatch_to_raise_connection_error(dispatcher, monkeypatch)
        monkeypatch.setattr(message_module.console, "print_error", lambda *args: None)
        monkeypatch.setattr(message_module.console, "print", lambda *args, **kwargs: None)

        await dispatcher.dispatch("hello")

        for handler in root_logger.handlers:
            flush = getattr(handler, "flush", None)
            if callable(flush):
                flush()

        log_path = tmp_path / CONFIG_LOG_DIR / "app.log"
        assert log_path.exists()

        log_text = log_path.read_text(encoding="utf-8")
        assert "Message processing error [thread_id=thread-1" in log_text
        assert "console_error=Connection error. Cause: ConnectError: all connection attempts failed" in log_text
        assert "exception_type=APIConnectionError" in log_text
        assert "exception_message=Connection error." in log_text
        assert (
            "exception_chain=APIConnectionError: Connection error. <- "
            "ConnectError: all connection attempts failed" in log_text
        )
        assert "Traceback (most recent call last):" in log_text
    finally:
        for handler in root_logger.handlers[:]:
            root_logger.removeHandler(handler)
            close = getattr(handler, "close", None)
            if callable(close):
                close()
        for handler in original_handlers:
            root_logger.addHandler(handler)
        root_logger.setLevel(original_level)


def test_extract_tool_call_names_handles_chunks_and_raw_payloads(
    tmp_path: Path,
) -> None:
    session = _build_session(tmp_path)
    dispatcher = MessageDispatcher(session)

    chunk = AIMessageChunk(
        content="",
        tool_call_chunks=[
            {
                "name": "run_command",
                "args": '{"command":"ls","cwd":"/tmp"}',
                "id": "call-1",
                "index": 0,
            }
        ],
        additional_kwargs={
            "tool_calls": [
                {"function": {"name": "read_file"}},
                {"function": {"name": "run_command"}},
            ]
        },
    )

    assert dispatcher._extract_tool_call_names(chunk) == ["run_command", "read_file"]
    previews = dispatcher.extract_tool_call_previews(chunk)
    assert len(previews) == 2
    assert (
        message_module.ToolActivityCall(
            name="read_file",
            args={},
            call_id=None,
        )
        in previews
    )
    assert (
        message_module.ToolActivityCall(
            name="run_command",
            args={"command": "ls", "cwd": "/tmp"},
            call_id="call-1",
        )
        in previews
    )


def test_format_retry_notice_text_for_llm_and_tool(tmp_path: Path) -> None:
    session = _build_session(tmp_path)
    dispatcher = MessageDispatcher(session)

    llm_notice = RetryNotice(
        notice_id="llm:1",
        scope="llm",
        attempt=2,
        max_retries=5,
        delay=5.0,
    )
    tool_notice = RetryNotice(
        notice_id="tool:1",
        scope="tool",
        attempt=1,
        max_retries=1,
        delay=0.5,
        target_name="run_command",
    )

    assert dispatcher._format_retry_notice_text(llm_notice) == "Model reconnecting... 2/5"
    assert dispatcher._format_retry_notice_text(tool_notice) == "Tool run_command retrying... 1/1"


def test_render_retry_notice_uses_warning_output_without_live(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _build_session(tmp_path)
    dispatcher = MessageDispatcher(session)
    printed: list[str] = []
    monkeypatch.setattr(message_module.console, "print_warning", printed.append)

    dispatcher._render_retry_notice(
        RetryNotice(
            notice_id="llm:1",
            scope="llm",
            attempt=1,
            max_retries=3,
            delay=2.0,
        )
    )
    dispatcher._render_retry_notice(
        RetryNotice(
            notice_id="llm:1",
            scope="llm",
            attempt=1,
            max_retries=3,
            delay=2.0,
            phase="cleared",
        )
    )

    assert printed == ["Model reconnecting... 1/3"]


def testextract_tool_call_previews_merges_same_tool_with_conflicting_source_ids(
    tmp_path: Path,
) -> None:
    session = _build_session(tmp_path)
    dispatcher = MessageDispatcher(session)

    chunk = AIMessageChunk(
        content="",
        tool_calls=[
            {
                "name": "msprof-mcp__msprof_analyze_advisor",
                "args": {"profiler_data_dir": "/tmp/profile"},
                "id": "normalized-call-1",
            }
        ],
        tool_call_chunks=[
            {
                "name": "msprof-mcp__msprof_analyze_advisor",
                "args": '{"profiler_data_dir":"/tmp/profile","mode":"all"',
                "id": "chunk-call-1",
                "index": 0,
            }
        ],
        additional_kwargs={
            "tool_calls": [
                {
                    "id": "raw-call-1",
                    "function": {
                        "name": "msprof-mcp__msprof_analyze_advisor",
                        "arguments": ('{"profiler_data_dir":"/tmp/profile","mode":"all"}'),
                    },
                }
            ]
        },
    )

    previews = dispatcher.extract_tool_call_previews(chunk)

    assert len(previews) == 1
    assert previews[0].name == "msprof-mcp__msprof_analyze_advisor"
    assert previews[0].args == {
        "profiler_data_dir": "/tmp/profile",
        "mode": "all",
    }
    assert previews[0].call_id in {"raw-call-1", "chunk-call-1"}


def testextract_tool_call_previews_merges_progressively_longer_string_args(
    tmp_path: Path,
) -> None:
    session = _build_session(tmp_path)
    dispatcher = MessageDispatcher(session)

    message = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "msprof-mcp__msprof_analyze_advisor",
                "args": {"profiler_data_dir": "/Users/weizhang/Down"},
                "id": "call-1",
            },
            {
                "name": "msprof-mcp__msprof_analyze_advisor",
                "args": {
                    "profiler_data_dir": ("/Users/weizhang/Downloads/kv_cache_type_page_seqlen_1024"),
                    "mode": "all",
                },
                "id": "call-2",
            },
        ],
    )

    previews = dispatcher.extract_tool_call_previews(message)

    assert len(previews) == 1
    assert previews[0].name == "msprof-mcp__msprof_analyze_advisor"
    assert previews[0].args == {
        "profiler_data_dir": "/Users/weizhang/Downloads/kv_cache_type_page_seqlen_1024",
        "mode": "all",
    }


def testextract_tool_call_previews_keeps_distinct_same_name_calls_with_conflicting_args(
    tmp_path: Path,
) -> None:
    session = _build_session(tmp_path)
    dispatcher = MessageDispatcher(session)

    message = AIMessage(
        content="",
        tool_calls=[
            {"name": "run_command", "args": {"command": "ls"}, "id": "call-1"},
            {"name": "run_command", "args": {"command": "pwd"}, "id": "call-2"},
        ],
    )

    assert dispatcher.extract_tool_call_previews(message) == [
        message_module.ToolActivityCall(
            name="run_command",
            args={"command": "ls"},
            call_id="call-1",
        ),
        message_module.ToolActivityCall(
            name="run_command",
            args={"command": "pwd"},
            call_id="call-2",
        ),
    ]


def test_merge_tool_activity_calls_keeps_args_visible_across_chunks(
    tmp_path: Path,
) -> None:
    session = _build_session(tmp_path)
    dispatcher = MessageDispatcher(session)

    existing = [
        message_module.ToolActivityCall(
            name="msprof-mcp__msprof_analyze_advisor",
            args={"profiler_data_dir": "/tmp/profile", "mode": ""},
            call_id="call-2",
        )
    ]
    incoming = [
        message_module.ToolActivityCall(
            name="msprof-mcp__msprof_analyze_advisor",
            args={"mode": "all"},
            call_id="call-2",
        )
    ]

    merged = dispatcher._merge_tool_activity_calls(existing, incoming)

    assert merged == [
        message_module.ToolActivityCall(
            name="msprof-mcp__msprof_analyze_advisor",
            args={"profiler_data_dir": "/tmp/profile", "mode": "all"},
            call_id="call-2",
        )
    ]


def test_merge_tool_activity_calls_refreshes_start_time_for_latest_preview(
    tmp_path: Path,
) -> None:
    session = _build_session(tmp_path)
    dispatcher = MessageDispatcher(session)

    existing = [
        message_module.ToolActivityCall(
            name="run_command",
            args={"command": "ls"},
            call_id="call-1",
            start_time=10.0,
        )
    ]
    incoming = [
        message_module.ToolActivityCall(
            name="run_command",
            args={"command": "ls -la"},
            call_id="call-1",
            start_time=25.0,
        )
    ]

    merged = dispatcher._merge_tool_activity_calls(existing, incoming)

    assert len(merged) == 1
    assert merged[0].start_time == 25.0


def test_live_tool_activity_arg_keeps_full_long_value(
    tmp_path: Path,
) -> None:
    session = _build_session(tmp_path)
    dispatcher = MessageDispatcher(session)

    displayed = dispatcher._stringify_tool_arg("a" * 80, 72)

    assert displayed.startswith("a" * 8)
    assert displayed.endswith("(80 chars)")
    assert len(displayed) < 80


def test_set_tool_activity_dedupes_same_call_across_namespaces(tmp_path: Path) -> None:
    session = _build_session(tmp_path)
    dispatcher = MessageDispatcher(session)
    active_tools: dict[tuple, list[message_module.ToolActivityCall]] = {
        ("parent",): [
            message_module.ToolActivityCall(
                name="msprof-mcp__msprof_analyze_advisor",
                args={"profiler_data_dir": "/tmp/profile"},
                call_id="call-2",
            )
        ]
    }
    thinking_previews: dict[tuple, list[str]] = {}

    dispatcher._set_tool_activity(
        None,
        active_tools,
        thinking_previews,
        ("parent", "child"),
        [
            message_module.ToolActivityCall(
                name="msprof-mcp__msprof_analyze_advisor",
                args={"mode": "all"},
                call_id="call-2",
            )
        ],
    )

    assert ("parent",) not in active_tools
    assert active_tools == {
        ("parent", "child"): [
            message_module.ToolActivityCall(
                name="msprof-mcp__msprof_analyze_advisor",
                args={"profiler_data_dir": "/tmp/profile", "mode": "all"},
                call_id="call-2",
            )
        ]
    }


def test_refresh_activity_live_defers_terminal_flush_to_live_auto_refresh(
    tmp_path: Path,
) -> None:
    session = _build_session(tmp_path)
    dispatcher = MessageDispatcher(session)

    captured: list[tuple[object, bool]] = []

    class _FakeLive:
        def update(self, renderable, *, refresh: bool = False) -> None:
            captured.append((renderable, refresh))

    dispatcher._refresh_activity_live(
        _FakeLive(),
        {
            (): [
                message_module.ToolActivityCall(
                    name="run_command",
                    args={"command": "ls"},
                    call_id="call-1",
                )
            ]
        },
        {},
    )

    assert len(captured) == 1
    assert captured[0][1] is False


def test_clear_tool_activity_can_force_flush_before_static_render(
    tmp_path: Path,
) -> None:
    session = _build_session(tmp_path)
    dispatcher = MessageDispatcher(session)

    captured: list[tuple[object, bool]] = []

    class _FakeLive:
        def update(self, renderable, *, refresh: bool = False) -> None:
            captured.append((renderable, refresh))

    active_tools = {
        (): [
            message_module.ToolActivityCall(
                name="msprof-mcp__msprof_analyze_advisor",
                args={"profiler_data_dir": "/tmp/profile", "mode": "all"},
                call_id="call-1",
            )
        ]
    }

    dispatcher._clear_tool_activity(
        _FakeLive(),
        active_tools,
        {},
        (),
        refresh=True,
    )

    assert active_tools == {}
    assert len(captured) == 1
    assert captured[0][1] is True


def test_extract_tool_args_repairs_partial_json_strings(tmp_path: Path) -> None:
    session = _build_session(tmp_path)
    dispatcher = MessageDispatcher(session)

    args = dispatcher._extract_tool_args(
        {
            "name": "get_skill",
            "args": '{"name":"cluster-fast-slow-rank-',
            "id": "call-3",
        }
    )

    assert args == {"name": "cluster-fast-slow-rank-"}


def test_extract_tool_call_names_handles_final_ai_messages(tmp_path: Path) -> None:
    session = _build_session(tmp_path)
    dispatcher = MessageDispatcher(session)

    message = AIMessage(
        content="",
        tool_calls=[
            {"name": "run_command", "args": {"command": "ls"}, "id": "call-1"},
            {"name": "read_file", "args": {"file_path": "README.md"}, "id": "call-2"},
        ],
    )

    assert dispatcher._extract_tool_call_names(message) == [
        "run_command",
        "read_file",
    ]
    assert dispatcher._summarize_tool_names(["run_command", "read_file"]) == ("run_command +1")
    label = dispatcher._build_tool_activity_label(message_module.ToolActivityCall(name="run_command", args={}))
    assert label.plain == "Use tool run_command"
    assert [span.style for span in label.spans] == ["accent", "primary"]


def test_build_tool_activity_label_marks_subagent_origin(tmp_path: Path) -> None:
    session = _build_session(tmp_path)
    dispatcher = MessageDispatcher(session)

    label = dispatcher._build_tool_activity_label(
        message_module.ToolActivityCall(name="run_command", args={}),
        indent_level=1,
        origin_label="Subagent",
    )

    assert label.plain == "  [Subagent] Use tool run_command"


def test_extract_last_update_message_returns_none_for_empty_or_invalid_payloads(
    tmp_path: Path,
) -> None:
    session = _build_session(tmp_path)
    dispatcher = MessageDispatcher(session)

    assert dispatcher._extract_last_update_message({}) is None
    assert dispatcher._extract_last_update_message({"messages": []}) is None
    assert dispatcher._extract_last_update_message({"messages": ["not-a-message"]}) is None


def test_render_new_update_message_deduplicates_by_stable_message_id(
    tmp_path: Path,
) -> None:
    session = _build_session(tmp_path)
    rendered: list[tuple[str, Any]] = []
    session.renderer = SimpleNamespace(
        render_assistant_message=lambda message, **kwargs: rendered.append(("assistant", message)),
        render_tool_call=lambda *args, **kwargs: rendered.append(("tool_call", args)),
        render_tool_message=lambda message, **kwargs: rendered.append(("tool_message", message)),
    )
    dispatcher = MessageDispatcher(session)
    rendered_messages: set[str] = set()
    message = AIMessage(content="same message")

    dispatcher._render_new_update_message(
        message,
        indent_level=0,
        rendered_messages=rendered_messages,
    )
    dispatcher._render_new_update_message(
        message,
        indent_level=0,
        rendered_messages=rendered_messages,
    )

    assert rendered == [("assistant", message)]
    assert len(rendered_messages) == 1


def test_render_assistant_with_deferred_tools_hides_header_until_result(
    tmp_path: Path,
) -> None:
    session = _build_session(tmp_path)
    rendered: list[tuple[str, Any]] = []
    session.renderer = SimpleNamespace(
        render_assistant_message=lambda message, indent_level=0, show_tool_calls=True: rendered.append(
            ("assistant", indent_level, show_tool_calls, message)
        ),
        render_tool_call=lambda tool_call, indent_level=0, duration=None, origin_label=None: rendered.append(
            ("tool_call", indent_level, tool_call, duration, origin_label)
        ),
        render_tool_message=lambda message, indent_level=0: rendered.append(("tool_message", indent_level, message)),
    )
    dispatcher = MessageDispatcher(session)

    message = AIMessage(
        content="planning",
        tool_calls=[{"name": "run_command", "args": {"command": "ls"}, "id": "call-1"}],
    )

    dispatcher._render_assistant_with_deferred_tools(message, indent_level=1)

    assert rendered == [("assistant", 1, False, message)]
    assert "call-1" in dispatcher._pending_tool_headers
    pending = dispatcher._pending_tool_headers["call-1"]
    assert pending.tool_call == {
        "name": "run_command",
        "args": {"command": "ls"},
        "id": "call-1",
        "type": "tool_call",
    }
    assert pending.indent_level == 1
    assert pending.origin_label == "Subagent"
    assert isinstance(pending.started_at, float)


def test_render_pending_tool_header_uses_deferred_header_before_result(
    tmp_path: Path,
) -> None:
    session = _build_session(tmp_path)
    rendered: list[tuple[str, Any]] = []
    session.renderer = SimpleNamespace(
        render_assistant_message=lambda *args, **kwargs: None,
        render_tool_call=lambda tool_call, indent_level=0, duration=None, origin_label=None: rendered.append(
            ("tool_call", indent_level, tool_call, duration, origin_label)
        ),
        render_tool_message=lambda message, indent_level=0: rendered.append(("tool_message", indent_level, message)),
    )
    dispatcher = MessageDispatcher(session)
    dispatcher._pending_tool_headers["call-1"] = message_module.DeferredToolHeader(
        tool_call={
            "name": "run_command",
            "args": {"command": "ls"},
            "id": "call-1",
            "type": "tool_call",
        },
        indent_level=2,
        origin_label="Subagent",
        started_at=1234567890.0,
    )
    tool_message = message_module.ToolMessage(
        content="done",
        tool_call_id="call-1",
        name="run_command",
    )

    dispatcher._render_pending_tool_header(tool_message, indent_level=0)
    session.renderer.render_tool_message(tool_message, indent_level=2)

    assert len(rendered) == 2
    assert rendered[0][0] == "tool_call"
    assert rendered[0][1] == 2
    assert rendered[0][2] == {
        "name": "run_command",
        "args": {"command": "ls"},
        "id": "call-1",
        "type": "tool_call",
    }
    assert isinstance(rendered[0][3], float)  # duration
    assert rendered[0][4] == "Subagent"
    assert rendered[1] == ("tool_message", 2, tool_message)
    assert dispatcher._pending_tool_headers == {}


def test_render_pending_tool_header_prefers_exact_tool_runtime_metadata(
    tmp_path: Path,
) -> None:
    session = _build_session(tmp_path)
    rendered: list[tuple[str, Any]] = []
    session.renderer = SimpleNamespace(
        render_assistant_message=lambda *args, **kwargs: None,
        render_tool_call=lambda tool_call, indent_level=0, duration=None, origin_label=None: rendered.append(
            ("tool_call", indent_level, tool_call, duration, origin_label)
        ),
        render_tool_message=lambda *args, **kwargs: None,
    )
    dispatcher = MessageDispatcher(session)
    dispatcher._pending_tool_headers["call-1"] = message_module.DeferredToolHeader(
        tool_call={
            "name": "run_command",
            "args": {"command": "sleep 60"},
            "id": "call-1",
            "type": "tool_call",
        },
        indent_level=1,
        origin_label="Subagent",
        started_at=10.0,
    )

    tool_message = message_module.ToolMessage(
        content="Command timed out after 30s",
        tool_call_id="call-1",
        name="run_command",
        response_metadata={TOOL_TIMING_RESPONSE_METADATA_KEY: {"duration_seconds": 30.0}},
    )

    dispatcher._render_pending_tool_header(tool_message, indent_level=0)

    assert len(rendered) == 1
    assert rendered[0][0] == "tool_call"
    assert rendered[0][1] == 1
    assert rendered[0][3] == pytest.approx(30.0)
    assert rendered[0][4] == "Subagent"


def test_remember_expandable_tool_output_tracks_latest_preview(tmp_path: Path) -> None:
    session = _build_session(tmp_path)
    remembered = []
    session.remember_tool_output = remembered.append
    dispatcher = MessageDispatcher(session)

    tool_message = message_module.ToolMessage(
        content="line 1\nline 2\nline 3",
        short_content="line 1\n... (truncated, original length: 20)",
        tool_call_id="call-1",
        name="run_command",
    )

    dispatcher._remember_expandable_tool_output(
        tool_message,
        indent_level=2,
        tool_call={
            "name": "execute",
            "args": {"command": "bash run.sh", "cwd": "/tmp/project"},
            "id": "call-1",
            "type": "tool_call",
        },
    )

    assert len(remembered) == 1
    entry = remembered[0]
    assert entry.tool_call_id == "call-1"
    assert entry.tool_name == "execute"
    assert entry.preview_content == "line 1\n... (truncated, original length: 20)"
    assert entry.full_content == "line 1\nline 2\nline 3"
    assert entry.tool_args == {"command": "bash run.sh", "cwd": "/tmp/project"}
    assert entry.indent_level == 2
    assert entry.origin_label == "Subagent"


def test_merge_chunks_preserves_usage_metadata() -> None:
    merged = MessageDispatcher._merge_chunks(
        [
            AIMessageChunk(content="Hello"),
            AIMessageChunk(
                content=" world",
                usage_metadata={
                    "input_tokens": 2048,
                    "output_tokens": 256,
                    "total_tokens": 2304,
                },
            ),
        ]
    )

    assert merged.content == "Hello world"
    assert merged.usage_metadata == {
        "input_tokens": 2048,
        "output_tokens": 256,
        "total_tokens": 2304,
    }


@pytest.mark.asyncio
async def test_update_token_tracking_falls_back_to_ai_message_usage_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _build_session(tmp_path)
    dispatcher = MessageDispatcher(session)

    await dispatcher._update_token_tracking(
        {
            "messages": [
                AIMessage(
                    content="done",
                    usage_metadata={
                        "input_tokens": 4096,
                        "output_tokens": 512,
                        "total_tokens": 4608,
                    },
                )
            ]
        }
    )

    assert session.context.current_input_tokens == 4096
    assert session.context.current_output_tokens == 512


@pytest.mark.asyncio
async def test_update_token_tracking_accepts_overwrite_wrapped_messages(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _build_session(tmp_path)
    dispatcher = MessageDispatcher(session)

    await dispatcher._update_token_tracking(
        {
            "messages": Overwrite(
                [
                    AIMessage(
                        content="done",
                        usage_metadata={
                            "input_tokens": 123,
                            "output_tokens": 45,
                            "total_tokens": 168,
                        },
                    )
                ]
            )
        }
    )

    assert session.context.current_input_tokens == 123
    assert session.context.current_output_tokens == 45


@pytest.mark.asyncio
async def test_process_update_chunk_accepts_overwrite_wrapped_messages(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _build_session(tmp_path)
    rendered: list[AIMessage] = []
    session.renderer = SimpleNamespace(
        render_assistant_message=lambda message, **kwargs: rendered.append(message),
        render_tool_call=lambda *args, **kwargs: None,
        render_tool_message=lambda *args, **kwargs: None,
    )
    dispatcher = MessageDispatcher(session)

    async def fake_update_token_tracking(_node_data: dict[str, Any]) -> None:
        return None

    monkeypatch.setattr(
        dispatcher,
        "_update_token_tracking",
        fake_update_token_tracking,
    )

    await dispatcher._process_update_chunk(
        {"agent": {"messages": Overwrite([AIMessage(content="tool-less assistant update")])}},
        (),
        set(),
        None,
        {},
        {},
    )

    assert len(rendered) == 1
    assert rendered[0].content == "tool-less assistant update"


@pytest.mark.asyncio
async def test_process_update_chunk_ignores_invalid_last_message_payload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _build_session(tmp_path)
    session.renderer = SimpleNamespace(
        render_assistant_message=lambda *args, **kwargs: pytest.fail("should not render"),
        render_tool_call=lambda *args, **kwargs: pytest.fail("should not render"),
        render_tool_message=lambda *args, **kwargs: pytest.fail("should not render"),
    )
    dispatcher = MessageDispatcher(session)

    async def fake_update_token_tracking(_node_data: dict[str, Any]) -> None:
        return None

    monkeypatch.setattr(dispatcher, "_update_token_tracking", fake_update_token_tracking)

    await dispatcher._process_update_chunk(
        {"agent": {"messages": ["not-a-message"]}},
        (),
        set(),
        None,
        {},
        {},
    )


@pytest.mark.asyncio
async def test_finalize_streaming_updates_context_from_usage_only_chunk(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _build_session(tmp_path)
    rendered: list[AIMessage] = []
    session.renderer = SimpleNamespace(
        render_assistant_message=lambda message, **kwargs: rendered.append(message),
        render_tool_call=lambda *args, **kwargs: None,
        render_tool_message=lambda *args, **kwargs: None,
    )
    dispatcher = MessageDispatcher(session)

    streaming_states = {
        (): {
            "active": True,
            "message_id": "msg-1",
            "preview_lines": ["Hello world"],
            "chunks": [
                AIMessageChunk(content="Hello"),
                AIMessageChunk(content=" world"),
                AIMessageChunk(
                    content="",
                    usage_metadata={
                        "input_tokens": 2048,
                        "output_tokens": 256,
                        "total_tokens": 2304,
                    },
                ),
            ],
        }
    }

    await dispatcher._finalize_streaming(
        (),
        streaming_states,
        None,
        set(),
        {},
        {},
    )

    assert session.context.current_input_tokens == 2048
    assert session.context.current_output_tokens == 256
    assert len(rendered) == 1
    assert rendered[0].usage_metadata == {
        "input_tokens": 2048,
        "output_tokens": 256,
        "total_tokens": 2304,
    }


def test_build_activity_renderable_keeps_tool_line_separate(tmp_path: Path) -> None:
    session = _build_session(tmp_path)
    dispatcher = MessageDispatcher(session)
    renderable = dispatcher._build_activity_renderable(
        {
            ("subagent",): [
                message_module.ToolActivityCall(
                    name="run_command",
                    args={"command": "ls", "cwd": "/tmp"},
                )
            ]
        },
        {(): ["preview line"]},
    )

    capture = Console(record=True, width=120, force_terminal=True, theme=theme.rich_theme)
    capture.print(renderable)
    output = capture.export_text()

    assert "run_command" in output
    assert "Use tool" in output
    assert "\n    command: ls" in output
    assert "\n    cwd: /tmp" in output
    assert "Thinking..." in output
    assert "preview line" in output


def test_merge_chunks_preserves_reasoning_content() -> None:
    merged = message_module.MessageDispatcher._merge_chunks(
        [
            AIMessageChunk(
                content="",
                additional_kwargs={"reasoning_content": "inspect log -> "},
            ),
            AIMessageChunk(
                content="done",
                additional_kwargs={"reasoning_content": "replay tool call"},
            ),
        ]
    )

    assert merged.content == "done"
    assert merged.additional_kwargs["reasoning_content"] == "inspect log -> replay tool call"


def test_tool_activity_call_defaults_to_monotonic_clock() -> None:
    started = time.monotonic()
    call = message_module.ToolActivityCall(name="run_command", args={})
    finished = time.monotonic()

    assert started <= call.start_time <= finished


def test_build_activity_renderable_passes_tool_start_time(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _build_session(tmp_path)
    dispatcher = MessageDispatcher(session)
    captured_start_times: list[float | None] = []

    class SpyIndicator:
        def __init__(
            self,
            text,
            details=None,
            cycle_seconds=0.75,
            sweep_width=8,
            glyph="●",
            start_time=None,
        ) -> None:
            captured_start_times.append(start_time)

    monkeypatch.setattr(message_module, "ToolActivityIndicator", SpyIndicator)

    dispatcher._build_activity_renderable(
        {
            (): [
                message_module.ToolActivityCall(
                    name="run_command",
                    args={"command": "ls"},
                    start_time=42.0,
                )
            ]
        },
        {},
    )

    assert captured_start_times == [42.0]


def test_tool_activity_indicator_clamps_elapsed_when_time_source_moves_backwards() -> None:
    indicator = message_module.ToolActivityIndicator(
        message_module.MessageDispatcher._build_tool_activity_label(
            message_module.ToolActivityCall(name="run_command", args={})
        ),
        start_time=100.0,
    )

    rendered = indicator.render(0.0)

    assert "(-" not in rendered.plain
    assert "(0.0s)" in rendered.plain


def test_tool_activity_indicator_blinks_dot_and_moves_sweep() -> None:
    indicator = message_module.ToolActivityIndicator(
        message_module.MessageDispatcher._build_tool_activity_label(
            message_module.ToolActivityCall(name="run_command", args={})
        )
    )

    first = indicator.render(0.0)
    second = indicator.render(0.32)
    third = indicator.render(0.64)

    # Check format includes elapsed time (Claude Code style)
    assert "● Use tool run_command" in first.plain
    assert "(0.0s)" in first.plain
    assert "● Use tool run_command" in second.plain
    assert "(0.3s)" in second.plain
    assert "● Use tool run_command" in third.plain
    assert "(0.6s)" in third.plain
    assert second.spans[0].style != third.spans[0].style
    sweep_second = next(span for span in second.spans if span.style == "secondary")
    sweep_third = next(span for span in third.spans if span.style == "secondary")
    assert sweep_second.start < sweep_third.start
