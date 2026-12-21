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

import asyncio
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from deepagents.backends import StateBackend
from langchain.agents.middleware.types import AgentMiddleware
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from typing_extensions import TypedDict

import msagent.agents.factory as factory_module
from msagent.agents.context import RetryNotice
from msagent.agents.factory import AgentFactory, _SystemMessageMiddleware
from msagent.middlewares.model_retry import LoggingModelRetryMiddleware


class _DummyLLMFactory:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def create(self, _config, **kwargs):
        self.calls.append(kwargs)
        return "dummy-model"


class _DummyMCPClient:
    module_map: dict[str, str] = {}

    async def tools(self):
        return []


class _DummyGraph:
    pass


def _make_model_request(
    *,
    system_message: SystemMessage,
    template_vars: dict[str, object] | None,
) -> SimpleNamespace:
    request = SimpleNamespace(
        system_message=system_message,
        runtime=SimpleNamespace(context=SimpleNamespace(template_vars=template_vars or {})),
    )

    def _override(**overrides):
        data = {
            "system_message": request.system_message,
            "runtime": request.runtime,
        }
        data.update(overrides)
        return SimpleNamespace(**data, override=_override)

    request.override = _override
    return request


def _patch_deepagent_entrypoints(monkeypatch: pytest.MonkeyPatch) -> None:
    class _DummyBackend:
        def __init__(self, root_dir: str, **kwargs):
            self.root_dir = root_dir
            self.kwargs = kwargs

    monkeypatch.setattr(factory_module, "LocalShellBackend", _DummyBackend)
    monkeypatch.setattr(
        factory_module,
        "create_deep_agent",
        lambda **_kwargs: _DummyGraph(),
    )


@pytest.mark.asyncio
async def test_agent_factory_create_populates_runtime_tools_without_name_error(
    monkeypatch,
) -> None:
    _patch_deepagent_entrypoints(monkeypatch)
    llm_factory = _DummyLLMFactory()

    config = SimpleNamespace(
        name="msagent",
        prompt="test prompt",
        llm=SimpleNamespace(),
        tools=None,
    )

    graph = await AgentFactory(llm_factory=llm_factory).create(
        config=config,
        mcp_client=_DummyMCPClient(),
        llm_config=SimpleNamespace(),
    )

    assert hasattr(graph, "_llm_tools")
    assert hasattr(graph, "_tools_in_catalog")
    assert hasattr(graph, "_agent_backend")
    tool_names = {tool.name for tool in graph._llm_tools}
    assert {
        "fetch_tools",
        "get_tool",
        "run_tool",
        "fetch_skills",
        "get_skill",
        "web_search",
    } <= tool_names
    assert "write_todos" not in tool_names


@pytest.mark.asyncio
async def test_agent_factory_create_uses_explicit_working_dir_for_backends(
    monkeypatch,
    tmp_path,
) -> None:
    _patch_deepagent_entrypoints(monkeypatch)

    config = SimpleNamespace(
        name="msagent",
        prompt="test prompt",
        llm=SimpleNamespace(),
        tools=None,
    )

    graph = await AgentFactory(llm_factory=_DummyLLMFactory()).create(
        config=config,
        working_dir=tmp_path,
        mcp_client=_DummyMCPClient(),
        llm_config=SimpleNamespace(),
    )

    assert graph._agent_backend.root_dir == str(tmp_path.resolve())


@pytest.mark.asyncio
async def test_agent_factory_create_patches_deepagents_windows_path_validation(
    monkeypatch,
) -> None:
    _patch_deepagent_entrypoints(monkeypatch)
    called = False

    def _fake_patch() -> None:
        nonlocal called
        called = True

    monkeypatch.setattr(
        factory_module,
        "patch_deepagents_windows_absolute_paths",
        _fake_patch,
    )

    config = SimpleNamespace(
        name="msagent",
        prompt="test prompt",
        llm=SimpleNamespace(),
        tools=None,
    )

    await AgentFactory(llm_factory=_DummyLLMFactory()).create(
        config=config,
        mcp_client=_DummyMCPClient(),
        llm_config=SimpleNamespace(),
    )

    assert called is True


@pytest.mark.asyncio
async def test_agent_factory_create_filters_tools_by_patterns_for_impl_and_mcp(
    monkeypatch,
) -> None:
    _patch_deepagent_entrypoints(monkeypatch)
    llm_factory = _DummyLLMFactory()

    class _PatternMCPClient:
        module_map = {
            "alpha_ping": "mcp:alpha",
            "beta_info": "mcp:beta",
        }

        async def tools(self):
            return [
                SimpleNamespace(name="alpha_ping"),
                SimpleNamespace(name="beta_info"),
            ]

    config = SimpleNamespace(
        name="msagent",
        prompt="test prompt",
        llm=SimpleNamespace(),
        tools=SimpleNamespace(
            patterns=["impl:deepagents:get_skill", "mcp:alpha:*"],
            execution_timeout_seconds=None,
        ),
    )

    graph = await AgentFactory(llm_factory=llm_factory).create(
        config=config,
        mcp_client=_PatternMCPClient(),
        llm_config=SimpleNamespace(),
    )

    tool_names = {tool.name for tool in graph._llm_tools}
    assert tool_names == {"get_skill", "alpha_ping"}


@pytest.mark.asyncio
async def test_agent_factory_create_supports_negative_tool_patterns(
    monkeypatch,
) -> None:
    _patch_deepagent_entrypoints(monkeypatch)
    llm_factory = _DummyLLMFactory()

    config = SimpleNamespace(
        name="msagent",
        prompt="test prompt",
        llm=SimpleNamespace(),
        tools=SimpleNamespace(
            patterns=[
                "impl:deepagents:*",
                "!impl:deepagents:run_tool",
                "!impl:deepagents:fetch_*",
                "!impl:deepagents:web_search",
            ],
            execution_timeout_seconds=None,
        ),
    )

    graph = await AgentFactory(llm_factory=llm_factory).create(
        config=config,
        mcp_client=_DummyMCPClient(),
        llm_config=SimpleNamespace(),
    )

    tool_names = {tool.name for tool in graph._llm_tools}
    assert "run_tool" not in tool_names
    assert "fetch_tools" not in tool_names
    assert "web_search" not in tool_names
    assert "get_skill" in tool_names


def test_agent_factory_filters_deepagents_default_tools_from_model_request() -> None:
    factory = AgentFactory(llm_factory=_DummyLLMFactory())
    positive, negative = factory._compile_tool_patterns(["impl:deepagents:get_skill", "mcp:msprof-mcp:*"])

    tools = [
        SimpleNamespace(name="execute"),
        SimpleNamespace(name="task"),
        SimpleNamespace(name="get_skill"),
        SimpleNamespace(name="msprof-mcp_ping"),
    ]

    filtered = factory._filter_tool_objects_by_patterns(
        tools=tools,
        positive_patterns=positive,
        negative_patterns=negative,
        mcp_module_map={"msprof-mcp_ping": "mcp:msprof-mcp"},
        mcp_servers={"msprof-mcp"},
    )

    assert {tool.name for tool in filtered} == {"get_skill", "msprof-mcp_ping"}


def test_system_message_middleware_renders_known_vars_and_preserves_unknown_placeholders() -> None:
    request = _make_model_request(
        system_message=SystemMessage(
            content="cwd={working_dir}; local={local_environment_context}; worker={worker}; rank={Rank_ID}"
        ),
        template_vars={
            "working_dir": "/tmp/project",
            "local_environment_context": "GPU=Ascend",
        },
    )

    updated = _SystemMessageMiddleware._render_request_system_message(request)

    assert updated is not request
    assert str(updated.system_message.content) == (
        "cwd=/tmp/project; local=GPU=Ascend; worker={worker}; rank={Rank_ID}"
    )


def test_system_message_middleware_leaves_request_unchanged_without_template_vars() -> None:
    request = _make_model_request(
        system_message=SystemMessage(content="cwd={working_dir}; worker={worker}"),
        template_vars={},
    )

    updated = _SystemMessageMiddleware._render_request_system_message(request)

    assert updated is request
    assert str(updated.system_message.content) == "cwd={working_dir}; worker={worker}"


def test_system_message_middleware_renders_text_blocks_only() -> None:
    content = [
        {
            "type": "text",
            "text": "cwd={working_dir}",
            "metadata": {"template": "{working_dir}"},
        },
        {
            "type": "image_url",
            "image_url": {"url": "https://example.com/{working_dir}.png"},
        },
    ]
    request = _make_model_request(
        system_message=SystemMessage(content=content),
        template_vars={"working_dir": "/workspace"},
    )

    updated = _SystemMessageMiddleware._render_request_system_message(request)

    assert updated is not request
    assert updated.system_message.content == [
        {
            "type": "text",
            "text": "cwd=/workspace",
            "metadata": {"template": "{working_dir}"},
        },
        {
            "type": "image_url",
            "image_url": {"url": "https://example.com/{working_dir}.png"},
        },
    ]


def test_system_message_middleware_preserves_system_message_metadata() -> None:
    request = _make_model_request(
        system_message=SystemMessage(
            content="cwd={working_dir}",
            additional_kwargs={"source": "runtime"},
            response_metadata={"trace_id": "abc"},
            name="system-name",
            id="system-id",
        ),
        template_vars={"working_dir": "/workspace"},
    )

    updated = _SystemMessageMiddleware._render_request_system_message(request)

    assert str(updated.system_message.content) == "cwd=/workspace"
    assert updated.system_message.additional_kwargs == {"source": "runtime"}
    assert updated.system_message.response_metadata == {"trace_id": "abc"}
    assert updated.system_message.name == "system-name"
    assert updated.system_message.id == "system-id"


@pytest.mark.asyncio
async def test_system_message_middleware_awrap_model_call_applies_rendering() -> None:
    middleware = _SystemMessageMiddleware()
    request = _make_model_request(
        system_message=SystemMessage(content="local={local_environment_context}; rank={Rank_ID}"),
        template_vars={"local_environment_context": "NPU=910B"},
    )

    captured = {}

    async def _handler(updated_request):
        captured["request"] = updated_request
        return "ok"

    result = await middleware.awrap_model_call(request, _handler)

    assert result == "ok"
    assert str(captured["request"].system_message.content) == "local=NPU=910B; rank={Rank_ID}"


def test_patch_third_party_prompt_defaults_overrides_filesystem_prompt() -> None:
    import deepagents.graph as deepagents_graph
    import deepagents.middleware.filesystem as deepagents_filesystem

    original_flag = factory_module._THIRD_PARTY_PROMPTS_PATCHED
    original_filesystem_middleware = deepagents_graph.FilesystemMiddleware

    try:
        factory_module._THIRD_PARTY_PROMPTS_PATCHED = False

        factory_module.patch_third_party_prompt_defaults()

        patched = deepagents_graph.FilesystemMiddleware
        assert isinstance(patched, type)
        assert patched is not deepagents_filesystem.FilesystemMiddleware
        assert issubclass(patched, deepagents_filesystem.FilesystemMiddleware)
        assert patched.__name__ == "FilesystemMiddleware"

        middleware = patched()
        expected_prompt = "\n\n".join(
            (
                factory_module._COMPACT_FILESYSTEM_SYSTEM_PROMPT,
                factory_module._COMPACT_EXECUTION_SYSTEM_PROMPT,
            )
        )
        assert middleware._custom_system_prompt == expected_prompt
        assert "Large Tool Results" not in middleware._custom_system_prompt
        assert "Shell paths vs. virtual paths" not in middleware._custom_system_prompt
    finally:
        deepagents_graph.FilesystemMiddleware = original_filesystem_middleware
        factory_module._THIRD_PARTY_PROMPTS_PATCHED = original_flag


def test_patch_third_party_prompt_defaults_keeps_removed_filesystem_constants() -> None:
    import deepagents.graph as deepagents_graph
    import deepagents.middleware.filesystem as deepagents_filesystem

    original_flag = factory_module._THIRD_PARTY_PROMPTS_PATCHED
    original_filesystem_middleware = deepagents_graph.FilesystemMiddleware
    had_filesystem = hasattr(deepagents_filesystem, "FILESYSTEM_SYSTEM_PROMPT")
    had_execution = hasattr(deepagents_filesystem, "EXECUTION_SYSTEM_PROMPT")
    original_filesystem = getattr(deepagents_filesystem, "FILESYSTEM_SYSTEM_PROMPT", None)
    original_execution = getattr(deepagents_filesystem, "EXECUTION_SYSTEM_PROMPT", None)
    sentinel = "sentinel-prompt-constant"

    try:
        deepagents_filesystem.FILESYSTEM_SYSTEM_PROMPT = sentinel
        deepagents_filesystem.EXECUTION_SYSTEM_PROMPT = sentinel
        factory_module._THIRD_PARTY_PROMPTS_PATCHED = False

        factory_module.patch_third_party_prompt_defaults()

        assert deepagents_filesystem.FILESYSTEM_SYSTEM_PROMPT == sentinel
        assert deepagents_filesystem.EXECUTION_SYSTEM_PROMPT == sentinel
    finally:
        if had_filesystem:
            deepagents_filesystem.FILESYSTEM_SYSTEM_PROMPT = original_filesystem
        elif hasattr(deepagents_filesystem, "FILESYSTEM_SYSTEM_PROMPT"):
            del deepagents_filesystem.FILESYSTEM_SYSTEM_PROMPT
        if had_execution:
            deepagents_filesystem.EXECUTION_SYSTEM_PROMPT = original_execution
        elif hasattr(deepagents_filesystem, "EXECUTION_SYSTEM_PROMPT"):
            del deepagents_filesystem.EXECUTION_SYSTEM_PROMPT
        deepagents_graph.FilesystemMiddleware = original_filesystem_middleware
        factory_module._THIRD_PARTY_PROMPTS_PATCHED = original_flag


def test_register_compression_middleware_appends_same_instance_on_0_7(monkeypatch) -> None:
    compression = object()
    middleware: list[object] = []
    monkeypatch.setattr(factory_module, "_deepagents_at_least_0_7", lambda: True)

    registered = factory_module._register_compression_middleware(middleware, compression)

    assert registered is True
    assert middleware == [compression]


def test_register_compression_middleware_skips_pre_0_7(monkeypatch) -> None:
    compression = object()
    middleware: list[object] = []
    monkeypatch.setattr(factory_module, "_deepagents_at_least_0_7", lambda: False)

    registered = factory_module._register_compression_middleware(middleware, compression)

    assert registered is False
    assert middleware == []


def test_patch_third_party_prompt_defaults_patches_todo_middleware_as_class() -> None:
    from langchain.agents.middleware.todo import TodoListMiddleware as langchain_todo

    import deepagents.graph as deepagents_graph

    original_flag = factory_module._THIRD_PARTY_PROMPTS_PATCHED
    original_had_todo_middleware = hasattr(deepagents_graph, "TodoListMiddleware")
    original_todo_middleware = getattr(deepagents_graph, "TodoListMiddleware", None)
    original_todo_factory = factory_module._TODO_MIDDLEWARE_FACTORY

    try:
        factory_module._THIRD_PARTY_PROMPTS_PATCHED = False

        factory_module.patch_third_party_prompt_defaults()

        patched = deepagents_graph.TodoListMiddleware
        assert isinstance(patched, type)
        assert patched is not langchain_todo
        assert issubclass(patched, langchain_todo)
        assert patched.__name__ == "TodoListMiddleware"
        assert factory_module._TODO_MIDDLEWARE_FACTORY is patched

        middleware = patched()
        assert middleware.system_prompt == factory_module._COMPACT_TODO_SYSTEM_PROMPT
    finally:
        if original_had_todo_middleware:
            deepagents_graph.TodoListMiddleware = original_todo_middleware
        elif hasattr(deepagents_graph, "TodoListMiddleware"):
            del deepagents_graph.TodoListMiddleware
        factory_module._TODO_MIDDLEWARE_FACTORY = original_todo_factory
        factory_module._THIRD_PARTY_PROMPTS_PATCHED = original_flag


def test_patch_third_party_prompt_defaults_patches_subagent_middleware_as_class() -> None:
    import deepagents.graph as deepagents_graph
    import deepagents.middleware.subagents as deepagents_subagents

    original_flag = factory_module._THIRD_PARTY_PROMPTS_PATCHED
    original_subagent_middleware = deepagents_graph.SubAgentMiddleware

    try:
        factory_module._THIRD_PARTY_PROMPTS_PATCHED = False

        factory_module.patch_third_party_prompt_defaults()

        patched = deepagents_graph.SubAgentMiddleware
        assert isinstance(patched, type)
        assert patched is not deepagents_subagents.SubAgentMiddleware
        assert issubclass(patched, deepagents_subagents.SubAgentMiddleware)
        assert patched.__name__ == "SubAgentMiddleware"
    finally:
        deepagents_graph.SubAgentMiddleware = original_subagent_middleware
        factory_module._THIRD_PARTY_PROMPTS_PATCHED = original_flag


def test_patched_subagent_middleware_defaults_to_compact_task_prompt() -> None:
    from deepagents.backends import StateBackend
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    from langchain_core.messages import AIMessage

    import deepagents.graph as deepagents_graph

    original_flag = factory_module._THIRD_PARTY_PROMPTS_PATCHED
    original_subagent_middleware = deepagents_graph.SubAgentMiddleware

    try:
        factory_module._THIRD_PARTY_PROMPTS_PATCHED = False

        factory_module.patch_third_party_prompt_defaults()
        patched_cls = deepagents_graph.SubAgentMiddleware
        subagents = [
            {
                "name": "worker",
                "description": "test worker",
                "system_prompt": "do work",
                "model": GenericFakeChatModel(messages=iter([AIMessage(content="ok")])),
                "tools": [],
            },
        ]

        middleware = patched_cls(backend=StateBackend(), subagents=subagents)
        assert middleware.system_prompt.startswith(factory_module._COMPACT_TASK_SYSTEM_PROMPT)

        explicit = patched_cls(backend=StateBackend(), subagents=subagents, system_prompt="custom prompt")
        assert explicit.system_prompt.startswith("custom prompt")
    finally:
        deepagents_graph.SubAgentMiddleware = original_subagent_middleware
        factory_module._THIRD_PARTY_PROMPTS_PATCHED = original_flag


@pytest.mark.asyncio
async def test_agent_factory_maps_retry_config_to_deepagents_primitives(
    monkeypatch,
) -> None:
    captured: dict[str, object] = {}

    class _DummyBackend:
        def __init__(self, root_dir: str, **kwargs):
            self.root_dir = root_dir
            self.kwargs = kwargs

    def _fake_create_deep_agent(**kwargs):
        captured.update(kwargs)
        return _DummyGraph()

    monkeypatch.setattr(factory_module, "LocalShellBackend", _DummyBackend)
    monkeypatch.setattr(factory_module, "create_deep_agent", _fake_create_deep_agent)

    llm_factory = _DummyLLMFactory()
    config = SimpleNamespace(
        name="msagent",
        prompt="test prompt",
        llm=SimpleNamespace(),
        tools=None,
        retry=SimpleNamespace(
            enabled=True,
            model=SimpleNamespace(
                enabled=True,
                max_retries=4,
                timeout=77.0,
            ),
            tool=SimpleNamespace(
                enabled=True,
                max_retries=4,
                tools=["alpha_ping"],
                retry_on=["TimeoutError", "ConnectionError"],
                on_failure="error",
                backoff_factor=3.0,
                initial_delay=2.5,
                max_delay=30.0,
                jitter=False,
            ),
        ),
    )

    await AgentFactory(llm_factory=llm_factory).create(
        config=config,
        mcp_client=_DummyMCPClient(),
        llm_config=SimpleNamespace(),
    )

    assert llm_factory.calls[-1]["max_retries"] == 4
    assert llm_factory.calls[-1]["timeout_seconds"] == 77.0

    middleware = captured["middleware"]
    assert isinstance(middleware, list)
    tool_retry = next(item for item in middleware if item.__class__.__name__ == "ToolRetryMiddleware")
    assert tool_retry.max_retries == 4
    assert tool_retry.tools == []
    assert tool_retry._tool_filter == ["alpha_ping"]
    assert tool_retry.retry_on == (TimeoutError, ConnectionError)
    assert tool_retry.on_failure == "error"
    assert tool_retry.backoff_factor == 3.0
    assert tool_retry.initial_delay == 2.5
    assert tool_retry.max_delay == 30.0
    assert tool_retry.jitter is False


@pytest.mark.asyncio
async def test_agent_factory_disables_retry_when_flag_off(
    monkeypatch,
) -> None:
    captured: dict[str, object] = {}

    class _DummyBackend:
        def __init__(self, root_dir: str, **kwargs):
            self.root_dir = root_dir
            self.kwargs = kwargs

    def _fake_create_deep_agent(**kwargs):
        captured.update(kwargs)
        return _DummyGraph()

    monkeypatch.setattr(factory_module, "LocalShellBackend", _DummyBackend)
    monkeypatch.setattr(factory_module, "create_deep_agent", _fake_create_deep_agent)

    llm_factory = _DummyLLMFactory()
    config = SimpleNamespace(
        name="msagent",
        prompt="test prompt",
        llm=SimpleNamespace(),
        tools=None,
        retry=SimpleNamespace(
            enabled=False,
            model=SimpleNamespace(
                enabled=True,
                max_retries=9,
                timeout=200.0,
            ),
            tool=SimpleNamespace(
                enabled=True,
                max_retries=9,
                tools=None,
                retry_on=None,
                on_failure="continue",
                backoff_factor=2.0,
                initial_delay=1.0,
                max_delay=10.0,
                jitter=True,
            ),
        ),
    )

    await AgentFactory(llm_factory=llm_factory).create(
        config=config,
        mcp_client=_DummyMCPClient(),
        llm_config=SimpleNamespace(),
    )

    assert llm_factory.calls[-1]["max_retries"] == 0
    assert llm_factory.calls[-1]["timeout_seconds"] is None
    middleware = captured["middleware"]
    assert isinstance(middleware, list)
    assert all(item.__class__.__name__ != "ToolRetryMiddleware" for item in middleware)


def test_build_model_retry_middleware_should_use_default_streaming_whitelist_when_retry_on_is_none() -> None:
    factory = AgentFactory(llm_factory=_DummyLLMFactory())
    retry_cfg = SimpleNamespace(
        enabled=True,
        model=SimpleNamespace(
            enabled=True,
            max_retries=4,
            timeout=77.0,
            retry_on=None,
            on_failure="error",
        ),
    )

    middleware = factory._build_model_retry_middleware(retry_cfg)

    assert middleware is not None
    assert isinstance(middleware, LoggingModelRetryMiddleware)
    assert middleware.max_retries == 4
    assert middleware.on_failure == "error"


def test_build_model_retry_middleware_should_return_none_when_disabled() -> None:
    factory = AgentFactory(llm_factory=_DummyLLMFactory())

    assert factory._build_model_retry_middleware(None) is None
    assert factory._build_model_retry_middleware(SimpleNamespace(enabled=False)) is None

    disabled_model = SimpleNamespace(
        enabled=True,
        model=SimpleNamespace(enabled=True, max_retries=0),
    )
    assert factory._build_model_retry_middleware(disabled_model) is None


@pytest.mark.asyncio
async def test_agent_factory_adds_tool_result_eviction_middleware_when_output_limit_configured(
    monkeypatch,
) -> None:
    captured: dict[str, object] = {}

    class _DummyBackend:
        def __init__(self, root_dir: str, **kwargs):
            self.root_dir = root_dir
            self.kwargs = kwargs

    def _fake_create_deep_agent(**kwargs):
        captured.update(kwargs)
        return _DummyGraph()

    monkeypatch.setattr(factory_module, "LocalShellBackend", _DummyBackend)
    monkeypatch.setattr(factory_module, "create_deep_agent", _fake_create_deep_agent)

    config = SimpleNamespace(
        name="msagent",
        prompt="test prompt",
        llm=SimpleNamespace(),
        tools=SimpleNamespace(
            patterns=["impl:deepagents:*"],
            execution_timeout_seconds=None,
            output_max_tokens=1234,
        ),
    )

    await AgentFactory(llm_factory=_DummyLLMFactory()).create(
        config=config,
        mcp_client=_DummyMCPClient(),
        llm_config=SimpleNamespace(),
    )

    middleware = captured["middleware"]
    assert isinstance(middleware, list)
    assert any(item.__class__.__name__ == "ToolResultEvictionMiddleware" for item in middleware)


def test_build_agent_backend_persists_conversation_history_under_workdir(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    class _DummyLocalBackend:
        def __init__(self, root_dir: str, **kwargs):
            self.root_dir = root_dir
            self.kwargs = kwargs

    class _DummyFilesystemBackend:
        def __init__(self, *, root_dir, virtual_mode):
            self.root_dir = root_dir
            self.virtual_mode = virtual_mode

    class _DummyCompositeBackend:
        def __init__(self, *, default, routes):
            self.default = default
            self.routes = routes

    monkeypatch.setattr(factory_module, "LocalShellBackend", _DummyLocalBackend)
    monkeypatch.setattr(factory_module, "FilesystemBackend", _DummyFilesystemBackend)
    monkeypatch.setattr(factory_module, "CompositeBackend", _DummyCompositeBackend)

    backend = AgentFactory._build_agent_backend(
        tmp_path,
        enable_large_results=False,
        enable_conversation_history=True,
    )
    conversation_history_backend = backend.routes["/conversation_history/"]

    assert conversation_history_backend.root_dir == (tmp_path / factory_module.CONFIG_CONVERSATION_HISTORY_DIR)
    assert conversation_history_backend.virtual_mode is True


def test_build_agent_backend_inherits_parent_environment(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    captured: dict[str, object] = {}

    class _DummyLocalBackend:
        def __init__(self, root_dir: str, **kwargs):
            captured["root_dir"] = root_dir
            captured.update(kwargs)

    class _DummyFilesystemBackend:
        def __init__(self, *, root_dir, virtual_mode):
            self.root_dir = root_dir
            self.virtual_mode = virtual_mode

    class _DummyCompositeBackend:
        def __init__(self, *, default, routes):
            self.default = default
            self.routes = routes

    monkeypatch.setattr(factory_module, "LocalShellBackend", _DummyLocalBackend)
    monkeypatch.setattr(factory_module, "FilesystemBackend", _DummyFilesystemBackend)
    monkeypatch.setattr(factory_module, "CompositeBackend", _DummyCompositeBackend)

    AgentFactory._build_agent_backend(
        tmp_path,
        enable_large_results=False,
        enable_conversation_history=False,
    )

    assert captured["root_dir"] == str(tmp_path)
    assert captured["inherit_env"] is True
    assert captured["virtual_mode"] is False


@pytest.mark.asyncio
async def test_agent_factory_injects_local_environment_placeholder_into_system_prompt(
    monkeypatch,
) -> None:
    captured: dict[str, object] = {}

    class _DummyBackend:
        def __init__(self, root_dir: str, **kwargs):
            self.root_dir = root_dir
            self.kwargs = kwargs

    def _fake_create_deep_agent(**kwargs):
        captured.update(kwargs)
        return _DummyGraph()

    monkeypatch.setattr(factory_module, "LocalShellBackend", _DummyBackend)
    monkeypatch.setattr(factory_module, "create_deep_agent", _fake_create_deep_agent)

    config = SimpleNamespace(
        name="msagent",
        prompt="test prompt",
        llm=SimpleNamespace(),
        tools=None,
    )

    await AgentFactory(llm_factory=_DummyLLMFactory()).create(
        config=config,
        mcp_client=_DummyMCPClient(),
        llm_config=SimpleNamespace(),
    )

    system_prompt = str(captured.get("system_prompt"))
    assert "test prompt" in system_prompt
    assert "{local_environment_context}" in system_prompt


@pytest.mark.asyncio
async def test_should_prefer_search_mcp_requires_valid_tavily_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(factory_module, "_TAVILY_KEY_VALIDATION_CACHE", {})
    monkeypatch.setattr(
        AgentFactory,
        "_probe_tavily_api_key",
        staticmethod(lambda api_key: _return_true(api_key)),
    )
    mcp_client = SimpleNamespace(
        config=SimpleNamespace(
            servers={
                "tavily-mcp": SimpleNamespace(
                    enabled=True,
                    env={"TAVILY_API_KEY": "tvly-valid-key"},
                )
            }
        )
    )

    assert (
        await AgentFactory._should_prefer_search_mcp(
            mcp_client,
            mcp_tools=[SimpleNamespace(name="tavily_search")],
            mcp_module_map={"tavily_search": "mcp:tavily-mcp"},
            positive_patterns=[],
        )
        is True
    )


@pytest.mark.asyncio
async def test_should_prefer_search_mcp_keeps_builtin_web_search_for_invalid_tavily_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(factory_module, "_TAVILY_KEY_VALIDATION_CACHE", {})
    monkeypatch.setattr(
        AgentFactory,
        "_probe_tavily_api_key",
        staticmethod(lambda api_key: _return_false(api_key)),
    )
    mcp_client = SimpleNamespace(
        config=SimpleNamespace(
            servers={
                "tavily-mcp": SimpleNamespace(
                    enabled=True,
                    env={"TAVILY_API_KEY": "tvly-invalid-key"},
                )
            }
        )
    )

    assert (
        await AgentFactory._should_prefer_search_mcp(
            mcp_client,
            mcp_tools=[SimpleNamespace(name="tavily_search")],
            mcp_module_map={"tavily_search": "mcp:tavily-mcp"},
            positive_patterns=[],
        )
        is False
    )


@pytest.mark.asyncio
async def test_should_prefer_search_mcp_requires_actual_search_tool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(factory_module, "_TAVILY_KEY_VALIDATION_CACHE", {})
    mcp_client = SimpleNamespace(
        config=SimpleNamespace(
            servers={
                "brave-search": SimpleNamespace(
                    enabled=True,
                    env={},
                )
            }
        )
    )

    assert (
        await AgentFactory._should_prefer_search_mcp(
            mcp_client,
            mcp_tools=[SimpleNamespace(name="brave_fetch")],
            mcp_module_map={"brave_fetch": "mcp:brave-search"},
            positive_patterns=[],
        )
        is False
    )


@pytest.mark.asyncio
async def test_should_prefer_search_mcp_prefers_non_tavily_search_tool_when_allowed() -> None:
    mcp_client = SimpleNamespace(
        config=SimpleNamespace(
            servers={
                "brave-search": SimpleNamespace(
                    enabled=True,
                    env={},
                )
            }
        )
    )

    assert (
        await AgentFactory._should_prefer_search_mcp(
            mcp_client,
            mcp_tools=[SimpleNamespace(name="brave_search")],
            mcp_module_map={"brave_search": "mcp:brave-search"},
            positive_patterns=[("mcp", "brave-search", "*")],
        )
        is True
    )


@pytest.mark.asyncio
async def test_should_prefer_search_mcp_keeps_web_search_when_server_not_allowed_by_agent() -> None:
    """A search-capable MCP server that the agent's patterns do not expose must
    not remove the built-in web_search tool.
    """
    mcp_client = SimpleNamespace(
        config=SimpleNamespace(
            servers={
                "ascend-doc-mcp": SimpleNamespace(
                    enabled=True,
                    env={},
                )
            }
        )
    )

    assert (
        await AgentFactory._should_prefer_search_mcp(
            mcp_client,
            mcp_tools=[SimpleNamespace(name="ascend-doc-mcp_search_docs")],
            mcp_module_map={"ascend-doc-mcp_search_docs": "mcp:ascend-doc-mcp"},
            positive_patterns=[("mcp", "msprof-mcp", "*")],
        )
        is False
    )


@pytest.mark.asyncio
async def test_resolve_tavily_api_key_reads_env_placeholders(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-from-env")

    key = AgentFactory._resolve_tavily_api_key(SimpleNamespace(env={"TAVILY_API_KEY": "${TAVILY_API_KEY}"}))

    assert key == "tvly-from-env"


@pytest.mark.asyncio
async def test_probe_tavily_api_key_uses_usage_endpoint_and_caches_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(factory_module, "_TAVILY_KEY_VALIDATION_CACHE", {})
    calls: list[tuple[str, dict[str, str]]] = []
    client_kwargs: dict[str, object] = {}

    class _DummyClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def get(self, url: str, headers: dict[str, str]):
            calls.append((url, headers))
            return SimpleNamespace(status_code=200)

    def _fake_async_client(**kwargs):
        client_kwargs.update(kwargs)
        return _DummyClient()

    monkeypatch.setattr(factory_module.httpx, "AsyncClient", _fake_async_client)

    assert await AgentFactory._probe_tavily_api_key("tvly-valid") is True
    assert await AgentFactory._probe_tavily_api_key("tvly-valid") is True
    assert calls == [("https://api.tavily.com/usage", {"Authorization": "Bearer tvly-valid"})]
    assert client_kwargs["verify"] is True
    assert client_kwargs["follow_redirects"] is True
    assert client_kwargs["max_redirects"] == 3


async def _return_true(_api_key: str) -> bool:
    return True


async def _return_false(_api_key: str) -> bool:
    return False


@pytest.mark.asyncio
async def test_agent_factory_passes_resolved_subagents_to_create_deep_agent(
    monkeypatch,
) -> None:
    captured: dict[str, object] = {}

    class _DummyBackend:
        def __init__(self, root_dir: str, **kwargs):
            self.root_dir = root_dir
            self.kwargs = kwargs

    def _fake_create_deep_agent(**kwargs):
        captured.update(kwargs)
        return _DummyGraph()

    monkeypatch.setattr(factory_module, "LocalShellBackend", _DummyBackend)
    monkeypatch.setattr(factory_module, "create_deep_agent", _fake_create_deep_agent)

    from msagent.configs import SubAgentConfig
    from msagent.configs.llm import LLMConfig, LLMProvider

    llm = LLMConfig.model_construct(
        provider=LLMProvider.OPENAI,
        model="gpt-4",
        max_tokens=1024,
        temperature=0.0,
    )
    explorer = SubAgentConfig.model_construct(
        name="explorer",
        description="explores code",
        prompt="You explore.",
        llm=llm,
    )
    general_purpose = SubAgentConfig.model_construct(
        name="general-purpose",
        description="gp",
        prompt="gp prompt",
        llm=llm,
    )

    config = SimpleNamespace(
        name="msagent",
        prompt="test prompt",
        llm=SimpleNamespace(),
        tools=None,
        subagents=[general_purpose, explorer],
        retry=None,
    )

    await AgentFactory(llm_factory=_DummyLLMFactory()).create(
        config=config,
        mcp_client=_DummyMCPClient(),
        llm_config=SimpleNamespace(),
    )

    subs = captured.get("subagents")
    assert subs is not None
    assert len(subs) == 1
    assert subs[0]["name"] == "explorer"
    assert "You explore." in str(subs[0]["system_prompt"])


def _make_logging_retry_middleware(max_retries: int = 2) -> LoggingModelRetryMiddleware:
    return LoggingModelRetryMiddleware(
        max_retries=max_retries,
        retry_on=(httpx.ReadTimeout,),
        on_failure="error",
        initial_delay=0.0,
        backoff_factor=0.0,
        jitter=False,
    )


def test_logging_model_retry_middleware_logs_each_retry_attempt(caplog) -> None:
    middleware = _make_logging_retry_middleware(max_retries=2)
    attempts: list[int] = []

    def _handler(_request):
        attempts.append(1)
        if len(attempts) < 3:
            raise httpx.ReadTimeout("read timed out")
        return "ok"

    with caplog.at_level(logging.WARNING, logger="msagent.middlewares.model_retry"):
        result = middleware.wrap_model_call(object(), _handler)

    assert result == "ok"
    assert len(attempts) == 3

    warnings = [record for record in caplog.records if record.levelno == logging.WARNING]

    assert len(warnings) == 2

    first, second = (record.getMessage() for record in warnings)
    assert "model call failed with ReadTimeout: read timed out; retrying 1/2 in 0.00s" == first
    assert "model call failed with ReadTimeout: read timed out; retrying 2/2 in 0.00s" == second


def test_logging_model_retry_middleware_logs_final_failure_when_retries_exhausted(caplog) -> None:
    middleware = _make_logging_retry_middleware(max_retries=2)

    def _handler(_request):
        raise httpx.ReadTimeout("read timed out")

    with caplog.at_level(logging.WARNING, logger="msagent.middlewares.model_retry"):
        with pytest.raises(httpx.ReadTimeout):
            middleware.wrap_model_call(object(), _handler)

    warnings = [record for record in caplog.records if record.levelno == logging.WARNING]
    errors = [record for record in caplog.records if record.levelno >= logging.ERROR]
    assert len(warnings) == 2
    assert errors == []


def test_logging_model_retry_middleware_does_not_log_non_retryable_exception(caplog) -> None:
    middleware = _make_logging_retry_middleware(max_retries=2)

    def _handler(_request):
        raise ValueError("bad request")

    with caplog.at_level(logging.WARNING, logger="msagent.middlewares.model_retry"):
        with pytest.raises(ValueError):
            middleware.wrap_model_call(object(), _handler)

    assert caplog.records == []


@pytest.mark.asyncio
async def test_logging_model_retry_middleware_awrap_model_call_logs_retries(caplog) -> None:
    middleware = _make_logging_retry_middleware(max_retries=1)
    attempts: list[int] = []

    async def _handler(_request):
        attempts.append(1)
        if len(attempts) < 2:
            raise httpx.ReadTimeout("read timed out")
        return "ok"

    with caplog.at_level(logging.WARNING, logger="msagent.middlewares.model_retry"):
        result = await middleware.awrap_model_call(object(), _handler)

    assert result == "ok"
    assert len(attempts) == 2

    warnings = [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]
    assert warnings == ["model call failed with ReadTimeout: read timed out; retrying 1/1 in 0.00s"]


def test_logging_model_retry_middleware_emits_retry_notice_to_runtime_context() -> None:
    middleware = _make_logging_retry_middleware(max_retries=2)
    notices: list[RetryNotice] = []

    def _notice_handler(notice: RetryNotice) -> None:
        notices.append(notice)

    request = SimpleNamespace(
        runtime=SimpleNamespace(context=SimpleNamespace(retry_notice_handler=_notice_handler)),
    )
    attempts: list[int] = []

    def _handler(_request):
        attempts.append(1)
        if len(attempts) < 3:
            raise httpx.ReadTimeout("read timed out")
        return "ok"

    result = middleware.wrap_model_call(request, _handler)

    assert result == "ok"
    assert len(attempts) == 3
    assert len(notices) == 2

    first = notices[0]
    second = notices[1]
    assert first.scope == "llm"
    assert first.attempt == 1
    assert first.max_retries == 2
    assert first.delay == 0.0
    assert first.phase == "scheduled"
    assert second.attempt == 2
    assert first.notice_id != second.notice_id


@pytest.mark.asyncio
async def test_logging_model_retry_middleware_awrap_model_call_emits_retry_notice() -> None:
    middleware = _make_logging_retry_middleware(max_retries=1)
    notices: list[RetryNotice] = []

    async def _notice_handler(notice: RetryNotice) -> None:
        notices.append(notice)

    request = SimpleNamespace(
        runtime=SimpleNamespace(context=SimpleNamespace(retry_notice_handler=_notice_handler)),
    )

    async def _handler(_request):
        raise httpx.ReadTimeout("read timed out")

    with pytest.raises(httpx.ReadTimeout):
        await middleware.awrap_model_call(request, _handler)
    await asyncio.sleep(0)

    assert len(notices) == 1
    assert notices[0].scope == "llm"
    assert notices[0].attempt == 1
    assert notices[0].max_retries == 1


def _make_compression_factory(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[AgentFactory, dict[str, object]]:
    captured: dict[str, object] = {}

    class _FakeSummarizationMiddleware:
        def __init__(self, **kwargs) -> None:
            captured.update(kwargs)

    monkeypatch.setattr(factory_module, "SummarizationMiddleware", _FakeSummarizationMiddleware)
    monkeypatch.setattr(
        factory_module,
        "render_compression_summary_prompt",
        lambda prompt, working_dir: "rendered-prompt",
    )
    factory = AgentFactory(
        llm_factory=SimpleNamespace(create=lambda _config: SimpleNamespace()),
        tool_factory=SimpleNamespace(),
    )
    return factory, captured


def test_build_compression_middleware_should_set_token_trigger_when_auto_compress_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    factory, captured = _make_compression_factory(monkeypatch)
    compression_config = SimpleNamespace(
        auto_compress_enabled=True,
        auto_compress_threshold=0.5,
        llm=None,
        prompt="Summarize",
        messages_to_keep=6,
    )
    middleware = factory._build_compression_middleware(
        compression_config=compression_config,
        main_llm_config=SimpleNamespace(context_window=1000),
        agent_backend=object(),
        working_dir=Path("."),
    )
    assert middleware is not None
    assert captured["trigger"] == ("tokens", 500)
    assert captured["keep"] == ("messages", 6)
    assert captured["summary_prompt"] == "rendered-prompt"


def test_build_compression_middleware_should_not_set_trigger_when_auto_compress_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    factory, captured = _make_compression_factory(monkeypatch)
    compression_config = SimpleNamespace(
        auto_compress_enabled=False,
        auto_compress_threshold=0.85,
        llm=None,
        prompt="Summarize",
        messages_to_keep=4,
    )
    factory._build_compression_middleware(
        compression_config=compression_config,
        main_llm_config=SimpleNamespace(context_window=1000),
        agent_backend=object(),
        working_dir=Path("."),
    )
    assert captured["trigger"] is None
    assert captured["keep"] == ("messages", 4)


def test_build_compression_middleware_should_not_set_trigger_when_context_window_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    factory, captured = _make_compression_factory(monkeypatch)
    compression_config = SimpleNamespace(
        auto_compress_enabled=True,
        auto_compress_threshold=0.85,
        llm=None,
        prompt="Summarize",
        messages_to_keep=6,
    )
    factory._build_compression_middleware(
        compression_config=compression_config,
        main_llm_config=SimpleNamespace(),
        agent_backend=object(),
        working_dir=Path("."),
    )
    assert captured["trigger"] is None
    assert captured["keep"] == ("messages", 6)


def test_build_compression_middleware_should_prefer_compression_llm_when_separately_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created_configs: list[object] = []

    class _FakeSummarizationMiddleware:
        def __init__(self, **kwargs) -> None:
            del kwargs

    def fake_create(config):
        created_configs.append(config)
        return SimpleNamespace()

    monkeypatch.setattr(factory_module, "SummarizationMiddleware", _FakeSummarizationMiddleware)
    monkeypatch.setattr(
        factory_module,
        "render_compression_summary_prompt",
        lambda prompt, working_dir: "rendered-prompt",
    )
    factory = AgentFactory(
        llm_factory=SimpleNamespace(create=fake_create),
        tool_factory=SimpleNamespace(),
    )

    compression_llm_config = SimpleNamespace(model="compression-model")
    compression_config = SimpleNamespace(
        auto_compress_enabled=False,
        auto_compress_threshold=0.85,
        llm=compression_llm_config,
        prompt="Summarize",
        messages_to_keep=6,
    )
    factory._build_compression_middleware(
        compression_config=compression_config,
        main_llm_config=SimpleNamespace(context_window=1000),
        agent_backend=object(),
        working_dir=Path("."),
    )

    assert len(created_configs) == 1
    assert created_configs[0] is compression_llm_config


class _CaptureDeepAgent:
    def __init__(self) -> None:
        self.middleware: list = []

    def __call__(self, **kwargs):
        self.middleware = kwargs.get("middleware", [])
        return SimpleNamespace()


class _CaptureStateSchemaDeepAgent:
    def __init__(self) -> None:
        self.state_schema: Any = None

    def __call__(self, state_schema=None, **kwargs):
        self.state_schema = state_schema
        return SimpleNamespace()


async def _run_create_with_fake_deepagents(
    monkeypatch: pytest.MonkeyPatch,
    dist_version: str,
    capture: Any,
) -> None:
    class _DummyMCP:
        module_map: dict[str, str] = {}

        async def tools(self):
            return []

    monkeypatch.setattr(factory_module, "get_dist_version", lambda _name: dist_version)
    monkeypatch.setattr(factory_module, "_DEEPAGENTS_VERSION_AT_LEAST_0_7", None)
    monkeypatch.setattr(factory_module, "create_deep_agent", capture)
    await AgentFactory(llm_factory=_DummyLLMFactory()).create(
        config=SimpleNamespace(
            name="todo-probe",
            prompt="test prompt",
            llm=SimpleNamespace(),
            tools=None,
        ),
        mcp_client=_DummyMCP(),
        llm_config=SimpleNamespace(),
    )


async def _create_with_fake_deepagents(monkeypatch: pytest.MonkeyPatch, dist_version: str) -> list:
    capture = _CaptureDeepAgent()
    await _run_create_with_fake_deepagents(monkeypatch, dist_version, capture)
    return [type(m).__name__ for m in capture.middleware]


@pytest.mark.asyncio
async def test_agent_factory_should_not_self_mount_todo_middleware_when_deepagents_below_0_7(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    factory_module.patch_third_party_prompt_defaults()
    names = await _create_with_fake_deepagents(monkeypatch, "0.6.12")
    assert not any("TodoList" in name for name in names)


@pytest.mark.asyncio
async def test_agent_factory_should_self_mount_todo_middleware_when_deepagents_at_least_0_7(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    factory_module.patch_third_party_prompt_defaults()
    names = await _create_with_fake_deepagents(monkeypatch, "0.7.10")
    assert any("TodoList" in name for name in names)


@pytest.mark.asyncio
async def test_agent_factory_should_pass_state_schema_when_deepagents_supports_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    factory_module.patch_third_party_prompt_defaults()
    capture = _CaptureStateSchemaDeepAgent()
    await _run_create_with_fake_deepagents(monkeypatch, "0.6.12", capture)
    assert capture.state_schema is factory_module.AgentState


class _SkillsLikeState(TypedDict):
    skills_metadata: list[str]


class _ExtraChannelMiddleware(AgentMiddleware):
    """Middleware writing a non-standard channel, mirroring skills/summarization."""

    state_schema = _SkillsLikeState

    def before_agent(self, state, runtime):
        return {"skills_metadata": ["demo"]}


class _ToolBindingFakeModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def test_create_deep_agent_should_merge_middleware_channels_with_msagent_state_schema() -> None:
    """Real deepagents (not stubbed): msagent's AgentState must be merged with
    middleware-declared channels, not used as a replacement schema, so agents
    with skills/compression enabled can build and run a full turn.
    """
    model = _ToolBindingFakeModel(messages=iter([AIMessage(content="ok")]))
    agent = factory_module.create_deep_agent(
        model=model,
        backend=StateBackend(),
        state_schema=factory_module.AgentState,
        middleware=[_ExtraChannelMiddleware()],
    )
    result = asyncio.run(agent.ainvoke({"messages": [HumanMessage("hi")]}))
    assert result["skills_metadata"] == ["demo"]
    assert [m.content for m in result["messages"]] == ["hi", "ok"]


class _MemoryDownload:
    def __init__(self, content: bytes | None, error: str | None = None) -> None:
        self.content = content
        self.error = error


class _MemoryBackend:
    def __init__(self, content: bytes) -> None:
        self.content = content
        self.paths: list[list[str]] = []

    def download_files(self, paths: list[str]) -> list[_MemoryDownload]:
        self.paths.append(list(paths))
        return [_MemoryDownload(self.content) for _ in paths]

    async def adownload_files(self, paths: list[str]) -> list[_MemoryDownload]:
        return self.download_files(paths)


def test_resolve_existing_paths_uses_parent_for_a_single_skill_directory(tmp_path: Path) -> None:
    skill = tmp_path / "repo" / "my-skill"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\nname: my-skill\n---\n", encoding="utf-8")

    sources = AgentFactory._resolve_existing_paths([skill, skill])

    assert sources == [str(skill.parent)]


def test_resolve_existing_paths_keeps_category_and_grouped_layouts(tmp_path: Path) -> None:
    category = tmp_path / "skills" / "minos"
    nested = category / "document-ux-review"
    nested.mkdir(parents=True)
    (nested / "SKILL.md").write_text("---\nname: document-ux-review\n---\n", encoding="utf-8")

    assert AgentFactory._resolve_existing_paths(category) == [str(category)]
    assert AgentFactory._resolve_existing_paths(tmp_path / "skills") == [str(category)]


def test_resolve_existing_paths_discovers_skills_inside_new_group_directories(tmp_path: Path) -> None:
    skills_root = tmp_path / "skills"
    group = skills_root / "profiler" / "A"
    skill = group / "new-skill"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\nname: new-skill\n---\n", encoding="utf-8")

    assert AgentFactory._resolve_existing_paths(skills_root) == [str(group)]


def test_agent_factory_filters_skills_by_module_group_and_name() -> None:
    from msagent.skills.factory import Skill

    skills = [
        Skill(
            name="msopprof-a",
            description="grouped skill",
            category="operator",
            group="msopprof",
            path=Path("/skills/operator/msopprof/msopprof-a/SKILL.md"),
        ),
        Skill(
            name="other-skill",
            description="other group",
            category="operator",
            group="A",
            path=Path("/skills/operator/A/other-skill/SKILL.md"),
        ),
        Skill(
            name="legacy-skill",
            description="legacy layout",
            category="operator",
            path=Path("/skills/operator/legacy-skill/SKILL.md"),
        ),
    ]

    selected = AgentFactory._filter_skills_by_patterns(skills, ["operator/msopprof:msopprof-*"])
    legacy_compatible = AgentFactory._filter_skills_by_patterns(skills, ["operator:*"])

    assert [skill.name for skill in selected] == ["msopprof-a"]
    assert {skill.name for skill in legacy_compatible} == {"msopprof-a", "other-skill", "legacy-skill"}


def test_resolve_memory_sources_keeps_path_when_file_is_missing(tmp_path: Path) -> None:
    sources = AgentFactory._resolve_memory_sources(tmp_path)

    assert sources == [str(tmp_path / "memory.md")]
    assert not (tmp_path / "memory.md").exists()


def test_refreshing_memory_middleware_reloads_after_cached_contents() -> None:
    backend = _MemoryBackend(b"- prefer Chinese\n")
    middleware = factory_module._RefreshingMemoryMiddleware(
        backend=backend,
        sources=["/tmp/memory.md"],
        system_prompt=factory_module._COMPACT_MEMORY_SYSTEM_PROMPT,
    )

    update = middleware.before_agent(
        {"memory_contents": {"/tmp/memory.md": "stale"}},
        None,
        None,
    )

    assert update is not None
    assert update["memory_contents"]["/tmp/memory.md"] == "- prefer Chinese\n"
    assert "edit_file" in middleware.system_prompt
    assert "unchanged" in middleware.system_prompt
    assert "does not start with" in factory_module._COMPACT_FILESYSTEM_SYSTEM_PROMPT
    assert "`delete`" in factory_module._COMPACT_FILESYSTEM_SYSTEM_PROMPT


@pytest.mark.asyncio
async def test_refreshing_memory_middleware_reloads_async() -> None:
    backend = _MemoryBackend(b"- prefer Chinese\n")
    middleware = factory_module._RefreshingMemoryMiddleware(
        backend=backend,
        sources=["/tmp/memory.md"],
        system_prompt=factory_module._COMPACT_MEMORY_SYSTEM_PROMPT,
    )

    update = await middleware.abefore_agent(
        {"memory_contents": {"/tmp/memory.md": "stale"}},
        None,
        None,
    )

    assert update is not None
    assert update["memory_contents"]["/tmp/memory.md"] == "- prefer Chinese\n"


def test_subagent_middleware_includes_memory_and_todo_on_deepagents_0_7(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(factory_module, "_DEEPAGENTS_VERSION_AT_LEAST_0_7", True)
    factory_module.patch_third_party_prompt_defaults()
    extra = AgentFactory()._subagent_extra_middleware(
        sub=SimpleNamespace(retry=None, tools=None, skills=None),
        agent_backend=object(),
        fallback_retry=None,
        skills_sources=[],
        memory_sources=["/tmp/memory.md"],
        allowed_skills=None,
    )
    names = [type(item).__name__ for item in extra]

    assert "_RefreshingMemoryMiddleware" in names
    assert any("TodoList" in name for name in names)
