"""Exercise the real adapter's stream handling with deterministic native messages."""

import asyncio
import json
from dataclasses import dataclass, replace
from types import SimpleNamespace

import pytest

from domain_agents.common.agent_sdk import AgentCall, AgentSDK, BackendSpec, ToolPolicy, ToolRegistry


@dataclass
class SystemMessage:
    subtype: str
    data: dict


@dataclass
class ResultMessage:
    subtype: str = "success"
    is_error: bool = False
    session_id: str = "session-1"
    usage: dict | None = None
    result: str = "done"
    structured_output: dict | None = None
    total_cost_usd: float | None = 0.01
    num_turns: int = 3
    parent_tool_use_id: str | None = None


@pytest.mark.parametrize("max_depth", [0, 1])
def test_adapter_supplies_subagent_protocol_for_business_only_prompt(tmp_path, monkeypatch, max_depth, sdk_client_from_stream):
    import sys

    from domain_agents.common.agent_sdk import SubagentSpec

    captured = []
    business_prompt = "将方案交给 reviewer 子 Agent 复核。"

    async def query(prompt, options):
        captured.append(options)
        assert options.mcp_servers == {}
        assert list(options.agents) == (["reviewer"] if max_depth else [])
        if max_depth:
            assert options.agents["reviewer"].description == "独立复核专家"
            assert "Agent" in options.tools
            assert "Agent" not in options.disallowed_tools
        yield ResultMessage(
            session_id=f"session-{len(captured)}",
            structured_output={"text": "done", "data_json": '{"approved":true}'},
        )

    fake = SimpleNamespace(
        ClaudeSDKClient=sdk_client_from_stream(query),
        ClaudeAgentOptions=lambda **kwargs: SimpleNamespace(**kwargs),
        SystemMessage=SystemMessage,
        ResultMessage=ResultMessage,
        HookMatcher=lambda **kwargs: kwargs,
        AgentDefinition=lambda **kwargs: SimpleNamespace(**kwargs),
        tool=lambda name, description, schema: lambda handler: SimpleNamespace(name=name, schema=schema, handler=handler),
        create_sdk_mcp_server=lambda **kwargs: kwargs,
    )
    monkeypatch.setitem(sys.modules, "claude_agent_sdk", fake)
    child = SubagentSpec(
        "reviewer", "独立复核专家", BackendSpec("claude", "model"), "独立复核方案。",
        (), (), ToolPolicy(), ToolRegistry(),
    )
    call = AgentCall(
        "main", BackendSpec("claude", "model"), business_prompt, (), (), ToolPolicy(),
        ToolRegistry(), "run", "main-call", "检查方案。", tmp_path, tmp_path / "run", "approve",
        subagents={"reviewer": child},
    )

    async def scenario():
        async with AgentSDK(max_depth=max_depth, max_concurrency=1) as sdk:
            result = await sdk.run(call)
        assert result.status == "completed"
        assert call.system_prompt == business_prompt
        assert "delegate" not in business_prompt
        assert captured[0].system_prompt.startswith(business_prompt)
        if max_depth:
            assert len(captured) == 1
            assert "mcp__application__delegate" not in captured[0].system_prompt
            assert '"reviewer": "独立复核专家"' in captured[0].system_prompt
        else:
            assert len(captured) == 1
            assert "Registered native subagents" in captured[0].system_prompt
            assert "Agent" in captured[0].disallowed_tools
            assert captured[0].mcp_servers == {}

    asyncio.run(scenario())


@pytest.mark.parametrize("skill_reference", ["role-skills:workflow-guide", "workflow-guide", "read-files", None])
def test_adapter_supplies_skill_protocol_and_matching_tool_grants(tmp_path, monkeypatch, skill_reference, sdk_client_from_stream):
    import sys

    from domain_agents.common.agent_sdk import SkillSpec

    source = tmp_path / "workflow-guide"
    source.mkdir()
    source_text = "---\nname: workflow-guide\ndescription: 工作流指导 Skill\n---\n组织任务。\n"
    (source / "SKILL.md").write_text(source_text, encoding="utf-8")
    business_prompt = f"调用 {skill_reference} 这个 Skill。" if skill_reference else "独立完成任务。"
    if skill_reference == "read-files":
        business_prompt = f"直接读取 {source / 'SKILL.md'} 和相对资料使用 workflow-guide 技能。"

    async def query(prompt, options):
        assert options.system_prompt.startswith(business_prompt)
        assert "[SDK skill invocation protocol]" in options.system_prompt
        hook = options.hooks["PreToolUse"][0]["hooks"][0]
        decision = await hook(
            {"tool_name": "Skill", "tool_input": {"skill": "role-skills:workflow-guide"}}, "skill-1", None
        )
        if skill_reference:
            assert options.skills == ["role-skills:workflow-guide"]
            assert "Skill" in options.tools
            assert "invoke the Skill tool" in options.system_prompt
            assert "short skill ID" in options.system_prompt
            assert '"role-skills:workflow-guide"' in options.system_prompt
            assert '"guides:workflow-guide": "role-skills:workflow-guide"' in options.system_prompt
            assert decision["hookSpecificOutput"]["permissionDecision"] == "allow"
            assert "Do not substitute reading SKILL.md" not in options.system_prompt
            assert "honor that workflow using authorized file tools" in options.system_prompt
            if skill_reference == "read-files":
                decision = await hook(
                    {"tool_name": "Read", "tool_input": {"file_path": str(source / "SKILL.md")}}, "read-1", None
                )
                assert decision["hookSpecificOutput"]["permissionDecision"] == "allow"
        else:
            assert options.skills == []
            assert "Skill" not in options.tools
            assert "No registered skills or Skill tool" in options.system_prompt
            assert "invoke the Skill tool" not in options.system_prompt
            assert decision["hookSpecificOutput"]["permissionDecision"] == "deny"
        yield ResultMessage(structured_output={"text": "done", "data_json": None})

    fake = SimpleNamespace(
        ClaudeSDKClient=sdk_client_from_stream(query),
        ClaudeAgentOptions=lambda **kwargs: SimpleNamespace(**kwargs),
        SystemMessage=SystemMessage,
        ResultMessage=ResultMessage,
        HookMatcher=lambda **kwargs: kwargs,
    )
    monkeypatch.setitem(sys.modules, "claude_agent_sdk", fake)
    call = AgentCall(
        "main", BackendSpec("claude", "model"), business_prompt,
        (SkillSpec("workflow-guide", source, ("guides:workflow-guide",)),) if skill_reference else (), (),
        ToolPolicy(builtin=("read_file",) if skill_reference == "read-files" else ()),
        ToolRegistry(), "run", "main-call", "完成任务。", tmp_path, tmp_path / "run", "approve",
    )

    async def scenario():
        async with AgentSDK() as sdk:
            result = await sdk.run(call)
        assert result.status == "completed", result.error
        assert call.system_prompt == business_prompt
        assert (source / "SKILL.md").read_text(encoding="utf-8") == source_text

    asyncio.run(scenario())


@pytest.mark.parametrize("granted", [False, True])
def test_adapter_maps_registered_application_names_without_broadening_grants(tmp_path, monkeypatch, granted, sdk_client_from_stream):
    import sys

    business_prompt = "调用 inspect_model 工具。"
    calls = []
    registry = ToolRegistry()

    async def get_fixture(arguments):
        calls.append(arguments)
        return {"receipt": "fixture-receipt"}

    registry.register_tool(
        "inspect_model", "获取模型信息", {"type": "object", "properties": {}, "additionalProperties": False},
        get_fixture,
    )

    async def query(prompt, options):
        assert options.system_prompt.startswith(business_prompt)
        hook = options.hooks["PreToolUse"][0]["hooks"][0]
        for name, expected in [("inspect_model", "allow" if granted else "deny"), ("other_fixture", "deny")]:
            decision = await hook({"tool_name": f"mcp__application__{name}", "tool_input": {}}, name, None)
            assert decision["hookSpecificOutput"]["permissionDecision"] == expected
        if granted:
            assert '"inspect_model": "mcp__application__inspect_model"' in options.system_prompt
            assert "other_fixture" not in options.system_prompt
            tool = options.mcp_servers["application"]["tools"][0]
            authorized = await hook(
                {"tool_name": "mcp__application__inspect_model", "tool_input": {}}, "execute", None
            )
            result = await tool.handler(authorized["hookSpecificOutput"]["updatedInput"])
            assert json.loads(result["content"][0]["text"]) == {"receipt": "fixture-receipt"}
        else:
            assert "SDK application tool invocation protocol" not in options.system_prompt
            assert options.mcp_servers == {}
        yield ResultMessage(structured_output={"text": "done", "data_json": None})

    fake = SimpleNamespace(
        ClaudeSDKClient=sdk_client_from_stream(query), ClaudeAgentOptions=lambda **kwargs: SimpleNamespace(**kwargs),
        SystemMessage=SystemMessage, ResultMessage=ResultMessage, HookMatcher=lambda **kwargs: kwargs,
        tool=lambda name, description, schema: lambda handler: SimpleNamespace(name=name, handler=handler),
        create_sdk_mcp_server=lambda **kwargs: kwargs,
    )
    monkeypatch.setitem(sys.modules, "claude_agent_sdk", fake)
    call = AgentCall(
        "main", BackendSpec("claude", "model"), business_prompt, (), (),
        ToolPolicy(application=("inspect_model",) if granted else ()), registry,
        "run", "main-call", "完成任务。", tmp_path, tmp_path / "run", "approve",
    )

    async def scenario():
        async with AgentSDK() as sdk:
            result = await sdk.run(call)
        assert result.status == "completed", result.error
        assert calls == ([{}] if granted else [])
        assert call.system_prompt == business_prompt

    asyncio.run(scenario())


def test_adapter_maps_builtin_and_external_names_with_output_protocol(tmp_path):
    from domain_agents.common.agent_sdk import MCPServerSpec
    from domain_agents.common.agent_sdk.claude import ClaudeInvocation
    from domain_agents.common.agent_sdk.trace import InvocationTrace

    business = "用 read_file 查看文件，再用 knowledge/search 搜索证据，最后返回包含 verdict 的 JSON。"
    call = AgentCall(
        "reviewer", BackendSpec("claude", "model"), business, (),
        (MCPServerSpec("knowledge", "http", url="https://example.test/mcp"),),
        ToolPolicy(builtin=("read_file", "search"), mcp=("knowledge/search",)), ToolRegistry(),
        "run", "call", "复核方案", tmp_path, tmp_path / "run", "approve",
    )
    invocation = ClaudeInvocation(call, InvocationTrace(call, None), None)
    fake = SimpleNamespace(ClaudeAgentOptions=lambda **kwargs: SimpleNamespace(**kwargs), HookMatcher=lambda **kwargs: kwargs)
    options = invocation._options(fake, [], [], None, ("mcp__knowledge__delete",))
    assert options.system_prompt.startswith(business)
    assert '"read_file": ["Read"]' in options.system_prompt
    assert '"search": ["Glob", "Grep"]' in options.system_prompt
    assert '"knowledge/search": "mcp__knowledge__search"' in options.system_prompt
    assert "SDK output protocol" in options.system_prompt
    assert "data_json is a JSON-encoded domain object" in options.system_prompt
    assert options.tools == ["Read", "Glob", "Grep"]
    assert "mcp__knowledge__delete" in options.disallowed_tools
    assert "mcp__knowledge__delete" not in options.system_prompt
    assert "Bash" not in options.tools

    async def check_permissions():
        hook = options.hooks["PreToolUse"][0]["hooks"][0]
        for name, expected in [("Read", "allow"), ("Grep", "allow"), ("mcp__knowledge__search", "allow"),
                               ("Bash", "deny"), ("mcp__knowledge__delete", "deny")]:
            decision = await hook({"tool_name": name, "tool_input": {}}, "call", None)
            assert decision["hookSpecificOutput"]["permissionDecision"] == expected

    asyncio.run(check_permissions())
    assert call.system_prompt == business


def test_adapter_normalizes_native_stream(tmp_path, monkeypatch, sdk_client_from_stream):
    # 宿主机活凭证/活模型名不得渗进断言面：本测试断的是覆盖项同步进
    # 子进程 env 的形态，启动环境里的同名键先清空
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("ANTHROPIC_MODEL", raising=False)
    import sys

    captured = []
    closed = []

    async def query(prompt, options):
        captured.append(options)
        session = options.resume or options.extra_args["session-id"]
        try:
            yield SystemMessage("init", {"session_id": session})
            yield ResultMessage(
                session_id=session,
                usage={"input_tokens": 7},
                structured_output={"text": "done", "data_json": '{"status":"ok","answer":42}'},
            )
        finally:
            closed.append(True)

    fake = SimpleNamespace(
        ClaudeSDKClient=sdk_client_from_stream(query),
        ClaudeAgentOptions=lambda **kwargs: (
            SimpleNamespace(resume=None, **kwargs) if "resume" not in kwargs else SimpleNamespace(**kwargs)
        ),
        SystemMessage=SystemMessage,
        ResultMessage=ResultMessage,
        HookMatcher=lambda **kwargs: kwargs,
    )
    monkeypatch.setitem(sys.modules, "claude_agent_sdk", fake)
    call = AgentCall(
        "worker",
        BackendSpec("claude", "model"),
        "worker",
        (),
        (),
        ToolPolicy(),
        ToolRegistry(),
        "run",
        "one",
        "work",
        tmp_path,
        tmp_path / "run",
        "approve",
    )
    call = replace(call, backend=BackendSpec("claude", "model", {"ANTHROPIC_API_KEY": "explicit-private-key"}), max_turns=7,
                   new_session_id="abd62b14-1891-4baf-bf35-23947b7b418f")

    async def scenario():
        async with AgentSDK() as sdk:
            first = await sdk.run(call)
            second = await sdk.run(replace(call, invocation_id="two", resume=first.backend_session_id,
                                           new_session_id=None))
        assert first.status == second.status == "completed"
        assert first.data == {"status": "ok", "answer": 42}
        assert first.usage == {"input_tokens": 7, "total_cost_usd": 0.01, "num_turns": 3}
        assert captured[0].max_turns == 7
        assert captured[0].extra_args == {"session-id": call.new_session_id}
        assert captured[1].resume == call.new_session_id
        assert not hasattr(captured[1], "extra_args")
        assert captured[0].tools == []
        assert captured[0].env["ANTHROPIC_API_KEY"] == "explicit-private-key"
        assert captured[0].env["ANTHROPIC_AUTH_TOKEN"] == "explicit-private-key"
        assert captured[0].env["ANTHROPIC_MODEL"] == "model"
        assert "explicit-private-key" not in (first.trace_dir / "input.json").read_text()
        runtime = json.loads((first.trace_dir / "runtime.json").read_text(encoding="utf-8"))
        assert runtime["system_prompt"] == captured[0].system_prompt
        assert "SDK output protocol" in runtime["system_prompt"]
        assert "explicit-private-key" not in str(runtime)
        assert "Agent" in captured[0].disallowed_tools
        assert len(closed) == 2

    asyncio.run(scenario())


@pytest.mark.parametrize("payload", ['[]', 'not JSON'])
def test_adapter_rejects_invalid_domain_result(tmp_path, monkeypatch, payload, sdk_client_from_stream):
    import sys

    async def query(prompt, options):
        yield ResultMessage(structured_output={"text": "bad", "data_json": payload})

    fake = SimpleNamespace(
        ClaudeSDKClient=sdk_client_from_stream(query),
        ClaudeAgentOptions=lambda **kwargs: SimpleNamespace(**kwargs),
        SystemMessage=SystemMessage,
        ResultMessage=ResultMessage,
        HookMatcher=lambda **kwargs: kwargs,
    )
    monkeypatch.setitem(sys.modules, "claude_agent_sdk", fake)
    call = AgentCall(
        "worker",
        BackendSpec("claude", "model"),
        "worker",
        (),
        (),
        ToolPolicy(),
        ToolRegistry(),
        "run",
        "one",
        "work",
        tmp_path,
        tmp_path / "run",
        "approve",
    )

    async def scenario():
        async with AgentSDK() as sdk:
            result = await sdk.run(call)
        assert result.status == "failed"
        assert result.backend_session_id == "session-1"

    asyncio.run(scenario())


@pytest.mark.parametrize("ending", ["final", "invalid", "backend_error", "disconnect_error"])
def test_adapter_owns_shutdown_after_root_result(tmp_path, monkeypatch, sdk_client_from_stream, ending):
    import sys

    events = []

    async def stream(prompt, options):
        try:
            # A child's result and an unstructured turn must not finish the root job.
            yield ResultMessage(parent_tool_use_id="child-tool", structured_output={
                "text": "child", "data_json": '{"child":true}',
            })
            events.append("after_child")
            yield ResultMessage()
            events.append("after_intermediate")
            if ending == "backend_error":
                yield ResultMessage(subtype="error_max_turns", is_error=True)
            else:
                yield ResultMessage(structured_output={
                    "text": "root", "data_json": '[]' if ending == "invalid" else '{"answer":42}',
                })
            events.append("waited_for_eof")
            await asyncio.Event().wait()
        finally:
            events.append("stream_closed")

    BaseClient = sdk_client_from_stream(stream)

    class Client(BaseClient):
        async def __aenter__(self):
            self.owner = asyncio.current_task()
            return self

        async def __aexit__(self, *exc):
            assert asyncio.current_task() is self.owner
            await super().__aexit__(*exc)
            events.append("disconnected")
            if ending == "disconnect_error":
                raise RuntimeError("disconnect failed")

    monkeypatch.setitem(sys.modules, "claude_agent_sdk", SimpleNamespace(
        ClaudeSDKClient=Client, ClaudeAgentOptions=lambda **kw: SimpleNamespace(**kw),
        SystemMessage=SystemMessage, ResultMessage=ResultMessage, HookMatcher=lambda **kw: kw,
    ))
    call = AgentCall(
        "worker", BackendSpec("claude", "model"), "worker", (), (), ToolPolicy(), ToolRegistry(),
        "run", "one", "work", tmp_path, tmp_path / "run", "approve", timeout_sec=1,
    )

    async def scenario():
        async with AgentSDK() as sdk:
            result = await sdk.run(call)
        assert result.status == ("completed" if ending == "final" else "failed"), result.error
        if ending == "final":
            assert result.data == {"answer": 42}
            assert result.text == "root"
        assert events == ["after_child", "after_intermediate", "stream_closed", "disconnected"]

    asyncio.run(scenario())
