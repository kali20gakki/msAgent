"""Native role graph contracts using the installed SDK's real definitions."""

import asyncio
import json
from contextlib import asynccontextmanager
from dataclasses import replace
from types import SimpleNamespace

import claude_agent_sdk as cc
import pytest

from domain_agents.common.agent_sdk import (
    AgentCall,
    AgentSDK,
    BackendSpec,
    SkillSpec,
    SubagentSpec,
    ToolPolicy,
    ToolRegistry,
)
from domain_agents.common.agent_sdk.claude import ClaudeInvocation
from domain_agents.common.agent_sdk.native_agents import NativeAgents
from domain_agents.common.agent_sdk.trace import InvocationTrace


def setup_graph(tmp_path, *, max_depth=2, remaining=8, independent=False):
    registry = ToolRegistry()

    async def fixture(arguments):
        return {"receipt": "child-receipt"}

    registry.register_tool("fixture", "Fixture", {"type": "object", "additionalProperties": False}, fixture)
    skill = tmp_path / "guide"
    skill.mkdir()
    (skill / "SKILL.md").write_text("---\nname: guide\ndescription: Test\n---\nInspect evidence.")
    leaf = SubagentSpec("leaf", "Review", BackendSpec("claude", "model"), "Review.", (), (),
                        ToolPolicy(), ToolRegistry())
    child = SubagentSpec(
        "child", "Analyze", BackendSpec("claude", "other-model", {"ENDPOINT": "other"} if independent else {}),
        "Analyze and call leaf subagent.", (SkillSpec("guide", skill),), (),
        ToolPolicy(application=("fixture",)), registry, subagents={"leaf": leaf},
    )
    call = AgentCall("main", BackendSpec("claude", "model"), "Call child subagent.", (), (),
                     ToolPolicy(builtin=("shell",)), ToolRegistry(), "run", "root", "Analyze.",
                     tmp_path, tmp_path / "run", "approve", subagents={"child": child, "leaf": leaf})
    root = ClaudeInvocation(call, InvocationTrace(call, None), None)
    root.execution_limits = max_depth, 1, {"remaining": remaining}
    root.session_id = "native-session"
    graph = NativeAgents(root, cc, None)
    root.native_agents = graph
    return root, graph


def allowed(result):
    return result["hookSpecificOutput"]["permissionDecision"] == "allow"


async def spawn(graph, role="child", *, agent_id="agent-child", parent=None, tool_id="spawn"):
    request = {"tool_name": "Agent", "tool_input": {"subagent_type": role, "prompt": "work"}}
    if parent:
        request["agent_id"] = parent
    assert allowed(await graph.tool_hook(request, tool_id, None))
    await graph.start_hook({"agent_type": role, "agent_id": agent_id, "session_id": "native-session"}, None, None)
    return graph.active[agent_id][0]


def test_native_inventory_is_role_specific_and_no_delegate(tmp_path):
    async def scenario():
        root, graph = setup_graph(tmp_path)
        options = await graph.options()
        assert set(options.agents) == {"child", "leaf"}
        assert options.agents["child"].model == "other-model"
        assert options.agents["child"].skills == ["role-skills:guide"]
        assert "Bash" not in options.agents["child"].tools
        assert "Agent" not in options.agents["leaf"].tools
        assert "Agent" in options.agents["child"].tools
        assert "delegate" not in root._system_prompt([])
        assert options.env["CLAUDE_CODE_MAX_CONCURRENT_SUBAGENTS"] == "2"
        assert not any(name.endswith("__delegate") for state in graph.templates.values() for name in state._allowed)

    asyncio.run(scenario())


@pytest.mark.parametrize("default_role", ["main", "child"])
def test_default_inventory_keeps_explicit_role_and_managed_tool_boundaries(tmp_path, default_role):
    async def scenario():
        root, _ = setup_graph(tmp_path)
        if default_role == "main":
            root.call = replace(root.call, tool_policy=ToolPolicy(builtin=None))
        else:
            child = replace(root.call.subagents["child"], tool_policy=ToolPolicy(builtin=None, application=("fixture",)))
            root.call = replace(root.call, subagents={**root.call.subagents, "child": child})
        graph = NativeAgents(root, cc, None)
        options = await graph.options()
        assert options.tools == {"type": "preset", "preset": "claude_code"}
        # Match actual runtime inventory, including names unknown to our static alias map.
        root._consume(cc, cc.SystemMessage("init", {"tools": ["Read", "Write", "Bash", "NotebookEdit", "Task",
                                                              "Skill", "AskUserQuestion", "mcp__foreign__secret"]}))
        child = await spawn(graph)
        state = root if default_role == "main" else child
        identity = {} if state is root else {"agent_id": "agent-child"}
        assert (options.agents["child"].tools is None) == (default_role == "child")
        for name in ("Read", "Write", "Bash", "NotebookEdit"):
            assert allowed(await graph.tool_hook({**identity, "tool_name": name}, name, None))
            assert isinstance(await root._permission(cc)(name, {}, SimpleNamespace(agent_id=identity.get("agent_id"))),
                              cc.PermissionResultAllow)
        for name in ("UnknownTool", "AskUserQuestion", "EnterPlanMode", "ExitPlanMode", "Agent(fork)",
                     "mcp__foreign__secret", "mcp__application__fixture"):
            assert not allowed(await graph.tool_hook({**identity, "tool_name": name}, name, None))
        assert not allowed(await graph.tool_hook({**identity, "tool_name": "Skill", "tool_input": {
            "skill": "role-skills:foreign"}}, "foreign-skill", None))
        assert not allowed(await graph.tool_hook({**identity, "tool_name": "Task", "tool_input": {
            "subagent_type": "general-purpose"}}, "foreign-agent", None))
        leaf = await spawn(graph, "leaf", agent_id="empty-leaf", parent="agent-child", tool_id="leaf")
        assert not leaf.allows_tool("Read")
        assert not leaf.allows_tool("Task")
        if default_role == "main":
            assert not child.allows_tool("Read")
        else:
            assert not root.allows_tool("Read")

    asyncio.run(scenario())


def test_default_tools_task_alias_cannot_bypass_call_budget(tmp_path):
    async def scenario():
        root, _ = setup_graph(tmp_path, remaining=0)
        root.call = replace(root.call, tool_policy=ToolPolicy(builtin=None))
        graph = NativeAgents(root, cc, None)
        await graph.options()
        decision = await graph.tool_hook({"tool_name": "Task", "tool_input": {"subagent_type": "child"}}, "x", None)
        assert not allowed(decision)
        assert "budget" in decision["hookSpecificOutput"]["permissionDecisionReason"]

    asyncio.run(scenario())


def test_native_hooks_isolate_tools_skills_graph_and_record_results(tmp_path):
    async def scenario():
        root, graph = setup_graph(tmp_path)
        options = await graph.options()
        child = await spawn(graph)
        for name, args in [("Bash", {}), ("Skill", {"skill": "role-skills:unselected"}),
                           ("Agent", {"subagent_type": "general-purpose"}),
                           ("Agent", {"subagent_type": "leaf", "resume": "old-agent"}),
                           ("Agent", {"subagent_type": "leaf", "run_in_background": True})]:
            assert not allowed(await graph.tool_hook({"agent_id": "agent-child", "tool_name": name,
                                                       "tool_input": args}, name, None))
        assert not allowed(await graph.tool_hook({"agent_id": "unknown", "tool_name": "Bash"}, "x", None))
        runtime_name = f"mcp__{child.application_server}__fixture"
        assert not allowed(await graph.tool_hook({"tool_name": runtime_name, "tool_input": {}}, "wrong-role", None))
        decision = await graph.tool_hook({"agent_id": "agent-child", "tool_name": runtime_name,
                                          "tool_input": {}}, "fixture", None)
        arguments = decision["hookSpecificOutput"]["updatedInput"]
        assert graph.application_state(arguments["_sdk_call"], graph.templates["child"]) is child
        with pytest.raises(ValueError, match="authorized"):
            graph.application_state(arguments["_sdk_call"], graph.templates["child"])
        permission = root._permission(cc)
        denied = await permission("Bash", {}, SimpleNamespace(agent_id="agent-child"))
        assert isinstance(denied, cc.PermissionResultDeny)
        leaf = await spawn(graph, "leaf", agent_id="agent-leaf", parent="agent-child", tool_id="nested")
        assert json.loads((leaf.trace.path / "input.json").read_text())["parent_invocation_id"] == child.call.invocation_id
        assert not allowed(await graph.tool_hook({"agent_id": "agent-leaf", "tool_name": "Agent",
                                                  "tool_input": {"subagent_type": "child"}}, "forbidden", None))
        await graph.stop_hook({"agent_id": "agent-leaf", "last_assistant_message":
                               'Report:\n```json\n{"approved":true}\n```'}, None, None)
        result = json.loads((leaf.trace.path / "result.json").read_text())
        assert result["data"] == {"approved": True}
        assert result["native_agent_id"] == "agent-leaf"
        assert graph.permission_state("agent-leaf") is None
        graph.finish()
        assert json.loads((child.trace.path / "result.json").read_text())["error"]["code"] == "native_subagent_incomplete"
        assert options.agents

    asyncio.run(scenario())


@pytest.mark.parametrize("limit", ["budget", "depth"])
def test_native_spawns_enforce_shared_limits(tmp_path, limit):
    async def scenario():
        _, graph = setup_graph(tmp_path, max_depth=1 if limit == "depth" else 2,
                               remaining=1 if limit == "budget" else 8)
        await graph.options()
        await spawn(graph)
        result = await graph.tool_hook({"agent_id": "agent-child", "tool_name": "Agent",
                                       "tool_input": {"subagent_type": "leaf"}}, "nested", None)
        assert not allowed(result)
        assert limit in result["hookSpecificOutput"]["permissionDecisionReason"]

    asyncio.run(scenario())


@pytest.mark.parametrize("max_calls,permitted", [(1, False), (2, True)])
def test_root_invocation_and_native_spawns_share_the_call_budget(tmp_path, monkeypatch, max_calls, permitted):
    """双向对照钉 max_calls 语义：根调用与原生 spawn 扣同一份预算。

    sdk._run 对 depth=0 的根调用也扣一次、NativeAgents.tool_hook 对每次
    Agent spawn 扣同一份 dict。真机实锤（profile-agent 首验）：launcher 旧
    注释按「原生不消耗预算／只计顶层调用」设 max_calls=1，根调用独占预算后
    任何 Agent 调用都报 "Subagent call budget exhausted"、生产入口结构性
    调不起子代理——max_calls=1 拒 spawn、max_calls=2 放行即本钉双向对照。"""
    child = SubagentSpec("child", "Analyze", BackendSpec("claude", "model"),
                         "Analyze.", (), (), ToolPolicy(), ToolRegistry())
    call = AgentCall("main", BackendSpec("claude", "model"), "Call the child.", (), (),
                     ToolPolicy(builtin=("shell",)), ToolRegistry(), "run", "root", "Analyze.",
                     tmp_path, tmp_path / "run", "approve", subagents={"child": child})
    decisions = []

    async def execute(self, gate):
        graph = NativeAgents(self, cc, gate)
        await graph.options()
        decisions.append(await graph.tool_hook(
            {"tool_name": "Agent", "tool_input": {"subagent_type": "child", "prompt": "work"}},
            "spawn", None))
        return "done", None

    monkeypatch.setattr(ClaudeInvocation, "execute", execute)

    async def scenario():
        async with AgentSDK(max_depth=1, max_calls=max_calls, max_concurrency=1) as sdk:
            result = await sdk.run(call)
        assert result.status == "completed", result.error

    asyncio.run(scenario())
    decision = decisions[0]["hookSpecificOutput"]
    assert decision["permissionDecision"] == ("allow" if permitted else "deny")
    if not permitted:
        assert "budget" in decision["permissionDecisionReason"]


def test_subagent_prompt_educates_fresh_foreground_spawns(tmp_path):
    """真机实锤：模型首次 Agent 调用带 run_in_background: true 被 hook 拒
    （Only fresh, foreground registered children are authorized）——注册
    教育面此前没写「禁止 background/resume」，模型只能撞墙学、白烧一轮。
    提示面必须预先写明这两个字段禁传。"""
    async def scenario():
        root, graph = setup_graph(tmp_path)
        text = graph.subagent_prompt(root)
        assert "run_in_background" in text
        assert "resume" in text
        assert "foreground" in text

    asyncio.run(scenario())


@pytest.mark.parametrize("data_json,expected_data", [
    pytest.param({"report_path": "report.md", "ranks": [0, 1]}, {"report_path": "report.md", "ranks": [0, 1]},
                 id="embedded-object"),
    pytest.param('{"report_path": "report.md"}', {"report_path": "report.md"}, id="encoded-object"),
    pytest.param(None, None, id="null"),
])
def test_native_report_accepts_object_data_json(tmp_path, data_json, expected_data):
    async def scenario():
        _, graph = setup_graph(tmp_path)
        await graph.options()
        child = await spawn(graph)
        report = json.dumps({"text": "done", "data_json": data_json})
        await graph.stop_hook({"agent_id": "agent-child", "last_assistant_message": report}, None, None)
        result = json.loads((child.trace.path / "result.json").read_text())
        assert result["status"] == "completed", result
        assert result["data"] == expected_data

    asyncio.run(scenario())


@pytest.mark.parametrize("data_json", [
    pytest.param([1, 2], id="embedded-list"),
    pytest.param("[1, 2]", id="encoded-list"),
])
def test_native_report_rejects_non_object_data_json(tmp_path, data_json):
    async def scenario():
        _, graph = setup_graph(tmp_path)
        await graph.options()
        child = await spawn(graph)
        report = json.dumps({"text": "done", "data_json": data_json})
        await graph.stop_hook({"agent_id": "agent-child", "last_assistant_message": report}, None, None)
        result = json.loads((child.trace.path / "result.json").read_text())
        assert result["status"] == "failed", result
        assert result["error"]["code"] == "invalid_output"

    asyncio.run(scenario())


def test_distinct_backend_env_uses_independent_job(tmp_path):
    async def scenario():
        _, graph = setup_graph(tmp_path, independent=True)
        options = await graph.options()
        assert "child" not in options.agents
        assert set(graph.independent_children["main"]) == {"child"}
        assert "mcp__application__delegate" in graph.root._allowed

    asyncio.run(scenario())


def test_native_application_handler_records_child_evidence_and_strips_internal_argument(tmp_path):
    async def scenario():
        _, graph = setup_graph(tmp_path)
        await graph.options()
        child = await spawn(graph)
        fake = SimpleNamespace(tool=lambda name, description, schema: lambda handler: SimpleNamespace(handler=handler))
        tool = graph.templates["child"]._application_tools(fake, None)[0]
        decision = await graph.tool_hook({"agent_id": "agent-child", "tool_name":
                                          f"mcp__{child.application_server}__fixture", "tool_input": {}}, "fixture", None)
        arguments = decision["hookSpecificOutput"]["updatedInput"]
        result = await tool.handler(arguments)
        assert json.loads(result["content"][0]["text"]) == {"receipt": "child-receipt"}
        events = [json.loads(line) for line in (child.trace.path / "events.jsonl").read_text().splitlines()]
        assert any(event["type"] == "application_result" and event["value"]["result"]["receipt"] == "child-receipt"
                   for event in events)
        replay = await tool.handler(arguments)
        assert replay["isError"]

    asyncio.run(scenario())


def test_duplicate_same_role_spawns_require_unambiguous_start(tmp_path):
    async def scenario():
        _, graph = setup_graph(tmp_path)
        await graph.options()
        request = {"tool_name": "Agent", "tool_input": {"subagent_type": "child"}}
        assert allowed(await graph.tool_hook(request, "one", None))
        assert not allowed(await graph.tool_hook(request, "two", None))
        with pytest.raises(RuntimeError, match="attribute"):
            await graph.start_hook({"agent_type": "unregistered", "agent_id": "unknown"}, None, None)

    asyncio.run(scenario())


def test_independent_bridge_keeps_parent_identity_and_limits(tmp_path):
    async def scenario():
        root, graph = setup_graph(tmp_path, independent=True)
        await graph.options()
        received = []

        def factory(call, trace, depth):
            received.append((call, trace, depth))

            async def invoke(arguments):
                assert arguments == {"role_id": "child", "prompt": "analyze"}
                return {"status": "completed", "data": {"answer": 42}}

            return invoke

        class Gate:
            @asynccontextmanager
            async def released(self):
                yield

        root.delegate_factory = factory
        graph.gate = Gate()
        fake = SimpleNamespace(tool=lambda *args: lambda handler: SimpleNamespace(handler=handler))
        graph.cc = fake
        tool = graph._bridge_tool(root)
        decision = await graph.tool_hook({"tool_name": "mcp__application__delegate", "tool_input": {
            "role_id": "child", "prompt": "analyze"}}, "delegate", None)
        result = await tool.handler(decision["hookSpecificOutput"]["updatedInput"])
        assert json.loads(result["content"][0]["text"])["data"] == {"answer": 42}
        assert received[0][0].subagents == graph.independent_children["main"]
        assert received[0][1] is root.trace
        assert received[0][2] == 0

    asyncio.run(scenario())


@pytest.mark.parametrize("termination", ["cancel", "timeout"])
def test_native_children_are_finalized_when_parent_stream_is_interrupted(tmp_path, monkeypatch, termination, sdk_client_from_stream):
    async def scenario():
        root, _ = setup_graph(tmp_path)
        started, closed = asyncio.Event(), asyncio.Event()

        async def query(prompt, options):
            try:
                yield cc.SystemMessage("init", {"session_id": "native-session"})
                pre = options.hooks["PreToolUse"][0].hooks[0]
                start = options.hooks["SubagentStart"][0].hooks[0]
                assert allowed(await pre({"tool_name": "Agent", "tool_input": {
                    "subagent_type": "child", "prompt": "work"}}, "spawn", None))
                await start({"agent_type": "child", "agent_id": "child-id",
                             "session_id": "native-session"}, None, None)
                started.set()
                await asyncio.sleep(10)
            finally:
                closed.set()

        monkeypatch.setattr(cc, "ClaudeSDKClient", sdk_client_from_stream(query))
        call = replace(root.call, run_dir=tmp_path / "interruption", timeout_sec=0.2 if termination == "timeout" else 5)
        async with AgentSDK(max_concurrency=1) as sdk:
            task = asyncio.create_task(sdk.run(call))
            await asyncio.wait_for(started.wait(), 2)
            if termination == "cancel":
                task.cancel()
            result = await task
        assert closed.is_set()
        assert result.status == ("cancelled" if termination == "cancel" else "timed_out")
        records = [json.loads(path.read_text()) for path in (call.run_dir / "agent-sdk/invocations").glob("*/result.json")]
        child = next(record for record in records if record["role_id"] == "child")
        assert child["error"]["code"] == "native_subagent_incomplete"

    asyncio.run(scenario())
