"""Public SDK contracts: role loading, boundaries, sessions, and cleanup."""

import asyncio
import json
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from domain_agents.common.agent_sdk import AgentCall, AgentConfig, AgentSDK, BackendSpec, ToolPolicy, ToolRegistry
from domain_agents.common.agent_sdk.claude import ClaudeInvocation
from domain_agents.common.agent_sdk.mcp import native_server
from domain_agents.common.agent_sdk.models import MCPServerSpec
from domain_agents.common.agent_sdk.skills import materialize_skills


def test_packaged_cannbot_mcp_uses_the_current_python_interpreter():
    import sys

    server = MCPServerSpec(
        id="cannbot-skills", transport="stdio", command="python",
        args=("-m", "domain_agents.common.cannbot_mcp"),
    )
    config = native_server(server)
    assert config["command"] == sys.executable
    assert config["args"] == ["-m", "domain_agents.common.cannbot_mcp"]
    other = MCPServerSpec(id="other", transport="stdio", command="python", args=("-m", "other.module"))
    assert native_server(other)["command"] == "python"


def make_call(tmp_path, **changes):
    return replace(
        AgentCall(
            role_id="worker",
            backend=BackendSpec("claude", "test-model"),
            system_prompt="Complete your task.",
            skills=(),
            mcp_servers=(),
            tool_policy=ToolPolicy(),
            tool_registry=ToolRegistry(),
            run_id="run-1",
            invocation_id="inv-1",
            prompt="work",
            workspace=tmp_path,
            run_dir=tmp_path / "run",
            approval_policy="approve",
            timeout_sec=5,
        ),
        **changes,
    )


@pytest.mark.parametrize('content,code', [('null', 'result_read_error'), ('[]', 'result_read_error'),
                                        ('{bad', 'result_read_error'), ('{"x": NaN}', 'result_read_error'),
                                        (None, 'result_read_error'), ('{"status":"partial","value":7}', None)])
def test_host_result_artifact_is_the_only_domain_output(tmp_path, monkeypatch, content, code):
    path = tmp_path / 'kernel_result.json'
    if content is not None:
        path.write_text(content, encoding='utf-8')
    async def execute(self, gate):
        self.text = 'finished'
        self.session_id = 'native'
        self.usage = {'num_turns': 4}
        return self.text, {'ignored': 'backend data'}
    monkeypatch.setattr(ClaudeInvocation, 'execute', execute)
    result = asyncio.run(AgentSDK().run(make_call(tmp_path, result_path=path)))
    assert result.usage['num_turns'] == 4 and result.backend_session_id == 'native'
    if code:
        assert result.status == 'failed' and result.error['code'] == code
        assert result.data is None
    else:
        assert result.data == {'status': 'partial', 'value': 7}
        envelope = json.loads((result.trace_dir / 'structured-output.json').read_text())
        assert json.loads(envelope['data_json']) == result.data


def test_failed_sdk_does_not_read_a_present_artifact(tmp_path, monkeypatch):
    from domain_agents.common.agent_sdk.claude import ClaudeFailure
    path = tmp_path / 'result.json'
    path.write_text('{"status":"completed"}')
    async def execute(self, gate):
        self.usage = {'num_turns': 2}
        raise ClaudeFailure('error_max_turns', 'interrupted')
    monkeypatch.setattr(ClaudeInvocation, 'execute', execute)
    result = asyncio.run(AgentSDK().run(make_call(tmp_path, result_path=path)))
    assert result.status == 'failed' and result.data is None
    assert not (result.trace_dir / 'structured-output.json').exists()


def test_artifact_output_schema_is_text_only_and_not_inherited(tmp_path, monkeypatch):
    from domain_agents.common.agent_sdk.trace import InvocationTrace
    from domain_agents.common.agent_sdk.models import SubagentSpec
    child = SubagentSpec('child', 'child', BackendSpec('claude', 'model'), '', (), (), ToolPolicy(), ToolRegistry())
    call = make_call(tmp_path, result_path=tmp_path / 'result.json', subagents={'child': child})
    state = ClaudeInvocation(call, InvocationTrace(call, None), None)
    state.structured = {'text': 'finished'}
    assert state._output() == ('finished', None)
    assert 'Return only text' in state._system_prompt([])
    observed = []
    async def execute(self, gate):
        observed.append(self.call)
        if self.call.role_id == 'child':
            return '', None
        (tmp_path / 'result.json').write_text('{"ok":true}')
        async with gate.released():
            await self.delegate({'role_id': 'child', 'prompt': 'work'})
        return '', None
    monkeypatch.setattr(ClaudeInvocation, 'execute', execute)
    asyncio.run(AgentSDK(max_concurrency=1).run(replace(call, invocation_id='delegate-root')))
    assert observed[1].result_path is None


def write_config(tmp_path, roles=None):
    path = tmp_path / ".tuner" / "agent-sdk.yaml"
    path.parent.mkdir(exist_ok=True)
    document = {
        "version": 1,
        "backends": {"claude": {"model": "model"}},
        "roles": roles or {"worker": {"system_prompt": {"inline": "work"}}},
    }
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    return path


def test_cooperative_owner_keeps_summary_session_alive(tmp_path, monkeypatch):
    write_config(tmp_path, {"worker": {"system_prompt": {"inline": "work"}, "limits": {"timeout_sec": .01}}})
    calls = []
    async def execute(self, gate):
        calls.append(self.call)
        await asyncio.sleep(.03)
        return "summary", None
    monkeypatch.setattr(ClaudeInvocation, "execute", execute)
    async def scenario():
        async with AgentSDK(project_root=tmp_path) as sdk:
            result = await sdk.run_role("worker", prompt="work", workspace=tmp_path,
                                        run_dir=tmp_path / "run", run_id="r", cooperative_budget=True)
        assert result.status == "completed"
        assert calls[0].timeout_sec is None
        assert calls[0].max_turns is None
    asyncio.run(scenario())


def test_registry_validation_and_separation():
    registry = ToolRegistry()

    async def tool(args):
        return {"value": args["value"] + 1}

    registry.register_tool(
        "increment",
        "Increment",
        {
            "type": "object",
            "properties": {"value": {"type": "integer"}},
            "required": ["value"],
            "additionalProperties": False,
        },
        tool,
    )
    assert asyncio.run(registry.invoke("increment", {"value": 3})) == {"value": 4}
    with pytest.raises(Exception, match="not of type"):
        asyncio.run(registry.invoke("increment", {"value": "wrong"}))
    with pytest.raises(ValueError, match="Duplicate"):
        registry.register_tool("increment", "Duplicate", {}, tool)
    with pytest.raises(ValueError, match="reserved"):
        registry.register_tool("delegate", "Reserved", {}, tool)


def test_config_cycles_unknown_keys_missing_environment(tmp_path, monkeypatch):
    path = write_config(
        tmp_path, {"worker": {"system_prompt": {"inline": "work"}, "subagents": {"worker": "recursive"}}}
    )
    with pytest.raises(ValueError, match="Cyclic"):
        AgentConfig.load(path)
    write_config(tmp_path, {"worker": {"system_prompt": {"inline": "work"}, "typo": True}})
    with pytest.raises(ValueError, match="Unknown keys"):
        AgentConfig.load(path)
    monkeypatch.delenv("SDK_MISSING_TEST", raising=False)
    write_config(tmp_path, {"worker": {"system_prompt": {"inline": "${SDK_MISSING_TEST}"}}})
    with pytest.raises(ValueError, match="Missing environment"):
        AgentConfig.load(path)


def test_run_role_reloads_config_and_binds_tools(tmp_path, monkeypatch):
    write_config(tmp_path)
    calls = []

    async def execute(self, gate):
        calls.append(self.call)
        return "done", None

    monkeypatch.setattr(ClaudeInvocation, "execute", execute)

    async def scenario():
        async with AgentSDK(project_root=tmp_path) as sdk:
            first = await sdk.run_role(
                "worker", prompt="first", workspace=tmp_path, run_dir=tmp_path / "run", run_id="r"
            )
            write_config(tmp_path, {"worker": {"system_prompt": {"inline": "changed"}}})
            second = await sdk.run_role(
                "worker", prompt="second", workspace=tmp_path, run_dir=tmp_path / "run", run_id="r"
            )
        assert first.status == second.status == "completed"
        assert calls[0].system_prompt == "work"
        assert calls[1].system_prompt == "changed"
        assert first.invocation_id != second.invocation_id

    asyncio.run(scenario())


def test_session_is_recorded_on_timeout(tmp_path, monkeypatch):
    async def execute(self, gate):
        self.session_id = "native-session"
        self.trace.write("session.json", {"backend_session_id": self.session_id})
        await asyncio.sleep(10)

    monkeypatch.setattr(ClaudeInvocation, "execute", execute)

    async def scenario():
        async with AgentSDK() as sdk:
            result = await sdk.run(make_call(tmp_path, timeout_sec=0.02))
        assert result.status == "timed_out"
        assert result.backend_session_id == "native-session"
        assert json.loads((result.trace_dir / "session.json").read_text())["backend_session_id"] == "native-session"
        assert (result.trace_dir / "result.json").exists()

    asyncio.run(scenario())


def test_resume_conflict_and_fresh_invocation_identity(tmp_path, monkeypatch):
    started = asyncio.Event()

    async def execute(self, gate):
        started.set()
        await asyncio.sleep(0.05)
        self.session_id = self.call.resume
        return "resumed", None

    monkeypatch.setattr(ClaudeInvocation, "execute", execute)

    async def scenario():
        async with AgentSDK() as sdk:
            first = asyncio.create_task(sdk.run(make_call(tmp_path, resume="session")))
            await started.wait()
            second = await sdk.run(make_call(tmp_path, invocation_id="inv-2", resume="session"))
            assert second.error["code"] == "session_busy"
            assert (await first).backend_session_id == "session"
            third = await sdk.run(make_call(tmp_path, invocation_id="inv-3", resume="session"))
            assert third.status == "completed"
            with pytest.raises(ValueError, match="nonempty"):
                await sdk.run(make_call(tmp_path, resume=""))

    asyncio.run(scenario())


def test_delegate_does_not_deadlock_with_one_slot(tmp_path, monkeypatch):
    from domain_agents.common.agent_sdk import SubagentSpec

    child = SubagentSpec(
        "child", "Child role", BackendSpec("claude", "model"), "child", (), (), ToolPolicy(), ToolRegistry()
    )

    async def execute(self, gate):
        if self.delegate:
            async with gate.released():
                result = await self.delegate({"role_id": "child", "prompt": "child work"})
            assert result["status"] == "completed"
            return "parent", result
        return "child", {"answer": 42}

    monkeypatch.setattr(ClaudeInvocation, "execute", execute)

    async def scenario():
        async with AgentSDK(max_concurrency=1) as sdk:
            result = await sdk.run(make_call(tmp_path, subagents={"child": child}))
        assert result.status == "completed"
        assert result.data["data"] == {"answer": 42}
        inputs = list((tmp_path / "run/agent-sdk/invocations").glob("*/input.json"))
        assert len(inputs) == 2
        assert any(json.loads(path.read_text())["parent_invocation_id"] == "inv-1" for path in inputs)

    asyncio.run(scenario())


def test_skills_copy_resources_without_mutating_workspace(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "SKILL.md").write_text(
        "---\nname: original\ndescription: Test skill\n---\nRead reference.txt", encoding="utf-8"
    )
    (source / "reference.txt").write_text("secret fact", encoding="utf-8")
    from domain_agents.common.agent_sdk import SkillSpec

    plugins, names = materialize_skills((SkillSpec("fact-reader", source),), tmp_path / "trace")
    assert names == ["role-skills:fact-reader"]
    target = Path(plugins[0]["path"]) / "skills/fact-reader"
    assert (target / "reference.txt").read_text() == "secret fact"
    assert "name: original" in (source / "SKILL.md").read_text()
    assert not (tmp_path / ".claude").exists()


def test_errors_redact_environment_secrets(tmp_path, monkeypatch):
    monkeypatch.setenv("SDK_TEST_API_KEY", "private-key-value")

    async def execute(self, gate):
        raise RuntimeError("private-key-value")

    monkeypatch.setattr(ClaudeInvocation, "execute", execute)

    async def scenario():
        async with AgentSDK() as sdk:
            result = await sdk.run(make_call(tmp_path))
        assert "private-key-value" not in str(result.error)
        assert "private-key-value" not in (result.trace_dir / "result.json").read_text()

    asyncio.run(scenario())


def test_exception_group_message_surfaces_the_real_sub_exception(tmp_path, monkeypatch):
    """TaskGroup 包装的 ExceptionGroup 不能把真实报错（如 validate_mcp 具名
    缺失工具的 ValueError）拍扁成一句看不出内容的字符串（B22 真机实锤：
    msprof-mcp 工具名不对应，根因靠手插 print 才挖出来）。"""

    async def execute(self, gate):
        try:
            raise ValueError("MCP server msprof-mcp lacks tools: ['msprof_analyze_advisor']")
        except ValueError as exc:
            raise ExceptionGroup("unhandled errors in a TaskGroup", [exc]) from None

    monkeypatch.setattr(ClaudeInvocation, "execute", execute)

    async def scenario():
        async with AgentSDK() as sdk:
            result = await sdk.run(make_call(tmp_path))
        assert result.status == "failed"
        assert "msprof_analyze_advisor" in result.error["message"]
        assert "lacks tools" in result.error["message"]

    asyncio.run(scenario())


def test_plain_exception_message_is_unchanged(tmp_path, monkeypatch):
    """负腿：非 ExceptionGroup 的普通异常仍走原有 "Type: message" 格式
    （本刀只补 ExceptionGroup 分支，不改既有行为）。"""

    async def execute(self, gate):
        raise RuntimeError("boom")

    monkeypatch.setattr(ClaudeInvocation, "execute", execute)

    async def scenario():
        async with AgentSDK() as sdk:
            result = await sdk.run(make_call(tmp_path))
        assert result.error["message"] == "RuntimeError: boom"

    asyncio.run(scenario())


def test_trace_preserves_usage_counts(tmp_path):
    from domain_agents.common.agent_sdk.trace import InvocationTrace

    trace = InvocationTrace(make_call(tmp_path), None)
    assert trace.redact({"input_tokens": 10, "output_tokens": 20, "authorization": "Bearer secret"}) == {
        "input_tokens": 10,
        "output_tokens": 20,
        "authorization": "[REDACTED]",
    }


@pytest.mark.parametrize("name,value,expected", [
    ("CLAUDE_CODE_EXPERIMENTAL_AGENT_TEAMS", "1", "receipt-[REDACTED]0[REDACTED]"),
    ("CLAUDE_CODE_DISABLE_ADVISOR_TOOL", "1", "receipt-101"),
    ("CLAUDE_CODE_FUTURE_FEATURE", "0", "receipt-1[REDACTED]1"),
    ("ANTHROPIC_API_KEY", "1", "receipt-[REDACTED]0[REDACTED]"),
    ("ANTHROPIC_AUTH_TOKEN", "1", "receipt-[REDACTED]0[REDACTED]"),
    ("ANTHROPIC_CUSTOM_HEADERS", "X-Key: opaque-private-value", "receipt-101"),
    ("CUSTOM_BACKEND_VALUE", "opaque-private-value", "receipt-101"),
])
def test_trace_preserves_original_backend_redaction_policy(tmp_path, name, value, expected):
    from domain_agents.common.agent_sdk.trace import InvocationTrace

    call = make_call(tmp_path, backend=BackendSpec("claude", "test-model", {name: value}))
    trace = InvocationTrace(call, None)
    assert trace.redact("receipt-101") == expected
    if name in {"ANTHROPIC_CUSTOM_HEADERS", "CUSTOM_BACKEND_VALUE"}:
        assert trace.redact(value) == "[REDACTED]"
    assert json.loads((trace.path / "input.json").read_text(encoding="utf-8"))["backend"]["env"] == "[REDACTED]"


def test_cancel_parent_cancels_child_and_releases_slot(tmp_path, monkeypatch):
    from domain_agents.common.agent_sdk import SubagentSpec

    child = SubagentSpec(
        "child", "Child role", BackendSpec("claude", "model"), "child", (), (), ToolPolicy(), ToolRegistry()
    )

    async def scenario():
        child_started = asyncio.Event()
        child_stopped = asyncio.Event()

        async def execute(self, gate):
            if self.delegate:
                async with gate.released():
                    await self.delegate({"role_id": "child", "prompt": "work"})
            else:
                child_started.set()
                try:
                    await asyncio.sleep(10)
                finally:
                    child_stopped.set()
            return "done", None

        monkeypatch.setattr(ClaudeInvocation, "execute", execute)
        async with AgentSDK(max_concurrency=1) as sdk:
            task = asyncio.create_task(sdk.run(make_call(tmp_path, subagents={"child": child})))
            await child_started.wait()
            task.cancel()
            result = await asyncio.wait_for(task, 1)
            assert result.status == "cancelled"
            assert child_stopped.is_set()
            assert not sdk._tasks

    asyncio.run(scenario())


def test_close_cancels_active_invocation(tmp_path, monkeypatch):
    async def scenario():
        started = asyncio.Event()

        async def execute(self, gate):
            started.set()
            await asyncio.sleep(10)

        monkeypatch.setattr(ClaudeInvocation, "execute", execute)
        sdk = AgentSDK()
        task = asyncio.create_task(sdk.run(make_call(tmp_path)))
        await started.wait()
        await sdk.aclose()
        assert (await task).status == "cancelled"
        with pytest.raises(RuntimeError, match="closed"):
            await sdk.run(make_call(tmp_path, invocation_id="later"))

    asyncio.run(scenario())
