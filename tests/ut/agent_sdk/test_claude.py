"""Exercise the real adapter's stream handling with deterministic native messages."""

import asyncio
from dataclasses import dataclass, replace
from types import SimpleNamespace

import pytest

from msagent.agent_sdk import AgentCall, AgentSDK, BackendSpec, ToolPolicy, ToolRegistry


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


def test_adapter_normalizes_native_stream(tmp_path, monkeypatch):
    # 宿主机活凭证/活模型名不得渗进断言面：本测试断的是覆盖项同步进
    # 子进程 env 的形态，启动环境里的同名键先清空
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("ANTHROPIC_MODEL", raising=False)
    import sys

    captured = []
    closed = []

    async def query(prompt, options):
        captured.append(options)
        try:
            yield SystemMessage("init", {"session_id": options.resume or "session-1"})
            yield ResultMessage(
                session_id=options.resume or "session-1",
                usage={"input_tokens": 7},
                structured_output={"text": "done", "data_json": '{"status":"ok","answer":42}'},
            )
        finally:
            closed.append(True)

    fake = SimpleNamespace(
        query=query,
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
    call = replace(call, backend=BackendSpec("claude", "model", {"ANTHROPIC_API_KEY": "explicit-private-key"}), max_turns=7)

    async def scenario():
        async with AgentSDK() as sdk:
            first = await sdk.run(call)
            second = await sdk.run(replace(call, invocation_id="two", resume=first.backend_session_id))
        assert first.status == second.status == "completed"
        assert first.data == {"status": "ok", "answer": 42}
        assert first.usage == {"input_tokens": 7, "total_cost_usd": 0.01, "num_turns": 3}
        assert captured[0].max_turns == 7
        assert captured[1].resume == "session-1"
        assert captured[0].tools == []
        assert captured[0].env["ANTHROPIC_API_KEY"] == "explicit-private-key"
        assert captured[0].env["ANTHROPIC_AUTH_TOKEN"] == "explicit-private-key"
        assert captured[0].env["ANTHROPIC_MODEL"] == "model"
        assert "explicit-private-key" not in (first.trace_dir / "input.json").read_text()
        assert "Agent" in captured[0].disallowed_tools
        assert len(closed) == 2

    asyncio.run(scenario())


@pytest.mark.parametrize("payload", ['[]', 'not JSON'])
def test_adapter_rejects_invalid_domain_result(tmp_path, monkeypatch, payload):
    import sys

    async def query(prompt, options):
        yield ResultMessage(structured_output={"text": "bad", "data_json": payload})

    fake = SimpleNamespace(
        query=query,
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
