"""Command configuration, process cleanup, and bounded result evidence."""

import asyncio
import json
import sys
from pathlib import Path

import anyio
import pytest

from domain_agents.common.agent_sdk.command import (
    command_context,
    parse_command,
    registered_command_error,
)


def spec(tmp_path, code, **updates):
    raw = {"type": "command", "command": sys.executable, "args": ["-c", code], **updates}
    return parse_command(raw, {"properties": {"value": {"type": "string"}}}, tmp_path)


def invoke(tmp_path, command, arguments=None):
    async def run():
        with command_context(tmp_path / "logs", lambda v: v):
            return await command.invoke(arguments or {})

    return asyncio.run(run())


def test_argv_cwd_env_and_json(tmp_path, monkeypatch):
    monkeypatch.setenv("SDK_COMMAND_TEST_ENV", "credential-for-test")
    source = tmp_path / "tool.py"
    source.write_text(
        'import json,os,sys\nprint(json.dumps(dict(value=sys.argv[1],cwd=os.getcwd(),env=os.environ["TOOL_ENV"])))',
        encoding="utf-8",
    )
    command = spec(
        tmp_path,
        "",
        args=[str(source), "{value}"],
        env={"TOOL_ENV": "${SDK_COMMAND_TEST_ENV}"},
        output={"format": "json"},
    )
    literal = '中文 space ; $(echo evil) & | "quoted"'
    result = invoke(tmp_path, command, {"value": literal})
    assert result["status"] == "completed"
    assert result["data"] == {"value": literal, "cwd": str(tmp_path), "env": "[REDACTED]"}
    assert "credential-for-test" not in Path(result["stdout_log"]).read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "mode,code,extra",
    [
        ("nonzero_exit", 'import sys; print("failure", file=sys.stderr); sys.exit(7)', {}),
        ("invalid_json", 'print("not json")', {"output": {"format": "json"}}),
        ("invalid_json", 'print("NaN")', {"output": {"format": "json"}}),
        ("command_timeout", "import time; time.sleep(30)", {"timeout_sec": 0.1}),
        ("output_limit", 'print("x"*1000000)', {"output": {"max_output_bytes": 100}}),
    ],
)
def test_command_failure_evidence(tmp_path, mode, code, extra):
    result = invoke(tmp_path, spec(tmp_path, code, **extra))
    assert result["error"] == mode
    assert registered_command_error(result)
    assert json.loads((Path(result["stdout_log"]).parent / "result.json").read_text())["error"] == mode


def test_command_cancellation(tmp_path):
    marker = tmp_path / "started"
    command = spec(tmp_path, 'import pathlib,time; pathlib.Path("started").touch(); time.sleep(30)')

    async def run():
        with command_context(tmp_path / "logs", lambda v: v):
            task = asyncio.create_task(command.invoke({}))
            async with asyncio.timeout(5):
                while not marker.exists():
                    await asyncio.sleep(0.02)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

    asyncio.run(run())
    result = json.loads(next((tmp_path / "logs").glob("*/result.json")).read_text())
    assert result["status"] == "cancelled"


def test_anyio_bridge_cancellation(tmp_path):
    """The real CC MCP bridge cancels an AnyIO scope, not just a Task."""
    marker = tmp_path / "started"
    command = spec(tmp_path, 'import pathlib,time; pathlib.Path("started").touch(); time.sleep(30)')

    async def run():
        with command_context(tmp_path / "logs", lambda v: v):
            async with anyio.create_task_group() as group:
                group.start_soon(command.invoke, {})
                async with asyncio.timeout(5):
                    while not marker.exists():
                        await asyncio.sleep(0.02)
                group.cancel_scope.cancel()

    asyncio.run(run())
    result = json.loads(next((tmp_path / "logs").glob("*/result.json")).read_text())
    assert result["status"] == "cancelled"


@pytest.mark.parametrize(
    "updates",
    [
        {"command": ""},
        {"command": "tool.cmd"},
        {"args": "not-a-list"},
        {"args": ["{unknown}"]},
        {"args": ["{value.x}"]},
        {"timeout_sec": 0},
        {"cwd": "absent"},
        {"env": {"X": 1}},
        {"output": {"format": "yaml"}},
        {"output": {"max_output_bytes": False}},
        {"shell": True},
    ],
)
def test_command_rejects_invalid_configuration(tmp_path, updates):
    with pytest.raises((TypeError, ValueError)):
        spec(tmp_path, "", **updates)
