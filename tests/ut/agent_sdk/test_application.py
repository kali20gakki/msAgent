"""YAML-only role binding, tool isolation, and real application dispatch."""

import asyncio
import json

import pytest
import yaml
from jsonschema import SchemaError, ValidationError

from msagent.agent_sdk import AgentConfig, AgentSDK, ToolRegistry
from msagent.agent_sdk.claude import ClaudeInvocation


def configuration(tmp_path):
    source = tmp_path / "handlers.py"
    source.write_text(
        "from pathlib import Path\n"
        'Path(__file__).with_suffix(".loaded").write_text("loaded")\n'
        "calls = 0\n"
        "async def increment(args):\n"
        "    global calls\n"
        "    calls += 1\n"
        '    return {"value": args["value"] + 1, "calls": calls}\n',
        encoding="utf-8",
    )
    document = {
        "version": 1,
        "backend": "cc",
        "backends": {"cc": {"adapter": "claude", "model": "test"}},
        "application_tools": {
            "increment": {
                "description": "Add one to the supplied integer",
                "input_schema": {
                    "type": "object",
                    "properties": {"value": {"type": "integer"}},
                    "required": ["value"],
                    "additionalProperties": False,
                },
                "handler": {"file": "handlers.py", "function": "increment"},
            },
        },
        "roles": {
            "parent": {"system_prompt": {"inline": "parent"}, "subagents": {"child": "Increment a value"}},
            "child": {"system_prompt": {"inline": "child"}, "tools": {"application": ["increment"]}},
        },
    }
    path = tmp_path / ".msagent" / "agent-sdk.yml"
    path.parent.mkdir()
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    return path, document


def test_yaml_tools_bind_lazily_and_isolate_roles(tmp_path):
    path, _ = configuration(tmp_path)
    config = AgentConfig.load(path)
    assert not (tmp_path / "handlers.loaded").exists()
    bound = config.resolve_role("parent").bind()
    with pytest.raises(ValueError, match="not registered"):
        bound.tool_registry.get("increment")
    registry = bound.subagents["child"].tool_registry
    assert asyncio.run(registry.invoke("increment", {"value": 4})) == {"value": 5, "calls": 1}
    with pytest.raises(ValidationError, match="not of type"):
        asyncio.run(registry.invoke("increment", {"value": "wrong"}))
    assert asyncio.run(registry.invoke("increment", {"value": 5}))["calls"] == 2


def test_yaml_tools_explicit_override_and_module_entry(tmp_path, monkeypatch):
    path, document = configuration(tmp_path)
    registry = ToolRegistry()

    async def override(args):
        return {"override": True}

    registry.register_tool("increment", "override", {"type": "object"}, override)
    bound = AgentConfig.load(path).resolve_role("child").bind({"child": registry})
    assert not (tmp_path / "handlers.loaded").exists()
    assert asyncio.run(bound.tool_registry.invoke("increment", {})) == {"override": True}
    # 已安装包的 module 入口走标准 import，不依赖项目目录被 SDK 加入 sys.path。
    import sys
    from types import SimpleNamespace

    monkeypatch.setitem(sys.modules, "fixture_tool_package", SimpleNamespace(increment=override))
    document["application_tools"]["increment"]["handler"] = {"module": "fixture_tool_package", "function": "increment"}
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    bound = AgentConfig.load(path).resolve_role("child").bind()
    assert asyncio.run(bound.tool_registry.invoke("increment", {"value": 1})) == {"override": True}


@pytest.mark.parametrize("failure", ["missing-file", "missing-function", "bad-schema", "both-sources", "unknown-key"])
def test_yaml_tools_fail_before_model_start(tmp_path, failure):
    path, document = configuration(tmp_path)
    tool = document["application_tools"]["increment"]
    if failure == "missing-file":
        tool["handler"]["file"] = "absent.py"
    elif failure == "missing-function":
        tool["handler"]["function"] = "absent"
    elif failure == "bad-schema":
        tool["input_schema"]["properties"]["value"]["type"] = "not-a-type"
    elif failure == "both-sources":
        tool["handler"]["module"] = "fixture"
    else:
        tool["typo"] = True
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    with pytest.raises((ValueError, TypeError, SchemaError)):
        AgentConfig.load(path).resolve_role("child").bind()


def test_run_role_auto_binds_child_tools_and_reloads_yaml(tmp_path, monkeypatch):
    path, document = configuration(tmp_path)

    async def execute(self, gate):
        if self.delegate:
            async with gate.released():
                result = await self.delegate({"role_id": "child", "prompt": "increment"})
            return "parent", result["data"]
        value = await self.call.tool_registry.invoke("increment", {"value": 10})
        return "child", {**value, "description": self.call.tool_registry.get("increment").description}

    monkeypatch.setattr(ClaudeInvocation, "execute", execute)

    async def scenario():
        async with AgentSDK(project_root=tmp_path, max_concurrency=1) as sdk:
            first = await sdk.run_role(
                "parent", prompt="delegate", workspace=tmp_path, run_dir=tmp_path / "run", run_id="r"
            )
            document["application_tools"]["increment"]["description"] = "Updated description"
            path.write_text(yaml.safe_dump(document), encoding="utf-8")
            second = await sdk.run_role(
                "parent", prompt="delegate", workspace=tmp_path, run_dir=tmp_path / "run", run_id="r"
            )
        assert first.status == second.status == "completed"
        assert first.data["value"] == second.data["value"] == 11
        assert second.data["description"] == "Updated description"
        assert json.loads((second.trace_dir / "input.json").read_text())["subagents"] == ["child"]

    asyncio.run(scenario())
