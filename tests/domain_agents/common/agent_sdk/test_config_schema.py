"""Published YAML contract, relocatable assets and backend credential isolation."""

import asyncio
import json
import os
from dataclasses import replace
from pathlib import Path

import pytest
import yaml
from jsonschema import Draft202012Validator

from domain_agents.common.agent_sdk import AgentConfig, AgentSDK
from domain_agents.common.agent_sdk import config as config_module
from domain_agents.common.agent_sdk.claude import ClaudeInvocation
from domain_agents.common.agent_sdk.config import CONFIG_SCHEMA
from domain_agents.common.agent_sdk.environment import claude_environment
from domain_agents.common.agent_sdk.models import BUILTIN_TOOLS
from domain_agents.common.agent_sdk.trace import InvocationTrace


def config_document():
    return {
        "version": 1,
        "backends": {"claude": {"model": "sonnet"}},
        "roles": {"operator": {"system_prompt": {"inline": "Inspect the operator."}}},
    }


def test_published_schema_and_example():
    Draft202012Validator.check_schema(CONFIG_SCHEMA)
    package = Path(config_module.__file__).parent
    example = yaml.safe_load((package / "agent-sdk.example.yaml").read_text(encoding="utf-8"))
    Draft202012Validator(CONFIG_SCHEMA).validate(example)
    role = AgentConfig(package / "agent-sdk.yaml", example).resolve_role("operator")
    assert role.backend.adapter == "claude"
    assert set(CONFIG_SCHEMA["$defs"]["role"]["properties"]["tools"]["properties"]["builtin"]["oneOf"][1]["items"]["enum"]) == set(
        BUILTIN_TOOLS
    )


@pytest.mark.parametrize("tools, expected", [
    (None, None), ({}, None), ({"application": []}, None),
    ({"builtin": "default"}, None), ({"builtin": []}, ()),
    ({"builtin": ["read_file"]}, ("read_file",)),
])
def test_yaml_builtin_default_and_explicit_restrictions(tmp_path, tools, expected):
    document = config_document()
    if tools is not None:
        document["roles"]["operator"]["tools"] = tools
    assert AgentConfig(tmp_path / "sdk.yaml", document).resolve_role("operator").tool_policy.builtin == expected


def test_role_description_is_shared_across_parents_and_legacy_references(tmp_path):
    document = config_document()
    document["roles"]["operator"]["subagents"] = ["reviewer", "other"]
    document["roles"]["other"] = {
        "description": "Other parent", "system_prompt": {"inline": "Other"},
        "subagents": {"reviewer": "Legacy edge override"},
    }
    document["roles"]["reviewer"] = {
        "description": "Canonical review", "system_prompt": {"inline": "Review"},
    }
    role = AgentConfig(tmp_path / "sdk.yaml", document).resolve_role("operator").bind()
    assert role.subagents["reviewer"].description == "Canonical review"
    assert role.subagents["other"].subagents["reviewer"].description == "Canonical review"


@pytest.mark.parametrize("references, description", [
    (["reviewer"], None), (["reviewer"], "  "),
    (["unknown"], "Review"), (["reviewer", "reviewer"], "Review"),
])
def test_invalid_subagent_list_rejected(tmp_path, references, description):
    document = config_document()
    document["roles"]["operator"]["subagents"] = references
    document["roles"]["reviewer"] = {"system_prompt": {"inline": "Review"}}
    if description is not None:
        document["roles"]["reviewer"]["description"] = description
    with pytest.raises(ValueError):
        AgentConfig(tmp_path / "sdk.yaml", document)


@pytest.mark.parametrize(
    "change",
    [
        {"root": ".."},
        {"backends": {"cc": {"adapter": "claude", "model": "sonnet"}}},
        {"backends": {"claude": {"adapter": "claude", "model": "sonnet"}}},
        {"backends": {"claude": {"model": 123}}},
        {"backends": {"claude": {"model": "sonnet", "env": {"KEY": 123}}}},
        {"roles": {"operator": {"system_prompt": {"inline": "inspect"}, "tools": {"builtin": ["typo"]}}}},
        {"roles": {"operator": {"system_prompt": {"inline": "inspect"}, "limits": {"max_turns": 3}}}},
        {"mcp_servers": {"knowledge": {"transport": "http", "url": "https://example.test", "command": "python"}}},
    ],
)
def test_schema_rejects_removed_and_malformed_fields(tmp_path, change):
    with pytest.raises(ValueError):
        AgentConfig(tmp_path / "agent-sdk.yaml", {**config_document(), **change})


def test_assets_resolve_beside_explicit_config(tmp_path, monkeypatch):
    installed = tmp_path / "installed"
    installed.mkdir()
    (installed / "operator.md").write_text("Installed prompt", encoding="utf-8")
    skill = installed / "skills" / "guide"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\nname: guide\ndescription: Guide\n---\nInspect", encoding="utf-8")
    (installed / "tools.py").write_text("async def inspect(args):\n    return {'ok': True}\n", encoding="utf-8")
    document = config_document()
    document["roles"]["operator"] = {
        "system_prompt": {"files": ["operator.md"]},
        "skills": [{"id": "guide", "path": "skills/guide"}],
        "mcp": ["local"],
        "tools": {"application": ["inspect"]},
    }
    document["mcp_servers"] = {"local": {"transport": "stdio", "command": "python", "cwd": "."}}
    document["application_tools"] = {
        "inspect": {
            "description": "Inspect",
            "input_schema": {"type": "object"},
            "handler": {"file": "tools.py", "function": "inspect"},
        }
    }
    path = installed / "custom.yaml"
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    workspace = tmp_path / "candidate"
    workspace.mkdir()
    monkeypatch.chdir(workspace)
    role = AgentConfig.load(path).resolve_role("operator")
    assert role.system_prompt == "Installed prompt"
    assert role.skills[0].path == skill / "SKILL.md"
    assert role.mcp_servers[0].cwd == installed
    assert asyncio.run(role.bind().tool_registry.invoke("inspect", {})) == {"ok": True}

    async def execute(self, gate):
        assert self.call.workspace == workspace
        assert self.call.system_prompt == "Installed prompt"
        return "done", None

    monkeypatch.setattr(ClaudeInvocation, "execute", execute)

    async def scenario():
        async with AgentSDK(config_path=path) as sdk:
            result = await sdk.run_role(
                "operator", prompt="inspect", workspace=workspace, run_dir=tmp_path / "run", run_id="r"
            )
        assert result.status == "completed"

    asyncio.run(scenario())


def test_tuner_install_layout_and_workspace_dotenv(tmp_path, monkeypatch):
    for key in ("CLAUDE_MODEL", "ANTHROPIC_MODEL", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        monkeypatch.delenv(key, raising=False)
    config_dir = tmp_path / ".tuner"
    config_dir.mkdir()
    prompts = tmp_path / "tuner" / "prompts"
    prompts.mkdir(parents=True)
    (prompts / "operator.md").write_text("Installed operator", encoding="utf-8")
    skill = tmp_path / ".claude" / "skills" / "guide"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\nname: guide\ndescription: Guide\n---\nInspect", encoding="utf-8")
    (tmp_path / ".env").write_text(
        "CLAUDE_MODEL=workspace-model\nANTHROPIC_API_KEY=workspace-private-key\n"
        "ANTHROPIC_BASE_URL=https://gateway.example\n"
        'ANTHROPIC_CUSTOM_HEADERS="X-Key: ${ANTHROPIC_API_KEY}"\n',
        encoding="utf-8",
    )
    document = config_document()
    document["backends"]["claude"] = {}
    document["roles"]["operator"] = {
        "system_prompt": {"files": ["../tuner/prompts/operator.md"]},
        "skills": [{"id": "guide", "path": "../.claude/skills/guide"}],
    }
    path = config_dir / "agent-sdk.yaml"
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    other = tmp_path / "candidate"
    other.mkdir()
    (other / ".env").write_text("CLAUDE_MODEL=wrong-workspace\n", encoding="utf-8")
    monkeypatch.chdir(other)
    role = AgentConfig.load(path).resolve_role("operator")
    assert role.backend.model == "workspace-model"
    assert role.backend.env["ANTHROPIC_AUTH_TOKEN"] == "workspace-private-key"
    assert role.backend.env["ANTHROPIC_CUSTOM_HEADERS"] == "X-Key: workspace-private-key"
    assert role.skills[0].path == skill / "SKILL.md"
    assert "ANTHROPIC_API_KEY" not in os.environ

    async def execute(self, gate):
        assert self.call.workspace == other
        assert self.call.system_prompt == "Installed operator"
        assert self.call.backend.model == "workspace-model"
        raise RuntimeError("workspace-private-key")

    monkeypatch.setattr(ClaudeInvocation, "execute", execute)

    async def scenario():
        async with AgentSDK(project_root=tmp_path) as sdk:
            result = await sdk.run_role(
                "operator", prompt="inspect", workspace=other, run_dir=tmp_path / "run", run_id="r"
            )
        assert result.status == "failed"
        assert "workspace-private-key" not in (result.trace_dir / "result.json").read_text()

    asyncio.run(scenario())
    monkeypatch.setenv("CLAUDE_MODEL", "exported-model")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "exported-private-key")
    role = AgentConfig.load(path).resolve_role("operator")
    assert role.backend.model == "exported-model"
    assert role.backend.env["ANTHROPIC_API_KEY"] == "exported-private-key"
    assert role.backend.env["ANTHROPIC_CUSTOM_HEADERS"] == "X-Key: exported-private-key"
    document["backends"]["claude"]["model"] = "yaml-model"
    document["roles"]["operator"]["model"] = "role-model"
    assert AgentConfig(path, document).resolve_role("operator").backend.model == "role-model"
    del document["roles"]["operator"]["model"]
    assert AgentConfig(path, document).resolve_role("operator").backend.model == "yaml-model"


def test_claude_token_and_oauth_authentication():
    token_env = claude_environment("model", {}, {"ANTHROPIC_AUTH_TOKEN": "token-value"})
    assert token_env["ANTHROPIC_API_KEY"] == "token-value"
    oauth_env = claude_environment("model", {}, {"CLAUDE_CODE_OAUTH_TOKEN": "oauth-value"})
    assert oauth_env["CLAUDE_CODE_OAUTH_TOKEN"] == "oauth-value"
    assert "ANTHROPIC_API_KEY" not in oauth_env
    assert "ANTHROPIC_AUTH_TOKEN" not in oauth_env
    assert oauth_env["ANTHROPIC_MODEL"] == "model"
    assert oauth_env["ANTHROPIC_SMALL_FAST_MODEL"] == "model"


def test_missing_backend_environment_fails_before_execution(tmp_path, monkeypatch):
    monkeypatch.delenv("FIXTURE_MISSING_CREDENTIAL", raising=False)
    document = config_document()
    document["backends"]["claude"]["env"] = {"ANTHROPIC_API_KEY": "${FIXTURE_MISSING_CREDENTIAL}"}
    with pytest.raises(ValueError, match="Missing environment variable"):
        AgentConfig(tmp_path / "agent-sdk.yaml", document)


def test_backend_environment_model_override_and_redaction(tmp_path, monkeypatch):
    # 宿主机活模型名不得渗进断言面：角色模型 opus 应能 setdefault 进子进程 env
    monkeypatch.delenv("ANTHROPIC_MODEL", raising=False)
    monkeypatch.setenv("FIXTURE_BACKEND_SECRET", "fixture-private-value")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "inherited-key-value")
    document = config_document()
    document["backends"]["claude"]["env"] = {
        "ANTHROPIC_API_KEY": "${FIXTURE_BACKEND_SECRET}",
        "ANTHROPIC_BASE_URL": "https://example.test",
    }
    document["roles"]["operator"]["subagents"] = {"reviewer": "Independent review"}
    document["roles"]["reviewer"] = {"model": "opus", "system_prompt": {"inline": "Review"}}
    path = tmp_path / ".tuner" / "agent-sdk.yaml"
    path.parent.mkdir()
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    bound = AgentConfig.load(path).resolve_role("operator").bind()
    assert bound.backend.model == "sonnet"
    assert bound.subagents["reviewer"].backend.model == "opus"
    assert bound.subagents["reviewer"].backend.env["ANTHROPIC_API_KEY"] == bound.backend.env["ANTHROPIC_API_KEY"]
    assert bound.subagents["reviewer"].backend.env["ANTHROPIC_MODEL"] == "opus"
    calls = []

    async def execute(self, gate):
        calls.append(self.call)
        raise RuntimeError(self.call.backend.env["ANTHROPIC_API_KEY"])

    monkeypatch.setattr(ClaudeInvocation, "execute", execute)

    async def scenario():
        async with AgentSDK(project_root=tmp_path) as sdk:
            result = await sdk.run_role(
                "operator", prompt="inspect", workspace=tmp_path, run_dir=tmp_path / "run", run_id="r"
            )
        assert result.status == "failed"
        assert calls[0].backend.env["ANTHROPIC_API_KEY"] == "fixture-private-value"
        assert os.environ["ANTHROPIC_API_KEY"] == "inherited-key-value"
        for filename in ("input.json", "result.json"):
            assert "fixture-private-value" not in (result.trace_dir / filename).read_text(encoding="utf-8")
        # Direct Python callers can supply secrets absent from os.environ too.
        direct = replace(
            calls[0],
            invocation_id="direct",
            backend=replace(bound.backend, env={"ANTHROPIC_API_KEY": "direct-private-value"}),
        )
        trace = InvocationTrace(direct, None)
        assert trace.redact("direct-private-value") == "[REDACTED]"
        assert json.loads((trace.path / "input.json").read_text())["backend"]["env"] == "[REDACTED]"

    asyncio.run(scenario())
