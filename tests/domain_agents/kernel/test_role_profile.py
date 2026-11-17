"""Role deployment checks; actual SDK loading is optional in offline environments."""

import asyncio
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "src/domain_agents/kernel/agent-sdk.yaml"
PROMPT = ROOT / "src/domain_agents/kernel/agent.md"

try:
    from domain_agents.common.agent_sdk import AgentConfig, AgentSDK
    from domain_agents.common.agent_sdk.claude import ClaudeInvocation
    from domain_agents.common.agent_sdk.skills import materialize_skills
except ImportError:
    AgentConfig = None


class KernelRoleTextTests(unittest.TestCase):
    def test_complete_role_and_no_secret_configuration(self):
        yaml = CONFIG.read_text(encoding="utf-8")
        prompt = PROMPT.read_text(encoding="utf-8")
        self.assertIn('tuner:*', yaml)
        self.assertNotIn("KERNEL_AGENT_MODEL", yaml)

        for name in ("hotspot-op-attribution", "ascend-op-rebuild", "vllm-operator-e2e-test",
                     "operator-accuracy-suite-generator", "operator-performance-suite-generator"):
            self.assertIn(name, prompt)
        for phrase in ("源码定位", "编译", "生效", "精度", "性能", "E2E", "回退", "data_json"):
            self.assertIn(phrase, prompt)
        self.assertIn("application: []", yaml)
        self.assertIn("subagents: {}", yaml)
        self.assertIn("`get_skill(...)`", prompt)
        self.assertIn("role-skills:<id>", prompt)

    def test_cannbot_server_uses_packaged_python_module(self):
        document = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
        server = document["mcp_servers"]["cannbot-skills"]
        self.assertEqual(server["command"], "python")
        self.assertEqual(server["args"], ["-m", "domain_agents.common.cannbot_mcp"])

    def test_skill_paths_exist(self):
        from domain_agents.common.agent_sdk.skills import resolve_skill_roots

        document = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
        self.assertNotIn("root", document)
        self.assertEqual(set(document["roles"]), {"kernel"})
        self.assertEqual(document["backend"], "claude")
        selectors = document["roles"]["kernel"]["skills"]
        self.assertIn("tuner:*", selectors)
        self.assertEqual(len(set(selectors)), len(selectors))
        # 经真解析器走（package: 锚定形式由 resolve_skill_roots 展开——
        # 手工拼值是在钉实现细节而不是钉契约）
        groups = resolve_skill_roots(document["skill_roots"], CONFIG.parent)
        for selector in selectors:
            group, name = selector.split(":", 1)
            if name == "*":
                continue
            file = groups[group] / name / "SKILL.md"
            self.assertTrue(file.is_file(), selector)
            content = file.read_text(encoding="utf-8")
            self.assertTrue(content.startswith("---"), selector)
            self.assertIn("description:", content.split("---", 2)[1], selector)

    def test_prompt_consumers_use_canonical_source(self):
        file = ROOT / "src/domain_agents/kernel/cli.py"
        text = file.read_text(encoding="utf-8")
        self.assertIn('files("domain_agents.kernel").joinpath("agent.md")', text)
        self.assertNotIn('files("resources")', text)


@unittest.skipIf(AgentConfig is None, "SDK branch and its dependencies are not installed")
class KernelRoleSDKTests(unittest.TestCase):
    def load(self):
        with patch.dict(os.environ, {"CLAUDE_MODEL": "validation-only-no-model-request"}):
            return AgentConfig.load(CONFIG).resolve_role("kernel")

    def test_sdk_resolves_complete_role(self):
        role = self.load()
        self.assertEqual(role.role_id, "kernel")
        self.assertEqual(role.system_prompt, PROMPT.read_text(encoding="utf-8").strip())
        self.assertEqual(role.backend.adapter, "claude")
        self.assertEqual(role.backend.model, "validation-only-no-model-request")
        self.assertEqual(len(role.skills), 18)
        self.assertEqual(set(role.tool_policy.builtin), {"read_file", "search", "write_file", "edit_file", "shell"})
        bound = role.bind({})
        self.assertEqual(bound.subagents, {})
        self.assertEqual(bound.tool_policy.application, ())
        self.assertIsNone(bound.timeout_sec)

    def test_all_skill_resources_materialize(self):
        role = self.load()
        with tempfile.TemporaryDirectory() as tmp:
            plugins, names = materialize_skills(role.skills, Path(tmp))
            self.assertEqual(len(names), 18)
            self.assertIn("role-skills:vllm-operator-e2e-test", names)
            root = Path(plugins[0]["path"]) / "skills"
            for spec in role.skills:
                target = root / spec.id
                self.assertTrue((target / "SKILL.md").is_file())
                original = {p.relative_to(spec.path.parent) for p in spec.path.parent.rglob("*") if p.is_file()}
                copied = {p.relative_to(target) for p in target.rglob("*") if p.is_file()}
                self.assertEqual(original, copied)

    def test_tuner_wildcard_covers_the_category(self):
        role = self.load()
        from domain_agents.common.skills.factory import SkillFactory
        selected = {s.path.resolve() for s in role.skills}
        expected = set((SkillFactory.get_default_skills_dir() / "tuner").glob("*/SKILL.md"))
        self.assertTrue({p.resolve() for p in expected}.issubset(selected))
        self.assertFalse((ROOT / ".tuner/agent-sdk.yaml").exists())
        self.assertFalse((ROOT / "src/domain_agents/kernel/kernel-agent-sdk.yml").exists())

    def test_run_role_with_checkout_config_and_separate_workspace(self):
        calls = []

        async def execute(invocation, gate):
            calls.append(invocation.call)
            return "fixture only", {"fixture": True}

        async def scenario(workspace):
            async with AgentSDK(config_path=CONFIG, max_depth=0, max_concurrency=1, max_calls=1) as sdk:
                explicit = await sdk.run_role(
                    "kernel", prompt="No model invocation", workspace=workspace,
                    run_dir=workspace / "run", run_id="profile-check", timeout_sec=5,
                )
            return explicit

        with tempfile.TemporaryDirectory() as tmp, patch.dict(
            os.environ, {"CLAUDE_MODEL": "validation-only-no-model-request"}
        ), patch.object(ClaudeInvocation, "execute", execute):
            workspace = Path(tmp).resolve()
            result = asyncio.run(scenario(workspace))
            self.assertEqual(result.status, "completed")
            self.assertEqual(result.data, {"fixture": True})
            self.assertEqual(len(calls), 1)
            call = calls[0]
            self.assertEqual(call.workspace, workspace)
            self.assertEqual(call.system_prompt, PROMPT.read_text(encoding="utf-8").strip())
            self.assertEqual(len(call.skills), 18)
            self.assertEqual({s.path for s in call.skills}, {s.path for s in self.load().skills})
            self.assertEqual(call.backend.model, "validation-only-no-model-request")
            self.assertIn("shell", call.tool_policy.builtin)
            self.assertEqual(call.tool_policy.application, ())
            self.assertEqual({s.id for s in call.mcp_servers}, {"msprof-mcp", "cannbot-skills"})
            self.assertIn("cannbot-skills/cannbot_search", call.tool_policy.mcp)
            self.assertEqual(call.subagents, {})
            self.assertEqual(call.timeout_sec, 5)
            self.assertTrue((result.trace_dir / "result.json").is_file())


if __name__ == "__main__":
    unittest.main()
