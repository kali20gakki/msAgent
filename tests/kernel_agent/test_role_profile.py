"""Role deployment checks; actual SDK loading is optional in offline environments."""

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "resources/configs/kernel-agent-sdk.yml"
PROMPT = ROOT / "resources/configs/default/prompts/roles/kernel/agent.md"

try:
    from msagent.agent_sdk import AgentConfig
    from msagent.agent_sdk.skills import materialize_skills
except ImportError:
    AgentConfig = None


class KernelRoleTextTests(unittest.TestCase):
    def test_complete_role_and_no_secret_configuration(self):
        yaml = CONFIG.read_text(encoding="utf-8")
        prompt = PROMPT.read_text(encoding="utf-8")
        self.assertIn('${KERNEL_AGENT_MODEL}', yaml)
        self.assertNotIn("ANTHROPIC_API_KEY", yaml)
        self.assertNotIn("AUTH_TOKEN", yaml)
        for name in ("hotspot-op-attribution", "ascend-op-rebuild", "vllm-operator-e2e-test",
                     "operator-accuracy-suite-generator", "operator-performance-suite-generator"):
            self.assertIn(f"id: {name}", yaml)
            self.assertIn(name, prompt)
        for phrase in ("源码定位", "编译", "生效", "精度", "性能", "E2E", "回退", "data_json"):
            self.assertIn(phrase, prompt)
        self.assertIn("application: []", yaml)
        self.assertIn("subagents: {}", yaml)

    def test_skill_paths_exist(self):
        text = CONFIG.read_text(encoding="utf-8")
        paths = [line.strip()[len("path: "):] for line in text.splitlines() if line.strip().startswith("path: ")]
        self.assertEqual(len(paths), 17)
        for relative in paths:
            file = ROOT / relative
            self.assertTrue(file.is_file(), relative)
            content = file.read_text(encoding="utf-8")
            self.assertTrue(content.startswith("---"), relative)
            self.assertIn("description:", content.split("---", 2)[1], relative)

    def test_prompt_consumers_use_canonical_source(self):
        file = ROOT / "src/msagent/kernel_agent/cli.py"
        text = file.read_text(encoding="utf-8")
        self.assertIn("prompts/roles/kernel/agent.md", text)
        self.assertNotIn('prompts/roles/kernel.md"', text)


@unittest.skipIf(AgentConfig is None, "SDK branch and its dependencies are not installed")
class KernelRoleSDKTests(unittest.TestCase):
    def load(self):
        with patch.dict(os.environ, {"KERNEL_AGENT_MODEL": "validation-only-no-model-request"}):
            return AgentConfig.load(CONFIG).resolve_role("kernel")

    def test_sdk_resolves_complete_role(self):
        role = self.load()
        self.assertEqual(role.role_id, "kernel")
        self.assertEqual(role.system_prompt, PROMPT.read_text(encoding="utf-8").strip())
        self.assertEqual(role.backend.adapter, "claude")
        self.assertEqual(role.backend.model, "validation-only-no-model-request")
        self.assertEqual(len(role.skills), 17)
        self.assertEqual(set(role.tool_policy.builtin), {"read_file", "search", "write_file", "edit_file", "shell"})
        bound = role.bind({})
        self.assertEqual(bound.subagents, {})
        self.assertEqual(bound.tool_policy.application, ())
        self.assertIsNone(bound.timeout_sec)

    def test_all_skill_resources_materialize(self):
        role = self.load()
        with tempfile.TemporaryDirectory() as tmp:
            plugins, names = materialize_skills(role.skills, Path(tmp))
            self.assertEqual(len(names), 17)
            self.assertIn("role-skills:vllm-operator-e2e-test", names)
            root = Path(plugins[0]["path"]) / "skills"
            for spec in role.skills:
                target = root / spec.id
                self.assertTrue((target / "SKILL.md").is_file())
                original = {p.relative_to(spec.path.parent) for p in spec.path.parent.rglob("*") if p.is_file()}
                copied = {p.relative_to(target) for p in target.rglob("*") if p.is_file()}
                self.assertEqual(original, copied)


if __name__ == "__main__":
    unittest.main()
