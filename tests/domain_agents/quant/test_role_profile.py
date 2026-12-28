"""quant 角色契约：aisbench 子代理五个技能与提示词都接在包内。"""

import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "src/domain_agents/quant/agent-sdk.yaml"
PROMPT = ROOT / "src/domain_agents/quant/agent.md"
FP_EVAL = ROOT / "src/domain_agents/quant/skills/model-quantization-run/states/FP_EVAL/SKILL.md"
EVALUATE = ROOT / "src/domain_agents/quant/skills/model-quantization-run/states/EVALUATE/SKILL.md"
AISBENCH_PROMPT = ROOT / "src/domain_agents/aisbench/AGENTS.md"
AISBENCH_SKILLS = {
    "ascend-llm-router",
    "ascend-llm-plan",
    "ascend-llm-deployment",
    "ascend-llm-eval",
    "ascend-llm-release",
}


class QuantRoleTextTests(unittest.TestCase):
    def test_aisbench_child_has_five_skills(self):
        document = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
        parent = document["roles"]["quant"]
        self.assertIn("aisbench-agent", parent["subagents"])
        child = document["roles"]["aisbench-agent"]
        self.assertEqual(child["system_prompt"], {"files": ["../aisbench/AGENTS.md"]})
        self.assertTrue(AISBENCH_PROMPT.is_file())
        self.assertEqual(
            {item.split(":", 1)[1] for item in child["skills"]},
            AISBENCH_SKILLS,
        )
        self.assertEqual(len(child["skills"]), len(AISBENCH_SKILLS))
        self.assertEqual(document["skill_roots"]["aisbench"], "../aisbench/skills")
        skills = (CONFIG.parent / "../aisbench/skills").resolve()
        for selector in child["skills"]:
            group, name = selector.split(":", 1)
            self.assertEqual(group, "aisbench")
            self.assertTrue((skills / name / "SKILL.md").is_file(), selector)

    def test_prompts_dispatch_deploy_and_release_for_every_topology(self):
        prompt = PROMPT.read_text(encoding="utf-8")
        fp_eval = FP_EVAL.read_text(encoding="utf-8")
        evaluate = EVALUATE.read_text(encoding="utf-8")
        for text in (prompt, fp_eval, evaluate):
            self.assertIn("deploy_and_eval", text)
            self.assertIn("release_only", text)
            self.assertIn("eval_mode=acc", text)
            self.assertIn("accuracy_validity", text)
            self.assertNotIn("datasets.synthetic", text)
            self.assertNotIn("performance_validity", text)
        for name in ("单机混部", "单机 PD", "双机 PD", "pd_disaggregated"):
            self.assertIn(name, prompt)
        for banned in ("只支持 GPQA", "不支持其他数据集", "只认 gpqa"):
            self.assertNotIn(banned, prompt)
            self.assertNotIn(banned, fp_eval)
            self.assertNotIn(banned, evaluate)
