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
TUNER_SKILLS = {
    "hotspot-op-attribution", "vllm-operator-e2e-test", "ascend-op-rebuild",
    "tuning-evidence-report", "operator-accuracy-suite-generator",
    "tuner-workflow-controller",
    "operator-performance-suite-generator", "glue-waste-elimination", "triton-pattern-cards",
    "vllm-model-service", "aisbench-model-benchmark",
}
# 新协议的整网性能委托 aisbench-agent；旧量具和 profiling 供载仍有原技能。
AISBENCH_SKILLS = set()
# 整网 profiling 委托 profile-agent 原生子代理（E 相位）；kernel 角色自身
# 的技能面不再携带整网分析栈，profiler 组只留流程内仍点名的 op-mfu-profiler。
PROFILER_SKILLS = {"op-mfu-profiler"}
PROFILE_AGENT_ROLE = "profile-agent"
PROFILE_AGENT_SKILLS = {"vllm-ascend-profiling-collect", "operator-npu-analyzer"}
AISBENCH_AGENT_ROLE = "aisbench-agent"
# 五个阶段技能全装：按 top_input 的 task.action 只做指定的一件——eval_only /
# deploy_only / deploy_and_eval / release_only。kernel 的单机起服并入 deploy_and_eval
# 派单后，部署与释放也经它执行；保留/回退/循环停止判定仍留 kernel 角色。
AISBENCH_AGENT_SKILLS = {"ascend-llm-router", "ascend-llm-plan", "ascend-llm-deployment",
                         "ascend-llm-eval", "ascend-llm-release"}
AISBENCH_AGENT_PROMPT = ROOT / "src/domain_agents/aisbench/AGENT.md"
MIGRATED_SCRIPTS = {
    "tuning-evidence-report": ("e2e_projection_report.py",),
    "tuner-workflow-controller": ("tuner_workflow_eval.py",),
    "vllm-operator-e2e-test": ("check_triton_cache.py",),
}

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
        self.assertNotIn('tuner:*', yaml)
        self.assertNotIn("KERNEL_AGENT_MODEL", yaml)

        for name in ("hotspot-op-attribution", "ascend-op-rebuild", "vllm-operator-e2e-test",
                      "operator-accuracy-suite-generator", "operator-performance-suite-generator",
                      "vllm-model-service", "aisbench-agent", "deploy-eval-v2", "eval_only",
                      "aisbench-prepare", "双机 PD", "deployment_inputs",
                      "deploy_and_eval", "release_only", "on_idle=keep_service",
                      "resource_grant.nodes[0].cards", "launch.bootstrap",
                      "aisbench/perf/top_input.json", "aisbench-model-benchmark",
                      "profile-agent", "op-mfu-profiler", "<workspace>/a", "control.sock",
                      "107", "软链接", "metric_stage", "shared_prefix_ratio"):
            self.assertIn(name, prompt)
        # Kernel instruction and loaded skill must not route PD to the old CLI.
        for name in ("model-profiling-analysis", "baseline/anchor.json", "anchor_sha256",
                     "accuracy_max_drop_pp", "accuracy_max_truncated_pct", "GPQA-Diamond",
                     "launch_overrides", "env_prepend", "deployment-migration.md",
                     "model_service start", "--candidate-resolved", "暂不走本路径"):
            self.assertNotIn(name, prompt)
        for phrase in ("源码定位", "编译", "生效", "精度", "性能", "E2E", "回退", "data_json"):
            self.assertIn(phrase, prompt)
        self.assertIn("application: []", yaml)
        # 子代理注册在配置里显式声明（原生子代理，非隐藏配置）。
        self.assertIn("- profile-agent", yaml)
        self.assertIn("- aisbench-agent", yaml)
        self.assertIn("role-skills:<id>", prompt)

    def test_aisbench_agent_prompt_defines_dispatch_and_report_contract(self):
        text = AISBENCH_AGENT_PROMPT.read_text(encoding="utf-8")
        front = yaml.safe_load(text.split("---", 2)[1])
        self.assertEqual(front["name"], AISBENCH_AGENT_ROLE)
        self.assertTrue(str(front["description"]).strip())
        for phrase in ("aisbench-task.json", "top_input", "validate-top-input", "eval_only",
                       "deploy_and_eval", "release_only", "keep_service",
                       "repeats", "parse_aisbench_result.py",
                       "throughput_qps ← output_throughput", "metric_stage", "accuracy-evidence.json",
                       "`self: true`", "不填 `container` 或 `container_work_root`",
                       "GPQA-Diamond", "data_json", "ascend-llm-router",
                       # 接单前路径检查与物化规则（真机 115 的三类失败）。
                       "control.sock", "107", "realpath", "不物化 `shared_prefix_ratio`",
                       "SUMMARY_TIMING_MISMATCH", "timeout_seconds",
                       # 部署/释放接入：五个阶段技能按 action 加载；keep_service 下 runtime 须留着。
                       "ascend-llm-deployment", "ascend-llm-release", "runtime_alive",
                       "RESOURCE_BUSY", "ABSENT_VERIFIED"):
            self.assertIn(phrase, text)
        # 信封仍不带启动环境覆盖——部署参数全在 top_input 的 deployment 里，不走信封旁路。
        for phrase in ("launch_overrides", "env_prepend"):
            self.assertNotIn(phrase, text)
        # 子代理按 <pkg>/../common/... 调用性能归一化脚本。
        script = (AISBENCH_AGENT_PROMPT.parent / "../common/skills/tuner/aisbench-model-benchmark/"
                  "scripts/parse_aisbench_result.py").resolve()
        self.assertTrue(script.is_file(), script)
        for path in ("ascend_llm_cli/pyproject.toml", "dispatch-kit/README.md"):
            self.assertTrue((AISBENCH_AGENT_PROMPT.parent / path).is_file(), path)

    def test_cannbot_server_uses_packaged_python_module(self):
        document = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
        server = document["mcp_servers"]["cannbot-skills"]
        self.assertEqual(server["command"], "python")
        self.assertEqual(server["args"], ["-m", "domain_agents.common.cannbot_mcp"])

    def test_skill_paths_exist(self):
        from domain_agents.common.agent_sdk.skills import resolve_skill_roots

        document = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
        self.assertNotIn("root", document)
        self.assertEqual(set(document["roles"]), {"kernel", PROFILE_AGENT_ROLE, AISBENCH_AGENT_ROLE})
        self.assertEqual(document["backend"], "claude")
        selectors = document["roles"]["kernel"]["skills"]
        self.assertEqual({s.split(":", 1)[1] for s in selectors if s.startswith("tuner:")}, TUNER_SKILLS)
        self.assertEqual({s.split(":", 1)[1] for s in selectors if s.startswith("aisbench:")}, AISBENCH_SKILLS)
        self.assertEqual({s.split(":", 1)[1] for s in selectors if s.startswith("profiler:")}, PROFILER_SKILLS)
        self.assertEqual(len(set(selectors)), len(selectors))
        # kernel 的子代理注册＝profile-agent 与 aisbench-agent（原生子代理，无其他隐藏注册）。
        self.assertEqual(document["roles"]["kernel"]["subagents"], [PROFILE_AGENT_ROLE, AISBENCH_AGENT_ROLE])
        # aisbench 组是相对锚（命名空间包走不了 package: 形式），经真解析器
        # 展开后必须落在 domain_agents/aisbench/skills——两形态（editable 树/
        # site-packages 轮）都只依赖 domain_agents/ 内的相对布局。
        groups = resolve_skill_roots(document["skill_roots"], CONFIG.parent)
        self.assertEqual(
            groups["aisbench"], (CONFIG.parent / "../aisbench/skills").resolve()
        )
        # profile-agent 组同因（数据目录、非 Python 包）。
        self.assertEqual(
            groups["profile-agent"], (CONFIG.parent / "../profile-agent/skills").resolve()
        )
        for selector in selectors:
            group, name = selector.split(":", 1)
            if name == "*":
                continue
            file = groups[group] / name / "SKILL.md"
            self.assertTrue(file.is_file(), selector)
            content = file.read_text(encoding="utf-8")
            self.assertTrue(content.startswith("---"), selector)
            self.assertIn("description:", content.split("---", 2)[1], selector)
        # 子代理角色面：描述非空、提示词文件在场（相对 config 解析）、技能
        # 全落在 profile-agent 树、工具面＝其 AGENT.md 声明（Read/Glob/Grep/Bash）。
        child = document["roles"][PROFILE_AGENT_ROLE]
        self.assertTrue(str(child["description"]).strip())
        prompt_file = (CONFIG.parent / child["system_prompt"]["files"][0]).resolve()
        self.assertEqual(prompt_file.name, "AGENT.md")
        self.assertTrue(prompt_file.is_file())
        child_skills = child["skills"]
        self.assertEqual(
            {s.split(":", 1)[1] for s in child_skills if s.startswith("profile-agent:")},
            PROFILE_AGENT_SKILLS,
        )
        for selector in child_skills:
            group, name = selector.split(":", 1)
            file = groups[group] / name / "SKILL.md"
            self.assertTrue(file.is_file(), selector)
        self.assertEqual(
            child["tools"]["builtin"], ["read_file", "search", "shell"]
        )
        # aisbench-agent：提示词随 aisbench 包分发，技能全落在 aisbench 树（相对锚），
        # 需写请求/计划文件，工具面含写与编辑；无 MCP。
        child = document["roles"][AISBENCH_AGENT_ROLE]
        self.assertTrue(str(child["description"]).strip())
        prompt_file = (CONFIG.parent / child["system_prompt"]["files"][0]).resolve()
        self.assertEqual(prompt_file, AISBENCH_AGENT_PROMPT.resolve())
        self.assertEqual({s.split(":", 1)[1] for s in child["skills"] if s.startswith("aisbench:")},
                         AISBENCH_AGENT_SKILLS)
        self.assertEqual(len(child["skills"]), len(AISBENCH_AGENT_SKILLS))
        for selector in child["skills"]:
            group, name = selector.split(":", 1)
            self.assertTrue((groups[group] / name / "SKILL.md").is_file(), selector)
        self.assertEqual(child["tools"]["builtin"], ["read_file", "search", "write_file", "edit_file", "shell"])
        self.assertEqual(child["tools"]["mcp"], [])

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
        self.assertTrue(TUNER_SKILLS.issubset({s.id for s in role.skills}))
        self.assertTrue(AISBENCH_SKILLS.issubset({s.id for s in role.skills}))
        self.assertIn("tuner-workflow-controller", {s.id for s in role.skills})
        self.assertEqual(set(role.tool_policy.builtin), {"read_file", "search", "write_file", "edit_file", "shell"})
        from test_support import create_fixture
        from domain_agents.kernel.context import KernelContext
        from domain_agents.kernel.progress import RoleStateStore, tool_registry
        with tempfile.TemporaryDirectory() as tmp:
            brief, _ = create_fixture(Path(tmp))
            progress = RoleStateStore(KernelContext.load(brief, Path(tmp)), "profile-test")
            progress.initialize()
            bound = role.bind({"kernel": tool_registry(progress)})
        # 画像和评测分别委托给 profile-agent 和 aisbench-agent。
        self.assertEqual(set(bound.subagents), {PROFILE_AGENT_ROLE, AISBENCH_AGENT_ROLE})
        aisbench = bound.subagents[AISBENCH_AGENT_ROLE]
        self.assertEqual({s.id for s in aisbench.skills}, AISBENCH_AGENT_SKILLS)
        self.assertEqual(aisbench.system_prompt, AISBENCH_AGENT_PROMPT.read_text(encoding="utf-8").strip())
        self.assertEqual(set(aisbench.tool_policy.builtin), {"read_file", "search", "write_file", "edit_file", "shell"})
        self.assertEqual(aisbench.subagents, {})
        self.assertIsNone(aisbench.timeout_sec)
        child = bound.subagents[PROFILE_AGENT_ROLE]
        self.assertTrue(child.description.strip())
        self.assertEqual({s.id for s in child.skills}, PROFILE_AGENT_SKILLS)
        self.assertEqual(child.tool_policy.builtin, ("read_file", "search", "shell"))
        self.assertEqual(child.subagents, {})
        self.assertEqual(bound.tool_policy.application, ("report_progress",))
        self.assertIsNone(bound.timeout_sec)

    def test_all_skill_resources_materialize(self):
        role = self.load()
        # 原生会话物化的是根角色＋子代理技能的并集（native_agents.options
        # 同一语义）；此处用同一并集钉「两棵树的技能都能整目录物化」。
        union = (tuple(role.skills) + tuple(role.subagents[PROFILE_AGENT_ROLE].skills)
                 + tuple(role.subagents[AISBENCH_AGENT_ROLE].skills))
        with tempfile.TemporaryDirectory() as tmp:
            plugins, names = materialize_skills(union, Path(tmp))
            self.assertEqual(set(names), {f"role-skills:{s.id}" for s in union})
            self.assertIn("role-skills:vllm-operator-e2e-test", names)
            self.assertIn("role-skills:vllm-ascend-profiling-collect", names)
            self.assertIn("role-skills:ascend-llm-router", names)
            root = Path(plugins[0]["path"]) / "skills"
            for spec in union:
                target = root / spec.id
                self.assertTrue((target / "SKILL.md").is_file())
                original = {p.relative_to(spec.path.parent) for p in spec.path.parent.rglob("*") if p.is_file()}
                copied = {p.relative_to(target) for p in target.rglob("*") if p.is_file()}
                self.assertEqual(original, copied)
            # Execute from the invocation-local plugin, independent of the source paths.
            from tuner.executors.script import ScriptRunner
            runner = ScriptRunner(scripts_root=root, working_dir=Path(tmp))
            for skill, scripts in MIGRATED_SCRIPTS.items():
                for script in scripts:
                    target = root / skill / "scripts" / script
                    self.assertEqual(runner.locate(skill, script), target)
                    result = runner.run(skill, script, ["--help"], env={"PYTHONUTF8": "1"})
                    self.assertEqual(result.returncode, 0, result.stderr)

    def test_complete_profiling_and_explicit_tuner_capabilities(self):
        role = self.load()
        from domain_agents.common.skills.factory import SkillFactory
        selected = {s.path.resolve() for s in role.skills}
        # 整网分析栈已随 E 相位委托给 profile-agent 子代理——kernel 自身
        # 从 profiler 组只选流程内仍点名的 op-mfu-profiler。
        profiler_root = SkillFactory.get_default_skills_dir() / "profiler"
        expected = {profiler_root / name / "SKILL.md" for name in PROFILER_SKILLS}
        expected.update(SkillFactory.get_default_skills_dir() / "tuner" / name / "SKILL.md" for name in TUNER_SKILLS)
        # aisbench 三技能解析到 aisbench 包的技能树（相对锚），不与
        # common/skills 树混源。
        aisbench_root = ROOT / "src/domain_agents/aisbench/skills"
        expected.update(aisbench_root / name / "SKILL.md" for name in AISBENCH_SKILLS)
        self.assertTrue({p.resolve() for p in expected}.issubset(selected))
        # 子代理技能解析到 profile-agent 包的技能树（相对锚），不与
        # kernel/common 树混源。
        child = role.subagents[PROFILE_AGENT_ROLE]
        profile_agent_root = ROOT / "src/domain_agents/profile-agent/skills"
        child_expected = {profile_agent_root / name / "SKILL.md" for name in PROFILE_AGENT_SKILLS}
        self.assertEqual({s.path.resolve() for s in child.skills}, child_expected)
        child = role.subagents[AISBENCH_AGENT_ROLE]
        child_expected = {aisbench_root / name / "SKILL.md" for name in AISBENCH_AGENT_SKILLS}
        self.assertEqual({s.path.resolve() for s in child.skills}, {p.resolve() for p in child_expected})
        self.assertFalse((ROOT / ".tuner/agent-sdk.yaml").exists())
        self.assertFalse((ROOT / "src/domain_agents/kernel/kernel-agent-sdk.yml").exists())

    def test_controller_stop_runs_from_materialized_plugin_without_framework(self):
        import json
        import subprocess
        import sys

        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            plugins, _ = materialize_skills(self.load().skills, workspace / "plugin")
            script = Path(plugins[0]["path"]) / "skills/tuner-workflow-controller/scripts/tuner_workflow_eval.py"
            brief = {
                "baseline_reference": {"metrics": {"throughput_qps": 100}, "noise_band_pct": 1},
                "measurement_protocol": {"judge": {"metric": "throughput_qps", "op": ">", "value": 110}},
                "objective": {"constraints": {}},
            }
            payloads = {"brief": brief, "history": [],
                        "checkpoint": {"candidates_remaining": 0, "budget_exhausted": False}}
            args = []
            for name, payload in payloads.items():
                path = workspace / f"{name}.json"
                path.write_text(json.dumps(payload), encoding="utf-8")
                args += [f"--{name}", str(path)]
            output = workspace / "decision.json"
            result = subprocess.run([sys.executable, "-I", str(script), *args, "--output", str(output)],
                                    capture_output=True, text=True, encoding="utf-8", cwd=workspace, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)
            verdict = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(verdict["action"], "stop")
            self.assertEqual(verdict["stop_reason"], "candidates_exhausted")
            self.assertEqual(verdict["best_round"], 0)
            self.assertEqual(verdict, json.loads(result.stdout))

    def test_run_role_with_checkout_config_and_separate_workspace(self):
        calls = []

        async def execute(invocation, gate):
            calls.append(invocation.call)
            return "fixture only", {"fixture": True}

        async def scenario(workspace):
            from test_support import create_fixture
            from domain_agents.kernel.context import KernelContext
            from domain_agents.kernel.progress import RoleStateStore
            from domain_agents.kernel.progress import tool_registry
            brief, _ = create_fixture(workspace)
            progress = RoleStateStore(KernelContext.load(brief, workspace), "sdk-profile-test")
            progress.initialize()
            # 与 launcher 同口径：max_depth=1 才装配原生子代理（max_depth=0
            # 时配置里的 subagents 声明被静默跳过——sdk._run 的深度门）。
            async with AgentSDK(config_path=CONFIG, max_depth=1, max_concurrency=1, max_calls=1) as sdk:
                explicit = await sdk.run_role(
                    "kernel", prompt="No model invocation", workspace=workspace,
                    run_dir=workspace / "run", run_id="profile-check", timeout_sec=5,
                    tool_registry=tool_registry(progress),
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
            self.assertEqual(len(call.skills), len(self.load().skills))
            self.assertEqual({s.path for s in call.skills}, {s.path for s in self.load().skills})
            self.assertEqual(call.backend.model, "validation-only-no-model-request")
            self.assertIn("shell", call.tool_policy.builtin)
            self.assertEqual(call.tool_policy.application, ("report_progress",))
            self.assertEqual({s.id for s in call.mcp_servers}, {"msprof-mcp", "cannbot-skills"})
            self.assertIn("cannbot-skills/cannbot_search", call.tool_policy.mcp)
            self.assertEqual(set(call.subagents), {PROFILE_AGENT_ROLE, AISBENCH_AGENT_ROLE})
            child = call.subagents[PROFILE_AGENT_ROLE]
            self.assertTrue(child.description.strip())
            self.assertEqual({s.id for s in child.skills}, PROFILE_AGENT_SKILLS)
            child = call.subagents[AISBENCH_AGENT_ROLE]
            self.assertTrue(child.description.strip())
            self.assertEqual({s.id for s in child.skills}, AISBENCH_AGENT_SKILLS)
            self.assertEqual(call.timeout_sec, 5)
            self.assertTrue((result.trace_dir / "result.json").is_file())


if __name__ == "__main__":
    unittest.main()
