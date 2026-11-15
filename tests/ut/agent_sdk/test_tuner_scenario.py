"""Exercise the example host with real SDK delegation and a deterministic backend."""

import asyncio
import importlib.util
from pathlib import Path

import pytest

from msagent.agent_sdk.claude import ClaudeInvocation

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location("tuner_test_scenario", ROOT / "examples/tuner-test/run.py")
scenario = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(scenario)


@pytest.fixture
def offline_backend(monkeypatch):
    async def execute(self, gate):
        call = self.call
        self.session_id = f"session-{call.invocation_id}"
        self.usage = {"num_turns": 8}
        for name in scenario.ROLE_SKILLS[call.role_id]:
            self.trace.event("tool_request", {"name": "Skill", "input": {"skill": f"role-skills:{name}"}})
        tool = scenario.ROLE_TOOLS[call.role_id]
        self.trace.event("tool_request", {"name": "mcp__application__" + tool, "input": {}})
        source = await call.tool_registry.invoke(tool, {})
        self.trace.event("application_result", {"name": tool, "result": source})
        data = {key: source[key] for key in ("role_id", "run_token", "receipt")}
        candidate = source["candidates"][0]

        async def delegate(role, scope):
            self.trace.event("tool_request", {"name": "mcp__application__delegate", "input": {"role_id": role}})
            async with gate.released():
                child = await self.delegate({"role_id": role, "prompt": scope})
            assert child["status"] == "completed", child
            return child["data"]

        if call.role_id == "test-main":
            data["analysis"] = await delegate("test-analyst", "analysis")
            data["optimization"] = await delegate("test-optimizer", "optimization")
            data["final_review"] = await delegate("test-reviewer", "main")
        elif call.role_id == "test-analyst":
            data.update(selected_op="transpose_copy", hotspot_us=candidate["baseline_us"])
        else:
            saved = candidate["baseline_us"] - candidate["candidate_us"]
            data.update(candidate_id=candidate["id"], saved_us=saved,
                        projected_e2e_gain_pct=saved / source["total_latency_us"] * 100)
            if call.role_id == "test-optimizer":
                data.update(selected_op="transpose_copy", baseline_us=candidate["baseline_us"],
                            candidate_us=candidate["candidate_us"],
                            nested_review=await delegate("test-reviewer", "optimizer"))
            else:
                assert self.delegate is None
                data.update(scope=call.prompt, approved=True)
        return "offline fixture", data

    monkeypatch.setattr(ClaudeInvocation, "execute", execute)
    monkeypatch.setattr(scenario, "preflight", lambda **kwargs: {})


def run_scenario(tmp_path):
    root = tmp_path / "run"
    report = asyncio.run(scenario.run(root, timeout=10, max_turns=12, concurrency=1))
    return root, report


def test_full_graph_and_single_slot_nested_delegation(tmp_path, offline_backend):
    root, report = run_scenario(tmp_path)
    assert report["passed"], [item for item in report["checks"] if not item["passed"]]
    assert len(report["invocations"]) == 5
    assert (root / "report.md").is_file()
    assert (root / "verification.json").is_file()
    for path in (root / "agent-sdk/invocations").glob("*/input.json"):
        assert scenario.read_json(path)["max_turns"] == 12


@pytest.mark.parametrize("tamper", ["nested", "skill", "receipt", "arithmetic", "data_type", "receipt_type"])
def test_verifier_rejects_missing_or_fabricated_evidence(tmp_path, offline_backend, tamper):
    root, report = run_scenario(tmp_path)
    assert report["passed"]
    records = list((root / "agent-sdk/invocations").glob("*/input.json"))
    target = next(path for path in records if scenario.read_json(path)["role_id"] == "test-optimizer")
    if tamper == "nested":
        parent_id = scenario.read_json(target)["invocation_id"]
        child = next(path for path in records if scenario.read_json(path)["parent_invocation_id"] == parent_id)
        child.rename(child.with_name("input.hidden"))
    elif tamper == "skill":
        events = target.with_name("events.jsonl")
        lines = [line for line in events.read_text(encoding="utf-8").splitlines()
                 if '"name": "Skill"' not in line]
        events.write_text("\n".join(lines) + "\n", encoding="utf-8")
    else:
        result_path = target.with_name("result.json")
        result = scenario.read_json(result_path)
        if tamper == "data_type":
            result["data"] = ["invalid data object"]
        elif tamper == "receipt_type":
            result["data"]["receipt"] = ["invalid receipt"]
        else:
            result["data"]["receipt" if tamper == "receipt" else "saved_us"] = "fabricated"
        scenario.write_json(result_path, result)
    check = scenario.verify(root, scenario.read_json(root / "fixture.json"), scenario.read_json(root / "receipts.json"))
    assert not check["passed"]


def test_install_is_repeatable_and_does_not_overwrite_existing_skill(tmp_path):
    target = scenario.install_skill(tmp_path)
    assert (target / "SKILL.md").is_file()
    assert scenario.install_skill(tmp_path) == target
    (target / "SKILL.md").write_text("user-owned skill", encoding="utf-8")
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        scenario.install_skill(tmp_path)


def test_configuration_and_real_skill_materialization():
    report = scenario.preflight()
    assert report["expected_invocations"] == 5
    assert report["optimizer_children"] == ["test-reviewer"]


def test_yaml_registers_only_each_roles_authorized_tool():
    config = scenario.AgentConfig.load(scenario.CONFIG)
    main = config.resolve_role("test-main").bind()
    roles = {"test-main": main, **main.subagents}

    async def check():
        source, receipts = scenario.fixture(), {}
        with scenario.fixture_context(source, receipts):
            for role, bound in roles.items():
                name = scenario.ROLE_TOOLS[role]
                spec = config.application_tools[name]
                assert bound.tool_registry.get(name).description == spec.description
                assert bound.tool_registry.get(name).input_schema == spec.input_schema
                actual = await bound.tool_registry.invoke(name, {})
                assert actual["role_id"] == role
                assert receipts[actual["receipt"]] == role
                for other in set(scenario.ROLE_TOOLS.values()) - {name}:
                    with pytest.raises(ValueError, match="not registered"):
                        bound.tool_registry.get(other)
        with pytest.raises(RuntimeError, match="fixture_context"):
            await main.tool_registry.invoke("get_main_fixture", {})

    asyncio.run(check())


def test_yaml_handlers_keep_concurrent_run_contexts_separate():
    bound = scenario.AgentConfig.load(scenario.CONFIG).resolve_role("test-main").bind()

    async def run_one():
        source, receipts = scenario.fixture(), {}
        with scenario.fixture_context(source, receipts):
            await asyncio.sleep(0)
            result = await bound.tool_registry.invoke("get_main_fixture", {})
            assert result["run_token"] == source["run_token"]
            assert receipts == {result["receipt"]: "test-main"}
        return result["receipt"]

    async def check():
        receipts = await asyncio.gather(run_one(), run_one())
        assert len(set(receipts)) == 2

    asyncio.run(check())
