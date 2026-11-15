"""Exercise the example host with real SDK delegation and a deterministic backend."""

import asyncio
import importlib.util
from pathlib import Path
from uuid import uuid4

import claude_agent_sdk as cc
import pytest

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location("tuner_test_scenario", ROOT / "examples/tuner-test/run.py")
scenario = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(scenario)


@pytest.fixture
def offline_backend(monkeypatch):
    async def query(prompt, options):
        import json

        async def hook(event, payload, tool_id=None):
            return await options.hooks[event][0].hooks[0](payload, tool_id, None)

        async def execute(role, agent_id=None, scope="main"):
            attribution = {"agent_id": agent_id} if agent_id else {}
            if agent_id is None:
                for skill in scenario.ROLE_SKILLS[role]:
                    decision = await hook("PreToolUse", {"tool_name": "Skill", "tool_input": {
                        "skill": f"role-skills:{skill}"}}, uuid4().hex)
                    assert decision["hookSpecificOutput"]["permissionDecision"] == "allow"
            tool_name = scenario.ROLE_TOOLS[role]
            server, tool = next((name, tool) for name, server in options.mcp_servers.items()
                                for tool in server["tools"] if tool.name == tool_name)
            decision = await hook("PreToolUse", {**attribution, "tool_name": f"mcp__{server}__{tool_name}",
                                                  "tool_input": {}}, uuid4().hex)
            assert decision["hookSpecificOutput"]["permissionDecision"] == "allow"
            result = await tool.handler(decision["hookSpecificOutput"]["updatedInput"])
            source = json.loads(result["content"][0]["text"])
            data = {key: source[key] for key in ("role_id", "run_token", "receipt")}
            candidate = source["candidates"][0]

            async def delegate(child_role, child_scope):
                tool_id, child_id = uuid4().hex, uuid4().hex
                decision = await hook("PreToolUse", {**attribution, "tool_name": "Agent", "tool_input": {
                    "subagent_type": child_role, "prompt": child_scope}}, tool_id)
                assert decision["hookSpecificOutput"]["permissionDecision"] == "allow"
                await hook("SubagentStart", {"agent_type": child_role, "agent_id": child_id,
                                             "session_id": "native-session"})
                child_data = await execute(child_role, child_id, child_scope)
                await hook("SubagentStop", {"agent_id": child_id, "last_assistant_message": json.dumps({
                    "text": "offline native report", "data_json": json.dumps(child_data)})})
                return child_data

            if role == "test-main":
                data["analysis"] = await delegate("test-analyst", "analysis")
                data["optimization"] = await delegate("test-optimizer", "optimization")
                data["final_review"] = await delegate("test-reviewer", "main")
            elif role == "test-analyst":
                data.update(selected_op="transpose_copy", hotspot_us=candidate["baseline_us"])
            else:
                saved = candidate["baseline_us"] - candidate["candidate_us"]
                data.update(candidate_id=candidate["id"], saved_us=saved,
                            projected_e2e_gain_pct=saved / source["total_latency_us"] * 100)
                if role == "test-optimizer":
                    data.update(selected_op="transpose_copy", baseline_us=candidate["baseline_us"],
                                candidate_us=candidate["candidate_us"],
                                nested_review=await delegate("test-reviewer", "optimizer"))
                else:
                    data.update(scope=scope, approved=True)
            return data

        yield cc.SystemMessage("init", {"session_id": "native-session"})
        data = await execute("test-main")
        yield cc.ResultMessage(subtype="success", duration_ms=1, duration_api_ms=1, is_error=False,
                               num_turns=8, session_id="native-session", structured_output={
                                   "text": "offline fixture", "data_json": json.dumps(data)})

    monkeypatch.setattr(cc, "query", query)
    monkeypatch.setattr(cc, "create_sdk_mcp_server", lambda **kwargs: kwargs)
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
                 if '"name": "Skill"' not in line and '"type": "skills_loaded"' not in line]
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
