"""按次绑定的工具目录与角色调起测试（P2 批次 4b）。

覆盖 `agents/tools.py`（把写入通道与只读通道包成 ``list[BaseTool]``）与
`agents/runner.py` 里可测的那部分（角色↔配置的对应关系）。

**为什么工具目录能这样做**：``run_tool`` 从 ``runtime.context.tool_catalog`` 取目录，
而 context 是 ``ainvoke`` 的入参——故目录天然按次绑定，正好匹配"写入通道必须绑定到
某个 run 与某个流程位置"。这条路不改 ``AgentFactory``、不起独立进程。

`runner.py` 对 bootstrap 栈的实际调用**本机验不了**（没有 LLM 网关），故此处只钉住
它的前置条件：每个会被调起的角色都有配置文件、配置指向正确的角色说明、配置放行了
``run_tool``。这三条错了都会在真跑时才暴露，而表现都是"agent 什么都没提"。
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from msagent.tuner_orchestrator.agents import registry as reg
from msagent.tuner_orchestrator.agents.runner import ROLE_AGENT_NAMES
from msagent.tuner_orchestrator.agents.tools import (
    CATALOG_TOOL_NAMES,
    build_tool_catalog,
)
from msagent.tuner_orchestrator.intents import channel as ich
from msagent.tuner_orchestrator.intents import model as im
from msagent.tuner_orchestrator.phases import handlers
from msagent.tuner_orchestrator.phases import model as pm
from msagent.tuner_orchestrator.state.store import StateStore

CONFIG_ROOT = Path(__file__).resolve().parents[3] / "resources" / "configs" / "default"


@pytest.fixture
def run(tmp_path: Path):
    """出：``(run_dir, store)``，store 在用例结束时关闭。"""
    run_dir = tmp_path / "tuner-demo"
    (run_dir / "state").mkdir(parents=True)
    (run_dir / "round-1").mkdir(parents=True)
    store = StateStore(run_dir, "tuner-demo")
    store.create_run(model="demo")
    try:
        yield run_dir, store
    finally:
        store.close()


def build_catalog(run_dir, store, role, *, phase=pm.ATTRIBUTION, round_no=1):
    """出：``(工具目录, 通道)``。目录按角色构造，通道绑定到给定位置。"""
    channel = ich.IntentChannel(run_dir, store, phase=phase, round_no=round_no)
    return build_tool_catalog(role, channel=channel), channel


def tool_named(catalog, name):
    """出：目录里名为 ``name`` 的工具；无则 None。"""
    return next((t for t in catalog if t.name == name), None)


def agent_config(agent_name):
    """出：该 agent 配置的解析结果。"""
    return yaml.safe_load(
        (CONFIG_ROOT / "agents" / f"{agent_name}.yml").read_text(encoding="utf-8")
    )


# ------------------------------------------------------- 目录按角色构造


def test_critic_gets_an_empty_catalog(run):
    """critic 的工具目录为空——独立性要求它无工具，由构造保证而非请它自觉。

    目录为空是合法结果，不是构造失败。
    """
    run_dir, store = run
    catalog, _ = build_catalog(run_dir, store, "critic")
    assert catalog == []


def test_loop_roles_get_one_write_path_and_three_read_paths(run):
    """循环内角色拿到一条写路径与三条读路径，不多不少。"""
    run_dir, store = run
    for role in ("analyst", "operator"):
        catalog, _ = build_catalog(run_dir, store, role)
        assert sorted(t.name for t in catalog) == [
            "emit_intent",
            "get_artifact",
            "get_state",
            "why_denied",
        ]


def test_unknown_role_gets_an_empty_catalog(run):
    """角色名不认识时给空目录，而不是给全量——默认最小权限。"""
    run_dir, store = run
    catalog, _ = build_catalog(run_dir, store, "nope")
    assert catalog == []


def test_catalog_matches_what_the_role_declares(run):
    """构造出的工具集合必须与角色描述声明的交集完全一致。

    构造出未声明的、或声明了构造不出的，都说明两处已漂移。
    """
    run_dir, store = run
    for role in ("analyst", "operator", "critic"):
        spec = reg.role_spec(role)
        assert spec is not None
        catalog, _ = build_catalog(run_dir, store, role)
        built = {t.name for t in catalog}
        assert built <= set(spec.tools), f"{role} 构造出了未声明的工具"
        assert built == set(spec.tools) & set(CATALOG_TOOL_NAMES), (
            f"{role} 声明与构造不一致"
        )


# ------------------------------------------------------- 工具行为


@pytest.mark.asyncio
async def test_emit_intent_tool_goes_through_the_gate(run):
    """经工具调用的提案同样过门禁——工具只是通道的外壳。"""
    run_dir, store = run
    catalog, _ = build_catalog(run_dir, store, "analyst")
    answer = await tool_named(catalog, "emit_intent").ainvoke(
        {"intent_type": im.PROPOSE_ACTION, "payload": {"action_name": "bench.perf"}}
    )
    assert answer["accepted"] is False
    assert "coordinator_managed_action" in answer["rules"]


@pytest.mark.asyncio
async def test_emit_intent_tool_ignores_self_reported_phase(run):
    """payload 里自报阶段无效：位置由通道绑定，不由提交内容给定。"""
    run_dir, store = run
    catalog, _ = build_catalog(run_dir, store, "operator", phase=pm.ATTRIBUTION)
    answer = await tool_named(catalog, "emit_intent").ainvoke(
        {
            "intent_type": im.PROPOSE_ACTION,
            "payload": {"action_name": "op.edit", "phase": pm.OPERATOR_TUNING},
            "evidence": ["bound_verdict"],
        }
    )
    assert answer["accepted"] is False
    assert "action_not_in_phase" in answer["rules"]


@pytest.mark.asyncio
async def test_emit_intent_tool_accepts_a_valid_proposal(run):
    """合规提案经工具调用同样被接纳并转成待派发任务。"""
    run_dir, store = run
    catalog, channel = build_catalog(run_dir, store, "analyst")
    answer = await tool_named(catalog, "emit_intent").ainvoke(
        {
            "intent_type": im.PROPOSE_ACTION,
            "payload": {
                "action_name": "attribution.analyze",
                "args": {
                    "scope": "rank0 decode",
                    "candidates": [
                        {"op": "demo_op", "source": "vllm-ascend", "score_pct": 13.3}
                    ],
                    "non_operator": False,
                },
            },
            "evidence": ["profile_manifest"],
        }
    )
    assert answer["accepted"] and answer["kind"] == "attribution.analyze"
    assert len(channel.pending) == 1


@pytest.mark.asyncio
async def test_get_state_tool_returns_the_projection(run):
    """只读工具返回状态投影，与装配提示词同源。"""
    run_dir, store = run
    catalog, _ = build_catalog(run_dir, store, "analyst")
    state = await tool_named(catalog, "get_state").ainvoke({})
    assert state["phase"] == pm.ATTRIBUTION and "missing_facts" in state


@pytest.mark.asyncio
async def test_get_artifact_tool_keeps_the_path_sandbox(run):
    """读取工具的路径沙箱与门禁同源。

    读取若能逃出 run 目录，"agent 无副作用"就只剩写入一侧成立了。
    """
    run_dir, store = run
    catalog, _ = build_catalog(run_dir, store, "analyst")
    answer = await tool_named(catalog, "get_artifact").ainvoke(
        {"path": "../../etc/passwd"}
    )
    assert answer["ok"] is False


@pytest.mark.asyncio
async def test_why_denied_tool_reads_back_the_denials(run):
    """被拒历史可经工具取回，供自纠。"""
    run_dir, store = run
    catalog, _ = build_catalog(run_dir, store, "analyst")
    await tool_named(catalog, "emit_intent").ainvoke(
        {"intent_type": im.PROPOSE_ACTION, "payload": {"action_name": "bench.perf"}}
    )
    answer = await tool_named(catalog, "why_denied").ainvoke({})
    assert answer["denials"] and answer["denials"][-1]["hint"]


def test_emit_intent_description_spells_out_the_contract(run):
    """工具说明里就地展开契约。

    agent 读 ``get_tool`` 拿到的说明与它收到的提示词同源，故两者不会分叉。
    """
    run_dir, store = run
    catalog, _ = build_catalog(run_dir, store, "analyst")
    description = tool_named(catalog, "emit_intent").description
    assert "唯一的写入路径" in description
    assert "action_name" in description
    assert "自报" in description  # 明说自报阶段无效
    for name in im.INTENT_TYPES:
        assert name in description


# --------------------------------- 调起的前置条件（真实调用本机验不了）


def test_every_handoff_role_has_an_agent_config():
    """每个承接交接阶段的角色都要有 agent 配置名。

    缺一个的话，那个阶段开了自动调起也起不来——而那时才发现就太晚了。
    """
    for phase in handlers.HANDOFF_PHASES:
        role = reg.role_for_phase(phase)
        assert role in ROLE_AGENT_NAMES, f"{phase} 的角色 {role} 没有配置名"


def test_role_agent_config_files_exist():
    """配置文件必须真实存在，否则建图时才报错。"""
    for role, agent_name in ROLE_AGENT_NAMES.items():
        path = CONFIG_ROOT / "agents" / f"{agent_name}.yml"
        assert path.is_file(), f"{role} 的配置 {agent_name}.yml 不存在"


def test_role_configs_point_at_their_own_role_prompt():
    """配置的 prompt 必须指向该角色自己的说明文件。

    指错了会让 analyst 读到 operator 的纪律，而那不会报错。
    """
    for role, agent_name in ROLE_AGENT_NAMES.items():
        spec = reg.role_spec(role)
        assert spec is not None
        sources = list(agent_config(agent_name).get("prompt") or [])
        assert spec.prompt_sources[0] in sources, f"{agent_name} 未指向该角色的说明"


def test_role_configs_expose_run_tool():
    """配置必须放行 ``run_tool``——它是按次注入工具目录的唯一入口。

    不放行的话 ``emit_intent`` 虽在目录里却调不到，而表现是"agent 什么都没提"，
    与"它不想提"无从区分。
    """
    for agent_name in ROLE_AGENT_NAMES.values():
        patterns = list(
            (agent_config(agent_name).get("tools") or {}).get("patterns") or []
        )
        assert any(
            p in ("impl:deepagents:*", "impl:deepagents:run_tool") for p in patterns
        ), f"{agent_name} 没放行 run_tool：{patterns}"


def test_role_configs_are_not_user_selectable():
    """循环内角色不作为用户可选的顶层 agent（``default: false``）。"""
    for agent_name in ROLE_AGENT_NAMES.values():
        assert agent_config(agent_name).get("default") is False


def test_analyst_config_does_not_grant_write_tools():
    """归因是只读工作：不开 ``impl:deepagents:*``，免得拿到文件写入与 shell。

    operator 需要写 worktree 与编译，故它开全量——写入范围由租约约束而非工具面。
    """
    patterns = list(
        (agent_config("TunerAnalyst").get("tools") or {}).get("patterns") or []
    )
    assert "impl:deepagents:*" not in patterns
    assert "impl:deepagents:run_tool" in patterns


# ------------------------------- runner 的绑定路径（经假后端真跑一遍）


@pytest.mark.asyncio
async def test_runner_binding_path_works_against_the_fake_backend(run, monkeypatch):
    """经 ``MSAGENT_FAKE_BACKEND`` 真跑一遍绑定路径。

    这条用例把 4b 的未验证面缩到只剩"真实 LLM 会不会照提示词调工具"：建图的调用
    形态、``AgentContext`` 的字段齐备性、``ainvoke`` 的入参与返回结构，都由它覆盖。
    没有它，这几处只能靠读代码推断——而推断错了要等真机才发现。
    """
    from msagent.tuner_orchestrator.agents.runner import run_agent

    monkeypatch.setenv("MSAGENT_FAKE_BACKEND", "1")
    run_dir, store = run
    channel = ich.IntentChannel(run_dir, store, phase=pm.ATTRIBUTION, round_no=1)
    request = reg.AgentRequest(
        role="analyst",
        phase=pm.ATTRIBUTION,
        round_no=1,
        prompt="（用例提示词）",
        run_dir=run_dir,
        channel=channel,
        reader=channel.reader,
    )
    outcome = await run_agent(request, working_dir=run_dir.parent)
    assert outcome.ok, outcome.error
    assert outcome.turns >= 1


@pytest.mark.asyncio
async def test_runner_rejects_a_role_without_a_config(run):
    """没有配置名的角色直接返回失败，不去建图。"""
    from msagent.tuner_orchestrator.agents.runner import run_agent

    run_dir, store = run
    channel = ich.IntentChannel(run_dir, store, phase=pm.ATTRIBUTION, round_no=1)
    request = reg.AgentRequest(
        role="critic",  # 审查是同步调用，不经 runner 调起
        phase=pm.ATTRIBUTION,
        round_no=1,
        prompt="x",
        run_dir=run_dir,
        channel=channel,
        reader=channel.reader,
    )
    outcome = await run_agent(request, working_dir=run_dir.parent)
    assert outcome.ok is False and "没有对应的 agent 配置" in outcome.error


def test_build_runner_never_raises(run):
    """``build_runner`` 产出的可调用对象在任何情况下都不抛——协调器靠这条不崩。"""
    from msagent.tuner_orchestrator.agents.runner import build_runner

    run_dir, store = run
    channel = ich.IntentChannel(run_dir, store, phase=pm.ATTRIBUTION, round_no=1)
    runner = build_runner(working_dir=run_dir.parent)
    # 角色名不存在 + 通道正常：应返回 ok=False 而非抛
    outcome = runner(
        reg.AgentRequest(
            role="nope",
            phase=pm.ATTRIBUTION,
            round_no=1,
            prompt="x",
            run_dir=run_dir,
            channel=channel,
            reader=channel.reader,
        )
    )
    assert outcome.ok is False and outcome.error


def test_intent_counts_come_from_the_event_stream(run):
    """提交计数取自事件流，不取 agent 自述——它说提了几条不作数。"""
    from msagent.tuner_orchestrator.agents import runner as rn

    run_dir, store = run
    channel = ich.IntentChannel(run_dir, store, phase=pm.ATTRIBUTION, round_no=1)
    before = rn._channel_counts(channel)  # noqa: SLF001
    channel.emit(im.PROPOSE_ACTION, {"action_name": "bench.perf"})
    channel.emit(
        im.PROPOSE_ACTION,
        {
            "action_name": "attribution.analyze",
            "args": {
                "scope": "rank0 decode",
                "candidates": [
                    {"op": "demo_op", "source": "vllm-ascend", "score_pct": 13.3}
                ],
                "non_operator": False,
            },
        },
        ["profile_manifest"],
    )
    delta = rn._delta(before, rn._channel_counts(channel))  # noqa: SLF001
    assert delta == {"intents": 2, "accepted": 1, "denied": 1}


# ------------------------- 工具可达性：经 msagent 真实的 run_tool 这条路
#
# 这一组是真机那次空转换来的。原本这里只验了"目录按角色构造对不对"，而 agent 实际
# 拿到工具走的是另一条路：它调 `get_tool`/`run_tool`，那两个入口按名字在自己读的那份
# 目录里找。目录构造得再对，只要没进那份目录，agent 就一个都调不到——真机表现是
# `get_tool('emit_intent')` 返回 not found 外加一份 24 个工具的清单（MCP 全在、控制面
# 四个全不在），40 步全耗在反复重试上，一条 intent 都没提。
#
# 故这几条用例一律经 `msagent.tools.catalog.tools` 的真实入口断言，不手搭查找逻辑：
# 手搭等于再造一个不保真的夹具，而那正是上次漏掉的东西。


@pytest.mark.asyncio
async def test_control_plane_tools_are_reachable_through_the_real_run_tool(run):
    """绑定后，``get_tool`` 找得到 ``emit_intent``，``run_tool`` 调得通。

    **这是真机断掉的那一跳。** 断言经真实入口，且 ``runtime`` 传 None——真机就是
    None（注入要求形参标注 ``ToolRuntime``，而那三个入口写的是 ``Any = None``）。
    """
    import json as _json

    from msagent.tools.catalog.tools import get_tool, run_tool
    from msagent.tuner_orchestrator.agents import runner as rn

    run_dir, store = run
    catalog, channel = build_catalog(run_dir, store, "analyst")

    with rn._catalog_binding(catalog):  # noqa: SLF001
        schema = _json.loads(
            await get_tool.ainvoke({"tool_name": "emit_intent", "runtime": None})
        )
        assert schema.get("name") == "emit_intent", schema
        answer = await run_tool.ainvoke(
            {
                "tool_name": "emit_intent",
                "tool_args": {
                    "intent_type": im.PROPOSE_ACTION,
                    "payload": {
                        "action_name": "attribution.analyze",
                        "args": {
                            "scope": "rank0 decode",
                            "candidates": [
                                {
                                    "op": "demo_op",
                                    "source": "vllm-ascend",
                                    "score_pct": 13.3,
                                }
                            ],
                            "non_operator": False,
                        },
                    },
                    "evidence": ["profile_manifest"],
                },
                "runtime": None,
            }
        )
    assert answer["accepted"] and answer["kind"] == "attribution.analyze"
    assert len(channel.pending) == 1


@pytest.mark.asyncio
async def test_unbound_control_plane_tools_are_not_reachable(run):
    """不绑定时 ``get_tool`` 找不到——这条钉住上面那条不是恒真。

    没有它，第一条用例在"绑定其实没生效"时也会通过（若目录恰好从别处可达）。
    """
    import json as _json

    from msagent.tools.catalog.tools import get_tool

    answer = _json.loads(
        await get_tool.ainvoke({"tool_name": "emit_intent", "runtime": None})
    )
    assert "not found" in answer.get("error", ""), answer


@pytest.mark.asyncio
async def test_binding_keeps_the_existing_catalog_reachable(run):
    """绑定是并入而非替换：MCP 与内置工具仍须可达。

    analyst 做归因要用 msprof 那组 MCP 工具，抹掉它们会让它干不了活——而表现不是
    报错，是它绕路去猜。
    """
    from msagent.cli.bootstrap.initializer import initializer
    from msagent.tools.catalog.tools import fetch_tools
    from msagent.tuner_orchestrator.agents import runner as rn

    run_dir, store = run
    catalog, _ = build_catalog(run_dir, store, "analyst")
    sentinel = tool_named(catalog, "get_state")  # 借个真工具冒充既有目录项
    sentinel.name = "msprof-mcp_pretend"

    before = list(initializer.cached_tools_in_catalog)
    initializer.cached_tools_in_catalog = [sentinel]
    try:
        with rn._catalog_binding(catalog):  # noqa: SLF001
            names = (
                await fetch_tools.ainvoke({"pattern": ".*", "runtime": None})
            ).splitlines()
        assert "msprof-mcp_pretend" in names
        assert "emit_intent" in names
    finally:
        initializer.cached_tools_in_catalog = before


def test_binding_is_restored_even_when_the_invocation_raises(run):
    """绑定在异常路径上也要还原。

    ``initializer`` 是进程级单例：不还原会让下一次调起继续看到上一次的通道，而那条
    通道绑的是上一个阶段与轮号——提交会落到错误的位置上，且不会报错。
    """
    from msagent.cli.bootstrap.initializer import initializer
    from msagent.tuner_orchestrator.agents import runner as rn

    run_dir, store = run
    catalog, _ = build_catalog(run_dir, store, "analyst")
    before = list(initializer.cached_tools_in_catalog)
    with pytest.raises(RuntimeError):
        with rn._catalog_binding(catalog):  # noqa: SLF001
            assert len(initializer.cached_tools_in_catalog) == len(before) + len(
                catalog
            )
            raise RuntimeError("boom")
    assert initializer.cached_tools_in_catalog == before


def test_control_plane_tool_shadows_a_same_named_one(run):
    """同名时以控制面的为准——写入路径不该被同名工具遮蔽。"""
    from msagent.cli.bootstrap.initializer import initializer
    from msagent.tuner_orchestrator.agents import runner as rn

    run_dir, store = run
    catalog, _ = build_catalog(run_dir, store, "analyst")
    impostor = tool_named(build_catalog(run_dir, store, "operator")[0], "get_state")
    impostor.name = "emit_intent"

    before = list(initializer.cached_tools_in_catalog)
    initializer.cached_tools_in_catalog = [impostor]
    try:
        with rn._catalog_binding(catalog):  # noqa: SLF001
            bound = [
                t
                for t in initializer.cached_tools_in_catalog
                if getattr(t, "name", "") == "emit_intent"
            ]
            assert len(bound) == 1
            assert bound[0] is tool_named(catalog, "emit_intent")
    finally:
        initializer.cached_tools_in_catalog = before


def test_emit_intent_schema_hides_internal_params(run):
    """模型看到的参数表只有契约字段，没有内部形参。

    ``run_tool`` 会多传一个 ``runtime``；显式 schema 让它在校验时被滤掉，同时模型
    读 ``get_tool`` 不会看到一个它填不出来的参数（它会尝试填，然后失败）。
    """
    run_dir, store = run
    catalog, _ = build_catalog(run_dir, store, "analyst")
    props = tool_named(catalog, "emit_intent").tool_call_schema.model_json_schema()[
        "properties"
    ]
    assert sorted(props) == ["evidence", "intent_type", "payload"]


@pytest.mark.asyncio
async def test_run_tool_passing_runtime_does_not_break_the_tools(run):
    """``run_tool`` 多传 ``runtime`` 时每个控制面工具都照常工作。

    逐个过一遍而不是只过 ``emit_intent``：schema 写错的是哪个工具，表现都一样
    （agent 调一次失败一次），而只验一个查不出另外三个。
    """
    from msagent.tools.catalog.tools import run_tool
    from msagent.tuner_orchestrator.agents import runner as rn

    run_dir, store = run
    catalog, _ = build_catalog(run_dir, store, "analyst")
    args = {
        "get_state": {},
        "get_artifact": {"path": "round-1/nope.json"},
        "why_denied": {},
    }
    with rn._catalog_binding(catalog):  # noqa: SLF001
        for name, tool_args in args.items():
            answer = await run_tool.ainvoke(
                {"tool_name": name, "tool_args": tool_args, "runtime": None}
            )
            assert isinstance(answer, dict), f"{name} 返回了 {answer!r}"
            assert "error" not in answer or "not found" not in str(answer["error"]), (
                f"{name} 没进目录"
            )


@pytest.mark.asyncio
async def test_failed_invocation_reports_unknown_turns(run, monkeypatch):
    """异常退出时 ``turns`` 留空而非记 0。

    真机第一次就撞上了这个歧义：40 步图执行后撞递归上限，报成 ``turns: 0``，读的人
    无法区分"一步没跑"与"跑满上限被截断"。两者的处置完全不同——前者查装配，后者查
    提示词与工具可达性。
    """
    from msagent.tuner_orchestrator.agents import runner as rn

    run_dir, store = run
    channel = ich.IntentChannel(run_dir, store, phase=pm.ATTRIBUTION, round_no=1)

    class _Boom:
        async def ainvoke(self, *args, **kwargs):
            raise RuntimeError("Recursion limit of 40 reached")

    async def _fake_graph(agent_name, working_dir):
        async def _cleanup() -> None:
            return None

        return _Boom(), _cleanup

    monkeypatch.setattr(rn, "_create_graph", _fake_graph)
    request = reg.AgentRequest(
        role="analyst",
        phase=pm.ATTRIBUTION,
        round_no=1,
        prompt="x",
        run_dir=run_dir,
        channel=channel,
        reader=channel.reader,
    )
    outcome = await rn.run_agent(request, working_dir=run_dir.parent)
    assert outcome.ok is False
    assert outcome.turns is None, "异常路径上不该报一个测不到的步数"
    assert "Recursion limit" in outcome.error


# ------------------------- 会话标识：每次调起都是新会话


@pytest.mark.asyncio
async def test_each_invocation_gets_a_fresh_thread(run, monkeypatch):
    """同一阶段同一轮的两次调起必须用不同的会话标识。

    真机验出的后果：标识只按 phase/round 取时，三次调起共用一个 checkpoint 线程，
    第三次恢复的是第二次的历史——而那段历史里全是"工具不存在"的既有事实。于是修好
    之后在原地复验，拿到的仍是失败的表象，**且看起来像"修了还是不行"**。

    不复用会话也与本设计一致：事实一律从状态投影拉取、被拒原因从事件流拉取，两者都
    不依赖对话记忆，故跨调起的历史只带来污染与 token 开销。
    """
    from msagent.tuner_orchestrator.agents import runner as rn

    run_dir, store = run
    channel = ich.IntentChannel(run_dir, store, phase=pm.ATTRIBUTION, round_no=1)
    seen: list[str] = []

    class _Graph:
        async def ainvoke(self, payload, config, context=None):
            seen.append(config["configurable"]["thread_id"])
            return {"messages": []}

    async def _fake_graph(agent_name, working_dir):
        async def _cleanup() -> None:
            return None

        return _Graph(), _cleanup

    monkeypatch.setattr(rn, "_create_graph", _fake_graph)
    for attempt in (1, 2, 3):
        await rn.run_agent(
            reg.AgentRequest(
                role="analyst",
                phase=pm.ATTRIBUTION,
                round_no=1,
                prompt="x",
                run_dir=run_dir,
                channel=channel,
                reader=channel.reader,
                attempt=attempt,
            ),
            working_dir=run_dir.parent,
        )
    assert len(set(seen)) == 3, f"同一位置的三次调起共用了会话：{seen}"


def test_coordinator_passes_the_invocation_ordinal():
    """协调器必须把调起序号传下去——否则上面那条在真实链路上不成立。

    这是"可达性"那类检查：构造正确不等于被正确调用，而两者都错时表现一样。
    """
    import inspect

    from msagent.tuner_orchestrator import coordinator as co

    source = inspect.getsource(co.Coordinator._invoke_agent)  # noqa: SLF001
    assert "attempt=" in source, "协调器没有把调起序号传给 AgentRequest"


# ------------------------- 计数口径（真机验出的不吻合）


def test_denied_is_counted_from_denial_events(run):
    """被拒数从 ``policy_denial`` 事件数，不用"提交 - 接纳"算。

    真机一次调起 5 条 intent（3 条 REQUEST + 2 条提案，1 条提案被接纳），原实现报
    ``denied: 4``，而事件流里只有 1 条 ``policy_denial``——``REQUEST`` 是只读取事实的
    正常路径，本就没有"接纳/拒绝"之分，被全算成了拒绝。测试会话核出了这处不吻合。

    这是我自己立的规矩（"从事件流数，不信自述"）在同一个函数里破了一半：提交与接纳
    从事件数，被拒却是算出来的。
    """
    from msagent.tuner_orchestrator.agents import runner as rn

    run_dir, store = run
    channel = ich.IntentChannel(run_dir, store, phase=pm.ATTRIBUTION, round_no=1)
    before = rn._channel_counts(channel)  # noqa: SLF001
    channel.emit(im.REQUEST, {"kind": "artifact", "path": "round-1/hotspots.json"})
    channel.emit(im.REQUEST, {"kind": "state"})
    channel.emit(
        im.PROPOSE_ACTION,
        {
            "action_name": "attribution.analyze",
            "args": {
                "scope": "rank0 decode",
                "candidates": [
                    {"op": "demo_op", "source": "vllm-ascend", "score_pct": 13.3}
                ],
                "non_operator": False,
            },
        },
    )  # 证据不齐
    channel.emit(
        im.PROPOSE_ACTION,
        {
            "action_name": "attribution.analyze",
            "args": {
                "scope": "rank0 decode",
                "candidates": [
                    {"op": "demo_op", "source": "vllm-ascend", "score_pct": 13.3}
                ],
                "non_operator": False,
            },
        },
        ["profile_manifest"],
    )
    delta = rn._delta(before, rn._channel_counts(channel))  # noqa: SLF001
    assert delta["intents"] == 4
    assert delta["accepted"] == 1
    assert delta["denied"] == 1, "REQUEST 被算成了拒绝"


def test_one_intent_breaking_two_rules_counts_once(run):
    """一条提案撞两条规则只算一次被拒。

    门禁逐条规则各写一条事件（规则名是审计的分组键），故按事件条数算会多报。
    """
    from msagent.tuner_orchestrator.agents import runner as rn

    run_dir, store = run
    channel = ich.IntentChannel(run_dir, store, phase=pm.ATTRIBUTION, round_no=1)
    before = rn._channel_counts(channel)  # noqa: SLF001
    # 绝对路径 + 词表外的产物类型：两条规则，一条提交
    answer = channel.emit(
        im.SUBMIT_RESULT, {"artifact_type": "nope", "path": "/abs/x.json"}
    )
    assert len(answer["rules"]) >= 2, answer
    delta = rn._delta(before, rn._channel_counts(channel))  # noqa: SLF001
    assert delta["denied"] == 1


# ------------------------- 单次调起的步数上限


def test_roles_declare_their_own_turn_budget():
    """步数上限按角色声明，而不是一个全局常数。

    真机验出 40 对归因不够：agent 节奏正常（取事实 → 提案被拒 → 读 hint 改对 →
    再取事实），但 40 步耗尽时还没走到写产物那一步。一次归因要读 manifest、读
    profiling 交付件、排占比、定候选、再落盘，而每次工具调用占两步。
    """
    for role in ("analyst", "operator"):
        spec = reg.role_spec(role)
        assert spec is not None
        assert spec.max_turns >= 100, f"{role} 的步数上限偏小：{spec.max_turns}"


def test_coordinator_passes_the_role_turn_budget(tmp_path, monkeypatch):
    """协调器把角色声明的上限传进调起，且 run 级参数能覆盖它。

    与"调起序号是否真的传下去"同一类检查：声明正确不等于被正确使用。
    """
    from msagent.tuner_orchestrator.coordinator import Coordinator
    from msagent.tuner_orchestrator.executors.base import ExecutorDeps

    run_dir = tmp_path / "tuner-demo"
    (run_dir / "state").mkdir(parents=True)
    (run_dir / "round-1").mkdir(parents=True)
    store = StateStore(run_dir, "tuner-demo")
    store.create_run(model="demo")
    store.close()

    seen: list[int] = []

    def fake_runner(request):
        seen.append(request.max_turns)
        return reg.AgentOutcome(ok=True, turns=1)

    def make(params):
        return Coordinator(
            run_dir,
            "tuner-demo",
            params=params,
            deps=ExecutorDeps(run_dir=run_dir, http_post=lambda url, timeout: 200),
        )

    base = {
        "intent": {"mode": "full_loop"},
        "auto_agent": True,
        "agent_runner": fake_runner,
    }
    coordinator = make(base)
    try:
        coordinator._invoke_agent(_outcome(), pm.ATTRIBUTION, 1)  # noqa: SLF001
    finally:
        coordinator.close()
    assert seen and seen[0] == reg.role_spec("analyst").max_turns

    coordinator = make({**base, "agent_max_turns": 7})
    try:
        coordinator._invoke_agent(_outcome(), pm.ATTRIBUTION, 1)  # noqa: SLF001
    finally:
        coordinator.close()
    assert seen[-1] == 7, "run 级覆盖没生效"


def _outcome():
    """出：一个空的 tick 结果（``_invoke_agent`` 要往里写说明）。"""
    from msagent.tuner_orchestrator.coordinator import TickOutcome

    return TickOutcome(phase=pm.ATTRIBUTION, round_no=1)


# ------------------------- 配置文件的可解析性（真机回归换来的）


def config_names(subdir: str) -> set[str]:
    """出：``resources/configs/default/<subdir>/`` 下可被按名引用的配置名。

    解析规则与批量加载器一致：文件名即名字（``memory.yml`` → ``memory``）。
    """
    return {p.stem for p in (CONFIG_ROOT / subdir).glob("*.yml")}


def test_every_agent_config_references_resolvable_names():
    """每份 agent 配置里按名引用的 llm / checkpointer / subagent 都必须解析得出。

    **真机回归换来的。** 我给 TunerCritic 写了 ``checkpointer: none``（本意是"不要
    会话历史"），而可解析的名字只有 ``memory`` / ``sqlite``。后果不是"critic 用不了"
    ——**批量加载器一次校验整个目录，于是一份坏配置让目录里每个 agent 都建不了图**：
    真机上 analyst 的调起直接报 ``Checkpointer 'none' not found``，一条 intent 都没提，
    而本该在那次验到的 args 校验又没验到。

    这条正是"有没有一条断言会因为这个改动失效而变红"该拦住的：此前没有任何用例走到
    配置解析这一步（真实解析要起网关，故被整体桩掉）。本用例只核**名字解析得出**，
    不建图、不连网关——足以拦住这一类，而且零成本。
    """
    available = {
        "llm": config_names("llms") | {"default"},
        "checkpointer": config_names("checkpointers"),
        "subagents": config_names("subagents"),
    }
    problems: list[str] = []
    for path in sorted((CONFIG_ROOT / "agents").glob("*.yml")):
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        for key in ("llm", "checkpointer"):
            value = data.get(key)
            if isinstance(value, str) and value not in available[key]:
                problems.append(
                    f"{path.name}: {key}={value!r} 解析不出"
                    f"（可用：{sorted(available[key])}）"
                )
        for name in data.get("subagents") or []:
            if isinstance(name, str) and name not in available["subagents"]:
                problems.append(f"{path.name}: subagent {name!r} 解析不出")
    assert not problems, "\n".join(problems)


def test_tuner_roles_do_not_persist_sessions_across_invocations():
    """循环内角色不得把会话落盘到跨调起共用的位置。

    critic 用 ``memory``：审查是一次性判断，落盘会让它看到上一轮的推理，而那恰好
    破坏独立性。analyst/operator 用 ``sqlite`` 没问题——它们的会话隔离靠**标识带
    调起序号**（真机验过 `ATTRIBUTION-r1-a1` 与旧的被污染会话并存且互不可见）。
    """
    assert agent_config("TunerCritic")["checkpointer"] == "memory"
    for name in ("TunerAnalyst", "TunerOperator"):
        assert agent_config(name)["checkpointer"] in {"memory", "sqlite"}


def test_agent_context_working_dir_is_the_run_dir(tmp_path):
    """AgentContext 的工作目录必须是 run 目录，不是配置解析根。

    两个旋钮曾是同一个值而服务不同角色：解析根（run 目录父目录）是 e2e_config.yaml
    与 .msagent 所在处、建图从那里解析配置；run 目录才是 agent 的工作目录——提示词
    明确说"你上次的文件仍在 run 目录（就是你的工作目录）"。共用一个值时后者是假的：
    agent 的 shell cwd 落在 runs 根上。真机上一次调起把三步全花在从 / 开始找目录上。
    """
    from pathlib import Path

    from msagent.tuner_orchestrator.agents import registry as reg
    from msagent.tuner_orchestrator.agents.runner import _build_context

    request = reg.AgentRequest(
        role="operator",
        phase="OPERATOR_TUNING",
        round_no=1,
        prompt="",
        run_dir=tmp_path / "runs" / "tuner-demo",
        channel=None,
        reader=None,
    )
    context = _build_context(request, tmp_path / "runs", catalog=[])
    assert Path(context.working_dir) == (tmp_path / "runs" / "tuner-demo").resolve()
