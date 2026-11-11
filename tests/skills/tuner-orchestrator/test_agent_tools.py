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


def build_catalog(
    run_dir, store, role, *, phase=pm.ATTRIBUTION, round_no=1, tester=None,
    bound=None, caller=None, lab=None, search=None
):
    """出：``(工具目录, 通道)``。目录按角色构造，通道绑定到给定位置。"""
    channel = ich.IntentChannel(run_dir, store, phase=phase, round_no=round_no)
    return (
        build_tool_catalog(
            role, channel=channel, tester=tester, bound=bound, caller=caller,
            lab=lab, search=search
        ),
        channel,
    )


def tool_named(catalog, name):
    """出：目录里名为 ``name`` 的工具；无则 None。"""
    return next((t for t in catalog if t.name == name), None)


def agent_config(agent_name):
    """出：该 agent 配置的解析结果。"""
    return yaml.safe_load(
        (CONFIG_ROOT / "agents" / f"{agent_name}.yml").read_text(encoding="utf-8")
    )


class _StubTester:
    """假触发通道：记收到的 kind、按预设应答。

    本文件验的是接线（工具是否在目录、调用是否透传），测量本身的四道门与
    派发链在 ``test_run_test.py`` 验——那里的 Dispatcher 与产物登记都是真的。
    """

    def __init__(self, answer=None):
        self.calls: list[str] = []
        self.answer = answer

    def __call__(self, kind: str):
        self.calls.append(kind)
        return self.answer if self.answer is not None else {
            "ok": True,
            "status": "succeeded",
            "kind": kind,
            "task_id": "t1",
            "artifacts": ["round-1/tuning/demo_op/rounds/2/accuracy.json"],
            "error": None,
            "hint": "（用例预设）",
            "used": 1,
            "budget": 12,
        }


class _StubBound:
    """假 bound 工具通道（⑥a）：记收到的调用、按方法名应答。

    接线在本文件验，四道门与派发链在 bound_tools 通道那一侧验
    （``test_run_test.py`` 同款分工）。
    """

    def __init__(self, answer=None):
        self.calls: list[tuple[str, tuple, dict]] = []
        self.answer = answer

    def _record(self, name: str, args: tuple, kwargs: dict):
        self.calls.append((name, args, kwargs))
        if self.answer is not None:
            return self.answer
        return {
            "ok": True,
            "status": "succeeded",
            "tool": name,
            "task_id": "t1",
            "artifacts": ["round-1/tuning/demo_op/bound_report.json"],
            "error": None,
            "hint": "（用例预设）",
            "used": 1,
            "budget": 3,
        }

    def analyze(self):
        return self._record("analyze", (), {})

    def verdict(self, bound, evidence, confidence, counter_evidence=None):
        return self._record(
            "verdict",
            (bound, evidence, confidence),
            {"counter_evidence": counter_evidence},
        )


class _StubCaller:
    """假调用方反查通道（⑥d）：记收到的搜索词、按预设应答。

    分工同上——接线在本文件验，三门与派发链在 ``test_caller_tools.py`` 验。
    """

    def __init__(self, answer=None):
        self.calls: list[str | None] = []
        self.answer = answer

    def scan(self, term=None):
        self.calls.append(term)
        return self.answer if self.answer is not None else {
            "ok": True,
            "status": "succeeded",
            "tool": "caller_scan",
            "task_id": "t1",
            "artifacts": ["round-1/tuning/demo_op/caller_scan_ab12cd34.json"],
            "error": None,
            "hint": "（用例预设）",
            "used": 1,
            "budget": 3,
        }


class _StubLab:
    """假分析实验沙箱（analyst 放宽刀）：记收到的调用、按预设应答。

    分工同上——接线在本文件验，契约校验/预算/幂等与守护在
    ``test_lab_tools.py`` 验（那里的 Dispatcher 与执行器都是真的）。
    """

    def __init__(self, answer=None):
        self.calls: list[tuple[dict, str, int | None]] = []
        self.answer = answer

    def run(self, files, entry, timeout_sec=None):
        self.calls.append((dict(files), entry, timeout_sec))
        return self.answer if self.answer is not None else {
            "ok": True,
            "status": "succeeded",
            "tool": "analysis_run",
            "task_id": "t1",
            "artifacts": ["analysis-lab/t1/lab_result.json"],
            "error": None,
            "hint": "（用例预设）",
            "used": 1,
            "budget": 20,
            "exit_code": 0,
            "timed_out": False,
            "duration_sec": 0.1,
            "stdout_tail": "（用例预设）",
            "stderr_tail": "",
        }


class _StubSearch:
    """假只读源码检索通道（刀B S1-9）：记收到的调用、按预设应答。

    分工同上——接线在本文件验，阶段/契约/预算三门与派发链在
    ``test_code_search_tools.py`` 验（那里的 Dispatcher 与执行器都是真的）。
    """

    def __init__(self, answer=None):
        self.calls: list[tuple[str, str | None]] = []
        self.answer = answer

    def search(self, pattern, path_glob=None):
        self.calls.append((pattern, path_glob))
        return self.answer if self.answer is not None else {
            "ok": True,
            "status": "succeeded",
            "tool": "code_search",
            "task_id": "t1",
            "artifacts": ["code-search/t1.json"],
            "error": None,
            "hint": "（用例预设）",
            "used": 1,
            "budget": 12,
        }


# ------------------------------------------------------- 目录按角色构造


def test_critic_gets_an_empty_catalog(run):
    """critic 的工具目录为空——独立性要求它无工具，由构造保证而非请它自觉。

    目录为空是合法结果，不是构造失败。
    """
    run_dir, store = run
    catalog, _ = build_catalog(run_dir, store, "critic")
    assert catalog == []


# ------------------------------------------------------- 审查结论的解析锚


def test_verdict_pattern_accepts_all_four_values():
    """解析锚认全四值词表——redirect 从这里到达 op_machine 的回炉分支。

    真机 1.95 round 2：词表五处手抄四处缺 redirect（schema 三值、runner 三值、
    handoff 三值、critic.md 三值，唯 executors 四值），op_machine 的 redirect
    分支（回炉补证不烧候选）在全链产不出这个词，「补齐后重审」机制上不可达，
    +8.299% 唯一过线真收益被终审烧掉。现在 schema 是唯一源，runner 与执行器
    都从它取。
    """
    from msagent.tuner_orchestrator.agents import runner
    from msagent.tuner_orchestrator.executors import operator as op_exec
    from msagent.tuner_orchestrator.state.schema import CRITIC_VERDICT_VALUES

    # 锚、词表、schema 三者同源（词表直接 import schema 的常量）
    assert runner.CRITIC_VERDICTS == CRITIC_VERDICT_VALUES
    assert op_exec.CRITIC_VERDICTS == CRITIC_VERDICT_VALUES
    assert sorted(CRITIC_VERDICT_VALUES) == [
        "advise",
        "approve",
        "redirect",
        "reject",
    ]
    for verdict in CRITIC_VERDICT_VALUES:
        parsed = runner._parse_verdict(
            f"正文可以说为什么不是 reject。\nVERDICT: {verdict}\nREASON: 因为。"
        )
        assert parsed["verdict"] == verdict, f"verdict={verdict}"
        assert parsed["rationale"] == "因为。"


def test_verdict_pattern_still_rejects_prose():
    """散文无 VERDICT 行仍按 reject——拿不到结论默认不合入。"""
    from msagent.tuner_orchestrator.agents import runner

    parsed = runner._parse_verdict("我觉得这个改动还行，可以合入。")
    assert parsed["verdict"] == "reject"
    assert "未按约定格式" in parsed["rationale"]


def test_loop_roles_get_one_write_path_and_three_read_paths(run):
    """循环内角色拿到一条写路径与三条读路径；触发类通道按角色各自挂。

    run_test / bound 工具 / caller_scan 是同一类通道（触发，不是写入）：
    只有 operator 的目录里多这三个；analysis_run（分析实验沙箱）只有 analyst
    的目录里多这一个——执行权全在代码侧。
    """
    run_dir, store = run
    catalog, _ = build_catalog(run_dir, store, "analyst")
    assert sorted(t.name for t in catalog) == [
        "emit_intent",
        "get_artifact",
        "get_state",
        "why_denied",
    ]
    catalog, _ = build_catalog(run_dir, store, "analyst", lab=_StubLab())
    assert sorted(t.name for t in catalog) == [
        "analysis_run",
        "emit_intent",
        "get_artifact",
        "get_state",
        "why_denied",
    ]
    catalog, _ = build_catalog(
        run_dir, store,
        "operator",
        tester=_StubTester(),
        bound=_StubBound(),
        caller=_StubCaller(),
        lab=_StubLab(),
    )
    assert sorted(t.name for t in catalog) == [
        "bound_analyze",
        "bound_verdict",
        "caller_scan",
        "emit_intent",
        "get_artifact",
        "get_state",
        "run_test",
        "why_denied",
    ]


def test_unknown_role_gets_an_empty_catalog(run):
    """角色名不认识时给空目录，而不是给全量——默认最小权限。"""
    run_dir, store = run
    catalog, _ = build_catalog(run_dir, store, "nope")
    assert catalog == []


def test_catalog_matches_what_the_role_declares(run):
    """构造出的工具集合必须与角色描述声明的交集完全一致。

    构造出未声明的、或声明了构造不出的，都说明两处已漂移。tester / bound /
    caller / lab / search 传桩：声明了触发工具的角色在绑定齐备时应构造出它们
    ——契约按"绑定齐"的那一侧验，缺绑定的一侧由下面专门的用例钉住。
    S1 的 code_search 无角色声明（dormant），全桩绑定下也不出现——恰是要验的
    那一侧。
    """
    run_dir, store = run
    for role in ("analyst", "operator", "critic"):
        spec = reg.role_spec(role)
        assert spec is not None
        catalog, _ = build_catalog(
            run_dir, store,
            role,
            tester=_StubTester(),
            bound=_StubBound(),
            caller=_StubCaller(),
            lab=_StubLab(),
            search=_StubSearch(),
        )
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
                    "rationale": "瓶颈在算子面，demo 候选占首",
                    "expected_leverage_pct": 5.0,
                    "facts": ["op_shape_topn.csv 排行"],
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


@pytest.mark.asyncio
async def test_why_denied_also_answers_task_layer_rejections(run):
    """task 层拒收也在被拒历史里——只答 policy 层是查询面盲区（#56）。

    serial 26 实锤：op.edit 的指纹校验在会话结束后的派发层才跑，拒收落在任务表
    而非 policy_denial 事件。会话查本口得「无新拒绝」，据此误诊「上一笔已接纳、
    库重建丢了它」，零 run_test 原样重提再吃同一个拒。task 层行带
    ``source: "task"``、拒绝文本就在行里，``action_name`` 过滤对两层同样生效。
    """
    run_dir, store = run
    store.insert_task(
        {
            "task_id": "r001-op.edit-0048",
            "kind": "op.edit",
            "phase": pm.ATTRIBUTION,
            "round_no": 1,
            "origin": "agent",
            "origin_intent_id": "i-r001-0048",
        }
    )
    store.update_task(
        "r001-op.edit-0048",
        state="failed",
        error="测量指纹与工作树不一致：perf.json 属于改动前的树",
        error_class="contract_violation",
    )
    catalog, _ = build_catalog(run_dir, store, "analyst")
    answer = await tool_named(catalog, "why_denied").ainvoke({})
    task_rows = [r for r in answer["denials"] if r.get("source") == "task"]
    assert task_rows, "task 层拒收必须能查到——证据不在查询面＝不存在"
    assert task_rows[-1]["error"] == "测量指纹与工作树不一致：perf.json 属于改动前的树"
    assert task_rows[-1]["error_class"] == "contract_violation"
    assert task_rows[-1]["action_name"] == "op.edit"
    # action_name 过滤：问别的动作，task 层行也按动作名筛
    answer = await tool_named(catalog, "why_denied").ainvoke(
        {"action_name": "op.plan"}
    )
    assert all(r.get("source") != "task" for r in answer["denials"])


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
    # 明说 evidence 的位置：三层同名（intent.evidence / payload.evidence /
    # payload.args.evidence）里中间那个是不存在的槽，真机上 agent 把引用列表
    # 塞进去后被"缺 evidence"的 hint 引去 REQUEST 产物，拐进反向工程
    assert "tool_args 顶层" in description
    assert "payload 里没有 evidence" in description
    for name in im.INTENT_TYPES:
        assert name in description


# --------------------------------- run_test 工具（P2.7 thin-trigger 的工具面）


def test_run_test_stays_absent_without_a_tester_bound(run):
    """tester 未绑定即缺席：声明了 run_test 的角色也拿不到它。

    执行权在控制面——绑定未齐即不可达，与"位置由控制面绑定"是同一条纪律。
    缺席不报错、其余四个照常在场：绑定顺序问题不该连累整个目录。
    """
    run_dir, store = run
    catalog, _ = build_catalog(run_dir, store, "operator")
    assert tool_named(catalog, "run_test") is None
    assert sorted(t.name for t in catalog) == [
        "emit_intent",
        "get_artifact",
        "get_state",
        "why_denied",
    ]


@pytest.mark.asyncio
async def test_run_test_tool_forwards_to_the_bound_tester(run):
    """经工具调用的触发原样到达绑定通道：kind 透传、应答原样返回。

    工具只是通道的外壳（与 emit_intent 同款形态）——四道门、派发与产物都在
    通道那一侧，不在这里复制。
    """
    run_dir, store = run
    answer = {
        "ok": False,
        "status": "refused",
        "kind": "op.accuracy",
        "task_id": "",
        "artifacts": [],
        "error": "（用例预设的拒绝）",
        "hint": "x",
        "used": 0,
        "budget": 12,
    }
    tester = _StubTester(answer=answer)
    catalog, _ = build_catalog(run_dir, store, "operator", tester=tester)
    got = await tool_named(catalog, "run_test").ainvoke({"kind": "accuracy"})
    assert tester.calls == ["accuracy"]
    assert got == answer


def test_run_test_description_spells_out_the_contract(run):
    """run_test 的工具说明就地展开契约：数字不回传、状态门、上限、精度先行。

    agent 读 ``get_tool`` 拿到的说明与交接提示词同源——说明里少写一条纪律，
    表现就是它在会话里凭直觉行事。
    """
    run_dir, store = run
    catalog, _ = build_catalog(run_dir, store, "operator", tester=_StubTester())
    description = tool_named(catalog, "run_test").description
    assert "kind" in description  # 它唯一能选的东西：测哪一类
    assert "get_artifact" in description  # 数字要读产物，不经 agent 转述
    assert "CANDIDATE_EDIT" in description  # 状态门：只在改码会话里可用
    assert "次数上限" in description  # 预算是护栏，说明里要提前说
    assert "先 accuracy 后 perf" in description  # 精度先行
    assert "测完别再改码" in description  # 时效绑定的纪律提前说


def test_caller_scan_stays_absent_without_a_channel_bound(run):
    """caller 通道未绑定即缺席：声明了 caller_scan 的角色也拿不到它（⑥d）。

    与 tester / bound 同一条纪律——绑定未齐即不可达，缺席不报错、其余工具
    照常在场。"""
    run_dir, store = run
    catalog, _ = build_catalog(
        run_dir, store, "operator", tester=_StubTester(), bound=_StubBound()
    )
    assert tool_named(catalog, "caller_scan") is None
    names = sorted(t.name for t in catalog)
    assert "caller_scan" not in names
    assert "run_test" in names  # 缺席只缺这一个，其余工具照常在场


@pytest.mark.asyncio
async def test_caller_scan_tool_forwards_the_term(run):
    """经工具调用的反查原样到达绑定通道：term 透传（含缺省 None）、应答原样
    返回——工具只是通道的外壳，三门与派发在通道那一侧（``test_caller_tools.py``）。"""
    run_dir, store = run
    answer = {
        "ok": False,
        "status": "refused",
        "tool": "caller_scan",
        "task_id": "",
        "artifacts": [],
        "error": "（用例预设的拒绝）",
        "hint": "x",
        "used": 0,
        "budget": 3,
    }
    caller = _StubCaller(answer=answer)
    catalog, _ = build_catalog(run_dir, store, "operator", caller=caller)
    got_default = await tool_named(catalog, "caller_scan").ainvoke({})
    assert caller.calls == [None]
    assert got_default == answer
    got_term = await tool_named(catalog, "caller_scan").ainvoke(
        {"term": "token_bin_counts"}
    )
    assert caller.calls == [None, "token_bin_counts"]
    assert got_term == answer


def test_caller_scan_description_spells_out_the_contract(run):
    """caller_scan 的工具说明就地展开契约：清单经 get_artifact 读、term 是
    问题焦点、幂等与上限提前说——机制②的会话若读不到这些，撞的还是
    policy_denial（清点 #8 的缺口形态）。"""
    run_dir, store = run
    catalog, _ = build_catalog(run_dir, store, "operator", caller=_StubCaller())
    description = tool_named(catalog, "caller_scan").description
    assert "get_artifact" in description  # 清单要读产物，不经 agent 转述
    assert "term" in description  # 可换符号沿链上溯
    assert "工程树" in description  # grep 的树由控制面绑定（同一棵树同一口径）
    assert "幂等复用" in description  # 同词同采集幂等，说明里提前说
    assert "次数上限" in description  # 预算是护栏
    assert "run_test" in description  # 反查是发现工具不是测量，验证走 run_test


# --------------------------------- analysis_run 工具（analyst 放宽刀的工具面）


def test_analysis_run_stays_absent_without_a_lab_bound(run):
    """lab 通道未绑定即缺席：声明了 analysis_run 的角色（analyst）也拿不到它。

    与 tester / bound / caller 同一条纪律——绑定未齐即不可达，缺席不报错、
    其余四个工具照常在场。"""
    run_dir, store = run
    catalog, _ = build_catalog(run_dir, store, "analyst")
    assert tool_named(catalog, "analysis_run") is None
    assert sorted(t.name for t in catalog) == [
        "emit_intent",
        "get_artifact",
        "get_state",
        "why_denied",
    ]


@pytest.mark.asyncio
async def test_analysis_run_tool_forwards_to_the_bound_lab(run):
    """经工具调用的实验原样到达绑定通道：files/entry/timeout_sec 透传（含
    缺省 300）、应答原样返回——工具只是通道的外壳，契约门/预算/幂等与守护
    都在通道那一侧（``test_lab_tools.py``）。"""
    run_dir, store = run
    answer = {
        "ok": False,
        "status": "refused",
        "tool": "analysis_run",
        "task_id": "",
        "artifacts": [],
        "error": "（用例预设的拒绝）",
        "hint": "x",
        "used": 0,
        "budget": 20,
    }
    lab = _StubLab(answer=answer)
    catalog, _ = build_catalog(run_dir, store, "analyst", lab=lab)
    tool = tool_named(catalog, "analysis_run")
    got_default = await tool.ainvoke({"files": {"a.py": "print(1)"}, "entry": "a.py"})
    assert lab.calls == [({"a.py": "print(1)"}, "a.py", 300)]
    assert got_default == answer
    got_explicit = await tool.ainvoke(
        {"files": {"a.py": "print(1)"}, "entry": "a.py", "timeout_sec": 900}
    )
    assert lab.calls[-1] == ({"a.py": "print(1)"}, "a.py", 900)
    assert got_explicit == answer


def test_analysis_run_description_spells_out_the_contract(run):
    """analysis_run 的工具说明就地展开契约：帽子、沙箱事实（无卡/读写边界）、
    预览回传、幂等与上限、主权纪律——说明里少写一条，会话里就凭直觉越一条。"""
    run_dir, store = run
    catalog, _ = build_catalog(run_dir, store, "analyst", lab=_StubLab())
    description = tool_named(catalog, "analysis_run").description
    assert "256KB" in description  # 单件帽子
    assert "900" in description  # 超时上限
    assert "无 NPU" in description  # torch_npu 即败是设计形态，提前说
    assert "lab_result.json" in description  # 全量输出的落点与读法
    assert "幂等" in description  # 同内容复用，改一字才是新实验
    assert "次数上限" in description  # 预算是护栏
    assert "score_pct" in description  # 主权纪律：排行数字仍引自控制面采集件


def test_operator_never_gets_the_lab_channel(run):
    """operator 不挂 analysis_run：它本就有全量 shell，再给一条受限沙箱通道
    只会教它绕远路——沙箱是 analyst（无 shell）专属的「自己动手算」入口。
    即使协调器误把 lab 通道递给 operator，目录层也不放行。"""
    run_dir, store = run
    catalog, _ = build_catalog(
        run_dir, store,
        "operator",
        tester=_StubTester(),
        bound=_StubBound(),
        caller=_StubCaller(),
        lab=_StubLab(),
    )
    assert tool_named(catalog, "analysis_run") is None


# ------------------------------------ code_search 工具（刀B S1-9 的目录面）


def test_code_search_stays_absent_while_the_role_does_not_declare_it(run):
    """S1 dormant 契约：无 RoleSpec 声明时，即使协调器误把 search 通道递进来，
    目录层也不放行——声明与绑定双齐才可达（tester/bound/caller/lab 同一条
    纪律的第四例）。RoleSpec 接线窗随 analyst 面另定（S3d）。"""
    run_dir, store = run
    catalog, _ = build_catalog(run_dir, store, "analyst", search=_StubSearch())
    assert tool_named(catalog, "code_search") is None
    assert sorted(t.name for t in catalog) == [
        "emit_intent",
        "get_artifact",
        "get_state",
        "why_denied",
    ]


@pytest.mark.asyncio
async def test_code_search_tool_forwards_to_the_bound_channel(run, monkeypatch):
    """声明与绑定双齐时（接线窗 S3d 的形态）：pattern/path_glob 原样透传、
    应答原样返回——工具只是通道的外壳，阶段/契约/预算门与幂等在通道那一侧
    （``test_code_search_tools.py``）。S1 无角色声明 code_search，故用假
    spec 钉住这条接线：块若在接线窗落地时写错形参名，不该等到真机才发现。"""
    from dataclasses import replace

    run_dir, store = run
    real = reg.role_spec("analyst")
    assert real is not None

    def _declared(name):
        spec = reg.AGENT_ROLES.get(name)
        if spec is None or name != "analyst":
            return spec
        return replace(spec, tools=spec.tools + ("code_search",))

    monkeypatch.setattr(reg, "role_spec", _declared)
    answer = {
        "ok": False,
        "status": "refused",
        "tool": "code_search",
        "task_id": "",
        "artifacts": [],
        "error": "（用例预设的拒绝）",
        "hint": "x",
        "used": 0,
        "budget": 12,
    }
    search = _StubSearch(answer=answer)
    catalog, _ = build_catalog(run_dir, store, "analyst", search=search)
    tool = tool_named(catalog, "code_search")
    assert tool is not None
    got_default = await tool.ainvoke({"pattern": "GroupedMatmul"})
    assert search.calls == [("GroupedMatmul", None)]
    assert got_default == answer
    got_glob = await tool.ainvoke({"pattern": "GroupedMatmul", "path_glob": "*.cc"})
    assert search.calls[-1] == ("GroupedMatmul", "*.cc")
    assert got_glob == answer


def test_code_search_description_spells_out_the_contract(run, monkeypatch):
    """code_search 的工具说明就地展开契约：子串不是正则（regex 转义坑家族）、
    path_glob 收窄、树集控制面绑定、幂等与零命中语义、上限与产物读法——
    说明里少写一条，会话里就凭直觉越一条。"""
    from dataclasses import replace

    run_dir, store = run
    real = reg.role_spec("analyst")
    assert real is not None

    def _declared(name):
        spec = reg.AGENT_ROLES.get(name)
        if spec is None or name != "analyst":
            return spec
        return replace(spec, tools=spec.tools + ("code_search",))

    monkeypatch.setattr(reg, "role_spec", _declared)
    catalog, _ = build_catalog(run_dir, store, "analyst", search=_StubSearch())
    description = tool_named(catalog, "code_search").description
    assert "不是正则" in description  # 子串语义：正则元字符按字面匹配
    assert "path_glob" in description  # 收窄范围的正路
    assert "控制面绑定" in description  # 树集不归 agent 选
    assert "零命中也算成功" in description  # 「树里没有」本身是证据
    assert "幂等复用" in description  # 同 pattern＋树集复用，改一个字才是新检索
    assert "次数上限" in description  # 预算是护栏
    assert "get_artifact" in description  # 全量清单经产物读，不整页回传
    assert "score_pct" in description  # 主权纪律：检索命中不是入池分数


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
    """归因的写入只走受控通道：不开 ``impl:deepagents:*``，免得拿到通用文件
    写入与 shell。分析计算的放宽在 ``analysis_run``（CPU 沙箱、机器执行、
    留痕可审计），不在通用 shell——开那组等于把写入边界交还提示词自觉。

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
                "rationale": "瓶颈在算子面，demo 候选占首",
                "expected_leverage_pct": 5.0,
                "facts": ["op_shape_topn.csv 排行"],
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
                            "rationale": "瓶颈在算子面，demo 候选占首",
                            "expected_leverage_pct": 5.0,
                            "facts": ["op_shape_topn.csv 排行"],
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
    v7 S2d 起装配在 SessionProposer（契约实现），链路分两段：协调器把
    ``_invocation_serial`` 装进 InvocationSpec、契约实现把 ``spec.attempt``
    装进 AgentRequest——两段各钉一半，断在哪一段都能定位。
    """
    import inspect

    from msagent.tuner_orchestrator import coordinator as co
    from msagent.tuner_orchestrator.agents import proposer as pr

    spine = inspect.getsource(co.Coordinator._invoke_agent)  # noqa: SLF001
    assert "InvocationSpec(" in spine, "协调器没有把调起序号装进调起边界"
    assert "self._invocation_serial" in spine, "会话序号没有走 _invocation_serial"

    session = inspect.getsource(pr.SessionProposer.propose)
    assert "attempt=spec.attempt" in session, (
        "契约实现没有把边界里的序号传给 AgentRequest"
    )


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
                "rationale": "瓶颈在算子面，demo 候选占首",
                "expected_leverage_pct": 5.0,
                "facts": ["op_shape_topn.csv 排行"],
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
                "rationale": "瓶颈在算子面，demo 候选占首",
                "expected_leverage_pct": 5.0,
                "facts": ["op_shape_topn.csv 排行"],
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


# ------------------------- 审批中断的自动应答（真机：execute 从没被执行过）
#
# HITL 中间件在 execute 类工具前挂起等审批，而 auto-agent 无人值守——真机验出的
# 后果：agent 从没能执行过任何命令（连统计 shape 分布都做不了），会话以 Interrupt
# 挂起结束，而 agent_finished 报的是 ok=true、error=""。挂起被当成成功，是最隐蔽
# 的不诚实。这组用例钉住：应答协议（与交互 CLI 的 InterruptHandler 同构，不另造
# 一套）、否决名单优先于策略、策略分支（approve/reject/error）、轮数上限（随
# max_turns 缩放）、否决重复快杀。


class _FakeInterrupt:
    """冒充 langgraph 的 Interrupt：下游只读 id 与 value 两个属性。"""

    def __init__(self, interrupt_id, value):
        self.id = interrupt_id
        self.value = value


def _approval_result(*actions, interrupt_id="i-1"):
    """出：一条带审批中断的 ainvoke 返回。``actions`` 为 (工具名, 命令) 序列。"""
    value = {
        "action_requests": [
            {"name": name, "args": {"command": command}} for name, command in actions
        ]
    }
    return {"__interrupt__": (_FakeInterrupt(interrupt_id, value),), "messages": []}


class _ScriptedGraph:
    """按脚本演的假图：主调用依次返回脚本结果，resume 调用返回干净结果。

    ``always_interrupt`` 为真时连 resume 也返回脚本里最后那条中断——轮数上限的
    用例要它一直挂起，模拟 agent 循环触发审批。
    """

    def __init__(self, results, *, always_interrupt=False):
        self.results = list(results)
        self.always_interrupt = always_interrupt
        self.resumes: list = []
        # 主调用会把脚本逐条 pop 空，而轮数上限的用例要 resume 永远返回同一条
        # 中断——构造时先留一份，别到已空的脚本里去取
        self.repeat = self.results[-1] if always_interrupt else None

    async def ainvoke(self, payload, config, context=None):
        from langgraph.types import Command

        if isinstance(payload, Command):
            self.resumes.append(payload.resume)
            if self.always_interrupt:
                return self.repeat
            return {"messages": [{"role": "ai", "content": "做完了"}]}
        return self.results.pop(0) if self.results else {"messages": []}


class _ChainedApprovalGraph:
    """连续多轮审批中断后收尾的假图：主调用与 resume 都出中断，耗尽后回干净结果。

    重探索会话的形状——真机 115 的 operator 编辑轮就是这样撞上定值 50 的：每翻一段
    源码/每跑一次探测脚本都是一条 execute，几十轮应答是正常工作量。
    """

    def __init__(self, rounds):
        self.remaining = rounds
        self.resumes: list = []

    async def ainvoke(self, payload, config, context=None):
        from langgraph.types import Command

        if isinstance(payload, Command):
            self.resumes.append(payload.resume)
        if self.remaining > 0:
            self.remaining -= 1
            return _approval_result(
                ("execute", f"grep -rn tiling /cann-src/{self.remaining}")
            )
        return {"messages": [{"role": "ai", "content": "改完了"}]}


async def _run_with_graph(run, monkeypatch, graph, **overrides):
    """出：用假图跑一次 ``run_agent`` 的结果。``overrides`` 透传 AgentRequest 字段。"""
    from msagent.tuner_orchestrator.agents import runner as rn

    run_dir, store = run
    channel = ich.IntentChannel(run_dir, store, phase=pm.ATTRIBUTION, round_no=1)

    async def _fake_graph(agent_name, working_dir):
        async def _cleanup() -> None:
            return None

        return graph, _cleanup

    monkeypatch.setattr(rn, "_create_graph", _fake_graph)
    request = reg.AgentRequest(
        role="analyst",
        phase=pm.ATTRIBUTION,
        round_no=1,
        prompt="x",
        run_dir=run_dir,
        channel=channel,
        reader=channel.reader,
        **overrides,
    )
    return await rn.run_agent(request, working_dir=run_dir.parent)


@pytest.mark.asyncio
async def test_approval_interrupt_is_auto_answered(run, monkeypatch):
    """审批中断被自动放行：agent 不再挂在等一个不会来的人。

    单条中断回灌决策本体（不是按 id 包一层）——与交互 CLI 的应答协议同构。
    """
    graph = _ScriptedGraph([_approval_result(("execute", "python stat.py"))])
    outcome = await _run_with_graph(run, monkeypatch, graph)
    assert outcome.ok, outcome.error
    assert outcome.auto_approved == ["python stat.py"]
    assert graph.resumes == [{"decisions": [{"type": "approve"}]}]


@pytest.mark.asyncio
async def test_irreversible_commands_are_denied_even_under_approve(run, monkeypatch):
    """否决名单优先于策略：``rm -rf`` 即使策略是 approve 也不放行。

    策略放行的是"探索"，名单拦的是"不可逆"——auto 的含义是无人值守，不是无人负责。
    """
    graph = _ScriptedGraph(
        [_approval_result(("execute", "rm -rf /data/runs"), ("execute", "python stat.py"))]
    )
    outcome = await _run_with_graph(run, monkeypatch, graph)
    assert outcome.ok, outcome.error
    # 被拒的不进放行账；同批里可逆的照常放行
    assert outcome.auto_approved == ["python stat.py"]
    decisions = graph.resumes[0]["decisions"]
    assert decisions[0]["type"] == "reject" and "不可逆" in decisions[0]["message"]
    assert decisions[1]["type"] == "approve"


@pytest.mark.asyncio
async def test_policy_error_leaves_the_interrupt_unanswered(run, monkeypatch):
    """策略为 error：不自动应答，调起按失败处理，待审批动作写进错误说明。"""
    graph = _ScriptedGraph([_approval_result(("execute", "python stat.py"))])
    outcome = await _run_with_graph(run, monkeypatch, graph, approval_policy="error")
    assert outcome.ok is False
    assert "不自动应答" in outcome.error and "python stat.py" in outcome.error
    assert outcome.turns is None
    assert outcome.auto_approved == []
    assert graph.resumes == []


@pytest.mark.asyncio
async def test_policy_reject_answers_every_request_with_reject(run, monkeypatch):
    """策略为 reject：一律回拒、一条不放行，但会话照常应答后走完（不是挂起）。"""
    graph = _ScriptedGraph([_approval_result(("execute", "python stat.py"))])
    outcome = await _run_with_graph(run, monkeypatch, graph, approval_policy="reject")
    assert outcome.ok, outcome.error
    assert outcome.auto_approved == []
    assert graph.resumes == [
        {"decisions": [{"type": "reject", "message": "非交互审批策略为 reject。"}]}
    ]


@pytest.mark.asyncio
async def test_non_approval_interrupts_are_reported_not_answered(run, monkeypatch):
    """非审批类中断（向人提问）不由本机制代答：如实报未决，交人工。

    自动应答只该覆盖审批这一种已知协议；替人回答开放性提问是另一种越权。
    """
    graph = _ScriptedGraph(
        [
            {
                "__interrupt__": (
                    _FakeInterrupt("q-1", {"question": "用哪个负载做基准？"}),
                ),
                "messages": [],
            }
        ]
    )
    outcome = await _run_with_graph(run, monkeypatch, graph)
    assert outcome.ok is False
    assert "非审批类中断" in outcome.error
    assert graph.resumes == []


@pytest.mark.asyncio
async def test_endless_approval_loops_hit_the_round_cap(run, monkeypatch):
    """循环触发审批的调起被轮数上限拦下，而不是永远空转。

    上限按应答轮计且随 max_turns 缩放（115 实锤：定值 50 把正常重探索会话拦腰
    斩断，故有效上限 = max(下限, 2×max_turns)）——本例把两个旋钮都拧小，钉住
    "应答满上限轮数之后才收手"的行为。被拒后立刻重试的循环不产生放行，但同样
    在烧步数。
    """
    from msagent.tuner_orchestrator.agents import runner as rn

    monkeypatch.setattr(rn, "MAX_AUTO_APPROVALS", 2)
    graph = _ScriptedGraph(
        [_approval_result(("execute", "python stat.py"))], always_interrupt=True
    )
    outcome = await _run_with_graph(run, monkeypatch, graph, max_turns=1)
    assert outcome.ok is False
    assert "循环触发审批" in outcome.error
    # 应答满上限轮数之后才收手，而不是第一轮就放弃
    assert len(graph.resumes) == 2


@pytest.mark.asyncio
async def test_a_heavy_exploration_session_passes_the_old_flat_cap(run, monkeypatch):
    """重探索会话越过定值 50 轮照常收尾（115 实锤的量纲错配反例）。

    operator 编辑轮翻源码、写探测脚本，50+ 应答轮是正常工作量；上限按预算缩放
    （120 步角色 → 240 轮）后，这类会话不再被拦腰斩断，attempt 账不烧在工具墙上。
    """
    graph = _ChainedApprovalGraph(60)
    outcome = await _run_with_graph(run, monkeypatch, graph)
    assert outcome.ok, outcome.error
    assert len(outcome.auto_approved) == 60
    assert len(graph.resumes) == 60


@pytest.mark.asyncio
async def test_a_denied_command_retried_verbatim_is_named_and_stopped(run, monkeypatch):
    """否决后原样重试的循环被点名快杀，而不是烧满总界才收手。

    总界升到预算级之后，"被拒后立刻重试"型空转必须另设快门：同一批被否决命令
    连续三轮一字不改，说明否决回执已被无视两轮，再答只是烧预算——错误文案带上
    命令本身，人工一眼看到它在循环什么。
    """
    from msagent.tuner_orchestrator.agents import runner as rn

    graph = _ScriptedGraph(
        [_approval_result(("execute", "rm -rf /data/runs"))], always_interrupt=True
    )
    outcome = await _run_with_graph(run, monkeypatch, graph)
    assert outcome.ok is False
    assert "原样重试" in outcome.error
    assert "rm -rf /data/runs" in outcome.error
    # 第 3 轮点破即收手：只付过 2 轮 resume，不再白付第 3 轮的图执行
    assert len(graph.resumes) == rn.DENIED_REPEAT_STRIKES - 1
    assert outcome.auto_approved == []


@pytest.mark.asyncio
async def test_multiple_interrupts_answer_by_id(run, monkeypatch):
    """同一轮多个审批中断按中断 id 映射应答——与交互 CLI 的多中断协议同构。"""
    result = {
        "__interrupt__": (
            _FakeInterrupt(
                "i-1",
                {"action_requests": [{"name": "execute", "args": {"command": "a.py"}}]},
            ),
            _FakeInterrupt(
                "i-2",
                {"action_requests": [{"name": "execute", "args": {"command": "b.py"}}]},
            ),
        ),
        "messages": [],
    }
    graph = _ScriptedGraph([result])
    outcome = await _run_with_graph(run, monkeypatch, graph)
    assert outcome.ok, outcome.error
    assert outcome.auto_approved == ["a.py", "b.py"]
    assert graph.resumes == [
        {
            "i-1": {"decisions": [{"type": "approve"}]},
            "i-2": {"decisions": [{"type": "approve"}]},
        }
    ]


@pytest.mark.asyncio
async def test_partial_approvals_survive_a_crash_midway(run, monkeypatch):
    """应答中途崩掉时，已放行的命令不随异常丢失——它们真实执行过。

    真机撞过递归上限；若放行账在那时清零，"谁批准了这条 execute"就无从回答。
    """

    class _CrashOnSecondResume:
        def __init__(self):
            self.resumes = 0

        async def ainvoke(self, payload, config, context=None):
            from langgraph.types import Command

            if isinstance(payload, Command):
                self.resumes += 1
                if self.resumes >= 2:
                    raise RuntimeError("Recursion limit reached")
                return _approval_result(("execute", "second.py"))
            return _approval_result(("execute", "first.py"))

    outcome = await _run_with_graph(run, monkeypatch, _CrashOnSecondResume())
    assert outcome.ok is False
    assert "Recursion limit" in outcome.error
    # first.py 已批准且执行过；second.py 已批准（决策送达前崩掉，执行与否另论）。
    # 两条都是控制面放行过的——审计面一条都不能少
    assert outcome.auto_approved == ["first.py", "second.py"]


def test_the_deny_list_covers_only_irreversible_operations():
    """名单只拦不可逆操作；可逆的探索命令不在名单上，那是策略的事。"""
    from msagent.tuner_orchestrator.agents import runner as rn

    denied = (
        "rm -rf /data",
        "rm -fr /data",
        "mkfs /dev/sda",
        "git push origin main",
        "pkill -f vllm",
        "shutdown now",
    )
    for command in denied:
        assert rn._is_denied("execute", command), command
    reversible = ("rm old.log", "ls -la", "python stat.py", "git status")
    for command in reversible:
        assert not rn._is_denied("execute", command), command
    # 名单只对 execute 类生效：同样的文本出现在别的工具里不管
    assert not rn._is_denied("write_file", "rm -rf /data")


def test_agent_approval_flows_from_the_cli():
    """``--agent-approval`` 进 run 级参数；不开自动调起时不带任何 run 级参数。"""
    from argparse import Namespace
    from pathlib import Path

    from msagent.tuner_orchestrator.cli import _agent_params

    params = _agent_params(
        Namespace(auto_agent=True, agent_max_turns=None, agent_approval="reject"),
        Path("."),
    )
    assert params["agent_approval"] == "reject"
    # 缺省 approve：auto-agent 无人值守，默认等不来人（见 AgentRequest.approval_policy）
    assert (
        _agent_params(
            Namespace(auto_agent=True, agent_max_turns=None, agent_approval="approve"),
            Path("."),
        )["agent_approval"]
        == "approve"
    )
    # 不开自动调起：审批策略没有作用对象，整体为空
    assert (
        _agent_params(Namespace(auto_agent=False, agent_approval="error"), Path("."))
        == {}
    )


def test_coordinator_passes_the_approval_policy_and_logs_what_it_approved(tmp_path):
    """协调器把策略传进调起（缺省 approve），放行过的命令记进 agent_finished。

    与"调起序号是否真的传下去"同一类检查：字段声明正确不等于被正确使用。而
    ``auto_approved`` 入账是审计要求——无人值守时"谁批准了这条 execute"的答案
    要能从事件流里回答，不能只在没人看的对话记录里。
    """
    from msagent.tuner_orchestrator.coordinator import Coordinator
    from msagent.tuner_orchestrator.executors.base import ExecutorDeps

    run_dir = tmp_path / "tuner-demo"
    (run_dir / "state").mkdir(parents=True)
    (run_dir / "round-1").mkdir(parents=True)
    store = StateStore(run_dir, "tuner-demo")
    store.create_run(model="demo")

    seen: list[str] = []

    def fake_runner(request):
        seen.append(request.approval_policy)
        return reg.AgentOutcome(ok=True, turns=1, auto_approved=["python stat.py"])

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
        assert coordinator._invoke_agent(_outcome(), pm.ATTRIBUTION, 1)
    finally:
        coordinator.close()
    assert seen[0] == "approve", "缺省策略必须是 approve——auto-agent 等不来人"

    coordinator = make({**base, "agent_approval": "error"})
    try:
        assert coordinator._invoke_agent(_outcome(), pm.ATTRIBUTION, 1)
    finally:
        coordinator.close()
    assert seen[-1] == "error"

    finished = store.events(event_type="agent_finished")
    assert finished, "agent_finished 事件没写出来"
    assert finished[-1]["payload"]["auto_approved"] == ["python stat.py"]
    store.close()
