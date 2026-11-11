"""Intent 路由、写入通道与只读上下文工具测试。

覆盖 `intents/router.py`（提交 → 任务 / 只读答复 / 记录）、`intents/channel.py`
（``emit_intent``，AI 的唯一写路径）与 `agents/context_tools.py`（三条只读路径）。

三类用例：

* **去向正确**——提案转任务、产物只登记、只读请求不产生任务、其余只记事件。
* **提案不能自定资源**——资源与副作用一律取自动作目录，否则 AI 声明"我不需要卡"
  就绕开了租约互斥。
* **回路闭合**——被拒 → 写 `policy_denial` 事件 → 状态投影读走 → 装进下一轮提示词。
  这条回路断在任何一环，AI 都无从自纠；真机丢弃 27 条校验错误就是断在第一环。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from msagent.tuner_orchestrator.agents import context_tools as ct
from msagent.tuner_orchestrator.agents.projection import project
from msagent.tuner_orchestrator.agents.prompts import render_role
from msagent.tuner_orchestrator.intents import channel as ich
from msagent.tuner_orchestrator.intents import model as im
from msagent.tuner_orchestrator.intents import router as ir
from msagent.tuner_orchestrator.phases import model as pm
from msagent.tuner_orchestrator.policy import actions as ac
from msagent.tuner_orchestrator.state.artifacts import ArtifactStore
from msagent.tuner_orchestrator.state.store import StateStore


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


# 各必填参数的示例值。**从动作目录补 args 而不是在每个用例里手写**：手写的那份会在
# 新增必填项时悄悄过期，而真机已经验过"门禁不查 args"的后果——三条提案门禁全收、
# 执行器全拒、agent 侧 denied 为 0。
SAMPLE_ARGS: dict[str, object] = {
    "scope": "rank0 decode",
    "candidates": [{"op": "demo_op", "source": "vllm-ascend", "score_pct": 13.3}],
    "non_operator": False,
    "rationale": "瓶颈在算子面，demo 候选占首",
    "expected_leverage_pct": 5.0,
    "facts": ["op_shape_topn.csv 排行"],
    "op": "demo_op",
    "dsl": "triton",
    "source_path": "/src/demo.py",
    "shapes_source": "kernel_details.csv 的 Input Shapes 列；dtype 由 bincount.py:110 确认",
    "shapes_topn": [["8,157", "int64"]],
    "msopprof_args": ["--kernel-name", "demo_op"],
    "benchmark_command": ["python", "bench.py"],
    "work_dir": "/work/vllm-ascend",
    "top_n": [
        {
            "name": "GroupedMatmul",
            "score_pct": 40.0,
            "evidence": ["decode_128·rank0: 通信占比 40.00%"],
        }
    ],
    "notes": ["方法：合池 op_shape_topn.csv 与 kernel_details.csv"],
    "timing_regex": r"kernel_avg_us=([0-9.]+)",
    "bound": "MTE3",
    "evidence": ["aiv_mte3_ratio"],
    "confidence": 0.8,
    "edit_round": 1,
    "diff": "--- a\n+++ b\n",
    "variable": "tile_size",
    "content": "# 报告\n",
}


def fill_args(action_name: str, payload: dict) -> dict:
    """出：补齐该动作必填参数后的 payload（已给的不覆盖）。

    参数填进 ``args`` 子字典——**路由就是从那里取的**，而门禁也查那里。顶层填等于
    没填：这正是真机上"门禁放行而执行器拒收"的成因之一。
    """
    meta = ac.action(action_name)
    if meta is None:
        return payload
    args = dict(payload.get("args") or {})
    for key in meta.args_required:
        args.setdefault(key, SAMPLE_ARGS[key])
    for group in meta.args_any_of:
        if not any(args.get(k) for k in group):
            args[group[0]] = SAMPLE_ARGS[group[0]]
    payload["args"] = args
    return payload


def make_intent(intent_type: str, phase: str = pm.ATTRIBUTION, **payload):
    """出：一条 intent；提案类自动按动作声明补齐 evidence 与必填参数。"""
    evidence: list[str] = []
    if intent_type == im.PROPOSE_ACTION:
        name = str(payload.get("action_name") or "")
        meta = ac.action(name)
        if meta:
            evidence = list(meta.evidence_required)
            payload = fill_args(name, dict(payload))
    return im.Intent(
        intent_id="i-1",
        intent_type=intent_type,
        phase=phase,
        round_no=1,
        payload=dict(payload),
        evidence=evidence,
    )


# ------------------------------------------------------------- 去向正确


def test_proposal_becomes_a_task_with_agent_origin(run):
    """提案转成任务，来源标记为 agent——审计据它区分协调器直派与 AI 提案。"""
    run_dir, store = run
    result = ir.route(
        make_intent(im.PROPOSE_ACTION, action_name="attribution.select"), store=store
    )
    assert result.accepted and result.task is not None
    assert result.task.kind == "attribution.select"
    assert result.task.origin == ir.AGENT_ORIGIN
    assert result.task.origin_intent_id == "i-1"


def test_proposals_are_refused_once_the_candidate_is_closed(run):
    """REJECT/ACCEPT 后新提案被拒——落盘即孤儿（真机 #29）。

    子状态机的终态无出边，机器对这个候选的新提案一概不消费。不拒的话 agent
    会照提：真机两轮 resume 各提一个 op.edit，意图层照收、编辑照落盘（还把树
    弄脏），机器停在 REJECT 一步不动，每次 resume 白烧一次调起。拒词必须把
    出口说死——tuning_result 是唯一去处。
    """
    from msagent.tuner_orchestrator.phases import op_machine as om

    run_dir, store = run
    intent = make_intent(
        im.PROPOSE_ACTION, phase=pm.OPERATOR_TUNING, action_name="op.edit"
    )
    for closed in (om.REJECT, om.ACCEPT):
        result = ir.route(intent, store=store, round_no=1, op_state=closed)
        assert result.accepted is False, f"{closed} 须拒新提案"
        assert result.denial is not None
        assert result.denial.rules == ("op_candidate_closed",)
        assert "tuning_result" in result.detail
    # 拒绝走同一条回灌回路：事件记了，下一轮提示词才说得出为什么
    denials = store.events(event_type="policy_denial")
    assert [d["payload"]["rule"] for d in denials] == ["op_candidate_closed"] * 2

    # 迭代中的子状态不受此门——正常提案照常转任务
    result = ir.route(intent, store=store, round_no=1, op_state=om.CANDIDATE_EDIT)
    assert result.accepted is True and result.task is not None


def test_proposals_are_frozen_while_the_product_is_rejected(run):
    """回传产物被 schema 拒收期间提案通道冻结（真机 1.95 attempt 2）。

    agent 拿着拒因自由发挥：调调用链取证+提交 op.plan——新口径触发 caliber
    reset，已接纳的 edit 被回退，全程没碰 tuning_result.json。使命传导不能
    只靠提示词的软约束（「照下列字段改正即可」它当背景信息读），提案硬冻住，
    修产物才是唯一去处；SUBMIT_RESULT 照放——它正是修复通道，纠错出口不能
    被这道门自己堵死。产物补合规（错误清单清空）后门自动解除。
    """
    from msagent.tuner_orchestrator.phases import op_machine as om

    run_dir, store = run
    proposal = make_intent(
        im.PROPOSE_ACTION, phase=pm.OPERATOR_TUNING, action_name="op.plan"
    )
    result = ir.route(
        proposal,
        store=store,
        round_no=1,
        op_state=om.CANDIDATE_EDIT,
        product_errors=["op 缺失（必填，本轮调优的算子名）", "precision_pass 缺失"],
    )
    assert result.accepted is False
    assert result.denial is not None
    assert result.denial.rules == ("product_rejected_freeze",)
    assert "唯一使命" in result.observation
    assert "口径重置" in result.observation
    # 拒绝走同一条回灌回路
    denials = store.events(event_type="policy_denial")
    assert denials and denials[-1]["payload"]["rule"] == "product_rejected_freeze"

    # 修复通道不冻：SUBMIT_RESULT 照走正常登记
    submit = make_intent(
        im.SUBMIT_RESULT,
        phase=pm.OPERATOR_TUNING,
        artifact_type="tuning_result",
        path="round-1/tuning/tuning_result.json",
    )
    fixed = ir.route(
        submit,
        store=store,
        round_no=1,
        op_state=om.CANDIDATE_EDIT,
        product_errors=["op 缺失（必填，本轮调优的算子名）"],
    )
    assert fixed.accepted

    # 错误清单清空（产物已补合规）后门解除，提案照常转任务
    again = ir.route(
        proposal, store=store, round_no=1, op_state=om.CANDIDATE_EDIT
    )
    assert again.accepted is True and again.task is not None


def test_channel_freezes_proposals_until_the_product_is_fixed(run):
    """通道现读产物校验态（与子状态同一条纪律）：拒收中冻结，补合规即解冻。

    现读而非构造时缓存——会话中途把产物修好，提案通道须立即恢复，冻结门
    跟着最新校验态走才不会粘死。
    """
    run_dir, store = run
    tuning_dir = run_dir / "round-1" / "tuning"
    tuning_dir.mkdir(parents=True, exist_ok=True)
    product = tuning_dir / "tuning_result.json"
    # 非算子调优阶段不启用本门（其他阶段同型场景待实证再推）
    other = ich.IntentChannel(run_dir, store, phase=pm.ATTRIBUTION, round_no=1)
    product.write_text("{bad json", encoding="utf-8")
    assert other._rejected_product_errors() is None

    channel = ich.IntentChannel(
        run_dir, store, phase=pm.OPERATOR_TUNING, round_no=1
    )
    # 产物不在=尚未提交，属正常流程，不拦
    product.unlink()
    assert channel._rejected_product_errors() is None

    # 存在但 JSON 坏也是拒收态——该修的是它而不是另起炉灶
    product.write_text("{bad json", encoding="utf-8")
    assert channel._rejected_product_errors()

    # 嵌套形态（1.95 attempt 1/2 同款）：op.plan 被冻结门拒收
    product.write_text(
        json.dumps(
            {
                "round": 1,
                "operator": {"name": "demo_op"},
                "precision": {"final_state": "pass"},
            }
        ),
        encoding="utf-8",
    )
    first = channel.emit(im.PROPOSE_ACTION, payload={"action_name": "op.plan"})
    assert first["accepted"] is False
    assert first["rules"] == ["product_rejected_freeze"]

    # 补合规（平铺九字段）后现读即解冻——解冻侧的提案按目录要求补齐必填
    product.write_text(
        json.dumps(
            {
                "round": 1,
                "op": "demo_op",
                "converged": True,
                "build_failed": False,
                "precision_pass": True,
                "declared_negative": False,
                "op_speedup_pct": 8.5,
                "gain_threshold_pct": 5.0,
                "critic_verdict": "approve",
                "comparison": "round-1/tuning/demo_op/comparison.md",
            }
        ),
        encoding="utf-8",
    )
    assert channel._rejected_product_errors() is None
    proposal = fill_args("op.plan", {"action_name": "op.plan"})
    evidence = list(ac.action("op.plan").evidence_required)
    second = channel.emit(im.PROPOSE_ACTION, proposal, evidence)
    assert second["accepted"] is True


def test_submit_receipt_warns_of_schema_errors_on_the_spot(run):
    """登记回执当场预检：收口校验会说的话先说一遍（真机 1.95 三连拒）。

    三个 attempt 全是「收工了才知道错」——登记回执只说已登记，schema 错误要等
    收工后的 handoff 才暴露，反馈环慢一整轮（每慢一轮烧一次调起）。预检把
    错误清单装进 warning（正交于接纳——放行权仍在阶段谓词），agent 同会话
    改文件重提即可闭环。
    """
    run_dir, store = run
    tuning_dir = run_dir / "round-1" / "tuning"
    tuning_dir.mkdir(parents=True, exist_ok=True)
    product = tuning_dir / "tuning_result.json"
    channel = ich.IntentChannel(
        run_dir, store, phase=pm.OPERATOR_TUNING, round_no=1
    )
    submit = {
        "artifact_type": "tuning_result",
        "path": "round-1/tuning/tuning_result.json",
    }
    # 嵌套形态（1.95 attempt 1/3 同款）：登记成功，但回执当场说破会拒收
    product.write_text(
        json.dumps({"round": 1, "operator": {"name": "demo_op"}}),
        encoding="utf-8",
    )
    answer = channel.emit(im.SUBMIT_RESULT, submit)
    assert answer["accepted"] is True
    assert "预检" in answer["warning"]
    assert "收口门禁会拒收" in answer["warning"]
    assert "当场改当场重提" in answer["warning"]

    # 同会话补合规重提：warning 消失——闭环不再跨调起
    product.write_text(
        json.dumps(
            {
                "round": 1,
                "op": "demo_op",
                "converged": True,
                "build_failed": False,
                "precision_pass": True,
                "declared_negative": False,
                "op_speedup_pct": 8.5,
                "gain_threshold_pct": 5.0,
                "critic_verdict": "approve",
                "comparison": "round-1/tuning/demo_op/comparison.md",
            }
        ),
        encoding="utf-8",
    )
    clean = channel.emit(im.SUBMIT_RESULT, submit)
    assert clean["accepted"] is True
    assert "warning" not in clean

    # 非回传产物不预检：bound_verdict 没有收口校验器，警告它等于答非所问
    (tuning_dir / "bound.json").write_text("{}", encoding="utf-8")
    other = channel.emit(
        im.SUBMIT_RESULT,
        {"artifact_type": "bound_verdict", "path": "round-1/tuning/bound.json"},
    )
    assert other["accepted"] is True
    assert "warning" not in other


def test_a_closed_state_refuses_before_the_action_catalog_does(run):
    """收口态的提案先撞子状态门，不撞目录门（#30）。

    真机 a30 按提示词把 SUBMIT_RESULT 当动作名提案，目录拒词回它"本阶段可提案：
    op.bound_verdict / op.edit / op.plan"——把刚被预告"提了也会被拒收"的动作又
    推销回给它，白撞一次。目录清单是阶段口径、没有收口概念，而收口态里任何
    PROPOSE_ACTION 的答案只有一个，故这道门放在准入层之前。拒词里的字段名与
    handoff 契约逐名同步——a30 一字不差按旧清单交付、被 handoff 拒掉
    round/op 两必填，是同一轮真机账。
    """
    from msagent.tuner_orchestrator.phases import handoff
    from msagent.tuner_orchestrator.phases import op_machine as om

    run_dir, store = run
    result = ir.route(
        make_intent(
            im.PROPOSE_ACTION, phase=pm.OPERATOR_TUNING, action_name="SUBMIT_RESULT"
        ),
        store=store,
        round_no=1,
        op_state=om.REJECT,
    )
    assert result.accepted is False
    assert result.denial is not None
    # 撞的是收口门而非目录门——拒词不再把 op.edit 当去处推销
    assert result.denial.rules == ("op_candidate_closed",)
    assert "op.edit" not in result.detail
    for line in handoff.required_fields(pm.OPERATOR_TUNING):
        if line and not line.startswith(" "):
            assert line.split()[0] in result.detail


def test_the_exit_stays_open_in_a_closed_state(run):
    """收口只拦新提案：调优结论、只读索取不受影响——出口必须常开。

    把 SUBMIT_RESULT 一并拦掉就真死锁了：终态的唯一出路是调优结论，这条
    通道在 REJECT/ACCEPT 下必须畅通。
    """
    from msagent.tuner_orchestrator.phases import op_machine as om

    run_dir, store = run
    result = ir.route(
        make_intent(
            im.SUBMIT_RESULT,
            phase=pm.OPERATOR_TUNING,
            artifact_type="tuning_result",
            path="round-1/tuning/tuning_result.json",
        ),
        store=store,
        round_no=1,
        op_state=om.REJECT,
    )
    assert result.accepted is True and result.recorded


def test_the_channel_sees_a_mid_session_reject(run):
    """会话中段发生的收口要立即拦住后续提案——构造时缓存会漏掉这个窗口。

    一次调起里子状态会随意图执行推进；op_state 若在构造 IntentChannel 时读一次，
    会话中段的 REJECT 对后续 emit 不可见，编辑又落一轮孤儿（#29 的窗口期）。
    """
    from msagent.tuner_orchestrator.phases import op_machine as om

    run_dir, store = run
    payload = fill_args("op.edit", {"action_name": "op.edit"})
    # evidence 的结构性检查（动作声明的必引字段）不走 available_evidence 缺省
    evidence = list(ac.action("op.edit").evidence_required)
    channel = ich.IntentChannel(run_dir, store, phase=pm.OPERATOR_TUNING, round_no=1)
    # 迭代中：提案照收
    assert channel.emit(im.PROPOSE_ACTION, payload, evidence)["accepted"] is True
    # 会话中段候选被判弃（REJECT 落盘）
    (run_dir / "state" / "op-r1.json").write_text(
        json.dumps({"op_state": om.REJECT, "edit_round": 2, "profile_retries": 0}),
        encoding="utf-8",
    )
    second = channel.emit(im.PROPOSE_ACTION, payload, evidence)
    assert second["accepted"] is False
    assert "op_candidate_closed" in second["rules"]
    assert "tuning_result" in second["observation"]


def test_task_resources_come_from_the_catalogue_not_the_proposal(run):
    """资源与副作用取自动作目录，提案里写什么都不作数。

    否则 AI 声明一句"我不需要卡"就绕开了租约互斥，两个占卡任务会同时跑。
    """
    run_dir, store = run
    result = ir.route(
        make_intent(
            im.PROPOSE_ACTION,
            phase=pm.OPERATOR_TUNING,
            action_name="op.edit",
            args={"requires_resources": [], "side_effects": []},
        ),
        store=store,
    )
    meta = ac.action("op.edit")
    assert result.task is not None and meta is not None
    assert result.task.requires_resources == list(meta.requires_resources)
    assert result.task.side_effects == list(meta.side_effects)
    assert "worktree" in result.task.requires_resources


def test_proposal_args_become_task_params(run):
    """提案能决定参数——它决定不了的只是资源与副作用。

    断言"包含"而非"相等"：构造器会按动作目录补齐必填参数（``op`` 等），而本用例要
    验的是**提案自己给的那个参数有没有传到任务上**。写成相等会把这条断言与"目录声明
    了哪些必填项"绑死，而后者变动与本命题无关。
    """
    run_dir, store = run
    result = ir.route(
        make_intent(
            im.PROPOSE_ACTION,
            phase=pm.OPERATOR_TUNING,
            action_name="op.plan",
            args={"shape": "8,157"},
        ),
        store=store,
    )
    assert result.task is not None
    assert result.task.params["shape"] == "8,157"
    # 目录声明的必填参数也一并落到任务上——执行器要用它定位产物目录
    assert result.task.params["op"] == "demo_op"


def test_control_plane_binds_round_no_into_task_params(run):
    """轮号由控制面绑定进任务参数，自报无效（#32）。

    执行器按 ``params["round_no"]`` 定产物目录（``_round_dir`` 缺省 1——不带
    就写错轮），而 agent 提案天然不带它。绑定值覆盖自报值，与"阶段轮号不由
    payload 自报"同一纪律。
    """
    run_dir, store = run
    result = ir.route(
        make_intent(
            im.PROPOSE_ACTION,
            phase=pm.ATTRIBUTION,
            action_name="attribution.analyze",
            args={"round_no": 99},  # 自报一个错误轮号：绑定值必须覆盖它
        ),
        store=store,
        round_no=2,
    )
    assert result.task is not None
    assert result.task.params["round_no"] == 2


def test_idempotency_key_differs_across_rounds(run):
    """同参数提案跨轮不同键：旧轮的成功记录不再顶新轮的派发门（#27 家族）。

    幂等键由 (kind, params) 派生而本不含轮——轮号注入参数后天然含轮，这是
    同一个改动的第二重收益。
    """
    run_dir, store = run
    keys = []
    for round_no in (1, 2):
        result = ir.route(
            make_intent(
                im.PROPOSE_ACTION,
                phase=pm.ATTRIBUTION,
                action_name="attribution.analyze",
            ),
            store=store,
            round_no=round_no,
        )
        assert result.task is not None
        keys.append(result.task.idempotency_key)
    assert keys[0] != keys[1]


def test_submit_result_is_recorded_not_validated(run):
    """产物提交只登记"声称交了什么"，合规由阶段门禁判。

    两处都判会让"谁说了算"不明确，而阶段谓词才是放行方。
    """
    run_dir, store = run
    result = ir.route(
        make_intent(
            im.SUBMIT_RESULT,
            artifact_type="hotspots",
            path="round-1/hotspots.json",
        ),
        store=store,
    )
    assert result.accepted and result.task is None and result.recorded
    assert "门禁" in result.detail


def test_request_never_creates_a_task(run):
    """只读请求不产生任务——它是读通道，不该成为换名发起执行的旁路。"""
    run_dir, store = run
    reader = ct.ContextReader(run_dir, store, phase=pm.ATTRIBUTION, round_no=1)
    result = ir.route(make_intent(im.REQUEST, kind="state"), store=store, reader=reader)
    assert result.accepted and result.task is None
    assert result.payload is not None and result.payload["phase"] == pm.ATTRIBUTION


def test_escalate_does_not_change_phase(run):
    """升级建议只记事件，不改阶段——改阶段只有 advance 一个写者。"""
    run_dir, store = run
    result = ir.route(
        make_intent(im.ESCALATE, hint="skip_to_close", reason="瓶颈非算子类"),
        store=store,
    )
    assert result.accepted and result.task is None
    assert "不自动改阶段" in result.detail
    assert store.get_run()["current_phase"] in (None, "", pm.INIT)


def test_request_without_reader_says_so(run):
    """没接入只读数据源时如实说明，不静默返回空。

    静默给空会让 AI 以为那份数据真的是空的。
    """
    run_dir, store = run
    result = ir.route(make_intent(im.REQUEST, kind="state"), store=store)
    assert result.accepted and "未接入" in result.detail


def test_reader_failure_does_not_break_the_channel(run):
    """只读数据源抛异常时通道不崩，返回可读的失败说明。"""
    run_dir, store = run

    def boom(kind, payload):
        raise RuntimeError("读炸了")

    result = ir.route(make_intent(im.REQUEST, kind="state"), store=store, reader=boom)
    assert result.accepted and "读取 state 失败" in result.detail


# ------------------------------------------------------------- 回路闭合


def test_denial_writes_one_event_per_rule(run):
    """每条规则各写一个事件，不合并——规则名是审计分组键，合并会使分组失真。"""
    run_dir, store = run
    result = ir.route(
        make_intent(im.SUBMIT_RESULT, artifact_type="hotspots", path="/abs/../x.json"),
        store=store,
    )
    assert not result.accepted
    events = store.events(event_type="policy_denial")
    assert len(events) == len(result.denial.denials)
    assert all(e["payload"].get("rule") for e in events)


def test_denial_feeds_back_into_the_next_prompt(run):
    """被拒 → 事件 → 投影 → 下一轮提示词，这条回路要闭合。

    断在任何一环 AI 都无从自纠；真机丢弃 27 条校验错误就是断在第一环。
    """
    run_dir, store = run
    ir.route(make_intent(im.PROPOSE_ACTION, action_name="bench.perf"), store=store)
    proj = project(run_dir, phase=pm.ATTRIBUTION, round_no=1, store=store)
    assert proj.denials
    text = render_role(proj, "analyst")
    assert "coordinator_managed_action" in text
    assert "REQUEST" in text  # hint 指路，而非只说此路不通


def test_every_submission_is_recorded_even_when_denied(run):
    """提交一律留痕，包括被拒的——"提了什么"本身是要审计的事实。"""
    run_dir, store = run
    ir.route(make_intent(im.PROPOSE_ACTION, action_name="bench.perf"), store=store)
    submitted = store.events(event_type="intent_submitted")
    assert len(submitted) == 1
    assert submitted[0]["payload"]["action_name"] == "bench.perf"


def test_accepted_proposal_records_evidence(run):
    """接纳的提案把引用的证据记进事件，供事后核对结论是否基于它们。"""
    run_dir, store = run
    ir.route(
        make_intent(im.PROPOSE_ACTION, action_name="attribution.select"), store=store
    )
    accepted = store.events(event_type="intent_accepted")
    assert accepted and accepted[0]["payload"]["evidence"]


# ------------------------------------------------------------- 写入通道


def test_channel_binds_phase_from_control_plane_not_payload(run):
    """阶段由控制面给定，不由提交内容给定。

    若 AI 能在 payload 里自报阶段，它就能声明"我在 OPERATOR_TUNING"从而绕过阶段
    scope 检查——那道检查也就形同虚设。
    """
    run_dir, store = run
    channel = ich.IntentChannel(run_dir, store, phase=pm.ATTRIBUTION, round_no=1)
    answer = channel.emit(
        im.PROPOSE_ACTION,
        {"action_name": "op.edit", "phase": pm.OPERATOR_TUNING},
        ["bound_verdict"],
    )
    assert answer["accepted"] is False
    assert "action_not_in_phase" in answer["rules"]


def test_channel_holds_tasks_until_taken(run):
    """通道接纳任务但不派发——派发是派发层的事。

    通道自己派发会把"AI 想做什么"与"系统实际做了什么"糊成一条记录。
    """
    run_dir, store = run
    channel = ich.IntentChannel(run_dir, store, phase=pm.ATTRIBUTION, round_no=1)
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
    assert len(channel.pending) == 1
    assert store.tasks_by_round(1) == []  # 尚未入库
    taken = channel.take_pending()
    assert len(taken) == 1 and channel.pending == []


def test_channel_answer_carries_rule_and_observation_when_denied(run):
    """被拒答复同时给 rules 与 observation——前者供识别重复撞门，后者供自纠。"""
    run_dir, store = run
    channel = ich.IntentChannel(run_dir, store, phase=pm.ATTRIBUTION, round_no=1)
    answer = channel.emit(im.PROPOSE_ACTION, {"action_name": "decide.evaluate"})
    assert answer["accepted"] is False
    assert answer["rules"] and "hint" in answer["observation"]


def test_channel_tells_the_agent_not_to_run_it_itself(run):
    """接纳后的答复要说明"执行归控制面"与**派发时机**——否则 AI 可能自己再跑一遍，
    或误以为会话内等得到派发而原地死等（真机 30B round-2：op.plan 接纳后 65 分钟
    无派发，operator 被 ESCALATE 逼出）。
    """
    run_dir, store = run
    channel = ich.IntentChannel(run_dir, store, phase=pm.ATTRIBUTION, round_no=1)
    answer = channel.emit(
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
    assert answer["accepted"] and "不要自己跑" in answer["detail"]
    assert "会话结束后" in answer["detail"]
    assert "不要原地等" in answer["detail"]


def test_channel_intent_ids_are_unique_within_a_round(run):
    """同一通道内 intent 标识递增，便于把被拒与后续自纠对应起来。"""
    run_dir, store = run
    channel = ich.IntentChannel(run_dir, store, phase=pm.ATTRIBUTION, round_no=1)
    ids = {channel.emit(im.ABORT, {"reason": f"r{i}"})["intent_id"] for i in range(3)}
    assert len(ids) == 3


def test_emit_intent_schema_spells_out_the_vocabularies(run):
    """工具说明就地展开词表，使 AI 不必去别处查契约。"""
    schema = ich.EMIT_INTENT_SCHEMA
    assert set(schema["parameters"]["intent_type"]["enum"]) == set(im.INTENT_TYPES)
    assert "action_name" in schema["parameters"]["payload"]["description"]


# --------------------------------------------- 已登记产物守卫（#31 四件套之二）

# 守卫用的已登记产物路径（与真机 #31 的 comparison.md 同构）
_GUARD_REL = "round-1/tuning/comparison.md"


def _dirty_artifact(run):
    """出：``(artifacts, 相对路径)``——登记一份产物并越轨改动它（模拟 a31''）。"""
    run_dir, store = run
    artifacts = ArtifactStore(run_dir, store)
    artifacts.write_text(_GUARD_REL, "原始对照", round_no=1)
    (run_dir / _GUARD_REL).write_text("原始对照 + 越轨扩写", encoding="utf-8")
    return artifacts, _GUARD_REL


def test_write_intents_are_denied_while_a_registered_artifact_is_dirty(run):
    """越轨改动未清理时，提案与产物提交被拒——此刻 agent 还握着笔，能照 hint 自纠。

    真机 #31 的教训是反馈到得太晚：写入全程无拦，会话已结束门禁才拦下，agent
    带着错误认知退场。拒词必须指路（登记副本在哪、勘误走哪），不只是说不行。
    """
    run_dir, store = run
    artifacts, _ = _dirty_artifact(run)
    for intent in (
        make_intent(
            im.PROPOSE_ACTION, phase=pm.OPERATOR_TUNING, action_name="op.edit"
        ),
        make_intent(
            im.SUBMIT_RESULT,
            phase=pm.OPERATOR_TUNING,
            artifact_type="tuning_result",
            path="round-1/tuning/tuning_result.json",
        ),
    ):
        result = ir.route(intent, store=store, round_no=1, artifacts=artifacts)
        assert result.accepted is False
        assert result.denial.rules == ("artifact_modified_out_of_channel",)
        assert "UPDATE_NOTE" in result.detail
        assert "state/artifact-backup/" in result.detail
    # 拒绝照走回灌回路：事件记了，下一轮提示词才说得出为什么
    rules = [e["payload"]["rule"] for e in store.events(event_type="policy_denial")]
    assert rules == ["artifact_modified_out_of_channel"] * 2


def test_note_and_read_intents_stay_open_with_a_warning(run):
    """记类与读类提交放行但附 warning——纠错通道不能被这道门自己堵死。

    把 UPDATE_NOTE 也拦掉，agent 就连"交代改动缘由"的地方都没了；ESCALATE 再
    被拦，外部篡改连报告通道都没有。
    """
    run_dir, store = run
    artifacts, _ = _dirty_artifact(run)
    note = ir.route(
        make_intent(im.UPDATE_NOTE, handoff_memory="勘误：round-2 机制实为 relaxed"),
        store=store,
        round_no=1,
        artifacts=artifacts,
    )
    assert note.accepted and note.recorded
    assert "已登记产物不可改写" in note.warning
    escalate = ir.route(
        make_intent(im.ESCALATE, hint="skip_to_close", reason="产物被外部改动"),
        store=store,
        round_no=1,
        artifacts=artifacts,
    )
    assert escalate.accepted and escalate.warning


def test_channel_denies_and_warns_through_the_wiring(run):
    """通道接线：agent 经 emit_intent 提交时守卫照拦——拒给 rules、警给 warning。"""
    run_dir, store = run
    artifacts, _ = _dirty_artifact(run)
    channel = ich.IntentChannel(
        run_dir, store, phase=pm.OPERATOR_TUNING, round_no=1, artifacts=artifacts
    )
    denied = channel.emit(
        im.SUBMIT_RESULT,
        {
            "artifact_type": "tuning_result",
            "path": "round-1/tuning/tuning_result.json",
            "summary": "九字段结论",
        },
    )
    assert denied["accepted"] is False
    assert "artifact_modified_out_of_channel" in denied["rules"]
    noted = channel.emit(im.UPDATE_NOTE, {"handoff_memory": "勘误进这里"})
    assert noted["accepted"] is True
    assert "已登记产物不可改写" in noted["warning"]


def test_structured_handoff_note_is_accepted_and_recorded_as_dict(run):
    """结构化回账（v7 S2d）：五字段对象被接纳，事件里 handoff_memory 保持 dict。

    「收尾结论结构化回账，对话不留唯一副本」——结构化形态要能原样落进
    ``intent_update_note`` 事件（下一轮装配的读侧从事件取数），中间任何一层
    把它 ``str()`` 了，读者拿到的就是一份没法按字段取的糊文本。
    """
    run_dir, store = run
    channel = ich.IntentChannel(run_dir, store, phase=pm.OPERATOR_TUNING, round_no=1)
    memory = {
        "phase": "OPERATOR_TUNING",
        "task_summary": "ConcatD 初筛完成，定 bound=MTE7",
        "attempts": 2,
        "failure_evidence": "attempt-1 判读 basis 缺被 bound_verdict 拒",
        "conclusion": "下一轮直接提 op.plan，msopprof_args 沿用 r2 配方",
    }
    answer = channel.emit(im.UPDATE_NOTE, {"handoff_memory": memory})
    assert answer["accepted"] is True, answer
    events = store.events(event_type="intent_update_note")
    assert events, "记类意图要落 intent_update_note 事件"
    assert events[-1]["payload"]["handoff_memory"] == memory


def test_structured_handoff_note_rejects_loose_forms(run):
    """封闭词表（v7 S2d 接线 S1-4 校验器）：格式不对按格式错收，不猜。

    宽松接纳自由键，回账面就退化成第二份无人对账的自由文本（S1-4 判据注释
    原话）。双向对照：缺字段／未知键／非字符串非字典各拒一次，五字段齐则过，
    旧形态纯字符串仍合法——schema 落地不强制翻版。
    """
    run_dir, store = run
    channel = ich.IntentChannel(run_dir, store, phase=pm.OPERATOR_TUNING, round_no=1)
    full = {
        "phase": "OPERATOR_TUNING",
        "task_summary": "做到哪",
        "attempts": 1,
        "failure_evidence": "无",
        "conclusion": "继续",
    }
    legacy = channel.emit(im.UPDATE_NOTE, {"handoff_memory": "纯文本摘要仍合法"})
    assert legacy["accepted"] is True

    stripped = {k: v for k, v in full.items() if k != "failure_evidence"}
    missing = channel.emit(im.UPDATE_NOTE, {"handoff_memory": stripped})
    assert missing["accepted"] is False
    assert "malformed_handoff_note" in missing["rules"]
    assert "failure_evidence" in missing["denials"][0]["hint"]

    padded = {**full, "extra": "自由键不受纳"}
    unknown = channel.emit(im.UPDATE_NOTE, {"handoff_memory": padded})
    assert unknown["accepted"] is False
    assert "malformed_handoff_note" in unknown["rules"]
    assert "extra" in unknown["denials"][0]["hint"]

    bad = channel.emit(im.UPDATE_NOTE, {"handoff_memory": ["列表不是回账形态"]})
    assert bad["accepted"] is False
    assert "malformed_handoff_note" in bad["rules"]

    ok = channel.emit(im.UPDATE_NOTE, {"handoff_memory": full})
    assert ok["accepted"] is True


def test_agent_can_self_correct_via_the_backup(run):
    """拒词指的路要走得通：agent 把登记副本拷回原位后，同一条提交即被接纳。

    这条用例钉的是反馈回路的完整性——拒词给了出路，出路必须真的存在。
    """
    run_dir, store = run
    artifacts, rel = _dirty_artifact(run)
    channel = ich.IntentChannel(
        run_dir, store, phase=pm.OPERATOR_TUNING, round_no=1, artifacts=artifacts
    )
    payload = {
        "artifact_type": "tuning_result",
        "path": "round-1/tuning/tuning_result.json",
        "summary": "九字段结论",
    }
    assert channel.emit(im.SUBMIT_RESULT, payload)["accepted"] is False
    # agent 视角：照 hint 恢复登记内容（cp 副本回原位）
    assert artifacts.restore(rel) == ""
    assert channel.emit(im.SUBMIT_RESULT, payload)["accepted"] is True


def test_missing_artifact_is_not_treated_as_a_modification(run):
    """缺失不算改动——口径与 tamper 门一致，缺失的语义归各阶段门禁。"""
    run_dir, store = run
    artifacts = ArtifactStore(run_dir, store)
    artifacts.write_text("round-1/gone.json", "{}", round_no=1)
    (run_dir / "round-1/gone.json").unlink()
    result = ir.route(
        make_intent(im.SUBMIT_RESULT, artifact_type="hotspots", path="round-1/hotspots.json"),
        store=store,
        round_no=1,
        artifacts=artifacts,
    )
    assert result.accepted and result.warning == ""


def test_oversized_registered_artifacts_are_not_swept(run, monkeypatch):
    """超限大件不进守卫扫描——每条提交重算 GB 级摘要不可接受（与门禁同尺）。"""
    run_dir, store = run
    artifacts = ArtifactStore(run_dir, store)
    artifacts.write_text("round-1/big.csv", "x" * 32, round_no=1)
    (run_dir / "round-1/big.csv").write_text("y" * 32, encoding="utf-8")
    monkeypatch.setattr(ir, "MAX_BACKUP_BYTES", 8)
    result = ir.route(
        make_intent(im.SUBMIT_RESULT, artifact_type="hotspots", path="round-1/hotspots.json"),
        store=store,
        round_no=1,
        artifacts=artifacts,
    )
    assert result.accepted and result.warning == ""


def test_guard_is_opt_in_for_direct_route_callers(run):
    """不给产物库则保持纯路由行为——既有调用方（含一次性 emit_intent）不受影响。"""
    run_dir, store = run
    _dirty_artifact(run)
    result = ir.route(
        make_intent(
            im.SUBMIT_RESULT,
            artifact_type="tuning_result",
            path="round-1/tuning/tuning_result.json",
        ),
        store=store,
        round_no=1,
    )
    assert result.accepted is True


# ------------------------------------------------------------- 只读工具


def test_get_state_shares_the_projection_with_the_prompt(run):
    """拉取到的状态与收到的提示词同源，否则两者给出不一致的事实。"""
    run_dir, store = run
    (run_dir / "baseline").mkdir(parents=True, exist_ok=True)
    (run_dir / "baseline" / "baseline.json").write_text(
        json.dumps({"throughput_median": 180.0, "bench_lock": {"batch_size": 16}}),
        encoding="utf-8",
    )
    state = ct.get_state(run_dir, phase=pm.ATTRIBUTION, round_no=1, store=store)
    assert state["baseline_throughput"] == 180.0
    assert state["bench_lock"]["batch_size"] == 16
    assert "missing_facts" in state


def test_get_artifact_parses_json(run):
    """JSON 产物解析后返回，省得 AI 自己解析一遍再解析错。"""
    run_dir, store = run
    (run_dir / "round-1" / "hotspots.json").write_text(
        json.dumps({"round": 1, "candidates": []}), encoding="utf-8"
    )
    answer = ct.get_artifact(run_dir, "round-1/hotspots.json")
    assert answer["ok"] and answer["json"]["round"] == 1


@pytest.mark.parametrize(
    "bad",
    [
        "/etc/passwd",
        "D:/secrets.txt",
        "../../etc/passwd",
        "round-1\\..\\..\\x",
        "~/.ssh/id_rsa",
    ],
)
def test_get_artifact_rejects_paths_outside_run_dir(run, bad):
    """读取通道的路径沙箱与门禁同源。

    读取若能逃出 run 目录，"AI 无副作用"就只剩写入一侧成立了。
    """
    run_dir, store = run
    answer = ct.get_artifact(run_dir, bad)
    assert answer["ok"] is False and answer["error"]


def test_get_artifact_reports_missing_instead_of_raising(run):
    """读不到某份产物是常态（它可能还没产出），不该抛。"""
    run_dir, store = run
    answer = ct.get_artifact(run_dir, "round-1/nope.json")
    assert answer["ok"] is False and "不存在" in answer["error"]


def test_get_artifact_refuses_oversized_files(run):
    """超限产物给出大小与建议，不往上下文里灌。"""
    run_dir, store = run
    big = run_dir / "round-1" / "big.csv"
    big.write_text("x" * (ct.MAX_ARTIFACT_BYTES + 1), encoding="utf-8")
    answer = ct.get_artifact(run_dir, "round-1/big.csv")
    assert answer["ok"] is False and "超过单次读取上限" in answer["error"]


def test_get_artifact_reports_broken_json_with_a_preview(run):
    """JSON 坏了要说清是解析失败，并给一段原文——否则无从判断坏在哪。"""
    run_dir, store = run
    (run_dir / "round-1" / "x.json").write_text("{ 坏的", encoding="utf-8")
    answer = ct.get_artifact(run_dir, "round-1/x.json")
    assert answer["ok"] is False and "解析失败" in answer["error"]
    assert "text" in answer


# ---------------- 刀④ 刀E：get_artifact 切片参数（超限件的活路）


def test_get_artifact_slices_line_windows(run):
    """offset/limit 开行窗翻页：大 CSV 不再整份读不了。

    30B 实锤：14.3MB operator_details.csv 撞 256KB 上限，旧拒文建议「改用更有
    针对性的请求」是死路（无 shell、无分析脚本通道）。切片读出量仍受护栏约束。
    """
    run_dir, store = run
    lines = [f"op_{i},shape_{i},{i}.5" for i in range(100)]
    (run_dir / "round-1" / "big.csv").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    answer = ct.get_artifact(run_dir, "round-1/big.csv", offset=10, limit=5)
    assert answer["ok"], answer.get("error")
    assert answer["total_lines"] == 100
    assert answer["returned_lines"] == 5
    assert answer["text"].splitlines() == lines[10:15]
    assert answer["truncated_by_size"] is False
    # 翻页：offset 越过文件尾如实返回空窗，不是错误也不是全文
    tail = ct.get_artifact(run_dir, "round-1/big.csv", offset=100, limit=5)
    assert tail["ok"] and tail["returned_lines"] == 0 and tail["text"] == ""
    # 只给 offset 不给 limit＝从该行读到文件尾
    rest = ct.get_artifact(run_dir, "round-1/big.csv", offset=98)
    assert rest["returned_lines"] == 2


def test_get_artifact_filters_by_substring_before_windowing(run):
    """contains 先过滤、offset/limit 后开窗——「含 MatMul 的行第 51-100 条」
    是这个语义的自然读法；total_lines 按过滤后口径计数。"""
    run_dir, store = run
    lines = [f"row_{i},MatMulV2,{i}" if i % 2 == 0 else f"row_{i},other,{i}" for i in range(50)]
    (run_dir / "round-1" / "mix.csv").write_text("\n".join(lines), encoding="utf-8")
    answer = ct.get_artifact(
        run_dir, "round-1/mix.csv", contains="MatMulV2", offset=10, limit=5
    )
    assert answer["ok"], answer.get("error")
    assert answer["total_lines"] == 25  # 过滤后口径
    matched = [line for line in lines if "MatMulV2" in line]
    assert answer["text"].splitlines() == matched[10:15]


def test_get_artifact_slice_output_honors_size_cap(run):
    """切片读出量仍受 256KB 护栏约束（红线：不抬 MAX_ARTIFACT_BYTES）。

    窗口拼接超限停在行边界并标记 truncated_by_size（翻页可用，不必收窄重提）；
    单行即超限才拒绝——那种行切不动。
    """
    run_dir, store = run
    # 600 行 × 每行 ~600B ≈ 360KB：limit 全开必超护栏
    (run_dir / "round-1" / "huge.csv").write_text(
        "\n".join(f"op_{i}," + "x" * 590 for i in range(600)), encoding="utf-8"
    )
    answer = ct.get_artifact(run_dir, "round-1/huge.csv", offset=0, limit=600)
    assert answer["ok"], answer.get("error")
    assert answer["truncated_by_size"] is True
    assert answer["returned_lines"] < 600
    assert len(answer["text"].encode("utf-8")) <= ct.MAX_ARTIFACT_BYTES
    # 截断后可从 returned_lines 处续页
    nxt = ct.get_artifact(
        run_dir, "round-1/huge.csv", offset=answer["returned_lines"], limit=600
    )
    assert nxt["ok"] and nxt["returned_lines"] > 0

    # 单行超限（minified 大 JSON 形态）：行切不动，拒绝并指路
    (run_dir / "round-1" / "oneline.json").write_text(
        "{" + "x" * (ct.MAX_ARTIFACT_BYTES + 10) + "}", encoding="utf-8"
    )
    denied = ct.get_artifact(run_dir, "round-1/oneline.json", limit=1)
    assert denied["ok"] is False and "切不动" in denied["error"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"offset": -1},
        {"offset": "0"},
        {"offset": True},
        {"limit": 0},
        {"limit": 2.5},
        {"contains": ""},
        {"contains": 7},
    ],
)
def test_get_artifact_rejects_malformed_slice_params(run, kwargs):
    """切片参数形态不对给可指路拒文，不抛异常——只读通道不能被坏参数弄崩。"""
    run_dir, store = run
    (run_dir / "round-1" / "a.csv").write_text("h\nd\n", encoding="utf-8")
    answer = ct.get_artifact(run_dir, "round-1/a.csv", **kwargs)
    assert answer["ok"] is False and answer["error"]
    assert any(
        word in answer["error"] for word in ("offset", "limit", "contains")
    ), answer["error"]


def test_get_artifact_oversized_hint_points_to_slicing(run):
    """整份超限的拒文要指到实路（切片参数/预聚合摘要）——旧文案「改用更有
    针对性的请求」正是 30B 死路的原文。"""
    run_dir, store = run
    big = run_dir / "round-1" / "big2.csv"
    big.write_text("x" * (ct.MAX_ARTIFACT_BYTES + 1), encoding="utf-8")
    answer = ct.get_artifact(run_dir, "round-1/big2.csv")
    assert answer["ok"] is False and "超过单次读取上限" in answer["error"]
    assert "切片" in answer["error"] and "op_shape_topn.csv" in answer["error"]


def test_context_reader_passes_slice_params(run):
    """REQUEST 通道的切片参数经 ContextReader 透传到 get_artifact——门禁只校验
    kind 词表，参数域在读通道单源校验，透传断在这里＝工具白升级。"""
    run_dir, store = run
    (run_dir / "round-1" / "rows.csv").write_text(
        "a\nb\nc\nd\n", encoding="utf-8"
    )
    reader = ct.ContextReader(run_dir, store, phase=pm.ATTRIBUTION, round_no=1)
    answer = reader(
        "artifact",
        {"path": "round-1/rows.csv", "offset": 1, "limit": 2, "contains": None},
    )
    assert answer["ok"], answer.get("error")
    assert answer["text"].splitlines() == ["b", "c"]


def test_why_denied_can_filter_by_action(run):
    """被拒历史可按动作过滤：区分"改了还撞"与"换个动作又撞同一条"。"""
    run_dir, store = run
    ir.route(make_intent(im.PROPOSE_ACTION, action_name="bench.perf"), store=store)
    ir.route(make_intent(im.PROPOSE_ACTION, action_name="decide.evaluate"), store=store)
    assert len(ct.why_denied(store)) == 2
    only = ct.why_denied(store, action_name="bench.perf")
    assert len(only) == 1 and only[0]["action_name"] == "bench.perf"


def test_op_metrics_distinguishes_not_run_from_empty(run):
    """算子级度量尚未执行与结果为空要能区分——两者的下一步完全不同。"""
    run_dir, store = run
    reader = ct.ContextReader(run_dir, store, phase=pm.OPERATOR_TUNING, round_no=1)
    answer = reader("op_metrics", {})
    assert answer["ok"] is False and "还没被派发执行" in answer["error"]


def test_reader_reports_unimplemented_kinds_honestly(run):
    """词表内但尚未接入的类别如实说明，不静默返回空。"""
    run_dir, store = run
    reader = ct.ContextReader(run_dir, store, phase=pm.ATTRIBUTION, round_no=1)
    answer = reader("totally_new", {})
    assert answer["ok"] is False and "尚未接入" in answer["error"]


def test_reader_routes_named_kinds_to_their_artifacts(run):
    """具名类别直接指向约定产物，AI 不必知道路径。"""
    run_dir, store = run
    (run_dir / "baseline").mkdir(parents=True, exist_ok=True)
    (run_dir / "baseline" / "baseline.json").write_text(
        json.dumps({"throughput_median": 1.0}), encoding="utf-8"
    )
    reader = ct.ContextReader(run_dir, store, phase=pm.ATTRIBUTION, round_no=1)
    assert reader("baseline", {})["ok"] is True


def test_two_proposals_before_dispatch_get_distinct_task_ids(run):
    """同一会话缓冲期内两条同 kind 提案：task_id 不同（11-08 件2 回归）。

    真机 r2 撞号形态：序号在 route 期分配、任务行到 drain 期（会话收工后
    take_pending）才落库，中间隔着 pending 缓冲——按 ``tasks_by_round`` 行数
    推算使缓冲里的任务隐形，同批第二条同 kind 意图拿到同一个序号＝同一个
    task_id，INSERT OR REPLACE 把先落库那条的终态洗掉（op.plan-0036 被同号
    重放带旧判据静默覆盖回旧版）。预留计数器接管取号后，缓冲期内每条提案
    各占一个号。
    """
    run_dir, store = run
    payload = fill_args("op.plan", {"action_name": "op.plan"})
    evidence = list(ac.action("op.plan").evidence_required)
    channel = ich.IntentChannel(run_dir, store, phase=pm.OPERATOR_TUNING, round_no=2)
    first = channel.emit(im.PROPOSE_ACTION, payload, evidence)
    second = channel.emit(im.PROPOSE_ACTION, payload, evidence)
    assert first["accepted"] is True and second["accepted"] is True
    assert first["task_id"] != second["task_id"]
    # drain：两条都过 append-only 登记（不再互相顶号）
    pending = channel.take_pending()
    assert [t.task_id for t in pending] == [first["task_id"], second["task_id"]]
    for task in pending:
        assert store.insert_task(task.to_dict()) is True


# ----------------- op.plan 修订预检（11-08 件3）


def _write_plan(run_dir: Path, op: str, plan: dict) -> None:
    """按执行器落盘位置写一份已接纳 plan.json（round-2 修订现场用）。"""
    path = run_dir / "round-2" / "tuning" / op / "plan.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")


def test_op_plan_revision_precheck_names_dropped_keys(run):
    """修订丢键当场点名：盘上 plan.json 有而提案没给的键进 warning。

    真机 r2：0034 手拼修订连 align_command 都丢——到测量门才被发现，一整轮
    白烧。预检挪到 emit 回执：agent 同会话即可补齐重提。盘上值为 None 的键
    不是损失，不点名。
    """
    run_dir, store = run
    _write_plan(
        run_dir,
        "demo_op",
        {
            "op": "demo_op",
            "benchmark_command": ["python", "bench.py"],
            "align_command": "python align.py",
            "timing_regex": r"kernel_avg_us=([0-9.]+)",
            "accuracy_regex": None,
        },
    )
    payload = fill_args("op.plan", {"action_name": "op.plan"})
    payload["args"]["work_dir"] = str(run_dir)  # 现存目录，排除 work_dir 告警
    evidence = list(ac.action("op.plan").evidence_required)
    channel = ich.IntentChannel(run_dir, store, phase=pm.OPERATOR_TUNING, round_no=2)
    answer = channel.emit(im.PROPOSE_ACTION, payload, evidence)
    assert answer["accepted"] is True
    warning = answer.get("warning") or ""
    assert "align_command" in warning
    assert "整面复用" in warning
    # 盘上值为 None 的键（accuracy_regex）不算丢
    assert "accuracy_regex" not in warning.replace("accuracy_regex 给了", "")


def test_op_plan_first_proposal_gets_no_revision_warning(run):
    """首提（盘上没有 plan.json）不带修订预检——没有对照面就不告警。"""
    run_dir, store = run
    payload = fill_args("op.plan", {"action_name": "op.plan"})
    payload["args"]["work_dir"] = str(run_dir)
    evidence = list(ac.action("op.plan").evidence_required)
    channel = ich.IntentChannel(run_dir, store, phase=pm.OPERATOR_TUNING, round_no=2)
    answer = channel.emit(im.PROPOSE_ACTION, payload, evidence)
    assert answer["accepted"] is True
    assert "整面复用" not in (answer.get("warning") or "")


def test_op_plan_precheck_flags_unpaired_regex_and_missing_work_dir(run):
    """成对键与 work_dir 现存两条轻核对：accuracy_regex 无 command、目录
    不现存，各给一句可操作的告警。"""
    run_dir, store = run
    payload = fill_args("op.plan", {"action_name": "op.plan"})
    payload["args"]["accuracy_regex"] = r"\"accuracy\":\s*\"pass\""
    payload["args"]["work_dir"] = str(run_dir / "no-such-dir")
    evidence = list(ac.action("op.plan").evidence_required)
    channel = ich.IntentChannel(run_dir, store, phase=pm.OPERATOR_TUNING, round_no=2)
    answer = channel.emit(im.PROPOSE_ACTION, payload, evidence)
    assert answer["accepted"] is True
    warning = answer.get("warning") or ""
    assert "accuracy_command" in warning
    assert "no-such-dir" in warning
