"""算子调优子状态机与执行器测试。

覆盖 `phases/op_machine.py`（九个子状态、OT-1~OT-8、迁移表）与
`executors/operator.py`（包住 ops-performance-tuning 四个脚本的确定性动作）。

三类用例：

* **迁移合法性**——以迁移表为用例源穷举，表外一律非法。
* **"尚未完成"与"完成后不合格"可区分**——这条在顶层踩过三次（PREFLIGHT /
  BASELINE / PROFILE），子状态机里同样成立：本步没执行返回 None 停留，执行过而
  产物仍缺才判失败。
* **度量主权与审查独立性**——精度性能不可由提案方跑；拿不到审查结论按 reject。

判定为纯函数，故多数用例直接构造输入断言结论，不需要产物目录。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from msagent.tuner_orchestrator.executors import operator as op_exec
from msagent.tuner_orchestrator.executors.base import ExecutorDeps
from msagent.tuner_orchestrator.phases import op_machine as om
from msagent.tuner_orchestrator.tasks.model import RunnerContext, Task


def decide(state: str, **inputs: Any):
    """入：``state`` 子状态、``inputs`` 其余判定输入。出：:class:`OpDecision` 或 None。"""
    return om.decide_next_op_state({"op_state": state, **inputs})


# ------------------------------------------------------------- 迁移表


def test_transition_table_covers_every_state():
    """每个子状态都要在迁移表里有条目，终态为空集。"""
    assert set(om.OP_TRANSITIONS) == set(om.OP_STATES)
    assert om.OP_TRANSITIONS[om.ACCEPT] == frozenset()
    assert om.OP_TRANSITIONS[om.REJECT] == frozenset()


def test_every_decision_target_is_a_legal_transition(monkeypatch):
    """判定给出的每个目标都必须在迁移表内——表是唯一权威。

    四段收敛后判定入口只剩三态：基线段（含采集锚点）、编辑段、结论门禁。
    轮数上限缺省不设（11-07 候裁②）：样本表里「超帽走 REJECT」的用例须显式
    装回帽再采样。
    """
    monkeypatch.setattr(om, "MAX_EDIT_ROUNDS", 8)
    samples = [
        (om.OP_BASELINE, {"build_failed": True}),
        # 四门齐（scope+基线读数+采集件+契约 CSV）才进编辑段
        (
            om.OP_BASELINE,
            {
                "scope_present": True,
                "baseline_present": True,
                "msopprof_present": True,
                "profile_has_pipe_csv": True,
            },
        ),
        # 已执行而交付件为空→RECOLLECT 自环；重采耗尽→REJECT_COLLECT_FAILED。
        # 注意四门全齐会先走 BASELINE_READY，故重采样本须锚点齐而交付件空
        (
            om.OP_BASELINE,
            {
                "scope_present": True,
                "baseline_present": True,
                "completed_kinds": ["op.msopprof"],
                "profile_retries": 0,
            },
        ),
        (
            om.OP_BASELINE,
            {
                "scope_present": True,
                "baseline_present": True,
                "completed_kinds": ["op.msopprof"],
                "profile_retries": 9,
            },
        ),
        # 错通道形态（115 刀）：OT-3 真而 OT-3b 缺——停留，不烧重采预算
        (om.OP_BASELINE, {"msopprof_present": True, "profile_has_pipe_csv": False}),
        (om.CANDIDATE_EDIT, {"patch_present": True}),
        (om.CANDIDATE_EDIT, {"edit_round": om.MAX_EDIT_ROUNDS + 1}),
        # 生效门批件：判负在案直出 env_or_build 拒——迁移合法
        (om.CANDIDATE_EDIT, {"patch_present": True, "effectiveness_failed": True}),
        # 诚实负结果申报：机制清单收口（exhausted 带证据、remaining 空）才判弃
        (
            om.CANDIDATE_EDIT,
            {
                "op_negative_result": True,
                "op_plan": {
                    "exhausted_mechanisms": [
                        {"mechanism": "双缓冲", "evidence": "实测 -2.1%"}
                    ]
                },
            },
        ),
        (om.CRITIC_GATE, {"critic_verdict": "approve"}),
        (om.CRITIC_GATE, {"critic_verdict": "redirect"}),
        (om.CRITIC_GATE, {"critic_verdict": "reject"}),
    ]
    for state, inputs in samples:
        decision = decide(state, **inputs)
        if decision is None:
            continue
        assert om.is_legal_op_transition(state, decision.target), (
            f"{state} → {decision.target} 不在迁移表内"
        )


def test_decision_carries_inputs_for_replay():
    """判定带上冻结输入——没有它就无法离线复算"当时为什么走这条边"。"""
    decision = decide(om.CRITIC_GATE, critic_verdict="approve")
    assert decision is not None
    assert decision.inputs["critic_verdict"] == "approve"
    payload = decision.as_event_payload(om.CRITIC_GATE)
    assert payload["from"] == om.CRITIC_GATE and "op_inputs" in payload


# ------------------------------------- "尚未完成"与"完成后不合格"可区分


def test_baseline_stays_while_not_built_yet():
    """基线还没建好时停留，不判失败。"""
    assert decide(om.OP_BASELINE, scope_present=True) is None


def test_baseline_rejects_on_build_failure():
    """编译或工程正确性失败才判 REJECT——算子本身跑不起来，换次候选。"""
    decision = decide(om.OP_BASELINE, build_failed=True)
    assert decision is not None and decision.target == om.REJECT
    assert decision.reason == om.OpReason.REJECT_ENV_OR_BUILD


def test_profile_stays_before_collection_runs():
    """采集还没执行时停留——"尚未采集"不是"采集失败"。

    顶层 PROFILE 的死锁就是这个区分缺失造成的：产物由某任务写出，而缺产物的门禁
    在该任务被规划前就判了终态。四段收敛后采集锚点并入基线段，区分不变。
    """
    assert decide(om.OP_BASELINE, msopprof_present=False) is None


def test_profile_recollects_after_a_failed_run():
    """采集执行过而交付件为空时重采，次数受限。"""
    decision = decide(
        om.OP_BASELINE,
        completed_kinds=["op.msopprof"],
        profile_retries=0,
        scope_present=True,
        baseline_present=True,
        msopprof_present=False,
        profile_has_pipe_csv=False,
    )
    assert decision is not None and decision.target == om.OP_BASELINE
    assert decision.reason == om.OpReason.RECOLLECT


def test_profile_stalls_on_the_wrong_channel_form():
    """交付件在而缺 PipeUtilization*.csv 时停留，不进重采（真机 115 round 2）。

    采集配置漏 aic-metrics=PipeUtilization 时 msopprof 照样「成功」出默认五件套，
    缺口迟绑定到 bound_analyze 三连败才爆——baseline+profile 已烧完。OT-3b 在
    交付件上直接核对消费方契约。错通道是采集配置问题不是偶发失败：同一份
    msopprof_args 再采还是同一套缺，RECOLLECT 只会把 89.7s×N 烧在确定性复现上、
    还白烧重采预算——停留等修正后的新 plan（115 刀），``pending_proposal``
    同键停派并把修法渲染给 agent；新 plan 落地即按纪元判旧交付件过期、转入
    重采分支。
    """
    decision = decide(
        om.OP_BASELINE,
        msopprof_present=True,
        profile_has_pipe_csv=False,
        completed_kinds=["op.msopprof"],
        profile_retries=0,
    )
    assert decision is None


def test_profile_form_facts_are_epoch_keyed_by_the_plan(tmp_path):
    """采集交付件按 plan.json mtime 纪元键控（115 刀）：早于它的即陈旧。

    真机 115 round 2 修通道重提 plan 后，torch profiler 的旧五件套还在
    msopprof/ 里顶着 present——不删现场产物（现场纪律），判定按纪元失效，
    重提自动触发重采。plan.json 不在（从未提案过）则不键控：退化成裸存在性。
    """
    import os
    import time

    base = tmp_path / "tuning" / "op"
    base.mkdir(parents=True)
    ms = base / "msopprof"
    ms.mkdir()
    stale = ms / "timeline.csv"
    stale.write_text("x\n", encoding="utf-8")

    assert om.profile_form_facts(base) == (True, False)

    plan = base / "plan.json"
    plan.write_text("{}", encoding="utf-8")
    now = time.time()
    os.utime(plan, (now - 100, now - 100))
    os.utime(stale, (now - 200, now - 200))
    assert om.profile_form_facts(base) == (False, False)

    fresh = ms / "PipeUtilization_20261028_0001.csv"
    fresh.write_text("x\n", encoding="utf-8")
    assert om.profile_form_facts(base) == (True, True)


def test_plan_epoch_prefers_the_payload_stamp_over_the_file_mtime(tmp_path):
    """刀三：plan.json 落盘带 prof_epoch 键时纪元读它——mtime 只是旧盘的
    回落口径（升级前落盘的 plan 无此键，mtime 即接纳时刻）。

    纪元推进键自 mtime 换成采集基准身份后，「时刻」必须由落盘方带着走：
    mtime 每次重写都变，程序性重提会把纪元顶走——判读作废的假阳性正是
    1.95 三撞（r004 op.edit-0011）的形态。
    """
    import os
    import time

    base = tmp_path / "tuning" / "op"
    base.mkdir(parents=True)
    plan = base / "plan.json"
    plan.write_text(json.dumps({"prof_epoch": 1000.5}), encoding="utf-8")
    now = time.time()
    os.utime(plan, (now, now))
    assert om.plan_epoch(base) == 1000.5

    # 旧盘：无键回落 mtime；plan 不在（从未提案）不键控
    plan.write_text("{}", encoding="utf-8")
    assert om.plan_epoch(base) == plan.stat().st_mtime
    plan.unlink()
    assert om.plan_epoch(base) is None


def test_collect_args_signature_keys_on_args_and_tree():
    """采集基准身份（刀三）：参数与工程树都进身份——采集在工程树里跑，
    换树与换口径同基准（caller_scan 的「换了工程树或口径」两分由同一身份
    兜住）；形态换了值没换也视为换：宁可多推进一次重采，不可漏放一次换
    基准。
    """
    sig1 = om.collect_args_signature(["--kernel-name", "op"], "/tree/a")
    assert sig1 == om.collect_args_signature(["--kernel-name", "op"], "/tree/a")
    # 换口径
    assert sig1 != om.collect_args_signature(
        ["--kernel-name", "op", "--aic-metrics", "PipeUtilization"], "/tree/a"
    )
    # 换树
    assert sig1 != om.collect_args_signature(["--kernel-name", "op"], "/tree/b")
    # 形态换（列表 → 字典 command 串）、值同实质——视为换
    assert sig1 != om.collect_args_signature(
        {"command": "msprof op --kernel-name op"}, "/tree/a"
    )
    # 缺席也是稳定身份（无采集参数的 plan ↔ 无采集参数的 plan）
    assert om.collect_args_signature(None) == om.collect_args_signature(None)
    assert om.collect_args_signature(None) != sig1


def test_pending_proposal_names_the_channel_fix():
    """错通道停采的等待项说破修法：改 msopprof_args 走 msprof op CLI 后重提 plan。

    规划器据 pending_proposal 停派重采，提示词据它渲染「在等什么」——同键
    同源。漏了这项就是 pending_proposal 的 docstring 记的形态：控制面在等，
    agent 从提示词里读不出控制面在等它。交付件整个不在（新 plan 落地后旧件
    过期）时不渲染通道错——该走重采派发，pending 为 None 才放行 dispatch。
    四段收敛后采集等待项并入基线段：基线锚点（scope+读数）齐时才轮到它。
    """
    pending = om.pending_proposal(
        {
            "op_state": om.OP_BASELINE,
            # 基准口径须齐：错通道分支排在缺参分支之后，缺参时先说缺参
            "op_plan": {
                "benchmark_command": "pytest -q",
                "timing_json_field": "us",
                "msopprof_args": ["--output", "x"],
            },
            "scope_present": True,
            "baseline_present": True,
            "op_msopprof_present": True,
            "op_profile_has_pipe_csv": False,
        },
        edit_refusal=None,
    )
    assert pending is not None
    assert pending.action == "op.plan"
    assert "aic-metrics=PipeUtilization" in pending.why
    assert "msprof op CLI" in pending.why
    assert "不用重测" in pending.why
    assert (
        om.pending_proposal(
            {
                "op_state": om.OP_BASELINE,
                "op_plan": {
                    "benchmark_command": "pytest -q",
                    "timing_json_field": "us",
                    "msopprof_args": ["--output", "x"],
                },
                "scope_present": True,
                "baseline_present": True,
                "op_msopprof_present": False,
                "op_profile_has_pipe_csv": False,
            },
            edit_refusal=None,
        )
        is None
    )


def test_candidate_edit_pending_announces_the_last_refusal():
    """有拒收在案时，「在等什么」先说拒收与重测，不再无条件只说等 op.edit。

    serial 26 实锤：op.edit 的指纹校验在会话结束后的派发层才跑，被拒会话读不到
    自己的拒绝；读它的只有下一段会话，而它行动的依据就是「控制面此刻在等
    什么」。此处若仍无条件说等 op.edit，下段会话的合规动作就是原样重提——机器
    在等它刚拒收过的事，pending 面与提交门互指成环。拒绝文案本体不在此复述
    （失败提案节才是它的渲染面，复制文本＝第二事实源），只指路。
    """
    pending = om.pending_proposal(
        {"op_state": om.CANDIDATE_EDIT},
        edit_refusal={
            "kind": "op.edit",
            "error": "测量指纹与工作树不一致：perf.json 属于改动前的树",
            "error_class": "contract_violation",
            "phase": "operator_tuning",
            "round_no": 3,
            "task_id": "r003-op.edit-0048",
        },
    )
    assert pending is not None and pending.action == "op.edit"
    assert "上一笔 op.edit 被拒收" in pending.why
    assert "重测刷新读数后再提本条" in pending.why
    assert "原样重提吃同一个拒绝" in pending.why
    # 指路到失败提案节；原文不复制进 pending
    assert "这些执行失败了" in pending.why
    assert "perf.json 属于改动前的树" not in pending.why
    # 拒收导语不顶掉口径核对段——它防的是另一类白烧（a15/a16）
    assert "先核一眼口径" in pending.why


def test_candidate_edit_pending_without_a_refusal_keeps_the_plain_wait():
    """无拒收时等待文案保持原样——拒收感知不是新增的常态话术。

    拒收感知只该在有拒收可感知时出现；把导语写死进文案会稀释等待项本来的
    信息（缺什么、怎么提）。
    """
    pending = om.pending_proposal(
        {"op_state": om.CANDIDATE_EDIT},
        edit_refusal=None,
    )
    assert pending is not None and pending.action == "op.edit"
    assert "被拒收" not in pending.why
    assert "先核一眼口径" in pending.why


def test_profile_ready_requires_both_csv_kinds():
    """默认五件套齐而 PipeUtilization 缺时不得进编辑段。"""
    blocked = decide(
        om.OP_BASELINE,
        scope_present=True,
        baseline_present=True,
        msopprof_present=True,
        profile_has_pipe_csv=False,
    )
    assert blocked is None or blocked.target != om.CANDIDATE_EDIT
    ready = decide(
        om.OP_BASELINE,
        scope_present=True,
        baseline_present=True,
        msopprof_present=True,
        profile_has_pipe_csv=True,
    )
    assert ready is not None and ready.target == om.CANDIDATE_EDIT


def test_profile_rejects_after_retries_exhausted():
    """重采耗尽判 REJECT：问题不在偶发因素。"""
    decision = decide(
        om.OP_BASELINE,
        completed_kinds=["op.msopprof"],
        profile_retries=om.MAX_PROFILE_RETRIES,
        scope_present=True,
        baseline_present=True,
        msopprof_present=False,
        profile_has_pipe_csv=False,
    )
    assert decision is not None and decision.target == om.REJECT


def test_edit_stays_while_the_session_has_not_committed():
    """会话还没交提交物时停留，不按"未通过"处理。

    编辑段主场在会话：改-测循环在一场内完成，控制面只认提交物（patch+读数）。
    「会话没跑完」与「跑完而不合格」可区分，精度未过的拒收发生在提交门。
    """
    assert decide(om.CANDIDATE_EDIT) is None


# ------------------------------------------------- 诚实负结果申报、结论门禁


def test_declared_negative_requires_mechanism_closure():
    """申报负结果（declared）而机制清单未收口时停留——判弃要带证据链。

    四段收敛把「申报放弃」从 stop_eval 动作词表挪进编辑段分支：op.edit 被申报
    为负结果（op_negative_result）时，收口判定读 plan 的机制清单
    （``mechanism_closure(op_plan)``——remaining_mechanisms 清空、
    exhausted_mechanisms 带证据）才判弃。未收口＝「还没试完」，机器不做 agent
    的结论——此前这路靠 OT-7 假值兜着，门撤后必须显式。取数口与提交门同源。
    """
    stalled = decide(
        om.CANDIDATE_EDIT,
        op_negative_result=True,
        op_plan={"remaining_mechanisms": ["双缓冲"]},
    )
    assert stalled is None
    no_evidence = decide(
        om.CANDIDATE_EDIT,
        op_negative_result=True,
        op_plan={"exhausted_mechanisms": ["双缓冲"]},  # 裸字符串＝证伪没带证据
    )
    assert no_evidence is None
    decision = decide(
        om.CANDIDATE_EDIT,
        op_negative_result=True,
        op_plan={
            "exhausted_mechanisms": [
                {"mechanism": "双缓冲", "evidence": "实测 -2.1%"}
            ]
        },
        edit_round=2,
    )
    assert decision is not None and decision.target == om.REJECT
    assert decision.reason == om.OpReason.REJECT_DECLARED_NEGATIVE


# ------------------------------------------------------- 生效门（生效门批件）


def test_effectiveness_failure_rejects_env_or_build_with_detail():
    """生效门批件：判负在案＝编辑没进被测栈——直出 REJECT_ENV_OR_BUILD
    （env_or_build 可复活），detail 带判负行的拒文（期望件＋加载账摘录）。

    M1 病灶的子状态面：vendor 同名份顶账、主派件没换，读数盖旧栈——这种
    编辑进审查，正负号判在错误的地基上。判据全机器事实（metrics_json 的
    failure_stage 落库标记），零申报面。
    """
    decision = decide(
        om.CANDIDATE_EDIT,
        patch_present=True,
        effectiveness_failed=True,
        effectiveness_detail="生效门判负：期望件 op_api/lib/libopapi_nn.so 未在"
        "加载账命中——实际加载账（前 1 条）：/x/opp/vendors/libopapi_nn.so",
    )
    assert decision is not None and decision.target == om.REJECT
    assert decision.reason == om.OpReason.REJECT_ENV_OR_BUILD
    assert "生效门判负" in decision.detail
    assert "libopapi_nn.so" in decision.detail  # 复活材料随 detail 透传


def test_declared_negative_takes_precedence_over_effectiveness_failure():
    """门序：⑥e 申报先于生效门——「编辑无法生效＋机制穷尽」的诚实判弃是
    ⑥e 的正形（run #2 先例），不吃提交门硬拒收。"""
    decision = decide(
        om.CANDIDATE_EDIT,
        op_negative_result=True,
        op_plan={
            "exhausted_mechanisms": [
                {"mechanism": "改内核路由", "evidence": "注入面判死"}
            ]
        },
        effectiveness_failed=True,
    )
    assert decision is not None and decision.target == om.REJECT
    assert decision.reason == om.OpReason.REJECT_DECLARED_NEGATIVE


def test_negative_declaration_reads_the_explicit_field_not_converged(tmp_path):
    """钉（字段分家，1.95 round-5 误杀的冻结面复刻）：⑥e 只认
    declared_negative 的显式申报，不再从 converged=false 推断——「还在不在
    干活」与「是否申报负结果」是两个概念，旧契约一个布尔承载两义、两个
    方向各咬一次真机（写 true 锁派发成四面死环；redirect 环里诚实写
    false 被当申报，烧掉 +6.164% 达标候选）。converged=false 而申报键缺席
    ＝中间态交卷，op_negative_result 必须为 False。
    """
    base = tmp_path / "tuning" / "demo_op"
    base.mkdir(parents=True)
    result_path = base.parent / "tuning_result.json"

    # round-5 现场形：redirect 环内诚实的工作态交卷（converged=false、无申报）
    result_path.write_text(
        json.dumps({"converged": False, "op": "demo_op"}), encoding="utf-8"
    )
    inputs = om.freeze_op_inputs(base, op_state=om.CANDIDATE_EDIT, edit_round=2)
    assert inputs["op_negative_result"] is False  # 修前＝True（被当申报烧掉）

    # 显式申报在场：申报键才落真
    result_path.write_text(
        json.dumps(
            {"converged": True, "declared_negative": True, "op": "demo_op"}
        ),
        encoding="utf-8",
    )
    inputs = om.freeze_op_inputs(base, op_state=om.CANDIDATE_EDIT, edit_round=2)
    assert inputs["op_negative_result"] is True


def test_qualified_candidate_with_closed_list_is_not_burned_by_work_state():
    """钉（round-5 误杀的判定面复刻）：机制清单收口＋达标 patch 在场，只要
    没有显式申报（op_negative_result 缺席），⑥e 不烧——patch 直达审查。
    三因合谋的旧形态（converged=false＋清单默认收口＋快照里 +6.164% 全在
    场门不看）在分家后结构性不可能再触发负结果出口。
    """
    decision = decide(
        om.CANDIDATE_EDIT,
        patch_present=True,
        op_plan={
            "exhausted_mechanisms": [
                {"mechanism": "流水重排", "evidence": "实测 +6.164% 后仍 redirect"}
            ]
        },
        edit_round=2,
    )
    assert decision is not None and decision.target == om.CRITIC_GATE
    assert decision.reason == om.OpReason.PATCH_READY


def test_effectiveness_failure_blocks_patch_from_reaching_critic(monkeypatch):
    """门序：生效门先于进审查——patch 到达 OT-8 而测量地基是旧栈＝正负号判
    错地基。轮次耗尽（预算终局）先于生效门：候选已死，拒因取更准的那个。"""
    blocked = decide(
        om.CANDIDATE_EDIT,
        patch_present=True,
        effectiveness_failed=True,
        effectiveness_detail="…",
    )
    assert blocked is not None and blocked.target == om.REJECT
    assert blocked.reason == om.OpReason.REJECT_ENV_OR_BUILD
    # 轮数上限缺省不设（11-07 候裁②）：本用例钉门序，须显式装回帽
    monkeypatch.setattr(om, "MAX_EDIT_ROUNDS", 8)
    exhausted = decide(
        om.CANDIDATE_EDIT,
        edit_round=om.MAX_EDIT_ROUNDS + 1,
        effectiveness_failed=True,
    )
    assert exhausted is not None and exhausted.target == om.REJECT
    assert exhausted.reason == om.OpReason.REJECT_EXHAUSTED


def _measure_row(
    kind: str, status: str, ts: str, *, op: str = "Demo", metrics: Any = None
) -> dict[str, Any]:
    """出：生效门取数笔消费的任务行形态（params/metrics 都是 JSON 串）。"""
    return {
        "kind": kind,
        "status": status,
        "round_no": 1,
        "params_json": json.dumps({"op": op}),
        "metrics_json": json.dumps(metrics or {}),
        "error": "生效门判负：期望件 X 未在加载账命中\n实际加载账（前 1 条）：/x/y.so",
        "finished_at": ts,
    }


def test_effectiveness_failure_account_clears_on_later_success():
    """清账语义：同 kind 后续成功行即清——修环境重测过的编辑不背旧账；
    精度/性能两腿各清各的（精度过了、性能判负，编辑仍不进审查）。"""
    fail_acc = _measure_row(
        "op.accuracy", "failed", "10:00", metrics={"failure_stage": "effectiveness"}
    )
    ok_acc = _measure_row("op.accuracy", "succeeded", "11:00")
    fail_perf = _measure_row(
        "op.perf", "failed", "12:00", metrics={"failure_stage": "effectiveness"}
    )
    detail = om.effectiveness_failure(
        [fail_acc, fail_perf], [ok_acc], "Demo", round_no=1
    )
    # detail＝error_tail（末行＝加载账行，复活材料）
    assert detail is not None and "/x/y.so" in detail  # 性能腿的账还在
    ok_perf = _measure_row("op.perf", "succeeded", "13:00")
    assert (
        om.effectiveness_failure(
            [fail_acc, fail_perf], [ok_acc, ok_perf], "Demo", round_no=1
        )
        is None
    )


def test_effectiveness_failure_scopes_round_op_and_stage():
    """取数域：跨轮不追、跨候选不追、非生效门的测量失败（rebuild 阶段等）
    不入账——量具自己的病归窗面管，判负候选不是它们的出口。"""
    other_round = _measure_row(
        "op.perf", "failed", "12:00", metrics={"failure_stage": "effectiveness"}
    )
    other_round["round_no"] = 2
    other_op = _measure_row(
        "op.perf",
        "failed",
        "12:00",
        op="Other",
        metrics={"failure_stage": "effectiveness"},
    )
    rebuild_stage = _measure_row(
        "op.perf", "failed", "12:00", metrics={"failure_stage": "rebuild"}
    )
    no_metrics = _measure_row("op.perf", "failed", "12:00", metrics={})
    assert om.effectiveness_failure([other_round], [], "Demo", round_no=1) is None
    assert om.effectiveness_failure([other_op], [], "Demo", round_no=1) is None
    assert om.effectiveness_failure([rebuild_stage], [], "Demo", round_no=1) is None
    assert om.effectiveness_failure([no_metrics], [], "Demo", round_no=1) is None
    # 非生效门失败发生在后不清账：最新生效门陈述仍是在案的机器事实
    eff = _measure_row(
        "op.perf", "failed", "10:00", metrics={"failure_stage": "effectiveness"}
    )
    later_rebuild = _measure_row(
        "op.perf", "failed", "11:00", metrics={"failure_stage": "rebuild"}
    )
    assert (
        om.effectiveness_failure([eff, later_rebuild], [], "Demo", round_no=1)
        is not None
    )


def test_critic_absent_verdict_blocks_rather_than_passes():
    """没有 verdict 时停留，不放行——**无 verdict 不可进 REDEPLOY**。"""
    assert decide(om.CRITIC_GATE) is None


def test_critic_timeout_is_treated_as_reject():
    """审查超时按 reject：拿不到结论时默认不合入，而不是默认合入。

    超时在执行器侧即落 reject verdict（执行器层已钉：超时 → critic.json
    reject + timed_out 标记）——到达机器时就是一份 reject 的 critic.json，
    走通用 reject 边，超时来源留在 rationale 里随 detail 透传。机器侧曾单设
    ``critic_timed_out`` 超时分支，键无写方、永不触发（真机 #5 除误导）。
    "拿不到结论默认不合入"的取向不变：与缺稳定性指标判不稳同理，没测到
    不等于测到没有。
    """
    decision = decide(
        om.CRITIC_GATE,
        critic_verdict="reject",
        critic_rationale="审查调用超时，按 reject 处理",
    )
    assert decision is not None and decision.target == om.REJECT
    assert decision.reason == om.OpReason.REJECT_CRITIC
    assert "超时" in decision.detail


@pytest.mark.parametrize("verdict", ["approve", "advise"])
def test_critic_approve_or_advise_accepts(verdict):
    """approve 与 advise 都放行；advise 的保留意见进理由，不阻止合入。"""
    decision = decide(om.CRITIC_GATE, critic_verdict=verdict)
    assert decision is not None and decision.target == om.ACCEPT


def test_critic_redirect_returns_to_edit_with_the_direction():
    """redirect 带改进方向回改码，并计入迭代轮次预算。"""
    decision = decide(
        om.CRITIC_GATE, critic_verdict="redirect", critic_rationale="换成双缓冲"
    )
    assert decision is not None and decision.target == om.CANDIDATE_EDIT
    assert "双缓冲" in decision.detail


# ------------------------------------- 收口扣押面（11-04 批，run #1 事故刀）


class _TaskDoneStore:
    """unresolved_contract_kinds 的最小行迭代面：只实现它消费的
    ``events(event_type=...)``——判定纯走事件流（成败两态全有），真 store
    的双写细节（SQLite/jsonl）不在本测试面。行形态与 dispatcher 落的
    ``task_done`` 一致：顶层 phase/round_no＋payload kind/status/error_class。"""

    def __init__(self, rows: list[dict[str, Any]]):
        self._rows = rows

    def events(self, event_type: str = "", **_: Any) -> list[dict[str, Any]]:
        return [r for r in self._rows if r["type"] == event_type]


def _task_done(
    seq: int,
    kind: str,
    *,
    phase: str = "operator_tuning",
    round_no: int = 1,
    status: str = "failed",
    error_class: str | None = "contract_violation",
) -> dict[str, Any]:
    return {
        "type": "task_done",
        "seq": seq,
        "phase": phase,
        "round_no": round_no,
        "payload": {"kind": kind, "status": status, "error_class": error_class},
    }


def test_unresolved_contract_kinds_scopes_and_clearing():
    """B 面·欠账判定：契约拒后同 kind 无后续成功＝欠账；后续成功＝清账。

    判据全机器事实（task_done 事件流）：良性对照＝op.plan 首提形式拒、重提
    过门（27B r002 真机形态——同 kind 后续成功不欠）；欠账形态＝机器说过
    「这份交付不合契约」而会话收工时仍没被满足（run #1：op.edit 先测后提
    拒、agent 未走 in-error 恢复即 ok:true 262 turns 收工）。blocked/
    needs_intervention 不入账：那是要人的墙，不是会话欠的契约。判定域
    (phase, round)——跨轮不追，新轮重测即新账。
    """
    store = _TaskDoneStore(
        [
            _task_done(1, "op.edit"),  # 契约拒（run #1 正形态）
            _task_done(2, "op.plan"),  # 契约拒
            _task_done(3, "op.plan", status="succeeded", error_class=None),  # 清账
            _task_done(4, "op.edit", phase="attribution"),  # 越域不串
            _task_done(5, "op.baseline", round_no=2),  # 越轮不串
            _task_done(6, "op.msopprof", error_class="needs_intervention"),  # 要人墙
        ]
    )
    assert om.unresolved_contract_kinds(store, "operator_tuning", 1) == ["op.edit"]
    # 清账形态：同 kind 契约拒后续又成功＝不欠
    assert "op.plan" not in om.unresolved_contract_kinds(store, "operator_tuning", 1)
    # 空现场：无欠账
    assert om.unresolved_contract_kinds(_TaskDoneStore([]), "operator_tuning", 1) == []


def test_closure_withholds_reason_paths():
    """收口扣押面·判据与路面：三条事实各扣各的路面，非空＝该路面不得烧。

    - B（契约欠账）→ sign/critic 两路：正负号与审查都以账清为前提
    - C（无章读数）→ sign/critic 两路：该编辑从未被机器测过，判据无测量
      基础；no_edit 形（指纹 None 恒不匹配）同样扣
    - A（未受审）→ 仅 critic 路；判据**两键合缺**：历史版在场＝审面真开过
      （r002 serial 6 翻轮后收口形），只认键控版会把「审后否决」误扣成
      「未受审」而永卡
    """
    # 全清：不扣
    assert (
        om.closure_withholds(
            {"perf_measured": True, "critic_verdict": "reject"}
        )
        == []
    )
    # B：欠账扣两路
    reasons = om.closure_withholds(
        {
            "op_unresolved_contracts": ("op.edit",),
            "perf_measured": True,
            "critic_verdict": "reject",
        }
    )
    assert [path for path, _ in reasons] == ["sign", "critic"]
    assert "契约未清" in reasons[0][1]
    # C：无章读数扣两路（critic 在场也不放过：被审的东西必须真的测过）
    reasons = om.closure_withholds({"critic_verdict": "reject"})
    assert [path for path, _ in reasons] == ["sign", "critic"]
    assert "perf 章" in reasons[0][1]
    # A：审面两键合缺仅扣 critic 路（有章读数、无欠账）
    reasons = om.closure_withholds({"perf_measured": True})
    assert [path for path, _ in reasons] == ["critic"]
    assert "审面从未开过" in reasons[0][1]
    # A 负例：历史版在场＝审过，不扣（翻轮后收口形不永卡）
    assert (
        om.closure_withholds(
            {"perf_measured": True, "critic_latest_verdict": "reject"}
        )
        == []
    )


def test_pending_proposal_accept_withholds_render_recovery():
    """pending·终态扣压分支：ACCEPT 带欠账时不再渲染等交卷，改递恢复路径。

    run #1 的烧点在谓词（交卷后判 REJECT_CRITIC），本分支把恢复路径提前到
    交卷前——agent 在交卷前就被递到「先测后提/跑审/清契约」。**只挂 ACCEPT
    路**：REJECT 终态不再消费任何新提案（扣压文案叫它去落章/跑审是它做不到
    的事），唯一合法动作是交卷（converged=false 走 ⑥e 判弃出口、谓词层
    :968 豁免不经过扣压）；⑥e 申报（op_negative_result）的 ACCEPT 形同豁免。
    """
    common = {"op_state": om.ACCEPT, "perf_measured": True, "critic_verdict": "approve"}
    pending = om.pending_proposal(
        {**common, "op_unresolved_contracts": ("op.edit",)},
        edit_refusal=None,
    )
    assert pending is not None
    assert "补齐收口前提" in pending.action
    assert "closure withheld" in pending.why
    assert "⑥e" in pending.why
    # REJECT 终态：照旧渲染交卷指引——扣压文案在此是误导
    pending = om.pending_proposal(
        {
            "op_state": om.REJECT,
            "op_unresolved_contracts": ("op.edit",),
            "perf_measured": True,
            "critic_verdict": "reject",
        },
        edit_refusal=None,
    )
    assert pending is not None and "SUBMIT_RESULT" in pending.action
    # ⑥e 豁免：ACCEPT＋converged=false 申报＝诚实负结果出口，不扣
    pending = om.pending_proposal(
        {**common, "op_negative_result": True},
        edit_refusal=None,
    )
    assert pending is not None and "SUBMIT_RESULT" in pending.action


def test_edit_rounds_are_capped(monkeypatch):
    """迭代轮数上限是显式机制：设了整数，超出即按"机制耗尽"收——继续试下去
    边际收益递减，而每轮都占着卡。"""
    monkeypatch.setattr(om, "MAX_EDIT_ROUNDS", 2)
    decision = decide(om.CANDIDATE_EDIT, edit_round=3)
    assert decision is not None and decision.target == om.REJECT
    assert decision.reason == om.OpReason.REJECT_EXHAUSTED


def test_edit_rounds_default_to_uncapped():
    """缺省不设（11-07 候裁②「和skill保持一致」：skill 线 Step 7 无数值帽，
    停止只靠 stop_eval 四条件）——不设帽时轮次再深也不因轮数判弃，判定面
    对深迭代如实返回"未完成"而非耗尽。"""
    assert om.MAX_EDIT_ROUNDS is None
    assert decide(om.CANDIDATE_EDIT, edit_round=99) is None


# ------------------------------------------------------------- 冻结输入


def test_freeze_reads_products_into_flat_facts(tmp_path):
    """冻结把产物读成扁平事实，可 JSON 序列化故能随事件落盘。

    BOUND_ANALYSIS 撤后 freeze 不再读 bound.json（判读走会话工具），此处
    钉的是四段收敛后仍在消费的键：锚点、提交物指纹、critic 键控。
    """
    base = tmp_path / "tuning" / "demo_op"
    (base / "rounds" / "1").mkdir(parents=True)
    (base / "scope.json").write_text("{}", encoding="utf-8")
    (base / "rounds" / "1" / "patch.diff").write_text(
        "diff --git a/x b/x\n", encoding="utf-8"
    )
    (base / "rounds" / "1" / "edit.json").write_text(
        json.dumps({"variable": "v1"}), encoding="utf-8"
    )
    # 实测产物带章（真机 #1）：章由 patch+edit 算，对不上账即视同不在
    (base / "rounds" / "1" / "accuracy.json").write_text(
        json.dumps(
            {
                "pass": True,
                "measured_diff_sha256": om.round_edit_fingerprint(
                    base / "rounds" / "1"
                ),
            }
        ),
        encoding="utf-8",
    )
    # critic 按 edit_round 键控：对上账才进冻结面（错轮的旧审不顶门）
    (base / "critic.json").write_text(
        json.dumps({"verdict": "approve", "edit_round": 1, "rationale": "收益稳定"}),
        encoding="utf-8",
    )
    inputs = om.freeze_op_inputs(base, op_state=om.CANDIDATE_EDIT, edit_round=1)
    assert inputs["scope_present"] is True
    assert inputs["patch_present"] is True
    assert inputs["accuracy_pass"] is True
    assert inputs["critic_present"] is True
    assert inputs["critic_verdict"] == "approve"
    json.dumps(inputs)  # 可序列化即通过


def test_freeze_tolerates_missing_products(tmp_path):
    """产物缺失时各项为假而不抛——冻结失败会让整个子状态机停摆。"""
    inputs = om.freeze_op_inputs(
        tmp_path / "nope", op_state=om.OP_BASELINE, edit_round=1
    )
    assert inputs["scope_present"] is False and inputs["baseline_present"] is False


def test_freeze_checks_the_pipe_utilization_csv(tmp_path):
    """freeze 区分「有 CSV」与「有 bound_analyzer 要的那份 CSV」。

    真机 115 round 2：默认五件套 20 个 CSV 全在场，msopprof_present 真——
    但全库无 PipeUtilization*。文件名带时间戳每 launch 一份，通配搜索与
    bound_analyzer 脚本的自动搜索同一写法。
    """
    msopprof = tmp_path / "msopprof"
    msopprof.mkdir()
    inputs = om.freeze_op_inputs(
        tmp_path, op_state=om.OP_BASELINE, edit_round=1
    )
    assert inputs["msopprof_present"] is False
    assert inputs["profile_has_pipe_csv"] is False

    # 默认五件套：有 CSV（msopprof_present 真），无契约输入（OT-3b 假）
    (msopprof / "operator_details.csv").write_text("x\n", encoding="utf-8")
    inputs = om.freeze_op_inputs(tmp_path, op_state=om.OP_BASELINE, edit_round=1)
    assert inputs["msopprof_present"] is True
    assert inputs["profile_has_pipe_csv"] is False

    # 带时间戳的契约输入落地（子目录也算——msprof 输出树）
    (msopprof / "rank0").mkdir()
    (msopprof / "rank0" / "PipeUtilization_20261028_120000.csv").write_text(
        "y\n", encoding="utf-8"
    )
    inputs = om.freeze_op_inputs(tmp_path, op_state=om.OP_BASELINE, edit_round=1)
    assert inputs["profile_has_pipe_csv"] is True


# ------------------------------------------------------------- 执行器


class FakeScripts:
    """假脚本执行器：记录调用并按预设返回。"""

    def __init__(self, output: Any = None, ok: bool = True) -> None:
        self.calls: list[tuple[str, str, list[str]]] = []
        self.output = output
        self.ok = ok

    def run(self, skill, script, args, **kwargs):
        self.calls.append((skill, script, list(args)))
        result = type(
            "R",
            (),
            {
                "ok": self.ok,
                "output": self.output,
                "error_summary": lambda self: "假失败",
            },
        )()
        output_path = kwargs.get("output_path")
        if output_path is not None and self.output is not None:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            Path(output_path).write_text(
                json.dumps(self.output, ensure_ascii=False), encoding="utf-8"
            )
        return result

    def _executor(self, argv, cwd=None, env=None, timeout=0):
        self.calls.append(("<direct>", argv[0] if argv else "", list(argv)))
        # 基准命令的输出要带一个可被 timing_regex / timing_json_field 读出的耗时：
        # **result_saver 只记录不测量**，耗时得从这条命令的输出里来
        return (0 if self.ok else 1), "kernel_avg_us=336.6\n", "stderr"


def run_action(func, tmp_path, params, **deps_kwargs):
    """入：``func`` 执行器、``params`` 动作参数。出：``(结果, deps)``。"""
    run_dir = tmp_path / "tuner-demo"
    run_dir.mkdir(exist_ok=True)
    deps = ExecutorDeps(run_dir=run_dir, **deps_kwargs)
    task = Task(task_id="t1", kind="op.x", params=params)
    return func(RunnerContext(task=task, run_dir=run_dir, extra={}), deps), deps


def test_baseline_refuses_without_real_shapes(tmp_path):
    """缺实际调用 shape 清单即判失败。

    基线、采集与精度套三处同用这组目标用例；用 smoke shape 建的基线会让三处**错得
    一致**，而错得一致不会有任何一步报错。
    """
    result, _ = run_action(
        op_exec.baseline,
        tmp_path,
        {"op": "demo", "round_no": 1},
        scripts=FakeScripts(),
    )
    assert result.status == "failed" and "smoke shape" in result.error


def test_baseline_writes_scope_with_timing(tmp_path):
    """scope 落盘且含计时口径——后续各轮从它读回，保证口径一致。"""
    result, deps = run_action(
        op_exec.baseline,
        tmp_path,
        {
            "op": "demo",
            "round_no": 1,
            "shapes_topn": [["8,157", "int64"]],
            "warmup": 10,
            "repeat": 100,
            "soc": "a2",
            # 基准命令由提案给、控制面执行；耗时读法二选一
            "benchmark_command": ["python", "bench.py"],
            "timing_regex": r"kernel_avg_us=([0-9.]+)",
        },
        scripts=FakeScripts(),
    )
    assert result.ok
    scope = json.loads(
        (deps.run_dir / "round-1" / "tuning" / "demo" / "scope.json").read_text(
            encoding="utf-8"
        )
    )
    # 计时方法用脚本词表里的 event（此前写的 npu_event 不在词表内，复测那一步才报错）
    assert scope["timing"] == {"method": "event", "warmup": 10, "repeat": 100}


def test_perf_reads_timing_back_from_scope(tmp_path):
    """microbench 的口径从 scope.json 读回，不由调用方另给。

    口径不同的两个数相减得到的不是收益。
    """
    run_dir = tmp_path / "tuner-demo"
    base = run_dir / "round-1" / "tuning" / "demo"
    base.mkdir(parents=True)
    (base / "scope.json").write_text(
        json.dumps(
            {
                "timing": {"method": "npu_event", "warmup": 7, "repeat": 70},
                "soc": "a2",
                "mode": "board",
                # 基准命令也冻结在 scope 里：换一条命令测出来的两个数同样不可比
                "benchmark_command": ["python", "bench.py"],
                "timing_regex": r"kernel_avg_us=([0-9.]+)",
            }
        ),
        encoding="utf-8",
    )
    scripts = FakeScripts()
    deps = ExecutorDeps(run_dir=run_dir, scripts=scripts)
    task = Task(
        task_id="t1",
        kind="op.perf",
        params={"op": "demo", "round_no": 1, "edit_round": 2},
    )
    result = op_exec.perf(RunnerContext(task=task, run_dir=run_dir, extra={}), deps)
    assert result.ok
    args = scripts.calls[-1][2]
    assert "--warmup" in args and "7" in args
    assert "--repeat" in args and "70" in args


def test_perf_stamps_the_edit_it_measures(tmp_path):
    """perf 落盘带编辑指纹（真机 #1）：测量开始前抄盘上编辑的章——同轮再次

    落盘后，旧读数按指纹对账不再顶新编辑的门。章在跑基准**前**取：测量中途
    落盘的新编辑抢不走这份读数的归属。
    """
    run_dir = tmp_path / "tuner-demo"
    base = run_dir / "round-1" / "tuning" / "demo"
    base.mkdir(parents=True)
    (base / "scope.json").write_text(
        json.dumps(
            {
                "timing": {"method": "npu_event", "warmup": 7, "repeat": 70},
                "soc": "a2",
                "mode": "board",
                "benchmark_command": ["python", "bench.py"],
                "timing_regex": r"kernel_avg_us=([0-9.]+)",
            }
        ),
        encoding="utf-8",
    )
    rd = base / "rounds" / "2"
    rd.mkdir(parents=True)
    # 触面 x.py（纯 .py）：刀8 预量重建环对非 .py 触面会先编译进栈——本测试
    # 钉的是盖章归属，用 .py 触面走免编译路径即可
    (rd / "patch.diff").write_text("diff --git a/x.py b/x.py\n", encoding="utf-8")
    (rd / "edit.json").write_text(
        json.dumps({"variable": "v1", "untracked_not_in_diff": []}),
        encoding="utf-8",
    )
    deps = ExecutorDeps(run_dir=run_dir, scripts=FakeScripts())
    task = Task(
        task_id="t1",
        kind="op.perf",
        params={"op": "demo", "round_no": 1, "edit_round": 2},
    )
    result = op_exec.perf(RunnerContext(task=task, run_dir=run_dir, extra={}), deps)
    assert result.ok, result.error
    marker = json.loads((rd / "perf.json").read_text(encoding="utf-8"))
    assert marker["measured_diff_sha256"] == om.round_edit_fingerprint(rd)


def test_perf_refuses_without_scope(tmp_path):
    """没有 scope.json 就不跑——口径无从对齐。"""
    result, _ = run_action(
        op_exec.perf,
        tmp_path,
        {"op": "demo", "round_no": 1, "edit_round": 1},
        scripts=FakeScripts(),
    )
    assert result.status == "failed" and "口径" in result.error


def test_accuracy_failure_is_a_business_result_not_a_task_failure(tmp_path):
    """精度不通过落盘为业务结论，任务本身算成功。

    任务失败只指"测试没跑成"；把业务结论报成任务失败，子状态机就无从路由。
    """
    result, deps = run_action(
        op_exec.accuracy,
        tmp_path,
        {"op": "demo", "round_no": 1, "edit_round": 1, "command": ["pytest"]},
        scripts=FakeScripts(ok=False),
    )
    assert result.ok  # 任务成功
    payload = json.loads(
        (
            deps.run_dir
            / "round-1"
            / "tuning"
            / "demo"
            / "rounds"
            / "1"
            / "accuracy.json"
        ).read_text(encoding="utf-8")
    )
    assert payload["pass"] is False  # 业务结论为未通过


def test_accuracy_refuses_to_invent_a_command(tmp_path):
    """没给精度命令就不跑——容差只能来自工程现有测试，不得由控制面臆造。"""
    result, _ = run_action(
        op_exec.accuracy,
        tmp_path,
        {"op": "demo", "round_no": 1, "edit_round": 1},
        scripts=FakeScripts(),
    )
    assert result.status == "failed" and "臆造" in result.error


def test_accuracy_stamps_the_edit_it_measures(tmp_path):
    """accuracy 落盘带编辑指纹（真机 #1）：精度结论归属于跑测试那一刻的编辑。"""
    run_dir = tmp_path / "tuner-demo"
    rd = run_dir / "round-1" / "tuning" / "demo" / "rounds" / "1"
    rd.mkdir(parents=True)
    # 触面 x.py（纯 .py）：刀8 预量重建环对非 .py 触面会先编译进栈——本测试
    # 钉的是盖章归属，用 .py 触面走免编译路径即可
    (rd / "patch.diff").write_text("diff --git a/x.py b/x.py\n", encoding="utf-8")
    (rd / "edit.json").write_text(
        json.dumps({"variable": "v1", "untracked_not_in_diff": []}),
        encoding="utf-8",
    )
    result, _ = run_action(
        op_exec.accuracy,
        tmp_path,
        {"op": "demo", "round_no": 1, "edit_round": 1, "command": ["pytest"]},
        scripts=FakeScripts(),
    )
    assert result.ok
    payload = json.loads((rd / "accuracy.json").read_text(encoding="utf-8"))
    assert payload["measured_diff_sha256"] == om.round_edit_fingerprint(rd)


def test_critic_without_reviewer_rejects(tmp_path):
    """未接入审查者时落 reject——**降级拦截，不是降级放行**。"""
    result, deps = run_action(
        op_exec.critic,
        tmp_path,
        {"op": "demo", "round_no": 1},
        scripts=FakeScripts(),
    )
    assert result.ok and result.metrics["critic_verdict"] == "reject"
    payload = json.loads(
        (deps.run_dir / "round-1" / "tuning" / "demo" / "critic.json").read_text(
            encoding="utf-8"
        )
    )
    assert "默认不合入" in payload["rationale"]


def test_critic_timeout_is_recorded_as_reject(tmp_path):
    """审查超时落 reject 并标记 timed_out——标记留痕供复盘区分超时与结论性
    拒绝，子状态机不消费它（超时到达机器时即已是 reject verdict）。"""

    def slow(evidence, timeout):
        raise TimeoutError("审查超时")

    result, deps = run_action(
        op_exec.critic,
        tmp_path,
        {"op": "demo", "round_no": 1},
        scripts=FakeScripts(),
        critic=slow,
    )
    payload = json.loads(
        (deps.run_dir / "round-1" / "tuning" / "demo" / "critic.json").read_text(
            encoding="utf-8"
        )
    )
    assert payload["verdict"] == "reject" and payload["timed_out"] is True


def test_critic_timeout_default_none_and_explicit_passthrough(tmp_path):
    """审查超时缺省不设（11-07 候裁⑤「和skill保持一致」：skill 线评审在
    agent 会话内完成、无机器超时）；显式 ``timeout_sec`` 原样到审查者——
    双向对照：缺省 None／显式数值。"""

    seen: list[float | None] = []

    def recorder(evidence, timeout):
        seen.append(timeout)
        return {"verdict": "approve", "rationale": "ok"}

    for params in ({}, {"timeout_sec": 99}):
        result, _ = run_action(
            op_exec.critic,
            tmp_path,
            {"op": "demo", "round_no": 1, **params},
            scripts=FakeScripts(),
            critic=recorder,
        )
        assert result.ok and result.metrics["critic_verdict"] == "approve"
    assert seen == [None, 99.0]


def test_critic_out_of_vocabulary_verdict_becomes_reject(tmp_path):
    """审查返回词表外的结论时按 reject，并把原文留在理由里。

    词表外的取值无法被门禁解读；当成通过是最危险的默认。
    """
    result, deps = run_action(
        op_exec.critic,
        tmp_path,
        {"op": "demo", "round_no": 1},
        scripts=FakeScripts(),
        critic=lambda evidence, timeout: {"verdict": "looks_fine", "rationale": "挺好"},
    )
    payload = json.loads(
        (deps.run_dir / "round-1" / "tuning" / "demo" / "critic.json").read_text(
            encoding="utf-8"
        )
    )
    assert payload["verdict"] == "reject" and "looks_fine" in payload["rationale"]


def test_critic_approve_is_recorded(tmp_path):
    """正常 approve 原样落盘，供 OT-8 消费。"""
    result, deps = run_action(
        op_exec.critic,
        tmp_path,
        {"op": "demo", "round_no": 1},
        scripts=FakeScripts(),
        critic=lambda evidence, timeout: {
            "verdict": "approve",
            "rationale": "证据完整",
        },
    )
    assert result.metrics["critic_verdict"] == "approve"


def test_critic_collects_declared_review_materials(tmp_path):
    """审查补充材料双声明面（B'，第五案）：edit.json 的 materials 与
    tuning_result 的 artifacts 两面声明、实存才进证据包——写侧「供重审直接
    取用」曾到不了审查者（27B r002 redirect #2 写×读不相交）。artifacts 的
    字符串与 {path: …} 字典两种登记形态都认；挪走的声明如实跳过。"""
    seen: dict = {}
    run_dir = tmp_path / "tuner-demo"  # run_action 的 run_dir 形态
    material = run_dir / "round-1" / "tuning" / "demo" / "accuracy_covers.md"
    material.parent.mkdir(parents=True, exist_ok=True)
    material.write_text("覆盖链证明\n", encoding="utf-8")
    edit_record = (
        run_dir / "round-1" / "tuning" / "demo" / "rounds" / "1" / "edit.json"
    )
    edit_record.parent.mkdir(parents=True, exist_ok=True)
    edit_record.write_text(
        json.dumps({"materials": ["round-1/tuning/demo/accuracy_covers.md"]}),
        encoding="utf-8",
    )
    (run_dir / "round-1" / "tuning").mkdir(parents=True, exist_ok=True)
    (run_dir / "round-1" / "tuning" / "tuning_result.json").write_text(
        json.dumps(
            {
                "artifacts": [
                    {"path": "round-1/tuning/demo/perf_caliber.md"},
                    "round-1/tuning/demo/handover_notes.md",
                    {"path": "round-1/tuning/demo/gone.md"},
                ]
            }
        ),
        encoding="utf-8",
    )
    for rel in (
        "round-1/tuning/demo/perf_caliber.md",
        "round-1/tuning/demo/handover_notes.md",
    ):
        (run_dir / rel).write_text("材料\n", encoding="utf-8")

    def capture(evidence, timeout):
        seen["evidence"] = list(evidence)
        return {"verdict": "approve", "rationale": "证据完整"}

    result, deps = run_action(
        op_exec.critic,
        tmp_path,
        {"op": "demo", "round_no": 1, "edit_round": 1},
        scripts=FakeScripts(),
        critic=capture,
    )
    assert result.ok, result.error
    joined = str(seen["evidence"])
    assert "accuracy_covers.md" in joined  # edit.json materials 面
    assert "perf_caliber.md" in joined  # artifacts 字典形态
    assert "handover_notes.md" in joined  # artifacts 字符串形态
    assert "gone.md" not in joined  # 挪走的声明如实跳过——实存才收


def test_critic_skips_absent_material_declarations(tmp_path):
    """双声明面缺席时证据包照缺省组装——不因声明面缺位整拒（缺件跳过同
    形态），无 materials/artifacts 键的旧形态行为零变化。"""
    seen: dict = {}

    def capture(evidence, timeout):
        seen["evidence"] = list(evidence)
        return {"verdict": "approve", "rationale": "ok"}

    result, deps = run_action(
        op_exec.critic,
        tmp_path,
        {"op": "demo", "round_no": 1, "edit_round": 1},
        scripts=FakeScripts(),
        critic=capture,
    )
    assert result.ok, result.error
    assert seen["evidence"] == []  # 三件结构件皆不在盘、无声明面——照旧空


def test_stop_eval_requires_iteration_state(tmp_path):
    """没有迭代状态就判不了停止准则。"""
    result, _ = run_action(
        op_exec.stop_eval,
        tmp_path,
        {"op": "demo", "round_no": 1},
        scripts=FakeScripts(),
    )
    assert result.status == "failed"


def test_stop_eval_records_the_action(tmp_path):
    """停止准则的结论进指标，供子状态机路由。"""
    result, _ = run_action(
        op_exec.stop_eval,
        tmp_path,
        {"op": "demo", "round_no": 1, "state": {"rounds": []}},
        scripts=FakeScripts(output={"action": "stop", "reason": "converged"}),
    )
    assert result.ok and result.metrics["action"] == "stop"


def test_measurement_actions_are_internal_only():
    """精度与性能不可提案——度量主权。

    那两个数字一旦可由提议方产出，三道门禁就全是自证。
    """
    from msagent.tuner_orchestrator.policy import actions as ac

    for name in ("op.accuracy", "op.perf", "op.baseline", "op.critic", "op.stop_eval"):
        meta = ac.action(name)
        assert meta is not None and not meta.proposable, name


def _state(rounds, *, direction="lower", goal_pct=None, noise=5.0):
    return {
        "operator": "op",
        "baseline_us": 100.0,
        "goal": {
            "metric": "kernel_avg_us",
            "direction": direction,
            "goal_pct": goal_pct,
            "noise_band_pct": noise,
        },
        "rounds": rounds,
    }


def _row(index, *, precision="pass", delta=None, speedup=None):
    return {
        "round": index,
        "mechanism": f"m{index}",
        "precision": precision,
        "delta_pct": delta,
        "in_noise": delta is not None and abs(delta) <= 5.0,
        "after_us": 100.0,
        "speedup_pct": speedup,
    }


def test_qualified_round_requires_a_reached_history():
    """① 保底回桌判据：历史任一轮达标即认——与 goal_reached 同源同形、唯一
    差异是不只看最近一轮（达标后被 redirect 打回、链尾再没摸到线的候选，
    达标事实不蒸发）。"""
    # 链尾未达标、历史轮达标：取历史轮（多达标轮取 speedup 最大者）
    state = _state(
        [
            _row(1, delta=-6.2, speedup=6.2),
            _row(2, delta=-8.5, speedup=8.5),
            _row(3, delta=-0.3, speedup=0.3),
        ]
    )
    qualified = om.qualified_round(state)
    assert qualified is not None and qualified["round"] == 2
    # 全在噪声带内（默认达标线）：无达标轮
    assert om.qualified_round(_state([_row(1, delta=-3.0, speedup=3.0)])) is None


def test_qualified_round_respects_direction_and_threshold():
    """判据方向化、阈值来源两形态（显式目标/噪声带）与 goal_reached 逐字同形。"""
    # higher 方向：数值变大才是改善——正 delta 达标，负 delta 不算
    state = _state([_row(1, delta=6.2, speedup=-6.2)], direction="higher")
    assert om.qualified_round(state)["round"] == 1
    assert om.qualified_round(_state([_row(1, delta=-6.2, speedup=6.2)], direction="higher")) is None
    # 显式目标 10：-8.5 不够线（噪声带 5 才是它的线时不达标）
    assert om.qualified_round(_state([_row(1, delta=-8.5, speedup=8.5)], goal_pct=10)) is None
    assert om.qualified_round(_state([_row(1, delta=-10.5, speedup=10.5)], goal_pct=10)) is not None
    # 0 阈值不透传（宁可漏判不可判松）：按未配置回落噪声带
    assert om.qualified_round(_state([_row(1, delta=-5.5, speedup=5.5)], goal_pct=0)) is not None
    assert om.qualified_round(_state([_row(1, delta=-3.0, speedup=3.0)], goal_pct=0)) is None


def test_qualified_round_needs_valid_measurement():
    """精度三种不入账（None）与无读数（delta 缺）的轮不构成达标——幻影达标轮
    进不了保底面（指纹对账后才算实测）。"""
    assert om.qualified_round(_state([_row(1, precision=None, delta=-9.9, speedup=9.9)])) is None
    assert om.qualified_round(_state([_row(1, precision="fail", delta=-9.9, speedup=9.9)])) is None
    assert om.qualified_round(_state([_row(1, delta=None)])) is None
    # 非法输入防御：形态不对按无达标轮处理，不臆造
    assert om.qualified_round(None) is None
    assert om.qualified_round({"rounds": "不是列表"}) is None
