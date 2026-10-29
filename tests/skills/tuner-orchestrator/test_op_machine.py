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


def test_every_decision_target_is_a_legal_transition():
    """判定给出的每个目标都必须在迁移表内——表是唯一权威。"""
    samples = [
        (om.OP_BASELINE, {"build_failed": True}),
        (om.OP_BASELINE, {"scope_present": True, "baseline_present": True}),
        (om.OP_PROFILE, {"msopprof_present": True, "profile_has_pipe_csv": True}),
        (om.OP_PROFILE, {"completed_kinds": ["op.msopprof"], "profile_retries": 0}),
        (om.OP_PROFILE, {"completed_kinds": ["op.msopprof"], "profile_retries": 9}),
        (
            om.BOUND_ANALYSIS,
            {
                "bound_present": True,
                "bound_kind": "memory",
                "bound_has_evidence": True,
                "bound_confidence": 0.8,
            },
        ),
        # 错通道形态的消费点补检（115 刀）：拨回 OP_PROFILE 让早绑定门咬住
        (om.BOUND_ANALYSIS, {"msopprof_present": True, "profile_has_pipe_csv": False}),
        (om.CANDIDATE_EDIT, {"patch_present": True}),
        (om.CANDIDATE_EDIT, {"edit_round": om.MAX_EDIT_ROUNDS + 1}),
        (om.OP_ACCURACY, {"accuracy_pass": True}),
        (om.OP_ACCURACY, {"accuracy_pass": False, "edit_round": 1}),
        (om.OP_ACCURACY, {"accuracy_pass": False, "edit_round": om.MAX_EDIT_ROUNDS}),
        (om.OP_PERF, {"perf_measured": True}),
        (om.OP_REVIEW, {"stop_verdict_present": True, "stop_action": "refuted"}),
        (om.OP_REVIEW, {"stop_verdict_present": True, "stop_action": "continue"}),
        (om.OP_REVIEW, {"stop_verdict_present": True, "stop_action": "stop"}),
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
    decision = decide(om.OP_PERF, perf_measured=True)
    assert decision is not None
    assert decision.inputs["perf_measured"] is True
    payload = decision.as_event_payload(om.OP_PERF)
    assert payload["from"] == om.OP_PERF and "op_inputs" in payload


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
    在该任务被规划前就判了终态。
    """
    assert decide(om.OP_PROFILE, msopprof_present=False) is None


def test_profile_recollects_after_a_failed_run():
    """采集执行过而交付件为空时重采，次数受限。"""
    decision = decide(om.OP_PROFILE, completed_kinds=["op.msopprof"], profile_retries=0)
    assert decision is not None and decision.target == om.OP_PROFILE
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
        om.OP_PROFILE,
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


def test_bound_analysis_dials_back_to_profile_on_the_wrong_channel():
    """错通道产物越过早绑定门停在 BOUND_ANALYSIS 时拨回采集（真机 115 round 2）。

    OT-3b 的位置在 OP_PROFILE、对已越过它的状态从不回头——门装上前已交付的
    错通道产物只能由 bound_analyze 三连瞬败来「发现」，计数烧完即 blocked，
    agent 会话一次都起不来。缺口在消费点补检后，第一次 tick 就把它送回
    早绑定门咬得住的位置；这条边不烧重采预算（非 RECOLLECT）。
    """
    decision = decide(
        om.BOUND_ANALYSIS,
        msopprof_present=True,
        profile_has_pipe_csv=False,
    )
    assert decision is not None and decision.target == om.OP_PROFILE
    assert decision.reason == om.OpReason.PROFILE_FORM_BACK
    assert om.is_legal_op_transition(om.BOUND_ANALYSIS, decision.target)


def test_pending_proposal_names_the_channel_fix():
    """错通道停采的等待项说破修法：改 msopprof_args 走 msprof op CLI 后重提 plan。

    规划器据 pending_proposal 停派重采，提示词据它渲染「在等什么」——同键
    同源。漏了这项就是 pending_proposal 的 docstring 记的形态：控制面在等，
    agent 从提示词里读不出控制面在等它。交付件整个不在（新 plan 落地后旧件
    过期）时不渲染通道错——该走重采派发，pending 为 None 才放行 dispatch。
    """
    pending = om.pending_proposal(
        {
            "op_state": om.OP_PROFILE,
            "op_plan": {"msopprof_args": ["--output", "x"]},
            "op_msopprof_present": True,
            "op_profile_has_pipe_csv": False,
        },
        bound_analyzed=False,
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
                "op_state": om.OP_PROFILE,
                "op_plan": {"msopprof_args": ["--output", "x"]},
                "op_msopprof_present": False,
                "op_profile_has_pipe_csv": False,
            },
            bound_analyzed=False,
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
        bound_analyzed=True,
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
        bound_analyzed=True,
        edit_refusal=None,
    )
    assert pending is not None and pending.action == "op.edit"
    assert "被拒收" not in pending.why
    assert "先核一眼口径" in pending.why


def test_profile_ready_requires_both_csv_kinds():
    """默认五件套齐而 PipeUtilization 缺时不得进 BOUND_ANALYSIS。"""
    blocked = decide(om.OP_PROFILE, msopprof_present=True, profile_has_pipe_csv=False)
    assert blocked is None or blocked.target != om.BOUND_ANALYSIS
    ready = decide(
        om.OP_PROFILE, msopprof_present=True, profile_has_pipe_csv=True
    )
    assert ready is not None and ready.target == om.BOUND_ANALYSIS


def test_profile_rejects_after_retries_exhausted():
    """重采耗尽判 REJECT：问题不在偶发因素。"""
    decision = decide(
        om.OP_PROFILE,
        completed_kinds=["op.msopprof"],
        profile_retries=om.MAX_PROFILE_RETRIES,
    )
    assert decision is not None and decision.target == om.REJECT


def test_accuracy_stays_before_it_runs():
    """精度还没跑时停留，不按"未通过"处理。"""
    assert decide(om.OP_ACCURACY) is None


# ------------------------------------------------------------- 证据化


def test_bound_without_evidence_does_not_pass():
    """有结论而无证据链时停留——**无证据不得先猜瓶颈**。

    这不是"判定失败"而是"判定还没做完"：初筛给的是候选方向，证据与反证由提案补。
    """
    assert decide(om.BOUND_ANALYSIS, bound_present=True, bound_kind="memory") is None


def test_bound_without_confidence_does_not_pass():
    """缺置信度同样不放行——没有置信度的判定无法被反驳。"""
    assert (
        decide(
            om.BOUND_ANALYSIS,
            bound_present=True,
            bound_kind="memory",
            bound_has_evidence=True,
        )
        is None
    )


def test_bound_with_full_evidence_advances():
    """证据与置信度齐备才进入改码。"""
    decision = decide(
        om.BOUND_ANALYSIS,
        bound_present=True,
        bound_kind="memory",
        bound_has_evidence=True,
        bound_confidence=0.75,
    )
    assert decision is not None and decision.target == om.CANDIDATE_EDIT


# ------------------------------------------------- 先精度后性能、门槛、审查


def test_accuracy_failure_rolls_back_and_voids_perf():
    """精度未过时回退改码，并明说本轮性能数字作废。

    "每轮先精度后性能"这条闸就在这里——放行到 OP_PERF 的前提是精度已过。
    """
    decision = decide(om.OP_ACCURACY, accuracy_pass=False, edit_round=2)
    assert decision is not None and decision.target == om.CANDIDATE_EDIT
    assert "性能数字作废" in decision.detail


def test_review_returns_to_profile_when_bound_is_refuted():
    """Bound 假设被推翻时回到采集——不在错的假设上继续试。"""
    decision = decide(om.OP_REVIEW, stop_verdict_present=True, stop_action="refuted")
    assert decision is not None and decision.target == om.OP_PROFILE
    assert decision.reason == om.OpReason.BOUND_REFUTED


def test_review_rejects_below_gain_threshold():
    """达停止准则但净收益未超门槛：不合入、不进 E2E、转次候选。"""
    decision = decide(
        om.OP_REVIEW,
        stop_verdict_present=True,
        stop_action="stop",
        comparison_present=True,
        precision_pass=True,
        gain_above_threshold=False,
    )
    assert decision is not None and decision.target == om.REJECT
    assert "不进 E2E" in decision.detail


def test_review_requires_comparison_and_precision():
    """结论门禁：缺 comparison.md 或前后精度未全 pass 即不合入。"""
    decision = decide(
        om.OP_REVIEW,
        stop_verdict_present=True,
        stop_action="stop",
        comparison_present=False,
        precision_pass=True,
        gain_above_threshold=True,
    )
    assert decision is not None and decision.target == om.REJECT
    assert "结论门禁" in decision.detail


def test_review_advances_to_critic_when_both_gates_pass():
    """OT-6 与 OT-7 都过才进审查——确定性规则优先于审查判断。"""
    decision = decide(
        om.OP_REVIEW,
        stop_verdict_present=True,
        stop_action="stop",
        comparison_present=True,
        precision_pass=True,
        gain_above_threshold=True,
    )
    assert decision is not None and decision.target == om.CRITIC_GATE


def test_review_stalls_when_the_threshold_is_missing():
    """门槛读不到时回灌判定不可做：停住等 phase 层 BLOCKED 报缺。

    真机 115 全 run 取证：resolver 配了 20 而 reader 读错源读成 0，0 兜底
    放走带错符号的 +9.457% 假收益。收紧后此处**既不兜 0 也不按 False 烧
    候选**——OT-7 为假会走 REJECT 转次候选，把配置缺失记在候选头上。
    """
    decision = decide(
        om.OP_REVIEW,
        stop_verdict_present=True,
        stop_action="stop",
        comparison_present=True,
        precision_pass=True,
        op_gain_threshold_missing=True,
        gain_above_threshold=False,
    )
    assert decision is None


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


def test_edit_rounds_are_capped():
    """迭代轮数有上限：继续试下去边际收益递减，而每轮都占着卡。"""
    decision = decide(om.CANDIDATE_EDIT, edit_round=om.MAX_EDIT_ROUNDS + 1)
    assert decision is not None and decision.target == om.REJECT
    assert decision.reason == om.OpReason.REJECT_EXHAUSTED


# ------------------------------------------------------------- 冻结输入


def test_freeze_reads_products_into_flat_facts(tmp_path):
    """冻结把产物读成扁平事实，可 JSON 序列化故能随事件落盘。"""
    base = tmp_path / "tuning" / "demo_op"
    (base / "rounds" / "1").mkdir(parents=True)
    (base / "scope.json").write_text("{}", encoding="utf-8")
    (base / "bound.json").write_text(
        json.dumps(
            {"bound": "memory", "evidence": ["PipeUtilization.csv"], "confidence": 0.8}
        ),
        encoding="utf-8",
    )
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
    inputs = om.freeze_op_inputs(base, op_state=om.BOUND_ANALYSIS, edit_round=1)
    assert inputs["scope_present"] is True
    assert inputs["bound_kind"] == "memory"
    assert inputs["bound_has_evidence"] is True
    assert inputs["accuracy_pass"] is True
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
        tmp_path, op_state=om.OP_PROFILE, edit_round=1
    )
    assert inputs["msopprof_present"] is False
    assert inputs["profile_has_pipe_csv"] is False

    # 默认五件套：有 CSV（msopprof_present 真），无契约输入（OT-3b 假）
    (msopprof / "operator_details.csv").write_text("x\n", encoding="utf-8")
    inputs = om.freeze_op_inputs(tmp_path, op_state=om.OP_PROFILE, edit_round=1)
    assert inputs["msopprof_present"] is True
    assert inputs["profile_has_pipe_csv"] is False

    # 带时间戳的契约输入落地（子目录也算——msprof 输出树）
    (msopprof / "rank0").mkdir()
    (msopprof / "rank0" / "PipeUtilization_20261028_120000.csv").write_text(
        "y\n", encoding="utf-8"
    )
    inputs = om.freeze_op_inputs(tmp_path, op_state=om.OP_PROFILE, edit_round=1)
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
    (rd / "patch.diff").write_text("diff --git a/x b/x\n", encoding="utf-8")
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
    (rd / "patch.diff").write_text("diff --git a/x b/x\n", encoding="utf-8")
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
