"""OPERATOR_TUNING 的子状态机：算子调优的九个子状态与 OT-1~OT-8 门禁。

顶层阶段机回答"流水走到哪一段"，本子状态机回答"这一个算子调到哪一步"。两者同构
而不共用：子状态的迁移频次比阶段高一个量级（每个候选内多轮迭代），混进顶层迁移表
会让阶段历史被 patch 轮次淹没，``tuner replay`` 也就读不出流水形状了。

九个子状态：

===================  ========================================================
``OP_BASELINE``      环境对齐、编译、进入精度门禁、不可变基线
``OP_PROFILE``       msOpProf 采集
``BOUND_ANALYSIS``   证据化 Bound 判定
``CANDIDATE_EDIT``   机制选择与单变量 patch
``OP_ACCURACY``      **每轮先精度**
``OP_PERF``          同口径 microbench
``OP_REVIEW``        停止准则、comparison.md、回灌门槛
``CRITIC_GATE``      独立审查（硬门禁）
``ACCEPT``/``REJECT`` 终态
===================  ========================================================

**判定是纯函数。** 与顶层谓词同一套做法：输入先冻结成扁平数据，再交纯函数算下一个
子状态，故可离线重放。门禁编号 OT-1~OT-8 与设计文档一一对应。

**"尚未完成"与"完成后不合格"必须可区分。** 这条在顶层踩过三次（PREFLIGHT、
BASELINE、PROFILE），子状态机里同样成立：本步没执行就返回 None 停留，执行过而产物
仍缺才判失败。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "OP_STATES",
    "OP_TRANSITIONS",
    "MAX_EDIT_ROUNDS",
    "MAX_PROFILE_RETRIES",
    "OpDecision",
    "OpReason",
    "decide_next_op_state",
    "freeze_op_inputs",
    "is_legal_op_transition",
]

# ---------------------------------------------------------------- 状态

OP_BASELINE = "OP_BASELINE"
OP_PROFILE = "OP_PROFILE"
BOUND_ANALYSIS = "BOUND_ANALYSIS"
CANDIDATE_EDIT = "CANDIDATE_EDIT"
OP_ACCURACY = "OP_ACCURACY"
OP_PERF = "OP_PERF"
OP_REVIEW = "OP_REVIEW"
CRITIC_GATE = "CRITIC_GATE"
ACCEPT = "ACCEPT"
REJECT = "REJECT"

OP_STATES: tuple[str, ...] = (
    OP_BASELINE,
    OP_PROFILE,
    BOUND_ANALYSIS,
    CANDIDATE_EDIT,
    OP_ACCURACY,
    OP_PERF,
    OP_REVIEW,
    CRITIC_GATE,
    ACCEPT,
    REJECT,
)

# 迁移表是唯一权威，表外一律非法。与顶层同款——穷举它即可覆盖全部合法路径，
# 而"忘了声明某条边"会在用例里立刻变红，不会等到真机。
OP_TRANSITIONS: dict[str, frozenset[str]] = {
    OP_BASELINE: frozenset({OP_PROFILE, REJECT}),
    # 自环：采集交付件缺失时重采（次数受限）
    OP_PROFILE: frozenset({BOUND_ANALYSIS, OP_PROFILE, REJECT}),
    BOUND_ANALYSIS: frozenset({CANDIDATE_EDIT}),
    CANDIDATE_EDIT: frozenset({OP_ACCURACY, REJECT}),
    # 回 CANDIDATE_EDIT：精度失败回滚本轮 diff 换机制
    OP_ACCURACY: frozenset({OP_PERF, CANDIDATE_EDIT, REJECT}),
    OP_PERF: frozenset({OP_REVIEW}),
    # 回 OP_PROFILE：Bound 假设被证据推翻，重新采集
    OP_REVIEW: frozenset({CRITIC_GATE, CANDIDATE_EDIT, OP_PROFILE, REJECT}),
    CRITIC_GATE: frozenset({ACCEPT, CANDIDATE_EDIT, REJECT}),
    ACCEPT: frozenset(),
    REJECT: frozenset(),
}

# 单个候选内允许的 patch 轮数。超出即按"机制耗尽"收，交次候选——继续试下去的
# 边际收益递减，而每一轮都占着卡。
MAX_EDIT_ROUNDS = 8

# 采集失败后的重采次数。重采两次仍拿不到交付件，问题不在偶发因素。
MAX_PROFILE_RETRIES = 2


class OpReason:
    """子状态迁移原因（进调优历史，不进阶段历史）。"""

    BASELINE_READY = "op_baseline_ready"
    PROFILE_READY = "op_profile_ready"
    RECOLLECT = "op_recollect"
    BOUND_SETTLED = "bound_settled"
    PATCH_READY = "patch_ready"
    ACCURACY_PASS = "accuracy_pass"
    ACCURACY_FAIL_RETRY = "accuracy_fail_retry"
    PERF_MEASURED = "perf_measured"
    CONVERGED = "converged"
    BOUND_REFUTED = "bound_refuted"
    NEXT_OP_ROUND = "next_op_round"
    CRITIC_APPROVED = "critic_approved"
    CRITIC_REDIRECT = "critic_redirect"
    # 终止类
    REJECT_ENV_OR_BUILD = "reject_env_or_build"
    REJECT_BELOW_THRESHOLD = "reject_below_threshold"
    REJECT_CRITIC = "reject_critic"
    REJECT_EXHAUSTED = "reject_exhausted"
    REJECT_COLLECT_FAILED = "reject_collect_failed"


@dataclass
class OpDecision:
    """子状态出口判定结果。

    与顶层 ``Decision`` 同构：``gate_results`` 逐门禁记录，``inputs`` 是冻结的判定
    输入——有它才能离线复算"当时为什么走了这条边"。
    """

    target: str
    reason: str
    gate_results: dict[str, bool] = field(default_factory=dict)
    inputs: dict[str, Any] = field(default_factory=dict)
    detail: str = ""

    def as_event_payload(self, source: str) -> dict[str, Any]:
        """入：``source`` 迁移前的子状态。出：``op_decision`` 事件 payload。"""
        return {
            "from": source,
            "to": self.target,
            "reason": self.reason,
            "gate_results": self.gate_results,
            "op_inputs": self.inputs,
            "detail": self.detail,
        }


def is_legal_op_transition(source: str, target: str) -> bool:
    """入：``source`` / ``target`` 子状态。出：该迁移是否在迁移表内。"""
    return target in OP_TRANSITIONS.get(source, frozenset())


# ---------------------------------------------------------------- 冻结


def freeze_op_inputs(
    tuning_dir: Any,
    *,
    op_state: str,
    edit_round: int,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """把当前算子调优的状态冻结成扁平数据。

    入：``tuning_dir`` 该算子的产物目录（``round-N/tuning/<op>/``）、``op_state``
    当前子状态、``edit_round`` 已完成的 patch 轮数、``extra`` 运行期事实
    （critic verdict、门槛值等无法从产物推导的项）。
    出：扁平事实字典——可 JSON 序列化，故能随事件落盘并离线复算。

    **唯一的 IO 点**，与顶层 ``freeze_predicate_inputs`` 同一职责。
    """
    from pathlib import Path

    base = Path(tuning_dir)
    inputs: dict[str, Any] = {
        "op_state": op_state,
        "edit_round": edit_round,
        "scope_present": _nonempty(base / "scope.json"),
        "baseline_present": _any_result(base / "baseline"),
        "msopprof_present": _any_csv(base / "msopprof"),
        "bound_present": _nonempty(base / "bound.json"),
        "comparison_present": _nonempty(base / "comparison.md"),
        "stop_verdict_present": _nonempty(base / "stop_verdict.json"),
        "critic_present": _nonempty(base / "critic.json"),
    }

    bound = _json(base / "bound.json")
    if bound is not None:
        # 证据化：有结论还不够，要有证据与置信度——无证据不得先猜瓶颈
        inputs["bound_kind"] = bound.get("bound")
        inputs["bound_has_evidence"] = bool(bound.get("evidence"))
        inputs["bound_confidence"] = bound.get("confidence")

    stop = _json(base / "stop_verdict.json")
    if stop is not None:
        inputs["stop_action"] = stop.get("action")
        inputs["stop_reason"] = stop.get("reason")

    critic = _json(base / "critic.json")
    if critic is not None:
        inputs["critic_verdict"] = critic.get("verdict")
        inputs["critic_rationale"] = critic.get("rationale")

    round_dir = base / "rounds" / f"{edit_round}"
    inputs["patch_present"] = _nonempty(round_dir / "patch.diff")
    accuracy = _json(round_dir / "accuracy.json")
    if accuracy is not None:
        inputs["accuracy_pass"] = bool(accuracy.get("pass"))
    perf = _json(round_dir / "perf.json")
    if perf is not None:
        inputs["perf_measured"] = True
        inputs["round_speedup_pct"] = perf.get("speedup_pct")

    inputs.update(extra or {})
    return inputs


# ---------------------------------------------------------------- 判定


def decide_next_op_state(inputs: dict[str, Any]) -> OpDecision | None:
    """算出下一个子状态。

    入：``inputs`` 冻结后的判定输入。出：:class:`OpDecision`；为 None 表示本子状态
    的工作尚未完成，停留等下一个 tick。

    **纯函数**：不读盘、不写盘、不看时钟。同一份输入永远得出同一个结论，故
    ``tuner replay`` 能复算任何一次历史迁移。
    """
    handler = _HANDLERS.get(str(inputs.get("op_state") or ""))
    return handler(inputs) if handler else None


def _op_baseline(inputs: dict[str, Any]) -> OpDecision | None:
    """OP_BASELINE → OP_PROFILE / REJECT：OT-1、OT-2。"""
    gates = {
        "OT-1": bool(inputs.get("scope_present")),
        "OT-2": bool(inputs.get("baseline_present"))
        and bool(inputs.get("build_ok", True))
        and bool(inputs.get("engineering_tests_pass", True)),
    }
    if inputs.get("build_failed") or inputs.get("engineering_tests_pass") is False:
        return _decision(
            REJECT,
            OpReason.REJECT_ENV_OR_BUILD,
            gates,
            inputs,
            "编译或工程正确性全集失败——算子本身跑不起来，换次候选",
        )
    if all(gates.values()):
        return _decision(OP_PROFILE, OpReason.BASELINE_READY, gates, inputs)
    return None  # 基线尚未建好


def _op_profile(inputs: dict[str, Any]) -> OpDecision | None:
    """OP_PROFILE → BOUND_ANALYSIS / 自环重采 / REJECT：OT-3。"""
    gates = {"OT-3": bool(inputs.get("msopprof_present"))}
    if gates["OT-3"]:
        return _decision(BOUND_ANALYSIS, OpReason.PROFILE_READY, gates, inputs)
    # 采集没执行过就停留——"尚未采集"不是"采集失败"
    if "op.msopprof" not in (inputs.get("completed_kinds") or []):
        return None
    retries = int(inputs.get("profile_retries") or 0)
    if retries < MAX_PROFILE_RETRIES:
        return _decision(
            OP_PROFILE,
            OpReason.RECOLLECT,
            gates,
            inputs,
            f"采集交付件为空，第 {retries + 1} 次重采",
        )
    return _decision(
        REJECT,
        OpReason.REJECT_COLLECT_FAILED,
        gates,
        inputs,
        f"重采 {MAX_PROFILE_RETRIES} 次仍无指标 CSV，问题不在偶发因素",
    )


def _bound_analysis(inputs: dict[str, Any]) -> OpDecision | None:
    """BOUND_ANALYSIS → CANDIDATE_EDIT：OT-4。

    **无证据不得先猜瓶颈。** 有结论而无证据链或无置信度时停留——这不是"判定失败"，
    而是"判定还没做完"：初筛给出的是候选方向，证据与反证要由提案补上。
    """
    gates = {
        "OT-4": bool(inputs.get("bound_present"))
        and bool(inputs.get("bound_kind"))
        and bool(inputs.get("bound_has_evidence"))
        and inputs.get("bound_confidence") is not None
    }
    if gates["OT-4"]:
        return _decision(CANDIDATE_EDIT, OpReason.BOUND_SETTLED, gates, inputs)
    return None


def _candidate_edit(inputs: dict[str, Any]) -> OpDecision | None:
    """CANDIDATE_EDIT → OP_ACCURACY / REJECT。"""
    gates = {"patch": bool(inputs.get("patch_present"))}
    if int(inputs.get("edit_round") or 0) > MAX_EDIT_ROUNDS:
        return _decision(
            REJECT,
            OpReason.REJECT_EXHAUSTED,
            gates,
            inputs,
            f"已迭代 {MAX_EDIT_ROUNDS} 轮仍未收敛，交次候选",
        )
    if gates["patch"]:
        return _decision(OP_ACCURACY, OpReason.PATCH_READY, gates, inputs)
    return None  # patch 还没写出来


def _op_accuracy(inputs: dict[str, Any]) -> OpDecision | None:
    """OP_ACCURACY → OP_PERF / 回 CANDIDATE_EDIT / REJECT：OT-5 前半。

    **先精度后性能**：精度失败时本轮 diff 回滚，性能数字不得进入结论。这里判的
    正是那道闸——放行到 OP_PERF 的前提是精度已过。
    """
    if "accuracy_pass" not in inputs:
        return None  # 精度还没跑
    gates = {"OT-5": bool(inputs.get("accuracy_pass"))}
    if gates["OT-5"]:
        return _decision(OP_PERF, OpReason.ACCURACY_PASS, gates, inputs)
    if int(inputs.get("edit_round") or 0) >= MAX_EDIT_ROUNDS:
        return _decision(
            REJECT,
            OpReason.REJECT_EXHAUSTED,
            gates,
            inputs,
            "精度失败且机制已耗尽",
        )
    return _decision(
        CANDIDATE_EDIT,
        OpReason.ACCURACY_FAIL_RETRY,
        gates,
        inputs,
        "精度未过：回滚本轮 diff，换机制重试；本轮性能数字作废",
    )


def _op_perf(inputs: dict[str, Any]) -> OpDecision | None:
    """OP_PERF → OP_REVIEW。"""
    gates = {"perf": bool(inputs.get("perf_measured"))}
    if gates["perf"]:
        return _decision(OP_REVIEW, OpReason.PERF_MEASURED, gates, inputs)
    return None


def _op_review(inputs: dict[str, Any]) -> OpDecision | None:
    """OP_REVIEW → CRITIC_GATE / CANDIDATE_EDIT / OP_PROFILE / REJECT：OT-6、OT-7。"""
    gates = {
        "OT-6": bool(inputs.get("comparison_present"))
        and bool(inputs.get("stop_verdict_present"))
        and bool(inputs.get("precision_pass", inputs.get("accuracy_pass", False))),
        "OT-7": bool(inputs.get("gain_above_threshold")),
    }
    if not inputs.get("stop_verdict_present"):
        return None  # 停止准则还没判

    action = inputs.get("stop_action")
    if action == "refuted":
        return _decision(
            OP_PROFILE,
            OpReason.BOUND_REFUTED,
            gates,
            inputs,
            "Bound 假设被证据推翻，回到采集重取——不在错的假设上继续试",
        )
    if action == "continue":
        return _decision(CANDIDATE_EDIT, OpReason.NEXT_OP_ROUND, gates, inputs)

    # 已达停止准则：先看结论门禁，再看回灌门槛
    if not gates["OT-6"]:
        return _decision(
            REJECT,
            OpReason.REJECT_BELOW_THRESHOLD,
            gates,
            inputs,
            "结论门禁未过：缺 comparison.md 或前后精度未全 pass",
        )
    if not gates["OT-7"]:
        return _decision(
            REJECT,
            OpReason.REJECT_BELOW_THRESHOLD,
            gates,
            inputs,
            "算子净收益未超回灌门槛，记 aborted(candidate) 转次候选——本轮不进 E2E",
        )
    return _decision(CRITIC_GATE, OpReason.CONVERGED, gates, inputs)


def _critic_gate(inputs: dict[str, Any]) -> OpDecision | None:
    """CRITIC_GATE → ACCEPT / CANDIDATE_EDIT / REJECT：OT-8。

    **确定性规则优先。** critic 只能在代码门禁已过的候选上行使否决权：OT-6/OT-7
    未过时它的 approve 无效（那两道门在上一个子状态就把路堵死了，走不到这里）。

    **无 verdict 不可进 REDEPLOY**，超时按 reject——拿不到审查结论时默认不合入，
    而不是默认合入。这与"缺指标判不稳"同一取向：没测到不等于测到没有。
    """
    verdict = inputs.get("critic_verdict")
    gates = {"OT-8": verdict in ("approve", "advise")}
    if verdict is None:
        if inputs.get("critic_timed_out"):
            return _decision(
                REJECT,
                OpReason.REJECT_CRITIC,
                {"OT-8": False},
                inputs,
                "审查调用超时，按 reject 处理——拿不到结论时默认不合入",
            )
        return None  # 审查还没做
    if gates["OT-8"]:
        return _decision(ACCEPT, OpReason.CRITIC_APPROVED, gates, inputs)
    if verdict == "redirect":
        return _decision(
            CANDIDATE_EDIT,
            OpReason.CRITIC_REDIRECT,
            gates,
            inputs,
            f"审查给出改进方向：{inputs.get('critic_rationale') or '（未附理由）'}",
        )
    return _decision(
        REJECT,
        OpReason.REJECT_CRITIC,
        gates,
        inputs,
        f"审查结论 {verdict}：{inputs.get('critic_rationale') or '（未附理由）'}",
    )


_HANDLERS = {
    OP_BASELINE: _op_baseline,
    OP_PROFILE: _op_profile,
    BOUND_ANALYSIS: _bound_analysis,
    CANDIDATE_EDIT: _candidate_edit,
    OP_ACCURACY: _op_accuracy,
    OP_PERF: _op_perf,
    OP_REVIEW: _op_review,
    CRITIC_GATE: _critic_gate,
}


# ---------------------------------------------------------------- 内部


def _decision(
    target: str,
    reason: str,
    gates: dict[str, bool],
    inputs: dict[str, Any],
    detail: str = "",
) -> OpDecision:
    return OpDecision(
        target=target,
        reason=reason,
        gate_results=dict(gates),
        inputs=dict(inputs),
        detail=detail,
    )


def _json(path: Any) -> dict[str, Any] | None:
    import json

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _nonempty(path: Any) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def _any_result(directory: Any) -> bool:
    """入：``directory`` 目录。出：其下是否有非空的 result JSON。"""
    try:
        return directory.is_dir() and any(
            p.stat().st_size > 0 for p in directory.glob("*.json")
        )
    except OSError:
        return False


def _any_csv(directory: Any) -> bool:
    """入：``directory`` 目录。出：其下（含子目录）是否有非空 CSV。"""
    try:
        return directory.is_dir() and any(
            p.stat().st_size > 0 for p in directory.rglob("*.csv")
        )
    except OSError:
        return False
