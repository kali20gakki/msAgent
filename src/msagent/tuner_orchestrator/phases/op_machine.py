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
``OP_REVIEW``        停止准则、comparison.md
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
    "PendingProposal",
    "active_plan_refusal",
    "bench_failure_state",
    "error_tail",
    "BENCH_FAILURES_TO_WINDOW",
    "BENCH_FAILURES_TO_REJECT",
    "decide_next_op_state",
    "freeze_op_inputs",
    "profile_form_facts",
    "iteration_state",
    "baseline_reading_present",
    "is_legal_op_transition",
    "pending_proposal",
    "round_result_present",
    "edit_fingerprint",
    "round_edit_fingerprint",
    "state_digest",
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
    # 回 OP_PROFILE：交付件形态缺口在消费点补检（真机 115 round 2 的错通道
    # 产物越过早绑定门停在这里，bound_analyze 只能三连瞬败烧计数）——拨回让
    # OT-3b 在正确的位置上咬住
    BOUND_ANALYSIS: frozenset({CANDIDATE_EDIT, OP_PROFILE}),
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

# 量具自爆的窗与弃（#51，真机 115 r30 实锤）：基准命令连败先开窗后弃候选。
# 取 2——单次失败可能偶发（首次编译抖动/OOM），两连败即开窗：不烧候选，
# 只停派并把失败尾行与修法递到 agent 面前。窗与账都键控在量具身份上
# （``bench_failure_state``），修量具文件或换 plan 即换身份清账——烧候选之前
# 给满修复机会，与 ``done_with`` 同一条"只数当前这一份"纪律。
# 弃候选的**正常出口**是教过的产物门（tuning_result build_failed=true），
# 不是计数器。4 只是兜底：窗停派后按构造到不了 4——强派路径（--unblock
# 恢复、并发排队越过 pending 闸）绕过停派时，第 4 败烧候选兜底，不让
# 量具坏死的候选在强派下无限空转。与本窗并行的还有 ``MAX_KIND_FAILURES``
# （按 codeid 分段的原始失败行数、error_class 无关）：量具修错（非修对）
# 时第 3 笔原始失败先撞它交人工——不与本窗冲突，恰好给"修了几次仍坏"
# 兜底；量具修对即成功不累计，主路径不受影响
BENCH_FAILURES_TO_WINDOW = 2
BENCH_FAILURES_TO_REJECT = 4

# 任务表 ``error_class`` 列里基准命令类失败的值（执行器 ``executors/base.py``
# 的 ``ERROR_BUILD``）。此处复写而不是导入：om 是纯函数层，导入执行器会成环；
# 列值是落库契约，两侧必须同值
BENCH_ERROR_CLASS = "build_failed"

# 量具文件指纹读入上限：声明出的脚本是小文件，上限只防病态声明把对账读成
# 全盘扫描
BENCH_FILE_MAX_BYTES = 4 * 1024 * 1024

# 采集通道自爆的窗（#53，真机 r003/r004 实锤）：msopprof 空交付件（exit 0
# 零指标 CSV——msprof 吞子进程崩溃也照退 0）两连败即开窗停派等修。r004 证伪
# 的正是原路径：空交付件分支盲走 RECOLLECT 自环重采，全 tick 零 agent 事件，
# 三笔烧完 kind 熔断——#52 把失败尾行埋进了渲染面，这条路径上却没有消费者。
# 窗把证据面接到消费者：尾行与修法递到 agent 面前，候选不烧、轮次不动。
# 身份键比 ``BENCH_FAILURES_TO_WINDOW`` 那套简一档：msopprof_args 全在
# plan.json 里、没有独立量具文件要指纹，plan 全文摘要单键即身——改 args 重提
# op.plan 即换身份清账（真机 r005 实证：命令串删一个卡号前缀即新纪元）。兜底
# 仍是 ``MAX_KIND_FAILURES``（按 codeid 分段的原始失败行数）：窗停派后按构造
# 烧不了第 3 笔，强派路径（--unblock 恢复、并发越过 pending 闸）绕过停派时
# 由它封顶交人工；``_op_profile`` 的 RECOLLECT 旧计数路保留为窗键失效
# （plan 不可读、无章可盖）时的降级路径
PROF_FAILURES_TO_WINDOW = 2

# 任务表 ``error_class`` 列里采集命令类失败的值（执行器 ``executors/base.py``
# 的 ``ERROR_SCRIPT``）。复写而不导入的理由同 ``BENCH_ERROR_CLASS``：om 是纯
# 函数层，导入执行器会成环；列值是落库契约，两侧必须同值
PROF_ERROR_CLASS = "script_failed"


def state_digest(state: Any) -> str:
    """入：``state`` 停止准则的迭代状态。出：其内容摘要（键排序后序列化取 sha256）。

    停止结论的纪元键。``stop_eval`` 落盘 verdict 时盖上、freeze 对账时重算——
    两处必须共用本函数，任何一处自算都会让"同一份状态"出现两个摘要。状态相同
    则结论必然相同（脚本是确定性的），故键控在状态上比控在轮次上更严：同轮
    重测换了结果文件也会失配，恰是该重判的时机。
    """
    import hashlib
    import json

    try:
        blob = json.dumps(state or {}, sort_keys=True, ensure_ascii=False)
    except (TypeError, ValueError):
        blob = repr(state)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class OpReason:
    """子状态迁移原因（进调优历史，不进阶段历史）。"""

    BASELINE_READY = "op_baseline_ready"
    PROFILE_READY = "op_profile_ready"
    RECOLLECT = "op_recollect"
    # 从 BOUND_ANALYSIS 拨回 OP_PROFILE：交付件形态缺口在消费点补检（115 刀）。
    # 不复用 RECOLLECT：那条边在烧重采计数，这条是补检拨回、不应烧预算
    PROFILE_FORM_BACK = "op_profile_form_back"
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
    present, has_pipe = profile_form_facts(base)
    inputs: dict[str, Any] = {
        "op_state": op_state,
        "edit_round": edit_round,
        "scope_present": _nonempty(base / "scope.json"),
        "baseline_present": _any_result(base / "baseline"),
        "msopprof_present": present,
        # 早绑定（真机 115 round 2）：msopprof 出了默认五件套却没出
        # PipeUtilization*.csv 时，缺口迟绑定到 BOUND_ANALYSIS 的 bound_analyze
        # 才爆——baseline+profile 已烧完。glob 模式与 skill 脚本
        # bound_analyzer.py 的搜索同一写法（该脚本不能被包 import，两处各写
        # 一份、改需同改）。纪元与 msopprof_present 同键：旧 plan 的 pipe CSV
        # 不给新 plan 顶账
        "profile_has_pipe_csv": has_pipe,
        # bound 判定也按 plan 纪元键控（⑥b，10-29 用户）：presence-gated 无
        # 纪元的旧形态下，重采/口径换代后旧 bound 自动沿用——「证据化」的
        # 那份 verdict 顶的是旧采集的账，而机器无从发现。键控口径与
        # profile_has_pipe_csv 同一个 epoch（``plan_epoch`` 单点）；旧盘上
        # 的 bound.json 不带 prof_epoch 键也自然成立：mtime 晚于新 plan 才算
        "bound_present": _fresh_nonempty(base / "bound.json", plan_epoch(base)),
        "comparison_present": _nonempty(base / "comparison.md"),
    }

    bound = _json(base / "bound.json")
    if bound is not None:
        # 证据化：有结论还不够，要有证据与置信度——无证据不得先猜瓶颈
        inputs["bound_kind"] = bound.get("bound")
        inputs["bound_has_evidence"] = bool(bound.get("evidence"))
        inputs["bound_confidence"] = bound.get("confidence")

    round_dir = base / "rounds" / f"{edit_round}"
    inputs["patch_present"] = _nonempty(round_dir / "patch.diff")
    # 编辑指纹对账（真机 #1）：同轮内再次落盘编辑会覆盖 patch.diff/edit.json
    # （最后落盘者赢），而实测只测过其中一次。accuracy/perf 落盘时抄当时的
    # 指纹，这里对不上账即视同"该编辑未被测过"——不设这两个键，门禁与派发门
    # 走"产物不在"分支重派对应任务，错配的读数不顶门（r22：mechanism 取
    # a27、数字取 a26，出生即错配）
    fingerprint = round_edit_fingerprint(round_dir)
    accuracy = _json(round_dir / "accuracy.json")
    if accuracy is not None and _measured_for_current_edit(fingerprint, accuracy):
        if int(accuracy.get("exit_code") or 0) in suite_error_codes(base):
            # 套件自爆＝测量无效（#50，真机 1.95 r27）：apply_penalties 首跑自爆
            # exit 3 被记成 pass=false 的业务结论照走 ACCURACY_FAIL_RETRY——烧
            # edit_round、逼换机制而机制从未被测过。无效测量不落 accuracy_pass：
            # 门禁与派发门走「未测到」分支重派，重派后的有效测量覆盖本件（无效
            # 那次的痕在任务表与事件流里）。标 ``accuracy_suite_error`` 进事件
            # payload——离线复算 op_decision 时才分得清「盘上有记录却不顶门」
            # 是指纹错配还是无效测量，两种缺口的处置完全不同
            inputs["accuracy_suite_error"] = True
        else:
            inputs["accuracy_pass"] = bool(accuracy.get("pass"))
    perf = _json(round_dir / "perf.json")
    if perf is not None and _measured_for_current_edit(fingerprint, perf):
        inputs["perf_measured"] = True
        inputs["round_speedup_pct"] = perf.get("speedup_pct")

    # 前后两份 result JSON 的路径。``op.delta_report`` 要它们做对比，而此前这两个键
    # **没有任何产出方**：规划器读 ``op_baseline_result`` / ``op_after_result``，
    # 两者都在协调器的白名单里（看着像有意为之），而没人写过它们。后果是那个
    # ``if baseline and after`` 恒假 → 对比报告永不被规划 → comparison.md 永不生成
    # → OT-6 永不通过，**算子调优阶段走不完**。
    baseline_result = _latest_result(base / "baseline", "baseline")
    if baseline_result is not None:
        inputs["op_baseline_result"] = str(baseline_result)
    after_result = _latest_result(round_dir, f"round{edit_round}")
    if after_result is not None:
        inputs["op_after_result"] = str(after_result)

    # extra 的键名取 stop_goal：与已裁撤的 OT-7 回灌门槛（resolved.json tuning
    # 节的 op_gain_threshold_pct，现无判定方）是两个量，勿混（真机账 #4）
    inputs["op_iteration_state"] = iteration_state(
        base, edit_round=edit_round, goal_pct=(extra or {}).get("op_stop_goal_pct")
    )

    # 结论类产物带纪元键，键不匹配即视同不存在——转移门与派发门同源键控。
    # 停止准则的键是迭代状态摘要：翻轮编辑或同轮重测都会改变状态，旧 verdict
    # 就不再顶 ``stop_verdict_present``（不键控的话，多轮循环里机器会在再入的
    # OP_REVIEW 上拿着上一轮的结论直接走人，重判根本不会发生）。无键的旧文件
    # 按对不上账处理——重跑一次停止脚本的代价，远小于拿旧结论当新结论
    stop = _json(base / "stop_verdict.json")
    inputs["stop_verdict_present"] = bool(
        stop is not None
        and stop.get("state_sha256") == state_digest(inputs["op_iteration_state"])
    )
    if inputs["stop_verdict_present"]:
        inputs["stop_action"] = stop.get("action")
        inputs["stop_reason"] = stop.get("reason")

    # 审查结论属于某一轮的 comparison：``edit_round`` 对不上即重审
    critic = _json(base / "critic.json")
    inputs["critic_present"] = bool(
        critic is not None and int(critic.get("edit_round") or 0) == edit_round
    )
    if inputs["critic_present"]:
        inputs["critic_verdict"] = critic.get("verdict")
        inputs["critic_rationale"] = critic.get("rationale")

    inputs.update(extra or {})
    return inputs


# ---------------------------------------------------------------- 结果读取
#
# **口径与符号只在这里定义一次。** ``speedup_pct`` 与 ``delta_pct`` 互为相反数，
# 停止准则脚本判 ``delta_pct <= -阈值``（符号即度量变化，变小为好），审计与
# 投影读 ``speedup_pct``（正数为快；OT-7 净收益门裁撤前它还被回灌门槛判，
# 现已无门禁消费方）。搞反了不会报错，只会让"有收益"和"无收益"的判定整体
# 颠倒——故两者在同一处算出、各自命名。

# result_saver 落盘的计时字段与文件名形态（``{variant}_{mode}_{时间戳}.json``）。
# 取自脚本实现而非猜测：它是产出方，形状由它定。
RESULT_TIMING_FIELD = "kernel_avg_us"

# 噪声带：带内的变化既不算收益也不算劣化。与停止准则脚本的默认值一致。
DEFAULT_NOISE_BAND_PCT = 5.0


def _latest_result(directory: Any, prefix: str) -> Any | None:
    """入：``directory`` 结果目录、``prefix`` 文件名前缀（即 variant）。
    出：最新一份 result JSON 的路径；没有则 None。

    按文件名排序取最后一个——``result_saver`` 的文件名里带 UTC 时间戳，故字典序即
    时间序。``perf.json`` 那个轻量标记不在此列（它不是 result，没有计时字段）。
    """
    try:
        if not directory.is_dir():
            return None
        files = sorted(
            p for p in directory.glob(f"{prefix}_*.json") if p.stat().st_size > 0
        )
    except OSError:
        return None
    return files[-1] if files else None


def baseline_reading_present(tuning_dir: Any) -> bool:
    """入：``tuning_dir`` 算子产物目录。出：基线读数文件在不在。

    与 :func:`freeze_op_inputs` 的 ``op_baseline_result`` 同一取数口径
    （``_latest_result``）。给协调器的残局拨回判定用——两处各写一份会出现
    "冻结说在、拨回说不在"的口径漂移，而它不报错。
    """
    from pathlib import Path

    return _latest_result(Path(tuning_dir) / "baseline", "baseline") is not None


def round_result_present(tuning_dir: Any, edit_round: int) -> bool:
    """入：``tuning_dir`` 算子产物目录、``edit_round`` 编辑轮次。出：该轮读数在不在。

    与 :func:`freeze_op_inputs` 的 ``op_after_result`` 同一取数口径，消费方同上。
    """
    from pathlib import Path

    return (
        _latest_result(
            Path(tuning_dir) / "rounds" / f"{edit_round}", f"round{edit_round}"
        )
        is not None
    )


def read_timing(path: Any) -> float | None:
    """入：``path`` result JSON 路径。出：计时读数（微秒）；取不到为 None。

    **取不到返回 None 而不是 0**：0 会让收益计算得出一个看着正常的数（除零之外），
    而"没测到"与"测得是 0"是两件事。
    """
    data = _json(path) if path is not None else None
    if data is None:
        return None
    value = data.get(RESULT_TIMING_FIELD)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if value > 0 else None


def timing_delta(
    baseline_us: float | None, after_us: float | None, direction: str = "lower"
) -> dict[str, Any]:
    """入：基线与本轮的读数、``direction`` 收益方向（``lower`` 数值小为好，如耗时；
    ``higher`` 数值大为好，如吞吐/带宽）。出：``{speedup_pct, delta_pct, in_noise}``。

    ``delta_pct`` 恒为读数自身的变化（``(after - baseline) / baseline``）——"变了
    多少"与好坏无关；``speedup_pct`` 恒为改善幅度（正数=更好）：``lower`` 取
    ``-delta``、``higher`` 取 ``delta``。停止准则脚本按 ``direction`` 看
    ``delta_pct``；``speedup_pct`` 自 OT-7 净收益门裁撤（10-29 用户）后无门禁
    消费方，仍作审计事实随 predicate_inputs 落档。

    方向取错时两个值双双变号——收益判定整个颠倒，而每一步都不会报错。真机上正是
    这样翻的车：基线冻的是 E2E 吞吐（越大越好），收益却按耗时（越小越好）判。

    任一侧缺读数时三项皆为 None——不猜，也不当作零收益。
    """
    if baseline_us is None or after_us is None or baseline_us <= 0:
        return {"speedup_pct": None, "delta_pct": None, "in_noise": None}
    delta = (after_us - baseline_us) / baseline_us * 100.0
    speedup = delta if direction == "higher" else -delta
    return {
        "speedup_pct": round(speedup, 3),
        "delta_pct": round(delta, 3),
        "in_noise": abs(delta) < DEFAULT_NOISE_BAND_PCT,
    }


def edit_fingerprint(diff: str, untracked: Any = ()) -> str:
    """入：``diff`` patch 全文、``untracked`` 未纳入 diff 的新增文件名。出：指纹。

    指纹回答"这份编辑是哪一次落盘的"：同轮内多次落盘会覆盖 patch.diff/edit.json
    （最后落盘者赢），而实测只测过其中一次——条目配对全靠它对账（真机 #1：
    stop_state 的 mechanism 取自最后落盘的 edit.json、数字取自唯一一次实测，
    出生即错配）。

    比对走文本而非裸字节：patch 落盘用 write_text，Windows 上换行会被翻译成
    CRLF——与 ``executors.proposal._measured_duplicate`` 同一纪律。untracked
    参与指纹：diff 不含新增文件，只差新增文件的两份编辑在工程仓里不是同一份
    改动，实测结论不能互换
    """
    import hashlib

    digest = hashlib.sha256(diff.encode("utf-8"))
    for name in sorted(untracked or []):
        digest.update(name.encode("utf-8"))
    return digest.hexdigest()


def round_edit_fingerprint(round_dir: Any) -> str | None:
    """入：``round_dir`` 某编辑轮的产物目录（``rounds/<i>/``）。出：该轮**当前**
    编辑的指纹；patch 不在或读不出为 None（无从归属，按未测处理）。"""
    from pathlib import Path

    base = Path(round_dir)
    try:
        diff = (base / "patch.diff").read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    edit = _json(base / "edit.json") or {}
    return edit_fingerprint(diff, edit.get("untracked_not_in_diff"))


def _measured_for_current_edit(fingerprint: str | None, record: dict[str, Any]) -> bool:
    """实测记录（perf/accuracy）是否属于当前编辑：指纹对不上即不是——旧编辑
    的读数与结论不顶新编辑的门。"""
    return bool(fingerprint and record.get("measured_diff_sha256") == fingerprint)


def _valid_code_list(value: Any) -> tuple[int, ...]:
    """声明码的形态口径（#50）：非清单一律未声明。bool 是 int 子类：True 会
    混进整数比对，显式排除——plan 侧与 config 侧共用这一条，两处各写一份会
    漂成「plan 的 True 不算、config 的 True 算」。"""
    if not isinstance(value, list):
        return ()
    return tuple(
        code
        for code in value
        if isinstance(code, int) and not isinstance(code, bool)
    )


def _plan_suite_error_codes(base: Any) -> tuple[int, ...]:
    """入：``base`` 算子产物目录。出：plan 声明的「套件自身错误」退出码（#50）。

    退出码语义是**套件自己定的**（真机 1.95 的 apply_penalties：1=异常、
    2=断言失败、3=套件错误；pytest 另一套），控制面不猜——提案在
    ``accuracy_suite_error_codes`` 里按套件源码声明。形态不合法（缺键/非
    清单/非整数）一律视为未声明：宁可按旧口径把套件自爆记成未通过被人
    看见，不可把合法的未通过吞成「无效测量」。
    """
    from pathlib import Path

    plan = _json(Path(base) / "plan.json")
    return _valid_code_list(
        plan.get("accuracy_suite_error_codes") if isinstance(plan, dict) else None
    )


def suite_error_codes(base: Any) -> tuple[int, ...]:
    """入：``base`` 算子产物目录。出：**生效**的「套件自身错误」退出码——声明
    码的唯一合并口径，冻结侧的无效化判定与派发侧的执行器传参都从这取。

    plan 声明优先（套件源码的语义由读过它的 agent 按算子声明，per-op 特异）；
    plan 未声明（含形态不合法）时回退 ``baseline/resolved.json`` 的 tuning 段
    ——那是 run setup 时就落盘的人类通道（e2e_config.yaml 的 tuning 段，resolver
    原样透传）。补这一层的实锤是真机 r28：装新版本后 resume，首 tick 的判定就
    消费在盘旧记录，而 plan 还没有任何机会声明——CANDIDATE_EDIT 态机器不向
    plan 要提案，agent 只能在烧轮之后才被调起，「先重提 plan 再判旧件」的
    恢复弧在机器次序上不可执行，首发必烧。config 在盘上，装机后第一 tick
    就读得到。两侧都未声明维持 #50 口径：按业务判据收账。

    回退源由目录布局定位：``base`` 是 ``round-N/tuning/<op>/``（或无选中算子时
    的 ``round-N/tuning/``），向上找最近的 ``baseline/resolved.json``——run 目录
    是最近的一个，先命中即返回；找不到按未声明处理（退化为 #50 原口径）。
    """
    from pathlib import Path

    plan_codes = _plan_suite_error_codes(base)
    if plan_codes:
        return plan_codes
    for ancestor in Path(base).parents:
        resolved_path = ancestor / "baseline" / "resolved.json"
        if resolved_path.is_file():
            resolved = _json(resolved_path) or {}
            tuning = resolved.get("tuning")
            return _valid_code_list(
                tuning.get("accuracy_suite_error_codes")
                if isinstance(tuning, dict)
                else None
            )
    return ()


def round_timings(base: Any, edit_round: int) -> dict[str, Any]:
    """入：``base`` 本算子的产物目录、``edit_round`` 迭代轮次。
    出：``{baseline_us, after_us, speedup_pct, delta_pct, in_noise}``。

    给执行器用的公开入口：它要把收益写进 ``perf.json``，而**口径与符号必须与冻结
    这边同源**——各算一遍就会出现"两个事实源"，而两者不一致时不报错。

    收益方向从 ``scope.json`` 读回：方向是基线口径的一部分（哪个方向的读数算好），
    事实源只有基线冻下的那份 scope，不由调用方另给。
    """
    baseline_us = read_timing(_latest_result(base / "baseline", "baseline"))
    after_us = read_timing(
        _latest_result(base / "rounds" / f"{edit_round}", f"round{edit_round}")
    )
    scope = _json(base / "scope.json") or {}
    return {
        "baseline_us": baseline_us,
        "after_us": after_us,
        **timing_delta(
            baseline_us, after_us, str(scope.get("timing_direction") or "lower")
        ),
    }


def iteration_state(
    base: Any, *, edit_round: int, goal_pct: Any = None
) -> dict[str, Any]:
    """组装迭代状态：停止准则脚本与 agent 提示词各消费一份，此处同源产出。

    入：``base`` 本算子的产物目录、``edit_round`` 当前迭代轮次、``goal_pct`` 显式
    收益目标（正数才生效，其余按未配置处理，由脚本按噪声带判）。出：``state`` 字典。

    形状取自 ``stop_condition_eval.py`` 的实现（它是消费方）。**注意该脚本的文档
    示例与它自己的代码符号相反**：示例写 ``delta_pct: 32.6`` 表示收益，而代码里
    ``direction=lower`` 时达标判据是 ``d <= -threshold``，即收益为负数。以代码为准。

    收益方向从 ``scope.json`` 读回（此前硬编码 lower，吞吐类基线会被按耗时判收益，
    符号整个颠倒）。此前这个键也没有产出方，停止准则任务拿到的是空字典。

    投影（``agents/projection.py``）也从这里取数渲染"已试过的编辑与实测结果"：
    同一个组装器喂两处，提示词里各轮数字与停止准则判据用的就不会是两套口径。

    读数与精度按编辑指纹对账（真机 #1）：同轮内再次落盘编辑后，旧实测对新编辑
    无从归属——对不上指纹的轮次按"未测到"处理，mechanism 仍如实记当前编辑。

    撞声明码的套件自爆与门禁同口径判无效测量（#50）：停止脚本的硬门禁对
    ``precision != "pass"`` 一律 ``rollback_and_stop``，先于声明落盘的旧 FAIL 若以
    "fail" 入账，幻影精度失败会烧掉整个候选（r28 rounds/1：exit 3 早于任何声明
    落盘，停止准则是门禁与派发之外被漏掉的第三个消费者）——同一份测量不能
    两处两个结论。
    """
    # 显式目标只认正数：0/负数/非数一律按"未配置"落 None（真机账 #4）。0 是各处
    # 缺省门槛的形状，透传会让脚本把达标线判成 0——一轮微量改善且精度通过即停，
    # 噪声带就是防这个的；宁可漏传不可传 0。缺省 --goal 5.0 与噪声带同值，故
    # 无显式目标的 run 数值上完全不动现状
    if (
        isinstance(goal_pct, (int, float))
        and not isinstance(goal_pct, bool)
        and 0 < float(goal_pct) < float("inf")
    ):
        goal_pct = float(goal_pct)
    else:
        goal_pct = None
    baseline_us = read_timing(_latest_result(base / "baseline", "baseline"))
    plan = _json(base / "plan.json") or {}
    scope = _json(base / "scope.json") or {}
    direction = str(scope.get("timing_direction") or "lower")
    rounds: list[dict[str, Any]] = []
    codes = suite_error_codes(base)
    for index in range(1, max(int(edit_round), 1) + 1):
        round_dir = base / "rounds" / f"{index}"
        # 指纹对账（真机 #1）：数字与精度只在与当前编辑同指纹时入账——同轮多次
        # 落盘时最后落盘者赢 edit.json/patch.diff、实测者赢 result/accuracy，
        # 对不上就把该轮按"未测到"处理，不把旧编辑的数安在新编辑头上
        fingerprint = round_edit_fingerprint(round_dir)
        accuracy = _json(round_dir / "accuracy.json")
        after_us = (
            read_timing(_latest_result(round_dir, f"round{index}"))
            if _measured_for_current_edit(
                fingerprint, _json(round_dir / "perf.json") or {}
            )
            else None
        )
        delta = timing_delta(baseline_us, after_us, direction)
        edit = _json(round_dir / "edit.json") or {}
        # 精度三种不入账：没测到（写 pass 是替没跑过的测试宣布通过）、指纹对
        # 不上（那是另一份编辑的结论）、撞声明码的套件自爆（#50，含先于声明
        # 落盘的旧件）。脚本对 None 的处置是"不计入硬门禁"，对 "fail" 是一票
        # rollback_and_stop——先于声明落盘的旧自爆以 "fail" 入账，幻影精度失败
        # 就烧掉整个候选（r28 rounds/1 实锤形态）；门禁对同一份记录已按「未测
        # 到」重派，这里再落 "fail" 会成同一份测量两处两个结论
        precision = None
        if (
            accuracy is not None
            and _measured_for_current_edit(fingerprint, accuracy)
            and int(accuracy.get("exit_code") or 0) not in codes
        ):
            precision = "pass" if accuracy.get("pass") else "fail"
        rounds.append(
            {
                "round": index,
                "mechanism": edit.get("variable") or plan.get("mechanism") or "",
                "precision": precision,
                "delta_pct": delta["delta_pct"],
                "in_noise": delta["in_noise"],
                # 绝对读数与方向化收益一并给出（2026-10 真机 #28：只有 delta_pct
                # 时，-6.4% 的劣化在 agent 眼里与"6.4% 的变化"无法区分——它不知
                # 道该回退重试还是乘胜追击。speedup 正数=更好，与方向无关）
                "after_us": after_us,
                "speedup_pct": delta["speedup_pct"],
            }
        )
    return {
        "operator": str(getattr(base, "name", "") or ""),
        # 基线绝对读数放顶层：各轮 delta 都是"相对谁"算的，那个"谁"本身也得在场，
        # 否则读数只能靠 delta 反推——而 delta 的符号还依赖 direction 才可解读
        "baseline_us": baseline_us,
        "goal": {
            "metric": RESULT_TIMING_FIELD,
            "direction": direction,
            "goal_pct": goal_pct,
            "noise_band_pct": DEFAULT_NOISE_BAND_PCT,
        },
        "rounds": rounds,
        # 剩余/已证伪的机制由提案在 plan.json 里声明；没声明时两者皆空，而空的
        # "已证伪"会使"候选耗尽"那条规则不触发——迭代上限由 MAX_EDIT_ROUNDS 兜
        "candidates": {
            "remaining": plan.get("remaining_mechanisms") or [],
            "exhausted": plan.get("exhausted_mechanisms") or [],
        },
        "hardware_limit_evidence": plan.get("hardware_limit_evidence"),
        "budget": {"max_rounds": MAX_EDIT_ROUNDS, "deadline": None},
    }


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
    """OP_BASELINE → OP_PROFILE / REJECT：OT-1、OT-2。

    ``build_failed`` 由协调器从任务表数出（当前候选的 ``op.baseline`` 在**同一
    量具身份**下连败满 ``BENCH_FAILURES_TO_REJECT`` 次——基准命令非零退出）：
    量具自爆先经两连败开窗（``op_bench_window`` 停派等修，见 ``pending_proposal``
    与 ``bench_failure_state``），窗停派后按构造到不了四连败——这条是强派路径
    （--unblock 恢复、并发排队越过 pending 闸）的安全带；弃候选的正常出口是
    教过的产物门（tuning_result build_failed），量具修复或换 plan 则换身份清账
    （#51，真机 115 r30 实锤：量具自爆被记成候选判决，11.5% 头号候选白烧）。
    原先这里还读 ``build_ok`` / ``engineering_tests_pass`` 两个无人写的键——前者
    是本键的否定式冗余，后者设想的"基线前工程正确性全集"没有执行器产它（读
    一个没人写的键，恒走默认即恒放行），均已拔除。
    """
    gates = {
        # scope 在**且口径与当前提案一致**：脱节的 scope 是旧量尺，不算建好的基线
        # ——否则协调器把状态拨回来后，盘上的旧产物会让本门同 tick 又放行出去，
        # 重测基线永远轮不到（``op_baseline_stale`` 由协调器比对 plan 与 scope 得出）
        "OT-1": bool(inputs.get("scope_present"))
        and not inputs.get("op_baseline_stale"),
        "OT-2": bool(inputs.get("baseline_present")),
    }
    if inputs.get("build_failed"):
        return _decision(
            REJECT,
            OpReason.REJECT_ENV_OR_BUILD,
            gates,
            inputs,
            "基准命令在同一份量具身份下四连败——环境或量具起不来，换次候选",
        )
    if all(gates.values()):
        return _decision(OP_PROFILE, OpReason.BASELINE_READY, gates, inputs)
    return None  # 基线尚未建好


def _op_profile(inputs: dict[str, Any]) -> OpDecision | None:
    """OP_PROFILE → BOUND_ANALYSIS / 自环重采 / REJECT：OT-3。

    OT-3b 是**早绑定门**（真机 115 round 2）：采集配置漏了
    aic-metrics=PipeUtilization 时，msopprof 照样成功出默认五件套，缺口迟绑定
    到 BOUND_ANALYSIS 的 bound_analyze 三连败才爆——baseline（82.4s）+profile
    （89.7s）已烧完。在交付件上直接核对消费方的契约输入，缺它就拨回重采并
    说破改法：重提 op.plan 修 msopprof_args 即可，基准口径未变不用重测。

    错通道形态（交付件在而契约输入缺）**不走 RECOLLECT**：用同一份
    msopprof_args 再采还是同一套错通道产物，自环只会把 89.7s×N 烧在确定性
    复现上、还白烧重采预算。停留等修正后的新 plan——``pending_proposal``
    据同一组事实停派重采并把修法渲染给 agent（115 刀），新 plan 落地即按
    纪元判旧交付件过期、转入下面的重采分支。
    """
    gates = {
        "OT-3": bool(inputs.get("msopprof_present")),
        "OT-3b": bool(inputs.get("profile_has_pipe_csv")),
    }
    if gates["OT-3"] and gates["OT-3b"]:
        return _decision(BOUND_ANALYSIS, OpReason.PROFILE_READY, gates, inputs)
    # 采集没执行过就停留——"尚未采集"不是"采集失败"
    if "op.msopprof" not in (inputs.get("completed_kinds") or []):
        return None
    if gates["OT-3"] and not gates["OT-3b"]:
        # 错通道是采集配置问题不是偶发失败：停在这里等新 plan，重采交给
        # 纪元失效后的第一次判定
        return None
    # 采集通道自爆窗（#53，r004 证伪修正）：空交付件两连败（``prof_failure_state``
    # 按身份章归账）是确定性失败，再派只重复同一个失败——停在这里等修正后的
    # 新 plan，尾行与修法经 ``pending_proposal`` 递到 agent 面前（r004 实锤的
    # 原路径：此分支盲走 RECOLLECT 自环，全 tick 零 agent 事件，三笔烧完 kind
    # 熔断，#52 埋好的尾行无人消费）
    if inputs.get("op_prof_window"):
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
    """BOUND_ANALYSIS → CANDIDATE_EDIT / OP_PROFILE：OT-4。

    **无证据不得先猜瓶颈。** 有结论而无证据链或无置信度时停留——这不是"判定失败"，
    而是"判定还没做完"：初筛给出的是候选方向，证据与反证要由提案补上。

    交付件形态缺口在消费点补检（真机 115 round 2）：错通道产物越过早绑定门
    停在这里时，OT-3b 的位置在 OP_PROFILE、对已越过它的状态从不回头，
    bound_analyze 只能三连瞬败烧计数（baseline 82.4s+profile 89.7s 已烧完
    才爆）。**只咬错通道形态**（交付件在而契约输入缺）——它让本状态的判定
    原料确定性地不存在，重跑 bound_analyze 多少次都一样；交付件整个不在的
    形态不属于它（verdict 提案路径照走，口径变了另有拨回）。这条边不烧
    重采预算：coordinator._advance_op_state 对回到采集的非 RECOLLECT 边
    清零计数。
    """
    gates = {
        "OT-4": bool(inputs.get("bound_present"))
        and bool(inputs.get("bound_kind"))
        and bool(inputs.get("bound_has_evidence"))
        and inputs.get("bound_confidence") is not None
    }
    if gates["OT-4"]:
        return _decision(CANDIDATE_EDIT, OpReason.BOUND_SETTLED, gates, inputs)
    if bool(inputs.get("msopprof_present")) and not bool(
        inputs.get("profile_has_pipe_csv")
    ):
        return _decision(
            OP_PROFILE,
            OpReason.PROFILE_FORM_BACK,
            gates,
            inputs,
            "msopprof 交付件缺 PipeUtilization*.csv（bound_analyzer 的契约"
            "输入）——错通道形态，拨回采集",
        )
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
    """OP_REVIEW → CRITIC_GATE / CANDIDATE_EDIT / OP_PROFILE / REJECT：OT-6。

    OT-7 净收益门已裁撤（10-29 用户：值不值得保留由 agent 在停止准则里自判，
    机器不复核收益值；申报与读数对不上的夹带归 OT-8 对账兜底）。副作用：此前
    「agent 明说放弃」的停止动作（rollback_and_stop 等）靠 OT-7 假值兜着进
    REJECT——门撤了若无显式分支会漏进 CRITIC_GATE，把明说不保留的候选交给
    审查裁决，故把 stop_condition_eval 的动作词表逐一认领。
    """
    gates = {
        "OT-6": bool(inputs.get("comparison_present"))
        and bool(inputs.get("stop_verdict_present"))
        and bool(inputs.get("precision_pass", inputs.get("accuracy_pass", False))),
    }
    if not inputs.get("stop_verdict_present"):
        return None  # 停止准则还没判

    action = inputs.get("stop_action")
    # refuted 是旧版脚本的词（盘上历史 verdict 仍可能带）；recollect 是外部
    # 评估器词表的对应词——语义同：假设被证伪，回采集重取
    if action in ("refuted", "recollect"):
        return _decision(
            OP_PROFILE,
            OpReason.BOUND_REFUTED,
            gates,
            inputs,
            "停止准则申报 refuted/recollect：Bound 假设被证据推翻，"
            "回到采集重取——不在错的假设上继续试",
        )
    if action == "continue":
        return _decision(CANDIDATE_EDIT, OpReason.NEXT_OP_ROUND, gates, inputs)
    # agent 自己判了不保留（精度门禁失败、连续无稳定收益、机制耗尽、预算
    # 上限等负结果申报；rollback_and_next 同义——转次候选）。此前这路靠
    # OT-7 假值兜着进 REJECT，现在显式认领，脚本 reason 随 detail 入档
    # （诚实负结果的证据链跟着 REJECT 事件走）
    if action in ("rollback_and_stop", "rollback_and_next"):
        reason = str(inputs.get("stop_reason") or "").strip()
        detail = (
            f"停止准则申报 {action}：agent 判定不保留本候选"
            "——回退编辑、记 aborted(candidate)、转次候选"
        )
        if reason:
            detail += f"（{reason}）"
        return _decision(REJECT, OpReason.REJECT_EXHAUSTED, gates, inputs, detail)

    # 已达停止准则（stop）：结论门禁过了即交审查
    if not gates["OT-6"]:
        return _decision(
            REJECT,
            OpReason.REJECT_BELOW_THRESHOLD,
            gates,
            inputs,
            "结论门禁未过：缺 comparison.md 或前后精度未全 pass",
        )
    return _decision(CRITIC_GATE, OpReason.CONVERGED, gates, inputs)


def _critic_gate(inputs: dict[str, Any]) -> OpDecision | None:
    """CRITIC_GATE → ACCEPT / CANDIDATE_EDIT / REJECT：OT-8。

    **确定性规则优先。** critic 只能在代码门禁已过的候选上行使否决权：OT-6
    未过时它的 approve 无效（那道门在上一个子状态就把路堵死了，走不到这里）。
    OT-7 净收益门已裁撤（10-29 用户：保留与否 agent 自判）——申报正收益夹
    负读数的夹带，由这里对账兜底。

    **无 verdict 不可进 REDEPLOY**，超时按 reject——拿不到审查结论时默认不合入，
    而不是默认合入。超时在执行器侧即落 reject verdict（critic 执行器契约：
    拿不到结论按 reject 落盘、不是判任务失败），到达这里时走下方 reject 边，
    超时来源留在 rationale 里随 detail 透传。"无 verdict + 超时标记"的形态没有
    产出方——这里曾单设读 ``critic_timed_out`` 的超时分支，键无写方、永不
    触发（真机 #5 除误导）：判据与机制不符的死分支比没有分支更糟。
    """
    verdict = inputs.get("critic_verdict")
    gates = {"OT-8": verdict in ("approve", "advise")}
    if verdict is None:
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


def _any_csv(directory: Any, epoch: float | None = None) -> bool:
    """入：``directory`` 目录、``epoch`` plan 纪元时刻（None 为不键控）。
    出：其下（含子目录）是否有纪元之后的非空 CSV。"""
    try:
        if not directory.is_dir():
            return False
        return any(
            _fresh_nonempty(p, epoch) for p in directory.rglob("*.csv")
        )
    except OSError:
        return False


def _pipe_csv(directory: Any, epoch: float | None = None) -> bool:
    """入：``directory`` msopprof 交付目录、``epoch`` plan 纪元时刻（None 为
    不键控）。出：其下有无纪元之后的 PipeUtilization*.csv。

    bound_analyzer（BOUND_ANALYSIS 的消费方）的契约输入是它——文件名带时间戳
    每 launch 一份，故按通配搜。缺它即采集配置漏了 aic-metrics=PipeUtilization，
    交付件在也白在。
    """
    try:
        if not directory.is_dir():
            return False
        return any(
            _fresh_nonempty(p, epoch)
            for p in directory.rglob("PipeUtilization*.csv")
        )
    except OSError:
        return False


def _fresh_nonempty(path: Any, epoch: float | None) -> bool:
    """入：``path`` 文件、``epoch`` plan 纪元时刻（None 为不键控）。
    出：文件非空且（键控时）晚于纪元。

    纪元是 plan.json 的 mtime——它每次接纳都重写，故即"最近一次采纳的采集
    参数"生效时刻。采集交付件早于它即陈旧：量的是另一组参数的形态，留着
    也不顶新账（真机 115 round 2 修通道重提 plan 后，torch profiler 的旧
    五件套还在 msopprof/ 里顶着 present）。不删现场产物（现场纪律），判定
    按纪元失效。文件不在同样按不 fresh 处置（此前靠 _any_csv/_pipe_csv 的
    外层 except 兜，⑥b 起它还被 freeze 的 bound_present 直调——防护内化，
    不存在＝不 fresh 在每个调用点都是同一句话）
    """
    try:
        info = path.stat()
        return info.st_size > 0 and (epoch is None or info.st_mtime > epoch)
    except OSError:
        return False


def plan_epoch(base: Any) -> float | None:
    """入：``base`` 算子产物目录。出：plan 纪元时刻（``plan.json`` 的 mtime）；
    plan 不在（从未提案过）为 None——调用方按不键控处置。

    「当前采集参数生效时刻」的**单点取数口**（⑥b）：msopprof 交付件的陈旧
    键控（``profile_form_facts``）、bound 判定的纪元键控（``bound_present``
    /``freeze_op_inputs``）、触发通道的幂等键（``tasks/bound_tools.py``）与
    提交门的 bound 纪元核对（``executors/proposal.py``）共用同一口径——
    五处各写一份 mtime 取法就会漂，漂后「判定判陈旧、门里判有效」这类
    跨面失配排查只能靠逐处比对。plan.json 每次接纳都重写，故即"最近一次
    采纳的采集参数"生效时刻。
    """
    from pathlib import Path

    try:
        return (Path(base) / "plan.json").stat().st_mtime
    except OSError:
        return None


def profile_form_facts(base: Any) -> tuple[bool, bool]:
    """入：``base`` 算子产物目录。出：(msopprof_present, profile_has_pipe_csv)。

    采集交付件形态的**唯一取数口**（115 刀）：``freeze_op_inputs`` 与投影
    （agents/projection——它不经过冻结输入）都从这取。``pending_proposal``
    的错通道分支靠这两项停派并渲染修法，各写一份会漂成「规划器停派说通道
    错、提示词看盘说没事」。
    """
    from pathlib import Path

    base = Path(base)
    # plan 不在（从未提案过）则不键控：退化成裸存在性，与既有口径一致
    epoch = plan_epoch(base)
    return _any_csv(base / "msopprof", epoch), _pipe_csv(base / "msopprof", epoch)


# ---------------------------------------------------------------- 在等什么


@dataclass(frozen=True)
class PendingProposal:
    """控制面此刻在等的那一条提案。

    ``action`` 动作名；``missing`` 缺的参数名（已带"或"关系的组合文本）；
    ``why`` 为什么缺了它这一步就走不了——给 agent 看的，不是给日志看的。
    """

    action: str
    missing: tuple[str, ...]
    why: str


def agent_task_failures(
    store: Any,
    *,
    phase: str = "",
    round_no: int = 0,
    kind: str = "",
    limit: int = 10,
) -> list[dict[str, Any]]:
    """出：agent 起源任务失败行的统一取数口（#56 单点）。

    入：``store`` 控制态；``phase`` / ``round_no`` 非空时按其过滤（空串/0＝不过滤，
    轮号从 1 起，0 不会与真实轮撞）；``kind`` 非空只看该动作；``limit`` 取最近几笔。

    「证据不在渲染面＝不存在」在提交通道的复发（#56，serial 26 实锤）：op.edit 的
    指纹校验在会话结束后的派发层才跑（coordinator 先 runner 后 dispatch），被拒
    会话自己永远读不到自己的拒绝——能读到它的只有下一段会话。而它读得着的面里，
    ``why_denied`` 只含 policy 拒绝、``op_metrics`` 只读成功行，四处全盲，会话据此
    自评「红线全守」。这个取数口是拒收事实的唯一单点：pending_proposal 的拒收
    感知、投影的失败提案节、``why_denied`` 的 task 层补全全部经它取数——三处各写
    一份会漂成「提示词说被拒、停泊文案说在等、查询面说无事发生」。

    行序＝任务表插入序（与投影 ``failed_proposals`` 的 ``[-limit:]`` 同一假设）。
    ``error`` 截 400 字，与失败提案节同长——拒绝文案的可执行指引段必须完整在内。
    """
    from msagent.tuner_orchestrator.intents.router import AGENT_ORIGIN

    rows: list[dict[str, Any]] = []
    for row in store.tasks_by_state("failed"):
        if row.get("origin") != AGENT_ORIGIN:
            continue
        if phase and row.get("phase") != phase:
            continue
        if round_no and int(row.get("round_no") or 0) != round_no:
            continue
        if kind and row.get("kind") != kind:
            continue
        rows.append(
            {
                "kind": row.get("kind"),
                "error": str(row.get("error") or "")[:400],
                "error_class": row.get("error_class"),
                "phase": row.get("phase"),
                "round_no": row.get("round_no"),
                "task_id": row.get("task_id"),
            }
        )
    return rows[-limit:] if len(rows) > limit else list(rows)


def last_edit_refusal(
    store: Any, *, phase: str, round_no: int
) -> dict[str, Any] | None:
    """出：本阶段本轮最后一笔 agent 起源 op.edit 的拒收（无则 None）。

    pending_proposal 拒收感知（#56）的事实源，经 :func:`agent_task_failures` 取数。
    只看本轮：拒收属当轮提交的账，跨轮携带会把上轮的拒绝说给下轮的新现场。
    """
    failures = agent_task_failures(
        store, phase=phase, round_no=round_no, kind="op.edit", limit=1
    )
    return failures[-1] if failures else None


def pending_proposal(
    inputs: dict[str, Any],
    *,
    bound_analyzed: bool,
    edit_refusal: dict[str, Any] | None,
) -> PendingProposal | None:
    """算出控制面此刻在等哪一条提案。

    入：``inputs`` 阶段级冻结输入（需 ``op_state``、``op_plan``）、``bound_analyzed``
    初筛任务是否已完成、``edit_refusal`` 本轮最后一笔 agent 起源 op.edit 的拒收
    （:func:`last_edit_refusal` 取数，无拒收时传 None）。出：:class:`PendingProposal`；
    无所等待（确定性任务可派）时为 None。

    ``bound_analyzed`` 与 ``edit_refusal`` 都做成**必填关键字**而不是从 ``inputs``
    里取：两个都是任务状态而非产物，不在冻结输入的白名单里，凭空去 ``inputs.get``
    就是又造一个"读一个没人写的东西"。必填则没有调用方能忘记给——忘给
    ``edit_refusal``＝CANDIDATE_EDIT 的等待文案退回无条件「等 op.edit」，serial 26
    实锤那正是 pending 面与提交门互指成环的环点（机器在等它刚拒收过的事）。

    **这是规划器与提示词的共同事实源。** 规划器据它决定"派不派任务"，提示词据它
    渲染"你现在该提什么"。分成两份实现的代价真机付过两次：一次是规划器拦住了而提示词
    没说要什么，agent 跑了 62 步 0 提案；一次是 agent 取了一遍 state 就收手——**它从
    提示词里读不出控制面在等它**，而控制面也不会主动说。

    两处判断必须同源，否则会漂移成"规划器要 A 而提示词说给 B"，那种不一致不报错：
    提案照样被接纳、任务照样不被派，双方各自等对方。
    """
    state = str(inputs.get("op_state") or OP_BASELINE)
    plan = inputs.get("op_plan") or {}
    if not isinstance(plan, dict):
        plan = {}

    # 终态优先于一切（含拒收）：ACCEPT/REJECT 无出边，机器对这个候选的任何新
    # 提案都不再消费。真机 #29 就栽在这句缺席——REJECT 后两轮 resume 各调起一
    # 次 agent，agent 即兴提 op.edit（意图层照收、编辑照落盘），机器停在 REJECT
    # 一步不动，编辑全成孤儿。出口只有阶段层的调优结论（tuning_result）
    if state in (ACCEPT, REJECT):
        # 字段清单从 handoff 契约单源渲染，不在此手抄（#30：手抄的七字段与 schema
        # 的九字段脱节，真机 a30 一字不差按这份清单交付，被 handoff 拒掉
        # round/op 两个必填——它给出的每个字都照做了，缺的字单上说没有）
        from msagent.tuner_orchestrator.phases import handoff
        from msagent.tuner_orchestrator.phases import model as pm

        fields = "\n".join(handoff.required_fields(pm.OPERATOR_TUNING))
        if state == REJECT:
            why = (
                "本候选已被判弃，子状态机不再消费它的任何新提案——op.edit 提了"
                "也会被拒收。请交付本候选的调优结论：把 JSON 写到 "
                "round-<轮号>/tuning/tuning_result.json（execute 落盘），必填字段"
                "（与 handoff 契约同源，一项都不能少）：\n" + fields + "\n"
                "候选连基线都没建起来则 build_failed=true，comparison 仍须给非空串"
                "——schema 零错才放行出口。写完 SUBMIT_RESULT 登记"
                "（artifact_type=tuning_result）。控制面据此转次候选"
                "（ATTRIBUTION）——下一个候选从新基线重来，与本候选的编辑轮次无关"
            )
        else:
            why = (
                "本候选已过结论门禁（ACCEPT），等调优结论回传以判定回灌。把 JSON "
                "写到 round-<轮号>/tuning/tuning_result.json（execute 落盘），"
                "必填字段（与 handoff 契约同源，一项都不能少）：\n" + fields + "\n"
                "写完 SUBMIT_RESULT 登记，控制面据此进入回灌（REDEPLOY）"
            )
        return PendingProposal(
            action="SUBMIT_RESULT（tuning_result）",
            missing=(
                "round",
                "op",
                "converged",
                "critic_verdict",
                "op_speedup_pct",
                "comparison",
            ),
            why=why,
        )

    # 拒收优先于其余子状态判断：plan 的内容被执行器判为不合法（卡钉门、词表、
    # 缺必填）时，机器停在哪个子状态都一样——重派同一个任务只会重复同一个失败。
    # 真机 op.perf 四连败熔断、每次 --unblock 再烧一次，就是拒收没有停派语义
    # 时的形状。事实的产出方是协调器（``op_plan_refused`` 事件键控 plan 内容
    # 摘要），此处只判断"当前这份 plan 是否仍被拒着"
    refusal = inputs.get("op_refusal")
    if isinstance(refusal, dict) and refusal.get("error"):
        kind = str(refusal.get("kind") or "plan 源任务")
        return PendingProposal(
            action="op.plan",
            missing=(f"修正 {kind} 所用参数后重提",),
            why=(
                f"{kind} 拒收过当前这份 plan 的内容：{refusal['error']}。\n"
                "拒收按内容判定，重派多少次都一样，故控制面停派等新提案。"
                "注意重提若动了基准口径（benchmark_command、读法、方向），控制面"
                "会自动拨回重测基线、并回退本轮编辑现场——新基线落盘后编辑要"
                "重新提"
            ),
        )

    if state == OP_BASELINE:
        # 量具自爆窗口（#51，真机 115 r30 实锤）：agent 写的基准脚本一行
        # kDouble bug 两连败，烧掉 11.5% 头号候选——可基线跑在拨回后的干净
        # 参考树上，对候选机制证据量为零：量具自爆被记成了候选判决。两连败
        # 后停派开窗（同键同源：规划器停派与提示词文案都从本函数走），候选
        # 不烧、轮次不动，把失败尾行与修法递到 agent 面前
        if inputs.get("op_bench_window"):
            tails = tuple(inputs.get("op_bench_tails") or ())
            shown = "\n".join(f"    {t}" for t in tails) or "    （失败行未带错误文本）"
            return PendingProposal(
                action="op.plan",
                missing=("修好的量具（基准命令或其脚本文件）",),
                why=(
                    "基准命令在同一份量具身份下两连败：这是量具自爆，不是候选"
                    "判决——基线跑在拨回后的干净参考树上，对候选机制证据量为零，"
                    "候选与轮次都不动，控制面停派等你修量具。最近两笔失败的末行：\n"
                    f"{shown}\n"
                    "修法：改 benchmark_command 重提；或修脚本文件——plan 里声明"
                    " benchmark_files（基准命令调用的脚本路径清单，绝对路径原样、"
                    "相对路径相对 run 目录），声明后修文件即换量具身份、连败账"
                    "自动清，不用重提 op.plan，下一 tick 自动重派基线。身份一变"
                    "旧账即清；环境侧自愈（命令与文件都没坏过）要重试的，给 plan"
                    "加 benchmark_files 声明或任何内容变化后重提——与 plan 拒收"
                    "同一条内容键纪律，原样重提同一份 plan 不清账。确认量具修不"
                    "好、要跳过本候选换次候选的：把 tuning_result.json"
                    "（build_failed=true，九字段按 handoff 契约）写进 "
                    "round-<轮号>/tuning/ 后 SUBMIT_RESULT 登记，控制面据此转"
                    "次候选"
                ),
            )
        missing: list[str] = []
        if not plan.get("benchmark_command"):
            missing.append("benchmark_command")
        if not (plan.get("timing_regex") or plan.get("timing_json_field")):
            missing.append("timing_regex 或 timing_json_field（二选一）")
        if not missing:
            return None
        return PendingProposal(
            action="op.plan",
            missing=tuple(missing),
            why=(
                "基线由控制面跑你给的基准命令再记录，result_saver 只记录不测量。"
                "没有命令与耗时读法就建不了不可变基线，而后续每一轮都以它为比较基准，"
                "所以整段算子调优会停在这里"
            ),
        )

    if state == OP_PROFILE:
        # 采集通道自爆窗（#53，真机 r003/r004 实锤）：msopprof 空交付件两连败
        # ——exit 0 零指标 CSV，EE1003 卡号越界这类病灶只在执行器错误尾行里
        # （#52 已渲染）。同源纪律：规划器停派与这里的文案都从
        # ``prof_failure_state`` 的冻结键取
        if inputs.get("op_prof_window"):
            tails = tuple(inputs.get("op_prof_tails") or ())
            shown = (
                "\n".join(f"    {t}" for t in tails)
                or "    （失败行未带错误文本）"
            )
            return PendingProposal(
                action="op.plan",
                missing=("修正后的 msopprof_args（经 op.plan 重提）",),
                why=(
                    "采集命令在同一份 plan 下两连败：这是采集通道自爆，不是"
                    "候选判决——空交付件（msprof 对坏参数照样退出码 0 且零"
                    "指标 CSV）再采多少次都一样，控制面停派等你修参数。最近"
                    "两笔失败的末行：\n"
                    f"{shown}\n"
                    "完整输出在该次采集目录（msopprof/ 下按时间戳隔离的子"
                    "目录）的 msopprof.log。修法：改 msopprof_args 后重提"
                    " op.plan——新 plan 即新身份，连败账自动清、下一 tick 自动"
                    "重派。常见病灶是卡号越界（EE1003 Expected [0,2) 一类）："
                    "msprof 子进程只看得见 run 分到的设备，命令里裸指物理"
                    "卡号（npu-smi 全机视图里的号）必越界——去掉命令串里的卡号"
                    "指定（device/环境变量前缀），让子进程用可见域内默认卡。"
                    "病灶若在 --application 指向的工程文件里，修好后仍须重提"
                    " op.plan（msopprof_args 任意内容变化即可）——控制面只认"
                    " plan 变化换身份，改文件不重提则窗不解。确认修不好、要"
                    "跳过本候选换次候选的：把 tuning_result.json"
                    "（build_failed=true，九字段按 handoff 契约）写进 "
                    "round-<轮号>/tuning/ 后 SUBMIT_RESULT 登记，控制面据此转"
                    "次候选"
                ),
            )
        # 错通道形态（真机 115 round 2，115 刀）：交付件在而 bound_analyzer 的
        # 契约输入（PipeUtilization*.csv）不在。同一份 msopprof_args 再采还是
        # 同一套缺，控制面已停派重采（见 ``_op_profile``）——把它渲染成等待项，
        # 规划器停派与提示词文案同键同源。修法在参数层，不必改 harness 文件
        if inputs.get("op_msopprof_present") and not inputs.get(
            "op_profile_has_pipe_csv"
        ):
            return PendingProposal(
                action="op.plan",
                missing=("msopprof_args（改走 msprof op CLI）",),
                why=(
                    "msopprof 交付件缺 PipeUtilization*.csv——bound_analyzer 的"
                    "契约输入，缺它初筛做不了。PipeUtilization*.csv 只有"
                    " msprof op CLI 产出（参数 aic-metrics=PipeUtilization）；"
                    "torch_npu profiler 只出 ASCEND_PROFILER_OUTPUT 默认套，"
                    "给它加参数也不产（产出目录带 rank*_ascend_pt 即是走了"
                    "这条）。这是采集配置问题不是偶发失败：同一份 msopprof_args"
                    " 再采还是同样的缺，控制面已停派重采。修法：把 msopprof_args"
                    " 改成 msprof op CLI 的参数列表（含"
                    " aic-metrics=PipeUtilization）后重提 op.plan——新 plan 落地"
                    " 即判旧交付件过期并自动重采；基准口径未变，不用重测"
                ),
            )
        if plan.get("msopprof_args"):
            return None
        return PendingProposal(
            action="op.plan",
            missing=("msopprof_args",),
            why=(
                "采集参数由你给、采集由控制面执行（度量主权）。"
                "msopprof_args 两种形态皆可：`msprof op` 的参数列表（探测本机 "
                "--help 后照抄 `--flag value` 列表项，控制面原样接在 `msprof op` "
                "后），或含 command 键的字典（command 给一条完整的 shell 命令行，"
                "含 env 前缀与 &&，控制面经 bash -c 执行；其余键仅作说明）。"
                "控制面不替你构造参数——猜错的采集窗口会产出一份看似正常的无用交付件。"
                "卡号纪律：msprof 子进程只看得见 run 分到的设备，命令里别裸指"
                "物理卡号（npu-smi 全机视图里的号）——越界时 msprof 照样退出码 0"
                " 但零产出，看不出坏在哪"
            ),
        )

    if state == BOUND_ANALYSIS:
        # 初筛是确定性的，由协调器直派；初筛完才轮到证据化判定
        if not bound_analyzed:
            return None
        return PendingProposal(
            action="op.bound_verdict",
            missing=("bound", "evidence", "confidence"),
            why=(
                "初筛只给候选方向；带证据与置信度的判读经 `bound_verdict` 工具"
                "落盘（四要素：bound、evidence、confidence，可带 counter_evidence）"
                "——无证据不得先猜瓶颈。初筛没跑过或想重看读数，用 `bound_analyze` "
                "工具触发（同一次采集下幂等复用，读数在 bound_report.json 里用 "
                "get_artifact 读）；经 emit_intent 提案 op.bound_verdict 也可达，"
                "工具与提案落的是同一份 bound.json"
            ),
        )

    if state == CANDIDATE_EDIT:
        # 拒收感知（#56，serial 26 实锤）：op.edit 的指纹校验在会话结束后的派发层
        # 才跑，被拒会话读不到自己的拒绝，读它的只有下一段会话。此处若仍无条件说
        # 「等 op.edit」，下段会话照「控制面此刻在等什么」行动就是重提——机器在
        # 等它刚拒收过的事，pending 面与提交门互指成环。有拒收在案时改说：先按
        # 拒绝文案的指引重测刷新读数再提。原因文本不在此复述——失败提案节与这里
        # 是同一份事实的两个渲染面，复制文本才是第二事实源。
        refusal_lead = ""
        if isinstance(edit_refusal, dict) and edit_refusal.get("error"):
            refusal_lead = (
                "**你上一笔 op.edit 被拒收**——按拒绝文案的指引重测刷新读数后再"
                "提本条（拒绝文案在提示词「你被接纳的提案里，这些执行失败了」一"
                "节）；原样重提吃同一个拒绝。拒收不烧轮次。\n"
            )
        # 口径核一眼的教训来自真机 a15/a16 连着两次：scope 冻的是 E2E 整网读数，
        # 改的却是单个 kernel，直接提 diff 走完精度/性能，收益淹在 E2E 噪声里
        # 白烧一轮（且当时方向语义也是错的）。自动拨回只在 agent 重提 plan 时触发，
        # 没人提就永远不发生——把"先核口径"写进等什么，就是让这条判断发生在
        # 每一次 op.edit 之前。
        return PendingProposal(
            action="op.edit",
            missing=("diff", "variable"),
            why=(
                refusal_lead
                + "机制选择与改动全是判断类，控制面不替你改代码；单变量那一项另记。"
                "**提 diff 前先核一眼口径**：scope 冻的基准若是 E2E 整网读数而本轮"
                "改的是单个 kernel，先重提 op.plan 换算子级 microbench 口径"
                "（benchmark_command 换算子级 harness；读数是耗时/µs 则方向缺省即对，"
                "是吞吐/带宽必须显式 timing_direction=higher）——换了口径控制面"
                "自动拨回重测基线，新基线落盘后再回来提本条；E2E 读数对单 kernel "
                "改动太钝，收益会淹在噪声里白烧一轮"
            ),
        )

    if state == OP_ACCURACY:
        if plan.get("accuracy_command"):
            return None
        return PendingProposal(
            action="op.plan",
            missing=("accuracy_command", "accuracy_covers"),
            why=(
                "容差只能来自工程现有测试，控制面不替你构造精度命令。"
                "缺它精度那一步不会被规划，而算子级收益判不了"
            ),
        )

    return None


def active_plan_refusal(
    events: Any, plan_path: Any, *, round_no: int
) -> dict[str, Any] | None:
    """算出"当前这份 plan 是否仍被拒收着"（``Coordinator._op_facts`` 与投影 ``_pending`` 调）。

    入：``events`` ``op_plan_refused`` 事件行（``store.events`` 的原始返回）、
    ``plan_path`` 当前 plan.json 的路径、``round_no`` 轮号。
    出：拒收仍生效时为 ``{"kind": ..., "error": ...}``；已解除或无记录时为 None。

    拒收的解除条件是**提案换了内容**，不是任何清除动作：事件里记着失败时刻
    plan.json 的内容摘要，摘要对不上即解除。不比时间戳——事件与提案各写各的，
    时钟对不齐时"先后"这个依据本身就会说谎；内容摘要没有这个问题。**两处
    调用方必须共用本函数**：规划器据它停派、提示词据它说"在等什么"，各写一份
    会漂移成"规划器在等 A 而提示词说提 B"——那种不一致不报错。
    """
    import hashlib
    from pathlib import Path

    for row in reversed(list(events or [])):
        if int(row.get("round_no") or 0) != round_no:
            continue
        payload = row.get("payload") or {}
        digest = str(payload.get("plan_sha256") or "")
        if not digest:
            continue
        try:
            current = hashlib.sha256(Path(plan_path).read_bytes()).hexdigest()
        except OSError:
            # plan 都不在了：这份拒收无从键控，让缺参门去要新提案
            return None
        if current == digest:
            return {"kind": payload.get("kind"), "error": payload.get("error")}
        # 最新一条拒收针对的是旧内容：已解除
        return None
    return None


def bench_failure_state(
    rows: Any, plan_path: Any, op: str, *, round_no: int
) -> dict[str, Any] | None:
    """算量具身份与它名下的基准连败账（#51；协调器 ``_op_facts`` 与投影 ``_pending`` 调）。

    入：``rows`` 失败任务行（``store.tasks_by_state("failed")`` 的原始返回）、
    ``plan_path`` 当前 plan.json 的路径、``op`` 当前候选算子名、``round_no`` 轮号。
    出：plan 可读时为 ``{"gauge": {"plan": …, "tool": …}, "strikes": n,
    "window": bool, "reject": bool, "tails": (…)}``；plan 不在时为 None。

    量具身份是**纯内容键**：plan.json 全文摘要＋``benchmark_files`` 声明出的
    量具文件指纹。不比时间戳——与 ``active_plan_refusal`` 同一条纪律，事件与
    提案各写各的，时钟对不齐时"先后"这个依据本身会说谎，内容摘要没有这个
    问题。连败账只数身份对得上的失败行（派发时把本函数算出的身份盖进
    op.baseline 任务 params 的 ``bench_gauge``），修量具文件或换 plan 即换
    身份、旧账即清。**无章的失败行（装刀前派发的旧行）不匹配任何身份**——
    装机后干净起账。

    ``window``（≥ ``BENCH_FAILURES_TO_WINDOW``）：停派并渲染"修量具"等待项
    （``pending_proposal`` 的 OP_BASELINE 分支同源消费），候选不烧、轮次
    不动。``reject``（≥ ``BENCH_FAILURES_TO_REJECT``）：强派路径绕过停派的
    安全带（窗停派后按构造到不了 4），弃候选的正常出口是教的产物门
    （tuning_result build_failed），REJECT_ENV_OR_BUILD 换次候选。**两处
    调用方必须共用本函数**：协调器据它冻结事实、投影据它渲染在等什么，各写
    一份会漂成"规划器停派而提示词说等新提案"——那种不一致不报错。
    """
    import hashlib
    import json

    from pathlib import Path

    path = Path(plan_path)
    try:
        plan_bytes = path.read_bytes()
    except OSError:
        # plan 都不在了：身份无从键控，缺参门自会要新提案
        return None
    gauge = {
        "plan": hashlib.sha256(plan_bytes).hexdigest(),
        "tool": _bench_tool_fingerprint(_json(path) or {}, path.parents[3]),
    }

    strikes = 0
    matched: list[dict] = []
    for row in rows or []:
        if int(row.get("round_no") or 0) != round_no:
            continue
        if row.get("kind") != "op.baseline":
            continue
        if row.get("error_class") != BENCH_ERROR_CLASS:
            continue
        try:
            params = json.loads(row.get("params_json") or "{}")
        except ValueError:
            continue
        if not isinstance(params, dict):
            continue
        if str(params.get("op") or "") != op:
            continue
        if params.get("bench_gauge") != gauge:
            continue
        strikes += 1
        matched.append(row)

    # 尾行取最近两笔（ISO 时间戳同格式，字典序即时序），只给最后一行非空文本
    # ——kDouble 现场里 ERROR02007 的 RuntimeError 恰在末行，报错头反而没用
    matched.sort(key=lambda r: str(r.get("finished_at") or r.get("created_at") or ""))
    tails = tuple(error_tail(r.get("error")) for r in matched[-2:] if r.get("error"))
    return {
        "gauge": gauge,
        "strikes": strikes,
        "window": strikes >= BENCH_FAILURES_TO_WINDOW,
        "reject": strikes >= BENCH_FAILURES_TO_REJECT,
        "tails": tails,
    }


def prof_failure_state(
    rows: Any, plan_path: Any, op: str, *, round_no: int
) -> dict[str, Any] | None:
    """算采集身份与它名下的采集连败账（#53；协调器 ``_op_facts`` 与投影 ``_pending`` 调）。

    入：``rows`` 失败任务行（``store.tasks_by_state("failed")`` 的原始返回）、
    ``plan_path`` 当前 plan.json 的路径、``op`` 当前候选算子名、``round_no`` 轮号。
    出：plan 可读时为 ``{"gauge": {"plan": …}, "strikes": n, "window": bool,
    "tails": (…)}``；plan 不在时为 None。

    采集身份是**纯内容键**且比 ``bench_failure_state`` 简一档：msopprof_args
    全在 plan.json 里、没有独立量具文件要指纹，plan 全文摘要单键即身——改
    msopprof_args 重提 op.plan 即换身份、旧账即清（真机 r005 实证：命令串里
    删一个卡号前缀即新纪元）。不比时间戳，与 ``active_plan_refusal`` 同一条
    内容键纪律。连败账只数身份对得上的失败行（派发时把本函数算出的身份盖进
    op.msopprof 任务 params 的 ``prof_gauge``），**无章的失败行不匹配任何
    身份**——装刀前派发的旧行不入账，装机后干净起账。注意与基准窗的语义差：
    采集窗没有 ``benchmark_files`` 那样的文件声明通道——修 ``--application``
    指向的工程文件不换身份，窗的等待项文案因此把「重提 op.plan」钉成唯一
    解锁路。**两处调用方必须共用本函数**：协调器据它冻结事实、投影据它渲染
    在等什么，各写一份会漂成「规划器停派而提示词说等新提案」——那种不一致
    不报错。

    ``window``（≥ ``PROF_FAILURES_TO_WINDOW``）：停派并渲染「修采集参数」
    等待项（``pending_proposal`` 的 OP_PROFILE 分支同源消费）。plan 不可读
    时返回 None——窗不工作，``_op_profile`` 的 RECOLLECT 计数路作为降级
    路径接管。
    """
    import hashlib
    import json

    from pathlib import Path

    path = Path(plan_path)
    try:
        plan_bytes = path.read_bytes()
    except OSError:
        # plan 都不在了：身份无从键控，缺参门自会要新提案
        return None
    gauge = {"plan": hashlib.sha256(plan_bytes).hexdigest()}

    strikes = 0
    matched: list[dict] = []
    for row in rows or []:
        if int(row.get("round_no") or 0) != round_no:
            continue
        if row.get("kind") != "op.msopprof":
            continue
        if row.get("error_class") != PROF_ERROR_CLASS:
            continue
        try:
            params = json.loads(row.get("params_json") or "{}")
        except ValueError:
            continue
        if not isinstance(params, dict):
            continue
        if str(params.get("op") or "") != op:
            continue
        if params.get("prof_gauge") != gauge:
            continue
        strikes += 1
        matched.append(row)

    # 尾行取最近两笔——EE1003 现场里「Expected value: [0, 2)」恰在末行，
    # 报错头（EE1003 本身）反而没有可见域信息
    matched.sort(key=lambda r: str(r.get("finished_at") or r.get("created_at") or ""))
    tails = tuple(error_tail(r.get("error")) for r in matched[-2:] if r.get("error"))
    return {
        "gauge": gauge,
        "strikes": strikes,
        "window": strikes >= PROF_FAILURES_TO_WINDOW,
        "tails": tails,
    }


def error_tail(error: Any) -> str:
    """入：任务表 ``error`` 列文本。出：最后一个非空行，超长截断（提示词要的是病灶，不是全文）。"""
    lines = [ln.strip() for ln in str(error).splitlines() if ln.strip()]
    tail = lines[-1] if lines else "（失败行未带错误文本）"
    return tail if len(tail) <= 200 else tail[:197] + "…"


def _bench_tool_fingerprint(plan: dict[str, Any], base_dir: Any) -> str:
    """入：``plan``（benchmark_files 声明在其中）、``base_dir`` 相对路径的锚（run 目录）。出：指纹串。

    未声明（或声明了空清单）＝固定值 ``undeclared``：修量具文件不换身份、不清
    连败账，须改命令重提 plan——开窗文案把这条讲明。声明了＝各文件内容摘要按
    声明序拼合；文件不在＝缺席标记（缺席与在场内容可区分：脚本后来落盘也换
    身份）。派发与对账从同一份 plan 出发，解析规则只有一条：绝对路径原样、
    相对路径相对 run 目录。
    """
    import hashlib

    from pathlib import Path

    declared = plan.get("benchmark_files")
    if not isinstance(declared, list) or not declared:
        return "undeclared"
    parts: list[str] = []
    for name in declared:
        if not isinstance(name, str) or not name.strip():
            parts.append("invalid")
            continue
        target = Path(name)
        if not target.is_absolute():
            target = Path(base_dir) / target
        try:
            with target.open("rb") as fh:
                data = fh.read(BENCH_FILE_MAX_BYTES)
        except OSError:
            parts.append(f"absent:{name}")
            continue
        parts.append(hashlib.sha256(data).hexdigest())
    return ";".join(parts)
