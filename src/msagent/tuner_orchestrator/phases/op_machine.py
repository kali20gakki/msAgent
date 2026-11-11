"""OPERATOR_TUNING 的子状态机：四段收敛后的五个子状态与 OT 门禁。

顶层阶段机回答"流水走到哪一段"，本子状态机回答"这一个算子调到哪一步"。两者同构
而不共用：子状态的迁移频次比阶段高一个量级（每个候选内多轮迭代），混进顶层迁移表
会让阶段历史被 patch 轮次淹没，``tuner replay`` 也就读不出流水形状了。

四段收敛（P2.7 ①②③，10-29 拍板）后的子状态：

===================  ========================================================
``OP_BASELINE``      机器纯代码段：op.baseline＋op.msopprof 测量采集两锚点
``CANDIDATE_EDIT``   agent 会话：改-测循环（run_test）＋Bound 判读工具＋提交
``CRITIC_GATE``      独立审查（OT-8 对账；comparison 在此段生成）
``ACCEPT``/``REJECT`` 终态
===================  ========================================================

切线原则：**测量采集＝机器锚点、分析判读＝会话工具、校验＝门**。原九态里的
OP_PROFILE 并回机器段（采集本就是机器锚点），BOUND_ANALYSIS/OP_ACCURACY/
OP_PERF/OP_REVIEW 移入会话——bound 判读已工具化（⑥a）、精度与性能测量走
run_test（改-测循环一场内完成）、停止判定归 agent 自判（OT-7 撤后保留与否它
说了算）。

**判定是纯函数。** 与顶层谓词同一套做法：输入先冻结成扁平数据，再交纯函数算下一个
子状态，故可离线重放。门禁编号 OT-1~OT-8 与设计文档一一对应（OT-4/OT-5 随态撤
而退役、OT-7 已裁撤，编号留档不复用）。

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
    "gate_failure_state",
    "GATE_ERROR_CLASS",
    "BENCH_ERROR_CLASS",
    "PROF_ERROR_CLASS",
    "BENCH_FAILURES_TO_WINDOW",
    "BENCH_FAILURES_TO_REJECT",
    "decide_next_op_state",
    "freeze_op_inputs",
    "profile_form_facts",
    "baseline_anchor_facts",
    "accuracy_reading_state",
    "perf_measured_for",
    "perf_record_for",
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

# 四段收敛（P2.7 ①②③，10-29 拍板）：机器纯代码段（OP_BASELINE＝op.baseline＋
# op.msopprof 两采集锚点）→ agent 会话（CANDIDATE_EDIT＝改-测循环＋提交）→
# CRITIC_GATE → ACCEPT / REJECT。被移走的五态各有去处：OP_PROFILE 并回机器段
# （采集本就是机器锚点，两锚点同段）、BOUND_ANALYSIS/OP_ACCURACY/OP_PERF/
# OP_REVIEW 移入会话——bound 判读已工具化（⑥a），精度与性能测量走 run_test
# （改-测循环在一场内完成「改 → 测 → 加改 → 再测 → 提交」），停止判定归
# agent 自判（OT-7 撤后保留与否它说了算），机器不再用三个顺序态牵着会话走。
# 旧盘上的九态历史照档可读，但本表不再认它们——迁移表是唯一权威
OP_BASELINE = "OP_BASELINE"
CANDIDATE_EDIT = "CANDIDATE_EDIT"
CRITIC_GATE = "CRITIC_GATE"
ACCEPT = "ACCEPT"
REJECT = "REJECT"

OP_STATES: tuple[str, ...] = (
    OP_BASELINE,
    CANDIDATE_EDIT,
    CRITIC_GATE,
    ACCEPT,
    REJECT,
)

# 迁移表是唯一权威，表外一律非法。与顶层同款——穷举它即可覆盖全部合法路径，
# 而"忘了声明某条边"会在用例里立刻变红，不会等到真机。
OP_TRANSITIONS: dict[str, frozenset[str]] = {
    # 自环：采集交付件为空时重采（次数受限）；REJECT：量具自爆四连败
    OP_BASELINE: frozenset({CANDIDATE_EDIT, OP_BASELINE, REJECT}),
    # CRITIC_GATE：提交门过（op.edit 接纳＝四检查全过）直达审查；
    # REJECT：轮次耗尽、或负结果申报出口（remaining=[]＋exhausted 每条
    # {mechanism, evidence} 字典——机器按结构判，内嵌文字再详尽也不算）
    CANDIDATE_EDIT: frozenset({CRITIC_GATE, REJECT}),
    CRITIC_GATE: frozenset({ACCEPT, CANDIDATE_EDIT, REJECT}),
    ACCEPT: frozenset(),
    REJECT: frozenset(),
}

# 单个候选内允许的 patch 轮数。超出即按"机制耗尽"收，交次候选——继续试下去的
# 边际收益递减，而每一轮都占着卡。缺省 None＝不设（11-07 候裁②裁定「和skill
# 保持一致」：skill 线 Step 7 无数值帽，停止只靠 stop_eval 四条件——对账件
# docs/tuner/orchestrator_vs_skill_audit.md §3.2）；设整数即恢复上限（机制保留）。
MAX_EDIT_ROUNDS: int | None = None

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

# 任务 ``metrics_json`` 里生效门判负的失败阶段标记（生效门批件，11-04 批；
# rebuild.py ``EFFECTIVENESS_STAGE`` 落、本层 ``effectiveness_failure`` 读）。
# 复写而不导入的理由同 ``BENCH_ERROR_CLASS``：om 是纯函数层，导入执行器会成
# 环；值是落库契约，两侧必须同值
EFFECTIVENESS_STAGE = "effectiveness"

# 任务表 ``error_class`` 列里净树门拒收的值（执行器 ``executors/base.py`` 的
# ``ERROR_ENVIRONMENT``）。复写而不导入的理由同 ``BENCH_ERROR_CLASS``：om 是
# 纯函数层，导入执行器会成环；列值是落库契约，两侧必须同值
GATE_ERROR_CLASS = "environment"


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

    # 机器段两锚点齐（scope＋基线读数＋采集交付件形态全过）
    BASELINE_READY = "op_baseline_ready"
    RECOLLECT = "op_recollect"
    # 提交门过＝接纳：op.edit 在派发层过了四检查（契约解析＋指纹门＋OT-6＋
    # 机制清单收口），patch 已按轮登记——无中间态直达审查
    PATCH_READY = "patch_ready"
    CRITIC_APPROVED = "critic_approved"
    CRITIC_REDIRECT = "critic_redirect"
    # 终止类
    REJECT_ENV_OR_BUILD = "reject_env_or_build"
    REJECT_CRITIC = "reject_critic"
    # 轮次耗尽与机制穷尽共用：前者机器数轮次，后者 agent 申报（细节进 detail）
    REJECT_EXHAUSTED = "reject_exhausted"
    # 负结果申报出口（⑥e）：机制清单收口后 agent 申报「无可保留收益」——
    # 诚实负结果走这条边，不吃提交门的硬拒收；证据链随 REJECT 事件入档
    REJECT_DECLARED_NEGATIVE = "reject_declared_negative"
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
    # 机器段两锚点与采集形态同一条纪律：取数口单点（``baseline_anchor_facts``），
    # 冻结侧与投影侧共用——pending 的基线段/采集段分流靠这两键
    scope_present, baseline_present = baseline_anchor_facts(base)
    inputs: dict[str, Any] = {
        "op_state": op_state,
        "edit_round": edit_round,
        "scope_present": scope_present,
        "baseline_present": baseline_present,
        "msopprof_present": present,
        # 早绑定（真机 115 round 2）：msopprof 出了默认五件套却没出
        # PipeUtilization*.csv 时，缺口迟绑定到 bound_analyze 的消费点
        # 才爆——baseline+profile 已烧完。glob 模式与 skill 脚本
        # bound_analyzer.py 的搜索同一写法（该脚本不能被包 import，两处各写
        # 一份、改需同改）。纪元与 msopprof_present 同键：旧 plan 的 pipe CSV
        # 不给新 plan 顶账
        "profile_has_pipe_csv": has_pipe,
        "comparison_present": _nonempty(base / "comparison.md"),
    }

    # bound 的机器态门（OT-4）随 BOUND_ANALYSIS 撤（①③）：判读走会话工具
    # （⑥a），提交门只核纪元（⑥b，``edit()`` 直读 bound.json），机器不再
    # 消费 bound presence——不再冻结这三键

    round_dir = base / "rounds" / f"{edit_round}"
    inputs["patch_present"] = _nonempty(round_dir / "patch.diff")
    # 编辑指纹对账（真机 #1）：同轮内再次落盘编辑会覆盖 patch.diff/edit.json
    # （最后落盘者赢），而实测只测过其中一次。accuracy/perf 落盘时抄当时的
    # 指纹，这里对不上账即视同"该编辑未被测过"——不设这两个键，门禁与派发门
    # 走"产物不在"分支重派对应任务，错配的读数不顶门（r22：mechanism 取
    # a27、数字取 a26，出生即错配）。三态判定与提交门（proposal.edit 读数
    # 半边）同一取数口（``accuracy_reading_state``/``perf_measured_for``）——
    # 同轮的 op_decision 快照与提交门的拒绝行才对得上账
    fingerprint = round_edit_fingerprint(round_dir)
    reading = accuracy_reading_state(round_dir, fingerprint, base)
    if reading == "suite_error":
        # 套件自爆＝测量无效（#50，真机 1.95 r27）：apply_penalties 首跑自爆
        # exit 3 被记成 pass=false 的业务结论照走 ACCURACY_FAIL_RETRY——烧
        # edit_round、逼换机制而机制从未被测过。无效测量不落 accuracy_pass：
        # 门禁与派发门走「未测到」分支重派，重派后的有效测量覆盖本件（无效
        # 那次的痕在任务表与事件流里）。标 ``accuracy_suite_error`` 进事件
        # payload——离线复算 op_decision 时才分得清「盘上有记录却不顶门」
        # 是指纹错配还是无效测量，两种缺口的处置完全不同
        inputs["accuracy_suite_error"] = True
    elif reading in ("pass", "fail"):
        inputs["accuracy_pass"] = reading == "pass"
    perf = perf_record_for(round_dir, fingerprint, base)
    if perf is not None:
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
    if after_result is None:
        # 当轮 result 缺时按迁移判准认前轮（result 族一体，11-02）：redirect 拨回
        # 原样重提后 ``rounds/<i>/`` 只有 patch.diff＋edit.json——result 计时件在
        # 前轮。标记件（perf.json）与 result 件是同一次测量的两个落盘面，读数
        # 半边（``_redirect_carried_record``）认前轮章迁移顶账，result 半边不认
        # ＝「一个字段两套契约」在两族间复发：loss_reset 拨回 CE、CE 判
        # patch_present 又升 CG——1:1 互搏成 op_edit_loss_reset 自旋（真机
        # 27B Transpose round-3 实锤）。判准经 ``_redirect_carry_round`` 锚当轮
        # edit.json 的 ``duplicate_exempted`` 豁免章（刀3 换锚：重复门放行时落
        # 的历史事实，复审覆写 critic.json 抹不掉它）；迁移路径内嵌**迁移轮**号
        # 与时间戳，同轮重测落新文件换路径、键控（``done_with``）自洽不变
        carry = _redirect_carry_round(round_dir, fingerprint, base, "perf")
        if carry is not None:
            after_result = _latest_result(
                base / "rounds" / str(carry), f"round{carry}"
            )
    if after_result is not None:
        inputs["op_after_result"] = str(after_result)

    # extra 的键名取 stop_goal：与已裁撤的 OT-7 回灌门槛（resolved.json tuning
    # 节的 op_gain_threshold_pct，现无判定方）是两个量，勿混（真机账 #4）
    inputs["op_iteration_state"] = iteration_state(
        base, edit_round=edit_round, goal_pct=(extra or {}).get("op_stop_goal_pct")
    )

    # 停止准则的机器侧复跑随 OP_REVIEW 撤（④）：verdict 键控那套连同
    # ``stop_verdict_present``/``stop_action``/``stop_reason`` 一并退役——
    # 停止判定归 agent（OT-7 撤后它看得见自己的读数），防悬空职责移交
    # 机制清单（``mechanism_closure``，提交门与申报出口同源核）

    # 审查结论属于某一轮的 comparison：``edit_round`` 对不上即重审
    critic = _json(base / "critic.json")
    inputs["critic_present"] = bool(
        critic is not None and int(critic.get("edit_round") or 0) == edit_round
    )
    if inputs["critic_present"]:
        inputs["critic_verdict"] = critic.get("verdict")
        inputs["critic_rationale"] = critic.get("rationale")
    # 非键控历史事实（17 裁 D'-扩，11-02）：现行 critic.json 的 verdict 始终
    # 落、不键控 edit_round——predicates 保底窗吃它判「redirect 在案」。
    # 与键控版分键＝两个事实各自单源：键控版是「本轮审查过」（OT-8 门、不
    # 扩），本键是「盘上最新审查说了什么」（历史事实，翻轮后收口形态下键控
    # 缺席而它仍在——27B r002 serial 6 实锤形）。不在案落 None：审计面照见
    # 「机器当时看到的最新 verdict」
    inputs["critic_latest_verdict"] = (
        critic.get("verdict") if critic is not None else None
    )

    # 负结果申报出口（⑥e）：agent 在 tuning_result.json 写 declared_negative=
    # true＝显式申报「机制清单已收口而无收益可保留」。申报是独立于工作态的
    # 主动动作——converged 只表「还在不在迭代」，一字两义曾两个方向各咬一次
    # 真机（写 true 锁派发成四面死环；redirect 环里诚实写 false 被本出口当
    # 申报、烧掉 1.95 round-5 +6.164% 达标候选——11-06 用户裁定分家），⑥e
    # 自此不读 converged（十字段全 schema 由阶段层出口校验，此处不重复判）。
    # 此处保持文件面不设登记维度（A 案只动阶段级 present）：负结果申报是候选
    # 级事实，直写未登记形态由阶段级收口门（_concluded 含登记维度）挡在出口
    # 前——两面判据不对称是分工不是遗漏
    tuning_result = _json(base.parent / "tuning_result.json")
    inputs["op_negative_result"] = bool(
        isinstance(tuning_result, dict)
        and tuning_result.get("declared_negative") is True
    )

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

# 基线漂移对账阈值（2b 基线漂移防御，10-30 晚拍板）：同口径下基线读数对不上
# 这个量，既有轮次的 delta 就换了分母——速度读数是分母的运气而不是改动的事实
# （1.95 r004：729.288 vs 消费过的 630.674，+15.6% 分母虚高）。量级与噪声带
# 同值，与「盯新仪器基线 ±5%」的盯守口径一致
BASELINE_DRIFT_PCT = 5.0


def _latest_results(directory: Any, prefix: str, count: int = 1) -> list[Any]:
    """入：``directory`` 结果目录、``prefix`` 文件名前缀（即 variant）、``count``
    要的份数。出：最新 ``count`` 份 result JSON 的路径，最新者在末尾。

    按文件名排序取尾部——``result_saver`` 的文件名里带 UTC 时间戳，故字典序即
    时间序。``perf.json`` 那个轻量标记不在此列（它不是 result，没有计时字段）。
    漂移对账要「最新与次新」两份，取数纪律仍单源于此——不另写一份排序逻辑。
    """
    try:
        if not directory.is_dir():
            return []
        files = sorted(
            p for p in directory.glob(f"{prefix}_*.json") if p.stat().st_size > 0
        )
    except OSError:
        return []
    return files[-count:] if count > 0 else []


def _latest_result(directory: Any, prefix: str) -> Any | None:
    """入：``directory`` 结果目录、``prefix`` 文件名前缀（即 variant）。
    出：最新一份 result JSON 的路径；没有则 None。

    按文件名排序取最后一个——``result_saver`` 的文件名里带 UTC 时间戳，故字典序即
    时间序。``perf.json`` 那个轻量标记不在此列（它不是 result，没有计时字段）。
    """
    files = _latest_results(directory, prefix, 1)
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
    当轮 result 缺时按 :func:`_redirect_carry_round` 的迁移判准认前轮——redirect
    拨回原样重提后当轮只有 patch.diff＋edit.json，result 计时件在前轮（标记件
    与 result 件是同一次测量的两个落盘面）。迁移不成立（无豁免章／前轮章对
    不上／前轮 result 也不在）照旧返回 False，``_reset_on_edit_loss`` 照旧拨回
    ——真残局（``rounds/`` 整棵归档/误删）走的就是这条路。
    """
    from pathlib import Path

    base = Path(tuning_dir)
    round_dir = base / "rounds" / f"{edit_round}"
    if _latest_result(round_dir, f"round{edit_round}") is not None:
        return True
    carry = _redirect_carry_round(
        round_dir, round_edit_fingerprint(round_dir), base, "perf"
    )
    if carry is None:
        return False
    return (
        _latest_result(base / "rounds" / str(carry), f"round{carry}") is not None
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


def baseline_drift_state(
    tuning_dir: Any, reconciled_us: Any = None
) -> dict[str, Any] | None:
    """2b 基线漂移防御的三方对账面（协调器 ``_reset_on_baseline_drift`` 调）。

    入：``tuning_dir`` 算子产物目录、``reconciled_us`` 已对过账的新读数集合
    （过去的 ``op_baseline_drift_reset`` 事件里记的 ``new_us``——拨回过一次的读数
    不再拿它的旧文件面反复触发）。出：``{"new_us", "previous_us", "consumed_us",
    "deviation_pct", "drift"}``；凑不出任何一对可比的两方时为 None（只有一份读
    数、也没消费过读数的轮次＝头一次建基线，对账无从谈起）。

    三方＝①``baseline/`` 最新读数（当前这把尺）、②同一目录次新读数（上一把尺
    ——result 文件带时间戳累积在盘）、③各编辑轮 ``rounds/<N>/perf.json`` 落的
    ``baseline_us``（**各轮 delta 实际除过的分母**——消费账；丢失重测后旧读数
    文件不在了它还在）。当前读数对任一方相对偏差超 ``BASELINE_DRIFT_PCT`` 即
    drift：新读数对旧轮是另一把尺，旧轮的 after_us 除以它＝跨态除法（拍板明令
    禁止）。③是承重面——②（上把尺）已入 ``reconciled_us`` 对过账就跳过，否则
    拨回后它永久留着、每 tick 都再触发；①对③天然自愈（拨回归档轮次后消费账清
    空，新轮消费的就是当前尺）。

    偏差分母取双方较小者：对称且偏保守（同一对读数从哪个方向看都是同一个触发
    判定，不会因哪边当分母而漏报）。
    """
    from pathlib import Path

    base = Path(tuning_dir)
    files = _latest_results(base / "baseline", "baseline", 2)
    new_us = read_timing(files[-1]) if files else None
    previous_us = read_timing(files[0]) if len(files) > 1 else None
    consumed: list[float] = []
    rounds_dir = base / "rounds"
    if rounds_dir.is_dir():
        for perf_path in sorted(rounds_dir.glob("*/perf.json")):
            value = (_json(perf_path) or {}).get("baseline_us")
            if (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and value > 0
            ):
                consumed.append(float(value))
    if new_us is None:
        return None
    reconciled = {
        float(v)
        for v in (reconciled_us or ())
        if isinstance(v, (int, float)) and not isinstance(v, bool)
    }
    others: list[float] = list(consumed)
    if previous_us is not None and new_us not in reconciled:
        others.append(previous_us)
    if not others:
        return None
    deviation = max(abs(new_us - v) / min(new_us, v) * 100.0 for v in others)
    return {
        "new_us": new_us,
        "previous_us": previous_us,
        "consumed_us": consumed,
        "deviation_pct": deviation,
        "drift": deviation > BASELINE_DRIFT_PCT,
    }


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


def _redirect_carry_round(
    round_dir: Any,
    fingerprint: str | None,
    base: Any,
    kind: str,
    *,
    exempted: bool | None = None,
) -> int | None:
    """critic redirect 后，前轮同指纹标记件所在轮号的迁移检索（两族共用判准）。

    入：``round_dir`` 本轮产物目录（``rounds/<i>/``）、``fingerprint`` 本次
    提交的编辑指纹、``base`` 算子产物目录（刀3 换锚后本判据不再读
    critic.json，保持族内同形——``accuracy_reading_state`` 的
    suite_error_codes 仍消费它）、``kind`` 标记件名（``"accuracy"`` /
    ``"perf"``）、``exempted`` 提交门传参（重复门刚判下的豁免，见下；
    None＝读盘上章）。出：可顶本轮账的前轮轮号；条件不全为 None。

    判准（刀3 换锚，11-02）：当轮 edit.json 带 ``duplicate_exempted ==
    "critic_redirect"`` 豁免章——重复门（executors/proposal.py）放行
    redirect 重提时落的静态历史事实，复审覆写不了它；外加
    ``range(edit_round-1, 0, -1)`` 首个标记件 ``measured_diff_sha256`` 与
    本次提交指纹逐位一致的轮（同一指纹被多轮量过时取最新实测）。豁免面
    （重复门）在提交时刻跑、锚 critic.json 现行 verdict——提交时刻复审尚未
    覆写、语义正确，不动；迁移检索的消费时刻延伸到复审之后（freeze 每 tick
    跑），须锚覆写不了的历史事实——旧锚正是死在这一点上。标记族
    （``_redirect_carried_record``）与 result 族（``round_result_present``、
    freeze 的 ``op_after_result``）都经本函数取轮号——标记件与 result 件是
    同一次测量的两个落盘面，两族各写一份判准会漂成两个事实源（「一个字段
    两套契约」第四案正是在两族间复发的）。perf 分支与重复门同一判准：没测
    成（``measured`` 不真）的不顶账——result 计时件正是测量跑成才落的，
    标记件自认没测成的轮没有可迁移的 result。
    """
    from pathlib import Path

    if not fingerprint:
        return None
    try:
        edit_round = int(Path(round_dir).name)
    except (TypeError, ValueError):
        return None
    # 判准锚当轮 edit.json 的豁免章（刀3 换锚，11-02）：「本次重提经 redirect
    # 豁免放行」是提交时刻的历史事实，章由重复门放行时落。旧锚 critic.json
    # 现行 verdict 是活文件——复审每轮覆写它：redirect 弧走完（豁免重提→
    # 复审落盘 approve/advise）判准证据即被合法抹掉，三消费面
    # （``round_result_present``、freeze 的 ``op_after_result``、
    # ``_redirect_carried_record``）齐失效，``_reset_on_edit_loss`` 每 tick
    # 拨回 CE、``_candidate_edit`` 判 patch_present 又升 CG——1:1 镜像自旋
    # （真机 27B Transpose round-3 resume22 实锤）。复审覆写不了当轮
    # edit.json：历史事实没有有效期。提交门例外（``exempted`` 传参）：章在
    # 接纳后才落盘，而读数半边与章同一次提交里跑——传重复门刚判下的豁免
    # ＝同一事实的落盘前形态；拒收的提交不留章，其余消费方一律读盘
    if exempted is None:
        edit = _json(Path(round_dir) / "edit.json")
        exempted = (
            isinstance(edit, dict)
            and edit.get("duplicate_exempted") == "critic_redirect"
        )
    if not exempted:
        return None
    for index in range(edit_round - 1, 0, -1):
        record = _json(Path(round_dir).parent / str(index) / f"{kind}.json")
        if not isinstance(record, dict):
            continue
        if kind == "perf" and not record.get("measured"):
            continue  # 与重复门同一判准：没测成（measured 不真）的不顶账
        if record.get("measured_diff_sha256") == fingerprint:
            return index  # 同一指纹被多轮量过时取最新实测
    return None


def _redirect_carried_record(
    round_dir: Any,
    fingerprint: str | None,
    base: Any,
    kind: str,
    *,
    exempted: bool | None = None,
) -> dict[str, Any] | None:
    """critic redirect 后，前轮同指纹实测记录的迁移检索（第四案一致化刀）。

    入：``round_dir`` 本轮产物目录（``rounds/<i>/``）、``fingerprint`` 本次
    提交的编辑指纹、``base`` 算子产物目录（刀3 换锚后迁移判据不再读
    critic.json，保持族内同形）、``kind`` 记录名（``"accuracy"`` /
    ``"perf"``）、``exempted`` 提交门传参（重复门刚判下的豁免；None＝读
    盘上章，见 :func:`_redirect_carry_round`）。出：可顶本轮账的前轮实测
    记录；条件不全为 None。

    病灶（真机 27B r002 op.edit-0016，11-02）：critic 判 redirect 拨回即开新
    轮（coordinator ``CRITIC_GATE``→``CANDIDATE_EDIT`` 记 ``edit_round+1``），
    处方只要求补口径材料重审，而读数半边只认当轮 ``rounds/<i>/`` 的章——同
    一棵树、同一份 diff、同一份实测记录，轮号一翻页就成了「没测过」。重复门
    的 redirect 豁免（``executors/proposal.py`` 的 ``_measured_duplicate`` 消费
    处）认前轮章放行重提，读数半边不认＝两邻接门对同一字段（编辑指纹）各写
    各的契约——「一个字段两套契约」第四案，「处方不被门吃」在两门之间复发。
    修法＝豁免面认哪轮，读数半边就采信哪轮：轮号检索归
    :func:`_redirect_carry_round`（result 族同判准），本函数取回该轮的记录。

    门序保证迁移只在 redirect 场景生效（刀3 换锚后论证更直接）：无豁免章的
    提交根本到不了迁移检索——重复门在前，非 redirect 的同 diff 重提已被它
    拦下；判准读的恰是重复门放行时落的章，门序保证内嵌在判据里。redirect
    后改了 diff 的重提在前轮没有同指纹记录，本函数返回 None，照旧按未测拒收
    指路重测。迁移不弱化指纹纪律（防偷换零弱化）：采信的记录章印与提交指纹
    逐位比对；当轮已有记录时不迁移（轮目录里自己的章优先，错配的旧账由时效
    绑定门拦——迁移只补「缺」，不豁「错」）。
    """
    from pathlib import Path

    carry = _redirect_carry_round(round_dir, fingerprint, base, kind, exempted=exempted)
    if carry is None:
        return None
    record = _json(Path(round_dir).parent / str(carry) / f"{kind}.json")
    return record if isinstance(record, dict) else None


def accuracy_reading_state(
    round_dir: Any, fingerprint: str | None, base: Any, *, exempted: bool | None = None
) -> str:
    """入：``round_dir`` 本轮产物目录（``rounds/<i>/``）、``fingerprint`` 本次
    编辑的指纹、``base`` 算子产物目录、``exempted`` 提交门传参（重复门刚判下
    的豁免；None＝读盘上章）。出：精度读数相对本次编辑的状态——
    ``"pass"`` / ``"fail"`` / ``"suite_error"`` / ``"absent"``。

    freeze（``accuracy_pass``/``accuracy_suite_error`` 键）与提交门
    （``executors/proposal.py`` 的 edit() 读数半边）**同一判定**：同指纹的
    读数才算数（测的是 A、提交的是 A′，对应关系不得静默偷换）；套件自爆
    （退出码撞 :func:`suite_error_codes`，#50）＝测量无效，与业务 fail 是两种
    处置——前者指路重测、后者回滚换机制。两处各写一份会漂成「冻结层判
    无效、提交门按 fail 拒」，同轮的拒绝行与 op_decision 事件快照对不上账。
    当轮记录缺失时按 :func:`_redirect_carried_record` 迁移 redirect 前轮的
    同指纹读数——迁移在共享判定里，freeze 与提交门构造性同判（提交门传
    落盘前形态的豁免，freeze 读落盘后的章：同一事实的两个时点）。
    """
    from pathlib import Path

    record = _json(Path(round_dir) / "accuracy.json")
    if isinstance(record, dict) and not _measured_for_current_edit(fingerprint, record):
        # 错配＝测过别的树：不迁移（迁移只补「缺」），另有时效绑定门拦
        return "absent"
    if not isinstance(record, dict):
        # 缺＝redirect 拨回开新轮后的常态：处方不要求重测，前轮同章记录
        # 迁移顶账（第四案一致化刀）
        record = _redirect_carried_record(
            round_dir, fingerprint, base, "accuracy", exempted=exempted
        )
        if record is None:
            return "absent"
    if int(record.get("exit_code") or 0) in suite_error_codes(base):
        return "suite_error"
    return "pass" if record.get("pass") else "fail"


def perf_record_for(
    round_dir: Any, fingerprint: str | None, base: Any, *, exempted: bool | None = None
) -> dict[str, Any] | None:
    """入：``round_dir`` 本轮产物目录（``rounds/<i>/``）、``fingerprint`` 本次
    编辑的指纹、``base`` 算子产物目录、``exempted`` 提交门传参（重复门刚判下
    的豁免；None＝读盘上章）。出：属于本次编辑的 perf 实测记录（当轮同章，
    或 redirect 迁移来的前轮同章记录，见 :func:`_redirect_carried_record`）；
    无则 None。

    freeze 的 ``round_speedup_pct`` 连读数本体也从这里取：迁移场景当轮目录
    里没有 perf.json，逐键另读会把速度数字读丢——记录与判定同一份。
    """
    from pathlib import Path

    record = _json(Path(round_dir) / "perf.json")
    if not isinstance(record, dict):
        record = _redirect_carried_record(
            round_dir, fingerprint, base, "perf", exempted=exempted
        )
    if isinstance(record, dict) and _measured_for_current_edit(fingerprint, record):
        return record
    return None


def perf_measured_for(
    round_dir: Any, fingerprint: str | None, base: Any, *, exempted: bool | None = None
) -> bool:
    """入：``round_dir`` 本轮产物目录、``fingerprint`` 本次编辑的指纹、
    ``base`` 算子产物目录、``exempted`` 提交门传参（重复门刚判下的豁免；
    None＝读盘上章）。出：perf 读数是否属于本次编辑（当轮同章在盘，或
    redirect 豁免重提迁移的前轮同章记录——判准锚重复门落的豁免章）。

    与 :func:`accuracy_reading_state` 同一条纪律：freeze（``perf_measured``
    键）与提交门读数半边同一判定，perf 读数缺或错配＝未测到。
    """
    return perf_record_for(round_dir, fingerprint, base, exempted=exempted) is not None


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
        # （缺省不设：见常量注，11-07 与 skill 对齐；设整数才有兜底）
        "candidates": {
            "remaining": plan.get("remaining_mechanisms") or [],
            "exhausted": plan.get("exhausted_mechanisms") or [],
        },
        "hardware_limit_evidence": plan.get("hardware_limit_evidence"),
        "budget": {"max_rounds": MAX_EDIT_ROUNDS, "deadline": None},
    }


def qualified_round(state: Any) -> dict[str, Any] | None:
    """① 保底回桌的判据：本候选历史轮里有没有「实测达标」轮。

    入：``state`` :func:`iteration_state` 的产出（谓词从冻结输入的
    ``op_iteration_state`` 直接拿，不另做 IO）。出：达标轮中 ``speedup_pct``
    最大者的摘要；无达标轮时为 None。

    判据与停止准则的 ``goal_reached``（stop_condition_eval.py）同源同形：
    精度 ``pass`` ＋方向化达标（``lower`` 需 ``delta <= -threshold``、
    ``higher`` 需 ``delta >= threshold``，阈值＝显式 goal_pct 否则噪声带）。
    **唯一差异是判历史任一轮**：``goal_reached`` 只看最近一轮——「达标后被
    redirect 打回、回炉几轮后再也没摸到过线」的候选在它眼里的最后一轮是
    未达标的，达标事实就此蒸发。① 定案的判据正是历史轮：死因非终审性
    （redirect 链）而曾有实测达标记录的候选不烧。

    精度三种不入账（未测到/指纹错配/套件自爆，见 :func:`iteration_state`）在
    rounds 里都落 None——``== "pass"`` 天然只认指纹对账后的有效实测，幻影
    达标轮进不来。多达标轮取 speedup 最大者：E2E 复测终审最想要的版本。

    纯函数：不读盘、不写盘。同一份冻结输入永远得出同一结论，``tuner replay``
    复算历史 tick 时判据不漂移。
    """
    if not isinstance(state, dict):
        return None
    goal = state.get("goal") if isinstance(state.get("goal"), dict) else {}
    direction = str(goal.get("direction") or "lower")
    goal_pct = goal.get("goal_pct")
    if (
        isinstance(goal_pct, (int, float))
        and not isinstance(goal_pct, bool)
        and float(goal_pct) > 0
    ):
        # 与 iteration_state 同款守卫：0/负数按未配置处理（宁可漏判不可判松——
        # 0 阈值会让一轮微量改善即成「达标」，保底回桌就滥了）
        threshold = float(goal_pct)
    else:
        noise = goal.get("noise_band_pct")
        threshold = float(noise) if isinstance(noise, (int, float)) else 5.0
    best: dict[str, Any] | None = None
    for row in state.get("rounds") or []:
        if not isinstance(row, dict) or row.get("precision") != "pass":
            continue
        delta = row.get("delta_pct")
        if not isinstance(delta, (int, float)) or isinstance(delta, bool):
            continue
        reached = (direction == "lower" and float(delta) <= -threshold) or (
            direction == "higher" and float(delta) >= threshold
        )
        if not reached:
            continue
        if best is None:
            best = row
            continue
        old = best.get("speedup_pct")
        new = row.get("speedup_pct")
        if isinstance(new, (int, float)) and (
            not isinstance(old, (int, float)) or float(new) > float(old)
        ):
            best = row
    if best is None:
        return None
    return {
        "round": best.get("round"),
        "mechanism": best.get("mechanism"),
        "delta_pct": best.get("delta_pct"),
        "speedup_pct": best.get("speedup_pct"),
        "precision": best.get("precision"),
    }


# ---------------------------------------------------------------- 判定


def mechanism_closure(plan: Any) -> tuple[bool, str]:
    """机制清单收口检查（④防悬空约束；提交门与申报出口同一取数口）。

    入：``plan`` 落盘的 plan.json（dict 或 None）。出：``(收口与否, 缺口描述)``。
    「收敛」不能只是一句自述：每个机制要么实测过（轮次在案），要么声明证伪并
    给证据。``remaining_mechanisms`` 非空＝还有没试过的就宣布收口；
    ``exhausted_mechanisms`` 的条目须收 dict 形态（``{"mechanism": ...,
    "evidence": ...}``）——裸字符串、或 dict 缺 ``evidence``＝证伪声明没带
    证据。**机器按结构判、不读内嵌文字**（真机 serial 5/6 连续两会话把「带
    证据」读成内容判定：详尽证据全内嵌在字符串里、零 dict 结构，判据照样
    不过）。缺口一次报全——逐条只报首个曾让 3 条裸串烧三轮（serial 4 三连
    拒教训家族）。

    证伪是判断类结论，无证据的证伪与先猜瓶颈同罪。裸字符串是旧形态——
    历史盘上合法，但不再过得了提交门
    """
    if not isinstance(plan, dict):
        return True, ""
    remaining = plan.get("remaining_mechanisms") or []
    if isinstance(remaining, (list, tuple)) and remaining:
        names = "、".join(str(item) for item in remaining[:3])
        return False, (
            f"remaining_mechanisms 还有 {len(remaining)} 项没试过（{names}"
            "…）——每个机制要么实测过、要么声明证伪并给证据：exhausted 每条"
            "须为 {mechanism, evidence} 字典（证据内嵌字符串不算、机器按结构"
            "判），经 op.plan 重提收口后再提交"
        )
    form_errors: list[str] = []
    exhausted = plan.get("exhausted_mechanisms") or []
    for item in exhausted if isinstance(exhausted, (list, tuple)) else ():
        if isinstance(item, dict):
            name = str(item.get("mechanism") or item.get("name") or "未具名机制")
            if str(item.get("evidence") or "").strip():
                continue
            form_errors.append(f"{name} 的 evidence 为空")
        else:
            form_errors.append(f"{str(item)} 是裸字符串")
    if form_errors:
        return False, (
            "exhausted_mechanisms 机器按结构判、不读内嵌文字——每条须为 "
            "{mechanism, evidence} 字典：" + "；".join(form_errors)
            + "。经 op.plan 重提为带 evidence 的条目后即收口（只改此段；"
            "benchmark_command/timing_regex/timing_json_field/timing_direction "
            "四口径键原样不动，不触发口径重置、不回退已接纳改动）"
        )
    return True, ""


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
    """OP_BASELINE → CANDIDATE_EDIT / 自环重采 / REJECT：机器段两锚点。

    机器纯代码段只跑 op.baseline＋op.msopprof（⑥a 已裁：测量采集＝机器锚点，
    分析判读＝会话工具）。原 OP_PROFILE 的判定并入本 handler——基线锚点齐后
    接着核采集锚点，四门全过才放行进会话段。

    ``build_failed`` 由协调器从任务表数出（当前候选的 ``op.baseline`` 在**同一
    量具身份**下连败满 ``BENCH_FAILURES_TO_REJECT`` 次——基准命令非零退出）：
    量具自爆先经两连败开窗（``op_bench_window`` 停派等修，见 ``pending_proposal``
    与 ``bench_failure_state``），窗停派后按构造到不了四连败——这条是强派路径
    （--unblock 恢复、并发排队越过 pending 闸）的安全带；弃候选的正常出口是
    教过的产物门（tuning_result build_failed），量具修复或换 plan 则换身份清账
    （#51，真机 115 r30 实锤：量具自爆被记成候选判决，11.5% 头号候选白烧）。
    """
    gates = {
        # scope 在**且口径与当前提案一致**：脱节的 scope 是旧量尺，不算建好的基线
        # ——否则协调器把状态拨回来后，盘上的旧产物会让本门同 tick 又放行出去，
        # 重测基线永远轮不到（``op_baseline_stale`` 由协调器比对 plan 与 scope 得出）
        "OT-1": bool(inputs.get("scope_present"))
        and not inputs.get("op_baseline_stale"),
        "OT-2": bool(inputs.get("baseline_present")),
        "OT-3": bool(inputs.get("msopprof_present")),
        # 早绑定（真机 115 round 2）：交付件在而契约输入缺的错通道形态——
        # 同一份 msopprof_args 再采还是同一套缺，停留等新 plan（重采交给
        # 纪元失效后的第一次判定）
        "OT-3b": bool(inputs.get("profile_has_pipe_csv")),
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
        return _decision(CANDIDATE_EDIT, OpReason.BASELINE_READY, gates, inputs)
    if not (gates["OT-1"] and gates["OT-2"]):
        return None  # 基线锚点尚未建好——第一个锚点没齐，采集无从谈起
    # —— 采集锚点段（原 OP_PROFILE 判定并入，机器段两锚点同段推进）
    # 采集没执行过就停留——"尚未采集"不是"采集失败"
    if "op.msopprof" not in (inputs.get("completed_kinds") or []):
        return None
    if gates["OT-3"] and not gates["OT-3b"]:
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
            OP_BASELINE,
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


def _candidate_edit(inputs: dict[str, Any]) -> OpDecision | None:
    """CANDIDATE_EDIT → CRITIC_GATE / REJECT：提交门过＝接纳直达审查（①）。

    会话主循环段：改-测循环（改工程树 → run_test accuracy → run_test perf →
    加改再测）全在 agent 一场内完成，机器不牵走。op.edit 即提交——派发层的
    提交门四检查（契约解析＋指纹门＋OT-6 精度 pass 树绑定＋机制清单收口，
    ``executors/proposal.py`` 的 edit()）全过才有 task_done succeeded、patch
    按轮登记；``patch_present`` 在场＝接纳在案，无中间态直达审查。机器不复
    查提交物——判定单点在提交门，这里只看「接纳的产物在不在」。

    负结果申报出口（⑥e）：agent 把 declared_negative=true 写进
    tuning_result.json＝显式申报「无可保留收益」（converged 只表工作态、不再
    顶替申报——11-06 分家）。收口不过则停在会话（pending 面
    据同一 ``mechanism_closure`` 说清缺口）——申报不吃提交门的硬拒收。

    生效门批件（11-04 批）：``effectiveness_failed`` 在场＝本轮最新测量故事
    里有未清的生效门判负（rebuild 生效探针在 candidate 腿加载账里没命中申报
    产物）——编辑没进被测栈，审查的正负号会判在旧栈读数上（M1 病灶：vendor
    OPP 顶账、量具读的是基线）。环境/构建族失败（env_or_build 有复活通道）。
    门序钉死：排在 ⑥e 申报**之后**（「编辑无法生效＋机制穷尽」的诚实判弃是
    ⑥e 的正形，run #2 先例，不吃提交门硬拒收）、进审查**之前**（patch 到达
    OT-8 而测量地基是旧栈＝正负号判错地基）。
    """
    gates = {
        "patch": bool(inputs.get("patch_present")),
        "declared": bool(inputs.get("op_negative_result")),
    }
    if gates["declared"]:
        closed, gap = mechanism_closure(inputs.get("op_plan"))
        if closed:
            return _decision(
                REJECT,
                OpReason.REJECT_DECLARED_NEGATIVE,
                gates,
                inputs,
                "负结果申报：机制清单已收口而无收益可保留——回退编辑现场、"
                "记 aborted(candidate)、转次候选",
            )
        return None  # 申报在而清单未收口：停泊面说缺口，会话补收口
    if MAX_EDIT_ROUNDS is not None and int(inputs.get("edit_round") or 0) > MAX_EDIT_ROUNDS:
        return _decision(
            REJECT,
            OpReason.REJECT_EXHAUSTED,
            gates,
            inputs,
            f"已迭代 {MAX_EDIT_ROUNDS} 轮仍未收敛，交次候选",
        )
    if inputs.get("effectiveness_failed"):
        return _decision(
            REJECT,
            OpReason.REJECT_ENV_OR_BUILD,
            gates,
            inputs,
            "生效门判负：申报的生效产物没出现在 candidate 腿加载账——编辑没进"
            "被测栈，审查会判在旧栈读数上。环境或构建族失败（可复活）：按下列"
            "拒文核对期望件与实际加载账，修环境或改申报后重测重提。 "
            + str(inputs.get("effectiveness_detail") or ""),
        )
    if gates["patch"]:
        return _decision(CRITIC_GATE, OpReason.PATCH_READY, gates, inputs)
    return None  # 提交还没发生：会话改-测循环中


def _critic_gate(inputs: dict[str, Any]) -> OpDecision | None:
    """CRITIC_GATE → ACCEPT / CANDIDATE_EDIT / REJECT：OT-8。

    **确定性规则优先。** critic 只能在提交门已过的候选上行使否决权：四检查
    未全过时它的 approve 无效（那道门在上一个子状态就把路堵死了，走不到这里）。
    申报正收益夹负读数的夹带，由这里对账兜底（OT-7 撤后的诚实性归口）。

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
    CANDIDATE_EDIT: _candidate_edit,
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

    纪元是最近一次换了采集基准的 plan 接纳时刻（``plan_epoch`` 单点口径：
    程序性重提不推进、换了基准才推进）。采集交付件早于它即陈旧：量的是
    另一组基准的形态，留着也不顶新账（真机 115 round 2 修通道重提 plan 后，
    torch profiler 的旧五件套还在 msopprof/ 里顶着 present）。不删现场
    产物（现场纪律），判定按纪元失效。文件不在同样按不 fresh 处置（此前靠
    _any_csv/_pipe_csv 的外层 except 兜，⑥b 起它还被 freeze 的 bound_present
    直调——防护内化，不存在＝不 fresh 在每个调用点都是同一句话）
    """
    try:
        info = path.stat()
        return info.st_size > 0 and (epoch is None or info.st_mtime > epoch)
    except OSError:
        return False


def collect_args_signature(msopprof_args: Any, work_dir: Any = None) -> str:
    """入：``msopprof_args`` plan 里的采集参数原值（列表/字典/None 皆可）、
    ``work_dir`` 工程树落点（纪元推进判定带上它——采集在工程树里跑，换树与
    换口径同基准；重采计数重置不带，重试门针对的只是参数本身）。
    出：采集基准的内容身份（键排序 JSON 的 sha256 前 16 位）。

    「采集基准换了没有」的**单点判定口**（刀三）：``executors/proposal.plan``
    的纪元推进判定（``msopprof_args``＋``work_dir``）与协调器的重采计数重置
    （``_sync_collect_signature``，只判 ``msopprof_args``）共用——各写一份
    哈希口径就会漂成「计数器认没换、纪元认换了」，两侧行为对不上只能靠
    逐处比对。值取 plan 落盘形态而非规范化 argv：形态换了值没换视为换
    （宁可多推进一次重采，不可漏放一次换基准）
    """
    import hashlib
    import json

    try:
        blob = json.dumps(
            [msopprof_args, work_dir],
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        )
    except (TypeError, ValueError):
        blob = repr((msopprof_args, work_dir))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def plan_epoch(base: Any) -> float | None:
    """入：``base`` 算子产物目录。出：采集纪元时刻；plan 不在（从未提案过）
    为 None——调用方按不键控处置。

    「当前采集基准生效时刻」的**单点取数口**（⑥b）：msopprof 交付件的陈旧
    键控（``profile_form_facts``）、提交门的 bound 纪元核对（``executors/
    proposal.py``）与触发通道的幂等键（``tasks/bound_tools.py`` /
    ``caller_tools.py``）共用同一口径——各写一份取法就会漂，漂后「判定判
    陈旧、门里判有效」这类跨面失配排查只能靠逐处比对。

    纪元＝**最近一次换了采集基准的 plan 接纳时刻**（刀三，1.95 三撞定谳）：
    plan.json 落盘带 ``prof_epoch`` 键，重提 ``op.plan`` 而采集基准身份
    （``collect_args_signature``）未变则沿旧值——提交门指引要求 op.edit 前
    重提 op.plan（机制收口等程序性重提）不作废刚落的 bound 判读；换了基准
    才推进，旧交付件旧判读一并过期（115 round 2 修通道语义不变）。旧盘不
    带该键则回落 ``plan.json`` 的 mtime——升级前口径（mtime 即接纳时刻），
    在盘的判读与交付件升级后照旧对账
    """
    from pathlib import Path

    plan_path = Path(base) / "plan.json"
    payload = _json(plan_path)
    stamped = payload.get("prof_epoch") if isinstance(payload, dict) else None
    if isinstance(stamped, (int, float)) and not isinstance(stamped, bool):
        return float(stamped)
    try:
        return plan_path.stat().st_mtime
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


def baseline_anchor_facts(base: Any) -> tuple[bool, bool]:
    """入：``base`` 算子产物目录。出：(scope_present, baseline_present)。

    机器段两锚点（①①③ 收敛后 OP_BASELINE 同段推进）的**唯一取数口**：
    ``freeze_op_inputs``（冻结侧）与投影（agents/projection——它不经过冻结
    输入）都从这取。``pending_proposal`` 的基线段与采集段靠这两项分流——
    基线已齐才有「在等 msopprof_args」可言。投影侧漏传＝pending 读一个没人
    写的键，采集等待项永不渲染，而基线侧两头互等不报错——正是该函数
    docstring 记的那种死等。
    """
    from pathlib import Path

    base = Path(base)
    return _nonempty(base / "scope.json"), _any_result(base / "baseline")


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


def unresolved_contract_kinds(store: Any, phase: str, round_no: int) -> list[str]:
    """出：本轮该阶段的契约欠账 kind 清单（收口侧守卫刀·B 面，11-04 批）。

    入：``store`` 控制态（判据全在事件流）；``phase`` / ``round_no`` 判定域——
    欠账是轮级事实，跨轮不追（新轮重测即新账）。数据源＝``task_done`` 事件行
    （成败两态全有，任务表按 state 分查要拼两次序）：``error_class`` 精确匹配
    ``ERROR_CONTRACT`` 的行＝机器说过「这份交付不合契约」；同 kind 之后有
    ``succeeded`` 行＝账清了（良性对照＝op.plan 首提形式拒、重提过门——
    r002 真机形态）。blocked/needs_intervention 不入账：那是要人的墙，不是
    会话欠的契约。

    真机触发形（27B run #1 四机器事实之一）：op.edit contract_violation
    （先测后提门拒）→ agent 未走 in-error 恢复即收工 ok:true 262 turns——
    会话结束时机器拒过的交付仍没被满足，而 agent_finished 在事件流上与干净
    收工长得一样。本函数是那笔账的冻结面：收口分类（``closure_withholds``）
    与会话清点（agent_finished 注记）都从这里取数，两个消费方一份事实。
    """
    from msagent.tuner_orchestrator.executors.base import ERROR_CONTRACT

    last_fail: dict[str, int] = {}
    last_ok: dict[str, int] = {}
    for idx, row in enumerate(store.events(event_type="task_done")):
        if str(row.get("phase") or "") != phase:
            continue
        if int(row.get("round_no") or 0) != int(round_no):
            continue
        payload = row.get("payload") or {}
        kind = str(payload.get("kind") or "")
        if not kind:
            continue
        if str(payload.get("status") or "") == "succeeded":
            last_ok[kind] = idx
        elif str(payload.get("error_class") or "") == ERROR_CONTRACT:
            last_fail[kind] = idx
    return sorted(
        kind for kind, idx in last_fail.items() if idx > last_ok.get(kind, -1)
    )


def closure_withholds(inputs: dict[str, Any]) -> list[tuple[str, str]]:
    """出：收口扣押面（收口侧守卫刀，11-04 批）——烧候选（REJECT_CRITIC /
    REJECT_NON_POSITIVE）前的机器核账，[(路面, 理由)]，路面 ∈ {"sign", "critic"}。

    三条判据，全机器事实、零申报面：
    - B（欠账）：``op_unresolved_contracts`` 非空——本轮有 contract_violation
      失败且其后无同 kind 成功。会话欠着机器说过的账没收，两条路都扣
      （正负号与审查都以账清为前提）。
    - C（无章读数）：``perf_measured`` 假——判卷背书读数无同指纹机器 perf 章
      （freeze 的指纹对账口径：对不上账即视同「该编辑未被测过」）。该编辑从未
      被机器按新栈测过，正负号与审查判据都没有测量基础，两条路都扣。
      no_edit 形（指纹 None 恒不匹配）同样扣：无编辑无「本编辑的读数」，
      负收益的正确出口本就是 ⑥e（predicates :996 注释自证「此分支是机器
      防线：收口形态写错也不放行」）——扣压比照烧严。
    - A（未受审）：``critic_verdict`` 与 ``critic_latest_verdict`` **两键合缺**
      ＝从头到尾没有 critic.json＝审面从未开过。「没被审过」不是「审后
      否决」，两者对候选的处置相反（前者留 pending、后者烧）——只扣 critic
      路（OT-6 机器对账不在此面）。判据故意两键合缺而非只认键控版：翻轮后
      收口形态（r002 serial 6 实锤：critic.json 现行版是旧轮 reject、键控版
      因 edit_round 对不上而缺席）审面真开过，只认键控版会把「审后否决」
      误扣成「未受审」——历史版在场＝审过，A 不扣，收口分类归原语义
      （redirect 保底/E2E 终审）。run #1 正形态是两键全空（declared 申报
      advise「不构成 reject」而键控审面零开张），申报名不算数。

    消费方三处单源：``predicates._operator_tuning`` 判拒前核账（扣＝返回 None
    停本阶段，反馈环重调 agent 补账、额度尽停泊报人）、``pending_proposal``
    终态分支渲染恢复教学、协调器 ``closure_withheld`` 审计留痕。豁免面：
    REJECT_ENV_OR_BUILD（:945 编译墙有复活通道）与 REJECT_DECLARED_NEGATIVE
    （:968 ⑥e 判弃）不走此面——判弃纪律自带全套机器事实（declared_negative
    诚实申报），run #2 ⑥e 正是在 op.edit 契约拒未清下合法收口的先例；
    ``pending_proposal`` 的扣压分支以 ``op_negative_result`` 排除 ⑥e 形。
    """
    reasons: list[tuple[str, str]] = []
    unresolved = [str(k) for k in (inputs.get("op_unresolved_contracts") or ())]
    if unresolved:
        text = (
            "契约未清（B）：" + "、".join(unresolved) + " 的 contract_violation "
            "失败在本轮没有后续同 kind 成功——机器拒过的交付，会话收工时仍没被满足"
        )
        reasons.append(("sign", text))
        reasons.append(("critic", text))
    if not inputs.get("perf_measured"):
        text = (
            "判卷背书读数无同指纹机器 perf 章（C：perf_measured 假）——该编辑从未"
            "被机器按新栈测过（freeze 指纹对账口径：对不上账＝未测过），正负号"
            "与审查判据都没有测量基础"
        )
        reasons.append(("sign", text))
        reasons.append(("critic", text))
    if not str(inputs.get("critic_verdict") or "") and not str(
        inputs.get("critic_latest_verdict") or ""
    ):
        reasons.append(
            (
                "critic",
                "审面从未开过（A：键控 critic_verdict 与历史版 "
                "critic_latest_verdict 两键合缺＝没有 critic.json）——"
                "「没被审过」不是「审后否决」，处置相反（前者留 pending、"
                "后者烧）；申报面（declared）不算数",
            )
        )
    return reasons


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
    edit_refusal: dict[str, Any] | None,
) -> PendingProposal | None:
    """算出控制面此刻在等哪一条提案。

    入：``inputs`` 阶段级冻结输入（需 ``op_state``、``op_plan``）、``edit_refusal``
    本轮最后一笔 agent 起源 op.edit 的拒收（:func:`last_edit_refusal` 取数，无
    拒收时传 None）。出：:class:`PendingProposal`；无所等待（确定性任务可派）
    时为 None。

    ``edit_refusal`` 做成**必填关键字**而不是从 ``inputs`` 里取：它是任务状态
    而非产物，不在冻结输入的白名单里，凭空去 ``inputs.get`` 就是又造一个"读一
    个没人写的东西"。必填则没有调用方能忘记给——忘给＝CANDIDATE_EDIT 的等待
    文案退回无条件「提交」，serial 26 实锤那正是 pending 面与提交门互指成环的
    环点（机器在等它刚拒收过的事）。BOUND_ANALYSIS 撤后 ``bound_analyzed`` 同
    步退役：初筛判读走会话工具（⑥a），任务状态不再是任何等待分支的输入。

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
        # 收口扣押面（11-04 批）：终态＝机器不再消费提案，但「收口分类」发生在
        # 阶段层（predicates）——烧候选前先看收口前提清没清。判据单源
        # ``closure_withholds``（B 欠账/C 无章读数/A 未受审）。非空＝不渲染
        # 交卷等待文案，改递恢复路径——「没测过/没审过/没收账」的收口不是
        # 「测过且否决」，候选不会被烧进 rejected 桶（run #1 形：op.edit 契约
        # 拒未清＋读数无章＋审面缺席、agent 不知情直接交卷，四机器事实零核对
        # 烧掉 MatMulV2）。**只挂 ACCEPT 路**：REJECT 终态不再消费任何新提案
        # （本函数上方自证），扣压文案叫它去落章/跑审是它做不到的事——REJECT
        # 的唯一合法动作是交卷（declared_negative=true 走 ⑥e 判弃出口，谓词层
        # :968 豁免面不经过扣压），照旧渲染交卷指引。ACCEPT 前提＝OT-8 过＝
        # A 面天然不触发，实际拦的是 B/C（欠账/无章）在交卷前的清账
        if state == ACCEPT and not inputs.get("op_negative_result"):
            withholds = closure_withholds(inputs)
            if withholds:
                lines = "\n".join(f"- {reason}" for _, reason in withholds)
                return PendingProposal(
                    action="补齐收口前提后交卷（先测后提/审面/清契约欠账）",
                    missing=(
                        "同指纹机器读数",
                        "键控审面（critic.json）",
                        "未清契约的同 kind 成功重跑",
                    ),
                    why=(
                        "收口被扣（closure withheld）：以下机器事实未清前，控制面"
                        "不会把本候选的收口判成否决——候选不会被烧进 rejected 桶，"
                        "轮次留在 OPERATOR_TUNING 等你补账：\n" + lines + "\n"
                        "恢复路径：在编辑树上会话内 run_tool(run_test, kind="
                        "\"accuracy\"/\"perf\") 落同指纹读数后重提改动（先测后提"
                        "契约）；键控 critic 缺席则跑审（critic.json 落本轮 "
                        "edit_round 键控 verdict）；contract_violation 未清则把"
                        "对应 kind 的任务跑成功（同 kind 后续成功即清账）。若负"
                        "收益是真实终局，如实申报 declared_negative=true（converged"
                        " 照终稿写 true——申报与工作态是两个字段）走 ⑥e 判弃"
                        "出口（负结果出口不因欠账被拦）。denied/契约失败未清"
                        "不得收工"
                    ),
                )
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
                "——schema 零错才放行出口。converged 如实申报（终稿交卷写 true，"
                "它只表工作态）；负结果终局另写 declared_negative=true 照 ⑥e 判弃"
                "收口——写完 SUBMIT_RESULT 登记（artifact_type=tuning_result）。"
                "写盘≠交卷："
                "控制面只认登记面，直写盘不登记＝机器视角「仍在迭代」（serial 5 "
                "实锤）。控制面据此转次候选（ATTRIBUTION）——下一个候选从新基线"
                "重来，与本候选的编辑轮次无关"
            )
        else:
            why = (
                "本候选已过结论门禁（ACCEPT），等调优结论回传以判定回灌。把 JSON "
                "写到 round-<轮号>/tuning/tuning_result.json（execute 落盘），"
                "必填字段（与 handoff 契约同源，一项都不能少）：\n" + fields + "\n"
                "写完 SUBMIT_RESULT 登记（artifact_type=tuning_result），控制面"
                "据此进入回灌（REDEPLOY）。写盘≠交卷：只认登记面——直写盘不登记"
                "＝机器视角「仍在迭代」，反馈环会再召你补登记（serial 5 实锤）"
            )
        return PendingProposal(
            action="SUBMIT_RESULT（tuning_result）",
            missing=(
                "round",
                "op",
                "converged",
                "declared_negative",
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
        # 净树门拒收窗（#57，真机 115 run B 实锤）：environment 类前置门拒绝
        # 此前不进任何窗（bench 窗只数 build 类）——三连拒直落熔断，
        # ``--unblock`` 只清计数不清门条件（门条件是树面事实），agent 环结构
        # 性不可达，「回退」这件事无人能做。窗键＝现场（协调器实盘比对拒收章），
        # 排在量具窗之前：门没过根本没测到量具。树净即窗关、下一 tick 自动重派
        # 基线——修树者不必再提任何提案，这与量具窗「修文件换身份清账」的解锁
        # 面不同：这里解锁的产出方是树面本身
        if inputs.get("op_gate_window"):
            site = str(inputs.get("op_gate_trees") or "（现场章缺席）")
            tails = tuple(inputs.get("op_gate_tails") or ())
            shown = "\n".join(f"    {t}" for t in tails) or "    （失败行未带错误文本）"
            return PendingProposal(
                action="回退工作树上的已跟踪改动（净树门拒收）",
                missing=("净树",),
                why=(
                    "基线的净树门拒收过本轮：基线量的是未改动的实现，树上有已"
                    "跟踪改动时量出来的是 edited vs edited，delta≈0 的假 no-gain"
                    "会把每个优化都判成无收益——拒收是确定性的，树不净重派多少"
                    "次都一样，故控制面停派等你回退。现场："
                    f"{site}\n最近失败的末行：\n{shown}\n"
                    "修法：把工作树恢复到 HEAD——git checkout -- <文件> 恢复单"
                    "文件、git checkout -- . 恢复整树已跟踪改动。来历不明的改动"
                    "先查清再动：跨 run 遗留去对应 run 目录的 patch 记录与"
                    " rebuild stamp 对账，分不清的 ESCALATE 报人处置，别盲删"
                    "别人的现场。回退完不用再提任何提案——下一 tick 控制面自动"
                    "重派基线，净树门过了就续走；若你查看时树已经干净，同样无需"
                    "动作，等复测落定即可。另注意：控制面没能自动回退这件事本身"
                    "是个信号——机器回退只撤自己记过账的改动，窗还开着说明改动"
                    "在本 run 的记录之外"
                ),
            )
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
                    "（build_failed=true，十字段按 handoff 契约）写进 "
                    "round-<轮号>/tuning/ 后 SUBMIT_RESULT 登记，控制面据此转"
                    "次候选"
                ),
            )
        missing: list[str] = []
        if not plan.get("benchmark_command"):
            missing.append("benchmark_command")
        if not (plan.get("timing_regex") or plan.get("timing_json_field")):
            missing.append("timing_regex 或 timing_json_field（二选一）")
        if missing:
            return PendingProposal(
                action="op.plan",
                missing=tuple(missing),
                why=(
                    "基线由控制面跑你给的基准命令再记录，result_saver 只记录不测量。"
                    "没有命令与耗时读法就建不了不可变基线，而后续每一轮都以它为比较基准，"
                    "所以整段算子调优会停在这里"
                ),
            )
        # —— 基线锚点已齐时接采集锚点的等待项（原 OP_PROFILE 分支并入：机器段
        # 两锚点同段，等待面同一段；两个「锚点在等什么」共用本函数，规划器与
        # 提示词同源）
        if inputs.get("scope_present") and inputs.get("baseline_present"):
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
                        "（build_failed=true，十字段按 handoff 契约）写进 "
                        "round-<轮号>/tuning/ 后 SUBMIT_RESULT 登记，控制面据此转"
                        "次候选"
                    ),
                )
            # 错通道形态（真机 115 round 2，115 刀）：交付件在而 bound_analyzer 的
            # 契约输入（PipeUtilization*.csv）不在。同一份 msopprof_args 再采还是
            # 同一套缺，控制面已停派重采——把它渲染成等待项，规划器停派与提示词
            # 文案同键同源。修法在参数层，不必改 harness 文件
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
            if not plan.get("msopprof_args"):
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
                        "且零指标 CSV，看不出来坏了。这半段建好之前控制面不会放行"
                        "改-测会话"
                    ),
                )
        return None

    if state == CANDIDATE_EDIT:
        # 会话主循环渲染（③）：本段是 agent 的主场——改-测循环在一场内完成，
        # op.edit 即提交。等待面不再说「等 op.edit」而说「这场会话怎么打」：
        # 控制面等的不是一条提案，是会话把自己的循环跑完再交提交物。
        # 拒收感知（#56，serial 26 实锤）的 lead 原样保留：op.edit 的提交校验在
        # 派发层跑，被拒会话读不到自己的拒绝，读它的只有下一段会话。有拒收在案
        # 时改说：先按拒绝文案的指引重测刷新读数再提。原因文本不在此复述——
        # 失败提案节与这里是同一份事实的两个渲染面，复制文本才是第二事实源。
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
        # 每一次提交之前。
        return PendingProposal(
            action="op.edit",
            missing=(
                "diff",
                "variable",
                "与工作树同指纹的精度 pass 记录与 perf 读数（先测后提）",
                "机制清单收口（remaining 清空、exhausted 每条 "
                "{mechanism, evidence} 字典）",
            ),
            why=(
                refusal_lead
                + "本段是你的会话主场：改-测循环在一场内完成——改工程树"
                "（写入非优化改动的文件会混进 diff 与回退范围）→ `run_test` 测"
                "（先 accuracy 后 perf，读数落盘后用 get_artifact 读）→ 自判："
                "有收益空间就加改再测，无收益就回退换机制。机制穷尽且无收益可保留"
                "的诚实负结果，写 tuning_result.json（declared_negative=true、"
                "converged=true 终稿，十字段按 handoff 契约）后以 intent_type="
                "SUBMIT_RESULT 登记收口申报"
                "（独立意图类型，不是动作名），不吃硬拒收。\n"
                "op.edit 即提交：控制面从工作树收 diff（先测后提——提交物须自带"
                "与本次改动同指纹的精度 pass 记录与 perf 读数，缺半边拒收并指路"
                " run_test；机制清单须收口——remaining_mechanisms 清空、"
                "exhausted_mechanisms 每条 {mechanism, evidence} 字典（证据内嵌"
                "字符串不算、机器按结构判），经 op.plan 重提收口）。提交门"
                "过＝候选登记、无中间态直达审查；批不批、何时批归你自判——机器"
                "只核验提交物。单变量那一项另记，便于事后核「这一轮改了什么」。\n"
                "审查若打过 redirect，补证材料（覆盖链证明、口径说明等）先落进"
                " run 目录，再随 op.edit 在 materials 键里声明——相对 run 目录的"
                "路径清单（如 round-2/tuning/<op>/accuracy_covers.md），提交门校验"
                "实存、critic 证据面自动认它。只在编辑记录的自由文本里写「供重审"
                "直接取用」审查者读不到——写×读不相交。\n"
                "**提交前先核一眼口径**：scope 冻的基准若是 E2E 整网读数而本轮"
                "改的是单个 kernel，先重提 op.plan 换算子级 microbench 口径"
                "（benchmark_command 换算子级 harness；读数是耗时/µs 则方向缺省即对，"
                "是吞吐/带宽必须显式 timing_direction=higher）——换了口径控制面"
                "自动拨回重测基线，新基线落盘后再回来提交；E2E 读数对单 kernel "
                "改动太钝，收益会淹在噪声里白烧一轮"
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


def gate_failure_state(rows: Any, *, round_no: int) -> dict[str, Any] | None:
    """净树门拒收的账与现场章（#57；协调器 ``_op_facts`` 与投影 ``_pending`` 调）。

    入：``rows`` 失败任务行（``store.tasks_by_state("failed")`` 的原始返回）、
    ``round_no`` 轮号。出：``{"strikes": n, "tree": str, "modified": (…),
    "site": str, "tails": (…)}``；本轮无净树门拒收行时为 None。

    数的是本轮 ``op.baseline`` 失败行中 ``error_class`` 为 environment 类且
    ``metrics_json`` 带 ``dirty_tree`` 章的行（基线执行器量前验树拒收时随失败
    落账——真机 11-08 115 run B 实锤：170606 退役 run 的 csrc 编辑遗留跨 run
    堵门，environment 类门拒绝进不了 bench 窗〔它只数 build 类〕、不进采集窗、
    不召唤任何修复环，三连拒直落熔断；``--unblock`` 只清失败计数，门条件是
    树面事实、必然再熔断——「回退」这件事在 agent 环结构性不可达）。

    窗的键是**现场**而非败次：净树门拒绝是确定性失败——树不净，重派多少次
    都一样——故**一败即具备停派条件**（bench/prof 窗两败才开，因为那两族的
    失败还可能有偶发成分；这里没有）。``tree``＋``modified`` 记最近一笔拒收
    章描述的现场（最近行的章说了算，与 ``_unblock_stale_ids`` 的「最近快照
    盖住更早」同纪律）：协调器冻结侧实盘重算当前清单与章比对，一字未变才窗
    开——同一份失败必然复现；树净或另有其变即窗关，复测自证，再拒则落新章、
    窗按新章重开，自洽无死锁。只数本轮的（与 bench/prof 同纪律）：跨轮的旧
    拒收不顶本轮的门。

    投影侧（``_pending``）不实盘——它没有执行器依赖，窗键按「有章即渲染」；
    树净后、复测落定前的短窗内可能多渲染一句「等回退」，等待项文案预教了
    「树已净则无需动作」，实测无害。**两处调用方必须共用本函数**（协调器
    冻结事实、投影渲染在等什么，各写一份会漂成「规划器停派而提示词说等新
    提案」——那种不一致不报错）。
    """
    import json

    strikes = 0
    matched: list[dict] = []
    latest: dict[str, Any] | None = None
    for row in rows or []:
        if int(row.get("round_no") or 0) != round_no:
            continue
        if row.get("kind") != "op.baseline":
            continue
        if row.get("error_class") != GATE_ERROR_CLASS:
            continue
        try:
            metrics = json.loads(row.get("metrics_json") or "{}")
        except ValueError:
            continue
        if not isinstance(metrics, dict):
            continue
        tree = metrics.get("dirty_tree")
        if not tree:
            continue
        strikes += 1
        matched.append(row)
        latest = {
            "tree": str(tree),
            "modified": tuple(str(n) for n in metrics.get("dirty_modified") or []),
        }
    if latest is None:
        return None
    shown = "、".join(list(latest["modified"])[:5])
    suffix = " 等" if len(latest["modified"]) > 5 else ""
    matched.sort(key=lambda r: str(r.get("finished_at") or r.get("created_at") or ""))
    tails = tuple(error_tail(r.get("error")) for r in matched[-2:] if r.get("error"))
    return {
        "strikes": strikes,
        "tree": latest["tree"],
        "modified": latest["modified"],
        "site": (
            f"{latest['tree']}（{len(latest['modified'])} 个已跟踪改动："
            f"{shown}{suffix}）"
        ),
        "tails": tails,
    }


def error_tail(error: Any) -> str:
    """入：任务表 ``error`` 列文本。出：最后一个非空行，超长截断（提示词要的是病灶，不是全文）。"""
    lines = [ln.strip() for ln in str(error).splitlines() if ln.strip()]
    tail = lines[-1] if lines else "（失败行未带错误文本）"
    return tail if len(tail) <= 200 else tail[:197] + "…"


def effectiveness_failure(
    failed_rows: Any, ok_rows: Any, op: str, *, round_no: int
) -> str | None:
    """出：本候选本轮最新未清的生效门判负 detail（无则 None；生效门批件，协调器 ``_op_facts`` 调）。

    入：``failed_rows`` / ``ok_rows`` 任务表失败/成功行（``store.tasks_by_state``
    的原始返回）、``op`` 当前候选算子名、``round_no`` 轮号。判据全机器事实：
    测量 kind（op.accuracy / op.perf）的失败行 ``metrics_json`` 带
    ``failure_stage == EFFECTIVENESS_STAGE``（rebuild 生效门判负的落库标记）
    ＝机器说过「这份编辑没进被测栈」；同 kind 之后有成功行＝账清了（agent
    修环境或改申报后重测重提）。清账按 kind 计（精度/性能两腿各清各的）：
    精度腿生效、性能腿判负，编辑仍不该进审查——性能读数是旧栈的。

    行序按完成时间（与 ``bench_failure_state`` 的尾行排序同一口径），跨编辑
    不追旧账：同轮内后续测量成功即清。指纹级的精确对账归收口侧
    （``closure_withholds`` 的 C 面），这里只看「最新测量故事干不干净」。
    非生效门的测量失败行（rebuild/alignment 阶段）不入账——那是量具自己的
    病（``bench_failure_state``/窗面管），判负候选不是它们的出口。

    返回值取判负行的 ``error_tail``（rebuild 拒文带期望件与实际加载账摘录，
    即复活材料）——``_candidate_edit`` 据此直出 REJECT_ENV_OR_BUILD。
    """
    import json

    latest: dict[str, tuple[str, str, dict[str, Any]]] = {}
    for rows, side in ((failed_rows, "fail"), (ok_rows, "ok")):
        for row in rows or []:
            if int(row.get("round_no") or 0) != round_no:
                continue
            kind = str(row.get("kind") or "")
            if kind not in ("op.accuracy", "op.perf"):
                continue
            try:
                params = json.loads(row.get("params_json") or "{}")
            except ValueError:
                continue
            if not isinstance(params, dict) or str(params.get("op") or "") != op:
                continue
            if side == "fail":
                try:
                    metrics = json.loads(row.get("metrics_json") or "{}")
                except ValueError:
                    metrics = {}
                if not isinstance(metrics, dict):
                    metrics = {}
                if metrics.get("failure_stage") != EFFECTIVENESS_STAGE:
                    continue
            ts = str(row.get("finished_at") or row.get("created_at") or "")
            prev = latest.get(kind)
            if prev is None or ts >= prev[0]:
                latest[kind] = (ts, side, row)
    stale = sorted(
        (ts, row) for ts, side, row in latest.values() if side == "fail"
    )
    if not stale:
        return None
    return error_tail(stale[-1][1].get("error"))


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
