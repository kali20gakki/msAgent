"""模型级优化循环的判定：每轮复测后决定保留、回退还是停止。

收编自 ``skills/tuner/tuner-workflow-controller/scripts/tuner_workflow_eval.py``，
原脚本改为调用本模块的壳子，命令行契约保持不变。

分为两步执行：:func:`collect` 读取产物目录并按轮号排序，:func:`evaluate` 只接受
前者的结果做纯计算。后者不做 IO，同样的输入必然得出同样的结论，因此可被阶段机
复用，也可离线复算历史判定。

相对原实现修复三个缺陷：

1. **轮次按数字排序**。原实现按目录名字符串排序，``round-10`` 会排在 ``round-2``
   之前；而"最新轮"识别与无进展计数都依赖顺序，默认轮数上限为 10，跑满即出错。
2. **最新轮产物损坏时返回 blocked**。原实现静默跳过该轮并拿上一轮数据当作最新
   结论，退出码仍为 0，自动化流程不会停下。
3. **字段与类型校验**，详见 :mod:`tuner.state.schema`。

另提供两个开关，默认关闭以保持与原实现逐字段一致：``keep_threshold_mode``
（固定阈值 / 随轮次衰减）、``needs_review_policy``（口径不可比时回退还是保留）。

keep 门（刀② 关联项 1(d) 判决规则机器化）：轮摘要 ``e2e.noise_band_pct`` 在场时，
**gain > 带宽才 ACCEPT**——带内（含持平）增益按 §3 纪律「增益在噪声带内＝无增益」
处置为回退；带缺席（旧代码产物）退回旧口径（增量 >= 0 即保留），不拿猜的带拦人。
带来自量具面（bench.aggregate 的 IQR/MAD 稳健定带），不由参数注入——度量主权在
盘上产物。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tuner.state import codeid, schema

__all__ = [
    "DEFAULT_GOAL_PCT",
    "DEFAULT_MAX_ROUNDS",
    "DEFAULT_NO_GAIN_PCT",
    "DEFAULT_NO_GAIN_ROUNDS",
    "EvalInputs",
    "LoopParams",
    "RoundData",
    "Verdict",
    "collect",
    "decaying_keep_threshold_pct",
    "evaluate",
    "evaluate_from_root",
]

ROUND_RE = re.compile(r"^round-(\d+)$")

# 轮数上限缺省不设（11-06 用户直令与 skill 模式对齐）：skill 线 stop_condition_eval
# 默认 max_rounds=None（「null=不限制，仅靠条件判定」）——停止判定只认
# goal/候选耗尽/连续无收益这些条件，不硬编码轮数。上限须显式配置才生效
# （CLI --max-rounds / e2e_config.yaml tuning 段 / baseline user_goal 三层任一）。
DEFAULT_MAX_ROUNDS: int | None = None
# 分层口径系 skill 线自身形态、非编排器自加（11-07 候裁④裁定「和skill保持一致」
# ＝分层保留，数值不动）：本层是模型级/E2E 轮级判据（ft tuner_workflow_eval.py
# 直系继承 3 轮/2%）；op 级判据在 stop_condition_eval.py（2 轮/5%，与本模块
# DEFAULT_NOISE_BAND_PCT 同值）——两脚本在 skill 线本就两口径。
DEFAULT_GOAL_PCT = 5.0
DEFAULT_NO_GAIN_PCT = 2.0
DEFAULT_NO_GAIN_ROUNDS = 3  # 连续 3 轮无正收益即停止
# 连续多少轮不可比即阻塞。不可比的轮不提供收益信息，故不能无限等下去；但它是
# 现场问题而非结论，故阻塞（可修好环境后 ``tuner retest`` 两侧同窗重测）而不是
# 停止（收工不可逆）。
DEFAULT_MAX_INCOMPARABLE_ROUNDS = 3

# 衰减阈值（keep_threshold_mode=decaying 时生效）：round 1→1.0%，2→0.55%，10→0.19%
KEEP_THRESHOLD_FLOOR_PCT = 0.1
KEEP_THRESHOLD_SPAN_PCT = 0.9

KEEP_THRESHOLD_MODES = ("fixed", "decaying")
# ④ 拍板后不再按此旋钮路由（不可比轮一律转 BLOCKED_ENV）；保留解析是为了
# 旧 baseline/CLI 带着它不报错——配了 keep 不再意味着"保留后继续"
NEEDS_REVIEW_POLICIES = ("rollback", "keep")


def decaying_keep_threshold_pct(round_no: int) -> float:
    """随轮次衰减的 keep 阈值：优化后期剩下的都是小收益，固定阈值会过早判"无进展"。

    入：``round_no`` 轮号（1-based）。出：阈值百分比——1→1.0%、2→0.55%、10→0.19%。
    """
    n = max(1, int(round_no))
    return KEEP_THRESHOLD_FLOOR_PCT + KEEP_THRESHOLD_SPAN_PCT / n


@dataclass(frozen=True)
class RoundData:
    """单轮产物（已通过 schema 校验）。"""

    round_no: int
    raw: dict
    path: str

    @property
    def status(self) -> str:
        """出：轮状态 ``active`` / ``aborted``（aborted 不参与收益判定）。"""
        return str(self.raw.get("status", ""))

    @property
    def action(self) -> Any:
        """出：裁决回填值 keep / rollback / needs_review；``None`` 表示待判定。"""
        return self.raw.get("action")

    @property
    def e2e(self) -> dict:
        """出：该轮的 E2E 复测结果字典（吞吐、增量/累计收益、精度、服务稳定性）；
        字段缺失或类型错时返回空字典（schema 校验已在 collect 阶段拦截）。
        """
        value = self.raw.get("e2e")
        return value if isinstance(value, dict) else {}


@dataclass(frozen=True)
class LoopParams:
    """循环参数（三层解析后的结果）。"""

    # None＝不设轮数上限（11-06 skill 对齐口径；见 DEFAULT_MAX_ROUNDS 注）
    max_rounds: int | None
    goal_pct: float
    no_gain_pct: float
    no_gain_rounds: int
    keep_threshold_mode: str = "fixed"
    needs_review_policy: str = "rollback"
    max_incomparable_rounds: int = DEFAULT_MAX_INCOMPARABLE_ROUNDS


@dataclass(frozen=True)
class EvalInputs:
    """冻结的判定输入——:func:`evaluate` 的唯一入参，不含任何文件句柄。"""

    baseline: dict | None
    rounds: tuple[RoundData, ...]  # 已按 round_no 升序
    cli_params: dict = field(default_factory=dict)
    corrupt_rounds: tuple[int, ...] = ()
    latest_round_no: int | None = None  # 目录中出现过的最大轮号（含损坏轮）
    schema_errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    baseline_missing: bool = False
    # 池耗尽入口事实（「候选池耗尽＝整体停」口径）：本次 DECIDE 是否经
    # G 派生的 CANDIDATES_EXHAUSTED 迁入。运行期事实，由编排层 freeze 从
    # 机器迁移历史注入（随 state/phase.json 持久、resume 后仍在）；弃选链不落
    # round-N.json，产物侧无从推导。人工补跑判定不传＝False＝判据照旧走产物
    exhausted_entry: bool = False
    # 「目录在、round-N.json 缺」的轮号。编排器时代弃选轮的落盘形正是它：
    # 结转只写 hotspots.json（aborted 轮无轮文件），E2E 轮才有 round-N.json。
    # 与「写了但读不出」（写盘中断/损坏）区分开——池耗尽入口据它豁免"缺文件"，
    # 真损坏不在豁免面内。缺省空 + 入口事实缺省 False ⇒ 旧语义逐字节不变
    json_less_rounds: tuple[int, ...] = ()
    # 【第六刀消费面】producer 戳与当前进程代码身份不符的可读轮号。round-N.json
    # 由 report.round_summary 落 ``producer.code_id``（写侧身份，进程内缓存）；
    # :func:`collect` 用**当前进程**身份比对全部可读轮，失配记入此处，
    # :func:`evaluate` 对最新 done 轮转 blocked——判定代码升级后不消费旧代码
    # 语义下的读数。旧盘无戳（升级前落盘）与当前身份 UNKNOWN 都不核：
    # 不用猜的身份拦人，也不用新纪律要求旧产物
    stale_producer_rounds: tuple[int, ...] = ()
    root: str = ""


@dataclass(frozen=True)
class Verdict:
    """判定结果。"""

    action: str
    reason: str
    derived_state: dict = field(default_factory=dict)
    round_directive: dict | None = None
    warnings: tuple[str, ...] = ()

    def as_dict(self) -> dict:
        """与旧实现 stdout 完全一致的 JSON 结构（键顺序亦保持）。

        入：无。出：verdict 字典（derived_state / round_directive / action /
        reason，有告警时附 warnings）——差分回归据此逐字段比对。
        """
        payload: dict[str, Any] = {}
        if self.round_directive is not None or self.derived_state:
            payload["derived_state"] = self.derived_state
            payload["round_directive"] = self.round_directive
        payload["action"] = self.action
        payload["reason"] = self.reason
        if self.warnings:
            payload["warnings"] = list(self.warnings)
        return payload

    @property
    def is_blocked(self) -> bool:
        """出：是否为 blocked（CLI 据此返回退出码 2，使自动化流程停下）。"""
        return self.action == "blocked"


# ---------------------------------------------------------------- collect（IO）


def _load_json(path: Path) -> tuple[dict | None, str | None]:
    try:
        return json.loads(path.read_text(encoding="utf-8")), None
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"{path}: {exc}"


def collect(
    root: Path, cli_params: dict | None = None, *, exhausted_entry: bool = False
) -> EvalInputs:
    """扫描产物目录，产出冻结的判定输入。

    这是**唯一的 IO 入口**：按轮号数字排序（修复缺陷①）、记录损坏轮与最大轮号
    （供 :func:`evaluate` 判定缺陷②），并对每轮做 schema 校验（缺陷③）。

    入：``root`` 产物根目录 ``tuner-<模型>-<时间戳>/``；``cli_params`` CLI 显式
    参数（``max_rounds`` / ``goal_throughput_pct`` / ``no_gain_pct`` /
    ``no_gain_rounds`` / ``keep_threshold_mode`` / ``needs_review_policy``，
    ``None`` 表示未提供，继续向下层解析）。
    出：:class:`EvalInputs`——含 baseline、已排序的轮列表、损坏轮号、最大轮号、
    schema 错误与告警。
    """
    cli_params = dict(cli_params or {})
    schema_errors: list[str] = []
    warnings: list[str] = []

    baseline_path = root / "baseline" / "baseline.json"
    baseline, load_error = _load_json(baseline_path)
    baseline_missing = baseline is None
    if load_error:
        schema_errors.append(f"baseline/baseline.json 不可读：{load_error}")
    elif baseline is not None:
        for err in schema.validate_baseline(baseline, path="baseline/baseline.json"):
            schema_errors.append(str(err))
            baseline_missing = True

    rounds: list[RoundData] = []
    corrupt: list[int] = []
    json_less: list[int] = []
    all_round_nos: list[int] = []

    entries = sorted(root.iterdir(), key=lambda p: p.name) if root.is_dir() else []
    for entry in entries:
        # 只认 round-<数字> 形态的目录；其余（baseline/、state/、临时文件等）跳过
        match = ROUND_RE.match(entry.name)
        if not match or not entry.is_dir():
            continue
        round_no = int(match.group(1))
        # all_round_nos 收录**全部**轮号（含随后判为损坏的），latest_round_no 由它取 max
        # ——这样"最新轮损坏"才能被 evaluate 识别；若只记成功解析的轮，
        # 损坏的最新轮会再次被忽略（正是缺陷②的成因）
        all_round_nos.append(round_no)
        rel = f"{entry.name}/{entry.name}.json"

        data, load_error = _load_json(entry / f"{entry.name}.json")
        if data is None:
            # 文件不可读（JSON 语法错误 / 权限 / 写盘中断）→ 记为损坏轮
            corrupt.append(round_no)
            if not (entry / f"{entry.name}.json").is_file():
                # 目录在、文件缺：编排器时代弃选轮就是这个形态（结转只写
                # hotspots.json）——分记入 json_less。缺省仍按损坏轮处理（写盘
                # 被杀与弃选轮盘面无法区分），池耗尽入口事实才是豁免的开关
                json_less.append(round_no)
            schema_errors.append(f"{rel} 不可读：{load_error}")
            continue

        # 【缺陷③修复】schema 校验：必填字段 + 类型 + 词表。
        # 校验不过与"不可读"同等对待（都记入 corrupt_rounds）——数据不合法时
        # 继续判定等于猜，字段级错误随 schema_errors 一并上报供定位。
        errors, round_warnings = schema.validate_round(
            data, path=rel, round_no=round_no
        )
        warnings.extend(round_warnings)
        if errors:
            corrupt.append(round_no)
            schema_errors.extend(str(err) for err in errors)
            continue

        rounds.append(RoundData(round_no=round_no, raw=data, path=rel))

    # 【缺陷①修复】按轮号数字排序，而非目录名字符串。
    # 字符串序下 round-10/11/12 会排在 round-2 之前，而下游的 done[-1]（最新轮）、
    # reversed(done)（无进展计数）、_last_effective（生效态推导）全部依赖顺序，
    # 旧默认 max_rounds=10 时代跑满即触发误判（现缺省不设上限，排序正确性不变）。
    rounds.sort(key=lambda item: item.round_no)

    # 【第六刀消费面】消费侧出处核：可读轮的 producer 戳 vs 当前进程代码身份。
    # 判据单源在 codeid.producer_matches_current（无戳不核、UNKNOWN 不核、有戳
    # 且失配才算旧产出；叙事见该函数 docstring）——predicates 冻结的
    # round_json_current_producer（EV-5 面）与这里的 stale_producer_rounds 同一
    # 判据，一个产物不许再有两套新鲜度契约（第五案）。
    stale_producer: list[int] = [
        item.round_no for item in rounds if not codeid.producer_matches_current(item.raw)
    ]

    return EvalInputs(
        baseline=baseline,
        rounds=tuple(rounds),
        cli_params=cli_params,
        corrupt_rounds=tuple(sorted(corrupt)),
        latest_round_no=max(all_round_nos) if all_round_nos else None,
        schema_errors=tuple(schema_errors),
        warnings=tuple(warnings),
        baseline_missing=baseline_missing,
        exhausted_entry=exhausted_entry,
        json_less_rounds=tuple(sorted(json_less)),
        stale_producer_rounds=tuple(sorted(stale_producer)),
        root=str(root),
    )


# ------------------------------------------------------------- evaluate（纯函数）


def _resolve_loop_params(inputs: EvalInputs) -> LoopParams:
    """三层解析：CLI 显式 > baseline.json user_goal > 内置默认。

    * 第一层 CLI：仅人工补跑判定时使用（agent 常规调用不传循环参数）。
    * 第二层 user_goal：agent 在 D 阶段按「对话显式 > e2e_config.yaml tuning 段 >
      默认值」落盘，因此本层已承载 yaml 配置。
    * 第三层内置默认：goal 5% / max_rounds None（不设，11-06 skill 对齐）/ no_gain_pct
      2% / no_gain_rounds 3。

    ``None`` 视为"未提供"而继续下探——不能用 falsy 判断，否则 0 值配置会被跳过。
    """
    user_goal = (inputs.baseline or {}).get("user_goal") or {}
    if not isinstance(user_goal, dict):
        user_goal = {}
    cli = inputs.cli_params

    def pick(cli_key: str, goal_key: str, default: Any) -> Any:
        if cli.get(cli_key) is not None:
            return cli[cli_key]
        value = user_goal.get(goal_key)
        return value if value is not None else default

    # 两个开关：非法取值静默回落默认，不因配置笔误使判定崩溃
    mode = str(pick("keep_threshold_mode", "keep_threshold_mode", "fixed"))
    if mode not in KEEP_THRESHOLD_MODES:
        mode = "fixed"
    policy = str(pick("needs_review_policy", "needs_review_policy", "rollback"))
    if policy not in NEEDS_REVIEW_POLICIES:
        policy = "rollback"

    # max_rounds 的 None 是「不设」而非「未提供」——三层都空时保持 None（不设上限），
    # 有值才 int 化；与 skill 线 stop_condition_eval 默认口径一致
    max_rounds_raw = pick("max_rounds", "max_rounds", DEFAULT_MAX_ROUNDS)

    return LoopParams(
        max_rounds=None if max_rounds_raw is None else int(max_rounds_raw),
        goal_pct=float(pick("goal_throughput_pct", "throughput_pct", DEFAULT_GOAL_PCT)),
        no_gain_pct=float(pick("no_gain_pct", "no_gain_pct", DEFAULT_NO_GAIN_PCT)),
        no_gain_rounds=int(
            pick("no_gain_rounds", "no_gain_rounds", DEFAULT_NO_GAIN_ROUNDS)
        ),
        keep_threshold_mode=mode,
        needs_review_policy=policy,
        max_incomparable_rounds=int(
            pick(
                "max_incomparable_rounds",
                "max_incomparable_rounds",
                DEFAULT_MAX_INCOMPARABLE_ROUNDS,
            )
        ),
    )


def _completed(rounds: tuple[RoundData, ...]) -> list[RoundData]:
    """已完成复测的轮。

    判据：``status == "active"``。``aborted`` 轮（``abort_reason`` 为 infra 环境故障
    或 candidate 未达回灌门槛）**不参与收益判定**——它们没有经过 E2E 复测，
    e2e 字段无意义；但产物保留，是下一轮归因的证据输入。
    """
    return [item for item in rounds if item.status == "active"]


def _last_effective(rounds: tuple[RoundData, ...]) -> RoundData | None:
    """推导当前生效态。

    判据：从最新往前第一个 ``status=active`` 且 ``action=keep`` 的轮。
    返回 ``None`` 表示尚无 keep 轮——生效态即 baseline。

    这是"产物即状态"的核心：生效态不单独落盘，由 round 序列推导，
    因此**依赖正确的轮次顺序**（见 :func:`collect` 的数字排序，缺陷①修复点）。
    """
    for item in reversed(rounds):
        if item.status == "active" and item.action == "keep":
            return item
    return None


def _threshold_for(params: LoopParams, round_no: int) -> float:
    """取该轮的 keep 阈值。

    * ``fixed``（默认，与现网一致）：恒为 ``no_gain_pct``（默认 2%）。
    * ``decaying``：``0.1 + 0.9/N``——优化后期剩下的都是小收益，固定阈值会把
      它们全判成"无进展"而过早停止循环。
    """
    if params.keep_threshold_mode == "decaying":
        return decaying_keep_threshold_pct(round_no)
    return params.no_gain_pct


def _band_withholds(e2e: dict) -> bool:
    """入：一轮的 ``e2e`` 块。出：该轮读数是否被实测噪声带拦下（带内＝无增益）。

    （d）门「gain > 带宽才 ACCEPT」的判定面：带缺席（旧代码产物）恒 False——
    带量不到不拦人，判定退回旧口径（增量 >= 0 即保留）。增益键缺席也不拦
    （schema 必填，缺席＝畸形轮，交给 schema 面报，不在判定面猜）。
    """
    band = e2e.get("noise_band_pct")
    if isinstance(band, bool) or not isinstance(band, (int, float)):
        return False
    gain = e2e.get("gain_vs_last_effective_pct")
    if isinstance(gain, bool) or not isinstance(gain, (int, float)):
        return False
    return gain <= band


def _blocked(reason: str, inputs: EvalInputs, **state: Any) -> Verdict:
    """构造 blocked verdict（退出码 2，供自动化流程停下）。

    附带 ``corrupt_rounds`` 与 ``schema_errors`` 做字段级定位——"宁可停下来说
    数据有问题，不要猜一个结论继续跑"。
    """
    derived: dict[str, Any] = {"rounds_found": len(inputs.rounds)}
    if inputs.corrupt_rounds:
        derived["corrupt_rounds"] = list(inputs.corrupt_rounds)
    if inputs.schema_errors:
        derived["schema_errors"] = list(inputs.schema_errors)
    derived.update(state)
    return Verdict(
        action="blocked", reason=reason, derived_state=derived, warnings=inputs.warnings
    )


def evaluate(inputs: EvalInputs) -> Verdict:
    """纯函数判定：无 IO、同输入必同输出。

    入：``inputs`` :func:`collect` 的产物。出：:class:`Verdict`——action
    （continue / rollback_then_* / stop_* / blocked）、reason、derived_state
    （推导状态供审计）、round_directive（keep / rollback / needs_review）。
    """
    # ======================== 阻塞前置检查（三道） ========================

    # 有可判轮（已完成复测的 active 轮）先行求出——最新轮损坏门（缺陷②）自此
    # 带「有可判轮」前置：该门防的是「静默拿上一轮可判结论充当最新」，无可判
    # 结论即无可被顶替的面；零可判轮的轮产物形态统一交给下面的零可判轮分支
    # 分流（那里有自己的出口语义：干涸收工 / 回流程继续 / 停车交人工）。
    done = _completed(inputs.rounds)

    # 【缺陷②修复】最新轮损坏 → blocked。
    # 判据：目录中最大轮号（含损坏轮）落在 corrupt_rounds 内。
    # 为何必须 blocked：旧实现在此静默跳过，拿上一轮数据充当最新结论且退出码 0，
    # 自动化不会停——例如第 5 轮复测结果写盘时进程被杀，会基于第 4 轮输出
    # continue，第 5 轮工作全部丢失且无人知晓。中间轮损坏仍容忍（跳过 + 记录）。
    # 【有可判轮前置（[1382] 刀）】零可判轮时不在本门拦：本门旧形会把「轮摘要
    # 从未产出」误拦成「请补齐后重判」，而那类形态的判定输入根本无从补齐——
    # round-N.json 的唯一写方是 E2E_VALIDATE 的 report.round_summary，REJECT
    # 负向申报出口与 rollback 收口都不经 E2E 复测（27B 实锤：round-1/round-2
    # 目录俱在、round-N.json 全缺，本门 blocked 把 rollback→DECIDE 回流冻死在
    # 不存在的补齐面上）。有可判轮时最新轮 json_less/文件坏照拦不动（缺陷②
    # 语义保全）。
    if (
        done
        and inputs.latest_round_no is not None
        and inputs.latest_round_no in inputs.corrupt_rounds
        and not (
            # 池耗尽入口的豁免（10-30 拍板「候选池耗尽＝整体停」）：弃选链结转
            # 只写 hotspots.json，「最新轮目录在、round-N.json 缺」是干涸前的
            # 正常形态，不是写盘被杀。只豁免「缺文件」——文件在而解析/schema
            # 不过的真损坏照拦：干涸终态不产生轮文件，出了坏文件另属异常
            inputs.exhausted_entry
            and inputs.latest_round_no in inputs.json_less_rounds
        )
    ):
        n = inputs.latest_round_no
        return _blocked(
            f"round-{n}/round-{n}.json 不可读或 schema 不合法（最新轮），请补齐后重判",
            inputs,
            latest_round_no=n,
        )

    # baseline 不可用 → blocked。它提供对比锚点（throughput_median）与循环参数
    # （user_goal），缺失时所有收益计算都无从比较。
    if inputs.baseline is None or inputs.baseline_missing:
        return _blocked("baseline/baseline.json 缺失、不可读或 schema 不合法", inputs)

    # 无任何可判定的轮 → 三种：弃选扫描的干涸终态、候选流收口形态（[1382] 刀）、
    # 或真产物问题。
    if not done:
        # 「文件在而坏」（corrupt 中有非 json_less 项）＝真损坏：先于干涸/继续
        # 两个出口判——两个出口的豁免都只认「轮摘要从未产出」（目录在、文件
        # 缺），不认「写了但读不出」：写盘被杀与 schema 不过是现场异常，干涸
        # 终态不产生轮文件、收口形态不产生轮文件，出了坏文件另属一类。
        broken = [n for n in inputs.corrupt_rounds if n not in inputs.json_less_rounds]
        if broken:
            names = "、".join(f"round-{n}/round-{n}.json" for n in broken)
            return _blocked(
                f"{names} 不可读或 schema 不合法（零可判轮、文件在而坏）："
                "真损坏非「从未产出」，请补齐后重判",
                inputs,
            )
        # 池耗尽入口 + 零 E2E 轮＝合法的干涸终态（10-30 拍板「候选池耗尽＝
        # 整体停」）：全弃选扫描里被拒候选换轮即弃、不落 round-N.json，产物侧
        # 只剩零轮目录——按"产物缺失"停车会把停不干净伪装成待修盘面，且
        # blocked 文案指错方向（轮既不缺失、schema 也合法）。真机 1.95 现役
        # 即此形态：零 E2E 轮，池一旦干涸只能停在这条误报上
        if inputs.exhausted_entry:
            return Verdict(
                action="stop_exhausted",
                reason=(
                    "候选池耗尽（弃选链干涸，零 E2E 轮）：整体停、正常收工；"
                    "从头开始再来一轮由外层重新起 run（10-30 拍板）"
                ),
                derived_state={
                    "rounds_found": len(inputs.rounds),
                    "rounds_completed": 0,
                },
                warnings=inputs.warnings,
            )
        # 【[1382] 刀新出口】全轮 json_less（文件缺＝轮摘要从未产出，真损坏已被
        # 上面的门拦下）×非干涸（候选池还有货）×至少一轮目录在 → continue——
        # 与上面 stop_exhausted「零轮×干涸＝收工」对偶：零轮×池有货＝回流程
        # 继续。轮摘要从未产出＝候选流收口形态：REJECT 负向申报出口、回退收口
        # 均不经 E2E 复测，唯一写方（E2E_VALIDATE 的 report.round_summary）
        # 全程没跑——这不是产物缺陷而是流程形态，无判定输入但有后续候选，回
        # 流程重采集热点试下一候选。零损坏轮的可读弃选形态不属本出口（裁定
        # 未列，照旧停车交人工）。json_less 非空已蕴含「至少一轮目录在」，
        # 显式保留该判据与裁定逐字对应。
        if (
            inputs.json_less_rounds
            and not inputs.exhausted_entry
            and inputs.latest_round_no is not None
        ):
            return Verdict(
                action="continue",
                reason=(
                    "零可判轮、轮摘要从未产出＝候选流收口形态（REJECT 负向申报"
                    "出口、回退收口均不经 E2E 复测）×候选池未干涸——无判定输入"
                    "但有后续候选，回流程重采集热点试下一候选"
                ),
                derived_state={
                    "rounds_found": len(inputs.rounds),
                    "rounds_completed": 0,
                    "json_less_rounds": list(inputs.json_less_rounds),
                },
                warnings=inputs.warnings,
            )
        # 非池耗尽入口的零可判轮＝真异常（产物缺失/损坏），宁可停车交人工
        return _blocked(
            "无任何已完成复测的轮（round-N.json 缺失或 schema 不合法）", inputs
        )

    # 【第六刀消费面】最新 done 轮的 producer 戳与当前进程身份不符 → blocked。
    # 产出面（规划器的 done_by_current_code）负责不派发不消费旧码成功行；此处
    # 兜的是消费面：判定代码升级后，若最新轮仍是旧码产出的轮摘要——判据在新
    # 代码里跑、读数在旧代码语义下产出，路由结论两边都不认。转阻塞报人（处置
    # 见下方文案：刷新轮摘要而非重跑压测），不替它猜一个结论。历史轮不拦：它们
    # 只作审计证据，进判定的只有最新 done 轮。EV-5 加严（装配面同判据拦截）后
    # 本门正常只剩回流兜底位——装机续行的新失配轮在 E2E_VALIDATE 就停下等
    # report.round_summary 重派刷新了
    if done[-1].round_no in inputs.stale_producer_rounds:
        n = done[-1].round_no
        return _blocked(
            f"round-{n} 的轮摘要是旧代码产出的（producer 戳与当前代码身份不符），"
            "当前判定代码不消费它。修复**不需要重跑压测**——压测件是幂等键控的，"
            "重派也不会再跑；要刷新的是轮摘要本身：回 E2E_VALIDATE 阶段重派"
            " report.round_summary（同轮重写、新代码落新戳，不重测）。若当前阻塞"
            "停泊自 DECIDE 面（state/phase.json 的 blocked_from=DECIDE），直通"
            " DECIDE 不会重派轮摘要、旧 verdict 会继续顶门——先把 blocked_from "
            "指回 E2E_VALIDATE 再 resume --unblock（解除走 blocked_from）",
            inputs,
            latest_round_no=n,
        )

    # ======================== 状态推导 ========================

    params = _resolve_loop_params(inputs)
    latest = done[-1]  # 依赖 collect() 的数字排序；缺陷①修复前这里会取错轮
    eff = _last_effective(inputs.rounds)
    effective_round = eff.round_no if eff else 0
    # 回退目标 = 上一生效态的 commit；无 keep 轮时回落 baseline 的 base_commit
    effective_commit = (eff.raw if eff else {}).get(
        "effective_commit"
    ) or inputs.baseline.get("base_commit")
    # 累计收益按**生效态**计（多轮 keep 的收益累积 vs baseline），不是最新轮——
    # 最新轮可能待回退。无 keep 轮时退化为最新轮（首轮场景），但**仅当该轮可比**
    # （刀④）：不可比的读数不进累计面。r40 缺陷形态：零 keep 轮＋首个 E2E 轮
    # comparable=false（219h 陈基线被判不可比），+11.1% 正是从这条退化喂进达标门
    # 早返回 stop_goal_reached——同一份 verdict 前脚宣布"本轮读数整体不作数"
    # （needs_review）后脚拿它关停了 run。fail-closed 此前已落在处置面
    # （latest_gain 不计入）与无进展面（不可比轮既不计入也不中断），累计/达标面
    # 漏网——与 e5edb50"负收益轮不进 REDEPLOY"同一条不变式：**被判定不作数的
    # 读数，不得成为任何收口判定的输入**。
    fallback_latest_incomparable = eff is None and (
        not latest.e2e.get("comparable", True)
        # 带内轮（(d) 门拦下待回退）同处置：读数不足以证实收益，不得经「零 keep
        # 轮退化读 latest」通道喂进达标面——否则带内正增益会以 stop_goal_reached
        # 收口，恰是「未证实的增益关停 run」（r40 同族不变式：被判定不作数的
        # 读数，不得成为任何收口判定的输入）
        or _band_withholds(latest.e2e)
    )
    cumulative_gain = (
        None
        if fallback_latest_incomparable
        else (eff or latest).e2e.get("gain_vs_baseline_pct")
    )

    # 无进展计数：从最新往前数**连续**增量 ≤ 阈值的已完成轮，遇到一个超阈值即中断。
    # 回退轮也计入——回退本身就是"这一轮没带来进展"的证据（现网语义）。
    #
    # **不可比的轮既不计入也不中断。** 这是 P3 批次 2 扫描查出的缺陷：此前
    # comparable=false 的轮照样按"增量 ≤ 阈值"计入无进展，于是环境连续劣化几轮就会
    # 判 stop_no_gain 并收手——**而那正是整个可比性判定要防的误判**，记了
    # comparable=false 也拦不住。一个不可比的轮对"有没有收益"不提供任何信息，
    # 故两种处置都不对：计入是替它下了"没收益"的结论，中断是替它下了"有收益"的结论。
    no_gain_count = 0
    incomparable_streak = 0
    counted_any = False
    for item in reversed(done):
        if not item.e2e.get("comparable", True):
            if not counted_any:
                # 只统计紧邻最新轮的那一段——中间夹着的历史不可比轮不代表当前现场
                incomparable_streak += 1
            continue
        counted_any = True
        if item.e2e.get("gain_vs_last_effective_pct", 0) <= _threshold_for(
            params, item.round_no
        ):
            no_gain_count += 1
        else:
            break

    latest_e2e = latest.e2e
    latest_threshold = _threshold_for(params, latest.round_no)
    # 增量口径：vs 上一生效态（回退与无进展判定用）；累计口径：vs baseline（达标判定用）
    latest_gain = latest_e2e.get("gain_vs_last_effective_pct", 0)
    # comparable 缺省为 True：现网产物无此字段，不能因缺省而全判不可比
    comparable = latest_e2e.get("comparable", True)
    # 实测噪声带（刀② (d)）：轮摘要 e2e.noise_band_pct——两侧 perf 稳健带的宽者。
    # 缺席＝旧代码产物，按「带量不到」走旧口径（增量 >= 0 即保留），不拿猜的带拦人。
    noise_band = latest_e2e.get("noise_band_pct")
    if isinstance(noise_band, bool) or not isinstance(noise_band, (int, float)):
        noise_band = None

    # ======================== 本轮处置：三值判定 ========================

    # 回退条件（三者任一）。负增益照旧回退；带内正增益的回退门在路由段（(d)）。
    # precision_pass 与 service_stable 的缺省值为 False：schema 已强制必填，
    # 此处取 False 是防御性兜底（宁可回退，不替数据做乐观假设）。
    need_rollback = (
        latest_gain < 0
        or not latest_e2e.get("precision_pass", False)
        or not latest_e2e.get("service_stable", False)
    )
    # fail-closed：口径不可比（bench_lock 不符 / 轮间噪声过大 / 数据缺失）时
    # 一律不计入收益，**不受 needs_review_policy 影响**——该开关只决定处置方式
    # （回退还是保留），不决定"算不算收益"。
    needs_review = not comparable

    round_directive: dict | None = None
    # 仅对**待决轮**（action=null）给出处置指令；已回填 action 的轮是历史，不再改判。
    # 顺序即路由（④ 拍板重排）：**口径不可比先于回退判据**。comparable=false 时
    # gain / precision_pass / service_stable 与它同源（同一场 E2E 复测、同一个
    # 分母）——读数整体不作数，"回退判据成立"本身就从不可信的读数里推出来。
    # 真机 115 round-4 的教训：分母虚高 15.6% 的负增益被旧顺序按 need_rollback
    # 路由走回退，把"数据说不清"错当成了"确定变差"。
    if latest.action is None:
        if needs_review:
            # 第三态：数据说不清。既不路由回退也不路由保留——读数不可信时，两种
            # 处置都是在替不可信的数据做决定（回退会丢掉可能真实的改动，保留会
            # 把未经证实的读数当生效态）。direct 给 needs_review，停止条件区据它
            # 转 BLOCKED_ENV；needs_review_policy 旋钮保留解析、不再路由
            directive = "needs_review"
            note = (
                "口径不可比（comparable=false）：本轮读数整体不作数，"
                "请理好现场后用 msagent tuner retest 两侧同窗重测——不是优化无效"
            )
        elif need_rollback:
            # 回退目标是上一生效态而非 baseline——多轮累积的收益不能因一轮失败清零
            directive = "rollback"
            note = "回退到上一生效态（非 baseline）；round-N 产物保留，action 字段回填后重跑判定"
        elif _band_withholds(latest_e2e):
            # （d）判决规则机器化：gain > 带宽才 ACCEPT。带内（含持平）＝增益未获
            # 证实——§3 纪律「增益在噪声带内＝无增益」：不把未经证实的读数转正成
            # 生效态，回退转下一候选；该轮照常走无进展计数。
            directive = "rollback"
            note = (
                f"增量 {latest_gain:.2f}% 不越实测噪声带 "
                f"{float(noise_band):.2f}%（带内＝无增益）：读数不足以证实"
                "改动有效，回退到上一生效态"
            )
        else:
            directive = "keep"
            note = "改动保留并作为下一轮的生效态"
        round_directive = {
            "directive": directive,
            "rollback_to": effective_commit if directive == "rollback" else None,
            "note": note,
        }

    # 待回退时，停止类 verdict 一律加 rollback_then_ 前缀——语义是"先回退再停"，
    # 避免坏改动留在生效态上收工
    rollback_pending = (
        round_directive is not None and round_directive["directive"] == "rollback"
    )
    prefix = "rollback_then_" if rollback_pending else ""

    state = {
        "rounds_completed": len(done),
        "rounds_total": len(inputs.rounds),
        "current_effective_round": effective_round,
        "current_effective_commit": effective_commit,
        "cumulative_gain_vs_baseline_pct": cumulative_gain,
        "consecutive_no_gain": no_gain_count,
        "user_goal_pct": params.goal_pct,
        "max_rounds": params.max_rounds,
    }
    # 以下字段仅在非默认/异常情形出现，保证默认模式下输出与现网逐字段一致
    if params.keep_threshold_mode != "fixed":
        state["keep_threshold_mode"] = params.keep_threshold_mode
        state["keep_threshold_pct"] = latest_threshold
    if not comparable:
        state["comparable"] = False
        reasons = latest_e2e.get("comparable_reasons")
        if reasons:
            state["comparable_reasons"] = list(reasons)
    # 量具面（刀② (c)/(d)）：带与同窗标记只在实际参与判读时出现——缺席＝旧口径
    # 跑出来的 verdict 与现网逐字段一致（差分纪律：新增字段只在有新事实时出生）
    if noise_band is not None:
        state["noise_band_pct"] = noise_band
    basis = latest_e2e.get("comparison_basis")
    if isinstance(basis, str) and basis:
        state["comparison_basis"] = basis
    if incomparable_streak:
        state["consecutive_incomparable"] = incomparable_streak
    if inputs.corrupt_rounds:
        state["corrupt_rounds"] = list(inputs.corrupt_rounds)

    def finish(action: str, reason: str) -> Verdict:
        return Verdict(
            action=action,
            reason=reason,
            derived_state=state,
            round_directive=round_directive,
            warnings=inputs.warnings,
        )

    # ======================== 停止条件（优先级从高到低） ========================
    # 顺序即优先级，先命中者返回。优先级设计：环境口径 > 目标达成 > 收益枯竭 >
    # 候选枯竭 > 轮数兜底——先看"数字还作不作数"，再看"是否已经成功"，然后才是
    # "是否还值得继续"，最后是硬上限。
    #
    # 序面翻转（刀④）：环境口径关先于达标关——翻转 a9c4915 旧序（目标达成曾排在
    # ①′/①″ 之前）。旧序的依据是"真达标了就该收工，不该因现场劣化反而阻塞"，
    # r40 实锤其不成立：零 keep 轮退化到 latest 时，达标门的输入恰恰可能是当前
    # 不可比轮的读数（刀④ fallback 守卫之前），① 早返回压过 ①″——同一份 verdict
    # 自斥（needs_review 宣布本轮读数不作数，stop_goal_reached 却拿同一读数
    # 收口）。达标收口是对终态的背书：现场失证时收口＝把未验证的挂起 delta 留在
    # 生效态上收工。阻塞不损失真收益——现场理好后 ``tuner retest`` 两侧同窗重测，
    # 真达标会在可比读数上再次成立；先理现场只拦假背书，不拦真达标。

    # ①′ 环境连续不可比：排在达标收口之前（刀④）——现场失证时先阻塞。
    # 不可比的轮对"有没有收益"不提供信息，故不能据它下任何结论；但也不能无限等下去，
    # 否则一个坏现场会让 run 永远跑。处置是**阻塞而非停止**：现场理好后
    # ``tuner retest`` 作废两侧记录重测接着跑，已累积的生效态不丢；停止是不可逆的
    # 收工，而这里的问题不在优化上。
    if incomparable_streak >= params.max_incomparable_rounds:
        state["blocked_reason"] = "BLOCKED_ENV"
        return finish(
            "blocked",
            f"连续 {incomparable_streak} 轮口径不可比"
            f"（上限 {params.max_incomparable_rounds} 轮）：这些轮的数字不能用来判收益，"
            "请理好现场后用 msagent tuner retest 两侧同窗重测——不是优化无效",
        )

    # ①″ 本轮口径不可比（④ 拍板）：待决轮且 directive=needs_review 时转阻塞。
    # 与 ①′ 同向（环境问题阻塞、可 retest），但判据是**本轮**不可比而非连续
    # 累积——上一轮不可比就该停下，不该带着不作数的读数再跑下一轮（旧路径按
    # needs_review_policy 走 keep-continue 或 rollback，两条都是在替不可信读数
    # 做决定）。``tuner retest`` 作废两侧测量记录并路由 BASELINE：重走会重测
    # 同一改动，自愈，无结论损失。排在 ①′ 之后——连续累积的文案更具体，两者
    # 阻塞码相同。
    if round_directive is not None and round_directive["directive"] == "needs_review":
        state["blocked_reason"] = "BLOCKED_ENV"
        return finish(
            "blocked",
            f"round-{latest.round_no} 口径不可比，本轮读数整体不作数"
            "（gain/precision/stability 与 comparable 同源）：请理好现场后用 "
            "msagent tuner retest 两侧同窗重测——回退与继续都建立在不可信的读数上",
        )

    # ① 目标达成：按**生效态累计**收益判（多轮 keep 累积 vs baseline），
    # 不要求单轮达标——单轮通常只贡献部分收益。严格大于，等于不算达成。
    # 文本轮号取收益的真实来源（刀④）：有生效轮报生效轮；零 keep 轮退化到最新轮时
    # 报最新轮——旧文本此时误报 baseline，收益从来不是 baseline 自己的。
    if cumulative_gain is not None and cumulative_gain > params.goal_pct:
        gain_round = effective_round or latest.round_no
        return finish(
            prefix + "stop_goal_reached",
            f"生效态（round-{gain_round}）累计收益 "
            f"{cumulative_gain:+.1f}% > 目标 {params.goal_pct}%",
        )

    # ② 收益枯竭：连续 no_gain_rounds 轮（默认 3）增量 ≤ 阈值。
    # 防的是"还能跑但不值得跑"——继续投入产出比过低。
    if no_gain_count >= params.no_gain_rounds:
        return finish(
            prefix + "stop_no_gain",
            f"连续 {no_gain_count} 轮增量收益 ≤ {latest_threshold}%"
            f"（阈值 {params.no_gain_rounds} 轮）",
        )

    # ③ 候选枯竭：最新轮归因后无可落地候选。
    # 池耗尽入口（10-30 拍板「候选池耗尽＝整体停」）：中途干涸时上一 done 轮的
    # candidates_remaining 是旧池时代的过期数——换候选即换轮，弃选链全落
    # aborted 轮、不进 done，按旧判据会把干涸误判成 continue，空勘白烧无上限。
    # 整体停交外层再起：环境没变时重勘无所获；生效态变了时，done 轮的 keep
    # 本就会在 continue 层重新采集——池干时重勘不产生新信息
    if inputs.exhausted_entry:
        return finish(
            prefix + "stop_exhausted",
            "本轮归因后无可落地候选（候选池耗尽，弃选链干涸）：整体停，"
            "从头再来一轮由外层重新起 run（10-30 拍板）",
        )
    # E2E 入口的判据照旧：本轮自身候选池的剩余数——判据严格等于 0（数组写法
    # 已在 schema 层折算为长度）；字段缺失时 schema 已拦为 blocked——旧实现因
    # 该字段非必填而使本条**永不触发**，循环空转到轮数上限。
    remaining, _ = schema.normalize_candidates_remaining(
        latest.raw.get("candidates_remaining")
    )
    if remaining is not None and remaining == 0:
        return finish(
            prefix + "stop_exhausted", "最新轮归因后无可落地候选（候选池耗尽）"
        )

    # ④ 轮数上限：仅显式配置才生效（缺省不设——11-06 用户直令与 skill 模式
    # 停止条件对齐：skill 线 stop_condition_eval 默认 max_rounds=None 不限制，
    # 判定只认条件不硬编码轮数；编排器同口径，此条只拦「显式配了上限」的 run）。
    # 按**已完成轮数**（done）计，不含 aborted 轮。
    if params.max_rounds is not None and len(done) >= params.max_rounds:
        return finish(
            prefix + "stop_max_rounds",
            f"已完成 {len(done)} 轮 ≥ max_rounds={params.max_rounds}"
            "（可经 e2e_config.yaml 覆盖）",
        )

    # ======================== 继续：下一轮 ========================

    # 待回退但未触发任何停止条件 → 先回退，再继续下一轮
    if rollback_pending:
        return finish(
            "rollback_then_continue",
            f"round-{latest.round_no} 增量 {latest_gain:+.1f}% / 精度 "
            f"{'pass' if latest_e2e.get('precision_pass') else 'FAIL'} → 回退后继续",
        )
    # needs_review 的 keep-continue 分支已删（④ 拍板）：不可比轮在停止条件区
    # （①″）转 BLOCKED_ENV，不再"按 needs_review_policy=keep 保留后继续"——
    # 那会在生效态上留下收益未经证实的改动，还把"数据说不清"静默记成了一次 keep
    cumulative_text = (
        cumulative_gain if cumulative_gain is None else round(cumulative_gain, 1)
    )
    return finish(
        "continue",
        f"round-{latest.round_no} 增量 {latest_gain:+.1f}%（未达停止条件，"
        f"累计 {cumulative_text}%）；剩余候选 {remaining if remaining is not None else '?'}",
    )


def evaluate_from_root(
    root: Path, cli_params: dict | None = None, *, exhausted_entry: bool = False
) -> Verdict:
    """便利函数 = :func:`collect` + :func:`evaluate`，供 CLI 壳子调用。

    入：``root`` 产物根目录、``cli_params`` 同 :func:`collect`、
    ``exhausted_entry`` 池耗尽入口事实（编排器 decide 执行器注入，10-30 拍板；
    人工补跑不传＝判据走产物侧旧语义）。出：:class:`Verdict`。
    """
    return evaluate(collect(root, cli_params, exhausted_entry=exhausted_entry))


# ------------------------------------------------------- objective 快速通道（v7 S2e）


def declared_goal_pct(baseline: dict | None) -> float | None:
    """入：``baseline.json`` 的解析结果（可为 ``None``）。出：run 自己声明的
    目标收益（%）；未声明 → ``None``。

    只认 ``user_goal`` 段的 ``goal_throughput_pct`` / ``throughput_pct`` 两键
    （与 :func:`_resolve_loop_params` 同键序）。CLI 层是人工补跑判定的入口，
    不构成 run 的声明。类型不符（布尔、非数值字符串）按未声明处理——快速
    通道 fail-closed，坏配置的处置归判卷面的 schema 校验，不在此重复报错。
    """
    user_goal = (baseline or {}).get("user_goal") or {}
    if not isinstance(user_goal, dict):
        return None
    value = user_goal.get("goal_throughput_pct")
    if value is None:
        value = user_goal.get("throughput_pct")
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def declared_latency_slo(baseline: dict | None) -> dict[str, float]:
    """入：``baseline.json`` 的解析结果（可为 ``None``）。出：延迟 SLO 上限表
    ``{轴名: 毫秒}``；未声明＝空字典。

    轴名用 brief 与判卷同一套词（``ttft``/``tpot``——见
    ``phases.domain_machine.LATENCY_AXES``），键名用 ``user_goal`` 段的
    ``<轴>_limit_ms``。类型不符/非正数按未声明处理（与
    :func:`declared_goal_pct` 同款 fail-closed；落盘期已有 schema 拦截，
    此处是读侧兜底，不重复报错）。
    """
    user_goal = (baseline or {}).get("user_goal") or {}
    if not isinstance(user_goal, dict):
        return {}
    slo: dict[str, float] = {}
    for axis in ("ttft", "tpot"):
        value = user_goal.get(f"{axis}_limit_ms")
        if value is None or isinstance(value, bool):
            continue
        try:
            limit = float(value)
        except (TypeError, ValueError):
            continue
        if limit > 0:
            slo[axis] = limit
    return slo


def objective_attained(root: Path) -> Verdict | None:
    """objective 快速通道（v7 S2e）：tick 级纯函数判 user_goal 达标。

    入：``root`` run 目录。出：达标时返回判卷同源的 :class:`Verdict`；
    未声明／未达标／现场失证／最新轮待决 → ``None``。

    纪律：

    * **未声明＝零行为差异**——``user_goal`` 无目标键时只读一次
      ``baseline.json`` 即返回，不做轮扫描（现网 run 均未声明，此面 dormant，
      开发计划 S2e 行的门控条款即此）。
    * **判据单源**——达标判定走 DECIDE 判卷同一条 :func:`evaluate`，全部
      fail-closed 前置（最新轮损坏／口径不可比／带内／旧码产出轮）原样生效；
      ``rollback_then_stop_goal_reached`` 不算达标——生效态达标但本轮待回退
      时，回退语义归轮边界路由，快速通道不抢。
    * **待决轮不算数**——``round_directive`` 非 ``None``（最新轮 ``action``
      仍为 null、处置未落账）时不达标：终局落账前等 keep／rollback 处置完成
      是 DECIDE 面 DE-4 已钉的不变式（「账面 keep 而树还挂着未提交改动的
      形态不放进终局」），快速通道同守。副作用是老拓扑内本门的活窗被
      DECIDE 每轮判卷挤压（达标轮在 DECIDE 就地收口）——真机兑现面在
      S4 轴后的 reloop 边界；本阶段交付机制、词表（``target_reached``）与
      测试面。
    """
    baseline, _ = _load_json(root / "baseline" / "baseline.json")
    if declared_goal_pct(baseline) is None:
        return None
    verdict = evaluate_from_root(root)
    if verdict.action != "stop_goal_reached":
        return None
    if verdict.round_directive is not None:
        return None
    return verdict
