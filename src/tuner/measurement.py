"""基线/终测测量契约（SDD §4 数据契约 / §5 接口，v1）。

纯函数 + 只读 IO：路径布局、轮件读取与计数、性能/精度统计、会话归一化、
终测差值判定。规划器与执行器共用本模块，保证「盘上有多少合法轮件」「统计
读哪批轮件」只有一处口径。

纪律：

- 不做任务派发、不写控制态、不吞异常；坏件由 :func:`read_rounds` 跳过并
  留痕（``skipped``），由统计入口统一报具名错误。
- 性能统计复用 ``benchmark`` 的 IQR/MAD 内件，不允许复制第二份公式。
- 会话戳单写 ``service_session{"id"}``（D3）；旧产物 ``serving_session``
  加法接受，仅用于读旧轮件。
- 精度剔除规则只对基线 n=3 有语义（D2/D6）；终测不剔除、允许 n=1。
"""

from __future__ import annotations

import json
import logging
import math
import re
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Sequence

from tuner.executors.benchmark import _latency_summary, _robust_band

__all__ = [
    "ACCURACY",
    "BASELINE",
    "DEFAULT_ACCURACY_DRIFT_PP",
    "DEFAULT_ACCURACY_OUTLIER_PCT",
    "DEFAULT_ACCURACY_OUTLIER_SPREAD_RATIO",
    "DEFAULT_ACCURACY_ROUNDS",
    "DEFAULT_NOISE_BAND_LIMIT_PCT",
    "DEFAULT_PERF_ROUNDS",
    "DEFAULT_WARMUP_ROUNDS",
    "FINAL",
    "MEASURED",
    "PERF",
    "WARMUP",
    "AccuracyStats",
    "Drift",
    "MeasurementError",
    "PerfStats",
    "Round",
    "RoundSet",
    "RoundSpec",
    "Skipped",
    "accuracy_stats",
    "count_rounds",
    "drift",
    "final_closed",
    "paths",
    "perf_stats",
    "read_rounds",
    "round_plan",
    "round_roles",
    "session_of",
    "sources_match",
]

# 测量范围的两种出口：初始化基线与优化后终测共用同一套实现。
BASELINE = "baseline"
FINAL = "final_bench"
SCOPES = (BASELINE, FINAL)

# 轮件种类：性能轮 / 精度轮。
PERF = "perf"
ACCURACY = "accuracy"
KINDS = (PERF, ACCURACY)

# 轮件角色：预热轮不进统计；计量轮进统计（当前规则预热轮数为 0，保留角色词表兼容旧轮件/测试）。
WARMUP = "warmup"
MEASURED = "measured"
ROLES = (WARMUP, MEASURED)

_ROUND_FILE = re.compile(r"r(\d+)\.json")

# 测量计划的缺省值（单源）：规划器、统计步骤与配置校验都从这里取，避免
# 「规划器认为 3 轮、统计认为 2 轮」的双口径。
DEFAULT_PERF_ROUNDS = 3
# 轮内已有 AISBench 请求级预热（num_warmups），轮级不再单独烧一轮预热。
DEFAULT_WARMUP_ROUNDS = 0
DEFAULT_ACCURACY_ROUNDS = 3
DEFAULT_NOISE_BAND_LIMIT_PCT = 5.0
DEFAULT_ACCURACY_OUTLIER_PCT = 5.0
DEFAULT_ACCURACY_OUTLIER_SPREAD_RATIO = 4.0
DEFAULT_ACCURACY_DRIFT_PP = 2.0


class MeasurementError(Exception):
    """轮件不满足统计契约（轮数/会话/口径/有效性/剔除边界）。

    统计入口把它转成 ``ERROR_CONTRACT`` + ``human_required`` 的任务失败：
    判定类失败不重试，文案必须带实测数值。
    """


@dataclass(frozen=True)
class Round:
    """一份合法轮件。``path`` 是相对 run 根的 posix 路径（聚合件 ``sources`` 用）。"""

    number: int
    role: str
    path: str
    data: dict[str, Any]


@dataclass(frozen=True)
class Skipped:
    """一份被跳过的轮件：路径 + 原因（坏件不抛异常，计数不认它）。"""

    path: str
    reason: str


@dataclass(frozen=True)
class RoundSet:
    """某一范围、某一种类的合法轮件集合（按轮号升序）＋跳过留痕。

    形态上按只读序列对待（``len``/迭代/下标），统计入口直接消费。
    """

    scope: str
    kind: str
    records: tuple[Round, ...] = ()
    skipped: tuple[Skipped, ...] = ()

    def __iter__(self) -> Iterator[Round]:
        return iter(self.records)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index):  # noqa: ANN001 —— 序列协议
        return self.records[index]

    @property
    def numbers(self) -> list[int]:
        return [record.number for record in self.records]


@dataclass(frozen=True)
class RoundSpec:
    """一轮的派单规格：轮号、角色、进度展示标签。"""

    number: int
    role: str
    label: str


@dataclass(frozen=True)
class PerfStats:
    """性能聚合件内容（统计步骤据此落盘 ``perf_summary.json``）。"""

    throughput_median: float
    throughput_rounds: list[float] = field(default_factory=list)
    rounds: int = 0
    spread_pct: float | None = None
    noise_band_pct: float | None = None
    iqr_pct: float | None = None
    mad_pct: float | None = None
    noise_band_limit_pct: float | None = None
    baseline_valid: bool = True
    warmup_dropped: dict[str, Any] | None = None
    outlier_rounds: list[dict[str, Any]] = field(default_factory=list)
    latency: dict[str, Any] = field(default_factory=dict)
    service_session: str | None = None
    metric_stage: str | None = None
    sources: list[str] = field(default_factory=list)
    evidence_refs: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class AccuracyStats:
    """精度聚合件内容（统计步骤据此落盘 ``e2e/accuracy/gpqa.json``）。"""

    accuracy_pct: float
    round_values: list[float] = field(default_factory=list)
    rounds: int = 0
    spread_pct: float | None = None
    dropped_rounds: list[dict[str, Any]] = field(default_factory=list)
    outlier_rule: dict[str, Any] = field(default_factory=dict)
    dataset: str | None = None
    num_samples: int | None = None
    max_out_len: int | None = None
    service_session: str | None = None
    relaunched: bool = False
    sources: list[str] = field(default_factory=list)
    evidence_refs: list[str] = field(default_factory=list)
    truncation_ratio: float | None = None
    truncation_warning: str | None = None


@dataclass(frozen=True)
class Drift:
    """终测精度相对基线的差值（单位：绝对百分点）。"""

    delta_pp: float
    abs_pp: float
    within_threshold: bool


def _check_scope_kind(scope: str, kind: str) -> None:
    if scope not in SCOPES:
        raise ValueError(f"未知的测量范围：{scope!r}（只接受 {'/'.join(SCOPES)}）")
    if kind not in KINDS:
        raise ValueError(f"未知的轮件种类：{kind!r}（只接受 {'/'.join(KINDS)}）")


def paths(run_dir: Path | str, scope: str, kind: str, round_no: int | None = None) -> Path:
    """出：轮件（``round_no`` 给出）或聚合件的绝对路径。

    路径布局见 SDD §4.1：``<scope>/e2e/perf/r<k>.json``、``<scope>/e2e/perf_summary.json``、
    ``<scope>/e2e/accuracy/r<k>.json``、``<scope>/e2e/accuracy/gpqa.json``。
    """
    _check_scope_kind(scope, kind)
    base = Path(run_dir) / scope / "e2e"
    if kind == PERF:
        return base / "perf_summary.json" if round_no is None else base / "perf" / f"r{int(round_no)}.json"
    return base / "accuracy" / "gpqa.json" if round_no is None else base / "accuracy" / f"r{int(round_no)}.json"


def _is_number(value: Any) -> bool:
    try:
        return type(value) in {int, float} and math.isfinite(value)
    except OverflowError:
        return False


def _round_problem(data: Any, number: int, kind: str) -> str:
    """出：轮件不合法的一句话原因；合法时为空串。"""
    if not isinstance(data, dict):
        return "不是 JSON 对象"
    if data.get("round") != number:
        return f"轮号与文件名不一致（round={data.get('round')!r}，文件名 r{number}.json）"
    role = data.get("role")
    if role not in ROLES:
        return f"角色非法（role={role!r}）"
    if kind == PERF:
        value = data.get("output_throughput")
        if not _is_number(value):
            return "缺少数值型 output_throughput"
        if value <= 0:
            return f"output_throughput 非正（{value!r}）"
        if data.get("metric_stage") not in ("stable", "total"):
            return f"metric_stage 非法（{data.get('metric_stage')!r}）"
        return ""
    if not isinstance(data.get("dataset"), str) or not data["dataset"]:
        return "缺少必需键 dataset"
    value = data.get("accuracy_pct")
    if not _is_number(value) or not 0.0 <= value <= 100.0:
        return f"accuracy_pct 非法（{value!r}）"
    samples = data.get("num_samples")
    if type(samples) is not int or samples <= 0:
        return f"num_samples 非法（{samples!r}）"
    max_out_len = data.get("max_out_len")
    if type(max_out_len) is not int or max_out_len <= 0:
        return f"max_out_len 非法（{max_out_len!r}）"
    return ""


def read_rounds(run_dir: Path | str, scope: str, kind: str, *, protocol: str) -> RoundSet:
    """读某一范围/种类的合法轮件，按轮号升序；坏件跳过并留痕。

    合法＝可读 JSON、轮号与文件名一致、角色合法、必需键齐备、协议标记等于
    ``protocol``。计数阶段不因坏件抛异常，损坏由统计入口报具名错误。
    """
    base = Path(run_dir)
    folder = paths(base, scope, kind, 1).parent
    entries: list[tuple[int, Path]] = []
    if folder.is_dir():
        for path in folder.glob("*.json"):
            match = _ROUND_FILE.fullmatch(path.name)
            if match:
                entries.append((int(match.group(1)), path))
    entries.sort()

    records: list[Round] = []
    skipped: list[Skipped] = []
    for number, path in entries:
        rel = path.relative_to(base).as_posix()
        try:
            data = json.loads(path.read_bytes())
        except (OSError, ValueError) as exc:
            skipped.append(Skipped(rel, f"不可读：{exc}"))
            continue
        problem = _round_problem(data, number, kind)
        if problem:
            skipped.append(Skipped(rel, problem))
            continue
        if data.get("baseline_protocol") != protocol:
            skipped.append(Skipped(
                rel, f"协议标记不匹配（{data.get('baseline_protocol')!r} != {protocol!r}）"))
            continue
        records.append(Round(number=number, role=data["role"], path=rel, data=data))
    return RoundSet(scope=scope, kind=kind, records=tuple(records), skipped=tuple(skipped))


def count_rounds(run_dir: Path | str, scope: str, kind: str, *, protocol: str) -> int:
    """出：合法轮件数（规划器派下一轮的唯一依据）。"""
    return len(read_rounds(run_dir, scope, kind, protocol=protocol))


def session_of(data: dict[str, Any]) -> str:
    """出：轮件/聚合件里的服务会话身份字符串（只比 id，D3）。

    优先 ``service_session.id``；旧产物 ``serving_session`` 加法接受。
    缺戳或形态不识别时抛 :class:`MeasurementError`——不静默降级为「量不到」。
    """
    if not isinstance(data, dict):
        raise MeasurementError("轮件不是 JSON 对象，读不到服务会话戳")
    stamp = data.get("service_session")
    if stamp is not None:
        ident = stamp.get("id") if isinstance(stamp, dict) else None
        if isinstance(ident, str) and ident:
            return ident
        logging.getLogger(__name__).warning("服务会话戳格式异常，尝试读取旧版 serving_session")
    legacy = data.get("serving_session")
    if isinstance(legacy, dict):
        ident = legacy.get("deployment_session_id")
        if isinstance(ident, str) and ident:
            return ident
        pid, started_at = legacy.get("pid"), legacy.get("started_at")
        if pid is not None and started_at is not None:
            return f"{pid}@{started_at}"
    raise MeasurementError("缺少可识别的服务会话戳（service_session/serving_session）")


def round_roles(warmup_rounds: int, perf_rounds: int) -> list[RoundSpec]:
    """出：性能轮派单规格（预热轮为 0 时计量从 r1 开始；兼容显式预热轮数）。"""
    specs = [RoundSpec(number=index, role=WARMUP, label="预热")
             for index in range(1, int(warmup_rounds) + 1)]
    specs += [RoundSpec(number=int(warmup_rounds) + index, role=MEASURED, label=f"计量{index}")
              for index in range(1, int(perf_rounds) + 1)]
    return specs


def _evidence_refs(records: Sequence[Round]) -> list[str]:
    refs: list[str] = []
    for record in records:
        value = record.data.get("evidence_refs")
        if not isinstance(value, list):
            continue
        for ref in value:
            if isinstance(ref, str) and ref and ref not in refs:
                refs.append(ref)
    return refs


def _require_contiguous(rounds: Sequence[Round], label: str, expectation: str) -> None:
    numbers = [record.number for record in rounds]
    missing = [number for number in range(1, numbers[-1] + 1) if number not in numbers]
    if missing:
        detail = "、".join(f"r{number}" for number in missing)
        raise MeasurementError(
            f"{label}轮件不连续：缺轮 {detail}（现有轮号={numbers}，期望 {expectation}）")


def perf_stats(
    records: Sequence[Round],
    *,
    warmup_rounds: int,
    perf_rounds: int,
    limit_pct: float,
) -> PerfStats:
    """入：合法性能轮件（含预热轮）。出：性能统计（中位数、实测带、有效性门）。

    统计轮＝去掉前 ``warmup_rounds`` 轮；中位数、``band=max(IQR%,MAD%)``、
    1.5×IQR 栅外只注记。超过上限时标记 baseline_valid=False，
    由汇总执行器区分基线和终测。无法计算时抛 :class:`MeasurementError`。
    """
    rounds = list(records)
    total = int(warmup_rounds) + int(perf_rounds)
    expectation = (f"计量{int(perf_rounds)}" if int(warmup_rounds) == 0
                   else f"预热{int(warmup_rounds)} + 计量{int(perf_rounds)}")
    if not rounds:
        raise MeasurementError(f"性能统计缺少轮件：期望 {total} 轮（{expectation}），实际 0 轮")
    _require_contiguous(rounds, "性能", expectation)
    if len(rounds) != total:
        raise MeasurementError(
            f"性能轮数不符：期望 {total} 轮（{expectation}），实际 {len(rounds)} 轮"
            f"（轮号={[record.number for record in rounds]}）")

    warmup = [record for record in rounds if record.role == WARMUP]
    measured = [record for record in rounds if record.role == MEASURED]
    if [record.number for record in warmup] != list(range(1, int(warmup_rounds) + 1)):
        raise MeasurementError(
            f"预热轮位置不符：预热应占 r1..r{int(warmup_rounds)}，"
            f"实际预热轮号={[record.number for record in warmup]}")

    values: list[float] = []
    for record in measured:
        value = record.data.get("output_throughput")
        if not _is_number(value) or value <= 0:
            raise MeasurementError(f"性能轮 r{record.number} 的 output_throughput 非法（{value!r}）")
        values.append(float(value))

    stages = {(record.number, record.data.get("metric_stage")) for record in measured}
    if len({stage for _, stage in stages}) != 1:
        detail = "、".join(f"r{number}={stage!r}" for number, stage in sorted(stages))
        raise MeasurementError(f"性能统计口径不一致：metric_stage 混用（{detail}）")

    sessions: list[tuple[int, str]] = []
    for record in measured:
        try:
            ident = session_of(record.data)
        except MeasurementError as exc:
            raise MeasurementError(f"性能轮 r{record.number} {exc}") from None
        sessions.append((record.number, ident))
    if len({ident for _, ident in sessions}) != 1:
        detail = "、".join(f"r{number}={ident}" for number, ident in sessions)
        raise MeasurementError(
            f"性能统计的服务会话不一致：{detail}——计量轮中途换服，"
            "中位数会混入两次启动的读数")

    items = [{"round": record.number, "throughput": value, "data": record.data}
             for record, value in zip(measured, values)]
    center = float(statistics.median(values))
    spread_pct = round((max(values) - min(values)) / center * 100.0, 2) if center else None
    band, iqr_pct, mad_pct, outlier_rounds = _robust_band(items, center)
    if band is None:
        raise MeasurementError(
            f"性能噪声带无法计算：中位={center:g}，轮号={[record.number for record in measured]}")
    if band > limit_pct:
        detail = "、".join(f"r{record.number}={value:g}" for record, value in zip(measured, values))
        logging.getLogger(__name__).warning(
            "性能噪声带超出上限：band=%s%% > 阈值 %s%%（%s），保留读数并标记无效",
            band, limit_pct, detail)
    latency, _ = _latency_summary(items)

    warmup_dropped = None
    if warmup:
        warmup_dropped = {"round": warmup[0].number,
                          "throughput": float(warmup[0].data.get("output_throughput")),
                          "source": warmup[0].path}
    return PerfStats(
        throughput_median=center,
        throughput_rounds=values,
        rounds=len(values),
        spread_pct=spread_pct,
        noise_band_pct=band,
        iqr_pct=iqr_pct,
        mad_pct=mad_pct,
        noise_band_limit_pct=limit_pct,
        baseline_valid=band <= limit_pct,
        warmup_dropped=warmup_dropped,
        outlier_rounds=outlier_rounds,
        latency=latency,
        service_session=sessions[0][1],
        metric_stage=next(iter({stage for _, stage in stages})),
        sources=[record.path for record in measured],
        evidence_refs=_evidence_refs(rounds),
    )


def _common_field(rounds: Sequence[Round], key: str, label: str) -> Any:
    pairs = [(record.number, record.data.get(key)) for record in rounds]
    first = pairs[0][1]
    if any(value != first for _, value in pairs):
        detail = "、".join(f"r{number}={value!r}" for number, value in pairs)
        raise MeasurementError(f"精度统计的{label}不一致：{detail}——各轮必须是同一冻结配方")
    return first


def accuracy_stats(
    records: Sequence[Round],
    *,
    trim: bool,
    outlier_pct: float,
    spread_ratio: float,
) -> AccuracyStats:
    """入：合法精度轮件。出：精度统计（基线去极值均值 / 终测直接均值）。

    ``trim=True``（基线）只接受 3 轮：剔除至多 1 轮（相对偏移 ≥ ``outlier_pct``
    且绝对差 ≥ ``spread_ratio`` × 其余两轮极差），两轮同时满足或剔后 <2 轮即错。
    ``trim=False``（终测）接受 1 或 3 轮，不剔除。
    """
    rounds = list(records)
    allowed = (3,) if trim else (1, 3)
    label = "基线去极值均值" if trim else "终测"
    allowed_text = "/".join(str(value) for value in allowed)
    if not rounds:
        raise MeasurementError(f"精度统计缺少轮件：期望 {allowed_text} 轮（{label}），实际 0 轮")
    _require_contiguous(rounds, "精度", f"{allowed_text} 轮（{label}）")
    if len(rounds) not in allowed:
        raise MeasurementError(
            f"精度轮数不符：期望 {allowed_text} 轮（{label}），实际 {len(rounds)} 轮"
            f"（轮号={[record.number for record in rounds]}）")
    stray = [record.number for record in rounds if record.role != MEASURED]
    if stray:
        raise MeasurementError(f"精度轮不允许预热角色：轮号={stray}")

    values: list[float] = []
    for record in rounds:
        value = record.data.get("accuracy_pct")
        if not _is_number(value) or not 0.0 <= value <= 100.0:
            raise MeasurementError(f"精度轮 r{record.number} 的 accuracy_pct 非法（{value!r}）")
        values.append(float(value))
    dataset = _common_field(rounds, "dataset", "数据集")
    samples = _common_field(rounds, "num_samples", "样本数")
    try:
        max_out_len = _common_field(rounds, "max_out_len", "max_out_len")
    except MeasurementError as exc:
        logging.getLogger(__name__).warning("%s，保留实测精度供参考", exc)
        max_out_len = None

    sessions: list[tuple[int, str]] = []
    for record in rounds:
        try:
            ident = session_of(record.data)
        except MeasurementError as exc:
            raise MeasurementError(f"精度轮 r{record.number} {exc}") from None
        sessions.append((record.number, ident))
    if len({ident for _, ident in sessions}) != 1:
        detail = "、".join(f"r{number}={ident}" for number, ident in sessions)
        raise MeasurementError(
            f"精度统计的服务会话不一致：{detail}——精度批次内换服，各轮读数不再可比")

    dropped: list[dict[str, Any]] = []
    rule: dict[str, Any] = {}
    kept = values
    if trim:
        center = float(statistics.median(values))
        if center <= 0:
            logging.getLogger(__name__).warning("精度中位数为零，保留全部实测轮：%s", values)
        qualified: list[int] = []
        for index, record in enumerate(rounds):
            others = [value for position, value in enumerate(values) if position != index]
            other_range = max(others) - min(others)
            gap = abs(values[index] - center)
            if center > 0 and gap * 100.0 >= outlier_pct * center and gap >= spread_ratio * other_range:
                qualified.append(index)
                dropped.append({"round": record.number, "value": values[index],
                                "rel_pct": round(gap / center * 100.0, 2),
                                "gap": round(gap, 2),
                                "other_range": round(other_range, 2)})
        if len(qualified) > 1:
            detail = "、".join(
                f"r{item['round']}={item['value']:g}（rel={item['rel_pct']}%，"
                f"差={item['gap']}，其余极差={item['other_range']}）" for item in dropped)
            logging.getLogger(__name__).warning("无法确定单一精度离群点，保留全部实测轮：%s", detail)
            qualified.clear()
            dropped.clear()
        kept = [value for index, value in enumerate(values) if index not in qualified]
        rule = {"outlier_pct": outlier_pct, "spread_ratio": spread_ratio, "center": round(center, 2)}

    ratios: list[float] = []
    warnings: list[str] = []
    for record in rounds:
        ratio = record.data.get("truncation_ratio")
        ratios.append(float(ratio) if _is_number(ratio) else 0.0)
        warning = record.data.get("truncation_warning")
        if isinstance(warning, str) and warning and warning not in warnings:
            warnings.append(warning)

    return AccuracyStats(
        accuracy_pct=round(statistics.fmean(kept), 2),
        round_values=values,
        rounds=len(values),
        spread_pct=round(max(values) - min(values), 2),
        dropped_rounds=dropped,
        outlier_rule=rule,
        dataset=dataset,
        num_samples=samples,
        max_out_len=max_out_len,
        service_session=sessions[0][1],
        relaunched=any(record.data.get("relaunched") is True for record in rounds),
        sources=[record.path for record in rounds],
        evidence_refs=_evidence_refs(rounds),
        truncation_ratio=max(ratios) if ratios else None,
        truncation_warning="；".join(warnings) or None,
    )


def drift(final_value: float, baseline_value: float, *, threshold_pp: float) -> Drift:
    """出：终测精度与基线的绝对百分点差值及是否闭环（``|Δ| <= threshold_pp``）。"""
    delta = float(final_value) - float(baseline_value)
    return Drift(delta_pp=round(delta, 2), abs_pp=round(abs(delta), 2),
                 within_threshold=abs(delta) <= float(threshold_pp))


def sources_match(run_dir: Path | str, scope: str, kind: str, *, protocol: str) -> bool:
    """出：聚合件在场且其 ``sources`` 与当前合法轮件路径集合一致（D7 重算判据）。"""
    base = Path(run_dir)
    aggregate = paths(base, scope, kind)
    try:
        document = json.loads(aggregate.read_bytes())
    except (OSError, ValueError):
        return False
    if not isinstance(document, dict):
        return False
    sources = document.get("sources")
    if not isinstance(sources, list) or not all(isinstance(item, str) for item in sources):
        return False
    expected = [record.path for record in
                read_rounds(base, scope, kind, protocol=protocol) if record.role == MEASURED]
    return sources == expected


def final_closed(run_dir: Path | str, *, threshold_pp: float) -> bool | None:
    """出：终测首轮精度是否已与基线闭环；轮件或基线参照缺失时为 None。

    纯读盘：``final_bench/e2e/accuracy/r1.json`` 的首轮值与
    ``baseline/baseline.json`` 的 ``gpqa.accuracy_pct`` 比绝对百分点。参照
    参照缺失时继续计划余下轮次，统计时仅记录实测值。
    """
    root = Path(run_dir)
    try:
        first = json.loads(paths(root, FINAL, ACCURACY, 1).read_bytes())
    except (OSError, ValueError):
        first = None
    value = first.get("accuracy_pct") if isinstance(first, dict) else None
    if not _is_number(value):
        return None
    try:
        baseline = json.loads((root / BASELINE / "baseline.json").read_bytes())
    except (OSError, ValueError):
        baseline = None
    gpqa = baseline.get("gpqa") if isinstance(baseline, dict) else None
    reference = gpqa.get("accuracy_pct") if isinstance(gpqa, dict) else None
    if not _is_number(reference):
        return None
    return drift(value, reference, threshold_pp=threshold_pp).within_threshold


def plan_number(params: dict, key: str, default: int | float) -> int | float:
    """Read a measurement setting consistently during planning and aggregation."""
    raw = params.get(key)
    if raw is None:
        return default
    try:
        value = type(default)(raw)
        if math.isfinite(value) and (value > 0 if key == "perf_rounds" else value >= 0):
            return value
    except (ValueError, TypeError, OverflowError):
        pass
    logging.getLogger(__name__).warning("测量参数 %s 无法使用，沿用默认值 %s", key, default)
    return default


def round_plan(resolved: dict[str, Any]) -> dict[str, Any]:
    """出：本 run 的测量计划参数（规划器与统计步骤共用同一份）。

    可配三项（用户显式写进 ``resolved.aisbench_args`` 时生效；缺省以本模块常量为
    唯一来源）：``perf_rounds``、``noise_band_limit_pct``、
    ``accuracy_drift_threshold_pp``。
    其余四项是**规则本身**，固化为常量、不接受配置：
    ``perf_warmup_rounds``（当前固定 0：轮内已有请求级预热，不再单烧轮级预热）、
    ``accuracy_rounds``（剔除规则需要 n=3）、
    ``accuracy_outlier_pct`` / ``accuracy_outlier_spread_ratio``（剔除定义）。
    """
    section = (resolved or {}).get("aisbench_args")
    if not isinstance(section, dict):
        section = {}

    return {
        "perf_rounds": plan_number(section, "perf_rounds", DEFAULT_PERF_ROUNDS),
        "noise_band_limit_pct": plan_number(section, "noise_band_limit_pct", DEFAULT_NOISE_BAND_LIMIT_PCT),
        "accuracy_drift_threshold_pp": plan_number(section, "accuracy_drift_threshold_pp", DEFAULT_ACCURACY_DRIFT_PP),
        # 以下为规则常量：改规划器与统计会同时看到，但配置层不开口子
        "perf_warmup_rounds": DEFAULT_WARMUP_ROUNDS,
        "accuracy_rounds": DEFAULT_ACCURACY_ROUNDS,
        "accuracy_outlier_pct": DEFAULT_ACCURACY_OUTLIER_PCT,
        "accuracy_outlier_spread_ratio": DEFAULT_ACCURACY_OUTLIER_SPREAD_RATIO,
    }
