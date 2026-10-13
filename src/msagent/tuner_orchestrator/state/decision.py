"""模型级优化循环判定（P0：硬化 + 库化）。

从产物目录推导状态、输出 verdict，收编自
``skills/tuner/tuner-workflow-controller/scripts/tuner_workflow_eval.py``。

**两段式切分**（P1 "迁移可重放"契约的地基）：

* :func:`collect` —— 唯一 IO 入口：扫目录、读 JSON、**按轮号数字排序**、标记损坏轮。
* :func:`evaluate` —— 纯函数：无 IO、同输入必同输出，可离线重算历史判定。

相对旧实现修复三个缺陷：

1. **轮次按数字排序**（旧实现按目录名字符串排序，``round-10`` 排在 ``round-2``
   之前，而默认 ``max_rounds=10``——跑满就会使"最新轮"识别与无进展计数出错）。
2. **最新轮损坏 → blocked**（旧实现静默跳过并拿上一轮数据充当最新结论，
   退出码仍为 0，自动化不会停）。
3. **字段与类型校验**（见 :mod:`msagent.tuner_orchestrator.state.schema`）。

另引入两个开关，**默认关闭，行为与现网逐字段一致**：
``keep_threshold_mode``（fixed | decaying）、``needs_review_policy``（rollback | keep）。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from msagent.tuner_orchestrator.state import schema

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

DEFAULT_MAX_ROUNDS = 10
DEFAULT_GOAL_PCT = 5.0
DEFAULT_NO_GAIN_PCT = 2.0
DEFAULT_NO_GAIN_ROUNDS = 3  # 连续 3 轮无正收益即停止

# 衰减阈值（keep_threshold_mode=decaying 时生效）：round 1→1.0%，2→0.55%，10→0.19%
KEEP_THRESHOLD_FLOOR_PCT = 0.1
KEEP_THRESHOLD_SPAN_PCT = 0.9

KEEP_THRESHOLD_MODES = ("fixed", "decaying")
NEEDS_REVIEW_POLICIES = ("rollback", "keep")


def decaying_keep_threshold_pct(round_no: int) -> float:
    """随轮次衰减的 keep 阈值：优化后期剩下的都是小收益，固定阈值会过早判"无进展"。"""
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
        return str(self.raw.get("status", ""))

    @property
    def action(self) -> Any:
        return self.raw.get("action")

    @property
    def e2e(self) -> dict:
        value = self.raw.get("e2e")
        return value if isinstance(value, dict) else {}


@dataclass(frozen=True)
class LoopParams:
    """循环参数（三层解析后的结果）。"""

    max_rounds: int
    goal_pct: float
    no_gain_pct: float
    no_gain_rounds: int
    keep_threshold_mode: str = "fixed"
    needs_review_policy: str = "rollback"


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
        """与旧实现 stdout 完全一致的 JSON 结构（键顺序亦保持）。"""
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
        return self.action == "blocked"


# ---------------------------------------------------------------- collect（IO）


def _load_json(path: Path) -> tuple[dict | None, str | None]:
    try:
        return json.loads(path.read_text(encoding="utf-8")), None
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"{path}: {exc}"


def collect(root: Path, cli_params: dict | None = None) -> EvalInputs:
    """扫描产物目录，产出冻结的判定输入。

    这是**唯一的 IO 入口**：按轮号数字排序（修复缺陷①）、记录损坏轮与最大轮号
    （供 :func:`evaluate` 判定缺陷②），并对每轮做 schema 校验（缺陷③）。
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
    all_round_nos: list[int] = []

    entries = sorted(root.iterdir(), key=lambda p: p.name) if root.is_dir() else []
    for entry in entries:
        match = ROUND_RE.match(entry.name)
        if not match or not entry.is_dir():
            continue
        round_no = int(match.group(1))
        all_round_nos.append(round_no)
        rel = f"{entry.name}/{entry.name}.json"

        data, load_error = _load_json(entry / f"{entry.name}.json")
        if data is None:
            corrupt.append(round_no)
            schema_errors.append(f"{rel} 不可读：{load_error}")
            continue

        errors, round_warnings = schema.validate_round(
            data, path=rel, round_no=round_no
        )
        warnings.extend(round_warnings)
        if errors:
            corrupt.append(round_no)
            schema_errors.extend(str(err) for err in errors)
            continue

        rounds.append(RoundData(round_no=round_no, raw=data, path=rel))

    # 缺陷①修复：按轮号数字排序，而非目录名字符串
    rounds.sort(key=lambda item: item.round_no)

    return EvalInputs(
        baseline=baseline,
        rounds=tuple(rounds),
        cli_params=cli_params,
        corrupt_rounds=tuple(sorted(corrupt)),
        latest_round_no=max(all_round_nos) if all_round_nos else None,
        schema_errors=tuple(schema_errors),
        warnings=tuple(warnings),
        baseline_missing=baseline_missing,
        root=str(root),
    )


# ------------------------------------------------------------- evaluate（纯函数）


def _resolve_loop_params(inputs: EvalInputs) -> LoopParams:
    """三层解析：CLI 显式 > baseline.json user_goal > 内置默认。"""
    user_goal = (inputs.baseline or {}).get("user_goal") or {}
    if not isinstance(user_goal, dict):
        user_goal = {}
    cli = inputs.cli_params

    def pick(cli_key: str, goal_key: str, default: Any) -> Any:
        if cli.get(cli_key) is not None:
            return cli[cli_key]
        value = user_goal.get(goal_key)
        return value if value is not None else default

    mode = str(pick("keep_threshold_mode", "keep_threshold_mode", "fixed"))
    if mode not in KEEP_THRESHOLD_MODES:
        mode = "fixed"
    policy = str(pick("needs_review_policy", "needs_review_policy", "rollback"))
    if policy not in NEEDS_REVIEW_POLICIES:
        policy = "rollback"

    return LoopParams(
        max_rounds=int(pick("max_rounds", "max_rounds", DEFAULT_MAX_ROUNDS)),
        goal_pct=float(pick("goal_throughput_pct", "throughput_pct", DEFAULT_GOAL_PCT)),
        no_gain_pct=float(pick("no_gain_pct", "no_gain_pct", DEFAULT_NO_GAIN_PCT)),
        no_gain_rounds=int(
            pick("no_gain_rounds", "no_gain_rounds", DEFAULT_NO_GAIN_ROUNDS)
        ),
        keep_threshold_mode=mode,
        needs_review_policy=policy,
    )


def _completed(rounds: tuple[RoundData, ...]) -> list[RoundData]:
    """已完成复测的轮（active；aborted 轮不参与收益判定）。"""
    return [item for item in rounds if item.status == "active"]


def _last_effective(rounds: tuple[RoundData, ...]) -> RoundData | None:
    """当前生效态 = 从最新往前第一个 action=keep 且 status=active 的轮。"""
    for item in reversed(rounds):
        if item.status == "active" and item.action == "keep":
            return item
    return None


def _threshold_for(params: LoopParams, round_no: int) -> float:
    if params.keep_threshold_mode == "decaying":
        return decaying_keep_threshold_pct(round_no)
    return params.no_gain_pct


def _blocked(reason: str, inputs: EvalInputs, **state: Any) -> Verdict:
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
    """纯函数判定：无 IO、同输入必同输出。"""
    # --- 缺陷②修复：最新轮损坏 → blocked（不得拿旧轮数据充当最新结论） ---
    if (
        inputs.latest_round_no is not None
        and inputs.latest_round_no in inputs.corrupt_rounds
    ):
        n = inputs.latest_round_no
        return _blocked(
            f"round-{n}/round-{n}.json 不可读或 schema 不合法（最新轮），请补齐后重判",
            inputs,
            latest_round_no=n,
        )

    if inputs.baseline is None or inputs.baseline_missing:
        return _blocked("baseline/baseline.json 缺失、不可读或 schema 不合法", inputs)

    done = _completed(inputs.rounds)
    if not done:
        return _blocked(
            "无任何已完成复测的轮（round-N.json 缺失或 schema 不合法）", inputs
        )

    params = _resolve_loop_params(inputs)
    latest = done[-1]
    eff = _last_effective(inputs.rounds)
    effective_round = eff.round_no if eff else 0
    effective_commit = (eff.raw if eff else {}).get(
        "effective_commit"
    ) or inputs.baseline.get("base_commit")
    cumulative_gain = (eff or latest).e2e.get("gain_vs_baseline_pct")

    # 无进展计数：从最新往前数连续增量 ≤ 阈值的已完成轮（回退轮也计入）
    no_gain_count = 0
    for item in reversed(done):
        if item.e2e.get("gain_vs_last_effective_pct", 0) <= _threshold_for(
            params, item.round_no
        ):
            no_gain_count += 1
        else:
            break

    latest_e2e = latest.e2e
    latest_threshold = _threshold_for(params, latest.round_no)
    latest_gain = latest_e2e.get("gain_vs_last_effective_pct", 0)
    comparable = latest_e2e.get("comparable", True)

    # --- 三值判定：rollback / needs_review / keep ---
    # 回退条件沿用现网口径：**增量 < 0 即回退**（不引入噪声带，口径变更需另行评审）
    need_rollback = (
        latest_gain < 0
        or not latest_e2e.get("precision_pass", False)
        or not latest_e2e.get("service_stable", False)
    )
    # fail-closed：不可比一律不计入收益（不受 needs_review_policy 影响）
    needs_review = not comparable

    round_directive: dict | None = None
    if latest.action is None:
        if need_rollback:
            directive = "rollback"
            note = "回退到上一生效态（非 baseline）；round-N 产物保留，action 字段回填后重跑判定"
        elif needs_review:
            directive = (
                "rollback" if params.needs_review_policy == "rollback" else "keep"
            )
            note = (
                "口径不可比（comparable=false）：不计入收益，生效态不变；"
                f"按 needs_review_policy={params.needs_review_policy} 处置"
            )
        else:
            directive = "keep"
            note = "改动保留并作为下一轮的生效态"
        round_directive = {
            "directive": directive,
            "rollback_to": effective_commit if directive == "rollback" else None,
            "note": note,
        }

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
    if params.keep_threshold_mode != "fixed":
        state["keep_threshold_mode"] = params.keep_threshold_mode
        state["keep_threshold_pct"] = latest_threshold
    if not comparable:
        state["comparable"] = False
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

    # --- 停止条件（优先级从高到低） ---
    if cumulative_gain is not None and cumulative_gain > params.goal_pct:
        return finish(
            prefix + "stop_goal_reached",
            f"生效态（round-{effective_round or 'baseline'}）累计收益 "
            f"{cumulative_gain:+.1f}% > 目标 {params.goal_pct}%",
        )

    if no_gain_count >= params.no_gain_rounds:
        return finish(
            prefix + "stop_no_gain",
            f"连续 {no_gain_count} 轮增量收益 ≤ {latest_threshold}%"
            f"（阈值 {params.no_gain_rounds} 轮）",
        )

    remaining, _ = schema.normalize_candidates_remaining(
        latest.raw.get("candidates_remaining")
    )
    if remaining is not None and remaining == 0:
        return finish(
            prefix + "stop_exhausted", "最新轮归因后无可落地候选（候选池耗尽）"
        )

    if len(done) >= params.max_rounds:
        return finish(
            prefix + "stop_max_rounds",
            f"已完成 {len(done)} 轮 ≥ max_rounds={params.max_rounds}"
            "（可经 e2e_config.yaml 覆盖）",
        )

    # --- 继续 ---
    if rollback_pending:
        return finish(
            "rollback_then_continue",
            f"round-{latest.round_no} 增量 {latest_gain:+.1f}% / 精度 "
            f"{'pass' if latest_e2e.get('precision_pass') else 'FAIL'} → 回退后继续",
        )
    if (
        round_directive is not None
        and round_directive["directive"] == "keep"
        and needs_review
    ):
        return finish(
            "continue",
            f"round-{latest.round_no} 口径不可比，不计收益；"
            f"按 needs_review_policy=keep 保留后继续",
        )
    cumulative_text = (
        cumulative_gain if cumulative_gain is None else round(cumulative_gain, 1)
    )
    return finish(
        "continue",
        f"round-{latest.round_no} 增量 {latest_gain:+.1f}%（未达停止条件，"
        f"累计 {cumulative_text}%）；剩余候选 {remaining if remaining is not None else '?'}",
    )


def evaluate_from_root(root: Path, cli_params: dict | None = None) -> Verdict:
    """便利函数 = :func:`collect` + :func:`evaluate`，供 CLI 壳子调用。"""
    return evaluate(collect(root, cli_params))
