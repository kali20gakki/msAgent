"""产物文件的字段与类型校验。

覆盖判定逻辑消费的两类产物：``baseline.json``（基线摘要）与
``round-N.json``（轮次摘要）。域/kernel agent 的回账件走
``domains/``（``handoff.py``／``result.py``／``verify.py``），不在本件。

**校验原则**：数据不合法时返回字段级错误（哪个文件、哪个字段、期望什么），由调用方
转为 blocked 结论；不替缺失的字段推测默认值。真机三个缺陷均源于此——
``candidates_remaining`` 未列入必填导致"候选耗尽"判定永不触发、``service_stable``
缺失时被默认为"服务正常"、数值字段写成字符串时比较操作抛异常使脚本崩溃。

**容差**：``candidates_remaining`` 写成数组是存量 run 已有的写法，按长度折算并给出
告警，不直接判为非法——避免校验收紧后拦住既有可用产物。
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "ROUND_ACTION_VALUES",
    "ROUND_STATUS_VALUES",
    "FieldError",
    "validate_baseline",
    "validate_round",
]

# 数值类型：bool 是 int 的子类，必须显式排除，否则 True 会被当成 1 通过校验
_NUMBER = (int, float)

ROUND_STATUS_VALUES = ("active", "aborted")
ROUND_ACTION_VALUES = ("keep", "rollback", "needs_review")


class FieldError:
    """单个字段的校验错误（可读消息 + 结构化定位）。"""

    __slots__ = ("field", "message", "path")

    def __init__(self, path: str, field: str, message: str) -> None:
        self.path = path
        self.field = field
        self.message = message

    def __str__(self) -> str:
        return f"{self.path}: 字段 {self.field} {self.message}"

    def __repr__(self) -> str:  # pragma: no cover - 调试用
        return f"FieldError({self.path!r}, {self.field!r}, {self.message!r})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, FieldError):
            return NotImplemented
        return (self.path, self.field, self.message) == (
            other.path,
            other.field,
            other.message,
        )

    def as_dict(self) -> dict[str, str]:
        """出：``{path, field, message}``——供 verdict 的 schema_errors 落盘。"""
        return {"path": self.path, "field": self.field, "message": self.message}


def _is_number(value: Any) -> bool:
    return isinstance(value, _NUMBER) and not isinstance(value, bool)


def _check_number(
    container: dict, key: str, *, path: str, prefix: str, errors: list[FieldError]
) -> None:
    """数值字段：必须存在且为 int/float（排除 bool）。"""
    if key not in container:
        errors.append(FieldError(path, f"{prefix}{key}", "缺失（必填）"))
        return
    value = container[key]
    if not _is_number(value):
        errors.append(
            FieldError(
                path,
                f"{prefix}{key}",
                f"类型应为数值，实际为 {type(value).__name__}（值 {value!r}）",
            )
        )


def _check_bool(
    container: dict, key: str, *, path: str, prefix: str, errors: list[FieldError]
) -> None:
    """布尔字段：必须显式给出——缺失不得默认为"正常"。"""
    if key not in container:
        errors.append(
            FieldError(path, f"{prefix}{key}", "缺失（必填，不得依赖默认值）")
        )
        return
    if not isinstance(container[key], bool):
        errors.append(
            FieldError(
                path,
                f"{prefix}{key}",
                f"类型应为布尔，实际为 {type(container[key]).__name__}",
            )
        )


def normalize_candidates_remaining(value: Any) -> tuple[int | None, str | None]:
    """归一化 ``candidates_remaining``。

    入：``value`` 原始字段值（期望整数，容忍数组）。
    出：``(整数值, 告警消息)``——整数直接用；数组按长度折算并给告警；
    字符串与 bool 返回 ``(None, None)`` 交由调用方判为类型错。
    SKILL.md 要求写整数，容差是为兼容现网已有产物。
    """
    if isinstance(value, bool):
        return None, None
    if isinstance(value, int):
        return value, None
    if isinstance(value, (list, tuple)):
        return len(value), (
            f"candidates_remaining 写成了 {type(value).__name__}（长度 {len(value)}），"
            "SKILL.md 要求整数；已按长度折算"
        )
    return None, None


def validate_baseline(data: Any, *, path: str) -> list[FieldError]:
    """校验 ``baseline/baseline.json``。

    入：``data`` 解析后的 JSON 对象、``path`` 相对路径（仅用于错误消息定位）。
    出：字段错误列表（空列表表示合法）。
    """
    errors: list[FieldError] = []
    if not isinstance(data, dict):
        return [
            FieldError(path, "<root>", f"应为 JSON 对象，实际为 {type(data).__name__}")
        ]

    _check_number(data, "throughput_median", path=path, prefix="", errors=errors)

    if "bench_lock" not in data:
        errors.append(FieldError(path, "bench_lock", "缺失（必填，口径锁定）"))
    elif not isinstance(data["bench_lock"], dict):
        errors.append(
            FieldError(
                path,
                "bench_lock",
                f"类型应为对象，实际为 {type(data['bench_lock']).__name__}",
            )
        )

    # 声明面两读（11-25 D3 改名）：新段 ``latency_slo`` 与存量 ``user_goal``
    # 同规则校验——在场必须是对象、两个延迟键在场必须是正数。吞吐目标键
    # （``goal_throughput_pct``）已随 --goal 下线，存量 run 带着它不报错。
    for segment_name in ("latency_slo", "user_goal"):
        segment = data.get(segment_name)
        if segment is not None and not isinstance(segment, dict):
            errors.append(
                FieldError(
                    path,
                    segment_name,
                    f"类型应为对象，实际为 {type(segment).__name__}",
                )
            )
            continue
        if not isinstance(segment, dict):
            continue
        # 声明键全可选（未声明＝键缺席），但在场必须是正数——写错型
        # （字符串/负数/布尔）时读侧 fail-closed 会当未声明静默跳过，
        # 那正是「设了目标却不生效」的无声形态，故在落盘期就拦下
        for key in ("ttft_limit_ms", "tpot_limit_ms"):
            value = segment.get(key)
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                errors.append(
                    FieldError(
                        path,
                        f"{segment_name}.{key}",
                        f"类型应为数值，实际为 {type(value).__name__}",
                    )
                )
            elif float(value) <= 0:
                errors.append(
                    FieldError(
                        path, f"{segment_name}.{key}", f"应为正数，实际为 {value}"
                    )
                )

    # 3×3 与终测自适应的增量字段（SDD §4.6）：全可选，老 run 缺键不报错；
    # 在场时必须是对外声明的类型——写错型会被下游静默当成「量不到」。
    for key in ("noise_band_limit_pct", "accuracy_drift_threshold_pp", "perf_rounds",
                "perf_warmup_rounds", "accuracy_rounds", "accuracy_rounds_used",
                "accuracy_drift_pp", "throughput_delta_pct"):
        value = data.get(key)
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            errors.append(
                FieldError(path, key, f"类型应为数值，实际为 {type(value).__name__}")
            )
    for key in ("accuracy_round_values", "accuracy_dropped_rounds", "accuracy_outlier_rule"):
        value = data.get(key)
        if value is None:
            continue
        expected = dict if key == "accuracy_outlier_rule" else list
        if not isinstance(value, expected):
            errors.append(
                FieldError(path, key, f"类型应为 {'对象' if expected is dict else '列表'}，"
                                       f"实际为 {type(value).__name__}")
            )

    return errors


def validate_round(
    data: Any, *, path: str, round_no: int
) -> tuple[list[FieldError], list[str]]:
    """校验 ``round-N/round-N.json``。

    入：``data`` 解析后的 JSON 对象、``path`` 相对路径（错误定位用）、
    ``round_no`` 目录名解析出的轮号（与 data 内的 ``round`` 字段比对，
    防产物被错位复制）。
    出：``(错误列表, 告警列表)``——错误非空即视为该轮 schema 不合法。
    """
    errors: list[FieldError] = []
    warnings: list[str] = []

    if not isinstance(data, dict):
        return (
            [
                FieldError(
                    path, "<root>", f"应为 JSON 对象，实际为 {type(data).__name__}"
                )
            ],
            warnings,
        )

    # --- 轮号 ---
    if "round" not in data:
        errors.append(FieldError(path, "round", "缺失（必填）"))
    elif not isinstance(data["round"], int) or isinstance(data["round"], bool):
        errors.append(
            FieldError(
                path, "round", f"类型应为整数，实际为 {type(data['round']).__name__}"
            )
        )
    elif data["round"] != round_no:
        errors.append(
            FieldError(
                path, "round", f"值 {data['round']} 与目录名 round-{round_no} 不一致"
            )
        )

    # --- 轮状态 ---
    if "status" not in data:
        errors.append(FieldError(path, "status", "缺失（必填）"))
    elif data["status"] not in ROUND_STATUS_VALUES:
        errors.append(
            FieldError(
                path,
                "status",
                f"值 {data['status']!r} 不在词表 {list(ROUND_STATUS_VALUES)} 内",
            )
        )

    # --- 裁决（最新待决轮允许 null） ---
    action = data.get("action")
    if action is not None and action not in ROUND_ACTION_VALUES:
        errors.append(
            FieldError(
                path,
                "action",
                f"值 {action!r} 不在词表 {list(ROUND_ACTION_VALUES)} 或 null 内",
            )
        )

    # --- 剩余候选数：旧实现未列入必填，导致 stop_exhausted 永不触发 ---
    if "candidates_remaining" not in data:
        errors.append(
            FieldError(
                path,
                "candidates_remaining",
                "缺失（必填；漏填会使 stop_exhausted 永不触发，循环空转至轮数上限）",
            )
        )
    else:
        normalized, warning = normalize_candidates_remaining(
            data["candidates_remaining"]
        )
        if normalized is None:
            errors.append(
                FieldError(
                    path,
                    "candidates_remaining",
                    "类型应为整数（兼容数组写法），实际为 "
                    f"{type(data['candidates_remaining']).__name__}",
                )
            )
        elif warning:
            warnings.append(f"{path}: {warning}")

    # --- E2E 结果 ---
    e2e = data.get("e2e")
    if "e2e" not in data:
        errors.append(FieldError(path, "e2e", "缺失（必填）"))
    elif not isinstance(e2e, dict):
        errors.append(
            FieldError(path, "e2e", f"类型应为对象，实际为 {type(e2e).__name__}")
        )
    else:
        for key in (
            "throughput_median",
            "gain_vs_baseline_pct",
            "gain_vs_last_effective_pct",
        ):
            _check_number(e2e, key, path=path, prefix="e2e.", errors=errors)
        _check_bool(e2e, "precision_pass", path=path, prefix="e2e.", errors=errors)
        # service_stable：旧实现缺失时默认 True（"服务正常"），乐观方向危险
        _check_bool(e2e, "service_stable", path=path, prefix="e2e.", errors=errors)
        # comparable 可选；给出时必须是布尔（三值判定的 fail-closed 判据）
        if "comparable" in e2e and not isinstance(e2e["comparable"], bool):
            errors.append(
                FieldError(
                    path,
                    "e2e.comparable",
                    f"类型应为布尔，实际为 {type(e2e['comparable']).__name__}",
                )
            )

    return errors, warnings


def _check_round_field(
    data: dict, *, path: str, round_no: int | None, errors: list[FieldError]
) -> None:
    """校验顶层 ``round`` 字段：必填、整数，且与所在目录的轮号一致。

    入：``data`` 产物对象、``path`` 相对路径、``round_no`` 目录轮号（None 则不比对）、
    ``errors`` 错误累积列表。出：无。

    轮号写错比写缺更危险：产物会被当作另一轮的事实消费，而目录名与内容不符这件事
    本身不会报错。
    """
    if "round" not in data:
        errors.append(FieldError(path, "round", "缺失（必填）"))
        return
    value = data["round"]
    if not isinstance(value, int) or isinstance(value, bool):
        errors.append(
            FieldError(path, "round", f"类型应为整数，实际为 {type(value).__name__}")
        )
        return
    if round_no is not None and value != round_no:
        errors.append(
            FieldError(path, "round", f"值 {value} 与所在目录的轮号 {round_no} 不一致")
        )
