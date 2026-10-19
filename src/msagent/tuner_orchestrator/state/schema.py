"""产物文件的字段与类型校验。

覆盖判定逻辑消费的三类产物：``baseline.json``（基线摘要）、``round-N.json``
（轮次摘要）、``hotspots.json``（候选池）。字段定义与
``skills/tuner/tuner-workflow-controller/SKILL.md`` 的契约同步维护。

**校验原则**：数据不合法时返回字段级错误（哪个文件、哪个字段、期望什么），由调用方
转为 blocked 结论；不替缺失的字段推测默认值。P0 阶段的三个缺陷均源于此——
``candidates_remaining`` 未列入必填导致"候选耗尽"判定永不触发、``service_stable``
缺失时被默认为"服务正常"、数值字段写成字符串时比较操作抛异常使脚本崩溃。

**容差**：``candidates_remaining`` 写成数组是现网已有的写法，按长度折算并给出告警，
不直接判为非法——避免校验收紧后拦住既有可用产物。
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "CANDIDATE_DSL_VALUES",
    "CANDIDATE_SOURCE_VALUES",
    "CANDIDATE_STATUS_VALUES",
    "ROUND_ACTION_VALUES",
    "ROUND_STATUS_VALUES",
    "FieldError",
    "normalize_candidates_remaining",
    "validate_baseline",
    "validate_hotspots",
    "validate_round",
]

# 数值类型：bool 是 int 的子类，必须显式排除，否则 True 会被当成 1 通过校验
_NUMBER = (int, float)

ROUND_STATUS_VALUES = ("active", "aborted")
ROUND_ACTION_VALUES = ("keep", "rollback", "needs_review")

# hotspots.json 的候选词表（与 tuner-workflow-controller/SKILL.md 同步）
CANDIDATE_SOURCE_VALUES = ("vllm-ascend", "vllm", "cann")
CANDIDATE_DSL_VALUES = ("ascendc", "triton", "torch")
CANDIDATE_STATUS_VALUES = ("selected", "pending", "exhausted", "blocked")


def _check_vocab_field(
    value: Any,
    vocab: tuple[str, ...],
    *,
    path: str,
    field: str,
    single_only: bool = False,
    single_reason: str = "",
) -> list[FieldError]:
    """校验词表字段，允许单值或取自词表的列表。

    入：``value`` 字段值、``vocab`` 封闭词表、``path`` 与 ``field`` 错误定位、
    ``single_only`` 是否只允许单值、``single_reason`` 要求单值的理由。
    出：错误列表（空列表表示合法）。

    **允许列表**：真实候选确实可能跨来源或跨 DSL（如同一热点在 CANN 与
    vllm-ascend 两侧都有可改处），描述阶段不该强迫二选一。
    **选中者必须单值**：回灌要确定改哪个代码仓、编译要确定用哪条工具链，"两个都
    是"无法执行。故列表只用于未选中候选的描述。
    """
    errors: list[FieldError] = []
    values = value if isinstance(value, list) else [value]
    if not values:
        errors.append(FieldError(path, field, "为空列表（至少需一个取自词表的值）"))
        return errors
    for item in values:
        if item not in vocab:
            errors.append(
                FieldError(path, field, f"值 {item!r} 不在词表 {list(vocab)} 内")
            )
    if single_only and len(values) > 1:
        errors.append(
            FieldError(
                path,
                field,
                f"取值为 {values!r}，但{single_reason}",
            )
        )
    return errors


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

    user_goal = data.get("user_goal")
    if user_goal is not None and not isinstance(user_goal, dict):
        errors.append(
            FieldError(
                path, "user_goal", f"类型应为对象，实际为 {type(user_goal).__name__}"
            )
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


def validate_hotspots(data: Any, *, path: str) -> tuple[list[FieldError], list[str]]:
    """校验 ``round-N/hotspots.json``（归因阶段的候选池载体）。

    入：``data`` 解析后的 JSON 对象、``path`` 相对路径（错误定位用）。
    出：``(错误列表, 告警列表)``。
    校验重点与 round-N.json 一致——**形式完好、来源可溯**：字段齐备、词表合法、
    selected 候选的 shape 清单非空、一轮只允许一个 selected；"选得对不对"不在
    校验范围（由流程闭环纠正：下一轮重新归因时热点分布会暴露误选）。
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

    if "round" not in data:
        errors.append(FieldError(path, "round", "缺失（必填）"))
    elif not isinstance(data["round"], int) or isinstance(data["round"], bool):
        errors.append(
            FieldError(
                path, "round", f"类型应为整数，实际为 {type(data['round']).__name__}"
            )
        )

    candidates = data.get("candidates")
    if "candidates" not in data:
        errors.append(FieldError(path, "candidates", "缺失（必填，候选池唯一载体）"))
        return errors, warnings
    if not isinstance(candidates, list):
        errors.append(
            FieldError(
                path, "candidates", f"类型应为数组，实际为 {type(candidates).__name__}"
            )
        )
        return errors, warnings

    selected_count = 0
    for index, candidate in enumerate(candidates):
        prefix = f"candidates[{index}]."
        if not isinstance(candidate, dict):
            errors.append(FieldError(path, f"candidates[{index}]", "应为 JSON 对象"))
            continue

        if not candidate.get("op"):
            errors.append(FieldError(path, f"{prefix}op", "缺失（必填，算子名）"))

        source = candidate.get("source")
        if source is None:
            errors.append(FieldError(path, f"{prefix}source", "缺失（必填）"))
        else:
            errors.extend(
                _check_vocab_field(
                    source,
                    CANDIDATE_SOURCE_VALUES,
                    path=path,
                    field=f"{prefix}source",
                    single_only=candidate.get("status") == "selected",
                    single_reason="选中候选的来源须单一：回灌要确定改哪个代码仓",
                )
            )

        dsl = candidate.get("dsl")
        if dsl is not None:
            errors.extend(
                _check_vocab_field(
                    dsl,
                    CANDIDATE_DSL_VALUES,
                    path=path,
                    field=f"{prefix}dsl",
                    single_only=candidate.get("status") == "selected",
                    single_reason="选中候选的 DSL 须单一：编译要确定用哪条工具链",
                )
            )

        status = candidate.get("status")
        if status is None:
            errors.append(FieldError(path, f"{prefix}status", "缺失（必填）"))
        elif status not in CANDIDATE_STATUS_VALUES:
            errors.append(
                FieldError(
                    path,
                    f"{prefix}status",
                    f"值 {status!r} 不在词表 {list(CANDIDATE_STATUS_VALUES)} 内",
                )
            )
        elif status == "selected":
            selected_count += 1

        _check_number(candidate, "score_pct", path=path, prefix=prefix, errors=errors)

        # shape 清单：selected 候选必须非空——它是算子调优全链路的目标用例，
        # 禁止 smoke shape 替代（AT-6）
        shapes = candidate.get("shapes_topn")
        if status == "selected":
            if not shapes:
                errors.append(
                    FieldError(
                        path,
                        f"{prefix}shapes_topn",
                        "selected 候选的 shape 清单不得为空（算子调优的目标用例）",
                    )
                )
            elif not isinstance(shapes, list):
                errors.append(
                    FieldError(
                        path,
                        f"{prefix}shapes_topn",
                        f"类型应为数组，实际为 {type(shapes).__name__}",
                    )
                )

    # 一轮只做一个算子：selected 多于一个说明归因违反了"一次一个"纪律
    if selected_count > 1:
        errors.append(
            FieldError(
                path,
                "candidates[].status",
                f"有 {selected_count} 个候选为 selected，一轮只允许一个",
            )
        )

    return errors, warnings
