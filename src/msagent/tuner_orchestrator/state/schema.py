"""产物文件的字段与类型校验。

覆盖判定逻辑消费的五类产物：``baseline.json``（基线摘要）、``round-N.json``
（轮次摘要）、``hotspots.json``（候选池），以及两份**交接回传产物**——
``tuning/tuning_result.json``（算子调优结论）与 ``redeploy_result.json``（回灌结论）。
字段定义与 ``skills/tuner/tuner-workflow-controller/SKILL.md`` 的契约同步维护。

后两者是 P1 分期接入的要件：调优与回灌仍由 AI 会话执行，而其结论必须以**可校验的
产物**回传，控制面才能继续判定。缺了它们，OT 与 RD 两组门禁的输入没有产出方，
交接出去的 run 永远回不来。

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
    "CRITIC_VERDICT_VALUES",
    "REDEPLOY_VERIFICATION_KEYS",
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

# hotspots.json 的候选词表（与 tuner-workflow-controller/SKILL.md 同步）
CANDIDATE_SOURCE_VALUES = ("vllm-ascend", "vllm", "cann")
CANDIDATE_DSL_VALUES = ("ascendc", "triton", "torch")
# ``qualified_pending_review``（① 保底回桌，10-30 拍板）：redirect 链走到头而
# 历史轮有实测达标记录的候选——不随池转次候选，标「曾达标待裁」送 E2E 复测
# 终审。**不进 rejected_ops 档案**：待裁非已拒（AT-4 禁令读档案，混入会让
# 「判真后继续用同算子」的合法路径被误禁）；判伪才由 DECIDE→ROLLBACK 后处理
# 正式落档。也不算活候选：耗尽计数（predicates 的 candidates_blocked_or_
# exhausted）把它计入非活集合——判定库据此分得清「池里还有活候选」与
# 「候选在终审」
# ``under_threshold``（2a 杠下不丢档，10-30 拍板）：REJECT_BELOW_THRESHOLD
# 结转降级态——「测过、收益不达杠」区别于 exhausted 的判死类。读数与 patch
# 定位随条目留档（``reject_facts``），复活判据归下一轮归因会话（基线重建、
# 占比变化 >2pp、新 shape 都是新证据）；AT-4 禁令读面豁免此拒因（档案在案
# 但不禁）。非活候选：耗尽计数把它计入非活集合——池全杠下照样走
# CANDIDATES_EXHAUSTED，不空转等一个不会回来的 selected
CANDIDATE_STATUS_VALUES = (
    "selected",
    "pending",
    "exhausted",
    "blocked",
    "qualified_pending_review",
    "under_threshold",
)

# 独立审查结论词表（OT-8）。P1 期由执行调优的会话按三道门禁自评并显式写出；
# P2 引入独立 critic 后改由其写入，词表不变。
# **全链唯一源**：runner 的解析锚与执行器收口都从这里取（真机 1.95 round 2 的
# +8.299% 唯一过线真收益被烧掉的根因之一就是词表五处手抄四处缺 redirect——
# op_machine 有 redirect 分支（回炉补证，不烧候选），但审查者产不出这个词，
# 于是「证据三缺、补齐后重审」只能落成终审 reject）
CRITIC_VERDICT_VALUES = ("approve", "advise", "redirect", "reject")

# 回灌生效的三层确认（与 ascend-op-rebuild 的验证链一一对应）。要求逐项给出而非
# 只给一个总结论：``effective_verified`` 是自述，三项才是可审计的依据。
REDEPLOY_VERIFICATION_KEYS = (
    "binary_mtime_ok",  # 目标算子二进制 mtime 为刚刚
    "maps_path_ok",  # /proc/<pid>/maps 中加载路径指向新产物
    "no_jit_fallback",  # 首轮请求无 JIT 207000 / Custom hand fail
)

# python_layer 形态的合成键集（27B r002 真机 11-02、17 裁 c1）：纯 .py 不经
# mmap，maps 层对该形态结构性测不到（.py 生效机制全在重启里、重启被 binary 层
# 证实、响应被冒烟证实）——载荷照记三键（必落布尔契约不动）、自洽校验只合取
# 另两键。**与 executors/redeploy.py 的 CLASS_PYTHON_LAYER 同值**：写侧按
# ``redeploy_class`` 分派合成键集、校验侧读产物内同一字段分派，写读同判据；
# 手写产物（agent 回传）缺该键时保守退回三键合取＝手写面行为零变化
PYTHON_LAYER_REDEPLOY_CLASS = "python_layer"
PYTHON_LAYER_VERIFY_KEYS = (
    "binary_mtime_ok",
    "no_jit_fallback",
)

# 生效证据面**形态**词表（11-05 回退/redeploy 修刀：形态与类别解耦）：
# ``python_layer``＝纯 .py 载体（python_layer 类、与 .py 载体的 triton kernel
# ——maps 层结构性测不到，两键合取）；``compiled``＝编译载体（三键照旧）。
# 执行器写侧 payload 必落 ``verify_form``；校验读序＝verify_form →
# ``redeploy_class``（17 裁 c1 既有面、手写产物兼容）→ 双缺保守三键
VERIFY_FORM_VALUES = ("python_layer", "compiled")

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
