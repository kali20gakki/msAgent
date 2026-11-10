"""域槽位 handoff 委托契约的 schema（v7 S1-5：day-one schema，本轮不接域）。

**定位**：多域调优（framework 补丁／serving 配置／量化）要委托给域 agent 时，
脊柱交给它的**委托封套**按本档校验——五个字段组各答一个问题（设计档 §8，
GEAK 同构）：

* ``identity`` — 在哪台什么结构的什么模型上干（身份不符 fail-closed）
* ``workload`` — 拿什么负载说话（单一 workload 源）
* ``baseline_reference`` — 从哪起步（调起者已接受的最优配置，不从裸基线重爬）
* ``same_config_reference`` — 有没有同构参考（未验证→输入侧清零，防幻影基线增益）
* ``measurement_protocol`` — 按什么口径判好坏（度量主权留脊柱：一个 run 一套协议）

**为什么 schema 先于一切执行体落**：域接入窗（S4a-7）在很远处，而委托封套的
形态必须在调起侧、接收侧与验收侧三处共享——先冻结「什么算一份合法 handoff」，
接线窗只填生产者与消费者，不改契约。契约测试骨架按「空实现往返」钉：零执行体
在场时，合法封套过校验、非法封套被点名拒绝——往返成立，schema 即活。

**配套纪律（照录 §8，接线窗落）**：「调起者已做过的绝不重做」pins、result
不变量（speedup 单一算法／same-session pair／pair has last word／验收权在
脊柱）、进程纪律、证据面共享——都在 S4a-7 的接线刀里，不进本 schema。
"""

from __future__ import annotations

from typing import Any

from msagent.tuner_orchestrator.state.schema import FieldError

__all__ = [
    "DOMAIN_HANDOFF_GROUPS",
    "validate_domain_handoff",
]

# 五字段组＝委托封套的顶层词表：未知顶层组一律拒（fail-closed）。组内未知键
# 容忍——各组自行演进不掀翻整份封套，顶层加组才是契约变更（须过 schema 评审）。
DOMAIN_HANDOFF_GROUPS = (
    "identity",
    "workload",
    "baseline_reference",
    "same_config_reference",
    "measurement_protocol",
)


def validate_domain_handoff(data: Any, *, path: str) -> list[FieldError]:
    """校验一份域槽位委托封套（handoff 五字段组）。

    入：``data`` 解析后的 JSON 对象、``path`` 错误定位用的相对路径。
    出：字段错误列表（空列表表示合法——五个组齐且各组内部自洽）。

    五个组**全部必填**（缺组即缺一整个问题面），组内按各组纪律校验；未知
    顶层组拒收、组内未知键容忍。错误照 ``state.schema`` 的 ``FieldError``
    形态返回——verdict/投影的 schema_errors 消费面无需再学一种错误形态。
    """
    errors: list[FieldError] = []
    if not isinstance(data, dict):
        return [
            FieldError(
                path, "<root>", f"应为 JSON 对象，实际为 {type(data).__name__}"
            )
        ]

    unknown = [key for key in data if key not in DOMAIN_HANDOFF_GROUPS]
    for key in unknown:
        errors.append(
            FieldError(path, key, "不在五字段组词表内（顶层加组是契约变更，先过 schema 评审）")
        )

    groups: dict[str, Any] = {}
    for group in DOMAIN_HANDOFF_GROUPS:
        if group not in data:
            errors.append(FieldError(path, group, "缺失（必填——五个问题面各答一个）"))
        elif not isinstance(data[group], dict):
            errors.append(
                FieldError(
                    path,
                    group,
                    f"类型应为对象，实际为 {type(data[group]).__name__}",
                )
            )
        else:
            groups[group] = data[group]

    if "identity" in groups:
        _check_identity(groups["identity"], path=path, errors=errors)
    if "workload" in groups:
        _check_workload(groups["workload"], path=path, errors=errors)
    if "baseline_reference" in groups:
        _check_baseline_reference(
            groups["baseline_reference"], path=path, errors=errors
        )
    if "same_config_reference" in groups:
        _check_same_config_reference(
            groups["same_config_reference"], path=path, errors=errors
        )
    if "measurement_protocol" in groups:
        _check_measurement_protocol(
            groups["measurement_protocol"], path=path, errors=errors
        )
    return errors


def _check_group(
    group: dict,
    key: str,
    *,
    path: str,
    group_name: str,
    errors: list[FieldError],
) -> bool:
    """出：``key`` 是否在组内（字典组内键用；缺键即落错）。"""
    if key not in group:
        errors.append(
            FieldError(
                path,
                f"{group_name}.{key}",
                "缺失（必填）",
            )
        )
        return False
    return True


def _check_str(
    group: dict,
    key: str,
    *,
    path: str,
    group_name: str,
    errors: list[FieldError],
) -> bool:
    """出：``key`` 是否为非空字符串（strip 后仍非空）。"""
    if not _check_group(group, key, path=path, group_name=group_name, errors=errors):
        return False
    value = group[key]
    if isinstance(value, bool) or not isinstance(value, str) or not value.strip():
        errors.append(
            FieldError(
                path,
                f"{group_name}.{key}",
                f"应为非空字符串，实际为 {type(value).__name__}（值 {value!r}）",
            )
        )
        return False
    return True


def _check_dict(
    group: dict,
    key: str,
    *,
    path: str,
    group_name: str,
    errors: list[FieldError],
    allow_empty: bool = False,
) -> bool:
    """出：``key`` 是否为对象（``allow_empty=False`` 时空对象也算错）。"""
    if not _check_group(group, key, path=path, group_name=group_name, errors=errors):
        return False
    value = group[key]
    if not isinstance(value, dict):
        errors.append(
            FieldError(
                path,
                f"{group_name}.{key}",
                f"类型应为对象，实际为 {type(value).__name__}",
            )
        )
        return False
    if not allow_empty and not value:
        errors.append(
            FieldError(path, f"{group_name}.{key}", "为空对象（必填内容不得为空）")
        )
        return False
    return True


def _check_identity(
    group: dict, *, path: str, errors: list[FieldError]
) -> None:
    """identity：在哪台什么结构的什么模型上干——身份不符 fail-closed。

    必填：``model_path``／``framework``（哪个模型哪个框架）、``npu``（结构化
    身份，组内键随域接线窗细化）、``tp``（张量并行度）、``cards``（卡号坐标
    系——哪几张卡是这次的工件面）。组内未知键容忍（identity 自身可加结构化
    细节），五个必填一个都不能少：身份残缺的委托交给域就是让它在猜身份的
    世界里动手。
    """
    _check_str(group, "model_path", path=path, group_name="identity", errors=errors)
    _check_str(group, "framework", path=path, group_name="identity", errors=errors)
    _check_dict(group, "npu", path=path, group_name="identity", errors=errors)
    if "tp" in group:
        tp = group["tp"]
        if isinstance(tp, bool) or not isinstance(tp, int) or tp < 1:
            errors.append(
                FieldError(
                    path,
                    "identity.tp",
                    f"应为 ≥1 的整数，实际为 {tp!r}",
                )
            )
    else:
        errors.append(FieldError(path, "identity.tp", "缺失（必填）"))
    if "cards" in group:
        cards = group["cards"]
        if (
            not isinstance(cards, list)
            or not cards
            or any(
                isinstance(c, bool) or not isinstance(c, int) or c < 0 for c in cards
            )
        ):
            errors.append(
                FieldError(
                    path,
                    "identity.cards",
                    "应为非空的非负整数列表（卡号坐标系——空集等于不知道在哪干）",
                )
            )
    else:
        errors.append(FieldError(path, "identity.cards", "缺失（必填）"))


def _check_workload(group: dict, *, path: str, errors: list[FieldError]) -> None:
    """workload：拿什么负载说话——**单一 workload 源**。

    二选一且必选其一：``synthetic``（isl/osl/conc 合成面，三键全必填）或
    ``trace``（``workload_spec`` 回放，非空标识）。两个都在＝口径不明，一个都
    不在＝没有可说话的负载——都拒。
    """
    has_synthetic = isinstance(group.get("synthetic"), dict)
    has_trace = group.get("trace") is not None
    if has_synthetic and has_trace:
        errors.append(
            FieldError(
                path,
                "workload",
                "synthetic 与 trace 双源并存——单一 workload 源，只能选其一",
            )
        )
    if not has_synthetic and not has_trace:
        errors.append(
            FieldError(
                path,
                "workload",
                "缺 workload 源——synthetic（合成面）或 trace（回放）必选其一",
            )
        )
    if has_synthetic:
        synthetic = group["synthetic"]
        for key in ("isl", "osl", "conc"):
            value = synthetic.get(key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                errors.append(
                    FieldError(
                        path,
                        f"workload.synthetic.{key}",
                        f"应为 ≥0 的整数，实际为 {value!r}",
                    )
                )
    if has_trace:
        trace = group["trace"]
        if not isinstance(trace, dict) or not isinstance(
            trace.get("workload_spec"), str
        ) or not trace["workload_spec"].strip():
            errors.append(
                FieldError(
                    path,
                    "workload.trace.workload_spec",
                    "应为非空字符串（要回放的负载规格标识）",
                )
            )


def _check_baseline_reference(
    group: dict, *, path: str, errors: list[FieldError]
) -> None:
    """baseline_reference：从哪起步——调起者已接受的最优配置（resolved.json
    派生），**不从裸基线重爬**。

    ``flags``／``env``／``launch_recipe`` 三键至少一个在场且为对象：起步面
    整组缺席＝把调起者已经做过的配置搜索扔给域重做一遍，恰是「调起者已做过的
    绝不重做」要拦的形态。
    """
    known = ("flags", "env", "launch_recipe")
    present = [key for key in known if key in group]
    if not present:
        errors.append(
            FieldError(
                path,
                "baseline_reference",
                "起步面缺席（flags/env/launch_recipe 至少给一）——不得让域从裸基线重爬",
            )
        )
    for key in known:
        if key in group and not isinstance(group[key], dict):
            errors.append(
                FieldError(
                    path,
                    f"baseline_reference.{key}",
                    f"类型应为对象，实际为 {type(group[key]).__name__}",
                )
            )


def _check_same_config_reference(
    group: dict, *, path: str, errors: list[FieldError]
) -> None:
    """same_config_reference：同构最优参考——**未验证→输入侧清零**。

    ``verified`` 必填显式布尔（缺失不得默认为已验证）；``verified=false`` 时
    ``reference`` 必须缺席或 None（输入侧清零——未验证的参考被域当基线增益
    幻影用）；``verified=true`` 时 ``reference`` 必须为非空对象（宣称已验证
    却无可依的参考＝空话）。
    """
    verified = group.get("verified")
    if not isinstance(verified, bool):
        errors.append(
            FieldError(
                path,
                "same_config_reference.verified",
                f"应为显式布尔（缺失或非布尔都算未验证——不得依赖默认），实际为 {verified!r}",
            )
        )
    reference = group.get("reference")
    reference_ok = True
    if reference is not None and not isinstance(reference, dict):
        errors.append(
            FieldError(
                path,
                "same_config_reference.reference",
                f"类型应为对象，实际为 {type(reference).__name__}",
            )
        )
        # 类型已错不再做交叉判定——一个根因一条错（级联错只会淹掉可操作的定位）
        reference_ok = False
    if reference_ok:
        if verified is False and reference is not None:
            errors.append(
                FieldError(
                    path,
                    "same_config_reference.reference",
                    "verified=false 而 reference 在场——未验证的参考须在输入侧清零"
                    "（防幻影基线增益），验完再交接",
                )
            )
        if verified is True and not reference:
            errors.append(
                FieldError(
                    path,
                    "same_config_reference.reference",
                    "verified=true 而 reference 缺席——宣称已验证就要给出可依的参考",
                )
            )


def _check_measurement_protocol(
    group: dict, *, path: str, errors: list[FieldError]
) -> None:
    """measurement_protocol：按什么口径判好坏——**度量主权留脊柱**。

    ``bench``（bench 协议）、``metric_axis``（判分轴）、``noise_band_pct``
    （噪声带，≥0 数值）、``golden``（golden 口径）四键必填：一个 run 一套
    协议——封套带的是脊柱冻结的口径快照，域 agent 只读不得另立（另立的那套
    在验收侧分母对不上，增益即幻影）。
    """
    _check_dict(
        group, "bench", path=path, group_name="measurement_protocol", errors=errors
    )
    _check_str(
        group, "metric_axis", path=path, group_name="measurement_protocol",
        errors=errors,
    )
    if "noise_band_pct" in group:
        band = group["noise_band_pct"]
        if (
            isinstance(band, bool)
            or not isinstance(band, (int, float))
            or band < 0
        ):
            errors.append(
                FieldError(
                    path,
                    "measurement_protocol.noise_band_pct",
                    f"应为 ≥0 的数值，实际为 {band!r}",
                )
            )
    else:
        errors.append(
            FieldError(
                path,
                "measurement_protocol.noise_band_pct",
                "缺失（必填——噪声带未声明，增益在带内带外无从判）",
            )
        )
    _check_dict(
        group, "golden", path=path, group_name="measurement_protocol", errors=errors
    )
