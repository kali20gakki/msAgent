"""E2E 复测的环境快照与可比性判定。

**要防的是一个具体的误判**：环境变慢（降频、主机被别的负载占住、服务内存膨胀）会让
复测吞吐偏低，而偏低的数字在收益口径里表现为"这个优化没用"。于是系统判
``stop_no_gain`` 并收手——**结论与真相正好相反**：不是优化无效，是这次测量不可信。

两者的处置完全相反：无收益该换方向或收工，不可比该把环境理好后重测同一个改动。

做法是在**每次复测前后各采一次**环境快照，与基线那次的快照逐项比；差异超过容差即判
本轮不可比。容差按"会不会影响吞吐"取，不按"读数像不像"取。

**比的是同一组口径，不是绝对好坏。** 基线那次 93℃、本轮也 93℃，是可比的（两边都在
降频区，差值相抵）；基线 45℃ 而本轮 93℃ 才是不可比。所以判据一律是**差值**，
而绝对阈值归健康采样的硬档（见 :mod:`.health`）。

**缺项不等于可比。** 老 run 没有快照，此时只能"无从判定"——按既有决定（见
``decision.py`` 里 comparable 缺省为真的注释）不因缺省而全判不可比，但**必须把
"这次没真查"说出来**，否则"可比"这个结论会在从未校验的情况下被当成已校验。
:func:`compare` 因此把 ``unknown`` 单独返回，由调用方写进产物。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

__all__ = [
    "ENV_SNAPSHOT_NAME",
    "TOLERANCES",
    "EnvComparison",
    "capture",
    "compare",
    "snapshot_path",
]

ENV_SNAPSHOT_NAME = "env_snapshot.json"


@dataclass(frozen=True)
class Tolerance:
    """一项环境读数的容差。

    ``delta`` 是允许的绝对差；``label`` 用于说明文字。``higher_is_worse`` 为真时
    只在**本轮比基线更差**的方向上判不可比——主机负载从 8 降到 1 不影响复测可信度，
    反过来才影响。单向判定避免"环境变好了所以不可比"这种没有意义的拦截。
    """

    key: str
    label: str
    delta: float
    higher_is_worse: bool = True


# 容差按"会不会影响吞吐"取。数值是保守设定〔设〕，真机标定后再收紧：宁可多报一次
# 不可比（代价是多测一轮），不要少报一次（代价是把有效优化判成无收益并据此收手）。
TOLERANCES: tuple[Tolerance, ...] = (
    # 温度差 15℃ 足以跨越降频边界
    Tolerance("npu_temp_max_c", "NPU 最高温度", 15.0),
    # 主机 1 分钟负载：复测期间主机被别的任务占住会直接压低吞吐
    Tolerance("host_loadavg_1m", "主机 1 分钟负载", 4.0),
    # 他人占用的显存变化会改变可用 batch 与缓存命中
    Tolerance("npu_hbm_used_mb", "NPU 已用显存", 8192.0),
    # 服务常驻内存翻倍级增长会让吞吐逐轮下降
    Tolerance("service_rss_mb", "服务常驻内存", 8192.0),
)


def snapshot_path(run_dir: Path, scope: str) -> Path:
    """入：``run_dir`` run 目录、``scope`` ``baseline`` 或 ``round-N``。
    出：该范围的环境快照路径。

    与度量产物同目录（``baseline/`` 与 ``round-N/``），因为它与那次测量是一体的：
    换个地方存会让"这是哪次测量的环境"要靠时间戳去猜。
    """
    return run_dir / scope / ENV_SNAPSHOT_NAME


def capture(
    *,
    health_latest: dict[str, Any] | None = None,
    loadavg: float | None = None,
    phase: str = "",
) -> dict[str, Any]:
    """采一份环境快照。

    入：``health_latest`` :mod:`.health` 最近一次采样的 ``latest`` 段、``loadavg``
    主机 1 分钟负载（给 None 则自行读取，读不到记 unknown）、``phase`` 采样时机
    （``before`` / ``after``，仅作标注）。
    出：快照字典，含 ``values``（可比项）与 ``unknown``（没采到的项）。

    **不自己起子进程采 NPU 读数**：健康采样每 tick 已经采过一次并落了盘，复用它
    既省一次 ``npu-smi``，也保证"判可比性用的读数"与"判硬阻塞用的读数"同源——
    两份独立采样会在边界上给出互相矛盾的结论。
    """
    values: dict[str, Any] = {}
    unknown: list[str] = []

    health_values = (health_latest or {}).get("values") or {}
    for key in ("npu_temp_max_c", "npu_power_max_w", "service_rss_mb"):
        if key in health_values:
            values[key] = health_values[key]
        else:
            unknown.append(key)

    devices = health_values.get("npu_devices")
    if isinstance(devices, list) and devices:
        used = [
            float(d["hbm_used_mb"])
            for d in devices
            if isinstance(d, dict) and isinstance(d.get("hbm_used_mb"), (int, float))
        ]
        if used:
            values["npu_hbm_used_mb"] = max(used)
        else:
            unknown.append("npu_hbm_used_mb")
    else:
        unknown.append("npu_hbm_used_mb")

    if loadavg is None:
        loadavg = _read_loadavg()
    if loadavg is None:
        unknown.append("host_loadavg_1m")
    else:
        values["host_loadavg_1m"] = round(float(loadavg), 2)

    return {
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "phase": phase,
        "values": values,
        "unknown": unknown,
    }


def _read_loadavg() -> float | None:
    """出：主机 1 分钟负载；平台不支持时为 None（**不是 0**）。"""
    getter = getattr(os, "getloadavg", None)
    if getter is None:
        return None
    try:
        return float(getter()[0])
    except OSError:
        return None


@dataclass
class EnvComparison:
    """两份快照的比较结果。

    ``comparable`` 为假表示本轮数字不该用来下收益结论。``unknown`` 是无从比较的项
    ——它既不是"可比"也不是"不可比"，故单列：把它算作可比，等于在没查的情况下
    宣布查过了。
    """

    comparable: bool = True
    reasons: list[str] = field(default_factory=list)
    unknown: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """出：可序列化字典（写进 ``round-N.json`` 的 ``e2e`` 段）。"""
        return {
            "comparable": self.comparable,
            "reasons": self.reasons,
            "unknown": self.unknown,
        }


def compare(
    baseline_snapshot: dict[str, Any] | None,
    round_snapshot: dict[str, Any] | None,
    *,
    tolerance_overrides: dict[str, Any] | None = None,
) -> EnvComparison:
    """比较基线与本轮的环境快照。

    入：两份 :func:`capture` 的产物（任一为 None 表示该侧没采到）；
    ``tolerance_overrides`` 按 key 覆盖 :data:`TOLERANCES` 的容差（④ 拍板：
    容差可配，来自 ``resolved["tuning"]["env_tolerances"]``，形如
    ``{"npu_temp_max_c": 20.0}``）。
    出：:class:`EnvComparison`。

    **缺一侧即无从判定**，此时返回 ``comparable=True`` 并把原因记进 ``unknown``——
    老 run 没有快照，不能因此全判不可比（既有决定）；但"没真查"必须出现在产物里。

    逐项判据是**差值**而非绝对值：两边都在降频区是可比的，一边在一边不在才不可比。
    绝对阈值归健康采样的硬档。

    覆盖面纪律：只认 :data:`TOLERANCES` 里已有的键——新键加不出读数项（读什么、
    怎么采都在 :func:`capture` 侧，配了也永远没有读数可比）；值非数值的条目不
    覆盖并记进 ``unknown``——配置笔误不让判定崩溃，但必须可见（本模块的降级方向
    一律是"可见的没生效"，不是"静默的没生效"）。
    """
    result = EnvComparison()
    if not baseline_snapshot or not round_snapshot:
        missing = []
        if not baseline_snapshot:
            missing.append("基线")
        if not round_snapshot:
            missing.append("本轮")
        result.unknown.append(
            f"{'与'.join(missing)}环境快照缺失，可比性未经校验（不因此判不可比）"
        )
        return result

    if "nodes" in baseline_snapshot or "nodes" in round_snapshot:
        before_nodes, after_nodes = baseline_snapshot.get("nodes"), round_snapshot.get("nodes")
        if not isinstance(before_nodes, dict) or not isinstance(after_nodes, dict):
            result.unknown.append("两侧节点环境快照形态不同，逐节点可比性未经校验")
            return result
        if set(before_nodes) != set(after_nodes):
            result.comparable = False
            result.reasons.append("两侧环境快照的模型部署节点集不同")
        for key in sorted(set(before_nodes) & set(after_nodes)):
            before, after = before_nodes[key], after_nodes[key]
            if (before.get("host"), before.get("cards")) != (after.get("host"), after.get("cards")):
                result.comparable = False
                result.reasons.append(f"{key}：主机或授权卡发生变化")
            compared = compare(before, after, tolerance_overrides=tolerance_overrides)
            result.comparable &= compared.comparable
            result.reasons.extend(f"{key}：{reason}" for reason in compared.reasons)
            result.unknown.extend(f"{key}：{reason}" for reason in compared.unknown)
        return result

    overrides = {
        str(key): value for key, value in (tolerance_overrides or {}).items()
    }
    base_values = baseline_snapshot.get("values") or {}
    round_values = round_snapshot.get("values") or {}
    for item in TOLERANCES:
        delta = item.delta
        override = overrides.pop(item.key, None)
        if isinstance(override, (int, float)) and not isinstance(override, bool):
            delta = float(override)
        elif override is not None:
            result.unknown.append(
                f"{item.label}：env_tolerances 值 {override!r} 非数值，"
                f"本项容差仍用缺省 {delta:g}"
            )
        before = base_values.get(item.key)
        after = round_values.get(item.key)
        if not isinstance(before, (int, float)) or not isinstance(after, (int, float)):
            result.unknown.append(f"{item.label}：两侧读数不全，本项未比较")
            continue
        diff = float(after) - float(before)
        exceeded = diff > delta if item.higher_is_worse else abs(diff) > delta
        if exceeded:
            result.comparable = False
            result.reasons.append(
                f"{item.label}由 {before:g} 变为 {after:g}"
                f"（差 {diff:+g} > 容差 {delta:g}）"
            )
    for key in sorted(overrides):
        result.unknown.append(
            f"env_tolerances 的 {key} 不是认识的环境读数项（以容差表为准），已忽略"
        )
    return result
