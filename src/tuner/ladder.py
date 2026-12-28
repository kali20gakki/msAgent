"""失败账的通用熔断分级。

L1 在任务派发器中重试，不产生失败行；L2 是死进程残留，清理后首笔
不计入熔断；其余失败属于 L4，按同阶段、同轮、同动作累计。
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "L1_DEFERRED",
    "L2_CLEAN_REBUILD",
    "L4_BLOCKED",
    "L2_ERROR_CLASSES",
    "breaker_rows",
    "classify_failure",
]

# 梯级名（事件/文档面统一词汇）
L1_DEFERRED = "L1"
L2_CLEAN_REBUILD = "L2"
L4_BLOCKED = "L4"

# L2 判据（error_class 单键）：Reconciler 判死＝崩溃残留（协调器进程死在执行
# 途中，resume 后由 _fail_dead_tasks 落账）。它是「世界出了什么事」的记账，
# 不是「这个任务的内容失败了」——后者才有反复重试同一结果的熔断语义
L2_ERROR_CLASSES = frozenset({"dead_holder"})

def classify_failure(row: dict[str, Any]) -> str:
    """入：失败任务行（``store.tasks_by_state("failed")`` 的原始形状）。
    出：梯级名。

    纯函数、按判据不按位置：L2＝``dead_holder``（崩溃残留，清理重建后重试
    一次）；其余＝L4（熔断护栏）。L1 不在此分类——它不产生失败行（见模块
    docstring）；L3 停派窗族（op 量具/采集/净树门窗）已随内置实现删除。
    """
    error_class = str(row.get("error_class") or "")
    if error_class in L2_ERROR_CLASSES:
        return L2_CLEAN_REBUILD
    return L4_BLOCKED


def breaker_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """入：同键（阶段×轮×动作）失败行——**已过调用方账面边界**（unblock 快照、
    codeid 分界）。出：计入 run 级熔断的行（只剩 L4）。

    摘出规则（模块 docstring 的账面条）：

    * L2 行按**连簇**摘首笔：排序后连续的 ``dead_holder`` 行为首簇内首笔免计
      （清理重建的重试凭据），第 2 笔起计入；被任何非 L2 行打断即开新簇。
    """
    kept: list[dict[str, Any]] = []
    in_dead_cluster = False
    for row in sorted(rows, key=_row_time):
        level = classify_failure(row)
        if level == L2_CLEAN_REBUILD:
            if in_dead_cluster:
                kept.append(row)  # 同簇第 2 笔起：重试已兑现过，再死＝非瞬态
            in_dead_cluster = True
            continue
        in_dead_cluster = False
        kept.append(row)
    return kept


def _row_time(row: dict[str, Any]) -> str:
    """行的时序键（ISO 时刻字典序即时序，无则空串沉底）。"""
    return str(row.get("finished_at") or row.get("created_at") or "")
