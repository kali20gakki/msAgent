"""四级异常梯（v7 S2b）：失败发生后按级处置——散在七处的补丁收编成一张梯。

**级定义**（设计档 §6「tick 循环」已定项；实现位原样挂梯，收编进分类与账面、
不搬家）：

======  ============  =======================================================
级      处置           实现位
======  ============  =======================================================
L1      deferred 重试   ``tasks/dispatcher.py``：资源占用推迟（blocked 结果、
                       行留队列）＋基础设施类失败 tick 内重试
                       （``_run_with_retry``，``max_attempts=2``）。瞬态。
L2      清理重建        ``state/reconcile.py``：死进程判死
                       （``_fail_dead_tasks``→``dead_holder``）、租约回收
                       （``_reap_expired_leases``；崩溃面租约本就随进程消亡
                       ——内存态）、孤儿服务清场（``_reap_orphan_servers``：
                       PID 文件＋服务登记）。清理后规划器下 tick 自然重派＝
                       **重试一次**；本模块的账面规则给这次重试留凭据。
L3      喂修复环        三个停派窗（coordinator ``_op_facts`` 冻结＋投影
                       ``_pending`` 渲染、单源 ``phases/op_machine.py``）：
                       #51 量具窗 ``bench_failure_state``／#53 采集窗
                       ``prof_failure_state``／#57 净树门窗
                       ``gate_failure_state``。统一信箱收编留 S5d。
L4      BLOCKED 停泊     coordinator 熔断族：``MAX_KIND_FAILURES``（本模块的
                       账面服务它）／``PINGPONG_LIMIT``（对踢）／
                       ``MAX_QUEUED_PER_KIND``（排队积压——L1 长期不可得的
                       升格面）。
======  ============  =======================================================

**熔断计数只对 L4 累计**（本模块存在的理由）：``Coordinator._repeated_failures``
的 run 级失败账经 :func:`breaker_rows` 摘出 L1–L3——

* **L1 不产生失败行**（资源占用走 blocked 结果、行留队列），无账可摘——此为
  形式化声明。tick 内重试烧尽后落失败行的（典型 ``service.start`` 超时）＝
  已受过 L1 处置仍反复，按 L4 计，熔断护栏的既有语义不变
  （``test_loop_blocks_after_repeated_failures`` 钉着）。
* **L2 行按连簇摘首笔**：``dead_holder`` 是 Reconciler 判死的崩溃残留，不是
  内容失败——首笔是「清理重建后重试一次」的凭据；同簇第 2 笔起照烧（再死
  说明不是瞬态残留，升格 L4）。簇被任何非 L2 行打断即重开（上一簇的重试
  已经兑现过）。账面边界（unblock 快照／codeid 分界）先行过滤，幸存行里
  再算簇——解除后的新账自带新的重试凭据。
* **L3 族行整族摘出**：停派窗治理的 ``kind × error_class`` 族不进 run 级账
  ——各窗按自身身份键（量具指纹／采集指纹／现场章）停派递修法，run 级账
  混计会把换量具、换候选的旧纪元失败压到新纪元头上（真机形态：115 run B
  净树门三连拒直落熔断、agent 环结构性不可达——#57 窗落刀后本就归 L3，
  此处把 run 级账面对齐）。

**族判据单源**：bench／prof 族＝窗的 ``kind × error_class`` 面（身份章是窗在
族之上再加的键控，族属不需要它——旧纪元的行也是 L3 治理史，不是 L4 素材）；
gate 族＝整笔复用 ``om.gate_failure_state``（现场章就是它的键，复用即不漂移）。
常量从 ``op_machine`` import，不另抄字符串。

**诚实边界**（设计档 §6 原文照录）：买到的是「有界异常不停机」，非任意自愈
——停后 resume 仍须人发、外部抢卡无解。
"""

from __future__ import annotations

from typing import Any

from msagent.tuner_orchestrator.phases import op_machine as om
from msagent.tuner_orchestrator.phases.op_machine import (
    BENCH_ERROR_CLASS,
    GATE_ERROR_CLASS,
    PROF_ERROR_CLASS,
)

__all__ = [
    "L1_DEFERRED",
    "L2_CLEAN_REBUILD",
    "L3_REPAIR_LOOP",
    "L4_BLOCKED",
    "L2_ERROR_CLASSES",
    "breaker_rows",
    "classify_failure",
]

# 梯级名（事件/文档面统一词汇）
L1_DEFERRED = "L1"
L2_CLEAN_REBUILD = "L2"
L3_REPAIR_LOOP = "L3"
L4_BLOCKED = "L4"

# L2 判据（error_class 单键）：Reconciler 判死＝崩溃残留（协调器进程死在执行
# 途中，resume 后由 _fail_dead_tasks 落账）。它是「世界出了什么事」的记账，
# 不是「这个任务的内容失败了」——后者才有反复重试同一结果的熔断语义
L2_ERROR_CLASSES = frozenset({"dead_holder"})

# L3 族＝停派窗治理的 kind × error_class 面（常量单源自 op_machine）。
# op.baseline 的 build_failed 归 #51 量具窗族；op.msopprof 的 script_failed 归
# #53 采集窗族；op.baseline 的 environment 带现场章归 #57 净树门窗族——不带
# 章的 environment 失败没有窗认领，留在 L4（按 om.gate_failure_state 的判据）
_L3_FAMILIES: frozenset[tuple[str, str]] = frozenset(
    {
        ("op.baseline", BENCH_ERROR_CLASS),
        ("op.msopprof", PROF_ERROR_CLASS),
    }
)
_GATE_FAMILY: tuple[str, str] = ("op.baseline", GATE_ERROR_CLASS)


def classify_failure(row: dict[str, Any]) -> str:
    """入：失败任务行（``store.tasks_by_state("failed")`` 的原始形状）。
    出：梯级名。

    纯函数、按判据不按位置：L2＝``dead_holder``；L3＝停派窗族（bench/prof 按
    ``kind × error_class``，gate 整笔复用 ``om.gate_failure_state`` 的现场章
    判据）；其余＝L4。L1 不在此分类——它不产生失败行（见模块 docstring）。
    """
    error_class = str(row.get("error_class") or "")
    if error_class in L2_ERROR_CLASSES:
        return L2_CLEAN_REBUILD
    kind = str(row.get("kind") or "")
    if (kind, error_class) in _L3_FAMILIES:
        return L3_REPAIR_LOOP
    if (kind, error_class) == _GATE_FAMILY and _gate_claimed(row):
        return L3_REPAIR_LOOP
    return L4_BLOCKED


def breaker_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """入：同键（阶段×轮×动作）失败行——**已过调用方账面边界**（unblock 快照、
    codeid 分界）。出：计入 run 级熔断的行（只剩 L4）。

    摘出规则（模块 docstring 的账面条）：

    * L3 族行整族摘出；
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
        if level == L3_REPAIR_LOOP:
            continue
        kept.append(row)
    return kept


def _row_time(row: dict[str, Any]) -> str:
    """行的时序键——与三个停派窗同约定（ISO 时刻字典序即时序，无则空串沉底）。"""
    return str(row.get("finished_at") or row.get("created_at") or "")


def _gate_claimed(row: dict[str, Any]) -> bool:
    """行是否被 #57 净树门窗判据认领——整笔复用 ``om.gate_failure_state``。

    单行喂给它自己的轮号：它对每行过 ``kind``/``error_class``/``metrics`` 现场
    章三道判据，非 None 即认领。判据只有这一份，窗与梯共用，不漂移。
    """
    try:
        round_no = int(row.get("round_no") or 0)
    except (TypeError, ValueError):
        return False
    return om.gate_failure_state([row], round_no=round_no) is not None
