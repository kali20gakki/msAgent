"""Token 预算停牌(token_budget_design.md):编排器侧的停牌标记与判定。

三梯中的梯 2 主路径——超限时**编排器**向超限 invocation 的工作区落
``token_stop.json``(reap_mark 锚定,与 ``stopped-by.json`` 同一条纪律),
entry 侧看门狗(token_stop_watchdog,域 agent 入口)轮询标记、调 SDK
``interrupt()`` 中断会话、走中断收尾:
ResultMessage ``terminal_reason=aborted_streaming`` 即中断签名。

梯 3(硬梯背书)在编排器侧:停牌标记落下后,collect 的轮询环里给宽限窗
(缺省 ``TOKEN_STOP_GRACE_S``,对齐 CLOSE_AGENT_GRACE_S 品格),窗尽进程
还在 → 交既有 ``kernel_stop`` 收队梯;窗内退出的绝不升级。

纪律:
- 判定只吃 ``state/token-usage.json`` 的预算面(meter 是权威);账面失明
  (``meter_error``)时**不点火**——探针故障≠世界故障,与 world_checks 的
  fail-open 同立场:宁可不杀,不可错杀。
- 标记只认「当前在飞的那次发车」(reap_mark 锚定)——重试换号后旧标记
  不冒充;编排器幂等:已落标记不重写(内容不变),不重复发事件。
- 停牌死是**预算控制动作**,不是失败模式:collect 侧按 ``stopped_by_human``
  同款豁免(发车预算退款、熔断过滤),豁免语义经既有链路自动继承。
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from tuner.state.artifacts import atomic_write_json


def _iso(now: float | None = None) -> str:
    from datetime import UTC, datetime
    return datetime.fromtimestamp(time.time() if now is None else now, UTC).isoformat()

# 停牌标记文件名(workspace 级,与 stopped-by.json 同目录同纪律)
STOP_FILE_NAME = "token_stop.json"
# 停牌来源(写入 stopped-by.json 豁免链的 source 值;stop_source 同值)
STOP_SOURCE = "token_budget"

# 宽限窗(秒):标记落下载入进程侧看门狗→interrupt→收尾的整段时间预算。
# 对齐 CLOSE_AGENT_GRACE_S(40s)与 --grace 停机预算的品格——人已表态(预算
# 控制),窗口给的是「优雅收尾」的机会而不是无限等待。
TOKEN_STOP_GRACE_S = 60.0


def budget_face(run_dir: Path) -> dict | None:
    """出:token-usage.json 的预算面;不可读/无预算面＝None(判定方不点火)。"""
    try:
        data = json.loads((Path(run_dir) / "state" / "token-usage.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    if data.get("meter_error"):
        return None  # 计量失明:不点火(宁可不杀,不可错杀)
    face = data.get("budget")
    return face if isinstance(face, dict) else None


def should_stop(run_dir: Path) -> bool | dict:
    """出:超限判定。True/False/标记(带 role 上下文)。

    双信号:
    - **真值信号**:`spent_tokens`(meter 活账,含真值补账与在飞派生值)≥
      生效额——逐消息/已收口链路的主要路径;
    - **下界信号**(仅零逐消息链路激活):`lower_bound_spent_tokens`(零逐
      消息会话的逐轮上下文重读下界外推)≥ 生效额——「预算 30k 烧到 10.5M
      才停」的缺口补全:宁早停(误杀可豁免重发),不放烧(不可追回)。
    停牌收口时 ResultMessage 携带该会话精确真值——interrupt 触发的
    停牌天然构成一次外推/真值对账,meter 在 reconcile 面记差值供调参。

    账面缺场(还没起 agent)或失明一律 False——停牌判定永远 fail-open。
    """
    face = budget_face(run_dir)
    if not face:
        return False
    effective = face.get("effective_tokens")
    spent = face.get("spent_tokens")
    if effective is None or spent is None:
        return False
    if spent >= effective:
        return {"exhausted": True, "spent_tokens": spent,
                 "effective_tokens": effective, "signal": "metered"}
    lower_bound = face.get("lower_bound_spent_tokens")
    if lower_bound is not None and lower_bound >= effective:
        return {"exhausted": True, "spent_tokens": lower_bound,
                 "effective_tokens": effective, "signal": "lower_bound"}
    return False


def mark_stop(run_dir: Path, workspace: Path, reap_mark: str, slot: str,
              *, now: float | None = None, verdict: dict | None = None) -> dict | None:
    """向超限 invocation 的工作区落停牌标记(幂等:已存在不重写)。

    入参 ``verdict`` 是 :func:`should_stop` 的判定结果——**外推对账快照**
    定格在标记落盘这一刻(触发停牌时的 spent/lower_bound 值),ResultMessage
    真值到达时 meter 与这份快照比对(误差率落 reconcile 面),不再拿真值
    落地后被污染的外推面比对。

    出:标记内容(新落或既有);workspace 不可写＝None(fail-open——硬梯
    兜底路径还在,不因标记失败拦判定)。
    """
    workspace = Path(workspace)
    path = workspace / STOP_FILE_NAME
    try:
        if path.is_file():
            existing = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(existing, dict) and existing.get("reap_mark") == reap_mark:
                return existing
        marker = {
            "source": STOP_SOURCE,
            "reap_mark": reap_mark,
            "slot": slot,
            "ts": _iso(now),
        }
        if isinstance(verdict, dict):
            # 对账快照:触发停牌时的判定依据(signal 说明谁点的火)
            marker["signal"] = verdict.get("signal")
            marker["spent_tokens_at_stop"] = verdict.get("spent_tokens")
            marker["effective_tokens"] = verdict.get("effective_tokens")
        atomic_write_json(path, marker)
        return marker
    except (OSError, ValueError):
        return None


def read_stop(workspace: Path, reap_mark: str) -> dict | None:
    """出:本发车的停牌标记(锚定失效＝None)。entry 侧看门狗读这个。"""
    try:
        marker = json.loads((Path(workspace) / STOP_FILE_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(marker, dict) or marker.get("reap_mark") != reap_mark:
        return None
    return marker


def clear_stop(workspace: Path) -> None:
    """修订预算后续跑前清旧标记(重发车自然换号,此为显式兜底)。"""
    try:
        (Path(workspace) / STOP_FILE_NAME).unlink()
    except OSError:
        pass
