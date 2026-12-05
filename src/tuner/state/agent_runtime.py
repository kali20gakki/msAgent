"""各域 agent 运行态账（run 根 ``agent_runtime.md`` ＋ ``state/agent-runtime.json``）。

**定位**：给用户实时看的粗粒度账——每个 slot（kernel/serving/quant/hyperparam…）
恒只有一条最新状态：发车了（running）、正常交卷（delivered，带申报收益与提案
面）、异常退出（failed，带错误类与日志尾）。三面分工：

* ``agent_runtime.md``／``state/agent-runtime.json``——每 slot 一条，回答
  「每个 agent 现在怎么样了、收口时拿到的收益/错误是什么」；
* ``state.json`` 的 ``stages``——阶段进度面（进度账，progress.py）；
* ``events/events.jsonl``——逐事件完整审计流（本账**不复制**那个粒度，
  每条历史细节以事件流与 coordinator.db 为准）。

**单写者**：``domain.spawn``（发车＝running）与 ``domain.collect``（终态＝
delivered/failed）两个执行器是唯一写方。upsert 按 slot 键——同 slot 再次
调用覆盖旧条（旧调用的完整历史在事件流，本账只保最新态）。

**收益两列分记**：agent 的 ``claimed_summary`` 是**申报**（自报，非脊柱判定），
字段名与渲染文案都标注「声明」；脊柱侧实测只来自后置验证回执
（``post-run-verification/``，渲染时实时读盘）——两列不混。

**双落盘**：JSON 账（``state/agent-runtime.json``，机器可读真源）＋ Markdown
渲染（run 根 ``agent_runtime.md``，人读）。均原子写（rename 语义）。

**fail-soft**：账是善后不是结论——记录面的任何异常都吞掉，spawn/collect 的
结论先成立。
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tuner.state.artifacts import atomic_write_json, atomic_write_text

__all__ = [
    "AGENT_RUNTIME_FILE",
    "RECORD_FILE",
    "record_slot",
    "refresh",
    "render",
]

# Markdown 渲染件（run 根，用户实时查看的入口）
AGENT_RUNTIME_FILE = "agent_runtime.md"
# JSON 真源（state/ 下，与 budget-usage 等记账件同伴）
RECORD_FILE = "state/agent-runtime.json"

# 粗粒度状态词表：本账只回答三态。agent 自申报的细终态（completed/exhausted/
# needs_input…）放 ``agent_status`` 键，不在这里另立词表。
PHASES = ("running", "delivered", "failed")

_PHASE_TEXT = {
    "running": "运行中",
    "delivered": "交卷",
    "failed": "异常退出",
}

# 日志尾入账截断：账不是日志本体（完整日志在 spawn.stdout.log /
# spawn.stderr.log），够读者判断「死因方向」即可。
_TAIL_LIMIT = 800
_ERROR_LIMIT = 400


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def record_slot(run_dir: Path | str, slot: str, *, phase: str, **fields: Any) -> None:
    """upsert 一个 slot 的最新状态条目并重渲染 Markdown。

    入：``run_dir`` run 根、``slot`` 域槽位名（kernel 或域注册键）、``phase``
    粗粒度状态（:data:`PHASES`）、其余字段见下方字段面。出：无。任何异常
    吞掉（fail-soft——账是善后）。

    字段面（全部可选，缺席不出现在 JSON 条目里）：

    * ``workspace``／``result_name``——工作区与交卷件名（相对 run 根）；
    * ``attempt``——第几次发车（spawn_attempts 口径，含人工停机的发车号）；
    * ``agent_status``——agent 自申报终态（completed/partial/exhausted/
      needs_input/failed…）；
    * ``detail``——一行人话摘要；
    * ``proposals``／``proposals_rejected``——装载过的好支数与坏支账；
    * ``claimed_e2e_delta_pct``／``claimed_vs``——agent **申报**收益（非脊柱
      判定）与申报参照；
    * ``error_class``／``error``——错误类别与人话块（截断入账）；
    * ``kernel_exit``——kernel 退出报告的瘦身面（reason/message/
      last_completed_round/stop_source）；
    * ``stopped_by_human``——人工停机来源（在场＝该次死亡不占发车预算）；
    * ``stdout_tail``／``stderr_tail``——日志尾（截断入账）。
    """
    try:
        if phase not in PHASES:
            return
        path = Path(run_dir) / RECORD_FILE
        data: dict[str, Any] = {}
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                data = loaded
        except (OSError, ValueError):
            data = {}
        slots = data.get("slots")
        if not isinstance(slots, dict):
            slots = {}
            data["slots"] = slots
        entry: dict[str, Any] = {"slot": slot, "phase": phase}
        for key, value in fields.items():
            if value is not None and value != "":
                entry[key] = value
        entry["updated_at"] = _now()
        slots[slot] = entry
        data["run"] = data.get("run") or Path(run_dir).name
        data["updated_at"] = entry["updated_at"]
        atomic_write_json(path, data)
        atomic_write_text(Path(run_dir) / AGENT_RUNTIME_FILE, render(data, run_dir))
    except Exception:  # noqa: BLE001 — fail-soft：账不拦主流程
        return


def refresh(run_dir: Path | str, slot: str) -> None:
    """running 态的账面刷新：重读 JSON 账并重渲染 Markdown（不翻状态、
    不改字段）。collect 有界等待尽而进程仍活时调用——账面随 agent 内部
    进度（工作区 ``state.json``，agent 边干边写）实时更新「agent 内部
    进度」面。fail-soft 同 record_slot。"""
    try:
        path = Path(run_dir) / RECORD_FILE
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return
        atomic_write_text(Path(run_dir) / AGENT_RUNTIME_FILE, render(data, run_dir))
    except Exception:  # noqa: BLE001 — fail-soft：账不拦主流程
        return


# ---------------------------------------------------------------- 渲染


def render(data: dict[str, Any], run_dir: Path | str = "") -> str:
    """入：JSON 账对象、``run_dir``（非空时实时读后置验证回执补「脊柱实测」
    面）。出：Markdown 全文（每次全量重渲——账小，渲染廉价）。"""
    slots = data.get("slots")
    slots = slots if isinstance(slots, dict) else {}
    lines: list[str] = [
        "# Agent 运行态账",
        "",
        "> 每个 slot 恒一条最新状态（机器自动维护，同 slot 新调用覆盖旧条；",
        "> 历史调用细节在 events/events.jsonl 与 coordinator.db）。收益两列",
        "> 分记：「声明」＝agent 自报，未经脊柱判定；「脊柱实测」只来自",
        "> post-run-verification/ 的后置验证回执。",
        "",
        f"- run：{data.get('run') or '—'}",
        f"- 更新于：{data.get('updated_at') or '—'}",
        "",
        "| Slot | 状态 | 尝试 | 摘要 | 更新时间 |",
        "|---|---|---|---|---|",
    ]
    for slot in sorted(slots):
        entry = slots[slot] if isinstance(slots[slot], dict) else {}
        lines.append(
            f"| {slot} | {_phase_text(entry)} | {_attempt_text(entry)} |"
            f" {_summary(entry)} | {entry.get('updated_at') or '—'} |"
        )
    if not slots:
        lines.append("| （尚无记录） | — | — | — | — |")
    for slot in sorted(slots):
        entry = slots[slot] if isinstance(slots[slot], dict) else {}
        lines += _section(slot, entry, run_dir)
    return "\n".join(lines) + "\n"


def _phase_text(entry: dict[str, Any]) -> str:
    return _PHASE_TEXT.get(str(entry.get("phase") or ""), str(entry.get("phase") or "—"))


def _attempt_text(entry: dict[str, Any]) -> str:
    attempt = entry.get("attempt")
    if isinstance(attempt, int) and not isinstance(attempt, bool):
        return f"第 {attempt} 次"
    return "—"


def _summary(entry: dict[str, Any]) -> str:
    """表列「摘要」：一行人话（detail 截断兜底）。"""
    detail = str(entry.get("detail") or "").strip()
    if detail:
        return detail.replace("|", "\\|")[:80]
    return _phase_text(entry)


def _section(
    slot: str, entry: dict[str, Any], run_dir: Path | str
) -> list[str]:
    """一个 slot 的详情小节（按 phase 换读数面：交卷读申报/实测，异常读死因）。"""
    phase = str(entry.get("phase") or "")
    lines = [
        "",
        f"## {slot} — {_phase_text(entry)}",
        "",
        f"- 状态：{_phase_text(entry)}（{_attempt_text(entry)}尝试）",
    ]
    workspace = str(entry.get("workspace") or "")
    if workspace:
        result_name = str(entry.get("result_name") or "")
        tail = f"（交卷件：{result_name}）" if result_name else ""
        lines.append(f"- 工作区：`{workspace}`{tail}")
    lines += _agent_progress_lines(run_dir, workspace)
    if phase == "delivered":
        lines += _delivery_lines(entry, run_dir)
    elif phase == "failed":
        lines += _failure_lines(entry)
    else:
        detail = str(entry.get("detail") or "").strip()
        if detail:
            lines.append(f"- 说明：{detail}")
    return lines


def _agent_progress_lines(run_dir: Path | str, workspace: str) -> list[str]:
    """「agent 内部进度」面：直读 agent 按观察协议自写的 ``state.json``
    （工作区根，边干边写、atomic 落盘）——做到第几段、自述到哪一步。

    只搬运结构化事实，不做任何 LLM 总结（总结 agent 边干边已写进 message/
    stages/metrics）。文件缺席＝非观察协议域或旧 run——如实不渲染。
    running 时是实时进度；异常退出时是崩溃前最后一次 mutate 的死时现场
    （退出时 agent 做到了哪一步）。"""
    if not run_dir or not workspace:
        return []
    path = Path(run_dir) / workspace / "state.json"
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if not isinstance(state, dict):
        return []
    lines: list[str] = []
    stages = state.get("stages")
    if isinstance(stages, list) and stages:
        names = [str(item.get("id") or "?") if isinstance(item, dict) else "?" for item in stages]
        done = sum(
            1 for item in stages
            if isinstance(item, dict) and item.get("status") == "completed"
        )
        running = next(
            (str(item.get("id")) for item in stages
             if isinstance(item, dict) and item.get("status") == "running"),
            None,
        )
        current = str(state.get("current_stage") or "") or running
        bits = [f"进度 {done}/{len(stages)} 段"]
        if current:
            bits.append(f"当前段 {current}")
        lines.append("- agent 内部进度：" + " · ".join(bits)
                     + f"（{'/'.join(names)}）")
    message = str(state.get("message") or "").strip()
    if message:
        lines.append(f"- agent 自述：{message[:200]}")
    metrics = state.get("metrics")
    if isinstance(metrics, dict) and metrics:
        rendered = []
        for key, value in list(metrics.items())[:8]:
            if isinstance(value, float):
                rendered.append(f"{key}={value:.4g}")
            elif isinstance(value, (int, str)) and not isinstance(value, bool):
                rendered.append(f"{key}={value}")
        if rendered:
            lines.append("- agent 内部读数：" + " · ".join(rendered))
    status = str(state.get("execution_status") or "").strip()
    if status:
        lines.append(f"- agent 执行态：{status}")
    return lines


def _delivery_lines(
    entry: dict[str, Any], run_dir: Path | str
) -> list[str]:
    """交卷小节的读数面：agent 申报（声明列）＋脊柱后置验证（实测列）。"""
    lines: list[str] = []
    bits: list[str] = []
    agent_status = str(entry.get("agent_status") or "")
    if agent_status:
        bits.append(f"agent 申报 {agent_status}")
    proposals = entry.get("proposals")
    if isinstance(proposals, int) and not isinstance(proposals, bool):
        bits.append(f"提案 {proposals} 支")
    if bits:
        lines.append("- 交卷：" + " · ".join(bits))
    claimed = entry.get("claimed_e2e_delta_pct")
    if isinstance(claimed, (int, float)) and not isinstance(claimed, bool):
        claimed_vs = str(entry.get("claimed_vs") or "")
        ref = f"（vs {claimed_vs}）" if claimed_vs else ""
        lines.append(
            f"- **声明**收益：{float(claimed):+.2f}%{ref}"
            "——agent 自报，未经脊柱判定"
        )
    lines += _receipt_lines(run_dir, str(entry.get("slot") or ""))
    detail = str(entry.get("detail") or "").strip()
    if detail and not lines:
        lines.append(f"- 说明：{detail}")
    return lines


def _receipt_lines(run_dir: Path | str, slot: str) -> list[str]:
    """脊柱实测列：后置验证回执（``post-run-verification/``）里本 slot 的
    精度/吞吐读数。回执缺席＝后置验证未跑或未按 slot 记名——如实不渲染，
    不拿声明冒充实测。"""
    if not run_dir or not slot:
        return []
    root = Path(run_dir) / "post-run-verification"
    if not root.is_dir():
        return []
    lines: list[str] = []
    for directory in sorted(root.glob("*")):
        for item, label in (("accuracy", "精度"), ("performance", "吞吐")):
            try:
                receipt = json.loads(
                    (directory / f"{item}.json").read_text(encoding="utf-8")
                )
            except (OSError, ValueError):
                continue
            if not isinstance(receipt, dict):
                continue
            if str(receipt.get("slot") or "") != slot:
                continue
            if receipt.get("placeholder"):
                continue
            readings: list[str] = []
            status = str(receipt.get("status") or "")
            if status:
                readings.append(status)
            for key, unit in (("accuracy_pct", "%"), ("throughput_median", " token/s")):
                value = receipt.get(key)
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    readings.append(f"{float(value):.2f}{unit}")
            if readings:
                lines.append(
                    f"- **脊柱实测**（{label}，{directory.name}）："
                    + " · ".join(readings)
                )
    return lines


def _failure_lines(entry: dict[str, Any]) -> list[str]:
    """异常小节的读数面：错误类→死因→kernel 退出报告→人工停机→日志尾。"""
    lines: list[str] = []
    error_class = str(entry.get("error_class") or "")
    if error_class:
        lines.append(f"- 错误类：{error_class}")
    error = str(entry.get("error") or "").strip()
    if error:
        first = error.splitlines()[0].strip()
        lines.append(f"- 死因：{first[:200]}")
    kernel_exit = entry.get("kernel_exit")
    if isinstance(kernel_exit, dict):
        bits = [
            f"{key}={kernel_exit.get(key)}"
            for key in ("reason", "last_completed_round", "stop_source")
            if kernel_exit.get(key) is not None
        ]
        message = str(kernel_exit.get("message") or "").strip()
        if bits:
            lines.append("- kernel 退出报告：" + " · ".join(bits))
        if message:
            lines.append(f"  - 死因原文：{message[:300]}")
    stopped = str(entry.get("stopped_by_human") or "").strip()
    if stopped:
        lines.append(f"- 人工停机：{stopped}（该次死亡不占发车预算）")
    for key, label in (("stderr_tail", "stderr 尾"), ("stdout_tail", "stdout 尾")):
        tail = str(entry.get(key) or "").strip()
        if tail:
            lines.append(f"- {label}（截断，完整日志在工作区）：")
            lines.append("  ```")
            lines.extend(f"  {line}" for line in tail[-400:].splitlines())
            lines.append("  ```")
    detail = str(entry.get("detail") or "").strip()
    if detail and len(lines) <= 1:
        lines.append(f"- 说明：{detail}")
    return lines
