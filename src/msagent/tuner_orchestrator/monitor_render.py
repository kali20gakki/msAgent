"""ProgressSnapshot 的 rich 终端渲染（预期寿命短的一次性面，不追求优雅）。

与解析层（monitor.py）的交接只有 :class:`ProgressSnapshot`——本模块崩了不影响
run 与解析层；换渲染面（纯文本/未来 Claude 插件直接读 snapshot）时解析层原样
保留。
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from msagent.tuner_orchestrator.monitor import ProgressSnapshot

__all__ = [
    "render_frame",
    "snapshot_renderable",
]

# 相位在时间线上的高亮色（按相位族着色，读一眼分清大阶段）
_PHASE_STYLES = {
    "INIT": "dim",
    "PREFLIGHT": "cyan",
    "BASELINE": "cyan",
    "PROFILE": "cyan",
    "E_PRIME_REPROFILE": "yellow",
    "F_DISTILL": "yellow",
    "G_PLAN": "yellow",
    "OPERATOR_TUNING": "magenta",
    "REDEPLOY": "magenta",
    "E2E_VALIDATE": "magenta",
    "DECIDE": "magenta",
    "ROLLBACK": "red",
    "CLOSE": "green",
    "BLOCKED": "red",
}

_HIGHLIGHT_EVENTS = (
    "phase_decision",
    "kernel_brief_materialized",
    "kernel_result_materialized",
    "kernel_impl_notice",
    "run_stopped",
    "run_unblocked",
    "service_released",
    "op_baseline_result",
    "op_decision",
)


def snapshot_renderable(frame: ProgressSnapshot) -> Any:
    """出一帧的 rich 可渲染组合（头部摘要＋运行中任务＋PRELUDE 卡＋kernel 面板
    ＋时间线）。"""
    header = _header(frame)
    running_panel = _running_tasks_panel(frame)
    prelude_panel = _prelude_panel(frame)
    kernel_panel = _kernel_panel(frame)
    timeline = _timeline(frame)
    parts = [header]
    if running_panel is not None:
        parts.append(running_panel)
    if prelude_panel is not None:
        parts.append(prelude_panel)
    if kernel_panel is not None:
        parts.append(kernel_panel)
    parts.append(timeline)
    return Group(*parts)


def render_frame(console: Console, frame: ProgressSnapshot) -> None:
    """单帧渲染（无 Live 循环的场景：一次性打印当前状态）。"""
    console.print(snapshot_renderable(frame))


def _header(frame: ProgressSnapshot) -> Any:
    text = Text()
    text.append("tuner run ", style="bold")
    text.append(frame.run_dir or "-", style="dim")
    if frame.stopped:
        text.append(f"  ·  ⏹ {frame.stopped}", style="bold red")
    elif frame.phase:
        style = _PHASE_STYLES.get(frame.phase, "white")
        text.append(f"  ·  {frame.phase}", style=f"bold {style}")
        if frame.round_no is not None:
            text.append(f" (round {frame.round_no})", style="dim")
    return text


def _elapsed_text(started_at: str | None) -> str:
    """入：ISO 时间戳字符串（``_now()`` 落盘形，恒带 tz）。出：到现在的
    人读耗时（解析失败/缺席＝空串，降级不拦渲染）。"""
    if not started_at:
        return ""
    try:
        started = datetime.fromisoformat(started_at)
    except ValueError:
        return ""
    delta = datetime.now(timezone.utc) - started
    seconds = max(0, int(delta.total_seconds()))
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h{minutes}m"
    if minutes:
        return f"{minutes}m{seconds}s"
    return f"{seconds}s"


def _running_tasks_panel(frame: ProgressSnapshot) -> Any:
    """运行中任务卡：DB 直读的 ``state='running'`` 任务行——填补长阶段里
    事件流只记里程碑、中途空窗看不到"现在在跑什么"的缺口。"""
    tasks = frame.running_tasks
    if not tasks:
        return None
    table = Table.grid(padding=(0, 1))
    table.add_column(style="dim", justify="right")
    table.add_column()
    for task in tasks:
        elapsed = _elapsed_text(task.started_at)
        suffix = f" · {elapsed}" if elapsed else ""
        attempt = f" (attempt {task.attempt})" if task.attempt > 1 else ""
        table.add_row("running", f"{task.kind}{attempt}{suffix}")
    return Panel(table, title="running now", border_style="green")


def _prelude_panel(frame: ProgressSnapshot) -> Any:
    """PRELUDE 交付卡：run 级 baseline 读数＋profiling 热点 Top-N。"""
    prelude = frame.prelude
    if prelude.baseline_median is None and not prelude.hotspots:
        return None
    table = Table.grid(padding=(0, 1))
    table.add_column(style="dim", justify="right")
    table.add_column()
    if prelude.baseline_median is not None:
        band = (
            f" · noise band ±{prelude.noise_band_pct}%"
            if prelude.noise_band_pct is not None
            else ""
        )
        table.add_row("baseline", f"{prelude.baseline_median} qps{band}")
    if prelude.hotspots:
        rows = prelude.hotspots[:5]
        for index, entry in enumerate(rows, start=1):
            name = str(entry.get("name") or entry.get("operator") or "?")
            score = entry.get("score_pct")
            score_text = f"{score}%" if score is not None else "?"
            table.add_row(f"hot {index}", f"{name} · {score_text}")
    return Panel(table, title="PRELUDE · baseline / profile", border_style="cyan")


def _kernel_panel(frame: ProgressSnapshot) -> Any:
    kernel = frame.kernel
    if not kernel.workspace:
        return None
    table = Table.grid(padding=(0, 1))
    table.add_column(style="dim", justify="right")
    table.add_column()

    if not kernel.brief_materialized and not kernel.spawned:
        table.add_row("state", "waiting for kernel brief")
    else:
        state_bits = []
        if kernel.brief_materialized:
            state_bits.append("brief ✓")
        if kernel.spawned:
            state_bits.append("agent spawned")
        if kernel.delivered is not None:
            status = kernel.delivered.get("status")
            state_bits.append(f"delivered: {status}")
        table.add_row("state", " · ".join(state_bits) or "starting")
    if kernel.baseline_us is not None:
        table.add_row("baseline", f"{kernel.baseline_us} µs (kernel_avg)")
    for cand in kernel.candidates[-4:]:
        if cand.get("label") == "baseline":
            continue
        mark = "✓" if cand.get("ok") else "✗"
        precision = "✓" if cand.get("precision_pass") else "✗"
        avg = cand.get("kernel_avg_us")
        avg_text = f"{avg} µs" if avg is not None else "?"
        table.add_row(
            str(cand.get("label", "?")),
            f"{mark} ok · precision {precision} · {avg_text}",
        )
    if kernel.best_label:
        no_gain = kernel.consecutive_no_gain
        no_gain_text = f" · no_gain streak {no_gain}" if no_gain else ""
        table.add_row("selection", f"best={kernel.best_label}{no_gain_text}")
    if kernel.stop_action:
        table.add_row("stop verdict", kernel.stop_action)
    if kernel.turns_seen is not None:
        tool = kernel.last_tool or "-"
        table.add_row("sdk session", f"{kernel.turns_seen} turns · last tool: {tool}")
    for activity in kernel.recent_activity[-8:]:
        table.add_row("", Text(f"· {activity}", style="dim"))
    detail = kernel.delivered
    if isinstance(detail, dict):
        status_detail = detail.get("status_detail")
        if status_detail:
            table.add_row("status_detail", str(status_detail))

    title = (
        f"KERNEL agent · c{kernel.macro_cycle}-r{kernel.invocation_no}"
        if kernel.invocation_no
        else "KERNEL agent"
    )
    return Panel(table, title=title, border_style="yellow")


def _render_event_line(lines: Text, event: dict[str, Any]) -> None:
    rtype = str(event.get("type") or "?")
    payload = event.get("payload")
    payload = payload if isinstance(payload, dict) else {}
    ts = str(event.get("ts") or "")[11:19]
    target = payload.get("to")
    style = _PHASE_STYLES.get(str(target or ""), "") if target else ""
    lines.append(f"{ts} ", style="dim")
    if rtype == "phase_decision" and target:
        lines.append(f"{rtype} → {target}", style=style or "white")
        reason = payload.get("reason")
        if reason:
            lines.append(f" ({reason})", style="dim")
        detail = payload.get("detail")
        if detail:
            lines.append(f"\n      {detail}", style="dim italic")
        else:
            gates = payload.get("gate_results")
            missed = (
                [name for name, ok in gates.items() if not ok]
                if isinstance(gates, dict)
                else []
            )
            if missed:
                lines.append(
                    f"\n      gate miss: {', '.join(missed)}", style="dim italic"
                )
    elif rtype in ("kernel_brief_materialized", "kernel_result_materialized"):
        lines.append(rtype, style="bold yellow")
        extra = payload.get("invocation_no") or payload.get("status")
        if extra is not None:
            lines.append(f" [{extra}]", style="dim")
    elif rtype == "kernel_impl_notice":
        lines.append(rtype, style="bold red")
        lines.append("  ⚠ 冻结 internal 面——新 run 请注册 kernel impl=agent", style="red")
    elif rtype == "run_stopped":
        lines.append(f"{rtype}: {payload.get('reason', '')}", style="bold red")
    elif rtype in ("op_baseline_result", "op_decision"):
        # 老弧（internal）信号：新形态 run（impl=agent）里永不出现——
        # 只在观察 internal 老 run 目录时在场，弱化展示不占主形态视觉
        lines.append(f"{rtype} (老弧信号)", style="dim")
        reason = payload.get("reason") or payload.get("result")
        if reason is not None:
            lines.append(f" · {reason}", style="dim")
    else:
        lines.append(rtype, style="white")
        reason = payload.get("reason") or payload.get("result")
        if reason is not None:
            lines.append(f" · {reason}", style="dim")
    lines.append("\n")


def _render_task_history_line(lines: Text, entry: Any) -> None:
    """任务级起止没有里程碑事件——这是 running now 消失那一刻唯一能补上
    "刚跑完的是什么、结果如何"的来源（见 monitor.TaskHistoryEntry）。"""
    ts = str(entry.finished_at or "")[11:19]
    lines.append(f"{ts} ", style="dim")
    ok = entry.state == "succeeded"
    mark = "✓" if ok else "✗"
    style = "green" if ok else "bold red"
    attempt = f" (attempt {entry.attempt})" if entry.attempt > 1 else ""
    lines.append(f"task {mark} {entry.kind}{attempt}", style=style)
    if not ok and entry.error:
        lines.append(f"\n      {_truncated(entry.error)}", style="dim italic")
    lines.append("\n")


def _truncated(text: str, limit: int = 160) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _timeline(frame: ProgressSnapshot) -> Any:
    entries: list[tuple[str, Any, Any]] = [
        (str(event.get("ts") or ""), _render_event_line, event)
        for event in frame.events
        if str(event.get("type")) in _HIGHLIGHT_EVENTS
    ]
    entries.extend(
        (str(entry.finished_at or ""), _render_task_history_line, entry)
        for entry in frame.task_history
    )
    entries.sort(key=lambda item: item[0])
    lines = Text()
    for _, render, payload in entries[-18:]:
        render(lines, payload)
    if not entries:
        lines.append("(awaiting highlight events…)", style="dim")
    return Panel(lines, title="timeline", border_style="dim")



def live(console: Console | None = None) -> tuple[Console, Any]:
    """出： ``(console, live)``——调用方在循环里 ``live.update(renderable)``。"""
    console = console or Console()
    live = Live(console=console, refresh_per_second=2, screen=False)
    return console, live
