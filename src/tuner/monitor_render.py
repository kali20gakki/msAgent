"""ProgressSnapshot 的 rich 终端渲染（预期寿命短的一次性面，不追求优雅）。

与解析层（monitor.py）的交接只有 :class:`ProgressSnapshot`——本模块崩了不影响
run 与解析层；换渲染面（纯文本/未来 Claude 插件直接读 snapshot）时解析层原样
保留。
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, NamedTuple

from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from tuner.monitor import ProgressSnapshot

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
    "DOMAIN_KERNEL": "yellow",
    # 旧 run（收归前纪元）的相位字样——读侧容忍（渲染只认字面，不解释）
    "E_PRIME_REPROFILE": "yellow",
    "DOMAIN_QUANT": "magenta",
    "DOMAIN_HYPERPARAM": "magenta",
    "FINAL_BENCH": "cyan",
    "CLOSE": "green",
    "BLOCKED": "red",
}

_HIGHLIGHT_EVENTS = (
    "phase_decision",
    "kernel_brief_materialized",
    "kernel_result_materialized",
    "kernel_attempt_interrupted",
    "kernel_attempt_resumed",
    "run_stopped",
    "run_unblocked",
    "service_released",
    "op_baseline_result",
    "op_decision",
)


class _Budget(NamedTuple):
    """两段可伸缩面＋两段可压缩清单的行数预算（压帧的唯一旋钮面）。"""

    activity: int
    timeline_lines: int
    candidates: int
    output_lines: int | None = None


# 静态上限（无高度预算时用）与保底行数（预算再紧也留这么多，宁可让 rich 兜底
# 裁也不让面板空着——空面板看不出"是没数据还是被裁了"）
_ACTIVITY_MAX = 8
_TIMELINE_LINES_MAX = 24
_CANDIDATES_MAX = 4
_ACTIVITY_MIN = 2
_TIMELINE_LINES_MIN = 3


# 让位次序（压帧时按此逐档让）：活动feed 最啰嗦先让 → 热点/候选清单是
# 信息面可压 → 时间线是历史记录面（看「全貌」主要靠它）最后让
_SHRINK_ORDER = (
    ("output_lines", 2),
    ("activity", _ACTIVITY_MIN),
    ("candidates", 0),
    ("timeline_lines", _TIMELINE_LINES_MIN),
)


def snapshot_renderable(
    frame: ProgressSnapshot,
    *,
    height: int | None = None,
    console: Console | None = None,
) -> Any:
    """出一帧的 rich 可渲染组合（头部摘要＋运行中任务＋PRELUDE 卡＋kernel 面板
    ＋时间线）。

    给了 ``console``（或 ``height``）就**把整帧压进终端高度**：按
    :data:`_SHRINK_ORDER` 逐档让位，每档用 :meth:`Console.render_lines` 实测
    再收敛——手算 rich 的布局规则不可靠（面板边框、提示行、长行折行都会让
    估算偏小）。装不下的**显式报条数**，不靠 rich 的
    ``vertical_overflow="ellipsis"`` 裁成一个省略号：Live 是原地重绘，被裁掉
    的内容不在 scrollback 里，往上翻也找不回来（真机实锤：90×40 窗口抓屏正好
    40 行、末行就是 `...`，用户往下滚什么都没有）。

    都不给＝不排预算，按静态上限（测试与一次性打印用）。
    """
    if console is None and height is None:
        return _compose(frame, _static_budget())
    if console is not None:
        return _fitted(frame, console)
    return _compose(
        frame, _initial_budget(frame, max(1, int(height or 0) - _LIVE_HEADROOM))
    )


def _static_budget() -> _Budget:
    return _Budget(_ACTIVITY_MAX, _TIMELINE_LINES_MAX, _CANDIDATES_MAX)


def _compose(
    frame: ProgressSnapshot, budget: _Budget, console: Console | None = None
) -> Any:
    header = _header(frame)
    running_panel = _running_tasks_panel(frame)
    prelude_panel = _prelude_panel(frame)
    kernel_panel = _kernel_panel(frame, budget.activity, budget.candidates)
    timeline = _timeline(frame, budget.timeline_lines)
    parts = [header]
    if frame.round_budget is not None:
        from tuner.round_budget import progress_lines
        parts.append(Panel(Text("\n".join(progress_lines(frame.round_budget))), title="业务轮次"))
    if frame.token_usage is not None:
        from tuner.token_meter import display_lines
        token_lines = display_lines(frame.token_usage)
        if token_lines:
            parts.append(Panel(Text("\n".join(token_lines)), title="Token 预算"))
    if running_panel is not None:
        parts.append(running_panel)
    if prelude_panel is not None:
        parts.append(prelude_panel)
    if kernel_panel is not None:
        parts.append(kernel_panel)
    if frame.optix:
        state = frame.optix
        content = Text()
        content.append(f"执行：{state.get('execution_status', 'waiting')}\n")
        if state.get("read_status") == "last_valid":
            content.append("状态暂不可读，显示最近有效记录\n")
        stage = state.get("current_stage")
        stage_names = {"preparation": "准备", "baseline": "OptiX 基线", "search": "候选寻优",
                       "verification": "独立复测", "delivery": "交付"}
        content.append(f"阶段：{stage_names.get(stage, stage or '等待上报')}")
        # 步骤与计数紧跟阶段：同为「此刻在哪」，拆行会让面板在窄终端上先被裁掉
        current_step = state.get("current_step")
        if current_step:
            content.append(f" · 步骤 {current_step}")
        progress = state.get("step_progress")
        if isinstance(progress, dict):
            total = progress.get("total")
            if isinstance(total, int) and total > 0:
                unit = progress.get("unit")
                suffix = f" {unit}" if isinstance(unit, str) and unit else ""
                content.append(f"（{progress.get('completed')}/{total}{suffix}）")
        rows = state.get("stages")
        if isinstance(rows, list):
            marks = {"pending": "○", "running": "▶", "completed": "✓", "skipped": "－",
                     "failed": "×", "interrupted": "!"}
            labels = [
                f"{marks.get(row.get('status'), '?')}{stage_names.get(row.get('id'), row.get('id', '?'))}"
                for row in rows if isinstance(row, dict)
            ]
            if labels:
                content.append("\n" + "  ".join(labels))
            current = next((row for row in rows if isinstance(row, dict) and row.get("id") == stage), {})
            if current.get("source") == "model":
                content.append("\n阶段来源：Agent 上报")
        heartbeat = state.get("heartbeat_at")
        if heartbeat and state.get("execution_status") in {"starting", "running", "finalizing"}:
            try:
                age = (datetime.now(timezone.utc) - datetime.fromisoformat(heartbeat)).total_seconds()
                # 超过 30 秒才提示；按量级折成人话——历史上极端值会渲染成
                # 「心跳已 217780881 秒未更新」，对排障没有信息量
                if age >= 86400:
                    content.append("\n心跳已超过 1 天未更新，执行状态待确认")
                elif age >= 3600:
                    content.append(f"\n心跳已 {int(age // 3600)} 小时未更新，执行状态待确认")
                elif age >= 60:
                    content.append(f"\n心跳已 {int(age // 60)} 分钟未更新，执行状态待确认")
                elif age > 30:
                    content.append(f"\n心跳已 {int(age)} 秒未更新，执行状态待确认")
            except (TypeError, ValueError):
                content.append("\n心跳时间不可解析")
        if state.get("message"):
            content.append(f"\n说明：{state['message']}")
        observation = state.get("optix_observation") or {}
        if observation.get("baseline_available"):
            content.append("\nOptiX 基线：已记录")
        round_info = observation.get("last_round") or {}
        if round_info:
            purpose = round_info.get("purpose") or "用途未知"
            if round_info.get("purpose_source") == "prepared":
                purpose = f"计划:{purpose}"
            content.append(
                f"\n最近记录：第 {round_info.get('round')} 轮 · {round_info.get('candidate_id') or '-'}"
                f" · {purpose} · {round_info.get('candidate_status') or '-'}"
            )
            metrics = round_info.get("performance") or {}
            if metrics:
                content.append(
                    f"\n吞吐 {metrics.get('generate_speed', '-')} token/s"
                    f" · TTFT {metrics.get('time_to_first_token', '-')} s"
                    f" · TPOT {metrics.get('time_per_output_token', '-')} s"
                )
            if round_info.get("slo_violated") is True:
                content.append(" · SLO 未达标")
            if round_info.get("error"):
                content.append(f"\n错误：{round_info['error']}")
        if observation.get("best_candidate_id"):
            content.append(f"\n最佳候选：{observation['best_candidate_id']}")
        parts.append(Panel(content, title="OptiX 寻优", border_style="magenta"))
    if frame.kernel.recent_output:
        output = Text()
        for entry in frame.kernel.recent_output:
            output.append(entry["role"] + "\n", style="bold cyan")
            output.append(entry["text"] + "\n\n")
        if budget.output_lines is not None:
            output.rstrip()
            output_console = console or Console()
            lines = output.wrap(output_console, max(1, output_console.width - 4))
            if len(lines) > budget.output_lines:
                kept = max(1, budget.output_lines - 1)
                output = Text(
                    f"（省略 {len(lines) - kept} 行输出；完整内容见 agent-sdk 日志）\n",
                    style="dim italic",
                )
                output.append(Text("\n").join(lines[-kept:]))
        parts.append(Panel(output, title="Agent output", border_style="cyan"))
    parts.append(timeline)
    return Group(*parts)


# Live 重绘留白：rich 的 LiveRender 只在"严格高于"终端高度时才裁
# （live_render.py: ``if height > options.size.height``），所以压到"正好等于
# 终端高度"它不裁、整帧原样写满全屏——此时任何一次光标换行都让终端滚一行，
# 上面的面板被顶出屏幕、只剩最后一段（时间线）留着闪（真机实锤：用户看到
# 时间线跑到顶部占大半屏、上面的状态栏与调用栏全被吞、画面一闪一闪，且
# 没有省略号——正因为 rich 认为"没超"所以压根没裁）。留两行余量：一行给
# 换行滚动，一行给终端尺寸探测偏差（非 tty 时 rich 回落默认 25 行）。
_LIVE_HEADROOM = 2


def _measured_height(renderable: Any, console: Console) -> int:
    """出：``renderable`` 在该 console 宽度下的真实行数（含折行与边框）。"""
    try:
        return len(
            console.render_lines(
                renderable, console.options.update(height=None), pad=False
            )
        )
    except Exception:  # noqa: BLE001 - 量不出来就不收（宁可交 rich 兜底裁）
        return 0


def _fitted(frame: ProgressSnapshot, console: Console) -> Any:
    """按终端高度压帧：估算起步，按让位次序逐档收，每档实测收敛。"""
    limit = max(1, console.height - _LIVE_HEADROOM)
    budget = _initial_budget(frame, limit)
    renderable = _compose(frame, budget, console)
    for _ in range(24):
        over = _measured_height(renderable, console) - limit
        if over <= 0:
            return renderable
        for field, floor in _SHRINK_ORDER:
            current = getattr(budget, field)
            if current > floor:
                budget = budget._replace(
                    **{field: max(floor, current - over)}
                )
                break
        else:
            return renderable  # 各档都到保底仍装不下：交 rich 兜底裁
        renderable = _compose(frame, budget, console)
    return renderable


def _fixed_height(frame: ProgressSnapshot) -> int:
    """出：固定段占的行数（不含 kernel 活动feed 与时间线两段可伸缩面）。

    逐段按 :func:`snapshot_renderable` 的真实装配规则数——面板边框各 2 行、
    grid 每行 1 行。宽度导致的折行不计（估偏小由调用方的安全余量兜）。
    """
    total = 1  # 头部摘要
    if frame.running_tasks:
        total += 2 + len(frame.running_tasks)
    prelude = frame.prelude
    if prelude.baseline_median is not None:
        total += 2
        if prelude.baseline_median is not None:
            total += 1
    kernel = frame.kernel
    if kernel.workspace:
        total += 2 + 1  # 边框＋state 行
        if kernel.spawn_attempt is not None and kernel.spawn_attempt > 1:
            total += 1
        if kernel.published_round is not None:
            total += 1
        if kernel.interrupted:
            total += 2  # 死因行＋原文行（add_row 内含换行）
        if kernel.baseline_us is not None:
            total += 1
        total += len(
            [
                c
                for c in kernel.candidates[-_CANDIDATES_MAX:]
                if c.get("label") != "baseline"
            ]
        )
        if kernel.best_label:
            total += 1
        if kernel.stop_action:
            total += 1
        if kernel.turns_seen is not None:
            total += 1
        total += len(kernel.sdk_roles)
        detail = kernel.delivered
        if isinstance(detail, dict) and detail.get("status_detail"):
            total += 1
    total += 2  # 时间线边框
    return total


def _initial_budget(frame: ProgressSnapshot, height: int) -> _Budget:
    """入：``height`` 终端可用行数。出：起步预算（之后由 :func:`_fitted`
    实测收敛）。

    排序＝固定段 → 活动feed 保底 → 时间线吃剩余（时间线是历史记录面，看
    「全貌」主要靠它）→ 时间线吃到上限后把余量还给活动feed。清单两段起步
    按静态上限给，压不下去时由让位次序逐档收。
    """
    output_lines = 8 if frame.kernel.recent_output else 0
    spare = height - _fixed_height(frame) - 1  # 留 1 行安全余量（折行兜底）
    if output_lines:
        spare -= output_lines + 2
    has_activity = bool(frame.kernel.workspace and frame.kernel.recent_activity)
    if spare <= 0:
        # 固定段本身就装不下：可伸缩两段给保底，清单两段交让位次序收
        return _Budget(
            _ACTIVITY_MIN if has_activity else 0,
            _TIMELINE_LINES_MIN,
            _CANDIDATES_MAX,
            output_lines,
        )
    activity = min(_ACTIVITY_MIN, spare) if has_activity else 0
    timeline = min(_TIMELINE_LINES_MAX, spare - activity)
    if has_activity:
        activity = min(_ACTIVITY_MAX, activity + max(0, spare - activity - timeline))
    return _Budget(
        activity,
        max(_TIMELINE_LINES_MIN, timeline),
        _CANDIDATES_MAX,
        output_lines,
    )


def render_frame(console: Console, frame: ProgressSnapshot) -> None:
    """单帧渲染（无 Live 循环的场景：一次性打印当前状态）。"""
    console.print(snapshot_renderable(frame, console=console))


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
    """PRELUDE 基线读数与噪声带。"""
    prelude = frame.prelude
    if prelude.baseline_median is None:
        return None
    table = Table.grid(padding=(0, 1))
    table.add_column(style="dim", justify="right")
    table.add_column()
    band = (
        f" · noise band ±{prelude.noise_band_pct}%"
        if prelude.noise_band_pct is not None
        else ""
    )
    table.add_row("baseline", f"{prelude.baseline_median} qps{band}")
    return Panel(table, title="PRELUDE · baseline", border_style="cyan")


def _kernel_panel(
    frame: ProgressSnapshot,
    activity_budget: int = _ACTIVITY_MAX,
    candidates_budget: int = _CANDIDATES_MAX,
) -> Any:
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
    if kernel.spawn_attempt is not None and kernel.spawn_attempt > 1:
        table.add_row("attempt", f"第 {kernel.spawn_attempt} 次发车（前次已中断）")
    if kernel.published_round is not None:
        # 已发布轮次＝agent 自己落的检查点，也是续跑的接点；-1＝尚未过基线
        published = (
            f"第 {kernel.published_round} 轮"
            if kernel.published_round >= 0
            else "尚未发布基线"
        )
        table.add_row("checkpoint", published)
    if kernel.interrupted:
        reason = kernel.interrupted.get("reason") or "?"
        done = kernel.interrupted.get("last_completed_round")
        tail = f" · 续跑接第 {done + 1} 轮" if isinstance(done, int) and done >= 0 else ""
        source = kernel.interrupted.get("stop_source")
        table.add_row(
            "interrupted",
            f"{reason}{f'（{source}）' if source else ''}{tail}\n"
            f"{kernel.interrupted.get('message') or ''}",
        )
    if kernel.baseline_us is not None:
        table.add_row("baseline", f"{kernel.baseline_us} µs (kernel_avg)")
    for cand in kernel.candidates[-candidates_budget:] if candidates_budget else []:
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
        # 轮次进度＝已完成/预算（brief 的 process.budget.max_turns；缺席退裸
        # 计数）——分母在场才知道"42"离预算还有多远
        budget = (
            f"/{kernel.max_turns}"
            if isinstance(kernel.max_turns, int) and not isinstance(kernel.max_turns, bool)
            else ""
        )
        table.add_row(
            "sdk session", f"{kernel.turns_seen}{budget} turns · last tool: {tool}"
        )
    for role in kernel.sdk_roles:
        parent = role.get("parent_invocation_id")
        relation = f" · parent={str(parent)[:8]}" if parent else " · root"
        table.add_row("role", Text(f"{role['role']}:{role['invocation_id'][:8]} · {role['status']}{relation}"))
    for activity in kernel.recent_activity[-activity_budget:] if activity_budget else []:
        table.add_row("", Text(f"· {activity}", style="dim"))
    hidden = max(0, len(kernel.recent_activity) - activity_budget)
    if hidden:
        table.add_row("", Text(f"（上面还有 {hidden} 条更早活动）", style="dim italic"))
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
    elif rtype == "kernel_attempt_interrupted":
        attempt = payload.get("spawn_attempt")
        lines.append(
            f"{rtype}: {payload.get('reason') or '?'}"
            + (f" (attempt {attempt})" if attempt else ""),
            style="bold red",
        )
        done = payload.get("last_completed_round")
        bits = []
        if isinstance(done, int) and not isinstance(done, bool) and done >= 0:
            bits.append(f"已完成第 {done} 轮")
        if payload.get("human_required"):
            bits.append(f"需人工：{payload['human_required']}")
        if bits:
            lines.append(f"\n      {' · '.join(bits)}", style="dim italic")
    elif rtype == "kernel_attempt_resumed":
        attempt = payload.get("spawn_attempt")
        done = payload.get("resumed_from_round")
        start = (
            f"接第 {done + 1} 轮"
            if isinstance(done, int) and not isinstance(done, bool) and done >= 0
            else "从零重做"
        )
        lines.append(
            f"{rtype}: attempt {attempt or '?'} · {start}", style="bold yellow"
        )
    elif rtype == "run_stopped":
        lines.append(f"{rtype}: {payload.get('reason', '')}", style="bold red")
        detail = payload.get("detail")
        if detail:
            # 停泊文案是人接手的入口（算子 agent 中断的人话块可达数行）；
            # 时间线一行一条，逐行折成单行截断保版面，全文在 status／事件件里。
            folded = " / ".join(
                segment.strip()
                for segment in str(detail).splitlines()
                if segment.strip()
            )
            lines.append(f"\n      {_truncated(folded, 160)}", style="dim italic")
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


def _truncated(text: str, limit: int = 100) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _event_line_height(event: dict[str, Any]) -> int:
    """出：该事件渲染占的行数（带 detail/gate-miss 子行的占 2 行）。"""
    payload = event.get("payload")
    payload = payload if isinstance(payload, dict) else {}
    if str(event.get("type")) == "phase_decision" and payload.get("to"):
        if payload.get("detail"):
            return 2
        gates = payload.get("gate_results")
        if isinstance(gates, dict) and any(not ok for ok in gates.values()):
            return 2
    return 1


def _task_line_height(entry: Any) -> int:
    """出：该任务终结行渲染占的行数（失败带 error 原文的占 2 行）。"""
    return 2 if (entry.state != "succeeded" and entry.error) else 1


def _timeline(frame: ProgressSnapshot, line_budget: int = _TIMELINE_LINES_MAX) -> Any:
    """时间线：里程碑事件＋任务终结记录按时间戳合并。

    ``line_budget``＝可用行数（非条数——带子行的条目占 2 行）。从最新往回
    填到预算用尽，略去的**显式报条数**：Live 是原地重绘，被裁掉的内容不在
    scrollback 里，只给一个省略号等于让人对着翻不动的屏幕猜。
    """
    entries: list[tuple[str, Any, Any, int]] = [
        (str(event.get("ts") or ""), _render_event_line, event, _event_line_height(event))
        for event in frame.events
        if str(event.get("type")) in _HIGHLIGHT_EVENTS
    ]
    entries.extend(
        (
            str(entry.finished_at or ""),
            _render_task_history_line,
            entry,
            _task_line_height(entry),
        )
        for entry in frame.task_history
    )
    entries.sort(key=lambda item: item[0])

    chosen: list[tuple[str, Any, Any, int]] = []
    used = 0
    # 略去提示自己也占一行，可能要略时先留出来
    reserve = 1 if entries else 0
    for item in reversed(entries):
        if chosen and used + item[3] > max(1, line_budget - reserve):
            break
        chosen.append(item)
        used += item[3]
    chosen.reverse()

    lines = Text()
    dropped = len(entries) - len(chosen)
    if dropped:
        lines.append(f"（上面还有 {dropped} 条更早记录）\n", style="dim italic")
    for _, render, payload, _height in chosen:
        render(lines, payload)
    if not entries:
        lines.append("(awaiting highlight events…)", style="dim")
    return Panel(lines, title="timeline", border_style="dim")



def live(console: Console | None = None) -> tuple[Console, Any]:
    """出： ``(console, live)``——调用方在循环里 ``live.update(renderable)``。"""
    console = console or Console()
    live = Live(console=console, refresh_per_second=2, screen=False)
    return console, live
