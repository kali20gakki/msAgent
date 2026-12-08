"""run 进度的实时观察面（解析/关联层）：事件流尾随 + kernel 内环产物探测。

只读外挂——tail ``events/events.jsonl``（append-only，seq 游标续读）、按事件
定位 kernel 工作区、探测 agent-sdk 会话 trace 与 kernel agent 内环产物
（evidence/ 树），产出一个渲染无关的 :class:`ProgressSnapshot`。不写 run 目录
任何文件、不派任务、不进 agent 内存态（黑盒不可见纪律：只消费 agent 自己
落盘的对外可见件）。

数据源三层（按存在性自适应、零实现分支）：

* 脊柱事件层（恒在）：相位切换/任务行/决策路由/kernel 边界面事件；
* SDK 会话 trace 层（kernel_agent_entry 调起恒在）：
  ``agent-sdk/invocations/<hash>/events.jsonl`` 逐工具调用；
* 内环产物层（kernel agent 真跑内环时逐件落盘）：
  ``kernel/c{cycle}-r{invocation}/evidence/`` 的 validation/selection/
  iteration_log/stop verdict/restore 五段。
"""

from __future__ import annotations

import json
import hashlib
import sqlite3
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

__all__ = [
    "KernelFlow",
    "PreludeFacts",
    "ProgressSnapshot",
    "RunMonitor",
    "RunningTask",
    "TaskHistoryEntry",
]

_KERNEL_RESULT_NAME = "kernel_result.json"
_EVIDENCE = "evidence"
_TESTS = "tests"


@dataclass
class RunningTask:
    """DB tasks 表里当前 ``state='running'`` 的一行（事件流只记里程碑，任务
    执行态只在 DB 里——长阶段静默窗期间唯一能看到"现在在跑什么"的来源）。"""

    task_id: str = ""
    kind: str = ""
    phase: str = ""
    round_no: int = 0
    attempt: int = 1
    started_at: str | None = None


@dataclass
class TaskHistoryEntry:
    """DB tasks 表里已终结（``succeeded``/``failed``）的一行。

    事件流不记任务级起止——里程碑事件只在相位切换/决策路由时落，普通任务
    （service.stop/domain.spawn/bench.perf…）跑完不产生任何里程碑。running
    now 面板（:class:`RunningTask`）只显示"正在跑"，任务终结的瞬间那一行
    就从表里消失；不补这层，timeline 里永远看不到"刚才这个任务跑完了、
    结果怎样"——两个面板合起来仍有一段进度凭空消失的空窗。
    """

    task_id: str = ""
    kind: str = ""
    phase: str = ""
    round_no: int = 0
    attempt: int = 1
    state: str = ""
    error: str = ""
    started_at: str | None = None
    finished_at: str | None = None


@dataclass
class KernelFlow:
    """kernel agent 内环五段的单帧状态（工作区视角）。"""

    workspace: str = ""
    invocation_no: int = 0
    macro_cycle: int = 0
    brief_materialized: bool = False
    spawned: bool = False
    baseline_us: float | None = None
    candidates: list[dict[str, Any]] = field(default_factory=list)
    best_label: str = ""
    consecutive_no_gain: int | None = None
    stop_action: str = ""
    restored_label: str = ""
    turns_seen: int | None = None
    max_turns: int | None = None
    last_tool: str = ""
    recent_activity: list[str] = field(default_factory=list)
    sdk_roles: list[dict[str, Any]] = field(default_factory=list)
    recent_output: list[dict[str, str]] = field(default_factory=list)
    delivered: dict[str, Any] | None = None
    spawn_attempt: int | None = None
    published_round: int | None = None
    interrupted: dict[str, Any] | None = None


@dataclass
class PreludeFacts:
    """PRELUDE 段的交付卡数据（run 级 baseline 读数）。"""

    baseline_median: float | None = None
    noise_band_pct: float | None = None


@dataclass
class ProgressSnapshot:
    """一帧渲染无关的进度状态（渲染层只吃它，不知道文件长什么样）。"""

    run_dir: str = ""
    phase: str = ""
    round_no: int | None = None
    events: list[dict[str, Any]] = field(default_factory=list)
    agent_sessions: list[dict[str, Any]] = field(default_factory=list)
    prelude: PreludeFacts = field(default_factory=PreludeFacts)
    kernel: KernelFlow = field(default_factory=KernelFlow)
    optix: dict[str, Any] | None = None
    running_tasks: list[RunningTask] = field(default_factory=list)
    task_history: list[TaskHistoryEntry] = field(default_factory=list)
    stopped: str = ""
    round_budget: dict[str, Any] | None = None
    token_usage: dict[str, Any] | None = None

    def key_lines(self) -> list[str]:
        """出：人可读的摘要行集（纯文本渲染的最小面，供调试与纯终端）。"""
        lines = []
        from tuner.round_budget import progress_lines
        lines.extend(progress_lines(self.round_budget))
        from tuner.token_meter import display_lines
        lines.extend(display_lines(self.token_usage))
        if self.phase:
            lines.append(f"phase: {self.phase} (round {self.round_no})")
        if self.optix:
            lines.append(f"optix: {self.optix.get('execution_status', 'waiting')} · {self.optix.get('current_stage') or '等待上报'}")
        for task in self.running_tasks:
            lines.append(
                f"running: {task.kind} (attempt {task.attempt}) since {task.started_at}"
            )
        for entry in self.task_history[-5:]:
            mark = "ok" if entry.state == "succeeded" else "FAIL"
            lines.append(f"done[{mark}]: {entry.kind} at {entry.finished_at}")
        p = self.prelude
        if p.baseline_median is not None:
            band = f" ±{p.noise_band_pct}%" if p.noise_band_pct is not None else ""
            lines.append(f"baseline: {p.baseline_median}{band}")
        k = self.kernel
        if k.workspace:
            flags = []
            if k.brief_materialized:
                flags.append("brief✓")
            if k.spawned:
                flags.append("spawned")
            if k.baseline_us is not None:
                flags.append(f"baseline {k.baseline_us}us")
            if k.best_label:
                flags.append(f"best={k.best_label}")
            if k.stop_action:
                flags.append(f"stop:{k.stop_action}")
            if k.delivered is not None:
                flags.append(f"delivered:{k.delivered.get('status')}")
            lines.append(f"kernel: c{k.macro_cycle}-r{k.invocation_no} " + " ".join(flags))
            for cand in k.candidates[-3:]:
                lines.append(
                    f"  {cand.get('label', '?')}: ok={cand.get('ok')} "
                    f"avg_us={cand.get('kernel_avg_us')} precision={cand.get('precision_pass')}"
                )
            for activity in k.recent_activity[-5:]:
                lines.append(f"  · {activity}")
        for session in self.agent_sessions:
            lines.append(
                f"agent[{session.get('role', '?')}]: {session.get('state', '?')}"
                f" turns={session.get('turns')}"
            )
        if self.stopped:
            lines.append(f"STOP: {self.stopped}")
        return lines


def _load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


_ACTIVITY_TEXT_LIMIT = 72


def _truncated(text: str, limit: int = _ACTIVITY_TEXT_LIMIT) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _activity_entries(kind: str, value: dict[str, Any]) -> list[tuple[str, str | None]]:
    """入：trace 一条记录的 ``type``/``value``。出：``(描述行, 工具名或 None)``
    列表（零到多条——一条 AssistantMessage 可能同时含文本与多个工具调用）。

    消息族（AssistantMessage/UserMessage）的实际操作嵌在 ``value.content``
    列（ToolUseBlock/TextBlock/ToolResultBlock 的 ``asdict()`` 形，按键形
    识别——原生消息体没有顶层 kind 字段，只能按内容形状猜块类型）。

    同一次工具调用可能同时有消息块和 hook；调用方按 tool_use_id 去重，
    旧 trace 缺少标识时优先消息块。原生子角色通常只有自身 hook，仍须展示。
    """
    entries: list[tuple[str, str | None]] = []
    if kind == "AssistantMessage":
        for block in value.get("content") or []:
            if not isinstance(block, dict):
                continue
            name = block.get("name")
            if isinstance(name, str) and name and "input" in block:
                args = block.get("input")
                hint = _truncated(json.dumps(args, ensure_ascii=False)) if isinstance(args, dict) else ""
                entries.append((f"tool_use {name} {hint}".rstrip(), name))
            elif isinstance(block.get("text"), str) and block["text"].strip():
                entries.append((f"text: {_truncated(block['text'])}", None))
    elif kind == "UserMessage":
        for block in value.get("content") or []:
            if not isinstance(block, dict) or "tool_use_id" not in block:
                continue
            mark = "error" if block.get("is_error") else "ok"
            content = block.get("content")
            preview = _truncated(content) if isinstance(content, str) else ""
            entries.append((f"tool_result {mark} {preview}".rstrip(), None))
    elif kind in ("tool_result", "tool_failure"):
        mark = "error" if kind == "tool_failure" else "ok"
        detail = _truncated(str(value.get("tool_response") or value.get("error") or ""))
        entries.append((f"tool_result {mark} {value.get('tool_name', '')} {detail}".rstrip(), None))
    elif kind == "skills_loaded":
        entries.append(("skills: " + ", ".join(value.get("skills", [])), None))
    elif kind == "native_subagent_stop":
        text = _answer_text(value.get("last_assistant_message"))
        if text:
            entries.append((f"text: {_truncated(text)}", None))
    elif kind in ("application_tool", "tool_request"):
        name = value.get("name")
        if isinstance(name, str) and name:
            args = value.get("input")
            hint = _truncated(json.dumps(args, ensure_ascii=False)) if isinstance(args, dict) else ""
            entries.append((f"tool_use {name} {hint}".rstrip(), name))
    elif kind in ("application_result", "tool_error"):
        name = value.get("name")
        label = "tool_error" if kind == "tool_error" else "tool_result ok"
        detail = _truncated(str(value.get("error") or value.get("result") or ""))
        entries.append((f"{label} {name or ''} {detail}".strip(), None))
    return entries


def _answer_text(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    try:
        data = json.loads(value)
    except ValueError:
        return value
    text = data.get("text") if isinstance(data, dict) else None
    return text if isinstance(text, str) else value


class RunMonitor:
    """一个 run 的只读观察器：增量吃事件、按需探测产物，出 snapshot。

    用法：循环里反复调 :meth:`poll`；每次 poll 只读新增事件行（游标续读）＋
    重探当前活跃 kernel 工作区（内环产物是小文件，整读无害）。
    """

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = Path(run_dir).resolve()
        self.events_path = self.run_dir / "events" / "events.jsonl"
        self._seq_cursor = 0
        self._recent: list[dict[str, Any]] = []
        self._phase = ""
        self._round_no: int | None = None
        self._agent_sessions: dict[str, dict[str, Any]] = {}
        self._stopped = ""
        self._kernel: KernelFlow = KernelFlow()
        self._prelude: PreludeFacts = PreludeFacts()
        self._sdk_cache: dict[Path, tuple[tuple[int, int], list[dict]]] = {}
        self._optix_last: tuple[str, dict[str, Any]] | None = None
        self._hyperparam_entered_at: float | None = None
        self._prelude_done = False
        self._db_path = self.run_dir / "state" / "coordinator.db"

    # ------------------------------------------------------------ 事件层

    def poll(self) -> ProgressSnapshot:
        """出：当前帧。增量 tail 事件流，然后重探 PRELUDE 与 kernel 产物。"""
        self._drain_events()
        self._refresh_prelude()
        self._refresh_kernel_flow()
        from tuner.round_budget import summary
        try:
            rounds = summary(self.run_dir)
        except (OSError, ValueError, KeyError):
            rounds = None
        from tuner.token_meter import read_usage
        tokens = read_usage(self.run_dir)
        return ProgressSnapshot(
            round_budget=rounds,
            token_usage=tokens,
            run_dir=str(self.run_dir),
            phase=self._phase,
            round_no=self._round_no,
            events=list(self._recent),
            agent_sessions=sorted(
                self._agent_sessions.values(),
                key=lambda s: str(s.get("started_seq", "")),
            ),
            prelude=self._prelude,
            kernel=self._kernel,
            optix=self._read_optix_state(),
            running_tasks=self._read_running_tasks(),
            task_history=self._read_task_history(),
            stopped=self._stopped,
        )

    def _read_optix_state(self) -> dict[str, Any] | None:
        """Read only the workspace registered by the current hyperparam spawn."""
        if self._phase != "DOMAIN_HYPERPARAM" or not self._db_path.is_file():
            return None
        try:
            uri = f"file:{self._db_path.resolve().as_posix()}?mode=ro"
            with sqlite3.connect(uri, uri=True, timeout=1.0) as conn:
                rows = conn.execute(
                    "SELECT params_json, state FROM tasks WHERE run_id = ? AND kind = 'domain.spawn' ORDER BY rowid DESC",
                    (self.run_dir.name,),
                ).fetchall()
            for raw, task_state in rows:
                params = json.loads(raw or "{}")
                if params.get("slot") != "hyperparam":
                    continue
                if task_state != "succeeded":
                    return {"execution_status": "waiting"}
                brief = params.get("brief") or {}
                workspace = Path(brief["process"]["workspace_dir"]).resolve()
                if not workspace.is_relative_to(self.run_dir):
                    return {"execution_status": "invalid"}
                spawn = _load_json(workspace / "spawn.json") or {}
                started = spawn.get("started_epoch")
                if self._hyperparam_entered_at is not None and (
                    not isinstance(started, (int, float)) or started < self._hyperparam_entered_at
                ):
                    return {"execution_status": "waiting"}
                mark = spawn.get("reap_mark")
                if not isinstance(mark, str) or not mark:
                    return {"execution_status": "waiting"}
                expected = hashlib.sha256(f"{brief['brief_id']}:{mark}".encode()).hexdigest()[:24]
                state = _load_json(workspace / "state.json")
                if not isinstance(state, dict):
                    if self._optix_last is not None and self._optix_last[0] == expected:
                        return {**self._optix_last[1], "read_status": "last_valid"}
                    return {"execution_status": "waiting"}
                if state.get("execution_id") != expected:
                    return {"execution_status": "waiting"}
                if state.get("schema_version") != "1.0" or state.get("workflow") != "optix/v1":
                    return {"execution_status": "unsupported"}
                self._optix_last = (expected, state)
                return state
        except (OSError, ValueError, KeyError, TypeError, sqlite3.Error):
            return {"execution_status": "unavailable"}
        return None

    def _drain_events(self) -> None:
        if not self.events_path.is_file():
            return
        fresh: list[dict[str, Any]] = []
        with self.events_path.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                seq = record.get("seq")
                if not isinstance(seq, int) or seq <= self._seq_cursor:
                    continue
                self._seq_cursor = seq
                fresh.append(record)
                self._absorb(record)
        if fresh:
            self._recent = (self._recent + fresh)[-200:]

    def _absorb(self, record: dict[str, Any]) -> None:
        """把一条事件折叠进观察器状态（相位/会话/停机/kernel 触点）。"""
        rtype = str(record.get("type") or "")
        payload = record.get("payload") if isinstance(record.get("payload"), dict) else {}
        if rtype == "phase_decision":
            # payload 的迁移目标键是 "to"（model.py::as_event_payload）——
            # record.get("phase") 本就是 advance() 写状态后才落的新相位，两者
            # 本应同值，"to" 优先只是贴着权威字段，不改变既有降级行为
            next_phase = str(payload.get("to") or record.get("phase") or "")
            if next_phase == "DOMAIN_HYPERPARAM" and self._phase != next_phase:
                try:
                    self._hyperparam_entered_at = datetime.fromisoformat(str(record["ts"])).timestamp()
                except (KeyError, TypeError, ValueError, OverflowError):
                    self._hyperparam_entered_at = None
            self._phase = next_phase
            self._round_no = record.get("round_no")
            if str(payload.get("to") or "") == "CLOSE":
                self._stopped = str(payload.get("reason") or "closed")
        elif rtype == "run_stopped":
            self._stopped = str(payload.get("reason") or "stopped")
        elif rtype == "run_unblocked":
            # blocked 是停泊而非终局（见 cli._follow 的停观判据）——解除后
            # 清空停机位，续观已重跑的 run
            self._stopped = ""
        elif rtype == "kernel_brief_materialized":
            # payload.path 是 brief 件路径（…/kernel_brief.json）——工作区取其父
            self._kernel = KernelFlow(
                workspace=str(Path(str(payload.get("path") or "")).parent),
                invocation_no=int(payload.get("invocation_no") or 0),
                macro_cycle=int(payload.get("macro_cycle") or 0),
                brief_materialized=True,
            )
        elif rtype == "kernel_result_materialized":
            self._kernel.delivered = dict(payload)
        elif rtype in ("agent_invoked", "agent_finished"):
            self._absorb_session(rtype, record, payload)

    def _absorb_session(
        self, rtype: str, record: dict[str, Any], payload: dict[str, Any]
    ) -> None:
        role = str(payload.get("role") or record.get("phase") or "?")
        key = f"{role}:{payload.get('segment') or payload.get('phase') or ''}"
        session = self._agent_sessions.setdefault(
            key, {"role": role, "state": "running", "turns": None}
        )
        session["started_seq"] = record.get("seq")
        if rtype == "agent_finished":
            session["state"] = "finished"
            session["turns"] = payload.get("turns")
        else:
            session["state"] = "running"
            session["turns"] = payload.get("turns")

    # ------------------------------------------------- kernel 工作区探测

    def _refresh_prelude(self) -> None:
        """重探 PRELUDE 基线读数；读到有效摘要后停止重探。
        """
        if self._prelude_done:
            return
        summary = _load_json(self.run_dir / "baseline" / "e2e" / "perf_summary.json")
        if isinstance(summary, dict):
            median = summary.get("throughput_median")
            band = summary.get("noise_band_pct")
            self._prelude.baseline_median = (
                float(median)
                if isinstance(median, (int, float)) and not isinstance(median, bool)
                else None
            )
            self._prelude.noise_band_pct = (
                float(band)
                if isinstance(band, (int, float)) and not isinstance(band, bool)
                else None
            )
        if self._prelude.baseline_median is not None:
            self._prelude_done = True

    def _refresh_kernel_flow(self) -> None:
        """按当前 kernel 帧定位工作区，重探内环产物与 SDK trace。

        工作区定位单源＝kernel_brief_materialized 事件的 payload.path（相对
        run 根）——事件缺席（未入 KERNEL）时不动既有帧。
        """
        rel = self._kernel.workspace
        if not rel:
            return
        workspace = self.run_dir / rel
        if not workspace.is_dir():
            return
        if not self._kernel.spawned:
            self._kernel.spawned = (workspace / "spawn.json").is_file()
        self._read_kernel_budget(workspace)
        self._read_kernel_attempt(workspace)
        evidence = workspace / _EVIDENCE
        self._read_kernel_tests(evidence)
        self._read_kernel_selection(evidence)
        self._read_kernel_stop(evidence)
        self._read_kernel_result(workspace)
        self._read_sdk_trace()

    def _read_kernel_budget(self, workspace: Path) -> None:
        """读 brief 的步数预算（``process.budget.max_turns``）——轮次进度条
        的分母。brief 在单次调起内冻结，缺席（老 run/未物化）＝分母保持
        缺省，面板退回裸计数。"""
        brief = _load_json(workspace / "kernel_brief.json")
        if not isinstance(brief, dict):
            return
        if (brief.get("process") or {}).get("budget_control") is not None:
            self._kernel.max_turns = None
            return
        budget = brief.get("process")
        budget = budget.get("budget") if isinstance(budget, dict) else None
        if not isinstance(budget, dict):
            return
        limit = budget.get("max_turns")
        if isinstance(limit, int) and not isinstance(limit, bool) and limit > 0:
            self._kernel.max_turns = limit

    def _read_kernel_attempt(self, workspace: Path) -> None:
        """读本次调起的尝试号、已发布轮次与上次中断（③的监控面）。

        三件盘上事实此前面板一件都不认：``spawn.json`` 的 ``spawn_attempt``
        （第几次发车）、检查点 ``latest.json`` 的 ``round``（agent 自己发布到
        第几轮＝续跑的接点）、``kernel_exit.json``（上一次怎么死的）。少了它们，
        盯守面看一次重发与看一次续跑长得一模一样，中断理由也只能去翻 DB。

        检查点只取 ``round``——校验归 kernel 包（指纹与 checksum 门在
        ``checkpoints._read``）；监控是只读外挂，读不出就留空，不替判定说话。
        """
        from domain_agents.kernel.checkpoints import LATEST_NAME, STORE_NAME
        from domain_agents.kernel.lifecycle import REPORT_NAME

        record = _load_json(workspace / "spawn.json")
        if isinstance(record, dict):
            attempt = record.get("spawn_attempt")
            if isinstance(attempt, int) and not isinstance(attempt, bool):
                self._kernel.spawn_attempt = attempt
        state = _load_json(workspace / STORE_NAME / LATEST_NAME)
        if isinstance(state, dict):
            published = state.get("round")
            if isinstance(published, int) and not isinstance(published, bool):
                self._kernel.published_round = published
        report = _load_json(workspace / REPORT_NAME)
        if isinstance(report, dict) and report.get("state") == "failed":
            self._kernel.interrupted = {
                "reason": str(report.get("reason") or ""),
                "message": _truncated(str(report.get("message") or "")),
                "last_completed_round": report.get("last_completed_round"),
                "stop_source": report.get("stop_source"),
            }

    def _read_kernel_tests(self, evidence: Path) -> None:
        tests = evidence / _TESTS
        if not tests.is_dir():
            return
        candidates: list[dict[str, Any]] = []
        baseline_us: float | None = None
        for label_dir in sorted(tests.iterdir()):
            if not label_dir.is_dir():
                continue
            data = _load_json(label_dir / "validation.json")
            if not isinstance(data, dict):
                continue
            row = {
                "label": str(data.get("label") or label_dir.name),
                "ok": bool(data.get("ok")),
                "kernel_avg_us": data.get("kernel_avg_us"),
                "precision_pass": bool(data.get("precision_pass")),
            }
            if row["label"] == "baseline":
                baseline_us = data.get("kernel_avg_us")
            candidates.append(row)
        self._kernel.candidates = candidates
        self._kernel.baseline_us = baseline_us

    def _read_kernel_selection(self, evidence: Path) -> None:
        data = _load_json(evidence / "selection.json")
        if isinstance(data, dict):
            self._kernel.best_label = str(data.get("best_label") or "")
            count = data.get("consecutive_no_gain")
            self._kernel.consecutive_no_gain = (
                int(count) if isinstance(count, int) else None
            )

    def _read_kernel_stop(self, evidence: Path) -> None:
        data = _load_json(evidence / "restore.json")
        if isinstance(data, dict):
            self._kernel.restored_label = str(data.get("label") or "")
        # stop verdict 逐 candidate 落 stop-verdict.json（evidence/tests/<label>/），
        # 取最近一份的 action 作为当前停走信号
        tests = evidence / _TESTS
        if tests.is_dir():
            for label_dir in sorted(tests.iterdir(), reverse=True):
                verdict = _load_json(label_dir / "stop-verdict.json")
                if isinstance(verdict, dict):
                    self._kernel.stop_action = str(verdict.get("action") or "")
                    break

    def _read_kernel_result(self, workspace: Path) -> None:
        data = _load_json(workspace / _KERNEL_RESULT_NAME)
        if isinstance(data, dict):
            self._kernel.delivered = data

    def _read_sdk_trace(self) -> None:
        """Read the latest invocation tree from the run or active slot workspace.

        Discover SDK layout rather than role names, including retry output dirs.
        Parent/child traces are merged by timestamp; only complete JSONL records
        are consumed. Unchanged files reuse parsed records between frames.
        """
        workspace = self.run_dir / self._kernel.workspace
        roots = [self.run_dir / "agent-sdk/invocations", workspace / "agent-sdk/invocations"]
        roots.extend(workspace.glob("*/agent-sdk/invocations"))
        groups = []
        for root in dict.fromkeys(roots):
            calls = []
            for path in root.glob("*/events.jsonl"):
                call = _load_json(path.with_name("input.json"))
                if not isinstance(call, dict) and path.with_name("input.json").exists():
                    continue  # A partially written input is not a newer legacy session.
                call = call if isinstance(call, dict) else {}
                try:
                    stamp = path.with_name("input.json").stat().st_mtime_ns if call else path.stat().st_mtime_ns
                except OSError:
                    continue
                calls.append((path, call, stamp))
            parents = [item for item in calls if not item[1].get("parent_invocation_id")]
            if not parents:
                continue
            parent = max(parents, key=lambda item: item[2])
            family = {parent[1].get("invocation_id")}
            for _ in calls:
                before = len(family)
                family.update(call.get("invocation_id") for _, call, _ in calls
                              if call.get("parent_invocation_id") in family and call.get("parent_invocation_id"))
                if len(family) == before:
                    break
            selected = [item for item in calls if item == parent or
                        (item[1].get("invocation_id") in family and item[1].get("invocation_id"))]
            groups.append((parent[2], selected))
        if not groups:
            return
        calls = max(groups, key=lambda item: item[0])[1]
        # Present root first, then children in their creation order.
        calls.sort(key=lambda item: (bool(item[1].get("parent_invocation_id")), item[2]))
        records, roles, outputs = [], [], []
        turns = 0
        active_paths = set()
        for path, call, stamp in calls:
            active_paths.add(path)
            try:
                stat = path.stat()
                signature = (stat.st_mtime_ns, stat.st_size)
                cached = self._sdk_cache.get(path)
                if cached and cached[0] == signature:
                    events = cached[1]
                else:
                    events = []
                    for line in path.read_bytes().split(b"\n")[:-1]:
                        try:
                            event = json.loads(line)
                        except (ValueError, UnicodeError):
                            continue
                        if isinstance(event, dict):
                            events.append(event)
                    self._sdk_cache[path] = (signature, events)
            except OSError:
                continue
            role = str(call.get("role_id") or "")
            identifier = str(call.get("invocation_id") or path.parent.name)
            label = f"{role}:{identifier[:8]}" if role else ""
            result = _load_json(path.with_name("result.json"))
            result = result if isinstance(result, dict) else {}
            if role:
                roles.append({"role": role, "invocation_id": identifier,
                              "parent_invocation_id": call.get("parent_invocation_id"),
                              "status": result.get("status", "running")})
            hook_ids = {event.get("value", {}).get("tool_use_id") for event in events
                        if event.get("type") in ("tool_request", "tool_result", "tool_failure")
                        and isinstance(event.get("value"), dict)} - {None}
            for index, event in enumerate(events):
                kind = str(event.get("type") or "")
                value = event.get("value")
                value = value if isinstance(value, dict) else {}
                if kind == "AssistantMessage" and not value.get("parent_tool_use_id") and not call.get("parent_invocation_id"):
                    turns += 1
                order = (str(event.get("time") or ""), stamp, index)
                # Native child messages are mirrored into the parent stream;
                # role traces own their hooks, avoiding duplicate tool activity.
                display = value
                # Older hooks omitted IDs; prefer their matching message block.
                if (
                    kind in ("application_tool", "tool_request")
                    and not value.get("tool_use_id")
                    and (kind == "application_tool" or any(
                        other.get("type") == "AssistantMessage"
                        and isinstance(other.get("value"), dict)
                        and any(isinstance(block, dict) and block.get("name") == value.get("name")
                                and block.get("input") == value.get("input")
                                for block in other["value"].get("content", []))
                        for other in events
                    ))
                ):
                    continue
                if kind in ("AssistantMessage", "UserMessage"):
                    blocks = value.get("content") or []
                    display = {**value, "content": [block for block in blocks
                        if isinstance(block, dict)
                        and block.get("id", block.get("tool_use_id")) not in hook_ids]}
                    if value.get("parent_tool_use_id"):
                        display["content"] = []
                for description, tool in _activity_entries(kind, display):
                    records.append((order, f"[{label}] {description}" if label else description, tool))
                texts = []
                if kind == "AssistantMessage":
                    texts = [block["text"] for block in display.get("content", [])
                             if isinstance(block, dict) and isinstance(block.get("text"), str)]
                elif kind == "native_subagent_stop":
                    texts = [_answer_text(value.get("last_assistant_message"))]
                for text in texts:
                    if text.strip():
                        outputs.append((order, {"role": label or "agent", "text": text}))
            # StructuredOutput may be the only final text in a session.
            text = result.get("text")
            if isinstance(text, str) and text.strip() and not any(
                entry[1]["role"] == (label or "agent") and entry[1]["text"] == text for entry in outputs
            ):
                try:
                    final_stamp = path.with_name("result.json").stat().st_mtime_ns
                except OSError:
                    final_stamp = stamp
                order = (datetime.fromtimestamp(final_stamp / 1e9, UTC).isoformat(), stamp, len(events))
                outputs.append((order, {"role": label or "agent", "text": text}))
                records.append((order, f"[{label}] {result.get('status')}: {_truncated(text)}", None))
        self._sdk_cache = {path: value for path, value in self._sdk_cache.items() if path in active_paths}
        records.sort(key=lambda item: item[0])
        outputs.sort(key=lambda item: item[0])
        self._kernel.turns_seen = turns
        self._kernel.last_tool = next((item[2] for item in reversed(records) if item[2]), "")
        self._kernel.recent_activity = [item[1] for item in records[-20:]]
        self._kernel.sdk_roles = roles
        self._kernel.recent_output = [item[1] for item in outputs[-5:]]

    # ------------------------------------------------------- 任务层（DB 直读）

    def _read_running_tasks(self) -> list[RunningTask]:
        """只读 tap ``state/coordinator.db`` 的 tasks 表：当前 ``running`` 态
        任务行（事件流只记里程碑，任务执行态只在 DB 里——长阶段静默窗期间
        唯一能看到"现在在跑什么"的来源）。

        开只读连接（``mode=ro``，不走 :class:`StateStore`——那条路会触发读时
        迁移链写入，违反本模块"零写"纪律）；库缺席/锁等待超时/格式不对＝
        降级空列表，不拦轮询（与其余产物探测同降级纪律）。
        """
        if not self._db_path.is_file():
            return []
        try:
            uri = f"file:{self._db_path.resolve().as_posix()}?mode=ro"
            conn = sqlite3.connect(uri, uri=True, timeout=1.0)
        except sqlite3.Error:
            return []
        try:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT task_id, kind, phase, round_no, attempt, started_at "
                "FROM tasks WHERE run_id = ? AND state = 'running' "
                "ORDER BY started_at ASC",
                (self.run_dir.name,),
            ).fetchall()
        except sqlite3.Error:
            return []
        finally:
            conn.close()
        return [
            RunningTask(
                task_id=str(row["task_id"] or ""),
                kind=str(row["kind"] or ""),
                phase=str(row["phase"] or ""),
                round_no=int(row["round_no"] or 0),
                attempt=int(row["attempt"] or 1),
                started_at=row["started_at"],
            )
            for row in rows
        ]

    def _read_task_history(self, limit: int = 30) -> list[TaskHistoryEntry]:
        """只读 tap ``state/coordinator.db`` 的 tasks 表：近期已终结
        （``succeeded``/``failed``）任务行——补 :class:`RunningTask` 消失后
        的空窗（见 :class:`TaskHistoryEntry` docstring）。降级纪律与
        :meth:`_read_running_tasks` 同款。
        """
        if not self._db_path.is_file():
            return []
        try:
            uri = f"file:{self._db_path.resolve().as_posix()}?mode=ro"
            conn = sqlite3.connect(uri, uri=True, timeout=1.0)
        except sqlite3.Error:
            return []
        try:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT task_id, kind, phase, round_no, attempt, state, error, "
                "started_at, finished_at FROM tasks WHERE run_id = ? "
                "AND state IN ('succeeded', 'failed') AND finished_at IS NOT NULL "
                "ORDER BY finished_at DESC LIMIT ?",
                (self.run_dir.name, limit),
            ).fetchall()
        except sqlite3.Error:
            return []
        finally:
            conn.close()
        return [
            TaskHistoryEntry(
                task_id=str(row["task_id"] or ""),
                kind=str(row["kind"] or ""),
                phase=str(row["phase"] or ""),
                round_no=int(row["round_no"] or 0),
                attempt=int(row["attempt"] or 1),
                state=str(row["state"] or ""),
                error=str(row["error"] or ""),
                started_at=row["started_at"],
                finished_at=row["finished_at"],
            )
            for row in reversed(rows)  # DESC 查询结果反转回时间升序
        ]
