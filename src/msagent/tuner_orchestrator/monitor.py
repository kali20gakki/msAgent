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
import sqlite3
from dataclasses import dataclass, field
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
    delivered: dict[str, Any] | None = None


@dataclass
class PreludeFacts:
    """PRELUDE 段的交付卡数据（run 级 baseline 读数＋profiling 热点）。"""

    baseline_median: float | None = None
    noise_band_pct: float | None = None
    hotspots: list[dict[str, Any]] = field(default_factory=list)
    hotspots_round: int | None = None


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
    running_tasks: list[RunningTask] = field(default_factory=list)
    task_history: list[TaskHistoryEntry] = field(default_factory=list)
    stopped: str = ""

    def key_lines(self) -> list[str]:
        """出：人可读的摘要行集（纯文本渲染的最小面，供调试与纯终端）。"""
        lines = []
        if self.phase:
            lines.append(f"phase: {self.phase} (round {self.round_no})")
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
        if p.hotspots:
            top = ", ".join(
                f"{h.get('name', '?')} {h.get('score_pct', '?')}%" for h in p.hotspots[:3]
            )
            lines.append(f"hotspots (r{p.hotspots_round}): {top}")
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

    **工具调用单源＝AssistantMessage 的 ToolUseBlock**：``tool_request`` 是
    PreToolUse 钩子（``agent_sdk/claude.py::_tool_hook``）对**每个**工具调用
    都发一条，``application_tool`` 是应用自注册工具的同款旁路——同一次调用
    于是在 events.jsonl 里出现两到三遍，两边都渲染就是同一行连着铺好几次
    （真机实锤：用户看到连续两行完全相同）。故这两族只取**结果**侧
    （``application_result``/``tool_error``——那是 AssistantMessage 里没有的
    事实），调用侧一律让 ToolUseBlock 单源承担。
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
    elif kind in ("application_result", "tool_error"):
        name = value.get("name")
        label = "tool_error" if kind == "tool_error" else "tool_result ok"
        detail = _truncated(str(value.get("error") or value.get("result") or ""))
        entries.append((f"{label} {name or ''} {detail}".strip(), None))
    return entries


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
        self._prelude_done = False
        self._latest_round_no: int | None = None
        self._db_path = self.run_dir / "state" / "coordinator.db"

    # ------------------------------------------------------------ 事件层

    def poll(self) -> ProgressSnapshot:
        """出：当前帧。增量 tail 事件流，然后重探 PRELUDE 与 kernel 产物。"""
        self._drain_events()
        self._refresh_prelude()
        self._refresh_kernel_flow()
        return ProgressSnapshot(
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
            running_tasks=self._read_running_tasks(),
            task_history=self._read_task_history(),
            stopped=self._stopped,
        )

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
            self._phase = str(payload.get("to") or record.get("phase") or "")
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
        elif rtype == "kernel_impl_notice":
            self._kernel = KernelFlow()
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
        """重探 PRELUDE 交付件：run 级 baseline 读数卡＋热点卡。

        读产物不现采、缺席不臆造（与 handlers._latest_round_file 同纪律）：
        两卡都在场且未变后停止重探（小文件整读无害，但省一次 stat 无谓面）。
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
        hotspots = self._latest_round_json("hotspots_neutral.json")
        if hotspots is not None:
            self._prelude.hotspots_round = self._latest_round_no
            rows = hotspots.get("hotspots") or hotspots.get("top") or []
            if isinstance(rows, list):
                self._prelude.hotspots = [
                    entry for entry in rows if isinstance(entry, dict)
                ]
        if (
            self._prelude.baseline_median is not None
            and self._prelude.hotspots
        ):
            self._prelude_done = True

    def _latest_round_json(self, name: str) -> Any:
        """出：round-N/<name> 最新在场者的解析内容；无＝None。"""
        best: Path | None = None
        best_round = -1
        for candidate in self.run_dir.glob(f"round-*/{name}"):
            digits = candidate.parent.name.rsplit("-", 1)
            if len(digits) != 2 or not digits[1].isdigit() or not candidate.is_file():
                continue
            if int(digits[1]) > best_round:
                best, best_round = candidate, int(digits[1])
        self._latest_round_no = best_round if best is not None else None
        return _load_json(best) if best is not None else None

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
        budget = brief.get("process")
        budget = budget.get("budget") if isinstance(budget, dict) else None
        if not isinstance(budget, dict):
            return
        limit = budget.get("max_turns")
        if isinstance(limit, int) and not isinstance(limit, bool) and limit > 0:
            self._kernel.max_turns = limit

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
        """探测本次 kernel 调起的 SDK 会话 trace（存在性自适应，不写分支）。

        ``agent-sdk/invocations/`` 下取 mtime 最新的 invocation 目录，读其
        ``events.jsonl``：**全文件**数轮次（只数 ``AssistantMessage``——一轮＝
        一次完整的"想-输出"循环，工具结果回喂的 UserMessage 不是新轮），末尾
        若干条折算成活动行（见 :func:`_activity_entries`）。探测不到（调起未起/
        不走 SDK）＝面板降级为等待态（turns_seen/max_turns/last_tool/
        recent_activity 保持缺省）。

        轮次计数与显示窗**分离**：此前只数末尾 500 行，agent 跑重工具阶段
        stderr 逐行落 trace（claude.py 把每条 stderr 都记一条事件），洪峰把
        旧 AssistantMessage 挤出窗口→面板上的轮次**倒退**（真机实锤：用户看
        到数字持续变小）。trace 只追加不重写，全文件计数在单次调起内必然
        单调递增；换新调起（新 trace 目录）才归零——预算本来就按调起重置。
        """
        invocations = self.run_dir / "agent-sdk" / "invocations"
        if not invocations.is_dir():
            return
        try:
            latest = max(invocations.iterdir(), key=lambda p: p.stat().st_mtime)
        except (OSError, ValueError):
            return
        events_file = latest / "events.jsonl"
        if not events_file.is_file():
            return
        turns = 0
        last_tool = ""
        activity: list[str] = []
        try:
            lines = events_file.read_text(encoding="utf-8").splitlines()
        except OSError:
            return
        for line in lines:
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if isinstance(record, dict) and str(record.get("type")) == "AssistantMessage":
                turns += 1
        for line in lines[-500:]:
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if not isinstance(record, dict):
                continue
            # trace.event 的落盘形：{time, type, value}——工具调用族
            # （tool_request/application_tool/tool_error）的名字在 value.name；
            # 消息族（AssistantMessage/UserMessage…）的工具调用/文本/工具回执
            # 嵌在 value.content 列（ToolUseBlock/TextBlock/ToolResultBlock
            # 各自 asdict() 形），逐块展开才看得到"agent 内部每一步在做什么"。
            # 本循环只喂显示面（活动行/最后工具），轮次在上面那个全文件循环
            kind = str(record.get("type") or "")
            value = record.get("value")
            value = value if isinstance(value, dict) else {}
            if kind in ("tool_request", "application_tool", "tool_error"):
                name = value.get("name")
                if isinstance(name, str) and name:
                    last_tool = name
            for described, tool_name in _activity_entries(kind, value):
                activity.append(described)
                if tool_name:
                    last_tool = tool_name
        self._kernel.turns_seen = turns
        self._kernel.last_tool = last_tool
        self._kernel.recent_activity = activity[-20:]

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
