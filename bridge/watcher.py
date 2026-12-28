"""One Tuner run, watched: control plane, SDK invocations, Claude transcripts.

The watcher holds the only mutable state in the bridge and decides three things:

1. **Identity and shape.** From ``input.json`` and ``session.json``: who an
   invocation is, whose child it is, which native agent id it ran as.
2. **Source per agent.** Claude's transcript when it is there (the primary live
   view), the invocation's own ``events.jsonl`` when it is not -- and the pane is
   told which, so "trace fallback" is a fact on screen, not a quiet guess.
3. **When a run is over.** A ``run_stopped`` with a terminal reason ends the
   watch after the last records are drained; a blocked or paused run is left
   open, because resuming it is an ordinary thing to do.

Nothing here writes to the run directory: the bridge is a reader, and the only
process it starts is the run itself, when it is asked to.

A watch attached to a run that is still going does not replay the run's task
lines into a pane that has just opened -- those are the control plane's account
of steps already taken, and a hundred of them arriving at once say nothing a
person can use. Agent conversations are a different matter: an agent row is a
thing you open on purpose, so its transcript is read from its first byte whether
this bridge saw it happen or arrived afterwards. A pane that attaches late shows
the same words as one that did not -- it just does not shout them.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .discovery import (
    Invocation,
    InvocationIndex,
    is_trace_writing,
    project_dir_from,
    project_dir_from_cwd,
    project_dir_of_run,
    project_dirs_of_run,
    role_of_transcript,
    scan_cwd_hint,
    scan_transcript_hint,
    transcript_by_skeleton,
    transcript_paths,
    transcripts_in,
)
from .jsonl_tail import JsonlTail
from .projection import control_event, stream_update, trace_event, transcript_event, unwrap_report
from .protocol import MAX_TEXT, ClosedOutput, Emitter, clip

# A stop with one of these reasons is the end of the run, not a pause in it.
# `crashed` joins the set with the engine's crash containment: the process is
# gone (resume is a new one), so the pane must not keep waiting on it.
TERMINAL_REASONS = {"closed", "failed", "stalled", "budget_exhausted", "tick_limit", "exited", "crashed"}
RESUMABLE_STOPS = (TERMINAL_REASONS - {"closed"}) | {"stopped", "paused"}
AISBENCH_BASELINE_TASKS = {"baseline.aisbench_perf", "baseline.aisbench_gpqa"}
# How long a subagent's transcript may take to appear before its trace is used.
TRANSCRIPT_GRACE_SECONDS = 8.0
# A transcript tail is read from the start only for a run this bridge started.
DETAIL_FROM_START = True
# How often the state is said again while a task runs, unchanged.
HEARTBEAT_SECONDS = 2.0

# The planner's measure targets, mirrored from src/tuner/phases/handlers.py
# (PERF_ROUNDS and GOLDEN_ROUNDS): the denominators of the phase line. The
# numerators come from the events themselves, so a run planned differently is
# only ever shown counting past these -- never silently under them.
PERF_ROUNDS = 5
GOLDEN_ROUNDS = 3

# The phases that run the profile chain. In this engine only PROFILE runs it
# (the kernel slot joined the domain chain as DOMAIN_KERNEL and plans
# domain.spawn/collect, not the profile chain). E_PRIME_REPROFILE is the
# retired old-engine phase kept listed so a run directory from before the
# refactor, watched with /msagent-watch, still counts its re-measure.
PROFILE_PHASES = frozenset({"PROFILE", "E_PRIME_REPROFILE"})

# The bench kinds and the e2e family each runs under (baseline/e2e/<family>/):
# perf rounds under perf/, golden rounds under accuracy/. AISBench's workdir is
# the family's raw/ directory, one timestamped round inside it.
BENCH_E2E_FAMILIES = {"bench.perf": "perf", "bench.golden": "accuracy"}
AISBENCH_MODES = {"baseline.aisbench_perf": "perf", "baseline.aisbench_gpqa": "acc"}


@dataclass
class Agent:
    """One invocation, and the stream its pane row is fed from."""

    invocation: Invocation
    source: str = "pending"
    since: float = 0.0
    trace_tail: JsonlTail | None = None
    transcript_tail: JsonlTail | None = None
    reported_status: str | None = None
    is_source_reported: bool = False
    notes: int = 0
    # tool_use_id -> tool name, for the transcript: a result record names only the
    # id, and an MCP result is shaped differently from a shell one.
    tools_used: dict[str, str] = field(default_factory=dict)
    # The growing half of the message being streamed: blocks by their index,
    # each with the words so far and how much of them a row has already carried.
    # The trace's StreamEvents feed it whatever the chosen source is, because
    # the finished words may come from the transcript while the growth only
    # ever exists here.
    stream_msg_id: str = ""
    stream_blocks: dict[int, dict[str, Any]] = field(default_factory=dict)
    stream_at: Any = None

    @property
    def invocation_id(self) -> str:
        return self.invocation.invocation_id


@dataclass
class DomainChain:
    """The run's recorded route and the latest visit to each phase."""

    order: list[str] | None = None
    skipped: list[str] = field(default_factory=list)
    visited: list[str] = field(default_factory=list)
    completed: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    active: str = ""

    def transition(self, source: str, target: str, outcome: str | None = None) -> None:
        if not target:
            return
        if source and source != "BLOCKED":
            if source not in self.visited:
                self.visited.append(source)
            self.active = source
            if target != "BLOCKED" and source != target and source not in self.completed:
                self.completed.append(source)
        if target == "BLOCKED":
            if source in self.completed:
                self.completed.remove(source)
            return
        if target not in self.visited:
            self.visited.append(target)
        if source.startswith("DOMAIN_") and source != target and outcome == "failed" and source not in self.failed:
            self.failed.append(source)
        if target in self.completed:
            self.completed.remove(target)
        if target in self.failed:
            self.failed.remove(target)
        self.active = target

    def as_event(self) -> dict[str, Any]:
        return {
            "order": self.order, "skipped": self.skipped, "visited": self.visited,
            "completed": self.completed, "active": self.active,
            **({"failed": self.failed} if self.failed else {}),
        }


def _slot_names(value: Any) -> list[str] | None:
    if not isinstance(value, list) or not all(
        isinstance(name, str) and re.fullmatch(r"[a-z][a-z0-9_]*", name) for name in value
    ):
        return None
    return value if len(value) == len(set(value)) else None


@dataclass
class RunState:
    """The header's numbers, kept from the control plane alone."""

    phase: str = ""
    outer: str = ""
    inner: str = ""
    round: int | None = None
    reason: str = ""
    stopped: str = ""
    quant_fallback: str = ""
    blocked_from: str = ""
    kernel: dict[str, Any] = field(default_factory=dict)
    domain_chain: DomainChain = field(default_factory=DomainChain)
    running: dict[str, str] = field(default_factory=dict)
    succeeded: int = 0
    failed: int = 0
    other: int = 0
    # The measure chains' own counts, kept the way the machine keeps them: by
    # (phase, round), succeeded tasks only. The phase and round a family is
    # counting under are part of the state, because entering the phase again
    # (or a round that rolls) starts the count over -- E' re-measures what
    # PROFILE measured, and the machine's own gate counts them apart.
    bench_phase: str = ""
    bench_round: int | None = None
    perf_done: int = 0
    golden_done: int = 0
    # 分母优先取进度账里的 ``rounds``（``progress.expect`` 预置的真值：基线 4 轮、
    # 终测 1～3 轮）；账本读不到时回落到旧常量。
    perf_total: int | None = None
    golden_total: int | None = None
    aisbench_baseline: bool = False
    profile_phase: str = ""
    profile_round: int | None = None
    collected: int = 0
    parsed: int = 0
    loads: int = 0
    # AISBench's own live count of the bench round that is running, keyed by
    # task id: the requests it has finished and the total it was asked for. The
    # control plane says a round only when it starts and when it ends -- the
    # minutes between are counted out of AISBench's own cache, not from here.
    bench_live: dict[str, dict[str, Any]] = field(default_factory=dict)

    def as_event(self) -> dict[str, Any]:
        running: list[dict[str, Any]] = []

        for task_id, kind in self.running.items():
            row: dict[str, Any] = {"taskId": task_id, "taskKind": kind}
            row.update(self.bench_live.get(task_id) or {})
            running.append(row)

        return {
            "kind": "run_state",
            "quantFallback": self.quant_fallback,
            "skippedDomains": list(self.domain_chain.skipped),
            "blockedFrom": self.blocked_from,
            "phase": self.phase,
            "outer": self.outer,
            "inner": self.inner,
            "round": self.round,
            "stopped": self.stopped,
            "reason": self.reason,
            "kernel": self.kernel,
            "domainChain": self.domain_chain.as_event(),
            "running": running,
            "done": {"succeeded": self.succeeded, "failed": self.failed, "other": self.other},
            "bench": {
                **({"aisbench": True} if self.aisbench_baseline else {}),
                "perf": self.perf_done,
                "perfTotal": self.perf_total or (1 if self.aisbench_baseline else PERF_ROUNDS),
                "golden": self.golden_done,
                "goldenTotal": self.golden_total or (1 if self.aisbench_baseline else GOLDEN_ROUNDS),
            },
            "profile": {"collected": self.collected, "parsed": self.parsed, "loads": self.loads},
        }


class Watcher:
    """Watches one run directory and writes protocol events as it changes."""

    def __init__(
        self,
        run_dir: Path | str,
        emitter: Emitter,
        *,
        fresh: bool = False,
        poll_seconds: float = 0.35,
        transcript_grace: float = TRANSCRIPT_GRACE_SECONDS,
        stay: bool = False,
        resume_started_at: datetime | None = None,
        clock=time.monotonic,
    ) -> None:
        self.run_dir = Path(run_dir).resolve()
        self.emitter = emitter
        self.is_fresh = fresh
        self.poll_seconds = poll_seconds
        self.transcript_grace = transcript_grace
        self.stay = stay
        self.resume_started_at = resume_started_at
        self.clock = clock

        self.state = RunState()
        self.index = InvocationIndex(self.run_dir)
        self.agents: dict[str, Agent] = {}
        self.by_agent_id: dict[str, str] = {}
        self.project_dir: Path | None = None
        self.session_id: str | None = None
        # The subagent transcripts already handed to an agent: two children of the
        # same role must not be given the same account.
        self._claimed_transcripts: set[Path] = set()
        # The transcript each invocation settled on, once and for all: a tail is
        # already reading that file, and a later poll must not re-point it.
        self._transcript_of: dict[str, Path] = {}
        # The project directory each invocation's own trace resolves, with the
        # trace signature it was resolved under. A run of several slots files one
        # directory per slot, and the run's single learned project_dir only says
        # the first one's; a trace that carries no usable hint is remembered as
        # None under its signature, so an unchanged trace is not rescanned.
        self._invocation_projects: dict[str, tuple[tuple[int, int], Path | None]] = {}

        self._control = JsonlTail(self.run_dir / "events" / "events.jsonl")
        self._control_started_seq = 0
        self._is_control_seeded = False
        self._is_terminal = False
        self._replayed_stop = False
        self._state_signature: tuple[Any, ...] | None = None
        self._last_heartbeat = self.clock()
        self._read_skip_intent = False
        self._saw_phase_event = False
        self._phase_snapshot_stat: tuple[int, int] | None = None

        # The run's progress account: the control plane's own account of where
        # the run is, said whole whenever it changes. It lives at the run root's
        # state.json top level: a ``stages`` array, kernel-shaped, one item per
        # phase. A run with none simply says nothing -- the events alone still
        # can.
        self._progress_host = self.run_dir / "state.json"
        self._progress_sent: dict[str, Any] | None = None

        # The kernel agent's own account of its work: every kernel invocation
        # keeps a state.json in its workspace (kernel/<cX-rY>/), written by the
        # role runtime -- the stages it walked, the candidate it is trying, a
        # heartbeat while it runs. The invocation with the freshest heartbeat
        # is the live one, and its account is what the pane wants; a run with
        # no kernel work simply says nothing.
        self._kernel_dir = self.run_dir / "kernel"
        self._kernel_sent: dict[str, Any] | None = None
        self._kernel_invocation: str | None = None

        # The hyperparam agent's own account: the same role runtime the
        # kernel's lives by, one state.json per invocation under
        # domains/hyperparam/<cX-rY>/ (workflow ``optix/v1``). Its close
        # numbers are not this channel's to say -- the spine's own domain
        # metrics (progress.py) say them, the same door the kernel's numbers
        # go by. A run with no hyperparam work simply says nothing.
        self._optix_dir = self.run_dir / "domains" / "hyperparam"
        self._optix_sent: dict[str, Any] | None = None
        self._optix_invocation: str | None = None

        # The quant agent's own account, the same deal in the chain's head slot:
        # one state.json per invocation under domains/quant/<cX-rY>/ (workflow
        # ``quant/v1``), rewritten whole after every move it makes. Its protocol
        # keeps no heartbeat -- the writer is not a resident process -- so
        # ``updated_at`` (which must move on every write) is the liveness word
        # here, and the file's ``metrics`` carry the two numbers the pane's
        # reading shows while the slot is still open. A run with no quant work
        # simply says nothing.
        self._quant_dir = self.run_dir / "domains" / "quant"
        self._quant_sent: dict[str, Any] | None = None
        self._quant_invocation: str | None = None
        self._token_sent: dict[str, Any] | None = None
        self._quant_live_held: tuple[Path, int, dict[str, Any]] | None = None

        # The run's slot ledger (``state/agent-runtime.json``, written by the
        # executors' domain.spawn/domain.collect hooks): one entry per slot,
        # the coarse three-phase word it stands in, and the agent's own
        # progress read out of its workspace state.json. Said whole whenever
        # the file changes -- one row per slot, the same discipline the
        # progress account lives by. A run whose executors predate the ledger
        # simply says nothing.
        self._ledger_path = self.run_dir / "state" / "agent-runtime.json"
        self._ledger_sent: dict[str, Any] | None = None

        # The last live count a poll really read, per task: AISBench rewrites
        # its status file in place, and a read that lands on half of it holds
        # the last whole count rather than dropping the line's number.
        self._bench_live_held: dict[str, tuple[str, Path, dict[str, Any]]] = {}

    # ------------------------------------------------------------------ loop

    def run(self, *, on_poll=None, on_idle=None) -> int:
        """Poll until the run ends (or forever, with ``stay``). Returns an exit code.

        ``on_poll`` is called after every poll and may return True to end the
        watch with an error. ``on_idle`` is asked whether the run is gone even
        though it never said so -- a run that was started and exited without a
        terminal event -- and answers the reason the watch should end on. A run
        that stops writing because it died must not leave a pane watching a
        corpse forever.
        """
        try:
            self.emitter.emit(
                "run_started",
                runId=self.run_dir.name,
                runDir=str(self.run_dir),
                source="started" if self.is_fresh else "attached",
                at=_iso(),
            )
            self._poll()

            while not self._is_terminal or self.stay:
                if on_poll is not None and on_poll():
                    return 1

                if not self._is_terminal and on_idle is not None:
                    reason = on_idle()

                    if reason:
                        self.state.stopped = self.state.stopped or reason
                        self._is_terminal = True
                        self._poll()

                        break

                time.sleep(self.poll_seconds)
                self._poll()

                if self._is_terminal and not self.stay:
                    break

            return 0
        except ClosedOutput:
            return 0

    def _poll(self) -> None:
        self._drain_control()
        self._emit_progress()
        self._emit_kernel_state()
        self._emit_optix_state()
        self._emit_quant_state()
        self._emit_token_budget()
        self._emit_runtime_ledger()
        self._refresh_agents()
        self._drain_traces()
        self._drain_transcripts()
        self._heartbeat()

        if self._is_terminal and not self.stay:
            self._drain_control()
            self._drain_traces()
            self._drain_transcripts()
            self._emit_state(force=True)
            # The closing progress can land after the stop record.
            self._settle_end()
            self._emit_state(force=True)
            self.emitter.emit(
                "run_completed",
                runId=self.run_dir.name,
                runDir=str(self.run_dir),
                reason=self.state.stopped or "closed",
                reportPath=str(self._report_path()) if self._report_path() else None,
                at=_iso(),
            )

    # --------------------------------------------------------------- control

    def _drain_control(self) -> None:
        read = self._control.read()
        if read.truncated:
            # The replacement log is replayed from byte zero. Keep the frozen
            # deployment order, then reconstruct visits and skips from this run.
            self.state = RunState(domain_chain=DomainChain(order=self.state.domain_chain.order))
            self._state_signature = None
            self._control_started_seq = 0
            self._saw_phase_event = False
            self._phase_snapshot_stat = None
            self._read_skip_intent = False
            self._is_terminal = False
            self._replayed_stop = False
            self._bench_live_held.clear()

        # An attach reads a history it did not see happen: the state it took is
        # reported, the task lines that led to it are not replayed into a pane
        # that has just opened. Everything after the first read is live.
        watermark = self._control_started_seq

        if not self.is_fresh and watermark == 0:
            watermark = max((int(record.get("seq") or 0) for record in read.records), default=0)
            self._control_started_seq = watermark

        for record in read.records:
            rows = control_event(record)

            if not rows:
                continue

            for row in rows:
                if row.get("kind") == "run_phase":
                    self._saw_phase_event = True
                self._absorb(row, event_at=record.get("ts"))

                if self.is_fresh or int(row.get("seq") or 0) > watermark:
                    self.emitter.emit_record(row)

        if read.skipped:
            self.emitter.emit("bridge_warning", message=f"{read.skipped} unreadable control event line(s) skipped")

        if read.truncated:
            self.emitter.emit("bridge_warning", message="the run's event log was replaced; reading it again")

        self._emit_state()

    def _absorb(self, row: dict[str, Any], *, event_at: Any = None) -> None:
        kind = row.get("kind")

        if kind == "domain_skipped":
            slot = row.get("slot")
            if _slot_names([slot]) and slot not in self.state.domain_chain.skipped:
                self.state.domain_chain.skipped.append(slot)
        elif kind == "run_phase":
            phase = str(row.get("phase") or "")
            source = str(row.get("from") or row.get("blockedFrom") or self.state.phase)
            if phase == "BLOCKED" and source == "BLOCKED":
                source = self.state.blocked_from
            self.state.blocked_from = source if phase == "BLOCKED" else ""
            if phase == "DOMAIN_QUANT" or row.get("quantFallback"):
                self.state.quant_fallback = str(row.get("quantFallback") or "")
            if phase and phase != "BLOCKED" and self.state.stopped in RESUMABLE_STOPS:
                self._mark_resumed()
            self.state.domain_chain.transition(source, phase, row.get("roundOutcome"))
            self.state.phase = phase
            self.state.outer = str(row.get("outer") or "")
            self.state.inner = str(row.get("inner") or "")
            self.state.reason = str(row.get("reason") or "")

            if isinstance(row.get("round"), int):
                self.state.round = row["round"]

            self._restart_measure_lines(self.state.phase, self.state.round)
        elif kind == "task_started":
            task_id = str(row.get("taskId") or "")
            task_kind = str(row.get("taskKind") or "")

            if task_id:
                self.state.running[task_id] = task_kind
            # A later dispatch also establishes a resume for drivers without a marker.
            if task_id and self.state.stopped in RESUMABLE_STOPS and self.state.phase != "CLOSE":
                self._mark_resumed()
            if task_kind in AISBENCH_BASELINE_TASKS:
                self.state.aisbench_baseline = True
        elif kind == "task_finished":
            task_id = str(row.get("taskId") or "")
            status = str(row.get("status") or "")

            if task_id:
                self.state.running.pop(task_id, None)

            if status == "succeeded":
                self.state.succeeded += 1
                self._count_measure(str(row.get("taskKind") or ""), row)
                trunc_warn = row.get("truncationWarning")
                if isinstance(trunc_warn, str) and trunc_warn.strip():
                    self.emitter.emit("bridge_warning", message=trunc_warn.strip())
            elif status in ("failed", "error"):
                self.state.failed += 1
            else:
                self.state.other += 1
        elif kind == "run_stopped":
            self.state.stopped = str(row.get("reason") or "stopped")
            self._replayed_stop = not self._after_resume_launch(event_at)
            self._is_terminal = not self._replayed_stop and (self.state.stopped in TERMINAL_REASONS or self.stay)
        elif kind == "run_resumed":
            self._mark_resumed()
        elif kind == "run_kernel":
            self.state.kernel = {
                "workspace": row.get("workspace"),
                "invocationNo": row.get("invocationNo"),
                "macroCycle": row.get("macroCycle"),
            }

    def _after_resume_launch(self, event_at: Any) -> bool:
        if self.resume_started_at is None:
            return True
        # The previous attempt's stop is part of the replayed history. If the
        # log has no timestamp, the child-exit check still ends this watch.
        if not isinstance(event_at, str):
            return False
        try:
            stamp = datetime.fromisoformat(event_at)
        except ValueError:
            return False
        return stamp.utcoffset() is not None and stamp >= self.resume_started_at

    def _mark_resumed(self) -> None:
        self.state.stopped = ""
        self._replayed_stop = False
        self._is_terminal = False

    def _restart_measure_lines(self, phase: str, round_no: int | None) -> None:
        """Start a measure family's count over when its (phase, round) changed.

        The machine counts a chain's rounds by (phase, round) -- succeeded tasks
        of that phase and round, and nothing else -- so the count a pane shows is
        keyed the same way: entering the phase again starts at zero, and a
        BLOCKED round-trip or a same-phase self-loop (the machine resumes the
        round it was in) keeps what it had.
        """
        state = self.state

        if phase in PROFILE_PHASES and (phase, round_no) != (state.profile_phase, state.profile_round):
            state.profile_phase = phase
            state.profile_round = round_no
            state.collected = 0
            state.parsed = 0
            state.loads = 0
        elif phase in {"BASELINE", "FINAL_BENCH"} and (phase, round_no) != (state.bench_phase, state.bench_round):
            state.bench_phase = phase
            state.bench_round = round_no
            state.perf_done = 0
            state.golden_done = 0

    def _count_measure(self, task_kind: str, row: dict[str, Any]) -> None:
        """Count one succeeded measure into the phase line it belongs to.

        Only a succeeded round moves a counter -- the machine's own gate counts
        the round files on disk, and a failed round writes none, so a
        re-dispatched round is the same round again rather than the next one.
        A measure that finishes outside its phase (a candidate retest inside
        KERNEL) is not counted: the line it would move is not the one running.
        """
        state = self.state

        if task_kind in AISBENCH_BASELINE_TASKS:
            state.aisbench_baseline = True
        if task_kind in {"bench.perf", "baseline.aisbench_perf"} and state.phase in {"BASELINE", "FINAL_BENCH"}:
            state.perf_done += 1
        elif task_kind in {"bench.golden", "baseline.aisbench_gpqa"} and state.phase in {"BASELINE", "FINAL_BENCH"}:
            state.golden_done += 1
        elif task_kind == "profile.collect" and state.phase in PROFILE_PHASES:
            state.collected += 1
        elif task_kind == "profile.parse" and state.phase in PROFILE_PHASES:
            state.parsed += 1
        elif task_kind == "profile.plan" and state.phase in PROFILE_PHASES:
            loads = row.get("loads")

            if isinstance(loads, int):
                state.loads = loads

    def _refresh_bench_live(self) -> None:
        """Read AISBench's own live count of the bench round that is running.

        Recomputed whole each time: a task that left the running set, or a run
        that left BASELINE, is not carried as a stale count -- the live tail
        is either of this round or it is not said at all.

        A read that failed is not a count of zero, though. The tool rewrites
        its status file in place, so a poll can land on half of it: the read
        fails, the count would vanish from the row, and the next poll would
        read it back -- a line that blinks. The last count that was really
        read is held per task, and stands in until a real read succeeds again;
        a number that only moves when the tool moved it is the whole point of
        the line.
        """
        state = self.state
        state.bench_live = {}

        if state.phase not in {"BASELINE", "FINAL_BENCH"}:
            self._bench_live_held = {}
            return

        scope_dir = "final_bench" if state.phase == "FINAL_BENCH" else "baseline"
        for task_id, kind in state.running.items():
            family = BENCH_E2E_FAMILIES.get(kind)
            mode = AISBENCH_MODES.get(kind)
            if family is not None:
                raw_root = self.run_dir / scope_dir / "e2e" / family / "raw"
            elif mode is not None:
                raw_root = self._aisbench_live_root(scope_dir, mode)
            else:
                continue

            held = self._bench_live_held.get(task_id)
            if raw_root is None:
                # AISBench may close the native task before its coordinator
                # finishes collecting the result from the same attempt.
                if held is not None and held[0] == scope_dir:
                    state.bench_live[task_id] = held[2]
                continue
            try:
                live = _bench_progress(raw_root)
            except OSError:
                live = None
            if live is not None:
                state.bench_live[task_id] = live
                self._bench_live_held[task_id] = (scope_dir, raw_root, live)
            elif held is not None and held[:2] == (scope_dir, raw_root):
                state.bench_live[task_id] = held[2]
            else:
                self._bench_live_held.pop(task_id, None)

        # A round that ended is not held for the next one: its count belonged
        # to its own task, and the fresh round says nothing until it has a
        # status of its own to say.
        self._bench_live_held = {
            task_id: live
            for task_id, live in self._bench_live_held.items()
            if task_id in state.running
        }

    def _aisbench_live_root(self, scope: str, mode: str) -> Path | None:
        """Read the benchmark runtime selected by the current baseline request."""
        try:
            run_dir = self.run_dir.resolve()
            top_input = run_dir / scope / "aisbench" / mode / "top_input.json"
            if top_input.resolve() != top_input:
                return None
            task = (self._read_json_object(top_input) or {}).get("task")
            if not isinstance(task, dict) or task.get("eval_mode") != mode:
                return None
            return self._active_eval_raw_root(run_dir / "a", task.get("id"))
        except (OSError, RuntimeError, ValueError):
            return None

    def _emit_state(self, *, force: bool = False) -> None:
        self._refresh_domain_chain()
        self._refresh_bench_live()
        state = self.state
        if state.stopped == "closed" and state.phase == "CLOSE" and "CLOSE" not in state.domain_chain.completed:
            state.domain_chain.completed.append("CLOSE")
        if state.phase in {"BASELINE", "FINAL_BENCH"} and not state.aisbench_baseline:
            intent = self._read_json_object(self.run_dir / "state" / "intent.json") or {}
            state.aisbench_baseline = intent.get("baseline_protocol") == "aisbench-subagent/v1"
        signature = (
            state.phase,
            state.outer,
            state.inner,
            state.round,
            state.stopped,
            state.quant_fallback,
            state.blocked_from,
            json.dumps(state.domain_chain.as_event()),
            len(state.running),
            tuple(sorted(state.running)),
            state.succeeded,
            state.failed,
            state.other,
            json.dumps(state.kernel, sort_keys=True),
            state.perf_done,
            state.golden_done,
            state.perf_total,
            state.golden_total,
            state.aisbench_baseline,
            state.collected,
            state.parsed,
            state.loads,
            json.dumps(state.bench_live, sort_keys=True),
        )

        if not force and signature == self._state_signature:
            return

        self._state_signature = signature
        self.emitter.emit_record(state.as_event())

    def _refresh_domain_chain(self) -> None:
        chain = self.state.domain_chain
        directory = self.run_dir / "state"
        if chain.order is None:
            snapshot = self._read_json_object(directory / "domain_chain.json") or {}
            chain.order = _slot_names(snapshot.get("chain_order")) or None
        if not self._read_skip_intent:
            intent = self._read_json_object(directory / "intent.json")
            if intent is not None:
                skipped = _slot_names(intent.get("skip_domains", []))
                if skipped is not None:
                    chain.skipped = list(dict.fromkeys([*skipped, *chain.skipped]))
                    self._read_skip_intent = True
        if self._saw_phase_event:
            return
        # An archived run may retain phase.json without its event stream.
        # Read new atomic snapshots until the live stream takes over.
        path = directory / "phase.json"
        try:
            stat = path.stat()
        except OSError:
            return
        signature = (stat.st_size, stat.st_mtime_ns)
        if signature == self._phase_snapshot_stat:
            return
        snapshot = self._read_json_object(path)
        if snapshot is None or not isinstance(snapshot.get("history"), list):
            return
        self._phase_snapshot_stat = signature
        self._restore_transitions(snapshot["history"])
        phase = snapshot.get("phase")
        if isinstance(phase, str) and phase:
            self.state.phase = phase
            self.state.blocked_from = str(snapshot.get("blocked_from") or chain.active) if phase == "BLOCKED" else ""
            chain.transition(self.state.blocked_from, phase)
            self.state.outer = str(snapshot.get("outer") or "")
            self.state.inner = str(snapshot.get("inner") or "")
            if isinstance(snapshot.get("round_no"), int):
                self.state.round = snapshot["round_no"]

    def _restore_transitions(self, history: list[Any]) -> None:
        chain = self.state.domain_chain
        chain.visited.clear()
        chain.completed.clear()
        chain.failed.clear()
        chain.active = ""
        for edge in history:
            if isinstance(edge, dict):
                chain.transition(str(edge.get("from") or ""), str(edge.get("to") or ""))

    def _emit_progress(self) -> None:
        """Say the run's progress account when it changed, said whole.

        The account lives at the top level of the run root's state.json: a
        ``stages`` array, one item per phase, each item carrying that phase's
        own step list -- the same shape the kernel agent's state.json keeps
        its stages in (one file, each writer its own keys). The account is
        one phase per step -- outputs while it works, summary and metrics at
        exit -- and the pane keeps the last whole of it, so it is forwarded
        as one row on every change rather than diffed. ``updated_at`` moves
        on every save the coordinator makes, so an account that did not
        change does not say itself again. Missing, unreadable or
        wrongly-shaped is not an error: a run that never wrote one is
        watched exactly as before.
        """
        doc = self._read_progress()

        if doc is None:
            return

        if self._note_measure_totals(doc):
            self._emit_state()

        if not isinstance(doc.get("steps"), dict):
            return

        if (
            self._replayed_stop
            and self.state.stopped in RESUMABLE_STOPS
            and doc.get("status") == "running"
            and self._after_resume_launch(doc.get("updated_at"))
        ):
            self._mark_resumed()
            self._emit_state()

        if (
            doc.get("status") == "closed"
            and doc.get("current_phase") == "close"
            and "close" in doc["steps"]
            and self.state.phase in {"", "CLOSE"}
            and self.state.stopped in {"", "closed"}
        ):
            # An archive may keep the coordinator's completed progress only.
            if self.state.phase == "":
                self.state.domain_chain.transition("", "CLOSE")
                self.state.phase = "CLOSE"
            self.state.stopped = "closed"
            self._is_terminal = True

        if doc == self._progress_sent:
            return

        self._progress_sent = doc
        self.emitter.emit(
            "run_progress",
            currentPhase=str(doc.get("current_phase") or ""),
            status=str(doc.get("status") or ""),
            steps=doc.get("steps"),
            updatedAt=doc.get("updated_at"),
            at=_iso(),
        )

    def _note_measure_totals(self, doc: dict[str, Any]) -> bool:
        """轮次分母取进度账里的 ``rounds``：基线 4 轮（预热 + 3 计量）、终测
        1～3 轮，由 ``progress.expect`` 预置。读不到时 ``as_event`` 回落旧常量。
        出：是否更新了分母（调用方据此补发一次状态，不额外读进度账）。
        """
        stages = doc.get("steps")
        if not isinstance(stages, dict):
            return False
        changed = False
        wanted = {"baseline.aisbench_perf": "perf_total",
                  "baseline.aisbench_gpqa": "golden_total"}
        for stage in stages.values():
            checklist = stage.get("checklist") if isinstance(stage, dict) else None
            if not isinstance(checklist, list):
                continue
            for item in checklist:
                if not isinstance(item, dict):
                    continue
                attr = wanted.get(str(item.get("key") or ""))
                rounds = item.get("rounds")
                if attr and type(rounds) is int and rounds > 0 and getattr(self.state, attr) != rounds:
                    setattr(self.state, attr, rounds)
                    changed = True
        return changed

    def _read_progress(self) -> dict[str, Any] | None:
        """The run's progress account: the ``stages`` array at the run root's
        state.json top level -- kernel-shaped, one item per phase, each item
        carrying that phase's own step list -- translated here into the
        account shape the pane has always consumed. Missing, unreadable or
        wrongly-shaped is not an error: a run that never wrote one is watched
        exactly as before.
        """
        host = self._read_json_object(self._progress_host)
        if host is not None and isinstance(host.get("stages"), list):
            return self._stages_to_account(host)
        return None

    def _settle_end(self, attempts: int = 10, pause: float = 0.1) -> None:
        """Say the end once the run is over, giving the end its moment.

        The stop record and the completed CLOSE stage are written separately.
        Give the latter time to land, with a bound for runs that stop elsewhere.
        """
        for _ in range(attempts):
            self._drain_control()
            doc = self._read_progress()
            steps = None if doc is None else doc.get("steps")

            if doc is not None and doc.get("status") == "closed" and isinstance(steps, dict) and "close" in steps:
                self._settle_progress()
                return

            time.sleep(pause)

        self._settle_progress()

    def _settle_progress(self) -> None:
        """Say the progress account as it stands: deduped, so an account already
        said says nothing more here."""
        self._emit_progress()

    # phase file key <-> machine phase name, and the letter the pane draws:
    # all three are mirrors of tuner/state/progress.py's PHASE_CATALOG (the
    # single source). Keep this table in step with it.
    _PHASE_NAMES = {
        "INIT": ("initialization", "A"),
        "PREFLIGHT": ("preflight", "B"),
        "BASELINE": ("baseline", "C+D"),
        "PROFILE": ("profile", "E"),
        "DOMAIN_QUANT": ("quant", "DQ"),
        "DOMAIN_KERNEL": ("kernel", "E′"),
        "DOMAIN_HYPERPARAM": ("hyperparam", "DH"),
        "FINAL_BENCH": ("final_bench", "FB"),
        "CLOSE": ("close", "Z/Y"),
    }

    # The projection layer's one-line intro per phase: what the phase is for,
    # shown under the phase's name when the run enters it (the pane drops it
    # again when the phase folds). UI words only -- the disk carries no intro.
    _PHASE_INTROS = {
        "INIT": "登记调优意图、目标与预算，校验输入齐备",
        "PREFLIGHT": "解析 e2e 配置，核对 vllm/npu-smi/ais_bench 与端口，落版本快照",
        "BASELINE": "启动原始服务，采集性能与精度基线",
        "PROFILE": "整机画像：采集全网性能特征，为热点归因提供依据",
        "DOMAIN_QUANT": "量化 agent 调起：底座量化、逐轮适配与精度评测",
        "DOMAIN_KERNEL": "拉起 kernel agent（含 profile-agent 子代理）：归因 → 提案 → 逐支实测与判定",
        "DOMAIN_HYPERPARAM": "超参调优 agent 调起、实测与判定",
        "FINAL_BENCH": "启动优化后服务，采集最终性能与精度基线",
        "CLOSE": "生成终报，回收服务与租约",
    }

    # The projection layer's own words for the machine's task kinds: what a
    # person reads on the pane. The disk keeps the native kind alone
    # (bench.golden, env.snapshot -- the same vocabulary WorkflowState's
    # current_step uses); the human words live only here, in the projection.
    # A kind without a row shows itself -- never an error, never a blank.
    _STEP_LABELS = {
        "env.resolve": "解析 e2e 配置",
        "env.preflight_check": "核对环境",
        "env.check_aisbench": "检查 AISBench",
        "env.versions": "落版本快照",
        "service.start": "起 vLLM 服务",
        "bench.golden": "golden 精度采样",
        "env.snapshot": "环境快照",
        "bench.perf": "吞吐压测",
        "baseline.aisbench_perf": "AISBench 稳态性能基线",
        "baseline.aisbench_gpqa": "AISBench GPQA 精度基线",
        "report.perf_aggregate": "性能统计",
        "report.accuracy_aggregate": "精度统计",
        "domain.post_run_verifier": "调优后置验证",
        "bench.aggregate": "性能汇总",
        "report.golden_compare": "golden 结果比较",
        "report.baseline_summary": "基线摘要落盘",
        "final_report": "生成终报",
        "service.stop": "停服务回收",
    }

    # The two accounts keep their stage status in different words: the run
    # root's account says ``done``, the kernel runtime's own says
    # ``completed`` (its vocabulary is a frozen upstream contract, so it is
    # left on disk as written). The pane reads one vocabulary for both, and
    # this table is where the two meet -- the kernel's word translated on the
    # way out. Every other status (pending/running/skipped/failed/interrupted)
    # is spelled the same on both sides and passes through.
    _KERNEL_STATUS = {"completed": "done"}

    # The projection layer's words for the kernel agent's own stages. The role
    # runtime writes them in its own vocabulary (intake, source_mapping,
    # optimization, ...), which places the agent for the machine and says little
    # to a person; the disk keeps the runtime's words untouched and the pane
    # reads these. A stage without a row shows itself -- never an error, never a
    # blank.
    _KERNEL_STAGE_LABELS = {
        "intake": "接单",
        "source_mapping": "定位热点",
        "baseline": "基线量测",
        "analysis": "归因分析",
        "optimization": "候选优化",
        "e2e_self_test": "整网复验",
        "delivery": "交卷",
    }

    # The projection layer's words for the hyperparam agent's own stages, the
    # same deal as the kernel's table: the role runtime writes them in OptiX's
    # own vocabulary (preparation, search, ...), and the pane reads these --
    # the same words the engine's own monitor says (monitor_render.py), so the
    # two faces of the same run never disagree. A stage without a row shows
    # itself -- never an error, never a blank.
    _OPTIX_STAGE_LABELS = {
        "preparation": "准备",
        "baseline": "OptiX 基线",
        "search": "候选寻优",
        "verification": "独立复测",
        "delivery": "交付",
    }

    # The projection layer's words for the quant agent's own stages, the same
    # deal again: the quant protocol (quant/agent.md §1.1) walks its own
    # vocabulary (goal, env_quant, fp_eval, ...) and the disk keeps it
    # untouched. A stage without a row shows itself -- never an error, never a
    # blank.
    _QUANT_STAGE_LABELS = {
        "goal": "定目标",
        "env_quant": "备量化环境",
        "fp_eval": "FP 基线",
        "strategy": "定量化策略",
        "adapt": "适配登记",
        "quantize": "执行量化",
        "evaluate": "评测",
        "summary": "收口",
    }

    _ROLE_STAGES = {
        "kernel": _KERNEL_STAGE_LABELS,
        "hyperparam": _OPTIX_STAGE_LABELS,
        "quant": _QUANT_STAGE_LABELS,
    }

    def _stages_to_account(self, host: dict[str, Any]) -> dict[str, Any] | None:
        """Translate the kernel-shaped account (``stages`` array) into the
        phase-per-key account the pane consumes (``steps`` mapping).

        The pane's contract is unchanged: same fields, same spellings. Only
        the disk shape moved -- one list at the top level instead of a
        nested mapping, with ``visit``/``finished_at`` renamed ``runs``/
        ``ended_at``, step items keyed ``id`` instead of ``key``, and the
        projection's own words carried as each step's ``title``.
        """
        stages = host.get("stages")
        if not isinstance(stages, list):
            return None
        steps: dict[str, Any] = {}
        current_phase = ""
        current_stage = str(host.get("current_stage") or "")
        for stage in stages:
            if not isinstance(stage, dict):
                continue
            phase = str(stage.get("id") or "")
            mapping = self._PHASE_NAMES.get(phase)
            if mapping is None and re.fullmatch(r"DOMAIN_[A-Z][A-Z0-9_]*", phase):
                mapping = (phase.removeprefix("DOMAIN_").lower(), "")
            if mapping is None:
                continue
            # The array holds all nine phases from the start (the account is
            # built whole, like the kernel agent's initialize); the pane's
            # phase groups appear as the run reaches them -- a phase the run
            # never entered (visit 0, still pending) says nothing here.
            if not int(stage.get("visit") or 0):
                continue
            key, letter = mapping
            if phase == current_stage:
                current_phase = key
            checklist = stage.get("steps")
            checklist = checklist if isinstance(checklist, list) else []
            items = []
            for item in checklist:
                if not isinstance(item, dict):
                    continue
                kind = str(item.get("id") or "")
                entry = {
                    "key": kind,
                    "title": self._STEP_LABELS.get(kind, kind),
                    "intro": "",
                }
                for field in (
                    "status", "result", "metrics", "rounds", "rounds_done",
                    "rounds_detail", "attempt",
                ):
                    if field in item:
                        entry[field] = item[field]
                items.append(entry)
            steps[key] = {
                "phase": phase,
                "letter": letter,
                "title": phase,
                "intro": self._PHASE_INTROS.get(phase, ""),
                "status": str(stage.get("status") or "pending"),
                "runs": int(stage.get("visit") or 0),
                "started_at": stage.get("started_at"),
                "ended_at": stage.get("finished_at"),
                "reason": stage.get("reason"),
                "checklist": items,
                "outputs": stage.get("outputs") if isinstance(stage.get("outputs"), list) else [],
                "summary": stage.get("summary"),
                "metrics": stage.get("metrics"),
            }
            if key in self._ROLE_STAGES:
                steps[key]["roleStages"] = list(self._ROLE_STAGES[key].values())
        return {
            "current_phase": current_phase,
            "status": str(host.get("status") or ""),
            "steps": steps,
            "updated_at": host.get("updated_at"),
        }

    def _read_json_object(self, path) -> dict[str, Any] | None:
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

        return doc if isinstance(doc, dict) else None

    def _emit_kernel_state(self) -> None:
        """Say the kernel agent's own account when it changed, whole.

        The kernel slot runs one invocation per workspace (``kernel/<cX-rY>/``),
        and each keeps its ``state.json``: the stages it walked, the candidate
        it is trying, a heartbeat while it runs. A run of several invocations
        holds several files; the one with the freshest heartbeat is the
        invocation that is live now, and its account is the one said -- the
        others are history the spine's slots already tell. ``heartbeat_at``
        moves on every beat the runtime makes (10s), so an account that did
        not change does not say itself again. Missing, unreadable or
        wrongly-shaped is not an error: a run before the kernel phase, or
        recorded before the runtime wrote one, is watched exactly as before.
        """
        candidates: list[tuple[str, str, str, dict[str, Any]]] = []

        try:
            paths = sorted(self._kernel_dir.glob("*/state.json"))
        except OSError:
            return

        for path in paths:
            try:
                doc = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue

            if not isinstance(doc, dict) or not isinstance(doc.get("stages"), list):
                continue

            invocation = path.parent.name
            candidates.append(
                (
                    str(doc.get("heartbeat_at") or ""),
                    str(doc.get("updated_at") or ""),
                    invocation,
                    doc,
                )
            )

        if not candidates:
            return

        heartbeat, updated, invocation, doc = max(
            candidates, key=lambda item: (item[0], item[1], item[2])
        )

        if doc == self._kernel_sent and invocation == self._kernel_invocation:
            return

        self._kernel_sent = doc
        self._kernel_invocation = invocation

        stages = [
            {
                "key": str(stage.get("id") or ""),
                "id": self._KERNEL_STAGE_LABELS.get(
                    str(stage.get("id") or ""), str(stage.get("id") or "")
                ),
                "status": self._KERNEL_STATUS.get(
                    str(stage.get("status") or ""), str(stage.get("status") or "")
                ),
                "visit": stage.get("visit"),
                "verification": str(stage.get("verification") or "") or None,
            }
            for stage in doc.get("stages", [])
            if isinstance(stage, dict)
        ]
        error = doc.get("error") if isinstance(doc.get("error"), dict) else None

        finalization = doc.get("finalization")
        finalization = finalization if isinstance(finalization, dict) else {}
        self.emitter.emit(
            "kernel_progress",
            invocation=invocation,
            executionStatus=str(doc.get("execution_status") or ""),
            executionId=doc.get("execution_id"),
            domainStatus=str(doc.get("domain_status") or ""),
            deliveryCheck=finalization.get("delivery_check"),
            startedAt=doc.get("started_at"),
            stage=str(doc.get("current_stage") or "") or None,
            step=str(doc.get("current_step") or "") or None,
            candidateId=str(doc.get("candidate_id") or "") or None,
            bestCandidateId=str(doc.get("best_candidate_id") or "") or None,
            message=doc.get("message"),
            attempt=doc.get("attempt"),
            heartbeatAt=str(doc.get("heartbeat_at") or "") or None,
            stages=stages,
            error=error,
            at=_iso(),
        )

    def _emit_optix_state(self) -> None:
        """Say the hyperparam agent's own account when it changed, whole.

        The hyperparam slot runs one invocation per workspace
        (``domains/hyperparam/<cX-rY>/``), and each keeps its ``state.json`` --
        written by the role runtime it shares with the kernel (workflow
        ``optix/v1``: the stages it walked, the candidate it is trying, a
        heartbeat while it runs, and the search's own count of its inner walk).
        The live invocation is the freshest heartbeat, the same word the
        kernel's account lives by; the file's own numbers are left to the
        spine's domain metrics, which is where the pane reads every close.
        Missing, unreadable or wrongly-shaped is not an error: a run without
        hyperparam work is watched exactly as before.
        """
        candidates: list[tuple[str, str, str, dict[str, Any]]] = []

        try:
            paths = sorted(self._optix_dir.glob("*/state.json"))
        except OSError:
            return

        for path in paths:
            try:
                doc = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue

            if not isinstance(doc, dict) or not isinstance(doc.get("stages"), list):
                continue

            # The role runtime stamps its file with the workflow it serves:
            # only optix's own account is this channel's to say.
            if str(doc.get("workflow") or "") != "optix/v1":
                continue

            invocation = path.parent.name
            candidates.append(
                (
                    str(doc.get("heartbeat_at") or ""),
                    str(doc.get("updated_at") or ""),
                    invocation,
                    doc,
                )
            )

        if not candidates:
            return

        _, _, invocation, doc = max(
            candidates, key=lambda item: (item[0], item[1], item[2])
        )

        if doc == self._optix_sent and invocation == self._optix_invocation:
            return

        self._optix_sent = doc
        self._optix_invocation = invocation

        stages = [
            {
                "key": str(stage.get("id") or ""),
                "id": self._OPTIX_STAGE_LABELS.get(
                    str(stage.get("id") or ""), str(stage.get("id") or "")
                ),
                "status": self._KERNEL_STATUS.get(
                    str(stage.get("status") or ""), str(stage.get("status") or "")
                ),
                "visit": stage.get("visit"),
                "verification": str(stage.get("verification") or "") or None,
            }
            for stage in doc.get("stages", [])
            if isinstance(stage, dict)
        ]
        error = doc.get("error") if isinstance(doc.get("error"), dict) else None
        progress = doc.get("step_progress")
        progress = progress if isinstance(progress, dict) else None

        finalization = doc.get("finalization")
        finalization = finalization if isinstance(finalization, dict) else {}
        self.emitter.emit(
            "optix_progress",
            invocation=invocation,
            executionStatus=str(doc.get("execution_status") or ""),
            executionId=doc.get("execution_id"),
            domainStatus=str(doc.get("domain_status") or ""),
            deliveryCheck=finalization.get("delivery_check"),
            startedAt=doc.get("started_at"),
            stage=str(doc.get("current_stage") or "") or None,
            step=str(doc.get("current_step") or "") or None,
            candidateId=str(doc.get("candidate_id") or "") or None,
            bestCandidateId=str(doc.get("best_candidate_id") or "") or None,
            message=doc.get("message"),
            attempt=doc.get("attempt"),
            heartbeatAt=str(doc.get("heartbeat_at") or "") or None,
            stages=stages,
            error=error,
            stepProgress=progress,
            at=_iso(),
        )

    def _with_live_quant_stage(self, path: Path, doc: dict[str, Any]) -> dict[str, Any]:
        """Use AGFSM's stage and AISBench's eval count for the current attempt."""
        held = self._quant_live_held
        self._quant_live_held = None
        if self.state.phase != "DOMAIN_QUANT" or doc.get("execution_status") != "running":
            return doc
        try:
            workspace = path.parent.resolve()
            reported = path.stat().st_mtime_ns
            fsm_paths = sorted(
                candidate
                for runs_dir in ("runs", ".agfsm-runs")
                for candidate in (workspace / runs_dir).glob("*/state.json")
            )
        except (OSError, RuntimeError, ValueError):
            return doc

        # Older reports without an absolute attempt start can only use newer writes.
        earliest_native = reported + 1
        try:
            started_at = datetime.fromisoformat(str(doc.get("started_at") or ""))
            if started_at.utcoffset() is not None:
                epoch_seconds = int(started_at.replace(microsecond=0).timestamp())
                earliest_native = epoch_seconds * 1_000_000_000 + started_at.microsecond * 1_000
        except (OSError, OverflowError, ValueError):
            pass

        # AGFSM has its own run IDs. The invocation's directory is what binds
        # these native states to the role, even when it selects a different ID.
        latest = None
        for fsm_path in fsm_paths:
            try:
                written = fsm_path.stat()
                if written.st_mtime_ns < earliest_native or not fsm_path.resolve().is_relative_to(workspace):
                    continue
            except (OSError, RuntimeError, ValueError):
                continue
            fsm = self._read_json_object(fsm_path) or {}
            if fsm.get("flow") != "model_quantization" or fsm.get("run_id") != fsm_path.parent.name:
                continue
            earliest_native = written.st_mtime_ns + 1
            latest = (str(fsm.get("state") or "").lower(), written)

        if latest is None:
            return doc
        stage, native_stat = latest
        if stage not in self._QUANT_STAGE_LABELS:
            return doc

        if stage != doc.get("current_stage"):
            # The role owns its metrics and verdict. AGFSM says which stage is
            # running, including a repeat of an earlier stage.
            step = {"goal": "prepare", "env_quant": "prepare", "fp_eval": "fp_baseline", "summary": "record"}
            doc = {
                **doc,
                "current_stage": stage,
                "current_step": step.get(stage, stage),
                "updated_at": (
                    datetime.fromtimestamp(native_stat.st_mtime, timezone.utc).isoformat()
                    if native_stat.st_mtime_ns > reported else doc.get("updated_at")
                ),
                "message": None,
                "step_progress": None,
                "stages": [
                    {**item, "status": "running"} if isinstance(item, dict) and item.get("id") == stage else item
                    for item in doc["stages"]
                ],
            }

        if stage not in {"fp_eval", "evaluate"}:
            return doc

        progress = None
        try:
            raw_root = self._quant_eval_raw_root(workspace, native_stat.st_mtime)
            if raw_root is not None:
                scope = (raw_root, native_stat.st_mtime_ns)
                live = _bench_progress(raw_root)
                if live is None and held is not None and held[:2] == scope:
                    live = held[2]
                if live is not None:
                    self._quant_live_held = (*scope, live)
                    progress = {"completed": live["requests"], "total": live["total"], "unit": "samples"}
        except (OSError, RuntimeError, ValueError):
            pass
        return doc if progress is None else {**doc, "step_progress": progress}

    def _quant_eval_raw_root(self, workspace: Path, since: float) -> Path | None:
        """Find the one active local eval from this AGFSM stage."""
        active = set()
        # The quant dispatch contract stores each eval_only request here and its
        # task under workspace/a. Resolve locally so a mounted run can be
        # watched from a different container path than its recorded allowed_root.
        dispatch = workspace / "evidence/workflow/aisbench/dispatch"
        for envelope in dispatch.glob("*/top_input.json"):
            if envelope.resolve() != envelope:
                continue
            request = self._read_json_object(envelope) or {}
            task = request.get("task")
            if not isinstance(task, dict) or task.get("action") != "eval_only":
                continue
            raw_root = self._active_eval_raw_root(workspace / "a", task.get("id"), since=since)
            if raw_root is not None:
                active.add(raw_root)
        return next(iter(active)) if len(active) == 1 else None

    def _active_eval_raw_root(self, runtime: Path, task_id: Any, *, since: float | None = None) -> Path | None:
        if not isinstance(task_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", task_id):
            return None
        root = runtime / task_id
        state_path = root / "state.json"
        index_path = root / "results/operation-index.json"
        if state_path.resolve() != state_path or index_path.resolve() != index_path:
            return None
        state = self._read_json_object(state_path) or {}
        operation_id = state.get("operation_id")
        if state.get("task_id") != task_id or state.get("task_cancelled"):
            return None
        if not isinstance(operation_id, str) or not re.fullmatch(r"[0-9a-f]{32}", operation_id):
            return None
        index = self._read_json_object(index_path) or {}
        operations = index.get("operations")
        if index.get("task_id") != task_id or not isinstance(operations, dict):
            return None
        operation = operations.get(operation_id)
        if not isinstance(operation, dict) or operation.get("operation_id") != operation_id:
            return None
        if operation.get("kind") != "eval" or operation.get("status") != "RUNNING":
            return None
        if since is not None:
            try:
                accepted_at = datetime.fromisoformat(str(operation.get("time") or ""))
                if accepted_at.utcoffset() is None or accepted_at.timestamp() < since:
                    return None
            except (OSError, OverflowError, ValueError):
                return None
        raw_root = root / "results" / operation_id / "benchmark/outputs"
        return raw_root if raw_root.resolve() == raw_root else None

    def _emit_quant_state(self) -> None:
        """Say the quant agent's own account when it changed, whole.

        The quant slot runs one invocation per workspace
        (``domains/quant/<cX-rY>/``), and each keeps its ``state.json`` -- the
        stages it walked, the step it is on, the candidate it is trying
        (workflow ``quant/v1``, quant/agent.md §1.1). The protocol keeps no
        heartbeat -- its writer is not a resident process, it rewrites the file
        whole after every move -- so ``updated_at`` stands where the kernel's
        heartbeat stands, and the freshest write is the invocation the pane
        reads. The file also carries the two numbers this slot is about (its
        ``metrics``: the FP baseline an evaluation measured and the best score
        a round reached), said while it works so the reading exists before the
        slot closes. Missing, unreadable or wrongly-shaped is not an error: a
        run without quant work is watched exactly as before.
        """
        candidates: list[tuple[str, Path, dict[str, Any]]] = []

        try:
            paths = sorted(self._quant_dir.glob("*/state.json"))
        except OSError:
            return

        for path in paths:
            try:
                doc = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue

            if not isinstance(doc, dict) or not isinstance(doc.get("stages"), list):
                continue

            # The quant protocol stamps its file with the workflow it serves --
            # only its own account is this channel's to say.
            if str(doc.get("workflow") or "") != "quant/v1":
                continue

            candidates.append((str(doc.get("updated_at") or ""), path, doc))

        if not candidates:
            return

        _, path, doc = max(
            candidates, key=lambda item: (item[0], item[1].parent.name)
        )
        invocation = path.parent.name
        doc = self._with_live_quant_stage(path, doc)

        if doc == self._quant_sent and invocation == self._quant_invocation:
            return

        self._quant_sent = doc
        self._quant_invocation = invocation

        stages = [
            {
                "key": str(stage.get("id") or ""),
                "id": self._QUANT_STAGE_LABELS.get(
                    str(stage.get("id") or ""), str(stage.get("id") or "")
                ),
                "status": self._KERNEL_STATUS.get(
                    str(stage.get("status") or ""), str(stage.get("status") or "")
                ),
                "visit": stage.get("visit"),
                "verification": str(stage.get("verification") or "") or None,
            }
            for stage in doc.get("stages", [])
            if isinstance(stage, dict)
        ]
        error = doc.get("error") if isinstance(doc.get("error"), dict) else None
        progress = doc.get("step_progress")
        progress = progress if isinstance(progress, dict) else None

        # The protocol's own readings, said while it works: a number or
        # nothing -- a null is its own "not measured yet", and anything that is
        # not a number is not a reading.
        metrics = doc.get("metrics")
        metrics = metrics if isinstance(metrics, dict) else {}
        numbers: dict[str, float | None] = {}

        for key in ("baseline", "best"):
            value = metrics.get(key)
            numbers[key] = (
                value
                if isinstance(value, (int, float)) and not isinstance(value, bool)
                else None
            )

        finalization = doc.get("finalization")
        finalization = finalization if isinstance(finalization, dict) else {}
        self.emitter.emit(
            "quant_progress",
            invocation=invocation,
            executionStatus=str(doc.get("execution_status") or ""),
            executionId=doc.get("execution_id"),
            domainStatus=str(doc.get("domain_status") or ""),
            deliveryCheck=finalization.get("delivery_check"),
            startedAt=doc.get("started_at"),
            stage=str(doc.get("current_stage") or "") or None,
            step=str(doc.get("current_step") or "") or None,
            candidateId=str(doc.get("candidate_id") or "") or None,
            bestCandidateId=str(doc.get("best_candidate_id") or "") or None,
            message=doc.get("message"),
            attempt=doc.get("attempt"),
            heartbeatAt=str(doc.get("updated_at") or "") or None,
            stages=stages,
            error=error,
            stepProgress=progress,
            baseline=numbers["baseline"],
            best=numbers["best"],
            at=_iso(),
        )

    def _emit_token_budget(self) -> None:
        """Say the run's token budget ledger when it changed, whole.

        The meter (orchestrator side) keeps ``state/token-usage.json`` -- spent,
        effective, remaining, exhausted, the per-role split and whether output
        tokens are exact or estimated (the accounting scope; on gateways that
        do not relay output usage the display says so instead of pretending).
        Missing, unreadable or wrongly-shaped is not an error: a run without
        the ledger (old runs, or none spent yet) is watched exactly as before.
        """
        path = self.run_dir / "state" / "token-usage.json"
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return

        if not isinstance(doc, dict) or doc.get("version") != 1:
            return

        budget = doc.get("budget")
        if not isinstance(budget, dict) or budget.get("spent_tokens") is None:
            return

        if doc == self._token_sent:
            return

        self._token_sent = doc

        per_role = doc.get("per_role")
        per_role = per_role if isinstance(per_role, dict) else {}

        self.emitter.emit(
            "token_budget",
            spentTokens=budget.get("spent_tokens"),
            effectiveTokens=budget.get("effective_tokens"),
            remainingTokens=budget.get("remaining_tokens"),
            exhausted=bool(budget.get("exhausted")),
            inflightTokens=doc.get("inflight_tokens"),
            accountingScope=str(doc.get("accounting_scope") or "") or None,
            meterError=str(doc.get("meter_error") or "") or None,
            perRole={str(k): v for k, v in per_role.items()},
            at=_iso(),
        )

    def _emit_runtime_ledger(self) -> None:
        """Say the run's slot ledger when it changed, one row per slot, whole.

        The ledger (``state/agent-runtime.json``) is the executors' own account
        of every domain slot: one entry each, the coarse phase it stands in
        (running / delivered / failed), and -- when the slot's agent keeps an
        account of its own -- the progress that account says, read here so the
        pane shows "做到哪一步" without a second channel. Said whole on every
        change, the same way the run's progress account is: the pane keeps the
        last whole of it, never a mix of two reads. Missing, unreadable or
        wrongly-shaped is not an error: a run whose executors predate the
        ledger is watched exactly as before.
        """
        doc = self._read_json_object(self._ledger_path)

        if doc is None or not isinstance(doc.get("slots"), dict):
            return

        slots: dict[str, Any] = {}
        for name in sorted(doc.get("slots")):
            entry = doc["slots"][name]
            if not isinstance(entry, dict):
                continue
            slots[str(name)] = {
                "slot": str(entry.get("slot") or name),
                "phase": str(entry.get("phase") or ""),
                "attempt": entry.get("attempt"),
                "agentStatus": str(entry.get("agent_status") or "") or None,
                "detail": str(entry.get("detail") or "") or None,
                "proposals": entry.get("proposals"),
                "proposalsRejected": entry.get("proposals_rejected"),
                "claimedE2eDeltaPct": entry.get("claimed_e2e_delta_pct"),
                "claimedVs": str(entry.get("claimed_vs") or "") or None,
                "errorClass": str(entry.get("error_class") or "") or None,
                "error": str(entry.get("error") or "") or None,
                "workspace": str(entry.get("workspace") or "") or None,
                "updatedAt": str(entry.get("updated_at") or "") or None,
                "agentProgress": self._ledger_agent_progress(entry),
            }

        if not slots:
            return

        if doc == self._ledger_sent:
            return

        self._ledger_sent = doc
        self.emitter.emit(
            "runtime_ledger",
            slots=[slots[name] for name in sorted(slots)],
            updatedAt=str(doc.get("updated_at") or "") or None,
            at=_iso(),
        )

    def _ledger_agent_progress(self, entry: dict[str, Any]) -> dict[str, Any] | None:
        """The slot agent's own progress, read out of its workspace state.json
        where the ledger points -- the same file the kernel/optix/quant
        channels say whole. Only the summary a ledger row can carry: the
        stages walked, the step it is on, its own message. Missing is the
        ordinary shape (a non-protocol domain, a dead-before-init agent)."""
        workspace = str(entry.get("workspace") or "")

        if not workspace:
            return None

        doc = self._read_json_object(self.run_dir / workspace / "state.json")

        if doc is None or not isinstance(doc.get("stages"), list):
            return None

        stages = doc["stages"]
        done = sum(
            1
            for stage in stages
            if isinstance(stage, dict) and stage.get("status") == "completed"
        )
        running = next(
            (
                str(stage.get("id"))
                for stage in stages
                if isinstance(stage, dict) and stage.get("status") == "running"
            ),
            None,
        )
        message = str(doc.get("message") or "").strip()

        return {
            "done": done,
            "total": len(stages),
            "stage": str(doc.get("current_stage") or "") or running,
            "status": str(doc.get("execution_status") or "") or None,
            "message": message or None,
        }

    def _heartbeat(self) -> None:
        """Say the state again while a task runs, so a pane's clock keeps moving.

        A long task writes nothing between its start and its end: the state the
        pane hears stops, and the elapsed of the task it draws freezes at the
        last event it saw. While anything is running, the unchanged state is
        said again on a slow heartbeat -- the pane re-reads its clock with each
        one, and the row keeps time with the work.
        """
        now = self.clock()

        if not self.state.running:
            # Nothing to time: the next task's first heartbeat is a full beat
            # after it starts, not the leftover of a quiet stretch before it.
            self._last_heartbeat = now

            return

        if now - self._last_heartbeat >= HEARTBEAT_SECONDS:
            self._last_heartbeat = now
            self._emit_state(force=True)

    # ---------------------------------------------------------------- agents

    def _refresh_agents(self) -> None:
        for invocation in self.index.refresh():
            agent = self.agents.get(invocation.invocation_id)

            if agent is None:
                self._add_agent(invocation)
                agent = self.agents[invocation.invocation_id]
            else:
                agent.invocation = invocation

            if invocation.status and invocation.status != agent.reported_status:
                self._report_result(agent)
            elif not invocation.status and not agent.reported_status:
                delivered = self._delivered_by_account(self._account_word(invocation))

                if delivered is not None:
                    # Kept on the invocation (and so on the index's cached copy
                    # of it): the file on disk is never touched, and a later
                    # result file that disagrees is still reported as its own.
                    invocation.status, invocation.final_text = delivered
                    self._report_result(agent)

        self._decide_sources()

    def _account_word(self, invocation: Invocation) -> str:
        """The word the run's own account files this invocation's slot under.

        The account's steps are keyed by the slot a phase runs (``kernel``,
        ``hyperparam``), and a slot's agent is a role that need not
        carry the same name -- the hyperparam slot is served by the ``optix``
        role, so the role alone no longer names the step. The invocation's own
        id carries the slot for exactly this mapping
        (``brief-hyperparam-c0-r1:<uuid>``); an older id that names no slot
        falls back to the role, which was the account's own word when the two
        agreed.
        """
        # The run's own files redact every digit, so the round numbers the id
        # spells arrive as ``[REDACTED]``: the slot's own word is letters and
        # survives whole, and that is the word being read for.
        slot = re.match(r"brief-([A-Za-z0-9_]+?)-c(?:\d+|\[REDACTED\])-r(?:\d+|\[REDACTED\])", invocation.invocation_id)

        return slot.group(1) if slot is not None else invocation.role

    def _delivered_by_account(self, role: str) -> tuple[str, str] | None:
        """What the run's own account closes an agent with, when no result file did.

        The reaper that collects a domain round can kill the agent's process in
        the moment between its delivery and the SDK's own closing write: the
        invocation directory then never holds a ``result.json``, and a pane that
        waits on that file alone shows a finished agent as working forever. The
        run's progress file is the other fact: its steps are keyed by the
        phase's file word, a domain agent's role is that same word (`kernel`),
        and a step finished ``done`` says the agent delivered -- its summary is
        the closing account the result file would have carried.

        None when the account says nothing: no progress file, no step by that
        word, or the step still running (a phase the run re-entered re-opens
        its step, and its earlier agent is not closed by a running one).
        """
        steps = self._progress_sent.get("steps") if isinstance(self._progress_sent, dict) else None

        if not isinstance(steps, dict):
            return None

        entry = steps.get(role)

        if not isinstance(entry, dict) or entry.get("status") != "done":
            return None

        summary = str(entry.get("summary") or "")

        # The kernel step's summary opens with the agent's own verdict
        # (`agent completed · ...`, `agent failed · ...`): that first word is
        # the outcome. Anything else reads as completed -- the step finished,
        # and the words are the account of how.
        verdict = re.match(r"agent (\S+)", summary)

        if verdict is not None and verdict.group(1) not in ("completed", "partial"):
            return ("failed", summary)

        return ("completed", summary)

    def _add_agent(self, invocation: Invocation) -> None:
        agent = Agent(invocation=invocation, since=self.clock())
        self.agents[invocation.invocation_id] = agent

        if invocation.agent_id:
            self.by_agent_id[invocation.agent_id] = invocation.invocation_id

        if invocation.session_id and not self.session_id:
            self.session_id = invocation.session_id

        self.emitter.emit(
            "agent_discovered",
            invocationId=invocation.invocation_id,
            shortId=invocation.short_id,
            parentInvocationId=invocation.parent_invocation_id,
            role=invocation.role,
            sessionId=invocation.session_id,
            agentId=invocation.agent_id,
            at=_iso(),
        )

        if invocation.status:
            self._report_result(agent)

        agent.trace_tail = JsonlTail(invocation.trace_dir / "events.jsonl")

    def _learn_identity(self, invocation: Invocation) -> None:
        """Read the trace for identity only: which transcript this session writes.

        Nothing here consumes the trace: an undecided agent's rows are left for
        the tail to read once its source is chosen, so no row is lost to a
        decision that had not been made yet.
        """
        trace = invocation.trace_dir / "events.jsonl"

        # A session names its cwd before it calls any tool. That is what keeps a
        # slow first turn from losing the native transcript: waiting for the first
        # tool result would outlast the grace and demote the root agent for good.
        cwd = scan_cwd_hint(trace)

        if cwd is not None:
            self._learn_cwd(cwd)

        # A ``transcript_path`` the trace resolved is the authority on both the
        # project directory and the session id.
        hint = scan_transcript_hint(trace)

        if hint is not None:
            self._learn_transcript(*hint)

        # Nothing the trace said resolved: the run's own name still does.
        self._learn_run_project()

    def _learn_cwd(self, cwd: str) -> None:
        """Learn the project directory from the session's own cwd, when it is there.

        A ``transcript_path`` the trace carries stays the authority -- it is what
        the SDK itself resolved. This only finds that same directory earlier, and
        only when Claude Code's encoding of ``cwd`` lands on a directory that
        really exists.
        """
        if self.project_dir is not None:
            return

        project = project_dir_from_cwd(cwd)

        if project.is_dir():
            self.project_dir = project

    def _learn_transcript(self, path: str, session_id: str | None) -> None:
        # An absolute path is the real thing; a relative one (a recorded fixture) is
        # relative to the run directory, exactly as the run's own files are.
        resolved = Path(path) if Path(path).is_absolute() else self.run_dir / path

        # A path the trace no longer spells correctly is not an answer. The trace is
        # heuristic-redacted, so a run recorded before that was fixed carries
        # `…-2[REDACTED]26…` and names a directory that never existed; taking it
        # would point every agent at nothing and keep them all on the trace.
        if not resolved.exists():
            return

        if self.project_dir is None:
            project = project_dir_from(str(resolved), session_id)

            if project is not None and project.is_dir():
                self.project_dir = project

        if session_id and not self.session_id:
            self.session_id = session_id

    def _learn_run_project(self) -> None:
        """Fall back to the project directory filed under this run's own name.

        `~/.claude/projects/<encoded cwd>` carries the run id in its name, so the run
        being watched names its own transcript directory even when its trace cannot
        say what that directory is.
        """
        if self.project_dir is not None:
            return

        project = project_dir_of_run(self.run_dir)

        if project is not None and project.is_dir():
            self.project_dir = project

    def _report_result(self, agent: Agent) -> None:
        invocation = agent.invocation
        status = invocation.status or ""
        agent.reported_status = status

        # The result file keeps the report envelope out and the words in; the
        # envelope is still unwrapped here, so an old run whose result holds the
        # whole wire format reads the same as a new one. The pane draws this line
        # only until the agent's own stream carries the closing words itself --
        # and drops it then, because the run's redaction has mangled this copy.
        if status == "completed":
            self.emitter.emit(
                "agent_completed",
                invocationId=invocation.invocation_id,
                status="completed",
                finalText=clip(unwrap_report(invocation.final_text), 4000),
                at=_iso(),
            )
        elif status:
            self.emitter.emit(
                "agent_failed",
                invocationId=invocation.invocation_id,
                status=status,
                error=clip(unwrap_report(invocation.error or invocation.final_text), 400),
                at=_iso(),
            )

    def _decide_sources(self) -> None:
        """Choose one stream per agent: the transcript when it is there, else the trace.

        Undecided agents wait out a short grace, so a transcript that is written
        a moment after the invocation does not lose to a trace read from its
        first byte. The grace is not served blind: while the run has named no
        project directory, no transcript is addressable yet, so counting down
        would only decide against a transcript that is about to be found. The
        trace is taken once it is visibly talking without naming a directory -- a
        backend that never names one never has a transcript to lose either.

        A transcript that lands after the trace was taken still wins: it is the
        run's own account -- the tool calls with their real results, not the
        redacted event log -- so the agent is read again from its first byte and
        the pane is told to drop what the trace said. Only one account is left
        standing: the pane hears `agent_reset` before the transcript's rows.
        """
        for agent in self.agents.values():
            if agent.source == "msagent-trace":
                self._upgrade_to_transcript(agent)
                continue

            if agent.source != "pending":
                continue

            invocation = agent.invocation
            self._learn_identity(invocation)

            transcript = self._transcript_path(invocation)

            if transcript is not None and transcript.exists():
                agent.source = "claude-transcript"
                agent.transcript_tail = JsonlTail(transcript)
            elif self.clock() - agent.since >= self.transcript_grace:
                if self.project_dir is None and not is_trace_writing(invocation.trace_dir / "events.jsonl"):
                    continue

                agent.source = "msagent-trace"

            if agent.source == "pending":
                continue

            if agent.transcript_tail is None and agent.source == "claude-transcript":
                agent.transcript_tail = JsonlTail(transcript)  # type: ignore[arg-type]

            self.emitter.emit(
                "agent_source",
                invocationId=invocation.invocation_id,
                agentId=invocation.agent_id,
                source=agent.source,
                at=_iso(),
            )
            agent.is_source_reported = True

    def _upgrade_to_transcript(self, agent: Agent) -> None:
        """Take a transcript that appeared after the trace, and start it over."""
        invocation = agent.invocation
        self._learn_identity(invocation)

        transcript = self._transcript_path(invocation)

        if transcript is None or not transcript.exists():
            return

        # A file that is there but still empty has nothing to take over from the
        # trace yet: waiting one more poll costs a row, switching early costs all
        # of them.
        if transcript.stat().st_size == 0:
            return

        # The transcript is read from its first byte even when the pane attached
        # mid-run: the rows it replaces are the trace's, and the trace's are the
        # redacted account. One invocation's own transcript is a handful of rows --
        # the run's history is what a late pane must not replay, not this.
        agent.source = "claude-transcript"
        agent.transcript_tail = JsonlTail(transcript)
        agent.tools_used.clear()

        self.emitter.emit("agent_reset", invocationId=invocation.invocation_id, at=_iso())
        self.emitter.emit(
            "agent_source",
            invocationId=invocation.invocation_id,
            agentId=invocation.agent_id,
            source=agent.source,
            at=_iso(),
        )

    def _transcript_path(self, invocation: Invocation) -> Path | None:
        """The transcript this invocation wrote, found by what the directories hold.

        A run of several slots files one project directory per slot, and no
        single one of them holds every agent, so the invocation's own directory
        comes first (learned from its trace when that resolves), then the run's
        sticky one, then every directory the run's own name files -- where a
        later slot's transcript is found by the session id its own session.json
        carries, unredacted.

        The invocation's own id comes first -- a re-spawned slot's second session
        is not the first one's, and the watch's sticky learned id belongs to
        whichever invocation happened to be discovered first. The run's own files
        redact every digit, so an id that names no file still names a skeleton:
        letters and layout survive, and a skeleton that fits exactly one file is
        that file. Only when no id says anything does the project directory answer
        by its own shape: one run files one session, and its subagents are named
        by their own ids under it. A transcript already given to another agent is
        not given again -- the tuner-test scenario runs two `test-reviewer`
        sessions that must not share one account, and a slot's re-spawned attempt
        must not read the attempt before it.

        The answer, once given, is final for the invocation: a tail is already
        reading that file, and a later poll re-pointing it would splice two
        conversations into one row.
        """
        held = self._transcript_of.get(invocation.invocation_id)

        if held is not None:
            return held

        dirs = self._transcript_dirs(invocation)
        path: Path | None = None

        # The invocation's own session id is tried in every directory before the
        # watch's sticky one: a run of several slots leaves the sticky id naming
        # the first slot's session, and the file that id names -- in the first
        # slot's directory or any other -- is not this agent's account. A file
        # already handed to another agent is nobody's second copy.
        for session_id in dict.fromkeys([invocation.session_id or "", self.session_id or ""]):
            if not session_id:
                continue

            for base in dirs:
                candidate = transcript_paths(base, session_id, invocation.agent_id)

                if candidate is not None and candidate.exists() and candidate not in self._claimed_transcripts:
                    path = candidate
                    break

            if path is not None:
                break

        if path is None:
            for base in dirs:
                found = transcript_by_skeleton(base, invocation.session_id, invocation.agent_id)

                if found is not None:
                    path = found
                    break

        if path is None and self.project_dir is not None:
            root, children, order = transcripts_in(self.project_dir)

            if invocation.parent_invocation_id is None:
                path = None if root in self._claimed_transcripts else root
            elif invocation.agent_id and invocation.agent_id in children:
                candidate = children[invocation.agent_id]

                path = None if candidate in self._claimed_transcripts else candidate
            else:
                for candidate in order:
                    if candidate in self._claimed_transcripts:
                        continue

                    if role_of_transcript(candidate) == invocation.role:
                        path = candidate
                        break

        if path is None or not path.exists():
            return None

        self._transcript_of[invocation.invocation_id] = path
        self._claimed_transcripts.add(path)
        return path

    def _transcript_dirs(self, invocation: Invocation) -> list[Path]:
        """The directories this invocation's transcript may be filed under, nearest first.

        The run's single learned ``project_dir`` is whichever slot's directory
        was found first, so on its own it hides a later slot's transcript and
        leaves that agent on the trace -- the redacted account, which is exactly
        the half a pane cannot finish a thinking row from. The invocation's own
        directory (its trace's hints, when they resolve) comes before it, and
        every directory the run's own name files comes after, where the session
        id an invocation's own files carry tells the right one.
        """
        dirs: list[Path] = []
        own = self._invocation_project_dir(invocation)

        if own is not None:
            dirs.append(own)

        if self.project_dir is not None:
            dirs.append(self.project_dir)

        dirs.extend(project_dirs_of_run(self.run_dir))

        return list(dict.fromkeys(dirs))

    def _invocation_project_dir(self, invocation: Invocation) -> Path | None:
        """The project directory this invocation's own trace resolves, cached.

        The trace's ``transcript_path`` is the authority; the session's recorded
        cwd finds the same directory earlier. Both are heuristic-redacted on a
        live run, so a hint that does not resolve to a directory that exists is
        simply no hint. The answer is remembered under the trace's signature --
        an unchanged trace is not rescanned for a hint it did not carry, and an
        id naming no slot leaves the learning to the run's own name instead.
        """
        trace = invocation.trace_dir / "events.jsonl"

        try:
            stat = trace.stat()
            signature = (stat.st_size, stat.st_mtime_ns)
        except OSError:
            return None

        held = self._invocation_projects.get(invocation.invocation_id)

        if held is not None and held[0] == signature:
            return held[1]

        project: Path | None = None
        hint = scan_transcript_hint(trace)

        if hint is not None:
            raw, session_id = hint
            resolved = Path(raw) if Path(raw).is_absolute() else self.run_dir / raw

            if resolved.exists():
                found = project_dir_from(str(resolved), session_id)

                if found is not None and found.is_dir():
                    project = found

        if project is None:
            cwd = scan_cwd_hint(trace)

            if cwd is not None:
                found = project_dir_from_cwd(cwd)

                if found.is_dir():
                    project = found

        self._invocation_projects[invocation.invocation_id] = (signature, project)
        return project

    # ---------------------------------------------------------------- traces

    def _drain_traces(self) -> None:
        for agent in self.agents.values():
            tail = agent.trace_tail

            if tail is None:
                continue

            # An undecided agent is not read: its rows stay in the file, to be
            # read from the first byte once its source is chosen.
            if agent.source == "pending":
                continue

            read = tail.read()

            if read.is_missing:
                continue

            for record in read.records:
                # The stream of half-made words feeds the pane whatever the
                # finished words' source turned out to be: only the trace has
                # the deltas, and the pane's rows commit to the finished text
                # whichever file carried it.
                self._absorb_stream(agent, record)

                if agent.source != "msagent-trace":
                    continue

                for row in trace_event(
                    record, invocation_id=agent.invocation_id, agent_id=agent.invocation.agent_id
                ):
                    self._emit_agent_row(agent, row)

            self._emit_partials(agent)

            if read.skipped:
                self.emitter.emit(
                    "bridge_warning",
                    message=f"{read.skipped} unreadable trace line(s) skipped in {agent.invocation.role}",
                )

    def _absorb_stream(self, agent: Agent, record: dict[str, Any]) -> None:
        """Fold one trace record's streaming events into the agent's growing blocks."""
        if str(record.get("type") or "") != "StreamEvent":
            return

        update = stream_update(record)

        if update is None:
            return

        agent.stream_at = record.get("time")

        if update["kind"] == "message":
            # A new message starts the blocks over; the old one was committed
            # by its own finished record, or was cut off and stays as it grew.
            agent.stream_msg_id = clip(update["msgId"], 80)
            agent.stream_blocks = {}

            return

        index = update.get("index")

        if not isinstance(index, int):
            return

        if update["kind"] == "block":
            agent.stream_blocks[index] = {"kind": update["blockKind"], "text": "", "sent": 0}

            return

        block = agent.stream_blocks.setdefault(index, {"kind": update["blockKind"], "text": "", "sent": 0})
        block["kind"] = update["blockKind"]
        block["text"] += update["text"]

    def _emit_partials(self, agent: Agent) -> None:
        """One row per block that grew since the last poll, saying everything it has.

        A row carries the whole block, not the growth: the pane replaces what it
        had, so a poll that read many deltas still draws one row, and one that
        the file beat to the punch is a no-op rather than a repeat.
        """
        if agent.stream_msg_id == "":
            return

        for index in sorted(agent.stream_blocks):
            block = agent.stream_blocks[index]
            text = clip(block["text"], MAX_TEXT)

            if len(block["text"]) <= block["sent"] or text == "":
                continue
            block["sent"] = len(block["text"])

            self._emit_agent_row(
                agent,
                {
                    "kind": "agent_partial",
                    "invocationId": agent.invocation_id,
                    "agentId": agent.invocation.agent_id,
                    "msgId": agent.stream_msg_id,
                    "blockIndex": index,
                    "blockKind": block["kind"],
                    "text": text,
                    "at": agent.stream_at,
                },
            )

    def _drain_transcripts(self) -> None:
        for agent in self.agents.values():
            if agent.source != "claude-transcript" or agent.transcript_tail is None:
                continue

            read = agent.transcript_tail.read()

            if read.is_missing:
                continue

            for record in read.records:
                for row in transcript_event(
                    record,
                    invocation_id=agent.invocation_id,
                    agent_id=agent.invocation.agent_id,
                    tools_used=agent.tools_used,
                ):
                    self._emit_agent_row(agent, row)

            if read.skipped:
                self.emitter.emit(
                    "bridge_warning",
                    message=f"{read.skipped} unreadable transcript line(s) skipped for {agent.invocation.role}",
                )

    def _emit_agent_row(self, agent: Agent, row: dict[str, Any]) -> None:
        row.setdefault("role", agent.invocation.role)
        row.setdefault("source", agent.source)
        self.emitter.emit_record(row)

    # ---------------------------------------------------------- final report

    def _report_path(self) -> Path | None:
        """The run's final report, written by the coordinator as it closes.

        A closed run is expected to carry one; a blocked or paused one is not
        judged -- there is no verdict to read yet, only a run that stopped.
        """
        report = self.run_dir / "final_report.md"

        return report if report.is_file() else None


# ------------------------------------------------------------------ helpers


def _bench_progress(raw_root: Path) -> dict[str, Any] | None:
    """AISBench's live count of the round it is running, read from its status.

    While a round runs, AISBench rewrites ``status_tmp/tmp_*.json`` in the
    round's own directory: an array whose entries carry ``finish_count`` and
    ``total_count`` -- the tool's own count of the requests it was asked for.
    The directory is removed when the round ends, so a finished round says
    nothing rather than a stale count. Both are the tool's internals rather
    than a contract: a version that moves them just stops saying the live
    count, and the task's row keeps the title it had.
    """
    rounds = [path for path in raw_root.glob("*") if path.is_dir()]

    if not rounds:
        return None

    # AISBench round directory names are chronological; break timestamp ties
    # with the name so an already finished round cannot report stale progress.
    round_dir = max(rounds, key=lambda path: (path.stat().st_mtime_ns, path.name))

    for path in sorted(round_dir.glob("status_tmp/tmp_*.json")):
        try:
            entries = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue

        if not isinstance(entries, list):
            continue

        for entry in entries:
            if not isinstance(entry, dict):
                continue

            finished = entry.get("finish_count")
            counted = entry.get("total_count")

            if type(finished) is int and type(counted) is int and 0 <= finished <= counted and counted > 0:
                return {"requests": finished, "total": counted}

    return None


def _iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
