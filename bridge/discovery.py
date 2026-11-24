"""Where a run keeps its Agent SDK invocations, and who each one is.

An invocation directory is the run's own account of one SDK session:

``input.json``    invocation id, parent id, role
``session.json``  the backend session id, and this session's native agent id
``result.json``   completed or failed, with the final text and error

The directory's name is a hash and says nothing; ``input.json`` does. The pane's
instance key is therefore ``invocation_id``, never a role name: the tuner-test
scenario runs two ``test-reviewer`` sessions, one of them nested, and a role
name cannot tell them apart.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

# A run keeps its SDK trace under the KERNEL slot's working tree. The depth
# grows with the console layout, so the patterns are listed rather than walked:
# a whole-tree rglob would also read every candidate workspace the run made.
INVOCATION_PATTERNS = (
    "agent-sdk/invocations/*",
    "kernel/*/*/agent-sdk/invocations/*",
    "kernel/*/*/*/agent-sdk/invocations/*",
    "kernel/*/*/*/*/agent-sdk/invocations/*",
)

TRANSCRIPT_SUBDIR = "subagents"


@dataclass
class Invocation:
    """One SDK session, as the files describe it."""

    invocation_id: str
    parent_invocation_id: str | None
    role: str
    trace_dir: Path
    session_id: str | None = None
    agent_id: str | None = None
    status: str | None = None
    final_text: str = ""
    error: str | None = None
    data: dict[str, Any] = field(default_factory=dict)

    @property
    def short_id(self) -> str:
        return self.invocation_id[:8]

    @property
    def is_root(self) -> bool:
        return not self.parent_invocation_id


class InvocationIndex:
    """Finds invocation directories, reading each one only when it changed."""

    def __init__(self, run_dir: Path | str) -> None:
        self.run_dir = Path(run_dir)
        self._seen: dict[Path, tuple[tuple[int, int], Invocation]] = {}

    def refresh(self) -> list[Invocation]:
        """Every invocation now on disk, newest last; new or changed ones re-read."""
        found: list[Invocation] = []

        for directory in self._directories():
            signature = _signature(directory)

            if signature is None:
                continue

            cached = self._seen.get(directory)

            if cached is not None and cached[0] == signature:
                found.append(cached[1])
                continue

            invocation = load_invocation(directory)

            if invocation is None:
                continue

            self._seen[directory] = (signature, invocation)
            found.append(invocation)

        found.sort(key=lambda item: (item.parent_invocation_id is not None, item.invocation_id))
        return found

    def _directories(self) -> list[Path]:
        out: list[Path] = []

        for pattern in INVOCATION_PATTERNS:
            for directory in self.run_dir.glob(pattern):
                if directory.is_dir() and (directory / "input.json").is_file():
                    out.append(directory)

        # A pattern may match the same directory twice (a run without a KERNEL
        # tree matches only the first): the order is stable, the set is not.
        return sorted(set(out))


def _signature(directory: Path) -> tuple[int, int] | None:
    """A cheap "did this change" signature over the three files that matter."""
    total = 0
    latest = 0

    for name in ("input.json", "session.json", "result.json"):
        try:
            stat = os.stat(directory / name)
        except OSError:
            continue

        total += stat.st_size
        latest = max(latest, stat.st_mtime_ns)

    return (total, latest) if latest else None


def load_invocation(directory: Path) -> Invocation | None:
    """The invocation ``directory`` holds, or None when it holds no input.json."""
    payload = _read_json(directory / "input.json")
    invocation_id = _text(payload.get("invocation_id"))

    if not invocation_id:
        return None

    session = _read_json(directory / "session.json")
    result = _read_json(directory / "result.json")

    return Invocation(
        invocation_id=invocation_id,
        parent_invocation_id=_text(payload.get("parent_invocation_id")) or None,
        role=_text(payload.get("role_id")) or "agent",
        trace_dir=directory,
        session_id=_text(session.get("backend_session_id")) or None,
        agent_id=_text(session.get("native_agent_id")) or None,
        status=_text(result.get("status")) or None,
        final_text=_text(result.get("text")),
        error=_text(result.get("error")) or None,
        data=result,
    )


def transcript_paths(project_dir: Path | str, session_id: str, agent_id: str | None = None) -> Path:
    """The transcript one session (or one of its subagents) writes.

    Claude Code lays transcripts out as ``<project>/<session>.jsonl`` for the
    session's own root, and ``<project>/<session>/subagents/agent-<id>.jsonl``
    for each subagent. The project directory is never guessed: it arrives in a
    trace event's ``transcript_path``.
    """
    base = Path(project_dir)

    if agent_id:
        return base / session_id / TRANSCRIPT_SUBDIR / f"agent-{agent_id}.jsonl"

    return base / f"{session_id}.jsonl"


# The run's own copies redact every digit as one ``[REDACTED]`` while the letters
# and the layout survive, so a redacted id is still the skeleton of the real one:
# ``5c5b4[REDACTED]f4-c[REDACTED]a[REDACTED]`` can only be ``5c5b40f4-c1a1-…``.
# That is what tells a re-spawned slot's second session from its first -- both
# ids are redacted, and only the skeletons differ.
REDACTED = "[REDACTED]"


def redacted_skeleton(value: str | None) -> re.Pattern[str] | None:
    """The regex a redacted id's real value full-matches, or None.

    Every ``[REDACTED]`` is exactly one digit, and the rest is literal. A value
    without ``[REDACTED]`` already names itself -- matching is not its problem.
    """
    if not value or REDACTED not in value:
        return None

    return re.compile(r"\d".join(re.escape(part) for part in value.split(REDACTED)))


def transcript_by_skeleton(
    project_dir: Path | str, session_id: str | None, agent_id: str | None = None
) -> Path | None:
    """The transcript a redacted ``(session id, agent id)`` pair names, if it is there.

    A root names ``<project>/<session>.jsonl``; a subagent names
    ``<project>/<session>/subagents/agent-<id>.jsonl``. Whichever id is redacted
    is matched by its skeleton; whichever is real is matched exactly. Nothing is
    guessed past the pair: a skeleton that fits no file is no answer at all.
    """
    base = Path(project_dir)
    session = redacted_skeleton(session_id)
    agent = redacted_skeleton(agent_id) if agent_id else None

    if session is None and agent is None:
        return None

    def session_matches(name: str) -> bool:
        if session is not None:
            return session.fullmatch(name) is not None

        return session_id is None or name == session_id

    try:
        if agent is not None:
            for entry in sorted(base.iterdir()):
                if not entry.is_dir() or not session_matches(entry.name):
                    continue

                for path in sorted((entry / TRANSCRIPT_SUBDIR).glob("agent-*.jsonl")):
                    if agent.fullmatch(path.stem[len("agent-") :]) is not None:
                        return path

            return None

        for entry in sorted(base.glob("*.jsonl")):
            if session is not None and session.fullmatch(entry.stem) is not None:
                return entry
    except OSError:
        return None

    return None


PROJECTS_ENV = "CLAUDE_CONFIG_DIR"


def projects_root() -> Path:
    """Where Claude Code keeps its per-directory session transcripts."""
    configured = os.environ.get(PROJECTS_ENV)

    return (Path(configured) if configured else Path.home() / ".claude") / "projects"


def project_dir_from_cwd(cwd: str | Path, *, root: Path | None = None) -> Path:
    """The project directory Claude Code files a session started in ``cwd`` under.

    Claude Code's own encoding: every character outside ``[A-Za-z0-9]`` becomes a
    ``-``. Nothing is guessed past that -- a caller that uses this checks the
    directory is really there, since a different encoding only makes it miss.
    """
    encoded = re.sub(r"[^A-Za-z0-9]", "-", str(cwd).rstrip("/"))

    return (root or projects_root()) / encoded


def project_dir_from(transcript_path: str, session_id: str | None) -> Path | None:
    """The project directory a trace's absolute ``transcript_path`` implies."""
    path = Path(transcript_path)

    if session_id and path.name == f"{session_id}.jsonl":
        return path.parent

    # A subagent's own transcript path names the subagents directory.
    if path.parent.name == TRANSCRIPT_SUBDIR:
        return path.parent.parent.parent

    return path.parent


def project_dirs_of_run(run_dir: Path | str, root: Path | None = None) -> list[Path]:
    """Every transcript project directory this run's own name files.

    A run of one agent files one directory; a run of several slots files one
    each, because each slot's session runs in its own workspace (the kernel's
    ``…/<run>/kernel/c0-r1/…``, a domain's ``…/<run>/domains/<slot>/c0-r1/…``)
    and Claude Code files by the cwd. Sorted by name, so the answer is stable;
    nothing is guessed past the run's own name -- another run's directories are
    never in the list, and only names are read.
    """
    run_id = Path(run_dir).resolve().name

    if not run_id:
        return []

    encoded = re.sub(r"[^A-Za-z0-9]", "-", run_id)

    try:
        return sorted(
            entry for entry in (root or projects_root()).iterdir() if entry.is_dir() and encoded in entry.name
        )
    except OSError:
        return []


def project_dir_of_run(run_dir: Path | str, root: Path | None = None) -> Path | None:
    """The transcript project directory of this run, found by the run's own name.

    Claude Code files a session under the encoding of its cwd, and the run's kernel
    workspace carries the run id in its path (`…/plugin-runs/<run>/kernel/c0-r1/
    <model>/workspace`), so the run's own name is what the filed name contains --
    encoded: the filed name turns every character outside ``[A-Za-z0-9]`` into a
    dash, and a run id like ``tuner-Qwen3-0.6B-…`` never appears in it as itself.
    Only directory names are read: another run's transcripts are never opened, and
    a name two runs share is no answer at all.
    """
    candidates = project_dirs_of_run(run_dir, root)

    return candidates[0] if len(candidates) == 1 else None


def transcripts_in(project_dir: Path | str) -> tuple[Path | None, dict[str, Path], list[Path]]:
    """This project's transcripts: the root session, its subagents by id, and all.

    One run files one session (`<project>/<session>.jsonl`) whose subagents each get
    `<project>/<session>/subagents/agent-<id>.jsonl`. The root is the session file
    itself, taken as the newest when a directory holds more than one; a subagent is
    found by the id in its own name.
    """
    base = Path(project_dir)
    roots: list[Path] = []
    children: dict[str, Path] = {}
    order: list[Path] = []

    try:
        entries = list(base.iterdir())
    except OSError:
        return None, children, order

    for entry in entries:
        if entry.is_file() and entry.suffix == ".jsonl":
            roots.append(entry)
            continue

        if not entry.is_dir():
            continue

        try:
            children_here = [path for path in (entry / TRANSCRIPT_SUBDIR).glob("agent-*.jsonl")]
        except OSError:
            continue

        for path in children_here:
            children[path.stem[len("agent-") :]] = path
            order.append(path)

    order.sort(key=lambda path: path.stat().st_mtime_ns if path.exists() else 0)

    if not roots:
        return None, children, order

    roots.sort(key=lambda path: path.stat().st_mtime_ns if path.exists() else 0)

    return roots[-1], children, order


def role_of_transcript(path: Path) -> str | None:
    """The role a subagent transcript opens with, from its own first prompt.

    A subagent is handed a prompt that starts ``You are `<role>` …``. The field that
    names the same role in the trace is a heuristic-redacted string on older runs,
    so the transcript's own words are the reliable way to say which of two
    same-role children a file belongs to.
    """
    try:
        with path.open(encoding="utf-8") as stream:
            first = stream.readline()
    except OSError:
        return None

    try:
        record = json.loads(first)
    except ValueError:
        return None

    message = record.get("message") if isinstance(record.get("message"), dict) else {}
    content = message.get("content")
    text = content if isinstance(content, str) else ""

    # A first prompt written as blocks carries the same words in its text parts.
    if not text and isinstance(content, list):
        text = " ".join(
            str(block.get("text") or "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )

    matched = re.search(r"You are `([^`]+)`", text)

    return matched.group(1) if matched else None


def transcript_of(record: dict[str, Any]) -> tuple[str, str | None] | None:
    """The ``(path, session id)`` a trace record carries, when it carries one."""
    value = record.get("value") if isinstance(record.get("value"), dict) else {}

    for candidate in (value, value.get("data")):
        if not isinstance(candidate, dict):
            continue

        path = candidate.get("transcript_path")
        session = candidate.get("session_id")

        if isinstance(path, str) and path.endswith(".jsonl"):
            return path, _text(session) or None

    return None


def cwd_of(record: dict[str, Any]) -> str | None:
    """The session's working directory, when this record is the SDK's own init.

    The SDK opens a session with a ``SystemMessage`` of subtype ``init`` whose data
    names ``cwd``. That record is the earliest identity there is: it is written
    before the session's first tool call, so a transcript can be found at
    discovery instead of after the first tool result.
    """
    if record.get("type") != "SystemMessage":
        return None

    value = record.get("value") if isinstance(record.get("value"), dict) else {}

    if value.get("subtype") != "init":
        return None

    data = value.get("data") if isinstance(value.get("data"), dict) else {}
    cwd = data.get("cwd")

    return cwd if isinstance(cwd, str) and cwd else None


def _trace_records(trace_path: Path | str, max_bytes: int) -> Iterator[dict[str, Any]]:
    """A trace's records in the order it wrote them, reading at most ``max_bytes``."""
    try:
        handle = Path(trace_path).open("rb")
    except OSError:
        return

    with handle:
        pending = b""
        read = 0

        while read < max_bytes:
            chunk = handle.readline(1 << 16)

            if not chunk:
                break

            read += len(chunk)
            pending += chunk

            if not pending.endswith(b"\n"):
                continue

            line, pending = pending, b""

            try:
                record = json.loads(line.decode("utf-8", "replace"))
            except ValueError:
                continue

            if isinstance(record, dict):
                yield record


def scan_transcript_hint(trace_path: Path | str, *, max_bytes: int = 2 << 20) -> tuple[str, str | None] | None:
    """The first transcript path an invocation's trace names, if it names one.

    This is an identity read, not a replay: the trace is the run's own account of
    which transcript belongs to which session, so the pane never invents Claude's
    project-directory encoding. Reading stops at the first hit.
    """
    for record in _trace_records(trace_path, max_bytes):
        found = transcript_of(record)

        if found is not None:
            return found

    return None


def scan_cwd_hint(trace_path: Path | str, *, max_bytes: int = 2 << 20) -> str | None:
    """The session cwd an invocation's trace records, if it records one."""
    for record in _trace_records(trace_path, max_bytes):
        cwd = cwd_of(record)

        if cwd is not None:
            return cwd

    return None


def is_trace_writing(trace_path: Path | str, *, max_bytes: int = 1 << 20) -> bool:
    """Whether an invocation's trace has written a whole record yet.

    A session that is writing records without naming a cwd is a session that will
    never name one: the directive for a wait on identity is that evidence, not a
    clock alone.
    """
    return next(iter(_trace_records(trace_path, max_bytes)), None) is not None


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, ValueError):
        return {}

    return value if isinstance(value, dict) else {}



def _text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""
