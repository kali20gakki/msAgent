"""Turn a finished tuner run into a small, sanitized fixture.

The fixture keeps the shapes the bridge and its tests depend on -- the
invocations, the control plane's stop, the final report, a root transcript and
one per subagent -- and drops everything else: absolute paths become
placeholders, text is cut to a few hundred characters, and no transcript is
copied whole.

    python3 tests/extract_fixture.py \
        --run <run dir> --project <~/.claude/projects/...> --out tests/fixtures/tuner-test-run

Nothing here is needed at run time; it is how the fixture was made, kept beside
it so the fixture can be rebuilt and its provenance checked.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

MAX_RECORDS = 14
MAX_TEXT = 500

# What a fixture must never carry, whatever the run happened to hold.
_SECRET = re.compile(r"(?:sk-|Bearer\s+|ANTHROPIC_API_KEY=)\S+", re.IGNORECASE)

# The run's own invocations, and the ones under a KERNEL slot's working tree.
INVOCATION_GLOBS = (
    "agent-sdk/invocations/*",
    "kernel/*/*/agent-sdk/invocations/*",
    "kernel/*/*/*/agent-sdk/invocations/*",
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="the run directory to read")
    parser.add_argument("--project", required=True, help="the Claude project directory the run wrote to")
    parser.add_argument("--out", required=True, help="where to write the fixture")
    parser.add_argument("--repo", default="", help="the absolute checkout path to replace with /repo/msagent")
    args = parser.parse_args()

    run = Path(args.run).resolve()
    project = Path(args.project).expanduser().resolve()
    out = Path(args.out).resolve()
    replacements = _replacements(run, project, args.repo)

    (out / "events").mkdir(parents=True, exist_ok=True)
    (out / "transcripts").mkdir(parents=True, exist_ok=True)

    session_id, agent_ids = _copy_invocations(run, out, replacements)
    _copy_control(run, out, replacements)
    _copy_final_report(run, out, replacements)
    _copy_state(run, out, replacements)
    _copy_transcripts(project, out, session_id, agent_ids, replacements)

    print(f"fixture at {out}: session {session_id}, agents {sorted(agent_ids)}")
    return 0


def _replacements(run: Path, project: Path, repo: str) -> list[tuple[str, str]]:
    pairs = [
        # A fixture's transcripts live under the fixture, so the path a trace
        # names is the run-relative one the bridge resolves against --run-dir.
        (str(project), "transcripts"),
        (str(run), "."),
    ]

    if repo:
        pairs.append((str(Path(repo).resolve()), "/repo/msagent"))

    return pairs


def _sanitize(value: Any, replacements: list[tuple[str, str]]) -> Any:
    if isinstance(value, str):
        for old, new in replacements:
            value = value.replace(old, new)
        return _SECRET.sub("[redacted]", value[:MAX_TEXT] if len(value) > MAX_TEXT else value)

    if isinstance(value, list):
        return [_sanitize(item, replacements) for item in value]

    if isinstance(value, dict):
        return {key: _sanitize(item, replacements) for key, item in value.items()}

    return value


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def _copy_invocations(run: Path, out: Path, replacements: list[tuple[str, str]]) -> tuple[str, set[str]]:
    session_id = ""
    agent_ids: set[str] = set()

    for pattern in INVOCATION_GLOBS:
        for directory in sorted(run.glob(pattern)):
            if not (directory / "input.json").is_file():
                continue

            target = out / "agent-sdk" / "invocations" / directory.name
            target.mkdir(parents=True, exist_ok=True)

            for name in ("input.json", "session.json", "result.json"):
                source = directory / name

                if not source.is_file():
                    continue

                payload = json.loads(source.read_text(encoding="utf-8", errors="replace"))
                _write_json(target / name, _sanitize(payload, replacements))

            session = json.loads((directory / "session.json").read_text()) if (directory / "session.json").is_file() else {}
            session_id = session_id or str(session.get("backend_session_id") or "")

            if session.get("native_agent_id"):
                agent_ids.add(str(session["native_agent_id"]))

            _copy_trace(directory / "events.jsonl", target / "events.jsonl", replacements)

    return session_id, agent_ids


def _copy_trace(source: Path, target: Path, replacements: list[tuple[str, str]]) -> None:
    if not source.is_file():
        return

    kept: list[dict[str, Any]] = []

    for line in source.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            record = json.loads(line)
        except ValueError:
            continue

        rtype = str(record.get("type") or "")

        if rtype in ("SystemMessage", "stderr", "application_tool", "application_result"):
            continue

        kept.append(record)

        if len(kept) >= MAX_RECORDS:
            break

    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for record in kept:
            handle.write(json.dumps(_sanitize(record, replacements), ensure_ascii=False) + "\n")


def _copy_control(run: Path, out: Path, replacements: list[tuple[str, str]]) -> None:
    """The control records a pane needs: phases, a few tasks, the kernel brief, the stop.

    Every phase decision is kept -- the final CLOSE is what ends a watch -- and
    the stop is kept last whatever the cap, so a fixture always has an end.
    """
    source = run / "events" / "events.jsonl"
    phases: list[dict[str, Any]] = []
    briefs: list[dict[str, Any]] = []
    tasks: list[dict[str, Any]] = []
    stops: list[dict[str, Any]] = []

    if source.is_file():
        for line in source.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                record = json.loads(line)
            except ValueError:
                continue

            rtype = record.get("type")

            if rtype == "phase_decision":
                phases.append(record)
            elif rtype == "kernel_brief_materialized":
                briefs.append(record)
            elif rtype in ("task_submitted", "task_done") and len(tasks) < 8:
                tasks.append(record)
            elif rtype == "run_stopped":
                stops.append(record)

    # The first phases show the shape; the last ones carry the CLOSE the pane's
    # header ends on, so both ends are kept and the middle is dropped.
    kept_phases = phases[:4] + phases[-2:] if len(phases) > 6 else phases
    kept = [*kept_phases, *tasks, *briefs[-1:], *stops[-1:]]
    target = out / "events" / "events.jsonl"
    target.parent.mkdir(parents=True, exist_ok=True)

    with target.open("w", encoding="utf-8") as handle:
        for record in kept:
            handle.write(json.dumps(_sanitize(record, replacements), ensure_ascii=False) + "\n")


def _copy_final_report(run: Path, out: Path, replacements: list[tuple[str, str]]) -> None:
    """The report a closed run leaves at its root: what a completed watch points at."""
    report = run / "final_report.md"

    if not report.is_file():
        return

    (out / "final_report.md").write_text(
        _sanitize(report.read_text(encoding="utf-8", errors="replace")[:2000], replacements) + "\n",
        encoding="utf-8",
    )


def _copy_state(run: Path, out: Path, replacements: list[tuple[str, str]]) -> None:
    """The run root's state.json, as the coordinator left it.

    One file carries both halves the pane reads: the workflow snapshot's own
    ``current_stage``/``current_step``/``status`` and the ``stages`` array the
    per-phase checklists live in. It is kept whole. A run from before the file
    existed has none, and the fixture keeps that shape too -- nothing is
    invented beside the events.
    """
    state = run / "state.json"

    if not state.is_file():
        return

    payload = json.loads(state.read_text(encoding="utf-8", errors="replace"))
    _write_json(out / "state.json", _sanitize(payload, replacements))


def _copy_transcripts(
    project: Path,
    out: Path,
    session_id: str,
    agent_ids: set[str],
    replacements: list[tuple[str, str]],
) -> None:
    if not session_id:
        return

    root = project / f"{session_id}.jsonl"
    _copy_transcript(root, out / "transcripts" / f"{session_id}.jsonl", replacements)

    for agent_id in sorted(agent_ids):
        source = project / session_id / "subagents" / f"agent-{agent_id}.jsonl"
        target = out / "transcripts" / session_id / "subagents" / f"agent-{agent_id}.jsonl"
        _copy_transcript(source, target, replacements)


def _copy_transcript(source: Path, target: Path, replacements: list[tuple[str, str]]) -> None:
    if not source.is_file():
        return

    kept: list[dict[str, Any]] = []

    for line in source.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            record = json.loads(line)
        except ValueError:
            continue

        if record.get("type") not in ("assistant", "user"):
            continue

        if record.get("isSidechain") is True:
            # A root transcript also carries the subagents' own messages; the
            # fixture keeps each agent's account in that agent's own file.
            continue

        kept.append(record)

        if len(kept) >= MAX_RECORDS:
            break

    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for record in kept:
            handle.write(json.dumps(_sanitize(record, replacements), ensure_ascii=False) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
