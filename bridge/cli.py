"""The bridge's entry point: one run, one event stream, one exit.

    python -m bridge --run-dir <dir>                  watch a run already going
    python -m bridge --run-dir <dir> --start ...      start one, then watch it
    python -m bridge --run-dir <dir> --resume ...     continue one, then watch it
    python -m bridge --replay <fixture dir>           stream a recorded run

stdout carries protocol JSON only; every diagnostic goes to stderr, so a person
reading the pane and a program reading the stream never see each other's lines.
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from .launcher import (
    LaunchError,
    LaunchSpec,
    STDOUT_LOG,
    STDERR_LOG,
    environment_problems,
    log_dir_for,
    preflight,
    resolve_python,
    resolve_repo,
    start,
    stop_group,
)
from .protocol import ClosedOutput, Emitter
from .watcher import Watcher


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bridge",
        description="Turn an msagent Tuner run into msagent-pane/v1 events on stdout.",
    )
    parser.add_argument("--run-dir", help="the run directory to watch")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--start", action="store_true", help="start the run before watching it")
    mode.add_argument("--resume", action="store_true", help="continue the run that is already there, then watch it")
    parser.add_argument("--replay", metavar="DIR", help="stream a recorded run directory and exit")
    parser.add_argument("--repo", default="", help="the msagent checkout (default: found from --cwd)")
    parser.add_argument("--cwd", default="", help="where to look for the checkout (default: this process's cwd)")
    parser.add_argument("--python", default="", help="the interpreter that has msagent installed")
    parser.add_argument("--model", default="", help="tuner run --model")
    parser.add_argument("--config", default="e2e_config.yaml", help="tuner run --config (the e2e config file)")
    parser.add_argument("--arg", action="append", default=[], help="one more argument for tuner run, as typed (repeatable)")
    parser.add_argument("--poll-ms", type=int, default=350, help="how often the files are read (default 350)")
    parser.add_argument("--grace-seconds", type=float, default=8.0, help="how long a transcript may take to appear")
    parser.add_argument("--stay", action="store_true", help="keep watching after the run stops")
    parser.add_argument("--quiet", action="store_true", help="no diagnostics on stderr")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    emitter = Emitter()
    say = _sayer(args.quiet)

    if args.replay:
        return replay(Path(args.replay), emitter, poll_seconds=max(0.01, args.poll_ms / 1000))

    if not args.run_dir:
        say("error: --run-dir is required (or --replay)")
        return 2

    run_dir = Path(args.run_dir).expanduser().resolve()

    spec: LaunchSpec | None = None

    if args.start or args.resume:
        cwd = args.cwd or str(Path.cwd())
        repo = resolve_repo(args.repo, cwd)

        if repo is None:
            say("error: no msagent checkout found: pass --repo (the directory holding src/run.py)")
            return 2

        python = resolve_python(repo, args.python)

        if python is None:
            say("error: no interpreter found: pass --python (the one with claude-agent-sdk installed)")
            return 2

        if args.resume:
            # No model and no config: a resume is about a run that already
            # recorded both, and `tuner resume` takes neither.
            spec = LaunchSpec(
                repo_root=repo,
                python=python,
                run_dir=run_dir,
                config="",
                extra_args=list(args.arg),
                verb="resume",
            )
        else:
            if not (args.model or "").strip():
                emitter.emit("bridge_error", message="a run needs a model name: --model <name>")
                return 2

            spec = LaunchSpec(
                repo_root=repo,
                python=python,
                run_dir=run_dir,
                model=args.model,
                config=args.config or "",
                extra_args=list(args.arg),
            )

        problems = preflight(spec) + environment_problems(spec)

        if problems:
            for problem in problems:
                emitter.emit("bridge_error", message=problem)
            return 2

    process = None
    resume_started_at = None

    if spec is not None:
        if spec.verb == "resume":
            resume_started_at = datetime.now(timezone.utc)
        try:
            process = start(spec)
        except LaunchError as error:
            emitter.emit("bridge_error", message=str(error))
            return 2

        _stop_run_with_the_bridge(process, say)
        emitter.emit(
            "run_launch",
            runId=run_dir.name,
            runDir=str(run_dir),
            pid=process.pid,
            argv=spec.argv(),
            stdoutLog=str(spec.log_dir / STDOUT_LOG),
            stderrLog=str(spec.log_dir / STDERR_LOG),
            at=_iso(),
        )
        say(f"started pid {process.pid}: {' '.join(spec.argv()[:6])} …")
    elif not run_dir.is_dir() and not _wait_for_dir(run_dir, 2.0):
        emitter.emit("bridge_error", message=f"{run_dir} is not a run directory")
        return 2

    watcher = Watcher(
        run_dir,
        emitter,
        # A run this bridge started has no past to replay. A resumed run does:
        # the pane joins it where it stands, the same way an attach does, so a
        # resume shows the continuation rather than drawing the run's whole
        # history again -- that is what `/msagent-watch` is for.
        fresh=spec is not None and spec.verb == "run",
        poll_seconds=max(0.05, args.poll_ms / 1000),
        transcript_grace=args.grace_seconds,
        stay=args.stay,
        resume_started_at=resume_started_at,
    )

    exit_code = watcher.run(on_idle=_exit_check(process, emitter, run_dir))

    if process is not None and process.poll() is None:
        say(f"the run is still going (pid {process.pid}); its logs are under {log_dir_for(run_dir)}")

    return exit_code


def replay(run_dir: Path, emitter: Emitter, *, poll_seconds: float = 0.01) -> int:
    """Stream a recorded run from its first byte and stop at its end (demos, tests)."""
    if not run_dir.is_dir():
        emitter.emit("bridge_error", message=f"{run_dir} is not a directory")
        return 2

    watcher = Watcher(run_dir, emitter, fresh=True, poll_seconds=poll_seconds, transcript_grace=0.0)
    return watcher.run()


def _stop_run_with_the_bridge(process, say) -> None:
    """A run this bridge started ends when the bridge does.

    The bridge dies with the Claude session that spawned it, and a person who
    closed that session has stopped asking for the run -- leaving it running on
    would spend tokens nobody is watching. The pane closing is different: the
    bridge outlives the pane by design, so a window can be reopened on a live
    run. Attach mode passes here too, with no process of its own to stop: a
    watch never owned the run it watches.
    """
    import signal

    def stop(signum, _frame):
        say(f"the bridge is ending (signal {signum}): stopping the run it started (pid {process.pid})")
        stop_group(process)
        raise SystemExit(0)

    for number in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        try:
            signal.signal(number, stop)
        except (ValueError, OSError):
            pass


def _exit_check(process, emitter: Emitter, run_dir: Path):
    """
    Ends a watch whose run has exited without saying it stopped.

    A run that is asked for a plan, refused at preflight, or killed leaves no
    ``run_stopped`` behind. The check waits for the event log to stop changing
    before it says so: an event written between the exit and this poll is read,
    not cut off.
    """
    if process is None:
        return None

    seen = {"size": -1}

    def check() -> str:
        if process.poll() is None:
            return ""

        path = run_dir / "events" / "events.jsonl"
        size = path.stat().st_size if path.is_file() else 0

        if size != seen["size"]:
            seen["size"] = size
            return ""

        if size == 0:
            emitter.emit(
                "bridge_error",
                message=f"the run exited with code {process.returncode} before writing any event",
                detail=_tail(log_dir_for(run_dir) / STDERR_LOG),
            )
        else:
            # The CLI's own last words, because an exit that leaves the run where
            # it was (a resume the engine refused, still blocked or driven by
            # another process) has to say why -- the pane draws the message, and
            # `detail` is not part of the row.
            said = _last_line(log_dir_for(run_dir) / STDERR_LOG)
            emitter.emit(
                "bridge_note",
                message=f"the run exited with code {process.returncode}"
                f"{': ' + said if said else ': the watch ends here'}",
                at=_iso(),
            )

        return "exited"

    return check


def _last_line(path: Path) -> str:
    """The last line the process wrote to its stderr, clipped, or nothing."""
    for line in reversed(_tail(path).splitlines()):
        if line.strip() != "":
            return line.strip()[:200]

    return ""


def _tail(path: Path, lines: int = 20) -> str:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""

    return "\n".join(text.splitlines()[-lines:])


def _wait_for_dir(path: Path, seconds: float) -> bool:
    end = time.monotonic() + seconds

    while time.monotonic() < end:
        if path.is_dir():
            return True

        time.sleep(0.05)

    return path.is_dir()


def _sayer(quiet: bool):
    def say(message: str) -> None:
        if not quiet:
            sys.stderr.write(message + "\n")
            sys.stderr.flush()

    return say


def _iso() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat(timespec="seconds")


if __name__ == "__main__":
    raise SystemExit(main())
