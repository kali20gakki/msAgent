"""Starting (or continuing) a Tuner run, with argv arrays and no shell.

The bridge starts the same command a person would type:

    <python> src/run.py tuner run --model <name> --config <yaml> --run-dir <dir> ...
    <python> src/run.py tuner resume <dir> [--unblock] ...

and nothing else. It passes arguments as an array (no string is ever handed to a
shell), pins the environment the run needs, and puts the child in its own
session so it outlives the bridge, the pane and the Claude session: an
observation window closing must never stop a run.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from .discovery import projects_root

# The tools a tuner run refuses to start without: its preflight (PF-2) wants
# vllm and npu-smi on the PATH the run inherits, and the pressure load PROFILE
# starts calls a bare `ais_bench` (that path does not go through --env-cmd), so
# the bench's own environment must be on PATH too. Saying so here, before the
# process exists, beats a run that blocks in PREFLIGHT a minute later.
REQUIRED_TOOLS = ("vllm", "npu-smi", "ais_bench")

# Written by the bridge only, and only beside the run directory it was given:
# `tuner run` refuses a run directory that is not empty, so the bridge's own
# logs cannot live inside it and wait for the run to create it.
PLUGIN_SUBDIR = ".plugin"
STDOUT_LOG = "run.stdout.log"
STDERR_LOG = "run.stderr.log"
DEBUG_REGISTRY_ENV = "MSAGENT_DEBUG_RUN_REGISTRY"


def log_dir_for(run_dir: Path) -> Path:
    """Where this bridge keeps the run's output: a sibling of the run directory."""
    return run_dir.with_name(run_dir.name + PLUGIN_SUBDIR)


@dataclass
class LaunchSpec:
    """Everything a start needs, resolved and checked before any process exists."""

    repo_root: Path
    python: Path
    run_dir: Path
    model: str = ""
    config: str = "e2e_config.yaml"
    extra_args: list[str] = field(default_factory=list)
    # `run` makes a run; `resume` continues one that is already on disk. Same
    # interpreter, same environment, same session of their own -- the difference
    # is the subcommand, and what each of them needs to be there first.
    verb: str = "run"

    @property
    def log_dir(self) -> Path:
        return log_dir_for(self.run_dir)

    def argv(self) -> list[str]:
        argv = [str(self.python), str(self.repo_root / "src" / "run.py"), "tuner"]

        if self.verb == "resume":
            # `tuner resume <run-dir>`: the run's own directory is the subject of
            # the command, and nothing about a model or a config belongs on it --
            # both were settled when the run was first recorded.
            return argv + ["resume", str(self.run_dir), "--json", *self.extra_args]

        argv += [
            "run",
            "--model",
            self.model,
            "--run-dir",
            str(self.run_dir),
            "--json",
        ]

        if self.config:
            argv += ["--config", self.config]

        # Every other flag the person typed -- `--goal`, `--max-rounds`,
        # `--dataset`, `--dry-run` and the rest -- reaches the CLI as typed:
        # the run's own command line is the plugin's command line.
        return argv + list(self.extra_args)


class LaunchError(RuntimeError):
    """A start that was refused before a process was made."""


def resolve_python(repo_root: Path, configured: str = "") -> Path | None:
    """The interpreter that will run the repo: configured, the repo's venv, or this one."""
    candidates: list[Path] = []

    if configured.strip():
        candidates.append(Path(configured.strip()).expanduser())

    candidates.append(repo_root / ".venv" / "bin" / "python")
    candidates.append(repo_root / ".venv" / "Scripts" / "python.exe")

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    # "This one" is the bridge's own interpreter, not whatever `python3` the
    # PATH happens to name. The bridge is started with the interpreter a person
    # set in the plugin's own settings, and the run must inherit exactly it --
    # same venv, same import face: the run spawns the role processes with
    # `sys.executable` (tuner/executors/domain.py), and they import the
    # packages this interpreter was chosen for. A PATH fallback here silently
    # picked the container's system python whenever the venv was not on the
    # shell's PATH, and the kernel agent died on the system python's `mcp`
    # before its first round.
    running = running_python()

    if running.is_file():
        return running

    fallback = shutil.which("python3")

    return Path(fallback) if fallback else None


def resolve_repo(configured: str, cwd: str | Path) -> Path | None:
    """The checkout that holds src/run.py, from the option, else the session's own tree."""
    candidates: list[Path] = []

    if configured.strip():
        candidates.append(Path(configured.strip()).expanduser())

    here = Path(cwd).resolve()
    candidates.extend([here, *here.parents])

    for candidate in candidates:
        if (candidate / "src" / "run.py").is_file():
            return candidate

    return None


def preflight(spec: LaunchSpec) -> list[str]:
    """The reasons this start cannot work, in words a person can act on."""
    problems: list[str] = []

    if not (spec.repo_root / "src" / "run.py").is_file():
        problems.append(f"{spec.repo_root}/src/run.py is not there: repoRoot must be the msagent checkout")

    if spec.verb == "resume":
        # A resume continues what is already on disk: it needs that run to be
        # there, and it reads the config the run recorded for itself -- so a
        # config on the plugin's settings is neither needed nor checked here.
        try:
            is_dir = spec.run_dir.is_dir()
        except OSError as error:
            problems.append(f"{spec.run_dir} cannot be read ({error})")
            is_dir = False

        if not is_dir:
            problems.append(
                f"{spec.run_dir} is not a run directory: resume continues a run that is already there"
            )

        if not spec.python.is_file():
            problems.append(f"{spec.python} is not an interpreter: set python to the one with claude-agent-sdk installed")

        return problems

    if spec.config:
        config = Path(spec.config)

        if not config.is_absolute():
            config = spec.repo_root / config

        if not config.is_file():
            problems.append(f"{spec.config} is not there: a new run needs the e2e config file")

    if not spec.python.is_file():
        problems.append(f"{spec.python} is not an interpreter: set python to the one with claude-agent-sdk installed")

    try:
        existed_and_full = spec.run_dir.exists() and any(spec.run_dir.iterdir())
    except OSError as error:
        problems.append(f"{spec.run_dir} cannot be read ({error})")
        existed_and_full = False

    if existed_and_full:
        problems.append(f"{spec.run_dir} is not empty: a new run needs a new directory")

    return problems


def effective_path(spec: LaunchSpec) -> str:
    """The PATH the run would inherit: this process's own."""
    return os.environ.get("PATH", "")


def environment_problems(spec: LaunchSpec) -> list[str]:
    """The tools a run needs on its PATH, checked the way the run would see them.

    A run started by hand inherits the shell's PATH; a run started from here
    inherits this bridge's, which is the session's. Either way the check is the
    same one: ``shutil.which`` on that PATH, before the process exists.
    """
    path = effective_path(spec)
    missing = [tool for tool in REQUIRED_TOOLS if shutil.which(tool, path=path) is None]

    if not missing:
        return []

    return [
        (
            f"{', '.join(missing)} not on the PATH the run would inherit"
            " — a tuner run needs the NPU toolchain: run Claude Code on the NPU machine"
            " (or inside the vllm-ascend container), with the aisbench venv's bin on the"
            " PATH you start it from"
        ),
    ]


def build_env(repo_root: Path) -> dict[str, str]:
    """The environment the run needs, with anything already set left alone."""
    env = dict(os.environ)
    env.setdefault("PYTHONIOENCODING", "utf-8")

    artifacts = repo_root / "artifacts"
    temp = artifacts / "local-temp"

    try:
        temp.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass

    env.setdefault("TMPDIR", str(temp))
    env.setdefault("TMP", env["TMPDIR"])
    env.setdefault("TEMP", env["TMPDIR"])

    # The model connection, from the checkout's own .env when the person has
    # not set one: the SDK sessions need it, and it never overrides a live
    # setting.
    dotenv = repo_root / ".env"

    for key, value in read_dotenv(dotenv).items():
        if key.startswith("ANTHROPIC_") or key.startswith("CLAUDE_CODE_"):
            env.setdefault(key, value)

    return env


def read_dotenv(path: Path) -> dict[str, str]:
    """The simple KEY=VALUE lines of a .env file; anything else is left alone."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return {}

    out: dict[str, str] = {}

    for line in text.splitlines():
        stripped = line.strip()

        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue

        key, _, value = stripped.partition("=")
        key = key.strip()
        value = value.strip().strip("'\"")

        if key and value:
            out[key] = value

    return out


def _record_trace(log_dir: Path, traceparent: str) -> None:
    """Register the sampled command trace for replay after its child starts."""
    match = re.fullmatch(r"(?!ff)([0-9a-f]{2})-([0-9a-f]{32})-([0-9a-f]{16})-([0-9a-f]{2})(-\S+)?", traceparent)
    if match is None:
        return
    version, trace_id, parent_id, flags, extra = match.groups()
    if (version == "00" and extra) or not int(trace_id, 16) or not int(parent_id, 16) or not int(flags, 16) & 1:
        return

    directory = log_dir / "traces"
    try:
        directory.mkdir(exist_ok=True)
        if not directory.is_symlink():
            with (directory / trace_id).open("xb"):
                pass
    except OSError:
        # A repeated trace already has a marker; an unavailable index does not interrupt the run.
        pass


def _debug_registry(env: dict[str, str]) -> Path | None:
    value = env.get(DEBUG_REGISTRY_ENV)
    if not value or not os.path.isabs(value):
        return None
    directory = Path(value)
    return directory if directory.is_dir() and not directory.is_symlink() else None


def _register_debug_run(spec: LaunchSpec, env: dict[str, str]) -> None:
    """Publish the producer paths after launch, independently of trace sampling."""
    tmp = None
    try:
        registry = _debug_registry(env)
        if registry is None:
            return
        run = (spec.repo_root / spec.run_dir).resolve()
        projects = (spec.repo_root / projects_root()).resolve()
        key = hashlib.sha256(os.fsencode(run) + b"\0" + os.fsencode(projects)).hexdigest()
        with tempfile.NamedTemporaryFile(mode="w", dir=registry, prefix=".", encoding="utf-8", delete=False) as stream:
            tmp = Path(stream.name)
            json.dump({"run": str(run), "projects": str(projects)}, stream)
        tmp.replace(registry / (key + ".json"))
    except (OSError, ValueError, RuntimeError):
        # Failure to publish debugging metadata must not interrupt the launched run.
        pass
    finally:
        if tmp is not None:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass


def start(spec: LaunchSpec) -> subprocess.Popen[bytes]:
    """Start the run in its own session, with its output kept beside it."""
    problems = preflight(spec)

    if problems:
        raise LaunchError("; ".join(problems))

    try:
        spec.log_dir.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise LaunchError(f"{spec.log_dir} cannot be made ({error})") from error

    stdout = (spec.log_dir / STDOUT_LOG).open("ab")
    stderr = (spec.log_dir / STDERR_LOG).open("ab")

    try:
        env = build_env(spec.repo_root)
        process = subprocess.Popen(
            spec.argv(),
            cwd=str(spec.repo_root),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=stdout,
            stderr=stderr,
            start_new_session=True,
            close_fds=True,
        )
    except OSError as error:
        raise LaunchError(f"the run could not be started: {error}") from error
    finally:
        # The child holds its own copies of the descriptors.
        stdout.close()
        stderr.close()

    _record_trace(spec.log_dir, env.get("TRACEPARENT", ""))
    _register_debug_run(spec, env)
    return process


def running_python() -> Path:
    return Path(sys.executable)


def stop_group(process: subprocess.Popen[bytes], *, grace: float = 1.5) -> None:
    """End the run this bridge started, its whole process group.

    The run was started in its own session so a closing window could not stop
    it -- which cuts both ways: a host that dies would leave it running on with
    nobody watching, spending tokens a person has stopped paying attention to.
    The bridge is that run's lifetime as far as the person is concerned: when
    the bridge goes, the run goes. A group kill, TERM then KILL, because the
    started process is the group leader and a leader alone dying orphans the
    SDK sessions it spawned.
    """
    if process.poll() is not None:
        return

    if os.name == "posix":
        import signal

        for number in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(process.pid, number)
            except (ProcessLookupError, PermissionError):
                return

            try:
                process.wait(timeout=grace if number == signal.SIGTERM else 5.0)
            except subprocess.TimeoutExpired:
                continue

            return

        return

    process.terminate()

    try:
        process.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        process.kill()

