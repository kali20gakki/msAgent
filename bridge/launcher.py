"""Starting a Tuner run, with argv arrays and no shell.

The bridge starts the same command a person would type:

    <python> src/run.py tuner run --model <name> --config <yaml> --run-dir <dir> ...

and nothing else. It passes arguments as an array (no string is ever handed to a
shell), pins the environment the run needs, and puts the child in its own
session so it outlives the bridge, the pane and the Claude session: an
observation window closing must never stop a run.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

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


def log_dir_for(run_dir: Path) -> Path:
    """Where this bridge keeps the run's output: a sibling of the run directory."""
    return run_dir.with_name(run_dir.name + PLUGIN_SUBDIR)


@dataclass
class LaunchSpec:
    """Everything a start needs, resolved and checked before any process exists."""

    repo_root: Path
    python: Path
    run_dir: Path
    model: str
    config: str = "e2e_config.yaml"
    max_turns: str | None = None
    dataset: str = ""
    goal: str = ""
    path_prefix: list[str] = field(default_factory=list)
    extra_args: list[str] = field(default_factory=list)

    @property
    def log_dir(self) -> Path:
        return log_dir_for(self.run_dir)

    def argv(self) -> list[str]:
        argv = [
            str(self.python),
            str(self.repo_root / "src" / "run.py"),
            "tuner",
            "run",
            "--model",
            self.model,
            "--run-dir",
            str(self.run_dir),
            "--json",
        ]

        if self.config:
            argv += ["--config", self.config]

        if self.dataset:
            # PF-8 reads the golden dataset from the CLI --dataset: the yaml's
            # aisbench.golden_dataset does not feed that gate.
            argv += ["--dataset", self.dataset]

        if self.max_turns:
            argv += ["--agent-max-turns", str(self.max_turns)]

        if self.goal:
            # The run's declared throughput target: `tuner run --goal` (percent,
            # a float). Left out, the run keeps its own default -- the plugin
            # declares no goal of its own, and the pane shows whichever one the
            # run wrote into its intent.
            argv += ["--goal", str(self.goal)]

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

    if spec.config:
        config = Path(spec.config)

        if not config.is_absolute():
            config = spec.repo_root / config

        if not config.is_file():
            problems.append(f"{spec.config} is not there: a new run needs the e2e config file")

    if spec.dataset:
        dataset = Path(spec.dataset)

        if not dataset.is_absolute():
            dataset = spec.repo_root / dataset

        if not dataset.is_file():
            problems.append(
                f"{spec.dataset} is not there: a run that judges golden accuracy needs the"
                " qa jsonl on the CLI (--dataset), which is what the preflight gate PF-8 reads"
            )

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
    """The PATH the run would inherit: the prefixes, then whatever is here now."""
    prefixes = [str(Path(item).expanduser()) for item in spec.path_prefix if str(item).strip()]
    return os.pathsep.join([*prefixes, os.environ.get("PATH", "")])


def environment_problems(spec: LaunchSpec) -> list[str]:
    """The tools a run needs on its PATH, checked the way the run would see them.

    ``shutil.which`` with the effective PATH (prefixes included) rather than the
    environment this bridge happens to run under: the whole point of
    ``pathPrefix`` is to make this check pass when the toolchain lives in
    another venv or a container directory the session was not started from.
    """
    path = effective_path(spec)
    missing = [tool for tool in REQUIRED_TOOLS if shutil.which(tool, path=path) is None]

    if not missing:
        return []

    return [
        (
            f"{', '.join(missing)} not on the PATH the run would inherit"
            " — a tuner run needs the NPU toolchain: run Claude Code on the NPU machine"
            " (or inside the vllm-ascend container), or set this plugin's pathPrefix to the"
            " directory holding them (e.g. the aisbench venv's bin)"
        ),
    ]


def build_env(repo_root: Path, path_prefix: list[str] | tuple[str, ...] = ()) -> dict[str, str]:
    """The environment the run needs, with anything already set left alone."""
    env = dict(os.environ)
    env.setdefault("PYTHONIOENCODING", "utf-8")

    # The run inherits this process's PATH, and the toolchain it needs is often
    # not on it: PROFILE's pressure load calls a bare `ais_bench` (no
    # --env-cmd on that path), and preflight wants vllm and npu-smi. The
    # prefixes come from the plugin's pathPrefix setting; what is already set
    # stays ahead of nothing, and is never removed.
    prefixes = [str(Path(item).expanduser()) for item in path_prefix if str(item).strip()]

    if prefixes:
        env["PATH"] = os.pathsep.join([*prefixes, env.get("PATH", "")])

    artifacts = repo_root / "artifacts"
    temp = artifacts / "local-temp"

    # vLLM binds its engine's ZMQ sockets under TMPDIR as `<dir>/<uuid>`, and
    # a Unix socket's path is capped at 107 characters: a checkout nested deep
    # enough -- this plugin running off the copy bundled inside it -- pushes
    # the temp dir past the cap, and the serve dies on startup, the run timing
    # out on a service that cannot come up. Keep the run's temp files with the
    # repo while they fit (107 less the uuid, a separator, and a margin), and
    # fall back to a short /tmp directory when they do not: the files are
    # transient either way, and the digest keeps one repo off another's name.
    if len(str(temp)) > 60:
        digest = hashlib.sha1(str(repo_root).encode()).hexdigest()[:8]
        temp = Path("/tmp") / f"msagent-{digest}"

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
        return subprocess.Popen(
            spec.argv(),
            cwd=str(spec.repo_root),
            env=build_env(spec.repo_root, spec.path_prefix),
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


def recorded_service_groups(run_dir: Path) -> list[int]:
    """The process groups of serve processes this run started, from its own event log.

    A run starts its vllm serve in its own session, and `tuner stop` ends the
    orchestrator without reaping that service: on the real machine a stopped run
    leaves the serve holding the port and the cards, and the next run is
    refused by the port guard. The event log records every service.start with
    the pid/pgid it started, so that ledger is the one thing it is safe to
    kill: nothing is searched for, nothing outside this run is touched.
    """
    events = run_dir / "events" / "events.jsonl"
    groups: list[int] = []

    try:
        text = events.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return groups

    for line in text.splitlines():
        try:
            record = json.loads(line)
        except ValueError:
            continue

        payload = record.get("payload")

        if not isinstance(payload, dict):
            continue

        if record.get("type") != "task_done" or payload.get("kind") != "service.start":
            continue

        metrics = payload.get("metrics")

        if not isinstance(metrics, dict):
            continue

        for key in ("pgid", "pid"):
            value = metrics.get(key)

            if isinstance(value, int) and value > 0 and value not in groups:
                groups.append(value)

    return groups


def terminate_group(group_id: int) -> bool:
    """TERM a process group that is still alive; False when it was already gone."""
    if os.name != "posix":
        import signal

        try:
            os.kill(group_id, signal.SIGTERM)

            return True
        except (ProcessLookupError, PermissionError):
            return False

    import signal

    try:
        os.killpg(group_id, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        return False

    return True


def stop_recorded_services(run_dir: Path) -> list[int]:
    """End what a stopped run left behind: the serves it recorded, nothing else."""
    stopped: list[int] = []

    for group in recorded_service_groups(run_dir):
        if terminate_group(group):
            stopped.append(group)

    return stopped
