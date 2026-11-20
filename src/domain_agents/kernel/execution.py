"""Local command execution and explicit JSON measurement loading.

Commands run with the caller's OS permissions; this module is not an OS sandbox.
"""

from __future__ import annotations

import json
import math
import os
import signal
import subprocess
import time
from pathlib import Path

_TERMINATE_GRACE_SEC = 0.25


def _terminate_tree(process: subprocess.Popen, log_file) -> None:
    """Terminate descendants before reaping the leader, even if it exited."""
    if os.name == "nt":
        try:
            # Do not wait/reap first: taskkill needs the parent's process ID.
            subprocess.run(
                ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                stdout=log_file,
                stderr=subprocess.STDOUT,
                shell=False,
                check=False,
                timeout=5,
            )
        finally:
            # Fallback if taskkill was unavailable or failed to stop the leader.
            if process.poll() is None:
                process.kill()
            process.wait()
        return

    try:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        else:
            time.sleep(_TERMINATE_GRACE_SEC)
    finally:
        try:
            # Never condition this on poll(): descendants can outlive the leader.
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        finally:
            process.wait()


def run_command(
    argv: list[str],
    *,
    cwd: Path,
    log_path: Path,
    timeout_sec: float,
    env: dict[str, str] | None = None,
    stdin_path: Path | None = None,
) -> dict:
    """Run argv directly, streaming merged output to log_path.

    Invalid arguments raise ValueError. OS failures return ``ok=False`` and an
    ``error`` string (with ``returncode=None`` if no process was started).
    ``env``, when supplied, replaces rather than extends the inherited environment.
    """
    if (
        not isinstance(argv, list)
        or not argv
        or any(not isinstance(arg, str) or not arg or "\0" in arg for arg in argv)
    ):
        raise ValueError("argv must be a nonempty list of nonempty strings without NUL")
    if (
        isinstance(timeout_sec, bool)
        or not isinstance(timeout_sec, (int, float))
        or timeout_sec <= 0
    ):
        raise ValueError("timeout_sec must be positive and finite")
    try:
        finite_timeout = math.isfinite(timeout_sec)
    except OverflowError:
        finite_timeout = False
    if not finite_timeout:
        raise ValueError("timeout_sec must be positive and finite")
    cwd = Path(cwd)
    log_path = Path(log_path)
    if not cwd.is_dir():
        raise ValueError("cwd must be an existing directory")
    if env is not None and (
        not isinstance(env, dict)
        or any(
            not isinstance(key, str)
            or not isinstance(value, str)
            or not key
            or "=" in key
            or "\0" in key
            or "\0" in value
            for key, value in env.items()
        )
    ):
        raise ValueError("env must map valid environment names to strings")

    started = time.monotonic()
    result = {
        "argv": list(argv),
        "returncode": None,
        "timed_out": False,
        "duration_s": 0.0,
        "log_path": str(log_path),
        "ok": False,
    }
    process = None
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        from contextlib import ExitStack
        with ExitStack() as stack:
            log_file = stack.enter_context(log_path.open("wb"))
            command_input = stack.enter_context(Path(stdin_path).open("rb")) if stdin_path else subprocess.DEVNULL
            process = subprocess.Popen(
                argv,
                cwd=cwd,
                env=env,
                stdin=command_input,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                shell=False,
                start_new_session=(os.name != "nt"),
            )
            try:
                process.wait(timeout=timeout_sec)
            except subprocess.TimeoutExpired:
                result["timed_out"] = True
                try:
                    _terminate_tree(process, log_file)
                except subprocess.TimeoutExpired as exc:
                    result["error"] = str(exc)
            result["returncode"] = process.returncode
            if os.name != "nt" and not result["timed_out"]:
                # A successful foreground harness must not leave background workers.
                _terminate_tree(process, log_file)
    except OSError as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        if process is not None:
            result["returncode"] = process.returncode
    except BaseException:
        if process is not None:
            _terminate_tree(process, log_file)
        raise
    result["duration_s"] = time.monotonic() - started
    result["ok"] = (
        result["returncode"] == 0
        and not result["timed_out"]
        and "error" not in result
    )
    return result


def measurement_value(path: Path, field: str) -> float:
    """Read a positive finite number from an explicit top-level JSON field.

    Missing fields, non-object JSON, booleans and non-numeric values are rejected.
    File access errors and JSON decoding errors are propagated to the caller.
    """
    with Path(path).open(encoding="utf-8") as source:
        data = json.load(source)
    if not isinstance(data, dict) or field not in data:
        raise ValueError(f"measurement must contain top-level field {field!r}")
    value = data[field]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"measurement field {field!r} must be a positive finite number")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"measurement field {field!r} must be finite") from exc
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"measurement field {field!r} must be a positive finite number")
    return number
