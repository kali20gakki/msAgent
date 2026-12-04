"""Two execution environments shared by the CLI and every caller.

- ``cli_runtime``: the control-plane environment. It reuses the msagent
  environment and only has to provide ``deploy-eval-v2`` and ``jsonschema``.
- ``aisbench_env``: the image-backed environment that runs both deployment
  (vllm / torch_npu / CANN) and evaluation (``ais_bench`` / mmengine /
  transformers / jsonschema).

Callers declare these two entries once (``top_input.envs``); node interpreters,
the tester interpreter and the ``ais_bench`` executable are derived from them.
"""

from __future__ import annotations

import ntpath
import os
import posixpath
import re

from .protocol import ProtocolError

CLI_RUNTIME = "cli_runtime"
AISBENCH_ENV = "aisbench_env"
PROFILE_NAMES = (CLI_RUNTIME, AISBENCH_ENV)
AISBENCH_EXECUTABLE = "ais_bench"


def profile(envs, name):
    """Return the declared profile object, or an empty object when absent."""
    value = (envs or {}).get(name)
    return value if isinstance(value, dict) else {}


def python(envs, name):
    """Return the profile's interpreter path as a stripped string."""
    return str(profile(envs, name).get("python") or "").strip()


def binding_python(binding, label="node"):
    """Return the frozen node/control interpreter, or fail closed.

    ``control.json`` is the only execution binding.  A missing ``python`` used
    to fall back to PATH ``python3`` / ``/usr/bin/python3``, which silently
    switched environments; callers must declare it explicitly.
    """
    value = str((binding or {}).get("python") or "").strip()
    if not value or not posixpath.isabs(value):
        raise ProtocolError(f"INVALID_INPUT: {label} python must be an absolute path")
    return value


def node_python(envs, node_id, control_node):
    """Worker interpreter for a node: control reuses cli_runtime, peers use aisbench_env."""
    return python(envs, CLI_RUNTIME if node_id == control_node else AISBENCH_ENV)


def serving_python(envs):
    """Container interpreter that launches vllm and the PD proxy."""
    return python(envs, AISBENCH_ENV)


def aisbench_executable(python_path):
    """``ais_bench`` console script that belongs to the same venv as ``python_path``.

    Container paths are POSIX, but the control process may run on Windows in tests
    and local runs; keep the sibling lookup native so it still points at the venv.
    """
    if not python_path:
        return ""
    if re.match(r"^[A-Za-z]:[\\/]", python_path) or "\\" in python_path:
        name = "ais_bench.exe" if os.name == "nt" else AISBENCH_EXECUTABLE
        return ntpath.join(ntpath.dirname(python_path), name)
    return posixpath.join(posixpath.dirname(python_path), AISBENCH_EXECUTABLE)


def environment(envs):
    """Explicit tester-process environment variables declared on aisbench_env."""
    value = profile(envs, AISBENCH_ENV).get("environment")
    return dict(value) if isinstance(value, dict) else {}


def tester_binding(envs, tester):
    """Expand an env-free tester declaration into the bindings tester shape."""
    expanded = dict(tester or {})
    interpreter = serving_python(envs)
    if interpreter:
        expanded["python"] = interpreter
        expanded["aisbench"] = aisbench_executable(interpreter)
    values = environment(envs)
    if values:
        expanded["environment"] = values
    else:
        expanded.pop("environment", None)
    return expanded
