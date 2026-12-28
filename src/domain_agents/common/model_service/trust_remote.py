"""Soft tokenizer ``trust_remote_code`` resolution shared by AISBench callers.

The model service and AISBench both load the same tokenizer, but their launch
surfaces are separate: ``vllm serve`` receives ``--trust-remote-code`` while
AISBench receives ``trust_remote_code``/``TrustRemoteCode`` fields in its
generated config.  This module keeps the value inference defensive: an
explicit boolean wins, otherwise a service launch flag or a tokenizer
``auto_map`` may opt in, and any unreadable metadata falls back to ``False``
instead of interrupting a run.
"""

from __future__ import annotations

import json
from pathlib import Path

_TRUE = frozenset({"1", "true", "yes", "on", "enable", "enabled"})
_FALSE = frozenset({"0", "false", "no", "off", "disable", "disabled"})
_AUTO = frozenset({"", "auto"})


def normalize_trust_remote_code(value):
    """Return an explicit boolean, or ``None`` when the value is ``auto``.

    Unknown strings are treated as ``auto`` rather than raising: the next
    stage decides from the service launch and tokenizer metadata.
    """
    if isinstance(value, bool):
        return value
    if value is None:
        return None
    if type(value) is int and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in _AUTO:
            return None
        if text in _TRUE:
            return True
        if text in _FALSE:
            return False
    return None


def _iter_tokens(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _iter_tokens(item)


def _has_trust_flag(commands) -> bool:
    for token in _iter_tokens(commands):
        if token == "--trust-remote-code" or token.startswith("--trust-remote-code="):
            return True
    return False


def probe_trust_remote_code(model_path):
    """Return True/False when local metadata is readable, else None.

    Any non-empty ``auto_map`` in ``tokenizer_config.json`` or ``config.json``
    means Transformers may execute repository code.  Missing or malformed files
    deliberately return ``None`` so callers keep their safe fallback.
    """
    if not model_path:
        return None
    root = Path(str(model_path))
    try:
        if not root.is_dir():
            return None
    except OSError:
        return None
    readable = False
    for name in ("tokenizer_config.json", "config.json"):
        try:
            payload = json.loads((root / name).read_text(encoding="utf-8"))
        except (OSError, UnicodeError, ValueError, TypeError):
            continue
        if not isinstance(payload, dict):
            continue
        readable = True
        auto_map = payload.get("auto_map")
        if isinstance(auto_map, dict) and auto_map:
            return True
    return False if readable else None


def serve_commands_from_resolved(resolved):
    """Collect every launch argv that may carry ``--trust-remote-code``."""
    commands = []
    if not isinstance(resolved, dict):
        return commands
    for key in ("serve_command", "extra_serve_args"):
        value = resolved.get(key)
        if isinstance(value, (list, tuple)):
            commands.append(value)
    deployment = resolved.get("deployment")
    if isinstance(deployment, dict):
        for service in deployment.get("services") or []:
            if isinstance(service, dict) and isinstance(service.get("argv"), (list, tuple)):
                commands.append(service["argv"])
    return commands


def resolve_trust_remote_code(requested="auto", *, model_path=None,
                              serve_command=None, extra_serve_args=None):
    """Resolve the AISBench tokenizer trust flag without raising.

    Order for ``auto``: an explicit service ``--trust-remote-code`` flag, then
    a tokenizer/config ``auto_map`` probe, then a safe ``False`` default.
    """
    warnings = []
    explicit = normalize_trust_remote_code(requested)
    if explicit is not None:
        return {
            "requested": requested,
            "trust_remote_code": explicit,
            "source": "explicit",
            "warnings": warnings,
        }
    if requested is not None and not isinstance(requested, (str, bool)):
        warnings.append("trust_remote_code is not a boolean or auto string; using auto detection")
    elif isinstance(requested, str) and requested.strip() and requested.strip().lower() != "auto":
        warnings.append("unknown trust_remote_code value; using auto detection")
    commands = []
    if serve_command is not None:
        commands.append(serve_command)
    if extra_serve_args is not None:
        commands.append(extra_serve_args)
    if _has_trust_flag(commands):
        return {
            "requested": requested,
            "trust_remote_code": True,
            "source": "serve_args",
            "warnings": warnings,
        }
    probed = probe_trust_remote_code(model_path)
    if probed is True:
        return {
            "requested": requested,
            "trust_remote_code": True,
            "source": "tokenizer_auto_map",
            "warnings": warnings,
        }
    return {
        "requested": requested,
        "trust_remote_code": False,
        "source": "default",
        "warnings": warnings,
    }
