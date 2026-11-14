"""Workspace LLM configuration without changing the hosting process environment."""

from __future__ import annotations

import os
import re
from pathlib import Path

from dotenv import dotenv_values


def workspace_environment(config_path: Path) -> dict[str, str]:
    directory = config_path.parent
    workspace = directory.parent if directory.name == ".tuner" else directory
    source = dict(os.environ)
    file_values = {}
    path = workspace / ".env"
    if path.is_file():
        for key, value in dotenv_values(path, interpolate=False).items():
            if value is not None:
                # Match Hyperloom's no-clobber loading: exported environment wins.
                scope = {**file_values, **source}
                file_values[key] = re.sub(
                    r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}", lambda m, scope=scope: scope.get(m[1], ""), value
                )
    return {**file_values, **source}


def claude_environment(model: str, overrides: dict[str, str], source=None) -> dict[str, str]:
    source = os.environ if source is None else source
    env = {
        key: value
        for key, value in source.items()
        if key.startswith(("ANTHROPIC_", "CLAUDE_CODE_", "AWS_", "GOOGLE_")) or key == "CLAUDE_MODEL"
    }
    env.update(overrides)
    # OAuth subscription tokens must never be copied into API-key variables.
    key = env.get("ANTHROPIC_API_KEY") or env.get("ANTHROPIC_AUTH_TOKEN")
    if key:
        env.setdefault("ANTHROPIC_API_KEY", key)
        env.setdefault("ANTHROPIC_AUTH_TOKEN", key)
    env.setdefault("ANTHROPIC_MODEL", model)
    env.setdefault("ANTHROPIC_SMALL_FAST_MODEL", model)
    env.setdefault("CLAUDE_CODE_DISABLE_ADVISOR_TOOL", "1")
    return env
