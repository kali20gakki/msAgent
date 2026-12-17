"""Cumulative Kernel SDK turn usage across invocations of the same workspace."""

from __future__ import annotations

from pathlib import Path

from .contracts import ContractError, atomic_json, read_json

TURN_USAGE_FILE = ".kernel-turn-usage.json"


def turn_usage_path(workspace: Path | str) -> Path:
    return Path(workspace) / TURN_USAGE_FILE


def read_turns(workspace: Path | str) -> int:
    path = turn_usage_path(workspace)
    if not path.is_file():
        return 0
    try:
        data = read_json(path)
    except ContractError as exc:
        raise ContractError(f"Kernel turn usage file is unreadable: {exc}") from exc
    value = data.get("turns_used")
    if type(value) is not int or value < 0:
        raise ContractError("Kernel turn usage file is invalid: turns_used must be a nonnegative integer")
    return value


def record_turns(workspace: Path | str, turns_used: int) -> None:
    if type(turns_used) is not int or turns_used < 0:
        raise ContractError("turns_used must be a nonnegative integer")
    atomic_json(turn_usage_path(workspace), {"turns_used": turns_used})
