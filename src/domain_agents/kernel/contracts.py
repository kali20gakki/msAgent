"""Lightweight checks for the available v1.3 draft, not a complete JSON Schema."""

from __future__ import annotations

import json
import logging
import math
import os
import tempfile
from pathlib import Path
from typing import Any


class ContractError(ValueError):
    """An input or artifact cannot safely be consumed."""


def read_json(path: Path) -> dict[str, Any]:
    def reject_constant(value: str) -> None:
        raise ContractError(f"non-finite JSON constant: {value}")

    try:
        value = json.loads(path.read_text(encoding="utf-8"), parse_constant=reject_constant)
    except (OSError, ValueError) as exc:
        raise ContractError(f"{path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ContractError(f"{path}: expected a JSON object")
    return value


def sync_directory(path: Path) -> None:
    """Persist directory entries on the Linux filesystems used by Kernel workers."""
    if os.name == "nt":
        return
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
        sync_directory(path.parent)
    finally:
        Path(name).unlink(missing_ok=True)


def finite_number(value: Any, field: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContractError(f"{field}: expected a number, not {type(value).__name__}")
    try:
        valid = math.isfinite(value)
    except OverflowError:
        valid = False
    if not valid or (positive and value <= 0):
        raise ContractError(f"{field}: expected {'positive ' if positive else ''}finite number")
    return float(value)


def require(data: dict, key: str, kind: type, prefix: str = "") -> Any:
    value = data.get(key)
    if not isinstance(value, kind) or isinstance(value, bool) and kind is int:
        raise ContractError(f"{prefix}{key}: expected {kind.__name__}")
    if kind is str and not value.strip():
        raise ContractError(f"{prefix}{key}: must not be empty")
    return value


def check_brief(data: dict) -> list[str]:
    from .domain_contract import validate_brief

    warnings: list[str] = []
    validate_brief(data, warnings=warnings)
    for warning in warnings:
        logging.getLogger(__name__).warning("Kernel brief: %s", warning)
    return [
        *warnings,
        "Contract source: domain_agent_io_contract.md (v1.3, domain/slot merge).",
        "kernel is the routing key in domain=; slot is gone; entry=first|reloop is optional.",
        "Process paths are run-root relative or absolute; result references are workspace relative.",
    ]
