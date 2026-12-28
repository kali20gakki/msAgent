"""Canonical identities and validation for operator experiments."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import PurePosixPath, PureWindowsPath
from typing import Any


class KnowledgeError(ValueError):
    """Invalid input, unavailable storage, conflicting event or corrupt material."""


def encoded(value: Any) -> bytes:
    try:
        return json.dumps(
            value,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise KnowledgeError(f"expected finite JSON: {exc}") from exc


def fingerprint(value: Any) -> str:
    return hashlib.sha256(encoded(value)).hexdigest()


def text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > 4096:
        raise KnowledgeError(f"{name}: expected nonempty string (up to 4096 characters)")
    return value.strip()


def relative_name(value: str) -> str:
    value = text(value, "artifact name")
    path = PurePosixPath(value)
    if (
        "\\" in value
        or ":" in value
        or path.is_absolute()
        or PureWindowsPath(value).drive
        or any(part in {"", ".", ".."} for part in value.split("/"))
    ):
        raise KnowledgeError("artifact name must be a safe relative POSIX path")
    return str(path)


def identifier(value: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise KnowledgeError("expected SHA256 identifier")
    return value


def number(value: Any, name: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise KnowledgeError(f"{name}: expected finite positive number")
    return float(value)


#: Prose fields stored with a task but never part of its identity. Two runs that
#: describe the same operator in different words must still match.
ADVISORY_KEYS = ("notes", "description", "comment")


def identity_task(task: dict) -> dict:
    """The structured part of a task: everything except free-text notes."""
    masked = {key: value for key, value in task.items() if key not in ADVISORY_KEYS}
    semantics = masked.get("semantics")
    if isinstance(semantics, dict):
        masked["semantics"] = {key: value for key, value in semantics.items() if key not in ADVISORY_KEYS}
    return masked


def domain(value):
    if value != "kernel":
        raise KnowledgeError("domain must be kernel; other domains are not supported")
    return value


@dataclass(frozen=True)
class Context:
    domain: str
    identity: dict
    implementation: dict
    case: dict
    measurement: dict

    @classmethod
    def parse(cls, value, *, complete=False):
        if not isinstance(value, dict) or set(value) - {"domain", "identity", "implementation", "case", "measurement"}:
            raise KnowledgeError("context requires domain and identity, with optional implementation, case, measurement")
        value = json.loads(encoded(value))
        scope = domain(value.get("domain"))
        from .matching import normalize_identity
        identity = normalize_identity(value.get("identity"))
        parts = [value.get(key, {}) for key in ("implementation", "case", "measurement")]
        if not all(isinstance(part, dict) for part in parts):
            raise KnowledgeError("context sections must be objects")
        implementation, case, measurement = parts
        if implementation:
            if set(implementation) - {"source_paths", "implementation_symbols", "implementation_signature"}:
                raise KnowledgeError("invalid implementation fields")
            for key in ("source_paths", "implementation_symbols"):
                items = implementation.get(key)
                if not isinstance(items, list) or not items or any(not isinstance(v, str) or not v.strip() for v in items):
                    raise KnowledgeError(f"implementation.{key} requires a nonempty string list")
                implementation[key] = sorted(set(relative_name(v) if key == "source_paths" else text(v, key) for v in items))
            signature = fingerprint({key: implementation[key] for key in ("source_paths", "implementation_symbols")})
            if implementation.get("implementation_signature", signature) != signature:
                raise KnowledgeError("implementation signature differs from paths/symbols")
            implementation["implementation_signature"] = signature
        if complete:
            required = {"inputs", "output", "precision", "semantics", "compiler", "runtime_versions", "parallelism"}
            if not required.issubset(case):
                raise KnowledgeError(f"case missing {sorted(required - set(case))}")
            if not isinstance(case["inputs"], list) or not case["inputs"]:
                raise KnowledgeError("case.inputs requires tensors")
            for tensor in [*case["inputs"], case["output"]]:
                if not isinstance(tensor, dict) or not isinstance(tensor.get("shape"), list) or any(type(n) is not int or n < 0 for n in tensor["shape"]):
                    raise KnowledgeError("tensor shape requires nonnegative integers")
                text(tensor.get("dtype"), "dtype")
                if "name" in tensor:
                    text(tensor["name"], "tensor name")
            for tensor in case["inputs"]:
                if not isinstance(tensor.get("stride"), list) or len(tensor["stride"]) != len(tensor["shape"]) or any(type(n) is not int for n in tensor["stride"]):
                    raise KnowledgeError("input stride must match rank")
            for key in ("precision", "semantics", "runtime_versions", "parallelism"):
                if not isinstance(case[key], dict) or not case[key]:
                    raise KnowledgeError(f"case.{key} requires an explicit object")
            text(case["compiler"], "compiler")
        return cls(scope, identity, implementation, case, measurement)

    def require_measurement(self):
        required = {"harness", "reference", "input_generator", "warmup", "repeats", "timing", "aggregation", "boundary"}
        if not required.issubset(self.measurement):
            raise KnowledgeError(f"measurement missing {sorted(required - set(self.measurement))}")
        for key in required - {"warmup", "repeats"}:
            text(self.measurement[key], key)
        if type(self.measurement["warmup"]) is not int or self.measurement["warmup"] < 0 or type(self.measurement["repeats"]) is not int or self.measurement["repeats"] < 1:
            raise KnowledgeError("invalid warmup/repeats")

    def as_dict(self):
        return {"domain": self.domain, "identity": self.identity, "implementation": self.implementation,
                "case": self.case, "measurement": self.measurement}


@dataclass(frozen=True)
class Limits:
    max_bytes: int = 1024**3
    max_candidates: int = 10000
    max_measurements: int = 1000
    max_metadata_bytes: int = 256 * 1024
    max_measurement_bytes: int = 4 * 1024**2
    max_artifact_bytes: int = 16 * 1024**2
    lock_timeout: float = 2.0

    def __post_init__(self):
        for key, value in self.__dict__.items():
            if key == "lock_timeout":
                number(value, key)
            elif type(value) is not int or value < 1:
                raise KnowledgeError(f"{key} must be a positive integer")
