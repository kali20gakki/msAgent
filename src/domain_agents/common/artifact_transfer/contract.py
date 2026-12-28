"""Frozen transfer-plan contract, canonical identity and error codes."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import PurePosixPath
import re

SCHEMA_VERSION = "artifact-transfer/1"
RECEIPT_VERSION = "artifact-transfer-receipt/1"
MODES = ("check", "sync", "verify")

MARKER_DEFAULT = "artifact-transfer"
DEFAULT_TIMEOUT_SEC = 3600
MAX_TIMEOUT_SEC = 86400


class TransferError(Exception):
    """One stable failure code plus the evidence needed to explain it."""

    def __init__(self, code, message="", details=None):
        super().__init__(code + ((": " + message) if message else ""))
        self.code = code
        self.message = message
        self.details = details or {}


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def _absolute(value, field):
    # Production plans use POSIX paths. Windows absolute paths are accepted so
    # the same contract can be exercised by the local test suite.
    if (not isinstance(value, str) or not value or "\x00" in value
            or not os.path.isabs(value)):
        raise TransferError("INVALID_PLAN", field + " must be an absolute path")
    if value.startswith("/") and "\\" in value:
        raise TransferError("INVALID_PLAN", field + " must be a POSIX path")
    if ".." in PurePosixPath(value.replace("\\", "/")).parts:
        raise TransferError("INVALID_PLAN", field + " must not contain '..'")
    return value


def validate_plan(plan):
    """Validate the frozen plan without touching any node."""
    if not isinstance(plan, dict):
        raise TransferError("INVALID_PLAN", "plan must be an object")
    if plan.get("schema_version") != SCHEMA_VERSION:
        raise TransferError("INVALID_PLAN", "unsupported schema_version")
    if plan.get("mode") not in MODES:
        raise TransferError("INVALID_PLAN", "mode must be check, sync or verify")
    if not isinstance(plan.get("transfer_id"), str) or not plan["transfer_id"]:
        raise TransferError("INVALID_PLAN", "transfer_id is required")
    source, target = plan.get("source"), plan.get("target")
    if not isinstance(source, dict) or not isinstance(target, dict):
        raise TransferError("INVALID_PLAN", "source and target objects are required")
    _absolute(source.get("path"), "source.path")
    _absolute(target.get("path"), "target.path")
    try:
        _absolute(target.get("guard_root"), "target.guard_root")
    except TransferError as exc:
        raise TransferError("GUARD_ROOT", exc.message) from exc
    if source.get("transport", "local") != "local":
        raise TransferError("UNSUPPORTED_SOURCE_TRANSPORT",
                            "this version only supports a local source")
    if target.get("transport", "local") not in ("local", "ssh"):
        raise TransferError("INVALID_PLAN", "target.transport must be local or ssh")
    namespace = plan.get("marker_namespace", MARKER_DEFAULT)
    if not isinstance(namespace, str) or not re.fullmatch(r"[A-Za-z0-9._-]+", namespace):
        raise TransferError("INVALID_PLAN", "marker_namespace is invalid")
    meta = plan.get("marker_meta", {})
    if not isinstance(meta, dict) or any(
            not isinstance(key, str) or isinstance(value, (dict, list))
            for key, value in meta.items()):
        raise TransferError("INVALID_PLAN", "marker_meta must be a flat object")
    timeout = (plan.get("limits") or {}).get("timeout_s", DEFAULT_TIMEOUT_SEC)
    if type(timeout) is not int or not 1 <= timeout <= MAX_TIMEOUT_SEC:
        raise TransferError("INVALID_PLAN", "limits.timeout_s is invalid")
    if plan.get("evidence_dir") is not None:
        _absolute(plan["evidence_dir"], "evidence_dir")
    return plan


def load_plan(path, expected_sha256=None):
    """Load a plan and, when supplied, bind it to a frozen digest."""
    try:
        with open(path, "rb") as stream:
            value = json.loads(stream.read())
    except (OSError, ValueError) as exc:
        raise TransferError("INVALID_PLAN", str(exc)[:300]) from exc
    validate_plan(value)
    if expected_sha256 is not None:
        if not isinstance(expected_sha256, str) or digest(value) != expected_sha256:
            raise TransferError("PLAN_DIGEST_MISMATCH", "transfer plan digest changed")
    return value


EXIT_OK = 0
EXIT_INVALID = 2
EXIT_CONFLICT = 3
EXIT_TRANSPORT = 4
EXIT_TIMEOUT = 5
EXIT_VERIFY = 6


def exit_code(error):
    """Map one failure to the CLI exit code documented in the contract."""
    code = error.code if isinstance(error, TransferError) else "TRANSFER_FAILED"
    if code in {"TARGET_CONFLICT"}:
        return EXIT_CONFLICT
    if code in {"TIMEOUT", "CANCELLED"}:
        return EXIT_TIMEOUT
    if code in {"NOT_READY", "STALE", "VERIFY_FAILED", "SOURCE_MISSING",
                "SOURCE_EMPTY", "SOURCE_SYMLINK", "SOURCE_NOT_REGULAR"}:
        return EXIT_VERIFY
    if code.startswith("REMOTE_") or code in {"TRANSFER_FAILED", "TAR_UNAVAILABLE", "NO_SPACE"}:
        return EXIT_TRANSPORT
    return EXIT_INVALID
