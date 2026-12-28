"""Deterministic manifests for a source artifact directory."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

from .contract import digest, TransferError

CHUNK = 1024 * 1024


def _sha256_file(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(CHUNK), b""):
            result.update(block)
    return result.hexdigest()


def build_manifest(root) -> dict:
    """Build a deterministic manifest for a local source directory."""
    path = Path(root)
    if path.is_symlink():
        raise TransferError("SOURCE_SYMLINK", "source is a symlink")
    if not path.exists() or not path.is_dir():
        raise TransferError("SOURCE_MISSING", "source directory is missing")
    files = {}
    total = 0
    for directory, dirnames, filenames in os.walk(path, followlinks=False):
        dirnames.sort()
        filenames.sort()
        base = Path(directory)
        for name in dirnames:
            if (base / name).is_symlink():
                raise TransferError("SOURCE_SYMLINK", "source contains a symlink")
        for name in filenames:
            item = base / name
            if item.is_symlink():
                raise TransferError("SOURCE_SYMLINK", "source contains a symlink")
            if not item.is_file():
                raise TransferError("SOURCE_NOT_REGULAR", "source contains a non-file")
            size = item.stat().st_size
            total += size
            files[item.relative_to(path).as_posix()] = {
                "size": size,
                "sha256": _sha256_file(item),
            }
    if not files:
        raise TransferError("SOURCE_EMPTY", "source directory is empty")
    return {"schema_version": "1.0", "files": files}


def manifest_summary(manifest: dict) -> dict:
    files = manifest.get("files") or {}
    return {
        "manifest_sha256": digest(manifest),
        "file_count": len(files),
        "total_bytes": sum(int(item.get("size") or 0) for item in files.values()),
    }
