"""Bounded OS locks and atomic file operations, shared by storage and ledger."""

from __future__ import annotations

import json
import os
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

from .model import KnowledgeError, encoded


def inside(root: Path, path: Path) -> Path:
    root = root.resolve()
    # Reject symlinked ancestors even if they point back into the tree.
    for parent in (path, *path.parents):
        if parent == root:
            break
        if parent.is_symlink():
            raise KnowledgeError(f"symlink is not allowed: {parent}")
    resolved = path.resolve()
    if not resolved.is_relative_to(root):
        raise KnowledgeError("path escapes storage root")
    return resolved


def read(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise TypeError("expected object")
        return value
    except (OSError, ValueError, TypeError) as exc:
        raise KnowledgeError(f"cannot read {path}: {exc}") from exc


def atomic(path: Path, value: dict | bytes) -> None:
    data = value if isinstance(value, bytes) else encoded(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def locked(root: Path, timeout: float):
    root.mkdir(parents=True, exist_ok=True)
    path = inside(root, root / ".lock")
    with path.open("a+b") as stream:
        stream.seek(0, os.SEEK_END)
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        deadline = time.monotonic() + timeout
        while True:
            try:
                stream.seek(0)
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as exc:
                if time.monotonic() >= deadline:
                    raise KnowledgeError("knowledge store busy: lock timeout") from exc
                time.sleep(0.01)
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
