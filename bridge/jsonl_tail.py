"""An append-only JSONL file read from a byte offset, once.

The rules the formats impose, and the ones a tail must keep:

* a line without its closing newline is not yet a record: it is left unread and
  read again, whole, on the next poll;
* a file that shrank, or whose inode changed, was replaced: the read starts over
  from the beginning, and a ``truncated`` flag says so;
* a file that is not there yet is not an error: the next poll looks again;
* one unreadable line (bad UTF-8, broken JSON) is skipped and counted, never
  raised: a run must not end because a log line did.

A per-poll byte cap keeps a first attach to a long transcript from reading tens
of megabytes in one go; whatever is left is read on the following polls.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

DEFAULT_MAX_BYTES = 1 << 20  # 1 MiB per poll, per file


@dataclass
class TailRead:
    """What one poll of one file came to."""

    records: list[dict[str, Any]] = field(default_factory=list)
    skipped: int = 0
    truncated: bool = False
    is_missing: bool = False
    is_partial: bool = False

    def __bool__(self) -> bool:
        return bool(self.records)


class JsonlTail:
    """Reads one JSONL file incrementally."""

    def __init__(self, path: Path | str, *, from_start: bool = False, max_bytes: int = DEFAULT_MAX_BYTES) -> None:
        self.path = Path(path)
        self._offset = 0
        self._inode: int | None = None
        self._max_bytes = max_bytes
        self._skipped_total = 0
        self._started = from_start

    # ---------------------------------------------------------------- reading

    def seek_to_end(self) -> None:
        """Start at the file's end: a watch of a run that is already going.

        History stays on disk for anyone who wants it; a pane that opened now
        shows what happens next, not an hour of records arriving at once.
        """
        try:
            stat = os.stat(self.path)
        except OSError:
            return

        self._offset = stat.st_size
        self._inode = stat.st_ino

    def read(self) -> TailRead:
        try:
            stat = os.stat(self.path)
        except (FileNotFoundError, NotADirectoryError):
            return TailRead(is_missing=True)

        inode = stat.st_ino
        out = TailRead()

        if self._inode is not None and (inode != self._inode or stat.st_size < self._offset):
            self._offset = 0
            out.truncated = True

        self._inode = inode

        if self._offset >= stat.st_size:
            return out

        try:
            handle = self.path.open("rb")
        except OSError:
            return TailRead(is_missing=True)

        with handle:
            handle.seek(self._offset)
            chunk = handle.read(self._max_bytes)

        if not chunk:
            return out

        out.is_partial = self._offset + len(chunk) < stat.st_size
        consumed = 0
        start = 0

        while True:
            end = chunk.find(b"\n", start)

            if end < 0:
                break

            raw = chunk[start:end]

            if raw.strip():
                record = _parse(raw)

                if record is None:
                    out.skipped += 1
                else:
                    out.records.append(record)

            consumed = end + 1
            start = end + 1

        self._offset += consumed
        self._skipped_total += out.skipped

        return out

    def read_all(self) -> list[dict[str, Any]]:
        """Every record now present, reading to the end of the file (tests, replay)."""
        out: list[dict[str, Any]] = []

        while True:
            part = self.read()
            out.extend(part.records)

            if not part.is_partial:
                return out


def _parse(raw: bytes) -> dict[str, Any] | None:
    try:
        value = json.loads(raw.decode("utf-8", "replace"))
    except (ValueError, UnicodeDecodeError):
        return None

    return value if isinstance(value, dict) else None


def read_lines(path: Path | str) -> Iterable[str]:
    """A file's lines, or nothing at all when it is not there."""
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
