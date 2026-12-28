"""Invocation-local append semantics with atomic JSONL snapshots and deduplication."""

import json
from pathlib import Path

from .io import atomic, inside, locked
from .model import KnowledgeError, encoded, fingerprint, text


class Ledger:
    def __init__(
        self, directory: Path, *, max_bytes: int = 16 * 1024**2, timeout: float = 2
    ):
        self.directory = Path(directory).resolve()
        self.max_bytes = max_bytes
        self.timeout = timeout

    def record(self, event: dict) -> dict:
        event = json.loads(encoded(event))
        text(event.get("event_id"), "event_id")
        with locked(self.directory, self.timeout):
            rows = self.recent(limit=None)
            for previous in rows:
                if previous["event_id"] == event["event_id"]:
                    if fingerprint(previous) != fingerprint(event):
                        raise KnowledgeError(
                            "ledger event ID reused with different content"
                        )
                    return {"status": "unchanged", "event_id": event["event_id"]}
            data = b"".join(encoded(row) + b"\n" for row in [*rows, event])
            if len(data) > self.max_bytes:
                raise KnowledgeError(
                    "ledger quota exceeded; rotate to a new run archive"
                )
            atomic(inside(self.directory, self.directory / "experience.jsonl"), data)
            return {"status": "created", "event_id": event["event_id"]}

    def recent(self, limit: int | None = 6) -> list[dict]:
        path = inside(self.directory, self.directory / "experience.jsonl")
        if not path.exists():
            return []
        try:
            rows = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            if any(
                not isinstance(row, dict) or not row.get("event_id") for row in rows
            ):
                raise ValueError("invalid ledger event")
        except (ValueError, OSError) as exc:
            raise KnowledgeError(f"corrupt ledger: {exc}") from exc
        return rows if limit is None else rows[-max(1, min(limit, 100)) :]
