"""The one shape the pane reads: one JSON object per line, on stdout.

Every event carries ``schema`` and ``kind``. Anything the bridge wants to say to
a person rather than to the pane goes to stderr; nothing else may be written to
stdout, or the line stream would stop being JSONL.
"""

from __future__ import annotations

import json
import re
import sys
from typing import Any, TextIO

SCHEMA = "msagent-pane/v1"

# A field whose name looks like one of these never leaves the bridge, whatever a
# trace or a transcript happened to hold: the pane is not the place to learn a key.
_SECRET_KEY = re.compile(
    r"(?:^|[_-])(?:api[_-]?key|authorization|auth[_-]?token|bearer|cookie|credential|"
    r"password|passphrase|private[_-]?key|secret|session[_-]?token|access[_-]?token)(?:$|[_-])",
    re.IGNORECASE,
)
# The same key, written inside free text that carries no field name: a shell
# command's header, a quoted report. The scheme word alone is not the signal --
# this domain says "Token Throughput", "basic usage" and "cannbot" all day long,
# and scrubbing on the word alone turned whole perf tables into "[redacted]", i.e.
# hid the very numbers the pane exists for. "Bearer" is nobody's ordinary word, so
# its value counts whatever it looks like; the other three count only when the
# value has a credential's shape.
_SCHEME_VALUE = re.compile(r"\b(Bearer|Basic|Token|Bot)\s+([A-Za-z0-9._~+/=-]+)", re.IGNORECASE)
_PROSE_PRONE_SCHEMES = frozenset({"basic", "token", "bot"})


def _looks_like_a_credential(value: str) -> bool:
    """Whether a word after a scheme reads as a key rather than as prose.

    A key is long and mixes letters with digits; what follows "Token"/"Basic"/"Bot"
    in a transcript is usually a word -- "Throughput", "information", "skills".
    """
    return (
        len(value) >= 8
        and any(char.isdigit() for char in value)
        and any(char.isalpha() for char in value)
    )


def scrub_secrets(value: str) -> str:
    """Every credential-shaped scheme value replaced by one placeholder."""

    def replace(match: "re.Match[str]") -> str:
        scheme, credential = match.group(1), match.group(2)

        if scheme.lower() in _PROSE_PRONE_SCHEMES and not _looks_like_a_credential(credential):
            return match.group(0)

        return "[redacted]"

    return _SCHEME_VALUE.sub(replace, value)

# A tree Pane refuses a text child that holds a control character, and it
# refuses the whole tree over one: a single escape sequence in a single row
# blanks the pane, not the row. Terminal output is the main carrier -- a tool
# result carries vLLM's colors, a spinner's backspaces, a CSV's carriage
# returns -- and the sequence is named, not just its first byte: an ANSI
# escape is removed whole, since its visible half (`[?1049h`) is as much noise
# in a row as the escape itself. The newline is the one control character a
# row is made of, so it is the only one that stays.
_ANSI_SEQUENCE = re.compile(
    r"\x1b\[[0-9;?]*[ -/]*[@-~]"  # CSI: `ESC [ … m`, colors and terminal modes
    r"|\x1b\][^\x07\x1b]*\x07"  # OSC: `ESC ] … BEL`, the window title
    r"|\x1b."  # every other escape: two characters
)
_CONTROL = re.compile(r"[\x00-\x09\x0b-\x1f\x7f\x80-\x9f]")


def _plain(value: Any) -> Any:
    """The value with no string holding a character a tree refuses to draw."""
    if isinstance(value, str):
        return _CONTROL.sub("", _ANSI_SEQUENCE.sub("", value))

    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}

    if isinstance(value, list):
        return [_plain(item) for item in value]

    return value

MAX_TEXT = 4000
MAX_SUMMARY = 160


def event(kind: str, **fields: Any) -> dict[str, Any]:
    """One protocol event; ``kind`` first for a person reading the stream by eye."""
    return {"schema": SCHEMA, "kind": kind, **fields}


def clip(value: Any, limit: int = MAX_SUMMARY) -> str:
    """A value as one short line of ordinary characters, or the empty string."""
    if not isinstance(value, str):
        return ""
    flat = " ".join(value.replace("\r", "\n").split())
    flat = scrub_secrets(flat)
    return flat if len(flat) <= limit else flat[: max(0, limit - 1)].rstrip() + "…"


def secret_key(name: Any) -> bool:
    return isinstance(name, str) and bool(_SECRET_KEY.search(name))


class Emitter:
    """Writes protocol lines, and treats a closed reader as an ordinary end.

    The pane may be closed while a run goes on: the bridge then has nobody to
    write to, and exits rather than failing on every line.
    """

    def __init__(self, stream: TextIO | None = None) -> None:
        self._out = stream if stream is not None else sys.stdout
        self._is_open = True
        self.count = 0

    @property
    def is_open(self) -> bool:
        return self._is_open

    def emit(self, kind: str, **fields: Any) -> None:
        if not self._is_open:
            return
        line = json.dumps(_plain(event(kind, **fields)), ensure_ascii=False, separators=(",", ":"))
        try:
            self._out.write(line + "\n")
            self._out.flush()
        except (BrokenPipeError, ValueError):
            self._is_open = False
            raise ClosedOutput from None
        self.count += 1

    def emit_record(self, record: dict[str, Any]) -> None:
        kind = str(record.get("kind") or "")
        rest = {key: value for key, value in record.items() if key not in ("schema", "kind")}
        self.emit(kind, **rest)


class ClosedOutput(Exception):
    """The pane stopped reading: an ordinary end of a watch, not a failure."""
