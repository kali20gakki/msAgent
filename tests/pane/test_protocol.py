"""The wire the pane reads: no string crosses it holding a control character."""

from __future__ import annotations

import io
import json
from typing import Any, Iterator

from bridge.protocol import Emitter
from bridge.projection import trace_event


def _strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def _clean(value: str) -> bool:
    return all(ord(char) >= 32 or char == "\n" for char in value)


def test_a_tree_never_holds_a_control_character_from_any_field() -> None:
    buffer = io.StringIO()
    emitter = Emitter(buffer)

    emitter.emit(
        "tool_finished",
        result="\x1b[?1049h done",
        output="serving\n-\x08\\\x08|\x08/",
        title="\x1b]0;vllm\x07 ready\t",
        tail="50%\r100%",
        rows=[{"label": "a\x1b[22;0;27m b", "value": "plain"}],
        count=3,
        at="2026-11-24T09:00:00Z",
    )

    body = json.loads(buffer.getvalue().splitlines()[0])

    assert all(_clean(text) for text in _strings(body))
    assert body["result"] == " done"
    assert body["output"] == "serving\n-\\|/"
    # An OSC names a window title, which is the sequence's own payload: it
    # leaves with the sequence, and only what followed the BEL stays.
    assert body["title"] == " ready"
    assert body["tail"] == "50%100%"
    assert body["rows"][0]["label"] == "a b"
    assert body["count"] == 3


def test_a_colored_tool_result_crosses_the_wire_as_plain_text() -> None:
    """The shape a live run hit: a Bash answer wearing vLLM's terminal modes.

    A tree Pane refuses the whole tree over one escape sequence in one text
    child, so one such result was a blank pane, not one odd row. The wire is
    where every pane text passes, whatever source it came from, so this is the
    one place the scrub has to hold.
    """
    rows = trace_event(
        {
            "type": "tool_result",
            "time": "2026-11-24T09:12:31.000Z",
            "value": {
                "tool_use_id": "toolu_01",
                "tool_name": "Bash",
                "tool_response": {
                    "stdout": "serving on 8007\n\x1b[?1049h\x1b[22;0;27m ready",
                    "success": True,
                },
            },
        },
        invocation_id="inv-01",
        agent_id="kernel-c0-r1",
    )

    assert rows != []

    buffer = io.StringIO()

    for row in rows:
        Emitter(buffer).emit_record(row)

    for line in buffer.getvalue().splitlines():
        body = json.loads(line)

        assert all(_clean(text) for text in _strings(body))

    finished = [json.loads(line) for line in buffer.getvalue().splitlines() if json.loads(line)["kind"] == "tool_finished"][0]

    assert "serving on 8007" in finished["output"]
    assert "ready" in finished["output"]
