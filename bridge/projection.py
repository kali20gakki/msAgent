"""The three formats on disk, each turned into protocol events.

Everything here is a pure function of one record and the identity it belongs to,
so the shapes can be tested against fixtures with no file, no clock and no
process. The bridge decides *which* records to read; this module decides what a
record means.

The three formats:

``run``      ``<run>/events/events.jsonl`` -- the Tuner control plane
``trace``    ``<invocation>/events.jsonl`` -- the Agent SDK's own event log
``claude``   ``~/.claude/projects/<project>/<session>.jsonl`` -- Claude's transcript

The vocabulary the pane knows is deliberately smaller than any of them.
"""

from __future__ import annotations

import json
import re
from typing import Any

from .protocol import MAX_TEXT, clip, secret_key

# Tool names whose subject is worth a line of their own.
PATH_TOOLS = {"Read", "Write", "Edit", "MultiEdit", "NotebookEdit", "NotebookRead"}
SHELL_TOOLS = {"Bash", "PowerShell", "BashOutput"}
AGENT_TOOLS = {"Agent", "Task", "Workflow"}

# The native MCP row flattens a small flat object into aligned `key: value` rows
# (`tryFlattenJson` in `tools/MCPTool/UI.tsx`); these are its own limits.
MAX_FLAT_KEYS = 12
MAX_FLAT_CHARS = 5000
MAX_FLAT_VALUE = 120
# One input value on the row: the native row cuts it here (`MAX_INPUT_VALUE_CHARS`).
MAX_INPUT_VALUE_CHARS = 80
# How many of those rows a call shows under itself (native `MAX_LINES_TO_SHOW`),
# and how many an opened one keeps.
MCP_RESULT_LINES = 3
MCP_BODY_LINES = 10
# A pane row's width, near enough: the native row wraps to the terminal before it
# counts the rows an answer needs, and a count is what the reader acts on.
MCP_ROW_WIDTH = 96


# --------------------------------------------------------------------- run


def control_event(record: dict[str, Any]) -> list[dict[str, Any]]:
    """One control-plane record as pane events (none for records the pane ignores)."""
    rtype = str(record.get("type") or "")
    payload = record.get("payload") if isinstance(record.get("payload"), dict) else {}
    phase = str(record.get("phase") or "")
    round_no = record.get("round_no")
    seq = record.get("seq")

    if rtype == "domain_agent_skipped" and payload.get("reason") in (None, "user_specified"):
        return [{"kind": "domain_skipped", "slot": payload.get("slot"), "seq": seq}]

    if rtype == "phase_decision":
        inputs = payload.get("predicate_inputs")
        inputs = inputs if isinstance(inputs, dict) else {}
        outcome = inputs.get("round_outcome")
        fallback = (
            payload.get("from") == "DOMAIN_QUANT"
            and payload.get("reason") == "switch_domain"
            and "needs_input" in (inputs.get("result_status"), outcome)
        )
        return [
            {
                "kind": "run_phase",
                **({"quantFallback": payload.get("to")} if fallback else {}),
                **({"blockedFrom": payload.get("from")} if payload.get("to") == "BLOCKED" else {}),
                "phase": str(payload.get("to") or phase),
                "from": payload.get("from"),
                "outer": payload.get("outer"),
                "inner": payload.get("inner"),
                "round": round_no,
                "reason": clip(payload.get("reason")),
                **({"roundOutcome": outcome} if isinstance(outcome, str) else {}),
                "seq": seq,
            }
        ]

    if rtype == "task_submitted":
        return [
            {
                "kind": "task_started",
                "taskId": clip(payload.get("task_id"), 80),
                "taskKind": clip(payload.get("kind"), 60),
                "origin": clip(payload.get("origin"), 30),
                "round": round_no,
                "seq": seq,
            }
        ]

    if rtype == "task_done":
        # The task's own measures ride in ``metrics``: a bench round names the
        # repeat it was, the throughput it read, and the requests it finished
        # (the stable samples it kept and the ones that failed); a profile
        # task names the load it worked on (a parse names it only by the
        # directory it wrote). The pane's phase line counts and the row's
        # tail read these, so a number is passed as a number or not at all.
        metrics = payload.get("metrics") if isinstance(payload.get("metrics"), dict) else {}
        notices = metrics.get("warnings")
        warnings = []
        if payload.get("kind") == "final.compose" and isinstance(notices, list):
            warnings = [
                {"kind": "bridge_warning", "message": f"FINAL_BENCH {message}", "seq": seq}
                for notice in notices if (message := clip(notice, 148))
            ]

        return [
            {
                "kind": "task_finished",
                "taskId": clip(payload.get("task_id"), 80),
                "taskKind": clip(payload.get("kind"), 60),
                "status": clip(payload.get("status"), 30) or "done",
                "elapsedSec": payload.get("elapsed_sec"),
                "error": clip(payload.get("error"), 300),
                "repeat": _number(metrics.get("repeat")),
                "throughput": _number(metrics.get("throughput")),
                "load": clip(metrics.get("load"), 60) or _load_of(metrics.get("output_dir")),
                "loads": _number(metrics.get("loads")),
                "samples": _number(metrics.get("stable_sample_count")),
                "failedRequests": _number(metrics.get("failed_requests")),
                "truncationWarning": clip(metrics.get("truncation_warning"), 240),
                "round": round_no,
                "seq": seq,
            },
            *warnings,
        ]

    if rtype == "run_stopped":
        return [
            {
                "kind": "run_stopped",
                "reason": clip(payload.get("reason"), 40) or "stopped",
                "detail": clip(payload.get("detail"), 120),
                "phase": phase,
                "round": round_no,
                "seq": seq,
            }
        ]

    if rtype in {"run_unblocked", "run_resumed"}:
        return [{"kind": "run_resumed", "phase": phase, "round": round_no, "seq": seq}]

    if rtype in ("agent_invoked", "agent_finished"):
        return [
            {
                "kind": "agent_session",
                "role": clip(payload.get("role") or phase, 60),
                "segment": clip(payload.get("segment"), 60),
                "state": "finished" if rtype == "agent_finished" else "running",
                "turns": payload.get("turns"),
                "seq": seq,
            }
        ]

    if rtype == "kernel_brief_materialized":
        return [
            {
                "kind": "run_kernel",
                "workspace": clip(payload.get("path"), 200),
                "invocationNo": payload.get("invocation_no"),
                "macroCycle": payload.get("macro_cycle"),
                "seq": seq,
            }
        ]

    if rtype == "run_retired":
        return [{"kind": "run_retired", "seq": seq}]

    return []


# ------------------------------------------------------------------- trace


def stream_update(record: dict[str, Any]) -> dict[str, Any] | None:
    """A StreamEvent as the pane can grow on, or None when it says nothing.

    A backend with ``include_partial_messages`` streams the provider's own
    events into the trace: ``message_start`` names the message (the id the
    finished AssistantMessage will carry), ``content_block_delta`` carries the
    token-level growth of one block of it. Only thinking and text grow words a
    pane would draw; tool-call JSON deltas are skipped, as the call's own
    finished row already covers them.
    """
    value = record.get("value") if isinstance(record.get("value"), dict) else {}
    event = value.get("event") if isinstance(value.get("event"), dict) else {}
    etype = str(event.get("type") or "")

    if etype == "message_start":
        message = event.get("message") if isinstance(event.get("message"), dict) else {}
        msg_id = clip(message.get("id"), 80)

        return {"kind": "message", "msgId": msg_id} if msg_id else None

    if etype == "content_block_start":
        block = event.get("content_block") if isinstance(event.get("content_block"), dict) else {}
        btype = str(block.get("type") or "")

        if btype in ("thinking", "text"):
            return {"kind": "block", "index": event.get("index"), "blockKind": btype}

        return None

    if etype == "content_block_delta":
        delta = event.get("delta") if isinstance(event.get("delta"), dict) else {}
        dtype = str(delta.get("type") or "")
        words = delta.get("thinking") if dtype == "thinking_delta" else delta.get("text") if dtype == "text_delta" else None

        if not isinstance(words, str):
            return None

        return {"kind": "delta", "index": event.get("index"), "blockKind": "thinking" if dtype == "thinking_delta" else "text", "text": words}

    return None


def trace_event(record: dict[str, Any], *, invocation_id: str, agent_id: str | None) -> list[dict[str, Any]]:
    """One Agent SDK trace record as pane events."""
    rtype = str(record.get("type") or "")
    value = record.get("value") if isinstance(record.get("value"), dict) else {}
    at = record.get("time")

    if rtype in ("AssistantMessage", "UserMessage"):
        out: list[dict[str, Any]] = []

        for block in _blocks(value.get("content")):
            # The SDK's trace keeps a block's text alone (`{"text": ...}`); the
            # transcript keeps the provider's own block (`{"type": "text"}`).
            is_text = block.get("type") in ("text", None) and isinstance(block.get("text"), str)

            if is_text and rtype == "AssistantMessage":
                # A closing message may be the structured report envelope itself:
                # the words inside it are what was said, the envelope is the wire.
                text = clip(unwrap_report(block.get("text")), MAX_TEXT)

                if text:
                    out.append(
                        {"kind": "agent_text", "invocationId": invocation_id, "agentId": agent_id, "text": text, "at": at}
                    )
                continue

            thinking = _thinking_event(block, record, invocation_id=invocation_id, agent_id=agent_id, at=at)

            if thinking is not None:
                out.append(thinking)

        return out

    if rtype == "tool_request":
        tool = str(value.get("name") or "?")
        return [
            {
                "kind": "tool_started",
                "invocationId": invocation_id,
                "agentId": agent_id,
                "toolUseId": clip(value.get("tool_use_id"), 80),
                "tool": clip(tool, 60),
                "summary": tool_summary(tool, value.get("input")),
                "detail": tool_detail(tool, value.get("input")),
                "at": at,
            }
        ]

    if rtype in ("tool_result", "tool_failure"):
        tool = clip(value.get("tool_name"), 60)
        is_error = rtype == "tool_failure" or _is_error_response(value.get("tool_response"))
        # A failure's own words live in `error` on the SDK's trace, and in the
        # response body on a transcript; the native row says them with `Error:`.
        body = value.get("error") if rtype == "tool_failure" and value.get("error") is not None else value.get("tool_response")

        return [
            {
                "kind": "tool_finished",
                "invocationId": invocation_id,
                "agentId": agent_id,
                "toolUseId": clip(value.get("tool_use_id"), 80),
                "tool": tool,
                "isError": is_error,
                "result": tool_result_summary(tool, body, is_error=is_error),
                "output": tool_output(tool, body),
                "at": at,
            }
        ]

    if rtype == "TaskStartedMessage":
        data = _dict(value.get("data"))
        return [
            {
                "kind": "agent_task_started",
                "invocationId": invocation_id,
                "agentId": clip(data.get("task_id"), 60),
                "parentAgentId": clip(data.get("parent_task_id"), 60),
                "agentType": clip(data.get("subagent_type"), 60),
                "description": clip(data.get("description"), 120),
                "toolUseId": clip(data.get("tool_use_id"), 80),
                "spawnDepth": data.get("spawn_depth"),
                "at": at,
            }
        ]

    if rtype == "native_subagent_stop":
        data = _dict(value.get("data")) or value
        return [
            {
                "kind": "agent_task_stopped",
                "invocationId": invocation_id,
                "agentId": clip(data.get("agent_id"), 60),
                "at": at,
            }
        ]

    if rtype == "skills_loaded":
        names = value.get("skills") if isinstance(value.get("skills"), list) else []

        if not names:
            return []

        return [
            {
                "kind": "agent_note",
                "invocationId": invocation_id,
                "agentId": agent_id,
                "text": clip("skills: " + ", ".join(str(name) for name in names[:6]), 200),
                "at": at,
            }
        ]

    return []


def _is_error_response(response: Any) -> bool:
    if not isinstance(response, dict):
        return False

    return response.get("success") is False or bool(response.get("error"))


def _number(value: Any) -> int | float | None:
    """A measure as the number it is, or None: the pane reads it by type alone."""
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _load_of(output_dir: Any) -> str:
    """The load name a profile output directory sits under, or ``""``.

    Profiling output lands in ``…/profiling/<load>/raw/rankN…/…``, and the load is
    the path's first segment after ``profiling/`` -- the only part of it a pane
    can read. A parse names no load of its own, so its output directory is where
    the name is read from.
    """
    if not isinstance(output_dir, str):
        return ""

    at = output_dir.find("profiling/")

    if at < 0:
        return ""

    return clip(output_dir[at + len("profiling/") :].split("/", 1)[0], 60)


# ------------------------------------------------------------- spoken words


def _envelope_words(body: str) -> str | None:
    """The words of a report envelope, when `body` is one and nothing else."""
    if not (body.startswith("{") and body.endswith("}")):
        return None

    try:
        parsed = json.loads(body)
    except ValueError:
        return None

    if isinstance(parsed, dict) and isinstance(parsed.get("text"), str) and parsed["text"].strip():
        return parsed["text"].strip()

    return None


def unwrap_report(text: str) -> str:
    """The words of a structured report envelope, wherever in the text it sits.

    A role's closing message is a JSON object -- ``{"text": ..., "data_json":
    ...}`` -- because that is the contract the orchestrator reads the result by.
    The pane is a person's window: it shows the words, not the wire format, and
    the machine part stays behind the row it belongs to.

    The object does not always arrive alone. A model that was told to report in
    JSON still writes like itself first -- prose, then the envelope, sometimes
    inside a fenced code block -- and every one of those shapes says the same
    thing twice: once in its own words, once as the envelope's ``text`` with the
    machine half in tow. The envelope is found wherever it starts from the end
    of the text, and its words stand where it stood.
    """
    body = text.strip()
    whole = _envelope_words(body)

    if whole is not None:
        return whole

    for match in re.finditer(r'\{\s*"text"\s*:', text):
        tail = re.sub(r"\n?```\w*\s*$", "", text[match.start() :].strip()).strip()
        words = _envelope_words(tail)

        if words is None:
            continue

        head = re.sub(r"```[a-zA-Z]*\s*$", "", text[:match.start()].rstrip()).rstrip()

        return words if head == "" else f"{head}\n\n{words}"

    return text


def _format_duration(ms: Any) -> str:
    """A duration the way the native row writes it (`formatDuration`)."""
    try:
        value = max(0, int(ms))
    except (TypeError, ValueError):
        return ""

    if value < 60000:
        return f"{value // 1000}s"

    minutes, seconds = divmod(value, 60000)
    hours, minutes = divmod(minutes, 60000)

    if hours > 0:
        return f"{hours}h {minutes}m"

    return f"{minutes}m {seconds // 1000}s"


def _format_tokens(count: Any) -> str:
    """A token count the way the native row writes it: thousands kept apart."""
    try:
        value = int(count)
    except (TypeError, ValueError):
        return ""

    return f"{value:,}"


def agent_handback(text: str) -> tuple[str, str]:
    """A subagent hand-back as (the one-line summary, the report it carries).

    The transcript answers a delegation with a frame: a tools-used tag, a warning
    about what the words below are, the subagent's own final report, and a usage
    note. The native row answers with ``Done (2 tool uses · 4,835 tokens · 1m
    5s)``; the report is the body, for whoever opens the row.
    """
    lines = text.splitlines()

    # The tools the subagent used and the agent id of the session that reported
    # are a note to the model, not a fact about the answer: the frame keeps them
    # out of the words it hands back.
    body = "\n".join(
        line
        for line in lines
        if "<tools-used-before-summary>" not in line and not line.strip().startswith("agentId:")
    ).strip()

    usage = re.search(
        r"<usage>\s*subagent_tokens:\s*(\d+)\s*,?\s*tool_uses:\s*(\d+)\s*,?\s*duration_ms:\s*(\d+)\s*</usage>",
        body,
    )
    report = body

    summary = ""
    if usage is not None:
        tokens, tool_uses, duration = usage.groups()
        parts = [
            f"{tool_uses} {'tool use' if tool_uses == '1' else 'tool uses'}",
            f"{_format_tokens(tokens)} tokens",
            _format_duration(duration),
        ]
        summary = "Done (" + " · ".join(part for part in parts if part) + ")"
        report = body[: usage.start()].strip()

    # The report itself starts after the frame's own last words.
    marker = re.search(r"The report follows:\s*\n", report)

    if marker is not None:
        report = report[marker.end() :]

    # The frame indents every line of the report, so a line at column zero cannot
    # be forged into looking like one: the pane keeps the words and drops the dent.
    report = "\n".join(line[2:] if line.startswith("  ") else line for line in report.splitlines()).strip()
    report = unwrap_report(report)

    if summary == "" and report:
        summary = clip(report.splitlines()[0], 160)

    return summary, clip(report, 4000)


# ----------------------------------------------------------------- claude


def transcript_event(
    record: dict[str, Any], *, invocation_id: str, agent_id: str | None, tools_used: dict[str, str] | None = None
) -> list[dict[str, Any]]:
    """One Claude transcript record as pane events.

    A transcript holds a record per message block, so one assistant message can
    arrive as several records; each block is judged on its own. A result record
    names only the `tool_use_id` it answers, so `tools_used` carries the names of
    the calls seen so far -- a caller that reads a whole file keeps it across
    records, and an MCP answer is then shaped as an MCP answer rather than as an
    unnamed block of text.
    """
    rtype = str(record.get("type") or "")
    at = record.get("timestamp")
    message = _dict(record.get("message"))
    content = message.get("content")
    # The message id and a block's place in the array are the address a
    # partial row is committed by: the transcript keeps the message whole, so
    # its blocks sit at the same index the streaming events numbered them.
    msg_id = clip(message.get("id"), 80)
    out: list[dict[str, Any]] = []

    if rtype == "assistant":
        for index, block in enumerate(_blocks(content)):
            btype = str(block.get("type") or "")

            if btype == "text":
                # A closing message may be the structured report envelope itself:
                # the words inside it are what was said, the envelope is the wire.
                text = clip(unwrap_report(block.get("text")), MAX_TEXT)

                if text:
                    out.append(
                        {
                            "kind": "agent_text",
                            "invocationId": invocation_id,
                            "agentId": agent_id,
                            "text": text,
                            "msgId": msg_id,
                            "blockIndex": index,
                            "at": at,
                        }
                    )
            elif btype == "thinking":
                thinking = _thinking_event(block, record, invocation_id=invocation_id, agent_id=agent_id, at=at)

                if thinking is not None:
                    thinking["msgId"] = msg_id
                    thinking["blockIndex"] = index
                    out.append(thinking)
            elif btype == "tool_use":
                tool = str(block.get("name") or "?")
                tool_use_id = clip(block.get("id"), 80)

                if tools_used is not None:
                    tools_used[tool_use_id] = tool

                out.append(
                    {
                        "kind": "tool_started",
                        "invocationId": invocation_id,
                        "agentId": agent_id,
                        "toolUseId": tool_use_id,
                        "tool": clip(tool, 60),
                        "summary": tool_summary(tool, block.get("input")),
                        "detail": tool_detail(tool, block.get("input")),
                        "at": at,
                    }
                )
        return out

    if rtype == "user":
        for block in _blocks(content):
            if str(block.get("type") or "") != "tool_result":
                continue

            tool_use_id = clip(block.get("tool_use_id"), 80)
            is_error = block.get("is_error") is True
            # The name the call was made with: the row shapes an MCP answer by it,
            # and a result record does not repeat it.
            tool = (tools_used or {}).get(tool_use_id, "")

            out.append(
                {
                    "kind": "tool_finished",
                    "invocationId": invocation_id,
                    "agentId": agent_id,
                    "toolUseId": tool_use_id,
                    "tool": clip(tool, 60),
                    "isError": is_error,
                    "result": tool_result_summary(tool, block.get("content"), is_error=is_error),
                    "output": tool_output(tool, block.get("content")),
                    "at": at,
                }
            )
        return out

    return out


# ---------------------------------------------------------------- summaries


def tool_summary(tool: str, args: Any) -> str:
    """One plain line about what a tool call is aimed at, never a whole prompt.

    A tool's input can hold a file's text, a command, or a key. Only a name, a
    path, a command's first line or a description is kept -- and a path is kept
    whole: the native row shows the aim the tool was given rather than a form of
    it the pane invented, since a path cut down to its last parts is exactly the
    fact a person needs when the read failed.
    """
    data = _dict(args)

    for key, value in list(data.items()):
        if secret_key(key):
            data[key] = "[redacted]"

    if tool in PATH_TOOLS:
        path = data.get("file_path") or data.get("notebook_path") or data.get("path")

        if isinstance(path, str):
            # No length cap: the pane's own row decides how much of it fits, and a
            # path cut here would hide the file name the row is about.
            return " ".join(path.split())

    if tool in SHELL_TOOLS:
        command = data.get("command")

        if isinstance(command, str):
            return clip(command.splitlines()[0] if command else "", 120)

    if tool in AGENT_TOOLS:
        description = data.get("description") or data.get("subagent_type") or data.get("prompt")

        if isinstance(description, str):
            return clip(description, 120)

    if tool == "Skill":
        return clip(data.get("skill") or data.get("command"), 120)

    if tool in {"Glob", "Grep"}:
        pattern = data.get("pattern")
        where = data.get("path") or data.get("glob")

        if isinstance(pattern, str):
            return clip(f"{pattern}" + (f" in {where}" if isinstance(where, str) else ""), 300)

    if tool in {"WebFetch", "WebSearch"}:
        return clip(data.get("url") or data.get("query"), 120)

    if tool.startswith("mcp__"):
        # The native MCP row shows its input as `key: value` pairs -- an MCP tool
        # has no path and no command, only the arguments the server asked for --
        # and cuts each value at 80 characters, since a whole payload on the row
        # is worse than a hint of it (`MAX_INPUT_VALUE_CHARS`).
        if not data:
            return ""

        pairs = []

        for name, value in data.items():
            rendered = json.dumps(value, ensure_ascii=False)

            if len(rendered) > MAX_INPUT_VALUE_CHARS:
                rendered = f"{rendered[:MAX_INPUT_VALUE_CHARS].rstrip()}…"

            pairs.append(f"{name}: {rendered}")

        return clip(", ".join(pairs), 300)

    for key in ("description", "command", "path", "query", "text"):
        value = data.get(key)

        if isinstance(value, str):
            return clip(value, 120)

    return ""


def _redact(args: Any) -> dict[str, Any]:
    data = _dict(args)

    for key, value in list(data.items()):
        if secret_key(key):
            data[key] = "[redacted]"

    return data


def tool_detail(tool: str, args: Any) -> str:
    """What the row's one line had to shorten: the whole aim, for the unfolding.

    The pane draws the call as the native row does, and the part that row cuts --
    an absolute path, a whole command -- is here for whoever opens it.
    """
    data = _redact(args)

    if tool in PATH_TOOLS:
        path = data.get("file_path") or data.get("notebook_path") or data.get("path")

        if isinstance(path, str) and path != tool_summary(tool, args):
            return clip(path, 300)

        return ""

    if tool in SHELL_TOOLS:
        command = data.get("command")

        if isinstance(command, str):
            return clip(command, 300)

        return ""

    if tool in AGENT_TOOLS:
        description = data.get("description")

        if isinstance(description, str):
            return clip(description, 300)

        return ""

    if tool == "Skill":
        skill = data.get("skill") or data.get("command")

        if isinstance(skill, str):
            return clip(skill, 300)

    return ""


def _line_of_text(text: str, limit: int = 200) -> str:
    """The first line of a returned text, unless that line is a JSON document.

    An MCP tool answers with one, and no row can hold it: the body stays behind
    the call, where opening it shows it, and the row answers with nothing.
    """
    if text.lstrip()[:1] in {"{", "["}:
        return ""

    return clip(text.splitlines()[0] if text else "", limit)


def tool_error_text(response: Any, limit: int = 400) -> str:
    """What a failed call says, in the words the native row uses.

    `FallbackToolUseErrorMessage` is the row a person actually sees for a tool
    error: the tag the model was given is not drawn, an unlabelled message is
    labelled `Error:`, and a rejected parameter set is said plainly. The pane says
    it the same way, so a failure reads the same in both places.
    """
    text = ""

    if isinstance(response, str):
        text = response
    elif isinstance(response, list):
        text = "\n".join(
            block.get("text")
            for block in response
            if isinstance(block, dict) and isinstance(block.get("text"), str)
        )
    elif isinstance(response, dict):
        for name in ("error", "message", "content"):
            value = response.get(name)

            if isinstance(value, str) and value.strip():
                text = value
                break

    if text.strip() == "":
        return "Tool execution failed"

    tagged = re.search(r"<tool_use_error>(.*?)</tool_use_error>", text, re.S)
    plain = re.sub(r"</?error>", "", tagged.group(1) if tagged else text).strip()

    if "InputValidationError: " in plain:
        return "Invalid tool parameters"

    if plain.startswith(("Error: ", "Cancelled: ")):
        return clip(plain, limit)

    return clip(f"Error: {plain}", limit)


def tool_result_summary(tool: str, response: Any, *, is_error: bool = False) -> str:
    """One line about what came back, never the whole payload.

    A reading tool answers with the file it read; a shell tool with output a row
    cannot hold; an MCP tool with a JSON body. The line names what happened and
    the rest stays out of the pane.
    """
    if is_error:
        return tool_error_text(response)

    if tool.startswith("mcp__"):
        # The native MCP row draws its body under the `⎿` gutter, not behind it:
        # an MCP answer is the thing the call was for, and it is read as rows --
        # three of them, then a count, the way `OutputLine` cuts what it shows.
        text = _text_of_response(response)
        rows = _mcp_rows(text, MCP_RESULT_LINES)

        if rows:
            return "\n".join(rows)

        return _unreadable_row() if text.strip() else ""

    if tool in AGENT_TOOLS:
        # The native row answers a delegation with what the subagent cost, not
        # with the frame the transcript wraps its report in.
        summary, _ = agent_handback(_text_of_response(response))

        return summary

    if tool in PATH_TOOLS:
        # A read answers with the file itself, every line numbered: the count is
        # the fact, the way the native row reads `Read 42 lines`.
        counted = _counted_lines(_text_of_response(response))

        if counted is not None:
            return counted

    if isinstance(response, str):
        return _line_of_text(response)

    if isinstance(response, dict):
        for key in (response, _dict(response.get("data"))):
            file = _dict(key.get("file")) if isinstance(key.get("file"), dict) else {}

            if file:
                lines = file.get("numLines") or file.get("totalLines")

                # The native result line reads `Read 42 lines`, bold on the count.
                if lines:
                    return f"Read {lines} {'line' if str(lines) == '1' else 'lines'}"

                return "Read the file"

        for name in ("commandName", "status", "error", "message"):
            value = response.get(name)

            if isinstance(value, str) and value.strip():
                return clip(value, 120)

        return ""

    if isinstance(response, list):
        # The transcript wraps a text answer in a one-block list; the count is
        # read before the block's own first line is taken.
        counted = _counted_lines(_text_of_response(response))

        if counted is not None:
            return counted

        for block in response:
            if not isinstance(block, dict) or block.get("type") != "text":
                continue

            text = block.get("text")

            if isinstance(text, str) and text.strip():
                if text.lstrip()[:1] in {"{", "["}:
                    return ""

                return _line_of_text(text)

    return ""


def _counted_lines(text: str) -> str | None:
    """``Read N lines`` when a body is a file read back, else None.

    The transcript answers a Read with the file's own lines, each numbered by the
    line it is (`12<tab>---`). Counting them is what the native row does; the
    first line alone would read as `1 ---`, which says nothing.
    """
    lines = [line for line in text.splitlines() if line.strip()]

    if not lines:
        return None

    numbered = sum(1 for line in lines if re.match(r"^\s*\d+\t", line))

    if numbered * 2 >= len(lines):
        return f"Read {numbered} {'line' if numbered == 1 else 'lines'}"

    return None


def _unreadable_row() -> str:
    """What an MCP answer the run's own log damaged is drawn as.

    The msagent event log redacts tokens and numbers, so a JSON payload read from
    it stops being JSON. Printing the damaged blob under the call is noise that
    says nothing; one line says what happened, and the transcript -- when the
    pane has it -- carries the answer itself.
    """
    return "redacted by the run's event log"


def _mcp_answer(text: str) -> tuple[list[str], bool]:
    """An MCP answer as rows, and whether those rows may be cut on the row.

    The three shapes the native MCP row knows (`MCPTool/UI.tsx`): a small flat
    object becomes aligned `key: value` rows and is printed whole; a bigger JSON
    document is pretty-printed; anything else is text, wrapped. Only the last two
    are cut -- `tryFlattenJson` never is.

    Rows are the width a pane row holds, so a line the answer itself did not break
    is broken here: the native row wraps before it counts what does not fit, and a
    count of the rows it would take is the honest one.
    """
    flat = _flat_json_lines(text)

    if flat is not None:
        return flat, False

    body = text.strip()

    if body.startswith(("{", "[")):
        try:
            parsed = json.loads(body)
        except ValueError:
            return [], True

        pretty = json.dumps(parsed, ensure_ascii=False, indent=2)

        return _rows_of(pretty), True

    if body == "":
        return [], True

    return _rows_of(body), True


def _rows_of(text: str) -> list[str]:
    """A body as pane rows: one per line, and one per screenful of a long line."""
    rows: list[str] = []

    for line in text.splitlines():
        rows.extend(line[start : start + MCP_ROW_WIDTH] for start in range(0, max(len(line), 1), MCP_ROW_WIDTH))

    return rows


def _mcp_rows(text: str, show: int) -> list[str]:
    """The rows an MCP answer shows, cut the way `OutputLine` cuts them.

    `MAX_LINES_TO_SHOW` is three, and a fourth line that would be the only one
    left over is drawn instead of a count -- both are the native rule.
    """
    rows, cuttable = _mcp_answer(text)

    if not rows:
        return []

    if not cuttable or len(rows) <= show + 1:
        return rows

    return rows[:show] + [f"… +{len(rows) - show} lines"]


def _flat_json_lines(text: str) -> list[str] | None:
    """A small flat JSON object as the native MCP row draws it, or None.

    `tryFlattenJson` is the rule: an object of at most 12 keys whose values are
    scalars or a small nested object becomes one aligned `key: value` row each, so
    a fixture's `run_token`/`synthetic`/`total_latency_us` read as three facts
    instead of one wall of text.
    """
    body = text.strip()

    if not body.startswith("{") or len(body) > MAX_FLAT_CHARS:
        return None

    try:
        parsed = json.loads(body)
    except ValueError:
        return None

    if not isinstance(parsed, dict) or not 0 < len(parsed) <= MAX_FLAT_KEYS:
        return None

    shown: list[tuple[str, str]] = []

    for name, value in parsed.items():
        if isinstance(value, str):
            shown.append((name, value))
        elif value is None or isinstance(value, (int, float, bool)):
            shown.append((name, json.dumps(value, ensure_ascii=False)))
        elif isinstance(value, (dict, list)):
            compact = json.dumps(value, ensure_ascii=False)

            if len(compact) > MAX_FLAT_VALUE:
                return None

            shown.append((name, compact))
        else:
            return None

    width = max(len(name) for name, _ in shown)

    return [f"{name.ljust(width)}: {value}" for name, value in shown]


def _text_of_response(response: Any) -> str:
    """The text a tool answered with, whichever of the three shapes it came in."""
    if isinstance(response, str):
        return response

    if isinstance(response, list):
        return "\n".join(
            block.get("text")
            for block in response
            if isinstance(block, dict) and isinstance(block.get("text"), str)
        )

    if isinstance(response, dict):
        file = _dict(response.get("file"))
        data = _dict(response.get("data"))

        for candidate in (file.get("content"), response.get("stdout"), response.get("content"), data.get("text")):
            if isinstance(candidate, str) and candidate.strip():
                return candidate

    return ""


def tool_output(tool: str, response: Any, *, max_lines: int = 8, max_chars: int = 1200) -> str:
    """What the call returned, as the lines an opened row shows.

    The native transcript keeps a call's own body behind the row it answers; this
    is the same body, cut to what a pane can hold: a handful of lines, no key. An
    MCP body is shaped the way the native MCP row shapes it -- aligned `key: value`
    for a small flat object, indented JSON otherwise.
    """
    text = _text_of_response(response)

    if text.strip() == "":
        return ""

    if tool.startswith("mcp__"):
        # What opening an MCP call adds: the rows the row had to leave out, in the
        # same shape -- never the same text again, and never a second count.
        rows = _mcp_rows(text, MCP_BODY_LINES)

        if not rows:
            return ""

        return "\n".join(rows)[:max_chars]

    if tool in AGENT_TOOLS:
        # What opening a delegation adds: the report the subagent handed back,
        # out of the frame the transcript carried it in. A report is a few long
        # paragraphs, not a screenful of short lines -- the pane wraps a row
        # itself and counts the rows it takes, so the cut here is a budget of
        # lines and characters, not a width that hides the half a person opened
        # the row to read.
        _, report = agent_handback(text)

        if not report:
            return ""

        lines = [line for line in (clip(raw, 2000) for raw in report.splitlines()) if line != ""][:12]

        return "\n".join(lines)[:4000]

    # One call's body keeps its own lines: `clip` flattens to one line, which is
    # what a row needs and the opposite of what an opened body needs.
    lines = [line for line in (clip(raw, 200) for raw in text.splitlines()) if line != ""][:max_lines]

    return "\n".join(lines)[:max_chars]


def _blocks(content: Any) -> list[dict[str, Any]]:
    if isinstance(content, str):
        return [{"type": "text", "text": content}]

    if not isinstance(content, list):
        return []

    return [block for block in content if isinstance(block, dict)]


def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _thinking_event(
    block: dict[str, Any], record: dict[str, Any], *, invocation_id: str, agent_id: str | None, at: Any
) -> dict[str, Any] | None:
    """A thinking block as one pane row, or None when the block said nothing.

    The two streams carry the same block differently: a transcript names it
    (``{"type": "thinking", ...}``), the SDK trace leaves the type out
    (``{"thinking": ...}``). The words are what matters either way, and the
    duration is a transcript luxury the trace does not have.
    """
    if block.get("type") not in (None, "thinking"):
        return None

    words = block.get("thinking")

    if not isinstance(words, str):
        return None

    words = clip(words, MAX_TEXT)

    if not words:
        return None

    duration = record.get("thinkingDurationMs")

    return {
        "kind": "agent_thinking",
        "invocationId": invocation_id,
        "agentId": agent_id,
        "text": words,
        "durationMs": duration if isinstance(duration, (int, float)) and not isinstance(duration, bool) else None,
        "at": at,
    }
