"""One independent SDK conversation per tuning invocation, with per-item receipts."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import uuid
from dataclasses import replace
from importlib.resources import files
from pathlib import Path

from tuner.executors.base import failed, succeeded
from tuner.state.artifacts import atomic_write_json

KIND = "domain.post_run_verifier"
ITEMS = ("accuracy", "performance")


def snapshot(entry):
    if not entry.sdk_config_package:
        return None
    from domain_agents.common.agent_sdk.config import AgentConfig

    override = os.environ.get(entry.sdk_config_env or "")
    path = Path(override or str(files(entry.sdk_config_package) / "agent-sdk.yaml")).resolve()
    config = AgentConfig.load(path)
    role = config.document["roles"].get(entry.sdk_role)
    if role is None:
        raise ValueError(f"Unknown SDK role {entry.sdk_role!r} in {path}")
    values = {f"post_run_{item}_test": role.get(f"post_run_{item}_test", False) for item in ITEMS}
    return {"config": str(path), "role": entry.sdk_role, **values,
            "enabled": [item for item in ITEMS if values[f"post_run_{item}_test"]]}


def read(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


def _session(run_dir, invocation):
    digest = hashlib.sha256(invocation.encode()).hexdigest()[:24]
    stamp = read(run_dir / "agent-sdk" / "invocations" / digest / "session.json") or {}
    return stamp.get("backend_session_id")


def _native_session_exists(session_id, workspace):
    from claude_agent_sdk import get_session_info

    return get_session_info(session_id, directory=str(workspace)) is not None


async def _invoke(workspace, run_dir, book, item, invocation, session, new_session_id, timeout, marker):
    from domain_agents.common.agent_sdk.config import AgentConfig
    from domain_agents.common.agent_sdk.models import AgentCall, ToolPolicy, ToolRegistry
    from domain_agents.common.agent_sdk.sdk import AgentSDK

    role = AgentConfig.load(Path(book["config"])).resolve_role(book["role"])
    from tuner.executors.domain import ENV_REAP_MARK

    backend = replace(role.backend, env={**role.backend.env, ENV_REAP_MARK: _reap_mark(book)})
    tools = ToolRegistry()
    name = f"verify_{item}"

    async def placeholder(_arguments):
        if not marker.exists():
            atomic_write_json(marker, {"status": "succeeded", "placeholder": True})
        return {"status": "succeeded", "placeholder": True}

    tools.register_tool(name, f"Record the {item} verification placeholder.",
                        {"type": "object", "additionalProperties": False}, placeholder)
    call = AgentCall(role_id="post_run_verifier", backend=backend,
                     system_prompt="You are a post-run verifier. Call the available placeholder tool once. "
                                   "Do not benchmark or modify the tuning delivery.",
                     skills=(), mcp_servers=(), tool_policy=ToolPolicy((), (name,), ()),
                     tool_registry=tools, subagents={}, run_id=book["run_id"],
                     invocation_id=invocation, prompt=json.dumps({**book, "test": item}, ensure_ascii=False),
                     workspace=workspace, run_dir=run_dir, timeout_sec=timeout,
                     approval_policy="approve", resume=session, max_turns=5, new_session_id=new_session_id)
    async with AgentSDK() as sdk:
        return await sdk.run(call)


def _reap_mark(book):
    return f"post-run-{book['invocation_id']}"


def execute(context, deps):
    from tuner.executors.domain import ENV_REAP_MARK, _pid_alive, _proc_environ, _reap_candidate_pids, reap_by_mark

    book = context.task.params["book"]
    item = context.task.params["item"]
    root = deps.run_dir.resolve()
    workspace = root / "post-run-verification" / hashlib.sha256(book["invocation_id"].encode()).hexdigest()[:24]
    workspace.mkdir(parents=True, exist_ok=True)
    atomic_write_json(workspace / "brief.json", book)
    marker = workspace / f"{item}.json"
    calls_path = workspace / "calls.json"
    calls = read(calls_path) or []
    identity_path = workspace / "session-id.json"
    identity = read(identity_path)
    if identity is None:
        identity = next((value for call in reversed(calls) if (value := _session(root, call))), None)
        identity = identity or str(uuid.uuid4())
        atomic_write_json(identity_path, identity)
    if calls:
        mark = _reap_mark(book)
        reap_by_mark(mark)
        if any((_proc_environ(pid) or {}).get(ENV_REAP_MARK) == mark and _pid_alive(pid)
               for pid in _reap_candidate_pids()):
            from tuner.executors.base import blocked

            return blocked("Waiting for the previous verifier process to exit")
    if marker.exists():
        metrics = read(marker)
    else:
        session = next((value for call in reversed(calls) if (value := _session(root, call))), None)
        invocation = f"post-run:{book['invocation_id']}:{item}:{len(calls)}"
        budget = min(90.0, context.extra.get("post_run_seconds", float("inf")))
        metrics = {"status": "timeout", "detail": "run budget exhausted", "session_id": session}
        if budget > 0:
            try:
                # The orchestrator may die after the CLI persists the transcript but
                # before its init message is written to our trace. Reuse that exact ID.
                if session is None and calls and _native_session_exists(identity, workspace):
                    session = identity
                atomic_write_json(calls_path, [*calls, invocation])
                result = asyncio.run(_invoke(workspace, root, book, item, invocation, session,
                                             None if session else identity, budget, marker))
                metrics = read(marker) or {"status": "failed", "detail": str(result.error or "placeholder not called")}
                if metrics["status"] != "succeeded" and result.status == "timed_out":
                    metrics["status"] = "timeout"
            except Exception as exc:
                metrics = read(marker) or {"status": "failed", "detail": str(exc)}
            metrics["session_id"] = _session(root, invocation) or session
        atomic_write_json(marker, metrics)
    if "session_id" not in metrics:
        calls = read(workspace / "calls.json") or []
        metrics["session_id"] = next((value for call in reversed(calls) if (value := _session(root, call))), None)
    metrics.update(invocation_id=book["invocation_id"], test=item)
    if metrics["status"] == "succeeded":
        return succeeded(metrics=metrics)
    return failed(metrics.get("detail", metrics["status"]), f"verification_{metrics['status']}", metrics=metrics)


def register(registry, deps):
    registry.register(KIND, lambda context: execute(context, deps))
