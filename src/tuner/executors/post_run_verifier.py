"""One independent SDK conversation per tuning invocation, with per-item receipts."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
import uuid
from dataclasses import replace
from importlib.resources import files
from pathlib import Path

from tuner.executors.base import artifact, blocked, failed, succeeded
from tuner.state.artifacts import atomic_write_json

KIND = "domain.post_run_verifier"
PROTOCOL = "aisbench-post-run/v1"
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
    return {"config": str(path), "role": entry.sdk_role, "protocol": PROTOCOL, **values,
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


def _execute_legacy(context, deps):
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


async def _run_aisbench(workspace, root, book, invocation, session, identity, timeout, request, envelope):
    from domain_agents.common.agent_sdk.config import AgentConfig
    from domain_agents.common.agent_sdk.models import AgentCall
    from domain_agents.common.agent_sdk.sdk import AgentSDK
    from tuner.executors.domain import ENV_REAP_MARK

    config = Path(str(files("domain_agents.kernel") / "agent-sdk.yaml"))
    evaluator = AgentConfig.load(config).resolve_role("aisbench-agent").bind()
    # Use the same backend as the tuning role, without implicitly enabling its tools.
    backend = AgentConfig.load(Path(book["config"])).resolve_role(book["role"]).backend
    backend = replace(backend, env={**backend.env, ENV_REAP_MARK: _reap_mark(book)})
    # The AISBench role runs as this verifier turn, not as a new native session.
    # Its endpoint and files come from the frozen order; the model cannot change them.
    pkg = files("domain_agents.aisbench")
    runtime = Path(request["nodes"]["control"]["allowed_root"]) / request["task"]["id"]
    delivery = Path(request["deliverables"]["local_dir"]) / request["task"]["id"]
    # The runtime has its own durable identity and must survive a verifier restart.
    # Unset the SDK reap mark only for the native runtime startup command.
    locality = ("Use local transport (self=true) and the eval-only tester workaround."
                if request["evaluation"]["tester"].get("container") else "Use the configured SSH target.")
    call = AgentCall(role_id="post_run_verifier", backend=backend,
                     system_prompt=evaluator.system_prompt, skills=evaluator.skills,
                     mcp_servers=evaluator.mcp_servers, tool_policy=evaluator.tool_policy,
                     tool_registry=evaluator.tool_registry, subagents={}, run_id=book["run_id"],
                     invocation_id=invocation, workspace=workspace, run_dir=root,
                     approval_policy="approve", timeout_sec=timeout, resume=session,
                     new_session_id=None if session else identity,
                     prompt=f"AISBench package root: {pkg}. Read frozen envelope {envelope}. "
                            f"Runtime task root: {runtime}. Delivery directory: {delivery}. {locality} "
                            "Execute exactly one eval_only case against the already deployed candidate. "
                            "If this task exists, recover its original operation, cursor and nonce. "
                            "Never submit a duplicate operation. Do not start or stop the candidate service. "
                            f"Run the start-task CLI with env -u {ENV_REAP_MARK} so its owned runtime "
                            "can be reconciled independently after interruption.")
    async with AgentSDK() as sdk:
        return await sdk.run(call)


def _execution_result(root, marker, metrics):
    refs = [marker.relative_to(root).as_posix(), *metrics.get("evidence_refs", [])]
    artifacts = [artifact(ref, "post_run_evidence") for ref in refs]
    if metrics["status"] in {"succeeded", "skipped_no_candidate"}:
        return succeeded(metrics=metrics, artifacts=artifacts)
    result = failed(metrics.get("detail", metrics["status"]), f"verification_{metrics['status']}", metrics=metrics)
    result.artifacts = artifacts
    return result


def _cleanup_pending(workspace, exc):
    atomic_write_json(workspace / "cleanup-pending.json", {"detail": str(exc)})
    result = blocked(f"Verification cleanup is unconfirmed: {exc}")
    result.metrics["human_required"] = "post_run_verifier_cleanup_pending"
    return result


def _item_deadline(workspace, item, book, settings, run_deadline, now):
    from tuner.executors.post_run_aisbench import CLEANUP_RESERVE, REPORT_ALLOWANCE

    path = workspace / f"{item}.deadline.json"
    saved = read(path)
    if saved is None:
        following = book["enabled"][book["enabled"].index(item) + 1:]
        available = run_deadline - now - (CLEANUP_RESERVE + REPORT_ALLOWANCE) * (1 + len(following))
        # Leave a share for the next enabled test under a tight run budget.
        share = available * settings[item] / sum(settings[i] for i in [item, *following])
        saved = min(now + settings[item], now + share)
        atomic_write_json(path, saved)
    return min(saved, run_deadline - CLEANUP_RESERVE - REPORT_ALLOWANCE)


def _measure(root, workspace, book, item, resolved, manager, state, deadline, identity):
    from tuner.executors import post_run_aisbench as ais

    request, envelope, report_path = ais.prepare(root, workspace, book, item, resolved, state, deadline)
    report = read(report_path)
    if report is None or (report.get("status") or {}).get("cleanup") == "UNKNOWN":
        runtime = ais.runtime_path(root, request)
        recovering = (runtime / ".runtime" / "launch-receipt.json").is_file()
        if not recovering and deadline <= time.time():
            raise TimeoutError("Verification budget exhausted before AISBench launch")
        sdk_deadline = min(deadline + ais.REPORT_ALLOWANCE,
                           state.get("deadline_epoch", float("inf")) - ais.CLEANUP_RESERVE)
        if sdk_deadline <= time.time():
            raise TimeoutError("Verification item budget exhausted")
        calls_path = workspace / "calls.json"
        calls = read(calls_path) or []
        session = next((s for call in reversed(calls) if (s := _session(root, call))), None)
        if session is None and calls and _native_session_exists(identity, workspace):
            session = identity
        invocation = f"post-run:{book['invocation_id']}:{item}:{len(calls)}"
        atomic_write_json(calls_path, [*calls, invocation])
        # Native limit is frozen in top_input. The SDK deadline is independently
        # enforced and cannot be renewed by recovering the old task.
        result = asyncio.run(_run_aisbench(workspace, root, book, invocation, session, identity,
                                         max(0.01, sdk_deadline - time.time()), request, envelope))
        if result.status == "timed_out" and read(report_path) is None:
            raise TimeoutError("AISBench verification timed out")
    metrics = ais.collect(root, request, report_path)
    observed = manager.status(health=True)
    if observed.get("session_id") != state["session_id"] or observed.get("state") != "ready":
        raise ValueError("Candidate deployment changed or became unhealthy during verification")
    return metrics


def _marked_processes(book):
    from tuner.executors.domain import ENV_REAP_MARK, _pid_alive, _proc_environ, _reap_candidate_pids

    mark = _reap_mark(book)
    return [pid for pid in _reap_candidate_pids()
            if (_proc_environ(pid) or {}).get(ENV_REAP_MARK) == mark and _pid_alive(pid)]


def _reap_verifier(workspace, book):
    from tuner.executors.domain import reap_by_mark

    if (workspace / "calls.json").exists():
        # Do this only after the native runtime's durable cleanup is confirmed.
        reap_by_mark(_reap_mark(book))
        if _marked_processes(book):
            raise ValueError("A previous verifier process is still alive")


def _finish_item(workspace, root, book, item, manager, metrics):
    from tuner.executors import post_run_aisbench as ais

    mode = "acc" if item == "accuracy" else "perf"
    request = read(workspace / mode / "top_input.json")
    if request is not None:
        ais.cleanup(root, request)
        metrics["aisbench_cleanup"] = "verified"
        evidence = [workspace / mode / name for name in ("top_input.json", "aisbench-task.json")]
        runtime = ais.runtime_path(root, request)
        evidence.extend([runtime / "task.jsonl", workspace / request["task"]["id"] / "aisbench-report.json"])
        existing = metrics.get("evidence_refs", [])
        metrics["evidence_refs"] = list(dict.fromkeys([
            *existing, *(p.relative_to(root).as_posix() for p in evidence if p.is_file()),
        ]))
    _reap_verifier(workspace, book)
    if item == book["enabled"][-1]:
        state = manager.stop()
        if state["state"] != "stopped":
            raise ValueError("Candidate service has not stopped")
        metrics["deployment_cleanup"] = "verified"
    (workspace / "cleanup-pending.json").unlink(missing_ok=True)


def _probe_candidate(manager, plan):
    from tuner.executors.domain import busy_cards_from_smi

    report = manager.probe(plan)
    for node in report["deployment"]["nodes"]:
        observed = report["nodes"][node["id"]]
        unavailable = [port for port in node["ports"] if observed["ports"].get(str(port)) is not True]
        if unavailable:
            raise ValueError(f"Verification ports are unavailable on {node['id']}: {unavailable}")
        busy = busy_cards_from_smi(observed["npu_smi"], node["runtime_device_ids"])
        if any(value is True for value in busy.values()):
            raise ValueError(f"Verification devices are busy on {node['id']}: {busy}")


def _execute_real(context, deps):
    from domain_agents.common.model_service.manager import DeploymentManager
    from tuner.executors import post_run_aisbench as ais
    from tuner.executors.post_run_target import document, load

    book, item = context.task.params["book"], context.task.params["item"]
    root = deps.run_dir.resolve()
    workspace = root / "post-run-verification" / hashlib.sha256(book["invocation_id"].encode()).hexdigest()[:24]
    workspace.mkdir(parents=True, exist_ok=True)
    brief = workspace / "brief.json"
    if brief.exists() and read(brief) != book:
        return _cleanup_pending(workspace, ValueError("Verification task book differs from its original invocation"))
    if not brief.exists():
        atomic_write_json(brief, book)
    identity_path = workspace / "session-id.json"
    identity = read(identity_path)
    if identity is None:
        identity = str(uuid.uuid4())
        atomic_write_json(identity_path, identity)
    marker = workspace / f"{item}.json"
    manager = DeploymentManager(workspace / "deployment")
    metrics = read(marker)
    if metrics is None and _marked_processes(book):
        # The previous SDK may still be writing to the original runtime. Never
        # launch a competing writer or kill its clients before reconciliation.
        return _cleanup_pending(workspace, ValueError("Previous SDK invocation is still alive"))
    if metrics is None:
        started = time.monotonic()
        metrics = {"protocol": PROTOCOL, "invocation_id": book["invocation_id"],
                   "slot": book.get("slot"), "test": item, "session_id": identity}
        if not book.get("target"):
            if book.get("target_error"):
                metrics.update(status="failed", detail=book["target_error"])
            else:
                metrics.update(status="skipped_no_candidate", detail="No accepted delivery to verify")
        else:
            try:
                now = time.time()
                remaining = context.extra.get("post_run_seconds", float("inf"))
                recipe = document(root, book["target"]["recipe"])
                settings = ais.limits(recipe["aisbench_args"])
                horizon = (sum(settings[i] for i in book["enabled"]) + ais.SETUP_ALLOWANCE
                           + len(book["enabled"]) * (ais.CLEANUP_RESERVE + ais.REPORT_ALLOWANCE))
                schedule = workspace / "deadline.json"
                hard = read(schedule)
                if hard is None:
                    hard = now + min(remaining, horizon)
                    atomic_write_json(schedule, hard)
                hard = min(hard, now + remaining)
                mode = "acc" if item == "accuracy" else "perf"
                frozen = workspace / mode / "top_input.json"
                if hard - now <= ais.CLEANUP_RESERVE + ais.REPORT_ALLOWANCE and not frozen.exists():
                    raise TimeoutError("No verification time remains after reserving cleanup")
                resolved, grant, candidate, fingerprint, payloads = load(root, workspace, book["target"], horizon)
                manager.payloads = payloads
                metrics.update(candidate_id=candidate, candidate_sha256=fingerprint)
                old = manager.read()
                if frozen.exists():
                    if not old:
                        raise ValueError("Interrupted evaluation is missing its candidate deployment receipt")
                    # The old operation cannot move to a newly started service.
                    state = manager.status(health=True)
                    if state["state"] != "ready":
                        raise ValueError("Interrupted evaluation no longer has its original candidate service")
                else:
                    if old and old["state"] not in {"ready", "stopped"}:
                        manager.stop()  # Recover an interrupted start before a fresh service can own the grant.
                    if not old or old["state"] != "ready":
                        _probe_candidate(manager, resolved["deployment"])
                    state = manager.start(resolved["deployment"], grant=grant,
                                          deadline_epoch=hard)
                metrics["service_session"] = state["session_id"]
                deadline = _item_deadline(workspace, item, book, settings, hard, time.time())
                metrics.update(_measure(root, workspace, book, item, resolved, manager, state, deadline, identity))
            except Exception as exc:
                metrics.update(status="timeout" if isinstance(exc, TimeoutError) else "failed", detail=str(exc))
        metrics["elapsed_sec"] = round(time.monotonic() - started, 2)
        atomic_write_json(marker, metrics)  # Persist the outcome before any cleanup side effect.
    try:
        _finish_item(workspace, root, book, item, manager, metrics)
    except Exception as exc:
        return _cleanup_pending(workspace, exc)
    metrics["cleanup_confirmed"] = True
    atomic_write_json(marker, metrics)
    return _execution_result(root, marker, metrics)


def execute(context, deps):
    if context.task.params["book"].get("protocol") == PROTOCOL:
        try:
            return _execute_real(context, deps)
        except Exception as exc:
            # An unreadable receipt or failure to persist a terminal result
            # must never be interpreted by the dispatcher as a clean handoff.
            result = blocked(f"Verification state cannot be reconciled: {exc}")
            result.metrics["human_required"] = "post_run_verifier_cleanup_pending"
            return result
    return _execute_legacy(context, deps)


def register(registry, deps):
    registry.register(KIND, lambda context: execute(context, deps))
