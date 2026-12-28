"""Run each post-run verification item in an independent SDK conversation."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import time
from dataclasses import replace
from importlib.resources import files
from pathlib import Path

from tuner.executors.base import artifact, failed, run_coroutine, succeeded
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
        return json.loads(path.read_bytes())
    except FileNotFoundError:
        return None


async def _invoke(workspace, run_dir, book, item, invocation, timeout, marker):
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
                     approval_policy="approve", max_turns=5)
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
    if calls:
        mark = _reap_mark(book)
        reap_by_mark(mark)
        if any((_proc_environ(pid) or {}).get(ENV_REAP_MARK) == mark and _pid_alive(pid)
               for pid in _reap_candidate_pids()):
            return _cleanup_pending(workspace, RuntimeError("Previous verifier process is still active"))
    if marker.exists():
        metrics = read(marker)
    else:
        prefix = f"post-run:{book['invocation_id']}:{item}:"
        invocation = f"{prefix}{len(calls)}"
        budget = min(90.0, context.extra.get("post_run_seconds", float("inf")))
        metrics = {"status": "timeout", "detail": "run budget exhausted"}
        if any(call.startswith(prefix) for call in calls):
            metrics = {"status": "failed", "detail": "Previous verifier invocation ended without a result"}
        elif budget > 0:
            try:
                atomic_write_json(calls_path, [*calls, invocation])
                result = run_coroutine(_invoke(workspace, root, book, item, invocation, budget, marker))
                metrics = read(marker) or {"status": "failed", "detail": str(result.error or "placeholder not called")}
                if metrics["status"] != "succeeded" and result.status == "timed_out":
                    metrics["status"] = "timeout"
            except Exception as exc:
                metrics = read(marker) or {"status": "failed", "detail": str(exc)}
        atomic_write_json(marker, metrics)
    metrics.update(invocation_id=book["invocation_id"], test=item)
    if metrics["status"] == "succeeded":
        return succeeded(metrics=metrics)
    return failed(metrics.get("detail", metrics["status"]), f"verification_{metrics['status']}", metrics=metrics)


async def _run_aisbench(workspace, root, book, invocation, timeout, top, config_path, prepared):
    from domain_agents.common.agent_sdk.config import AgentConfig
    from domain_agents.common.agent_sdk.models import AgentCall
    from domain_agents.common.agent_sdk.sdk import AgentSDK
    from tuner.executors.domain import ENV_REAP_MARK

    config = Path(str(files("domain_agents.kernel") / "agent-sdk.yaml"))
    evaluator = AgentConfig.load(config).resolve_role("aisbench-agent").bind()
    # Use the same backend as the tuning role, without implicitly enabling its tools.
    backend = AgentConfig.load(Path(book["config"])).resolve_role(book["role"]).backend
    backend = replace(backend, env={**backend.env, ENV_REAP_MARK: _reap_mark(book)})
    # Its endpoint and files come from the frozen order; the model cannot change them.
    pkg = files("domain_agents.aisbench")
    call = AgentCall(role_id="post_run_verifier", backend=backend,
                     system_prompt=evaluator.system_prompt, skills=evaluator.skills,
                     mcp_servers=evaluator.mcp_servers, tool_policy=evaluator.tool_policy,
                     tool_registry=evaluator.tool_registry, subagents={}, run_id=book["run_id"],
                     invocation_id=invocation, workspace=workspace, run_dir=root,
                     approval_policy="approve", timeout_sec=timeout,
                     prompt=f"AISBench package root: {pkg}. Follow AGENTS.md and the router. "
                            f"Use frozen top_input {top} and control config {config_path}. "
                            f"Run prepare-inputs using {prepared} as written, then review, freeze, publish and "
                            "execute its one eval_only case. Keep the task ID, paths, service and load unchanged. "
                            "Use the already installed CLI; do not install or upgrade during this run. "
                            "Do not repeat an accepted operation or deploy, restart, release or reset the candidate. "
                            f"Run start-task with env -u {ENV_REAP_MARK} so Tuner can reconcile this evaluation runtime. "
                            "Save the evaluation stage summary with native status, identity, node_root, artifact_ref "
                            "and native sha256, then read task-summary. Leave the evaluation runtime for Tuner to "
                            "cancel and stop; do not release the candidate.")
    async with AgentSDK() as sdk:
        return await sdk.run(call)


def _execution_result(root, marker, metrics):
    refs = [marker.relative_to(root).as_posix(), *_evidence_refs(metrics)]
    artifacts = [artifact(ref, "post_run_evidence") for ref in refs]
    if metrics["status"] in {"succeeded", "skipped_no_candidate"}:
        return succeeded(metrics=metrics, artifacts=artifacts)
    result = failed(metrics.get("detail", metrics["status"]), f"verification_{metrics['status']}", metrics=metrics)
    result.artifacts = artifacts
    return result


def _cleanup_pending(workspace, exc, metrics=None):
    detail = f"复测清理未确认，保留现场并继续：{exc}"
    logging.getLogger(__name__).warning("%s", detail)
    try:
        atomic_write_json(workspace / "cleanup-pending.json", {"detail": str(exc)})
    except OSError as error:
        logging.getLogger(__name__).warning("复测清理记录写入失败：%s", error)
    if metrics is None:
        return failed(detail, "verification_cleanup", metrics={"cleanup_confirmed": False})
    metrics["cleanup_confirmed"] = False
    warnings = metrics.get("warnings")
    if not isinstance(warnings, list):
        warnings = [warnings] if isinstance(warnings, str) else []
    metrics["warnings"] = [*warnings, detail]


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


def _measure(root, workspace, book, item, resolved, state, deadline):
    from tuner.executors import post_run_aisbench as ais

    request, top, config, prepared = ais.prepare(root, workspace, book, item, resolved, state, deadline)
    calls_path = workspace / "calls.json"
    calls = read(calls_path) or []
    prefix = f"post-run:{book['invocation_id']}:{item}:"
    if any(call.startswith(prefix) for call in calls):
        # The original task is authoritative; an interrupted SDK is never relaunched.
        return ais.collect(root, request, config)
    if ais.runtime_path(root, request).exists():
        raise ValueError("Verification already has a native runtime; reconcile the original task")
    if deadline <= time.time():
        raise TimeoutError("Verification budget exhausted before AISBench launch")
    sdk_deadline = min(deadline + ais.REPORT_ALLOWANCE,
                       state.get("deadline_epoch", float("inf")) - ais.CLEANUP_RESERVE)
    if sdk_deadline <= time.time():
        raise TimeoutError("Verification item budget exhausted")
    invocation = f"{prefix}{len(calls)}"
    atomic_write_json(calls_path, [*calls, invocation])
    result = run_coroutine(_run_aisbench(workspace, root, book, invocation,
                                       max(0.01, sdk_deadline - time.time()), top, config, prepared))
    try:
        return ais.collect(root, request, config)
    except (OSError, ValueError, KeyError) as exc:
        if result.status == "timed_out":
            raise TimeoutError("AISBench verification timed out") from exc
        raise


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


def _evidence_refs(metrics):
    refs = metrics.get("evidence_refs", [])
    if isinstance(refs, str):
        refs = [refs]
    if not isinstance(refs, list) or not all(isinstance(ref, str) for ref in refs):
        logging.getLogger(__name__).warning("复测附件列表格式异常，保留实测结果和可读引用")
        return [ref for ref in refs if isinstance(ref, str)] if isinstance(refs, list) else []
    return refs


def _finish_item(workspace, root, book, item, metrics):
    from tuner.executors import post_run_aisbench as ais

    mode = "acc" if item == "accuracy" else "perf"
    request = read(workspace / mode / "top_input.json")
    if request is not None:
        ais.cleanup(root, request)
        metrics["aisbench_cleanup"] = "verified"
        evidence = [workspace / mode / name for name in ("top_input.json", "prepare-inputs.json")]
        runtime = ais.runtime_path(root, request)
        delivery = workspace / request["task"]["id"]
        evidence.extend([runtime / "task.jsonl", delivery / "control.json", delivery / "measurement-task-summary.json"])
        existing = _evidence_refs(metrics)
        metrics["evidence_refs"] = list(dict.fromkeys([
            *existing, *(p.relative_to(root).as_posix() for p in evidence if p.is_file()),
        ]))
    _reap_verifier(workspace, book)


def _execute_real(context, deps):
    from tuner.executors.post_run_deployment import CandidateDeployment
    from tuner.executors import post_run_aisbench as ais
    from tuner.executors.post_run_target import document, load

    book, item = context.task.params["book"], context.task.params["item"]
    root = deps.run_dir.resolve()
    workspace = root / "post-run-verification" / hashlib.sha256(book["invocation_id"].encode()).hexdigest()[:24]
    workspace.mkdir(parents=True, exist_ok=True)
    brief = workspace / "brief.json"
    if brief.exists():
        previous = read(brief)
        # Recovery binds to the frozen executable target. Display-only copies
        # can change after a collect retry without changing the deployment.
        if previous != book:
            diagnostic = {"delivery_refs"}
            if (not isinstance(previous, dict)
                    or {k: v for k, v in previous.items() if k not in diagnostic}
                    != {k: v for k, v in book.items() if k not in diagnostic}):
                return _cleanup_pending(workspace, ValueError("Verification task book differs from its original invocation"))
            logging.getLogger(__name__).warning("复测摘要变化，沿用原任务和测量结果")
    if not brief.exists():
        atomic_write_json(brief, book)
    marker = workspace / f"{item}.json"
    deployment = CandidateDeployment(root, workspace, book)
    if (workspace / "deployment/service.json").is_file():
        return _cleanup_pending(workspace, ValueError("Existing verification uses the previous deployment backend"))
    metrics = read(marker)
    if metrics is None and _marked_processes(book):
        # The previous SDK may still be writing to the original runtime. Never
        # launch a competing writer or kill its clients before reconciliation.
        return _cleanup_pending(workspace, ValueError("Previous SDK invocation is still alive"))
    if metrics is None:
        started = time.monotonic()
        metrics = {"protocol": PROTOCOL, "invocation_id": book["invocation_id"],
                   "slot": book.get("slot"), "test": item}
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
                settings = ais.limits(recipe.get("aisbench_args"))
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
                resolved, _, candidate, fingerprint, payloads = load(root, workspace, book["target"], horizon)
                metrics.update(candidate_id=candidate, candidate_sha256=fingerprint)
                connector = None
                if resolved["deployment"]["mechanism"] == "pd_disaggregated":
                    from domain_agents.optix.settings import baseline_connector

                    connector = baseline_connector(recipe["deployment"])
                state = deployment.ready(resolved, payloads, connector, deadline_epoch=hard, existing=frozen.exists())
                metrics["service_session"] = state["session_id"]
                deadline = _item_deadline(workspace, item, book, settings, hard, time.time())
                metrics.update(_measure(root, workspace, book, item, resolved, state, deadline))
            except Exception as exc:
                metrics.update(status="timeout" if isinstance(exc, TimeoutError) else "failed", detail=str(exc))
        metrics["elapsed_sec"] = round(time.monotonic() - started, 2)
        atomic_write_json(marker, metrics)  # Persist the outcome before any cleanup side effect.
    metrics["cleanup_confirmed"] = True
    try:
        _finish_item(workspace, root, book, item, metrics)
    except Exception as exc:
        _cleanup_pending(workspace, exc, metrics)
    if item == book["enabled"][-1]:
        # 客户端清理和自建部署停服互相独立，任何一项失败都保留实测。
        try:
            deployment.stop()
            metrics["deployment_cleanup"] = "verified"
        except Exception as exc:
            _cleanup_pending(workspace, exc, metrics)
    if metrics["cleanup_confirmed"]:
        try:
            (workspace / "cleanup-pending.json").unlink(missing_ok=True)
        except OSError as exc:
            logging.getLogger(__name__).warning("清理提示文件未能移除：%s", exc)
    atomic_write_json(marker, metrics)
    return _execution_result(root, marker, metrics)


def execute(context, deps):
    if context.task.params["book"].get("protocol") == PROTOCOL:
        try:
            return _execute_real(context, deps)
        except Exception as exc:
            return failed(f"复测状态无法恢复：{exc}", "verification_failed")
    return _execute_legacy(context, deps)


def register(registry, deps):
    registry.register(KIND, lambda context: execute(context, deps))
