"""Prepare, validate and recover the verifier's real AISBench work orders."""
from __future__ import annotations

import hashlib
import logging
import math
import time
from pathlib import Path

from domain_agents.common.model_service.plan import fingerprint
from tuner.executors import aisbench_baseline as ais, aisbench_baseline_result
from tuner.domains.bench_spec import read_perf
from tuner.resources.aisbench_release import _cli
from tuner.state.artifacts import atomic_write_json

TASK_LEDGER_LIMIT = 90000  # Dispatcher backstop; evaluation uses the frozen item deadline.
DEFAULT_LIMITS = {"accuracy": 7200, "performance": 1800}
CLEANUP_RESERVE = 120
SETUP_ALLOWANCE = 900
REPORT_ALLOWANCE = 90


def limits(settings):
    values = dict(DEFAULT_LIMITS)
    for item in values:
        key = f"post_run_{item}_timeout_seconds"
        if isinstance(settings, dict) and key in settings:
            value = settings[key]
            if isinstance(value, str):
                try:
                    value = int(value)
                except ValueError:
                    pass
            if type(value) is not int or not 1 <= value <= 86400:
                logging.getLogger(__name__).warning("aisbench.%s 不可用，沿用默认值 %s 秒", key, values[item])
                continue
            values[item] = value
    return values


def prepare(root, workspace, book, item, resolved, state, deadline):
    mode = "acc" if item == "accuracy" else "perf"
    folder = workspace / mode
    folder.mkdir(exist_ok=True)
    top = folder / "top_input.json"
    if (folder / "aisbench-task.json").exists():
        raise ValueError("This verification used the previous AISBench contract; do not resume it on this version")
    frozen = ais.read(top)
    if frozen is not None:
        receipt = ais.read(folder / "service.json") or {}
        if receipt.get("session_id") != state["session_id"]:
            raise ValueError("Interrupted AISBench task belongs to a different candidate service")
        if receipt.get("request_sha256") != fingerprint(frozen):
            raise ValueError("Frozen verification request changed")
        request = frozen
    else:
        target = book.get("target") or {}
        local = Path(target.get("brief") or "handoff_brief.json").with_name("bench_spec.json")
        source = root / local.parent if local.as_posix() in target.get("files", {}) else root
        spec = read_perf(source, resolved)
        acc = None
        if mode == "perf" and "verification_concurrency" in resolved:
            spec = {**spec, "concurrency": resolved["verification_concurrency"]}
        if mode == "acc":
            acc = {"concurrency": int(spec["concurrency"])}
            try:
                baseline = ais.read(root / ais.ACCURACY_PATH)
            except (OSError, ValueError, RecursionError) as exc:
                logging.getLogger(__name__).warning("复测无法读取精度摘要，沿用配方上限：%s", exc)
                baseline = None
            if isinstance(baseline, dict) and baseline.get("baseline_protocol") == ais.PROTOCOL:
                limit = baseline.get("max_out_len")
                if type(limit) is int and limit > 0:
                    acc["max_out_len"] = limit
                else:
                    logging.getLogger(__name__).warning("精度摘要缺少可用的 max_out_len，沿用配方上限")
        task_id = ("va" if mode == "acc" else "vp") + hashlib.sha256(book["invocation_id"].encode()).hexdigest()[:16]
        request = ais._request(root, mode, resolved, {"id": state["session_id"]}, task_id=task_id,
                               delivery=workspace, spec=spec, accuracy_load=acc,
                               timeout_seconds=max(1, math.floor(deadline - time.time())),
                               service_prefix="candidate")
        request["evaluation"]["service"] = {key: state["service"][key]
                                            for key in ("service_id", "endpoint", "model", "health_path")}
        ais._warn_dispatch(request)
        atomic_write_json(folder / "service.json", {"session_id": state["session_id"],
                                                     "request_sha256": fingerprint(request)})
        atomic_write_json(top, request)
    config = _control(root, request, create=True)
    evaluation = request["evaluation"]
    case = {**evaluation["params"], "case_id": "gpqa" if mode == "acc" else "perf",
            "dataset_id": "gpqa" if mode == "acc" else "synthetic"}
    if mode == "acc":
        case["mode"] = "acc"  # Omit num_prompts: preserve full GPQA.
    else:
        case["reset_cache"] = False
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2 import environments

    prepared = folder / "prepare-inputs.json"
    _freeze(prepared, {"stage": "eval", "destination": str(config.parent / "prepared"),
                       "task_id": request["task"]["id"], "service": evaluation["service"],
                       "cases": [case],
                       "tester": environments.tester_binding(request.get("envs"), evaluation["tester"])})
    return request, top, config, prepared


def _freeze(path, value):
    prior = ais.read(path)
    if prior is None:
        atomic_write_json(path, value)
    elif prior != value:
        raise ValueError(f"Frozen AISBench input changed: {path}")


def _control(root, request, *, create=False):
    task_id = request["task"]["id"]
    runtime = runtime_path(root, request)
    delivery = Path(request["deliverables"]["local_dir"]) / task_id
    config = delivery / "control.json"
    if config.resolve() != config or not delivery.is_relative_to(root) or delivery.is_relative_to(runtime.parent):
        raise ValueError("Verification AISBench delivery escaped its task directory")
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2 import environments

    control = request["task"].get("control_node", "control")
    node = request["nodes"][control]
    expected = {"tasks": {task_id: {"host": node["host"],
                                    "python": environments.node_python(request.get("envs"), control, control),
                                    "self": True,
                                    "root": str(runtime), "allowed_root": node["allowed_root"],
                                    "task_root": str(delivery)}}}
    if create:
        _freeze(config, expected)
    elif ais.read(config) != expected:
        raise ValueError("Verification AISBench control binding changed")
    return config


def runtime_path(root, request):
    work = request["nodes"][request["task"].get("control_node", "control")]["allowed_root"]
    path = Path(work) / request["task"]["id"]
    if path.resolve() != path or path.parent != root / "a":
        raise ValueError("Verification AISBench runtime escaped run directory")
    return path


def _events(runtime, task_id):
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.event_journal import Journal

    if not (runtime / "task.jsonl").is_file():
        raise ValueError("AISBench native task journal is missing")
    return Journal(runtime, task_id).events


def _recorded_cleanup(runtime, task_id):
    """Check the authoritative task journal, not model prose or a shell exit code."""
    events = _events(runtime, task_id)
    if not events:
        return False
    last = events[-1]
    return (last["type"] == "operation.cancelled" and last["status"] == "CANCELLED"
            and last["data"].get("cleanup_status") == "VERIFIED")


def cleanup(root, request):
    """Cancel only the original eval task and confirm its runtime stopped.

    Control and tester are bound to the orchestrator's filesystem by _request.
    A launch receipt without process identity is ambiguous; keep the handoff held.
    """
    runtime = runtime_path(root, request)
    control = runtime / ".runtime"
    task_id = request["task"]["id"]
    launch = ais.read(control / "launch-receipt.json")
    identity = ais.read(control / "launch-identity.json")
    process = ais.read(control / "process.json")
    if (launch is None and process is None and identity is None
            and not (runtime / "task.jsonl").exists() and not (runtime / "state.json").exists()):
        return
    if not process or not identity or identity.get("task_id") != task_id or identity.get("node_root") != str(runtime):
        raise ValueError("AISBench launch identity is unknown")
    config = _control(root, request)
    deadline = time.monotonic() + CLEANUP_RESERVE
    status = _cli(config, deadline, "get-status", "--task-ref", task_id)
    if status.get("task_id") != task_id:
        raise ValueError("AISBench cleanup status belongs to another task")
    if status.get("operation_id"):
        raise ValueError("AISBench operation is still active; wait for its native deadline and resume")
    if status.get("offline") is True:
        if status.get("runtime") != "STOPPED" or not _recorded_cleanup(runtime, task_id):
            raise ValueError("AISBench runtime disappeared without a verified cleanup receipt")
        return
    if status["task_state"] != "CANCELLED" and not _recorded_cleanup(runtime, task_id):
        cancel = config.parent / "cancel-evaluation.json"
        if not cancel.is_file():
            atomic_write_json(cancel, {"task_ref": task_id, "scope": "task", "wait_ms": 10000,
                                       "request_id": "post-run-cleanup", "expected_version": status["task_version"]})
        _cli(config, deadline, "cancel", "--request", str(cancel))
    if not _recorded_cleanup(runtime, task_id):
        raise ValueError("AISBench client cleanup has not been confirmed")
    stop = config.parent / "stop-evaluation-runtime.json"
    _freeze(stop, {"task_ref": task_id, "nonce": identity["nonce"]})
    reply = _cli(config, deadline, "stop-runtime", "--request", str(stop))
    if reply.get("runtime_stopped") is not True:
        raise ValueError("AISBench runtime exit has not been confirmed")


def collect(root, request, config):
    mode = request["task"]["eval_mode"]
    task_id = request["task"]["id"]
    evaluation = request["evaluation"]
    if config != _control(root, request):
        raise ValueError("Verification AISBench control path differs from the frozen task")
    runtime = runtime_path(root, request)
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2 import environments

    control_id = request["task"].get("control_node", "control")
    control = dict(request["nodes"][control_id])
    control["python"] = environments.node_python(request.get("envs"), control_id, control_id)
    doc, (metrics,), refs = aisbench_baseline_result.collect_cases(
        config, time.monotonic() + REPORT_ALLOWANCE, config.parent, runtime,
        control, mode, task_id, evaluation["service"], evaluation["params"],
        retain=False, case_ids=["gpqa" if mode == "acc" else "perf"], pending_cleanup=True,
    )
    # The operation comes from the same journal snapshot as the verified result.
    operation_id = metrics["aisbench_operation_id"]
    operations = doc["summary"].get("operations")
    if not isinstance(operations, list) or not any(
        isinstance(op, dict) and op.get("kind") == "eval" and op.get("operation_id") == operation_id
        for op in operations
    ):
        logging.getLogger(__name__).warning("复测摘要未列出已完成的评测，使用原生流水 %s", operation_id)
    summary = config.parent / "measurement-task-summary.json"
    atomic_write_json(summary, doc)
    metrics.update(status="succeeded", aisbench_task_id=task_id,
                   evidence_refs=[p.relative_to(root).as_posix() for p in dict.fromkeys([summary, *refs])])
    # Measurement is already verified. A broken historical baseline must not
    # turn it into a failed verification or trigger another benchmark.
    try:
        if mode == "acc":
            baseline = ais.read(root / ais.ACCURACY_PATH)
            original = ais.read(root / "baseline/aisbench/acc/top_input.json")
            if (baseline and baseline.get("baseline_protocol") == ais.PROTOCOL and original
                    and baseline.get("dataset") == metrics["dataset"] and baseline.get("max_out_len") == metrics["max_out_len"]
                    and original["evaluation"]["tester"]["datasets"] == evaluation["tester"]["datasets"]
                    and original["evaluation"]["params"].get("concurrency") == evaluation["params"].get("concurrency")):
                metrics["accuracy_delta_pp"] = metrics["accuracy_pct"] - baseline["accuracy_pct"]
        else:
            baseline = ais.read(root / ais.PERF_PATH)
            original = ais.read(root / "baseline/aisbench/perf/top_input.json")
            measured = evaluation["params"]
            if (baseline and baseline.get("baseline_protocol") == ais.PROTOCOL
                    and baseline.get("metric_stage") == metrics["metric_stage"] and original
                    and {k: v for k, v in original["evaluation"]["params"].items() if k != "timeout_seconds"}
                    == {k: v for k, v in measured.items() if k != "timeout_seconds"}):
                metrics["throughput_delta_pct"] = 100 * (metrics["throughput_median"] / baseline["throughput_median"] - 1)
    except (ValueError, KeyError, OSError, TypeError, AttributeError, ArithmeticError) as exc:
        metrics.setdefault("warnings", []).append(f"基线不可比，保留候选实测值：{exc}")
    return metrics
