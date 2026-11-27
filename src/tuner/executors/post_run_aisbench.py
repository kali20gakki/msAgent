"""Prepare, validate and recover the verifier's real AISBench work orders."""
from __future__ import annotations

import hashlib
import math
import time

from domain_agents.common.model_service.plan import fingerprint
from tuner.executors import aisbench_baseline as ais
from tuner.executors.post_run_target import document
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
        if key in settings:
            value = settings[key]
            if type(value) is not int or not 1 <= value <= 86400:
                raise ValueError(f"aisbench.{key} must be an integer in 1..86400")
            values[item] = value
    return values


def prepare(root, workspace, book, item, resolved, state, deadline):
    mode = "acc" if item == "accuracy" else "perf"
    folder = workspace / mode
    folder.mkdir(exist_ok=True)
    top = folder / "top_input.json"
    frozen = ais.read(top)
    if frozen is not None:
        receipt = ais.read(folder / "service.json") or {}
        if receipt.get("session_id") != state["session_id"]:
            raise ValueError("Interrupted AISBench task belongs to a different candidate service")
        if receipt.get("request_sha256") != fingerprint(frozen):
            raise ValueError("Frozen verification request changed")
        request = frozen
    else:
        spec = document(root, "bench_spec.json")["perf"]
        acc = None
        if mode == "acc":
            baseline = ais.read(root / ais.ACCURACY_PATH)
            acc = {"concurrency": int(spec["concurrency"])}
            if baseline and baseline.get("baseline_protocol") == ais.PROTOCOL:
                acc["max_out_len"] = baseline["max_out_len"]
        task_id = ("va" if mode == "acc" else "vp") + hashlib.sha256(book["invocation_id"].encode()).hexdigest()[:16]
        request = ais._request(root, mode, resolved, {"id": state["session_id"]}, task_id=task_id,
                               delivery=workspace, spec=spec, accuracy_load=acc,
                               timeout_seconds=max(1, math.floor(deadline - time.time())),
                               service_prefix="candidate")
        request["evaluation"]["service"] = {key: state["service"][key]
                                            for key in ("service_id", "endpoint", "model", "health_path")}
        from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.top_input import validate

        checked = validate(request)
        if not checked["valid"]:
            raise ValueError(f"Invalid verification AISBench task: {checked['issues']}")
        atomic_write_json(folder / "service.json", {"session_id": state["session_id"],
                                                     "request_sha256": fingerprint(request)})
        atomic_write_json(top, request)
    delivery = workspace / request["task"]["id"]
    delivery.mkdir(exist_ok=True)
    report = delivery / "aisbench-report.json"
    envelope = folder / "aisbench-task.json"
    atomic_write_json(envelope, {"schema_version": 1, "purpose": f"Candidate post-run {mode}",
                                 "top_input": str(top), "output": {"report": str(report)}})
    return request, envelope, report


def runtime_path(root, request):
    work = request["nodes"]["control"]["allowed_root"]
    path = (root / work / request["task"]["id"]).resolve()
    if path.parent != root / "a":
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
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.launcher import process_identity
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.remote_client import relay
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.socket_validation import stop_installed

    runtime = runtime_path(root, request)
    control = runtime / ".runtime"
    task_id = request["task"]["id"]
    launch = ais.read(control / "launch-receipt.json")
    identity = ais.read(control / "launch-identity.json")
    process = ais.read(control / "process.json")
    if launch is None and process is None and identity is None:
        return
    if not process or not identity or identity["task_id"] != task_id or identity["task_root"] != str(runtime):
        raise ValueError("AISBench launch identity is unknown")
    try:
        live = process_identity(process["pid"]) == process
    except (FileNotFoundError, ProcessLookupError):
        live = False
    if live:
        packet = {"protocol_version": "1.0", "task_id": task_id}
        status = relay(runtime, {**packet, "kind": "get-status"})
        if status.get("status") == "ERROR":
            raise ValueError(f"AISBench cleanup status unavailable: {status.get('error')}")
        # The existing runtime marks cancellation during an active eval as
        # unverified. Let its bounded runner finish its own process cleanup;
        # resume queries the same task without submitting another eval.
        if status.get("operation_id"):
            raise ValueError("AISBench operation is still active; wait for its native deadline and resume")
        if status.get("task_state") != "CANCELLED" and not _recorded_cleanup(runtime, task_id):
            response = relay(runtime, {**packet, "kind": "cancel", "scope": "task", "wait_ms": 10000,
                                       "request_id": "post-run-cleanup", "expected_version": status["task_version"]})
            if response.get("status") == "ERROR":
                # A previously accepted cancel is asynchronous. Read its original conclusion below.
                if response.get("error", {}).get("code") not in {"REQUEST_CONFLICT", "INVALID_INPUT", "STALE_VERSION"}:
                    raise ValueError(f"AISBench cancel failed: {response.get('error')}")
        if not _recorded_cleanup(runtime, task_id):
            raise ValueError("AISBench client cleanup has not been confirmed")
        if not stop_installed(runtime, {"task_id": task_id, "nonce": identity["nonce"]}).get("runtime_stopped"):
            raise ValueError("AISBench runtime exit has not been confirmed")
    elif not _recorded_cleanup(runtime, task_id):
        raise ValueError("AISBench runtime disappeared without a verified cleanup receipt")


def collect(root, request, report_path):
    report = ais.read(report_path)
    mode = request["task"]["eval_mode"]
    task_id = request["task"]["id"]
    evaluation = request["evaluation"]
    roots = (report_path.parent.resolve(), runtime_path(root, request))
    metrics = ais._normalize(report, mode, task_id, roots, evaluation["service"], evaluation["params"])
    runtime = roots[1]
    events = _events(runtime, task_id)
    (submitted,) = [e for e in events if e["type"] == "command.accepted" and e["data"].get("kind") == "eval"]
    (completed,) = [e for e in events if e["type"] == "evaluation.completed"]
    boundary = completed["data"]
    case_id = report["perf"][0]["case_id"] if mode == "perf" else report["accuracy"]["case_id"]
    if (completed["operation_id"] != submitted["operation_id"] or boundary.get("case_id") != case_id
            or boundary.get("service_id") != evaluation["service"]["service_id"]):
        raise ValueError("Native evaluation journal does not match the frozen work order")
    native = ais._evidence(runtime, str(runtime / boundary["result_ref"]))
    refs = [ais._evidence(roots, ref) for ref in ais._report_refs(report, mode)]
    stage = refs[0] if mode == "perf" else next(p for p in refs if p.name == "stage-result.json")
    if mode == "acc" and ais.read(stage)["actual_load"].get("concurrency") != evaluation["params"]["concurrency"]:
        raise ValueError("Native GPQA concurrency differs from the frozen workload")
    native_sha = hashlib.sha256(native.read_bytes()).hexdigest()
    if native_sha != boundary["result_sha256"] or native_sha != hashlib.sha256(stage.read_bytes()).hexdigest():
        raise ValueError("Native evaluation report does not match its terminal journal receipt")
    evidence = [report_path, runtime / "task.jsonl", *refs]
    metrics.update(status="succeeded", aisbench_task_id=task_id, aisbench_operation_id=completed["operation_id"],
                   evidence_refs=[p.relative_to(root).as_posix() for p in dict.fromkeys(evidence)])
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
    return metrics
