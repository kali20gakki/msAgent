"""Collect the original service's performance and full GPQA evidence."""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
import shutil
import sys
import time
from hashlib import sha256
from importlib.resources import files
from pathlib import Path

from tuner.executors.base import ERROR_CONTRACT, artifact, failed, succeeded
from tuner.executors.benchmark import MIN_STABLE_SAMPLES, _deployment_identity, _deployment_snapshot
from tuner.state.artifacts import atomic_write_json

PROTOCOL = "aisbench-subagent/v1"
PERF = "baseline.aisbench_perf"
GPQA = "baseline.aisbench_gpqa"
ACCURACY_PATH = "baseline/e2e/accuracy/gpqa.json"
PERF_PATH = "baseline/e2e/perf_summary.json"
DEFAULT_ACCURACY_MAX_OUT_LEN = 512


def read(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


def _positive(value, label):
    if type(value) not in {int, float} or not math.isfinite(value) or value <= 0:
        raise ValueError(f"Missing or invalid {label}")
    return value


def _evidence(root, reference):
    if not isinstance(reference, str) or not reference:
        raise ValueError("Missing AISBench evidence reference")
    path = Path(reference).resolve(strict=True)
    roots = (root,) if isinstance(root, Path) else root
    if not any(path.is_relative_to(base) for base in roots) or not path.is_file():
        raise ValueError(f"AISBench evidence is outside the allocated task roots: {reference}")
    return path


def _normalize(report, mode, task_id, delivery, service, params):
    if not isinstance(report, dict) or report.get("task_id") != task_id or report.get("eval_mode") != mode:
        raise ValueError("AISBench report does not match the frozen task")
    expected = {"execution": "SUCCEEDED", "evidence": "COMPLETE", "validity": "VERIFIED", "cleanup": "VERIFIED"}
    if report.get("status") != expected:
        raise ValueError(f"AISBench {mode} report not verified: {report.get('issues')}")
    observed_service = report.get("service") or {}
    if observed_service.get("healthy_after") is not True or any(
        observed_service.get(k) != service[k] for k in ("service_id", "endpoint", "model")
    ):
        raise ValueError("AISBench did not confirm the original service")
    if mode == "perf":
        (case,) = report["perf"]
        native_result = read(_evidence(delivery, case["result"]))
        normalized = read(_evidence(delivery, case["normalized"]))
        if (native_result.get("task_id") != task_id or native_result.get("service_id") != service["service_id"]
                or native_result.get("case_id") != case.get("case_id") or native_result.get("evaluation_type") != mode):
            raise ValueError("Native performance evidence does not match the dispatched case")
        stage = "total" if params.get("steady_state") is False else "stable"
        groups = native_result["performance"]["groups"]
        if (case.get("metric_stage") != stage or normalized.get("metric_stage") != stage
                or case.get("performance_validity") != "VERIFIED"
                or native_result.get("performance_validity") != "VERIFIED"
                or not groups or any(g.get("stage") != stage or g.get("status") != "VERIFIED"
                                    or type(g.get("requests")) is not int or g["requests"] < MIN_STABLE_SAMPLES
                                    or (stage == "total" and g["requests"] != params.get("formal_requests"))
                                    for g in groups)):
            raise ValueError(f"AISBench did not deliver a verified {stage} window with enough requests")
        planned = native_result["actual_load"]["planned"]
        if any(planned.get(k) != v for k, v in params.items()):
            raise ValueError("AISBench performance changed the frozen workload")
        latency = {f"{axis}_median_ms": _positive(normalized[f"median_{axis}_ms"], axis)
                   for axis in ("ttft", "tpot", "itl") if normalized.get(f"median_{axis}_ms") is not None}
        return {"throughput_median": _positive(normalized.get("output_throughput"), "output token throughput"),
                "metric_stage": stage, "rounds": 1, "noise_band_pct": None, "latency": latency}

    accuracy = report["accuracy"]
    refs = [_evidence(delivery, ref) for ref in accuracy["evidence"]]
    stage = read(next(p for p in refs if p.name == "stage-result.json"))
    truncation = read(next(p for p in refs if p.name == "truncation.json"))
    native = stage["accuracy"]
    if (stage.get("task_id") != task_id or stage.get("service_id") != service["service_id"]
            or stage.get("case_id") != accuracy.get("case_id") or stage.get("evaluation_type") != mode):
        raise ValueError("Native GPQA evidence does not match the dispatched case")
    if not any(p.name == "accuracy-evidence.json" for p in refs) or not any(p.suffix == ".jsonl" for p in refs):
        raise ValueError("Missing native GPQA evidence or predictions")
    value, truncated = native["value"], truncation["truncated_samples"]
    if (stage.get("accuracy_validity") != "VERIFIED" or accuracy.get("validity") != "VERIFIED"
            or native.get("dataset") != "gpqa_diamond" or native.get("num_samples") != 198
            or native.get("unit") != "percent" or type(value) not in {float, int} or not 0 <= value <= 100
            or stage.get("actual_load", {}).get("max_out_len") != params["max_out_len"]
            or truncation.get("max_out_len") != params["max_out_len"]
            or truncation.get("num_samples") != 198
            or type(truncated) is not int or not 0 <= truncated <= 198):
        raise ValueError("GPQA requires verified full-dataset results and valid truncation statistics")
    return {"dataset": "gpqa_diamond", "accuracy_pct": value, "num_samples": 198,
            "truncated_samples": truncated, "max_out_len": params["max_out_len"]}


def _request(root, mode, resolved, session, *, task_id=None, delivery=None, spec=None,
             accuracy_load=None, timeout_seconds=None, service_prefix="baseline"):
    ais = resolved["aisbench_args"]
    preflight = read(root / "baseline/preflight_report.json") or {}
    spec = spec if spec is not None else read(root / "bench_spec.json")["perf"]
    task_id = task_id or ("bp" if mode == "perf" else "ba")
    work = root / "a"
    if len(os.fsencode(work / task_id / ".runtime/control.sock")) > 107:
        raise ValueError("Run directory is too deep for the AISBench control socket")
    if any(path.is_symlink() for path in (work, *work.parents)):
        raise ValueError("AISBench work directory must not contain symlinks")
    work.mkdir(exist_ok=True)
    delivery = delivery or root / "baseline/aisbench/delivery"
    delivery.mkdir(parents=True, exist_ok=True)
    python = ais.get("python") or preflight.get("aisbench_python")
    if not python:
        raise ValueError("Configure aisbench.python for the local evaluation tester")
    python = Path(shutil.which(python) or python).absolute()
    executable = python.with_name("ais_bench.exe" if os.name == "nt" else "ais_bench")
    machine_id = Path("/etc/machine-id").read_text(encoding="ascii").strip()
    if not re.fullmatch(r"[0-9a-f]{32}", machine_id):
        raise ValueError("The evaluation tester needs a valid /etc/machine-id")
    if not python.is_file() or not executable.is_file():
        raise ValueError("The tester's Python and ais_bench executable must exist")
    in_container = Path("/.dockerenv").exists()
    host = ais.get("tester_host") or ("local" if in_container else None)
    if not host:
        raise ValueError("Set aisbench.tester_host to the SSH target for this local tester outside Docker")
    tester = {"host": host, "work_root": str(work), "python": str(python), "aisbench": str(executable),
              "host_python": sys.executable, "model_path": ais["model_path"], "machine_id": machine_id}
    if in_container:
        container = ais.get("tester_container_id") or os.environ.get("HOSTNAME", "")
        if not re.fullmatch(r"[0-9a-f]{64}", container):
            raise ValueError("Set aisbench.tester_container_id to the full ID of the current tester container")
        tester.update(container={"id": container}, container_work_root=str(work / f"{task_id}-t"))
    service_id = f"{service_prefix}-" + sha256(str(session["id"]).encode()).hexdigest()[:16]
    health_path = "/v1/models"
    deployment = resolved.get("deployment") or {}
    endpoint = deployment.get("endpoint") or {}
    if endpoint:
        from urllib.parse import urlsplit

        public = next(service for service in deployment["services"] if service["id"] == endpoint["service"])
        readiness = public.get("readiness") or {}
        health_path = endpoint.get("health_path") or urlsplit(readiness.get("url", "")).path or health_path
    service = {"service_id": service_id, "endpoint": f"http://{ais['host']}:{ais['port']}",
               "model": ais["model_name"], "health_path": health_path}
    evaluation = {"service": service, "tester": tester}
    if mode == "perf":
        if spec.get("shared_prefix_ratio"):
            raise ValueError("External evaluation does not support shared_prefix_ratio > 0")
        # This only selects the orchestrator's eval_only summary. Domain agents
        # still consume their own frozen benchmark spec for internal tuning.
        stage = ais.get("performance_metric_stage", "stable")
        if stage not in ("stable", "total"):
            raise ValueError("aisbench.performance_metric_stage must be 'stable' or 'total'")
        keys = ("concurrency", "input_tokens", "output_tokens", "formal_requests", "num_warmups",
                "request_rate", "timeout_seconds")
        params = {k: spec[k] for k in keys if spec.get(k) is not None}
        params["steady_state"] = stage == "stable"
        tester["datasets"] = {"synthetic": {"type": "aisbench_synthetic"}}
    else:
        gpqa = Path(ais["gpqa_dataset_dir"]).expanduser().resolve(strict=True)
        if not (gpqa / "gpqa_diamond.csv").is_file():
            raise ValueError("aisbench.gpqa_dataset_dir must contain the full gpqa_diamond.csv")
        capacities = [int(resolved["serve_args"]["max_model_len"])]
        for instance in (resolved.get("deployment") or {}).get("services", []):
            argv = instance.get("argv", [])
            for i, arg in enumerate(argv):
                if arg == "--max-model-len" and i + 1 < len(argv):
                    capacities.append(int(argv[i + 1]))
                elif arg.startswith("--max-model-len="):
                    capacities.append(int(arg.split("=", 1)[1]))
        capacity = min(min(capacities) - 1024, 32768)
        if capacity < 16:
            raise ValueError("Service context is too small for GPQA generation")
        if accuracy_load is not None and "max_out_len" in accuracy_load:
            max_out = accuracy_load["max_out_len"]
            if type(max_out) is not int or not 16 <= max_out <= capacity:
                raise ValueError("Candidate cannot serve the frozen GPQA output limit")
        else:
            max_out = ais.get("accuracy_max_out_len", DEFAULT_ACCURACY_MAX_OUT_LEN)
            if type(max_out) is not int or not 16 <= max_out <= capacity:
                raise ValueError(f"aisbench.accuracy_max_out_len must be an integer in 16..{capacity}")
        if accuracy_load is None:
            perf = read(root / PERF_PATH)
            if perf["service_session"] != session:
                raise ValueError("Original service changed after baseline performance; start a fresh baseline")
            timeout = max(3600, math.ceil(198 * max_out / perf["throughput_median"] * 1.5))
            params = {"max_out_len": max_out, "timeout_seconds": timeout, "concurrency": int(spec["concurrency"])}
        else:
            params = {**accuracy_load, "max_out_len": max_out}
        tester["datasets"] = {"gpqa": {"type": "aisbench_task", "task": "gpqa_gen_0_shot_str", "path": str(gpqa)}}
        evaluation["dataset"] = {"id": "gpqa", "split": "diamond", "scope": "full"}
    if timeout_seconds is not None:
        params["timeout_seconds"] = timeout_seconds
    evaluation["params"] = params
    return {"schema_version": "top-input/2", "task": {"id": task_id, "action": "eval_only", "eval_mode": mode,
                                                      "control_node": "control"},
            "nodes": {"control": {"host": host, "allowed_root": str(work), "python": sys.executable}},
            "evaluation": evaluation, "deliverables": {"local_dir": str(delivery)}, "constraints": []}


def _service_session(deps, resolved):
    identity = _deployment_identity(_deployment_snapshot(deps, resolved))
    if identity is not None:
        return {"id": identity["session_id"], "deployment": identity}
    lease = read(deps.run_dir / "baseline/service_lease.json") or {}
    pid = deps.service_manager().read_pid()
    if not pid or not deps.service_ok(int(resolved["aisbench_args"]["port"])):
        raise ValueError("Original service is not healthy")
    return {"id": str(pid), "started_at": lease.get("started_at")}


async def _run_role(config, root, folder, prompt, task_id, timeout):
    from uuid import uuid4

    from domain_agents.common.agent_sdk.sdk import AgentSDK

    async with AgentSDK(config_path=config) as sdk:
        return await sdk.run_role("aisbench-agent", prompt=prompt, workspace=folder,
                                  run_dir=root, run_id=root.name,
                                  invocation_id=f"baseline:{task_id}:{uuid4().hex}", timeout_sec=timeout)


def _undispatched_constraints_draft(frozen, request, envelope, runtime, delivery):
    # Older versions wrote top_input before validation. A missing constraints field
    # prevented publishing that draft; never rewrite an order with dispatch evidence.
    if not isinstance(frozen, dict) or "constraints" in frozen:
        return False
    if any(os.path.lexists(path) for path in (envelope, runtime)):
        return False
    if os.path.lexists(delivery) and (delivery.is_symlink() or not delivery.is_dir() or any(delivery.iterdir())):
        return False
    previous = {**frozen, "constraints": []}
    try:
        evaluation = previous["evaluation"]
        service = evaluation["service"]
        if not isinstance(service["service_id"], str):
            return False
        previous["evaluation"] = {**evaluation, "service": {
            **service, "service_id": request["evaluation"]["service"]["service_id"],
        }}
    except (KeyError, TypeError):
        return False
    return previous == request


def execute(context, deps, mode):
    root = deps.run_dir.resolve()
    resolved = context.task.params["resolved"]
    rel = PERF_PATH if mode == "perf" else ACCURACY_PATH
    try:
        session = _service_session(deps, resolved)
        request = _request(root, mode, resolved, session)
        task_id = request["task"]["id"]
        folder = root / "baseline/aisbench" / mode
        folder.mkdir(parents=True, exist_ok=True)
        top = folder / "top_input.json"
        frozen = read(top)
        delivery = Path(request["deliverables"]["local_dir"]) / task_id
        runtime = Path(request["nodes"]["control"]["allowed_root"]) / task_id
        report_path = delivery / "aisbench-report.json"
        envelope = folder / "aisbench-task.json"
        recover = frozen is not None
        if recover and frozen != request:
            if not _undispatched_constraints_draft(frozen, request, envelope, runtime, delivery):
                raise ValueError("Frozen baseline evaluation differs from the current service or workload")
            recover = False
        pkg = Path(str(files("domain_agents.aisbench")))
        from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.top_input import validate as validate_top_input

        validation = validate_top_input(request)
        if not validation["valid"]:
            raise ValueError(f"AISBench dispatch validation failed: {validation['issues']}")
        delivery.mkdir(exist_ok=True)
        evidence_roots = (delivery.resolve(), runtime.resolve())
        atomic_write_json(top, request)
        atomic_write_json(envelope, {"schema_version": 1, "purpose": f"Original baseline {mode}",
                                    "top_input": str(top), "output": {"report": str(report_path)}})
        previous_report = read(report_path)
        if previous_report is None or (previous_report.get("status") or {}).get("cleanup") == "UNKNOWN":
            params = request["evaluation"]["params"]
            timeout = float(params.get("timeout_seconds", 3600)) + 300
            deadline = context.extra.get("run_deadline")
            if deadline is not None:
                timeout = min(timeout, deadline - time.monotonic())
            _positive(timeout, "remaining baseline budget")
            config = Path(str(files("domain_agents.kernel") / "agent-sdk.yaml"))
            state = "Recovery: inspect the existing request, cursor and nonce before submitting any operation." if recover else "First dispatch."
            locality = ("Tester and coordinator are in the same verified container. Use local transport "
                        "(self=true) for the control publication target and the eval-only tester workaround."
                        if request["evaluation"]["tester"].get("container") else "Use the configured SSH target for publication.")
            asyncio.run(_run_role(config, root, folder, f"AISBench package root: {pkg}\n"
                                  f"Use the frozen envelope {envelope}. Runtime task root is {runtime}; "
                                  f"delivery directory is {delivery}. {locality}\n{state} "
                                  "Run exactly one evaluation case. If it already started, recover its status by the original "
                                  "identity and finish collecting the evidence; do not submit another eval.", task_id, timeout))
        metrics = _normalize(read(report_path), mode, task_id, evidence_roots, request["evaluation"]["service"],
                             request["evaluation"]["params"])
        if _service_session(deps, resolved) != session:
            raise ValueError("Original service changed during baseline evaluation")
        report = read(report_path)
        raw_refs = _report_refs(report, mode)
        refs = [p.relative_to(root).as_posix() for p in
                (top, envelope, report_path, *(_evidence(evidence_roots, ref) for ref in raw_refs))]
        metrics.update(service_session=session, baseline_protocol=PROTOCOL, evidence_refs=refs)
        atomic_write_json(root / rel, metrics)
        return succeeded(metrics=metrics, artifacts=[artifact(rel, "aisbench_baseline"),
                                                      *(artifact(ref, "aisbench_evidence") for ref in refs)])
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, StopIteration, AttributeError) as exc:
        return failed(f"AISBench 基线 {mode} 未通过：{exc}。请核对派单和原生证据后恢复；不兼容时更换测试环境",
                      ERROR_CONTRACT,
                      metrics={"human_required": "aisbench_baseline_rejected"})


def _report_refs(report, mode):
    return ([report["perf"][0][key] for key in ("result", "normalized")] if mode == "perf"
            else report["accuracy"]["evidence"])


def register(registry, deps):
    registry.register(PERF, lambda context: execute(context, deps, "perf"))
    registry.register(GPQA, lambda context: execute(context, deps, "acc"))
