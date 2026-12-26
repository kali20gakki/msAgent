"""BASELINE / FINAL_BENCH 的 3×3 多轮测量执行器。

本模块只负责「一次跑一轮、落轮件」：轮次编排见 :mod:`tuner.phases.handlers`，
统计由 :mod:`tuner.executors.report` 的 ``perf_aggregate`` /
``accuracy_aggregate`` 完成。部署、派单、收账与重起全部复用
:mod:`tuner.executors.aisbench_baseline` 的既有入口（含其可替换探针），
本模块不改共享执行器的任何行为。
"""

from __future__ import annotations

import json
import math
import subprocess
import time
from importlib.resources import files
from pathlib import Path

from tuner import measurement
from tuner.executors import aisbench_baseline as baseline
from tuner.executors import aisbench_baseline_result
from tuner.executors.base import ERROR_CONTRACT, artifact, failed, run_coroutine, succeeded
from tuner.executors.benchmark import host_load
from tuner.resources.service import baseline_task_id, eval_task_id, pd_task_id
from tuner.state.artifacts import atomic_write_json

__all__ = ["execute", "mirror_legacy_paths", "register", "round_document"]


def read(path):
    """出：``path`` 的 JSON；文件不在场时 None（与共享执行器同一读法）。"""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


# ---------------------------------------------------------------- 轮件与兼容镜像


def mirror_legacy_paths(root, scope, mode, folder, names, *, slot, round_no):
    """把本轮产物镜像到旧单轮目录，保持既有读者（kernel / post_run / E2E / monitor）
    零改动。

    槽位化：``slot`` 只认「第一个占位者」——部署轮管 ``deploy-*``，首个计量轮管
    ``top_input/task-summary``；后轮不覆盖前轮，同一轮重测才刷新（幂等）。
    镜像内容与轮件逐字节同源（kernel 的 ``_read_frozen`` 会做相等比对）。
    """
    target = root / scope / "aisbench" / mode
    marker_path = target / "mirror.json"
    marker = read(marker_path)
    marker = marker if isinstance(marker, dict) else {}
    prior = marker.get(slot)
    if isinstance(prior, int) and prior != round_no:
        return
    for name in names:
        source = folder / name
        if source.is_file():
            atomic_write_json(target / name, read(source))
    marker[slot] = round_no
    atomic_write_json(marker_path, marker)


def round_document(kind, round_no, role, metrics, session, refs, top_rel, *, relaunched, stage):
    """出：本轮轮件（统计的唯一输入）。

    性能轮按多轮统计的同形落盘（``output_throughput`` + 顶层 ``median_*_ms``），
    避免下游再写第二套读取；会话戳单写 ``service_session``；轮件只由本执行器写，
    聚合件由统计步骤写。``stage`` 是冻结口径（stable/total），原生证据缺该项时
    用它兜底。
    """
    if kind == measurement.PERF:
        document = {
            "round": round_no,
            "role": role,
            "output_throughput": metrics["throughput_median"],
            "metric_stage": metrics.get("metric_stage") or stage,
            "host_load": host_load(),
            "service_session": {"id": session["id"]},
            "baseline_protocol": baseline.PROTOCOL,
            "evidence_refs": refs,
            "sources": [top_rel],
        }
        for axis in ("ttft", "tpot", "itl"):
            value = (metrics.get("latency") or {}).get(f"{axis}_median_ms")
            if value is not None:
                document[f"median_{axis}_ms"] = value
        return document
    document = {
        "round": round_no,
        "role": measurement.MEASURED,
        "dataset": metrics["dataset"],
        "accuracy_pct": metrics["accuracy_pct"],
        "num_samples": metrics["num_samples"],
        "max_out_len": metrics["max_out_len"],
        "service_session": {"id": session["id"]},
        "baseline_protocol": baseline.PROTOCOL,
        "evidence_refs": refs,
        "sources": [top_rel],
    }
    for key in ("truncation_ratio", "truncation_warning"):
        if metrics.get(key) is not None:
            document[key] = metrics[key]
    if relaunched:
        document["relaunched"] = True
    return document


# ---------------------------------------------------------------- 会话锚（D1）


def _session_stamp(document, label):
    if not isinstance(document, dict):
        raise ValueError(f"{label} 轮件缺席，无法锚定服务会话")
    try:
        ident = measurement.session_of(document)
    except measurement.MeasurementError as exc:
        raise ValueError(f"{label} 轮件的{exc}") from None
    return {"id": ident, "relaunched": document.get("relaunched") is True}


def _anchored_session(deps, resolved, root, scope, mode, round_no):
    """出：本轮评测必须沿用的服务会话身份。

    性能轮：锚是性能 r1——计量开始后任何换服即失败，不尝试重起。
    精度轮：锚是性能聚合件（批次开始前）或精度 r1（批次内）。只有批次首轮
    允许一次按冻结配方重起（服务被释放后的 resume 形态），并随轮件记录
    ``relaunched``；批次内换服一律失败。
    """
    if mode == "perf":
        anchor = _session_stamp(read(measurement.paths(root, scope, measurement.PERF, 1)),
                                f"{scope} 性能 r1")
        current = baseline._service_session(deps, resolved, root=root, relaunch=False)
        if not baseline._same_session(current, anchor):
            raise ValueError(
                f"性能轮 r{round_no} 的服务会话与 r1 不一致（r1={anchor['id']}，当前={current['id']}）"
                "——计量开始后换服会使读数不可比，须重跑基线")
        return current
    if round_no == 1:
        summary = read(measurement.paths(root, scope, measurement.PERF)) or {}
        stamp = summary.get("service_session")
        if isinstance(stamp, dict) and stamp.get("id"):
            anchor = {"id": stamp["id"], "relaunched": stamp.get("relaunched") is True}
        else:
            anchor = _session_stamp(read(measurement.paths(root, scope, measurement.PERF, 1)),
                                    f"{scope} 性能 r1")
        current = baseline._service_session(deps, resolved, root=root, relaunch=True)
        if not baseline._same_session(current, anchor) and (
                current.get("relaunched") is not True or anchor["relaunched"]):
            raise ValueError(
                f"精度批次的服务会话与性能不一致（性能={anchor['id']}，当前={current['id']}）"
                "——只允许在批次开始前按冻结配方重起一次")
        return current
    anchor = _session_stamp(read(measurement.paths(root, scope, measurement.ACCURACY, 1)),
                            f"{scope} 精度 r1")
    current = baseline._service_session(deps, resolved, root=root, relaunch=False)
    if not baseline._same_session(current, anchor):
        raise ValueError(
            f"精度轮 r{round_no} 的服务会话与 r1 不一致（r1={anchor['id']}，当前={current['id']}）"
            "——精度批次内换服会使读数不可比")
    return {**current, "relaunched": anchor["relaunched"]}


def _request_session(session):
    """出：传给 ``_request`` 的会话身份（只保留身份面，避免与聚合件 dict 形态漂移）。"""
    payload = {"id": session["id"]}
    if session.get("relaunched") is True:
        payload["relaunched"] = True
    return payload


# ---------------------------------------------------------------- 一轮编排


def positive(value, label):
    """出：必为正的有限数；缺省或非法即拒（预算兜底不猜）。"""
    if type(value) not in {int, float} or not math.isfinite(value) or value <= 0:
        raise ValueError(f"Missing or invalid {label}")
    return value


def execute(context, deps, mode):
    root = deps.run_dir.resolve()
    resolved = context.task.params["resolved"]
    scope = str(context.task.params.get("scope") or "baseline")
    is_final = scope == "final_bench"
    kind = measurement.PERF if mode == "perf" else measurement.ACCURACY
    round_no = int(context.task.params.get("round") or 1)
    role = str(context.task.params.get("role") or measurement.MEASURED)
    eval_only = bool(context.task.params.get("eval_only"))
    round_path = measurement.paths(root, scope, kind, round_no)
    try:
        if role not in measurement.ROLES:
            raise ValueError(f"unknown round role {role!r}")
        deploy_site, pd_order = None, None
        recommendation_ref = perf_spec = None
        if is_final and mode == "perf":
            from tuner.executors.final_workload import performance_spec_for

            recommendation_ref, perf_spec = performance_spec_for(root)
        if mode == "perf" and not eval_only:
            deliverables = str(root / scope / "aisbench/delivery") if is_final else None
            deploy_site = baseline._site(root, resolved, deliverables_dir=deliverables)
            if resolved.get("deployment") is not None:
                pd_order = baseline._deployment_prepare(resolved, deploy_site,
                                                        pd_task_id(root, scope=scope))
            session = {
                "id": pd_order[0]["task"]["id"] if pd_order else baseline_task_id(root, scope=scope),
                "deployment": None,
            }
        else:
            session = _anchored_session(deps, resolved, root, scope, mode, round_no)
        request_session = _request_session(session)
        perf_path = f"{scope}/e2e/perf_summary.json" if is_final else baseline.PERF_PATH
        request = baseline._request(
            root,
            mode,
            resolved,
            request_session,
            task_id=(session["id"] if deploy_site is not None
                     else eval_task_id(root, scope=scope, mode=mode, round_no=round_no)),
            delivery=(root / scope / "aisbench/delivery") if is_final else None,
            spec=perf_spec,
            service_prefix="final-bench" if is_final else "baseline",
            perf_path=perf_path,
            deploy_site=deploy_site,
            pd_order=pd_order,
        )
        task_id = request["task"]["id"]
        folder = root / scope / "aisbench" / mode / f"r{round_no}"
        folder.mkdir(parents=True, exist_ok=True)
        top = folder / "top_input.json"
        frozen = read(top)
        delivery = Path(request["deliverables"]["local_dir"]) / task_id
        runtime = Path(request["nodes"][request["task"].get("control_node", "control")]["allowed_root"]) / task_id
        envelope = folder / "aisbench-task.json"
        summary_path = folder / "task-summary.json"
        control_path = delivery / "control.json"
        recover = frozen is not None
        if deploy_site is not None and (runtime / "tuner-release-confirmed.json").exists():
            raise ValueError("The original AISBench service was released; start a new run")
        if recover and frozen != request:
            if baseline._restart_reconciles(frozen, request):
                frozen = {**frozen, "evaluation": {**frozen["evaluation"],
                          "service": request["evaluation"]["service"]}}
                recover = True
            elif baseline._undispatched_constraints_draft(frozen, request, envelope, runtime, delivery):
                recover = False
            else:
                raise ValueError("Frozen baseline evaluation differs from the current service or workload")
        if envelope.exists():
            raise ValueError("This baseline was dispatched with the old AISBench contract; start a new run")
        from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.top_input import validate

        validation = validate(request)
        if not validation["valid"]:
            raise ValueError(f"AISBench dispatch validation failed: {validation['issues']}")
        inputs = []
        startup_allowance = baseline.STARTUP_ALLOWANCE_SEC
        if deploy_site is not None:
            deployment_inputs = baseline._deployment_inputs(
                request, deploy_site, pd_order,
                health_timeout_sec=resolved.get("kernel", {}).get("health_timeout_sec"),
            )
            startup_allowance = max(startup_allowance,
                                    deployment_inputs[0]["execution"]["startup_timeout_seconds"])
            plan_doc, bindings_doc = deployment_inputs
            for name, document in zip(("plan", "bindings"), (plan_doc, bindings_doc), strict=True):
                input_path = folder / f"deploy-{name}.json"
                if recover and read(input_path) != document:
                    raise ValueError(f"Frozen AISBench {name} differs from the current deployment and evaluation")
                if not recover:
                    atomic_write_json(input_path, document)
                inputs.append(input_path)
            mirror_legacy_paths(root, scope, mode, folder,
                                ("deploy-plan.json", "deploy-bindings.json"),
                                slot="deploy_round", round_no=round_no)

        from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2 import environments

        envs = request.get("envs") or {}
        node_id = request["task"].get("control_node", "control")
        nodes = request["nodes"]

        def target(key, node):
            return {"host": node["host"], "root": str(Path(node["allowed_root"]) / task_id),
                    "allowed_root": node["allowed_root"],
                    "python": environments.node_python(envs, key, node_id)}

        control = {**target(node_id, nodes[node_id]), "self": True, "task_root": str(delivery)}
        if len(nodes) > 1:
            control["nodes"] = {key: {**target(key, node), "container": node["container"]}
                                for key, node in nodes.items() if key != node_id}
        registered_control = read(control_path)
        can_replay = recover and registered_control is not None
        if registered_control is not None and registered_control != {"tasks": {task_id: control}}:
            raise ValueError("Frozen AISBench control binding changed")
        if not recover:
            atomic_write_json(top, request)
        if registered_control is None:
            atomic_write_json(control_path, {"tasks": {task_id: control}})
        params = request["evaluation"]["params"]
        deadline = time.monotonic() + float(params.get("timeout_seconds", 3600)) + startup_allowance
        collect_deadline = deadline + baseline.COLLECT_ALLOWANCE_SEC
        if context.extra.get("run_deadline") is not None:
            deadline = min(deadline, context.extra["run_deadline"])
            collect_deadline = min(collect_deadline, context.extra["run_deadline"])

        def collect():
            expected = (baseline._deployed_identity(root, task_id) if deploy_site is not None
                        else request["evaluation"]["service"])
            summary, measures, evidence = aisbench_baseline_result.collect(
                control_path, collect_deadline, delivery, runtime, control,
                mode, task_id, expected, params, retain=deploy_site is not None,
            )
            return expected, summary, measures, evidence

        result = None
        if can_replay:
            try:
                result = collect()
            except (OSError, ValueError, KeyError, subprocess.SubprocessError):
                pass
        if result is None:
            pkg = Path(str(files("domain_agents.aisbench")))
            config = Path(str(files("domain_agents.kernel") / "agent-sdk.yaml"))
            state = ("Resume this exact task. Inspect its persisted requests, status and nonce before writing or "
                     "submitting anything; do not redeploy or re-evaluate completed work." if recover else "First dispatch.")
            if inputs:
                instruction = (f"Freeze these plan and bindings as written: {inputs[0]} and {inputs[1]}. Deploy and run the "
                               "one frozen perf case. Submit deploy with "
                               "--wait-terminal and write PHASE deploy only after a terminal boundary. Keep the service and "
                               "its runtime; do not release or stop-runtime.")
            else:
                derived = environments.tester_binding(envs, {})
                hint = " ".join(f"{key}={derived[key]}" for key in ("python", "aisbench") if derived.get(key))
                if derived.get("environment"):
                    hint += " environment=" + json.dumps(derived["environment"], sort_keys=True)
                instruction = (
                    "Use prepare-inputs for the one eval_only case. Pass evaluation.service verbatim as the "
                    "prepare-inputs service object (service_id included) so the frozen service identity is "
                    "kept, not re-derived from endpoint+model; a re-derived handle makes the collected "
                    "evidence unverifiable against the dispatch. Materialize evaluation.params without changing "
                    "the workload. Set the prepare-inputs tester interpreter, aisbench and environment to "
                    f"exactly these values derived from top_input.envs.aisbench_env: {hint}; "
                    "do not compute them yourself and do not copy evaluation.tester verbatim. "
                    "For accuracy use full GPQA; do not set num_prompts. End only the external "
                    "evaluation session (cancel scope=task, then stop-runtime with its original nonce), leaving "
                    "the measured service running.")
            run_coroutine(baseline._run_role(
                config, root, folder, f"AISBench package root: {pkg}\n"
                f"Follow AGENTS.md and the router. Frozen top_input: {top}.\n"
                "Use the already installed AISBench tools; do not install or upgrade during this run.\n"
                f"Use the frozen control config {control_path}; do not modify it. Keep task ID, roots "
                f"and authorization unchanged.\n{state} {instruction} "
                "Copy native status/identity fields into each stage summary, and record its node_root, "
                "artifact_ref and sha256 (the hash of the native file); "
                "collect the closing task-summary per the package contract.", task_id,
                positive(deadline - time.monotonic(), "remaining baseline budget")))
            result = collect()
        expected_service, summary, metrics, evidence = result
        if deploy_site is not None:
            session = baseline._session_of(expected_service)
        if not baseline._same_session(
                baseline._current_session(deps, resolved, root, task_id, deploy_site), session):
            raise ValueError("Original service changed during baseline evaluation")
        atomic_write_json(summary_path, summary)
        refs = [p.relative_to(root).as_posix() for p in
                (top, control_path, summary_path, *inputs, *evidence)]
        if is_final and mode == "perf" and recommendation_ref:
            refs.append(recommendation_ref)
        document = round_document(
            kind, round_no, role, metrics, session, refs,
            top.relative_to(root).as_posix(),
            relaunched=session.get("relaunched") is True,
            stage=("total" if request["evaluation"]["params"].get("steady_state") is False
                   else "stable"),
        )
        if kind == measurement.PERF:
            concurrency = params.get("concurrency")
            if type(concurrency) is int:
                document["concurrency"] = concurrency
            if is_final and recommendation_ref:
                document["workload_recommendation"] = recommendation_ref
        atomic_write_json(round_path, document)
        if role == measurement.MEASURED:
            mirror_legacy_paths(root, scope, mode, folder,
                                ("top_input.json", "task-summary.json"),
                                slot="measured_round", round_no=round_no)
        rel = round_path.relative_to(root).as_posix()
        pane = {key: document[key] for key in
                ("output_throughput", "metric_stage", "accuracy_pct", "dataset", "num_samples")
                if key in document}
        return succeeded(metrics={"repeat": round_no, "round": round_no, "role": role,
                                  "service_session": session, "baseline_protocol": baseline.PROTOCOL,
                                  **pane},
                         artifacts=[artifact(rel, "aisbench_round"),
                                    *(artifact(ref, "aisbench_evidence") for ref in refs)])
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, StopIteration, AttributeError,
            subprocess.SubprocessError) as exc:
        return failed(f"AISBench 基线 {mode} r{round_no} 未通过：{exc}。"
                      "请核对派单和原生证据后恢复；不兼容时更换测试环境",
                      ERROR_CONTRACT,
                      metrics={"human_required": "aisbench_baseline_rejected"})


def register(registry, deps):
    """把两个基线动作登记到执行器注册表（每轮由任务 params 的 round/role/eval_only 驱动）。"""
    registry.register(baseline.PERF, lambda context: execute(context, deps, "perf"))
    registry.register(baseline.GPQA, lambda context: execute(context, deps, "acc"))
