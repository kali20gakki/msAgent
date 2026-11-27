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

from tuner.executors.base import ERROR_CONTRACT, artifact, failed, run_coroutine, succeeded
from tuner.executors.benchmark import MIN_STABLE_SAMPLES, _deployment_identity, _deployment_snapshot
from tuner.resources.service import (AISBENCH_DEPLOY_TASK, aisbench_service_record, owned_aisbench_service, pd_task_id)
from tuner.state.artifacts import atomic_write_json

PROTOCOL = "aisbench-subagent/v1"
PERF = "baseline.aisbench_perf"
GPQA = "baseline.aisbench_gpqa"
ACCURACY_PATH = "baseline/e2e/accuracy/gpqa.json"
PERF_PATH = "baseline/e2e/perf_summary.json"
DEFAULT_ACCURACY_MAX_OUT_LEN = 512
# 原始服务「起服 + 性能基线」的派单身份；service.json 落在 <run>/a/<此值>/。
DEPLOY_TASK_ID = AISBENCH_DEPLOY_TASK
# deploy_and_eval 派单比 eval_only 多一条准备链 + 模型冷加载（27B 级实测 931s），
# agent 会话超时在评测超时之上另加这段。
STARTUP_ALLOWANCE_SEC = 1800.0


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


def _normalize(report, mode, task_id, delivery, service, params, *, retain=False):
    if not isinstance(report, dict) or report.get("task_id") != task_id or report.get("eval_mode") != mode:
        raise ValueError("AISBench report does not match the frozen task")
    expected = {"execution": "SUCCEEDED", "evidence": "COMPLETE", "validity": "VERIFIED", "cleanup": "VERIFIED"}
    if retain:
        expected["cleanup"] = "NOT_APPLICABLE"
    if report.get("status") != expected:
        raise ValueError(f"AISBench {mode} report not verified: {report.get('issues')}")
    observed_service = report.get("service") or {}
    if retain and any(observed_service.get(key) is not True for key in ("deployed", "retained", "runtime_alive")):
        raise ValueError("AISBench did not confirm that the service and its owning runtime were retained")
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
    native = stage["accuracy"]
    if (stage.get("task_id") != task_id or stage.get("service_id") != service["service_id"]
            or stage.get("case_id") != accuracy.get("case_id") or stage.get("evaluation_type") != mode):
        raise ValueError("Native GPQA evidence does not match the dispatched case")
    if not any(p.name == "accuracy-evidence.json" for p in refs) or not any(p.suffix == ".jsonl" for p in refs):
        raise ValueError("Missing native GPQA evidence or predictions")
    value = native["value"]
    if (stage.get("accuracy_validity") != "VERIFIED" or accuracy.get("validity") != "VERIFIED"
            or native.get("dataset") != "gpqa_diamond" or native.get("num_samples") != 198
            or native.get("unit") != "percent" or type(value) not in {float, int} or not 0 <= value <= 100
            or stage.get("actual_load", {}).get("max_out_len") != params["max_out_len"]):
        raise ValueError("GPQA requires verified full-dataset results with the requested max_out_len")
    return {"dataset": "gpqa_diamond", "accuracy_pct": value, "num_samples": 198,
            "max_out_len": params["max_out_len"]}


def _site(root, resolved):
    """出：AISBench 部署派单需要的现场事实（同容器 self 节点）。

    起服改由 AISBench 承担后，派单要带容器身份、网络与守卫根——这些是**现场
    事实**，不来自 e2e_config.yaml，就地探测：

    - ``container_id``：``/proc/self/cgroup`` 里的 64 位 docker 容器 ID；读不到
      即拒——AISBench 对 borrowed container 要求完整不可变 ID，不按名字猜；
    - ``ip``/``interface``：容器 IP 与网卡。**不能选 docker0**——服务绑这个
      地址、评测客户端连同一个地址，loopback 连不到；
    - ``machine_id``：容器内 ``/etc/machine-id``，AISBench check-ready 硬门槛；
    - ``work_root``/``guard_root``/``deliverables_dir``：任务根落在 run 目录下
      的固定位置（socket 路径 ≤107 字节的约束与 eval_only 同款）。
    """
    if not Path("/.dockerenv").exists():
        raise ValueError("Run AISBench deployment inside the same Docker container as the model service")
    container_id = None
    try:
        cgroup = Path("/proc/self/cgroup").read_text(encoding="ascii")
    except OSError:
        cgroup = ""
    for match in re.finditer(r"[0-9a-f]{64}", cgroup):
        container_id = match.group(0)
        break
    if container_id is None:
        raise ValueError("Cannot determine the full 64-hex Docker container ID from /proc/self/cgroup")
    machine_id = Path("/etc/machine-id").read_text(encoding="ascii").strip()
    if not re.fullmatch(r"[0-9a-f]{32}", machine_id):
        raise ValueError("The deployment node needs a valid /etc/machine-id")
    ip, interface = _container_address()
    work = root / "a"
    if len(os.fsencode(work / ".runtime/control.sock")) > 107:
        raise ValueError("Run directory is too deep for the AISBench control socket")
    if any(path.is_symlink() for path in (work, *work.parents)):
        raise ValueError("AISBench work directory must not contain symlinks")
    return {
        "container_id": container_id,
        "ip": ip,
        "interface": interface,
        "python": sys.executable,
        "work_root": str(work),
        "guard_root": str(root / "a-guard"),
        "machine_id": machine_id,
        "deliverables_dir": str(root / "baseline/aisbench/delivery"),
    }


def _container_address():
    """出：``(容器 IPv4, 网卡名)``。网卡取默认路由所在项，IPv4 取 ``hostname -I``
    的首个地址；任一探不到即拒——AISBench 要求 ``network`` 必填，不现场猜。
    """
    try:
        routes = Path("/proc/net/route").read_text(encoding="ascii").splitlines()[1:]
    except OSError:
        routes = []
    iface = None
    for line in routes:
        columns = line.split()
        if len(columns) > 2 and columns[1] == "00000000":
            iface = columns[0]
            break
    if iface is None:
        raise ValueError("Cannot determine the container's primary network interface")
    import subprocess

    try:
        out = subprocess.run(["hostname", "-I"], capture_output=True, text=True, timeout=5, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        raise ValueError("Cannot determine the container's IPv4 address (hostname -I failed)") from None
    ips = [token for token in out.split() if re.fullmatch(r"\d+\.\d+\.\d+\.\d+", token)]
    if not ips:
        raise ValueError("The container has no IPv4 address")
    return ips[0], iface


def _request(root, mode, resolved, session, *, task_id=None, delivery=None, spec=None,
             accuracy_load=None, timeout_seconds=None, service_prefix="baseline",
             deploy_site=None, pd_order=None):
    if not Path("/.dockerenv").exists():
        raise ValueError("Run AISBench evaluation inside the same Docker container as the model service")
    ais = resolved["aisbench_args"]
    preflight = read(root / "baseline/preflight_report.json") or {}
    spec = spec if spec is not None else read(root / "bench_spec.json")["perf"]
    task_id = task_id or (pd_order[0]["task"]["id"] if pd_order else
                          DEPLOY_TASK_ID if deploy_site is not None else "bp" if mode == "perf" else "ba")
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
    service_id = f"{service_prefix}-" + sha256(str(session["id"]).encode()).hexdigest()[:16]
    health_path = "/v1/models"
    deployment = resolved.get("deployment") or {}
    endpoint = deployment.get("endpoint") or {}
    if endpoint:
        from urllib.parse import urlsplit

        public = next(service for service in deployment["services"] if service["id"] == endpoint["service"])
        readiness = public.get("readiness") or {}
        health_path = endpoint.get("health_path") or urlsplit(readiness.get("url", "")).path or health_path
    service_host = ais["host"]
    tester = {"host": "local", "work_root": str(work), "python": str(python), "aisbench": str(executable),
              "host_python": sys.executable, "model_path": ais["model_path"], "machine_id": machine_id}
    service = {"service_id": service_id, "endpoint": f"http://{service_host}:{ais['port']}",
               "model": ais["model_name"], "health_path": health_path}
    if service_prefix == "baseline" and deploy_site is None:
        record = aisbench_service_record(root)
        if record and session["id"] == (deployed := record[1])["service_id"]:
            service = {key: deployed[key] for key in ("service_id", "endpoint", "model", "health_path")}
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
    if deploy_site is not None:
        # 起服并入本次派单：AISBench 先按 deployment 起服，再对它自己起的服务
        # 评测。服务由它自己登记（service.json），派单不再指认 evaluation.service。
        from tuner.executors.aisbench_deploy import translate

        request = pd_order[0] if pd_order else translate(
            resolved, task_id=task_id, site={**deploy_site, "deliverables_dir": str(delivery)})
        request["task"]["eval_mode"] = mode
        if pd_order:
            control = request["nodes"][request["task"]["control_node"]]
            tester["container"] = {"id": control["container"]["id"]}
            tester["container_work_root"] = control["container_work_root"]
        evaluation.pop("service", None)
        request["evaluation"] = evaluation
        return request
    return {"schema_version": "top-input/2", "task": {"id": task_id, "action": "eval_only", "eval_mode": mode,
                                                      "control_node": "control"},
            "nodes": {"control": {"host": "local", "allowed_root": str(work), "python": sys.executable}},
            "evaluation": evaluation, "deliverables": {"local_dir": str(delivery)}, "constraints": []}


def _deployed_service(root, task_id):
    """出：AISBench 本次部署落盘的 ``service.json``；未部署时 None。

    路径固定在 ``<allowed_root>/<task_id>/service.json``（owned_executor 写）。
    它就是 BL 门禁要的「服务登记」：``service_id``/``endpoint``/``model``/
    ``health_path``/``ownership``。
    """
    return owned_aisbench_service(root / "a" / task_id)


def _service_session(deps, resolved, *, root=None):
    """出：原始服务的会话身份（贯穿 perf → gpqa → 后续轮次的不变式锚）。

    三条读法按优先级：AISBench 的 ``service_id``（``root`` 给出时读
    ``<root>/a/bd/service.json``）→ 旧 deployment 的 session_id → 旧形态的
    ``serve.pid`` + 租约 ``started_at``。服务不健康一律拒——身份对但服务死了
    的读数不可信。
    """
    port = int(resolved["aisbench_args"]["port"])
    if root is not None:
        record = aisbench_service_record(root)
        if record:
            if not deps.service_ok(port):
                raise ValueError("AISBench-deployed service is not healthy")
            return {"id": record[1]["service_id"], "deployment": None}
    identity = _deployment_identity(_deployment_snapshot(deps, resolved))
    if identity is not None:
        return {"id": identity["session_id"], "deployment": identity}
    lease = read(deps.run_dir / "baseline/service_lease.json") or {}
    pid = deps.service_manager().read_pid()
    if not pid or not deps.service_ok(port):
        raise ValueError("Original service is not healthy")
    return {"id": str(pid), "started_at": lease.get("started_at")}


def _deployed_identity(root, task_id):
    """出：AISBench 部署登记的服务三元组 ``(service_id, endpoint, model)``；验账用它。"""
    deployed = _deployed_service(root, task_id)
    if not deployed or deployed.get("ownership") != "owned":
        raise ValueError("AISBench did not register the deployed service")
    return {"service_id": deployed["service_id"], "endpoint": deployed["endpoint"],
            "model": deployed["model"]}


def _current_session(deps, resolved, root, task_id, deploy_site):
    """出：此刻的服务会话身份——deploy 路径读 service.json，其余走 _service_session。"""
    if deploy_site is not None:
        return {"id": _deployed_identity(root, task_id)["service_id"], "deployment": None}
    return _service_session(deps, resolved, root=root)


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
        # 混部与 PD 都由 AISBench 部署并首测；后续 GPQA 复用同一服务。
        deploy_site, pd_order = None, None
        if mode == "perf" and not context.task.params.get("eval_only"):
            deploy_site = _site(root, resolved)
            if resolved.get("deployment") is not None:
                from tuner.executors.aisbench_pd import prepare

                pd_order = prepare(resolved, deploy_site, pd_task_id(root))
            session = {"id": pd_order[0]["task"]["id"] if pd_order else DEPLOY_TASK_ID, "deployment": None}
        else:
            session = _service_session(deps, resolved, root=root)
        request = _request(root, mode, resolved, session, deploy_site=deploy_site, pd_order=pd_order)
        task_id = request["task"]["id"]
        folder = root / "baseline/aisbench" / mode
        folder.mkdir(parents=True, exist_ok=True)
        top = folder / "top_input.json"
        frozen = read(top)
        delivery = Path(request["deliverables"]["local_dir"]) / task_id
        runtime = Path(request["nodes"][request["task"].get("control_node", "control")]["allowed_root"]) / task_id
        report_path = delivery / "aisbench-report.json"
        envelope = folder / "aisbench-task.json"
        recover = frozen is not None
        if pd_order and (runtime / "tuner-release-confirmed.json").exists():
            raise ValueError("The original AISBench PD service was released; start a new run")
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
        inputs = {}
        if pd_order:
            # Keep the portions that top-input cannot express (exact KV config,
            # env, cwd, health paths and lease) out of the LLM's inference path.
            for name, document in zip(("plan", "bindings"), pd_order[1:], strict=True):
                path = folder / f"deploy-{name}.json"
                if recover and read(path) != document:
                    raise ValueError(f"Frozen AISBench PD {name} differs from the current deployment")
                if not recover:
                    atomic_write_json(path, document)
                inputs[name] = str(path)
        atomic_write_json(top, request)
        atomic_write_json(envelope, {"schema_version": 1, "purpose": f"Original baseline {mode}",
                                    "top_input": str(top), "output": {"report": str(report_path)},
                                    **({"deployment_inputs": inputs} if inputs else {})})
        previous_report = read(report_path)
        needs_dispatch = previous_report is None or (
            previous_report.get("status") or {}
        ).get("cleanup") == "UNKNOWN"
        if deploy_site is not None and _deployed_service(root, task_id) is None:
            needs_dispatch = True
        if needs_dispatch:
            params = request["evaluation"]["params"]
            timeout = float(params.get("timeout_seconds", 3600)) + STARTUP_ALLOWANCE_SEC
            deadline = context.extra.get("run_deadline")
            if deadline is not None:
                timeout = min(timeout, deadline - time.monotonic())
            _positive(timeout, "remaining baseline budget")
            config = Path(str(files("domain_agents.kernel") / "agent-sdk.yaml"))
            state = "Recovery: inspect the existing request, cursor and nonce before submitting any operation." if recover else "First dispatch."
            locality = "Use the local tester and set self=true on the control publication target."
            order = ("Deploy the model with the frozen deployment and then run exactly one perf case against "
                     "the service you deployed. Keep the service after evaluation (on_idle=keep_service). "
                     if deploy_site is not None else
                     "Run exactly one evaluation case. ")
            if inputs:
                order += "Use deployment_inputs from the envelope verbatim; add only evaluation and tester sections. "
            run_coroutine(_run_role(config, root, folder, f"AISBench package root: {pkg}\n"
                                  f"Use the frozen envelope {envelope}. Runtime task root is {runtime}; "
                                  f"delivery directory is {delivery}. {locality}\n{state} "
                                  f"{order}If it already started, recover its status by the original "
                                  "identity and finish collecting the evidence; do not submit another operation.", task_id, timeout))
        if deploy_site is not None:
            expected_service = _deployed_identity(root, task_id)
            session = {"id": expected_service["service_id"], "deployment": None}
        else:
            expected_service = request["evaluation"]["service"]
        metrics = _normalize(read(report_path), mode, task_id, evidence_roots, expected_service,
                             request["evaluation"]["params"], retain=deploy_site is not None)
        # 服务身份贯穿 perf → gpqa → 后续轮次：验账后再核一次没变。AISBench 起的
        # 服身份在 service.json，旧形态在租约/PID 文件——两条读法都走 _current_session。
        if _current_session(deps, resolved, root, task_id, deploy_site) != session:
            raise ValueError("Original service changed during baseline evaluation")
        report = read(report_path)
        raw_refs = _report_refs(report, mode)
        refs = [p.relative_to(root).as_posix() for p in
                (top, envelope, report_path, *map(Path, inputs.values()),
                 *(_evidence(evidence_roots, ref) for ref in raw_refs))]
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
