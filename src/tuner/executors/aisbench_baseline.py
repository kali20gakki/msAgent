"""Collect the original service's performance and full GPQA evidence."""

from __future__ import annotations

import json
import logging
import math
import os
import re
import shutil
import socket
import subprocess
import sys
import time
from hashlib import sha256
from importlib.resources import files
from pathlib import Path

from domain_agents.common.model_service.accuracy_profile import resolve_accuracy_profile
from domain_agents.common.model_service.trust_remote import (
    resolve_trust_remote_code,
    serve_commands_from_resolved,
)
from tuner.domains.bench_spec import read_perf
from tuner.executors import aisbench_baseline_result
from tuner.executors.base import ERROR_CONTRACT, artifact, failed, run_coroutine, succeeded
from tuner.executors.benchmark import MIN_STABLE_SAMPLES, _deployment_identity, _deployment_snapshot
from tuner.resources.service import (
    AISBENCH_DEPLOY_TASK, aisbench_service_record, baseline_task_id, owned_aisbench_service, pd_task_id,
)
from tuner.state.artifacts import atomic_write_json

PROTOCOL = "aisbench-subagent/v1"
PERF = "baseline.aisbench_perf"
GPQA = "baseline.aisbench_gpqa"
ACCURACY_PATH = "baseline/e2e/accuracy/gpqa.json"
PERF_PATH = "baseline/e2e/perf_summary.json"
DEFAULT_ACCURACY_MAX_OUT_LEN = 512
# 精度门用于判定"稳不稳"而非"摸多高"：未显式配置时按贪心解码，避免采样抖动
# 淹没调优增量。AISBench 任务自身的默认仍是官方 GPQA 配方
# （temperature=1.0 / top_p=0.95），这里只覆盖 tuner 自己的派单口径。
DEFAULT_ACCURACY_GENERATION_KWARGS = {"temperature": 0, "repetition_penalty": 1.1}
# 原始服务「起服 + 性能基线」的派单身份；service.json 落在 <run>/a/<此值>/。
DEPLOY_TASK_ID = AISBENCH_DEPLOY_TASK
# deploy_and_eval 派单比 eval_only 多一条准备链 + 模型冷加载（27B 级实测 931s），
# agent 会话超时在评测超时之上另加这段。
STARTUP_ALLOWANCE_SEC = 1800.0
# 收账窗独立余量：评测本体完成后的 cancel/stop-runtime/task-summary 链不在
# agent 会话窗内连坐（真机 verify run 5：编排 85 分钟吃满 90 分钟窗，收账
# _cli 越线报 "release timed out"，评测 VERIFIED 的证据被丢弃）。
COLLECT_ALLOWANCE_SEC = 900.0


def read(path):
    try:
        return json.loads(path.read_bytes())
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


def _truncation_only_accuracy(stage):
    """Whether a legacy stage is UNVERIFIED solely because of output truncation."""
    accuracy = stage.get("accuracy") or {}
    reasons = accuracy.get("validity_reasons") or []
    return (accuracy.get("status") == "VERIFIED"
            and set(reasons) == {"ACC_OUTPUT_TRUNCATED"})


def _normalize(report, mode, task_id, delivery, service, params, *, retain=False):
    if not isinstance(report, dict) or report.get("task_id") != task_id or report.get("eval_mode") != mode:
        raise ValueError("AISBench report does not match the frozen task")
    expected = {"execution": "SUCCEEDED", "evidence": "COMPLETE", "validity": "VERIFIED", "cleanup": "VERIFIED"}
    if retain:
        expected["cleanup"] = "NOT_APPLICABLE"
    status = report.get("status")
    if not isinstance(status, dict) or any(status.get(k) != v for k, v in expected.items()):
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
        if case.get("metric_stage") != stage or normalized.get("metric_stage") != stage:
            logging.getLogger(__name__).warning("AISBench 摘要窗口回显不同，按原生性能窗口收账")
        if (native_result.get("performance_validity") != "VERIFIED"
                or not groups or any(g.get("stage") != stage or g.get("status") != "VERIFIED"
                                    or type(g.get("requests")) is not int or g["requests"] < MIN_STABLE_SAMPLES
                                    for g in groups)):
            raise ValueError(f"AISBench did not deliver a verified {stage} window with enough requests")
        planned = native_result["actual_load"]["planned"]
        if any(planned.get(k) != v for k, v in params.items()):
            logging.getLogger(__name__).warning("AISBench performance changed the frozen workload")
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
    truncation_only = _truncation_only_accuracy(stage)
    if ((stage.get("accuracy_validity") != "VERIFIED" and not truncation_only)
            or native.get("dataset") != "gpqa_diamond" or native.get("num_samples") != 198
            or native.get("unit") != "percent" or type(value) not in {float, int} or not 0 <= value <= 100):
        raise ValueError("GPQA requires verified full-dataset results")
    actual_max = (stage.get("actual_load") or {}).get("max_out_len")
    if actual_max != params["max_out_len"]:
        logging.getLogger(__name__).warning("AISBench max_out_len 与冻结值不一致：%s", actual_max)
    from tuner.executors.aisbench_baseline_result import accuracy_truncation_fields

    return {"dataset": "gpqa_diamond", "accuracy_pct": value, "num_samples": 198,
            "max_out_len": actual_max or params["max_out_len"], **accuracy_truncation_fields(native)}


def _python_prefix(python):
    """出：目标解释器的 ``sys.prefix``（即它所属的 venv 根）。

    控制进程与 ``cli_runtime`` 是否同一环境不能用 ``Path.resolve()`` 判断：
    Linux 下 venv 的 ``bin/python`` 只是指向基础解释器的软链，不同 venv 会
    解析到同一个真实二进制。``sys.prefix`` 才承载环境身份。
    """
    try:
        result = subprocess.run(
            [python, "-c", "import sys; print(sys.prefix)"],
            capture_output=True, text=True, timeout=10,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError(f"无法执行 envs.cli_runtime.python: {python!r}: {exc}") from exc
    if result.returncode != 0:
        raise ValueError(
            f"envs.cli_runtime.python 无法运行: {python!r}: {result.stderr.strip()}")
    prefix = result.stdout.strip()
    if not prefix:
        raise ValueError(f"envs.cli_runtime.python 未返回 sys.prefix: {python!r}")
    return prefix


def _require_control_runtime(cli_runtime):
    """校验 ``cli_runtime`` 与当前控制进程属于同一个 venv（同一环境身份）。"""
    prefix = _python_prefix(cli_runtime)
    if Path(prefix) != Path(sys.prefix):
        raise ValueError(
            "envs.cli_runtime.python 必须与当前控制进程处于同一 venv: "
            f"{cli_runtime!r} (prefix={prefix!r}) != {sys.executable!r} (prefix={sys.prefix!r})")


def _site(root, resolved, *, deliverables_dir=None):
    """出：AISBench 部署派单需要的现场事实（同容器 self 节点）。

    起服改由 AISBench 承担后，派单要带容器身份、网络与守卫根——这些是**现场
    事实**，不来自 e2e_config.yaml，就地探测：

    - ``container_id``：能取到则作为现场身份（``/proc/self/cgroup`` 里的 64 位
      docker 容器 ID）；取不到（cgroup v2 私有命名空间只有 ``0::/``）时留空——
      self 节点不会被 docker 再次进入，AISBench 允许不带容器 ID；
    - ``ip``/``interface``：容器 IP 与网卡，用于服务地址与通信绑定；
    - ``machine_id``：使用 AISBench 原生容器身份探测；
    - ``work_root``/``guard_root``/``deliverables_dir``：拆分运行、守卫和交付目录。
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
    # 取不到不是错误：AISBench 明确允许 self 节点不携带容器 ID（它只做本地
    # 操作，不会被 docker 再次进入）。能取到时仍写入，便于证据与清理。
    machine_id = _machine_id()
    ip, interface = _container_address()
    work = root / "a"
    if any(path.is_symlink() for path in (work, *work.parents)):
        raise ValueError("AISBench work directory must not contain symlinks")
    environment = resolved.get("environment") if isinstance(resolved.get("environment"), dict) else {}
    profiles = environment.get("profiles") or {}
    cli_runtime = str((profiles.get("cli_runtime") or {}).get("python") or sys.executable).strip()
    # aisbench_env 同时承担部署与评测，是显式声明，绝不回落到控制进程或 PATH。
    aisbench_env = profiles.get("aisbench_env") or {}
    aisbench_python = str(aisbench_env.get("python") or "").strip()
    for name, value in (("cli_runtime", cli_runtime), ("aisbench_env", aisbench_python)):
        if not value.startswith("/"):
            raise ValueError(f"{name} python 必须是 POSIX 绝对路径: {value!r}")
    if not aisbench_python:
        raise ValueError("aisbench_env 解释器未声明：请在 yaml 的 envs.aisbench_env.python 中给出")
    # cli_runtime 就是当前控制进程：yaml 只能确认，不能悄悄换掉 self 节点解释器。
    _require_control_runtime(cli_runtime)
    site = {
        "container_id": container_id,
        "host": socket.gethostname(),
        "ip": ip,
        "interface": interface,
        "cli_runtime_python": cli_runtime,
        "aisbench_python": aisbench_python,
        # Kept for the archived OptiX deployment path: serving == aisbench_env.
        "serving_python": aisbench_python,
        "aisbench_environment": dict(aisbench_env.get("environment") or {}),
        "serving_env_delta": dict(resolved.get("serving_env_delta") or {}),
        "work_root": str(work),
        "guard_root": str(root / "a-guard"),
        "machine_id": machine_id,
        "deliverables_dir": deliverables_dir or str(root / "baseline/aisbench/delivery"),
    }
    return site


def _machine_id():
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.identity import resolve_identity

    return resolve_identity()["machine_id"]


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
             perf_path=PERF_PATH, deploy_site=None, pd_order=None):
    if not Path("/.dockerenv").exists():
        raise ValueError("Run AISBench evaluation inside the same Docker container as the model service")
    from domain_agents.common.model_service.inputs import benchmark_inputs
    ais = {**resolved["aisbench_args"], **benchmark_inputs(resolved, mode)}
    trust = resolve_trust_remote_code(
        ais.get("trust_remote_code", "auto"),
        model_path=ais.get("model_path") or resolved.get("tokenizer") or resolved.get("model_path"),
        serve_command=serve_commands_from_resolved(resolved),
    )
    for warning in trust.get("warnings", []):
        logging.getLogger(__name__).warning("AISBench trust_remote_code: %s", warning)
    preflight = read(root / "baseline/preflight_report.json") or {}
    spec = spec if spec is not None else read_perf(root, resolved)
    task_id = task_id or (pd_order[0]["task"]["id"] if pd_order else
                          DEPLOY_TASK_ID if deploy_site is not None else "bp" if mode == "perf" else "ba")
    work = root / "a"
    if any(path.is_symlink() for path in (work, *work.parents)):
        raise ValueError("AISBench work directory must not contain symlinks")
    work.mkdir(exist_ok=True)
    delivery = delivery or root / "baseline/aisbench/delivery"
    delivery.mkdir(parents=True, exist_ok=True)
    environment = resolved.get("environment") if isinstance(resolved.get("environment"), dict) else {}
    profiles = environment.get("profiles") or {}
    aisbench_env = profiles.get("aisbench_env") or {}
    python = aisbench_env.get("python")
    if not python:
        raise ValueError("Configure envs.aisbench_env.python for the local evaluation tester")
    python = Path(shutil.which(python) or python).absolute()
    executable = (Path(aisbench_env["aisbench"]) if aisbench_env.get("aisbench")
                  else python.with_name("ais_bench.exe" if os.name == "nt" else "ais_bench"))
    machine_id = _machine_id()
    if not python.is_file() or not executable.is_file():
        raise ValueError("The tester's Python and ais_bench executable must exist")
    cli_python = str((profiles.get("cli_runtime") or {}).get("python") or sys.executable)
    envs = {"cli_runtime": {"python": cli_python}, "aisbench_env": {"python": str(python)}}
    if aisbench_env.get("environment"):
        # Explicit tester-process environment from the manifest; never inferred.
        envs["aisbench_env"]["environment"] = dict(aisbench_env["environment"])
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
    host = socket.gethostname()
    # top_input 的 tester 只保留现场事实；解释器、ais_bench 与环境变量由 envs 派生。
    tester = {"host": host, "work_root": str(work),
              "model_path": ais["model_path"], "machine_id": machine_id,
              "trust_remote_code": trust["trust_remote_code"]}
    service = {"service_id": service_id, "endpoint": f"http://{service_host}:{ais['port']}",
               "model": ais["model_name"], "health_path": health_path}
    if service_prefix in {"baseline", "final-bench"} and deploy_site is None:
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
        params.setdefault("num_warmups", 1)
        params.setdefault("timeout_seconds", 3600)
        params["timeout_seconds"] = math.ceil(params["timeout_seconds"])
        tester["datasets"] = {"synthetic": {"type": "aisbench_synthetic"}}
    else:
        gpqa = Path(ais["gpqa_dataset_dir"]).expanduser().resolve(strict=True)
        if not (gpqa / "gpqa_diamond.csv").is_file():
            raise ValueError("aisbench.gpqa_dataset_dir must contain the full gpqa_diamond.csv")
        service_capacities = []
        for instance in (resolved.get("deployment") or {}).get("services", []):
            argv = instance.get("argv", [])
            for i, arg in enumerate(argv):
                if arg == "--max-model-len" and i + 1 < len(argv):
                    service_capacities.append(int(argv[i + 1]))
                elif arg.startswith("--max-model-len="):
                    service_capacities.append(int(arg.split("=", 1)[1]))
        if service_capacities:
            capacities = service_capacities
        else:
            fallback = (resolved.get("serve_args") or {}).get("max_model_len")
            if fallback is None:
                raise ValueError("deployment must declare --max-model-len or serve_args.max_model_len")
            capacities = [int(fallback)]
        context = min(capacities)
        capacity = min(context - 1024, 262144)
        if capacity < 16:
            raise ValueError(f"Service context is too small for GPQA generation (max_model_len={context})")
        if accuracy_load is not None and "max_out_len" in accuracy_load:
            max_out = accuracy_load["max_out_len"]
            if type(max_out) is not int or not 16 <= max_out <= capacity:
                raise ValueError(
                    f"Candidate cannot serve the frozen GPQA output limit {max_out} "
                    f"(max_model_len={context} allows 16..{capacity})")
        else:
            max_out = ais.get("accuracy_max_out_len", DEFAULT_ACCURACY_MAX_OUT_LEN)
            if type(max_out) is not int or not 16 <= max_out <= capacity:
                raise ValueError(
                    f"aisbench.accuracy_max_out_len={max_out} is outside 16..{capacity} "
                    f"(max_model_len={context}); lower it or raise the deployment --max-model-len")
        if accuracy_load is None:
            # 性能汇总只用于估算超时，不是派发精度测量的前提。
            from tuner.executors.report import _baseline_sessions_compatible
            timeout = 3600
            try:
                perf = read(root / perf_path) or {}
                if not _baseline_sessions_compatible(perf.get("service_session"), session):
                    logging.getLogger(__name__).warning("性能服务会话未确认，按当前会话独立测量 GPQA")
                throughput = _positive(perf.get("throughput_median"), "throughput_median")
                timeout = max(timeout, math.ceil(198 * max_out / throughput * 1.5))
            except (OSError, ValueError, TypeError, AttributeError, ArithmeticError, RecursionError) as exc:
                logging.getLogger(__name__).warning("缺少可用性能参照，GPQA 沿用 %s 秒超时：%s", timeout, exc)
            params = {"max_out_len": max_out, "timeout_seconds": timeout, "concurrency": int(spec["concurrency"])}
            generation_kwargs = ais.get("accuracy_generation_kwargs")
            if generation_kwargs is not None and not isinstance(generation_kwargs, dict):
                raise ValueError("aisbench.accuracy_generation_kwargs must be an object")
            # 默认 greedy，显式配置按键覆盖；未写的键（top_p/ignore_eos/retry）
            # 仍由 AISBench 任务默认补齐。
            params["generation_kwargs"] = {**DEFAULT_ACCURACY_GENERATION_KWARGS,
                                           **(generation_kwargs or {})}
        else:
            params = {**accuracy_load, "max_out_len": max_out}
        profile = resolve_accuracy_profile(
            ais.get("accuracy_api_mode", "auto"),
            ais.get("accuracy_task", "auto"),
            model_path=resolved.get("model_path"),
            tokenizer_path=ais.get("model_path") or resolved.get("tokenizer"),
        )
        for warning in profile.get("warnings", []):
            logging.getLogger(__name__).warning("accuracy protocol: %s", warning)
        tester["datasets"] = {"gpqa": {
            "type": "aisbench_task",
            "task": profile["accuracy_task"],
            "api_mode": profile["accuracy_api_mode"],
            "path": str(gpqa),
        }}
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
        control = request["nodes"][request["task"]["control_node"]]
        # self 节点可以没有容器 ID：tester 与它在同一容器内，给空 container 即可
        # （AISBench 对同宿主 self tester 允许只凭 host 认定）。
        tester_container = {}
        if control["container"].get("id"):
            tester_container["id"] = control["container"]["id"]
        tester.update(host=control["host"], work_root=control["allowed_root"],
                      machine_id=deploy_site["machine_id"], container=tester_container,
                      container_work_root=control["container_work_root"])
        evaluation.pop("service", None)
        request["evaluation"] = evaluation
        return request
    return {"schema_version": "top-input/3", "task": {"id": task_id, "action": "eval_only", "eval_mode": mode,
                                                      "control_node": "control"},
            "envs": envs,
            "nodes": {"control": {"host": host, "allowed_root": str(work)}},
            "evaluation": evaluation, "deliverables": {"local_dir": str(delivery)}, "constraints": []}


def _deployed_service(root, task_id):
    """出：AISBench 本次部署落盘的 ``service.json``；未部署时 None。

    路径固定在 ``<allowed_root>/<task_id>/service.json``（owned_executor 写）。
    它就是 BL 门禁要的「服务登记」：``service_id``/``endpoint``/``model``/
    ``health_path``/``ownership``。
    """
    return owned_aisbench_service(root / "a" / task_id)


def _relaunch_env(resolved, root):
    """Rebuild the AISBench deployment launch env used by a fresh deploy.

    ``ServiceManager.start_resolved`` only sees ``resolved['env']``, which
    carries process env but not the network/HCCL bindings derived from the
    AISBench site. Relaunching without those env vars makes TP>1 vLLM fail at
    HCCL bootstrap, so reuse the same translation as the first deployment.
    """
    if root is None or resolved.get("deployment") is not None:
        return {}
    from tuner.executors import aisbench_deploy

    site = _site(Path(root), resolved)
    request = aisbench_deploy.translate(resolved, task_id="tuner-relaunch", site=site)
    plan, _ = aisbench_deploy.to_plan(request, site)
    return dict(plan["deployment"]["instances"][0]["launch"].get("env") or {})


def _service_resolved(resolved, root):
    """补全服务会话校验用的配方：单机形态并入 AISBench 派单派生的 launch env。

    ``_deployment_snapshot`` 用 ``from_resolved(resolved)`` 比对已登记配方；首次
    AISBench 部署与重起都会把网络/HCCL 派生项并进 env，校验侧不补同一组派生项
    会把仍然健康的登记服务误判为「配方已释放」。
    """
    if root is None or resolved.get("deployment") is not None:
        return resolved
    launch_env = _relaunch_env(resolved, root)
    if not launch_env:
        return resolved
    return {**resolved, "env": {**(resolved.get("env") or {}), **launch_env}}


def _relaunch_service(deps, resolved, *, root=None):
    """按冻结配方重起基线服务，出：新会话身份；配方不在场或缺依赖时 None。

    服务释放（blocked 停车 ``service_released``）后 resume，基线 gpqa 无法
    复用已死的会话——此前的唯一出路是重发新车。会话锚防的是「服务状态漂移
    污染读数」，而**同配置重起在物理上等价**：vllm 起服 argv 完整冻结在
    ``resolved``（deployment 配方或单机 ``serve_command``），``start_resolved``
    按 ``fingerprint`` 判同配方复用、异配方拒收（DeploymentManager 既有语义）。
    重起只救「服务面」，workload 面的冻结等式门（``frozen != request``）照走
    ——评测口径变了仍拒。真机实锤（1.95 验证 run 4 resume）：单机混部 run 的
    resolved 无 deployment 段（起服走 AISBench 派单），重起面必须接受
    ``serve_command`` 形态。
    """
    if resolved.get("deployment") is None and not resolved.get("serve_command"):
        return None
    manager = deps.service_manager()
    from domain_agents.common.model_service import PlanError

    request = _service_resolved(resolved, root)
    try:
        result = manager.start_resolved(request)
    except (PlanError, OSError, ValueError):
        return None
    port = int(resolved["aisbench_args"]["port"])
    if not deps.service_ok(port):
        return None
    return {"id": result["session_id"], "deployment": None, "relaunched": True}


def _service_session(deps, resolved, *, root=None, relaunch=True):
    """出：原始服务的会话身份（贯穿 perf → gpqa → 后续轮次的不变式锚）。

    三条读法按优先级：AISBench 的 ``service_id``（``root`` 给出时读
    ``<root>/a/bd/service.json``）→ 旧 deployment 的 session_id → 旧形态的
    ``serve.pid`` + 租约 ``started_at``。服务不健康一律拒——身份对但服务死了
    的读数不可信。``relaunch`` 打开时（gpqa resume 形态），服务面全空且
    deployment 配方在场即按冻结配方重起（:func:`_relaunch_service`）——
    会话锚防的是服务状态漂移，不是进程身份本身；同配方重起物理等价。
    """
    port = int(resolved["aisbench_args"]["port"])
    if root is not None:
        record = aisbench_service_record(root)
        if record:
            if not deps.service_ok(port):
                raise ValueError("AISBench-deployed service is not healthy")
            return {"id": record[1]["service_id"], "deployment": None}
    registry_released = False
    try:
        identity = _deployment_identity(_deployment_snapshot(deps, _service_resolved(resolved, root)))
    except ValueError:
        registry_released = True
    if not registry_released and identity is not None:
        return {"id": identity["session_id"], "deployment": identity}
    lease = read(deps.run_dir / "baseline/service_lease.json") or {}
    pid = deps.service_manager().read_pid()
    if not pid or not deps.service_ok(port):
        if relaunch:
            relaunched = _relaunch_service(deps, resolved, root=root)
            if relaunched is not None:
                return relaunched
        raise ValueError("Original service is not healthy")
    return {"id": str(pid), "started_at": lease.get("started_at")}


def _deployed_identity(root, task_id):
    """出：AISBench 部署登记的服务三元组 ``(service_id, endpoint, model)``；验账用它。"""
    deployed = _deployed_service(root, task_id)
    if not deployed:
        # 已完成的评测仍可从本次任务记录核对身份。这份数据不进入停服/复用路径。
        deployed = read(root / "a" / task_id / "service.json")
        if not isinstance(deployed, dict) or not deployed.get("service_id"):
            raise ValueError("AISBench did not register the deployed service")
        logging.getLogger(__name__).warning("服务归属或保留状态未确认，仅核对已完成测量的身份")
    return {"service_id": deployed["service_id"], "endpoint": deployed["endpoint"],
            "model": deployed["model"]}


def _session_of(expected_service):
    return {"id": expected_service["service_id"], "deployment": None}


def _same_session(current, expected):
    return current.get("id") == expected.get("id")


def _current_session(deps, resolved, root, task_id, deploy_site):
    """出：此刻的服务会话身份——deploy 路径读 service.json，其余走 _service_session。"""
    if deploy_site is not None:
        return _session_of(_deployed_identity(root, task_id))
    session = _service_session(deps, resolved, root=root)
    return {"id": session["id"]}


async def _run_role(config, root, folder, prompt, task_id, timeout):
    import asyncio
    from uuid import uuid4

    from domain_agents.common.agent_sdk.sdk import AgentSDK

    # 基线 agent 在**一个 tick 内**await 到跑完——期间 world_checks/collect 都
    # 不推进,token 账面会全程冻结。给它配一个伴飞心跳:5s 一刷计量器
    # (fail-soft,心跳挂了不碰部署主路径),让 BASELINE 阶段的消耗也实时可见。
    async def _meter_heartbeat():
        from tuner import token_meter

        while True:
            await asyncio.sleep(5)
            try:
                await asyncio.to_thread(token_meter.refresh, root)
            except Exception:  # noqa: BLE001 —— 观察面绝不拦部署主路径
                pass

    beat = asyncio.create_task(_meter_heartbeat())
    invocation_id = f"baseline:{task_id}:{uuid4().hex}"
    # 计量归属握手(token_meter._role_map 同构):trace 目录名是
    # sha256(invocation_id)[:24],role_map 经 spawn.json 推导不到基线 agent——
    # 它不发车,没有 spawn 记账。握手件写 **invocations 根** 下的独立子文件
    # (不动 trace 目录——InvocationTrace 以 mkdir(exist_ok=False) 独创它,
    # 抢先建目录会让基线部署直接 File exists 崩)。
    import hashlib
    import json as _json
    from pathlib import Path as _Path

    try:
        digest = hashlib.sha256(invocation_id.encode()).hexdigest()[:24]
        invocations_root = _Path(root) / "agent-sdk" / "invocations"
        invocations_root.mkdir(parents=True, exist_ok=True)
        handshake = invocations_root / f"{digest}.invocation.json"
        handshake.write_text(_json.dumps({
            "invocation_id": invocation_id, "role": "baseline", "task_id": task_id,
        }), encoding="utf-8")
    except OSError:
        pass  # 握手失败只影响分项归属,不影响部署主路径
    try:
        async with AgentSDK(config_path=config) as sdk:
            return await sdk.run_role("aisbench-agent", prompt=prompt, workspace=folder,
                                      run_dir=root, run_id=root.name,
                                      invocation_id=invocation_id, timeout_sec=timeout)
    finally:
        beat.cancel()
        try:
            await beat
        except asyncio.CancelledError:
            pass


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


def _restart_reconciles(frozen, request):
    """出：冻结单与现请求的差异是否**只是**服务身份面（重起可调和）。

    服务释放后按冻结配方重起，会话身份（service_id 哈希自 session id）必然
    变，endpoint/model 也可能随重起的登记漂移；这些属「服务面」，配置等价即
    物理等价。workload 与 tester 面逐项等价才放行——评测口径被改过就照旧拒。
    旧版未派单草稿（无 constraints 键）走 :func:`_undispatched_constraints_draft`
    的窄通道（只换 service_id、要求交付面全空），不在此面误吞。
    """
    if not isinstance(frozen, dict) or "constraints" not in frozen:
        return False
    previous = dict(frozen)
    try:
        evaluation = previous["evaluation"]
        if not isinstance(evaluation.get("service"), dict):
            return False
        previous["evaluation"] = {**evaluation,
                                  "service": request["evaluation"]["service"]}
    except (KeyError, TypeError):
        return False
    return previous == request


def _deployment_inputs(request, deploy_site, pd_order, *, health_timeout_sec=None):
    if pd_order:
        _, plan, bindings = pd_order
    else:
        from tuner.executors.aisbench_deploy import to_plan

        plan, bindings = to_plan(request, deploy_site)
        if health_timeout_sec is not None:
            plan["execution"]["startup_timeout_seconds"] = health_timeout_sec
    evaluation = request["evaluation"]
    plan["evaluation"] = {"test_binding": "baseline", "cases": [{
        "case_id": "perf", "dataset_id": "synthetic", "reset_cache": False,
        **evaluation["params"],
    }]}
    # bindings 的 tester 仍是“完整”形态：解释器与 ais_bench 由 envs 派生。
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2 import environments

    bindings["testers"] = {"baseline": environments.tester_binding(request.get("envs"), evaluation["tester"])}
    return plan, bindings


def _deployment_prepare(resolved, site, task_id):
    """Dispatch a deployment recipe to the matching AISBench adapter."""
    deployment = resolved.get("deployment")
    if deployment is None:
        return None
    mechanism = deployment.get("mechanism")
    if mechanism == "pd_disaggregated":
        from tuner.executors.aisbench_pd import prepare

        return prepare(resolved, site, task_id)
    if mechanism == "distributed":
        from tuner.executors.aisbench_colocated import prepare

        return prepare(resolved, site, task_id)
    raise ValueError(f"Unsupported AISBench deployment mechanism: {mechanism}")


def _warn_dispatch(request):
    """Advisory schema diagnostics for baseline, post-run and final AISBench tasks."""
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.top_input import validate

    try:
        validation = validate(request)
        if not validation["valid"]:
            logging.getLogger(__name__).warning("AISBench 派单字段告警：%s", validation["issues"])
    except (ValueError, TypeError, KeyError, AttributeError, IndexError, OverflowError) as exc:
        logging.getLogger(__name__).warning("AISBench 派单字段检查未完成：%s", exc)


def _resume_request(frozen, request):
    """Use the dispatched parameters on resume, keeping service and task bindings fixed."""
    evaluation = frozen.get("evaluation") or {}
    current = request["evaluation"]
    restored = {**request, "evaluation": {**current, "params": evaluation.get("params")}}
    if restored != frozen:
        raise ValueError("Frozen baseline evaluation differs from the current service or workload")
    logging.getLogger(__name__).warning("AISBench 恢复时评测参数有变化，沿用已派单参数")
    return frozen


def execute(context, deps, mode):
    root = deps.run_dir.resolve()
    resolved = context.task.params["resolved"]
    scope = str(context.task.params.get("scope") or "baseline")
    is_final = scope == "final_bench"
    perf_path = f"{scope}/e2e/perf_summary.json" if is_final else PERF_PATH
    acc_path = f"{scope}/e2e/accuracy/gpqa.json" if is_final else ACCURACY_PATH
    rel = perf_path if mode == "perf" else acc_path
    try:
        recommendation_ref = perf_spec = None
        if is_final and mode == "perf":
            from tuner.executors.final_workload import performance_spec_for

            recommendation_ref, perf_spec = performance_spec_for(root)
        # 混部与 PD 都由 AISBench 部署并首测；后续 GPQA 复用同一服务。
        deploy_site, pd_order = None, None
        if mode == "perf" and not context.task.params.get("eval_only"):
            deliverables = str(root / scope / "aisbench/delivery") if is_final else None
            deploy_site = _site(root, resolved, deliverables_dir=deliverables)
            if resolved.get("deployment") is not None:
                pd_order = _deployment_prepare(resolved, deploy_site,
                                               pd_task_id(root, scope=scope))
            session = {
                "id": pd_order[0]["task"]["id"] if pd_order else baseline_task_id(root, scope=scope),
                "deployment": None,
            }
        else:
            session = _service_session(deps, resolved, root=root)
        if is_final:
            request = _request(
                root,
                mode,
                resolved,
                session,
                task_id=session["id"] if deploy_site else ("fbp" if mode == "perf" else "fba"),
                spec=perf_spec,
                delivery=root / scope / "aisbench/delivery",
                service_prefix="final-bench",
                perf_path=perf_path,
                deploy_site=deploy_site,
                pd_order=pd_order,
            )
        else:
            request = _request(root, mode, resolved, session, task_id=session["id"] if deploy_site else None,
                               deploy_site=deploy_site, pd_order=pd_order)
        task_id = request["task"]["id"]
        folder = root / scope / "aisbench" / mode
        folder.mkdir(parents=True, exist_ok=True)
        top = folder / "top_input.json"
        frozen = read(top)
        delivery = Path(request["deliverables"]["local_dir"]) / task_id
        runtime = Path(request["nodes"][request["task"].get("control_node", "control")]["allowed_root"]) / task_id
        envelope = folder / "aisbench-task.json"  # Detect already-dispatched orders from the old integration.
        summary_path = folder / "task-summary.json"
        control_path = delivery / "control.json"
        recover = frozen is not None
        if deploy_site is not None and (runtime / "tuner-release-confirmed.json").exists():
            raise ValueError("The original AISBench service was released; start a new run")
        if recover and frozen != request:
            if _restart_reconciles(frozen, request):
                frozen = {**frozen, "evaluation": {**frozen["evaluation"],
                          "service": request["evaluation"]["service"]}}
                recover = True
            elif _undispatched_constraints_draft(frozen, request, envelope, runtime, delivery):
                recover = False
            else:
                request = _resume_request(frozen, request)
        if envelope.exists():
            raise ValueError("This baseline was dispatched with the old AISBench contract; start a new run")
        _warn_dispatch(request)
        inputs = []
        startup_allowance = STARTUP_ALLOWANCE_SEC
        if deploy_site is not None:
            deployment_inputs = _deployment_inputs(
                request, deploy_site, pd_order, health_timeout_sec=resolved.get("kernel", {}).get("health_timeout_sec")
            )
            startup_allowance = max(startup_allowance, deployment_inputs[0]["execution"]["startup_timeout_seconds"])
            for name, document in zip(("plan", "bindings"), deployment_inputs, strict=True):
                input_path = folder / f"deploy-{name}.json"
                if recover and read(input_path) != document:
                    raise ValueError(f"Frozen AISBench {name} differs from the current deployment and evaluation")
                if not recover:
                    atomic_write_json(input_path, document)
                inputs.append(input_path)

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
        # 真机实锤（1.95 verify run 5）：agent 会话编排 85 分钟吃满任务窗后，
        # 收账 _cli 越线报 "release timed out"，已 VERIFIED 的评测证据被丢弃。
        deadline = time.monotonic() + float(params.get("timeout_seconds", 3600)) + startup_allowance
        collect_deadline = deadline + COLLECT_ALLOWANCE_SEC
        if context.extra.get("run_deadline") is not None:
            deadline = min(deadline, context.extra["run_deadline"])
            collect_deadline = min(collect_deadline, context.extra["run_deadline"])

        def collect():
            expected = (_deployed_identity(root, task_id) if deploy_site is not None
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
                # Resume the same task to collect missing evidence or finish the pending operation.
                pass
        if result is None:
            pkg = Path(str(files("domain_agents.aisbench")))
            config = Path(str(files("domain_agents.kernel") / "agent-sdk.yaml"))
            state = ("Resume this exact task. Inspect its persisted requests, status and nonce before writing or "
                     "submitting anything; do not redeploy or re-evaluate completed work." if recover else "First dispatch.")
            order = (f"Freeze these plan and bindings as written: {inputs[0]} and {inputs[1]}. Deploy and run the "
                     "one frozen perf case. Submit deploy with "
                     "--wait-terminal and write PHASE deploy only after a terminal boundary. Keep the service and "
                     "its runtime; do not release or stop-runtime."
                     if inputs else
                     "Use prepare-inputs for the one eval_only case. Pass evaluation.service verbatim as the "
                     "prepare-inputs service object (service_id included) so the frozen service identity is "
                     "kept, not re-derived from endpoint+model; a re-derived handle makes the collected "
                     "evidence unverifiable against the dispatch. Materialize evaluation.params without changing "
                     "the workload. Derive the prepare-inputs tester interpreter/aisbench/environment from "
                     "top_input.envs.aisbench_env; do not copy evaluation.tester verbatim. "
                     "For accuracy use full GPQA; do not set num_prompts. End only the external "
                     "evaluation session (cancel scope=task, then stop-runtime with its original nonce), leaving "
                     "the measured service running.")
            run_coroutine(_run_role(config, root, folder, f"AISBench package root: {pkg}\n"
                                    f"Follow AGENTS.md and the router. Frozen top_input: {top}.\n"
                                    "Use the already installed AISBench tools; do not install or upgrade during this run.\n"
                                    f"Use the frozen control config {control_path}; do not modify it. Keep task ID, roots "
                                    f"and authorization unchanged.\n{state} {order} "
                                    "Copy native status/identity fields into each stage summary, and record its node_root, "
                                    "artifact_ref and sha256 (the hash of the native file); "
                                    "collect the closing task-summary per the package contract.", task_id,
                                    _positive(deadline - time.monotonic(), "remaining baseline budget")))
            result = collect()
        expected_service, summary, metrics, evidence = result
        if deploy_site is not None:
            session = _session_of(expected_service)
        if not _same_session(
                _current_session(deps, resolved, root, task_id, deploy_site), session):
            raise ValueError("Original service changed during baseline evaluation")
        atomic_write_json(summary_path, summary)
        refs = [p.relative_to(root).as_posix() for p in
                (top, control_path, summary_path, *inputs, *evidence)]
        if is_final and mode == "perf":
            baseline_concurrency = read_perf(root, resolved)["concurrency"]
            concurrency = params["concurrency"]
            metrics.update(concurrency=concurrency, baseline_concurrency=baseline_concurrency,
                           same_concurrency_as_baseline=concurrency == baseline_concurrency)
            if recommendation_ref:
                refs.append(recommendation_ref)
                metrics["workload_recommendation"] = recommendation_ref
        metrics.update(service_session=session, baseline_protocol=PROTOCOL, evidence_refs=refs)
        atomic_write_json(root / rel, metrics)
        return succeeded(metrics=metrics, artifacts=[artifact(rel, "aisbench_baseline"),
                                                      *(artifact(ref, "aisbench_evidence") for ref in refs)])
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, StopIteration, AttributeError,
            subprocess.SubprocessError) as exc:
        return failed(f"AISBench 基线 {mode} 未通过：{exc}。请核对派单和原生证据后恢复；不兼容时更换测试环境",
                      ERROR_CONTRACT,
                      metrics={"human_required": "aisbench_baseline_rejected"})


def _report_refs(report, mode):
    return ([report["perf"][0][key] for key in ("result", "normalized")] if mode == "perf"
            else report["accuracy"]["evidence"])


def register(registry, deps):
    registry.register(PERF, lambda context: execute(context, deps, "perf"))
    registry.register(GPQA, lambda context: execute(context, deps, "acc"))
