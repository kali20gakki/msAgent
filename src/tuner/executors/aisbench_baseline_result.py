"""Project AISBench's native BASELINE evidence onto Tuner's existing metrics."""

import json
import logging
import time
from hashlib import sha256
from importlib.resources import files
from math import isfinite
from runpy import run_path

from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.event_journal import Journal
from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.hashes import digest
from tuner.executors.benchmark import MIN_STABLE_SAMPLES
from tuner.resources.aisbench_release import _cli, _read

COLLECT_POLL_INTERVAL_SEC = 2.0
_PENDING_TASK_STATES = {"NEW", "RUNNING", "EXTERNAL_READY", "READY"}


def _path(root, ref):
    if not isinstance(ref, str) or not ref:
        raise ValueError("Missing AISBench artifact reference")
    path = (root / ref).resolve(strict=True)
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f"AISBench artifact is outside its task directory: {ref}")
    return path


def _perf(stage, stage_path, params):
    window = "stable" if params["steady_state"] else "total"
    (group,) = stage["performance"]["groups"]  # One model and one synthetic dataset.
    if (group.get("stage") != window or group.get("status") != "VERIFIED"
            or type(group.get("requests")) is not int or group["requests"] < MIN_STABLE_SAMPLES):
        raise ValueError(f"AISBench did not deliver a verified {window} window with enough requests")
    evidence_path = _path(stage_path.parent, stage["performance_evidence"]["path"])
    native = _path(evidence_path.parent, group["summary_ref"])
    value = _read(native)["Output Token Throughput"][window]
    # Native summaries differ in whether the unit is in the value or column.
    throughput = float(str(value).strip().removesuffix("token/s").strip())
    if not isfinite(throughput) or throughput <= 0:
        raise ValueError("Invalid AISBench output token throughput")
    refs = [evidence_path, native]
    latency = {}
    if native.with_suffix(".csv").is_file():
        try:
            csv = _path(evidence_path.parent, str(native.with_suffix(".csv")))
            script = files("domain_agents.common").joinpath(
                "skills/tuner/aisbench-model-benchmark/scripts/parse_aisbench_result.py")
            metrics, _ = run_path(str(script))["parse_perf_csv"](csv)
            latency = {f"{axis}_median_ms": metrics[f"median_{axis}_ms"]
                       for axis in ("ttft", "tpot", "itl") if metrics.get(f"median_{axis}_ms") is not None}
            refs.append(csv)
        except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
            logging.getLogger(__name__).warning("AISBench 延迟明细无法解析，保留实测吞吐：%s", exc)
    return {"throughput_median": throughput, "metric_stage": window, "rounds": 1,
            "noise_band_pct": None, "latency": latency}, refs



def accuracy_truncation_fields(acc):
    """Extract truncation metadata and user-facing warning when >= 5% of samples are truncated."""
    ratio = acc.get("truncation_ratio")
    if type(ratio) in (float, int) and not 0 <= ratio <= 1:
        logging.getLogger(__name__).warning("GPQA 截断率不可用，保留实测精度")
        ratio = None
    reasons = acc.get("validity_reasons") or []
    if not isinstance(reasons, (list, str)):
        logging.getLogger(__name__).warning("GPQA 截断原因格式异常，保留实测精度")
        reasons = []
    over_limit = (isinstance(ratio, (int, float)) and not isinstance(ratio, bool) and ratio >= 0.05) or (
        "ACC_OUTPUT_TRUNCATED" in reasons
    )
    if not over_limit:
        return {}
    truncated = acc.get("truncated_samples")
    num_samples = acc.get("num_samples")
    pct = f"{ratio * 100:.1f}%" if isinstance(ratio, (int, float)) and not isinstance(ratio, bool) else ">=5%"
    count = f"（{truncated}/{num_samples}）" if isinstance(truncated, int) and isinstance(num_samples, int) else ""
    fields = {
        "truncation_warning": (
            f"精度评测有 {pct}{count} 的case输出被截断，5%以上的case是无效的，"
            "应该提高YAML中 aisbench.accuracy_max_out_len 的值"
        )
    }
    if isinstance(ratio, (int, float)) and not isinstance(ratio, bool):
        fields["truncation_ratio"] = ratio
    if isinstance(truncated, int) and not isinstance(truncated, bool):
        fields["truncated_samples"] = truncated
    return fields


def _accuracy(stage, stage_path, params):
    acc = stage["accuracy"]
    value = acc.get("value")
    if (acc.get("dataset") != "gpqa_diamond" or acc.get("num_samples") != 198
            or acc.get("dataset_samples") != 198 or acc.get("subset") is not False
            or acc.get("unit") != "percent" or type(value) not in {int, float} or not 0 <= value <= 100):
        raise ValueError("GPQA requires verified full-dataset results")
    evidence = _path(stage_path.parent, stage["accuracy_evidence"]["path"])
    validated = _path(evidence.parent, "validated.json")
    predictions = _path(evidence.parent, _read(validated)["predictions_ref"])
    return {"dataset": "gpqa_diamond", "accuracy_pct": value, "num_samples": 198,
            "max_out_len": params["max_out_len"],
            **accuracy_truncation_fields(acc)}, [evidence, validated, predictions]


def collect(config, deadline, delivery, runtime, node, mode, task_id, service, params, *, retain):
    doc, (metrics,), refs = collect_cases(config, deadline, delivery, runtime, node, mode, task_id,
                                          service, params, retain=retain)
    return doc, metrics, refs


def collect_cases(config, deadline, delivery, runtime, node, mode, task_id, service, params, *, retain, case_ids=None, pending_cleanup=False):
    binding = _read(config)["tasks"][task_id]
    # 解释器契约：新派单把 python 收编到顶层 envs（top_input 校验明确禁止
    # 节点声明 python），旧派单仍在节点上声明。收账只做"声明过才比对"——
    # 缺省不假设节点带 python（真机实锤：KeyError 'python' 打挂 aisbench-collect，
    # 派生证据丢了 source_binding，连带把 kernel 的合法交付卡死在封条上）。
    declared_python = node.get("python")
    if (binding.get("self") is not True or binding.get("root") != str(runtime)
            or binding.get("task_root") != str(delivery) or binding.get("host") != node["host"]
            or binding.get("allowed_root") != node["allowed_root"]
            or (declared_python is not None and binding.get("python") != declared_python)):
        raise ValueError("AISBench control entry does not match the frozen task")
    while True:
        doc = _cli(config, deadline, "task-summary", "--task-ref", task_id)
        summary = doc["summary"]
        if doc.get("schema_version") != "task-summary/1":
            logging.getLogger(__name__).warning("AISBench task-summary 版本差异，按原生记录收账")
        task = summary.get("task")
        if not isinstance(task, dict) or not task.get("id"):
            logging.getLogger(__name__).warning("AISBench 摘要缺少任务 ID，按绑定的原生流水和结果核对")
        elif task["id"] != task_id:
            raise ValueError("AISBench task-summary does not match the frozen task")
        state = summary["state"]
        journal = _path(runtime, "task.jsonl")
        events = Journal(runtime, task_id).events
        # 真源＝runtime 侧 journal 与原生 results。交付根摘要由 agent 会话写，
        # 目录形态逐 run 漂移，身份与证据一律不取自它。
        completed = [event for event in events if event["type"] == "evaluation.completed"]
        # 非终态＝评测还在跑，不能把「还没有 completed 事件」当成契约违规。
        if state.get("task_state") not in _PENDING_TASK_STATES:
            break
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(
                f"AISBench task {task_id} did not reach a terminal state before the deadline"
            )
        time.sleep(min(COLLECT_POLL_INTERVAL_SEC, remaining))
    if case_ids is None:
        if len(completed) != 1:
            raise ValueError("AISBench baseline requires one evaluation case")
        case_ids = [event["data"].get("case_id") for event in completed]
    by_case = {event["data"].get("case_id"): event for event in completed}
    if len(completed) != len(case_ids) or set(by_case) != set(case_ids):
        raise ValueError("AISBench results do not match the frozen evaluation cases")

    def boundary_ref(boundary):
        """出：journal boundary 指认的 runtime 原生摘要路径；result_ref 必须落在
        runtime 根内且是完整原生件——真源校验从这里开始，交付根不参与。"""
        ref = boundary["data"].get("result_ref") or ""
        return _path(runtime, ref)

    cleanup_warning = None
    if retain:
        try:
            deployed = _read(runtime / "service.json")
        except (OSError, ValueError, RecursionError):
            deployed = None
        if not isinstance(deployed, dict):
            deployed = {}
        release_events = [event for event in events if event["type"] == "release.completed"]
        released = bool(release_events) or aisbench_service_released(runtime)
        if (deployed.get("ownership") != "owned" or deployed.get("service_id") != service["service_id"]
                or deployed.get("endpoint") != service["endpoint"]
                or any(deployed.get(k) != service[k] for k in ("model",) if k in service and deployed.get(k))
                or released or state.get("task_state") != "EVALUATED" or state.get("offline") is True):
            cleanup_warning = "AISBench 原服务保留状态未确认，仍按原生证据收账"
    elif pending_cleanup and state.get("task_state") == "EVALUATED" and state.get("offline") is not True:
        if state.get("source") != "get-status" or state.get("operation_id"):
            raise ValueError("AISBench evaluation has not reached its terminal state")
    else:
        if (state.get("task_state") != "CANCELLED" or state.get("operation_id")
                or state.get("offline") is not True or not events
                or events[-1]["type"] != "operation.cancelled" or events[-1]["data"].get("cleanup_status") != "VERIFIED"):
            cleanup_warning = "AISBench 评测会话未确认清理，保留现场并继续收账"
        phases = summary.get("phases")
        if not pending_cleanup and not (isinstance(phases, list) and any(
            isinstance(p, dict) and p.get("name") == "stop-runtime" and p.get("status") == "succeeded"
            for p in phases
        )):
            cleanup_warning = "AISBench 摘要缺少停机确认，保留已完成的原生测量"
    if cleanup_warning:
        logging.getLogger(__name__).warning("%s", cleanup_warning)
    measurements, refs = [], [journal]
    for case_id in case_ids:
        boundary = by_case[case_id]
        metrics, artifacts = _case_result(boundary, boundary_ref(boundary),
                                          delivery, runtime, mode, task_id, service, params)
        if cleanup_warning:
            metrics.setdefault("warnings", []).append(cleanup_warning)
        if pending_cleanup:
            # Post-run verification binds the completed eval to its submission.
            # Re-reading the journal later can observe a different retry.
            operation = boundary["operation_id"]
            if not any(e["type"] == "command.accepted" and e["data"].get("kind") == "eval"
                       and e["operation_id"] == operation for e in events):
                raise ValueError("Native evaluation journal does not match the frozen work order")
            metrics["aisbench_operation_id"] = operation
        if len(case_ids) > 1:
            metrics.update(case_id=case_id, evidence_refs=[str(path) for path in artifacts])
        measurements.append(metrics)
        refs.extend(artifacts)
    return doc, measurements, refs


def aisbench_service_released(runtime):
    """出：runtime 登记的服务是否已被释放（release 回执在且指认同一服务）。"""
    receipt = runtime / "tuner-release-confirmed.json"
    try:
        data = json.loads(receipt.read_bytes())
    except (OSError, ValueError):
        return False
    return isinstance(data, dict) and data.get("task_state") == "RELEASED"


def _plan_service(delivery, task_id):
    """出：评测任务冻结 plan 登记的 service 块；不在场或读不了时 None。

    prepare-inputs/plan.json 由 CLI 在冻结链落笔，是「这次评测以为自己在
    测谁」的任务侧登记；柄与派单不一致时以它的 endpoint+model 判物理等价。
    """
    plan_path = delivery / "prepare-inputs" / "plan.json"
    try:
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    service = plan.get("service")
    return service if isinstance(service, dict) else None


def _same_physical_service(left, right):
    """出：两个服务登记是否指同一物理服务（单机同端口多址形态按端口+模型调和）。

    真机实锤（verify-gpqa-resume FINAL_BENCH）：单机 run 的 vllm 绑定
    127.0.0.1 时，本容器内同一套接字同时可经回环与容器网卡 IP（192.168.0.29）
    访问——派单面按 aisbench_args.host 写 127.0.0.1，评测任务的冻结 plan 按
    CLI 现场探测写容器 IP。地址字面不同、端口与模型相同＝同一监听套接字。
    仅在**端口与模型全等**时按同机多址放行；端口或模型任一不等＝物理漂移
    照拒。端口等是单机形态的强约束（PD 多实例同模型不同端口不在此列，PD
    的 deployment 面走 _deployed_identity 柄全等路径）。
    """
    if not isinstance(left, dict) or not isinstance(right, dict):
        return False
    left_url, right_url = left.get("endpoint"), right.get("endpoint")
    if not isinstance(left_url, str) or not isinstance(right_url, str):
        return False
    from urllib.parse import urlsplit

    left_parts, right_parts = urlsplit(left_url), urlsplit(right_url)
    return (left_parts.port == right_parts.port
            and left.get("model") == right.get("model")
            and bool(left_parts.port))


def _matches_generation_kwargs(expected, actual, task):
    if not isinstance(expected, dict) or not isinstance(actual, dict):
        return expected == actual
    if any(actual.get(key) != value for key, value in expected.items()):
        return False
    if all(key in expected for key in actual):
        return True
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.tasks import SUPPORTED_TASKS

    defaults = (SUPPORTED_TASKS.get(str(task)) or {}).get("default_generation_kwargs") or {}
    return all(key in expected or (key in defaults and value == defaults[key])
               for key, value in actual.items())


def _case_result(boundary, native_path, delivery, runtime, mode, task_id, service, params):
    """从 journal boundary + runtime 原生件验账（交付根外壳不参与）。

    boundary 的 data 块由 runtime 在 ``evaluation.completed`` 落笔——它就是
    「这次评测以什么身份跑成」的权威记录；原生 stage-result 必须逐项对上它，
    再对上派单身份（service）。boundary 缺席的字段（runtime 版本间落笔面
    漂移，真机三形态实证：evaluation_type 时有时无）不参与比对——原生件的
    同名字段与派单 mode/service 才是判定面，「缺席≠漂移」与验账纪律同源。
    """
    validity = "performance_validity" if mode == "perf" else "accuracy_validity"
    data = boundary["data"]
    if (data.get("execution_status") != "SUCCEEDED"
            or (data.get("evidence_status") is not None and data.get("evidence_status") != "COMPLETE")
            or data.get(validity) != "VERIFIED"
            or (data.get("evaluation_type") or mode) != mode):
        raise ValueError(f"AISBench {mode} evidence is not verified for the original service")
    if data.get("service_id") != service["service_id"]:
        plan = _plan_service(delivery, task_id)
        if not _same_physical_service(plan, service):
            raise ValueError(f"AISBench {mode} evidence is not verified for the original service")
    native = _read(native_path)
    if native.get("operation_id") != boundary["operation_id"] or native.get("task_id") != task_id:
        raise ValueError("AISBench evaluation summary does not match the native operation")
    # Agent summaries are diagnostic copies. Native operation and receipt own identity.
    native_status = None
    for copy in delivery.rglob("stage-result.json"):
        try:
            block = _read(copy).get("native_status")
        except (OSError, ValueError, AttributeError):
            continue
        if isinstance(block, dict) and "service_id" in block:
            native_status = block
            break
    recorded = native_status.get("service_id") if isinstance(native_status, dict) else None
    if recorded not in (None, native.get("service_id")):
        logging.getLogger(__name__).warning("AISBench 交付摘要 service_id 不一致，沿用原生回执")
    checksum = sha256(native_path.read_bytes()).hexdigest()
    mismatches = [k for k in ("service_id", "case_id", "evaluation_type")
                  if data.get(k) is not None and native.get(k) != data.get(k)]
    if (checksum != data.get("result_sha256") or mismatches
            or native.get(validity) != data.get(validity)):
        raise ValueError(f"AISBench evaluation evidence does not match its native receipt"
                         f"（漂移字段：{mismatches or 'checksum/validity'}）")
    load = native.get("actual_load") or {}
    if mode == "perf" and isinstance(load, dict):
        load = load.get("planned")
    if not isinstance(load, dict):
        load = {}
    drift = [k for k, v in params.items() if k != "generation_kwargs" and load.get(k) != v]
    if mode == "acc" and "num_prompts" in load:
        drift.append("num_prompts")
    if mode == "acc" and "generation_kwargs" in params:
        accuracy = native.get("accuracy")
        task = accuracy.get("task") if isinstance(accuracy, dict) else None
        if not _matches_generation_kwargs(params["generation_kwargs"], load.get("generation_kwargs"), task):
            drift.append("generation_kwargs")
    metrics, artifacts = (_perf if mode == "perf" else _accuracy)(native, native_path, params)
    if mode == "perf" and metrics["metric_stage"] == "total":
        requests = native["performance"]["groups"][0]["requests"]
        if requests != params.get("formal_requests"):
            drift.append(f"formal_requests (实测 {requests})")
    if drift:
        warning = "AISBench 负载与冻结值不一致，保留原生实测值：" + "、".join(drift)
        logging.getLogger(__name__).warning("%s", warning)
        metrics["warnings"] = [warning]
        if mode == "acc":
            limit = load.get("max_out_len")
            if type(limit) is int and limit > 0:
                metrics["max_out_len"] = limit
    return metrics, [native_path, *artifacts]
