"""Project AISBench's native BASELINE evidence onto Tuner's existing metrics."""

from hashlib import sha256
from importlib.resources import files
from math import isfinite
from runpy import run_path

from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.event_journal import Journal
from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.hashes import digest
from tuner.executors.benchmark import MIN_STABLE_SAMPLES
from tuner.resources.aisbench_release import _cli, _read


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
            or type(group.get("requests")) is not int or group["requests"] < MIN_STABLE_SAMPLES
            or (window == "total" and group["requests"] != params["formal_requests"])):
        raise ValueError(f"AISBench did not deliver a verified {window} window with enough requests")
    evidence_path = _path(stage_path.parent, stage["performance_evidence"]["path"])
    native = _path(evidence_path.parent, group["summary_ref"])
    value = _read(native)["Output Token Throughput"][window]
    if not isinstance(value, str) or not value.endswith(" token/s"):
        raise ValueError("AISBench output token throughput must be in token/s")
    throughput = float(value.removesuffix(" token/s"))
    if not isfinite(throughput) or throughput <= 0:
        raise ValueError("Invalid AISBench output token throughput")
    refs = [evidence_path, native]
    latency = {}
    if native.with_suffix(".csv").is_file():
        csv = _path(evidence_path.parent, str(native.with_suffix(".csv")))
        script = files("domain_agents.common").joinpath(
            "skills/tuner/aisbench-model-benchmark/scripts/parse_aisbench_result.py")
        metrics, _ = run_path(str(script))["parse_perf_csv"](csv)
        latency = {f"{axis}_median_ms": metrics[f"median_{axis}_ms"]
                   for axis in ("ttft", "tpot", "itl") if metrics.get(f"median_{axis}_ms") is not None}
        refs.append(csv)
    return {"throughput_median": throughput, "metric_stage": window, "rounds": 1,
            "noise_band_pct": None, "latency": latency}, refs



def accuracy_truncation_fields(acc):
    """Extract truncation metadata and user-facing warning when >= 5% of samples are truncated."""
    ratio = acc.get("truncation_ratio")
    reasons = acc.get("validity_reasons") or []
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
            "max_out_len": params["max_out_len"]}, [evidence, validated, predictions]


def collect(config, deadline, delivery, runtime, node, mode, task_id, service, params, *, retain):
    doc, (metrics,), refs = collect_cases(config, deadline, delivery, runtime, node, mode, task_id,
                                          service, params, retain=retain)
    return doc, metrics, refs


def collect_cases(config, deadline, delivery, runtime, node, mode, task_id, service, params, *, retain, case_ids=None, pending_cleanup=False):
    binding = _read(config)["tasks"][task_id]
    if (binding.get("self") is not True or binding.get("root") != str(runtime)
            or binding.get("task_root") != str(delivery) or binding.get("host") != node["host"]
            or binding.get("allowed_root") != node["allowed_root"] or binding.get("python") != node["python"]):
        raise ValueError("AISBench control entry does not match the frozen task")
    doc = _cli(config, deadline, "task-summary", "--task-ref", task_id)
    summary = doc["summary"]
    if doc.get("schema_version") != "task-summary/1" or summary["task"].get("id") != task_id:
        raise ValueError("AISBench task-summary does not match the frozen task")
    state = summary["state"]
    journal = _path(runtime, "task.jsonl")
    events = Journal(runtime, task_id).events
    if retain:
        deployed = summary.get("service") or {}
        if (deployed.get("status") != "succeeded" or summary["cleanup"].get("status") != "NOT_REQUESTED"
                or state.get("task_state") != "EVALUATED" or state.get("offline") is True
                or state.get("operation_id") or state.get("source") != "get-status"
                or deployed.get("endpoint") != service["endpoint"]
                or any(k in deployed and deployed[k] != service[k] for k in ("service_id", "model"))):
            raise ValueError("AISBench did not retain the original service and its runtime")
    elif pending_cleanup and state.get("task_state") == "EVALUATED" and state.get("offline") is not True:
        if state.get("source") != "get-status" or state.get("operation_id"):
            raise ValueError("AISBench evaluation has not reached its terminal state")
    else:
        if (state.get("task_state") != "CANCELLED" or state.get("operation_id")
                or state.get("offline") is not True or not events
                or events[-1]["type"] != "operation.cancelled" or events[-1]["data"].get("cleanup_status") != "VERIFIED"
                or (not pending_cleanup and next((p["status"] for p in summary["phases"]
                                                      if p["name"] == "stop-runtime"), None) != "succeeded")):
            raise ValueError("AISBench did not finish cleaning up the evaluation session")
    operations = [item for item in summary["operations"] if item["kind"] == "eval"]
    completed = [event for event in events if event["type"] == "evaluation.completed"]
    by_case = {item["summary"].get("case_id"): item for item in operations}
    if case_ids is None:
        if len(operations) != 1:
            raise ValueError("AISBench baseline requires one evaluation case")
        case_ids = list(by_case)
    if len(operations) != len(case_ids) or set(by_case) != set(case_ids) or len(completed) != len(case_ids):
        raise ValueError("AISBench results do not match the frozen evaluation cases")

    def native_id(operation):
        """出：stage 摘要里的原生 operation_id——真源在文件内嵌字段。

        task-summary 的 ``operation_id`` 取自交付根目录名；aisbench-agent 会话
        按 ``<kind>-<operation_id>`` 约定建目录（区分 deploy/eval 摘要），外壳
        带前缀而内嵌 id 永远是裸值。真机 1.95 实证（eval-7653…/journal 7653…）：
        按目录名比对集合必然不等。读不到内嵌值（旧摘要）退回目录名。
        """
        try:
            receipt = _read(_path(delivery, operation["evidence_ref"]))
            value = receipt.get("operation_id")
            if isinstance(value, str) and value:
                return value
        except (OSError, ValueError, KeyError):
            pass
        return operation["operation_id"]

    by_operation = {event["operation_id"]: event for event in completed}
    if set(by_operation) != {native_id(item) for item in operations}:
        raise ValueError("AISBench operation summaries do not match the native evaluations")
    measurements, refs = [], [journal]
    for case_id in case_ids:
        operation = by_case[case_id]
        boundary = by_operation[native_id(operation)]
        # task-summary 的 eval 摘要不携带 service_id（agent 拷贝形态两变：前缀
        # 目录名、service_id 落在 native_status 块）——真源从 journal boundary
        # 与原生 result 取，目录名与摘要外壳不参与身份判定
        validity = "performance_validity" if mode == "perf" else "accuracy_validity"
        identity = {"case_id": boundary["data"]["case_id"],
                    "service_id": boundary["data"]["service_id"],
                    "evaluation_type": boundary["data"].get("evaluation_type") or operation["summary"].get("evaluation_type"),
                    validity: boundary["data"].get(validity)}
        metrics, artifacts = _case_result(operation, boundary, identity,
                                          delivery, runtime, mode, task_id, service, params)
        if len(case_ids) > 1:
            metrics.update(case_id=case_id, evidence_refs=[str(path) for path in artifacts])
        measurements.append(metrics)
        refs.extend(artifacts)
    return doc, measurements, refs


def _case_result(operation, boundary, identity, delivery, runtime, mode, task_id, service, params):
    validity = "performance_validity" if mode == "perf" else "accuracy_validity"
    info = operation["summary"]
    if (operation["status"] != "succeeded" or info.get("evidence_status") != "COMPLETE"
            or info.get(validity) != "VERIFIED" or identity["service_id"] != service["service_id"]
            or identity["evaluation_type"] != mode):
        raise ValueError(f"AISBench {mode} evidence is not verified for the original service")
    receipt_path = _path(delivery, operation["evidence_ref"])
    receipt = _read(receipt_path)
    # operation_id 真源在摘要内嵌字段；目录名外壳（agent 按 <kind>-<id> 建目录）
    # 只作 evidence_ref 定位，比对一律用内嵌裸值
    native_operation = receipt.get("operation_id") if isinstance(
        receipt.get("operation_id"), str) and receipt.get("operation_id") else operation["operation_id"]
    if (boundary["operation_id"] != native_operation or identity["case_id"] != info["case_id"]
            or receipt.get("node_root") != str(runtime)
            or receipt.get("artifact_ref") != boundary["data"]["result_ref"]):
        raise ValueError("AISBench evaluation summary does not match the native operation")
    native_path = _path(runtime, boundary["data"]["result_ref"])
    native = _read(native_path)
    # Accept both publishers of the same native JSON (owned and external).
    checksum = sha256(native_path.read_bytes()).hexdigest()
    if (checksum != receipt.get("sha256") or digest(native) != boundary["data"]["result_sha256"]
            or native.get("task_id") != task_id or native.get("operation_id") != native_operation
            or any(native.get(k) != identity[k] for k in ("service_id", "case_id", "evaluation_type"))
            or native.get(validity) != identity[validity]):
        raise ValueError("AISBench evaluation evidence does not match its native receipt")
    load = native["actual_load"]
    if mode == "perf":
        load = load["planned"]
    if any(load.get(key) != value for key, value in params.items()) or (mode == "acc" and "num_prompts" in load):
        raise ValueError("AISBench changed the frozen workload")
    metrics, artifacts = (_perf if mode == "perf" else _accuracy)(native, native_path, params)
    return metrics, [receipt_path, native_path, *artifacts]
