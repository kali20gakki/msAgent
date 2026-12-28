"""User YAML contract, separate from derived runtime plans and historical runs."""
from __future__ import annotations

import copy
import math


RETIRED = {
    "bench": "use aisbench.perf; old values did not control current measurements",
    "profiling": "Kernel owns profiling-task.json and collection windows",
    "with_profiler_config": "Kernel adds profiler-config internally",
    "profiler_output_dir": "Kernel owns task-local profiling output",
    "tuning": "use kernel",
    "runtime": "use envs.cli_runtime",
    "serving": "use envs.aisbench_env",
    "aisbench.python": "use envs.aisbench_env.python",
    "aisbench.env_cmd": "use an explicit envs.aisbench_env.python",
    "aisbench.tester": "tester runtime is derived from envs",
    "aisbench.golden_dataset": "use gpqa_dataset_dir for GPQA; custom data remains a separate task input",
    "aisbench.work_dir": "outputs are managed by the run/task directory",
    "deployment.lease_seconds": "use round_budget/time_budget for budgets",
    "knowledge.required": "use knowledge.enabled",
    "knowledge.selfcheck": "selfcheck path is internal",
    "knowledge.audit": "audit path is internal",
    "deployment.nodes[].python": "node runtime is derived from envs",
    "deployment.nodes[].serving_python": "serving runtime is derived from envs",
    "kernel.goal_throughput_pct": "removed with the judge-to-goal pipeline; Kernel stops on round/time/candidates/no_gain conditions",
    "kernel.op_gain_threshold_pct": "no current Kernel consumer; local acceptance uses the trial contract",
    "kernel.accuracy_suite_error_codes": "no current Kernel consumer; declare suite errors in the operator test contract",
    "kernel.baseline_max_age_hours": "no current Kernel consumer",
    "kernel.env_tolerances": "no current Kernel consumer; environment comparison uses frozen evidence",
    "aisbench.perf_warmup_rounds": "fixed measurement rule; not configurable",
    "aisbench.accuracy_rounds": "fixed measurement rule; not configurable",
    "aisbench.accuracy_outlier_pct": "fixed measurement rule; not configurable",
    "aisbench.accuracy_outlier_spread_ratio": "fixed measurement rule; not configurable",
}

TOP = {
    "model_path", "served_model_name", "tokenizer", "port", "npu_devices",
    "tensor_parallel_size", "soc", "vllm_ascend_root", "vllm_root", "torch_npu_python",
    "extra_serve_args", "envs", "serve_args", "aisbench", "deployment", "kernel",
    "optix", "knowledge", "round_budget", "time_budget", "token_budget",
}
KEYS = {
    "envs": {"cli_runtime", "aisbench_env"},
    "envs.cli_runtime": {"python"},
    "envs.aisbench_env": {"python", "environment"},
    "serve_args": {"dtype", "gpu_memory_utilization", "max_model_len", "max_num_batched_tokens", "max_num_seqs", "block_size"},
    "aisbench": {"gpqa_dataset_dir", "model_path", "accuracy_max_out_len", "accuracy_api_mode", "accuracy_task", "trust_remote_code", "accuracy_generation_kwargs", "performance_metric_stage", "post_run_accuracy_timeout_seconds", "post_run_performance_timeout_seconds", "pd_guard_root", "model_sync", "perf", "perf_rounds", "noise_band_limit_pct", "accuracy_drift_threshold_pp"},
    "aisbench.perf": {"input_len", "output_len", "batch_size", "num_prompts", "num_warmups", "request_rate", "seed", "temperature", "timeout_sec", "shared_prefix_ratio"},
    "optix": {"search_trials", "allow_concurrency_search", "forbidden_changes", "ttft_limit_ms", "tpot_limit_ms", "metrics_enabled", "metrics_interval_seconds"},
    "knowledge": {"enabled", "root"},
    "round_budget": {"total_rounds", "weights", "exact_rounds"},
    "time_budget": {"total_minutes", "weights", "exact_minutes"},
    "token_budget": {"total_tokens", "metric"},
    "kernel": {"max_rounds", "no_gain_rounds", "no_gain_pct", "cann_auto_clone", "candidate_readmission_ban", "health_timeout_sec"},
    "deployment": {"schema_version", "mechanism", "health_timeout_seconds", "interconnect", "nodes", "services", "endpoint"},
    "deployment.interconnect": {"type", "hccl"},
    "deployment.nodes[]": {"id", "host", "transport", "ssh", "container", "workspace", "cards", "runtime_device_ids", "ports", "env", "model_path", "tools", "role", "npu", "memory_gb_per_card"},
    "deployment.nodes[].ssh": {"destination", "port"},
    "deployment.nodes[].container": {"name", "id", "image"},
    "deployment.services[]": {"id", "node", "role", "argv", "env", "cwd", "cards", "ports", "readiness", "depends_on"},
    "deployment.services[].readiness": {"kind", "url", "model", "host", "port", "argv"},
    "deployment.endpoint": {"service", "host", "port", "model", "health_path"},
}


def field_issues(config: dict) -> list[str]:
    issues: list[str] = []
    if not isinstance(config, dict):
        return ["configuration must be a mapping"]

    def walk(value, path=""):
        if not isinstance(value, dict):
            if path in KEYS:
                issues.append(f"{path}: expected mapping")
            return
        allowed = TOP if not path else KEYS.get(path)
        for key, item in value.items():
            name = f"{path}.{key}" if path else str(key)
            if not isinstance(key, str):
                issues.append(f"{name}: field names must be strings")
                continue
            if name in RETIRED:
                issues.append(f"{name} removed: {RETIRED[name]}")
                continue
            elif allowed is not None and key not in allowed:
                issues.append(f"{name}: unknown configuration field")
            if name in {"deployment.nodes", "deployment.services"}:
                if not isinstance(item, list):
                    issues.append(f"{name}: expected list")
                else:
                    for entry in item:
                        walk(entry, name + "[]")
            elif name in KEYS:
                if name not in {"round_budget", "time_budget", "token_budget"} or item is not None:
                    walk(item, name)
            elif name == "aisbench.accuracy_generation_kwargs":
                if not isinstance(item, dict):
                    issues.append(f"{name}: expected mapping")
                elif "temperature" in item and (type(item["temperature"]) not in (int, float) or not math.isfinite(item["temperature"])):
                    issues.append(f"{name}.temperature: expected finite number")
            elif name == "envs.aisbench_env.environment":
                if not isinstance(item, dict) or any(
                    not isinstance(k, str) or not isinstance(v, str) for k, v in item.items()
                ):
                    issues.append(f"{name}: expected string mapping")
            elif name in {"extra_serve_args", "optix.forbidden_changes"}:
                if item is not None and (not isinstance(item, list) or any(not isinstance(v, str) for v in item)):
                    issues.append(f"{name}: expected a list of strings")
            elif name in {"port", "tensor_parallel_size", "aisbench.accuracy_max_out_len", "serve_args.max_model_len", "serve_args.max_num_batched_tokens", "serve_args.max_num_seqs", "serve_args.block_size", "aisbench.perf.num_prompts", "aisbench.perf.batch_size", "aisbench.perf.input_len", "aisbench.perf.output_len"}:
                if type(item) is not int or item < 1:
                    issues.append(f"{name}: expected positive integer")
            elif name == "aisbench.perf_rounds":
                if type(item) is not int or item < 3:
                    issues.append(f"{name}: expected integer >= 3")
            elif name in {"aisbench.noise_band_limit_pct", "aisbench.accuracy_drift_threshold_pp"}:
                if type(item) not in (int, float) or not math.isfinite(item) or item <= 0:
                    issues.append(f"{name}: expected positive finite number")
            elif name in {"optix.ttft_limit_ms", "optix.tpot_limit_ms"}:
                if item is not None and (type(item) not in (int, float) or not math.isfinite(item) or item <= 0):
                    issues.append(f"{name} must be a positive number of milliseconds or null")
            elif name == "optix.metrics_enabled":
                if type(item) is not bool:
                    issues.append(f"{name}: expected boolean")
            elif name == "optix.metrics_interval_seconds":
                if type(item) not in (int, float) or not math.isfinite(item) or item <= 0:
                    issues.append(f"{name}: expected finite positive seconds")
            elif name == "kernel.health_timeout_sec":
                if item is not None and (type(item) is not int or item < 1):
                    issues.append(f"{name}: expected positive integer seconds or null")
            elif name in {"aisbench.perf.seed", "aisbench.perf.num_warmups"}:
                if type(item) is not int or item < 0:
                    issues.append(f"{name}: expected nonnegative integer")
            elif name in {"serve_args.gpu_memory_utilization", "aisbench.perf.request_rate", "aisbench.perf.temperature", "aisbench.perf.shared_prefix_ratio"}:
                if type(item) not in (int, float) or not math.isfinite(item):
                    issues.append(f"{name}: expected finite number")
            elif name in {"model_path", "served_model_name", "tokenizer", "npu_devices", "soc", "vllm_ascend_root", "vllm_root", "torch_npu_python", "serve_args.dtype", "aisbench.model_path", "aisbench.gpqa_dataset_dir", "envs.cli_runtime.python", "envs.aisbench_env.python"}:
                if item is not None and not isinstance(item, str):
                    issues.append(f"{name}: expected string")

    walk(config)
    return issues


TEMPERATURE_SECTIONS = ("perf", "accuracy_generation_kwargs")


def fix_setup_temperatures(config: dict) -> list[dict]:
    """Pin temperatures only in setup drafts. Runtime YAML can override GPQA sampling."""
    aisbench = config.get("aisbench")
    changes = []
    if not isinstance(aisbench, dict):
        return changes
    for section in TEMPERATURE_SECTIONS:
        params = aisbench.get(section)
        if not isinstance(params, dict):
            continue
        old = params.get("temperature")
        if type(old) is int and old == 0:
            continue
        params["temperature"] = 0
        changes.append({"field": f"aisbench.{section}.temperature", "value": old, "action": "Setup fixes temperature at 0"})
    return changes


def migrate(config: dict) -> tuple[dict, list[dict]]:
    """Remove obsolete inputs in a new copy; never infer workload from dead fields."""
    result = copy.deepcopy(config)
    report = []

    def walk(value, path=""):
        if not isinstance(value, dict):
            return
        for key in list(value):
            name = f"{path}.{key}" if path else str(key)
            if name in RETIRED:
                report.append({"field": name, "value": value.pop(key), "action": RETIRED[name]})
            elif isinstance(value[key], list) and name in {"deployment.nodes", "deployment.services"}:
                for entry in value[key]:
                    walk(entry, name + "[]")
            elif name in KEYS:
                walk(value[key], name)
    walk(result)
    report.extend(fix_setup_temperatures(result))
    return result, report
