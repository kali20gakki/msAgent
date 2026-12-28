"""Deterministic draft generation. Inputs are facts/recommendations, not shell code."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path, PurePosixPath

from .contract import TEMPERATURE_SECTIONS, field_issues, fix_setup_temperatures
from . import budget, checks
from .checks import GENERATED_ARGS, TRUSTED_MODEL_ID, _parse_extra_args

SKILL = Path(__file__).resolve().parents[2]
MIN_ACC = 8192
PROBE_MAX_AGE = timedelta(hours=24)


def evidence_issue(value, now):
    try:
        captured = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if captured.utcoffset() is None:
            raise ValueError("missing timezone")
    except (AttributeError, ValueError):
        return "use an ISO 8601 timestamp with a timezone"
    if captured > now + timedelta(minutes=5):
        return "probe timestamp is in the future; check target clock"
    if now - captured > PROBE_MAX_AGE:
        return "probe is older than 24 hours; refresh the lightweight evidence"
    return None


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def positive(value):
    return type(value) is int and value > 0


def merge(base, update):
    out = copy.deepcopy(base)
    for key, value in update.items():
        out[key] = merge(out[key], value) if isinstance(out.get(key), dict) and isinstance(value, dict) else copy.deepcopy(value)
    return out


def leaves(value, path=""):
    for key, item in value.items():
        name = f"{path}.{key}" if path else key
        if isinstance(item, dict):
            yield from leaves(item, name)
        else:
            yield name, item


def inspect(intent):
    if not isinstance(intent, dict) or not isinstance(intent.get("config", {}), dict):
        return {"errors": ["intent/config must be mappings"], "missing": [], "status": "needs_input"}
    errors = field_issues(intent.get("config", {}))
    missing = []
    for key in ("detected", "recommendation", "facts", "prompt_budget", "placement", "pd_recipe"):
        if key in intent and not isinstance(intent[key], dict):
            errors.append(f"{key}: expected mapping")
    for key in ("detected", "recommendation"):
        if isinstance(intent.get(key), dict):
            errors.extend(field_issues(intent[key]))
    if errors:
        return {"errors": errors, "missing": missing, "status": "needs_input"}
    aisbench = intent.get("config", {}).get("aisbench", {})
    for section in TEMPERATURE_SECTIONS:
        if aisbench.get(section, {}).get("temperature", 0) != 0:
            errors.append(f"aisbench.{section}.temperature must be 0; remove the override or set it to 0")
    topology = intent.get("topology")
    if topology not in ("colocated", "pd"):
        missing.append("topology: colocated or pd (one/two nodes)")
    if intent.get("benchmark_scenario") not in (None, "general_decode", "long_cot", "prefill_long_context"):
        errors.append("benchmark_scenario: expected general_decode, long_cot or prefill_long_context")
    targets = intent.get("targets") or []
    if not isinstance(targets, list) or any(not isinstance(n, dict) for n in targets):
        return {"errors": ["targets must be a list of objects"], "missing": [], "status": "needs_input"}
    if not targets or len(targets) > (2 if topology == "pd" else 1):
        missing.append("targets: explicit host and container identities")
    ids = set()
    for node in targets:
        name = node.get("id", "?")
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", name) or name in ids:
            errors.append("targets require unique safe id")
            continue
        ids.add(name)
        if type(node.get("self", False)) is not bool:
            errors.append(f"targets.{name}.self: expected boolean")
        if not isinstance(node.get("container", {}), dict):
            errors.append(f"targets.{name}.container: expected mapping")
            continue
        if not node.get("host"):
            missing.append(f"targets.{name}.host: user must provide host/IP")
        if not node.get("self") and not (node.get("container") or {}).get("name") and not (node.get("container") or {}).get("id"):
            missing.append(f"targets.{name}.container: user must provide name or id")
        if not (node.get("model_path") or intent.get("config", {}).get("model_path")):
            missing.append(f"targets.{name}.model_path: user must provide weights path")
    if not (intent.get("config", {}).get("aisbench") or {}).get("gpqa_dataset_dir"):
        missing.append("config.aisbench.gpqa_dataset_dir: user must provide, no dataset search")
    if topology == "pd" and not ({"prefill", "decode"} <= set(intent.get("placement", {}))):
        missing.append("placement.prefill/decode: user must assign nodes")
    if topology == "pd" and not intent.get("control_node"):
        missing.append("control_node: user must identify the PD control node")
    if intent.get("control_node") and (not isinstance(intent["control_node"], str) or intent["control_node"] not in ids):
        errors.append("control_node must identify a user-selected target")
    if any(not isinstance(v, str) or v not in ids for v in intent.get("placement", {}).values()):
        errors.append("placement must reference user-selected nodes")
    if topology == "pd" and intent.get("control_node"):
        local = [n.get("id") for n in targets if n.get("self") is True]
        if local != [intent["control_node"]]:
            errors.append("PD control_node must be the single self target where Tuner will run")
    if sum(bool(n.get("self")) for n in targets) > 1:
        errors.append("at most one target may be the current container")
    if any(not isinstance(v, dict) for v in intent.get("facts", {}).values()):
        errors.append("facts must map target IDs to objects")
    return {"errors": errors, "missing": missing, "status": "needs_input" if errors or missing else "complete"}


def validate(config, *, prompt_tokens=None, model_limit=None):
    errors = field_issues(config)
    warnings = []
    if errors:
        return errors, warnings
    ais = config.get("aisbench") or {}
    perf = ais.get("perf") or {}
    acc = ais.get("accuracy_max_out_len")
    if not positive(acc) or not MIN_ACC <= acc <= 32768:
        errors.append("aisbench.accuracy_max_out_len must be 8192..32768; never clamp accuracy to fit context")
    c, n = perf.get("batch_size"), perf.get("num_prompts")
    if not positive(c) or not positive(n) or n < 15 * c:
        errors.append("aisbench.perf.num_prompts must be >= 15 * batch_size")
    for key in ("input_len", "output_len"):
        if not positive(perf.get(key)):
            errors.append(f"aisbench.perf.{key} must be a positive integer")
    for key in ("seed", "num_warmups"):
        if type(perf.get(key)) is not int or perf[key] < 0:
            errors.append(f"aisbench.perf.{key} must be a nonnegative integer")
    if perf.get("temperature", 0) != 0 or perf.get("shared_prefix_ratio", 0) != 0:
        errors.append("current workflow supports temperature=0 and shared_prefix_ratio=0 only")
    rate = perf.get("request_rate", 0)
    if type(rate) not in (int, float) or not math.isfinite(rate) or rate < 0:
        errors.append("aisbench.perf.request_rate must be finite and nonnegative")
    if perf.get("timeout_sec") is not None:
        errors.append("aisbench.perf.timeout_sec is not supported across the current OptiX workflow")
    if ais.get("performance_metric_stage", "stable") != "stable":
        errors.append("setup generates steady-state comparisons; metric stage must be stable")
    envs = config.get("envs") or {}
    for name in ("cli_runtime", "aisbench_env"):
        path = (envs.get(name) or {}).get("python")
        if not isinstance(path, str) or not PurePosixPath(path).is_absolute():
            errors.append(f"envs.{name}.python requires a verified target POSIX path")
    if envs.get("cli_runtime", {}).get("python") == envs.get("aisbench_env", {}).get("python"):
        errors.append("control and serving/evaluation runtimes must be separate")
    for kind in ("accuracy", "performance"):
        key = f"post_run_{kind}_timeout_seconds"
        if key in ais and (type(ais[key]) is not int or not 1 <= ais[key] <= 86400):
            errors.append(f"aisbench.{key} must be an integer in 1..86400")
    sync = ais.get("model_sync", {})
    if not isinstance(sync, dict) or set(sync) - {"mode"} or sync.get("mode", "auto") not in ("auto", "off"):
        errors.append("aisbench.model_sync must contain only mode: auto or off")
    capacities = []
    if config.get("deployment"):
        internal = copy.deepcopy(config["deployment"])
        for node in internal.get("nodes", []):
            node["python"] = (envs.get("aisbench_env") or {}).get("python", "")
            node["serving_python"] = node["python"]
        try:
            plan, models, _ = checks.validate_recipe({"deployment": internal})
            widths = set()
            connectors = set()
            for service in models:
                args = _parse_extra_args(service["argv"][3:], reject_duplicates=True)
                cap = args.get("max-model-len")
                capacities.append(cap)
                kv = args.get("kv-transfer-config", {})
                role = "kv_producer" if service["role"] == "prefill" else "kv_consumer"
                if not isinstance(kv, dict) or kv.get("kv_role") != role or not kv.get("engine_id") or not kv.get("kv_connector"):
                    errors.append(f"{service['id']}: explicit KV connector/engine_id/role required")
                else:
                    connectors.add(kv["kv_connector"])
                width = len(service["cards"])
                widths.add(width)
                if args.get("tensor-parallel-size") != width:
                    errors.append(f"{service['id']}: TP must equal service device count")
            if len(widths) != 1 or len(connectors) != 1:
                errors.append("PD requires matching P/D device counts and KV connector")
        except (ValueError, TypeError, KeyError) as exc:
            errors.append(f"deployment: {exc}")
    else:
        args = config.get("serve_args") or {}
        capacities.append(args.get("max_model_len"))
        devices = str(config.get("npu_devices", "")).split(",")
        try:
            ids = [int(v) for v in devices]
            if len(ids) != len(set(ids)) or min(ids) < 0 or config.get("tensor_parallel_size") != len(ids):
                raise ValueError("invalid device allocation")
        except ValueError:
            errors.append("explicit unique NPU IDs must match TP; unresolved auto is not a verified config")
        mem = args.get("gpu_memory_utilization")
        if type(mem) not in (int, float) or not 0 < mem <= 1:
            errors.append("gpu_memory_utilization must be in (0,1]")
        for key in ("max_num_seqs", "max_num_batched_tokens", "block_size"):
            if not positive(args.get(key)):
                errors.append(f"serve_args.{key} must be a positive integer")
        try:
            extra = _parse_extra_args(config.get("extra_serve_args") or [], reject_duplicates=True)
            if set(extra) & (GENERATED_ARGS | {k.replace("_", "-") for k in args} | {"model"}):
                errors.append("extra_serve_args duplicates AISBench-managed flags")
            if "profiler-config" in extra:
                errors.append("BASELINE profiler config is internal to Kernel, remove it from user extra args")
        except ValueError as exc:
            errors.append(str(exc))
        if config.get("port") == checks.DEFAULT_HCCL_BASE_PORT:
            errors.append(f"HTTP port {checks.DEFAULT_HCCL_BASE_PORT} conflicts with the AISBench HCCL base port")
    try:
        if config.get("round_budget"):
            budget.options(config["round_budget"])
            if (config.get("kernel") or {}).get("max_rounds") is not None:
                errors.append("round_budget conflicts with kernel.max_rounds")
        if config.get("time_budget"):
            budget.options(config["time_budget"], time=True)
        if config.get("token_budget") is not None:
            if checks.effective_total(config, {}) is None:
                errors.append("token_budget.total_tokens is required when token_budget is set")
    except (ValueError, TypeError) as exc:
        errors.append(f"budget: {exc}")
    kernel = config.get("kernel") or {}
    for key in ("max_rounds", "no_gain_rounds"):
        if kernel.get(key) is not None and not positive(kernel[key]):
            errors.append(f"kernel.{key} must be positive or null")
    optix = config.get("optix") or {}
    if optix.get("search_trials") is not None and not positive(optix["search_trials"]):
        errors.append("optix.search_trials must be positive or null")
    if not isinstance(optix.get("forbidden_changes", []), list) or any(
        not k.strip() for k in optix.get("forbidden_changes", [])
    ):
        errors.append("optix.forbidden_changes must be a list of nonempty names")
    if type(optix.get("allow_concurrency_search", True)) is not bool:
        errors.append("optix.allow_concurrency_search must be boolean")
    checks.WARNINGS.clear()
    try:
        checks._validate_kernel(merge(checks.DEFAULT_KERNEL_ARGS, kernel))
        warnings.extend(checks.WARNINGS)
    except SystemExit:
        errors.append("kernel values fail the runtime resolver contract")
    for key in ("pd_guard_root", "model_path"):
        value = ais.get(key)
        if value is not None and (not isinstance(value, str) or not PurePosixPath(value).is_absolute()):
            errors.append(f"aisbench.{key} requires an absolute POSIX path")
    if "port" in config and not 1 <= config["port"] <= 65535:
        errors.append("port must be in 1..65535")
    if not positive(prompt_tokens):
        errors.append("prompt_tokens: provide measured GPQA prompt (chat-template or completion) maximum or a documented conservative upper bound")
    for cap in capacities:
        if not positive(cap):
            errors.append("max_model_len must be a positive integer for every model instance")
            continue
        if positive(acc) and positive(prompt_tokens) and cap < acc + max(1024, prompt_tokens) + 1024:
            errors.append("max_model_len too small for accuracy output + GPQA prompt + safety margin")
        if positive(perf.get("input_len")) and positive(perf.get("output_len")) and cap < perf["input_len"] + perf["output_len"] + 1024:
            errors.append("max_model_len too small for performance input/output + margin")
        if positive(model_limit) and cap > model_limit:
            errors.append("max_model_len exceeds verified model context limit")
    if not positive(model_limit):
        errors.append("verified model context limit is missing")
    for field in ("model_path",):
        if not isinstance(config.get(field), str) or not config[field].startswith("/"):
            errors.append(f"{field} requires a target POSIX path")
    if not isinstance(ais.get("gpqa_dataset_dir"), str) or not ais["gpqa_dataset_dir"].startswith("/"):
        errors.append("GPQA directory must be explicitly provided as a target POSIX path")
    return errors, warnings


def build(intent):
    now = datetime.now(timezone.utc)
    check = inspect(intent)
    errors, missing = check["errors"], check["missing"]
    limitations = ["Tuner will run the full preflight at startup. Setup uses static checks and recorded observations; NPU and port availability are point-in-time observations."]
    if errors:
        draft = copy.deepcopy(intent["config"]) if isinstance(intent.get("config"), dict) else {}
        fix_setup_temperatures(draft)
        return {"config": draft, "sources": {}, "errors": errors, "missing": missing, "limitations": limitations, "status": "needs_input", "context": {}, "intent_sha256": digest(intent)}
    cfg = {}
    sources = {}

    def apply(values, source, basis):
        nonlocal cfg
        cfg = merge(cfg, values)
        for key, value in leaves(values):
            sources[key] = {"source": source, "basis": basis, "value": copy.deepcopy(value)}

    aisbench_defaults = {
        **checks.DEFAULT_AISBENCH,
        "accuracy_max_out_len": MIN_ACC,
        "accuracy_generation_kwargs": {"temperature": 0},
        "performance_metric_stage": "stable",
    }
    apply({
        "serve_args": {},
        "aisbench": aisbench_defaults,
        "kernel": {"max_rounds": None, "no_gain_rounds": 3, "no_gain_pct": 0.0,
                   "cann_auto_clone": True, "health_timeout_sec": 3600},
        "optix": {"search_trials": 15, "allow_concurrency_search": True},
    }, "default", "setup defaults")
    recipe_id = intent.get("recipe_id")
    recipe = None
    if recipe_id:
        path = SKILL / "references/recipes.json"
        recipes = json.loads(path.read_text(encoding="utf-8"))
        recipe = next((r for r in recipes if r["id"] == recipe_id), None)
        if recipe is None:
            errors.append("unknown recipe_id")
        else:
            if recipe["topology"] != intent.get("topology"):
                errors.append("recipe topology does not match user intent")
            if intent.get("model_id") not in recipe["models"]:
                errors.append("recipe model identity does not match explicit model_id")
            apply(recipe["config"], "recipe", {"id": recipe_id, "reference": recipe["reference"], "scope": recipe["scope"]})
    recommendation = intent.get("recommendation", {})
    if recommendation:
        if not intent.get("recommendation_basis"):
            missing.append("recommendation_basis: official URL/version or local experience and applicability evidence")
        errors.extend(field_issues(recommendation))
        if set(recommendation) - {"serve_args", "extra_serve_args", "aisbench"} or (
            set(recommendation.get("aisbench", {})) - {"perf", "accuracy_max_out_len", "accuracy_api_mode", "accuracy_task", "trust_remote_code", "accuracy_generation_kwargs", "performance_metric_stage"}
        ):
            errors.append("recommendation may only set serving/perf strategy; cannot change user target/path/runtime")
        apply(recommendation, "recommendation", intent.get("recommendation_basis"))
    scenario = intent.get("benchmark_scenario")
    if scenario:
        reference = f"references/bench/references/perf/scenarios/{scenario}.json"
        workload = json.loads((SKILL / reference).read_text(encoding="utf-8"))
        apply({"aisbench": {"perf": {
            "input_len": workload["input_tokens"], "output_len": workload["output_tokens"],
            "request_rate": workload["request_rate"],
        }}}, "recipe", reference)
    detected = intent.get("detected", {})
    if set(detected) - {"envs", "npu_devices", "port", "soc", "tensor_parallel_size", "torch_npu_python", "vllm_root", "vllm_ascend_root", "tokenizer"}:
        errors.append("detected contains unsupported target overrides")
    errors.extend(field_issues(detected))
    apply(detected, "detected", "environment evidence supplied in intent.facts")
    apply(intent.get("config", {}), "user", "explicit user configuration")
    for change in fix_setup_temperatures(cfg):
        sources[change["field"]] = {"source": "calculated", "basis": change["action"], "value": 0}
    targets = intent.get("targets") or []
    control_target = next((t for t in targets if t.get("id") == intent.get("control_node")), targets[0] if targets else {})
    if not cfg.get("model_path") and control_target.get("model_path"):
        apply({"model_path": control_target["model_path"]}, "user", "control target model_path")
    if cfg.get("model_path") and not cfg.get("served_model_name"):
        apply({"served_model_name": PurePosixPath(cfg["model_path"]).name}, "calculated", "model path basename")
    acc = cfg["aisbench"]["accuracy_max_out_len"]
    perf = cfg["aisbench"]["perf"]
    prompt = intent.get("prompt_budget") or {}
    prompt_tokens = prompt.get("tokens")
    if not prompt.get("basis") or prompt.get("kind") not in {"measured", "conservative"}:
        missing.append("prompt_budget.kind/basis: real template measurement or sourced conservative bound")
    # Check the proposed capacity, never silently increase a model-specific
    # context length (it changes KV and graph memory requirements).
    explicit = intent.get("config", {})
    if not explicit.get("deployment"):
        required = {"dtype", "gpu_memory_utilization", "max_model_len", "max_num_batched_tokens", "max_num_seqs", "block_size"}
        pd = intent.get("pd_recipe", {}) if intent.get("topology") == "pd" else {}
        for role in (("prefill", "decode") if pd else ("colocated",)):
            settings = pd.get(role, {})
            args = settings.get("args", {}) if isinstance(settings, dict) else None
            if not isinstance(args, dict) or not all(isinstance(k, str) and "_" not in k for k in args):
                errors.append(f"pd_recipe.{role}.args: expected argument mapping")
                continue
            proposed = {**cfg["serve_args"], **{k.replace("-", "_"): v for k, v in args.items()},
                        **explicit.get("serve_args", {})}
            absent = {k for k in required if proposed.get(k) in (None, "")}
            if absent:
                missing.append(f"{role}: propose deployment parameters with evidence: {', '.join(sorted(absent))}")
        if not pd and cfg.get("extra_serve_args") is None:
            missing.append("extra_serve_args: assess model-specific flags, use [] if none are needed")
    if positive(acc) and positive(prompt_tokens) and positive(perf.get("input_len")) and positive(perf.get("output_len")):
        needed = max(acc + max(1024, prompt_tokens) + 1024, perf["input_len"] + perf["output_len"] + 1024)
        cap = cfg["serve_args"].get("max_model_len")
        if intent.get("topology") == "colocated" and (not positive(cap) or cap < needed):
            missing.append(f"review context and memory budget: minimum max_model_len {needed}, rounded up {math.ceil(needed / 1024) * 1024}")
    facts = intent.get("facts") or {}
    sync = cfg["aisbench"].get("model_sync", {})
    sync_enabled = (
        intent.get("topology") == "pd" and len(targets) == 2
        and isinstance(sync, dict) and sync.get("mode", "auto") == "auto"
        and {intent.get("placement", {}).get(role) for role in ("prefill", "decode")}
        == {t.get("id") for t in targets}
    )
    limits = []
    pending_sync = set()
    for target in targets:
        name = target.get("id", "?")
        fact = facts.get(name) or {}
        expected_path = target.get("model_path") or cfg.get("model_path")
        if intent.get("topology") == "colocated" and expected_path != cfg.get("model_path"):
            errors.append("model_path conflicts with the explicit target weights path")
        if fact.get("host") != target.get("host") or fact.get("container") != (target.get("container") or {"self": target.get("self", False)}):
            missing.append(f"facts.{name}: evidence must bind the explicit host/container")
        if fact.get("model_path") != expected_path or not (
            fact.get("model_readable") is True and fact.get("weights_complete") is True
        ):
            if sync_enabled and name != control_target.get("id") and fact.get("model_path") == expected_path and fact.get("model_path_missing") is True:
                pending_sync.add(name)
                limitations.append(f"{name}: AISBench will prepare {expected_path} from the control node at deployment time (auto sync).")
            else:
                missing.append(f"facts.{name}: verify target model directory and all weight shards")
        if fact.get("runtime_verified") is not True:
            missing.append(f"facts.{name}: record lightweight Python/CLI observations from the target")
        if fact.get("aisbench_python") != (cfg.get("envs", {}).get("aisbench_env") or {}).get("python"):
            missing.append(f"facts.{name}.aisbench_python must bind the verified runtime to the generated path")
        limit = fact.get("model_context_limit")
        if positive(limit) and name not in pending_sync:
            limits.append(limit)
        elif name not in pending_sync:
            missing.append(f"facts.{name}.model_context_limit")
        if fact.get("resource_verified") is not True:
            missing.append(f"facts.{name}: verify granted/free cards, device mapping and all reserved ports")
        issue = evidence_issue(fact.get("captured_at"), now)
        if issue:
            missing.append(f"facts.{name}.captured_at: {issue}")
        if cfg.get("soc") and cfg["soc"] != fact.get("soc"):
            errors.append(f"facts.{name}: configured soc conflicts with detected hardware")
        if name not in pending_sync and intent.get("model_id") and fact.get("model_id") != intent["model_id"]:
            errors.append(f"facts.{name}: verified model identity differs from the requested model")
        if recipe_id and recipe:
            installed = str(fact.get("vllm_ascend_version") or "")
            if not re.match(re.escape(recipe["vllm_ascend_prefix"]) + r"(?:\.|$|[a-z+-])", installed) or fact.get("soc") != recipe["soc"]:
                errors.append(f"facts.{name}: recipe hardware/version scope mismatch; use explicit sourced recommendation")
            if fact.get("model_id") not in recipe["models"] or fact.get("weight_precision") != recipe["weight_precision"]:
                errors.append(f"facts.{name}: model/weight precision does not match recipe; do not infer from directory name")
            if len(fact.get("selected_cards", [])) != recipe["tp"]:
                errors.append(f"facts.{name}: historical recipe requires TP{recipe['tp']}; use a sourced recommendation for other widths")
    control = intent.get("control_node") or (targets[0].get("id") if targets else None)
    control_fact = facts.get(control) or {}
    recommendation_ais = intent.get("recommendation") or {}
    recommendation_ais = recommendation_ais.get("aisbench") if isinstance(recommendation_ais, dict) else None
    user_config = intent.get("config") or {}
    user_ais = user_config.get("aisbench") if isinstance(user_config, dict) else None
    explicit_ais = {
        **(recommendation_ais if isinstance(recommendation_ais, dict) else {}),
        **(user_ais if isinstance(user_ais, dict) else {}),
    }
    detected_template = control_fact.get("chat_template_available")
    if "accuracy_api_mode" not in explicit_ais and isinstance(detected_template, bool):
        if detected_template:
            mode, task = "chat", "gpqa_gen_0_shot_cot_chat_prompt"
        else:
            mode, task = "completion", "gpqa_gen_0_shot_str"
        detected = {"accuracy_api_mode": mode}
        if "accuracy_task" not in explicit_ais:
            detected["accuracy_task"] = task
        apply({"aisbench": detected}, "detected", "tokenizer chat_template capability probe")
    if control_fact.get("gpqa_dir") != cfg.get("aisbench", {}).get("gpqa_dataset_dir") or control_fact.get("gpqa_rows") != 198:
        missing.append("control facts: verify user GPQA directory is readable and contains all 198 records")
    cli_python = cfg.get("envs", {}).get("cli_runtime", {}).get("python")
    if not cli_python or control_fact.get("cli_runtime_python") != cli_python:
        missing.append("control facts.cli_runtime_python must match the selected control Python path")
    if control_target.get("model_path") and cfg.get("model_path") != control_target["model_path"]:
        errors.append("model_path conflicts with the control target model path")
    evaluation_path = cfg["aisbench"].get("model_path") if intent.get("topology") == "pd" else None
    evaluation_path = evaluation_path or cfg.get("tokenizer") or cfg.get("model_path")
    if evaluation_path != control_fact.get("tokenizer_path") or control_fact.get("tokenizer_readable") is not True:
        missing.append("control facts: check readable tokenizer assets at the effective AISBench path")
    if cfg["aisbench"].get("model_path") and intent.get("topology") == "colocated" and cfg["aisbench"]["model_path"] != evaluation_path:
        errors.append("single-node AISBench uses tokenizer; put the evaluation model path in tokenizer")
    if prompt.get("tokenizer_path") != evaluation_path:
        missing.append("prompt_budget.tokenizer_path must match the effective AISBench tokenizer path")
    service_limits = {}
    if intent.get("topology") == "pd":
        if intent.get("config", {}).get("deployment") and ("serve_args" in intent["config"] or "extra_serve_args" in intent["config"]):
            errors.append("explicit PD deployment must place serving overrides in services[].argv, not unused top-level serving arguments")
        present = [facts.get(n["id"], {}) for n in targets if n["id"] not in pending_sync]
        if any(fact.get("weight_identity_verified") is not True for fact in present) and len(present) > 1:
            missing.append("PD facts: verify matching weight identity via an existing digest manifest or shared mount")
        if len(present) > 1:
            for key in ("model_fingerprint", "tokenizer_fingerprint"):
                identities = [fact.get(key) for fact in present]
                if not all(isinstance(x, str) and x for x in identities) or len(set(identities)) != 1:
                    missing.append(f"PD facts: both nodes need matching verified {key}")
        if not cfg.get("deployment") and intent.get("pd_recipe"):
            try:
                apply({"deployment": generate_pd(cfg, intent)}, "calculated", {"basis": intent["pd_recipe"].get("basis"), "rule": "PD template bound to user targets and verified allocation"})
            except (ValueError, KeyError, TypeError) as exc:
                missing.append(f"PD recipe/facts: {exc}")
        if not cfg.get("deployment"):
            missing.append("config.deployment: generate structured P/D/router plan from verified recipe and targets")
        else:
            errors.extend(bind_pd(cfg, intent))
            # Reuse the *actual* AISBench adapter checks without doing SSH or
            # starting a service. A graph accepted by generic schema alone is
            # insufficient (KV ports, router bindings, TP all matter).
            try:
                internal = copy.deepcopy(cfg["deployment"])
                for node in internal["nodes"]:
                    node["python"] = cfg["envs"]["aisbench_env"]["python"]
                    node["serving_python"] = node["python"]
                plan, models, router = checks.validate_recipe({"deployment": internal})
                bound = {}
                target_map = {n["id"]: n for n in plan["nodes"]}
                peers = []
                widths, connectors, engines = set(), set(), set()
                for service in models:
                    key = service["node"]
                    fact = facts[key]
                    node = {"model_paths": {TRUSTED_MODEL_ID: target_map[key]["model_path"]}, "network": fact["network_binding"]}
                    args, devices, ports, launch, _, connector = checks._model_instance(service, node, target_map[key], plan["endpoint"]["model"])
                    widths.add(len(devices))
                    connectors.add(connector)
                    if "profiler-config" in args:
                        errors.append(f"{service['id']}: Kernel owns profiler-config")
                    service_limits[service["role"]] = args.get("max-num-seqs")
                    if launch["engine_id"] in engines:
                        errors.append("PD engine_id must be unique")
                    engines.add(launch["engine_id"])
                    peers.append({"id": service["id"], "role": service["role"], "ip": node["network"]["ip"], "port": ports["http"]})
                    bound[key] = node
                key = router["node"]
                node = bound.get(key, {"network": facts[key]["network_binding"]})
                checks._proxy_instance(router, node, target_map[key], peers, plan["endpoint"])
                if node["paths"]["proxy_program"] not in facts[key].get("verified_files", []):
                    missing.append(f"facts.{key}.verified_files must include the effective PD proxy path")
                if len(widths) != 1 or len(connectors) != 1:
                    errors.append("P/D widths and connectors must match")
            except (ValueError, KeyError, TypeError) as exc:
                errors.append(f"AISBench PD adapter: {exc}")
    else:
        if cfg.get("deployment"):
            errors.append("colocated intent cannot contain a PD deployment graph")
        service_limits["mixed"] = cfg["serve_args"].get("max_num_seqs")
        expected = control_fact.get("selected_cards")
        if not expected or cfg.get("npu_devices") != ",".join(map(str, expected)):
            errors.append("npu_devices differs from verified selected_cards")
        if not positive(control_fact.get("selected_port")) or control_fact["selected_port"] != cfg.get("port"):
            missing.append("control facts.selected_port must match generated service port")
    valid_service_limits = {role: value for role, value in service_limits.items() if positive(value)}
    if sources.get("aisbench.perf.batch_size", {}).get("source") == "default" and valid_service_limits:
        scenario = intent.get("benchmark_scenario")
        rule = "long_cot" if scenario == "long_cot" else "concurrency"
        policy = json.loads((SKILL / "references/bench/references/perf/defaults.json").read_text(encoding="utf-8"))[rule]
        slots = min(valid_service_limits.values())
        concurrency = min(policy["max"], max(policy["min"], slots * policy["multiplier"]))
        apply({"aisbench": {"perf": {"batch_size": concurrency}}}, "calculated",
              {"service_max_num_seqs": valid_service_limits, "scenario": scenario or "general_decode", "rule": policy})
    perf = cfg["aisbench"]["perf"]
    if positive(perf.get("batch_size")):
        concurrency = perf["batch_size"]
        if sources["aisbench.perf.num_prompts"]["source"] != "user":
            minimum = 15 * concurrency
            if sources["aisbench.perf.num_prompts"]["source"] == "default" or perf["num_prompts"] < minimum:
                apply({"aisbench": {"perf": {"num_prompts": minimum}}}, "calculated", "formal_requests >= 15 * concurrency")
        if sources.get("aisbench.perf.num_warmups", {}).get("source") in (None, "default"):
            apply({"aisbench": {"perf": {"num_warmups": concurrency}}}, "calculated", "bench guide: warmups = concurrency")
        for role, slots in valid_service_limits.items():
            if concurrency > slots:
                limitations.append(f"{role}: client concurrency {concurrency} exceeds max_num_seqs {slots}; requests may queue.")
    errs, warns = validate(cfg, prompt_tokens=prompt_tokens, model_limit=min(limits) if len(limits) + len(pending_sync) == len(targets) and limits else None)
    errors.extend(errs)
    limitations.extend(warns)
    return {"config": cfg, "sources": sources, "errors": sorted(set(errors)), "missing": sorted(set(missing)), "limitations": limitations, "status": "ready_for_review" if not errors and not missing else "needs_input", "context": {"prompt_tokens": prompt_tokens, "model_limit": min(limits) if limits else None}, "intent_sha256": digest(intent)}


def bind_pd(cfg, intent):
    """Check user graph binds only explicitly chosen targets; never infer another host."""
    errors = []
    targets = {node["id"]: node for node in intent.get("targets", [])}
    plan = cfg["deployment"]
    for node in plan.get("nodes", []):
        target = targets.get(node.get("id"))
        if not target or target.get("host") != node.get("host"):
            errors.append("PD graph contains a node not selected by user")
            continue
        for key in ("name", "id"):
            supplied = (target.get("container") or {}).get(key)
            if supplied and (node.get("container") or {}).get(key) != supplied:
                errors.append(f"PD node {node['id']} container identity differs from user selection")
        if node.get("model_path") != (target.get("model_path") or cfg.get("model_path")):
            errors.append(f"PD node {node['id']} path differs from user model path")
        fact = intent.get("facts", {}).get(node.get("id"), {})
        for key, fact_key in (("cards", "selected_cards"), ("runtime_device_ids", "runtime_device_ids")):
            if node.get(key) != fact.get(fact_key):
                errors.append(f"PD node {node['id']} {key} differs from verified allocation")
        verified_ports = {v for group in fact.get("allocated_ports", {}).values() for v in group.values()}
        if not set(node.get("ports", [])) <= verified_ports:
            errors.append(f"PD node {node['id']} uses ports outside the verified allocation")
        if node.get("transport") != ("local" if target.get("self") else "ssh"):
            errors.append(f"PD node {node['id']} transport differs from explicit target")
        if not target.get("self") and (node.get("ssh") or {}).get("port", 22) != 22:
            errors.append(f"PD node {node['id']}: use an SSH config alias for a non-default port; YAML ssh.port must be 22")
        if not target.get("self") and node.get("ssh", {}) != (target.get("ssh") or {"destination": target["host"], "port": 22}):
            errors.append(f"PD node {node['id']} SSH binding differs from user selection")
    if {n.get("id") for n in plan.get("nodes", [])} != set(targets):
        errors.append("PD graph must cover exactly the user-selected targets")
    occupied = {}
    for service in plan.get("services", []):
        role = service.get("role")
        if role in {"prefill", "decode"}:
            node_id = service.get("node")
            cards = set(service.get("cards", []))
            if cards & occupied.get(node_id, set()):
                errors.append(f"PD node {node_id}: Prefill and Decode must use disjoint cards")
            occupied.setdefault(node_id, set()).update(cards)
        if role in {"prefill", "decode"} and service.get("node") != intent.get("placement", {}).get(role):
            errors.append(f"PD {role} placement differs from user intent")
        if role == "router" and service.get("node") != intent.get("placement", {}).get("router", intent.get("control_node")):
            errors.append("PD router placement differs from user intent")
    return errors


def generate_pd(cfg, intent):
    """Instantiate a sourced PD recipe; no network/port/device guesses."""
    extra = _parse_extra_args(cfg.get("extra_serve_args") or [], reject_duplicates=True)
    if set(extra) & (GENERATED_ARGS | {k.replace("_", "-") for k in cfg["serve_args"]} | {"model"}):
        raise ValueError("extra_serve_args duplicates structured deployment flags")
    recipe = intent["pd_recipe"]
    if not recipe.get("basis"):
        raise ValueError("pd_recipe.basis (matching official/experience reference) required")
    targets = {t["id"]: t for t in intent["targets"]}
    facts = intent["facts"]
    place = intent["placement"]
    control = intent.get("control_node") or next(iter(targets))
    router_node = place.get("router", control)
    if not set(place.values()) <= set(targets):
        raise ValueError("placement must reference user-selected nodes")
    nodes = []
    for key, target in targets.items():
        fact = facts[key]
        # Dedicated task roots are facts established by the skill, not copied
        # from historical /home/<person> workspaces.
        node = {"id": key, "host": target["host"], "transport": "local" if target.get("self") else "ssh", "workspace": fact["workspace"], "cards": fact["selected_cards"], "runtime_device_ids": fact["runtime_device_ids"], "ports": [], "model_path": target.get("model_path") or cfg["model_path"]}
        if target.get("container"):
            node["container"] = copy.deepcopy(target["container"])
        if not target.get("self"):
            node["ssh"] = copy.deepcopy(target.get("ssh") or {"destination": target["host"], "port": 22})
        nodes.append(node)
    by_id = {n["id"]: n for n in nodes}
    services = []
    peers = {}
    for role in ("prefill", "decode"):
        key = place[role]
        fact, node = facts[key], by_id[key]
        network = fact["network_binding"]
        settings = recipe.get(role, {})
        if not isinstance(settings, dict):
            raise ValueError(f"{role}: expected PD role settings mapping")
        ports = fact["allocated_ports"][role]
        cards = fact["role_cards"][role] if place["prefill"] == place["decode"] else node["cards"]
        if not isinstance(cards, list) or not cards or not set(cards) <= set(node["cards"]):
            raise ValueError(f"{role}: select verified cards from the node allocation")
        args = {k.replace("_", "-"): v for k, v in cfg["serve_args"].items()}
        args.update(copy.deepcopy(settings.get("args", {})))
        args.update(extra)
        # Role-specific recommendations take precedence over shared recommendations.
        args.update({k.replace("_", "-"): v for k, v in intent.get("config", {}).get("serve_args", {}).items()})
        args.update({"host": "0.0.0.0", "port": ports["http"], "tensor-parallel-size": len(cards), "served-model-name": cfg["served_model_name"]})
        if "profiler-config" in args:
            raise ValueError("Kernel owns profiler config; remove from PD baseline recipe")
        kv = copy.deepcopy(settings.get("kv", {}))
        kv.update({"kv_connector": recipe["connector"], "kv_role": "kv_producer" if role == "prefill" else "kv_consumer", "kv_port": ports["kv"], "engine_id": f"setup-{key}-{role}"})
        args["kv-transfer-config"] = kv
        argv = ["vllm", "serve", node["model_path"]]
        for flag, value in args.items():
            if value is None:
                continue
            if type(value) is bool:
                argv.append("--" + (flag if value else "no-" + flag))
            else:
                argv += ["--" + flag, json.dumps(value, separators=(",", ":")) if isinstance(value, (dict, list)) else str(value)]
        env = {"HCCL_IF_IP": network["ip"], "VLLM_HOST_IP": network["ip"], "GLOO_SOCKET_IFNAME": network["interface"], "TP_SOCKET_IFNAME": network["interface"], "HCCL_SOCKET_IFNAME": network["interface"], **settings.get("env", {})}
        service = {"id": role, "node": key, "role": role, "cards": list(cards), "argv": argv, "env": env, "ports": [ports["http"], ports["kv"]], "readiness": {"kind": "http", "url": f"http://{network['ip']}:{ports['http']}/v1/models", "model": cfg["served_model_name"]}}
        if "hccl" in ports:
            service["env"]["HCCL_IF_BASE_PORT"] = str(ports["hccl"])
            service["ports"].append(ports["hccl"])
        node["ports"].extend(service["ports"])
        services.append(service)
        peers[role] = (network["ip"], ports["http"])
    router_fact = facts[router_node]
    proxy_port = router_fact["allocated_ports"]["router"]["http"]
    proxy_ip = router_fact["network_binding"]["ip"]
    proxy = recipe["proxy_program"]
    if not PurePosixPath(proxy).is_absolute() or proxy not in router_fact.get("verified_files", []):
        raise ValueError("absolute proxy program must be verified in router facts")
    services.append({"id": "router", "node": router_node, "role": "router", "cards": [], "argv": [cfg["envs"]["aisbench_env"]["python"], proxy, "--host", "0.0.0.0", "--port", str(proxy_port), "--prefiller-hosts", peers["prefill"][0], "--prefiller-ports", str(peers["prefill"][1]), "--decoder-hosts", peers["decode"][0], "--decoder-ports", str(peers["decode"][1])], "ports": [proxy_port], "depends_on": ["prefill", "decode"], "readiness": {"kind": "http", "url": f"http://{proxy_ip}:{proxy_port}/healthcheck"}})
    by_id[router_node]["ports"].append(proxy_port)
    return {"schema_version": "model-service-v1", "mechanism": "pd_disaggregated", "nodes": nodes, "services": services, "endpoint": {"service": "router", "host": proxy_ip, "port": proxy_port, "model": cfg["served_model_name"]}}
