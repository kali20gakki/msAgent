"""Pure launch input adapters. No run discovery or implicit model selection."""

from __future__ import annotations

import copy

from .plan import PlanError, validate_plan


def replace_model(argv, original, replacement):
    """Replace the model argument, preserving tokenizer and endpoint identities."""
    out = list(argv)
    def normalize(value):
        return str(value).rstrip("/\\")
    for i, token in enumerate(out):
        if token.startswith("--model=") and normalize(token.split("=", 1)[1]) == normalize(original):
            out[i] = "--model=" + replacement
            return out
        if i and out[i - 1] in {"serve", "chat", "--model"} and normalize(token) == normalize(original):
            out[i] = replacement
            return out
    raise PlanError(f"serve_command 里找不到模型 token: {original!r}; pass an explicit launch argv")


def flag(argv, name, value):
    """Set one flag, accepting both spellings and removing duplicate values."""
    out, i = [], 0
    while i < len(argv):
        token = argv[i]
        if token == name:
            i += 1
            if i < len(argv) and not argv[i].startswith("--"):
                i += 1
        elif token.startswith(name + "="):
            i += 1
        else:
            out.append(token)
            i += 1
    return [*out, name, value]


def has_flag(argv, name):
    return any(a == name or a.startswith(name + "=") for a in argv)


def bind_model(resolved, model=None):
    """Apply explicitly supplied model metadata once, before freezing a stage.

    Target paths are checked by the deployment probe, never on the controller.
    Per-node model/tokenizer paths can be supplied through ``model.nodes`` for
    targets whose mounts differ. Benchmark tokenizer settings stay independent.
    """
    out = copy.deepcopy(resolved)
    if model is None:
        return out
    if not isinstance(model, dict):
        raise PlanError("model metadata must be an object")
    replacement = model.get("model_path")
    if not isinstance(replacement, str) or not replacement.strip():
        raise PlanError("model_base 缺 model_path")
    original = resolved.get("model_path")

    def command(argv, old, new, tokenizer, explicit_tokenizer=None):
        result = replace_model(argv, old, new)
        quant = model.get("quantization")
        if isinstance(quant, str) and quant.strip():
            result = flag(result, "--quantization", quant.strip())
        if explicit_tokenizer:
            name = "--tokenizer-path" if has_flag(result, "--tokenizer-path") else "--tokenizer"
            result = flag(result, name, explicit_tokenizer)
        elif not model.get("tokenizer_included", False) and not any(
            has_flag(result, key) for key in ("--tokenizer", "--tokenizer-path")
        ):
            result += ["--tokenizer", tokenizer]
        return result

    tokenizer = resolved.get("tokenizer_path") or resolved.get("tokenizer") or original
    out["model_path"] = replacement
    if out.get("deployment") is None:
        out["serve_command"] = command(out.get("serve_command", []), original, replacement, tokenizer,
                                       model.get("tokenizer_path"))
    else:
        plan = validate_plan(out["deployment"])
        nodes = {n["id"]: n for n in plan["nodes"]}
        overrides = model.get("nodes") or {}
        if not isinstance(overrides, dict) or set(overrides) - set(nodes):
            raise PlanError("model.nodes must reference declared deployment nodes")
        if any(not isinstance(entry, dict) for entry in overrides.values()):
            raise PlanError("model.nodes entries must be objects")
        compute = {"model", "head", "worker", "prefill", "decode", "mixed"}
        rebound = set()
        for service in plan["services"]:
            if service["role"] not in compute:
                continue
            node = nodes[service["node"]]
            entry = overrides.get(node["id"], {})
            old = node.get("model_path") or original
            new = entry.get("model_path") or replacement
            service["argv"] = command(service["argv"], old, new, old,
                                       entry.get("tokenizer_path") or model.get("tokenizer_path"))
            rebound.add(node["id"])
        if not rebound:
            raise PlanError("deployment has no model services to bind")
        for key in rebound:
            nodes[key]["model_path"] = overrides.get(key, {}).get("model_path") or replacement
        out["deployment"] = validate_plan(plan)
        out["serve_command"] = next(s["argv"] for s in plan["services"] if s["role"] in compute)
    return out


def from_brief(resolved, brief):
    """Consume the frozen launch arguments; topology remains recipe-authorized."""
    out = copy.deepcopy(resolved)
    launch = brief["baseline_reference"]["launch"]
    plan = out.get("deployment")
    if plan is not None:
        plan = validate_plan(plan)
        sent = launch.get("multi_node")
        if len(plan["services"]) > 1 and (
            not isinstance(sent, dict) or sent.get("mechanism") != plan["mechanism"]
            or sent.get("workers") != plan["services"]
        ):
            raise PlanError("brief multi-node services differ from frozen recipe")
        if len(plan["services"]) == 1:
            service = plan["services"][0]
            service["argv"] = list(launch["argv"])
            service["env"] = {**service.get("env", {}), **launch["env"]}
            node = next(n for n in plan["nodes"] if n["id"] == service["node"])
            node["model_path"] = brief["identity"]["model"]["path"]
            plan = validate_plan(plan)
        # The full graph is frozen in recipe_ref, including per-service env.
        out["deployment"] = plan
    else:
        out["serve_command"] = list(launch["argv"])
        out["env"] = dict(launch["env"])
        out["model_path"] = brief["identity"]["model"]["path"]
    return out


def benchmark_inputs(resolved, mode="perf"):
    """Explicit endpoint/tokenizer/workload inputs shared by both callers."""
    source = copy.deepcopy(resolved.get("aisbench_args") or {})
    perf = source.pop("perf", {})
    values = {**(perf if mode != "golden" else {}), **source}
    if resolved.get("deployment") is not None:
        endpoint = validate_plan(resolved["deployment"])["endpoint"]
        values.update(host=endpoint["host"], port=endpoint["port"], model_name=endpoint["model"])
    return values
