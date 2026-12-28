"""Kernel object identities, reference ranking and advisory case differences."""
from __future__ import annotations

import copy
import re

from .model import KnowledgeError, fingerprint, identity_task, text

FIELDS = ("target_id", "framework", "framework_version", "backend", "device")
UNKNOWN = {"", "unknown", "none", "null", "unspecified"}
DTYPES = {"float16": "fp16", "half": "fp16", "bfloat16": "bf16", "float32": "fp32", "float": "fp32"}


def target_name(value):
    value = text(value, "target_id").rsplit("::", 1)[-1]
    while re.search(r"<[^<>]*>", value):
        value = re.sub(r"<[^<>]*>", "", value)
    parts = []
    for part in value.split("."):
        part = re.sub(r"(?<=[A-Z])(?=[A-Z][a-z])", "_", part)
        part = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", part)
        part = re.sub(r"[^a-z0-9]+", "_", part.lower()).strip("_")
        parts.append(re.sub(r"_kernel$", "", part))
    result = ".".join(parts)
    if not result or any(not p for p in parts):
        raise KnowledgeError("target_id requires a stable symbol")
    return result


def normalize_identity(value):
    if not isinstance(value, dict) or set(value) != set(FIELDS):
        raise KnowledgeError("identity requires " + ", ".join(FIELDS))
    result = {key: text(value[key], key).casefold() for key in FIELDS}
    result["target_id"] = target_name(value["target_id"])
    result["framework"] = {"vllm_ascend": "vllm-ascend", "torch": "pytorch"}.get(result["framework"], result["framework"])
    result["framework_version"] = re.sub(r"^v(?=\d)", "", result["framework_version"])
    result["device"] = result["device"].removeprefix("ascend").strip()
    if any(v in UNKNOWN for v in result.values()):
        raise KnowledgeError("identity facts must be known")
    return result


def release(value):
    match = re.fullmatch(r"(\d+(?:\.\d+)*)(?:(?:a|b|rc|\.post|\.dev)\d+)?(?:\+[a-z0-9._-]+)?", value)
    if not match:
        return None
    parts = tuple(map(int, match[1].split(".")))
    return parts + (0,) * max(0, 3-len(parts))


def family(device):
    # Explicit Ascend 910B SKU family; unrecognised devices do not claim affinity.
    return "910b" if re.fullmatch(r"910b[1-4]?", device) else None


def reference_rank(target, source):
    a, b = release(target["framework_version"]), release(source["framework_version"])
    same_version = target["framework_version"] == source["framework_version"]
    if not same_version and (a is None or b is None):
        return None
    version = 3 if same_version else 2 if a[:2] == b[:2] else 1 if a[0] == b[0] else 0
    device = 3 if target["device"] == source["device"] else 2 if family(target["device"]) and family(target["device"]) == family(source["device"]) else 1
    width = max(len(a or ()), len(b or ()))
    delta = tuple(abs(x-y) for x,y in zip((a or ())+(0,)*(width-len(a or ())), (b or ())+(0,)*(width-len(b or ()))))
    return (-(version+device), -version, -device, delta, tuple(source[k] for k in FIELDS))


def normalized_case(case):
    result = copy.deepcopy(identity_task(case))
    for tensor in [*result.get("inputs", []), result.get("output", {})]:
        if "dtype" in tensor:
            value = tensor["dtype"].strip().casefold()
            tensor["dtype"] = DTYPES.get(value, value)
        for key in ("notes", "description", "comment"):
            tensor.pop(key, None)
    return result


def differences(left, right, prefix=""):
    if isinstance(left, dict) and isinstance(right, dict):
        result = []
        for key in sorted(left.keys() | right.keys()):
            path = f"{prefix}.{key}" if prefix else key
            result.extend([path] if key not in left or key not in right else differences(left[key], right[key], path))
        return result
    return [] if left == right else [prefix]


def compare(current, source):
    if current.domain != source.domain or any(current.identity[k] != source.identity[k] for k in ("target_id", "framework", "backend")):
        return None
    rank = reference_rank(current.identity, source.identity)
    if rank is None:
        return None
    return {"match_mode": "exact" if current.identity == source.identity else "analogous",
            "differences": differences(current.identity, source.identity, "identity"),
            "reference_rank": rank, "requires_validation": True, "requires_retest": True,
            "materializable": True}


def unresolved(value):
    if isinstance(value, dict):
        return any(unresolved(v) for v in value.values())
    if isinstance(value, list):
        return any(unresolved(v) for v in value)
    return value is None or isinstance(value, str) and value.strip().casefold() in UNKNOWN


def comparable_key(ctx):
    if not ctx.case or not ctx.measurement or unresolved(ctx.case) or unresolved(ctx.measurement):
        return None
    return fingerprint({"domain": ctx.domain, "identity": ctx.identity,
                        "case": normalized_case(ctx.case), "measurement": ctx.measurement})


def adaptation(current, source, requirements):
    changed = differences(normalized_case(current.case), normalized_case(source.case), "case")
    a, b = current.implementation.get("implementation_signature"), source.implementation.get("implementation_signature")
    from .conditions import match_conditions
    observed = {**current.identity, **current.case}
    applicable = match_conditions(requirements.get("applicability", {}), observed)
    return {"implementation_match": "unknown" if not a or not b else "matched" if a == b else "changed",
            "case_differences": changed, "conditions": applicable,
            "note": "Advisory only; inspect historical materials and validate on the current task."}