"""Validate fusion evidence and estimate benefits without framework dependencies."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

MEASUREMENT_FIELDS = {
    "baseline.kernel_us",
    "context.calls_per_step",
    "estimate.fused_launch_us",
    "estimate.effective_gm_bandwidth_gbps",
    "estimate.extra_device_us",
}


def provenance_gaps(spec: dict) -> dict[str, str]:
    """Validate measurement identity declarations; do not prove their contents."""
    values = {
        f"{section}.{key}": value
        for section in ("baseline", "context", "estimate")
        for key, value in spec.get(section, {}).items()
        if f"{section}.{key}" in MEASUREMENT_FIELDS
    }
    values.update(
        {
            f"operators.{op['name']}.launch_us": op["launch_us"]
            for op in spec.get("operators", [])
            if "launch_us" in op
        }
    )
    allowed = MEASUREMENT_FIELDS | {
        f"operators.{op['name']}.launch_us" for op in spec.get("operators", [])
    }
    records = _object(spec.get("provenance", {}), "provenance", allowed)
    gaps = {}
    for field in sorted(set(values) | set(records)):
        record = _object(
            records.get(field, {}),
            f"provenance.{field}",
            {"kind", "evidence_ref", "method", "implementation_match"},
        )
        if "kind" in record and record["kind"] not in (
            "measured",
            "estimated",
            "historical",
        ):
            raise ValueError(
                f"provenance.{field}.kind must be measured, estimated or historical"
            )
        for key in ("evidence_ref", "method"):
            if key in record:
                _strings([record[key]], f"provenance.{field}.{key}")
        if (
            "implementation_match" in record
            and type(record["implementation_match"]) is not bool
        ):
            raise ValueError(f"provenance.{field}.implementation_match must be boolean")
        if field not in values:
            continue
        if (field.endswith(".launch_us") or field == "estimate.fused_launch_us") and record.get("method") in {
            "device_duration", "kernel_duration", "kernel_details.csv", "device_event",
        }:
            raise ValueError(
                f"provenance.{field}: device duration is not Host dispatch timing; omit launch_us without Host evidence"
            )
        if not all(record.get(k) for k in ("kind", "evidence_ref", "method")):
            gaps[field] = "requires kind, evidence_ref and method"
        elif record.get("implementation_match") is not True:
            gaps[field] = (
                "requires matching implementation/workload; historical values are reference only"
            )
        elif record["kind"] == "historical":
            gaps[field] = "historical reference cannot supply current candidate timing"
        elif record["kind"] != "measured" and (
            field in {"baseline.kernel_us", "context.calls_per_step"}
            or field.startswith("operators.")
        ):
            gaps[field] = (
                "requires measurement for the selected implementation and workload"
            )
        elif field == "estimate.extra_device_us" and record["method"] not in {
            "isolated_measurement",
            "resource_model",
        }:
            gaps[field] = (
                "requires isolated_measurement or resource_model; net speedup does not prove zero extra cost"
            )
    return gaps


def check_evidence_files(spec: dict, root: Path, *, confined: bool = False) -> dict[str, str]:
    """Check cited files exist before evaluation; snapshot hashes for review."""
    refs = list(spec.get("verification", {}).get("evidence_refs", []))
    if ref := spec.get("baseline", {}).get("evidence_ref"):
        refs.append(ref)
    refs.extend(
        record["evidence_ref"]
        for record in spec.get("provenance", {}).values()
        if isinstance(record, dict) and record.get("evidence_ref")
    )
    refs.extend(
        item["evidence_ref"]
        for item in spec.get("outputs", [])
        if item.get("evidence_ref")
    )
    refs.extend(
        item["evidence_ref"]
        for item in spec.get("resources", [])
        if item.get("evidence_ref")
    )
    refs.extend(
        item["validation_ref"]
        for item in spec.get("resources", [])
        if item.get("validation_ref")
    )
    hashes = {}
    for ref in refs:
        relative = Path(ref.split("#", 1)[0])
        path = (root / relative).resolve()
        if confined and (relative.is_absolute() or not path.is_relative_to(root.resolve())):
            raise ValueError(f"evidence path escapes evidence root: {ref}")
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"evidence file missing or empty before evaluation: {ref}")
        if str(path) not in hashes:
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            hashes[str(path)] = digest.hexdigest()
    return hashes


def boundary_checks(spec: dict) -> tuple[list[str], list[str], list[dict]]:
    """Check declared external outputs and conservative per-resource live sets."""
    missing, rejected, budgets = [], [], []
    outputs = spec.get("outputs", [])
    if not isinstance(outputs, list):
        raise ValueError("outputs must be a list")
    if not outputs:
        missing.append(
            "outputs: list external result/state regions and their consumers"
        )
    names = []
    for item in outputs:
        _object(item, "outputs[]", {"id", "consumers", "materialized", "evidence_ref"})
        _strings([item.get("id")], "outputs[].id")
        names.append(item["id"])
        consumers = _strings(item.get("consumers", []), "outputs[].consumers")
        if not consumers or not item.get("evidence_ref"):
            missing.append(f"outputs.{item['id']}: consumers and evidence_ref required")
        if "evidence_ref" in item:
            _strings([item["evidence_ref"]], "outputs[].evidence_ref")
        if "materialized" not in item:
            missing.append(f"outputs.{item['id']}.materialized")
        elif type(item["materialized"]) is not bool:
            raise ValueError("outputs[].materialized must be boolean")
        elif not item["materialized"] and consumers:
            rejected.append(
                f"external output {item['id']} must remain materialized at this boundary"
            )
    _strings(names, "output ids")
    resources = spec.get("resources", [])
    if not isinstance(resources, list):
        raise ValueError("resources must be a list")
    if not resources:
        missing.append(
            "resources: target capacity and proposed tile live-set budget required"
        )
    names = []
    for item in resources:
        _object(
            item,
            "resources[]",
            {
                "id", "capacity_bytes", "reserve_bytes", "buffers", "evidence_ref",
                "kind", "api", "validation_ref",
            },
        )
        _strings([item.get("id")], "resources[].id")
        name = item["id"]
        names.append(name)
        kind = item.get("kind", "tile")
        if kind not in ("tile", "existing_api"):
            raise ValueError("resources[].kind must be tile or existing_api")
        if kind == "existing_api":
            if any(key in item for key in ("capacity_bytes", "reserve_bytes", "buffers")):
                raise ValueError("existing_api resources do not accept tile budget fields")
            for field in ("api", "evidence_ref", "validation_ref"):
                if field not in item:
                    missing.append(f"resources.{name}.{field}")
                else:
                    _strings([item[field]], f"resources.{name}.{field}")
            continue
        if "api" in item or "validation_ref" in item:
            raise ValueError("api and validation_ref require resources[].kind=existing_api")
        for field in ("capacity_bytes", "reserve_bytes"):
            if field in item:
                _number(item[field], f"resources.{name}.{field}", integer=True)
        if "capacity_bytes" in item and item["capacity_bytes"] == 0:
            raise ValueError("resources[].capacity_bytes must be positive")
        if "evidence_ref" in item:
            _strings([item["evidence_ref"]], "resources[].evidence_ref")
        buffers = item.get("buffers", [])
        if not isinstance(buffers, list):
            raise ValueError("resources[].buffers must be a list")
        buffer_names, live, buffers_complete = [], 0, True
        for buffer in buffers:
            _object(buffer, "resources[].buffers[]", {"id", "bytes", "copies"})
            _strings([buffer.get("id")], "buffer.id")
            buffer_names.append(buffer["id"])
            if "bytes" not in buffer or "copies" not in buffer:
                buffers_complete = False
                missing.append(
                    f"resources.{name}.{buffer['id']}: bytes and copies required"
                )
                continue
            size = _number(buffer["bytes"], "buffer.bytes", integer=True)
            copies = _number(buffer["copies"], "buffer.copies", integer=True)
            if size == 0 or copies == 0:
                raise ValueError("buffer.bytes and buffer.copies must be positive")
            live += size * copies
        _strings(buffer_names, f"resources.{name}.buffer ids")
        complete = buffers_complete and all(
            k in item for k in ("capacity_bytes", "reserve_bytes", "evidence_ref")
        ) and bool(buffers)
        if not complete:
            missing.append(
                f"resources.{name}: capacity, reserve, buffers and evidence_ref required"
            )
        if complete:
            total = live + item["reserve_bytes"]
            if total > item["capacity_bytes"]:
                rejected.append(
                    f"resources.{name}: live buffers plus reserve exceed capacity"
                )
            budgets.append(
                {
                    "id": name,
                    "buffer_bytes": live,
                    "reserve_bytes": item["reserve_bytes"],
                    "capacity_bytes": item["capacity_bytes"],
                    "fits": total <= item["capacity_bytes"],
                }
            )
    _strings(names, "resource ids")
    return missing, rejected, budgets


def _object(value: Any, where: str, fields: set[str]) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{where} must be an object")
    if unknown := value.keys() - fields:
        raise ValueError(f"{where}: unknown fields {sorted(unknown)}")
    return value


def _number(value: Any, where: str, *, integer: bool = False) -> float | int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{where} must be a finite nonnegative number")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite or value < 0 or (integer and not isinstance(value, int)):
        raise ValueError(
            f"{where} must be a finite nonnegative {'integer' if integer else 'number'}"
        )
    return value


def _strings(value: Any, where: str) -> list[str]:
    if not isinstance(value, list) or any(
        not isinstance(v, str) or not v.strip() for v in value
    ):
        raise ValueError(f"{where} must be a list of nonempty strings")
    if len(value) != len(set(value)):
        raise ValueError(f"{where} contains duplicates")
    return value


def analyze(spec: dict[str, Any]) -> dict[str, Any]:
    spec = _object(
        spec,
        "spec",
        {
            "schema_version",
            "operators",
            "intermediates",
            "context",
            "baseline",
            "verification",
            "estimate",
            "provenance",
            "outputs",
            "resources",
        },
    )
    if "schema_version" in spec and (
        type(spec["schema_version"]) is not int or spec["schema_version"] != 2
    ):
        raise ValueError(
            "schema_version must be 2; migrate using assets/chain.example.json"
        )
    operators = spec.get("operators", [])
    if not isinstance(operators, list):
        raise ValueError("operators must be a list")
    names = []
    for i, op in enumerate(operators):
        _object(op, f"operators[{i}]", {"name", "kind", "launch_us", "output_bytes"})
        _strings([op.get("name")], f"operators[{i}].name")
        names.append(op["name"])
        if "kind" in op:
            _strings([op["kind"]], f"operators[{i}].kind")
        for field in ("launch_us", "output_bytes"):
            if field in op:
                _number(
                    op[field],
                    f"operators[{i}].{field}",
                    integer=field == "output_bytes",
                )
    _strings(names, "operator names")
    positions = {name: i for i, name in enumerate(names)}
    context = _object(
        spec.get("context", {}),
        "context",
        {
            "model",
            "hardware",
            "dtype",
            "shape",
            "layout",
            "calls_per_step",
        },
    )
    for key in context.keys() - {"calls_per_step"}:
        _strings([context[key]], f"context.{key}")
    if "calls_per_step" in context:
        _number(context["calls_per_step"], "context.calls_per_step", integer=True)
    baseline = _object(
        spec.get("baseline", {}),
        "baseline",
        {"accuracy_checked", "kernel_us", "evidence_ref"},
    )
    if (
        "accuracy_checked" in baseline
        and type(baseline["accuracy_checked"]) is not bool
    ):
        raise ValueError(
            "baseline.accuracy_checked must be boolean (true means passed)"
        )
    if "kernel_us" in baseline:
        _number(baseline["kernel_us"], "baseline.kernel_us")
    if "evidence_ref" in baseline:
        _strings([baseline["evidence_ref"]], "baseline.evidence_ref")
    checks = {
        "dependencies_verified",
        "side_effects_safe",
        "same_stream",
        "on_chip_feasible",
    }
    verification = _object(
        spec.get("verification", {}), "verification", checks | {"evidence_refs"}
    )
    for key in checks & verification.keys():
        if type(verification[key]) is not bool:
            raise ValueError(f"verification.{key} must be boolean")
    refs = _strings(verification.get("evidence_refs", []), "verification.evidence_refs")
    estimate = _object(
        spec.get("estimate", {}),
        "estimate",
        {
            "fused_launch_us",
            "effective_gm_bandwidth_gbps",
            "extra_device_us",
        },
    )
    for key, value in estimate.items():
        _number(value, f"estimate.{key}")
    bandwidth = estimate.get("effective_gm_bandwidth_gbps")
    if bandwidth == 0:
        raise ValueError("estimate.effective_gm_bandwidth_gbps must be positive")
    gaps = provenance_gaps(spec)
    # Preserve caller input in output, but do not calculate with unsupported values.
    effective_estimate = {
        k: v for k, v in estimate.items() if f"estimate.{k}" not in gaps
    }
    bandwidth = effective_estimate.get("effective_gm_bandwidth_gbps")

    missing = [
        f"verification.{key}" for key in sorted(checks) if key not in verification
    ]
    if not refs:
        missing.append("verification.evidence_refs")
    missing.extend(
        f"context.{key}"
        for key in ("model", "hardware", "dtype", "shape", "layout")
        if key not in context
    )
    rejected = [
        f"verification.{key}=false"
        for key in sorted(checks)
        if verification.get(key) is False
    ]
    if baseline.get("accuracy_checked") is False:
        rejected.append("unfused baseline accuracy failed")
    boundary_missing, boundary_rejected, resource_budgets = boundary_checks(spec)
    missing.extend(boundary_missing)
    rejected.extend(boundary_rejected)

    intermediates = spec.get("intermediates", [])
    if not isinstance(intermediates, list):
        raise ValueError("intermediates must be a list")
    tensors, ids = [], set()
    gm_bytes = 0
    for i, tensor in enumerate(intermediates):
        label = f"intermediates[{i}]"
        _object(
            tensor,
            label,
            {
                "id",
                "after",
                "bytes",
                "consumers",
                "external_consumers",
                "is_graph_output",
                "preserve_write",
            },
        )
        tensor_id = tensor.get("id", f"intermediate-{i}")
        _strings([tensor_id], f"{label}.id")
        if tensor_id in ids:
            raise ValueError(f"duplicate tensor id: {tensor_id}")
        ids.add(tensor_id)
        if "bytes" not in tensor:
            raise ValueError(f"{label}.bytes is required")
        size = _number(tensor["bytes"], f"{label}.bytes", integer=True)
        producer = tensor.get("after")
        if "after" in tensor and (
            not isinstance(producer, str) or producer not in positions
        ):
            raise ValueError(f"{label}.after must reference an operator in this chain")
        consumers = _strings(tensor.get("consumers", []), f"{label}.consumers")
        external = _strings(
            tensor.get("external_consumers", []), f"{label}.external_consumers"
        )
        if set(external) & set(names):
            raise ValueError(f"{label}.external_consumers must be outside the chain")
        for consumer in consumers:
            if consumer not in positions or (
                producer is not None and positions[consumer] <= positions[producer]
            ):
                raise ValueError(
                    f"{label}: consumer must follow producer in this chain"
                )
        for key in ("is_graph_output", "preserve_write"):
            if key in tensor and type(tensor[key]) is not bool:
                raise ValueError(f"{label}.{key} must be boolean")
        complete = producer is not None and all(
            key in tensor
            for key in (
                "consumers",
                "external_consumers",
                "is_graph_output",
                "preserve_write",
            )
        )
        if not complete:
            missing.append(
                f"{label}: producer and complete consumer/materialization contract"
            )
        # One read per distinct internal consumer; callers must deduplicate aliases.
        reads = len(consumers) if complete else 0
        write = (
            int(
                bool(reads)
                and not (
                    external or tensor["is_graph_output"] or tensor["preserve_write"]
                )
            )
            if complete
            else 0
        )
        saved = size * (reads + write)
        gm_bytes += saved
        tensors.append(
            {
                "id": tensor_id,
                "eliminable_reads": reads,
                "eliminable_writes": write,
                "saved_bytes": saved,
            }
        )
    if "intermediates" not in spec:
        missing.append("intermediates (explicit [] allowed for independent operations)")

    launch_us = (
        sum(op["launch_us"] for op in operators)
        if operators
        and all(
            "launch_us" in op and f"operators.{op['name']}.launch_us" not in gaps
            for op in operators
        )
        else None
    )
    launch_saving = (
        launch_us - effective_estimate["fused_launch_us"]
        if launch_us is not None and "fused_launch_us" in effective_estimate
        else None
    )
    gm_saving = gm_bytes / (bandwidth * 1000) if bandwidth is not None else None
    baseline_ready = (
        baseline.get("accuracy_checked") is True
        and "kernel_us" in baseline
        and bool(baseline.get("evidence_ref"))
        and "baseline.kernel_us" not in gaps
    )
    timing_missing = [f"provenance.{field}: {reason}" for field, reason in gaps.items()]
    if not baseline_ready:
        timing_missing.append("passed baseline accuracy, kernel_us and evidence_ref")
    if launch_saving is None:
        timing_missing.append("per-operator launch_us and estimate.fused_launch_us")
    if gm_saving is None:
        timing_missing.append("estimate.effective_gm_bandwidth_gbps")
    if "extra_device_us" not in effective_estimate:
        timing_missing.append(
            "estimate.extra_device_us (zero requires independent cost evidence)"
        )
    if "calls_per_step" not in context:
        timing_missing.append("context.calls_per_step")
    # Host dispatch and device work may overlap: never add both as e2e savings.
    device_saving = (
        min(gm_saving, baseline["kernel_us"]) - effective_estimate["extra_device_us"]
        if baseline_ready
        and gm_saving is not None
        and "extra_device_us" in effective_estimate
        else None
    )
    potential = (
        max(launch_saving, device_saving, 0) * context["calls_per_step"]
        if not timing_missing
        else None
    )
    for label, value in (
        ("aggregate GM bytes", gm_bytes),
        ("aggregate launch_us", launch_us),
        ("GM saving", gm_saving),
        ("ranking proxy", potential),
    ):
        if value is not None:
            _number(value, label)
    score = (
        round(100 * (potential / (potential + 10)), 2)
        if potential is not None
        else None
    )
    risks = []
    if device_saving is not None and device_saving < 0:
        risks.append(
            "estimated device regression; benchmark the tradeoff before prioritizing"
        )
    if (
        launch_us is not None
        and effective_estimate.get("fused_launch_us", 0) > launch_us
    ):
        risks.append(
            "estimated host dispatch regression; benchmark the tradeoff before prioritizing"
        )
    if len(operators) < 2:
        rejected.append("at least two operators are required")
    if rejected:
        decision = "reject"
    elif missing:
        decision = "needs-evidence"
    elif timing_missing or risks:
        decision = "measure-first"
    else:
        decision = (
            "high-priority"
            if score >= 60
            else "measure-first"
            if score >= 35
            else "low-priority"
        )
    feasibility = "rejected" if rejected else "unknown" if missing else "verified"
    return {
        "schema_version": 2,
        "decision": decision,
        "feasibility": feasibility,
        "score": score if feasibility == "verified" else None,
        "confidence": "conditional-estimate"
        if feasibility == "verified" and not timing_missing
        else "insufficient-evidence",
        "chain": names,
        "operators": operators,
        "intermediates": intermediates,
        "context": context,
        "baseline": baseline,
        "verification": verification,
        "estimate": estimate,
        "provenance": spec.get("provenance", {}),
        "outputs": spec.get("outputs", []),
        "resources": spec.get("resources", []),
        "resource_budgets": resource_budgets,
        "operator_count": len(operators),
        "baseline_launch_us": launch_us,
        "estimated_intermediate_gm_bytes": gm_bytes,
        "tensor_savings": tensors,
        "benefits": {
            "launch_saving_us_per_call": launch_saving,
            "gm_transfer_saving_us_per_call": gm_saving,
            "net_device_saving_us_per_call": device_saving,
            "ranking_proxy_us_per_step": potential
            if feasibility == "verified"
            else None,
        },
        "reasons": rejected,
        "risks": risks,
        "required_evidence": missing
        + timing_missing
        + [
            "fused accuracy, actual kernel composition/loading and same-workload e2e benchmark before adoption"
        ],
        "assumptions": [
            "verification flags are caller claims backed by evidence_refs, not automated graph proof",
            "tensor ids describe distinct storage; one read per listed internal consumer",
            "GM savings assume tile-local forwarding; launch_us measures host dispatch overhead, not device duration",
            "negative host/device savings preserve estimated regressions; device savings model only traffic removal minus supplied extra cost, not compute or overlap gains",
            "ranking uses max(host, net device) to avoid summing overlapping work; this is not predicted e2e speedup",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--evidence-root",
        type=Path,
        help="Base for evidence references; defaults to the chain.json directory",
    )
    args = parser.parse_args()
    try:
        spec = json.loads(args.spec.read_text(encoding="utf-8"))
        result = analyze(spec)
        result["evidence_files"] = check_evidence_files(
            spec, args.evidence_root or args.spec.parent
        )
        rendered = (
            json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        )
        if args.output:
            args.output.write_text(rendered, encoding="utf-8")
        else:
            print(rendered, end="")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
