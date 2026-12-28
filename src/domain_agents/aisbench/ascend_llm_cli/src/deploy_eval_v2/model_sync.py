"""AISBench adapter for the shared artifact-transfer capability.

The transfer engine lives in ``domain_agents.common.artifact_transfer``. This
module only derives the frozen source/target from the AISBench plan, maps the
generic receipt back to the existing ``model-sync`` response, and keeps the
existing evidence shape and ``MODEL_SYNC_*`` error codes.
"""

from __future__ import annotations

from importlib.util import find_spec
import re
from pathlib import Path

from .protocol import ProtocolError, encode, envelope, now


def _transfer_engine():
    """Only sync and its deploy gate need the engine. Frozen review is pure."""
    if find_spec(f"{__package__}._artifact_transfer") is not None:
        # Prefer the version frozen into this runtime over any host installation.
        from . import _artifact_transfer as transfer
        from ._artifact_transfer import evidence
    else:
        from domain_agents.common import artifact_transfer as transfer
        from domain_agents.common.artifact_transfer import evidence
    return transfer, evidence


def sync_mode(plan: dict) -> str:
    """Return the operational switch; an absent field means ``auto``."""
    sync = (plan.get("deployment") or {}).get("model_sync")
    if isinstance(sync, dict) and sync.get("mode") == "off":
        return "off"
    return "auto"


def _applicable_hosts(plan: dict) -> set:
    """Nodes that make weight sync applicable for the plan's topology.

    PD sync applies across the two model hosts; colocated sync applies only to a
    single logical mixed instance declared across two nodes (dual-host TP).
    """
    from .topology import placement_entries
    deployment = plan.get("deployment") or {}
    topology = deployment.get("topology")
    instances = [item for item in deployment.get("instances", []) if isinstance(item, dict)]
    if topology == "pd":
        return {entry["node"] for item in instances for entry in placement_entries(item)}
    if topology == "colocated":
        hosts = set()
        for item in instances:
            if item.get("role") != "mixed":
                continue
            entries = placement_entries(item)
            if len(entries) > 1:
                hosts.update(entry["node"] for entry in entries)
        return hosts
    return set()


def is_applicable(plan: dict) -> bool:
    """Sync applies to existing dual-host PD and dual-host colocated plans.

    Every other shape ignores ``deployment.model_sync`` completely, so a stale
    field can neither enable sync on a single host nor fail an owned deployment.
    """
    deployment = plan.get("deployment") or {}
    return (sync_mode(plan) != "off"
            and (deployment.get("runtime") or {}).get("mode") == "existing_container"
            and len(_applicable_hosts(plan)) == 2)


def derive_spec(plan: dict, bindings: dict):
    """Return the frozen sync source/target or None when sync does not apply."""
    if not is_applicable(plan):
        return None
    deployment = plan.get("deployment") or {}
    nodes = bindings.get("nodes") or {}
    if len(nodes) != 2:
        raise ProtocolError("MODEL_SYNC_NODE_COUNT")
    self_nodes = [key for key, node in nodes.items()
                  if isinstance(node, dict)
                  and isinstance(node.get("container"), dict)
                  and node["container"].get("self") is True]
    if len(self_nodes) != 1:
        raise ProtocolError("MODEL_SYNC_SOURCE")
    source = self_nodes[0]
    model_id = str((deployment.get("model") or {}).get("id") or "")
    if not model_id:
        raise ProtocolError("MODEL_SYNC_MODEL_ID")
    from .topology import placement_entries
    model_nodes = {entry["node"]
                   for item in deployment.get("instances", [])
                   if item.get("role") in ("prefill", "decode", "mixed")
                   for entry in placement_entries(item)}
    if source not in model_nodes:
        raise ProtocolError("MODEL_SYNC_SOURCE")
    targets = sorted(model_nodes - {source})
    if len(targets) != 1:
        raise ProtocolError("MODEL_SYNC_TARGET")
    target = targets[0]
    source_binding = nodes[source]
    target_binding = nodes[target]
    source_path = (source_binding.get("model_paths") or {}).get(model_id)
    target_path = (target_binding.get("model_paths") or {}).get(model_id)
    if not isinstance(source_path, str) or not source_path.startswith("/"):
        raise ProtocolError("MODEL_SYNC_MODEL_PATH")
    if not isinstance(target_path, str) or not target_path.startswith("/"):
        raise ProtocolError("MODEL_SYNC_MODEL_PATH")
    return {
        "task_id": plan.get("task_id"),
        "model_id": model_id,
        "source": {"node": source, "path": source_path, "binding": source_binding},
        "target": {"node": target, "path": target_path, "binding": target_binding},
    }


def _transfer_plan(spec, mode, evidence_dir=None):
    source, target = spec["source"], spec["target"]
    binding = target.get("binding") or {}
    plan = {
        "schema_version": "artifact-transfer/1",
        "transfer_id": str(spec.get("task_id") or "") + ":" + str(spec.get("model_id") or ""),
        "artifact_id": spec.get("model_id"),
        "mode": mode,
        "source": {"node": source.get("node"), "path": source["path"],
                   "transport": "local"},
        "target": {
            "node": target.get("node"),
            "path": target["path"],
            "guard_root": binding.get("guard_root"),
            "transport": "ssh",
            "host": binding.get("host") or target.get("node"),
            "container": binding.get("container") or {},
            "python": binding.get("python") or "/usr/bin/python3",
        },
        "marker_namespace": "model-sync",
        "marker_meta": {
            "task_id": spec.get("task_id"),
            "model_id": spec.get("model_id"),
            "source_node": source.get("node"),
            "target_node": target.get("node"),
            "target_path": target.get("path"),
        },
        "limits": {"timeout_s": 3600},
    }
    if evidence_dir is not None:
        plan["evidence_dir"] = str(evidence_dir)
    return plan


def _map_code(code):
    mapped = {
        "TARGET_CONFLICT": "MODEL_SYNC_DEST_CONFLICT",
        "NOT_READY": "MODEL_SYNC_NOT_READY",
        "STALE": "MODEL_SYNC_STALE",
        "TIMEOUT": "MODEL_SYNC_TIMEOUT",
        "CANCELLED": "MODEL_SYNC_CANCELLED",
        "NO_SPACE": "MODEL_SYNC_NO_SPACE",
        "TAR_UNAVAILABLE": "MODEL_SYNC_TAR_UNAVAILABLE",
        "TRANSFER_FAILED": "MODEL_SYNC_TRANSFER",
        "VERIFY_FAILED": "MODEL_SYNC_VERIFY_FAILED",
        "SOURCE_MISSING": "MODEL_SYNC_SOURCE_MISSING",
        "SOURCE_EMPTY": "MODEL_SYNC_SOURCE_EMPTY",
        "SOURCE_SYMLINK": "MODEL_SYNC_SOURCE_SYMLINK",
        "SOURCE_NOT_REGULAR": "MODEL_SYNC_SOURCE_NOT_REGULAR",
        "GUARD_ROOT": "MODEL_SYNC_GUARD_ROOT",
        "REMOTE_TRANSPORT": "MODEL_SYNC_TRANSPORT",
    }.get(code)
    if mapped:
        return mapped
    if code.startswith("REMOTE_"):
        return "MODEL_SYNC_" + code
    return "MODEL_SYNC_" + code if code else "MODEL_SYNC_INTERNAL"


def _target_row(target, status, copied_bytes=0):
    row = {"node": target.get("node"), "path": target.get("path"),
           "state": target.get("state")}
    if target.get("detail"):
        row["detail"] = target["detail"]
    if status == "COPIED":
        row["copied_bytes"] = copied_bytes
    if target.get("marker_sha256"):
        row["marker_sha256"] = target["marker_sha256"]
    return row


def run(request: dict, config: dict, *, remote_factory=None):
    """Execute the check/sync stage tool for one frozen task."""
    from .publication_cli import task_binding
    from .compiler import verify_frozen

    fields = {"task_ref", "input_directory", "bundle_sha256", "runtime_sha256", "mode"}
    if (not isinstance(request, dict) or set(request) != fields or
            request.get("mode") not in ("check", "sync")):
        raise ProtocolError("INVALID_INPUT: model-sync request")
    for key in ("bundle_sha256", "runtime_sha256"):
        if not isinstance(request.get(key), str) or not re.fullmatch("[a-f0-9]{64}", request[key]):
            raise ProtocolError("INVALID_INPUT: model-sync digest")
    task = request["task_ref"]
    binding = task_binding(config, task, delivery=True)
    values = verify_frozen(request["input_directory"], request["bundle_sha256"],
                           request["runtime_sha256"])
    plan, bindings = values["plan.json"], values["bindings.json"]
    if plan.get("task_id") != task or plan.get("intent") != "deploy":
        raise ProtocolError("INVALID_INPUT: model-sync task identity")
    spec = derive_spec(plan, bindings)
    mode = request["mode"]
    if spec is None:
        response = envelope(task, 0)
        response["model_sync"] = {"mode": mode, "status": "DISABLED"}
        return response

    evidence_dir = Path(binding["task_root"]) / "evidence" / "model-sync"
    evidence = {
        "schema_version": "1.0",
        "task_id": task,
        "mode": mode,
        "status": "FAILED",
        "source": {"node": spec["source"]["node"], "path": spec["source"]["path"]},
        "targets": [{"node": spec["target"]["node"], "path": spec["target"]["path"],
                     "state": "UNVERIFIED"}],
        "copied_bytes": 0,
        "finished_at": now(),
    }
    transfer_plan = _transfer_plan(spec, mode, evidence_dir)
    transfer, transfer_evidence = _transfer_engine()
    try:
        receipt = transfer.execute(transfer_plan, remote_factory=remote_factory)
    except transfer.TransferError as error:
        code = _map_code(error.code)
        source = error.details.get("source") or {}
        target = error.details.get("target") or {}
        row = {"node": target.get("node", spec["target"]["node"]),
               "path": target.get("path", spec["target"]["path"]),
               "state": target.get("state", "UNVERIFIED")}
        if target.get("detail"):
            row["detail"] = target["detail"]
        evidence.update(
            status="FAILED",
            error_code=code,
            source={"node": spec["source"]["node"], "path": spec["source"]["path"],
                    **{key: source[key] for key in
                       ("manifest_sha256", "file_count", "total_bytes") if key in source}},
            targets=[row],
            copied_bytes=error.details.get("copied_bytes", 0),
            finished_at=now())
        transfer_evidence.write(evidence_dir, evidence)
        raise ProtocolError(code) from error
    except Exception:
        evidence.update(status="FAILED", error_code="MODEL_SYNC_INTERNAL",
                        finished_at=now())
        transfer_evidence.write(evidence_dir, evidence)
        raise

    source = receipt.get("source") or {}
    target = receipt.get("target") or {}
    row = _target_row(target, receipt["status"], receipt.get("copied_bytes", 0))
    evidence.update(
        status=receipt["status"],
        source={"node": source.get("node"), "path": source.get("path"),
                "manifest_sha256": source.get("manifest_sha256"),
                "file_count": source.get("file_count"),
                "total_bytes": source.get("total_bytes")},
        targets=[row],
        copied_bytes=receipt.get("copied_bytes", 0),
        finished_at=now())
    evidence_path = transfer_evidence.write(evidence_dir, evidence)

    response = envelope(task, 0)
    response["model_sync"] = {
        "mode": mode,
        "status": receipt["status"],
        "source": {"node": source.get("node"), "path": source.get("path"),
                   "manifest_sha256": source.get("manifest_sha256"),
                   "file_count": source.get("file_count"),
                   "total_bytes": source.get("total_bytes")},
        "targets": [row],
        "evidence_ref": str(evidence_path),
    }
    if len(encode(response)) > 8192:
        response["model_sync"].pop("targets", None)
        response["model_sync"]["target_count"] = 1
    return response


def verify_ready(plan: dict, bindings: dict, *, remote_factory=None):
    """Deploy gate: marker plus target stat must match, without re-reading weights."""
    spec = derive_spec(plan, bindings)
    if spec is None:
        return {"status": "DISABLED"}
    transfer, _ = _transfer_engine()
    try:
        receipt = transfer.execute(_transfer_plan(spec, "verify"), remote_factory=remote_factory)
    except transfer.TransferError as error:
        raise ProtocolError(_map_code(error.code)) from error
    target = receipt.get("target") or {}
    return {"status": "READY", "target": spec["target"]["node"],
            "marker_sha256": target.get("marker_sha256")}
