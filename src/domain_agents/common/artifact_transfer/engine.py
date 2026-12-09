"""check / sync / verify semantics for one frozen transfer plan."""

from __future__ import annotations

import hashlib
import os
import time
import uuid

from .contract import (
    DEFAULT_TIMEOUT_SEC, RECEIPT_VERSION, TransferError, digest, validate_plan,
)
from .manifest import build_manifest, manifest_summary
from .remote import Remote

STAGING_SUFFIX = ".artifact-transfer-"


def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def marker_path(plan):
    guard = plan["target"]["guard_root"]
    namespace = plan.get("marker_namespace") or "artifact-transfer"
    key = hashlib.sha256(plan["target"]["path"].encode("utf-8")).hexdigest()
    return guard.rstrip("/") + "/" + namespace + "/" + key + ".json"


def _marker_value(plan, manifest_info, stat_info):
    value = dict(plan.get("marker_meta") or {})
    value.update({
        "schema_version": "1.0",
        "source_manifest_sha256": manifest_info["manifest_sha256"],
        "file_count": manifest_info["file_count"],
        "total_bytes": manifest_info["total_bytes"],
        "stat_sha256": stat_info["stat_sha256"],
        "completed_at": _now(),
    })
    return value


def _check_marker(remote, path, plan, manifest_info):
    value = remote.read_marker(path)
    marker = value.get("marker")
    if not isinstance(marker, dict):
        return None
    for key, wanted in (plan.get("marker_meta") or {}).items():
        if marker.get(key) != wanted:
            return None
    if marker.get("source_manifest_sha256") != manifest_info["manifest_sha256"]:
        return None
    if (marker.get("file_count") != manifest_info["file_count"]
            or marker.get("total_bytes") != manifest_info["total_bytes"]):
        return None
    if not isinstance(marker.get("stat_sha256"), str):
        return None
    return marker


def _target_state(remote, target_path, manifest_info, marker):
    if marker is not None:
        stat = remote.stat(target_path)
        if stat.get("state") == "EXISTS" and stat.get("stat_sha256") == marker.get("stat_sha256"):
            return "MATCH_FAST", {"stat_sha256": stat["stat_sha256"]}
    probe = remote.probe(target_path)
    state = probe.get("state")
    if state in ("ABSENT", "EMPTY"):
        return state, probe
    if state != "EXISTS":
        return "CONFLICT", probe
    if probe.get("manifest_sha256") == manifest_info["manifest_sha256"]:
        return "MATCH", probe
    return "CONFLICT", probe


def _copy(remote, plan, manifest_info, *, timeout, cancelled=None):
    target = plan["target"]["path"]
    staging = target + STAGING_SUFFIX + uuid.uuid4().hex[:16]
    parent = os.path.dirname(target) or "/"
    try:
        if not remote.has_tar():
            raise TransferError("TAR_UNAVAILABLE", "remote tar is unavailable")
        free = remote.disk_free(parent)
        required = int(manifest_info["total_bytes"] * 1.05) + 64 * 1024 * 1024
        if free and free < required:
            raise TransferError("NO_SPACE", "target has insufficient free space")
        remote.mkdir(staging)
        copied = remote.stream_tar(plan["source"]["path"], staging,
                                   timeout=timeout, cancelled=cancelled)
        probe = remote.probe(staging)
        if (probe.get("state") != "EXISTS"
                or probe.get("manifest_sha256") != manifest_info["manifest_sha256"]
                or probe.get("file_count") != manifest_info["file_count"]
                or probe.get("total_bytes") != manifest_info["total_bytes"]):
            raise TransferError("VERIFY_FAILED", "staged content differs from the source")
        remote.rename(staging, target)
        stat = remote.stat(target)
        marker = _marker_value(plan, manifest_info, stat)
        remote.write_marker(marker_path(plan), marker)
        return copied, marker
    except TransferError:
        try:
            remote.remove(staging)
        except Exception:
            pass
        raise
    except Exception as error:
        try:
            remote.remove(staging)
        except Exception:
            pass
        raise TransferError("TRANSFER_FAILED", str(error)[:300]) from error


def _source_receipt(plan, info):
    return {
        "node": plan["source"].get("node"),
        "path": plan["source"]["path"],
        "manifest_sha256": info["manifest_sha256"],
        "file_count": info["file_count"],
        "total_bytes": info["total_bytes"],
    }


def _receipt(plan, status, source, target, copied_bytes=0):
    value = {
        "schema_version": RECEIPT_VERSION,
        "transfer_id": plan["transfer_id"],
        "mode": plan["mode"],
        "status": status,
        "source": source,
        "target": target,
        "copied_bytes": copied_bytes,
    }
    if plan.get("artifact_id") is not None:
        value["artifact_id"] = plan["artifact_id"]
    return value


def check(plan, *, remote_factory=None):
    remote = (remote_factory or Remote)(plan["target"])
    manifest = build_manifest(plan["source"]["path"])
    info = manifest_summary(manifest)
    marker = _check_marker(remote, marker_path(plan), plan, info)
    state, detail = _target_state(remote, plan["target"]["path"], info, marker)
    target = {"node": plan["target"].get("node"), "path": plan["target"]["path"],
              "state": state}
    if detail:
        target["detail"] = detail
    return _receipt(plan, "CHECKED", _source_receipt(plan, info), target)


def sync(plan, *, remote_factory=None):
    remote = (remote_factory or Remote)(plan["target"])
    manifest = build_manifest(plan["source"]["path"])
    info = manifest_summary(manifest)
    marker = _check_marker(remote, marker_path(plan), plan, info)
    state, detail = _target_state(remote, plan["target"]["path"], info, marker)
    source = _source_receipt(plan, info)
    timeout = (plan.get("limits") or {}).get("timeout_s", DEFAULT_TIMEOUT_SEC)
    if state == "ABSENT":
        try:
            copied, written = _copy(remote, plan, info, timeout=timeout)
        except TransferError as error:
            error.details.setdefault("source", source)
            error.details.setdefault("target", {
                "node": plan["target"].get("node"), "path": plan["target"]["path"],
                "state": "UNVERIFIED"})
            raise
        return _receipt(plan, "COPIED", source, {
            "node": plan["target"].get("node"), "path": plan["target"]["path"],
            "state": "COPIED", "marker_sha256": digest(written),
        }, copied_bytes=copied)
    if state in ("MATCH", "MATCH_FAST"):
        stat = remote.stat(plan["target"]["path"])
        written = _marker_value(plan, info, stat)
        remote.write_marker(marker_path(plan), written)
        return _receipt(plan, "SKIPPED", source, {
            "node": plan["target"].get("node"), "path": plan["target"]["path"],
            "state": "SKIPPED", "marker_sha256": digest(written),
        })
    error = TransferError("TARGET_CONFLICT", "target exists and differs")
    error.details.update({
        "source": source,
        "target": {"node": plan["target"].get("node"),
                   "path": plan["target"]["path"],
                   "state": state if state != "EXISTS" else "CONFLICT",
                   "detail": detail},
    })
    raise error


def verify(plan, *, remote_factory=None):
    remote = (remote_factory or Remote)(plan["target"])
    path = marker_path(plan)
    value = remote.read_marker(path)
    marker = value.get("marker")
    if not isinstance(marker, dict):
        raise TransferError("NOT_READY", "transfer marker is missing")
    for key, wanted in (plan.get("marker_meta") or {}).items():
        if marker.get(key) != wanted:
            raise TransferError("NOT_READY", "transfer marker identity differs")
    if not isinstance(marker.get("source_manifest_sha256"), str):
        raise TransferError("NOT_READY", "transfer marker has no source digest")
    stat = remote.stat(plan["target"]["path"])
    if stat.get("state") != "EXISTS":
        raise TransferError("NOT_READY", "transfer target is missing")
    if stat.get("stat_sha256") != marker.get("stat_sha256"):
        raise TransferError("STALE", "transfer target changed after sync")
    return _receipt(plan, "READY", {
        "node": plan["source"].get("node"), "path": plan["source"]["path"],
    }, {
        "node": plan["target"].get("node"), "path": plan["target"]["path"],
        "state": "READY", "marker_sha256": digest(marker),
    })


def execute(plan, *, remote_factory=None):
    """Run one validated transfer plan and return its receipt."""
    validate_plan(plan)
    if plan["mode"] == "check":
        return check(plan, remote_factory=remote_factory)
    if plan["mode"] == "sync":
        return sync(plan, remote_factory=remote_factory)
    return verify(plan, remote_factory=remote_factory)
