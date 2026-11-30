"""Run OptiX PD with a Tuner lease check at the plugin placement boundary."""

from __future__ import annotations

import json
import hashlib
import os
import runpy
import sys
import uuid
from pathlib import Path

from domain_agents.optix.pd_resources import (
    validate_optix_devices,
    validate_optix_ports,
    check_optix_port_availability,
)


def baseline_connector(deployment):
    """Read the transport from both frozen services instead of template defaults."""
    connectors = []
    for service in deployment["services"]:
        if service["role"] not in {"prefill", "decode"}:
            continue
        argv = service["argv"]
        raw = next((arg.split("=", 1)[1] for arg in argv if arg.startswith("--kv-transfer-config=")), None)
        if raw is None and "--kv-transfer-config" in argv:
            index = argv.index("--kv-transfer-config")
            if index + 1 < len(argv):
                raw = argv[index + 1]
        if raw is None:
            raise ValueError("frozen PD service lacks KV transfer configuration")
        try:
            config = json.loads(raw)
        except json.JSONDecodeError:
            # Legacy resolved recipes preserve shell-escaped JSON quotes.
            config = json.loads(raw.replace('\\"', '"'))
        connector = config.get("kv_connector") if isinstance(config, dict) else None
        if not isinstance(connector, str) or not connector:
            raise ValueError("frozen PD service lacks a KV connector")
        connectors.append(connector)
    if not connectors or len(set(connectors)) != 1:
        raise ValueError("frozen P/D services must use the same KV connector")
    return connectors[0]


def run_guarded(binding, arguments):
    """Install the guard in the OptiX process, before executing its entrypoint.

    OptiX's PD adapter calls validate_runtime_placement immediately before
    archiving the launch and doing remote I/O. The wrapper retains the original
    checks and adds the lease check on the very same configured simulator.
    """
    from optix.optimizer import pd_adapter

    original = pd_adapter.validate_runtime_placement
    previous_argv = sys.argv
    previous_connector = os.environ.get("PD_KV_CONNECTOR")
    os.environ["PD_KV_CONNECTOR"] = baseline_connector(binding["deployment"])

    def checked(simulator):
        nodes = original(simulator)
        validate_optix_devices(simulator, binding["deployment"])
        used = validate_optix_ports(simulator, binding["grant"])
        if binding["grant"].get("port_policy") == "all":
            check_optix_port_availability(binding["deployment"], used, Path.cwd() / "tuner-port-probe")
        return nodes

    pd_adapter.validate_runtime_placement = checked
    sys.argv = ["optix", *arguments]
    try:
        return runpy.run_module("optix", run_name="__main__", alter_sys=True)
    finally:
        sys.argv = previous_argv
        pd_adapter.validate_runtime_placement = original
        if previous_connector is None:
            os.environ.pop("PD_KV_CONNECTOR", None)
        else:
            os.environ["PD_KV_CONNECTOR"] = previous_connector


def require_native_pd_cleanup(workspace):
    """Keep the Tuner lease if an OptiX run did not confirm remote cleanup."""
    root = Path(workspace).resolve()
    for marker in root.rglob("tuner-pd-inflight.json"):
        if marker.is_symlink() or not marker.resolve().is_relative_to(root):
            raise ValueError("OptiX PD cleanup marker escapes workspace")
        raise ValueError(f"OptiX PD launch or remote cleanup remains unconfirmed: {marker}")


def archive_interrupted_markers(workspace):
    """Preserve stale markers without claiming that remote cleanup succeeded.

    Caller must first establish that the owning invocation and its marked
    local descendants have exited. Device availability remains a separate gate.
    """
    root = Path(workspace).resolve()
    markers = sorted(root.rglob("tuner-pd-inflight.json"))
    for marker in markers:
        if marker.is_symlink() or not marker.resolve().is_relative_to(root):
            raise ValueError("OptiX PD cleanup marker escapes workspace")
    archived = []
    for marker in markers:
        target = marker.with_name(f"tuner-pd-interrupted-{uuid.uuid4().hex}.json")
        marker.rename(target)
        archived.append(str(target))
    return archived


def main():
    if len(sys.argv) < 6 or sys.argv[1] != "--grant" or sys.argv[3] != "--grant-sha256":
        raise SystemExit("usage: python -m domain_agents.optix.pd_guard --grant GRANT --grant-sha256 SHA OPTIX_ARGS...")
    raw = Path(sys.argv[2]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != sys.argv[4]:
        raise ValueError("Tuner grant changed before OptiX launch")
    grant = json.loads(raw)
    run_guarded(grant, sys.argv[5:])


if __name__ == "__main__":
    main()
