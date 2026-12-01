"""Run OptiX PD with a Tuner lease check at the plugin placement boundary."""

from __future__ import annotations

import json
import hashlib
import os
import runpy
import subprocess
import sys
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


def run_guarded(binding, arguments, *, record_path=None):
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
        if record_path is not None:
            from domain_agents.optix.pd_recovery import record_placement

            record_placement(record_path, simulator, used)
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
        python = os.environ.get("OPTIX_PYTHON")
        if not python or not marker.with_name("tuner-pd-resources.json").is_file():
            raise ValueError(f"OptiX PD launch or remote cleanup remains unconfirmed: {marker}")
        env = os.environ.copy()
        env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2]) + os.pathsep + env.get("PYTHONPATH", "")
        result = subprocess.run([python, "-m", "domain_agents.optix.pd_recovery", str(root), str(marker)],
                                env=env, capture_output=True, text=True, check=False)
        if result.returncode or marker.exists():
            raise ValueError(f"OptiX PD cleanup remains unconfirmed: {marker}: {result.stderr[-1000:]}")


def main():
    if len(sys.argv) < 6 or sys.argv[1] != "--grant" or sys.argv[3] != "--grant-sha256":
        raise SystemExit("usage: python -m domain_agents.optix.pd_guard --grant GRANT --grant-sha256 SHA OPTIX_ARGS...")
    raw = Path(sys.argv[2]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != sys.argv[4]:
        raise ValueError("Tuner grant changed before OptiX launch")
    grant = json.loads(raw)
    run_guarded(grant, sys.argv[5:], record_path=Path(sys.argv[2]).with_name("tuner-pd-resources.json"))


if __name__ == "__main__":
    main()
