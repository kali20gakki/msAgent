"""Run OptiX PD with a Tuner lease check at the plugin placement boundary."""

from __future__ import annotations

import json
import hashlib
import runpy
import sys
from pathlib import Path

from domain_agents.optix.pd_resources import (
    validate_optix_devices,
    validate_optix_model_identity,
    validate_optix_ports,
    validate_optix_service_endpoints,
)
from domain_agents.optix.pd_launch import validate_optix_compute_launches


def run_guarded(binding, arguments):
    """Install the guard in the OptiX process, before executing its entrypoint.

    OptiX's PD adapter calls validate_runtime_placement immediately before
    archiving the launch and doing remote I/O. The wrapper retains the original
    checks and adds the lease check on the very same configured simulator.
    """
    from optix.optimizer import pd_adapter

    original = pd_adapter.validate_runtime_placement
    previous_argv = sys.argv

    def checked(simulator):
        nodes = original(simulator)
        validate_optix_devices(simulator, binding["deployment"])
        validate_optix_ports(simulator, binding["grant"])
        validate_optix_service_endpoints(nodes, binding["deployment"], binding["grant"])
        validate_optix_model_identity(simulator, binding["deployment"])
        validate_optix_compute_launches(simulator, binding["deployment"])
        return nodes

    pd_adapter.validate_runtime_placement = checked
    sys.argv = ["optix", *arguments]
    try:
        return runpy.run_module("optix", run_name="__main__", alter_sys=True)
    finally:
        sys.argv = previous_argv
        pd_adapter.validate_runtime_placement = original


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
