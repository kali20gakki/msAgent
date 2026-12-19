"""Protect leases associated with interrupted deployments from the retired runner."""
from pathlib import Path


def check_legacy_cleanup(workspace):
    """Require operator-confirmed cleanup for a recorded legacy deployment."""
    root = Path(workspace).resolve()
    for marker in root.rglob("tuner-pd-inflight.json"):
        raise ValueError(f"Previous OptiX PD cleanup remains unconfirmed: {marker}")
