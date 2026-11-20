"""Fail closed when an OptiX-native PD launch did not confirm cleanup."""

from pathlib import Path


def require_native_pd_cleanup(workspace):
    root = Path(workspace).resolve()
    for marker in root.rglob("tuner-pd-inflight.json"):
        if marker.is_symlink() or not marker.resolve().is_relative_to(root):
            raise ValueError("OptiX PD cleanup marker escapes workspace")
        raise ValueError(f"OptiX PD launch or remote cleanup remains unconfirmed: {marker}")
