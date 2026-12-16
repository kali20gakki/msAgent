"""FINAL_BENCH delivery-stack composition executor."""
from __future__ import annotations

import logging
from typing import Any

from tuner.executors.base import (
    ERROR_CONTRACT,
    ExecutorDeps,
    artifact,
    failed,
    succeeded,
)
from tuner.final_compose import (
    COMPOSITION_REL,
    RESOLVED_REL,
    FinalComposeError,
    compose_final_resolved,
)
from tuner.state.artifacts import atomic_write_json

KIND = "final.compose"


def run(context: Any, deps: ExecutorDeps) -> Any:
    """Compose role outputs and write composition/resolved under final_bench/."""
    params = context.task.params
    baseline = params.get("resolved")
    try:
        resolved, composition = compose_final_resolved(
            deps.run_dir, baseline, accepted=params.get("accepted")
        )
    except (FinalComposeError, OSError, ValueError, TypeError, KeyError) as exc:
        return failed(
            f"FINAL_BENCH delivery-stack composition failed: {exc}",
            ERROR_CONTRACT,
        )

    composition_path = deps.run_dir / COMPOSITION_REL
    resolved_path = deps.run_dir / RESOLVED_REL
    try:
        composition_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(composition_path, composition)
        atomic_write_json(resolved_path, resolved)
    except OSError as exc:
        return failed(
            f"FINAL_BENCH composition write failed: {exc}",
            ERROR_CONTRACT,
        )

    roles = composition.get("roles") or {}
    for warning in composition["warnings"]:
        logging.getLogger(__name__).warning("FINAL_BENCH %s", warning)
    return succeeded(
        artifacts=[
            artifact(COMPOSITION_REL.as_posix(), "final_composition"),
            artifact(RESOLVED_REL.as_posix(), "final_resolved"),
        ],
        metrics={
            "roles": {key: value.get("status") for key, value in roles.items()},
            "warnings": composition.get("warnings") or [],
            "final_resolved_sha256": composition.get("final_resolved_sha256"),
        },
    )


def register(registry: Any, deps: ExecutorDeps) -> None:
    registry.register(KIND, lambda context: run(context, deps))
