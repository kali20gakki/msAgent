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
    compose_final_resolved,
    write_final_composition,
)

KIND = "final.compose"


def run(context: Any, deps: ExecutorDeps) -> Any:
    """Compose role outputs and write composition/resolved under final_bench/."""
    params = context.task.params
    baseline = params.get("resolved")
    try:
        resolved, composition = compose_final_resolved(
            deps.run_dir, baseline, accepted=params.get("accepted")
        )
    except ValueError as exc:
        return failed(
            f"Final Bench 配置组装失败：{exc}。请核对 baseline/resolved.json 与收账记录后恢复",
            ERROR_CONTRACT,
        )

    try:
        write_final_composition(deps.run_dir, resolved, composition)
    except OSError as exc:
        return failed(
            f"Final Bench 配置写入失败：{exc}。请确认 final_bench 目录可写且磁盘空间充足后恢复",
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
