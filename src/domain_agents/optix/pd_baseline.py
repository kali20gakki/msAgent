"""Read the frozen Tuner PD deployment and verify its lease before adaptation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from domain_agents.common.model_service.plan import resources, validate_plan


def load_pd_baseline(brief: dict[str, Any]) -> dict[str, Any]:
    """Return a validated PD deployment; never invent remote resources or roles."""
    reference = brief["baseline_reference"]["launch"]
    recipe_path = Path(reference["recipe_ref"]).resolve()
    allowed = {Path(item).resolve() for item in brief["process"]["read_only_paths"]}
    if recipe_path not in allowed:
        raise ValueError("baseline deployment recipe is not authorized for reading")
    recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
    plan = validate_plan(recipe["deployment"])
    nodes, ports = resources(plan)
    grant = brief["resource_grant"]
    if nodes != grant["nodes"] or ports != grant["service_ports"]:
        raise ValueError("baseline deployment resources differ from the grant")
    if plan["mechanism"] != "pd_disaggregated":
        raise ValueError("expected a PD-disaggregated deployment")
    sent = reference.get("multi_node")
    if not isinstance(sent, dict) or sent.get("mechanism") != plan["mechanism"]:
        raise ValueError("brief multi-node mechanism differs from baseline recipe")
    if sent.get("workers") != plan["services"]:
        raise ValueError("brief multi-node services differ from baseline recipe")
    return plan
