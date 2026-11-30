import json
from pathlib import Path

import pytest

from domain_agents.common.model_service.plan import resources, validate_plan
from domain_agents.optix.pd_baseline import load_pd_baseline
from tests.tuner.test_multi_node_deployment import pd_plan


def make_brief(tmp_path):
    plan = validate_plan(pd_plan())
    nodes, ports = resources(plan)
    recipe = tmp_path / "resolved.json"
    recipe.write_text(json.dumps({"deployment": plan}), encoding="utf-8")
    return {
        "baseline_reference": {
            "launch": {
                "recipe_ref": str(recipe),
                "multi_node": {"mechanism": plan["mechanism"], "workers": plan["services"]},
            }
        },
        "resource_grant": {"nodes": nodes, "service_ports": ports, "lease_window_s": 60},
        "process": {"read_only_paths": [str(recipe)]},
    }, plan


def test_pd_baseline_requires_identical_resources_and_roles(tmp_path):
    brief, plan = make_brief(tmp_path)
    assert load_pd_baseline(brief) == plan
    brief["resource_grant"]["nodes"][0]["cards"] = [99]
    with pytest.raises(ValueError, match="resources"):
        load_pd_baseline(brief)


def test_pd_baseline_requires_authorized_and_consistent_recipe(tmp_path):
    brief, _ = make_brief(tmp_path)
    brief["process"]["read_only_paths"] = []
    with pytest.raises(ValueError, match="authorized"):
        load_pd_baseline(brief)
    brief, _ = make_brief(tmp_path)
    brief["baseline_reference"]["launch"]["multi_node"]["workers"][0]["argv"].append("--wrong")
    with pytest.raises(ValueError, match="services differ"):
        load_pd_baseline(brief)

def test_pd_consumes_the_explicit_stage_recipe(tmp_path):
    from domain_agents.common.model_service.inputs import bind_model
    brief, plan = make_brief(tmp_path)
    resolved = bind_model({"model_path": "/models/model", "deployment": plan},
                          {"model_path": "/run/delivered/quant", "quantization": "awq"})
    recipe = Path(brief["baseline_reference"]["launch"]["recipe_ref"])
    recipe.write_text(json.dumps(resolved), encoding="utf-8")
    brief["baseline_reference"]["launch"]["multi_node"]["workers"] = resolved["deployment"]["services"]
    result = load_pd_baseline(brief)
    assert result == resolved["deployment"]
    assert result["services"][-1]["argv"] == plan["services"][-1]["argv"]
    assert "awq" in result["services"][0]["argv"]


def test_pd_does_not_infer_a_model_from_identity(tmp_path):
    brief, plan = make_brief(tmp_path)
    brief["identity"] = {"model": {"path": "/unrequested/model", "quantization": "ascend"}}
    assert load_pd_baseline(brief) == plan
