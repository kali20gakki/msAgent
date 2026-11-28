import json
from types import SimpleNamespace

import pytest

from domain_agents.optix import pd_inputs


def test_prepared_inputs_preserve_frozen_workload_and_constraints(tmp_path, monkeypatch):
    spec = tmp_path / "bench.json"
    spec.write_text(json.dumps({"perf": {"formal_requests": 48}}), encoding="utf-8")
    recipe = tmp_path / "resolved.json"
    recipe.write_text(json.dumps({"optix": {"search_trials": 6, "allow_concurrency_search": False}}), encoding="utf-8")
    brief = {
        "baseline_reference": {"launch": {"recipe_ref": str(recipe)}},
        "process": {"workspace_dir": str(tmp_path), "read_only_paths": [str(recipe)]},
        "resource_grant": {"nodes": []},
        "objective": {"constraints": {"no_regression_axes": ["ttft"]}},
        "measurement_protocol": {"bench_protocol": {"spec_file": {"path": str(spec)}}},
    }
    monkeypatch.setattr(pd_inputs, "load_pd_baseline", lambda _: {"mechanism": "pd_disaggregated"})
    monkeypatch.setattr(pd_inputs, "check_optix_environment", lambda: None)
    monkeypatch.setattr(pd_inputs, "assign_pd_rpc_ports", lambda nodes, grant: nodes)
    monkeypatch.setattr(pd_inputs, "pd_nodes_from_plan", lambda *_: [{"role": "prefill"}])
    monkeypatch.setattr(pd_inputs, "prepare_benchmark", lambda _: {"models": "frozen"})
    result = pd_inputs.prepare_inputs(brief)
    assert result["optix"]["search_trials"] == 6
    assert result["benchmark_perf"]["formal_requests"] == 48
    assert result["constraints"]["no_regression_axes"] == ["ttft"]
    assert result["nodes"] == [{"role": "prefill"}]


def test_prepare_dispatches_to_native_pd_by_default(tmp_path, monkeypatch):
    from domain_agents.optix import prepare

    brief = {
        "domain": "hyperparam",
        "process": {"workspace_dir": str(tmp_path)},
        "baseline_reference": {"launch": {"multi_node": {"mechanism": "pd_disaggregated"}}},
    }
    path = tmp_path / "handoff_brief.json"
    path.write_text(json.dumps(brief), encoding="utf-8")
    monkeypatch.setattr(prepare, "validate_domain_brief", lambda *args, **kwargs: [])
    monkeypatch.delenv("TUNER_OPTIX_PD_NATIVE", raising=False)
    monkeypatch.setattr(pd_inputs, "prepare_inputs", lambda _: {"mode": "optix_agent_pd_inputs"})
    assert prepare.prepare(path)["mode"] == "optix_agent_pd_inputs"


def test_native_pd_requires_registered_plugin_and_fabric(monkeypatch):
    monkeypatch.setenv("OPTIX_PYTHON", "python")
    monkeypatch.setattr(pd_inputs.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(returncode=2))
    with pytest.raises(ValueError, match="installed vllm_pd_simulator"):
        pd_inputs.check_optix_environment()
    monkeypatch.setattr(
        pd_inputs.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(returncode=3, stdout="proxy missing")
    )
    with pytest.raises(ValueError, match="missing required runtime scripts"):
        pd_inputs.check_optix_environment()
    monkeypatch.setattr(pd_inputs.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(returncode=0))
    pd_inputs.check_optix_environment()


def test_search_trials_preserves_frozen_recipe_and_legacy_default(tmp_path):
    recipe = tmp_path / "resolved.json"
    brief = {
        "baseline_reference": {"launch": {"recipe_ref": str(recipe)}},
        "process": {"read_only_paths": [str(recipe)]},
    }
    cases = [({}, None), ({"search_trials": 15}, 15), ({"search_trials": 6}, 6), ({"search_trials": None}, None)]
    for options, expected in cases:
        recipe.write_text(json.dumps({"optix": options}), encoding="utf-8")
        assert pd_inputs.optix_settings(brief)["search_trials"] == expected
