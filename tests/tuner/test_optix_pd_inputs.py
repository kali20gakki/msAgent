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


def test_slo_feasibility_ignores_undeclared_axes_and_missing_baseline():
    """未声明＝无事可查；基线延迟缺席＝不拦（降级纪律）。"""
    undeclared = {"objective": {"constraints": {"latency_slo": {}}}, "baseline_reference": {"metrics": {}}}
    pd_inputs.check_slo_feasibility(undeclared)
    no_baseline = {"objective": {"constraints": {"latency_slo": {"tpot": 50}}}, "baseline_reference": {}}
    pd_inputs.check_slo_feasibility(no_baseline)


def test_slo_feasibility_rejects_limit_below_frozen_baseline():
    """12040946 形态：声明 50ms 而冻结基线实测 81ms → 发车前秒级失败。"""
    brief = {
        "objective": {"constraints": {"latency_slo": {"tpot": 50}}},
        "baseline_reference": {"metrics": {"tpot_ms": 81.3, "ttft_ms": 676.4}},
    }
    with pytest.raises(ValueError, match="below the frozen baseline"):
        pd_inputs.check_slo_feasibility(brief)


def test_slo_feasibility_allows_limit_at_or_above_baseline():
    brief = {
        "objective": {"constraints": {"latency_slo": {"tpot": 90, "ttft": 500}}},
        "baseline_reference": {"metrics": {"tpot_ms": 81.3, "ttft_ms": 676.4}},
    }
    with pytest.raises(ValueError, match="ttft SLO"):
        pd_inputs.check_slo_feasibility(brief)
    feasible = {
        "objective": {"constraints": {"latency_slo": {"tpot": 90, "ttft": 700}}},
        "baseline_reference": {"metrics": {"tpot_ms": 81.3, "ttft_ms": 676.4}},
    }
    pd_inputs.check_slo_feasibility(feasible)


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
