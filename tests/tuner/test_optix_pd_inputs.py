import json
import sys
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
    assert result["prior_delivered_latency"] == {}


def test_prior_slot_latency_reads_previous_delivered_measurement(tmp_path):
    """未声明 SLO 时上一槽位交付实测作 OptiX 必填 TPOT SLO 的来源。"""
    prior = tmp_path / "kernel_result.json"
    prior.write_text(
        json.dumps(
            {
                "status": "partial",
                "claimed_summary": {
                    "claimed_latency": {
                        "ttft_ms": 653.1,
                        "tpot_ms": 78.8,
                        "baseline_tpot_ms": 83.2,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    brief = {"process": {"prior_state": str(prior), "read_only_paths": [str(prior)]}}
    axes = pd_inputs._prior_slot_latency(brief)
    assert axes == {"ttft": 653.1, "tpot": 78.8}


def test_prior_slot_latency_refuses_paths_outside_whitelist(tmp_path):
    """指针不在 read_only 白名单＝不可读，返回 None（不猜数）。"""
    prior = tmp_path / "kernel_result.json"
    prior.write_text(json.dumps({"claimed_summary": {"claimed_latency": {"tpot_ms": 78.8}}}), encoding="utf-8")
    brief = {"process": {"prior_state": str(prior), "read_only_paths": []}}
    assert pd_inputs._prior_slot_latency(brief) is None


def test_prior_slot_latency_tolerates_missing_or_malformed_evidence(tmp_path):
    """指针缺席／文件缺失／键不在／读数非法 → 一律 None（探出不填）。"""
    assert pd_inputs._prior_slot_latency({"process": {"prior_state": None}}) is None
    missing = tmp_path / "gone.json"
    brief_missing = {"process": {"prior_state": str(missing), "read_only_paths": [str(missing)]}}
    assert pd_inputs._prior_slot_latency(brief_missing) is None
    no_latency = tmp_path / "nolat.json"
    no_latency.write_text(json.dumps({"claimed_summary": {}}), encoding="utf-8")
    brief_nolat = {"process": {"prior_state": str(no_latency), "read_only_paths": [str(no_latency)]}}
    assert pd_inputs._prior_slot_latency(brief_nolat) is None
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"claimed_summary": {"claimed_latency": {"tpot_ms": "high"}}}), encoding="utf-8")
    brief_bad = {"process": {"prior_state": str(bad), "read_only_paths": [str(bad)]}}
    assert pd_inputs._prior_slot_latency(brief_bad) is None
    not_json = tmp_path / "broken.json"
    not_json.write_text("{broken", encoding="utf-8")
    brief_broken = {"process": {"prior_state": str(not_json), "read_only_paths": [str(not_json)]}}
    assert pd_inputs._prior_slot_latency(brief_broken) is None


def test_latency_slo_source_prefers_declared_over_prior_and_baseline(tmp_path):
    """声明轴最高优先级：声明值在场即覆盖后两级来源；未声明轴照常从后级补齐。"""
    prior = tmp_path / "kernel_result.json"
    prior.write_text(
        json.dumps({"claimed_summary": {"claimed_latency": {"tpot_ms": 78.8}}}), encoding="utf-8"
    )
    brief = {
        "objective": {"constraints": {"latency_slo": {"tpot": 50}}},
        "process": {"prior_state": str(prior), "read_only_paths": [str(prior)]},
        "baseline_reference": {"metrics": {"tpot_ms": 81.3, "ttft_ms": 676.4}},
    }
    assert pd_inputs.latency_slo_source(brief) == {"tpot": 50.0, "ttft": 676.4}


def test_latency_slo_source_falls_back_to_prior_then_baseline(tmp_path):
    """未声明轴：先上一槽位交付实测；上一槽位没测的轴落冻结基线实测——每轴都有值，不允许空。"""
    prior = tmp_path / "kernel_result.json"
    prior.write_text(json.dumps({"claimed_summary": {"claimed_latency": {"tpot_ms": 78.8}}}), encoding="utf-8")
    brief = {
        "process": {"prior_state": str(prior), "read_only_paths": [str(prior)]},
        "baseline_reference": {"metrics": {"tpot_ms": 81.3, "ttft_ms": 676.4}},
    }
    assert pd_inputs.latency_slo_source(brief) == {"tpot": 78.8, "ttft": 676.4}


def test_latency_slo_source_uses_baseline_when_no_prior_evidence(tmp_path):
    """上一槽位指针/读数全缺 → 两轴都落冻结基线实测（12040946 数值）。"""
    brief = {"baseline_reference": {"metrics": {"tpot_ms": 81.3, "ttft_ms": 676.4}}}
    assert pd_inputs.latency_slo_source(brief) == {"tpot": 81.3, "ttft": 676.4}


def test_slo_feasibility_ignores_undeclared_axes_and_missing_baseline():
    """未声明时不检查；基线延迟缺席时不提示。"""
    undeclared = {"objective": {"constraints": {"latency_slo": {}}}, "baseline_reference": {"metrics": {}}}
    assert _run_feasibility(undeclared) == ""
    no_baseline = {"objective": {"constraints": {"latency_slo": {"tpot": 50}}}, "baseline_reference": {}}
    assert _run_feasibility(no_baseline) == ""


def _run_feasibility(brief):
    import io

    captured = io.StringIO()
    stdout = sys.stdout
    sys.stdout = captured
    try:
        pd_inputs.check_slo_feasibility(brief)
    finally:
        sys.stdout = stdout
    return captured.getvalue()


def test_slo_feasibility_warns_without_blocking_when_limit_below_baseline(capsys):
    """声明 50ms 而冻结基线实测 81ms → 发车前警告但不拦截（合法目标）。"""
    brief = {
        "objective": {"constraints": {"latency_slo": {"tpot": 50}}},
        "baseline_reference": {"metrics": {"tpot_ms": 81.3, "ttft_ms": 676.4}},
    }
    pd_inputs.check_slo_feasibility(brief)
    out = capsys.readouterr().out
    assert "WARNING: declared tpot SLO 50ms is below the frozen baseline measurement 81.3ms" in out
    assert "valid optimization target" in out
    assert "Confirm this is the intended target" in out


def test_slo_feasibility_warns_per_axis_and_stays_silent_when_feasible(capsys):
    brief = {
        "objective": {"constraints": {"latency_slo": {"tpot": 90, "ttft": 500}}},
        "baseline_reference": {"metrics": {"tpot_ms": 81.3, "ttft_ms": 676.4}},
    }
    pd_inputs.check_slo_feasibility(brief)
    out = capsys.readouterr().out
    assert "ttft SLO 500ms" in out
    assert "tpot SLO 90ms" not in out
    feasible = {
        "objective": {"constraints": {"latency_slo": {"tpot": 90, "ttft": 700}}},
        "baseline_reference": {"metrics": {"tpot_ms": 81.3, "ttft_ms": 676.4}},
    }
    pd_inputs.check_slo_feasibility(feasible)
    assert capsys.readouterr().out == ""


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
