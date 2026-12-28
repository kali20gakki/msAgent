import json
import sys
from types import SimpleNamespace

import pytest

from domain_agents.optix import settings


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
    axes = settings._prior_slot_latency(brief)
    assert axes == {"ttft": 653.1, "tpot": 78.8}


def test_prior_slot_latency_refuses_paths_outside_whitelist(tmp_path):
    """指针不在 read_only 白名单＝不可读，返回 None（不猜数）。"""
    prior = tmp_path / "kernel_result.json"
    prior.write_text(json.dumps({"claimed_summary": {"claimed_latency": {"tpot_ms": 78.8}}}), encoding="utf-8")
    brief = {"process": {"prior_state": str(prior), "read_only_paths": []}}
    assert settings._prior_slot_latency(brief) is None


def test_prior_slot_latency_tolerates_missing_or_malformed_evidence(tmp_path):
    """指针缺席／文件缺失／键不在／读数非法 → 一律 None（探出不填）。"""
    assert settings._prior_slot_latency({"process": {"prior_state": None}}) is None
    missing = tmp_path / "gone.json"
    brief_missing = {"process": {"prior_state": str(missing), "read_only_paths": [str(missing)]}}
    assert settings._prior_slot_latency(brief_missing) is None
    no_latency = tmp_path / "nolat.json"
    no_latency.write_text(json.dumps({"claimed_summary": {}}), encoding="utf-8")
    brief_nolat = {"process": {"prior_state": str(no_latency), "read_only_paths": [str(no_latency)]}}
    assert settings._prior_slot_latency(brief_nolat) is None
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"claimed_summary": {"claimed_latency": {"tpot_ms": "high"}}}), encoding="utf-8")
    brief_bad = {"process": {"prior_state": str(bad), "read_only_paths": [str(bad)]}}
    assert settings._prior_slot_latency(brief_bad) is None
    not_json = tmp_path / "broken.json"
    not_json.write_text("{broken", encoding="utf-8")
    brief_broken = {"process": {"prior_state": str(not_json), "read_only_paths": [str(not_json)]}}
    assert settings._prior_slot_latency(brief_broken) is None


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
    assert settings.latency_slo_source(brief) == {"tpot": 50.0, "ttft": 676.4}


def test_latency_slo_source_falls_back_to_prior_then_baseline(tmp_path):
    """未声明轴：先上一槽位交付实测；上一槽位没测的轴落冻结基线实测——每轴都有值，不允许空。"""
    prior = tmp_path / "kernel_result.json"
    prior.write_text(json.dumps({"claimed_summary": {"claimed_latency": {"tpot_ms": 78.8}}}), encoding="utf-8")
    brief = {
        "process": {"prior_state": str(prior), "read_only_paths": [str(prior)]},
        "baseline_reference": {"metrics": {"tpot_ms": 81.3, "ttft_ms": 676.4}},
    }
    assert settings.latency_slo_source(brief) == {"tpot": 78.8, "ttft": 676.4}


def test_latency_slo_source_uses_baseline_when_no_prior_evidence(tmp_path):
    """上一槽位指针/读数全缺 → 两轴都落冻结基线实测（12040946 数值）。"""
    brief = {"baseline_reference": {"metrics": {"tpot_ms": 81.3, "ttft_ms": 676.4}}}
    assert settings.latency_slo_source(brief) == {"tpot": 81.3, "ttft": 676.4}


@pytest.mark.parametrize("ttft,tpot,selected", [(500, 50, True), (501, 50, False), (500, 51, False)])
def test_optix_limits_and_selection_receipt_without_input_judge(ttft, tpot, selected):
    from domain_agents.optix.selection import build_selection_receipt
    from tuner.domains.brief import build_domain_brief
    from tuner.phases.handlers import _latency_slo_for
    from test_domain_brief_and_verify import _sources

    resolved = {"optix": {"ttft_limit_ms": 500, "tpot_limit_ms": 50}}
    slo = _latency_slo_for("hyperparam", resolved)
    brief = build_domain_brief(_sources(
        slot="hyperparam", latency_slo=slo, no_regression_axes=tuple(sorted(slo)),
        baseline_metrics={"throughput_qps": 100, "ttft_ms": 600, "tpot_ms": 60},
    ))
    assert "judge" not in brief["measurement_protocol"]
    observed = {"generate_speed": 120, "ttft_ms": ttft, "tpot_ms": tpot, "success_rate": 1}
    receipt = build_selection_receipt(
        brief, {"internal_validation": {"observed": observed}},
        proposal_ref="proposals/best.json", proposal_sha256="a" * 64,
    )
    assert receipt["checks"]["no_regression"] is True
    assert receipt["checks"]["latency_slo"] is selected
    assert receipt["selected"] is selected
    assert receipt["judge"]["value"] == 120
