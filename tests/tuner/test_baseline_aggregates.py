"""基线/终测统计步骤（report.perf_aggregate / report.accuracy_aggregate）的测试。

对应 SDD §6.2（规划点）、§7（统计规则）、§8（失败语义）与 §14.4 O01–O07：
统计只由这两个执行器写聚合件，判定类失败不落盘、带数值证据、human_required。
"""

from __future__ import annotations

import json

import pytest

from test_executors import make_context, make_deps, write_json
from tuner import measurement
from tuner.executors import aisbench_baseline, report

PROTOCOL = aisbench_baseline.PROTOCOL


def perf_round(deps, number, throughput, *, role="measured", session="svc-1", scope="baseline",
               stage="stable", **extra):
    path = measurement.paths(deps.run_dir, scope, "perf", number)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"round": number, "role": role, "output_throughput": throughput,
               "median_ttft_ms": 10.0, "median_tpot_ms": 4.0, "median_itl_ms": 3.0,
               "metric_stage": stage, "baseline_protocol": PROTOCOL,
               "service_session": {"id": session}, "evidence_refs": [],
               "host_load": {"loadavg_1m": 0.5}}
    payload.update(extra)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def accuracy_round(deps, number, value, *, scope="baseline", session="svc-1", **extra):
    path = measurement.paths(deps.run_dir, scope, "accuracy", number)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"round": number, "role": "measured", "dataset": "gpqa_diamond",
               "accuracy_pct": value, "num_samples": 198, "max_out_len": 512,
               "baseline_protocol": PROTOCOL, "service_session": {"id": session},
               "evidence_refs": []}
    payload.update(extra)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def perf_state(deps, throughputs, *, warmup=0):
    for index, value in enumerate(throughputs, start=1):
        perf_round(deps, index, value, role="warmup" if index <= warmup else "measured")


def perf_context(**params):
    return make_context("report.perf_aggregate",
                        {"scope": "baseline", "perf_rounds": 3, "perf_warmup_rounds": 0, **params})


def accuracy_context(**params):
    return make_context("report.accuracy_aggregate",
                        {"scope": "baseline", "trim": True, "accuracy_outlier_pct": 5.0,
                         "accuracy_outlier_spread_ratio": 4.0, **params})


# ------------------------------------------------------------------ 性能统计


def test_perf_aggregate_writes_the_measured_band_and_sources(tmp_path):
    deps = make_deps(tmp_path)
    perf_state(deps, [1000, 1002, 998])
    result = report.perf_aggregate(perf_context(), deps)
    assert result.ok, result.error
    payload = json.loads((deps.run_dir / "baseline/e2e/perf_summary.json").read_text("utf-8"))
    assert payload["rounds"] == 3
    assert payload["throughput_rounds"] == [1000, 1002, 998]
    assert payload["noise_band_pct"] == 0.3
    assert payload["noise_band_limit_pct"] == 5.0
    assert payload["noise_band_generation"] == "measured"
    assert payload["baseline_valid"] is True
    assert payload["warmup_dropped"] is None
    assert payload["metric_stage"] == "stable"
    assert payload["baseline_protocol"] == PROTOCOL
    assert payload["service_session"] == {"id": "svc-1"}
    assert payload["sources"] == [f"baseline/e2e/perf/r{number}.json" for number in (1, 2, 3)]
    assert payload["host_loadavg_rounds"] == [0.5, 0.5, 0.5]


def test_noisy_baseline_stops_but_keeps_measurements(tmp_path):
    deps = make_deps(tmp_path)
    perf_state(deps, [900, 1000, 1100])
    result = report.perf_aggregate(perf_context(), deps)
    assert not result.ok and "14.83%" in result.error and "5%" in result.error
    payload = json.loads((deps.run_dir / "baseline/e2e/perf_summary.json").read_bytes())
    assert payload["baseline_valid"] is False
    assert payload["throughput_median"] == 1000


def test_baseline_noise_limit_includes_boundary_and_respects_override(tmp_path):
    deps = make_deps(tmp_path)
    perf_state(deps, [1000, 1000, 1100])  # IQR=50, MAD=0
    result = report.perf_aggregate(perf_context(), deps)
    assert result.ok and result.metrics["noise_band_pct"] == 5.0
    assert not report.perf_aggregate(perf_context(noise_band_limit_pct=4.99), deps).ok
    perf_state(deps, [1000, 1000, 1101])
    assert not report.perf_aggregate(perf_context(), deps).ok


def test_noisy_final_bench_keeps_measured_result(tmp_path):
    deps = make_deps(tmp_path)
    for n, value in enumerate([900, 1000, 1100], start=1):
        perf_round(deps, n, value, scope="final_bench")
    result = report.perf_aggregate(perf_context(scope="final_bench"), deps)
    assert result.ok and "14.83" in str(result.metrics["warnings"])


def test_complete_measurements_survive_unrelated_broken_round_files(tmp_path, caplog):
    deps = make_deps(tmp_path)
    perf_state(deps, [999, 1000, 1001])
    for n in (1, 2, 3):
        accuracy_round(deps, n, 70.0)
    for kind in ("perf", "accuracy"):
        measurement.paths(deps.run_dir, "baseline", kind, 9).write_bytes(b"{broken")
    assert report.perf_aggregate(perf_context(noise_band_limit_pct="unknown"), deps).ok
    assert report.accuracy_aggregate(accuracy_context(), deps).ok
    for kind in ("perf", "accuracy"):
        payload = json.loads(measurement.paths(deps.run_dir, "baseline", kind).read_bytes())
        assert len(payload["sources"]) == 3 and "r9.json" in str(payload["warnings"])
    assert "noise_band_limit_pct" in caplog.text


def test_perf_aggregate_reports_bad_round_artifacts_by_name(tmp_path):
    deps = make_deps(tmp_path)
    perf_state(deps, [1000, 1000, 1000])
    measurement.paths(deps.run_dir, "baseline", "perf", 3).write_text("{broken", "utf-8")
    result = report.perf_aggregate(perf_context(), deps)
    assert result.status == "failed"
    assert result.metrics["human_required"] == "perf_round_rejected"
    assert "r3.json" in result.error


def test_perf_aggregate_rejects_a_cross_session_baseline(tmp_path):
    deps = make_deps(tmp_path)
    perf_round(deps, 1, 1000, session="svc-1")
    perf_round(deps, 2, 1000, session="svc-2")
    perf_round(deps, 3, 1000, session="svc-1")
    result = report.perf_aggregate(perf_context(), deps)
    assert result.status == "failed"
    assert "svc-2" in result.error
    assert not (deps.run_dir / "baseline/e2e/perf_summary.json").exists()


# ------------------------------------------------------------------ 精度统计


def test_accuracy_aggregate_records_the_baseline_trim(tmp_path):
    deps = make_deps(tmp_path)
    for number, value in enumerate([70.0, 70.5, 82.0], start=1):
        accuracy_round(deps, number, value)
    result = report.accuracy_aggregate(accuracy_context(), deps)
    assert result.ok, result.error
    payload = json.loads((deps.run_dir / "baseline/e2e/accuracy/gpqa.json").read_text("utf-8"))
    assert payload["accuracy_pct"] == 70.25
    assert payload["round_values"] == [70.0, 70.5, 82.0]
    assert payload["accuracy_rounds_total"] == 3
    assert payload["accuracy_rounds_used"] == 2, "被剔的那轮不算进均值轮数"
    assert [item["round"] for item in payload["dropped_rounds"]] == [3]
    assert payload["outlier_rule"] == {"outlier_pct": 5.0, "spread_ratio": 4.0, "center": 70.5}
    assert payload["service_session"] == {"id": "svc-1"}
    assert payload["sources"] == [f"baseline/e2e/accuracy/r{number}.json" for number in (1, 2, 3)]


def test_accuracy_aggregate_requires_three_baseline_rounds(tmp_path):
    deps = make_deps(tmp_path)
    for number, value in enumerate([70.0, 71.0], start=1):
        accuracy_round(deps, number, value)
    result = report.accuracy_aggregate(accuracy_context(), deps)
    assert result.status == "failed"
    assert result.metrics["human_required"] == "accuracy_aggregate_rejected"
    assert not (deps.run_dir / "baseline/e2e/accuracy/gpqa.json").exists()


@pytest.mark.parametrize("raw, expected", [(None, []), (17, ["17"]), ("notice", ["notice"])])
def test_non_list_warnings_do_not_break_aggregation(tmp_path, raw, expected):
    deps = make_deps(tmp_path)
    for index in range(1, 4):
        perf_round(deps, index, 1000, warnings=raw)
        accuracy_round(deps, index, 75, warnings=raw)
    perf = report.perf_aggregate(perf_context(), deps)
    acc = report.accuracy_aggregate(make_context("report.accuracy_aggregate", {}), deps)
    assert perf.ok and acc.ok
    assert acc.metrics["warnings"] == perf.metrics["warnings"] == expected * 3


def test_accuracy_aggregate_final_without_trim_and_with_drift(tmp_path):
    deps = make_deps(tmp_path)
    write_json(deps.run_dir / "baseline/baseline.json",
               {"throughput_median": 1000.0, "gpqa": {"accuracy_pct": 70.0},
                "bench_lock": {}, "metric": "output_throughput"})
    accuracy_round(deps, 1, 71.2, scope="final_bench", warnings=["非关键字段缺失"])
    context = make_context("report.accuracy_aggregate",
                           {"scope": "final_bench", "trim": False,
                            "accuracy_drift_threshold_pp": 2.0})
    result = report.accuracy_aggregate(context, deps)
    assert result.ok, result.error
    payload = json.loads(
        (deps.run_dir / "final_bench/e2e/accuracy/gpqa.json").read_text("utf-8"))
    assert payload["accuracy_pct"] == 71.2
    assert payload["accuracy_rounds_used"] == 1
    assert payload["accuracy_drift_pp"] == 1.2
    assert payload["accuracy_within_threshold"] is True
    assert payload["dropped_rounds"] == []


def test_accuracy_aggregate_final_records_an_out_of_threshold_drift(tmp_path):
    deps = make_deps(tmp_path)
    write_json(deps.run_dir / "baseline/baseline.json",
               {"throughput_median": 1000.0, "gpqa": {"accuracy_pct": 70.0},
                "bench_lock": {}, "metric": "output_throughput"})
    for number, value in enumerate([70.0, 70.0, 90.0], start=1):
        accuracy_round(deps, number, value, scope="final_bench")
    context = make_context("report.accuracy_aggregate",
                           {"scope": "final_bench", "trim": False,
                            "accuracy_drift_threshold_pp": 2.0})
    result = report.accuracy_aggregate(context, deps)
    assert result.ok, result.error
    payload = json.loads(
        (deps.run_dir / "final_bench/e2e/accuracy/gpqa.json").read_text("utf-8"))
    assert payload["accuracy_pct"] == pytest.approx(76.67)
    assert payload["accuracy_within_threshold"] is False, "超门限只记录，不拦收口"
    assert payload["dropped_rounds"] == [], "终测不剔除"


def test_accuracy_aggregate_final_keeps_measurement_without_reference(tmp_path):
    deps = make_deps(tmp_path)
    accuracy_round(deps, 1, 71.2, scope="final_bench")
    context = make_context("report.accuracy_aggregate",
                           {"scope": "final_bench", "trim": False})
    result = report.accuracy_aggregate(context, deps)
    assert result.ok and "baseline/baseline.json" in str(result.metrics["warnings"])
    payload = json.loads((deps.run_dir / "final_bench/e2e/accuracy/gpqa.json").read_bytes())
    assert payload["accuracy_pct"] == 71.2
    assert "accuracy_drift_pp" not in payload


def test_accuracy_aggregate_keeps_the_relaunch_flag(tmp_path):
    deps = make_deps(tmp_path)
    for number, value in enumerate([70.0, 70.0, 70.0], start=1):
        accuracy_round(deps, number, value, relaunched=True if number == 1 else None)
    result = report.accuracy_aggregate(accuracy_context(), deps)
    assert result.ok, result.error
    payload = json.loads((deps.run_dir / "baseline/e2e/accuracy/gpqa.json").read_text("utf-8"))
    assert payload["service_session"] == {"id": "svc-1", "relaunched": True}


# ------------------------------------------------------- 重算与旧口径（D7/D8）


def test_baseline_session_annotations_do_not_change_identity(caplog):
    from tuner.executors.report import _baseline_sessions_compatible as compatible

    perf = {"id": "svc-1", "note": "warm"}
    assert compatible(perf, {"id": "svc-1", "relaunched": False})
    assert "服务 ID 一致" in caplog.text
    assert not compatible(perf, {"id": "svc-2"})
    assert not compatible({**perf, "relaunched": True}, {"id": "svc-1"})


def test_sources_match_drives_the_recompute_decision(tmp_path):
    deps = make_deps(tmp_path)
    perf_state(deps, [1000, 1000, 1000])
    assert report.perf_aggregate(perf_context(), deps).ok
    assert measurement.sources_match(deps.run_dir, "baseline", "perf", protocol=PROTOCOL)
    perf_round(deps, 4, 1000)
    assert not measurement.sources_match(deps.run_dir, "baseline", "perf", protocol=PROTOCOL)
