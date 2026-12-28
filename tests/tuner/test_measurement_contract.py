"""测量契约（tuner.measurement）的红测试骨架：路径、轮件读取、统计与终测差值。

对应 SDD §4（数据契约）、§5（接口）、§7（统计规则）、§14.4 O01–O08 的单元层。
本文件先于实现落地：断言的是契约语义（数值、失败文案里的实测证据），
不依赖 AISBench 与真实服务。
"""

from __future__ import annotations

import json

import pytest

from tuner import measurement

PROTOCOL = "aisbench-subagent/v1"


def write_perf(root, scope, number, throughput, *, role="measured", session=None,
               stage="stable", protocol=PROTOCOL, extra=None):
    path = measurement.paths(root, scope, "perf", number)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "round": number,
        "role": role,
        "output_throughput": throughput,
        "median_ttft_ms": 10.0,
        "median_tpot_ms": 4.0,
        "median_itl_ms": 3.0,
        "metric_stage": stage,
        "baseline_protocol": protocol,
        "service_session": {"id": "svc-1"} if session is None else session,
        "evidence_refs": [f"{scope}/aisbench/perf/r{number}/top_input.json"],
    }
    data.update(extra or {})
    if data.get("service_session") == "drop":
        data.pop("service_session")
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def write_accuracy(root, scope, number, value, *, session=None, dataset="gpqa_diamond",
                   samples=198, max_out_len=512, protocol=PROTOCOL, extra=None):
    path = measurement.paths(root, scope, "accuracy", number)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "round": number,
        "role": "measured",
        "dataset": dataset,
        "accuracy_pct": value,
        "num_samples": samples,
        "max_out_len": max_out_len,
        "service_session": {"id": "svc-1"} if session is None else session,
        "baseline_protocol": protocol,
        "evidence_refs": [f"{scope}/aisbench/accuracy/r{number}/top_input.json"],
    }
    data.update(extra or {})
    if data.get("service_session") == "drop":
        data.pop("service_session")
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def write_aggregate(root, scope, kind, *, sources, **fields):
    path = measurement.paths(root, scope, kind)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"sources": sources, **fields}), encoding="utf-8")
    return path


def perf_records(root, throughputs, *, warmup=1, session=None, stage="stable"):
    """按 §4.2 写轮件并读回：前 ``warmup`` 轮为预热轮。"""
    scope = measurement.BASELINE
    for index, value in enumerate(throughputs, start=1):
        write_perf(root, scope, index, value,
                   role="warmup" if index <= warmup else "measured",
                   session=session, stage=stage)
    return measurement.read_rounds(root, scope, "perf", protocol=PROTOCOL)


def accuracy_records(root, values, **kwargs):
    scope = kwargs.pop("scope", measurement.BASELINE)
    for index, value in enumerate(values, start=1):
        write_accuracy(root, scope, index, value, **kwargs)
    return measurement.read_rounds(root, scope, "accuracy", protocol=PROTOCOL)


# ------------------------------------------------------------------ 路径布局


def test_paths_follow_the_scope_layout(tmp_path):
    assert measurement.paths(tmp_path, "baseline", "perf", 2) == tmp_path / "baseline/e2e/perf/r2.json"
    assert measurement.paths(tmp_path, "baseline", "perf") == tmp_path / "baseline/e2e/perf_summary.json"
    assert measurement.paths(tmp_path, "final_bench", "accuracy", 1) == (
        tmp_path / "final_bench/e2e/accuracy/r1.json")
    assert measurement.paths(tmp_path, "final_bench", "accuracy") == (
        tmp_path / "final_bench/e2e/accuracy/gpqa.json")


@pytest.mark.parametrize("scope,kind", [("round-1", "perf"), ("baseline", "golden"), ("baseline", "acc")])
def test_paths_reject_unknown_scope_or_kind(tmp_path, scope, kind):
    with pytest.raises(ValueError):
        measurement.paths(tmp_path, scope, kind, 1)


# ---------------------------------------------------------------- 轮件读取计数


def test_read_rounds_orders_numerically_and_filters_protocol(tmp_path):
    write_perf(tmp_path, "baseline", 10, 1000, role="measured")
    write_perf(tmp_path, "baseline", 2, 1000)
    write_perf(tmp_path, "baseline", 1, 1000, role="warmup")
    write_perf(tmp_path, "baseline", 3, 1000, protocol="aisbench-subagent/v0")
    rounds = measurement.read_rounds(tmp_path, "baseline", "perf", protocol=PROTOCOL)
    assert rounds.numbers == [1, 2, 10]
    assert rounds.skipped and "协议" in rounds.skipped[0].reason
    assert measurement.count_rounds(tmp_path, "baseline", "perf", protocol=PROTOCOL) == 3


def test_read_rounds_skips_bad_artifacts_without_raising(tmp_path):
    write_perf(tmp_path, "baseline", 1, 1000, role="warmup")
    measurement.paths(tmp_path, "baseline", "perf", 2).write_text("{not json", encoding="utf-8")
    write_perf(tmp_path, "baseline", 3, 1000, extra={"round": 4})          # 轮号与文件名不一致
    write_perf(tmp_path, "baseline", 4, 0)                                 # 吞吐非正
    write_perf(tmp_path, "baseline", 5, 1000, extra={"role": "pilot"})     # 角色非法
    rounds = measurement.read_rounds(tmp_path, "baseline", "perf", protocol=PROTOCOL)
    assert rounds.numbers == [1]
    reasons = {skipped.path: skipped.reason for skipped in rounds.skipped}
    assert set(reasons) == {f"baseline/e2e/perf/r{number}.json" for number in (2, 3, 4, 5)}


def test_accuracy_rounds_require_the_frozen_dataset_contract(tmp_path):
    write_accuracy(tmp_path, "baseline", 1, 70.0)
    measurement.paths(tmp_path, "baseline", "accuracy", 2).write_text(
        json.dumps({"round": 2, "role": "measured", "accuracy_pct": 70.0}), encoding="utf-8")
    rounds = measurement.read_rounds(tmp_path, "baseline", "accuracy", protocol=PROTOCOL)
    assert rounds.numbers == [1]
    assert "dataset" in rounds.skipped[0].reason


# ------------------------------------------------------------------- 会话归一化


def test_session_of_prefers_service_session_id(tmp_path):
    assert measurement.session_of({"service_session": {"id": "svc-9"}}) == "svc-9"
    assert measurement.session_of({"service_session": {"id": "svc-9", "deployment": None}}) == "svc-9"


def test_session_of_accepts_legacy_serving_session(tmp_path):
    assert measurement.session_of({"serving_session": {"deployment_session_id": "d-7"}}) == "d-7"
    assert measurement.session_of({"serving_session": {"pid": 42, "started_at": "2026-01-01T00:00:00"}}) == (
        "42@2026-01-01T00:00:00")


@pytest.mark.parametrize("payload", [
    {},
    {"service_session": {}},
    {"service_session": {"id": ""}},
    {"serving_session": {"pid": 42}},
    {"service_session": []},
])
def test_session_of_rejects_missing_or_unknown_stamps(payload):
    with pytest.raises(measurement.MeasurementError, match="会话"):
        measurement.session_of(payload)


# --------------------------------------------------------------------- 性能统计


def test_perf_stats_uses_median_and_widest_band(tmp_path):
    rounds = perf_records(tmp_path, [1000, 1000, 1002, 998])
    stats = measurement.perf_stats(rounds, warmup_rounds=1, perf_rounds=3, limit_pct=2.0)
    assert stats.throughput_median == 1000
    assert stats.throughput_rounds == [1000, 1002, 998]
    assert stats.rounds == 3
    assert stats.spread_pct == 0.4
    assert stats.iqr_pct == 0.2
    assert stats.mad_pct == 0.3
    assert stats.noise_band_pct == 0.3
    assert stats.noise_band_limit_pct == 2.0
    assert stats.baseline_valid is True
    assert stats.warmup_dropped == {"round": 1, "throughput": 1000,
                                    "source": "baseline/e2e/perf/r1.json"}
    assert stats.outlier_rounds == []
    assert stats.latency == {"ttft_median_ms": 10.0, "tpot_median_ms": 4.0, "itl_median_ms": 3.0}
    assert stats.service_session == "svc-1"
    assert stats.metric_stage == "stable"
    assert stats.sources == [f"baseline/e2e/perf/r{number}.json" for number in (2, 3, 4)]
    assert stats.evidence_refs == [f"baseline/aisbench/perf/r{number}/top_input.json" for number in (1, 2, 3, 4)]


def test_perf_stats_notes_outliers_without_dropping_them(tmp_path):
    # 4 个计量轮时 1.5×IQR 栅才有离群空间：栅外的轮只注记，仍进中位数
    rounds = perf_records(tmp_path, [1000, 1000, 1000, 1000, 4000])
    stats = measurement.perf_stats(rounds, warmup_rounds=1, perf_rounds=4, limit_pct=200.0)
    assert stats.outlier_rounds == [{"round": 5, "throughput": 4000.0}]
    assert stats.throughput_median == 1000
    assert stats.rounds == 4


def test_perf_stats_flags_excessive_noise_and_preserves_values(tmp_path, caplog):
    rounds = perf_records(tmp_path, [1000, 900, 1000, 1100])
    stats = measurement.perf_stats(rounds, warmup_rounds=1, perf_rounds=3, limit_pct=2.0)
    assert not stats.baseline_valid and stats.noise_band_pct == 14.83
    message = caplog.text
    assert "14.83" in message and "2.0" in message
    assert all(str(value) in message for value in (900, 1000, 1100))


def test_perf_stats_accepts_band_exactly_at_limit(tmp_path):
    # 带恰等于阈值时判定为有效（门是「严格大于才无效」）
    rounds = perf_records(tmp_path, [1000, 900, 1000, 1100])
    stats = measurement.perf_stats(rounds, warmup_rounds=1, perf_rounds=3, limit_pct=14.83)
    assert stats.noise_band_pct == 14.83
    assert stats.baseline_valid is True
    assert not measurement.perf_stats(rounds, warmup_rounds=1, perf_rounds=3, limit_pct=14.82).baseline_valid


def test_perf_stats_requires_the_planned_round_count(tmp_path):
    rounds = perf_records(tmp_path, [1000, 1000, 1000])
    with pytest.raises(measurement.MeasurementError, match="轮"):
        measurement.perf_stats(rounds, warmup_rounds=1, perf_rounds=3, limit_pct=2.0)


def test_perf_stats_requires_contiguous_rounds(tmp_path):
    write_perf(tmp_path, "baseline", 1, 1000, role="warmup")
    write_perf(tmp_path, "baseline", 3, 1000)
    write_perf(tmp_path, "baseline", 4, 1000)
    rounds = measurement.read_rounds(tmp_path, "baseline", "perf", protocol=PROTOCOL)
    with pytest.raises(measurement.MeasurementError, match="r2"):
        measurement.perf_stats(rounds, warmup_rounds=1, perf_rounds=3, limit_pct=2.0)


def test_perf_stats_requires_one_session_across_measured_rounds(tmp_path):
    write_perf(tmp_path, "baseline", 1, 1000, role="warmup", session={"id": "svc-0"})
    write_perf(tmp_path, "baseline", 2, 1000, session={"id": "svc-1"})
    write_perf(tmp_path, "baseline", 3, 1000, session={"id": "svc-2"})
    write_perf(tmp_path, "baseline", 4, 1000, session={"id": "svc-1"})
    rounds = measurement.read_rounds(tmp_path, "baseline", "perf", protocol=PROTOCOL)
    with pytest.raises(measurement.MeasurementError) as excinfo:
        measurement.perf_stats(rounds, warmup_rounds=1, perf_rounds=3, limit_pct=2.0)
    assert "svc-1" in str(excinfo.value) and "svc-2" in str(excinfo.value)


def test_perf_stats_requires_one_metric_stage(tmp_path):
    write_perf(tmp_path, "baseline", 1, 1000, role="warmup")
    write_perf(tmp_path, "baseline", 2, 1000, stage="stable")
    write_perf(tmp_path, "baseline", 3, 1000, stage="total")
    write_perf(tmp_path, "baseline", 4, 1000, stage="stable")
    rounds = measurement.read_rounds(tmp_path, "baseline", "perf", protocol=PROTOCOL)
    with pytest.raises(measurement.MeasurementError, match="口径"):
        measurement.perf_stats(rounds, warmup_rounds=1, perf_rounds=3, limit_pct=2.0)


def test_perf_stats_requires_a_session_stamp(tmp_path):
    write_perf(tmp_path, "baseline", 1, 1000, role="warmup")
    for number in (2, 3, 4):
        write_perf(tmp_path, "baseline", number, 1000, session={"id": "svc-1"})
    write_perf(tmp_path, "baseline", 3, 1000, session="drop")
    rounds = measurement.read_rounds(tmp_path, "baseline", "perf", protocol=PROTOCOL)
    with pytest.raises(measurement.MeasurementError, match="r3"):
        measurement.perf_stats(rounds, warmup_rounds=1, perf_rounds=3, limit_pct=2.0)


# --------------------------------------------------------------------- 精度统计


def test_accuracy_stats_baseline_drops_a_single_outlier(tmp_path):
    rounds = accuracy_records(tmp_path, [70.0, 70.5, 82.0])
    stats = measurement.accuracy_stats(rounds, trim=True, outlier_pct=5.0, spread_ratio=4.0)
    assert stats.accuracy_pct == 70.25
    assert stats.round_values == [70.0, 70.5, 82.0]
    assert stats.rounds == 3
    assert len(stats.dropped_rounds) == 1
    dropped = stats.dropped_rounds[0]
    assert dropped["round"] == 3 and dropped["value"] == 82.0
    assert dropped["rel_pct"] == pytest.approx(16.31, abs=0.01)
    assert dropped["other_range"] == pytest.approx(0.5)
    assert stats.outlier_rule == {"outlier_pct": 5.0, "spread_ratio": 4.0, "center": 70.5}
    assert stats.dataset == "gpqa_diamond"
    assert stats.num_samples == 198
    assert stats.max_out_len == 512
    assert stats.service_session == "svc-1"
    assert stats.sources == [f"baseline/e2e/accuracy/r{number}.json" for number in (1, 2, 3)]


def test_accuracy_stats_keeps_rounds_inside_the_rule(tmp_path):
    rounds = accuracy_records(tmp_path, [76.0, 80.0, 84.0])   # 恰好 5%，但差 < 4×极差
    stats = measurement.accuracy_stats(rounds, trim=True, outlier_pct=5.0, spread_ratio=4.0)
    assert stats.dropped_rounds == []
    assert stats.accuracy_pct == 80.0


def test_accuracy_stats_drops_when_both_criteria_are_exactly_met(tmp_path):
    rounds = accuracy_records(tmp_path, [79.0, 80.0, 84.0])      # 恰 5% 且恰 4×极差
    stats = measurement.accuracy_stats(rounds, trim=True, outlier_pct=5.0, spread_ratio=4.0)
    assert [item["round"] for item in stats.dropped_rounds] == [3]
    assert stats.accuracy_pct == 79.5


def test_accuracy_stats_keeps_values_just_below_the_relative_threshold(tmp_path):
    rounds = accuracy_records(tmp_path, [76.0, 80.0, 83.9])
    stats = measurement.accuracy_stats(rounds, trim=True, outlier_pct=5.0, spread_ratio=4.0)
    assert stats.dropped_rounds == []


def test_accuracy_stats_baseline_requires_three_rounds(tmp_path):
    rounds = accuracy_records(tmp_path, [70.0, 71.0])
    with pytest.raises(measurement.MeasurementError, match="3"):
        measurement.accuracy_stats(rounds, trim=True, outlier_pct=5.0, spread_ratio=4.0)


def test_accuracy_stats_keeps_zero_center_without_dividing(tmp_path):
    rounds = accuracy_records(tmp_path, [0.0, 0.0, 0.0])
    stats = measurement.accuracy_stats(rounds, trim=True, outlier_pct=5.0, spread_ratio=4.0)
    assert stats.accuracy_pct == 0 and stats.dropped_rounds == []


def test_accuracy_stats_final_accepts_one_round_without_trimming(tmp_path):
    rounds = accuracy_records(tmp_path, [71.2], scope=measurement.FINAL)
    stats = measurement.accuracy_stats(rounds, trim=False, outlier_pct=5.0, spread_ratio=4.0)
    assert stats.accuracy_pct == 71.2
    assert stats.rounds == 1
    assert stats.dropped_rounds == []
    assert stats.sources == ["final_bench/e2e/accuracy/r1.json"]


def test_accuracy_stats_final_averages_three_rounds_without_trimming(tmp_path):
    rounds = accuracy_records(tmp_path, [70.0, 70.0, 90.0], scope=measurement.FINAL)
    stats = measurement.accuracy_stats(rounds, trim=False, outlier_pct=5.0, spread_ratio=4.0)
    assert stats.accuracy_pct == pytest.approx(76.67, abs=0.01)
    assert stats.dropped_rounds == []


def test_accuracy_stats_rejects_mixed_dataset_contract(tmp_path):
    write_accuracy(tmp_path, "baseline", 1, 70.0)
    write_accuracy(tmp_path, "baseline", 2, 70.0, samples=197)
    write_accuracy(tmp_path, "baseline", 3, 70.0)
    rounds = measurement.read_rounds(tmp_path, "baseline", "accuracy", protocol=PROTOCOL)
    with pytest.raises(measurement.MeasurementError, match="样本"):
        measurement.accuracy_stats(rounds, trim=True, outlier_pct=5.0, spread_ratio=4.0)


def test_accuracy_stats_retains_measurements_with_mixed_output_limits(tmp_path):
    write_accuracy(tmp_path, "baseline", 1, 70.0)
    write_accuracy(tmp_path, "baseline", 2, 70.0, max_out_len=1024)
    write_accuracy(tmp_path, "baseline", 3, 70.0)
    rounds = measurement.read_rounds(tmp_path, "baseline", "accuracy", protocol=PROTOCOL)
    stats = measurement.accuracy_stats(rounds, trim=True, outlier_pct=5.0, spread_ratio=4.0)
    assert stats.max_out_len is None
    assert stats.accuracy_pct == 70.0


def test_accuracy_stats_requires_one_session(tmp_path):
    write_accuracy(tmp_path, "baseline", 1, 70.0, session={"id": "svc-1"})
    write_accuracy(tmp_path, "baseline", 2, 70.0, session={"id": "svc-2"})
    write_accuracy(tmp_path, "baseline", 3, 70.0, session={"id": "svc-1"})
    rounds = measurement.read_rounds(tmp_path, "baseline", "accuracy", protocol=PROTOCOL)
    with pytest.raises(measurement.MeasurementError) as excinfo:
        measurement.accuracy_stats(rounds, trim=True, outlier_pct=5.0, spread_ratio=4.0)
    assert "svc-2" in str(excinfo.value)


def test_accuracy_stats_takes_the_max_truncation_and_merges_warnings(tmp_path):
    write_accuracy(tmp_path, "baseline", 1, 70.0, extra={"truncation_ratio": 0.01,
                                                         "truncation_warning": "r1 被截断"})
    write_accuracy(tmp_path, "baseline", 2, 70.0, extra={"truncation_ratio": 0.05,
                                                         "truncation_warning": "r2 被截断"})
    write_accuracy(tmp_path, "baseline", 3, 70.0)
    rounds = measurement.read_rounds(tmp_path, "baseline", "accuracy", protocol=PROTOCOL)
    stats = measurement.accuracy_stats(rounds, trim=True, outlier_pct=5.0, spread_ratio=4.0)
    assert stats.truncation_ratio == 0.05
    assert "r1 被截断" in stats.truncation_warning and "r2 被截断" in stats.truncation_warning


# ------------------------------------------------------------------ 终测闭环


@pytest.mark.parametrize("final_value,baseline_value,delta,within", [
    (71.0, 70.0, 1.0, True),
    (72.0, 70.0, 2.0, True),
    (72.1, 70.0, 2.1, False),
    (68.0, 70.0, -2.0, True),
    (67.9, 70.0, -2.1, False),
])
def test_drift_uses_absolute_percentage_points(final_value, baseline_value, delta, within):
    result = measurement.drift(final_value, baseline_value, threshold_pp=2.0)
    assert result.delta_pp == pytest.approx(delta)
    assert result.abs_pp == pytest.approx(abs(delta))
    assert result.within_threshold is within


# ------------------------------------------------------------------ 轮次规格


def test_round_roles_labels_the_warmup_round(tmp_path):
    specs = measurement.round_roles(1, 3)
    assert [(item.number, item.role, item.label) for item in specs] == [
        (1, "warmup", "预热"),
        (2, "measured", "计量1"),
        (3, "measured", "计量2"),
        (4, "measured", "计量3"),
    ]


def test_round_roles_without_warmup_starts_at_one():
    specs = measurement.round_roles(0, 3)
    assert [(item.number, item.role, item.label) for item in specs] == [
        (1, "measured", "计量1"),
        (2, "measured", "计量2"),
        (3, "measured", "计量3"),
    ]


# ------------------------------------------------------- sources 重算与旧口径阻断


def test_sources_match_compares_the_aggregate_against_live_rounds(tmp_path):
    for number, value in enumerate([1000, 1002, 998], start=2):
        write_perf(tmp_path, "baseline", number, value)
    write_perf(tmp_path, "baseline", 1, 1000, role="warmup")
    expected = [f"baseline/e2e/perf/r{number}.json" for number in (2, 3, 4)]
    write_aggregate(tmp_path, "baseline", "perf", sources=expected, throughput_median=1000)
    assert measurement.sources_match(tmp_path, "baseline", "perf", protocol=PROTOCOL) is True

    write_perf(tmp_path, "baseline", 5, 1001)
    assert measurement.sources_match(tmp_path, "baseline", "perf", protocol=PROTOCOL) is False
    write_aggregate(tmp_path, "baseline", "perf", sources=[], throughput_median=1000)
    assert measurement.sources_match(tmp_path, "baseline", "perf", protocol=PROTOCOL) is False


def test_sources_match_is_false_without_an_aggregate(tmp_path):
    write_perf(tmp_path, "baseline", 1, 1000, role="warmup")
    assert measurement.sources_match(tmp_path, "baseline", "perf", protocol=PROTOCOL) is False


# ------------------------------------------------------------ 计划缺省与终测门限


def test_round_plan_reads_the_resolved_section_with_defaults():
    plan = measurement.round_plan({})
    assert plan == {
        "perf_rounds": 3,
        "perf_warmup_rounds": 0,
        "accuracy_rounds": 3,
        "noise_band_limit_pct": 5.0,
        "accuracy_outlier_pct": 5.0,
        "accuracy_outlier_spread_ratio": 4.0,
        "accuracy_drift_threshold_pp": 2.0,
    }
    plan = measurement.round_plan({"aisbench_args": {
        "perf_rounds": 4, "noise_band_limit_pct": 1.5, "accuracy_drift_threshold_pp": 3.0}})
    assert plan["perf_rounds"] == 4
    assert plan["noise_band_limit_pct"] == 1.5
    assert plan["accuracy_drift_threshold_pp"] == 3.0
    # 规则常量不接受配置覆盖（预热轮数、精度轮数、剔除参数）
    rules = measurement.round_plan({"aisbench_args": {
        "perf_warmup_rounds": 0, "accuracy_rounds": 4,
        "accuracy_outlier_pct": 9.0, "accuracy_outlier_spread_ratio": 2.0}})
    assert rules["perf_warmup_rounds"] == 0
    assert rules["accuracy_rounds"] == 3
    assert rules["accuracy_outlier_pct"] == 5.0
    assert rules["accuracy_outlier_spread_ratio"] == 4.0
    # 显式 null 由配置解析层拦下；这里按缺省回落，不抛
    assert measurement.round_plan({"aisbench_args": {"perf_rounds": None}})["perf_rounds"] == 3


def test_bad_measurement_settings_fall_back_independently(caplog):
    plan = measurement.round_plan({"aisbench_args": {
        "perf_rounds": "invalid", "noise_band_limit_pct": 1.25, "accuracy_drift_threshold_pp": [],
    }})
    assert plan == {**measurement.round_plan({}), "noise_band_limit_pct": 1.25}
    assert "perf_rounds" in caplog.text and "accuracy_drift_threshold_pp" in caplog.text


def test_final_closed_reads_the_first_round_and_the_baseline(tmp_path):
    write_accuracy(tmp_path, "final_bench", 1, 71.0)
    assert measurement.final_closed(tmp_path, threshold_pp=2.0) is None  # 基线参照缺席
    baseline = tmp_path / "baseline" / "baseline.json"
    baseline.parent.mkdir(parents=True, exist_ok=True)
    baseline.write_text(json.dumps({"gpqa": {"accuracy_pct": 70.0}}), encoding="utf-8")
    assert measurement.final_closed(tmp_path, threshold_pp=2.0) is True
    write_accuracy(tmp_path, "final_bench", 1, 73.0)
    assert measurement.final_closed(tmp_path, threshold_pp=2.0) is False
