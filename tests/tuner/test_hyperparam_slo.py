"""延迟 SLO 的作用域：只属于 hyperparam（OptiX），其它 role 不感知。

需求（2026-12-12）：TTFT/TPOT 上限从 run 级 ``--ttft-limit-ms/--tpot-limit-ms``
迁到 ``e2e_config.yaml`` 的 ``optix`` 段，只有 hyperparam 的 brief 携带
``objective.constraints.latency_slo``；kernel/quant 的 brief 必须为空。
hyperparam 内部如何消费这两个上限（OptiX config/penalty）不在本文件改动范围。
"""

from __future__ import annotations

from tuner.phases.handlers import _latency_slo_for


def _resolved(**optix):
    return {"optix": optix}


def test_declared_limits_reach_only_hyperparam():
    resolved = _resolved(ttft_limit_ms=1000, tpot_limit_ms=40)
    assert _latency_slo_for("hyperparam", resolved) == {"ttft": 1000.0, "tpot": 40.0}
    assert _latency_slo_for("kernel", resolved) == {}
    assert _latency_slo_for("quant", resolved) == {}


def test_partial_declaration_keeps_only_the_declared_axis():
    resolved = _resolved(ttft_limit_ms=1000)
    assert _latency_slo_for("hyperparam", resolved) == {"ttft": 1000.0}


def test_absent_or_invalid_limits_are_ignored():
    assert _latency_slo_for("hyperparam", {}) == {}
    assert _latency_slo_for("hyperparam", {"optix": {}}) == {}
    for bad in (0, -1, True, "1000", None):
        resolved = _resolved(ttft_limit_ms=bad, tpot_limit_ms=bad)
        assert _latency_slo_for("hyperparam", resolved) == {}


def test_non_dict_optix_is_ignored():
    assert _latency_slo_for("hyperparam", {"optix": None}) == {}
    assert _latency_slo_for("hyperparam", {"optix": "x"}) == {}
