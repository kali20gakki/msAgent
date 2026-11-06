"""真实数据回归：用生产会话的实测吞吐验证判定行为。

数据来源：2026-09-29 的 Qwen3.8-27B 调优会话（`fixtures/real/qwen3_8_27b_decode.json`，
环境信息已脱敏）。取其 e2e_perf 的三轮 decode 基线与 profile 侧实测值——数字真实、
口径真实；该会话本身是**算子级**调优（旧版扁平目录布局），故这里把实测数字重新
组装成模型级产物契约来驱动判定。

构造样本的价值在于暴露构造数据想不到的事实：

* **真实轮间噪声达 7.4%**（168.82 / 181.87 / 176.38），比设计假设的 ±5% 更大——
  单轮对单轮的收益判断在这种噪声下不可靠，这是"≥3 轮取中位数"纪律的实证依据。
* profile 侧实测 162.21 相对基线中位数是 **-8.03%**，落在噪声带之外，属真实负收益。
* r1 的 -4.29% 落在噪声带内，但现网口径（增量 <0 即回退）仍判回退——噪声裁决
  依赖上游置 ``comparable=false``，不在本层。

前三个用例做新旧差分（经 _normalize 抹平有意分歧面后完全一致，证明库化未改变
真实场景下的行为——max_rounds 缺省分歧系 11-06 skill 对齐刀，见 _normalize 注）；
后两个用例覆盖历史产物常见的字段漏填，属预期分歧（P0 的修复点）。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from conftest import run_legacy, run_shell


def _normalize(payload: dict) -> dict:
    """抹掉有意分歧面（与 test_differential._normalize 同口径）。

    max_rounds 缺省分歧＝11-06 用户直令（skill 模式停止条件对齐、不擅自加
    轮数上限）：新实现三层缺省 None（不设上限），冻结旧实现仍是 10——有意
    分歧，不参与逐字段比对；显式配了上限的样本两侧行为一致，仍受比对保护。
    warnings 为新实现附加面，同样不参与比对（本组样本两侧均无告警）。
    """
    cleaned = {k: v for k, v in payload.items() if k != "warnings"}
    derived = cleaned.get("derived_state")
    if isinstance(derived, dict) and "max_rounds" in derived:
        cleaned = {
            **cleaned,
            "derived_state": {k: v for k, v in derived.items() if k != "max_rounds"},
        }
    return cleaned

REAL_DATA = json.loads(
    (Path(__file__).parent / "fixtures" / "real" / "qwen3_8_27b_decode.json").read_text(
        encoding="utf-8"
    )
)


def _baseline() -> dict:
    """由真实实测值构造 baseline.json。"""
    return {
        "model": "<redacted>/Qwen3.8-27B",
        "base_commit": "c0",
        "throughput_median": REAL_DATA["baseline_median"],
        "ttft_median_ms": REAL_DATA["baseline_ttft_median_ms"],
        "itl_median_ms": REAL_DATA["baseline_itl_median_ms"],
        "bench_lock": REAL_DATA["bench_lock"],
        "golden_baseline_consistency": REAL_DATA["golden_consistency"],
        "user_goal": {},
    }


def _round(round_no: int, throughput: float, **override: Any) -> dict:
    """由真实吞吐值构造 round-N.json；gain 按真实中位数现算。"""
    median = REAL_DATA["baseline_median"]
    gain = round((throughput - median) / median * 100, 2)
    payload = {
        "round": round_no,
        "selected_op": REAL_DATA["selected_op"],
        "effective_commit_before": "c0",
        "e2e": {
            "throughput_median": throughput,
            "gain_vs_baseline_pct": gain,
            "gain_vs_last_effective_pct": gain,
            "precision_pass": True,
            "golden_consistency": REAL_DATA["golden_consistency"],
            "service_stable": True,
        },
        "action": None,
        "status": "active",
        "candidates_remaining": 2,
    }
    payload.update(override)
    return payload


# --------------------------------------------------- 新旧一致（真实数值场景）


@pytest.mark.parametrize(
    "case,throughput,expect_action,expect_directive",
    [
        # profile 侧实测 162.21：相对中位数 -8.03%，噪声带外的真实负收益
        (
            "negative_gain",
            REAL_DATA["profile_side_throughput"],
            "rollback_then_continue",
            "rollback",
        ),
        # r2 实测 181.87：+3.11%，未达 5% 目标故继续
        (
            "positive_gain",
            REAL_DATA["baseline_rounds_throughput"][1],
            "continue",
            "keep",
        ),
        # r1 实测 168.82：-4.29%，落在真实噪声带内但现网口径仍判回退
        (
            "within_noise_band",
            REAL_DATA["baseline_rounds_throughput"][0],
            "rollback_then_continue",
            "rollback",
        ),
    ],
)
def test_real_data_matches_legacy(
    case, throughput, expect_action, expect_directive, make_run
):
    """真实数值下新旧实现逐字段一致，且 verdict 符合预期。"""
    root = make_run({1: _round(1, throughput)}, baseline=_baseline())

    rc_old, out_old = run_legacy(root)
    rc_new, out_new = run_shell(root)

    assert rc_old == rc_new, f"{case}: 退出码不一致"
    assert _normalize(out_old) == _normalize(out_new), f"{case}: verdict 字段不一致"
    assert out_new["action"] == expect_action
    assert out_new["round_directive"]["directive"] == expect_directive


def test_real_noise_band_exceeds_design_assumption():
    """实证：真实轮间噪声 7.4% > 设计假设的 ±5%。

    这是"≥3 轮取中位数、不得单轮对单轮判定收益"纪律的数据依据——
    若按单轮比较，同一基线的两轮之间就能"看出" 7% 的差异。
    """
    assert REAL_DATA["derived"]["noise_band_pct"] > 5.0


# ------------------------------------------- 预期分歧（历史产物字段漏填）


def test_real_data_missing_service_stable_now_blocks(make_run):
    """历史产物漏填 service_stable：旧实现当成"服务正常"判 keep，新实现 blocked。"""
    payload = _round(1, REAL_DATA["baseline_rounds_throughput"][1])
    del payload["e2e"]["service_stable"]
    root = make_run({1: payload}, baseline=_baseline())

    _, out_old = run_legacy(root)
    rc_new, out_new = run_shell(root)

    assert out_old["round_directive"]["directive"] == "keep"
    assert rc_new == 2
    assert out_new["action"] == "blocked"
    assert any(
        "service_stable" in err for err in out_new["derived_state"]["schema_errors"]
    )


def test_real_data_missing_candidates_remaining_now_blocks(make_run):
    """历史产物漏填 candidates_remaining：旧实现照常 continue，新实现 blocked。"""
    payload = _round(1, REAL_DATA["baseline_rounds_throughput"][1])
    del payload["candidates_remaining"]
    root = make_run({1: payload}, baseline=_baseline())

    _, out_old = run_legacy(root)
    rc_new, out_new = run_shell(root)

    assert out_old["action"] == "continue"
    assert rc_new == 2
    assert out_new["action"] == "blocked"
    assert any(
        "candidates_remaining" in err
        for err in out_new["derived_state"]["schema_errors"]
    )
