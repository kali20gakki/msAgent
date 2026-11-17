---
stop_reason: stop_max_rounds
based_on_round: 6
cumulative_gain_pct: -0.6
---

# 调优终报：tuner-Qwen3.8-27B-20261104104243

- 收口原因：stop_max_rounds
- 依据轮次：round-6
- 累计收益（vs 基线）：-0.6%

## 判定结论（state/verdict-6.json）

- 判定动作：rollback_then_stop_max_rounds
- 判定理由：已完成 1 轮 ≥ max_rounds=1（可经 e2e_config.yaml 覆盖）
- 用户目标：+5.0%
- 已完成轮数：1 / max_rounds=1
- 当前生效轮：基线（无 keep 轮）
- 连续无进展轮：1

## 基线（baseline/baseline.json）

- 吞吐中位数：70.123（output_throughput）
- 测量时间：2026-11-04T11:04:13.093456+00:00

## 各轮读数（round-N/round-N.json）

| 轮 | 状态 | 裁决 | 吞吐中位数 | vs 基线 | vs 上次生效 | 精度 | 可比 |
|---|---|---|---|---|---|---|---|
| 6 | active | 待裁决 | 69.7162 | -0.6% | -0.6% | FAIL | 是 |

## 产物索引

- baseline/baseline.json
- state/verdict-6.json
- round-6/round-6.json
- round-6/projection_report.md
