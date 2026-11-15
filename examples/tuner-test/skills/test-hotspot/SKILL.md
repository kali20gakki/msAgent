---
name: test-hotspot
description: 从 tuner-test 合成性能分析数据中识别可优化的热点。
---

调用 `get_analyst_fixture` 工具。
在 `operator_tunable=true` 的热点中，选择 `latency_us` 最大的一项。
返回 `selected_op`、`hotspot_us`，以及自己的 `role_id`、`run_token` 和
`receipt`。耗时单位统一为微秒，并明确说明这些是合成测试数值。
这是叶子角色使用的 skill，不包含委派步骤。
