---
name: test-review
description: 独立复核 tuner-test 合成候选方案的正确性和预测收益计算。
---

调用 `get_reviewer_fixture` 工具，获取独立的源数据和新回执。
按 ID 找到待复核候选。检查其 `accuracy_pass`，确认它是选中算子的符合条件且
正收益最大的候选，并检查 `saved_us` 和 `projected_e2e_gain_pct` 与测试数据
计算结果一致。

返回自己的 `role_id`、`run_token`、`receipt`，以及任务要求的 `scope`
（`optimizer` 或 `main`）、`candidate_id`、`saved_us`、
`projected_e2e_gain_pct` 和 `approved`。
当 `scope=main` 时，还要检查传入的 `nested_review` 满足 `scope=optimizer`
且 `approved=true`。任一检查失败都设置 `approved=false` 并说明原因。
不得委派其他角色。
