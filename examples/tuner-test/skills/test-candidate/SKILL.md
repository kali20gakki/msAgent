---
name: test-candidate
description: 选择正确的合成优化候选方案，并通过二级 SDK 委派调用复核角色。
---

调用 `get_optimizer_fixture` 工具。
针对分析角色选出的 `selected_op`，排除 `accuracy_pass=false` 的候选，
在其余候选中选择正收益 `saved_us = baseline_us - candidate_us` 最大的方案。
计算 `projected_e2e_gain_pct = saved_us / total_latency_us * 100`。
该值表示合成测试数据中的预测延迟降低比例，不表示吞吐加速。

调用 `test-reviewer` 子 Agent。
任务中提供 `scope=optimizer`、`run_token`、候选 ID、耗时和计算结果，
要求复核角色调用自己的复核 skill 并返回自己的回执。等待真实工具返回。
确认 SDK `status=completed` 且 `data.approved=true` 后，将返回的原始 `data`
对象作为 `nested_review` 放入最终结构化结果。
