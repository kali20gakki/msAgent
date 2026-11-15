---
name: test-dispatch
description: 将 tuner-test 合成热点优化任务依次委派给三个已注册的 SDK 子角色。
---

调用 `get_main_fixture` 工具，获取自己的 `run_token`
和回执。然后按顺序调用以下子 Agent：

1. `test-analyst`：要求其调用热点分析 skill、获取自己的测试数据，
   识别符合条件的热点。任务中提供 `run_token`。
2. `test-optimizer`：提供分析角色的 `data` 和 `run_token`，要求其调用
   候选选择 skill，选择正确方案，并在交付前**实际委派给 `test-reviewer`，
   使用 `scope=optimizer` 进行复核**。
3. `test-reviewer`：提供优化角色的 `data` 和 `run_token`，要求使用
   `scope=main`，通过复核 skill 完成独立的最终复核。

给每个子 Agent 提供明确任务及所需证据，不假设它自动知道之前的对话。
读取每次返回的 `data` 前先检查状态，完整保留子角色的原始 `data` 对象。
三个直接子调用全部返回后，调用 `test-summary` 这个 Skill。
