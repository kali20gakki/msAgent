---
name: test-summary
description: 根据实际委派返回的子角色数据和独立复核结果，汇总 tuner-test 主角色结果。
---

检查分析角色与优化角色选择的算子一致，优化角色的 `nested_review` 满足
`scope=optimizer` 且 `approved=true`，`final_review` 满足 `scope=main`
且 `approved=true`。全部五次调用必须使用同一个 `run_token`，
且各自保留通过本角色测试数据工具获取的独立回执。

严格按 `agent.md` 要求的主角色数据结构返回，完整保留所有子角色对象。
在结果说明中写清选中的候选、合成的 `saved_us` 和预测延迟降低比例。
不得声称完成了真实 NPU / 整网测量或集成了 Claude Code 原生子代理界面。
任何前提失败都必须如实报告，不得编造成功的子调用结果。
