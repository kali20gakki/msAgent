# 模型循环候选台账格式

本文件是 Kernel 执行时填写 `evidence/workflow/candidates.json` 和 trial 记录的参考。
执行顺序、停止判定、轮次额度与交付要求以 `agent.md` 和支持命令为准。

## candidates.json 与 trial.json

所有证据路径相对 `evidence_dir`；`implementation` 是实际加载的累计源码/载体
指纹，不是固定标签。每次实现变化后重新 profiling 并更新覆盖、候选账；同一
实现下不得删除已登记候选。首次 F 阶段就运行判定登记候选，后续只更新状态。

```json
{
  "schema_version": 1,
  "implementation": "sha256:actual-loaded-code-and-artifacts",
  "coverage": [
    {"host": "node-a", "cards": [0], "status": "profiled",
     "evidence": ["round-001/profiling/report.md"]}
  ],
  "candidates": [
    {"id": "gdn-prep", "status": "tested", "reason": "整网无稳定收益",
     "evidence": ["round-001/trial.json"]},
    {"id": "gdn-gating", "status": "pending", "reason": "预计小收益，待实测",
     "evidence": []}
  ]
}
```

`trial.json` 示例（附带真实精度、性能、加载或失败记录）：

```json
{"candidate_id": "gdn-prep", "outcome": "no_gain",
 "artifacts": ["round-001/e2e/result.json", "round-001/decision-details.json"]}
```

允许的 outcome：`gain`、`no_gain`、`precision_failed`、`execution_failed`。
测试失败允许换热点，不要求为精度失败的候选运行整网性能。

