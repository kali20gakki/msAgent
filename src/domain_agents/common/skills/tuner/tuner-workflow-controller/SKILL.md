---
name: tuner-workflow-controller
description: 根据冻结模型目标、精度与稳定性门禁、实测历史和候选/预算检查点，程序化判定模型优化的保留、回退、继续或停止。模型循环的唯一正常终止判定入口。
---

# 模型优化循环判定

完整模型流程在 agent.md。此技能只定义判定输入、执行脚本和 verdict，不执行模型启动、profiling、算子修改或恢复。

**必须实际运行 scripts/tuner_workflow_eval.py，返回的 verdict 是模型循环保留、回退、继续和正常停止的唯一依据。** 模型负责提供真实测量、更新候选与预算证据并执行指令，不自行声称“收益足够”“已经收敛”或改写脚本结果。算子内层 stop_condition_eval.py 的停止不代表整个 Kernel 可以结束。

## 调用

每轮 Q（包括精度失败、服务不稳）完成后：

```bash
python <skill_dir>/scripts/tuner_workflow_eval.py --brief <kernel_brief.json> --history <workflow/model-history.json> --output <round-N/decision.json>
```

尚无 Q 测量，或在测量轮次之间发现候选耗尽/预算不足时，仍调用同一脚本。额外传 --checkpoint，不伪造一次测量：

```bash
python <skill_dir>/scripts/tuner_workflow_eval.py --brief <kernel_brief.json> --history <workflow/model-history.json> --checkpoint <workflow/checkpoint.json> --output <workflow/decision.json>
```

history 可为 `[]`；checkpoint 必须包含 `{"candidates_remaining": 0, "budget_exhausted": false}`。候选数从带理由的热点清单统计，预算来自本次墙钟余额且预留恢复/清场。检查点记录清单/时间账的证据引用，不能为获得 stop 任意填写数字。

## 输入

history 是从 1 连续编号的 JSON 数组，每项示例：

```json
{"round": 1, "metrics": {"throughput_qps": 105, "ttft_ms": 12, "tpot_ms": 4}, "precision_pass": true, "service_stable": true, "comparable": true, "load_verified": true, "candidates_remaining": 2, "budget_exhausted": false}
```

指标名和单位与 brief 一致，读数为有效样本中位数。对应轮目录保存实现 hash、原始件、样本与约束核对；布尔门禁必须有真实证据，未知不能填 true。精度失败或服务不稳时不运行性能测试，metrics 可为空对象；脚本直接回退，不能为填历史而测坏候选。

脚本从 original 回放全部轮次，自算增量、累计和已验证 best，不采信手填 gain/action。超过冻结噪声且全部门禁通过才晋升 best；噪声内正向候选为 tentative，可保存组合候选，不宣称稳定收益。口径/加载不明或数据不合法输出 blocked，补证后重跑。

可选 --policy 指向明确声明的模型限制，例如 `{"max_rounds": 10, "no_gain_pct": 2, "no_gain_rounds": 3}`。在 task.json 记录来源，不从 resolver 合成默认值推断用户声明。未声明轮数/无进展次数则不补次数上限，无进展幅度缺省采用冻结噪声。目标使用 measurement_protocol.judge，不另设吞吐 5% 默认目标。

## verdict 与执行

| 字段/值 | 必须执行 |
|---|---|
| action=continue | 先执行 directive，再在当前调用内回 E 重新画像；不能交 completed/exhausted |
| action=stop | 根据 stop_reason 正常收尾，恢复并复验 best_round 对应载体、清场，然后交付 |
| action=blocked，退出码 2 | 保持/恢复 best，补齐输入并重跑；无法补齐则 needs_input/failed，不称收敛 |
| directive=keep | 保存本轮完整累计实现为已验证 best |
| directive=tentative | 留候选及恢复点；后续组合须整网重测，不晋升 best |
| directive=rollback/restore_best | 恢复 best_round 指定源码、载体和启动环境并验证；0 为 original |

stop_reason 为 budget、goal_reached、candidates_exhausted、max_rounds、no_gain 之一。不得把报表脚本、算子 verdict、SDK turns 用尽或模型推理替代此结果。硬超时、用户中断、不可恢复执行故障属于异常退出：尽力恢复清场并记录真实原因，不能伪造 stop verdict 或交正常完成。

脚本核对可量化目标及标准延迟约束；禁改项、逐 shape 回退和额外约束仍由角色逐项验明。它不证明输入 gate 的真实性，也不等同外层独立 E2E 复测。
