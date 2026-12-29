---
name: model-adaptation
type: execution
description: 模型适配：为 msmodelslim 补齐目标模型的适配器与算法接口，产出适配结果交付件。
---

# 适配子流程执行（model-adaptation）

**这是执行 skill。** 你只做两件事：按引擎给的任务推进当前状态、交观测与产物。通过与否不归你判。

## 何时用

用户提到 **模型适配 / adapter 适配 / PipelineInterface 适配**，或被主流程派来一个子 run 时进入。
具体做什么由 `agfsm status` 的 `task` 决定，本 skill 不预列步骤。

## 控制面

flow id 是 `model_adaptation`。命令面（`status` / `advance` / `submit`，以及每种返回怎么处理）
见机制 skill `agfsm-run` 的「命令面」——本 skill 只补一件事：还没有 run 时先 `init`。

```bash
agfsm --runs-dir $RUNS --flow model_adaptation init --run-id <run> --context-file sub_ctx.json
```

`init` 只建 run，**不预置任何业务事实**；之后每轮查 `status`，照它给的 `task` 做。
中断后继续查 `status`，不要重新 `init`。

## 执行纪律

**一切动作都跟着 `agfsm` 走，不做无关操作。**

- 只做 `status` 里那个 `task` 要求的事，以及完成它必需的最小读写；**不巡检、不试跑、不预研、
  不顺手改别的状态的产物**；
- 推进只认 `advance`；`submit` 只交观测。不绕开 `agfsm` 去动运行状态，也不改流程自身；
- 不知道该做什么就再查一次 `status`，**不要猜、不要自己创造步骤**；
- 任务之外发现问题（环境异常、产物可疑）：写进这次 `observation` 的 `status_detail`/证据，
  按当前 task 收口，不自己另开一条处理链。

## 状态分派

状态文档按命名约定取：`states/<STATE>/SKILL.md`，`<STATE>` 就是 `status` 给出的状态名。

状态文档规定「交什么、什么格式、怎么自检」；需要方法时按它里面的指路、或按技能描述自行选。
没有对应文档的状态，说明那一步不由 agent 做（脚本动作），不用做事；
该有文档却打不开，才按缺料收口，别拿别的状态的文档凑。
各状态的 `templates/` 放该状态的交付物模板；`observation.json` 是 `submit --observation` 的填空模板。
模板只有字段骨架与占位符，**取值一律由运行时事实填**，不要写死、也不要去照抄别处的样例。

有的阶段在当下模型或本轮配置上不成立（没有该家族的算法、没有 packed 权重等），是否需要跳过，
按当前状态文档给的判据决定并写 `skip_reason`；**跳过不是失败**。

## 判定边界

- 执行只交观测（事实、指标、产物），**不交 `passed`**；通过与否不归你判；
- 业务失败按本流程的观测契约表达；执行侧不发明新的失败分类。

## 终态

终态只有结论，没有后续动作：`DONE` 或 `FAILED`。
