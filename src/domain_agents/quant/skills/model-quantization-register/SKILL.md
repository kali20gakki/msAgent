---
name: model-quantization-register
type: flow
description: >
  【注册】量化调优流程的定义与装机：设计文档、改造指南、安装指南。日常跑量化用不到它；
  要改流程、装流程或排查流程问题时才翻。
---

# 量化调优流程注册（model-quantization-register）

**本 skill 管流程定义与装机，不跑状态。** 它只回答三件事：怎么装、流程现在长什么样、改动怎么做（含验证）。

## 什么时候翻哪份

| 你要做什么 | 看 |
|---|---|
| 装流程、卸载、运行时隔离 | [`references/install.md`](references/install.md) |
| 了解流程现在长什么样（状态、边、路由、门禁、上下文、失败码、预算） | [`references/design.md`](references/design.md) |
| 改流程：会影响谁、按什么步骤改、怎么验证 | [`references/extend.md`](references/extend.md) |


## 职责

- 维护流程本身：有哪些状态、怎么连、每步谁做、什么条件才能往下走；
- 维护门禁：每道门禁判什么、判不过走哪条边；
- 维护文档：设计说明、改造指南、安装指南；
- 维护作者侧用例：门禁的正例反例、路由契约、生产分支；
- 装机、重建 lock、跑校验。

## 边界

- 不跑流程：不推进 run、不提交观测、不改 run 的记录；
- 不写各状态具体怎么做事（那在执行侧 `model-quantization-run`）；
- 只定义门禁判据，不在运行时判定结果；
- 通用机制规则见 `agfsm-register`。

## 目录

```text
src/                     装进插件的内容（运行时只需要这些；包名映射到 src）
  graph.json        状态、边、门禁 id、动作 id、measure、终态、context_schema
  actions/*.json    动作：script / agent / human；script 可声明 async
  gates/*.json      门禁配置
  gates/*.py        门禁脚本 + biz.py（读 work/ 业务文件）
  routing/route.py  路由脚本
  scripts/exec/     流程内脚本（quantize.py）

tests/                    作者侧测试，不进包
  cases/<gate>/…    accept/reject 用例
  run_cases.py      跑用例
  test_route.py     路由契约测试
  test_gates_prod.py 生产分支门禁用例

references/               文档，不进包
  install.md        安装、卸载、运行时隔离
  design.md         当前设计：状态/转移/路由/门禁/上下文/失败码/预算
  extend.md         改造指南：影响、步骤、改完验证
```

## FAQ：什么时候需要改流程

日常跑量化不会碰。出现下面这些现象时才需要改：

| 现象 | 先看 |
|---|---|
| run 落到 `UNEXPECTED`，或某个失败没有出边 | 影响评估 → 改流程定义（`extend.md`） |
| 产物明明合规却被拒、或不合规却放行 | 改门禁判据（`extend.md`「改流程定义」） |
| 需要一种当前状态机表达不了的动作 | 加状态或边（`extend.md`「改流程定义」） |
| `model-quantization-run` 的交付物或 observation 字段变了 | 判断执行侧要不要跟着改（`extend.md`） |
| 引擎升级、用例或路由契约失败 | 改完验证（`extend.md`） |
