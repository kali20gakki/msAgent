---
name: model-adaptation-register
type: flow
description: >
  【注册】模型适配流程的定义与装机：设计文档、改造指南、安装指南。日常跑适配用不到它；
  要改流程、装流程或排查流程问题时才翻。
---

# 模型适配流程注册（model-adaptation-register）

**本 skill 管模型适配的流程定义与装机，不跑状态。** 它只回答三件事：怎么装、流程现在长什么样、改动怎么做（含验证）。

## 什么时候翻哪份

| 你要做什么 | 看 |
|---|---|
| 装流程、卸载、运行时隔离 | [`references/install.md`](references/install.md) |
| 了解流程现在长什么样（状态、转移、选边、门禁、跳过规则、预算） | [`references/design.md`](references/design.md) |
| 改流程：会影响谁、按什么步骤改、怎么验证 | [`references/extend.md`](references/extend.md) |


## 职责

- 维护流程本身：有哪些状态、怎么连、每步谁做、什么条件才能往下走；
- 维护门禁：每道门禁判什么、判不过走哪条边、选边优先级；
- 维护文档：设计说明、改造指南、安装指南；
- 维护作者侧用例：门禁正例反例、路由契约、夹具；
- 装机、重建 lock、跑校验。

## 边界

- 不跑流程：不推进 run、不提交观测、不改 run 的记录；
- 不写各阶段具体怎么做事（那在执行侧 `model-adaptation`）；
- 只定义门禁判据，不在运行时判定结果；
- 通用机制规则见 `agfsm-register`。

## 目录

```text
src/                       装进插件的内容（运行时只需要这些；包名映射到 src）
  __init__.py           get_flow_root()
  graph.json            10 状态 / 28 边
  actions/*.json        8 个 agent 动作（REUSE…EP + summary）
  gates/*.json          28 个门禁配置
  gates/*.py            8 个 *_route.py + check.py + _gate_utils.py
  gates/semantics/*.md  每个门禁的业务语义
  routing/route.py      多出边状态统一在此选边

tests/                     作者侧测试，不进包
  cases/<gate>/{accept,reject}/case.json   59 例
  fixtures/               夹具（模型/练习/verify 桩）
  run_cases.py            跑门禁用例
  smoke_fixture_flow.py   夹具驱动端到端冒烟
  test_calib_unpack_split.py  CALIB/UNPACK 判据单测

references/               文档，不进包
  install.md        安装、卸载、运行时隔离
  design.md         当前设计：状态/转移/选边/门禁/跳过规则/失败码/预算
  extend.md         改造指南：影响、步骤、改完验证
```

## FAQ：什么时候需要改流程

日常跑适配不会碰。出现下面这些现象时才需要改：

| 现象 | 先看 |
|---|---|
| run 落到 `UNEXPECTED`，或某个失败没有出边 | 影响评估 → 改流程定义（`extend.md`） |
| 产物明明合规却被拒、或不合规却放行 | 改门禁判据（`extend.md`「步骤」） |
| 需要一种当前状态机表达不了的动作 | 加状态或边（`extend.md`） |
| `model-adaptation` 的交付物或 observation 字段变了 | 判断执行侧要不要跟着改（`extend.md`） |
| 引擎升级、用例或路由契约失败 | 改完验证（`extend.md`） |
