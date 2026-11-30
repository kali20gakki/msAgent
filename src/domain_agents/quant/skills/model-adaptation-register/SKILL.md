---
name: model-adaptation-register
description: 模型适配子 flow 注册：REUSE/BASE/CALIB/SMOOTH/ROTATE/EP 的 graph/actions/gates/cases；不跑状态。
---

# model-adaptation-register

适配子 flow 的**业务注册 skill**。执行与状态 procedure 在 `model-adaptation`。

## 目录

```text
flow/
  flow-spec.md
  graph.json          # 待落
  actions/*.json      # 待落
  gates/*.json        # 待落
  cases/<gate>/...    # 待落
```

lock 落在 `<runs-dir>/.agfsm/flows/<flow-id>/ag.lock`，首次使用自动生成。

## 状态

`REUSE → BASE → CALIB? → SMOOTH? → ROTATE? → EP? → DONE/FAILED`

## 职责

- 维护适配子 flow 的转移、门禁、用例；
- 跑 lock 生成/校验与门禁用例；
- 不跑子状态、不写 stage procedure。

## 当前状态

`flow-spec.md` 有状态/转移/门禁表；`graph.json`/gates/cases 待落。见 `../../archive/LEFTOVERS-2026-11.md` 的 L3。
