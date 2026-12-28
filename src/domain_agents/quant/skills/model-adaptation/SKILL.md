---
name: model-adaptation
description: 模型适配：确认目标模型可被 msmodelslim 量化（adapter、Practice、设备、MoE 要求），产出适配结论与可执行量化配置。
---

# model-adaptation（执行）

**模型适配的执行 skill**；流程与注册物在 `model-adaptation-register`。

> **本 skill 不绑定模型**。已验证实例是 Qwen3-8B，它命中 `REUSE`（确认缓存/注册命中，直接交证据）；其它模型应走完整子流程 `BASE → CALIB → SMOOTH/ROTATE/EP`，该子 flow 尚未接入主流程，接入后按模型自动分支。

## 入口

1. 读 `practice.yaml`、`goal.quant_device_scope`、`analysis.json`。
2. `resolve_adapt_plan`：生成 `adapt_plan.json`，列出 required/skip/reused。
3. 先做 `REUSE`：算法已适配且模型/校准指纹匹配 → `reused=true`，直接返回。
4. 只对缺失算法跑 `BASE → CALIB → SMOOTH/ROTATE/EP`。

## 状态分支

| 状态 | 文件 |
|---|---|
| `REUSE` | `states/REUSE.md` |
| `BASE` | `states/BASE.md` |
| `CALIB` | `states/CALIB.md` |
| `SMOOTH` | `states/SMOOTH.md` |
| `ROTATE` | `states/ROTATE.md` |
| `EP` | `states/EP.md` |

阶段顺序与跳过规则见 `../model-adaptation-register/flow/flow-spec.md`。

## 跳过规则

- `CALIB`：仅校准量化需要；数据无关量化/转换跳过。
- `SMOOTH`/`ROTATE`：practice.process 没有对应算法则跳过。
- `EP`：非 MoE 或单卡跳过。
- 未知算法：不跳过，尝试改/建 adapter；确实不支持就如实交回。

## 输出

- `adapt_plan.json`
- `adapt_result.json`
- `structure_effective.json`
- 阶段证据；`reused_algorithms` / `skip_reasons`

## 重试

- 子阶段各自 3 次；
