# 量化 Agent Skill 包

按 AGFSM 的「一业务两 skill」拆开：**注册 skill 管流程定义与校验，执行 skill 管 procedure 与产物**。
机制动词（`status` / `advance` / `submit`）来自 `agfsm-run`。

## 技能

| 角色 | Skill | 管什么 |
|---|---|---|
| 主流程注册 | `model-quantization-register` | 主流程的流程定义、门禁与校验 |
| 主流程执行 | `model-quantization-run` | 各状态的 procedure、交付物与观测 |
| 适配注册 | `model-adaptation-register` | 适配子流程的流程定义与校验 |
| 适配执行 | `model-adaptation` | 适配的 procedure 与交付物 |
| 领域技能 | `environment-management` | 量化环境准备：容器部署、依赖与 msmodelslim 安装 |
| 领域技能 | `evaluation` | 量化评测：AISBench 执行、结果证据与校验 |
| 领域技能 | `tuning-strategy` | 量化调优策略：整层回退二分 |

**每个状态只有一处 procedure 入口**：能力 skill 的 `SKILL.md`；`references/` 是可选深度材料，
不读也能完成该状态。

## 目录

```text
skills/
├── model-quantization-register/     # 主流程注册
│   ├── SKILL.md
│   ├── pyproject.toml
│   └── src/                         # flow 包（graph/actions/gates/routing/scripts）
├── model-quantization-run/              # 主流程执行
│   ├── SKILL.md
│   ├── states/<STATE>/              # SKILL.md + templates/
│   └── scripts/                     # record_round / validate_quant_config
├── model-adaptation-register/
│   ├── SKILL.md
│   └── flow/
├── model-adaptation/
│   ├── SKILL.md
│   └── states/
├── environment-management/
├── evaluation/
├── tuning-strategy/
│   ├── SKILL.md
│   ├── references/
│   └── scripts/
```

机制技能 `agfsm-run` 不随量化包分发，放在 `src/domain_agents/common/skills/agfsm/`，
由 `agent-sdk.yaml` 的 `agfsm` 技能根挂载。

## 约束

- 不直接修改 `msmodelslim` 仓；只调用其 CLI/API。
- 注册 skill 不跑状态；执行 skill 不改流程定义、不写 `passed`。
- 状态清单与流转属于流程定义（注册侧）；执行侧按 `status` 给的状态取 `states/<STATE>/SKILL.md`。
