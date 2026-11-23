<h1 align="center">msagent · Ascend NPU 调优编排器</h1>

本仓是面向昇腾 Ascend NPU 的**模型调优编排器**（tuner orchestrator）。脊柱以
tick 循环＋相位机驱动「环境检查 / 版本快照 / 量具口径冻结 → 基线（吞吐/噪声带）
→ 域 agent 链（kernel → serving → quant → hyperparam）→ 判定收口」，实际只运行
已登记且未跳过的槽位。kernel 与各域的优化工作全部由**外部租借型 agent** 承担：
编排器把任务书（handoff brief）落盘、按登记表调起 agent 子进程并验收结果件；
agent 在租期内自行组织 profiling、部署、测量和最佳方案选择，交付唯一完整快照。
当前域轮不由编排器逐提案重新部署和复测。

## 运行

```bash
# 仓库根执行（不提供独立可执行命令；装好的环境同样经 Python 调起）
python src/run.py tuner run --model <模型名> --config <e2e_config.yaml> --detach
python src/run.py tuner status <run_dir> --json      # 状态与最新事件序号
python src/run.py tuner follow <run_dir> --observe-only   # 实时看板
python src/run.py tuner events <run_dir> --since <序号>   # 事件流游标续看
```

装好的环境（非仓内检出）用 `python -m tuner …`，动词一致。

kernel agent 的角色配置与提示词随包分发（`src/domain_agents/kernel/agent-sdk.yaml`），缺省
零配置；`--config` 与 `TUNER_KERNEL_AGENT_CONFIG` 仅为换 profile 的覆盖口。

## 文档

- Role 接入开发指南（接入步骤、配置与交付示例）：[role_integration_guide](docs/tuner/role_integration_guide.md)
- 接入外部 agent：[domain_plugin_guide](docs/tuner/domain_plugin_guide.md)
  ｜接口规约：[domain_agent_io_contract](docs/tuner/domain_agent_io_contract.md)
- 命令参考：[tuner_cli_reference](docs/tuner/tuner_cli_reference.md)
  ｜CLI 契约：[tuner_cli_contract](docs/tuner/tuner_cli_contract.md)
- Agent SDK（角色调起底座）：[agent-sdk](docs/agent-sdk.md)
- 文档站：中文实践与设计文档在 `docs/zh/`，全部文档经 ReadTheDocs 发布。

## Skills

技能随包分发：**共享池**（tuner／accuracy／profiler／basic／benchmark）在
`src/domain_agents/common/skills/`，**kernel 专属的 operator 类目**在
`src/domain_agents/kernel/skills/`，人面 **/tuner 监控壳**在
`src/tuner/skills/`；角色按 `agent-sdk.yaml` 选择器装载，清单见
[skills/README](src/domain_agents/common/skills/README.md)。

## 安全

- 凭据仅经启动环境变量传入，**不写入 `.env`**、不打印。
- 运行中的 NPU 任务不更新安装体（装 → `code-id` 验装 → 起三步分开）。

许可证与法律声明见 [LICENSE](LICENSE) 与 `docs/zh/legal/`。
