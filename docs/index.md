# msagent 调优编排器文档

本仓是面向昇腾 Ascend NPU 的**调优编排器**：脊柱（tick 循环＋相位机）驱动
「环境检查 → 基线 → 域 agent 链（kernel → serving → quant → hyperparam）→ 收口」全弧，
kernel 与各域优化均由**外部租借型 agent**（任务书进、结果出）承担，入口为
`python src/run.py tuner …`（仓库根执行；不提供独立可执行命令）。
实际只调用已登记且未跳过的槽位；profiling、候选测量与最佳方案选择由角色在租期内完成。

工程文档（中文）维护在 `docs/zh/`，编排器与 agent 接口文档在 `docs/tuner/`
与 `docs/kernel_agent/`。

```{toctree}
:maxdepth: 2
:caption: 编排器与外部 agent

tuner/role_integration_guide
tuner/round_budget
tuner/domain_plugin_guide
tuner/domain_agent_io_contract
tuner/tuner_cli_reference
tuner/tuner_cli_contract
agent-sdk
kernel_agent/README
```

```{toctree}
:maxdepth: 2
:caption: 实践指南

zh/best_practices/ascend-profiler-collect-adaption-practice
zh/best_practices/nan-overflow-detection-practice
zh/best_practices/op-fusion-replace-practice
zh/best_practices/op-mfu-profiler-practice
```

```{toctree}
:maxdepth: 2
:caption: 设计与开发

zh/design/msprof_mcp_design
zh/design/npu_snapshot_analysis
zh/developer_guide/contributing
zh/developer_guide/version-and-compatibility
zh/developer_guide/readthedocs-local-build
```

```{toctree}
:maxdepth: 1
:caption: 法律与声明

zh/legal/index
zh/legal/SECURITY
zh/legal/DISCLAIMER
```
