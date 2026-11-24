# Kernel Agent 独立支持包

本包提供 Kernel 模型热点算子优化角色，以及实验验证、恢复、打包和交付支持。

- 源码配置：[src/domain_agents/kernel/agent-sdk.yaml](../../src/domain_agents/kernel/agent-sdk.yaml)，role_id=kernel，显式传 config_path。
- 系统提示词：src/domain_agents/kernel/agent.md。
- 按职责显式装载操作技能；整网画像由 profile-agent 子代理提供，另装载算子调优、精度、AISBench 等依赖。
- 完整模型循环与职责划分见 [workflow.md](workflow.md)；模型起停、测量、profiling、回灌与报告分别由独立技能执行。
- 多热点循环设计与修复说明：[model_loop_design.md](model_loop_design.md)；执行所需台账格式：[model_loop_ledger.md](../../src/domain_agents/kernel/references/model_loop_ledger.md)。
- 调用与部署：[yaml_integration.md](yaml_integration.md)。源码仓无 .tuner，用户安装目录保留默认 .tuner 配置约定。

## 独立命令

```bash
python -m domain_agents.kernel --brief /runs/run-001/brief.json --run-root /runs/run-001 validate-input
python -m domain_agents.kernel --brief /runs/run-001/brief.json --run-root /runs/run-001 render-prompt
python -m domain_agents.kernel --brief /runs/run-001/brief.json --run-root /runs/run-001 validate-output
```

另有 prepare/test/restore/pack/apply-package/deliver/negative-result，均为 shell CLI 子命令。Python 调用入口为 launcher.invoke_kernel，要求真实资源 cleanup 与正向交付的独立 review。

## 执行保证与边界

- kernel-local-v0.2 计划要求独立参考、完整 case、误差阈值、载体指纹和实测样本。compiled 强制 build/effective/align；NPU 强制有指纹的 Bound 证据。
- 保留小幅正收益、拒绝逐 case 回退、失败恢复历史 best；恢复源码和运行载体后复验。打包只接受所选 best，生成 comparison.md。
- 包支持新增/修改/删除/二进制，并提供显式隔离树的应用/反向恢复。领域 v1.2 不支持的删除/二进制内联不会被偷偷塞入 result；deliver 明确拒绝该情形。
- validate-output 拒绝正状态全部坏提案，部分坏提案仍逐支处理。
- SDK.data 与 result 文件一致、实际终局 turns 单独记宿主 receipt；结构通过与内部 claim 不等同正式 Framework KEEP。
- harness 支持 CPU fixture、单机授权 NPU 及显式 targets 的多机 NPU；见 [多机算子执行](multi_node.md)。模型服务使用共享的 SSH/Docker 生命周期，见 [多机模型部署](model_deployment.md)。真实构建/测试程序仍须由调用方提供，支持库不提供 OS 沙箱。

详细字段见 [contract_reference.md](contract_reference.md)，原改造与修复记录见 [refactor_review.md](refactor_review.md)。

```bash
PYTHONPATH=src python -m unittest discover -s tests/domain_agents/kernel -v
```

测试不产生模型费用或占用 NPU。

技能接口迁移的逐项排查见 [skill_runtime_audit.md](skill_runtime_audit.md)。

与 Tuner 的全流程及运行能力对照见 [tuner_parity_audit.md](tuner_parity_audit.md)，包含本次修复、明确差异与尚未完成的实机验证。
