# Kernel 独立角色配置与调用

源码配置为 `src/domain_agents/kernel/agent-sdk.yaml`，role_id=kernel。用户安装目录采用 `.tuner/agent-sdk.yaml` 默认约定；安装器须部署资源并重算相对路径。

源码调试显式指定配置：

```python
async with AgentSDK(config_path=checkout / "src/domain_agents/kernel/agent-sdk.yaml") as sdk:
    result = await sdk.run_role(
        "kernel", prompt=frozen_brief_prompt, workspace=workspace,
        run_dir=run_dir, run_id=run_id,
        timeout_sec=remaining_seconds, max_turns=turn_budget,
    )
```

底层 run_role 不做领域验收。独立验收入口：

```python
from domain_agents.kernel.launcher import invoke_kernel

result = await invoke_kernel(
    brief_path=brief_path, run_root=run_root,
    config_path=checkout / "src/domain_agents/kernel/agent-sdk.yaml", run_dir=run_dir,
    cleanup=cleanup_owned_resources,
    review=review_delivery,
)
```

cleanup(context) 是 async 回调，租借型必填，必须停止并等待实际属于本次的资源。review(context, result, check) 是独立审查回调，正向交付必填，返回 verdict=approve 才通过。空回调不能证明清场或审查；宿主须提供真实实现。入口不申请资源、不应用候选、不冒充正式整网 pair/golden/KEEP。

## 路径、模型与环境

所有资源相对 YAML 所在目录。源码配置读取包内 kernel 目录的 .env，用户 `.tuner` 配置读取安装工作目录根 .env；导出的环境优先。推荐启动环境传认证与 CLAUDE_MODEL。

模型优先级：roles.kernel.model → backends.claude.model → CLAUDE_MODEL → sonnet。本配置不要求 KERNEL_AGENT_MODEL。认证不进 YAML、brief 或 Git；模型服务须支持 Anthropic Messages API。

## 技能与 MCP

- tuner 显式选择 10 项操作技能；新增技能需核对职责与依赖后接入。完整流程由 agent.md 组织。
- operator 选择 5 项，整网画像由 profile-agent 子代理提供，整网性能与精度由 aisbench-agent 子代理提供（只派 eval_only），另选择 accuracy/basic。具体以 YAML 和解析结果为准。
- 原生插件名为 role-skills:<id>，整目录复制保留脚本/资料，通过原生 Skill 或读取插件内资源使用。
- msprof-mcp 与 cannbot-skills 使用显式连接和精确工具授权，工具名依据仓库设计清单与 cannbot_mcp.TOOLS。部署须安装真实服务；SDK 连接并校验，缺命令或工具即失败。服务升级须同步核对接口。
- application 工具为空；subagents 注册 profile-agent。独立审查由宿主接口提供。shell 不构成 OS 沙箱，资源和读写隔离由部署方落实。

## 独立支持与验收

计划采用 kernel-local-v0.2，领域 brief 为 v1.4、result 为 v1.3。见 [证据与交付契约](contract_reference.md)。生成器 dry-run/TODO 须补成真实 harness；多机授权、执行和模型部署见 [多机算子执行](multi_node.md) 与 [模型部署](model_deployment.md)。框架通信与 PD 参数仍须提供可执行配方并做实机验证。

launcher 在模型调用前启动统一预算，传原生 max_turns；退出时执行清场回调并关闭自有 SDK，再检查冻结输入、SDK 状态、文件/data 一致、有效提案与独立审查。终局实际 num_turns 写 evidence/invocation_receipt.json，保持模型文件与 SDK.data 镜像不变。

```bash
PYTHONPATH=src python -m unittest discover -s tests/domain_agents/kernel -v
```

测试使用临时目录、合成 CPU harness 与替换后的模型执行，覆盖配置物化、证据检查、best/恢复、输出失败分支与生命周期；不调用真实模型或 NPU。
