# Kernel 完整角色的 YAML 接入

## 交付入口

- YAML：`resources/configs/kernel-agent-sdk.yml`
- 系统提示词：`resources/configs/default/prompts/roles/kernel/agent.md`
- role_id：`kernel`
- 协议参考：`docs/kernel_agent/contract_reference.md`

配置格式对齐 `tuner-agent-sdk@bf6d05f` 的 AgentConfig/run_role 实现。不是旧 msagent Agent YAML，也不在 YAML 中混入 phase、output_schema、handler 导入路径、max_turns 或认证信息。

这是源码检出树部署配置，`root: ../..` 相对 `resources/configs/` 解析到仓库根。使用者本地 `.msagent/agent-sdk.yml` 不由本文件覆盖。推荐传 **config_path的绝对路径**；如果复制进 `.msagent`，须把root改为适合部署布局的值并完整发布引用资源。wheel当前不保证提供源码树skills/docs布局，不可只复制YAML就称部署完成。

## Workflow 如何使用

部署环境设置 `KERNEL_AGENT_MODEL` 为实际可用模型ID；Anthropic兼容地址/认证由环境安全注入，不进YAML、不进brief、不提交Git。CC SDK不是OpenAI协议转换器，模型服务需支持Anthropic Messages API。

```python
from pathlib import Path
from msagent.agent_sdk import AgentSDK

async def invoke_kernel(*, checkout: Path, brief_text: str, brief_path: Path,
                        workspace: Path, run_dir: Path, run_id: str,
                        remaining_seconds: float):
    prompt = (
        f"执行本次Kernel任务。冻结输入：{brief_path}\n"
        "以下JSON与文件来自同一份输入，不得修改。按其中资源、预算及范围执行。\n"
        + brief_text
    )
    async with AgentSDK(
        config_path=checkout / "resources/configs/kernel-agent-sdk.yml",
        max_depth=0, max_concurrency=1, max_calls=1,
    ) as sdk:
        return await sdk.run_role(
            "kernel", prompt=prompt, workspace=workspace, run_dir=run_dir,
            run_id=run_id, approval_policy="approve", timeout_sec=remaining_seconds,
        )
```

这个示例仅说明调用方法，不替代生产launcher：调用前校验brief、候选树/基线与路径权限，准备真实工具链/测试/资源、统一预算起点；结束后处理SDK异常或非completed、回收资源，再校验data与process.result_path一致及提案/证据，最后由框架pair/golden决定KEEP。SDK没有公开max_turns硬限制，brief写了该值不等于已强制执行。

框架若已自行解析配置，也可以 `AgentConfig.load(...).resolve_role('kernel').bind({})` 后把绑定字段填到AgentCall，再sdk.run(call)。本配置application/mcp/subagents均为空，无业务handler必须注入。CLI子命令通过Bash执行，不伪造prepare/test/pack为SDK工具。

**相位映射依然由框架负责。** 当前KERNEL外置槽位尚未开放；本YAML不自动注册DOMAIN_KERNEL、不改旧op_machine，不是一个新的状态机。完整角色对小范围单算子任务按brief跳过E2E；租借充分且明确要求时才执行E2E自测。

## 覆盖的能力与技能

- 原operator的11个具名技能全部保留。
- `basic:*`展开为仓内实际存在的github-raw-fetch；没有虚构default目录或通配。
- 增补hotspot-op-attribution作源码定位、tuner-workflow-controller作历史契约/回退知识，以及compare-result-analyzer/ascend-fusion-op-replace/op-mfu-profiler三个被引用依赖，共17项。
- SDK实际插件名为 `role-skills:<id>`，整目录复制保留脚本/资料，不是workspace/.claude/skills。
- shell授权是为了真实源码检索、编译、测试、局部部署与恢复；不是OS沙箱或全局安装许可。是否能占卡/起服严格由brief资源与外部隔离约束。
- 不默认添加未知的msprof/cannbot MCP工具；当前依赖本地CLI与已有工具链。外部MCP可在部署方配置中显式加入真实连接和精确工具名，不能用通配或虚构服务代替。
- 不把旧独立critic折叠成普通子角色。配置subagents为空；完整agent的自检不是独立审查，正式审查由外层保留。

## agent.md 的新增纪律

覆盖源码定位、真实输入复现、基线/编辑账、单变量优化、编译/载体生效、单算子精度性能、授权E2E、回退清场、结构化交付。明确替换旧skill中的emit_intent/get_state/run_test/op_state/旧目录与旧交卷协议，禁止隐式启动旧Coordinator。

将真实实验发现的风险写入自检：编译/launch异常不能吞掉后返回empty；缓存key包含特化维度；直接内部ABI/裸指针/绕过hooks需披露；wrapper加速不是纯设备kernel加速。

## 能力声明不等于所有路径已经实现

- 配置加载、技能物化和本地支持库由确定性单元测试验证；这不是任意真实算子的生产级能力验收。
- YAML已写入：E2E、编译、调试、回退等知识与执行职责，资源齐备时模型可按技能执行。
- **未因此新增**任意AscendC/CATLASS/TileLang/PyPTO/SHMEM工程的确定性适配、多机调度/回收、loss-only精度或通用新增删除文件打包。生成器有dry-run/TODO，外部程序缺失要报缺项。
- 本地支持库prepare/test/pack/deliver仍有已有文件清单、单机和未测E2E输出限制。它不是完整角色的唯一执行方式；要求真实E2E时需要符合协议的工程harness与交付器，不能把本地deliver硬编码的null伪作E2E已测。
- 当前框架files apply、KERNEL槽位与leased负状态验账矛盾未由YAML修复。

## 维护与验证

agent.md为完整系统提示词单一维护源。旧roles/kernel.md仅保留迁移说明，CLI render-prompt已转向新路径。联调脚本、历史实验产物和部署压缩包不作为本角色交付内容。

```bash
PYTHONPATH=src python -m unittest discover -s tests/kernel_agent -v
```

test_role_profile.py包含纯文件检查及可选真实SDK配置加载/17项skill物化检查。没有SDK时后两项明确skip；部署后应在SDK环境运行，不以静态路径存在替代真实加载。
