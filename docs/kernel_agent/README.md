# Kernel Agent 独立支持包

Kernel角色与支持库不依赖Tuner的Coordinator、StateStore或op_state。领域I/O依据`domain_agent_io_contract.md` v1.2（规范基线36d6a2d），框架相位接线、资源授予/回收与正式验收仍由调用方负责。

## 角色入口

- YAML：`resources/configs/kernel-agent-sdk.yml`，role_id=`kernel`。
- 完整系统提示词：`resources/configs/default/prompts/roles/kernel/agent.md`。
- 显式引用17项已有技能，覆盖源码定位、分析优化、编译生效、单算子精度性能、按授权执行E2E自测、回退与交付。
- 运行配置与源码树资源布局见 [yaml_integration.md](yaml_integration.md)。模型用`KERNEL_AGENT_MODEL`选择，认证不写入仓库。

## 本地支持命令

安装项目或在检出树设置`PYTHONPATH=src`后使用Python 3.11+：

```bash
python -m msagent.kernel_agent --brief /runs/run-001/handoff_brief.json --run-root /runs/run-001 validate-input
python -m msagent.kernel_agent --brief /runs/run-001/handoff_brief.json --run-root /runs/run-001 render-prompt
python -m msagent.kernel_agent --brief /runs/run-001/handoff_brief.json --run-root /runs/run-001 validate-output
```

输入由调用方生成并冻结，不由模型总结。支持入口还有`prepare`、`test`、`pack`、`deliver`和`negative-result`；字段、测试计划和交付说明见 [contract_reference.md](contract_reference.md)。这些是通过Bash调用的CLI子命令，不是默认注册的SDK应用工具。

## 代码职责

| 模块 | 职责 |
|---|---|
| domain_contract.py / contracts.py | 封闭字段、类型、枚举、严格JSON与原子写入 |
| context.py | 解析路径、授权、预算与本地测试计划 |
| execution.py / testing.py | 执行命令、记录日志、超时与基线/候选测量 |
| artifacts.py / delivery.py | 累计文件包、证据校验、proposal/iteration/result生成 |
| cli.py | 独立支持命令入口 |

测试与源码/计划摘要绑定；精度失败不进入性能；输出未测E2E用null，不把单算子读数当整网收益；result最后原子写入process.result_path。SDK.data是同一对象的传输镜像，宿主必须检查一致性。

## 能力边界

- YAML与完整角色说明不是phase注册件；不会创建DOMAIN_KERNEL或替换原op_machine。
- 本地支持库仅处理隔离源码树中已声明的已有文件，不支持任意新增/删除文件或完整二进制部署。build产物应放源码树外。
- 单机NPU需调用方真实授予资源；runtime_device_ids可区分宿主卡号和容器运行时编号，不因此扩大授权。多机执行/分发/回收未实现。
- leased预算必须读取TUNER_DOMAIN_E2E_TIMEOUT_S；收尸标记不传测试子进程。SDK取消后的最终清场仍需调用方兜底。
- 已有code_edits而缺完整基线文件清单时拒绝自动快照，避免丢失历史修改。E2E完整角色可按工程技能执行，但本地deliver不会自动完成整网起服/回退或生成E2E实测值。
- shell授权不是OS沙箱；工作区和只读约束需部署环境落实。
- 领域结构校验不等于补丁可应用或Framework KEEP。正式pair/golden和独立审查不能省略。

## 自动化测试

```bash
PYTHONPATH=src python -m unittest discover -s tests/kernel_agent -v
```

测试只使用临时目录和确定性CPU fixture，无模型费用或NPU要求，不依赖联调脚本/历史实验产物。test_role_profile中的SDK装配检查在依赖可用时执行，否则明确跳过。源码树部署应运行真实配置解析和17项技能物化检查，不能仅凭路径存在声称部署通过。
