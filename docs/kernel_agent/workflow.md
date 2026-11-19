# Kernel 的完整模型优化循环

`src/domain_agents/kernel/agent.md` 是角色流程的唯一说明入口，定义完整的模型热点算子优化循环。角色通过冻结 brief 接收任务，在授予的资源内执行操作，使用 SDK 插件加载技能，并按 result 协议交付。

## 两层循环

模型准备和测量链预检 → 拉起模型 → 建立精度底座与性能基线 → 整网 profiling/瓶颈分析 → 归因选择一个热点 → 算子基线/Bound/修改/精度/性能内层迭代 → 回灌与集成验证 → 模型精度/性能复验 → 保留或回退。未停止时在当前调用内回到 profiling，优化下一个热点；不能用单次算子调优替代模型循环。

模型始终区分 original、model_best、candidate；内层另有 op_best。保留一轮后累计修改并重新采集画像；失败只撤销本轮变化，恢复上一 model_best 的源码和载体后复验。最终提案包含所有已保留热点的累计快照，不只交最后一次 diff。

## 操作技能与资源归属

下表路径均相对 `src/domain_agents/common/skills/tuner/`。SDK 将每个技能整目录复制到调用插件，脚本须从当前插件定位，不假定源码仓在运行机存在。

| 技能 | 职责 | 随技能携带的操作资源 |
|---|---|---|
| vllm-model-service | 配置解析、起停、就绪与切换 | resolve_e2e_config.py、e2e_config.example.yaml |
| aisbench-model-benchmark | 模型 golden/perf、持续供载 | check_aisbench_env.py、gen_aisbench_cmd.py、parse_aisbench_result.py、compare_aisbench_predictions.py、数据集样例与环境参考 |
| model-profiling-analysis | 采集窗口、逐 rank 解析与校验、瓶颈分析 | 操作说明；按场景路由已装载 profiler 技能和真实 MCP |
| hotspot-op-attribution | 能力映射、源码/加载链、真实 shape、候选排序 | 归因方法与单热点调优交接 |
| vllm-operator-e2e-test | 回灌、载体生效、集成后的算子验证 | 载体/恢复参考、cache 检查脚本（不盲用全局清理） |
| tuning-evidence-report | 四级证据、累计/增量、缺口和回退汇总 | e2e_projection_report.py（仅用于明确采用其口径的报告，不是决策器） |
| tuner-workflow-controller | 根据冻结目标与实测历史回放模型轮次判定 | tuner_workflow_eval.py；不依赖编排器，不执行恢复 |

算子微循环使用 ops-performance-tuning、msot-msopprof-operator-profiler、suite-generator、glue-waste-elimination、triton-pattern-cards 与 cannbot 的机制能力。整网 profiling 与单算子 msOpProf 分开。模型 golden 与集成算子精度分开。

Python PRELUDE 的 env/benchmark/profiling/report 执行器按相同职责调用各技能内的脚本。Kernel 装载清单显式列出操作技能，模型循环和停止策略统一由 agent.md 组织。

模型轮次的保留/回退、继续及正常停止必须实际执行 `tuner-workflow-controller/scripts/tuner_workflow_eval.py`，以 verdict 为唯一依据。每轮 Q 运行；未发生 Q、候选耗尽或轮间预算不足时通过 --checkpoint 运行。action=continue 继续当前调用内循环，action=stop 才恢复/清场并正常交付，action=blocked 补证或交缺口；算子内层停止不终结模型循环。该调用目前由角色按指令执行，宿主尚未逐阶段强制验证脚本 receipt。

## 编排与协议边界

Python Coordinator 负责 PRELUDE、外部 kernel spawn/collect、后续域路由与 CLOSE。模型循环在 kernel 租借期间执行，内部轮次记入角色私有工作账。角色私有证据位于工作区 evidence/workflow，具体交接见 agent.md。

现役领域 I/O、唯一 config_snapshot、SDK.data 与 result 镜像、清场和独立审查约束保持。可选 kernel_context 支持库仍是单算子实验设施，不自动完成模型起服/复测或多热点累积。当前 kernel 外层没有独立整网复测链，角色自测属于 claim，不能自称框架正式 KEEP。

内部阶段由角色按流程说明执行，Python 未逐阶段强制校验。CPU 测试验证角色解析、资源物化、技能脚本与执行器兼容性；真实模型效果仍需授权 NPU 环境验证。

## 本次结构调整验证

- 定向验证 kernel、SDK 技能选择、迁移脚本、执行器和 smoke findings：315 passed、2 skipped，另有 601 subtests passed。跳过项需要 Linux 进程机制。
- 补充插件内 golden/perf/pressure 配置生成后，角色配置测试 9 passed；检查生成配置能解析且保留显式连接和采样参数，不调用 AISBench 或模型服务。
- 六个新建/重写技能通过 skill-creator quick_validate；git diff --check 通过。
- 扩大回归（排除缺 claude_agent_sdk 依赖的 test_native_agents.py）：1679 passed、8 failed、7 skipped，另有 601 subtests passed。8 个失败逐项在未修改 HEAD 的临时快照复现：旧 shell 输出编码、Windows 路径分隔符、符号链接权限、并发文件替换，以及未安装包的跨目录入口。没有将这些失败计为通过。

本机全局 libtmux pytest 插件与 pytest 版本不兼容，测试使用 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1；同时启用 PYTHONUTF8=1 和 PYTHONPATH=src;.。以上验证未调用真实模型、MCP 服务或 NPU。
