# Kernel 的完整模型优化循环

`src/domain_agents/kernel/agent.md` 是角色流程的唯一说明入口，定义完整的模型热点算子优化循环。角色通过冻结 brief 接收任务，在授予的资源内执行操作，使用 SDK 插件加载技能，并按 result 协议交付。

## 两层循环

模型准备和测量链预检 → 部署模型（deploy-eval-v2）→ 建立性能基线（双锚）→ 整网 profiling（profile-agent 子代理采集分析）/瓶颈分析 → 归因选择一个热点 → 算子基线/Bound/修改/精度/性能内层迭代 → 回灌与集成验证 → 模型性能复验 → 保留或回退。未停止时在当前调用内回到 profiling，优化下一个热点；不能用单次算子调优替代模型循环。整网精度不在 kernel 角色测量范围（评测工具不提供精度测试，健康/冒烟不构成精度证据）；精度门禁由算子全集精度与回灌集成验证承担，交付时如实披露整网精度未测。

模型始终区分 original、model_best、candidate；内层另有 op_best。保留一轮后累计修改并重新采集画像；失败只撤销本轮变化，恢复上一 model_best 的源码和载体后复验。最终提案包含所有已保留热点的累计快照，不只交最后一次 diff。

## 操作技能与资源归属

模型部署/整网性能三技能相对 `src/domain_agents/aisbench/skills/`，profile-agent 子代理相对 `src/domain_agents/profile-agent/`，其余路径相对 `src/domain_agents/common/skills/tuner/`。SDK 将每个技能整目录复制到调用插件，脚本须从当前插件定位，不假定源码仓在运行机存在。

| 技能/子代理 | 职责 | 随技能携带的操作资源 |
|---|---|---|
| ascend-llm-deployment | deploy-eval-v2 部署、健康/冒烟、service.json 与保留策略 | 部署流程与现场验收参考 |
| ascend-llm-eval | 整网性能测量、结果证据核验（execution/evidence/performance_validity）；external 模式下可作 profiling 采集窗的供载 | 评测预检、结果契约与原生产物证据参考 |
| ascend-llm-release | 按归属核验并释放自有服务（release/cancel/stop-runtime） | 生命周期边界与创建前清理参考 |
| profile-agent（原生子代理） | E 相位整网 profiling 采集与分析：collect 在线采集+分析 / existing 只读分析，统一 profiling-task.json 输入 | vllm-ascend-profiling-collect（预检/采集/解析/校验脚本）、operator-npu-analyzer（分析）；包级 references 由 kernel 调起时给基准路径 |
| hotspot-op-attribution | 能力映射、源码/加载链、真实 shape、候选排序 | 归因方法与单热点调优交接 |
| vllm-operator-e2e-test | 回灌、载体生效、集成后的算子验证 | 载体/恢复参考、cache 检查脚本（不盲用全局清理） |
| tuning-evidence-report | 算子/集成/模型性能证据、累计/增量、缺口和回退汇总 | e2e_projection_report.py（仅用于明确采用其口径的报告，不是决策器）；可选 op-mfu-profiler |
| tuner-workflow-controller | 根据冻结目标与实测历史回放模型轮次判定 | tuner_workflow_eval.py；不依赖编排器，不执行恢复 |

算子微循环使用 ops-performance-tuning、msot-msopprof-operator-profiler、suite-generator、glue-waste-elimination、triton-pattern-cards 与 cannbot 的机制能力。整网 profiling（profile-agent）与单算子 msOpProf 分开。算子全集精度与回灌集成精度分开。子代理不改部署/负载、不重启服务、不决定模型循环停止——服务生命周期与循环控制留在 kernel 角色。

Python PRELUDE 的 env/benchmark/profiling/report 执行器仍按相同职责调用 `vllm-model-service`/`aisbench-model-benchmark` 技能内的脚本（脊柱自有量具链，不随 kernel 角色换工具；采集操作方法另见 `model-profiling-analysis` 技能文档）。Kernel 装载清单显式列出操作技能，模型循环和停止策略统一由 agent.md 组织。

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

## 2026-11-18 aisbench 工具链迁移验证

- kernel 角色装载清单换为 ascend-llm-deployment/eval/release 三技能（相对锚 `../aisbench/skills`——命名空间包走不了 `package:` 形式，已实测 `resolve_skill_roots`/`resolve_skills`/`materialize_skills` 全链通过，37 技能含新三技全部物化）；`tuner:vllm-model-service`/`tuner:aisbench-model-benchmark` 移出装载清单，提示词零残留（测试钉 NotIn）。
- `test_role_profile.py` 契约同步：TUNER_SKILLS/AISBENCH_SKILLS 两集合、相对锚落点断言、aisbench 包源断言；原「插件内 golden/perf/pressure 渲染」测试随技能移出角色，迁至 `tests/skills/aisbench-model-benchmark/scripts/test_gen_aisbench_cmd.py`（脊柱 PRELUDE 量具链仍消费该脚本），三模式渲染已在本机独立跑通。
- 判定与交付面零改动：`tuner_workflow_eval.py` 及其 SKILL、brief 生成器（`golden_check` 仍由脊柱 PRELUDE 语义供给）、result/verify/launcher/spawn-collect 链均未触碰；agent.md 明确 `precision_pass` 改由算子全集精度＋回灌集成验证的证据填写、整网精度未测须披露。
- 本机（Windows、无完整 venv）仅完成纯逻辑面验证（路径解析、物化、脚本渲染、测试编译）；未运行全量 pytest 回归、未验证 deploy-eval-v2 CLI 实机安装与真实部署/评测。装机需在目标机安装 `ascend_llm_cli`（`deploy-eval-v2 --version` 核对 ≥0.1.0a7），真机首验判读＝kernel run 的 C/D/Q 走 deploy-eval-v2 事件流、交付件 schema 照旧通过。

## 2026-11-18 profiler agent 迁移验证

- E 相位整网 profiling 委托 profile-agent 原生子代理：`agent-sdk.yaml` 新增 `profile-agent` 角色（提示词＝其包内 AGENT.md、技能＝vllm-ascend-profiling-collect + operator-npu-analyzer、工具面 read_file/search/shell 按其声明），kernel 角色经 `subagents: [profile-agent]` 注册；`launcher.py` 的 SDK 构造 `max_depth` 0→1（max_depth=0 时配置里的 subagents 声明被 `_run` 深度门静默跳过——这是本次迁移的必要机器面改动；原生路径不消耗 max_calls）。
- `tuner:model-profiling-analysis` 移出 kernel 装载清单（提示词零残留，测试钉 NotIn）；`profiler:*` 通配收窄为 `profiler:op-mfu-profiler`（流程内仍点名，证据报告 MFU 面），整网分析栈随 E 相位归子代理。技能目录保留：脊柱 PRELUDE 采集执行器的操作方法文档仍指它，README 已注明归属。
- 子代理包级 references（collection_scenarios/data_guide/db_queries/msprof-analyze-cli）不随技能物化——agent.md E 相位钉了调起协议：kernel 用 `files('domain_agents.kernel')` 定位包根并给基准路径。
- 判定与交付面零改动：tuner_workflow_eval.py、brief/result 契约、spawn/collect 链未触碰；agent.md 保留全部 E 相位纪律（指纹匹配复用、暂留态标注、采集吞吐不当正式 perf、保留后重采）。
- 本机（Windows、无完整 venv）完成纯逻辑面验证：两角色经真解析器全链解析（技能选择、子代理绑定、描述非空、工具面）、根＋子代理技能并集物化、launcher 测试文件编译。未跑全量回归；真机首验判读＝kernel run 的 E 相位出现子代理调用与 profiling-task.json、报告/证据落工作区、后续 F–G 归因照常。

本机全局 libtmux pytest 插件与 pytest 版本不兼容，测试使用 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1；同时启用 PYTHONUTF8=1 和 PYTHONPATH=src;.。以上验证未调用真实模型、MCP 服务或 NPU。
