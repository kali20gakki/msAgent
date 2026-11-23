# Kernel / Tuner 能力对照审计

> 本文为历史审计，以下迁移记录和能力限制不作为当前操作指南。当前 Kernel 使用共享多目标模型生命周期与 AISBench 技能，画像由 profile-agent 承担；编排层不采集或解析画像。当前能力及限制见 [完整流程](workflow.md)、[多机模型部署](model_deployment.md) 和 [多机算子执行](multi_node.md)。

审计日期：2026-11-18。参照同级 `msagent` 的 `resources/configs/default/prompts/agents/Tuner.md`、`agents/Tuner.yml` 及其实际加载的 skills；目标为本项目 Kernel 的提示词、SDK 配置、插件资源、任务书装配、launcher、spawn/collect 与结果路由。本文可使用对照背景，运行提示词和操作技能不依赖这些背景。

> **2026-11-18 工具链迁移附注**：本审计落表后，kernel 租期内的模型部署/整网性能已从 `vllm-model-service`/`aisbench-model-benchmark` 迁往 aisbench 包的 `ascend-llm-deployment`/`ascend-llm-eval`/`ascend-llm-release`（deploy-eval-v2 CLI），并删除整网精度验证环节（评测工具不提供精度测试）；随后 E 相位整网 profiling 采集分析亦从 `model-profiling-analysis` 委托给 profile-agent 原生子代理（统一 profiling-task.json 契约）。下表中涉及这两个旧技能、模型 golden 与 model-profiling-analysis 的行是迁移前的审计记录；脊柱 PRELUDE 量具链仍使用旧技能（采集操作方法文档仍指 model-profiling-analysis），kernel 角色不再装载它们。判定（tuner_workflow_eval.py）与交付协议不受迁移影响。

> **2026-11-22 子代理化附注**：aisbench 包更新为解耦五技能（router/plan/deployment/eval/release）后，kernel 改以 aisbench-agent 原生子代理接入（不再直接装载阶段技能），部署/整网性能/释放全部委托子代理；新版 eval 支持 GPQA-Diamond 精度，整网精度恢复为每次 Q 复验的硬门禁。deploy-eval-v2 的 perf 口径与脊柱不同，workflow-evaluate 改以 D 段自测锚 `workflow/baseline/anchor.json` 作 original；超范围拓扑的部署回落 vllm-model-service。

> **2026-11-23 范围收缩附注**：deploy-eval-v2 的部署/释放链路在借用容器内实测存在缺陷（容器 machine-id、npu-smi 依赖、物理/逻辑卡号映射、cancel 事件 schema 等，见 [upstream-issues-deploy-eval-v2.md](upstream-issues-deploy-eval-v2.md)），kernel 租期内部署/释放回到 vllm-model-service，aisbench-agent 只派 `eval_only` 测量整网性能与 GPQA-Diamond 精度（技能收缩为 router/plan/eval）；GPQA 读数另加截断统计门（`kernel.accuracy_max_truncated_pct`，缺省 5%）。

## 结论与证据强度

整改前存在实质遗漏，不能认为已完整对标。已修复本次确认的流程、资源和任务书缺口；模型主循环与操作能力现在有明确入口及可执行判定器。但**运行时支撑仍不完全等价，尚未完成真实模型/NPU 全链路验证**。提示词规定完整流程，不等于 Python 逐阶段强制执行，更不等于整网效果已经验证。

profiler 技能属于其他模块提供的能力，本次仅按现有装载内容消费，不增删或修改其资源。缺失能力列为依赖模块的差异，不以复制、重命名技能的方式补齐。Operator、accuracy、benchmark 按角色配置的实际消费范围核对。

## 流程与细节对照

目标代码路径均相对 `src/`，技能根为 `domain_agents/common/skills/`，Operator 根为 `domain_agents/kernel/skills/operator/`。

| 原能力/细节 | 当前落点与核对结果 | 修复或限制 |
|---|---|---|
| 模型目标牵引、多热点循环，默认全流程，明确请求才限缩 | kernel/agent.md A–Z | 模型和算子两层循环；continue 必须在当前调用内重新画像，不以算子收敛代替模型完成 |
| 配置、NPU/软件栈、AISBench 依赖预检 | tuner/vllm-model-service；tuner/aisbench-model-benchmark | 使用冻结 launch 与授权卡/端口；独立模式保留 resolver，不重跑 auto 覆盖租约 |
| 模型拉起、就绪、完整启动参数、真实推理 | vllm-model-service | 留 argv/env、PID/PGID、载体及请求证据；服务活着不能证明改动生效 |
| baseline golden 自身底座，多轮候选对比 | aisbench-model-benchmark | 三轮 baseline、至少两轮 candidate、原始 predictions、配对/空输出审计与语义抽查；补充 64 条覆盖建议 |
| loss 替代精度 | aisbench-model-benchmark | 仅支持明确提供且实际可执行的 harness；足够序列、容差、mask/token 对齐；不把普通 vLLM API 假称 loss API |
| golden 并发冻结 | gen_aisbench_cmd.py | 修复模板硬编码 batch_size=1 而忽略显式参数；默认仍为 1，显式值双侧保持 |
| 模型 perf、稳态、多轮中位数、噪声 | aisbench-model-benchmark | 三轮有效样本、stable_stage 成功率/有效数/max E2EL 诊断、原始件与同窗对照；明确 output tokens/s 与 requests/s 不可混用 |
| profiling 预热、供载和定量窗口 | tuner/model-profiling-analysis | start/stop_profile 位于真实持续负载内，finally 停采/停负载，记录实际窗口；不以固定等待等同稳态 |
| 逐 rank 离线解析与完整性 | model-profiling-analysis + profiler validation | 服务 daemon 之外解析；校验空表、关键列、rank、时间、截断与错误；timeline_only 如实标记，不能补造 shape |
| 全局计算/通信/搬运/Host、单卡与集群路由 | model-profiling-analysis + profiler:* | 补齐先数据校验、多 rank 全局/快慢卡后下钻；COMMUNICATION 与 op_statistic 交叉核验，区分重叠与墙钟 |
| 场景化阶段/forward 边界拆解、稳态与跨 run 比较 | 由 profiler 模块提供 | 当前缺少对应技能时如实报告能力缺口；本次不迁入或修改 profiler 技能 |
| 热点候选完整清单、真实 shape/dtype/stride/频次 | tuner/hotspot-op-attribution | 补齐 stream、均值/最大耗时和逐 rank 分布；保留被跳过候选及原因，不只保留 Top1 |
| 算子技能/cannbot 发现与能力映射 | hotspot-op-attribution、机制技能、cannbot MCP | 不预排除通信融合/搬运；缺 cannbot 标 unknown，不能假称检索已完成 |
| 七类源码、wrapper/注册/dispatch/加载链、选中后获取源码 | hotspot-op-attribution、ascend-op-rebuild | 不为整个池批量下载；已有授权直接执行，缺源码且无法替代时明确缺口 |
| 源码/模型/量具读取权限可达 | tuner/domains/kernel_slot.py、brief.py | **缺口已修复**：配置中的 vllm/vllm-ascend、模型/tokenizer、数据集加入只读范围；未配置其他依赖根仍需调用方明确提供 |
| 复用最新画像 | kernel_slot.py | **修复字典序错误**：round-10 不再被 round-9 覆盖；忽略不合法轮目录 |
| 进入/每轮/结论精度门禁 | ops-performance-tuning、两个 suite-generator、compare-result-analyzer | 完整独立参考与真实高频/边界 case；精度失败不运行本候选 perf |
| device/simulator、application/config/export | msot-msopprof-operator-profiler | 补齐主流程路由：上板优先、仿真仅分析；核本机 help/SoC、配套文档，仿真时间不冒充上板收益 |
| 不可变 baseline、msOpProf、Bound/反证、单机制迭代 | ops-performance-tuning + mechanisms | 完整 Step 0–8；真实指标与证据，缺采集不虚构 Bound |
| 小正收益保留、负优化回到 op_best | ops-performance-tuning、Kernel 支持库 | **修复提示词冲突**：去掉“噪声内一律回滚”；点估计小正值可留补丁验证组合，不宣称稳定改善 |
| 内存/竞态/同步/调试 | mssanitizer、msdebug、mstx-report-soft-sync | 五个原 Operator 技能全部在配置中；命令与 NPU 效果未实机验证 |
| 停模型释放显存，再做长时间算子调优 | agent.md H–L | **补回遗漏步骤**：证据抓取后停本次模型/负载，确认释放，O/Q 前按快照重启 |
| Python/Triton/AscendC 回灌、编译、JIT/动态库加载验证 | vllm-operator-e2e-test、ascend-op-rebuild | 隔离副本、独立 cache、新进程、实际载体 hash/maps、集成 wrapper 对齐；最终包含全部累计修改 |
| Q 模型精度、perf、增量与累计双锚 | agent.md D/Q、benchmark、report | original/model_best/candidate 与 op_best 分离；相邻轮增量与累计相乘关系用实测比值，不相加百分比 |
| 每轮 Q 后程序化保留/回退/停止 | tuner/tuner-workflow-controller | **此前缺失**：tuner-workflow-controller/scripts/tuner_workflow_eval.py 的 brief/history 路径不依赖编排包；按历史回放 best、精度/稳定性/可比性/加载、SLO、噪声、冻结 judge、预算与显式轮帽；失败精度无需填性能 |
| 候选耗尽、无进展、显式轮帽、预算、累计目标 | tuner-workflow-controller + agent.md R | 正向噪声内候选暂留但不晋升 best；终止恢复已验证 best；未明确声明次数不偷偷补默认限制 |
| 重入恢复与历史产物 | coordinator → kernel_slot → brief | **此前未接线**：按调用历史传前槽位 result/提案、同 Kernel 私有索引及其工作区；仅读，不原地续写上次工作区；载体/版本/口径须重新核对 |
| 四级证据与五部分终报 | tuning-evidence-report、agent.md Z | 补齐 final_report.md、stop_reason/based_on_round、排除候选/模式/限制；projection 渲染器旧默认阈值不作决策 |
| MCP 实际工具名与知识载荷 | agent-sdk.yaml、tuner/model-profiling-analysis、cannbot_mcp.py | 在 Kernel 消费侧适配真实工具 schema/插件路径，不修改 profiler 提供方技能；cannbot 缺库明确报错、长参考支持分页，修复前缀同名目录越界 |

## 明确存在的运行时差异

以下不能靠修改 agent.md 声称已经补齐，也不应通过恢复旧底座来掩盖。

1. **外部知识与探索执行**：原配置包含 Tavily MCP、explorer/general-purpose。当前默认仅 msprof/cannbot、文件/shell，无 Tavily 服务、无子角色；launcher 也使用 max_depth=0。GitHub raw 与本地资料可用，但不等价于联网搜索和独立探索子角色。后续需明确所用服务、凭据、工具 schema、预算及集成验证，不能仅加不存在的工具名。
2. **长会话可靠性**：原有 SQLite checkpoint、0.8 自动压缩、模型/工具各五次重试。SDK 层有 resume 能力，Kernel launcher 未传 resume；私有工作账恢复已接线，但不等价于会话 checkpoint。新 adapter 未显式复刻该重试/压缩配置。需基于 SDK 实际支持做断线、超长会话与进程中断恢复验证；有副作用的工具不能一概盲重试。
3. **外层独立 E2E 裁决未接**：Kernel 自测是 claim；当前外层做 spawn/collect、契约/镜像/清场/审查及路由，没有独立模型 E2E 复测窗。不能把 result completed 或 claimed_summary 当正式 KEEP，也不能以外层会测为由省略角色内复验。
4. **跨域后的有效态装配**：恢复证据已可达，但 `baseline_reference.metrics` 和 launch 仍从 baseline/resolved 构造，code_edits 未自动从跨域正式采用账恢复。若后续 serving/quant/hyperparam 域实际改变模型、启动参数或部署载体，重入 Kernel 必须重建当前态和可比基线；不能直接复用首轮 baseline 或旧画像。完整跨域采用态与模型身份/负载口径的单源装配仍需与未来域接入一起完成。
5. **多机运行**：原提示词能分析多卡/集群数据，不代表任一底座已提供完备多机调度。新 Kernel 可离线分析逐 rank/集群数据，但当前 brief 生成与支持 harness 为单机；不具备多节点分发、服务管理及清场实现，不能承诺真实多机在线闭环。
6. **依赖与知识库不随配置自动出现**：msprof-mcp、msprof-analyze、NPU/CANN/vLLM/AISBench、模型/真实数据与 cannbot 知识载荷仍依赖部署环境。cannbot Python 服务器随包提供，知识库目录未包含在源码构建输入中；必须设置 CANNBOT_SKILLS_DIR，执行 list/search/read 验明有效载荷。此轮只改明示报错与读取能力，没有联网下载或安装。

## 有意保留的契约差异

- 原始判定器默认吞吐目标 5%、10 轮、连续 3 轮增量不超过 2%；当前按冻结 brief.judge、预算及显式限制执行，不把旧脚本默认值当用户声明。原正向小收益可继续累计的能力保留，但正式 best 需超过噪声；这是证据语义收紧，不能宣称默认行为逐字相同。
- 不自动更换未授权卡、改共享安装、删除共享 JIT cache 或仅保留最近两轮原始 profiling。使用隔离部署/缓存与明确资源范围；额外安装或清理按任务授权执行。
- 单算子支持库的 stop_condition_eval 与模型外层 tuner-workflow-controller 职责不同。支持库当前算子连续无收益阈值为 2，不等于模型三轮规则；模型轮数、SDK turns、外层槽位调用数也是三种不同计数。
- 禁改项/逐 shape 验证/任意额外约束仍需角色留证，模型判定脚本仅能核其声明支持的目标与约束；它不读取原始测量来独立证明 gate 布尔值可信。

## 验证与未测项

测试覆盖任务书真实入口接线、第 9/10 轮画像、源码权限、历史私有账、SDK 插件整目录物化、golden/perf/pressure 配置生成、模型判定分支与异常、cannbot 空载荷/分页/路径边界。新增与重写操作技能通过 quick_validate。

此前回归结果保留为对应时点的记录，不代表撤回 profiler 改动后的当前验收。资源清单及新增 profiler 技能的专用测试随本次回退删除；当前验证覆盖 Kernel 配置解析、插件资源物化及模型停止判定。缺失的真实模型/NPU 验证仍需单独完成。

本次没有请求模型服务、连接真实 MCP、安装软件或占用 NPU。真实验收仍需在配套环境完成至少一次“基线 → 画像 → 两个热点先后优化 → 编译/加载 → Q 复验 → 保留/失败回退 → 重新画像 → 最终恢复/交付”，并注入服务故障、精度失败、预算到期、会话中断及重入场景。CPU 通过不能证明这些在线行为已经成功。

## 模型终止判定入口补正

Kernel 显式装载 tuner-workflow-controller；模型判定代码统一在 scripts/tuner_workflow_eval.py。agent.md R 明确给出调用命令及 action/directive 路由，continue 不得自行交正常结束，stop 才进入恢复/清场/交付。移除另设的模型判定技能入口及“根据情况自行判断收敛”的描述。无 Q 测量时、候选耗尽和测量间预算不足也通过 --checkpoint 交同一脚本决定，不用假测量填历史。正常停止与硬超时/用户中断/执行故障明确分开。

脚本 --brief/--history 路径可在插件独立执行；--root 参数兼容已有产物消费者，隔离到 legacy_artifact_eval.py 的延迟导入，不进入 Kernel 执行指引。

## Profiler 模块边界修正

按模块归属撤回本次对 profiler 目录的全部改动：两个已有 SKILL.md 恢复，新加的分析技能及 21 个资源移除。Kernel 只消费 profiler 模块现有技能，工具适配说明放在 Kernel/Tuner 消费侧。资源对照 JSON 及其引用已删除。
