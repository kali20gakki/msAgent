# Tuner 端到端调优

`Tuner` 是面向 Ascend NPU **整网性能问题闭环**的长程调优系统：对模型执行「采集 profiling 数据 → 定位热点算子 → 算子调优 → 回灌模型 → 再采集新的 profiling 数据 → 定位下一个热点算子 → …」的**多轮迭代优化**，以整网优化目标为牵引，每阶段产物落盘交接，直至累计整网收益达到预期指标（多轮累积口径，不要求单轮达标）或候选耗尽。

系统分三层，各司其职：

| 层 | 承担 |
|---|---|
| **`msagent tuner` 控制面（Python 脊柱）** | 流程推进与全部确定性步骤：环境预检、服务拉起、基线测量、整网采集、同口径复验、收益裁决、回退与停止判定（可中断恢复、每步可审计、判定可重放） |
| **角色会话（analyst / operator / critic，claude 底座）** | 三类需要判断的事：热点归因（ATTRIBUTION）、算子调优与回灌（OPERATOR_TUNING / REDEPLOY）、合入门禁（CRITIC_GATE），由控制面在对应阶段调起 claude 会话（角色配置三件套由 `session_config` 单点拼装），经脊柱 MCP server 按角色过滤拿工具 |
| **领域 skills / MCP** | 挂在各角色会话上（analyst←profiler skills+msprof-mcp；operator←operator skills+cannbot-skills），人面不碰 |

人面入口是**监控壳 `/tuner`**（编排器起跑时自动物化进 run 目录 `.claude/skills/`，在与 run 同机的 Claude 会话里以 `/tuner [任务说明]` 调起）与 `msagent tuner` CLI：起跑、状态查询、审批转达、收工报告——只监控不控制，控制流 100% 在脊柱 Python，LLM 不进控制链路。旧 Tuner 前台 agent（`msagent --agent Tuner` 与 `tuner_run` / `tuner_status` / `tuner_approve` 三工具）已退役，人面职能并入监控壳。

## 定位

- **人面＝监控壳 `/tuner`＋脊柱 CLI**：起 run（detached 子进程，立即返回）、查状态、审批转达、收工报告。不代行角色会话内的工作、不改控制态、不动工作树——超出四职能的要求（改配置、动产物、装机）一律呈报
- **流程推进由控制面负责，判断交给角色**：控制面推进到归因、算子调优、回灌三个阶段的入口即停泊交接，角色把结论写成约定产物后 `tuner resume` 续跑，产物字段不合规时 `resume` 直接列出问题字段
- 不是 Profiler / Operator 两个能力的并列入口，而是以整网目标为牵引的编排：口径锁定、门禁判定与产物交接由控制面强制
- 只宣称实测收益：E2E 复测对比 ±5% 噪声带内不判优劣、≥3 轮取中位，精度回归一票否决；算子优化准入与回灌不受噪声带约束（预估收益 >0% 即优化，算子净收益 >0% 即回灌）

## 与其他 Agent 的关系

| 场景 | 选谁 |
|---|---|
| 已有 profiling 数据，只想定位瓶颈出报告 | `Profiler` |
| 已锁定某个算子，只想做该算子的调优 | `Operator` |
| 从模型整体性能出发，要"优化→合入→复测验证"完整闭环与整网收益 | `Tuner` |

analyst / operator / critic 是循环内角色，由控制面在 run 中按阶段调起 claude 会话，不作为用户发起任务的入口。

## 已接入能力

- `vllm-operator-e2e-test`：vLLM-Ascend 服务拉起（e2e_config.yaml 解析 + 自动选卡）、AISBench E2E 基准（golden 精度底座法 / perf 稳态口径含 TTFT/TPOT/ITL / pressure 压力负载）、HTTP API profiler 定量窗口采集与离线解析、按算子来源回灌（Python 层 / Triton / AscendC / CANN 源码）、四级证据投射报告——执行链由控制面 executor 调用，方法论与 references 由 operator 会话读取
- `ops-performance-tuning`（operator）：算子调优主流程（环境对齐 → 编译+进入精度门禁 → 不可变基线 → msOpProf → Bound → 机制选择 → 单变量迭代 → delta_report），H–L0 阶段严格遵循
- `cannbot-skills MCP`（operator / analyst）：算子优化能力第二来源——`cannbot_search` / `cannbot_read_skill` / `cannbot_read_file` 按需检索 cannbot ops 类目优化 skill（随 cannbot 仓库演进，以检索结果为准）；归因准入前与 Operator skills 做双来源能力映射，任一覆盖即可进入调优
- `hotspot-op-attribution`（analyst）：热点归因与调优准入的微流程
- `operator-performance-suite-generator` / `operator-accuracy-suite-generator`（operator）：补充工具（多 shape 性能地图 / 组合精度套含异常位型）
- Profiler 侧全部 skills（analyst）：瓶颈分类、通信/调度/计算分析、集群快慢卡等
- `run-aisbench-evaluation`（benchmark 类）：AISBench 环境/CLI 疑难排障参考，不挂在任何角色上（验收基准执行归控制面），排障时人工查阅

## 核心能力

- 无现成 profiling 数据且环境具备时，闭环自主完成：解析环境自动选卡 → 拉起 vLLM 服务 → AISBench golden/perf 双基线 → 定量窗口采集与逐 rank 离线解析
- 热点算子归因与准入：**优化能力映射（Operator skills + cannbot MCP 双来源，任一覆盖即准入）**，按优先级逐个定位源码（区分来源仓 vllm/vllm-ascend/CANN 与后端 DSL）、提取实际调用 shape/dtype 交接、无源码或双来源均不覆盖的候选自动跳过不阻塞
- 算子端到端调优：三道精度门禁（进入/每轮/结论）、单变量迭代（负优化回滚、正向收益保留累积）、优化到极限后净收益 >0% 即回灌
- 回灌与整网复验：按来源选择回灌路径（含重编译）、同口径 ≥3 轮中位对比、golden 底座法精度判定
- 交付：四级证据投射报告（算子级 / 单算子精度 / E2E 精度 / E2E 性能）

## 适用场景

- 想让某个模型在 vLLM-Ascend 服务下跑得更快，且希望"改算子 → 合入 → 复测"全程闭环验证
- 想知道当前模型的真实瓶颈是算子、通信还是调度，并拿到可执行的优化排序
- 算子已由 Operator 调优完，需要回灌真实服务做端到端精度+性能验证
- 只想分析不想改：明确说"只做整网分析"即可，闭环走 analysis_only 模式，交付时说明未进入算子优化

## 推荐使用方式

### 一、控制面驱动（推荐）

```bash
# 工作目录放好 e2e_config.yaml（模板见 skills/tuner/vllm-operator-e2e-test/assets/，仅 model_path 必填）
msagent tuner run --model Qwen3.5-35B-A3B --config e2e_config.yaml --goal 5

msagent tuner status <run 目录>            # 当前阶段、阶段历史、任务统计、失败项
msagent tuner events <run 目录> --follow   # 尾随事件流实时看进展（Ctrl-C 退出；--type/--since 过滤）
msagent tuner report <run 目录>            # 看人读报告：终报优先，否则最新一轮投射报告
msagent tuner pause <run 目录>             # 协作式停泊：当前 tick 完成后暂停（resume 续跑）
msagent tuner stop <run 目录>              # 硬停机闸：立即终止 run 进程（善后归 resume 校准）
msagent tuner resume <run 目录>            # 中断恢复；交接阶段完成后续跑；停泊后续跑
msagent tuner resume <run 目录> --unblock  # 已排除阻塞原因后解除阻塞态
msagent tuner replay <run 目录>            # 用历史判定输入重算迁移
msagent tuner approve <run 目录> <审批id> approved  # 答待决审批（denied 同式；清单见 status）
```

`pause` 与 `stop` 的分工：`pause` 在 tick 边界优雅生效（tick 可为分钟到小时级——基线、采集、agent 调起都在 tick 内，等的是**当前 tick 完成**），停泊即 `resume` 续跑；等不及（或进程已失控）用 `stop` 立即终止——被截断的任务、超时租约、孤儿服务由下次 `resume` 的校准环节回收。

首次试跑建议先加 `--dry-run`：只打印当前阶段将派发的首步及其参数，不触碰服务与卡。

控制面跑到归因、算子调优、回灌三个阶段的入口会停泊交接：

- **自动**：起 run / resume 时带 `--auto-agent`，控制面直接调起对应角色的 claude 会话（无人值守口径，`--agent-approval` 控制图内审批策略）
- **人工**：缺省停泊待人——`msagent tuner handoff-prompt <run 目录>` 打印当前阶段的交接提示词与产物路径，把结论写成约定产物后 `tuner resume` 续跑；产物字段不合规时 `resume` 会直接列出是哪几个字段的问题

运维要点：

- 可选在**工作目录**放置 `e2e_config.yaml`（`npu_devices: auto` 自动选空闲卡，`aisbench` 段配置 AISBench 环境与基准口径），省去多轮问答并支撑断点续跑
- 服务级基准使用 AISBench（需 Python 3.10–3.12 独立环境，`aisbench.env_cmd` 提供激活命令；未安装时控制面出示指引、经授权后安装）。该环境的 `pyarrow` 须钉在 `17.0.0`——26 版要求 NumPy ≥ 2.0，与锁定的 1.26.4 冲突
- AISBench 所在解释器**由控制面自动探测**（优先 `ais_bench` 可执行文件的同目录解释器），探测过程记在 `baseline/preflight_report.json` 的 `aisbench_probed`。自动探测选错时在 `e2e_config.yaml` 的 `aisbench.python` 里显式指定，**不要靠调整 PATH 来影响它**
- 会话中断（如 LLM 网关故障）后：`msagent tuner status <run 目录>` 即恢复上下文，`resume` 从中断处继续，无需重做基线
- 产物目录（自动创建于工作目录）：`tuner-<模型名>-<时间戳>/`，内含 `state/`、`events/`、`baseline/`、`round-N/`（完整闭环含 profiling 数据约 30–50 GB，工作目录请放大盘）
- `state/coordinator.db` 以 WAL 模式打开，故 `status` / `handoff-prompt` 等只读命令**可以在 run 执行期间敲**，不会被挡住。run 执行期间 `state/` 下会多出 `coordinator.db-wal` 与 `-shm`，进程正常退出时 sqlite 会 checkpoint 并删除它们；**若在没有 run 在跑时仍看到这两个文件，说明上一次是异常退出**（被 kill 或崩溃），那本身是个有用的信号

### 二、监控壳 `/tuner`（run 同机的 Claude 会话）

编排器起跑 / resume 时自动把 `tuner` skill 物化进 run 目录的 `.claude/skills/`，与 run 同机（或可 ssh 到 run 机）的 Claude 会话即可以 `/tuner [任务说明]` 调起。四职能：

- **起跑**：`msagent tuner code-id` 核对装机面后，把任务说明翻译成 `msagent tuner run ... --auto-agent` 的 detached 起跑命令（ssh/容器两形态，进程活得过 ssh 会话退出），呈人面确认后执行
- **状态查询**：`status` / `events --since` 游标续看 / SQLite 直读 `state/coordinator.db` 取证；停泊形态（blocked / paused / budget_exhausted）判读并呈报
- **审批转达**：`status` 出现待决审批时取详情**原样呈给人面**，人给出决定后经 `msagent tuner approve <run 目录> <审批id> approved|denied` 回填——只转达不代决
- **收工报告**：`report` 终报优先，呈报终态、增益结论与退役清理指路

红线：不进控制路径、报文不信盘上取证、mid-run 勿装机、装→验→起三步分开。

## 需要准备的信息

| 信息 | 必需性 | 缺省行为 |
|---|---|---|
| 模型路径 | 必需 | 无则询问 |
| NPU 卡号 / 端口 | 可选 | auto 自动选空闲卡 / 默认 8000 |
| 整网 profiling 数据路径 | 可选 | 无数据且环境具备时自采（会确认成本） |
| vllm / vllm-ascend / CANN 源码仓路径 | 按需 | vllm-ascend 仓在 `e2e_config.yaml` 的 `vllm_ascend_root` 配置；算子 kernel 真身在上游 vllm 仓时**另配 `vllm_root`**（控制面按哪棵树有改动选编辑落点，不配则只认 vllm-ascend 树）；CANN 候选未提供时可经审批自动克隆配套分支 |
| 期望指标（吞吐/TPOT 目标、TTFT 上限、时间预算） | 可选 | 默认"TTFT 硬门 20 ms + 吞吐/TPOT 任一超噪声带提升且精度不回归"，报告中声明口径 |

## 终止条件

- **Z 达标交付**：TTFT 有效性硬门（两侧 mean TTFT ≤ 20 ms）+ **生效态累计**吞吐中位提升 > 5%（噪声带外，多轮迭代累积口径，不要求单轮达标），且精度无可归因回归且服务稳定
- **E 继续迭代**：有提升但未达期望指标 → 重采 profiling 进入下一候选（不回滚）
- **Y 正常终止**：候选耗尽 / 收益不足 / 阻塞（无源码、环境不可用）/ 预算耗尽；负结果完整交付
- **N 提前分流**：瓶颈属纯策略层通信（并行策略/通信域配置）/调度/Host 等非算子级问题 → 输出方向性建议后结束

## 典型效果展示

| 场景 | 示例提示词 | 实测效果 |
|---|---|---|
| 端到端闭环优化（正结果） | `按 e2e_config.yaml 执行算子调优闭环，从热点分析继续到投射报告交付` | Qwen3.5-35B-A3B（TP2@910B3）：定位 GDN conv 权重逐 step 冗余转置 → 单变量缓存化（算子级 2.24×，bitwise 精度一致）→ 回灌复测 3v3 轮吞吐中位 **+7.3%**（隔日复测 +6.0%，15 轮合并 p=0.004），TTFT −15.8%，目标 kernel 在真实服务中 86,730 次 → 0 次 |
| AscendC 算子调优（诚实负结果） | `帮我对XX模型进行端到端优化，模型路径...`（纯对话） | 同模型：自建环境配置 → 定位 RecurrentGatedDeltaRule（AscendC，占 decode 6.2%）→ 两轮机制调优（UB 预载 / 软件流水预取，精度 6/6 全过）均 +0.35%/+0.67% 落噪声带 → 按停止准则回滚并恢复校验，证据化归因（关键路径为 VEC 依赖链而非加载延迟），输出 N 路径建议（Host 同步占 29.4%）后正常终止 |

## 注意事项

- 瓶颈属纯策略层通信（并行策略/通信域配置）、调度/Host 类（双优化能力来源均不覆盖）时不强行优化，转出方向建议——这类问题请结合 Profiler 的 `ascend-schedule-analysis` / `ascend-communication-analysis` 专项处理；通信类可算子级部分（集合通信+计算融合、卡间流水）与搬运类浪费（冗余转置/拷贝）属算子优化范畴，走能力映射正常进入调优
- CANN 内置算子（如 GroupedMatmul）需配套 CANN/cann-ops 源码仓方可准入（最重回灌路径，含编译安装）：用户未提供时可经审批自动克隆与 CANN 版本配套的 ops-* 分支（见 `ascend-op-rebuild` skill），仍不可得则跳过该候选
- 对 vllm-ascend 工程的源码修改均先回显 diff 并完整落盘 `round-N/redeploy.log`（含回退路径）后直接回灌，可随时按 `redeploy_result.json` 的 `rollback_path` 回滚
- 建议长任务跑在 detached（`/tuner` 起跑与 CLI 直起都是 detached 子进程，会话退出不中断）；全程 2–4 小时（profiling 离线解析与权重加载为物理耗时大头）
- 阻塞态需人工处置：先看 `msagent tuner status` 的失败任务与 `events/events.jsonl`，排除原因后再 `resume --unblock`——未排除原因就解除，同一问题会再撞一次
- 联调期间不要执行 `uv tool install --reinstall`：它会在运行中的 agent 脚下换掉虚拟环境。更新控制面须在 run 已结束之后
- 角色会话（`--auto-agent` 的自动调起或人工接管）要用 `msprof-mcp` / `cannbot-skills-mcp` 两个外部 MCP 服：起 run / 起角色会话的环境须把 uv tool 的 bin 目录前置进 PATH（`/root/.local/share/uv/tools/mindstudio-agent/bin`）——那两个 server 只装在那里；纯控制面运行不需要它们
