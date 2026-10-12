# Tuner 端到端调优

`Tuner` 是面向 Ascend NPU **整网性能问题闭环**的长程任务执行系统：对模型执行「采集 profiling 数据 → 定位热点算子 → 算子调优 → 回灌模型 → 再采集新的 profiling 数据 → 定位下一个热点算子 → …」的**多轮迭代优化**，以整网优化目标为牵引，每阶段产物落盘交接，直至累计整网收益达到预期指标（多轮累积口径，不要求单轮达标）或候选耗尽。

## Agent 定位

- 面向"模型级性能优化"的端到端编排：**起服务 → E2E Baseline → 整网 Profiling → 热点算子归因 → 算子调优（委托 Operator 主流程）→ 回灌 → 同口径复测对比 → 投射报告**
- 不是 Profiler / Operator 两个能力的并列入口，而是以整网目标为牵引的编排层：Profiler 侧分析瓶颈，Operator 侧按其真实调优主流程执行，Tuner 负责阶段推进、口径锁定、门禁判定与产物交接
- 只宣称实测收益：E2E 复测对比 ±5% 噪声带内不判优劣、≥3 轮取中位，精度回归一票否决；算子优化准入与回灌不受噪声带约束（预估收益 >0% 即优化，算子净收益 >0% 即回灌）

## 与其他 Agent 的关系

| 场景 | 选谁 |
|---|---|
| 已有 profiling 数据，只想定位瓶颈出报告 | `Profiler` |
| 已锁定某个算子，只想做该算子的调优 | `Operator` |
| 从模型整体性能出发，要"优化→合入→复测验证"完整闭环与整网收益 | `Tuner` |

## 已接入能力

- `vllm-operator-e2e-test`：vLLM-Ascend 服务拉起（e2e_config.yaml 解析 + 自动选卡）、AISBench E2E 基准（golden 精度底座法 / perf 稳态口径含 TTFT/TPOT/ITL / pressure 压力负载）、HTTP API profiler 定量窗口采集与离线解析、按算子来源回灌（Python 层 / Triton / AscendC / CANN 源码）、四级证据投射报告
- `run-aisbench-evaluation`（benchmark 类）：AISBench 环境/CLI 疑难排障参考（不承载验收基准执行）
- `ops-performance-tuning`：算子调优主流程（环境对齐 → 编译+进入精度门禁 → 不可变基线 → msOpProf → Bound → 机制选择 → 单变量迭代 → delta_report），H–L0 阶段严格遵循
- `cannbot-skills MCP`：算子优化能力第二来源——`cannbot_search` / `cannbot_read_skill` / `cannbot_read_file` 按需检索 cannbot ops 类目优化 skill（随 cannbot 仓库演进，以检索结果为准）；归因准入前与 Operator skills 做双来源能力映射，任一覆盖即可进入调优，命中 skill 在 H–L 迭代中作为机制/策略来源
- `operator-performance-suite-generator` / `operator-accuracy-suite-generator`：补充工具（多 shape 性能地图 / 组合精度套含异常位型）
- Profiler 侧全部 skills：瓶颈分类、通信/调度/计算分析、集群快慢卡等

## 核心能力

- 无现成 profiling 数据且环境具备时，自主完成：解析环境自动选卡 → 拉起 vLLM 服务 → AISBench golden/perf 双基线 → 定量窗口采集与逐 rank 离线解析
- 热点算子归因与准入：**优化能力映射（Operator skills + cannbot MCP 双来源，任一覆盖即准入）**，按优先级逐个定位源码（区分来源仓 vllm/vllm-ascend/CANN 与后端 DSL）、提取实际调用 shape/dtype 交接、无源码或双来源均不覆盖的候选自动跳过不阻塞
- 算子端到端调优编排：三道精度门禁（进入/每轮/结论）、单变量迭代（负优化回滚、正向收益保留累积）、优化到极限后净收益 >0% 即回灌
- 回灌与整网复验：按来源选择回灌路径（含重编译）、同口径 ≥3 轮中位对比、golden 底座法精度判定
- 交付：四级证据投射报告（算子级 / 单算子精度 / E2E 精度 / E2E 性能）

## 适用场景

- 想让某个模型在 vLLM-Ascend 服务下跑得更快，且希望"改算子 → 合入 → 复测"全程闭环验证
- 想知道当前模型的真实瓶颈是算子、通信还是调度，并拿到可执行的优化排序
- 算子已由 Operator 调优完，需要回灌真实服务做端到端精度+性能验证
- 只想分析不想改：明确说"只做整网分析"即可，Tuner 会说明未进入算子优化

## 推荐使用方式

```bash
# 交互模式（推荐首次使用）：纯对话即可，缺失信息 agent 会逐项询问
msagent --agent Tuner
# 输入示例：帮我对Qwen3.5-35B-A3B做端到端优化，模型路径 /root/project/models/...

# one-shot 无人值守长任务
setsid nohup msagent -a Tuner -am aggressive --trace-jsonl trace.jsonl \
  --working-dir /data1/workdir "任务描述..." > run.log 2>&1 < /dev/null &
```

- 可选在**工作目录**放置 `e2e_config.yaml`（模板见 `skills/tuner/vllm-operator-e2e-test/assets/`，仅 `model_path` 必填，`npu_devices: auto` 自动选空闲卡，`aisbench` 段配置 AISBench 环境与基准口径），省去多轮问答并支撑断点续跑；不放置则纯对话补全
- 服务级基准使用 AISBench（需 Python 3.10–3.12 独立环境，`aisbench.env_cmd` 提供激活命令；未安装时 agent 出示指引、经授权后安装）
- 会话中断（如 LLM 网关故障）后：新会话告知工作目录现状即可凭磁盘产物续跑，无需重来
- 产物目录（自动创建于工作目录）：`e2e_perf/`、`e2e_accuracy/`、`aisbench_out/`、`model_profiler/`、`tuning_artifacts/`、`e2e_artifacts/`（完整闭环含 profiling 数据约 30–50 GB，工作目录请放大盘）

## 需要准备的信息

| 信息 | 必需性 | 缺省行为 |
|---|---|---|
| 模型路径 | 必需 | 无则询问 |
| NPU 卡号 / 端口 | 可选 | auto 自动选空闲卡 / 默认 8000 |
| 整网 profiling 数据路径 | 可选 | 无数据且环境具备时自采（会确认成本） |
| vllm / vllm-ascend / CANN 源码仓路径 | 按需 | 算子源码在外部仓时索取；未提供则该候选只出建议不修改 |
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

- 瓶颈属纯策略层通信（并行策略/通信域配置）、调度/Host 类（双优化能力来源均不覆盖）时 Tuner 不强行优化，转出方向建议——这类问题请结合 Profiler 的 `ascend-schedule-analysis` / `ascend-communication-analysis` 专项处理；通信类可算子级部分（集合通信+计算融合、卡间流水）与搬运类浪费（冗余转置/拷贝）属算子优化范畴，走能力映射正常进入调优
- CANN 内置算子（如 GroupedMatmul）需配套 CANN/cann-ops 源码仓方可准入（最重回灌路径，含编译安装）：用户未提供时可经确认自动克隆与 CANN 版本配套的 ops-* 分支（见 `ascend-op-rebuild` skill），仍不可得则跳过该候选
- 对 vllm-ascend 工程的源码修改均先回显 diff 并经用户确认（one-shot 预授权场景落盘 `redeploy.log`），可随时 `git checkout` 回滚基线
- 建议在 tmux/screen 中运行长任务；全程 2–4 小时（profiling 离线解析与权重加载为物理耗时大头）
