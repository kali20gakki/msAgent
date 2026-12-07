# 算子融合设计方案

本方案新增算子融合候选发现、可行性核查、收益评估及验证接线，接入现有 Kernel 调优流程。

## 1. 方案概览

算子融合是将多个操作合并执行，在保持计算结果、输出接口和状态更新正确的前提下，减少中间显存读写、kernel 启动开销或重复计算，从而提升性能。常见实现是将多个操作合成一个 kernel；GEMM＋AllReduce 等计算通信融合则通过专用接口组织分块计算和通信，内部可能执行多个设备任务。具体收益来源包括：

- **减少中间显存读写**：数据在片上直接交给后续操作，省掉中间写回和再次读取。
- **减少 kernel 启动开销**：多个操作合成一次执行，减少启动及相关调度开销。
- **重叠计算与访存**：利用不同执行资源，让数据搬运和计算尽量同时进行。
- **重叠计算与通信**：计算一块结果后开始通信，同时计算后续块，减少计算与通信串行等待。
- **消除重复工作**：共享输入读取或计算结果，避免重复搬运、重复计算。

分析和实施按以下顺序进行：**取得画像 → 发现候选 → 确认依赖与融合范围 → 设计计算和分块 → 评估收益和成本 → 实现与验证 → 保留或回退**。每个方案须说明具体省掉或重叠了什么，不能仅以 kernel 数减少作为收益结论。

### 1.1 已有融合方案指导

下表整理新增融合分析 skill 之前已有的指导，说明它们解决什么问题、放在哪里、如何进入 Kernel 流程。

文件路径从所属 skill 目录开始显示，链接指向仓库中的完整位置。

| 原有方案 | 指导内容 | 原指导文件 | Kernel 调用入口 |
| --- | --- | --- | --- |
| **小算子链融合** | 重排、复制、逐元素及轻量归约一次读入、片上计算、按最终布局写出；检查形状、片上预算和数值语义，再验证任务组成、整链和整网性能；不包含大 GEMM | [glue-waste-elimination/SKILL.md §3 机制 B](../../src/domain_agents/common/skills/tuner/glue-waste-elimination/SKILL.md) | 原配置已包含该 skill，角色指令要求搬运问题读取 |
| **Cube–Vector 融合** | 按生产者—消费者拆分矩阵计算与向量计算，分别验证，再设计片上数据传递、缓冲和同步流水 | [triton-pattern-cards/references/patterns-extended/cv-fusion.md](../../src/domain_agents/common/skills/tuner/triton-pattern-cards/references/patterns-extended/cv-fusion.md) | 所属 skill 已配置，Agent 在 Triton 调优时按数据流与瓶颈选卡 |
| **通信与计算融合** | 介绍 AllGather＋MatMul 等计算通信重叠方向；MC² 案例是二手背景资料，缺少原始 profiling 数据，不能直接作为收益依据 | [ops-performance-tuning/references/cases/ascendc/pr_ascendc_mc2_fusion.md](../../src/domain_agents/kernel/skills/operator/ops-performance-tuning/references/cases/ascendc/pr_ascendc_mc2_fusion.md) | 所属 skill 已配置，通过[案例路由](../../src/domain_agents/kernel/skills/operator/ops-performance-tuning/references/case-routing.md)按 DSL、数据流、SoC 和瓶颈选读 |
| **已有融合 API 替换** | 识别可替换为 torch_npu RMSNorm、SwiGLU、RoPE、Attention 等 API 的代码，保留 fallback，核对 dtype/layout，先验精度再测性能 | [ascend-fusion-op-replace/SKILL.md](../../src/domain_agents/common/skills/profiler/ascend-fusion-op-replace/SKILL.md) | 原 Kernel 默认配置未列出该独立 skill，不能认为常规流程会调用 |

原有接线位于 `src/domain_agents/kernel/` 下的 [agent-sdk.yaml](../../src/domain_agents/kernel/agent-sdk.yaml) 和 [agent.md](../../src/domain_agents/kernel/agent.md)。链接指向当前工作树。配置表示 skill 可用，具体参考文件由 Agent 按热点选择；是否实际调用或读取以运行日志为准。

### 1.2 本方案新增内容

本方案新增 `operator-fusion-analysis`，指导 Kernel Agent 从当前热点中选择融合范围，检查实现条件，并安排收益更大的方向优先实验。输入使用 profile-agent 提供的画像和目标模型的实际调用代码。

| 分析内容 | 具体怎么做 | 由谁完成 |
| --- | --- | --- |
| **发现候选** | 先追热点上下游，再检查已知融合模式，最后用时间线补充重复小操作链 | 脚本提供关键词和时间线线索，Agent 定位实际调用并选择候选 |
| **确认可行性** | 追踪每个中间张量的生产者和全部消费者，确认保留输出；设计归约、分块、同步和片上存储 | Agent 读取源码、接口和运行证据，按 skill 完成核查 |
| **评估收益** | 列清可省的读写、下发或计算，以及新增同步、重算和资源成本；据此安排实验顺序 | Agent 填写依据，`fusion_candidate.py` 计算支持的流量与时间项，未知项留待实测 |
| **交接实现** | 保存分析证据、评估结果和开发简报，登记候选后实现，验证正确性、单链和模型性能 | Kernel 沿用现有调优流程，参考第 1.1 节的实现指导 |

**可行性不清楚时，补依赖、数值或分块证据；可行但收益估不全时，做最小原型实测。** 估算用于实验排序，是否保留由同口径实测决定。

当前 Kernel 配置已包含该 skill，Agent 按角色指令调用；三路核查顺序与记录字段见第 3 节。各阶段产物见第 2.3 节。

接入集中在新增融合 skill、Kernel 角色配置与指令，以及实验登记校验。`glue-waste-elimination` 和 `hotspot-op-attribution` 保持上游原文；融合专属的路线核查、依赖证据与产物约定由新增 skill 负责。

## 2. 数据与热点工作账

### 2.1 取得并核对 profiling

**Kernel 委托 profile-agent 提供 profiling，融合 skill 消费这些数据。** 采集、复用和源码定位的关系如下：

```text
Kernel
  │
  ├─ ① 写 profiling-task.json，委托 profile-agent
  │     指定目标、负载、分析要求和输出目录
  │
profile-agent
  │
  ├─ ② 取得 profiling 数据
  │     ├─ collect：采集当前模型
  │     │    预检服务 → start_profile → 推理负载 → stop_profile
  │     │    服务地址取 service.json，负载取冻结 brief
  │     │    底层由 torch_npu.profiler / CANN 采集
  │     └─ existing：读取任务指定的已有画像
  │
  ├─ ③ 解析、检查，返回报告和原始数据路径
  │     report.md、证据清单、逐 rank 数据位置
  │
Kernel
  │
  ├─ ④ 核对版本、负载、窗口、rank 覆盖和完整性
  │     └─ 不满足 → 列明缺口，安排补采或补解析
  │
  └─ ⑤ 交给热点归因与候选发现
        读取实际数据，按第 3 节定位源码与操作范围
```

任务文件位于本轮 `evidence/workflow/round-N/profiling/profiling-task.json`；原始数据位置以采集报告为准。任务格式见 [profile-agent 协议](../../src/domain_agents/profile-agent/AGENT.md)，示例见 [collect](../../src/domain_agents/profile-agent/examples/profiling-task.collect.example.json) 和 [existing](../../src/domain_agents/profile-agent/examples/profiling-task.analyze.example.json)。

融合分析按问题读取实际存在的产物：

| 文件 | 用途 |
| --- | --- |
| op_statistic.csv | 按累计耗时、调用次数选热点，不单独判断 bound |
| kernel_details.csv、operator_details.csv、shape 分析产物 | 查具体 kernel、调用及输入形状；名称以实际导出文件为准 |
| trace_view.json、profiler DB | 关联 CPU 调用与设备 kernel，核对 rank/stream、下发及同步等待 |
| 硬件指标产物 | 查看实际带宽和计算吞吐；没有相应指标时不能从耗时表推导利用率 |

不同分支和形状分别分析，缺失信息写待确认。代码变更后重新采集，或仅复用实现指纹匹配的画像。

### 2.2 热点与分析产物交接

热点工作账与融合分析的交接如下。skill 提供操作指导，Kernel Agent 执行分析并维护文件。

```text
profile-agent 提供画像和实际数据路径
        │
        ├── 发现脚本 → fusion_hints.json（模式、时间线、指定热点线索）
        │                    │
        ▼                    ▼
Kernel Agent 按 hotspot-op-attribution 分析归因
        │
        ▼
hotspots.json
保存候选、耗时、源码位置、证据、尝试状态
        │
        │ 选中需要检查融合的热点
        ▼
调用 operator-fusion-analysis
确认依赖、选择范围、运行收益评估
        │
        ├─ source-evidence.md     源码、依赖和分块证据
        ├─ chain.json             评估输入
        ├─ candidate.json         脚本评估结果
        └─ development-brief.md   实现与验证方案
        │
        ▼
在 candidates.json 登记 pre_edit_analysis
通过 operator-start 校验后进入实现与验证
```

`hotspots.json` 是 Agent 的私有工作账，记录所有候选的实际调用名称、rank/阶段/stream、次数及总/均值/最大耗时、占比口径、shape/dtype/stride、画像引用、源码和加载链、可用优化机制，以及选中/拒绝/阻塞原因和尝试证据。缺失信息记录待确认，不编造数值。融合专属的操作范围、来源和路线核查记录在 `source-evidence.md`，四份分析产物由 `candidates.json` 的 `pre_edit_analysis` 引用；不扩展原有热点账，也不重复保存脚本结论。

该工作账不是框架 state schema，写入热点不自动触发 skill，也不单独决定采用。融合线索由 Agent 按角色指令核查；框架在 candidates.json 中通过 pre_edit_analysis 引用分析产物。画像与源码不匹配先补证，bound 未知但有明确流量消除机会时仍可分析。

图中展示热点归因到实验登记的关系。`fusion_hints.json` 保存脚本发现的线索，`hotspots.json` 是 Agent 的热点工作账；`candidate.json` 是单项评估结果，`candidates.json` 是框架实验候选账。各文件的路径和维护者见第 2.3 节。

### 2.3 运行环境与产物位置

以下路径以本轮 Kernel workspace 为根目录；实际 workspace、目标节点和绝对输出路径由本轮 task/brief 与 profiling-task.json 确定，不假定所有机器共用同一绝对路径。

| 工作位置 | 执行内容 | 环境要求 |
| --- | --- | --- |
| Kernel workspace | 写任务和 manifest，运行发现脚本、融合评估脚本，保存热点账与候选账 | 使用本轮配置的 msagent 运行环境；记录仓库版本、解释器、脚本命令和退出码 |
| 推理服务所在目标节点/容器 | 运行冻结模型与负载，供 profile-agent 采集 | service.json 和 topology 指定实际服务、目标节点、rank 与设备；采集前后核对实现指纹 |
| profile-agent 可访问的采集/分析位置 | 控制采集、解析产物、返回报告和逐 rank 原始路径 | 具体解释器、profiler 和文件路径以 profile-agent 报告为准；不得将 Kernel 控制端环境当成目标运行环境 |

本流程不要求 Kernel 把 profiling 原始数据复制到另一套假定目录。manifest 引用 profile-agent 报告确认可读的实际文件；相对路径从 manifest 所在目录解析。评估脚本引用 source-evidence 和 profiling 证据时，按 chain.json 的证据根目录解析，并保存路径与 SHA256。

| 阶段 | 产物 | 写入位置（相对 workspace） | 由谁生成/维护 |
| --- | --- | --- | --- |
| 画像任务 | `profiling-task.json` | `evidence/workflow/round-N/profiling/` | Kernel 按 profile-agent 契约编写 |
| 画像结果 | `report.md`、证据清单、逐 rank 原始文件及路径 | 任务指定的 `analysis_dir`、`profile_dir`；以报告实际返回路径为准 | profile-agent 采集/解析；Kernel 核对并引用 |
| 发现输入 | `discovery-manifest.json` | `evidence/workflow/round-N/fusion-discovery/` | Kernel 按实际画像、源码和热点填写 |
| 发现结果 | `fusion_hints.json`、`summary.md`、命令/退出码记录 | 同一 `fusion-discovery/` 目录 | 发现脚本生成；Kernel Agent 复核线索 |
| 热点工作账 | `hotspots.json` | `evidence/workflow/round-N/` | Kernel Agent 按热点归因指导维护 |
| 源码与依赖分析 | `source-evidence.md`：调用链、张量消费者、保留输出、数值/同步和分块依据 | `evidence/workflow/round-N/tuning/<candidate>/` | Kernel Agent 根据源码、接口和运行证据编写 |
| 收益评估 | `chain.json`：操作、张量区域、outputs/resources 和测量；`candidate.json`：可行性、收益分项及风险；`run.log`：执行记录 | 同一候选 `tuning/<candidate>/` | Agent 填评估输入；`fusion_candidate.py` 生成结果；日志记录命令、退出码 |
| 实现交接 | `development-brief.md` | 同一候选 `tuning/<candidate>/` | Kernel Agent 编写；列实现、构建、测试和回退命令 |
| 框架候选登记 | `candidates.json` | `evidence/workflow/` | Kernel Agent 填写候选与分析引用，`workflow-evaluate` / `operator-start` 校验并登记；任务账和回执由命令维护 |
| 单算子瓶颈采集 | msOpProf 命令日志、`OpBasicInfo.csv` 及支持的 Pipe/Memory 指标 | 候选目录下明确指定的 profiling 输出目录，按原链/候选、shape 和采集模式分开保存 | Kernel 在目标设备环境执行 `msprof op`；版本/SoC 不支持的指标记录缺口 |
| 实现和验证 | baseline、patch、tests、results、trial 与恢复记录 | 本轮隔离 tuning/workspace 及 `evidence/workflow/round-N/` | Kernel 调优流程维护；保留源码指纹、原始输出和结论 |

以上是设计约定，不表示已有实验全部生成了这些文件。候选分析文件允许按现有工作区组织，但引用必须指向实际文件；分析文件统一保存在 tuning/<candidate-id>/；发现和评估执行记录可合写 run.log，三路核查直接记入热点项。缺少产物时，记录未生成原因和缺少的输入/步骤，不用同名历史文件冒充当前轮结果。已有画像只在实现指纹、负载、shape、分支和图模式匹配时复用。

## 3. 候选发现与调用定位

三条路线按顺序执行，均使用本轮匹配的画像和实际源码：先从已选热点定位真实调用，再检查该调用是否符合已知融合模式，最后用时间线查找重复小操作链，补充热点周边未发现的机会。每一步都把命中、排除理由和证据路径记入热点工作账，继续检查下一步；输出始终是待核查线索。

```bash
python <operator-fusion-analysis目录>/scripts/discover_fusion_candidates.py \
  --manifest <本轮>/fusion-discovery/discovery-manifest.json \
  --output-dir <本轮>/fusion-discovery
```

manifest 列出实际画像文件、实现指纹、负载引用、可读源码和可选的选中热点。脚本输出 fusion_hints.json、summary.md 及每路线索覆盖情况；缺输入或解析失败报告 unavailable，不能用空列表代表“没有融合机会”。字段见[发现契约](../../src/domain_agents/common/skills/tuner/operator-fusion-analysis/references/discovery-contract.md)。

| 顺序与路线 | 输入 | 执行内容 | 输出 |
| --- | --- | --- | --- |
| 1. 热点调用链 | 当前选中热点及画像引用 | Agent 按热点归因 skill 定位模型调用、wrapper 和实际后端，检查上下游 | 具体调用实例、shape/分支、源码位置和待查范围 |
| 2. 模式检查 | 上一步定位的源码及已知模式 | 检查命中规则与实际执行分支，核对已有融合 | 匹配或排除的模式、文件/行号及理由 |
| 3. 时间线补充 | 逐次设备任务 CSV 或完整 trace | 按 target/rank/device/stream 提取重复小操作链，回查代表事件和调用位置 | 补充候选、重复次数、设备耗时和事件引用 |

发现脚本一次处理 manifest 提供的全部路线。Kernel 角色与融合 skill 要求 Agent 按上述顺序核查，在 `source-evidence.md` 记录每条路线的检查状态、原因和证据引用，缺输入时记录原因。最终实验顺序按第 5 节的影响、成本和可实施性决定。

### 3.1 先从当前热点定位实际调用

Kernel Agent 按 hotspot-op-attribution 定位实际执行的“模型调用 → wrapper → 注册/dispatch → 后端实现”，记录服务解释器、模块位置、源码版本/hash、shape 和执行分支。用调用栈、关联 ID 和代表任务交叉核对；同名 kernel 可能来自不同层，不能按名称统一替换。

例如 QuantBatchMatmul 可能来自 QKV、o_proj 或 MLP。先确认实际链为 `forward → o_proj → 量化 wrapper → npu_quant_matmul`，再检查输出是否进入 AllReduce，才能提出该处 GEMM＋AllReduce 候选。

选中 DynamicQuant 时，先确认 shape，再定位 `down_proj → quant_method.apply → npu_dynamic_quant`，回到 MLP forward 检查输入是否来自 SwiGLU。若确实如此，进一步检查该激活的其他消费者、预取 hook 和下游 INT8/scale 接口，按第 4 节确认能否融合。

未定位调用点时记录 unlocated 与检索范围，补输入或选择其他候选。底层 GEMM 等库没有可读源码时，仍可核对调用方、接口契约、库版本和运行证据，分析已有融合 API 替换或替代实现；只有必要依赖、状态或同步无法确认且无等价替代路径时，才将当前方案记为阻塞。

**转入下一步：** 将已定位的调用、上下游及缺口记入热点项，再按第 3.2 节检查已知模式。调用位置未确认的条目保持待归因，不声明依赖成立。

### 3.2 对照融合模式检查热点

每张模式卡包含：操作组合、profiling 分类线索、源码搜索词、已有融合标记、改造方法、必须保留的输出和真实参考。现有六类卡见[融合模式](../../src/domain_agents/common/skills/tuner/operator-fusion-analysis/references/fusion-patterns.md)：残差 Add＋RMSNorm、缩放＋残差 Add＋RMSNorm、SwiGLU 投影/激活、Q/K Norm＋RoPE、Hybrid scale/combine、Dual affine。

以残差 Add＋RMSNorm 为例：

1. 从画像查看 Add、Norm 的具体调用、耗时和形状，作为搜索优先级；没有相邻片段也可以检查源码。
2. 搜索 `+ residual`、`input_layernorm`、`post_attention_layernorm`，进入实际执行分支，寻找 `s=x+residual; y=norm(s)`。
3. 检查现有双输入 Norm、融合 API 和编译 pass 是否覆盖当前分支。函数名命中仅是线索；需核对真实 dispatch 和启用配置，不能直接排除整个模式。
4. 输出操作实例、源码入口、匹配的模式卡和未确认项。第 4.1 节再追踪 s 的所有消费者，确定是否必须同时输出 y 和 s。

可考虑按 trace 中类别耗时占比筛选模式，例如 Add 与 RMSNorm 合计达到 10% 后优先检查；该值仅为后续实验假设，当前不作为过滤阈值。

msagent 当前读取 `assets/discovery-patterns.json`，只搜索 manifest 明确列出的源码文件。同一个文件里每组关键词至少命中一个才输出线索，例如同时出现 `residual` 和 `input_layernorm`。脚本保存命中行、已有融合标记和逐目标类别耗时。

当前脚本按文件文本检索，注释或其他函数中的关键词也可能命中。msagent 由 Agent 在检索后核对实际执行分支，必要时沿跨文件调用追踪张量，确认 Add 的输出是否传给这次 RMSNorm。

后续可评估在 Ascend 实测 trace 上用类别耗时占比给模式排序，画像缺失时仍可从源码找候选。当前未使用固定的 **10%** 阈值。是否设置阈值以及取值多少，需要用目标模型的 prefill、decode 数据验证。

**转入下一步：** 保存模式命中及排除理由，再按第 3.3 节检查时间线。未命中模式不否定热点调用链中已经发现的候选。

### 3.3 用时间线补充重复小操作链

例如同队列反复出现 `MatMul → SwiGlu → DynamicQuant → MatMul`，提取其中的 `SwiGlu → DynamicQuant`，再交给 Agent 查源码。MatMul 和 Attention 等大计算作为片段边界；通信、同步、未知任务、上下文切换和时间歧义也断开邻接，避免把无关操作拼在一起。

脚本使用有限长度的相邻操作序列统计重复次数，保留实际名称、可用 shape/dtype/layout 和原始事件引用，输出 dependency_status=unconfirmed。rank 区分进程，device 区分设备，stream 区分设备内队列，不跨队列构造串行片段。

当前 CSV/trace 离线提取已实现，不自动证明张量依赖，也不完整覆盖 GEMM 或跨 stream 通算融合。事件适配、参数、去重和离线测试见附录 A。

**转入下一步：** 将重复片段对应到实际调用；与已有范围相同时补充证据，不同时另建候选，再按第 3.4 节汇总。时间线输入缺失或无片段，不撤销前两步的候选。

### 3.4 合并线索并选择候选

Kernel 读取 summary.md，根据热点影响、明确的节省机制和可实施性选择目标，不要求每轮遍历全部模式。每条选中或拒绝的线索都记录原因。

只有具体操作实例和替换范围相同才合并来源；相同名称或 shape 不够。Agent 核查后可写 confirmed-boundaries.json，以 --confirmed-boundaries 重跑发现脚本，保留原 hints 和多来源候选。original、historical、fused 等对照实现分别保留，不互相合并。

融合候选进入第 4 节前，先检查目标分支是否已有等价 API 或生效编译 pass。名字带 fused、use_*_in_kernel 只提供线索，仍须进入真实后端并核对配置；原路径已有同等融合时，不重复开发。

## 4. 可行性与实现设计

### 4.1 确认数据依赖

**生产者是写出某份张量的操作，消费者是读取这份张量的操作。** 两个算子在报告中排在一起，或先后执行，不代表有数据依赖；关键是后者是否读取前者的输出。

**第一步：从调用点建立变量传递关系。** 定位热点函数的定义和调用位置，记录返回值接到哪些变量。逐个检查这些变量后续作为参数、返回值、对象字段或容器元素出现的位置；传入其他函数时继续进入函数实现，检查它读取、修改还是仅转交该张量。文本搜索只用于找位置，不能证明使用者完整。

例如，读取以下实际执行分支：

```python
t = A(x)
u = t.view(shape)
y = B(u)
z = C(t)
return y, z
```

可以先得到：A 产生 t，view 产生一个可能共享存储的 u，B 使用 u，C 使用 t。不能因为 B 的参数名不是 t 就漏掉 B，也不能只看紧接 A 的 view 就认为只有一个使用者。

**第二步：在原调用的小输入运行中核对存储。** 在 A 返回、B/C 调用前记录以下 metadata，不在正式性能测试中插入探针：

```python
def tensor_meta(t):
    return {
        "device": str(t.device),
        "storage_ptr": t.untyped_storage().data_ptr(),
        "offset_elements": t.storage_offset(),
        "shape": tuple(t.shape),
        "stride_elements": tuple(t.stride()),
        "element_bytes": t.element_size(),
    }
```

对普通稠密 tensor，相同 device/storage 地址且生命周期重叠说明共享存储，再按 offset、shape 和 stride 判断实际访问区域。元素地址为 `storage_ptr + (offset + Σ index[i]×stride[i])×element_bytes`。非连续切片不能只比较首尾地址；零元素、特殊布局或无法取得存储信息的 tensor 单独分析。指针不同不否认数据依赖，例如 contiguous/copy 产生新存储但仍读取原值。

上例若确认 u 是 t 的 view，则把 A→u→B 归到 t 的存储区域：A 是生产者，B/C 是消费者。若 reshape 实际发生复制，则额外记录“t → 复制 → u → B”，不能跳过复制节点。

**第三步：确认读取的是原值还是修改后的值。** 进入 B/C 实现检查原地写、`out=`、自定义算子可变参数、cache 和隐藏状态；用 trace 核对实际 stream/event 和通信顺序。遇到 `self.cache=t` 或容器保存，继续检查后续读取，不能在当前函数返回处停止。拿不到自定义算子实现或状态合同，标记未确认，不声明无其他消费者。

**第四步：输出逐张量清单。** 上例应形成如下记录，再据此选择融合范围：

| 数据 | 产生位置 | 使用位置 | 存储/版本 | 融合 A+B 时的处理 |
| --- | --- | --- | --- | --- |
| t | A 返回，附源码行号 | B 通过 u 读取；C 直接读取，均附行号 | u 与 t 共享区域，均读取 A 的输出版本 | 保留写回供 C 使用，B 可片上取值 |
| y | B 返回 | 当前函数返回，供调用者使用 | B 的最终输出 | 保留 |
| z | C 返回 | 当前函数返回，供调用者使用 | C 的最终输出 | C 留在原路径 |

同样检查目标 shape 和实际执行分支。metadata 证明存储关系，源码证明值如何传递，trace 核对执行顺序；三者不能相互替代。未确认的消费者、分支或异步访问列为缺口，不填写 `dependencies_verified=true`。

**实践参照：Residual Add + RMSNorm。** 先搜索 `hidden_states + residual` 和 `input_layernorm` 等调用，再将 `s=x+residual; y=norm(s)` 改为双输出融合。关键是继续追踪 s：若下一层仍把 s 当 residual，融合后必须返回 y 和 s，不能把 s 的写回当作已删除。最后用框架原 RMSNorm 对原 Add 结果做参考比较。具体出处和迁移步骤见[融合实践第 1 节](../../src/domain_agents/common/skills/tuner/operator-fusion-analysis/references/fusion-practices.md)。

### 4.2 处理多消费者与保留输出

| 数据关系 | 融合处理 | 可省的中间读写 |
| --- | --- | --- |
| A 产生 t，只有 B 使用 | 合并 A+B，片上直接传递 t | 满足计算和分块要求时，省 t 的写回及 B 的读入 |
| A 产生 t，B/C 使用，只合并 A+B | B 使用片上数据，仍写出 t 给 C | 只省 B 的读入 |
| A、B、C 全部合并 | B/C 均能取得对应片上数据，最终输出全部保留 | 分块和同步兼容、无其他保留要求时，可省 t 的中间写回和读取 |
| B 修改 t，C 需要原值 | 保留原值或设计等价快照 | 无法保持原值和更新顺序时，拒绝当前方案 |
| B 还依赖外部 D，且 D 必须在 A 后执行 | 扩大融合范围或保留多阶段 | 不能用一次 A+B 调用跨过必须执行的 D |

图输出、状态和融合范围之外的操作需要的数据必须保留。多消费者不直接否决融合，但会减少可省流量。

### 4.3 选择融合范围

先按数据清单建立有向图：每次调用是节点，读取某次写入的值就连一条数据边；原地状态的读写和同步另加顺序边。以热点和相连操作组成最小候选，再执行以下检查：

1. **列输入和输出**：从范围外进入的值是融合输入；范围外仍需读取的值是融合输出。上例选择 A+B 时，输入是 x，输出至少是 y 和供 C 使用的 t。
2. **检查是否跨过外部工作**：从候选节点沿依赖边向后追踪，如果路径离开候选、经过外部节点后又回到候选，普通单次替换不能保持该顺序。例如 A→D→B 选择 A+B 时，必须纳入 D 或放弃此范围。
3. **检查能否直接传值**：用第 4.5 节的分块方案确认 B 所需数据能在当前 kernel 内取得。若必须等待其他 program 的完整结果且无同步方案，则缩小范围或拆成多个阶段。
4. **确定替换位置**：在所有外部输入已就绪、外部消费者尚未读取输出的位置调用融合；保留范围外无依赖的操作。最后明确哪些原调用被删除、哪些输出仍写回、哪些分支继续走原路径。

每次扩大范围都重新检查以上四项；不因 kernel 更少就默认更好。接下来检查数值、分块和资源，收益与实验顺序在第 5 节统一评估。

### 4.4 保持计算与接口语义

先从实际原函数及其调用参数写出逐步计算：每步输入 shape/dtype、归约轴、转换和输出。已有数学公式不能替代真实实现。再导入原函数建立参考，融合实现使用同一输入逐输出比较；状态有修改时分别从相同初始副本运行。用下面的检查表确定必须保留的计算步骤和接口。

| 检查项 | 必须保持的内容 |
| --- | --- |
| 数值 | 归约分组、累加精度、中间舍入、epsilon、量化 scale/饱和及运算顺序 |
| 接口 | shape、dtype、stride/layout、辅助输出及别名约定 |
| 状态 | 原地更新、cache/scatter、重复 slot、RNG 和并发语义 |
| 顺序 | 先写后读、先读后写、先写后写，以及必要的 stream/event/barrier/collective 和 Host 等待 |
| 输入行为 | 合法但未支持的输入走原路径；非法输入保留原错误行为 |

省掉显存写回后仍须保留必要的低精度舍入。view 虽不启动 kernel，却可能改变后续归约分组：逐 head Norm 归约 D，展平后的逐 token Quant 归约 H×D，融合后仍分别计算。

Q/K Norm + RoPE 实践按实际模型方法还原 blend、Norm、temperature、RoPE 顺序，再设计 head 映射；SwiGLU 实践把合并投影和融合激活分开验证，权重加载明确 gate/up 对应的分片。这些做法用于生成明确的计算与参数映射，而非只写“保持语义”，见[融合实践第 2–3 节](../../src/domain_agents/common/skills/tuner/operator-fusion-analysis/references/fusion-practices.md)。

### 4.5 设计分块、同步和片上资源

画出每块数据的“读取 → 计算 → 使用 → 写出”顺序，明确由哪个 program 执行、结果如何传递及所需同步。按元素数和 dtype 字节数计算同时存活的输入、中间量、累加器、双缓冲、padding 和临时区，与目标 SoC 的 UB/L1/寄存器容量比较。

资源预算按分块计算，不要求整个张量放入 UB。若跨 program 传递数据，须有目标实现支持的通信和同步方式，不能假定普通 kernel 自带全局 barrier。分块不兼容时调整方案，或保留多阶段，并计算重排、重算及同步成本。

实现时将预算写入 `chain.json.resources`：按 UB/L1 等资源分别记录容量依据、tile 缓冲字节数、复制份数和保留空间，脚本检查同时存活总量是否超限。现有 kernel 的最大 block 宽度不能代替芯片容量或新 kernel 预算；缺依据输出 needs-evidence。最终结果和状态写入 `outputs`，逐项对应链外消费者；不能因删除中间副本而漏掉最终输出写回。

直接复用已有 API 时，用 `resources[].kind=existing_api` 记录实际入口、接口契约和目标设备、shape、图模式下的运行证据，内部容量未知则保留限制。先检查生产者是否已有满足下游的输出选项，再追踪全部返回值与消费者，逐个验证新表示的输入约定；只有相关分支均能等价处理，才删除转换。新增 kernel 或缓冲仍按分块方案预算。

实现后读取编译资源报告，核查 spill、并行度和执行效率；拿不到实际分配数据时注明估算。编译通过只说明可构建，不代表高效。

QKV 的分块和地址计算见第 7 节示例。

### 4.6 GEMM 和通信融合

先查当前 GEMM 的实际接口、量化方式和后续操作，再选择可支持该组合的实现。不能只把后处理换成一个 kernel，就称为 GEMM 融合。

| 融合范围 | 实施方法 | 必须检查 |
| --- | --- | --- |
| GEMM＋bias/激活/量化 | 查询目标版本的 GEMM epilogue 或专用融合 API；逐项对应输入和输出参数 | 是否支持实际 M/N/K、dtype、权重布局、量化 scale 和舍入顺序；只支持 MoE 或 INT4 的接口不能直接用于稠密 INT8 |
| GEMM＋AllReduce | 使用支持当前量化方式的计算通信融合 API，替换原 GEMM 和紧随其后的同域 AllReduce | 参与 rank、通信组、collective 次序及输出语义一致；全部 rank 使用同一分支，不保留第二次 AllReduce |
| 无等价接口 | 开发包含 GEMM 的新实现，或保留 GEMM、仅融合后处理 | 新 GEMM 必须与原调优库比较；后处理融合按实际范围命名，不计入未删除的 GEMM 读写或启动 |

W8A8 动态量化的 GEMM＋AllReduce 接线应保留原动态量化，将其 INT8 输出和 per-token scale、原权重和 per-channel scale 一并传入融合接口；输出 dtype、bias 处理和低精度舍入以原链为参考。框架中只传浮点输入和转置权重的同名接口接线，不代表已经支持该量化路径。

```text
之前：动态量化 → INT8 GEMM → AllReduce → 后续操作
之后：动态量化 → GEMM＋AllReduce 接口 → 后续操作
                      │
                      └─ 接收 INT8 输入、权重、两类 scale 和通信组
```

先用真实 shape 验证接口支持和双侧输出，再接入隔离模型副本。仅在已核查的层和通信路径启用；其他层保留原实现。通信操作在时间线发现阶段作为小操作片段的边界，仍可通过热点调用链方案单独发现计算通信融合候选。

## 5. 收益评估与实验决策

### 5.1 确认瓶颈与实验优先级

使用实机 profiling 的时间线和可用硬件指标判断。必要时补采数据，或用减少读写、减少计算的受控实验交叉确认；不要求 simulator。

整网画像用于选热点，选中目标并建立可运行原调用后，Kernel 的算子调优阶段使用 `msot-msopprof-operator-profiler` 采集更细的指标。优先执行上板 `msprof op`，先核对本机帮助、版本和 SoC；多 rank/MC² 不受支持时使用完整 msprof。simulator 仅在其实际支持条件下用于机制分析，时间不作为上板收益。每项记录采集命令、退出码、kernel 过滤与指标产物；无法采集时说明原因，bound 保留 unknown。不会为每条未核查线索都先启动一次 msprof op，已有历史采集也不代表当前候选已完成采集。

具体执行：先从逐次任务明细选定同一 shape、分支和 rank 的调用，再用关联 ID 或调用栈对应 CPU 调用和设备任务；在报告引用的硬件指标文件中查该任务的搬运、Cube/Vector 和等待数据。报告没有这些指标时，由 Kernel 向 profile-agent 提出针对该范围的补采要求。若当前采集方式不能提供指标，则在隔离微基准中比较原链与减少读写或减少计算的版本，固定其他条件，保存代码和时间样本。两条途径都无法区分限制因素时，结论写 unknown，仍可依据明确可删除的中间读写提出候选。

| 类型 | 如何判断 | 需要区分 |
| --- | --- | --- |
| **memory-bound：访存限制** | 读取、写入或等待数据决定耗时；带宽接近同类访问的可达水平，或有明确的访存延迟、低效访问证据 | 带宽低不等于计算受限，也可能是并行度不足或同步等待 |
| **compute-bound：计算限制** | Cube/Vector 计算决定耗时，计算吞吐接近该 dtype、shape 下的可达水平 | AI Core 总利用率高不能单独证明计算受限，须区分实际使用的计算单元 |
| **launch-bound：下发限制** | Host 下发使设备在小 kernel 之间空闲；图回放或批量提交可减少这类间隙 | 不能把等待数据、同步或图内调度都算成 Host 开销 |
| **同步限制、混合或未知** | 等待其他操作、event/collective，或多种因素共同限制；现有数据不足以分类 | 保留具体等待原因或缺口，不强行归类 |

带宽、吞吐应与同设备、同 dtype/shape/访问方式下的可达水平比较，而非直接对照理论峰值。分析产物记录分类、证据位置和适用负载；证据不足标记“初步判断”或“未知”，不设通用利用率门槛。

可先计算算术强度辅助筛选：`AI=运算量/访存字节`，再与目标设备的有效计算吞吐/有效带宽之比比较。例如 GEMM 的运算量约为 `2MNK`，理想一次读取的字节约为 `(MK+KN+MN)×元素字节数`；这忽略缓存、重读及量化辅助数据，只是初判。最终以实机证据为准。

当前融合代码没有自动 bound 分类器，以上分析由 Agent 依据实际报告和硬件指标完成。

| 情况 | 优先考虑 | 继续实施的条件 |
| --- | --- | --- |
| 前一个操作的输出供后一个读取 | 合并前后操作，消除中间显存读写 | 按第 4.2 节确认哪些数据可以不写回 |
| 多个独立小操作 | 共享输入或减少启动次数 | 分别保留输出；无中间传递时不计算中间流量节省 |
| memory-bound + compute-bound | 重叠搬运和计算 | 说明搬运哪块数据时计算哪块数据、使用哪些执行单元，以及缓冲和同步方式 |
| memory-bound + memory-bound | 减少实际读写 | 流量不变且共用带宽已饱和时，合并通常收益有限 |
| compute-bound + compute-bound | 通常低优先级 | 同一计算资源上的工作量不减时一般收益有限；有计算化简、重复计算消除或其他明确节省时再分析 |
| launch-bound 小操作 | 减少实际下发 | 在生产图中仍有可省开销，不能重复计算已摊销的部分 |

计算与访存互补只是实验优先级依据。若依赖要求两段工作串行完成，不能宣称有重叠收益。瓶颈未知时仍可分析明确的流量消除机会；通信与计算融合则须另做跨卡顺序、分块和可见性设计。

### 5.2 固定比较基线

以当前已验证的最佳实现为基线，按实际 shape、dtype、prefill/decode 和图模式分别评估。记录单次调用耗时、每步调用次数、模型中的耗时位置及测量波动；不能将不同 rank 的耗时相加当作单请求时间。

评估分两阶段：**实现前估算是否值得实验，实现后用同口径测量决定是否保留**。估算缺项时列出待测数据，不补造数值。

### 5.3 计算预期收益

**一、减少中间显存读写**

依据第 4 节的张量清单，逐个不重叠区域列出融合前后的读取、写回及保留项：

```text
节省字节 = 区域大小 ×（省掉的读取次数 + 写回次数）
访存时间项(μs) = 节省字节 ÷ [有效带宽(GB/s) × 1000]
```

例如，1 MiB 张量省一次写回和一次读取，节省 2 MiB；若还须写给其他消费者，只能省一次读取，即 1 MiB。量化 scale、权重、辅助输出和新增临时区也须列入两侧清单。部分切片按实际范围计算，重叠区域和同一 copy 不重复计数。

有效带宽取同设备、同访问方式的测量或可比基准，并说明依据。上述字节是逻辑流量；缓存命中、非连续访问及计算重叠会改变实际耗时，不能将字节差额直接当作 HBM 事务或确定节省。

**二、减少 kernel 启动开销**

记录原来的 kernel 数和替换后的计划数量，分别分析 Host 下发、设备启动及调度间隙。Host 项使用原下发时间之和减融合下发时间，设备启动/间隙通过实际时间线核对；不能用整个 kernel 耗时乘以减少的数量。

eager 与生产图分别测量。图回放已经摊销的 Host 开销不再计入预期收益，也不能把数据依赖或同步等待算作可消除的启动开销。

**三、重叠计算与访存**

明确原来串行的搬运与计算分别耗时多少，融合后如何按块同时执行。例如，搬运下一块时计算当前块，需要独立执行资源、双缓冲和正确同步。

若同一范围内计算时间为 C、搬运时间为 M，理想充分重叠可从 C+M 接近 max(C,M)，最大可重叠部分为 min(C,M)。这只是理想参照；还须扣除流水建立/排空、不可重叠的依赖及资源争用，不能直接填成收益预测。原实现已经重叠的部分不再计算一次。

**四、重叠计算与通信**

列出各 rank 的 GEMM、collective 及等待顺序，用真实 shape 验证融合接口。分块结果满足通信就绪条件后，才能把后续计算与当前块通信重叠；比较原链已有的重叠，计入分片、同步、流水排空和主 GEMM 退化。仅累加通信与计算 kernel 时间无法得到关键路径节省，需看各 rank 时间线与端到端测量。

**五、消除重复工作**

列出删除的具体工作：哪些输入不再重复读取、哪些计算结果可复用、删除多少运算。计算时间参考相同执行单元、dtype 和规模下的有效吞吐或受控基准；不能假设删除一半运算就缩短一半时间。已计入访存节省的读取不再重复计入。

### 5.4 评估新增成本

| 成本 | 怎么评估 | 何时能确定 |
| --- | --- | --- |
| 额外流量与物化 | 统计新增读写、保留给外部消费者的写回、scale/临时区；与原流量清单对齐 | 设计时列清，实际访存影响实现后确认 |
| 重算、重排和转换 | 记录重复扫描、额外索引、布局转换及数值转换；用可比 kernel 或原型计时 | 设计时估计，原型测量修正 |
| 同步和流水 | 列出新增 barrier、数据交换、跨块等待和流水建立/排空 | 先检查方案，结合时间线测量 |
| 资源与并行度 | 按第 4 节计算缓冲占用，检查编译资源、spill、可并发块数及负载不均 | 编译和实机验证后确认 |
| 原计算实现退化 | 比较原 tuned 库与融合版本是否仍使用等效分块、算法和执行单元 | 以原调优实现为基线实测 |
| 冷启动和缓存 | 单列编译、初始化、权重打包、特化数量、图捕获耗时及缓存占用 | 在目标运行环境测量 |
| 接入与维护 | 记录新增分支、文件、重编译、动态 shape 支持范围和回退方式 | 作为开发优先级与采用成本，不换算成设备时间 |

无法取得的成本保留未知。估算额外成本时引用隔离测量或资源模型。融合链净耗时下降只说明总效果，不能据此把新增成本设为 0。若同一新增读写已从净流量中扣除，不能再按额外流量重复扣时间。冷启动不混入稳态；若频繁重建，可用“额外初始化时间 ÷ 单次稳态节省”估算回本调用次数，单次无节省时不成立。

### 5.5 评估单链和模型影响

实现前按原执行顺序画出融合后的预计时间线：哪些工作消失、哪些重叠、哪些新增。只对确实串行的部分求和；Host、设备和不同执行单元的重叠时间不能直接相加。无法可靠估计重叠或资源成本时，给出假设和待测项，进入最小原型实验。

实现后的单链结果统一计算为：

```text
单次节省 = 原链耗时 − 融合链耗时
加速比 = 原链耗时 ÷ 融合链耗时
耗时下降比例 = 1 − 融合链耗时 ÷ 原链耗时
```

单链计时须覆盖完整替代范围，包括必要输出、保留写回和新增辅助操作；比较相同的分配及同步范围。它已包含该范围内的净变化，不再叠加前面的估算项。

模型影响还取决于启用比例、调用频次和关键路径。若每步有 n 次调用，只有位于串行关键路径且未被其他工作隐藏的节省，才能计为该步可能缩短的时间。多 rank 累计次数、设备 busy time 占比不能直接换算成模型加速。

在串行占比 p 可靠、该部分加速比为 s 且其他工作不变时，可用 `1 / [(1−p)+p/s]` 作理想模型加速参照；并发服务的调度、通信和瓶颈迁移可能使实际结果不同，最终测吞吐、TTFT、TPOT 等指标。

### 5.6 决定实验与保留

| 评估结果 | 下一步 |
| --- | --- |
| 数值、状态或必要顺序无法保持 | 拒绝当前范围，重新选操作或采用多阶段 |
| 依赖或分块可行性不清楚 | 先补证，不能只凭预计收益进入实现 |
| 有明确节省且实现可行，时间或额外成本尚不确定 | 做最小原型，实测净收益 |
| 原路径已有同等融合，或没有明确可省工作 | 降低优先级或停止开发 |
| 主计算退化、保留写回或资源压力抵消节省 | 缩小融合范围或保留原实现 |
| 单链变快，但模型改善落入噪声或出现约定指标退化 | 不宣称模型有收益，按模型流程补测或回退 |

每个候选输出一份收益账：**比较基线、各项节省、额外成本、估算依据及未知项、单链净结果、模型实测结果**。实验优先级结合潜在关键路径收益、证据充分程度及开发成本；不设跨模型通用收益门槛。

当前 `fusion_candidate.py` 只计算逻辑中间流量、Host 下发和基于有效带宽的设备时间项，并扣除输入的额外设备成本；不自动估算计算消除、计算/访存重叠、计算通信重叠、冷启动或模型收益。计算通信融合须另附原链和融合链的实际参与 rank 测量，不能用该脚本的带宽项代替通信收益。评分用于安排实验，详细公式见第 6.1 节引用的契约。

## 6. 交付、实现与验证

### 6.1 形成分析产物并登记候选

每个候选的工作目录和产物位置见第 2.3 节。保留原调用参考及指纹；在同一候选目录生成 `source-evidence.md`、`chain.json`、`candidate.json` 和 `development-brief.md`，实现后再保存 baseline、patch、tests 和 results。

按[输入与评分契约](../../src/domain_agents/common/skills/tuner/operator-fusion-analysis/references/input-contract.md)填写输入，[证据模板](../../src/domain_agents/common/skills/tuner/operator-fusion-analysis/assets/source-evidence.template.md)与[开发简报模板](../../src/domain_agents/common/skills/tuner/operator-fusion-analysis/assets/development-brief.template.md)提供具体字段。缺少 Host 下发、带宽、成本或频次时省略数值，不填虚构的 0。

```bash
python <operator-fusion-analysis目录>/scripts/fusion_candidate.py \
  <候选工作区>/chain.json \
  --evidence-root <引用证据基目录> \
  --output <候选工作区>/candidate.json
```

脚本检查引用文件存在且非空并记录 SHA256。相对引用默认从 chain.json 所在目录解析，指定 --evidence-root 时从该基目录解析。provenance 区分当前实测、估算和历史参考；文件存在不等于内容正确，核查声明须有同一实现、shape 和执行上下文的证据。

评估后若修改 chain.json 或引用的证据，须重新执行评估刷新 candidate.json 的哈希；只读分析交付也遵守这一要求。三路核查日志记录检查过的来源，discovery_sources 只保留支持完整相同边界的来源，被拒绝的模式和局部时间线片段分别记为拒绝/补充证据。

| 输出 | 如何处理 |
| --- | --- |
| feasibility=rejected / decision=reject | 处理已知不安全条件、精度失败或不合法范围 |
| feasibility=unknown / decision=needs-evidence | 补依赖、同步、输出或资源等可行性证据 |
| feasibility=verified / decision=measure-first | 可行性声明齐全；登记原型，补原链基线并实测净收益 |
| high-priority / low-priority | 用于实验排序，低分也可试验；不代表最终采用 |

Kernel 在融合候选的 candidates.json 对应项写 `pre_edit_analysis` 和当前实现指纹，随后调用 operator-start。[model_loop.py](../../src/domain_agents/kernel/model_loop.py) 重算评估并核对结果、引用文件及可行性。收益缺项或评分低不单独阻止可行候选登记。缓存和消除候选沿用原有候选流程，不要求填写融合专属字段。

登记前可读取源码、准备原链参考与测量脚本；候选 kernel、wrapper 和模型接线均在 operator-start 成功后编写，scratch 原型也遵守此顺序。当前命令核查登记材料，不拦截任意文件写入；执行顺序由角色和 skill 指令约束，不能将后补材料视为先分析。

这项校验检查已登记的分析输入与产物，不自动证明源码依赖；未声明分析字段的旧候选仍兼容。hotspots.json 中的证据索引不能代替实验登记。构建、正确性、计时、服务启动和模型测量命令必须在开发简报写出确定的程序路径、参数、环境和输出位置。

### 6.2 选择实现路径

确认融合范围、计算要求和收益依据后，先检查目标框架是否已有满足要求的实现：有可用编译 pass 则优先启用，有等价融合 API 则直接接入，否则开发新 kernel。候选无论来自模式匹配、时间线还是热点分析，都按这一顺序选择。

| 实现方式 | 实施动作 | 必须确认 |
| --- | --- | --- |
| **启用已有编译融合 pass** | 检查目标安装版本、编译配置和 pass 状态，在隔离配置中启用并重新编译/捕获 | pass 覆盖真实分支，目标设备支持，实际任务发生变化；开关打开不等于命中 |
| **接入已有融合 API** | 对照输入输出、支持范围和数值语义修改调用方，删除原来被替代的操作 | 必需辅助输出与其他消费者保留，下游不重复计算/量化，实际版本和 shape 可运行 |
| **开发新 kernel** | 在隔离源码中实现 Triton/AscendC kernel、wrapper 与必要注册/模型接线 | 分块、资源、同步和舍入符合设计，全部文件可导出和回退；HFusion 以目标编译器支持为准 |

### 6.3 实现 kernel、wrapper 和模型接线

代码分为三处，分别承担计算、选择和接线：

| 位置 | 实现要求 |
| --- | --- |
| kernel 文件 | 显式输入/输出和常量参数；按设计的分块完成计算，处理尾块和必要舍入；不在设备代码中判断模型名称 |
| wrapper | 根据硬件、shape、dtype、stride 和已支持的调用条件决定是否融合；分配最终输出；不满足条件时执行原链 |
| 模型调用点 | 只替换已核查的完整操作范围；传入原输入，删除被替代的调用，保留范围外的计算、状态和输出 |

wrapper 的控制结构如下，具体函数名由目标框架确定：

```python
def run_chain(inputs, *, enabled):
    if not enabled or not supports(inputs):
        return original_chain(inputs)
    return fused_chain(inputs)
```

`supports` 仅决定已支持的合法输入是否进入融合，不吞掉原输入错误。启用开关在服务初始化或图捕获前确定；已捕获的图需要重新捕获或重启服务才能切换。新实现测试失败直接记录失败并停止当前候选，不通过捕获任意异常静默回到原链来掩盖错误。

### 6.4 验证正确性、接入与性能

三种实现方式都须执行以下验证；已有 API 或 pass 不能免除精度、接入和收益检查。

每次 operator-start 只对应一个改动范围，缓存和融合分别登记。融合任务通过精度后，用同一 harness 测原链与候选的完整边界；两侧环境、shape/stride、图模式、分配、预热、重复及同步保持一致。模型画像的 kernel 均值与独立 msprof op replay 不能直接比较，eager 墙钟也不能替代图回放结果。使用已有 trial 的 `paired_performance` 附件，按[配对性能记录](../../src/domain_agents/common/skills/tuner/operator-fusion-analysis/references/fusion-validation.md)填写，校验器位于融合 skill；operator-finish 和最终模型判定复核该文件。它检查声明和原始文件存在性，不自动证明测量真实有效。

产物清单增加候选目录内的 `paired-performance.json` 及其引用的原始采样文件，作为 trial 附件，不增加新的状态账。真实微测退化按 tested/no_gain 收尾，不写 out_of_scope；编译/精度失败使用对应失败 outcome。

| 验证层级 | 怎么验证 |
| --- | --- |
| 算子正确性 | 以实际原调用为参考，比较输出和状态；覆盖特殊值、边界、真实非连续输入及 fallback，使用原精度要求 |
| 实际接入 | 核对 worker 源码哈希、dispatch，通过 profiling 确认融合前后的 kernel 数和调用次数 |
| 图运行 | 检查目标形状的 capture/replay 和缓冲区生命周期，修改输入后核对回放输出 |
| 算子性能 | 与当前最佳实现使用相同输入、分配和计时范围，充分预热，多轮交替 A/B，保存原始样本及退化 case |
| 模型验证 | 固定模型、设备、服务参数及负载，由原模型流程执行精度和吞吐、TTFT、TPOT 等对照 |

编译、预热及 profiling 不混入正式稳态计时；设备 busy time、整段 event 时间和 Host/wall time 分开报告。按正确性、模型噪声和退化要求决定保留或回退。仅算子变快不能宣称整网提升，未测项和环境阻塞单独记录。

导出全部 kernel 新文件、wrapper、模型调用点及必要构建/注册改动，记录基线和候选 hash。回退时关闭融合或恢复原补丁、重启并重新核对加载与图捕获；沿用原 workflow-evaluate 保存保留/回退结论。

## 7. 示例：QKV 重排与 Q/K 归一化

- **之前**：QKV 重排一个 kernel，再用一个 kernel 同时做 Q/K 归一化，共 **2 个 kernel**。
- **融合后**：把重排和 Q/K 归一化合成 **1 个 kernel**，V 原样搬运。

```text
重排 ── Q ──→ Q 归一化 ──→ 后续计算
     ├─ K ──→ K 归一化 ──→ 后续计算
     └─ V ───────────────→ 后续计算
```

以下说明已核查的历史候选，目标模型的设备任务数仍以对应画像确认。沿 pure decode 分支检查：未归一化 Q/K 仅供对应归一化使用，因此可在同一 kernel 中直接计算后写入最终布局；V 和最终 Q/K/V 仍须保留。保持逐 head 的 D 维归约、epsilon、累加精度及舍入，并设计无额外跨 program 同步的分块。prefill 若已内置归一化，继续使用原路径，避免重复计算。

BF16 每 token 的 Q/K 各占 2048 B，可省一次中间写回和读取，逻辑节省为 `(2048 + 2048) × 2 = 8192 B`，同时少一次 kernel 启动。本候选依据这两项明确节省开展实验，不预先认定为 memory-bound + compute-bound；收益按第 5 节估算、按第 6 节实测。

### 7.1 分块与模型接线

例如历史候选输入为连续 `[T,5120]`，每行 Q/K 各 1024 元素、V 3072 元素；可先采用每 token 一个 program。源偏移为 `token×5120 + 分区偏移 + head×128 + d`；Q/K 按 `[8,128]` 分别归约，写入最终连续 Q/K 区域，V 原样写入独立区域。每个 program 只写自己的 token，因而不需跨 program 传值。其他 head 数、stride 或归约轴不符合时走原路径，不能沿用此映射。

仅在已核查的 pure decode 分支调用融合 wrapper；调用点记录本次是否已完成 Q/K 归一化，并用该标记控制后续独立 Norm，避免重复计算：

```python
qk_normalized = False
if fusion_enabled and pure_decode and supports(layer, mixed_qkv):
    q, k, v = fused_rearrange_and_qk_norm(mixed_qkv)
    qk_normalized = True
else:
    q, k, v = original_rearrange(mixed_qkv)

# 保留原调用之间的其他操作，例如独立的 gating。
if decode_needs_qk_norm and not qk_normalized:
    q, k = original_qk_norm(q, k)
```

这是模型接线示意，不是可直接复制到所有分支的通用补丁。prefill、mixed、speculative 及不支持的输入保留原调用顺序。若原模型通过运行时 patch 将方法绑定到另一类，还须核对新 helper 的导入和绑定位置，不能只修改未被实例化的类。

## 附录 A：时间线提取实现细节

**目的：程序先找出反复执行、值得检查的操作链，再由 Agent 确认张量依赖。** 例如设备反复执行 `MatMul → SwiGlu → DynamicQuant → MatMul`，提取 `SwiGlu → DynamicQuant` 为候选，不能直接判定可融合。

**离线提取已经实现，Kernel 通过 skill 在 E 阶段收到画像后运行；宿主不自动执行。** 名称分类按 Ascend 画像维护，排序不使用固定占比阈值或图回放收益折扣。

### A.1 输入与事件适配

由 Kernel 在第 2.1 节画像检查后调用统一入口 `scripts/discover_fusion_candidates.py`，内部复用 `discover_fusion_chains.py`（均位于 operator-fusion-analysis skill），消费 profile-agent 返回的实际文件清单，不重新采集、不启动模型、不修改原始画像。输入示例及字段见 [发现契约](../../src/domain_agents/common/skills/tuner/operator-fusion-analysis/references/discovery-contract.md)。输入清单包含：

- 实现指纹、workload 引用、prefill/decode、图模式及有效采集窗口；未知项显式记录。
- 每个目标的 host、rank、device 及 `kernel_details.csv`、完整 trace 或 DB 路径。rank/device 映射来自采集报告，不从文件名或 pid 数值猜测。
- 可选参数：片段最大长度、最少重复次数、最多输出数量、空闲间隔切分阈值。参数随结果保存，影响提取范围，不决定采用。

先将实际事件适配成统一记录：

| 字段 | 来源与含义 |
| --- | --- |
| target、rank、device、stream | 目标身份和执行队列；只在同一组内建立执行邻接 |
| start、duration | 精确解析原始时间并统一为微秒；大时间戳先减组内起点再转换，避免浮点精度损失 |
| name、op_type、category | 保留实际名称和类型，再标注 MatMul、Attention、Norm、Activation、Quant、Copy、通信等类别；不识别则 unknown |
| model_id、context_id、graph、phase | 原始文件或报告中可确认的执行上下文；不能用 static/dynamic 字段直接断言 decode/prefill |
| shape、dtype、layout | 实际输入输出 metadata，缺失不按模型配置伪装为实测 |
| evidence_ref | 原文件、CSV 行号或 trace 事件下标、task/关联 ID，支持回查 |

适配器按数据能力选择来源：

| 来源 | 读取方法与限制 |
| --- | --- |
| kernel_details.csv | 使用 Device_id、Stream ID、Name/Type、Start Time(us)、Duration(us) 及 shape/dtype 等实际表头；必需字段缺失则拒绝该输入，不能退化为聚合表顺序 |
| trace_view.json | 兼容事件数组和含 traceEvents 的对象。先读取 process/thread 元数据识别 Ascend Hardware 与 Stream，再选择有实际 duration 的设备任务；不要求 cat=kernel，不把 CPU、flow、队列、profiling 标记当 kernel |
| profiler DB | 使用版本明确的只读查询适配器提取同类任务与关联字段；没有适配器时报不支持，不猜表结构 |

trace 必须完整闭合且可解析；截断文件、仅 Host 事件、缺设备任务分别报告，不能手补括号后宣称完整。若配套 CSV 完整可用，可以明确切换到 CSV 并记录原因。多个来源用于交叉核对，不能合并后将同一设备任务统计两遍。大 trace 采用流式解析，只保存分析所需字段。

### A.2 分组、分类与片段提取

**先分执行队列，再找重复片段。** rank 区分参与进程，device 区分设备，stream 区分设备内队列；另加 host/target 避免多机编号冲突。单 rank 单卡时两者可能一一对应，仍保留原身份用于回查。不同组不建立邻接，不把两个 rank 的调用数相加当单请求频次。

按以下步骤处理：

1. **检查有效性**：duration 必须有限且为正；缺身份/时间的事件单独计数并报告覆盖缺口。保留同步与通信事件作为边界，不能先删除后把两侧计算拼接。
2. **按上下文分段**：在同队列按 start 排序。已知 step、model/context、图执行或 phase 改变时切段；遇到通信、同步、未知任务、采集断点及配置的长空闲间隔也切段。上下文缺失时标记 unknown，仅输出低置信线索。发生时间重叠、相同时间无法判序时，不跨该位置生成串行片段。
3. **分类**：优先采用导出的 Type，再用版本化名称规则补充。区分计算、搬运、通信、控制与未知；保留规则版本和原名。不能将所有非 GEMM/Attention 操作直接视为 launch-bound。
4. **提取小操作段**：以大计算和上述不可跨越事件为边界，在中间连续操作段枚举有限长度的相邻子串；大计算只作为前后定位信息，暂不自动纳入融合范围。段首、段尾允许缺少一侧大计算。
5. **合并重复实例**：当前用“有序操作精确名称/类型 + 已导出 shape/dtype/layout + model/context/phase/图模式”形成签名，同队列累计，step 变化断开邻接但允许跨 step 统计重复。暂不做名称族归一化，以免误删 tiling、维度或 dtype 信息；缺 metadata 的实例不与已知组混合。
6. **去重与排序**：同一调用在重叠候选中可多次出现，但候选耗时不能相加。相同覆盖实例的长短片段建立包含关系，保留可独立检查的子链。按重复次数、片段设备累计耗时、短操作数量排序并提供分项；不生成预计模型收益或可消除 launch 数的确定结论。

建议初始参数为片段长度 2–6、重复至少 2 次、输出最多 20 项，并允许调用方调整；这些是限制枚举规模的工程参数，不是硬件收益门槛。低于次数门槛的明确热点仍可通过第 3.1 节热点调用链分析。

```python
for queue in group_by_target_rank_device_stream(events):
    for segment in split_on_context_wait_unknown_or_ambiguity(sort_by_start(queue)):
        for run in small_op_runs(segment):
            for span in bounded_adjacent_spans(run, min_ops=2, max_ops=6):
                collect(signature(span), occurrence_refs(span), neighbours(span))
emit_ranked_hints()  # 只产生线索；不设置 dependencies_verified
```

### A.3 输出与 skill 接线

输出落在本轮 `evidence/workflow/round-N/fusion-discovery/`，包括 `fusion_hints.json` 和简短摘要。JSON 至少保存输入文件及指纹、解析器/规则版本、参数、覆盖情况、丢弃/未知事件统计，以及每个候选的：

- 稳定 ID、顺序操作、代表 shape/dtype、上下文、具体 kernel 名称及前后边界。
- 每队列的次数、各操作 duration 最小/最大/平均值与累计值、片段累计设备时间；明确分母和重叠限制，当前不输出 calls_per_step。
- 若干代表实例的原始事件引用及完整队列区间，不能只给聚合结果。
- `dependency_status=unconfirmed`、分类置信度和待确认项；不得由时间相邻写成 dependencies_verified=true。

统一入口及多路线索合并见第 3 节，工作账和实验交接见第 2.2、6.1 节。只需时间线提取时可单独调用 `discover_fusion_chains.py`。CSV 与 trace 可以交叉核对，但不能将同一设备任务叠加计数。

### A.4 离线验证与验收

先使用已有完整画像验证，无需起服务或占卡。验证适配器能从 trace 元数据和 CSV 提取相同目标的可比任务，检查单位、事件引用和覆盖差异；数据不全时输出不可用原因，不返回空列表冒充“没有机会”。

针对跨 rank/device/stream 交错、通信/同步插入、未知任务、时间重叠、上下文切换、不同 shape、重叠子串、损坏 trace 和重复输入建立小型 fixture，确认不跨边界、不重复计数。用历史画像人工回查代表片段的原始行和源码，确认实际顺序与输出引用一致。验收只证明候选提取正确；可融合性与收益仍分别按第 4–6 节确认。

## 附录 B：融合参考资料

| 资料 | 用途 |
| --- | --- |
| [融合方法](../../src/domain_agents/common/skills/tuner/operator-fusion-analysis/references/fusion-methodology.md) | 收益机制、瓶颈组合及退化风险 |
| [融合模式](../../src/domain_agents/common/skills/tuner/operator-fusion-analysis/references/fusion-patterns.md) | 常见组合、源码搜索词和核查要点 |
| [融合实践](../../src/domain_agents/common/skills/tuner/operator-fusion-analysis/references/fusion-practices.md) | 消费者追踪、计算顺序、权重映射和代码接线 |
| [配对性能记录](../../src/domain_agents/common/skills/tuner/operator-fusion-analysis/references/fusion-validation.md) | 双侧测量 JSON、校验命令和 trial 引用 |
