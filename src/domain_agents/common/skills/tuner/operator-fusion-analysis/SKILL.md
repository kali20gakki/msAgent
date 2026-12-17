---
name: operator-fusion-analysis
description: Compare elimination, caching and fusion for Ascend NPU hotspots with short operator chains, repeated copies, layout conversions, intermediate GM traffic or derived metadata. Trace producers and consumers, check existing API variants, assess benefits with fusion_candidate.py, and hand the selected candidate to the Kernel implementation and validation workflow.
---

# 算子融合分析

这个 skill 用于识别候选、估算收益和选择实现路径。输入可以来自 profiler、算子调用代码或用户提供的算子链。简报交给 Kernel 工作流，进入原型、回灌和实测。

**先完成分析检查点，再写候选实现。** 服务启动或画像等待期间可以查源码、准备原链参考和测量脚本；候选 kernel、wrapper 和接线（包括 scratch 原型）须等本页分析产物齐备且 `state next --to implement` 成功后再写。读取 skill 或检查脚本 --help 不等于已执行分析。

## 适用信号

- 连续小 kernel 的 launch 或 Host dispatch 占比高。
- 相邻算子之间写回又读回同一个中间 tensor。
- layout、RoPE、cast、quantization、mask 或 cache scatter 紧跟在主计算后。
- QKV、QKVG 或 shared-expert 路径存在重复 projection 或拼接。
- metadata、slot mapping、地址计算由多个逐元素算子组成。

没有未融合基线时只输出候选和待采集数据，不给出上线结论。

`fused`、`use_*_in_kernel=True` 等名称或参数只表示接口意图；确认融合必须进入实际加载的后端实现或读取对应设备画像。后端不在可读范围时记 unknown，不根据调用参数断言已融合。扩大融合范围可能增加资源压力，不能因为覆盖更多操作就断言收益高于局部融合。

源码中独立的 kernel 启动语句须如实列出，但“无 torch.compile 装饰”不能证明外层没有编译/图捕获；`torch.compiler.disable` 也不证明每个内部库调用最终产生几个设备任务。最终报告分别写源码调用、历史设备记录、当前模型实测，不用前两者代替第三项。瓶颈的正向判断和排除判断都需要实测依据，不能用假设带宽或可消除字节数排除 memory-bound。

历史 trace 只能证明该 trace 对应实现和负载下观测到的设备任务。它不能证明当前源码运行模式是 eager，也不能单独证明当前候选的 same-stream、同步安全或依赖已验证。`chain.json` 的 `dependencies_verified`、`side_effects_safe`、`same_stream` 和 `on_chip_feasible` 是分析者声明，不是脚本检测结果；逐项没有对应证据时省略声明，不得为了让脚本继续计算而填 `true`。历史实现与当前实现指纹不匹配时，只能支持历史段结论。

## 融合知识入口

- 需要具体操作方法时，读[融合实践](references/fusion-practices.md)：按需参考残差跨层使用、Q/K 计算顺序、SwiGLU 权重分片等改造要点，再对照目标源码核实。
- 选择收益机制或判断融合风险时，读[融合方法](references/fusion-methodology.md)，区分流量、下发、主计算吸收附加工作和通信重叠，并检查可能的负收益。
- 已选 residual/norm、SwiGLU、QK/RoPE、hybrid scale 或 dual affine 路径时，按需读[融合模式卡](references/fusion-patterns.md)对应小节，不必遍历全部模式。
- 记录融合候选的配对性能时，读[配对性能记录](references/fusion-validation.md)，按统一口径保存样本并运行校验器。
- 热点在生成或转换中间结果时，先查其上游 API 能否直接输出下游所需格式，按 [已有 API 替换检查](references/design-guide.md#已有-api-替换检查) 核对所有消费者和分支，再决定是否开发新 kernel。

## 实现前检查点（按顺序执行）

### 填表前核对字段含义

- `baseline.accuracy_checked`：通过填 `true`，明确失败填 `false`，未测则省略；不能用 `false` 表示“未检查”。未测不等于候选无收益，不能把补证任务记为 `no_gain`。
- `operators[].launch_us` 和 `estimate.fused_launch_us` 只填 CPU API/Host 下发开销。设备 CSV 的 Duration 只能支持 `baseline.kernel_us` 的设备计时，不填进 launch 字段；没有 Host 计时就省略。
- 没有成本证据时省略 `extra_device_us`，不能填 0。链外消费者未查全时省略物化声明，不填空消费者列表来计算删除写回。
- BF16 值转换为 FP32 本身是精确表示，不产生新的有效位。若仅删除该转换再做 ArgMax，需核对 NaN、并列值索引规则及中间修改；不能以“BF16 精度低”声称转换前后值不同。
- 逻辑流量按原始/候选逐次读取、写入清单核算：`t2` 的消费者读入若已计入一次，不能再以 ArgMax 读入名义重复累加。`bytes/duration` 不单独证明 bandwidth/reduction bound。

### 按热点、模式、时间线顺序核查

| 路线 | 输入 | 动作 |
| --- | --- | --- |
| 选中热点查调用链（hotspot） | Kernel 选中的热点及证据 | hotspot-op-attribution 定位实际源码，沿输入输出变量追踪上下游 |
| 模式找源码（pattern） | 模式卡、热点类别、实际源码 | 运行结构化模式检索，核查命中的函数/分支及已有融合 |
| 时间线找重复小操作链（timeline） | 逐次设备任务 CSV 或完整 trace | 同目标/rank/device/stream 提取重复片段，保留代表事件和边界 |

收到匹配当前实现的画像后，用 `scripts/discover_fusion_candidates.py --manifest discovery-manifest.json --output-dir <本轮>/fusion-discovery` 生成 `fusion_hints.json` 和 `summary.md`。统一脚本可提前生成全部线索；Agent 按以下顺序核查：

1. hotspot：先定位选中热点的实际调用及上下游；闭源后端使用接口、库版本和运行证据，不因缺底层源码直接拒绝。
2. pattern：对照已定位的源码分支检查模式及已有融合；未命中不撤销热点候选。
3. timeline：回查重复小操作链的代表事件，范围相同补证据，范围不同另列候选。

在 `source-evidence.md` 记录每条路线（hotspot/pattern/timeline）的检查状态、原因和证据引用；缺输入时记录原因，不要求遍历全部模式。不要扩展现有 `hotspots.json` schema 保存融合专属状态。没有热点账、直接提供调用链时，也按同一证据模板记录。此顺序不限制最终实验优先级。manifest、CSV/trace支持范围及候选合并规则见 [发现契约](references/discovery-contract.md)，示例见 [discovery-manifest.example.json](assets/discovery-manifest.example.json)。

在 `source-evidence.md` 中区分已检查的路线和 `discovery_sources`（支持相同完整操作实例及边界的来源）。两者不能互相复制：被拒绝的模式放在该步 reason，时间线仅覆盖布局子链时保留为 supporting evidence，不作为完整融合边界的合并来源。填写后交叉核对字段，避免正文已拒绝、来源字段仍写入。

三路产生的都是线索。只在具体操作实例及替换范围一致、有源码证据时合并并保留全部 `discovery_sources`；不能按名称/shape自动合并，也不能由时间相邻设置依赖已验证。每条来源标明 selected/rejected 及原因；被拒绝的模式、只覆盖部分操作的片段不写入该候选的 discovery_sources。热点调用链分析仍由 Agent 完成；脚本不自动建张量依赖图。接下来对选中候选执行同一套依赖、分块、收益与开发交接流程。

同一边界的不同实现是对照组，不是同一操作实例：original、historical、fused 等实验段分别保存线索，不合并进一个候选的 discovery_sources。报告中的“当前模型 kernel 数”必须有当前模型画像支持；源码与历史链条一致只能说明可能执行这些操作，无法确认当前图编译、dispatch 或布局下的设备组成。没有当前画像时，摘要、正文和最终交付都写 unknown，历史段数字注明历史，不在收尾改成确定结论。

分析产物统一写本轮 evidence/rNN/tuning/<candidate-id>/：source-evidence.md、chain.json、candidate.json、development-brief.md。发现和评估命令可合写 run.log，记录命令、原始输出和退出码；不新增核查状态文件。通过plan 选中机会的 `pre_edit_analysis` 引用这些产物；现有热点工作账继续只记录热点归因信息。

提交 plan 前若修改 chain.json 或它引用的证据文件，重新运行 fusion_candidate.py 并保留实际命令、输出和退出码，以刷新 candidate.json 的 evidence_files。分析任务也执行此步骤，不能仅依赖后续 plan 提交 发现过期哈希；评估后不再改已引用证据，必须修改时再次评估。

### 读取输入并建立证据

在 msagent 模型流程中，从本轮热点归因的 `hotspots.json` 读取选中项及其 profiling 报告、实际数据路径、实现指纹和源码入口。画像由 Kernel E 阶段委托 profile-agent 提供，本 skill 不另行启动采集。核对画像与当前源码、负载匹配；需要补采时向 Kernel 列明缺少的指标或调用信息，由原采集流程处理。直接接受用户给定调用链时，缺失热点/画像只记待测，不编造整网占比。

Kernel 状态机中，在 plan 的 `thinking.opportunities` 选中项填 `category: "fusion"`，并加入以下字段。新鲜画像时将 implementation 替换为本轮 `meta.working_fingerprint`，`results.profiled_fingerprint` 必须相同。复用前序过时画像（`profiling_source=reused_matching_verified_best`）时：implementation 与 `results.profiled_fingerprint` 填画像对应代码树的指纹，并必须额外申报 `dependency_files`——融合链依赖闭包（生产者、全部消费者、目标文件）的全部源码相对路径；引擎用快照逐文件 diff 裁定上轮改动与依赖闭包是否相交，相交、缺字段或画像树无快照可比即须重新采集。下列路径及 chain 内引用相对 `<workspace>/evidence/`，运行评估时显式将 `--evidence-root` 指向该目录。提交后按轮次保留证据，不能覆盖已提交文件。

```json
{
  "pre_edit_analysis": {
    "route": "fusion",
    "implementation": "sha256:...",
    "source_evidence": "r01/tuning/H1/source-evidence.md",
    "development_brief": "r01/tuning/H1/development-brief.md",
    "chain": "r01/tuning/H1/chain.json",
    "assessment": "r01/tuning/H1/candidate.json",
    "dependency_files": ["vllm_ascend/ops/rotary_embedding.py"]
  }
}
```

为该候选按 [source-evidence 模板](assets/source-evidence.template.md) 建立记录：

1. 从热点 kernel/shape 查实际模型调用、wrapper、后端及加载链，记录函数和行号；报告排名或时间线先后不证明依赖。
2. 沿输出变量追踪参数传递、返回、对象字段、容器保存和原地修改；进入被调用函数检查实际读取和状态。view/slice/reshape 继续追踪，必要时在小输入原调用中记录 device、storage pointer、offset、shape、stride、element size 核对共享区域及生命周期。指针不同的 copy 仍有值依赖，不可漏掉。例如多行 packed 输入 split 后的切片可能非连续，reshape(-1) 会复制；记录实际 stride 和原调用的 storage 检查，不能因源码没有 clone 就当作 view。CPU 小输入可核查布局，但不能据此宣称 NPU kernel 数。
3. 列逐区域的生产者、全部旧值/新值消费者、范围内外位置和保留写回；为候选列外部输入/输出。依赖路径离开候选后又返回时，不用普通单 kernel 跨过外部工作。自定义算子/图外状态未知时留缺口。
4. bound 分类只在取得实机带宽、计算或等待证据后给出，记录来源及适用 shape/图模式；仅有耗时 CSV 时可记 unknown。不得从算子名称或 AI Core 总利用率直接判定。小 tensor、短耗时、bytes/duration 算出的低有效带宽也不能单独证明 launch-bound；还须检查 Host 下发、图回放及关键路径等待证据，否则记 unknown。确认 bound 不要求 simulator；需判互补时另写具体分块、执行单元、缓冲和同步。
5. 实际运行评估脚本后，将证据及产物路径写入 `source-evidence.md` 和plan 选中机会的 `pre_edit_analysis`。unknown bound 不阻止证据充分的流量消除分析。

### 判断范围及实验优先级

生产者/消费者按具体张量和字节区域建立，不能按算子名称或时间相邻建立。每个输出分别检查消费者，消费者的其他输入也检查来源和就绪条件。多消费者时，只融合 A→B 而 t 仍供外部 C 使用，须保留 t 写回，只能计算 B 的读入消除；全部消费者纳入边界也须证明 tile 兼容、无额外全局同步及所有外部输出保留。别名/原地修改涉及原值与新值时，先核查 RAW/WAR/WAW。具体情形见 [设计指南](references/design-guide.md)。

先按目标 shape/dtype/图模式用证据判断各操作的瓶颈，再决定实验优先级：两个 compute-bound 且竞争同一资源、没有计算消除等机制时通常不优先；memory-bound + compute-bound 可优先分析资源互补，但必须证明合法 tile/流水可重叠且不破坏 tuned 主计算；两个 memory-bound 重点看实际可删流量；launch-bound 须核对生产图是否已经摊销下发。无收益机制、保留物化抵消节省、tile/grid 冲突、spill/并行度退化、失去调优库 dispatch 或原路径已融合时停止/缩小候选。语义不合法拒绝，证据未知先补证，实测退化回退；不按瓶颈标签直接保证收益或给脚本编造加分。详见[融合方法](references/fusion-methodology.md)。

本技能的收益与依赖分析是编码的前置产物，不是实现完成后的补写报告。加载技能后先完成以下检查点；预算不足时保存已完成分析和缺口，不直接跳到写 kernel。

1. 落盘 `source-evidence.md`：实际调用点、选择与拒绝的边界、生产者/消费者/链外输出、别名/原地状态、stream/sync、数值舍入和 tile 预算。原始 kernel 组成尚未采集时写 unknown，不依据源码注释假定数量。
2. 落盘 `chain.json` 并实际运行本技能的 `scripts/fusion_candidate.py`，保存 `candidate.json` 和脚本命令/退出码。不得手工编造脚本输出，不得复制示例中的 true/测量值。缺少 Host 下发、带宽、成本、频次时省略字段，让脚本输出 null/待测状态。数值按输入契约填写 provenance；历史片段只能作参考，不能将其中几个 kernel 的均值相加冒充当前链条基线。融合后总耗时下降不能证明额外成本为 0。
3. 按模板落盘 `development-brief.md`，先列当前源码、历史画像、当前模型三类结论，再解释依赖判定、逻辑 GM 分项、Host/设备收益假设与成本风险，列出已有 API 核查、实现路径、测试与回退。摘要沿用该证据范围；源码分别调用不证明当前设备尚未融合，时间线间隙也须关联下发/等待证据后才能归因。不把“kernel 数变少”直接等同于收益。
4. 读取 `feasibility` 决定能否进入原型。约束不满足时调整边界，可行性待确认时补对应证据。可行性通过后，用收益估算安排实验顺序。遇到 `measure-first`，在简报列出待测项，登记后在同一任务内补原链基线、做最小原型并配对实测。低分候选也可以试验。

收益核算前检查读取范围：脚本假设每个消费者完整读取该项 `bytes`。同一 packed buffer 的 Q、K 等互不重叠切片，应按有证据的字节范围分项，重叠别名不得重复计入；无法分项时先记模型不适用，不把算错的数字解释成“上界”。用原始与融合读写清单的差额交叉核对脚本结果，不一致先修正输入。源码注释中的 kernel 数不是实测，reshape/contiguous 可能额外复制，须保留 unknown 到采集确认。由配置推导的调用次数只能作为明确标注的情景假设，不填成冻结 workload 的实测频次。

归约轴须沿真实调用逐步推导：记录每个 reshape/view/rearrange 前后 shape、stride、归约分组和 scale 粒度，不用投影总宽度替代前一操作的归约宽度。即使 view 不下发 kernel，也可能改变后续归约分组；前后分组不同的融合需明确数据汇聚/同步与同时存活 tile，不能套同一行的 norm+quant 模板。流量差额同时计入权重、scale、辅助输出，未证明可删除的写回在两侧保留；子项之和、总差额和脚本建模范围必须一致。

分块草案必须给出归约分组和地址公式。例如 Q 宽 H×D、每 head 做 norm，逻辑行应为 `(token,head)`，输入地址为 `token*row_stride + q_offset + head*D + d`，只沿 d∈[0,D) 求和；读取整段 Q 时也须 reshape 为 `[H,D]` 后沿 D 归约。不能一处写按 head 的 D 归约，另一处却对 H×D 求和；索引或当前 stride 未确认时在设计中显式留参数/缺口，不声称可直接开发。

评估输入还须列 `outputs` 和 `resources`（见输入契约）。最终 q_norm、k_norm、原样 v 等只要被边界外 kernel 读取，就必须保留写出。开发新 kernel 或引入额外缓冲时，按每种资源列同时存活的缓冲、元素类型、padding、复制份数及保留空间，并核对容量来源。直接复用 API 时，用 `resources[].kind=existing_api` 引用接口契约及目标设备、shape、图模式下的运行证据。缺少对应证据时省略 `on_chip_feasible`，先补证再继续。

交付前用同一份操作清单核对 source-evidence、chain、收益账和摘要：view / 可能复制的 reshape / 实测设备任务分别记；`operators` 可描述逻辑操作，长度不能当设备 kernel 数。完整布局边界须包含已确认的复制，不能前文识别复制、后文只算 Cat。对每个输出反查链外消费者，逐项核对保留写；对每个已融合判断核对实际后端证据；范围更大只代表候选不同，不保证更快。发现矛盾先修正并重跑评估，再交付。

提交前逐句搜索 `eager`、`当前已融合/未融合`、具体 kernel 数、bound 标签和“已验证/可融合”：确认每句话标明证据属于源码、历史 trace 还是当前模型。检查 `chain.json` 的每个 `true` 声明能在本轮 source-evidence 中找到同一实现、shape 与执行上下文的依据；历史 trace 与当前源码不匹配时，不得用历史 stream 或任务顺序证明当前 `same_stream`。最后对照 candidate 与简报，确保 unknown、needs-evidence 和收益数字一致；报告正文、表格、摘要任一处矛盾都先修正并重跑脚本。

检查点齐全且准入结论允许后，继续当前 Kernel 的算子改测和模型回灌。在隔离副本中实现选中方案，按简报执行真实调用对齐、算子计时、设备任务组成核对和整网对照。已有 API 替换直接验证实际接口和生效分支。仅分析任务以简报交付。保留或回退由 Kernel 的模型评测和判定流程负责。

每轮 plan 只选一个融合候选，不借用缓存任务的 ID 修改另一条操作链。实测退化时走 local_failed_rollback，不属于 out_of_scope。性能结论使用同一 harness 的双侧测量：同 shape/dtype/stride、设备/软件、图模式、计时范围、分配、预热和同步。msprof op 的 kernel replay 数字只能和同方式采集的原链比较，不能除以模型 trace 的几项平均耗时；eager 墙钟不代替生产图时间。配对 JSON 和 implement 字段见[配对性能记录](references/fusion-validation.md)。

## 工作流

1. 记录模型、硬件、dtype、shape、layout、调用链和未融合基线。
2. 按 [输入与评分契约](references/input-contract.md) 整理 chain.json，再用 `scripts/fusion_candidate.py` 校验证据、计算分项收益和候选优先级。可融合性依赖真实源码/trace 与张量消费者证据，不能用时间相邻代替；未知数据留缺口，禁止编造 true/0。
3. 按 [references/design-guide.md](references/design-guide.md) 写融合边界、输入输出 contract、启用条件和 fallback。
4. 选择已有融合 API、HFusion、Triton 或 AscendC。优先复用已有 API，不能满足 contract 时，由 Kernel 角色按 [开发交接模板](assets/development-brief.template.md) 在授权隔离源码内开发 kernel、wrapper 与 fallback。先以原始真实调用作为参考并写目标 case、完成构建和全集精度；可运行后交 ops-performance-tuning 继续优化。轻量链采用 glue-waste-elimination 机制 B；GEMM/projection 不套该机制，需对应 DSL 开发能力与独立片上预算证据。
5. 实现后分别验证 bit/容差一致性、kernel 级性能、端到端性能、JIT/warmup 和动态图形回放。

实现中先测公开 wrapper 的真实路径：eligibility 必须实际接入 dispatch，不能只单测判断函数；非 contiguous 测试应检查真实 stride，不能使用还原原布局的双重转置冒充。合法未支持输入走原实现，非法/空输入按原 contract 保留错误行为。容差来自独立参考/已有工程标准；不能为通过测试临时放宽。

每个 NPU 测试进程先设置当前 logical device，再在该设备创建输入、stream/event 和编译/执行 kernel。保存原始 stdout/stderr 与退出码，管道使用 pipefail，不能用 grep/tail 的成功掩盖测试失败。精度未通过时停止性能测试；device exception 先核对设备/stream/地址与边界，不能反复盲跑。修复失败要留负结果并回退。

## 强制交付

每个候选必须包含以下字段。

- `chain` 和融合边界
- 原始 kernel 数、launch 时间和中间 tensor 字节数
- 估算节省项和可能的额外成本
- model/hardware/dtype/shape/layout eligibility
- 输出 layout、cache/scale 写入和数值顺序约束
- fallback、错误输入行为和验证矩阵
- kernel 级与端到端 benchmark 计划

## 运行脚本

```bash
python scripts/fusion_candidate.py chain.json --evidence-root <证据引用基目录> --output candidate.json
```

`chain.json` 是与框架无关的 JSON，示例见 `assets/chain.example.json`，格式见 `assets/chain.schema.json`。引用的证据文件须先落盘；CLI 检查非空文件并记录 SHA256，缺失即报错，不生成新结果。相对路径默认从 chain.json 所在目录解析，也可用 --evidence-root 指定。文件存在和 provenance 声明不等于内容正确，仍需人工核对。示例中的 example-only 是占位，不能直接作为实验证据。脚本使用标准库校验字段、类型、有限非负数和跨字段引用，不导入 torch、triton 或 torch_npu。旧的部分输入仍可分析，但证据不齐不评分；未知字段或错误引用会报错，使用新版示例迁移。

输出 candidate.json 与人工填写的 development-brief.md 一起交接，不能把评分 JSON 当成完整设计或采用凭证。`needs-evidence` 补融合约束证据，`reject` 处理已知不安全条件/失败基线，`measure-first` 补测量或做小范围实验；任何分数都不能跳过精度、实际 kernel 组成/加载检查和同口径 E2E 验证。Kernel 不执行整网精度测试，须按角色范围披露未测项。
