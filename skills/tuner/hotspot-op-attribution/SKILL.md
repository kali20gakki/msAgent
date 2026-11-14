---
name: hotspot-op-attribution
description: >
  从整网 profiling 的热点算子候选清单出发，完成算子源码归因与调优准入（Tuner G 阶段）：
  候选核验落盘 → 优化能力映射（Operator skills + Tuner 自有机制 skill + cannbot-skills MCP
  三来源，归因前强制，一切候选不做类型预排除）→ kernel 级源码定位（vllm-ascend / vllm /
  CANN ops-* / torch_npu / 模型仓及第三方库 / torch 原生）→ 准入判断（CANN 源码克隆询问仅在
  TOP1 候选为 CANN 算子、即将进入本轮算子优化时才执行，归因阶段不问）→ 实际调用
  shape/dtype 交接。能力边界：Tuner 循环对模型定位出的热点一律先做能力映射——Operator
  （ops-performance-tuning，含 SHMEM/MC² 通算融合）、Tuner 自有机制（glue-waste-elimination /
  triton-pattern-cards / 套件生成器）与 cannbot（cannbot_search / cannbot_read_skill /
  cannbot_read_file 检索 ops 与 graph 类目）三来源任一覆盖即可进入优化，覆盖通信类
  （通算融合/卡间流水）、搬运类浪费（缓存化/图融合/kernel 调优）等算子级问题；仅三来源
  均不覆盖的发现（纯策略层通信、调度/Host 类）识别告知、走 N 路径。当拿到 profiling
  热点数据需要定位算子源码、判断候选能否优化、决定调优准入顺序时使用。
keywords: [hotspot, attribution, admission, 归因, 准入, operator, cannbot, capability, source, tuner, g-stage]
---

# 热点算子归因与调优准入（Tuner G 阶段）

## 运行环境与技能读取接口

本技能同时供旧 msagent Tuner 和独立 CC Kernel 使用，先根据调用入口区分：

- **旧 Tuner 会话**：使用底座注册的 `get_skill(name=..., category=...)`；阶段、准入与产物校验由原控制面负责。
- **独立 CC Kernel**：通过原生 `Skill` 调用 `role-skills:<id>`（例如 `role-skills:ops-performance-tuning`），或用 `Read` 读取本次插件内对应 `SKILL.md`。当前没有注册 `get_skill`/`fetch_skills`；不能照搬旧接口。只使用本次显式装载的技能，脚本与参考资料相对各技能目录解析。
- **cannbot 外部 MCP**：是单独部署的服务，不是 `get_skill` 的一部分。本文的 cannbot 工具简名在当前 CC 配置对应 `mcp__cannbot-skills__cannbot_list_skills` / `mcp__cannbot-skills__cannbot_search` / `mcp__cannbot-skills__cannbot_read_skill` / `mcp__cannbot-skills__cannbot_read_file`；按实际工具 schema 传 `category`/`keyword`/`name`/`path` 等命名参数。缺服务时说明覆盖缺口，不能声称已完成该来源检索。

下面关于 `round-N/hotspots.json`、AT 门禁与 `tuner resume` 的说明仅适用于旧 Tuner。独立 Kernel 从冻结 brief 与授权证据读取热点，归因作为 evidence 保存并按域协议交付；不得为了套用本文旧产物而启动旧控制面，也不能宣称旧门禁已在独立会话生效。

## 定位与能力边界

消费本轮热点候选清单（`round-N/hotspots.json`），产出可进入算子调优的**单个**算子及其
完整交接信息。本 skill 是**归因方法的权威**——怎么排序、怎么定位源码、怎么做能力映射；
**它不决定流程走向**：下一步去哪个阶段、本轮是否放行，由控制面的阶段谓词判定。

> **哪些规则已由代码强制，哪些还没有**（区分清楚才知道能不能依赖它）：
>
> | 规则 | 状态 |
> |---|---|
> | 候选清单的字段与词表（`round` 整数、`op` 而非 `name`、`score_pct` 必填、selected 须有 `source_path` 与非空 `shapes_topn`、一轮只允许一个 selected） | **已强制**：`state/schema.py` 的 `validate_hotspots`，AT-1 门禁消费；不合规时 `tuner resume` 会逐项报错并拒绝放行 |
> | 一次一个算子 | **已强制**：同上（多于一个 selected 判非法） |
> | 候选重复准入须有新证据 | **已强制**（10-30 ③刀）：AT-4 读 `readmission_ok`，由控制面 freeze 从 run 级拒证档案 `state/rejected_ops.json` 算出——上一轮 rejected 的算子被重选为 selected 时 AT 门判转次候选（`NEXT_CANDIDATE`），交接文本带命中名单。例外两类拒因可复活：`reject_env_or_build`（拒因在案机器可判，结转进池的 `reject_detail` 失败尾行即复活判断素材，#51）与 `reject_below_threshold`（2a 杠下不丢档：结转进池的 `reject_facts` 带实测读数与 patch 定位，基线重建/占比变化 >2pp/新 shape/换量具即新证据，可直接 select 复活重测）；禁令开关落 e2e_config.yaml tuning 节 `candidate_readmission_ban`（默认开，调试期可关）。弧内 attempt 在 op 层自环、不经 AT 门，不在禁令面内 |
> | 三来源能力映射 | **尚未强制**：`capability` 字段不在校验的必填集内。同样靠纪律守 |
>
> 凡标"尚未强制"的，执行者漏了不会有任何机制发现——这类比已强制的更要当心。

**优化能力三来源（重要，归因前先做能力映射）**：Tuner 循环的算子优化能力来自三个来源
（Operator skills + Tuner 自有机制 skill + cannbot MCP），任一来源覆盖候选即可进入调优
（见第 2.2 步能力映射）：

| 能力来源 | 覆盖范围 | 读取方式 |
|---|---|---|
| Operator（msagent skills，Tuner 显式消费清单） | `ops-performance-tuning` 主流程（AscendC / CATLASS / Triton-Ascend / TileLang-Ascend / PyPTO / SHMEM·MC² 通算融合） | 旧 Tuner：`get_skill(name="ops-performance-tuning")`；CC：`Skill(skill="role-skills:ops-performance-tuning")` |
| Tuner 自有机制 skill（tuner 类目） | `glue-waste-elimination`（搬运浪费双机制）、`triton-pattern-cards`（Triton pattern 卡片库）、`operator-performance-suite-generator` / `operator-accuracy-suite-generator` 补充 | 按上节运行环境读取同名技能；CC 原生 ID 为 `role-skills:<id>` |
| cannbot-skills MCP（`mcp:cannbot-skills:*`） | ops 类目全部算子优化 skill（性能优化 / tiling / 流水分析 / 最佳实践 / 精度调试 / MC² 通算融合等）+ graph 类目 `ge-fusion-pass-skill`（GE/CANN 自定义融合 pass，融合消除冗余搬运）；随 cannbot 仓库演进，**以检索结果为准、不硬编码清单** | `cannbot_list_skills(category="ops")` 总览 → `cannbot_search(keyword, category="ops"/"graph")` 检索 → `cannbot_read_skill(name)` 读全文 → `cannbot_read_file(path)` 读参考文件 |

**准入判定只看能力映射，不做发现类型预排除**——Tuner 的核心逻辑是对模型定位出的全部热点，
用 Operator + Tuner 自有机制 + cannbot 的优化能力逐个优化：

| 发现类型 | 处置 |
|---|---|
| 算子类候选（常规计算 kernel） | 能力映射通过即进入归因与准入（本 skill 主体） |
| **通信类热点——可落到算子级的部分**（集合通信+计算融合 MC²/SHMEM、通信 kernel 的卡间流水/通算演算、MoE Dispatch/Combine 等） | **能力映射通过即进入归因与准入**：Operator 的 SHMEM·MC² DSL + cannbot 的 `ascendc-mc2-best-practice` / `ascendc-perf-optimize` Step 2 卡间流水（适用条件即通信类算子） |
| **搬运类算子浪费**（Transpose/Slice/Concat/Contiguous 等的冗余搬运） | **默认进入归因与优化**（不再识别即止），三条优化路径均可用：①调用方消除/缓存化（机制路由与实现纪律见 `glue-waste-elimination`）②图融合消除（cannbot `ge-fusion-pass-skill`，融合/拆分子图减少中间搬运）③kernel 级调优（Transpose/Concat 本身也是算子，走 ops-performance-tuning） |
| **纯策略层通信**（并行策略/通信域/链路配置问题，非算子级）、**调度/Host 类**（下发阻塞、Host 同步等待） | 各来源均无算子级优化能力 → 属 N 路径（F0 分流），本 skill 仅二次确认标记 `not_handled`，交付说明中告知方向性建议 |

## 前置输入

| 输入 | 来源 | 缺失时处理 |
|---|---|---|
| 候选清单 `round-N/hotspots.json` | F0 落盘（字段契约见下"落盘字段契约"，候选 status=pending） | **先回 F 补齐落盘再归因**——禁止只凭对话记忆开始归因 |
| profiling 分析件 | E 阶段 `round-N/profiling/`：`op_statistic.csv`（AI_Core 算子聚合，**零通信行**）+ `kernel_details.csv`（全量 kernel 明细，含 Core Type=COMMUNICATION 的通信 kernel）+ `api_statistic.csv`；`operator_details.csv` / `communication.json` / `communication_matrix.json` / `step_trace_time.csv` 在场时同为分析输入（通信耗时与 Computing/Communication/Free 三桶的数据源） | 缺件回 E 补采/补解析 |
| vllm-ascend 源码树 | `pip show vllm_ascend` 的 Editable project location | 询问用户 |
| vllm 上游源码树 | `pip show vllm` 的位置（含 `model_executor/models/` 模型实现层） | 询问用户 |
| CANN ops-* / torch_npu / 模型仓及第三方库源码 | A 阶段输入、用户对话，或 TOP1 选中时按第 3 步询问获取 | 无则按第 3 步准入规则处理 |

## 分析实验沙箱（编排器会话专用）

**适用面**：本节只对编排器 ATTRIBUTION 会话（analyst 角色）有效——那里有 `analysis_run`
通道。skill 线的 G 阶段交互会话没有该通道，分析计算直接在会话里做。

编排器会话里 `analysis_run` 起 CPU 沙箱跑自己写的分析脚本：**读侧开放整个 run 目录**
（E 阶段全部交付件按相对路径自由读入），写侧只在沙箱，无 NPU（`torch_npu` 初始化即败
是设计形态）。典型用途：

- **敏感性验算**：换聚合口径（按 total time / 按出现次数 × 均值 / 只看计算桶）重排
  TopN，看候选顺位稳不稳——顺位敏感本身就是要写进交付说明的发现。
- **占比重算**：op_statistic（零通信行）与 kernel_details 的 COMMUNICATION 行合并
  重算计算/通信/搬运时间分布，核对第 2 步的分布结论。
- **手搓解析 roofline**（kernel 类候选的 Bound 预判）：
  - FLOPs/bytes 从**真实调用 shape/dtype 推**（第 4 步交接的那些值）；per-family
    公式（GEMM `2·M·N·K`、reduction 逐元素访存 `~N` 等）是**待验启发式**——与
    msopprof 实测 bound 判读冲突时以实测为准；
  - 峰值算力/带宽的**取数规则**：优先官方 SoC 规格（产品文档）；交互会话或验证窗
    可跑 `msnpureport` 读实测（注明频率态）。**没有可靠来源就不臆造数值**——把
    公式、shape、假设写全交出去，峰值参数留给有来源的一侧补；
  - 结论标注「解析推演」，入池 `score_pct` 仍须引自控制面采集件。

**主权纪律**（与角色说明同一条）：沙箱产物是辅助证据——沙箱结论与排行冲突时写
key_findings 或 ESCALATE，不得静默改序；测量与 NPU 实验不经沙箱，也不要用沙箱
复刻测量（复刻口径与基线不可比）。

## 第 1 步：候选清单核验

打开 `round-N/hotspots.json` 核对（F0 未按 schema 落盘则先引导 F 补齐）。归因过程中为每个
候选补齐归因字段：`attribution`（调用链一句话）、`attribution_status`
（`located` / `no_source` / `unlocated`）、`capability`（能力映射结果，见 2.2）、`disposition`
（`candidate` 算子类 / `not_handled-out_of_tuning_scope` 非算子类与搬运浪费（历史产物中的
`not_handled-non_operator_scope` 视为等价）/ `exhausted` / `blocked`）。

**字段纪律（勿混用）**：`disposition` 表达**分类处置**（上列四值，所有候选必填）；
`status` 表达**循环状态**（`selected` / `pending` / `exhausted` / `blocked` /
`under_threshold`〔杠下降级，控制面结转写入，保留勿改写〕，仅 candidate 类
填写，not_handled 类 status 置 null）——两者正交，禁止用 `status` 表达分类处置或用
`disposition` 表达循环状态。

## 第 2 步：逐候选分类与归因（全部候选都要分类）

### 2.1 分类（先分类再深入，避免无效归因）

对每个候选按上方边界表分类：**一切候选（算子类、通信类可算子级部分、搬运类浪费）先进入
2.2 能力映射**——映射通过的进入 2.3 深入归因；仅纯策略层通信/调度/Host 类（能力映射前即可
按边界表判定无三来源能力）确认标记 `not_handled`（F0 分流的二次确认）。

### 2.2 全部候选：优化能力映射（Operator + Tuner 自有机制 + cannbot 三来源，归因前强制）

**归因/准入前必须先确认"这个候选能否被现有优化能力覆盖"**——禁止未经能力映射就直接判定
候选可优化或不可优化，也禁止按发现类型（通信/搬运）预排除。三来源读取顺序：

1. **Operator 侧**（Tuner 显式消费清单）：按上节接口读取 `ops-performance-tuning` 确认主流程
   DSL 覆盖（AscendC / CATLASS / Triton-Ascend / TileLang-Ascend / PyPTO / SHMEM·MC² 通算融合）。
2. **Tuner 自有机制 skill**（tuner 类目）：`glue-waste-elimination`（搬运浪费双机制：静态输入
   物化提升 + 小算子链融合）；`triton-pattern-cards`（Triton pattern 卡片库）；
   `operator-performance-suite-generator`（多 shape 性能地图）与
   `operator-accuracy-suite-generator`（组合精度套）为基线/精度阶段的补充能力。
3. **cannbot 侧**（MCP 工具，按需检索 ops / graph 类目）：

   ```bash
   cannbot_list_skills(category="ops")                  # 能力总览（name + 一句话描述）——从这里开始
   cannbot_search("<DSL/算子类型> 优化", category="ops")  # 如 "triton"、"AscendC tiling"、"流水分析"、"MC2"
   cannbot_search("融合", category="graph")              # 搬运类浪费的图融合路径（ge-fusion-pass-skill）
   cannbot_read_skill("<命中的 skill 名>")               # 读全文确认适用性（输入/触发条件/优化方式）
   cannbot_read_file("<skill 引用的参考文件路径>")        # 需要更细的参考（tiling 模型/案例）时
   ```

   **不硬编码 skill 清单**：cannbot 仓库随版本演进（wheel 内置全库，`CANNBOT_SKILLS_DIR`
   指向工作树时 git pull 即更新）——能力以 `cannbot_list_skills` 总览与 `cannbot_search`
   命中为准。**检索带 `category`**（"ops" 为算子优化主类目；搬运类浪费的图融合路径在
   "graph" 类目）；通信类候选优先检索 MC2/通算融合/卡间流水关键词。

**映射判定与落盘**：每个候选记录 `capability` 字段——`operator:ops-performance-tuning` /
`tuner:<skill名>`（如 `tuner:glue-waste-elimination`、`tuner:triton-pattern-cards`）/
`cannbot:ops/<skill名>`（或 `cannbot:graph/<skill名>`）/ `both` / `none`：

- `operator` / `tuner` / `cannbot` / `both` → 候选成立，进入 2.3 源码定位；映射结果随交接传递
  （H–L 阶段执行：Operator 主流程为准，命中的 Tuner 机制 skill 与 cannbot 优化 skill 作为
  机制/策略来源参与 Bound 判定后的机制选择与单变量迭代）
- `none` 且属纯策略层通信/调度/Host 类 → 按边界表处置（not_handled，N 路径）
- `none` 但有可改源码 → 记 `exhausted`（无可覆盖的优化能力），向用户说明已检索的
  Operator/Tuner/cannbot 能力清单后跳过

### 2.3 算子类候选：kernel 级源码定位

以 profile 中的算子名/kernel 名（op_statistic 的 OP Type / kernel_details 的 kernel 名）为键，
在**所有可能的来源**中检索调用链：

| 来源 | 典型内容 | 检索方式 |
|---|---|---|
| vllm-ascend 仓 | `csrc/<域>/<算子>/` AscendC 实现 + `vllm_ascend/` Python wrapper（`torch.ops._C_ascend.<op>` 调用点） | grep 源码树 |
| vllm 上游仓 | `vllm/model_executor/models/` 模型实现层的算子调用、vllm 内自定义 op 与 Triton kernel | grep 源码树 |
| CANN ops-* 仓（内置算子） | ops-nn / ops-transformer / ops-math / ops-cv 按算子名组织的 op_host + op_kernel | 需源码（TOP1 选中时才询问，见第 3 步） |
| torch_npu | NPU 适配层原生算子（`npu_*` 系列，如 npu_grouped_matmul） | site-packages 源码 |
| 模型仓自带算子 | 模型 repo 注册的 custom ops / 自定义 kernel | 按模型路径与 import 链检索 |
| 第三方库 | MindSpeed / msModelSlim / transformers 等 | 按 import 链与 site-packages 检索 |
| torch 原生（ATen） | 标准 torch 算子经 NPU dispatch 的实现 | 一般无 NPU 侧可改源码 → 记为不可调 |

```bash
grep -rln "<算子名>" <vllm-ascend-root>/vllm_ascend/ <vllm-root>/vllm/ | head
ls <vllm-ascend-root>/csrc/*/<算子名>/ 2>/dev/null
```

- 闭合链：Python wrapper / 模型实现调用点 → kernel 实现；确定**来源仓**与**后端**
  （triton、torch、tilelang、ascendc、catlass 等）
- **调用点行号以 profiling 反查为准**，任务书/历史信息中的行号需验证（版本会漂移）
- **源码不可得 / 未定位的候选必须显式告知用户，禁止静默跳过**，分两类处置：
  - **已知无源码**（torch 原生 ATen、闭源库）：向用户说明"热点 `<算子>`（占比 x%）属 `<来源>`，
    无可改源码，不可调优"，标记 `exhausted`
  - **检索未定位**（七类来源均未找到调用链）：向用户说明算子名、占比与**已检索的来源清单**，
    询问用户是否知道来源或能否提供源码；用户提供后重新归因，仍无法定位才按 `exhausted` 记录

### 2.4 搬运类候选：浪费定性 + 调用方定位 + 优化路径路由

对 Transpose / Slice / Concat / ConcatD / Contiguous 类候选，能力映射（2.2）通过的按以下
流程归因并路由优化路径：

1. **规模与 shape 定性**（op_statistic / kernel_details）：换算**每 step 频次**（调用次数 ÷ 窗口
   step 数）。每 step 恒定次数 + shape 恒定（且维度像权重而非激活，如 `(4096,4)`）= 疑似
   **权重/常量类静态 tensor 重复搬运**
2. **Host 侧痕迹交叉**（api_statistic.csv）：`Transpose_Tiling`、`aclnnContiguous`、
   `aclnnInplaceCopy` 的调用次数——transpose view 被 `.contiguous()` 物化会留下双份痕迹
3. **调用方定位**（对能力映射通过的候选必做）：沿调用链定位产生冗余搬运的 Python 调用方
   （vllm-ascend / vllm 模型实现层 / 模型仓），确定可消除的层级——与 2.3 的源码定位同法
4. **优化路径路由**（按定性结果选择，均按 H–L 主流程执行，`waste_hint` 与
   `optimization_route` 落盘）：
   - **调用方消除/缓存化**：静态 tensor 重复搬运 → 在调用方做缓存/预处理——
     回灌走 vllm/vllm-ascend Python 层路径
   - **图融合消除**：多个相邻搬运/转换 → cannbot `ge-fusion-pass-skill`（GE/CANN 自定义
     融合 pass，融合/拆分子图减少中间搬运）
   - **kernel 级调优**：不可消除的搬运算子本身 → ops-performance-tuning 主流程
     （Transpose/Concat 也是算子，正常走 Bound 分析与单变量迭代）

定性结论落盘：`disposition: candidate`（能力映射通过）或 `not_handled-out_of_tuning_scope`
（仅当映射为 none），`waste_hint` 记录定性（如"疑似权重每 step 重复转置"）。

### 更新候选清单

每个候选补齐：来源仓/后端、归因结论、capability（能力映射结果）、（搬运类）waste_hint 与
optimization_route、disposition。

## 第 3 步：准入排序与 TOP1 选中（CANN 询问时序）

**准入规则**：算子类候选（能力映射通过）**只要预估整网收益 > 0% 即可进入优化**——不设噪声带
或其他收益下限作为准入/降权门槛；预估无收益（≤0%，纯等待/表象类）才不进入。

**排序规则**：准入后的候选按"占比 × 可改性 × **E2E 收益预期**"三维排序：

- **E2E 天花板预估（必做，写入 selection_rationale）**：预估天花板 ≈ `score_pct × 预期算子收益`
  （如预期 1.5–2x 优化则减半）。天花板**只用于排序优先级与预期管理**（同可改性下高天花板
  优先），**不作为排除或降权依据**；低天花板候选照常参与排序，仅在 rationale 注明
  "单轮 E2E 复测可能难以单独测出该收益（宜多机制累积或多轮合并验证）"；
- 有源码候选优先于需外部获取源码的（CANN 内置候选正常参与排序，标记
  `needs_external_source: true`，**排序与归因阶段一律不询问源码获取**）。

**TOP1 选中后**：取排序第一的候选准备进入本轮 H 阶段——**仅当 TOP1 是 CANN 内置候选时**，
先执行**预授权状态强制判定**，再走源码获取时序。

### 预授权状态强制判定（先于下方四条分支，禁止跳过）

**禁止凭会话记忆断言"是否预授权"**——长会话中记忆会漂移（实战事故：会话早期读到
`cann_auto_clone: true` 并确认"已授权"，数小时后处理 TOP1 时自我怀疑成"默认 false？"，
违反预授权向用户多余询问并终止了无人值守循环）。**必须现场读取 B 阶段落盘的确定性事实源**：

```bash
python3 -c "import json; r=json.load(open('baseline/resolved.json')); t=r.get('tuning',{}); print('cann_auto_clone =', t.get('cann_auto_clone'), '| value_source =', r.get('value_source',{}).get('tuning'))"
```

- `cann_auto_clone = True` → 已预授权，走第 2 条（不再询问）
- 字段缺失 / `False`，且 `round-N/hotspots.json` 无 `cann_clone_grant` 对话授权记录 → 未预授权，走第 3 条
- **对话中用户显式授权/拒绝后，立即将决定落盘**到 `round-N/hotspots.json` 的 `cann_clone_grant`
  字段（granted/时间/原话摘要）——后续轮次判定一律以产物为准，同样禁止凭记忆
- 判定结果与证据（字段值 + value_source）写入本轮 hotspots.json，作为审计留痕

### 源码获取时序

1. 用户已提供 CANN/cann-ops 源码仓 → 直接用（repo/branch/commit 记入 scope）
2. 未提供但已预授权（上方强制判定结果为 `True`，或 hotspots.json `cann_clone_grant` 记录）→
   **不再询问，直接自动克隆**：成本说明（仓库体积/网络/时长）落盘 hotspots.json 与报告，
   用 `ascend-op-rebuild` 的 `resolve_cann_version.py --remote` 匹配与本机 CANN 配套的分支
   （禁用 master），repo/branch/commit 记入 `scope.json`；克隆失败按第 4 条处理
3. 未提供且未预授权（上方强制判定结果为 False/缺失）→ 向用户提出自动克隆选项：说明成本（仓库体积/网络/时长），
   `resolve_cann_version.py --remote` 匹配配套分支；交互模式问询并等待回答；
   **禁止静默标记"待确认"后继续下一候选**；无人值守（无对话可问）时把候选照常标
   `selected` 并保留 `needs_external_source: true` 留现场——编排机器判
   `BLOCKED_CANN_GRANT_MISSING` 停泊报人，真人答复落盘 `cann_clone_grant`
   （granted/时间/原话摘要）后 resume 续跑
4. 用户拒绝 / 克隆失败 → 记录阻塞原因（须含"已询问，用户拒绝/克隆失败"或"预授权克隆失败"字样），
   候选标记 `blocked`，**转下一候选**（下一候选若仍是 CANN 类则同样在选中时处理）

TOP1 是非 CANN 候选（vllm-ascend/vllm 等有源码）时直接进入 H，**不触发任何 CANN 询问**。

全部候选不可落地 → 按 Y（或 N 路径）终止。

## 第 4 步：实际 shape/dtype 交接

从 `kernel_details.csv` 提取入选算子在模型中的实际调用 shape/dtype（多 shape 取 TopN 高频 + 边界值；
含 prefill 边界 shape，从 serve config 的 `max_num_batched_tokens` 推导，不依赖 prefill profiling），
作为 H 阶段 microbench 基线、I 阶段 msOpProf 采集用例、L 阶段精度套的目标用例——**禁止 smoke shape 替代**。

## 第 5 步：落盘与告知义务

- `round-N/hotspots.json`：每个候选补齐归因字段、capability 与 disposition；TOP1 标记 `status: selected`，
  其余按结论标记（`pending` / `exhausted` / `blocked`；前轮杠下降级的候选保留 `under_threshold`
  及其 `reject_facts` 实测读数与 patch 定位，勿改写回 `exhausted`——有新证据〔基线重建、
  量具更换、占比变化 >2pp、新 shape〕可直接 select 复活），`candidates_remaining` 相应更新
- 交接 H：源码路径 + 来源/后端分类 + capability 能力映射结果（Operator 主流程 + 命中的
  Tuner 机制 skill 与 cannbot 优化 skill 名单，供 I–L 机制选择引用；搬运类附 waste_hint 与
  optimization_route）+ 实际 shape/dtype 清单 +（如需）外部源码仓路径
- **向用户的交付说明必须包含三类清单**（不能只写进 json 而不告知）：
  1. 不可调/未定位的热点算子（算子/占比/原因/已询问记录）
  2. `not_handled` 的发现（仅纯策略层通信、调度/Host 类：算子/占比/定性/一句话建议方向）
  3. 本轮选中进入 H 的算子与选择依据（含通信/搬运类候选的优化路径路由依据）
- **落盘后执行 `msagent tuner resume <run 目录>`** 把控制权交回控制面：它读到合规的
  `hotspots.json` 即推进到 OPERATOR_TUNING 并再次交接给你。字段不合规时 resume 会列出
  具体错误（并写入 `events/events.jsonl` 的 `handoff_product_rejected`），照着改再 resume。
  `non_operator: true` 时控制面转向非算子优化路径并收尾，不再进入调优。

## 落盘字段契约（`round-N/hotspots.json`）

这份产物是**交接回传产物**：控制面读到它才会继续推进，字段不合规时 `msagent tuner resume`
会逐项报错并拒绝放行。契约写在此处而非只在别的 skill 里——归因是在这里做的，契约就该在
这里查得到。

```json
{
  "round": 1,
  "non_operator": false,
  "candidates": [
    {
      "op": "token_bin_counts_and_mask_kernel",
      "source": "vllm-ascend",
      "dsl": "triton",
      "status": "selected",
      "score_pct": 13.26,
      "source_path": "/vllm-workspace/vllm-ascend/vllm_ascend/ops/triton/bincount.py",
      "shapes_topn": [["8,157;8,151936", "int64"]],
      "capability": "operator:ops-performance-tuning",
      "attribution": "...", "attribution_status": "located",
      "disposition": "candidate", "suspected_bound": "memory",
      "blocked_reason": null, "prior_rounds": []
    }
  ]
}
```

**校验会拦住的必填项与常见写错**：

| 必须这样写 | 不要写成 | 原因 |
|---|---|---|
| 顶层 `round`（整数，等于目录轮号） | `round_no` | 轮号与目录不符时产物会被当作另一轮的事实消费，而这件事本身不报错 |
| 候选的 `op` | `name` | 与 `round-N.json` 的 `selected_op`、生效态记录同用一个算子标识 |
| `score_pct`（数值，必填） | 省略 | E2E 天花板预估的基数（见本文 2.x），缺了无从排序 |
| `status` ∈ `selected`/`pending`/`exhausted`/`blocked`/`under_threshold` | 自造状态词 | 词表封闭；`exhausted`/`under_threshold` 与 `pending` 的计数直接决定候选池是否耗尽 |
| `source` ∈ `vllm-ascend`/`vllm`/`cann` | 写仓库路径或版本 | 决定 O 阶段走哪条回灌路径 |
| `dsl` ∈ `ascendc`/`triton`/`torch` | 写 `python`/`c++` | 决定编译工具链 |
| `selected` 候选的 `source_path` 非空 | 留空待 H 阶段再定位 | AT-5 门禁；定位是归因的产出，不是调优的前置作业 |
| `selected` 候选的 `shapes_topn` 非空 | 留空或写 smoke shape | AT-6 门禁；它是 H/I/L 三处的目标用例 |
| 一轮**只有一个** `selected` | 多选备用 | "一次一个算子"纪律 |
| `non_operator`（布尔，顶层） | 省略 | 纯策略层瓶颈的分流信号；省略时控制面无从区分"还在归因"与"已判非算子" |

`source` / `dsl` 允许写成取自词表的数组（跨来源候选），但 `selected` 的那个必须是单值——
回灌要确定改哪个代码仓、编译要确定用哪条工具链。

其余语义字段（`capability` / `attribution` / `attribution_status` / `disposition` /
`suspected_bound` / `e2e_ceiling` / `call_chain` / `optimization_route` /
`selection_rationale` / `cann_clone_grant`）不在校验的必填集内，但归因质量依赖它们，
按本文各步要求写全。

## 规则

- 候选清单未落盘不开始归因（先回 F0 补落盘）。
- **归因前必须完成优化能力映射（2.2），且不做发现类型预排除**：Operator 技能读取 +
  Tuner 自有机制技能读取（接口按运行环境选择）+ cannbot MCP（`cannbot_search` / `cannbot_read_skill` /
  `cannbot_read_file`）三来源检索，任一覆盖即可进入调优——通信类（通算融合/卡间流水）与
  搬运类浪费同样按此判定；禁止未经映射直接判定候选不可优化，也禁止把映射结果只留在对话中
  不落盘（capability 字段必填）。
- **仅三来源均不覆盖的发现不处理**：纯策略层通信（并行策略/通信域/链路配置）、调度/Host
  类属 N 路径，仅确认标记 + 告知；搬运浪费与可算子级通信**不得**以此为由跳过。
- **CANN 源码询问仅在 TOP1 选中且为 CANN 候选时执行**；归因与排序阶段发现 CANN 候选不询问。
  **预授权状态判定前必须现读 `baseline/resolved.json` 的 `tuning.cann_auto_clone`（禁止凭记忆断言）**，
  对话授权以 hotspots.json `cann_clone_grant` 落盘记录为准。
  询问后跳过的记录必须含询问结果（先问后跳）。
- 热点算子无源码或未定位时必须显式向用户说明（算子/占比/已检索来源/原因）；来源不明的先问
  用户能否提供，禁止静默跳过。
- 归因结论以 profiling 证据为准；任务书/历史行号需反查验证。
- 一次闭环只进入一个算子（Tuner 编排规则）；复验后热点分布变化，回 E 重采定位下一个。
