---
name: hotspot-op-attribution
description: >
  从整网 profiling 的热点算子候选清单出发，完成算子源码归因与调优准入（Tuner G 阶段）：
  候选核验落盘 → kernel 级源码定位（vllm-ascend / vllm / CANN ops-* / torch_npu / 模型仓
  及第三方库 / torch 原生）→ 准入判断（CANN 源码克隆询问仅在 TOP1 候选为 CANN 算子、即将
  进入本轮算子优化时才执行，归因阶段不问）→ 实际调用 shape/dtype 交接。边界：Tuner 循环
  只做 Operator（ops-performance-tuning）提供的算子优化能力；非算子类发现（通信类热点、
  搬运类算子浪费等）仅识别并在交付说明中告知用户，不进入调优、不做源码级处理。当拿到
  profiling 热点数据需要定位算子源码、判断候选能否优化、决定调优准入顺序时使用。
keywords: [hotspot, attribution, admission, 归因, 准入, operator, source, tuner, g-stage]
---

# 热点算子归因与调优准入（Tuner G 阶段）

## 定位与能力边界

消费 F/F0 落盘的热点候选清单（`round-N/hotspots.json`），产出可进入 H 阶段
（ops-performance-tuning）的**单个**算子及其完整交接信息。本 skill 是归因微流程的唯一权威；
Tuner 编排层只锁四条规则：一次一个算子、没有源码的算子咨询用户、无源码热点显式告知、
非 Operator 能力范围不处理只告知。

**能力边界（重要）**：Tuner 循环只做 Operator 提供的算子优化能力（kernel 级调优）。
归因中发现的其他类型热点一律**识别 + 告知、不做处理**：

| 发现类型 | 处置 |
|---|---|
| 算子类候选（有可改 kernel 源码：AscendC/Triton/TileLang/CATLASS/torch Python 层） | 进入归因与准入（本 skill 主体） |
| 通信类热点（HCCL/集合通信）、调度/Host 类 | 属 N 路径（F0 已分流），本 skill 仅二次确认标记，交付说明中告知 |
| **搬运类算子浪费**（Transpose/Slice/Concat/Contiguous 等的冗余搬运） | 轻量定性识别 → 标记 `not_handled` + 告知用户（占比/定性/一句话建议方向）；**不进入调优、不做源码级调用方定位、不提升优先级** |

## 前置输入

| 输入 | 来源 | 缺失时处理 |
|---|---|---|
| 候选清单 `round-N/hotspots.json` | F0 落盘（schema 见 tuner-workflow-controller，候选 status=pending） | **先回 F 补齐落盘再归因**——禁止只凭对话记忆开始归因 |
| profiling 三件套 | E 阶段 `round-N/profiling/`：`op_statistic.csv` + `kernel_details.csv` + `api_statistic.csv` | 缺件回 E 补采/补解析 |
| vllm-ascend 源码树 | `pip show vllm_ascend` 的 Editable project location | 询问用户 |
| vllm 上游源码树 | `pip show vllm` 的位置（含 `model_executor/models/` 模型实现层） | 询问用户 |
| CANN ops-* / torch_npu / 模型仓及第三方库源码 | A 阶段输入、用户对话，或 TOP1 选中时按第 3 步询问获取 | 无则按第 3 步准入规则处理 |

## 第 1 步：候选清单核验

打开 `round-N/hotspots.json` 核对（F0 未按 schema 落盘则先引导 F 补齐）。归因过程中为每个
候选补齐归因字段：`attribution`（调用链一句话）、`attribution_status`
（`located` / `no_source` / `unlocated`）、`disposition`
（`candidate` 算子类 / `not_handled-non_operator_scope` 非算子类与搬运浪费 / `exhausted` / `blocked`）。

**字段纪律（勿混用）**：`disposition` 表达**分类处置**（上列四值，所有候选必填）；
`status` 表达**循环状态**（`selected` / `pending` / `exhausted` / `blocked`，仅 candidate 类
填写，not_handled 类 status 置 null）——两者正交，禁止用 `status` 表达分类处置或用
`disposition` 表达循环状态。

## 第 2 步：逐候选分类与归因（全部候选都要分类，不只准备做的那个）

### 2.1 分类（先分类再深入，避免无效归因）

对每个候选按第 1 步的边界表分类：算子类候选进入 2.2 深入归因；搬运类候选进入 2.3 轻量识别；
通信/调度/Host 类确认标记 `not_handled`（F0 分流的二次确认）。

### 2.2 算子类候选：kernel 级源码定位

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

### 2.3 搬运类候选：轻量浪费识别（识别即止，不做处理）

对 Transpose / Slice / Concat / ConcatD / Contiguous 类候选做三步定性（**不定位 Python 调用方、
不产出修复方案**）：

1. **规模与 shape 定性**（op_statistic / kernel_details）：换算**每 step 频次**（调用次数 ÷ 窗口
   step 数）。每 step 恒定次数 + shape 恒定（且维度像权重而非激活，如 `(4096,4)`）= 疑似
   **权重/常量类静态 tensor 重复搬运**
2. **Host 侧痕迹交叉**（api_statistic.csv）：`Transpose_Tiling`、`aclnnContiguous`、
   `aclnnInplaceCopy` 的调用次数——transpose view 被 `.contiguous()` 物化会留下双份痕迹
3. **定性结论落盘**：候选标记 `disposition: not_handled-non_operator_scope` +
   `waste_hint`（一句话，如"疑似权重每 step 重复转置"）

识别的价值：此类热点**不进入 Tuner 调优循环**（Operator 无对应优化能力），但**必须出现在向
用户的交付说明中**（算子/占比/定性/建议方向一句话，如"建议核对权重预处理与缓存化"）——由
用户自行决策处理，不遗漏发现。

### 更新候选清单

每个候选补齐：来源仓/后端、归因结论、disposition。

## 第 3 步：准入排序与 TOP1 选中（CANN 询问时序）

**排序规则**：算子类候选按"占比 × 可改性 × **E2E 可验证性**"三维排序：

- **E2E 天花板预估（必做，写入 selection_rationale）**：预估天花板 ≈ `score_pct × 预期算子收益`
  （如预期 1.5–2x 优化则减半）。**天花板 < baseline 的轮间噪声带**（`baseline.json` 的
  `inter_round_noise_pct`，如 9%）时该候选降权并在 rationale 注明"单轮 E2E 收益不可验证"——
  除非其改进为后续轮次铺路（如同算子多机制累积），否则优先选天花板高于噪声带的候选；
- 有源码候选优先于需外部获取源码的（CANN 内置候选正常参与排序，标记
  `needs_external_source: true`，**排序与归因阶段一律不询问源码获取**）。

实战教训（round-1 实测）：占比 6.4% 的候选即使 2x 优化，E2E 收益天花板仅 ~3.2%，低于 9% 噪声带
→ 单轮注定不可宣称收益，却仍消耗一整轮调优成本——排序时必须预判。

**TOP1 选中后**：取排序第一的候选准备进入本轮 H 阶段——**仅当 TOP1 是 CANN 内置候选时**，
执行源码获取时序：

1. 用户已提供 CANN/cann-ops 源码仓 → 直接用（repo/branch/commit 记入 scope）
2. 未提供 → 向用户提出自动克隆选项：说明成本（仓库体积/网络/时长），用 `ascend-op-rebuild`
   的 `resolve_cann_version.py --remote` 匹配与本机 CANN 配套的分支；交互模式问询并等待回答；
   **禁止静默标记"待确认"后继续下一候选**
3. 用户同意 → 克隆后该候选进入 H，repo/branch/commit 记入 `scope.json`
4. 用户拒绝 / 克隆失败 → 记录阻塞原因（须含"已询问，用户拒绝/克隆失败"字样），候选标记
   `blocked`，**转下一候选**（下一候选若仍是 CANN 类则同样在选中时询问）

TOP1 是非 CANN 候选（vllm-ascend/vllm 等有源码）时直接进入 H，**不触发任何 CANN 询问**。

全部候选不可落地 → 按 Y（或 N 路径）终止。

## 第 4 步：实际 shape/dtype 交接

从 `kernel_details.csv` 提取入选算子在模型中的实际调用 shape/dtype（多 shape 取 TopN 高频 + 边界值；
含 prefill 边界 shape，从 serve config 的 `max_num_batched_tokens` 推导，不依赖 prefill profiling），
作为 H 阶段 microbench 基线、I 阶段 msOpProf 采集用例、L 阶段精度套的目标用例——**禁止 smoke shape 替代**。

## 第 5 步：落盘与告知义务

- `round-N/hotspots.json`：每个候选补齐归因字段与 disposition；TOP1 标记 `status: selected`，
  其余按结论标记（`pending` / `exhausted` / `blocked`），`candidates_remaining` 相应更新
- 交接 H：源码路径 + 来源/后端分类 + 实际 shape/dtype 清单 +（如需）外部源码仓路径
- **向用户的交付说明必须包含三类清单**（不能只写进 json 而不告知）：
  1. 不可调/未定位的热点算子（算子/占比/原因/已询问记录）
  2. `not_handled` 的非算子类发现（通信类、搬运浪费类：算子/占比/定性/一句话建议方向）
  3. 本轮选中进入 H 的算子与选择依据

## 规则

- 候选清单未落盘不开始归因（先回 F0 补落盘）。
- **非 Operator 能力范围不处理**：搬运浪费类只做轻量定性识别 + 告知（不定位调用方、不产出
  修复方案、不进入调优、不提升优先级）；通信/调度/Host 类属 N 路径，仅确认标记。
- **CANN 源码询问仅在 TOP1 选中且为 CANN 候选时执行**；归因与排序阶段发现 CANN 候选不询问。
  询问后跳过的记录必须含询问结果（先问后跳）。
- 热点算子无源码或未定位时必须显式向用户说明（算子/占比/已检索来源/原因）；来源不明的先问
  用户能否提供，禁止静默跳过。
- 归因结论以 profiling 证据为准；任务书/历史行号需反查验证。
- 一次闭环只进入一个算子（Tuner 编排规则）；复验后热点分布变化，回 E 重采定位下一个。
