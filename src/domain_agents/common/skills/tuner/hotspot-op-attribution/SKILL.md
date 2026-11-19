---
name: hotspot-op-attribution
description: 从整网 profiling 定位热点的实际调用、源码、shape 和优化能力，输出单热点调优交接。用于计算、通信融合、搬运浪费的候选归因与排序；不负责模型流程编排、采集或最终收益判定。
---

# 热点归因与调优准入

消费当前模型实现的 profiling 采集报告（profile-agent 子代理产物或复用画像的件）、分析件、候选清单和授权源码，补齐能力映射与调用链，交给角色选择本轮一个热点。阶段顺序、继续/停止、模型保留/回退由 `kernel/agent.md` 决定。

技能通过 `role-skills:<id>` 或读取本次插件的 SKILL.md 使用，资源相对所属插件定位。cannbot 是外部 MCP，按当前真实 schema 调用；缺服务时记录覆盖缺口，不能假称检索完成。

## 1. 输入检查与候选落盘

核对 manifest 对应当前 model_best 的实现指纹、负载、窗口和 rank。算子归因通常读取 `op_statistic.csv`、`kernel_details.csv`、trace；需要时读取 `api_statistic.csv`、`operator_details.csv`、`communication.json`、`communication_matrix.json`、`step_trace_time.csv`。只有时间线级数据（timeline_only/缺算子统计）的负载按采集报告声明的能力边界分析，不冒充有完整算子统计；具体候选缺实际调用数据时补采/深挖。其余缺件交回补采/解析，不用历史模型画像冒充当前热点。

`op_statistic` 可能仅含 AI Core 计算，不含通信；结合 kernel_details 的 COMMUNICATION 行和通信分析交叉核对。分别说明计算/通信/搬运/Host 时间、时间单位、占比分母、聚合方法和重叠，不能把各 rank 累加耗时直接当整网关键路径时间。

在本轮工作账 `hotspots.json` 保存所有候选，而非只保留第一名。每项记录：

- 名称、rank/阶段与逐 rank 分布、stream、调用次数、总/均值/最大耗时、占比、证据路径和原始行/关联 ID；
- 实际 shape/dtype/stride、动态维、频次与高频/边界 case，拿不到时标明缺口；
- 来源仓、版本、后端、源码位置和调用链；
- 三来源能力映射、可执行机制、预期模型影响及置信度；
- 当前状态、选中理由或阻塞/拒绝理由，以及已有尝试的证据。

这是角色私有工作账，不是框架 state schema。不得写框架 baseline/state 或假造自动校验通过记录。

## 2. 三来源能力映射

归因准入前核对三来源，不按“通信”“搬运”标签预排除：

| 来源 | 操作与用途 |
|---|---|
| Operator | 读取 ops-performance-tuning，核对 AscendC、CATLASS、Triton-Ascend、TileLang-Ascend、PyPTO、SHMEM/MC² 等实际支持能力 |
| 机制技能 | 读取 glue-waste-elimination、triton-pattern-cards，按需使用精度/性能 suite-generator 补充真实 case |
| cannbot MCP | cannbot_list_skills 的 ops 总览 → 按算子/DSL/症状 cannbot_search（ops，融合时按需 graph）→ cannbot_read_skill → 按需 cannbot_read_file；以检索结果为准 |

对每个来源写命中机制/条件或不适用理由。任一来源支持且具有可验证实施路径即可进入候选；服务缺失是 unknown，不是该来源已证伪。额外依赖、网络或系统修改遵守本次授权。

通信热点需区分算子级通算融合、卡间流水、MoE dispatch/combine，与纯并行策略/通信域/链路配置。前者正常映射，后者如无本角色机制则记录领域外方向。Host/调度同理，不能把等待表象直接当可改 kernel。

搬运浪费按三条路径映射：调用方消除/缓存化、GE/图融合消除、搬运 kernel 自身调优。没有源码时仍检查是否可在授权调用方实现等价替代，不将 ATen 名称直接等同于不可优化。

## 3. 源码与加载链闭合

多机从画像中的 host/rank/服务实例回溯到 handoff 节点，建立目标清单：host、不可变容器 ID、rank/角色、目标解释器、包版本、模块实际路径、源码树及文件 hash、当前加载载体。每个目标内执行 import/find_spec、pip metadata、源码和运行中 worker 加载检查，控制端当前解释器的路径只代表控制端。可用 Kernel `inspect-targets --allow-execution` 收集逐目标 discovery_modules/discovery_packages/source_files；模块发现只证明解析路径，实际加载仍以 effective/模型 worker 证据为准。

相同热点可能在不同节点走不同后端、wrapper、通信分支或版本；按实际实现分组列出差异及受影响目标，不能把一个 rank 的调用链推广至全体。将可编辑授权源码复制到控制端隔离候选树，保留目标到源码/载体的映射；缺失连接、容器、源码或不可回退安装体时明确记录缺口，不能由 topology 自动猜测。通信算子必须覆盖参与 rank 的真实 shape、通信域与边界条件；普通本地算子可选一个授权节点做初步调优，最终回灌仍须全目标加载和集成验证。

从实际服务解释器的模块位置、版本和 editable location 出发，使用 `rg` 搜索授权源码；历史行号仅作线索。按以下来源检查，未查到不能默认归属 CANN：

| 来源 | 重点 |
|---|---|
| vllm-ascend | Python wrapper、csrc、自定义算子注册与 NPU dispatch |
| vllm 上游 | model_executor/models、attention、调用方与插件入口 |
| CANN ops-* | 配套版本的 host/tiling/kernel、自定义 OPP、op-api 绑定 |
| torch_npu | NPU dispatch、aclnn 调用、扩展与实际加载库 |
| 模型仓 | remote code、自定义前后处理/模型层 |
| 第三方库 | 插件、算子包、量化库中的实际实现；量化策略修改须另行域授权 |
| torch/ATen | 调用方和 NPU 后端映射，核对是否存在授权替代路径 |

闭合：模型调用点 → wrapper → 注册/dispatch → kernel/库 → 运行时加载位置。写清路径、函数/行号、版本/hash、DSL、编译与加载要求。必要时用 trace 的关联 ID、调用栈和最小真实调用确认，不能只凭名称相似匹配。

已知闭源且无授权替代路径：记录 no_source 和覆盖影响。七类来源仍未定位：记录 unlocated、已检索范围和需要的材料。报告缺口后由角色选择其他候选或交 needs_input，不能静默丢弃或凭猜测给源码路径。

### 搬运类补充分析

计算每 step 调用频次，检查 shape 是否稳定、输入是否权重/常量；结合 `Transpose_Tiling`、`aclnnContiguous`、`aclnnInplaceCopy` 的 Host 痕迹定位反复物化。shape 不变本身不能证明值不变，缓存必须验证生命周期、参数更新、设备/dtype/布局和多请求并发语义。落盘 waste_hint 与选择缓存/融合/kernel 的依据。

## 4. 排序、源码获取与交接

依据关键路径影响、占比、可改性、机制证据、成本和模型收益预期排序，一次交接一个热点。收益天花板可用占比与预计加速估算，但标注假设/重叠限制；估算用于排序，不冒充模型实测，也不套固定 5% 门槛排除小热点。

CANN 候选先参与归因和排序，**仅选中并准备实施时**才检查缺失源码的获取方式。现场读取冻结 brief/已核验配置及授权记录；已授权则按配套版本获取，不重复确认。无授权且确需新增网络/源码获取时说明具体需求，或由角色换可执行候选；不为整个候选池批量克隆，不默认升级系统 CANN。

选中项交接：实际调用链、源码/载体快照、真实 case 集、独立参考、精度阈值来源、机制/反证、构建与加载方式、恢复点，以及待确认项。不得拿自编随机 shape 取代整网高频/边界 shape。

同一实现和测量条件下已经失败/无收益的候选保留原因，不无证据重试。新增 shape、环境/编译修复、量具改变或新机制证据才记录重入理由；量具改变须重建可比双侧基线。记录仅用于本次工作账，不创建跨 run 永久黑名单。
