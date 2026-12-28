# 融合开发交接简报

本模板由 Kernel 角色填写；缺项写明待取证动作，不能以候选评分充当采用凭证。归档到当前候选工作区，并在框架候选账的 pre_edit_analysis 引用 source-evidence.md、chain.json、candidate.json 和本简报。

## 结论与证据范围

先填写此表，摘要沿用同一结论，不将源码调用数写成设备 kernel 数。

| 判断对象 | 已确认事实与证据 | 仍未确认 | 下一步 |
| --- | --- | --- | --- |
| 当前源码 | 实际分支及内部调用 | 图编译后的设备组成 | |
| 历史画像 | 实现、负载、测量窗口及设备任务 | 能否代表当前模型 | |
| 当前模型 | 仅填当前模型实测；没有则 unknown | kernel 组成、瓶颈及收益 | |

后端分别调用 norm(q)、norm(k)，只能证明源码分开调用；没有当前设备画像时，不写“当前仍下发两个 kernel”“当前尚未融合”或“新融合确定有增量”。历史 trace 的任务数和 stream 只适用于该历史实现及负载，不能证明当前源码的 eager/图模式或 `chain.json` 的 `same_stream`。历史时间线的大间隙先描述为间隙；只有关联 CPU 下发、同步和设备等待后才归因，不能仅由 span 大于 kernel 耗时和称为 Host dispatch 停顿。

## 边界与依据

- 候选 ID、模型/源码版本/hash、调用点与 wrapper/dispatch/实际加载链：
- 未融合链条、各输入输出、内部/外部消费者、别名、原地更新、stream/sync 与证据路径：
- model/hardware/dtype/shape/stride/layout eligibility；动态与边界 case、失败行为：
- 精度顺序：累加 dtype、舍入边界、epsilon、量化/scale、RoPE、cache/重复 slot 与随机语义：
- 逐操作 shape/stride 与 view 变换、归约轴/分组和 scale 粒度；分组改变时的数据汇聚、同步与 tile 预算：
- 独立参考、容差来源、基线精度与同窗 Host/device 测量路径：

## 选择与可行性

- 已有 API 的版本/contract 核对；不适用原因；选择 HFusion/Triton/AscendC/其他受支持 DSL 的理由：
- tile/网格、存活集和寄存器/UB/L1 预算、同步、尾块、输出地址与必须保留的物化：
- 各收益项和假设、可能新增读写/重算/同步、负设备收益风险、关键路径占比与调用频次：
- 主要机制（流量/下发/donor/通信重叠）、命中的模式与反证；既有 fused API/编译 pass、调优库 dispatch 是否保留：
- 采用标准、实验成本和待测不确定性；不将启发式分数视为收益承诺：

## 实现与执行入口

- 负责人：本次 Kernel 角色；授权隔离源码/可回退载体：
- 改动位置：新 kernel/host tiling/注册、Python wrapper、模型调用点、构建和加载入口：
- wrapper 集中 eligibility、合法未支持输入 fallback；非法输入按原 contract 报错；保留原始基线：
- 先编写独立参考和目标全集测试，不能用新 kernel 作为自身 oracle。明确正确性/构建/effective 检查命令：
- 轻量链可用 glue-waste-elimination 机制 B；大 GEMM/projection 走对应 DSL 开发能力。不具备能力/源码/预算时留缺口并换候选：
- 首次构建与全集精度通过后交 ops-performance-tuning；不把从零开发直接交给只接收可运行实现的调优入口：

每项执行命令填写实际路径和参数，输出须位于当前候选工作区；不适用项说明原因。

| 执行动作 | 命令、环境及工作目录 | 输出文件 | 通过条件及失败处理 |
| --- | --- | --- | --- |
| 构建/导入 | | | |
| 原调用与公开 wrapper 正确性、fallback | | | |
| 图捕获及修改输入后的 replay | | | |
| 基线/候选微基准 | | | |
| 服务启动及 worker 加载核查 | | | |
| 按模型流程交接整网验证 | | | |
| 关闭融合/恢复原实现及重启 | | | |

- 逐文件改动清单：新增 kernel、wrapper、模型分支、构建/注册文件；每项写明调用关系及是否纳入导出补丁：
- 接线控制：哪些分支已由融合完成后续计算，如何跳过重复调用；开关在捕获前确定，切换时如何重启/重新捕获：
- 分块设计：每个 program 的输入范围、地址公式、归约、尾块、输出写入范围及同步；是否存在跨 program 数据依赖：

## 验证与回灌

- dtype、短长 token、边界/空输入、stride、cache/scale、重复 slot、graph capture/replay 与 fallback 矩阵：
- 构建/首次 JIT 与 warmup 单列；同窗稳态微基准与原链条比较：
- eager/目标图捕获与 replay 分别取证；每侧稳定预热、A/B 与 B/A 多轮配对、噪声、聚合方式和 `speedup=原耗时/融合耗时`：
- 用 profiling/dispatch 证据确认旧链被替换、新 kernel 组成与次数、实际加载 hash、未意外 fallback；不假定一个 API=一个 kernel：
- vllm-operator-e2e-test 执行集成精度；需要重编译时 ascend-op-rebuild；模型同负载性能复验与原模型保留/回退规则：
- Kernel 不执行整网精度测试，按角色契约披露未测项；分析 skill 不扩大授权：
- 失败恢复命令、原载体/hash、最终采用或回退证据与剩余风险：
