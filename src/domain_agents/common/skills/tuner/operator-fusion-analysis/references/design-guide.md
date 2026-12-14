# 算子融合设计指南

## 候选判定

先记录真实 workload 的操作与每个中间结果的写回和再次读入。按 [融合方法](fusion-methodology.md) 区分流量、下发、主计算吸收附加工作及通信重叠，确定要缩短的受限路径。具体模式按需读 [融合模式卡](fusion-patterns.md)。

时间相邻仅作线索，还须核验完整读写依赖、链外消费者、别名、原地更新、stream/sync 和 tile 片上预算；独立分支的水平融合也须保证边界闭合。按 [输入契约](input-contract.md) 记录证据，未知不得直接声明可融合。Host 与设备工作可能重叠，不能直接相加为 E2E 收益；脚本分别报告两者，并用 max 作为实验排序代理值。

逐项记录 RAW（写后读）、WAR（读后写）与 WAW（写后写）顺序。若存在“候选内部 → 必须在外部执行的操作 → 候选内部”的路径，普通单 kernel 替代无法跨过该外部操作，应扩大/缩小候选或另设计同步。链外消费者不是直接拒绝理由，但必须保留其所需写回、布局、生命周期和可见顺序。producer/consumer 引用和验证字段只能校验声明是否齐全，真实依赖、别名与副作用核查由 Agent 依据源码/trace 完成。

按具体输出/字节区域列生产者与所有消费者，并列出消费者的其他输入及其就绪条件。A→t→B/C 若只融合 A+B，t 写回仍须保留给 C，只省 B 的读入；融合 A+B+C 才可能省 t 写回，但要证明 B/C 的 tile 兼容、不需额外全局同步、不引入有害重算，且外部输出全部保留。若 B 修改 t 而 C 需要原值，须保留原值和可见顺序，无等价方案拒绝。若 B 的另一输入由外部 D 产生，且 D 必须在 A 后执行，普通 A+B 单次调用不能跨过 D。单消费者只说明物化可能消除，不证明性能获益；多消费者也不自动否决融合。

融合前按 tile 同时存活的输入、中间量、累加器、双缓冲及 padding 估算寄存器/UB/L1，并说明归约/转置后的数据能否在 program 内取得；不能假定跨 program 全局 barrier。低精度中间写回形成的舍入边界也必须复现。复杂控制流、跨 stream、collective 或 RNG 无等价方案时先拒绝当前方案，不能用预期收益覆盖合法性。

收益账分别记录 Host dispatch、GM 中间读写与额外稳态设备成本。layout/copy/temporary 若已按同一存储计入 GM，不重复相加；首次编译放冷启动账。通信重叠另证同步与关键路径，不套简单同 stream 评分。

典型候选包括 elementwise 链、norm+cast、norm+RoPE+quant、计算+KV-cache 写入、QKV/QKVG projection、metadata/slot mapping，以及 MoE shared-expert 路径。

## 设计 contract

依赖核查先沿真实分支追踪所有读取、返回、保存及原地修改，再记录 view/slice 等的 shape、stride、storage offset 和实际读写区域；不确定复制或别名时做受控运行核对。结合生命周期判断地址复用，非连续区域不能只看首尾地址。最后与 trace 的 rank/stream/关联 ID 和同步顺序对齐，形成逐区域的生产者、旧值/新值消费者、链内外位置、保留写回和证据清单。未确认的图外访问、自定义算子状态或异步访问作为缺口，不填写 dependencies_verified=true。

区分接口承诺与设备实现：从调用方进入当前加载的后端分支，列内部真实调用；`use_*_in_kernel=True` 可能仅让 wrapper 顺序调用几个算子。后端出现独立 norm 调用时如实记录，是否被后续编译融合仍查对应设备画像。读不到后端时保持 unknown，不能从开关推导已融合。

未出现 torch.compile 装饰不等于运行于 eager：编译/图捕获可能发生在外层。torch.compiler.disable 只限定相应函数的编译边界，不证明其内部库调用最终产生几个设备 kernel。沿实际加载与图配置核查，没有运行证据时保持条件设计。

布局区域用半开区间标注元素/字节单位，校验范围长度、不重叠和总长。地址按 `token*input_row_stride + region_offset + head*D + d` 推导；region_offset 和 stride 均以元素计，转换字节时统一乘 element_size。对首元素、下一 token 首元素及末元素做边界检查。逐项读写账必须包含被删除的复制中间量以及保留的最终输出，原始总量减融合总量与脚本分项核对。

设计文档要明确输入输出 shape、stride、dtype、累加精度、RoPE/quant 顺序、cache slot 与 scale cache 映射、padding 规则和输出地址。对动态 token 数、空输入、负 slot、非 contiguous view、int32/int64 地址和重复 slot 单独列出行为。

沿每个 view/reshape/rearrange 记录归约分组。例如 `[T,H,D] → [T×H,D]` 的逐 head norm 后再展平为 `[T,H×D]` 做逐 token quant：前者归约 D，后者归约 H×D，不能合并成对 H×D 做 norm。必须保存中间 dtype 舍入，并为跨 head 的 absmax 设计数据汇聚、同步和 tile；没有这些证据先 needs-evidence。

## 路径选择

- 已有 `torch_npu`、AscendC 或 vLLM fused API 能满足 contract 时直接复用。
- 只有 Elementwise/Broadcast/Reduce/Transpose/Concat 且编译器能保持语义时考虑 HFusion。
- 需要快速验证或 tile 规则相对简单时使用 Triton。
- 已确认是热点、需要显式 UB/DMA/流水控制时使用 AscendC。

所有路径都保留合法输入的 fallback。启用条件集中在 wrapper，kernel 不携带模型名判断。

## 验证矩阵

至少覆盖 dtype、短/长 token、边界 shape、非 contiguous stride、cache layout、空工作量、graph capture/replay 和 fallback。比较未融合与融合的输出、首次编译时间、稳态 kernel 时间、TTFT、TPOT、ITL、吞吐和显存峰值。kernel 倍数不能代替端到端结果。

微基准、目标图模式和服务级证据分别判定；采用真实原调用 oracle、稳定预热、交替 A/B 顺序与多轮分布。融合任务的配对记录与校验命令见[配对性能记录](fusion-validation.md)。

## 典型设计模式

| 模式 | 主要消除 | 重点风险 |
| --- | --- | --- |
| Norm + RoPE + Quant | 中间 GM tensor 和 launch | reduction 顺序、量化 scale、RoPE layout |
| Norm + Cache write | 临时结果和 scatter 前 copy | slot、stride、重复写入 |
| QKV/QKVG projection | 多次 GEMM、concat、gate projection | TP shard、权重布局、量化路径 |
| Metadata/slot mapping | 小算子和 Host dispatch | 地址整数精度、动态 block、CPU fallback |
| Residual + Norm + Cast | residual/activation 往返 | FP32 residual、BF16 rounding |
## 已有 API 替换检查

1. 在实际后端查生产者的输出选项，以及每个消费者认可的输入语义。对照运行时版本，在相同输入上执行原调用和新选项，逐项记录输出含义、dtype、shape、layout 和边界值。包装层的 cast 是否下发设备任务，用当前画像确认。
2. 从生产者的每个返回值追到所有直接及间接消费者。转换后的结果与原结果用途不同时，分别列出消费分支和选择参数。只有消费者都能使用新表示，或未纳入的分支有等价回退，才移除独立转换。保持其余辅助输出及原有状态更新。
3. 复用后端实现时，将片上资源证据指向实际 API 和同设备、同生产 shape 的运行检查。只有新增分块或临时缓冲时才计算对应资源预算。闭源内部占用未知时按限制造册，避免填写假定容量。
4. 用真实原调用对齐生产者的全部输出及受影响的消费者，覆盖正常和回退分支。按生产图模式验证捕获、回放和设备任务，整链计时从同一输入开始到同一输出结束，包含原有和替代的生产者。再用相同服务参数做整网对照。
