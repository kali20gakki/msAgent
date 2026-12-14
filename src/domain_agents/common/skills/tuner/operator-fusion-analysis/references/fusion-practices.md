# 融合实践：从源码定位到替换验证

以下说明典型融合方案的操作步骤，使用时须对照实际模型和后端实现。

## 1. Residual Add + RMSNorm：检查残差的后续使用

1. 搜索 `hidden_states + residual`、`input_layernorm`、`post_attention_layernorm`，找到实际的 `s=x+residual; y=norm(s)`。
2. 沿 s 的返回、赋值和下一层调用追踪。若 s 继续作为 residual 使用，融合必须同时返回 y 和 s，不能只输出归一化结果。
3. 检查已有 `fused_add_rmsnorm`、`add_rmsnorm`、双输入 `norm(x,residual)` 的实际实现；相同分支已覆盖时不重复开发。
4. 原链为 Add + Norm，替代接口可为 `y,residual=norm(x,residual)`。跨层传递 residual 时，还要处理最后一次 Add 和最终 Norm。
5. 直接导入框架原 RMSNorm，对原 Add 的结果调用，作为数值参考；同时检查 residual 输出及跨层结果。

**实现要点**：用真实变量的后续使用决定保留输出，而不是仅按两次相邻调用决定删除中间量。实现应使用目标版本支持的 Ascend API/DSL。

## 2. Q/K Norm + RoPE：按实际计算顺序决定分块

1. 搜索 `q_norm`、`k_norm`、`_normalize_qk`、`rotary_emb`，进入实际模型方法，记录 blend、Norm、temperature、RoPE 中哪些存在及其顺序。
2. 写清 token、Q/K head、GQA 映射、归约维度和旋转位置。可按 `(token,k-head)` 分配 program 并处理相关 Q heads，目标映射不符时另设计。
3. 检查已有 `fused_qk_norm*` 是否真的覆盖当前分支，核查输出 dtype、位置输入及 cache 使用者。
4. 导入模型原 Q/K 方法与 RoPE 组合执行，分别比较 Q/K 输出；不能与自己重新推导的同一公式互证。

**实现要点**：先还原实际操作顺序，再决定 program 处理哪些 head。本项目的 QKV 重排 + L2Norm 是另一条调用链，不能直接套此 RMSNorm/RoPE 配方。

## 3. SwiGLU：分别验证权重合并和激活融合

1. 搜索 `self.w1`、`self.w3`、`F.silu(gate)*up`，确认确有两个独立投影及独立激活操作。
2. 将两路投影改为合并 Linear，权重加载时 gate 映射 shard0、up 映射 shard1，再调用框架 SiluAndMul。TP、量化布局及 scale 必须按目标框架核对。
3. 分别比较“合并 Linear vs 原两个 Linear”和“融合激活 vs 原 SiLU×up”，防止把权重接错与激活误差混为一谈。
4. 已有 `gate_up_proj`/`SiluAndMul` 是已融合线索，仍查实际调用；整条路径可能仍有 GEMM 和 activation 两个 kernel。

**实现要点**：源码改动不止新 kernel，还可能包括参数加载、分片和调用方；逐段验证后再测整链。

## 4. 锚定热点，定位后端调用点

以画像中的具体 kernel 为锚，检查前后操作与实际源码；时间邻近不证明依赖。目标在模型文件之外时，继续追 wrapper、后端、运行时 selector 和所需文件。

沿变量确认融合范围，导出补丁须包含新 kernel 文件及接线文件。使用真实原调用对照，再以独立参考交叉检查；性能使用稳定预热、交替 A/B 和同口径图回放。

## 5. 确认瓶颈与保留调优实现

运算量/访存量只用于初判，再用实测带宽和 Cube/Vector 指标交叉确认。两者都低时检查下发、占用率与等待，不直接判定为 launch-bound。

记录原后端、算法和输入签名；候选变慢先检查是否失去原调优实现。瓶颈类别不变不否定小幅收益，保留同口径实测结论。
