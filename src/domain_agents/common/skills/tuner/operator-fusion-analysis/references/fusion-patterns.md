# 融合模式卡：源码定位与 Ascend 约束

模式命中只提供线索，不证明可融合；还须核实依赖、数值与资源约束。

## Residual Add + RMSNorm

搜索 `hidden_states + residual`、`input_layernorm`、`post_attention_layernorm`、`ffn_norm`。候选把残差相加并入紧随的 RMSNorm；核查框架已有双输入 norm 返回的 normalized output 与 residual contract。跨层 residual threading 必须覆盖下一层输入和最终 norm，不能吞掉最后一次 add。

残差还供后续层使用时，保留其 dtype、写回、别名与可见顺序，只计算确实消失的流量。`norm(x,residual)`/`fused_add_rmsnorm` 是已有融合线索，需查实际 dispatch，不能仅因名字出现就宣布整个路径已融合。原框架 add + norm 作为参考；量化或 FP32 residual 不按普通 BF16 add 推断。

## Scaled Residual Add + RMSNorm

搜索 `residual_multiplier`、`attention_multiplier`、`branch * scale + residual`。融合缩放、add、norm；若延迟到下一层 norm，必须让接口传递原始 branch 并精确应用一次 scale。没有后继 norm 的最后分支单独处理。核查 scalar/per-channel 广播、残差输出和乘加舍入；`scaled_add_rmsnorm` 为已有实现线索。

## SwiGLU gate/up projection + SiLU × up

搜索 `w1`、`w3`、`gate_up_proj`、`F.silu(gate) * up`、`SiluAndMul`。两路投影可考虑 merged projection，再用已支持的 fused activation。核对 gate/up 权重加载到正确 shard，bias、TP 切分、量化 scale 和合并后矩阵效率；合并 GEMM 与原两路 Linear 分别验证，activation 与原操作验证。

这一方案可能仍是 GEMM + activation 两次 kernel，收益来自投影合并和 activation 融合；不能宣称整条链变成一个 kernel。现有 `gate_up_proj`/`SiluAndMul` 必须核查是否已经覆盖目标分支。无对应 GEMM 能力和预算时停在设计或选其他候选。

## Q/K Norm + blend/temperature + RoPE

搜索 `q_norm`、`k_norm`、`_normalize_qk`、`_add_grouped_qk_means`、`rotary_emb`、`clamp_temp`。按真实顺序考虑 grouped blend → norm → temperature → RoPE 的子集；可按 (token,k-head) 设计 program 并处理其关联 Q heads，具体网格由实际布局与资源决定。

核对 q-head/k-head 映射、每步 reshape、归约轴、epsilon、旋转配对/维度、位置、输出 dtype 和 cache 外部读者。参考调用真实 QK 方法及 RoPE；`fused_qk_norm*` 仅作已有实现线索。Ascend 必须验证后端支持，不复用 CUDA/ROCm 专用实现。

## Hybrid attention/SSM scale + combine

搜索 `attn_in_mult`、`ssm_in_mult`、`attn_out_mult`、`ssm_out_mult`。横向 prescale 可共享 hidden 读取并分别输出两路缩放值；combine 可合并 `attn_out*a + ssm_out*b`。必须保留两路输入/输出和累加精度，核查分支完成/stream 等待。共享输入减少读，不代表可删除两个外部消费者所需的输出写。

`fused_scales` 等仅作已有路径线索。是否支持 Hybrid/Mamba 以目标环境探针为准，skip 不代表通过。

## Dual affine scaling

搜索 `ResidualScaling`、`residual_bias`、`residual_scale`、`has_residual`、`(x+bias)*scale`。hidden 与可选 residual 的两路 affine 可横向合并，保持 bias/scale 广播、分支缺失、dtype 和所有输出。输出精度以实际框架 contract 为准，不擅自改变 BF16/FP32 接口。参考实际 affine forward；`fused_residual_scaling` 是需查证的已有实现标记。

## 扩展候选

[融合方法](fusion-methodology.md)还适用于 norm+quant、RoPE+KV write、collective+norm、MoE routing+dispatch 和 GEMM prologue/epilogue。每类先完成本技能的消费者、归约/scale 粒度、状态/同步与 tile 合同，再写 `chain.json`。量化输出、cache 更新、路由 metadata、残差等链外可见结果不能在流量账中删掉。
