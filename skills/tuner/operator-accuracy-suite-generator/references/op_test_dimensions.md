# 大算子测试维度矩阵

按算子类型定义组合测试的维度空间。`gen_test_suite.py` 据此展开笛卡尔积。

## 设计原则

- **必含语义触发维度**：能改变算子计算路径的属性（如 FA 的 `causal`、`mask`）必须全覆盖，不能只取代表值。
- **shape 取边界 + 典型 + 大**：每维取 [最小、典型、最大] 三档，大 shape 暴露累加误差。
- **dtype 全覆盖**：算子支持的所有 dtype 都测，不同 dtype 硬件路径不同。
- **异常位型独立用例**：NaN / Inf / 零 / 最大值，语义变更类算子强制。

## 算子维度表

### flash_attention (FA)

| 维度 | 取值 | 说明 |
|---|---|---|
| dtype | fp16, bf16 | bf16 eps≈7.8e-3，累加误差大，重点测 |
| batch | 1, 8 | 1=单 batch，8=多 batch |
| heads | 8, 32, 64 | head 数 |
| seq_len | 128, 1024, 8192 | 128=短（decode），1024=典型，8192=长（prefill） |
| head_dim | 64, 128, 256 | 64=典型，256=大 head |
| groups (GQA) | 1, 4, 16 | 1=标准 MHA，16=GQA |
| causal | true, false | **必全覆盖**：causal 改计算路径 |
| mask | none, true | mask 分支必触发 |

组合：8 维全笛卡尔积过大，用边界 + 代表采样，上限 60 用例。**causal × mask 必全 4 组合**。

### matmul / grouped_matmul

| 维度 | 取值 | 说明 |
|---|---|---|
| dtype | fp16, bf16, fp32 | fp32 作 golden 参照 |
| M | 1, 64, 4096 | 1=decode，4096=prefill |
| N | 64, 1024, 8192 | |
| K | 64, 1024, 16384 | K 大时累加误差显（理论 K=1024 ≈1.2e-4） |
| transpose_a | false, true | |
| transpose_b | false, true | |
| groups (grouped_matmul) | 1, 8, 64 | grouped 专属 |

### rms_norm / layer_norm

| 维度 | 取值 | 说明 |
|---|---|---|
| dtype | fp16, bf16 | |
| D (normalized) | 64, 1024, 8192 | D 越大归约误差越大 |
| batch_dims | [B], [B, S] | 2D / 3D 输入 |
| epsilon | 1e-6, 1e-5 | 小 epsilon 易触发除零保护分支 |
| has_weight | true, false | false 测默认全 1 |
| zero_input | true, false | 零输入触发除零保护 |

### rope (rotary embedding)

| 维度 | 取值 | 说明 |
|---|---|---|
| dtype | fp16, bf16 | |
| seq_len | 128, 1024, 8192 | |
| head_dim | 64, 128 | 必须偶数 |
| rotate_half | true, false | 两种实现路径 |
| partial_rotate | 0.0, 0.5, 1.0 | 部分旋转比例 |

### moe (mixture of experts)

| 维度 | 取值 | 说明 |
|---|---|---|
| dtype | fp16, bf16 | |
| num_experts | 8, 64 | |
| top_k | 1, 2, 8 | |
| seq_len | 128, 1024 | |
| expert_capacity | 0 (不限), 128 | capacity 限流分支 |
| router_topk_affine | true, false | |

### quantize / dequantize

| 维度 | 取值 | 说明 |
|---|---|---|
| dtype_in | fp16, bf16 | |
| dtype_out | int8, fp8 | |
| scale_mode | per-tensor, per-token, per-channel | 三种量化粒度路径 |
| shape | [1,D], [B,S,D], [B,H,S,D] | |
| zero_point | 0, nonzero | 非零 zero_point 测偏移分支 |

## 异常位型用例（语义变更类强制）

对算法替换 / 近似公式 / dtype 转换的算子，强制加：

| 位型 | 构造方式 | 测什么 |
|---|---|---|
| NaN | 输入含 NaN 元素 | 校验链是否"全 NaN 一致即 pass"退化 |
| Inf | 输入含 ±Inf | 数值转换是否先销毁 Inf |
| 全零 | 输入全 0 | 归约除零保护 |
| 最大值 | 输入填 dtype 最大值 | 上溢保护 |
| 负零 | fp16/bf16 的 -0.0 | 符号位处理 |

## DSL 提示

- Ascend C / CATLASS：从 kernel 签名解析属性。
- Triton-Ascend：从 `@triton.jit` 函数签名 + `tl.constexpr` 解析属性维度。
- 自定义融合算子：从调用入口解析。
