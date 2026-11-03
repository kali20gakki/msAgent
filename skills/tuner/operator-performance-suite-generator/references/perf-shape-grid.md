# 性能 shape 网格模板

按算子类型定义覆盖 compute/memory/latency-bound 三区域的 shape 网格。`gen_perf_grid.py` 据此展开。

## 三区域定义（参考 diagnose-roofline.md）

| 区域 | 特征 | 算力强度 | 瓶颈 |
|---|---|---|---|
| **compute-bound** | 大 M/N/K，算力饱和 | 高（>> roofline 拐点） | AI Core 算力 |
| **memory-bound** | 小 M 大 K（权重搬运）或大 shape 低强度 | 低 | MTE2/MTE3 带宽 |
| **latency-bound** | 极小 shape | 极低 | launch 开销 / 同步 |

每个算子的网格**必须三区域都有 ≥3 个 shape**，否则 Roofline 画不出完整曲线。

## matmul / grouped_matmul

| 区域 | M | N | K | 说明 |
|---|---|---|---|---|
| latency | 1 | 64 | 64 | launch 主导 |
| latency | 1 | 128 | 128 | 同上，略大 |
| latency | 1 | 256 | 256 | |
| memory | 1 | 8192 | 16384 | 权重搬运主导（小 M 大 K） |
| memory | 8 | 8192 | 8192 | 低算力强度 |
| memory | 64 | 8192 | 4096 | |
| compute | 4096 | 8192 | 16384 | 算力饱和 |
| compute | 8192 | 8192 | 16384 | 同上，更大 |
| compute | 16384 | 8192 | 16384 | |

dtype 覆盖：fp16（主）、bf16（eps 大，累加误差不同路径）、fp32（golden 参照）。

## flash_attention

| 区域 | seq_len | heads | head_dim | groups | 说明 |
|---|---|---|---|---|---|
| latency | 1 | 8 | 64 | 1 | decode 单 token |
| latency | 1 | 32 | 128 | 16 | GQA decode |
| memory | 128 | 8 | 64 | 1 | 短 seq，搬运主导 |
| memory | 256 | 8 | 128 | 1 | |
| compute | 8192 | 32 | 128 | 1 | 长 seq prefill，算力饱和 |
| compute | 8192 | 64 | 128 | 16 | 大 batch + GQA |
| compute | 16384 | 32 | 256 | 1 | 超长 seq |

## rms_norm

| 区域 | D | batch × seq | 说明 |
|---|---|---|---|
| latency | 64 | 1×1 | 极小 |
| memory | 8192 | 1×1 | 大 D 单元素，带宽主导 |
| memory | 1024 | 1×8192 | 长 seq 归约带宽 |
| compute | 4096 | 8×8192 | 大 D 大 batch |

## rope

| 区域 | seq_len | head_dim | 说明 |
|---|---|---|---|
| latency | 1 | 64 | decode |
| memory | 128 | 256 | 短 seq 大 head_dim |
| compute | 8192 | 128 | 长 seq |

## moe

| 区域 | seq_len | num_experts | top_k | 说明 |
|---|---|---|---|---|
| latency | 1 | 8 | 1 | 单 token |
| memory | 128 | 64 | 1 | router 选址开销 |
| compute | 8192 | 64 | 8 | 大 batch 多 expert |

## 网格生成策略

- **必含三区域**：每区域 ≥3 shape，由 `--ensure-regions compute,memory,latency` 强制。
- **dtype 两档**：fp16（主测）+ bf16（路径差异），fp32 作 golden 参照。
- **超 --max-shapes 时降采样**：每区域保留 [首, 中, 尾] 3 个，保证区域覆盖不丢。
- **算力强度估算**：生成时计算每个 shape 的 ops/byte（如 matmul = 2*M*N*K / (M*K + K*N + M*N) / dtype_bytes），标注预期区域，便于 Roofline 拟合前预判。
