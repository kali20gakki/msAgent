# Bad Case 检查表（来自 vLLM-Ascend 已踩坑案例）

> 来源：`skills/accuracy/precision-debugger/references/summary.md` KB-001 ~ KB-017。
> 算子改完后须核对这些已知坑，作为组合测试之外的定向回归检查。

## Triton 算子类

| KB | 算子 | 现象 | 触发条件 | 测试套覆盖建议 |
|---|---|---|---|---|
| KB-010 | split_qkv_rmsnorm_rope_kernel | 融合算子精度问题 | 图模式自动使能 fuse_qknorm_rope pass | 融合算子 + 各子算子单独对比 |
| KB-005 | npu_causal_conv1d_custom | 精度问题 | 特定 shape | conv1d + 不同 seq_len / kernel_size 组合 |

## FA / Attention 类

| KB | 算子 | 现象 | 触发条件 | 测试套覆盖建议 |
|---|---|---|---|---|
| KB-011 | quant_sparse_flash_attention | 不支持 mxFP8 的 KV 值 | KV 量化为 mxFP8 | FA + int8/fp8 KV dtype 组合 |
| KB-013 | flash_attention | 序列长度超阈值时精度退化 | seq_len 超某阈值 | FA + 大 seq_len (8192+) 边界用例 |

## Scatter / Index 类

| KB | 算子 | 现象 | 触发条件 | 测试套覆盖建议 |
|---|---|---|---|---|
| KB-008 | npu_scatter_nd_update_v2 | 线性地址精度丢失 | 特定 index pattern | scatter + 边界 index (越界 / 重复 / 大 stride) |

## MoE / 量化类

| KB | 算子 | 现象 | 触发条件 | 测试套覆盖建议 |
|---|---|---|---|---|
| KB-016 | quant / dequant | 量化粒度切换时精度差 | per-tensor ↔ per-token 切换 | quantize + scale_mode 全组合 |
| KB-017 | moe router | top_k 选取边界 | top_k tie（多 expert logits 相同） | moe + top_k + 人为制造 tie |

## 通用检查项（所有算子）

- [ ] 算子是否在 bf16 下累加误差超阈（bf16 eps≈7.8e-3）？
- [ ] 算子是否在大 shape（K 或 seq_len 大）下误差放大？
- [ ] 算子 mask / 跳过分支是否真触发（非死代码）？
- [ ] 算子是否对 NaN/Inf 位型退化为"全一致即 pass"？
- [ ] 融合算子的各子算子单独对比是否一致（防融合引入误差）？

## 使用方式

`run_accuracy_suite.py` 跑完组合测试套后，定向加这些 bad case 作为回归检查：

```bash
python3 <skill_dir>/scripts/run_accuracy_suite.py \
    --suite test_suite.json \
    --extra-cases references/bad-case-checklist.md \
    ...
```

每个 bad case 命中即标记 `regression: <KB-id>`，写入报告"已知坑回归"小节。
