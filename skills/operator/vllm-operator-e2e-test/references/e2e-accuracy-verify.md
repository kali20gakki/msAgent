# E2E 精度验证：单算子级 + 服务级两段式

复用 `ascend-fusion-op-replace/SKILL.md` 已成熟的两段式精度范式，适配 vLLM 推理场景。

## 第一段：单算子级精度对齐（E2E 前置门禁）

### 构造与实际 input 一致的 tensor

从 vLLM 实际运行中获取目标算子的真实 input shape/dtype（可从 profiler 的 `kernel_details.csv` 反查，或临时加 print 采集）：

```bash
# 从 ascend_pt 的 kernel_details.csv 找目标算子的 shape
grep -i "<kernel_name>" <ascend_pt>/ASCEND_PROFILER_OUTPUT/kernel_details.csv
```

构造随机 tensor，分送：
- **参考实现**：CPU 侧等价算子（如 `torch.nn.functional.scaled_dot_product_attention` 替代 FA Triton kernel）
- **优化算子**：回灌后的 NPU kernel

### 容差（dtype 自适应，复用 compare-result-analyzer）

| dtype | atol | rtol |
|---|---|---|
| float64 | 1e-9 | 1e-7 |
| float32 | 1e-4 | 1e-3 |
| float16 | 1e-3 | 1e-3 |
| bfloat16 | 5e-3 | 5e-3 |

判定：`Cosine Similarity > 0.999` 或 `MAE < 1e-4`。

可直接调用 compare-result-analyzer 的比对引擎：

```bash
python3 <compare-result-analyzer>/scripts/verify_op.py <compare.csv> \
    --op-list "<op_name>" -o unit_accuracy/verify.json
```

### 语义变更类须加额外用例

- 算法替换 / 近似公式 / dtype 转换 / 归约顺序改变（可能影响浮点结合律）：
  - 加边界值（0、最大值、最小值）
  - 加异常位型（NaN、Inf）——**必须审计校验链是否对 NaN 退化为"全一致即 pass"**
  - 加大 shape（暴露累加误差）

## 第二段：E2E 服务级精度验证

### 2a. 有 golden prompts（推荐）

构造一批固定 prompt + 期望输出，用 `vllm bench serve --temperature 0` 确定性生成：

```bash
# 用 gen_vllm_bench_cmd.py 生成
python3 <skill_dir>/scripts/gen_vllm_bench_cmd.py \
    --mode golden --model <model> --port <port> \
    --dataset-name random --num-prompts 50 \
    --random-input-len 128 --random-output-len 32 \
    --temperature 0 --result-dir e2e_accuracy/baseline --save-result
```

**对比口径**（参考 `ascend-fusion-op-replace/verification_workflow.md §对比口径锁定`）：
- baseline = 未做任何算子修改的原始 vLLM 版本，不是"上一次替换后的版本"。
- 每次算子修改独立对比 baseline，不累积。

判定：
- 确定性生成（temperature=0）下，修改前后输出**完全一致**或差异在可接受范围（仅标点 / 空白 / 长度差 1-2 token）。
- 不一致比例 > 2% 判定回归，须调查。

注意（随机数据集的已知噪声）：`--dataset-name random` 的 prompt 是无语义的随机 token id，
模型输出多为退化重复，top-1 logits 高度接近，贪心解码的并列打破受 batch 形状影响——
同一未修改服务两轮跑也可能有 ~10-30% 请求输出不同（实测）。因此 golden 对比**优先用真实
语义 prompt 集合**；用 random 数据集时须固定 `--max-concurrency 1` 并对差异做语义级复核，
不能直接按字面一致率判回归。

### 2b. 无 golden prompts（loss 级范式）

vLLM 启动时打开 loss 日志，跑 ≥50 次推理迭代：

判定（参考 `ascend-fusion-op-replace/verification_workflow.md`）：
- 修改前后 loss 序列 `diff ≤ 1%` 算通过。
- 早期迭代明显发散 → 提前结束，判定回归。

## 校验链审计（强制，不可跳过）

参考 `ops-performance-tuning/SKILL.md §精度保障机制`的"校验链本身必须先审计再采信"。

跑通校验脚本 ≠ 校验有效。须确认：

1. **golden 生成链真实可用**：标杆 aclnn 是否拒绝该场景（拒绝即断裂）。
2. **比对方式是位级还是数值转换**：数值转换可能先销毁 NaN/Inf，掩盖问题。
3. **掩码 / 跳过分支是否真执行**：实测踩坑——某 FIA 案例官方校验脚本对 NaN 位型退化为"全一致即 pass"，NaN 掩码是死代码。

校验链断裂或退化时：停止 E2E，改用语义仿真 golden（CPU 参考）并补充无异常位型辅助数据集，处置写入报告。

## bad case 检查表

vLLM-Ascend 已踩过的精度问题（来自 `precision-debugger/references/summary.md` KB-001~KB-017），算子改完后须核对：

| 算子类型 | 已知坑 |
|---|---|
| FA 类 | quant_sparse_flash_attention 不支持 mxFP8 的 KV 值（KB-011） |
| 融合算子 | split_qkv_rmsnorm_rope_kernel Triton 算子精度问题（KB-010） |
| conv1d | npu_causal_conv1d_custom 精度问题（KB-005） |
| scatter | npu_scatter_nd_update_v2 线性地址精度丢失（KB-008） |

完整清单见 `accuracy/precision-debugger/references/summary.md`。
