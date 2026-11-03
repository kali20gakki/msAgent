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

golden prompts 组织为 AISBench 自定义 qa 数据集（jsonl，每行
`{"question": "<prompt>", "answer": "<可选参考答案>"}`，格式见
`assets/golden_prompts.example.jsonl`；**优先真实语义 prompt，数量建议 ≥64**）。
用 `gen_aisbench_cmd.py --mode golden` 确定性生成（temperature 0 + 固定 seed +
默认 batch_size 1——batch 组合数值微扰会破坏逐字复现）：

```bash
python3 <skill_dir>/scripts/gen_aisbench_cmd.py \
    --mode golden --model-name "<served_model_name>" --port <port> \
    --custom-dataset-path golden_prompts.jsonl \
    --work-dir e2e_accuracy/baseline
# dry-run 打印命令；确认后追加 --exec 执行
```

逐请求输出落盘在 `<work_dir>/<时间戳>/predictions/<abbr>/*.json`（记录命令
输出中的 "Base path of result&log" 时间戳目录）。

**对比口径**（参考 `ascend-fusion-op-replace/verification_workflow.md §对比口径锁定`）：
- baseline = 未做任何算子修改的原始 vLLM 版本，不是"上一次替换后的版本"。
- 每次算子修改独立对比 baseline，不累积。

**判定（底座法，与控制面 Q 阶段锁定口径一致）**：该服务栈 temp 0 同 seed
也无法逐字 100% 复现（batch 组合数值微扰），判定基准是 **Baseline 自身轮间
一致率底座**，用 `compare_aisbench_predictions.py`：

```bash
# baseline 侧 >=3 轮互比建底座（D 阶段跑；也可 2 轮起步）
python3 <skill_dir>/scripts/compare_aisbench_predictions.py \
    --baseline r1.json --baseline r2.json --baseline r3.json \
    --output e2e_accuracy/baseline_floor.json

# Q 阶段：optimized 对各 baseline 轮比，中位数 >= 底座下沿（min）判 pass
python3 <skill_dir>/scripts/compare_aisbench_predictions.py \
    --baseline r1.json --baseline r2.json --baseline r3.json \
    --optimized opt_r1.json \
    --output e2e_accuracy/golden_compare.json
```

- 优化后一致率中位数 ≥ 底座下沿 → 判"无可归因回归"。
- 低于底座下沿**不得单次判否**——先加采样轮次或扩大 prompt 集（一致率是
  二项量，n=32 时置信区间约 ±14pp，判定须用 ≥2 组优化-基线配对取中位），
  复测仍稳定低于（或微基准精度同时失败）才判回归。
- baseline 仅 1 份（单配对模式）：无底座可建，passed 按 match_rate 阈值
  判定（≥100% 一致 pass、<99% fail、[99,100) 未知不落 passed——加采样轮次
  后复测），与 `e2e_projection_report.py` 的口径同款。**判定权归
  `compare_aisbench_predictions.py` 一处**，下游（执行器/投射报告）只读
  `passed`/`mismatch_count`，不再各自折叠判读。
- `--optimized` 可重复传入（多份复测采样）：每份 optimized 对每个 baseline
  各比一次，聚合一致率＝配对全集中位数；golden_compare.json 落 `mismatch_count`
  真值计数（最差配对），`mismatch_examples` 是其截断示例
  （`--max-mismatch-show`，默认 10）。
- mismatch 明细落盘在 golden_compare.json，须抽样做**语义级复核**（仅标点/
  空白/长度差 1-2 token 的差异可接受），不能只看字面一致率。

### 2b. 无 golden prompts（loss 级范式）

vLLM 启动时打开 loss 日志，跑 ≥50 次推理迭代（负载用
`gen_aisbench_cmd.py --mode perf` 或 `--mode pressure` 提供）：

判定（参考 `ascend-fusion-op-replace/verification_workflow.md`）：
- 修改前后 loss 序列 `diff ≤ 1%` 算通过。
- 早期迭代明显发散 → 提前结束，判定回归。

> **已知边界（编排器接管面，降级标注非实现）**：本节范式未机器化——编排器
> （tuner_orchestrator）里无 golden 时精度比对整体跳过（E2E_VALIDATE 段不派
> 任何 loss 级任务）。要按本节判定，须人工执行并把结论带回；编排器无人值守链
> 上无 golden 的 run 精度面裸奔属已知边界（盘点缺口 D 的降级标注）。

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
