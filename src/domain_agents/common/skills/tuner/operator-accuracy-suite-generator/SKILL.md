---
name: operator-accuracy-suite-generator
description: >-
  Generate and run combinatorial accuracy test suites for large Ascend NPU
  operators (FlashAttention, matmul, RMSNorm, RoPE, MoE, etc). Use when a tuned
  operator needs systematic accuracy validation beyond the project's built-in
  tests — "生成精度测试套", "算子精度验证", "大算子组合测试", "FA 精度测试".
  Generates shape/dtype/attribute combinations (e.g. FA: causal × mask ×
  seq_len × dtype × GQA groups), constructs semantic-correct inputs, runs
  CPU-reference vs NPU-optimized comparison via the compare-result-analyzer
  verify_op engine, audits the verification chain, and produces a per-case
  pass/fail + overall coverage report. Do not use for single-operator
  performance tuning (use ops-performance-tuning); whole-network model
  accuracy is out of scope for the kernel role (its eval tooling provides
  no accuracy test).
keywords: [accuracy, precision, test-suite, combinatorial, FA, matmul, RMSNorm, verify, golden]
---

# 大算子精度测试套生成

为优化后的大算子（FlashAttention / matmul / RMSNorm / RoPE / MoE 等）**自动生成组合精度测试套**，补齐仓内缺失的 combinatorial 测试能力，复用 `compare-result-analyzer` 的 `verify_op.py` 比对引擎做 CPU 参考 vs NPU 优化算子的数值对比。

## 为什么需要这个 skill

仓库现状（实测结论）：
- `ops-performance-tuning` 的精度门禁测的是**单算子级**，容差只能来自**工程自带测试**，禁止自创容差。
- 现有测试**全靠工程自带**（lit / gtest / optest / cann-samples / `test_*.py`），**没有组合测试用例生成器**。
- 业界 FA 等大算子的 PR 普遍只测**单一 shape**（如 `pr_tilelang_gqa_bwd_pr1494.md` 只测 B=8 H=32 N=1024），缺组合覆盖。
- Ascend 生态校验链**普遍脆薄**（SKILL.md 警告"全 NaN 一致即 pass"退化）——必须审计校验链，不能只跑通。

本 skill 补齐缺口：**按算子类型的维度组合矩阵生成测试用例 → 构造语义正确输入 → 调 verify_op.py 比对 → 审计校验链 → 输出覆盖报告**。

## 任务边界

- 算子已可运行（通过 ops-performance-tuning Step 2 编译门禁）：执行本流程。
- 算子未编译通过 / 精度未对齐基线：停止，回 ops-performance-tuning。
- 回灌后单算子精度验证：转 `vllm-operator-e2e-test`。kernel 角色不做整网模型精度验证（评测工具不提供精度测试，健康/冒烟不构成精度证据）。
- 纯性能测试（不涉及精度）：转 `operator-performance-suite-generator`。

## 必须解析的输入

| 字段 | 获取位置 | 缺失时处理 |
|---|---|---|
| 算子类型（FA / matmul / rms_norm / rope / moe / ...） | 用户输入或从 kernel 函数名推断 | 必须有，决定测试维度矩阵 |
| 支持的 dtype 空间 | 算子源码 / 注册信息 / 用户声明 | 默认 [fp16, bf16] |
| 支持的 shape 范围 | 业务场景 / vLLM 实际 shape / 用户指定 | 默认查 op_test_dimensions 取算子类型默认值 |
| 算子属性（causal / mask / groups / transpose） | 算子源码签名 | 从签名自动解析 |
| CPU 参考实现 | `torch.nn.functional.*` / `torch.*` 原生 API | 必须有；无法找到时询问用户 |
| 容差覆盖 | 默认复用 `_DTYPE_TOLERANCE` | 用户可覆盖 |

## 执行流程

### Step 1：建立产物目录

```text
accuracy_artifacts/<operator>/
├── test_suite.json          # 生成的测试用例组合矩阵
├── results/                 # 每个用例的 verify 结果
│   ├── case_001.json
│   └── ...
├── audit.md                  # 校验链审计记录
└── report.md                 # 最终精度覆盖报告
```

### Step 2：生成测试用例组合矩阵

读取 [op_test_dimensions.md](references/op_test_dimensions.md)，按算子类型取维度矩阵，用 `gen_test_suite.py` 笛卡尔积展开：

```bash
python3 <skill_dir>/scripts/gen_test_suite.py \
    --op-type flash_attention \
    --dtypes fp16,bf16 \
    --shapes "seq_len=128,512,2048;heads=8,32;groups=1,16" \
    --attrs "causal=true,false;mask=true,false" \
    --max-cases 60 \
    --output accuracy_artifacts/flash_attention/test_suite.json
```

组合策略（控制成本，参考 ops-performance-tuning 的"不硬编码轮数"原则）：
- **全组合**：维度数少时全笛卡尔积。
- **边界 + 代表值采样**：维度多时，每维取 [最小、典型、最大] 三档 + 全维度的代表值组合，上限 `--max-cases`。
- **必含异常位型**：NaN / Inf / 零 / 最大值 用例（语义变更类算子强制）。

### Step 3：构造语义正确输入

每个用例按算子语义构造输入 tensor：
- **FA**：Q / K / V（shape `[B, H, N, D]`）、可选 mask、scale。
- **matmul**：A / B（shape `[M, K]` / `[K, N]`），可选 transpose 属性。
- **rms_norm**：x（shape `[*, D]`）、weight、epsilon。

构造策略复用 `compare-result-analyzer/_verify_core.py` 的 `make_tensor_from_stats` 范式：
- 区间宽松 → `randn`；区间紧 → `truncnorm`（逆 CDF 截断正态）。
- 构造质量校验：l2norm 偏差 ≤5%、clamp 比例 ≤10%，超标降级标记。
- CPU 与 NPU 用**同一份数据**构造 leaf tensor 对（`construct_tensor_pair`），确保两边输入完全相同，diff 只反映计算差异。

### Step 4：运行比对

调用 `compare-result-analyzer` 的比对引擎（详见 [audit-verification-chain.md](references/audit-verification-chain.md)），两级判定口径均落盘：

```bash
# 生成执行计划（默认 dry-run）
python3 <skill_dir>/scripts/run_accuracy_suite.py \
    --suite test_suite.json \
    --op-name "<npu_op_name>" \
    --ref "torch.nn.functional.scaled_dot_product_attention" \
    --compare-analyzer-dir <path_to_compare-result-analyzer> \
    --output accuracy_artifacts/flash_attention/results/

# 实际执行（需 torch + torch_npu）：op/ref 为 dotted 路径或 file.py:attr
python3 <skill_dir>/scripts/run_accuracy_suite.py \
    --suite test_suite.json \
    --op-name /path/to/kernel.py:flash_attn \
    --ref "torch.nn.functional.scaled_dot_product_attention" \
    --exec --device npu \
    --output accuracy_artifacts/flash_attention/results/
```

执行模式说明：
- 内置 matmul / flash_attention / rms_norm 的标准签名输入构造（含 GQA、causal、mask、zero_input）；
  rope / moe 等签名差异大的算子须提供 `--input-builder file.py`（定义 `build_inputs(case)`
  返回 `{"ref": (args, kwargs), "npu": (args, kwargs)}`）。
- CPU 与 NPU 用同一份数据（先 CPU 构造再 `.to(device)`），diff 只反映计算差异；
  每个 case 用 case_id 派生的稳定种子，可复现。
- 异常位型用例（nan/inf/zero/maxval）自动注入到首个浮点输入；NaN/Inf 位置不一致直接判
  fail（防"全 NaN 一致即 pass"退化）。
- 逐用例结果落 `results/case_XXX.json` 与 `abnormal_*.json`，退出码非 0 表示有 fail/error。

判定口径（两级，均写入用例 JSON）：
- **strict**（`_verify_engine.py` 口径）：`shape_match AND (max_diff < atol) AND (max_rel_err < rtol × 100)`，
  相对误差为百分比（`|NPU - CPU| / |CPU| × 100`，分母 clamp 1e-12）。
- **similarity**（ascend-fusion-op-replace / vllm E2E 单算子门禁口径）：`cosine_similarity > 0.999 OR max_diff < atol`。
- 最终 `passed = shape 一致 AND NaN/Inf 位置一致 AND (strict OR similarity)`；strict 单独不过
  而 similarity 过的用例，报告中标注"建议放宽该场景 rtol 或修复累加"。

容差表（dtype 自适应，复用 `_DTYPE_TOLERANCE`）：float64 (1e-9/1e-7)、float32 (1e-4/1e-3)、
float16 (1e-3/1e-3)、bfloat16 (5e-3/5e-3)。forward + backward 双向验证走 verify_op.py 的 CSV 驱动路径。

### Step 5：校验链审计（强制）

读取 [audit-verification-chain.md](references/audit-verification-chain.md)，确认：
1. **golden 生成链真实可用**：CPU 参考实现是否真实支持该 shape/dtype（如 `F.scaled_dot_product_attention` 是否支持 bf16 + GQA）。
2. **比对方式是位级还是数值转换**：数值转换可能先销毁 NaN/Inf。
3. **掩码 / 跳过分支是否真执行**：FA 的 mask 分支、RMSNorm 的零向量分支是否真触发，不是死代码。

校验链断裂或退化时：停止，改用语义仿真 golden（手写 CPU 参考）并补充无异常位型辅助数据集，处置写入 audit.md。

### Step 6：输出精度覆盖报告

`accuracy_report.py` 汇总：

```text
## 算子 <name> 精度测试报告

### 覆盖
- 用例总数: 60，通过: 58，失败: 2
- 维度覆盖: dtype ×2, seq_len ×3, heads ×2, groups ×2, causal ×2, mask ×2

### 失败用例
| case_id | shape | dtype | attr | max_diff | max_rel_err | 原因 |
|---|---|---|---|---|---|---|
| case_023 | seq=2048,heads=32,groups=16 | bf16 | causal=true,mask=true | 0.012 | 8.5% | GQA+bf16+causal 累加误差超阈 |

### 校验链审计
- golden 生成链: torch.nn.functional.scaled_dot_product_attention [可用]
- 比对方式: 数值（max_diff/max_rel_err）[有效]
- mask 分支: 已验证真触发 [通过]

### 结论
- 算子级精度 [通过]（58/60），2 个 GQA+bf16 边界用例超容差，建议放宽该场景 rtol 或修复累加
```

## 失败分流与禁止事项

| 失败 | 处理 |
|---|---|
| CPU 参考实现不支持该 shape/dtype | 标记该用例 `skipped: ref_unsupported`，不判定 pass/fail |
| NPU 算子该用例崩溃 / NaN | 标记 `fail: crash/NaN`，写入 bad-case-checklist 比对 |
| 校验链退化（全 NaN 一致即 pass） | 停止，改语义仿真 golden |

禁止：跳过校验链审计；用 smoke shape 替代目标用例；自创业务容差（容差只能用 `_DTYPE_TOLERANCE` 或工程原容差）；只展示通过用例隐藏失败用例。
