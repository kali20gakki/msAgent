# 校验链审计（强制，不可跳过）

> 复用 `ops-performance-tuning/SKILL.md §精度保障机制`的"校验链本身必须先审计再采信"原则。

## 核心原则

**跑通校验脚本 ≠ 校验有效。** Ascend 生态校验链普遍脆薄，必须审计三件事：

### 1. golden 生成链真实可用

确认 CPU 参考实现真实支持当前测试的 shape/dtype/属性组合：

```python
# 示例：FA 的 CPU 参考是否支持 bf16 + GQA
import torch, torch.nn.functional as F
try:
    F.scaled_dot_product_attention(q, k, v, ...).shape  # 试跑
except Exception as e:
    # 参考实现不支持 → golden 链断裂
    print(f"ref_unsupported: {e}")
```

常见断裂：
- `F.scaled_dot_product_attention` 不支持某些 head_dim / GQA groups 组合。
- 标杆 aclnn 拒绝该场景（CANN 原生算子不支持）。
- 参考实现只支持 fp32，bf16 需先 cast（cast 会销毁 NaN/Inf）。

断裂时：停止该用例，改用语义仿真 golden（手写 CPU 参考，保持工程原容差）。

### 2. 比对方式：位级 vs 数值转换

| 方式 | 风险 | 审计 |
|---|---|---|
| 位级（bitwise） | 低 | 直接比每个 bit |
| 数值转换（max_diff/rel_err） | 中 | **数值转换可能先销毁 NaN/Inf**：bf16 → fp32 cast 后 NaN 变 NaN（OK），但某些位型转换可能归一化 |

确认比对引擎（`compare-result-analyzer` 的 `_verify_core.py`）用的是数值比对（max_diff / max_rel_err），对 NaN 单独标记（不参与数值统计，但记录出现）。

### 3. 掩码 / 跳过分支是否真执行

实测踩坑（来自 `ops-performance-tuning/SKILL.md`）：

> 某 FIA 案例官方校验脚本对 NaN 位型退化为"全一致即 pass"，NaN 掩码是死代码。

审计方式：
- **mask 分支**：构造一个 mask 会改变输出的用例（如 mask 掉一半 token），确认输出确实变化，证明 mask 真触发。
- **零向量分支**：rms_norm 输入全零，确认输出不是全 NaN（除零保护真触发）。
- **capacity 限流分支**：moe 超容量时确认 token 真被丢弃，不是静默放行。

```python
# mask 真触发验证
out_no_mask = fa(q, k, v, mask=None)
out_with_mask = fa(q, k, v, mask=half_mask)
assert not torch.allclose(out_no_mask, out_with_mask), "mask 分支可能是死代码"
```

## 审计输出格式

写入 `audit.md`：

```text
## 校验链审计

### golden 生成链
- 参考: torch.nn.functional.scaled_dot_product_attention
- 支持性: [可用] fp16/bf16, GQA groups≤16, head_dim≤256
- 不支持: bf16 + groups=64 (改用语义仿真)

### 比对方式
- 方式: 数值 (max_diff / max_rel_err)
- NaN 处理: 单独标记不参与统计 [有效]

### 掩码 / 跳过分支
- mask 分支: [已验证真触发] (half_mask 输出与无 mask 不同)
- 零向量分支: [已验证] (全零输入输出非全 NaN)
- capacity 限流: [未测] (moe 非本次算子)
```

## 校验链退化时的处置

1. 停止该用例的精度判定。
2. 改用语义仿真 golden（手写 CPU 参考）。
3. 保持工程原容差（不自创）。
4. 补充无异常位型的辅助数据集。
5. 处置过程写入 audit.md 并在最终报告标注"该用例校验链退化"。
