---
name: triton-pattern-cards
description: >
  Triton 算子优化 pattern 卡片库（41 张 pattern 卡 + 15 张扩展深化卡 + 4 张症状卡）。
  在机制选择阶段按"症状索引 → pattern 索引 → 1-2 张卡"的顺序细化优化方向，
  不替代 Bound 判定。适用于 Triton/Triton-Ascend 算子调优的证据核对与机制选择。
keywords: [triton, pattern, tuning, mechanism, symptom, card, mechanism-selection, tuner]
---

# Triton Pattern 卡片库（症状 → 模式的细化路由）

本 skill 提供 Triton 算子优化的**可执行知识卡片**：每张卡含 Summary / Use When / Avoid When / Signals（Code、Runtime/Profile、IR 三类信号）/ Optimization Strategy / Before-After 代码 / 验证要点，从实测调优案例沉淀。

**定位**：`ops-performance-tuning` 的 `optimize-triton.md` §4.2 提供约 30 个优化点的方向清单；本卡片库在命中方向后**下钻细化**——给出每类技术的适用条件、反例（Avoid When / Common Non-Matches）与实施细节。**不替代 Bound 判定**（Bound 证据先行，卡片只做机制选择与实施纪律）。

## 使用顺序

1. **已有 profiling/IR/代码证据时**，先读 [references/symptom_index.md](references/symptom_index.md) 按症状（high-scalar-overhead / high-transfer-pressure / poor-locality / weak-pipeline-overlap）选症状卡——卡内有 Evidence To Confirm、候选 pattern 方向与 Common Non-Matches（防误判）。
2. 再读 [references/pattern_index.md](references/pattern_index.md) 定位 1-2 张最相关的 pattern 卡（含 High Priority 优先节：autotune、grid-flatten-and-ub-buffering）。
3. 按 pattern 卡的 Use When / Avoid When 核对当前算子证据后实施；Verify 清单逐项确认。
4. 深度案例（FA/MLA/CV 融合、Cube-Vector 流水、跨核同步等）读 [references/patterns-extended/](references/patterns-extended/)（15 张扩展卡，含从 50+ 实测 case 收敛的方法论与目标函数）。

## 与 §4.2 优化点的映射示例

- 优化点 2 Tiling ↔ `tiling` / `effective-extent-tiling` / `flat-index-decode-tiling`
- 优化点 4 离散访存 ↔ `discrete_memory_access` / `gather-load`
- 优化点 7 Pass 消除合并 ↔ `merge-adjacent-stores` / `grid-flatten-and-ub-buffering`
- 优化点 11 Load 重排序 ↔ `reorder-load`
- 流水类 ↔ `software-pipeline` / `software-pipeline-dependency-profiling`

卡片库中 v1/v3 两个知识库版本已按并集合并（v3 内容优先）。来源：Tuner 实战与 cannbot-skills/triton-agent 知识库并集。
