# GDN decode prep 链融合（Qwen3.8-27B / vllm-ascend）

## 基本信息

- 算子类别：搬运/胶水链（reshape 拷贝 ×3 + torch.cat + l2norm ×2）；DSL：Triton-Ascend + Python 编排
- 来源可信度：一手实测（bitwise 精度 + 复采 kernel 消失 + E2E 多轮中位；产物已清理，数据留档可复现）
- 环境：vllm-ascend v0.23.0rc1（f4a08bd）/ 910B3 TP2 / CANN 9.1.0 / decode M=8（2026-10）

## 问题与瓶颈

GDN 每层每 step 的 `rearrange_mixed_qkv` prep 链：split → 3×reshape 拷贝（5.06µs）→
torch.cat（3.87µs）→ l2norm×2（2.83µs），合计 **11.76µs/层·step**（×48 层 ≈ 0.56ms/step，decode step 45.3ms）。

## 消除路线评估（受阻，勿据此关闭）

l2norm 内部 `x.view(-1, d)` 对 strided 视图非法；下游 conv1d/递推算子要求 contiguous
→ 消除不可行，**但只否决消除路线**（skill §1 回退链：升级机制 B）。

## 优化方法（布局直达融合）

单 Triton kernel `fused_gdn_decode_prep_qkv` 替代整条链：

- 下标按「原始布局 → 最终布局」直接映射，不复刻「先 cat 再切」；
- l2norm 并入 kernel（fp32 累加 → rsqrt → bf16 回写，与原 kernel 逐项位级对齐）；
- `HAS_BA` constexpr 裁剪变体，无运行时分支；扁平网格 grid=(T,2) + [32,128] 块 + 带掩码 store；
- decode-only 快速路径，prefill/spec 保留原实现。

## 性能对比

| 指标 | 前 | 后 |
|---|---|---|
| prep 链耗时 | 11.76 µs | 2.69 µs（**-77%**，6 kernel → 1，净减 5/层·step） |
| 精度 | — | bitwise（含 NaN/Inf 位置一致） |
| 复采确认 | ConcatD/l2norm 在列 | **消失**，新 kernel 占 0.5% |
| E2E | 机制 A 单独 +6.3% | A+B **+8.4%**（B 边际 ≈ +2pp） |

**device 投射仅 ~1-2%，实测 E2E ≈ 投射 ×2**（launch 削减间接收益）。

## 路由启示与反面判例

另一次循环中同热点被错误关闭："消除需下游接受 strided——消费链脆弱；残余 <1% E2E"。
两处错误：①把消除路线的阻断理由当融合的否决依据（布局直达不需下游改动）；②仅按
device 直减否决准入（漏算 launch 间接收益）。正确路由：消除受阻 → 3.1 判据核验 →
进入机制 B，收益由实测裁决。

## 适用范围与警示

- 融合止步于轻量变换，大矩阵乘/大归约不得纳入；
- 下标映射与模型 q/k/v 宽度布局强相关，换模型/TP 需重推；
- 写边界按目标布局独立核算，防越界。
