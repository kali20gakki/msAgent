# Ascend 算子融合规则

只有当融合改变了主要瓶颈时才推荐融合。时间相邻或名称匹配本身不能证明张量依赖、Dtype/Layout 兼容或融合合法。

## 基本原则

- 优先处理当前工作负载中重复出现且累计时间有影响的序列；
- 区分主机收益和设备收益；
- 深度融合可能减少中间 Tensor 落地并改善流水线，浅层融合更可能只减少发射和调度开销；
- 每条建议都应给出次数、累计时间、预期收益层和验证指标。

## 融合机会信号

- 高频短算子形成稳定序列；
- AI Core 前后有大量 Elementwise 或 Vector 算子；
- 重复 `Cast`、`TransData`、`Transpose`；
- 多个小算子带来明显 launch、等待或调度开销。

不要根据单次出现、低累计时间或算子名称单独推荐融合。

## 常见模式

在热点重复路径中检查：

- `RotaryMul` / `RotaryMulGrad`；
- `RmsNorm` / `RmsNormGrad`；
- `ScaledMaskedSoftmax` / `ScaledMaskedSoftmaxGrad`；
- `MatmulAllReduce`；
- `FlashAttentionScore`；
- `SwiGlu`。

这些模式只是排查入口，不是自动推荐结果。

## Cube、Vector 和小算子融合

- Cube-Vector：关注是否减少中间结果落地和数据搬运；
- Vector-Vector：关注是否减少重复加载、存储或 Cast；
- 小算子融合：仅在 launch/dispatch 开销占主要影响时优先考虑。

## 不应强推融合的情况

- 序列累计时间很低；
- 不在关键路径；
- 融合后仍受同一流水线约束；
- 缺少足够的序列、Shape 或依赖证据；
- 需要大范围改模型代码但收益没有测量依据。

## 输出要求

说明重复序列、次数、累计时间、主机或设备收益层、具体实验和应改善的指标。没有具体模型代码和依赖证据时，不生成替换实现代码。
