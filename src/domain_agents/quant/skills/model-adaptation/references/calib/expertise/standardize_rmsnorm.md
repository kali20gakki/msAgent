# 非标准 RMSNorm 的标准化

## 1. 为什么需要标准化 RMSNorm

平滑（Smooth）和 QuaRot 的 LN 融合，本质都是「把 norm 的增益吸收进一个缩放」。它们的前提是增益以**显式乘性参数** γ 出现：

    y = x̂ * γ,      x̂ = x / sqrt(mean(x²) + eps)

而零中心化（非标准）形式把增益藏在参数内部：

    y = x̂ * (1 + w),     w 以 0 为中心

平滑的推导是 `γ' = γ / s`、`W' = W · diag(s)`，从而

    W' · (x̂ ⊙ γ') = W · diag(s) · diag(1/s) · diag(γ) · x̂ = W · (x̂ ⊙ γ)

若把 `w` 当成 γ 直接套用：

- **写成 `w' = w / s`**：实际增益变成 `1 + w/s`，而要求是 `(1 + w)/s`。两者之比 `(s + w)/(1 + w)`：`w = 0.5, s = 2` 时要求 0.75、实际 1.25，**偏 1.667×**。不报错，只是 logits 缓慢变差。
- **融合更彻底**：融合实现把 norm 权重吸收进线性层后，会把 norm 权重置为 `1.0`（它假定「恒等 = 1.0」）。零中心化模块的前向仍是 `x̂ * (1 + 1.0) = 2x̂`，等于**每个被融合的 norm 多乘一个常数 2**；同时吸收进权重的是 `w ≈ 0` 而不是 `1 + w`，相关列被压到接近 0。

所以唯一等价的顺序是：**先把 `w` 换成 `γ = 1 + w`（下称「标准化」），再做 `γ / s` 或融合**。本文件只做这一件事。

## 2. 标准化的目标形式与硬约束

标准化 = 把参数 `w` 换成 `γ = 1 + w`，并让模块前向不再自带 `+1`。这是实数域恒等变换，逐元素不改变任何输出。

| 约束 | 原因 |
|---|---|
| `γ = 1 + w` 在 **fp32** 下计算并保存 | bf16 在 1.0 附近 ulp = 2⁻⁷ ≈ 0.0078；`w = 0.001` 会被存成 1.0，还原后得 0，该通道增益从 1.001 变成 1.0 |
| 覆盖模型内**全部**该类模块 | 漏一层就只有那一层停留在非标准形式，后续融合在该层失配；这是静默错误，不会在转换时报错 |
| 转换**幂等** | 同一模块可能被多条路径访问（`init_model`、逐层构建、多塔入口），已标准化必须直接跳过 |

「全部」不是靠人工核对，而是靠转换后**全模型扫描断言**来保证，见 §3.3。

## 3. 转换：实现与调用点

标准化必须在「模型（或层）构造完成」之后、任何融合/平滑之前完成。

### 3.1 标准形式的模块

```python
import torch
from torch import nn


class StandardRMSNorm(nn.Module):
    """前向不含 +1 的标准 RMSNorm：y = x_hat * weight。"""

    def __init__(self, dim: int, eps: float = 1e-6, dtype: torch.dtype = torch.float32):
        super().__init__()
        self.eps = eps
        # γ 以 fp32 保存：bf16 在 1.0 附近的 ulp 会吃掉小增益
        self.weight = nn.Parameter(torch.ones(dim, dtype=dtype))
        self._standardized = True

    def forward(self, x):
        in_dtype = x.dtype
        y = x.float()
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)
        y = y * self.weight.float()      # 乘积在 fp32 内完成，出口只舍入一次
        return y.to(in_dtype)
```

它与零中心化模块的前向 `x.float() * (1 + weight.float())` 在做完标准化之后是同一串浮点运算（`1 + w` 换成参数里的 γ，其余不变），所以**逐比特等价**，而不是"近似等价"。

### 3.2 转换函数

```python
import functools


def standardize_norm(module):
    """把零中心化 norm 替换为标准形式；只做替换与幂等保护。"""
    if getattr(module, "_standardized", False):
        return module                                    # 已标准化 → 直接返回
    gamma = module.weight.detach().float() + 1.0         # ① 在 fp32 下做 +1
    eps = getattr(module, "eps", getattr(module, "variance_epsilon", 1e-6))
    dim = module.weight.shape[0]
    new = StandardRMSNorm(dim, eps=eps, dtype=torch.float32)
    new.weight.data.copy_(gamma)                         # ② γ 以 fp32 保存
    new._original_norm = functools.partial(type(module), dim, eps)    # ③ 只记构造方式
    new._original_meta = (module.weight.dtype, module.weight.device)  # ④ 原 dtype / device
    return new
```

`_original_norm` 记的是**构造方式**，不是原对象：`functools.partial(原类, dim, eps)`。原类的构造签名在仓内只有 `(dim, eps)` 与 `(hidden_size, eps)` 两种写法，位置参数通用；`eps` 的属性名在两类里分别叫 `eps` 与 `variance_epsilon`，所以这里记的是**值**，不是名字。

`eps` 取值只在两类属性都缺失时才回落到 `1e-6`；若适配器遇到这种模块，应当在调用处显式传入 `eps`，而不是让它静默用默认值。

### 3.3 覆盖全部该类模块

转换不止一处入口：整模型加载只在 `init_model` 转一遍；逐层加载则每层构造时都要转；多塔（视觉塔、MTP）若从别的入口构造，那个入口同样要转。**两种形态共用同一个 `standardize_norm`**。

```python
def normalize_all(root, target_cls):
    """对 root（整模型或单层）内全部 target_cls 实例做替换，返回替换数。

    target_cls 是判定阶段确认的「零中心化 RMSNorm 类」，遍历时按类匹配；
    门控变体（如 *RMSNormGated）是另一个类，天然不会被命中。
    """
    replaced = 0
    for name, m in list(root.named_modules()):
        if not isinstance(m, target_cls):
            continue
        new = standardize_norm(m)
        if new is not m:
            root.set_submodule(name, new)      # 或 replace_module(root, m, new)
            replaced += 1
    return replaced


def assert_none_left(root, target_cls):
    """转换后立刻调用：漏转一个就失败，而不是留到融合阶段静默出错。"""
    left = [name for name, m in root.named_modules() if isinstance(m, target_cls)]
    assert not left, f"仍有 {len(left)} 个零中心化 norm 未标准化，例如 {left[:3]}"
```

- **整模型加载型**：`init_model` 里 `model = self._load_model(device)` 之后 `normalize_all(model, ZeroCenteredRMSNorm)`，再 `assert_none_left(model, ZeroCenteredRMSNorm)`（类对象从建模文件 import）。
- **逐层加载型**：`init_model` 对第 0 层调用上面两步，并在 `_load_decoder_if_not_exist`（或你们的层构建函数）里对新构造的层重复同样两步。

断言是"全部"这条约束唯一可靠的守护：它把"漏了一层"变成构造期的硬失败，而不是融合后精度悄悄变差。

## 4. 还原：导出前回调

导出件必须与原始 checkpoint 同口径（存 `w`，不是 `γ = 1 + w`）：否则键值比对立刻失败；即使绕过比对，下游按原始权重重新加载时也会给该通道多乘一个 1。

做法是**还原时按 §3.2 留下的构造方式重建原类实例**，把 `γ - 1` 以 fp32 写回：

```python
def _make_original_norm(module):
    """按转换时记下的构造方式重建原类实例；未转换过则返回 None。"""
    factory = getattr(module, "_original_norm", None)
    if factory is None:
        return None
    orig = factory()
    dtype, device = getattr(module, "_original_meta", (orig.weight.dtype, orig.weight.device))
    orig.to(device=device, dtype=dtype)          # 参数 dtype / device 对齐原始 checkpoint
    return orig


def ascendv1_save_module_preprocess(self, prefix, module, model):
    orig = _make_original_norm(module)
    if orig is None:                                  # 不是自己转过的模块 → 不动
        return prefix, module
    w = module.weight.detach().float() - 1.0          # fp32 减法
    orig.weight.data.copy_(w.to(orig.weight.dtype))   # 写回原 dtype
    model.set_submodule(prefix, orig)                 # 装回重建好的实例
    return prefix, orig
```

**不保留原对象。** 转换时只记 `(原类, dim, eps)` 与 `(dtype, device)` 四个标量/类引用，还原时重建：

- **内存。** 留档是每个 norm 多持一整份参数向量，且逐层加载流程下原对象会随层累积，整个模型跑下来等于把归一化层复制了一份。
- **生命周期。** 被换下来的模块如果继续被留档引用，offload / 释放的语义会变复杂；重建只有一次 `partial` 调用。
- **幂等天然成立。** 还原后旧模块整体被 `set_submodule` 丢弃，`_original_norm` 随它一起消失，不可能被减两次。

代价是要知道原类怎么构造 —— 仓内 RMSNorm 类的构造签名只有 `(dim, eps)` / `(hidden_size, eps)` 两种，`eps` 的属性名分别是 `eps` 与 `variance_epsilon`，所以 §3.2 记的是**值**与 `type(module)`，不写死类名。

三个要点：

1. **只还原自己转过的模块。** 判别用 `_original_norm`（而不是"所有 norm 都减 1"）：已经融合过的 norm 权重是恒等 1.0，减 1 会把这一层的 norm 关掉。
2. **幂等。** 见上：标记随旧模块一起消失。
3. **覆盖范围与转换范围一致。** 转换时纳入的每一类模块都必须能走到这个回调；若 saver 不遍历某个容器（如 MTP、视觉塔的子模块），需另安排导出路径，不能让它们带着 γ 落盘。

## 5. 自检清单

- [ ] `γ = 1 + w` 在 fp32 下计算，参数以 fp32 保存
- [ ] 转换函数幂等：已标准化模块直接返回
- [ ] 转换不持有原模块对象，只记构造方式（`partial(原类, dim, eps)`）与 `(dtype, device)`
- [ ] 转换后立即 `assert_none_left(root, target_cls)`：该类实例计数归零
- [ ] 逐层加载型模型在「层构建入口」也调用，而不只是 `init_model` 里的第 0 层
- [ ] 多塔 / MTP 等非主干模块也已覆盖
- [ ] `ascendv1_save_module_preprocess` 只还原转换过的模块，且幂等
- [ ] 导出件包含原模型全部以 `.weight` 结尾的权重键（不比对数值）
