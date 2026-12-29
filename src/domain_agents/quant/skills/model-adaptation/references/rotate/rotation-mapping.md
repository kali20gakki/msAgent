# 旋转关系推导（QuaRot / AdaptRotation / OnlineQuaRot）

本文件只做一件事：从建模源码推导每层的 `fuse / left / right`，并论证该变换与原前向数学等价。
不涉及实现、采集、比对与阈值——那些分别在 `interface-quick-reference.md`（怎么实现）、
`validation.md`（怎么测）、`SKILL.md`（顺序与交付）。

**旋转适配的等价性含义**：等价是指同一输入下端到端输出（logits）不变，不要求每个模块的输出相等——残差流和输出侧模块的输出本来就带着旋转，局部数值可能与原模型不同。

依据：`config.json`、`modeling_*.py`、权重 shape。模型仓有多个建模文件时取 MTP 标记为假的主体版本，辅助 decoder 按 §2.2「非标准拓扑」条目处理。不跑 `fast_ops_grapher`，不新增 AST/FX 扫描脚本。
若源码与权重 shape 说法冲突，以源码为准，并把冲突记到 `excluded`。

## 1. 残差流锚点

decoder 每层是 `x' = x + f(norm(x))`，f 内部的投影只负责"读残差流 / 写回残差流"。
旋转定义在残差流上：embedding 输出、每层输入侧投影、`lm_head` 做右旋转，
每层输出侧投影做左旋转，成对抵消。

- 右/左旋转矩阵的 size = 残差宽度（`hidden_size`，或 hc/block-residual 变体的宽度）；
- 旋转按作用对象分两类：
  - **残差流旋转**：作用在跨界 Linear 的输入右旋 / 输出左旋（等价性的主体）；
  - **块内中间张量的成对旋转**：块内一个 Linear 的输出（left）与读它的每个 Linear 的输入（right）各加同一个旋转矩阵 R——`W_写 ← Rᵀ W_写`、`W_读 ← W_读 R`，中间张量变成 `Rᵀ y` 后与读方相消（`W_读 R Rᵀ y = W_读 y`），块输出不变（§2.3）。它不依赖残差流旋转成立，但能把量化点上的中间激活一起摊平，存在时必须判定并覆盖；
- 块内投影不是默认“不转”：逐张量按 §2.3 判定；中间有 RoPE 或逐元素非线性（如 SwiGLU 的 `silu(gate) * up`）的子空间不可成对旋转。head 内的独立旋转 size = `head_dim`，与残差流矩阵不能混用。

## 2. 推导五步

1. **定宽**：读 config 的 `hidden_size`（及 hc_mult、block_residual 等变体），在 `modeling_*.py`
   里确认主干从 embedding 到 final norm 的每一步都带着这条残差。
2. **给每个 Linear 分类**：
   - 输入直接吃残差流（norm 之后）→ 右旋候选：q/k/v_proj、gate_proj/up_proj、router、shared_expert_gate；
   - 输出直接写回残差流 → 左旋候选：o_proj、down_proj（含 shared expert 的 down）；
   - 块内投影（不直接连残差流）→ 块内中间张量成对旋转的候选，按 §2.3 逐个判定；可成对旋转的必须补上，不能以“不直连残差流”为由跳过。
3. **norm 融合（fuse）**：RMSNorm 的 γ 可吸进消费者权重，`W' = W @ diag(γ)`；`fused_map` 列出
   norm → 全部消费者。融合 QKV/KV 按真实通道切片 γ；不要为融合张量拆出不存在的子模块路径（如把融合的 qkv 拆成 q_proj/k_proj/v_proj）。shared expert 的 `gate_proj`/`up_proj`/`down_proj`
   与 `shared_expert_gate` 必须全覆盖——漏掉 `shared_expert_gate` 时它收到未吸收 γ 且缺右旋的残差流，
   gate 值错误，MoE 输出被破坏。
   LayerNorm 另需 mean bake（`get_bake_names`）；RMSNorm 不应 bake。
4. **左右方向**：对 `W (out, in)`，右旋转作用输入维（`W @ R`），左旋转作用输出维（`R^T @ W`）；
   同一个 block 的左右两侧必须成对出现，否则残差流上的变换不抵消。
5. **写 `rotation_map.json`（pattern 形式）**：顶层记残差宽度、层数、block size、是否含 MTP、
   层类别（dense/MoE/MTP）与旋转矩阵描述；旋转关系按 `rules[]` 写，每条规则一个层号表达式加
   `fuse`/`left`/`right`，不再逐层展开。语法见 §2.1，模板见 `states/ROTATE/templates/rotation_map.json`。

## 2.1 pattern 语法与展开

`rules[]` 的每条规则用层号表达式圈定作用域；`fuse`/`left`/`right` 的路径里层号位置写同一个表达式。

| 语法 | 含义 | 允许位置 |
|---|---|---|
| `*` | 主 decoder 全部层（`0..n_layers-1`，不含 MTP） | 层号 |
| `{a,b,c}` | 列出的层号/专家号 | 层号、专家号 |
| `{a..b}` | 闭区间（含 a 与 b） | 层号、专家号 |

- 专家号**只能**写显式集合或区间，不能用 `*`；专家集合的取值范围与写法见 §2.4。
- 旋转映射、权重加载、forward 三处必须使用同一专家集合。
- 同一条规则内 `fuse`/`left`/`right` 的所有路径必须使用同一个层号表达式；dense 与 MoE 分开成不同规则。
- `excluded` 的 `path` 用同一语法，表示"展开后确实存在、但决定不旋转"的分支。
- 展开是确定性的：按层号表达式逐层替换，再展开路径里的集合（多个集合做笛卡尔积）；生成适配器接口与校验用同一份展开结果，不要两处各算一遍。
- 路径展开后不存在（如 dense 层写进了 router）必须改规则或记入 `excluded`；`summary` 记录展开后的条数，供审阅时抽样核对。

## 2.2 非标准拓扑

- **MTP / 辅助 decoder**：独立路径前缀（如 `mtp.*`），层号独立，不与主 decoder 合并；embedding/head 与主 decoder 共享时，按源码确认是否已在 `pre_run_pairs` 覆盖。
- **VLM merger**：视觉投影的旋转跟随融合点语言残差流的坐标系——输出要换到同一坐标系（通常与 embedding 输出同坐标系，按输出侧左旋）；视觉 encoder 本身不转。
- **MLA**：non-RoPE 子空间与 RoPE 子空间代数上不兼容，只能对兼容分区构造旋转矩阵。
- **LayerNorm**：mean 减法不能被 γ 融合吸收。若把它当 RMSNorm 融合/旋转，必须把 mean 折进前一个 Linear（`W' = W − colmean(W)`、`b' = b − mean(b)`），使 norm 输出零均值；只在源码确认该 norm 真减均值、且该 Linear 输出只喂它时列 `bake_names`；RMSNorm 的 bake 必须为空。

## 2.3 块内中间张量的成对旋转

这里说的「块内中间张量」是块内两个 Linear 之间传递的张量（低秩中间维、head 维、拼接输出分区），不是残差流。它不参与残差流上的左右抵消，但可以单独成对旋转：写该张量的 Linear（producer）输出侧（left）与读它的每个 Linear（consumer）输入侧（right）加同一个旋转矩阵 R——`W_写 ← Rᵀ W_写`、`W_读 ← W_读 R`，中间张量变成 `Rᵀ y`，读方得到 `W_读 R Rᵀ y = W_读 y`，块输出不变。除残差流旋转外，逐层列出这类中间张量并逐个判定能否成对旋转：

1. **列张量**：对每层 attention / MLP，找出写该张量的 Linear（producer）与读它的 Linear（consumer）。典型形态：
   - 低秩中间：`q_a_proj → (q_a_layernorm) → q_b_proj`、`kv_a_proj_with_mqa → (kv_a_layernorm) → kv_b_proj`；
   - head 维：`kv_b_proj`（或 `v_proj`）的 v 分区 → attention（对 v 线性）→ `o_proj`；
   - 融合 QKV/KV 或拼接输出：按真实通道切分，逐分区判定。
2. **判可转**：中间到 consumer 的路径上不能有破坏旋转结构的操作：
   - 可转：纯线性、对角 RMSNorm（γ 经 `fused_map` 融进 consumer；处理器固定 fuse→rotate 顺序）、对张量线性的 attention（v 通路）；
   - 不可转：位置相关的 RoPE（子空间）、逐元素非线性（SwiGLU 的 `silu(gate) * up` 等）、softmax 权重；
   - 拼接张量只转兼容子块，不兼容子块用 `eye` 占位（写法见下）。
3. **配对**：producer 输出侧（left）给 R，**每个** consumer 输入侧（right）给同一个 R；漏一个 consumer 就不等价。中间有 RMSNorm 时 γ 已融进 consumer，R 作用在融合后的坐标上。
4. **落盘**：这些成对旋转单独成 `RotatePair`（或并入已有桶）写进 `rules[]`；决定不转的中间张量写进 `excluded` 并给数学理由（如“中间经过 SiLU 非线性，与任意正交旋转不交换”）。
5. **写法**：分区用 list——如 `kv_a_proj_with_mqa` 输出 `[c_kv | k_pe]` 时 left 给 `[kv_rot, eye(rope_dim)]`、right 给 `kv_b_proj: kv_rot`；v 分区用 `[eye(nope), v_rot]` 左旋 producer、head 维 `v_rot` 右旋 `o_proj`。head 维单个矩阵由框架按块自动重复；同一中间张量的 left/right 用同一个 R。list 与自动重复的接口语义见 interface-quick-reference。

## 2.4 MoE 专家范围

**为什么需要**：旋转接口按模块路径生成 `fused_map` / `left_rot` / `right_rot`，路径必须指向当前进程真实 materialize 的模块。单卡时全部 routed expert 都在，但多卡专家并行时每个进程只加载自己的连续专家子集：如果写死 `range(num_experts)` 或 `{0..N-1}`，会列出当前进程不存在的专家路径；如果按单卡子集写死，换到多卡又缺本进程专家。适配器应统一从 `_get_expert_range(config)` 取实际可操作区间，同一份代码在单卡与多卡下都能成立。

**怎么做**：

```python
from msmodelslim.model.common.utils import _get_expert_range

expert_start, expert_end = _get_expert_range(self.config)
for layer_idx in range(self.config.num_hidden_layers):
    prefix = f"model.layers.{layer_idx}"
    for expert_idx in range(expert_start, expert_end):
        ep = f"{prefix}.mlp.experts.{expert_idx}"
        # 用同一个区间填 fused_map、left_rot、right_rot
        fused_map[f"{prefix}.post_attention_layernorm"].append(f"{ep}.gate_proj")
        right_rot[f"{ep}.gate_proj"] = hidden_rot
        left_rot[f"{ep}.down_proj"] = hidden_rot
```

单进程 / 未初始化分布式时 `_get_expert_range` 返回 `(0, num_experts)`，等价于全量枚举；多进程时按 world size 均匀切分并返回本进程区间，要求专家总数能被 world size 整除。`rotation_map.json` 是 pattern 声明，单卡自检时可写全量区间；**适配器实现必须在运行时调用 `_get_expert_range(self.config)`**，不能把单卡的 `{0..N-1}` 写死在 `get_rotate_map()` 里。旋转映射、权重加载与 forward 必须使用同一专家集合。

## 3. 推导结果 → 三个接口

| 推导产物 | 接口 | 说明 |
|---|---|---|
| norm → 消费者列表 | `get_ln_fuse_map()` 的 `fused_map` | 融合 QKV 按通道切片；共享专家全量列出 |
| LayerNorm 的 mean | `get_bake_names()` 的 `bake_names` | RMSNorm 不产生 bake |
| 输入侧右旋（embedding 等） | `get_rotate_map()` 的 `pre_run_pairs` | 通常只有 embedding 一条 |
| 每层输入右旋 + 输出左旋 | `get_rotate_map()` 的 `rotate_pairs[main]` | 左右必须成对 |
| 低秩中间（rank 维） | `get_rotate_map()` 的 `rotate_pairs[...]` | 成对旋转：producer left、consumer right，同一 R |
| 拼接/head 子空间（如 v 分区） | `get_rotate_map()` 的 `rotate_pairs[...]` | 成对旋转：按块构造 `[R, eye]` 或 `[eye, R]`，块维与 head/通道排列匹配时才加 |

`RotatePair(left_rot, right_rot)` 的 key 是真实 module path；`left_rot` 矩阵沿输出维，`right_rot` 沿输入维。

## 4. 结构自检（不跑前向）

- 先按 §2.1 展开成具体路径，再做以下检查；不要对着 pattern 文本下结论。
- 每层 `left`/`right` 非空且成对；两侧的并集覆盖所有"读残差流/写回残差流"的 Linear。
- 矩阵 size：输入侧 = 该 Linear 的 in 维，输出侧 = out 维；残差侧与 head 侧不混。
- 融合切片的维度之和 = 融合权重的真实维度。
- 块内中间张量已逐个判定：可转的都已配对（同一 R，全部 consumer 覆盖），不转的 `excluded` 有数学理由；list 矩阵 `block_diag` 后的总维 = 对应权重维或能整除重复。
- `excluded` 每条都要有理由；理由必须是数学性的（如"该分支不接触残差流"），不能写"没测"。
- 权清单存在性：展开后的 target 去掉 `.weight` 等后缀，对照 checkpoint 权重清单（优先 `model.safetensors.index.json`，没有 index 才读 bin 头）。transformers ≥ 5.3 会按 `conversion_mapping.py` 合并/改名（如 `glm4_moe_lite`、`qwen3_moe` 走 `qwen2_moe`，`qwen3_5_moe_text = qwen3_5_text + qwen2_moe`），差集先按"打包/改名"解释，仍对不上的才是拼写或层号错误；只有 `.bin` 权重时跳过本项。
