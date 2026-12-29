# QuaRot / 旋转系列接口快速参考

本文件是实现新模型 QuaRot 旋转适配 Adapter 的第一参考。它以当前安装的
msModelSlim 接口和目标模型当前的真实 forward 为准，提供一个可以直接改名和删减的
最小实现。不要从历史提交、其它模型的完整 Adapter 或模型名称推断映射；只有在当前
msModelSlim 源码缺少契约信息时才扩大检索范围。

参考的当前源码位置（路径随 msModelSlim checkout 变化时，以实际文件为准）：

```text
msmodelslim/core/quantization_algorithm/quarot/offline_quarot/quarot_interface.py
msmodelslim/core/graph/adapter_types.py
```

## 接口和算法对应关系

| 算法 | Adapter 必须显式继承 | 必须实现的方法 |
| --- | --- | --- |
| `quarot` | `QuaRotInterface` | `get_ln_fuse_map`、`get_bake_names`、`get_rotate_map(block_size)` |
| `adapt_rotation` | `AdaptRotationInterface` | `get_rotate_map(block_size)` 及该接口要求的补充方法 |
| `online_quarot` | `LAOSOnlineRotationInterface` | 在线旋转相关的接口方法 |

当前 Skill 默认只校验 `quarot`。`adapt_rotation` 和 `online_quarot` 的映射结构
类似，但不在默认算法列表中。

处理器用 `isinstance` 判断能力，不能只靠 `__getattr__` 转发方法：

```python
from msmodelslim.model.interface_hub import QuaRotInterface


class MyModelAdapter(
    ExistingModelAdapter,
    QuaRotInterface,
):
    ...
```

如果只验证 `quarot`，就只继承 `QuaRotInterface`；不要为了"看起来
完整"继承不需要的接口。

## QuaRot 的最小实现

QuaRot 的三个返回值含义固定：

```text
get_ln_fuse_map()  -> (pre_run_fused_ln, fused_map)
get_bake_names()   -> (pre_run_bake_names, bake_names)
get_rotate_map(block_size) -> (pre_run_pairs, rotate_pairs)
```

每个 rotation pair 都是 `RotatePair(left_rot: dict, right_rot: dict)`。字典 key 是
真实 module path，value 是与目标权重通道维相同的旋转矩阵（拼接子空间时也可以是当前
processor 支持的矩阵列表）。一个标准 decoder 的骨架如下：

```python
from msmodelslim.model.interface_hub import QuaRotInterface


class MyModelAdapter(ExistingModelAdapter, QuaRotInterface):
    def get_ln_fuse_map(self):
        fused_map = {}
        for layer_idx in range(self.config.num_hidden_layers):
            prefix = f"model.layers.{layer_idx}"
            fused_map[f"{prefix}.input_layernorm"] = [
                f"{prefix}.self_attn.q_proj",
                f"{prefix}.self_attn.k_proj",
                f"{prefix}.self_attn.v_proj",
            ]
            fused_map[f"{prefix}.post_attention_layernorm"] = [
                f"{prefix}.mlp.gate_proj",
                f"{prefix}.mlp.up_proj",
            ]
        # 采集尾部在前向中算最终 logits，post_run 的兜底来不及：
        # 最终 norm -> lm_head 融合必须进 pre_run 桶（这两个模块开局就物化）。
        pre_run_fused_ln = {"model.norm": ["lm_head"]}
        return pre_run_fused_ln, fused_map

    def get_bake_names(self):
        # RMSNorm 通常不需要 mean bake；LayerNorm 要以当前处理器和 forward 证据为准。
        return [], []

    def get_rotate_map(self, block_size):
        hidden_rot = self.get_rotate_command(
            mode=self.QuaRotMode.HADAMARD,
            size=self.config.hidden_size,
            block_size=block_size,
        )
        head_dim = getattr(self.config, "head_dim", None)
        if head_dim is None:
            head_dim = self.config.hidden_size // self.config.num_attention_heads
        head_rot = self.get_rotate_command(
            mode=self.QuaRotMode.HADAMARD,
            size=head_dim,
            block_size=block_size,
        )

        # embed_tokens 放最前（导出 hook 取摊平后第一条命令作为 global_rotation）；
        # lm_head 也要在前向尾部之前旋转，与 embed 同放 pre_run。
        pre_run = self.RotatePair(
            left_rot={},
            right_rot={"model.embed_tokens": hidden_rot, "lm_head": hidden_rot},
        )

        left_rot = {}
        right_rot = {}
        for layer_idx in range(self.config.num_hidden_layers):
            prefix = f"model.layers.{layer_idx}"
            right_rot.update(
                {
                    f"{prefix}.self_attn.q_proj": hidden_rot,
                    f"{prefix}.self_attn.k_proj": hidden_rot,
                    f"{prefix}.self_attn.v_proj": hidden_rot,
                    f"{prefix}.mlp.gate_proj": hidden_rot,
                    f"{prefix}.mlp.up_proj": hidden_rot,
                }
            )
            left_rot.update(
                {
                    f"{prefix}.self_attn.o_proj": hidden_rot,
                    f"{prefix}.mlp.down_proj": hidden_rot,
                }
            )

        main = self.RotatePair(left_rot=left_rot, right_rot=right_rot)

        # 只有 V/O 的 head 子空间确实独立且维度匹配时才保留这一 pair。
        ov_left = {}
        ov_right = {}
        for layer_idx in range(self.config.num_hidden_layers):
            prefix = f"model.layers.{layer_idx}"
            ov_left[f"{prefix}.self_attn.v_proj"] = head_rot
            ov_right[f"{prefix}.self_attn.o_proj"] = head_rot
        ov = self.RotatePair(left_rot=ov_left, right_rot=ov_right)
        return [pre_run], [main, ov]
```

## 接口约束

- **左右方向与矩阵取值**：`left_rot` 沿目标权重输出维作用（`W ← Rᵀ W`），`right_rot` 沿输入维作用（`W ← W R`）。值可以是单个矩阵，也可以是 list/tuple：list 按真实通道分区，处理器用 `torch.block_diag(*rot)` 拼成整矩阵；矩阵尺寸与权重对应维不等时，若能整除则自动按块重复（`block_num = dim // rot.shape[0]`），不能整除报 `UnsupportedError`。该转哪些模块、矩阵大小如何推导见 `rotation-mapping.md`。
- **生效时机**：`pre_run_pairs` 在前向开始前应用；`rotate_pairs` 在模块所属层的 `preprocess` 时按 target 前缀匹配应用，未被匹配的留到 `post_run` 统一应用。因此不归属任何层前缀的目标（如 `model.embed_tokens`、`lm_head`、全模型 norm）必须放进 `pre_run_pairs`。同一阶段内应用顺序为 norm 融合 → mean bake → 旋转。
- **bake 与 key**：`get_bake_names()` 只用于 mean bake，RMSNorm 返回空列表；所有 key 必须是当前模型可解析的模块或参数路径。
- **MoE 专家范围**：遍历 routed expert 时用 `from msmodelslim.model.common.utils import _get_expert_range` 取 `expert_start, expert_end = _get_expert_range(config)`，不要写死专家号；原因与写法见 `rotation-mapping.md` §2.4。旋转映射、权重加载与 forward 必须使用同一专家集合。
