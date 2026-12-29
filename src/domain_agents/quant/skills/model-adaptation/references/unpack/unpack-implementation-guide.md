# MoE 3D 权重 Unpack 实现指南

> 本文档基于 msmodelslim `qwen3_5_moe` 适配器的真实实现（`msmodelslim/model/qwen3_5_moe/`）总结。
> 指导 agent 在新模型适配器的 **逐层加载路径** 中实现 3D packed MoE 权重的拆包。

## 1. 核心结论：拆包不在 init_model，而在逐层加载路径

`init_model` 只负责创建模型骨架（视觉编码器 + 1 层 text decoder，其余层在 meta device 上）。
真正的 3D 权重拆包发生在 **逐层加载** 时：当某层从 safetensors 加载完原始权重后，立即检查该层是否含 3D packed MoE 权重，若是则调用 `convert_experts_to_mlp` 替换为纯 `nn.Linear` 专家模块。

### 调用链

```
init_model()                          # 创建骨架，num_hidden_layers 临时设为 1
  └─ _create_model_instance()         # from_pretrained 或手动构造
      └─ 返回 model（仅 1 层 loaded，其余 meta）

generate_model_visit(model)           # v1 pipeline 驱动逐层遍历
  └─ generate_decoder_layer(model)    # 逐层 yield
      └─ _load_decoder_if_not_exist(model, name, idx)   # 按需加载每一层
          ├─ _get_state_dict(module, prefix)            # 从 safetensors 读原始权重
          ├─ decoder.load_state_dict(state_dict)         # 载入（含 3D 权重）
          └─ convert_experts_to_mlp(decoder.mlp, config) # 拆包：3D -> 2D Linear + 模块替换
```

> 拆包必须在此逐层加载路径中执行。如果只在 init_model 中拆包，layers 1-N 的 expert 权重仍为 3D：CALIB 阶段导出件键名与原模型不匹配（3D vs 2D）；SMOOTH/ROTATE 阶段前向计算形状错误，logits 余弦远低于阈值。

## 2. 拆包机制：convert_experts_to_mlp

### 2.1 目标

将原始 MoE block（含 3D packed `experts.gate_up_proj` / `experts.down_proj`）替换为等价的纯 `nn.Linear` 专家模块，使后续量化处理器（W8A8、smooth、rotate 等）能正常处理。

### 2.2 拆分规则

| 原始 3D 权重 | 形状 | 拆分后 | 规则 |
|---|---|---|---|
| `experts.gate_up_proj` | `[num_experts, 2*intermediate, hidden]` | `experts.{i}.gate_proj.weight` + `experts.{i}.up_proj.weight` | `tensor[i].chunk(2, dim=0)` 前 半 gate + 后半 up |
| `experts.down_proj` | `[num_experts, hidden, intermediate]` | `experts.{i}.down_proj.weight` | `tensor[i]` 直接拷贝 |

部分模型 checkpoint 把三个投影写成不带 `.experts.` 的 packed 张量（例如 `moe.gate_proj.weight` / `moe.up_proj.weight` / `moe.down_proj.weight`），拆包后仍落入 `moe.experts.<i>.*`；有的模型还会把 `model.layers.` 重映射为 `model.language_model.layers.`。拆包实现和映射证据都要覆盖这些实际键名。

### 2.3 模块替换流程

```python
def convert_experts_to_mlp(original_moe_block, config):
    # 1. 创建新的纯 Linear MoE block
    new_moe_block = SparseMoeBlockWithLinearExperts(config)

    with torch.no_grad():
        # 2. 拷贝 router 权重
        new_moe_block.gate.weight.copy_(original_moe_block.gate.weight)

        # 3. 逐 expert 拆分 gate_up_proj -> gate_proj + up_proj
        for expert_idx in range(config.num_experts):
            gate_up_weight = original_moe_block.experts.gate_up_proj[expert_idx]
            gate_weight, up_weight = gate_up_weight.chunk(2, dim=0)
            new_moe_block.experts[expert_idx].gate_proj.weight.copy_(gate_weight)
            new_moe_block.experts[expert_idx].up_proj.weight.copy_(up_weight)

        # 4. 逐 expert 拷贝 down_proj（3D -> 逐 expert 2D）
        for expert_idx in range(config.num_experts):
            new_moe_block.experts[expert_idx].down_proj.weight.copy_(
                original_moe_block.experts.down_proj[expert_idx])

        # 5. 拷贝 shared expert（如有）
        # new_moe_block.shared_expert.gate_proj.weight.copy_(...)
        # ...

    # 6. 迁移到原模块的 device/dtype
    new_moe_block = new_moe_block.to(
        device=original_moe_block.gate.weight.device,
        dtype=original_moe_block.gate.weight.dtype,
    )
    return new_moe_block
```

### 2.4 替换时机

在 `_load_decoder_if_not_exist` 中，**load_state_dict 之后**立即替换：

```python
def _load_decoder_if_not_exist(self, model, name, idx):
    # ... 创建层结构、加载权重 ...
    decoder.load_state_dict(state_dict)
    decoder.eval()

    # 拆包：检查是否为 packed MoE，若是则替换
    if (hasattr(decoder, "mlp")
        and hasattr(decoder.mlp, "experts")
        and not isinstance(decoder.mlp, SparseMoeBlockWithLinearExperts)):
        decoder.mlp = convert_experts_to_mlp(decoder.mlp, self.config.text_config)

    return decoder
```

**关键**：`isinstance` 检查防止重复替换（层可能被多次访问）。

## 3. 纯 Linear MoE 模块定义

拆包后的 MoE block 使用 `nn.ModuleList[ExpertMLP]`，每个 expert 是独立的 `nn.Linear`：

```python
class ExpertMLP(nn.Module):
    def __init__(self, hidden_dim, intermediate_dim, act_fn):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_dim, intermediate_dim, bias=False)
        self.up_proj = nn.Linear(hidden_dim, intermediate_dim, bias=False)
        self.down_proj = nn.Linear(intermediate_dim, hidden_dim, bias=False)
        self.act_fn = act_fn

    def forward(self, x):
        gate = self.act_fn(self.gate_proj(x))
        up = self.up_proj(x)
        return self.down_proj(gate * up)

class SparseMoeBlockWithLinearExperts(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate = TopKRouter(config)           # router
        self.experts = nn.ModuleList(             # 纯 Linear experts
            [ExpertMLP(...) for _ in range(config.num_experts)])
        # shared expert（如有）
```

完整示例见 [moe_unpacked_module_example.py](moe_unpacked_module_example.py)。

> **专家容器不能再套一层子模块。** `mlp.experts` 必须是直接持有 expert 的序列容器
> （`nn.ModuleList[ExpertMLP]`，或用 `nn.ModuleList` 子类实现路由逻辑），这样每层权重名才是
> `...mlp.experts.{i}.gate_proj.weight`。若把 `nn.ModuleList` 再包进一个自定义类当作
> `self.experts` 属性，键名会变成 `...mlp.experts.experts.{i}.gate_proj.weight`：
> 量化服务按 `mlp.experts.{i}.*` 建立的处理单元对不上，CALIB 的键名校验也会报
> 两侧各缺相同数量（原模型 `...experts.__EXP__.gate_proj` vs 导出
> `...experts.experts.__EXP__.gate_proj`）。

## 4. 交付 shape 证据与映射声明

UNPACK 需要交付 `original_shapes.json`、`loaded_shapes.json` 和带 `layout_map` 的 `unpack_verify.json`。

### 4.1 原始 shapes

直接读 safetensors header（不加载权重），记录完整 shape，不能只写 ndim：

```python
from safetensors import safe_open
original_shapes = {}
for f in safetensors_files:
    with safe_open(f, framework="numpy") as handle:
        for key in handle.keys():
            tensor_meta = handle.get_slice(key)  # 不加载实际数据
            original_shapes[key] = list(tensor_meta.get_shape())
```

有 `ndim >= 3` 的键时，需要区分 packed MoE 权重和无需拆包的非 expert 3D 权重（如 attention 的 `conv1d`）。后者不要放进 `layout_map`，而是在 `unpack_verify.json` 的 `non_expert_3d` 中声明正则。

### 4.2 加载后 shapes

用适配器的 `generate_decoder_layer` 遍历所有层（触发逐层加载 + 拆包），收集加载后的 `named_parameters()` 的完整 shape：

```python
loaded_shapes = {}
for name, layer in adapter.generate_decoder_layer(model):
    for param_name, param in layer.named_parameters():
        full_name = f"{name}.{param_name}"
        loaded_shapes[full_name] = list(param.shape)
```

### 4.3 layout_map 与门禁校验

`unpack_verify.json` 中的每条 `layout_map` 声明一组 packed→unpacked 的对应关系，并保留 `note` 说明：

```json
{
  "note": "每层 experts.gate_up_proj 按 expert 拆为 gate_proj 与 up_proj",
  "source": "^model\\.language_model\\.layers\\.(?P<layer>\\d+)\\.mlp\\.experts\\.gate_up_proj(?:\\.weight)?$",
  "target": "^model\\.language_model\\.layers\\.(?P<layer>\\d+)\\.mlp\\.experts\\.(?P<expert>\\d+)\\.(?:gate_proj|up_proj)\\.weight$",
  "targets_per_expert": 2
}
```

规则：

- 正则使用 `fullmatch` 匹配 shapes 的键；`source` 与 `target` 都必须有命名捕获组 `layer`，`target` 还必须有 `expert`；
- 一条 `layout_map` 条目每层只对应一个 source packed 张量；多个 packed 投影（如 Step3.5 的 `moe.gate_proj/up_proj/down_proj`）写多条映射；
- source 键必须全部 `ndim >= 3`；target 键必须全部 `ndim <= 2`；source 形状首维是 expert 数，target 的专家下标必须从 0 连续，每个 expert 的 target 数量等于 `targets_per_expert`；
- 门禁还会检查每层 source 元素总数等于该层 target 元素总数，并检查原始 3D 键是否被 `layout_map` 或 `non_expert_3d` 完全覆盖；
- **判定对象是 expert 子树**：加载后的 shapes 中，路径包含 `.experts.` 的键必须全部是 `ndim <= 2`；不要再用“所有 tensor 全局 `ndim <= 2`”作为判据，否则合法 `conv1d` 会被误判；
- 若 source 与 target 前缀不同（如 `model.layers.` → `model.language_model.layers.`），直接在两个正则中分别写出实际路径，不需要两侧前缀相同。

`non_expert_3d` 示例：

```json
"non_expert_3d": [
  "^model\\.language_model\\.layers\\.\\d+\\.linear_attn\\.conv1d\\.weight$"
]
```

### 4.4 skip 路径

当原始 checkpoint 中所有 `ndim >= 3` 的键都已被 `non_expert_3d` 覆盖，或原始没有任何 3D 键时，说明不存在需要拆包的 packed 3D 权重，可以直接 skip：

- `unpack_verify.json` 只写 `model_type`、`model_path`、`original_shapes_path`、`non_expert_3d`；不写 `loaded_shapes_path` 与 `layout_map`，也不需要生成 `loaded_shapes.json`。
- observation 写 `status: "skipped"`、`skip_reason: "no_3d_tensor"`，`evidence` 只包含 `unpack_verify.json` 与 `original_shapes.json`。
- 若原始有任何未被 `non_expert_3d` 覆盖的 3D 键，则不能用 skip，必须提供 `layout_map` 并走正常拆包验证。

## 5. MTP 预测器的 unpack（特殊情况）

若模型含 MTP（Multi-Token Predictor），其 MoE 专家也可能是 3D packed。
qwen3_5_moe 在 `_load_mtp_predictor` 中**手动拆分**（不走 `convert_experts_to_mlp`，因为 MTP 的结构不同）：

```python
# 逐 ckpt_key 检查
if ".experts.gate_up_proj" in ckpt_key:
    base_key, suffix = ckpt_key.split(".experts.gate_up_proj", 1)
    num_experts = tensor.shape[0]
    for expert_idx in range(num_experts):
        gate_weight, up_weight = tensor[expert_idx].chunk(2, dim=0)
        gate_key = f"{base_key}.experts.{expert_idx}.gate_proj{suffix}.weight"
        up_key = f"{base_key}.experts.{expert_idx}.up_proj{suffix}.weight"
        params_dict[gate_key].data.copy_(gate_weight)
        params_dict[up_key].data.copy_(up_weight)
```

## 6. 与 v0 load_model 的区别

| 维度 | v0 `load_model` | v1 逐层加载 |
|------|----------------|------------|
| 加载方式 | `from_pretrained` 全量加载 | 逐层从 safetensors 加载 |
| 拆包位置 | 无（v0 不做拆包） | `_load_decoder_if_not_exist` 中 load_state_dict 后 |
| 内存 | 全量加载 | 仅当前层在内存（meta device + on-demand） |
| 拆包函数 | — | `convert_experts_to_mlp`（module 级替换 + 权重拷贝） |

> **注意**：qwen3_5_moe 保留了 v0 的 `load_model` 用于 W8A8S 场景，但**不做拆包**——v0 路径加载的是原始 3D 权重。拆包仅在 v1 逐层加载路径中发生。

## 7. 适配器实现检查清单

- [ ] `init_model`：创建模型骨架，不为拆包做特殊处理
- [ ] `_load_decoder_if_not_exist`（或等价的逐层加载方法）：load_state_dict 后检查 MoE 层
- [ ] `convert_experts_to_mlp`：创建纯 Linear MoE block，逐 expert 拷贝拆分后的权重
- [ ] `isinstance` 防重复替换
- [ ] 拆包后 `experts` 是 `nn.ModuleList[ExpertMLP]`，每个 expert 含独立 `gate_proj`/`up_proj`/`down_proj`
- [ ] router 权重、shared expert 权重（如有）均已拷贝
- [ ] device/dtype 与原始模块一致
- [ ] MTP 预测器（如有）也实现了 unpack
- [ ] `layout_map` 覆盖所有 packed 3D 权重，每条映射带有 `note`；`non_expert_3d` 只包含合法非 expert 3D 权重
- [ ] 加载后 `.experts.` 下无 `ndim >= 3` 的键；source/target 的专家数、下标连续性与 shape 体积均通过校验
