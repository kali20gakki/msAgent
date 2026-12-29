# Smooth 系列接口快速参考

本文件只讲**接口怎么写**：算法对应哪个接口、适配器要继承什么、`AdapterConfig` 与 `FusionConfig` 的构造形态、写完怎么检查。子图该声明哪些边见 [`subgraph-discovery.md`](subgraph-discovery.md)，采集 logits 与两趟运行见 [`validation.md`](validation.md)。

## 接口和算法对应关系

| 算法 | Adapter 必须显式继承 | 必须实现的方法 |
| --- | --- | --- |
| `flex_smooth_quant` | `FlexSmoothQuantInterface` | `get_adapter_config_for_subgraph()` |
| `flex_awq_ssz` | `FlexSmoothQuantInterface` | `get_adapter_config_for_subgraph()` |
| `iter_smooth` | `IterSmoothInterface` | `get_adapter_config_for_subgraph()` |
| `smooth_quant` | `SmoothQuantInterface` | `get_adapter_config_for_subgraph()` |
| `oasq` | `OASQInterface` | `get_adapter_config_for_subgraph()` |

默认只校验前四项；`oasq` 的映射结构相同，但不在默认算法列表里，要用就显式传 `--algorithm oasq`。

多个 Smooth 算法共用一份映射时，要逐个显式继承——处理器用 `isinstance` 判断能力，`__getattr__` 转发不算：

```python
class MyModelAdapter(ExistingModelAdapter, FlexSmoothQuantInterface, IterSmoothInterface):
    ...  # 每个实际要跑的算法各列一个接口
```

只跑 `flex_smooth_quant` 就只继承 `FlexSmoothQuantInterface`，不要为了"看起来完整"多继承。

`flex_awq_ssz` 同样使用 `FlexSmoothQuantInterface` 和同一份拓扑映射，不增加接口要求；它额外要求 practice 里的官方 `qconfig`，那是配置问题，不是接口问题。

## 接口实现骨架

`get_adapter_config_for_subgraph()` 返回 `List[AdapterConfig]`，路径必须是 `model.get_submodule()` 能解析的完整路径：

```python
from typing import List

from msmodelslim.core.graph.adapter_types import AdapterConfig, MappingConfig


class MyModelAdapter(ExistingModelAdapter, FlexSmoothQuantInterface):
    def get_adapter_config_for_subgraph(self) -> List[AdapterConfig]:
        configs: List[AdapterConfig] = []
        for layer_idx in range(self.config.num_hidden_layers):
            prefix = f"model.layers.{layer_idx}"
            configs.append(
                AdapterConfig(
                    subgraph_type="norm-linear",
                    mapping=MappingConfig(
                        source=f"{prefix}.input_layernorm",
                        targets=[
                            f"{prefix}.self_attn.q_proj",
                            f"{prefix}.self_attn.k_proj",
                            f"{prefix}.self_attn.v_proj",
                        ],
                    ),
                )
            )
            configs.append(
                AdapterConfig(
                    subgraph_type="up-down",
                    mapping=MappingConfig(
                        source=f"{prefix}.mlp.up_proj",
                        targets=[f"{prefix}.mlp.down_proj"],
                    ),
                )
            )
        return configs
```

### MoE 专家范围

遍历 routed expert 时用 `_get_expert_range(config)` 生成范围，不要写死专家号：

```python
from msmodelslim.model.common.utils import _get_expert_range

expert_start, expert_end = _get_expert_range(self.config)
for expert_idx in range(expert_start, expert_end):
    ...  # 只构造该区间内的专家子图配置
```

单卡下返回 `[0, num_experts)`，与全量写法等价；映射、权重加载与 forward 必须使用同一专家集合。

四类子图各自怎么填、`targets` 要覆盖到哪、每类的常见漏配，都在 [`subgraph-discovery.md`](subgraph-discovery.md) 的 §2 与 §3.3，这里不重复。

`ov` 需要 `extra_config={"group_method": "max"}`（分组方式与处理器默认值不同时显式写）。上游没有可融合模块时才用 `source=None` 声明非融合子图，并把共享同一激活的 linear 全放进 `targets`。

## 融合 QKV、KV 或 MLA

权重是融合的，就表达式真实的 V→O 关系并补融合元数据，不要拆出虚构的 module path：

```python
AdapterConfig(
    subgraph_type="ov",
    mapping=MappingConfig(
        source="model.layers.0.self_attn.qkv_proj",  # 真实融合模块
        targets=["model.layers.0.self_attn.o_proj"],
    ),
    fusion=FusionConfig(
        fusion_type="qkv",
        num_attention_heads=self.config.num_attention_heads,
        num_key_value_heads=self.config.num_key_value_heads,
    ),
)
```

KV/MLA 只有在当前处理器要求时才用 `fusion_type="kv"`，并把真实的 head dim 放进 `custom_config`：

```python
FusionConfig(fusion_type="kv", num_attention_heads=..., num_key_value_heads=...,
             custom_config={"qk_nope_head_dim": ..., "v_head_dim": ...})
```

`num_attention_heads`、`num_key_value_heads` 取当前模型 config；不要把 KV head 数当成 query head 数，也不要凭字符串名字猜融合类型。

## 接口检查

安装与生效见 [registration-guide.md](../base/registration-guide.md)：工作期 editable 安装，改完适配器无需重装；改 `config.ini` 注册或交付验收时再跑安装命令。装好后确认 `import msmodelslim` 指向源码，再跑检查。下面假定当前目录是 skill 根 `skills/model-adaptation/`；若在仓库根执行，把路径换成 `skills/model-adaptation/references/smooth/scripts/`：

```bash
python references/smooth/scripts/validate_anti_outlier_interfaces.py \
  --model-type <插件 entry point 名> \
  --model-path <checkpoint> \
  --output-dir <workdir> \
  --algorithm flex_smooth_quant
```

产物 `interface_validation.<Interface>.json`，`passed` 必须为 true。它只对当前 checkpoint 与当前输入覆盖到的分支给结论，动态分支没覆盖就记进 `limits`。

| 现象 | 优先检查 |
| --- | --- |
| `isinstance` 失败、处理器回落到自动发现 | Adapter 是否显式继承所选接口 |
| 映射为空或全部 skip | `AdapterConfig` 是否非空、路径是否可解析、`targets[0]` 是否真的收到校准激活 |
| `norm-linear` shape 错误 | norm 输出维度与每个 target 的输入维度是否一致 |
| `ov` shape 或分组错误 | V/O 的 head 数、KV head 数、融合元数据与 head dim |
| MoE 只有部分专家子图失败 | 专家范围是否由 `_get_expert_range(config)` 生成，映射与权重加载是否使用同一专家集合 |
