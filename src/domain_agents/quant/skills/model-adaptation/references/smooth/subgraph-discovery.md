# 子图发现与声明

适配器通过 `get_adapter_config_for_subgraph()` 声明 Smooth 子图。本文说明怎么从建模源码找出这些边、怎么确认它们成立、怎么记录。

## 1. 适用与产物

- 输入：模型建模源码（`modeling_*.py`）与适配器的模块树。
- 产物：写进适配器的 `AdapterConfig` 列表；同时把每条声明整理成 `subgraph_map.json`，随报告交付。
- 只声明有把握的边。没声明的 norm 或线性对就是不平滑，不需要记录、不需要解释。

## 2. 四种子图类型

| 类型 | source | targets |
|---|---|---|
| `norm-linear` | 一个 norm（归一化或带缩放的仿射层） | 该 norm 的**全部**直接消费者 |
| `up-down` | 一对线性里的上游（`up_proj` / `w3` / `gate_proj`） | 同一条前向路径里的下游（`down_proj` / `w2`） |
| `ov` | 注意力 value 侧（`v_proj`、MLA 的 `kv_b_proj`） | 输出侧（`o_proj`） |
| `linear-linear` | 一条线性 | 紧随其后的另一条线性 |

`subgraph_type` 拼错会静默无匹配：构建期只解析路径，不校验类型语义。

**含状态算子的路径**：stateful Conv1d（如 GatedDeltaNet）的 sliding window 会记住 scaled 输入，数学等价性不成立，对应层的 `norm-linear` 不得声明。

## 3. 读码流程

1. **定位入口**：`modeling_*.py` 里 `ForCausalLM`（或 VL 的 `...ForConditionalGeneration`）的 `forward` → 语言模型主体 → 逐层模块的 `forward`。
2. **按调用顺序展开，不按源码顺序**：一个层里 norm 之后可能先过 `q_a/kv_a`、再过 rotary、再过 `q_b`；属性声明顺序常与执行顺序不同。
3. **对每类子图分别找全 target**，不能挑好写的几条：
   - `norm-linear`：从每个 norm 的消费点出发，列出**所有**读它的线性；
   - `up-down`：MLP 每条分支（dense、shared、每个 expert）各配一对；
   - `ov`：确认 v 侧到 o 侧之间只有 `reshape / transpose / mask`；GQA、MLA 的 `kv_b → o_proj` 按实际实现确认可合并；
   - `linear-linear`：只挑中间确实没有算子的一对。
4. **逐条做数学等价性推导**：对刚找到的每个子图写出局部等价式——把缩放因子 `s` 从 `source` 的输出搬到 `targets` 的输入后，整段计算（含中间的逐元素函数、注意力、路由）不变或仅有舍入误差。推导不成立的边不声明，结论用一句话写进 `equivalence` 字段。
5. **记录出处**：每条边记清来自哪个文件哪一行（`file:line`）。

### 3.3 各类型的常见漏配点

- `norm-linear`（attention 侧）：融合 QKV 的**每个**分区、`q_a_layernorm → q_b`、`kv_a_layernorm → kv_b`、MLA 的 `kv_a_proj_with_mqa`。
- `norm-linear`（MLP / MoE 侧）：`router`（`mlp.gate`）、每个 routed expert 的 `gate/up`、`shared_experts`、`shared_expert_gate`。`shared_expert_gate` 把专家输出逐 token 加权，漏掉它时这个 gate 会收到 gamma 未吸收的残差流输入，gate 值错误、MoE 输出被破坏。
- `up-down`：dense、shared、**每个** routed expert 各一对；专家范围用 `_get_expert_range(config)` 枚举（单卡时即全量专家），不要写死专家号；映射与权重加载必须使用同一专家集合。
- `ov`：`o_proj` 的输入布局要与 v 侧 reshape 后一致；GQA 分组数变化时确认仍可合并。
- `linear-linear`：容易被误当成 `up-down` 的相邻线性对（中间隔着 attention 或非线性）。
- VLM / MTP：视觉 merger 输出确实进入语言残差流时才纳入相关 norm/linear；MTP 或辅助 decoder 按各自的残差流与前缀单独列，不要当成普通 decoder 层。

**不在任何 decoder 层内的模块**（`model.norm`、`lm_head`）不要写进 mapping：处理器按层作用域过滤（`_filter_adapter_configs_by_config` 中 `module_name.startswith(f"{scope}.")`），声明了也不会生效。

## 4. 自检

每条声明落盘前过四项：

1. **路径**：`source` 与每个 `target` 都能 `get_submodule` 到，类型符合该子图要求。
2. **同一输入**：所有 `targets` 在同一次前向里读到同一个张量。
3. **targets 齐全**：对照 3.3 逐类确认没有漏消费者。`targets[0]` 是统计量采集位置——首个 target 不被激活时整条子图会以 `No statistics collected` 跳过，这是正常现象。
4. **等价性推导已完成**：第 3 节第 4 步做过，`equivalence` 字段有结论。

## 5. 产出格式

```python
def get_adapter_config_for_subgraph(self) -> List[AdapterConfig]:
    configs: List[AdapterConfig] = []
    for layer_idx in range(self.config.num_hidden_layers):
        prefix = f"model.layers.{layer_idx}"
        configs.append(
            AdapterConfig(
                subgraph_type="norm-linear",
                mapping=MappingConfig(
                    source=f"{prefix}.input_layernorm",
                    targets=[f"{prefix}.self_attn.q_a_proj", f"{prefix}.self_attn.kv_a_proj_with_mqa"],
                ),
            )
        )
        # MoE 侧：router + 全部 routed expert + shared_experts + shared_expert_gate 同一条声明
    return configs
```

`subgraph_map.json`（随报告交付）：

```json
{
  "schema": "msagent.subgraph_map/v1",
  "model_type": "GLM-4.7-Flash",
  "adapter_class": "msmodelslim.model.glm4_moe_lite.model_adapter:GLM4MoeLiteFlashModelAdapter",
  "modeling_files": ["transformers/models/glm4_moe_lite/modeling_glm4_moe_lite.py"],
  "subgraphs": [
    {
      "subgraph_type": "norm-linear",
      "source": "model.layers.0.input_layernorm",
      "targets": ["model.layers.0.self_attn.q_a_proj", "model.layers.0.self_attn.kv_a_proj_with_mqa"],
      "consumer_kinds": ["attention_q", "attention_kv"],
      "file_line": "modeling_glm4_moe_lite.py:583-620",
      "equivalence": "norm 为仿射，QKV 各分区共享同一输入，s 可从 norm 输出搬到各投影输入"
    }
  ]
}
```

组织方式：按层拼接路径（`_iter_decoder_layers()` 或 `generate_decoder_layer()` 加前缀），按子图类型分组返回；融合 QKV / MLA 的分区展开写成一个小函数，避免重复字符串。改完自查：打印条数并按类型计数、抽样 `get_submodule` 验证路径可解析。
