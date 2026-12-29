# 量化管线接口实现指南（CALIB 阶段）

CALIB 阶段的核心任务：在 BASE 阶段创建的适配器外壳上**追加 `ModelSlimPipelineInterfaceV1`**，实现 5 个量化管线方法，然后通过全回退量化验证它们能真实运行。

## 为什么在 CALIB 而非 BASE 实现

BASE 阶段只验证"适配器可被 factory 识别和实例化"——这是结构性检查，不接触量化管线。`ModelSlimPipelineInterfaceV1` 的 5 个方法是量化管线的执行入口，只有通过实际量化流程才能验证正确性。因此：

- **BASE** = `TransformersModel + ModelInfoInterface`（外壳）
- **CALIB** = 追加 `ModelSlimPipelineInterfaceV1` + 5 方法 + 全回退量化验证

## 1) 追加接口继承

在 BASE 阶段创建的适配器类上，添加 `ModelSlimPipelineInterfaceV1` 继承：

```python
from msmodelslim.model.interface_hub import ModelSlimPipelineInterfaceV1

class MyModelAdapter(TransformersModel,
                     ModelInfoInterface,
                     ModelSlimPipelineInterfaceV1):   # ← CALIB 阶段追加
```

同时补充必要 import：

```python
from typing import Any, Generator, List
from torch import nn
from msmodelslim.core.base.protocol import ProcessRequest
from msmodelslim.core.const import DeviceType
from msmodelslim.model.common.layer_wise_forward import (
    generated_decoder_layer_visit_func,
    transformers_generated_forward_func,
)
```

## 2) 实现 5 个方法

### 2.1 `handle_dataset(dataset, device) -> List[Any]`

- **职责**：把原始校准样本转成模型可直接消费的输入列表。
- **输入**：原始数据集（通常是文本 list）和目标设备。
- **输出**：`List[Any]`，每个元素可直接用于一次前向（如 `model(*data)` 或 `model(**data)`）。
- **实现建议**：优先复用基类 tokenization 能力（如 `_get_tokenized_data`），保证字段名与模型 forward 参数对齐。
- **完成判定**：量化流程读取该列表后，无需额外数据转换即可进入 `generate_model_forward`。

标准 LLM 实现示例：

```python
def handle_dataset(self, dataset: Any, device: DeviceType = DeviceType.NPU) -> List[Any]:
    return self._get_tokenized_data(dataset, device)
```

VLM 实现需要图文成对处理（参考 VLM 模板）。

### 2.2 `init_model(device) -> nn.Module`

- **职责**：初始化并返回可参与量化流程的模型实例。
- **输入**：目标设备（NPU/CPU）。
- **输出**：`nn.Module`（`eval()` 状态）。
- **实现建议**：按模型真实结构加载，确保后续 visit/forward 可访问到目标层。
- **完成判定**：返回模型后，`generate_model_visit` 能遍历目标量化层，且前向可执行。

标准实现：

```python
def init_model(self, device: DeviceType = DeviceType.NPU) -> nn.Module:
    return self._load_model(device)
```

### 2.3 `generate_model_visit(model) -> Generator[ProcessRequest, Any, None]`

- **职责**：定义"按什么顺序遍历哪些模块"进行逐层处理。
- **输入**：初始化后的模型。
- **输出**：按顺序 `yield ProcessRequest`（每个 request 对应一个待处理模块）。
- **实现建议**：以真实 decoder/block 顺序输出，不跳层、不重排；名称路径应可唯一定位模块。
- **完成判定**：产出的层序列与 `generate_model_forward` 一一对应。

标准实现：

```python
def generate_model_visit(self, model: nn.Module) -> Generator[ProcessRequest, Any, None]:
    yield from generated_decoder_layer_visit_func(model)
```

### 2.4 `generate_model_forward(model, inputs) -> Generator[ProcessRequest, Any, None]`

- **职责**：定义与 `visit` 对齐的分段前向，用于逐层校准。
- **输入**：模型 + 单条校准输入。
- **输出**：按顺序 `yield ProcessRequest`（包含该层执行所需输入）。
- **实现建议**：层顺序、分段边界、张量传递路径与 `generate_model_visit` 严格一致。
- **完成判定**：同一层在 visit/forward 的索引和语义完全匹配，不出现错位。

标准实现：

```python
def generate_model_forward(self, model: nn.Module, inputs: Any) -> Generator[ProcessRequest, Any, None]:
    yield from transformers_generated_forward_func(model, inputs)
```

### 2.5 `enable_kv_cache(model, need_kv_cache) -> None`

- **职责**：统一控制 KV Cache 开关。
- **输入**：模型实例与布尔开关。
- **输出**：无返回（原地修改）。
- **实现建议**：优先复用基类 `_enable_kv_cache`；至少确保主干模型 config 中 `use_cache` 被正确设置。
- **完成判定**：开关后模型行为与预期一致，校准场景下通常可关闭以降低内存占用。

标准实现：

```python
def enable_kv_cache(self, model: nn.Module, need_kv_cache: bool) -> None:
    return self._enable_kv_cache(model, need_kv_cache)
```

## 3) 关键实现原则

### `generate_model_visit` 与 `generate_model_forward` 必须严格一致

- 遍历层集合一致
- 顺序一致
- 分层输入输出传递一致

这是最容易出错、也最影响量化正确性的部分。

### 不要靠模型名猜结构

必须以真实 `modeling` 代码为准，确认层路径、命名和 forward 行为后再写适配器。

### tokenizer 无 pad_token

若 `tokenizer.pad_token` / `pad_token_id` 为 `None`，全回退量化会在 `padding=True` 时报错。需在适配器中重写 `_load_tokenizer`，将 `pad_token` 回退为 `eos_token`（或模型官方推荐 pad token）。

### 非标准 Norm 标准化

部分模型的 RMSNorm 用非标准权重形式：前向里算的是 `x̂ * (1 + weight)`，而不是标准的 `x̂ * weight`：

```python
class ZeroCenteredRMSNorm(nn.Module):
    """权重以 0 为中心，实际增益是 (1 + weight)。"""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        output = self._norm(x.float())
        output = output * (1.0 + self.weight.float())
        return output.type_as(x)
```

需要参考 [expertise/standardize_rmsnorm.md](expertise/standardize_rmsnorm.md) 将其转换成标准的 RMSNorm。

### 逐层变换一致性

init_model 只加载 layer 0，layers 1-N 在 LayerWiseRunner 运行时通过 `_load_decoder_if_not_exist` 逐层加载。init_model 中对 layer 0 做的任何变换（Norm 标准化、Conv1d patch 等）必须在 `_load_decoder_if_not_exist` 中对每一层完全重复。否则 layer 0 变换后正确，layers 1-N 未变换——Smooth/QuaRot 在 layer 0 数学等价但其余层不等价，logits 余弦随层数增加急剧下降。

### Conv1d dtype 对齐

模型含 Conv1d 时（如 GatedDeltaNet），Conv1d 权重不跟随 `model.to(dtype)` 自动转换——逐层加载后 Conv1d 权重回到 float32，与 bfloat16 输入不匹配。init_model 中必须 patch Conv1d forward 使输入 dtype 对齐权重 dtype，否则前向计算路径异常，logits 不可靠。

## 4) 对齐检查

实现 5 方法后、运行全回退量化前，逐条核对：

- [ ] `generate_model_visit` 与 `generate_model_forward` 遍历的层一致
- [ ] 遍历顺序一致
- [ ] 层间输入输出传递一致
- [ ] LLM/VLM：检查 tokenizer 的 `pad_token` / `pad_token_id`；若为 `None`，已在适配器中重写 `_load_tokenizer` 并设置 `pad_token = eos_token`

## 5) 实现完成后

5 方法实现 + 重新安装后，进入全回退量化验证：
- 详见 [verification-guide.md](verification-guide.md) Step 2
- 设备/卡号选择见 verification-guide.md「设备与卡号选择」节
- 配置模板在 [configs/](configs/) 下（按 model-family 选择）
- 脚本在 [scripts/](scripts/) 下

全回退量化（`exclude:["*"]`）不会实际量化任何层，但它会真实驱动 5 个 PipelineInterface 方法走完整个量化管线流程。如果任一方法实现有误（层路径错误、forward shape 不匹配等），量化会在此阶段失败——这正是 CALIB 的验证价值。

## VLM 补充

VLM 的 `handle_dataset` 需要同时处理文本和图像：

- 样本格式：`item.text` + `item.image`（或 dict: `{"text": ..., "image": ...}`）
- 使用 `AutoProcessor.from_pretrained` 处理图文样本
- 必须同时有 text 和 image，纯文本样本不适配 VLM 模板
- `generate_model_forward` 中 image embeds 注入规则（token id、位置编码、mask）模型差异大，必须对齐官方 forward
