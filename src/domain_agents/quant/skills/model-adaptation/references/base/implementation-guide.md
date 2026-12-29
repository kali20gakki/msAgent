# 适配器实现指南

## 目录结构（建议）

一个模型适配器目录通常至少包含以下文件：

```text
msmodelslim/model/<model_type>/
├── __init__.py
├── model_adapter.py
└── model.py
```

- `__init__.py`：必须存在，保证目录可作为 Python 包被导入
- `model_adapter.py`：适配器入口与接口实现（分两阶段完成，见下文）
- `model.py`：模型结构相关实现（如分层访问/前向辅助逻辑）

如果该模型已有其他依赖文件（如 `utils.py`、`configuration_*.py`），按实际需要补充，但不要省略 `__init__.py`。

## 两阶段实现

适配器接口按阶段逐步实现：

### BASE 阶段：创建外壳

在 BASE 阶段只创建适配器外壳，确保可被 `PluginModelFactory` 实例化：

- **继承**：`TransformersModel + ModelInfoInterface`（LLM）或 `VLMBaseModelAdapter + ModelInfoInterface`（VLM）
- **实现**：`get_model_type`、`get_model_pedigree`
- **不做**：不实现 `ModelSlimPipelineInterfaceV1` 的 5 个方法（这是 CALIB 阶段的任务）

### CALIB 阶段：追加量化管线

在 CALIB 阶段，在 BASE 外壳上追加 `ModelSlimPipelineInterfaceV1`，实现 5 个量化管线方法：

- **追加继承**：`ModelSlimPipelineInterfaceV1`
- **必须实现**（5 个）：`handle_dataset`、`init_model`、`generate_model_visit`、`generate_model_forward`、`enable_kv_cache`
- **验证**：全回退量化（`exclude:["*"]`）跑通，证明 5 方法可真实运行

实现指南详见 [calib/pipeline-interface-guide.md](../calib/pipeline-interface-guide.md)。

## 按模板区分：LLM / VLM

以下结论基于 `templates/model_adapter_template.py` 与 `templates/vlm_model_adapter_template.py`。

### LLM（Decoder-only）

- **BASE 阶段推荐继承**：`TransformersModel + ModelInfoInterface`
- **CALIB 阶段追加**：`ModelSlimPipelineInterfaceV1`
- **模板中常见辅助方法**（非框架强制）：`_create_model_instance` 等模型初始化辅助函数

### VLM（多模态理解，仅图文理解）

- **BASE 阶段推荐继承**：`VLMBaseModelAdapter + ModelInfoInterface`
- **CALIB 阶段追加**：`ModelSlimPipelineInterfaceV1`
- **模板中常见辅助方法**（非框架强制）：`_create_model_instance` 等模型初始化辅助函数

## 特殊情况（需要单独处理）

### LLM 特殊情况

- **decoder 路径不一致**：不一定是 `model.layers`，也可能是 `model.decoder.layers` 或其他路径；必须改 `_decoder_layer_prefix`。
- **MoE packed 权重**：若为 3D packed experts，需先 unpack，再替换为线性层专家模块。
- **非标准配置字段**：若无 `num_hidden_layers` 或字段名不同，`init_model` 要按目标 config 改写。
- **tokenizer 无 pad_token**：若 `tokenizer.pad_token` / `pad_token_id` 为 `None`，全回退量化会在 `padding=True` 时报错。需在适配器中重写 `_load_tokenizer`，将 `pad_token` 回退为 `eos_token`（或模型官方推荐 pad token）。

### VLM 特殊情况

- **数据必须图文成对**：`handle_dataset` 需要同时有 `text` 和 `image`，纯文本样本不适配该模板。
- **视觉/文本路径差异**：模板假设 `model.visual` 与 `model.language_model.layers`，目标模型可能不同，需按真实 `modeling` 改。
- **融合逻辑不可套模板**：`generate_model_forward` 中 image embeds 注入规则（token id、位置编码、mask）模型差异大，必须对齐官方 forward。
- **text_config 结构差异**：若不存在 `config.text_config`，需改为模型实际文本配置路径并同步层数字段。
- **processor 行为差异**：不同模型 `AutoProcessor` 的输入键和 `apply_chat_template` 返回字段不同，需按真实返回值调整 keys。

### 接口功能说明（必须落实到代码）

5 个 `ModelSlimPipelineInterfaceV1` 方法在 CALIB 阶段实现。功能说明详见 [calib/pipeline-interface-guide.md](../calib/pipeline-interface-guide.md)。

## 关键实现原则

### 1) `generate_model_visit` 与 `generate_model_forward` 必须严格一致

- 遍历层集合一致
- 顺序一致
- 分层输入输出传递一致

这是最容易出错、也最影响量化正确性的部分。

### 2) 不要靠模型名猜结构

必须以真实 `modeling` 代码为准，确认层路径、命名和 forward 行为后再写适配器。

### 3) VLM 只走"视觉整体 + 文本逐层"

- 优先复用 VLM 基类
- visit/forward 中视觉模块与文本层顺序保持一致
- 图文融合逻辑需对齐目标模型官方 forward

### 4) MoE 融合结构优先按"unpack 后纯线性层"适配

很多新模型的 MoE 使用融合/打包权重（常见为 3D 张量），而量化流程通常更适合 `nn.Linear` 形式的专家实现。

实现要求：
- 先判断原始实现是否为 3D packed experts（不要假设所有 MoE 都一样）
- 若是 packed 结构，不仅要在加载时 unpack，还要实现对应的 MoE 拆分 module
- unpack 后专家应落到纯线性层（`gate_proj` / `up_proj` / `down_proj`），避免后续流程直接依赖 3D 权重
- 推荐结构：`moe_utils.py` 提供拆分后的 MoE module，`model_adapter.py` 负责权重 unpack 与模块替换

可参考 `qwen3_5` 的实现思路（`moe_utils.py`、`modeling_qwen3_5_mtp.py`）：先识别 packed 权重，再拆分为逐 expert 线性层。

示例代码请参考：
- `references/moe_unpacked_module_example.py`
- `references/moe_unpacked_adapter_example.py`

## 可选高阶特性

逐层量化（按层加载/懒加载）相关实现、工作流与示例已迁移到独立 Skill：
- `msmodelslim-layer-wise-quantization`
