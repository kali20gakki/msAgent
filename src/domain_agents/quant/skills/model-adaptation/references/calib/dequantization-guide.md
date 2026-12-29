# 原生量化权重反量化指南

部分模型的发布权重本身就是原生量化格式：FP8 per-block/per-channel、MXFP4 compressed-tensors、FP4 packed 等。若直接把这类 checkpoint 交给 transformers 或 msModelSlim，有的会被 transformers 识别成 compressed/量化加载路径，有的会把未乘 scale 的 FP8/packed 权重当普通权重读入，最终出现初始化失败或静默数值错误。

本文只说明如何判定原生量化格式、把需要恢复的权重转回浮点并接入 adapter；具体在哪个阶段调用由上层流程决定。

## 1. 输入与判定

| 输入 | 说明 |
|---|---|
| `model_path` | 原始模型目录，读取 `config.json`、`model.safetensors.index.json`/`pytorch_model.bin.index.json` 与少量 safetensors header |
| `model_type` | 适配器注册键，用于定位 adapter 源码 |
| 适配器源码 | `msmodelslim/model/<family>/model_adapter.py` |
| 输出目录 | 调用方指定的工作目录，用于临时 config 与 `dequant_report.json` |

在加载模型用于后续流程前，按以下顺序判定：

1. 读 `config.json`：`quantization_config`、`quant_method`、`fmt`、`weight_block_size`、`modules_to_not_convert`，以及 `text_config`、`vision_config`、`llm_config` 等嵌套配置中的同名字段。
2. 读权重索引的 `weight_map`（或实际 safetensors 文件 header），检查键后缀与 dtype：
   - FP8 权重：`*.weight` 为 `torch.float8_e4m3fn` / `torch.float8_e4m3fnuz` / `torch.float8_e5m2`，伴随 `*.weight_scale_inv`、`*.scale` 或 `*.weight_scale`；
   - MXFP4/compressed-tensors：`*.weight_packed`（uint8）+ `*.weight_scale`（uint8 E8M0）等；
   - 其他 packed：`*.weight_packed` / `*.qweight` 等 + scale/shape 元数据。
3. 抽样至少一个目标模块（建议 3 个不同层/专家），记录 key、dtype、shape、所在文件、scale 的 shape 与 block size，以及模块类型。
4. 给出判定：`not_needed`、`convert_required` 或 `blocked`。无法仅凭 config/model_type 判断时，以实际 key 与 dtype 证据为准。

## 2. 支持判定

| 格式 | 判定条件 | 处理方式 | 主仓参考 |
|---|---|---|---|
| FP8 per-block | `.weight` 为 FP8，scale 键与权重成对出现，block size 可从 config 或 shape 推断；scale 按 `repeat_interleave` 展开后与权重 shape 对齐 | 展开 scale 到权重 shape，FP32 相乘后再转 BF16/目标浮点 dtype；可在加载 state_dict 前解码，或在模块加载后回写 | GLM-5/5.2/5-next、Kimi-K2/2.5、DeepSeek V3/V3.2：`auto_convert_module_fp8_to_bf16` / `convert_module_fp8_to_bf16`；DeepSeek V4：`auto_dequant_state_dict` |
| FP8 per-channel | scale 为 `[out_features]`、`[in_features]` 或可广播到权重的形状，轴定义可确认 | 按确认轴广播 scale，FP32 相乘转 BF16；不得猜测轴 | 通用规则；按原反量化 skill 的 per-channel 分支实现 |
| MXFP4 compressed-tensors | `.weight_packed`（uint8 两个 FP4 打包）+ `.weight_scale`（E8M0 uint8），block 通常为 32，模块可能是 `CompressedLinear`/专用 packed module | 使用已验证的 nibble 解包 + E2M1 LUT + scale 规则恢复；加载后用 BF16 `nn.Linear` 替换 packed 模块与 buffer | Kimi-K3/K3.1：`convert_mxfp4_to_bf16.py`、`dequant_subtree_mxfp4_to_bf16`、`replace_compressed_linear_with_bf16` |
| FP4 packed | 权重为 packed 低位宽 + 明确 scale/shape 规则；规则已在目标模型或主仓验证 | 复用已验证的 `decode_fp4` 等实现；不能把仅推理内核使用的格式当作通用可逆规则 | DeepSeek V4：`convert_fp8_to_bf16.py` 的 `decode_fp4` |
| INT4/INT8/其他未知格式、仅推理格式、缺 scale/shape 元数据 | 无法确认 key 映射或伪量化可逆规则 | **阻塞**：写 `blocked` 证据，要求用户提供官方/已验证转换脚本（含键映射与 scale 定义）或浮点权重；不得猜格式 | 原 msagent dequant skill 的阻塞规则 |

判定注意：

- 只有 config 声明量化、但实际权重没有 FP8/packed 和对应 scale 时，先按实际 dtype 核对；若确认已是浮点权重，记录 `not_needed` 并去掉会误触发的量化 config 字段，不要对浮点权重重复反量化。
- Qwen 系主仓当前没有模型专属的源权重反量化实现；Qwen 模型导出时使用 MXFP8/INT8 量化 PLE 属于**导出量化**，不是源 checkpoint 反量化。Qwen 原生量化 checkpoint 仍按本表通用判定规则评估，不能因模型名而跳过证据检查。

## 3. 接入 `model_adapter.py`

### 3.1 先隔离 HF/加载器的量化配置

加载前处理配置中的量化字段，避免 transformers 走 compressed/量化加载路径：

- 从 `config` 以及 `text_config`、`vision_config` 等嵌套配置中删除 `quantization_config`、`quant_method`、`fmt`、`weight_block_size`、`modules_to_not_convert` 等触发量化的字段；
- 优先在内存中删除（例如 Kimi-K3 的 `_strip_quantization_config`），不要直接改写原始模型目录的 `config.json`；
- 若 loader 只能接收路径并使用临时 config，把临时目录放在调用方指定的输出目录中，不得覆盖原始权重；
- 记录被删除的字段和原因：昇腾/modelslim 当前不支持该类量化权重直载，必须先把权重恢复为浮点。

注意：即使模型是用 `from_config` 手动构造，也要确认模块类型不是 `CompressedLinear` 或量化自定义类；需要时按模型实际结构调整（Kimi-K3 会把 packed module 替换为 BF16 `nn.Linear`）。

### 3.2 选择解码路径

- **state_dict 解码**：加载 checkpoint 得到 state_dict，在 `load_state_dict` 之前按 prefix 调用解码器（DeepSeek V4 的 `auto_dequant_state_dict(prefix, state_dict, model_path)`），把 FP8/FP4/packed 权重替换为浮点张量，再加载。
- **模块加载后解码**：先构造浮点模型并加载原始权重，再按模块/前缀调用转换器（GLM-5/Kimi-K2 的 `auto_convert_module_fp8_to_bf16(prefix, module, model_path)`；Kimi-K3 的 `dequant_subtree_mxfp4_to_bf16(module, prefix, model_path)`），把模块权重写回为 BF16/目标浮点 dtype；packed module 需先替换为 `nn.Linear`。
- 转换器必须按 prefix 或子树过滤 `weight_map`，只处理当前模块的键；不要每次调用都扫描/解码整个模型目录。

### 3.3 必须覆盖的调用点

1. **`init_model`**：模型/第 0 层构造并加载后，对根模型执行一次转换（覆盖 embed_tokens、lm_head、layer 0 及非逐层模块）。
2. **逐层加载**：`_load_decoder_if_not_exist`、逐层 `generate_decoder_layer` 或其他 lazy loader 每加载一层，都要对**该层实际模块**用相同规则执行转换，并把层名/prefix 传给解码器。只做 `init_model` 会导致 layers 1-N 仍是未缩放/未解包权重，后续数学等价性被破坏。
3. **MTP**：若模型有独立 MTP predictor/layer（如 `model.layers.{N}` 或独立 MTP 权重组），MTP 加载路径也必须单独按 prefix 反量化，不能只在 base model 做。
4. **EP（多卡专家并行）**：只处理本 rank 实际存在的模块/参数，例如遍历 `module.named_parameters()`/`module.named_modules()` 中当前模块已有的本地 expert；禁止按全量 `weight_map` 遍历所有 expert key 或强行补齐非本地 expert。层前缀与本地 expert 范围都要参与过滤。
5. **幂等**：同一模块可能经历 `init_model` 与逐层加载两条路径；以模块 dtype、是否存在量化 scale 标记或显式已处理集合判断，已转换则跳过，防止二次反量化。
6. **dtype-safe**：若模块参数仍是 FP8/packed 存储，先提升/替换为浮点 parameter 或模块再将 BF16 权重赋入；禁止直接把 BF16 张量 copy 进 FP8/packed 存储后仍保持原 dtype。
7. 释放中间 shard/原 packed 数据，避免同时保留全量 FP8 与 BF16 副本造成内存峰值；转换发生在模型初始化/逐层加载阶段，不要放进 forward 实时执行。

### 3.4 可复用代码骨架

```python
# 仅示意接入位置，不绑定具体转换器名称
def init_model(self, device):
    cfg = self._load_config_sanitized_without_quant_fields()
    model = self._load_model(device)
    self._dequant_for_prefix(model, prefix="")               # layer 0 + 非层权重
    self._ensure_dtype_safe(model)
    return model

def _load_decoder_if_not_exist(self, layer_idx):
    ...
    decoder = self._build_decoder(layer_idx)
    self._dequant_for_prefix(decoder, prefix=f"model.layers.{layer_idx}")
    self._ensure_dtype_safe(decoder)
    return decoder
```

实际实现优先复用主仓对应模型已有的转换函数，例如：

- GLM-5/5.2/5-next、Kimi-K2/2.5：加载后 `auto_convert_module_fp8_to_bf16(prefix, module, model_path)`；
- Kimi-K3：`dequant_subtree_mxfp4_to_bf16(module, prefix, model_path)`，需要时替换 `CompressedLinear`；
- DeepSeek V4：`get_state_dict` 后 `auto_dequant_state_dict(prefix, state_dict, model_path)` 再 `load_state_dict`；
- 自己实现时按原 msagent dequant skill：独立 `convert_*_to_bf16.py`，包含 `get_weight_map`、按模块/前缀的转换函数、`tqdm` 进度条（主耗时阶段带 desc/total）、dtype-safe 写回、缺失 scale/shape 直接报错而不是静默跳过；若做离线复制导出，保留原目录全部文件（含 `chat_template.jinja`）。

## 4. 最小验证与证据

完成后产出调用方目录下的 `dequant_report.json`，最低字段：

```json
{
  "status": "converted | not_needed | blocked",
  "format": "fp8_per_block | fp8_per_channel | mxfp4 | fp4 | unknown",
  "model_path": "/path/to/original",
  "evidence": {
    "config_quant_fields": {},
    "sample_keys": ["..."],
    "sample_dtype_shape": {},
    "scale_pattern": "...",
    "block_size": 128
  },
  "adapter_entries": {
    "init_model": "model_adapter.py:...",
    "layer_loader": "model_adapter.py:...",
    "mtp_loader": "model_adapter.py:...",
    "ep_local_scope": true
  },
  "verification": {
    "init_model_checked": true,
    "later_layer_checked": true,
    "mtp_checked": false,
    "ep_checked": false,
    "dtype_after": "torch.bfloat16",
    "no_quant_aux_weight": true
  }
}
```

验证必须包含：

1. **静态/脚本级**：检查原始 index/header，打印目标层 key、dtype、shape、scale 形状；转换脚本对匹配模块输出转换前后 dtype、shape，确认不再存在 FP8/packed 主权重；缺失必需 scale/元数据时显式失败。
2. **适配器级**：实际调用 `init_model` 后检查 layer 0/非层模块的 dtype 与数值有限性；再触发至少一层非 0 层（或实际 LayerWiseRunner 加载）检查每层 dtype；有 MTP 则检查 MTP 层；EP 则检查只访问本地 expert 参数；检查重复执行不产生二次转换。
3. **后续流程衔接**：转换完成后，后续加载/量化流程应能使用浮点权重；若转换后任一目标模块仍为 FP8/packed、或出现未缩放权重导致的异常/数值异常，判定失败并附日志与复现命令。

### 验证基线

反量化后的模型是浮点模型。若源 checkpoint 是原生量化权重：

- 原始 `.weight` 主键在反量化后仍应是普通浮点 `.weight`；原始 checkpoint 可能还带有 scale/packed 附属键（例如 `.weight_scale_inv`、`.weight_scale`、`.weight_packed`），这些不是必需导出键。
- 下游核对时以 `.weight` 主键为必需键即可：不比对数值，不要求非 `.weight` 键一致，也允许导出件存在额外键。
- 不得把原始量化附属键当作导出件缺失权重，也不得滥用 `mtp.*` 等既有豁免掩盖真正的 `.weight` 缺失。

## 5. 阻塞与错误处理

| 情况 | 处理 |
|---|---|
| 无量化配置且无量化权重 | `status=not_needed`，返回调用方继续后续流程 |
| 支持格式但转换/校验失败（异常、dtype 未变、层/MTP 漏转、只能访问本地 expert 却遍历全局 key） | 写 `dequant_report.json` 标记失败，附日志与复现命令 |
| 未知/仅推理格式、缺少 scale/shape 证据、无已确认可逆规则 | 写 `status=blocked` 与证据；向用户说明无法确认可逆反量化规则，要求提供官方/已验证脚本（含 key 映射与 scale 定义）或浮点权重，材料补齐前停止改写适配代码 |
| config 字段与真实权重 dtype 不一致 | 以实际权重 header 与抽样证据为准，先在报告中说明差异，再决定 not_needed/converted/blocked，不能仅凭 config 名猜测 |

## 6. 主仓模型对照速查

| 模型族 | 原生量化处理要点 | 适配器接入点 |
|---|---|---|
| GLM-5/5.2/5-next | FP8 per-block `.weight_scale_inv`，block 128；`convert_module_fp8_to_bf16` 在加载后按模块乘 scale 回写 BF16 | `init_model` + `load_decoder_if_not_exist`；MTP 单独 prefix |
| Kimi-K2/2.5 | FP8 per-block 转换模块；Kimi-K2.5 另有 INT4→BF16 脚本 | `init_model` + 每层加载 |
| Kimi-K3/K3.1 | compressed-tensors MXFP4：`weight_packed` + `weight_scale`，block 32；先删 `quantization_config`，再 `dequant_subtree_mxfp4_to_bf16`，替换 packed module 为 `nn.Linear` | `init_model` + 每层加载；EP 只本地 expert |
| DeepSeek V3/V3.2 | FP8 per-block 转换器/自动反量化 | 加载 state_dict 前后按主仓实现接入 |
| DeepSeek V4 | state_dict 路径 `auto_dequant_state_dict`，支持 FP8（`.scale`）与 FP4 packed 解码 | `init_model` + 每层加载 + 独立 MTP prefix |
| Qwen 系 | 主仓未见模型专属源权重反量化转换器；导出量化 PLE 不属于源权重反量化 | 按本文件通用判定规则评估，无规则则阻塞，不猜测 |

> 复用主仓实现时，只复用其**已验证的格式解码与 dtype 安全逻辑**，不要照搬模型专属的模块替换假设；prefix、本地 expert 范围、MTP 前缀和当前模型的 `get_weight_map` 索引必须以当前模型为准。
