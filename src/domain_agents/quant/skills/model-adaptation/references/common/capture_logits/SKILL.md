# capture_logits：按 YAML 采集末位 logits

原子能力：给定一份 msmodelslim 量化/变换 YAML，对指定 checkpoint 跑一次前向，把每个样本的 next-token logits 落盘。它不判断变换是否等价、不规定阈值、不绑定任何算法——YAML 的 process 里放什么，由调用方决定。

## 职责边界

- 本 skill 负责：采集机制（CLI 入口与环境变量）、YAML 约束、样本口径、采集尾部契约、减层工具、公共证据清单、失败模式。
- 不负责：等价性判定与阈值、算法字段与配置、报告结构——这些归各状态的 `validation.md`/`references`，以调用方文档为准。

## 0. 输入与输出

- 输入：checkpoint 路径、YAML、固定样本 jsonl、模型 entry point 名、可见卡号。
- 输出：`MSAGENT_LOGITS_DIR` 下每样本一个 `logits-<time_ns>-<pid>.safetensors`（float32，键 `logits`，形状 `[1, vocab]`），以及可作证据的运行日志。

## 1. 两个前提

1. **适配器带 capture tail**：采集点写在 `generate_model_forward` 逐层循环之后，契约见 §4。tail 属于临时补丁，验证完要能单独回退。
2. **YAML 里必须有 `pass`**（或其它 `is_data_free()` 为 `False` 的 processor）：`generated_runner` 按 `use_forward_pipeline = any(not unit.processor.is_data_free())` 决定是否走前向。全 data-free 的 YAML 不会调用 `generate_model_forward`，tail 静默不执行、logits 目录为空。

## 2. 入口：带一行 import 的 CLI

CLI 解析 YAML 时从 `AutoProcessorConfig._registry` 拼 union；`type: pass` 只有在解析进程 import 过 `pass_processor.py` 后才合法。`PassConfig` 在类定义时自动注册（`core/quantization_algorithm/base.py:36-55`、`:78`、`:92`），而框架的插件 entry point 只覆盖 model adapter / precheck / apiversion 级 TypedConfig，不覆盖 processor——所以入口负责 import，不需要改 msmodelslim 源码。

```bash
export ASCEND_RT_VISIBLE_DEVICES=<卡号>
export MSAGENT_LOGITS_DIR=/abs/output/logits

python references/common/capture_logits/scripts/run_cli_capture.py quant \
  --model_path /abs/checkpoint \
  --save_path /abs/placeholder \
  --device npu --device_id 0 \
  --model_type "<entry point 显示名>" \
  --config /abs/run.yaml
```

- `run_cli_capture.py` 只做两件事：把同目录加进 `sys.path`、`import pass_processor`（同目录自带一份），然后调用 `msmodelslim.cli.__main__.main()`。也可以把这两行 import 放进你自己的入口。
- `--device_id` 是可见设备序号，不是物理卡号：`ASCEND_RT_VISIBLE_DEVICES=2,3` 时 `--device_id 0` 用物理卡 2。

## 3. YAML 与路径约束

- `spec.save: []`。只采集logits，而不需要实际保存权重。写 `null` 会被 `PracticeConfig` 拒绝：`spec.save: Input should be a valid list`。
- `--save_path` 必填，但只作占位：必须可写、不能指向真实模型目录；分区剩余要 ≥ 模型目录体积（预检会拒绝）；量化前会删该目录下的 `*.safetensors`；结束会写 `quant_config.yaml`，所以每次换一个干净目录。
- `--model_type` 用 **entry point 名**（显示名，如 `GLM-4.7-Flash`），不是 `config.json` 里的 `model_type`（如 `glm4_moe_lite`）。写错时框架不报错，只打一条 `WARNING - Model adapter '<x>' not found, trying default adapter...` 并回退 `DefaultModelAdapter`，现象是 `SUCCESS` 但 logits 目录为空。查询：

```bash
python -c "from importlib.metadata import entry_points; print([e.name for e in entry_points().select(group='msmodelslim.model_adapter.plugins')])"
# 或看 config/config.ini 里的 `<model_type> = <显示名>`
```

- `dataset` 写绝对路径的 jsonl，两趟用同一份、**固定 N=1 条**；字段按适配器 `handle_dataset` 的期望（`inputs_pretokenized` 或纯文本行）。不要自己先编码。
- 样本来源：优先用该模型 practice 的校准集（`lab_calib` 或 practice 的 `dataset` 里的 jsonl），取**固定前 1 条**；拷到 workdir 的 `samples.jsonl`，两趟引用同一份，证据里记 sha256 与条数。不要随机生成或每趟重取——样本变了 before/after 就不可比。
- 样本形态由适配器的 `handle_dataset` 决定，写反两边都会报错：文本模型收到 mapping 会在 tokenizer 里抛类型错误；VLM 收到裸字符串抛 `'str' object has no attribute 'get'`。文本模型 item 就是字符串：

```yaml
- "Janet's ducks lay 16 eggs per day..."
```

  VLM 写成 `{text, image}` mapping，`image` 给绝对路径：

```yaml
- text: "Describe this image in detail."
  image: /abs/path.jpg
```

- 脚本把列表原样交给 `handle_dataset`，Runner 内部只调一次；不要自己先编码，对已编码的 `input_ids` 再调一次会抛 `Unsupported calibration sample keys`。
- 模板：`templates/before.yaml` 是基线（只有 `pass`）；`templates/after.quarot.yaml`、`templates/after.smooth.yaml` 是两个示例 after。新状态需要 after 时照此新增自己的 YAML 即可，不需要改本 skill。

## 4. capture tail 契约

- 开关：环境变量 `MSAGENT_LOGITS_DIR`；未设置时不落盘、也不报错。
- 位置：模型全部计算路径（含专家、共享专家、MTP/MLA 等分支）走完、`lm_head` 之前；只取 `hidden[:, -1, :]`，不取首 token、不跨 batch。
- 数值：float32，键 `logits`，形状 `[1, vocab]`；`safetensors.torch.save_file` 落盘，每样本一个文件，名 `logits-<time_ns>-<pid>.safetensors`。
- 时序：layer-wise runner 的 `propagate=True`，`generate_model_forward` 里 `yield` 收到的最后一份 output 是末层输出；尾部自己算 `norm` + `lm_head`，不依赖 runner 的外部状态。

示例（Kimi-K3.1，逐层循环之后的尾部）：

```python
hidden_states = model.language_model.model.finalize(hidden_states, block_residual)
logits = model.language_model.lm_head(hidden_states[:, -1])
logits = logits.float()
save_file({"logits": logits.cpu()}, f"logits-{datetime.now():%Y%m%d-%H%M%S}.safetensors")
```

尾部必须对照当前模型实际的 `modeling_*.py`，禁止套用其他模型的模板。

## 5. 运行与收集

- 每次运行保持相同 `--model_type`、`--device_id`、样本、dtype、seed；不同配置各用独立的 `MSAGENT_LOGITS_DIR`，否则新旧文件混在一起。
- 收齐：按 mtime 取本次全部 `logits-*.safetensors`，取最新一份复制成固定名（如 `logits-run.safetensors`）。
- 单趟结束看日志：出现 `Using model adapter <Adapter>` 与 `===========SUCCESS===========`，且每个样本一行 `captured final logits ... shape=(1, vocab)`。

## 6. 减层自验模型

ROTATE 与 SMOOTH 的 logits 自验使用减层模型（通常 5 层），两趟 before/after 都在同一截断目录上跑。

```bash
python references/common/capture_logits/scripts/make_truncated_model.py \
  --model-path /abs/checkpoint \
  --out /abs/checkpoint-5layer --layers 5
```

- 保留 `model.embed_tokens` / `model.layers.0..N-1` / `model.norm` / `lm_head`；改写 `num_hidden_layers=N`、`num_nextn_predict_layers=0`，丢弃 MTP。脚本要求标准分片 checkpoint（有 `model.safetensors.index.json`），会按保留张量重建 index——`mtp.*` 键自动消失；手工截断时须自己删 `index.json` 里的 `mtp.*`，否则模型配置校验会因层号越界拒绝加载。
- 模型挂载目录在容器内通常只读，`--out` 选可写目录。两趟必须截断到同一层数、同一目录并记录层数（通常 5 层）。
- 实测 GLM-4.7-Flash（CLI 链路、3 条样本）：5 层（6.07 GiB）单趟约 70 秒，47 层全量单趟约 2 分钟。旧库入口单卡冷缓存要 14 分钟量级，不与之比较。

## 7. 比对（超出本 skill 职责）

本 skill 只负责采集。需要一致性比对时，可用仓库里的通用比对器（当前在 `../scripts/compare_logits.py`），输出 cosine / relative_mse / argmax；阈值与判定归调用方，不要写进本 skill。

## 8. 失败模式

| 现象 | 原因 | 处置 |
|---|---|---|
| `SUCCESS` 但 logits 目录为空 | `--model_type` 回退到 `DefaultModelAdapter`；adapter 无 tail；YAML 缺 `pass` | 查日志里的 `Using model adapter`；核对 tail；`process` 末尾加 `pass` |
| `spec.save  Input should be a valid list` | 写了 `save: null` | 改 `save: []` |
| `model_type is required unless config uses apiversion modelslim_convert` | 没传 `--model_type` | 传 entry point 名 |
| `OSError [Errno 30] Read-only file system`（`--save_path`） | 占位目录在只读挂载上（如模型挂载目录） | 换可写目录 |
| 预检报磁盘不足 | 占位分区剩余小于模型体积 | 换分区 |
| OOM / 卡不匹配 | 物理卡被占 | 换空闲卡，`ASCEND_RT_VISIBLE_DEVICES` 与 `--device_id` 对齐 |

## 9. 证据

- 运行日志（含 `Using model adapter <Adapter>`、每个样本的 `captured final logits ... shape=`、`SUCCESS`）；
- 两趟 YAML 路径与 SHA256、`process` 列表；
- 样本 jsonl 的 SHA256、条数与来源（practice 校准集）；
- `--model_type` 原文、Adapter 完整类名、seed、dtype；
- 采集到的 `logits-*.safetensors`（附形状、末位 argmax、SHA256）；
- 采集 tail 的补丁与还原后的适配器 sha256；
