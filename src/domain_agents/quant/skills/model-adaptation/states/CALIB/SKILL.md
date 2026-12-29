# CALIB

> **状态子 skill（任务协议）**：本目录定义目标、执行者、交付物与提交格式；辅助技能只提供方法，不改变交付要求。

**本状态做什么**：在已有适配器外壳上按需完成原生量化权重的反量化，补齐量化管线并跑一次全回退量化，证明管线能真实跑通、导出件包含原模型全部以 `.weight` 结尾的权重键（不比对数值）。不做精度评价。

| 项 | 内容 |
|---|---|
| 执行者 | agent |
| 辅助技能 | 按需调用 [`references/calib/dequantization-guide.md`](../../references/calib/dequantization-guide.md) 的反量化原子能力；接口样例、配置与验证方法在 [`../../references/calib/`](../../references/calib/) |
| 交付物 | [`templates/calib_verify.json`](templates/calib_verify.json) |
| 提交模板 | [`templates/observation.json`](templates/observation.json) |

**执行者：agent。** 本状态只交事实：全回退量化跑没跑通、导出件是否包含原模型全部以 `.weight` 结尾的权重键，以实际执行结果为准，不判断量化精度好坏。

## 输入

| 事实 | 来源 | 用来做什么 |
|---|---|---|
| `model_type` | `context` | 回填 verify，并作为量化时的 `--model_type` |
| `model_path` | `context` | 加载原始权重、比对导出件 |
| `practice_path` | `context` | 读 `apiversion` 判是否跳过（`modelslim_convert`）；读 `spec.dataset` 选校准数据 |
| 适配器源码 | 由 `model_type` 推出：`{main_workdir}/msmodelslim/model/<family>/` | 在现有外壳上追加量化管线，不重建外壳 |
| 原始权重格式 | `{model_path}/config.json`、权重索引与 safetensors header/dtype | 判定是否为原生量化权重、选择反量化策略（见 dequantization-guide.md） |

## 输出

### 交付物 `{workdir}/calib_verify.json`

三种形态，按本次实际走的分支写：

| 情形 | 字段 |
|---|---|
| 执行 | `{"fallback_quant_exit_code": 0, "model_path", "export_path", "model_type", "apiversion"}` |
| 跳过（convert 格式） | `{"apiversion": "modelslim_convert", "model_path", "model_type"}` |
| 跳过（复用已验证的适配） | `{"apiversion": "modelslim_v1", "model_path", "model_type", "reuse_verified": true}` |

随交付物一起落盘的还有：全回退量化导出件（safetensors + description.json）、修改后的 adapter 源码（已追加管线接口）。字段模板见 [`templates/calib_verify.json`](templates/calib_verify.json)。

若步骤 3 判定需要反量化，还必须产出 `{workdir}/dequant_report.json`（格式判定、抽样证据、adapter 接入点与最小验证结果），并在 observation 的 `evidence[]` 中一并提交；判定为 `not_needed` 时也建议记录该文件（至少写明判定依据）；未触发反量化时不强制。

### observation

| 字段 | 取值 |
|---|---|
| `status` | `ok` / `skipped` / `failed` |
| `evidence[]` | `ok` 带 `calib_verify.json` 与修改后的 adapter 源码；`skipped` 与 `failed` 至少带 `calib_verify.json` |
| `skip_reason` | 仅 `skipped` 时写：`modelslim_convert` 或 `reuse_verified` |
| `state_failure` | 仅 `failed` 时写，取值见「失败码」 |

## 执行步骤

1. 读 practice.yaml 获取 `apiversion`
2. 判断是否跳过：
   - **情况 1 — convert 格式**：`apiversion == modelslim_convert` → 跳过，skip_reason=`modelslim_convert`
   - **情况 2 — 此前已验证过**：`{workdir}/adapt_plan.json` 的 `reused` 列表含 `"CALIB"` → 跳过，skip_reason=`reuse_verified`
     - 这只代表历史适配结果里已有五维指纹匹配、且当时校准结论通过的条目，可以直接沿用；本状态不需要也不应该重新验证它
   - 否则 → 执行以下步骤（proceed）
3. **原生量化权重前置反量化（按需）**：按 [dequantization-guide.md](../../references/calib/dequantization-guide.md) 读取原始 `config.json`、权重索引和权重 header/dtype，判定格式：
   - 无量化配置且无量化权重：判 `not_needed`，直接进入步骤 4
   - 格式可确认且可逆：按指南实现反量化，并接入 `init_model` 与逐层加载（含 MTP、EP 本地 experts），产出 `dequant_report.json` 后再进入步骤 4
   - 未知/仅推理格式、缺 scale/shape 证据或无法确认可逆规则：写 `blocked` 证据并报 `dequant_unsupported`，不得猜测转换规则
   - 转换脚本失败、dtype 未回退、逐层/MTP/本地 expert 漏转等校验失败：报 `dequant_failed`
4. **实现 `ModelSlimPipelineInterfaceV1`**：在已有外壳上追加继承并实现 5 个方法 → [pipeline-interface-guide.md](../../references/calib/pipeline-interface-guide.md)
   - 若步骤 3 执行了反量化，除 `init_model`（layer 0 与非层模块）外，还必须在 `_load_decoder_if_not_exist` / 逐层加载中对每层重复反量化（MTP 使用独立 prefix，EP 只处理本 rank 的本地 expert）；详见 [dequantization-guide.md](../../references/calib/dequantization-guide.md)「§3.3 必须覆盖的调用点」
   - `handle_dataset` → `_get_tokenized_data`
   - `init_model` → `_load_model`
   - `generate_model_visit` → `generated_decoder_layer_visit_func`
   - `generate_model_forward` → `transformers_generated_forward_func`
   - `enable_kv_cache` → `_enable_kv_cache`
5. 确认安装生效：工作期 `python -m pip install -e .`；改了 `config.ini` 或 copy 安装时重装 `bash install.sh`
6. 执行全回退量化（exclude:["*"] 的 fallback config）→ 详见 [verification-guide.md](../../references/calib/verification-guide.md) Step 2
   - 设备/卡号选择见 verification-guide.md「设备与卡号选择」节
   - 配置模板在 [configs/](../../references/calib/configs/) 下（按 model-family 选择）
   - 脚本在 [scripts/](../../references/calib/scripts/) 下
7. 验证导出件：
   - 原模型所有以 `.weight` 结尾的权重键都必须在导出件中存在（仅豁免 `mtp.*`；不做 packed/unpacked 归一化；不要求导出件键集与原模型完全相等，额外键和非 `.weight` 键不参与比对）→ 详见 verification-guide.md Step 3
   - 若步骤 3 对原生量化源执行了反量化：原始 checkpoint 的 scale/packed 附属键（如 `.weight_scale_inv`、`.weight_scale`、`.weight_packed`）不参与上述比对；只要反量化后的导出件包含原模型的全部 `.weight` 键即可
   - `tie_word_embeddings: true` 时导出件多出的 `lm_head.weight` 克隆键属于导出件额外键，不参与门禁比对
   - 不比对权重数值
   - 导出件 safetensors 可读
   - description.json 格式正确
8. 写 `calib_verify.json`：`{"fallback_quant_exit_code": 0, "model_path": "...", "export_path": "...", "model_type": "...", "apiversion": "..."}`

## 提交

按 [`templates/observation.json`](templates/observation.json) 填一份提交。

| `status` | 必填 | 必不填 |
|---|---|---|
| `ok` | `evidence[]`：`calib_verify.json`、修改后的 adapter 源码；步骤 3 触发反量化时追加 `dequant_report.json` | `skip_reason`、`state_failure` |
| `skipped` | `skip_reason`、`evidence[]`：`calib_verify.json` | `state_failure` |
| `failed` | `state_failure`、`evidence[]`（反量化失败时附 `dequant_report.json`） | `skip_reason` |

## 失败码

| 码 | 什么时候写 |
|---|---|
| `dataset_missing` | `practice.yaml` 的 `spec.dataset` 指向的路径不存在或为空 |
| `load_failed` | 模型加载阶段抛异常 |
| `dequant_unsupported` | 原生量化权重格式、scale/shape 证据不足，或无法确认可逆反量化规则（需用户提供已验证脚本或浮点权重） |
| `dequant_failed` | 反量化脚本/适配器接入失败、dtype 未回退、逐层/MTP/本地 expert 漏转或反量化验证未通过 |
| `forward_failed` | 前向输出 shape/dtype 与预期不符 |
| `kv_failed` | 启用 KV cache 时抛异常 |
| `oom` | 报 OOM / 显存不足 |
| `fallback_quant_failed` | 全回退量化退出码 ≠ 0 |
| `load_save_failed` | `safetensors.torch.load_file` 打不开导出件 |
| `desc_invalid` | 导出件 `description.json` 不存在或解析失败 |

诊断前先实际执行全回退量化并检查导出件，不能凭日志猜码。
