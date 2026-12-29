# REUSE

> **状态子 skill（任务协议）**：本目录定义目标、执行者、交付物与提交格式；辅助技能只提供方法，不改变交付要求。

**本状态做什么**：用五维指纹查历史适配缓存，为每个 stage 定「跑 / 复用 / 跳过」，产出唯一的决策表。

| 项 | 内容 |
|---|---|
| 执行者 | agent |
| 辅助技能 | 无（五维口径与计算细节见 [`../../references/fingerprint-contract.md`](../../references/fingerprint-contract.md)） |
| 交付物 | [`templates/adapt_plan.json`](templates/adapt_plan.json) |
| 提交模板 | [`templates/observation.json`](templates/observation.json) |

**执行者：agent。** 本状态只交事实：指纹按文件字节算、缓存有没有命中按历史条目实际比对，不预估下游能不能跑。

## 目的

用五维指纹查历史 `adapt_result.json`：已经适配过且通过的 stage 直接复用，不必重跑。

历史缓存是每轮收口时写出的 `adapt_result.json`，落在 `{main_workdir}/round_<M>/` 下。本状态**只读**这份缓存，不写它；本状态的产物只有 `adapt_plan.json`。

## 输入

| # | 输入 | 来源 | 用途 |
|---|------|------|------|
| 1 | `practice_path` | `context`（指向本轮的 `round_<N>/quant_config.yaml`） | 读 `apiversion`、`spec.process[*].type`、`spec.dataset` |
| 2 | `model_path` | `context` | 读 `config.json` 算 `model_fingerprint` 与 MoE 判据；扫 safetensors header 判 3D expert |
| 3 | `device_type` / `device_indices` | `context`（后者可选） | 判 EP 的 `single_card`（没给 `device_indices` 或只有一张卡都算单卡） |
| 4 | 历史 `adapt_result.json` | `{main_workdir}/round_<M>/adapt_result.json`（M 为早于本轮的轮次；可能一个都没有） | 缓存查找源；没有即首轮、无缓存 |
| 5 | `main_workdir` / `round` | `context` | 定位上述缓存路径 |

不读结构分析文件：模型结构信息一律从 `<model_path>/config.json` 直接读。

### 输入字段约定

**practice 配置**（`practice_path` 指向的文件，关键字段）：

```yaml
apiversion: multimodal_vlm_modelslim_v1   # 含 modelslim_convert 时 CALIB 可跳过
spec:
  process:
    - type: flex_smooth_quant             # 参与 algorithm 拼接，也是 SMOOTH 的 skip 判据
    - type: quarot                        # ROTATE 的 skip 判据
    - type: linear_quant
  dataset: /data/calib/                   # 为空/null → calibration_fingerprint = "data_free"
```

**历史 `adapt_result.json`**（每轮收口写出，关键字段）：

```json
{
  "status": "ok",
  "model_path": "/data/Qwen3.5-0.8B",
  "model_type": "Qwen3.5-0.8B",
  "conversion": {"kind": "python_adapter", "adapter_module": "msmodelslim.model.qwen3_5.model_adapter"},
  "fingerprint": {
    "model_fingerprint": "<sha256>",
    "algorithm": "linear_quant",
    "adapter_version": "<sha256>",
    "interface_version": "26.1.0",
    "calibration_fingerprint": "data_free"
  },
  "stages": {"REUSE": "ok", "BASE": "ok", "CALIB": "ok", "UNPACK": "skipped",
             "SMOOTH": "skipped", "ROTATE": "skipped", "EP": "skipped"}
}
```

没有 `fingerprint` 的旧条目（早期手写产物）不参与缓存命中，按“无历史”处理。

## 输出

### 交付物 `{workdir}/adapt_plan.json`

| 字段 | 含义 |
|---|---|
| `fingerprint` | 五维指纹，按「执行步骤 1」算 |
| `stages` | 六个 stage 各一条 `{"action", "reason"}`；`action` 只有 `run` / `reuse` / `skip` |
| `reused` / `required` / `skipped` | 三个汇总数组，分别等于 `action` 为 `reuse` / `run` / `skip` 的 stage，三者在六个 stage 上互不重叠、合起来不缺格 |

### observation

| 字段 | 取值 |
|---|---|
| `status` | `ok`（本状态没有失败边） |
| `adapt_plan_path` | 相对 `{workdir}` 的 `adapt_plan.json` |
| `evidence[]` | 只有 `adapt_plan.json`，每项必须同时带 `path` 与 `sha256` |

## 执行步骤

### 1. 计算五维指纹

| 维度 | 计算方式 |
|------|----------|
| `model_fingerprint` | `sha256(<model_path>/config.json 原始文件字节)` |
| `algorithm` | `<practice_path>` 中 `spec.process[*].type` 按出现顺序用 `+` 连接（如 `linear_quant`、`flex_smooth_quant+quarot+linear_quant`） |
| `adapter_version` | 适配器源码三件套 `sha256("\n".join(__init__.py, loader.py, model_adapter.py))`；目录取法见下 |
| `interface_version` | `python3 -c "from importlib.metadata import version; print(version('msmodelslim'))"`（取安装包版本，如 `26.1.0`；`msmodelslim` 模块本身没有 `__version__`） |
| `calibration_fingerprint` | `spec.dataset` 为空/`null` → `"data_free"`；否则数据目录内文件按路径排序逐个 sha256、拼接后再 sha256 |

`adapter_version` 的源码目录按以下顺序确定：

1. 历史 `adapt_result.json` 的 `conversion.adapter_module`（已适配过就沿用同一份适配器源码）；
2. 模型已在 msmodelslim 注册时，用 `PluginModelFactory().create(model_type, model_path)` 拿到实例，
   取 `type(adapter).__module__` 对应的包目录（`default` 兜底不算注册）；
3. 两条都拿不到（首次适配、模型未注册）→ `"none"`。

取值细节见 [fingerprint-contract.md §1](../../references/fingerprint-contract.md#1-五维定义)。

```bash
# model_fingerprint
python3 -c "import hashlib,sys,pathlib;print(hashlib.sha256((pathlib.Path(sys.argv[1])/'config.json').read_bytes()).hexdigest())" "<model_path>"
```

### 2. 逐 stage 定 run / reuse / skip

每个 stage 独立判定，顺序：先看 skip 判据（与缓存无关），再看缓存命中，都不满足就是 `run`。

| Stage | skip 判据（可执行） | 命中缓存所需的指纹维度 |
|-------|--------------------|------------------------|
| BASE | —（无跳过条件） | model + adapter + interface |
| CALIB | `apiversion` 含 `modelslim_convert` → `apiversion_modelslim_convert` | model + adapter + interface |
| UNPACK | 权重里没有 3D expert 张量 → `no_3d_tensor` | model + adapter + interface |
| SMOOTH | `spec.process[*].type` 与 smooth 家族（`smooth_quant`/`flex_smooth_quant`/`flex_awq_ssz`/`iter_smooth`/`oasq`/`kv_smooth`）无交集 → `no_smooth` | 五维 |
| ROTATE | `spec.process[*].type` 与 rotate 家族（`quarot`/`adapt_rotation`/`online_quarot`）无交集 → `no_rotate` | 五维 |
| EP | 非 MoE → `non_moe`；或单卡（没给 `device_indices`，或其中只有一个索引）→ `single_card` | 五维 |

**reuse 判据**：历史条目里存在一条 `status == "ok"`、`stages.<S>.status ∈ {"ok","reused"}`、且该 stage 所需维度与本次指纹逐字相等的记录 → `reuse`。多条命中取轮次最大的一条。

**3D expert 扫描**（只看 safetensors header，不加载权重）：

```python
import json, struct, pathlib
def has_expert_3d(model_dir):
    for f in sorted(pathlib.Path(model_dir).glob("*.safetensors")):
        with open(f, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            header = json.loads(fh.read(n))
        for k, v in header.items():
            if k == "__metadata__":
                continue
            if len(v.get("shape") or []) >= 3 and ".experts." in k and k.endswith(("gate_up_proj", "down_proj")):
                return True
    return False
```

非 3D 的张量（视觉 `conv1d`、`patch_embed`）不算 expert，不要据此判成需要拆包。

**MoE 判定**：`config.json` 顶层或 `text_config` 里出现 `num_experts` / `num_local_experts` / `num_experts_per_tok` 任一即为 MoE。

### 3. 产出 `adapt_plan.json`

写在 `{workdir}` 下。**六个 stage 一格不少**，三个数组与 `stages` 必须互相对应。

```json
{
  "fingerprint": {
    "model_fingerprint": "<sha256>",
    "algorithm": "linear_quant",
    "adapter_version": "<sha256>",
    "interface_version": "26.1.0",
    "calibration_fingerprint": "data_free"
  },
  "stages": {
    "BASE":   {"action": "reuse", "reason": "cache_hit:model+adapter+interface"},
    "CALIB":  {"action": "reuse", "reason": "cache_hit:model+adapter+interface"},
    "UNPACK": {"action": "skip",  "reason": "no_3d_tensor"},
    "SMOOTH": {"action": "skip",  "reason": "no_smooth"},
    "ROTATE": {"action": "skip",  "reason": "no_rotate"},
    "EP":     {"action": "skip",  "reason": "non_moe"}
  },
  "reused": [],
  "required": [],
  "skipped": ["UNPACK", "SMOOTH", "ROTATE", "EP"]
}
```

`action` 取值只有三种：`run`（要执行）/ `reuse`（命中缓存）/ `skip`（本配置不需要）。

`reason` 用固定取值，便于审计：

| 场景 | `reason` |
|------|----------|
| 命中缓存 | `cache_hit:<维度组合>` |
| 无历史 / 无缓存键 | `no_cache` |
| 有历史但指纹不匹配 | `cache_miss` |
| CALIB 跳过 | `apiversion_modelslim_convert` |
| UNPACK 跳过 | `no_3d_tensor` |
| SMOOTH 跳过 | `no_smooth` |
| ROTATE 跳过 | `no_rotate` |
| EP 跳过 | `non_moe` / `single_card` |

数组口径：`required` = `action=="run"` 的 stage，`reused` = `action=="reuse"`，`skipped` = `action=="skip"`，`run ∪ reuse ∪ skip` 覆盖全部六个 stage 且互不重叠。

## 提交

按 [`templates/observation.json`](templates/observation.json) 填一份提交。

| `status` | 必填 | 必不填 |
|---|---|---|
| `ok` | `adapt_plan_path`、`evidence[]`（每项带 `path` 与 `sha256`） | `state_failure`、`skip_reason` |

- `adapt_plan_path` 相对 `{workdir}`。
- `evidence` 缺 `sha256` 会被拒收。
- 提交前自检：六个 stage 齐全、`action` 合法、三个数组与 `stages` 一致。
