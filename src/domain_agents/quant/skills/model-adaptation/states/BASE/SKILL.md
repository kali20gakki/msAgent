# BASE

> **状态子 skill（任务协议）**：本目录定义目标、执行者、交付物与提交格式；辅助技能只提供方法，不改变交付要求。

**本状态做什么**：为 `model_type` 补上适配器的注册外壳，让框架能识别并实例化它。不加载模型、不做前向计算、不实现量化管线接口（管线接口在下游补）。

| 项 | 内容 |
|---|---|
| 执行者 | agent |
| 辅助技能 | 无（方法与模板在 [`../../references/base/`](../../references/base/)） |
| 交付物 | [`templates/base_verify.json`](templates/base_verify.json) |
| 提交模板 | [`templates/observation.json`](templates/observation.json) |

**执行者：agent。** 本状态只交事实：适配器能不能创建、注册有没有生效，都以 `factory.create()` 的实际结果为准，不预判下游能否复用。

## 输入

| 事实 | 来源 | 用来做什么 |
|---|---|---|
| `model_type` | `context` | 注册键，也是 `get_model_type` 的返回值 |
| `model_path` | `context` | 读 `config.json` 的 `architectures` 判 family（LLM / VLM） |
| `practice_path` | `context` | 本状态不读，按 context 原样透传给下游 |
| 模型仓根 | `{main_workdir}/msmodelslim` | 放适配器源码、改 `config.ini` 的两处注册 |

## 输出

### 交付物 `{workdir}/base_verify.json`

| 字段 | 含义 |
|---|---|
| `model_type` / `model_path` | 本次适配的目标，原样回填 |
| `registered` | 已写进 `config.ini` 的 `[ModelAdapter]` 与 `[ModelAdapterEntryPoints]` |
| `default_fallback` | `factory.create()` 返回的是 `default` 兜底壳；`true` 表示适配没生效 |
| `adapter.key` | `config.ini` 里 `[ModelAdapter]` 的键 |
| `adapter.source` | `builtin`（框架已带，本次只补注册）或 `added`（本次新增） |
| `adapter.code_path` | 适配代码目录，相对模型仓根 `{main_workdir}/msmodelslim`，如 `msmodelslim/model/<名字>/` |
| `adapter.registered` | 与顶层 `registered` 同值 |
| `adapter_module` / `adapter_class` | 供下游写交付件用，判定不读 |
| `is_pipeline_interface_v1` | 是否已实现 `ModelSlimPipelineInterfaceV1`；本阶段一般为 `false` |

`adapter` 四项是接缝：下游交付件原样搬这四项，用 `adapter.code_path` 能定位到适配代码、用 `adapter.registered` 能判断注册是否生效。所以四项必须在本阶段按真实值落盘，不能留空。

### observation

| 字段 | 取值 |
|---|---|
| `status` | `ok` / `failed`（本状态没有跳过边） |
| `evidence[]` | `ok` 带 `base_verify.json`、适配器源码、`config.ini`；`failed` 至少带 `base_verify.json` |
| `state_failure` | 仅 `failed` 时写，取值见「失败码」 |

## 执行步骤

1. 读 `<model_path>/config.json` 的 `model_type` 与 `architectures`，判 family（LLM / VLM）
2. 按 family 选模板建 adapter 类 → [implementation-guide.md](../../references/base/implementation-guide.md)
3. 实现模型信息接口（`get_model_type` / `get_model_pedigree`）→ [interface-checklist.md](../../references/base/interface-checklist.md) 的 BASE 阶段检查项
4. 注册到 `config.ini` 的 `[ModelAdapter]` 与 `[ModelAdapterEntryPoints]` → [registration-guide.md](../../references/base/registration-guide.md)
5. 安装 entry_point：工作期 `python -m pip install -e .`（改代码即生效），交付/重建 entry point 用 `bash install.sh` → [registration-guide.md](../../references/base/registration-guide.md)
6. **实际执行** `PluginModelFactory().create(model_type, model_path)`，确认返回专属 adapter 而不是 `default` 兜底
7. 按「输出」写 `base_verify.json`，`adapter` 四项按实际注册结果填

## 提交

按 [`templates/observation.json`](templates/observation.json) 填一份提交。

| `status` | 必填 | 必不填 |
|---|---|---|
| `ok` | `evidence[]`：`base_verify.json`、适配器源码、`config.ini` | `state_failure`、`skip_reason` |
| `failed` | `state_failure`、`evidence[]` | `skip_reason` |

## 失败码

| 码 | 什么时候写 |
|---|---|
| `register_missing` | `factory.create()` 抛 `UnsupportedError`，消息含 `No adapter found`（没有 DEFAULT 兜底） |
| `class_import_failed` | 导入 adapter 模块时抛 `ImportError` / `ModuleNotFoundError` |
| `model_type_mismatch` | `factory.create()` 返回兜底壳，或 `adapter.model_type` 与 `config.json` 的 `architectures[0]` 不一致 |
| `config_invalid` | `config.ini` 解析失败，或缺 `[ModelAdapter]` / `[ModelAdapterEntryPoints]` / `[ModelAdapterDependencies]` 三段之一 |

诊断前先实际跑一次 `factory.create()` 并捕获异常，不能凭 `config.ini` 的样子猜码。
