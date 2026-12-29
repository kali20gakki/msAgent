# SUMMARY

> **状态子 skill（任务协议）**：本目录定义目标、执行者、交付物与提交格式；辅助技能只提供方法，不改变交付要求。

**本状态做什么**：把七个阶段各自的证据汇总成唯一一份交付件 `adapt_result.json`，原子落盘后作为本次适配的结论交付。不重跑阶段、不改适配器。

| 项 | 内容 |
|---|---|
| 执行者 | agent |
| 辅助技能 | 无 |
| 交付物 | [`templates/adapt_result.json`](templates/adapt_result.json)、[`templates/adapt_evidence.json`](templates/adapt_evidence.json) |
| 提交模板 | [`templates/observation.json`](templates/observation.json) |

**执行者：agent。** 本状态只交事实：七个阶段的结论照抄各自 verify、哈希按文件字节算，不重算判定、不做精度评价。

## 目的

各阶段证据只写自己的 `<stage>_verify.json`，谁都不写 `adapt_result.json`；顶层契约字段与 `stages` 汇总在这里一次写出、原子落盘。这样交付件只有一处写入点，任何读者都不会看到"写到一半"的文件。

## 输入

| # | 输入 | 来源 | 用途 |
|---|------|------|------|
| 1 | `adapt_plan.json` | 适配计划 | 取 `required`/`reused`/五维 `fingerprint` |
| 2 | `base_verify.json` | 适配器外壳结论 | 取 `adapter`（四个字段整体搬）、`adapter_module`/`adapter_class`（写 `conversion`）、`model_path`/`model_type` |
| 3 | `calib_verify.json` | 量化管线结论 | 取 `protocols`（缺失时回落 `base_verify.json` 的 `is_pipeline_interface_v1`） |
| 4 | `unpack_verify.json` / `smooth_verify.json` / `rotate_verify.json` / `ep_verify.json` | 各阶段产物 | 有 `skipped` 即跳过，否则视为 ok |
| 5 | `context.states.<S>` | 引擎投影 | 与 verify 结论比对，不一致即失败 |
| 6 | `context.main_workdir`、`context.round` | `context` | 交付件写到 `<main_workdir>/round_<round>/` |

## 输出

### 交付物 `<main_workdir>/round_<round>/`

| 文件 | 含义 |
|---|---|
| `adapt_evidence.json` | 证据包：七阶段结论、各 verify 的 sha256、五维指纹 |
| `adapt_result.json` | 交付件：顶层契约字段 + 七格 `stages`，`evidence.sha256` 指向证据包 |

`adapt_result.json` 顶层字段（照抄，不要改名、不要嵌套）：

```json
{
  "schema_version": 2,
  "status": "ok",
  "model_path": "...",
  "model_type": "...",
  "adapter": {"key": "qwen3_5", "source": "added", "code_path": "msmodelslim/model/qwen3_5/", "registered": true},
  "protocols": ["ModelInfoInterface", "ModelSlimPipelineInterfaceV1"],
  "conversion": {"kind": "python_adapter", "adapter_module": "...", "adapter_class": "..."},
  "evidence": {"path": "round_1/adapt_evidence.json", "sha256": "..."},
  "fingerprint": {"model_fingerprint": "...", "algorithm": "...", "adapter_version": "...",
                  "interface_version": "...", "calibration_fingerprint": "..."},
  "stages": {"REUSE": "ok", "BASE": "ok", "CALIB": "ok", "UNPACK": "skipped",
             "SMOOTH": "skipped", "ROTATE": "skipped", "EP": "skipped"},
  "updated_at": "..."
}
```

字段来源（照抄，不要改名、不要嵌套）：

| 字段 | 取自 |
|------|------|
| `schema_version` | 固定 `2` |
| `status` | 成功写 `"ok"`；写不出/对不上写 `"failed"` 并带 `state_failure` |
| `model_path`、`model_type` | `base_verify.json`（缺失时退 `context.model_path`/`context.model_type`） |
| `adapter` | `base_verify.adapter` **原样搬**（`key`/`source`/`code_path`/`registered` 四项，不增不减）；`adapter.registered` 非真或 `base_verify.default_fallback` 为真 → 交 `adapter_invalid` |
| `protocols` | 优先 `calib_verify.protocols`；没有就看 `base_verify.is_pipeline_interface_v1`：为真写 `["ModelInfoInterface","ModelSlimPipelineInterfaceV1"]`，为假则留空数组 |
| `conversion` | `{"kind": "python_adapter", "adapter_module": base_verify.adapter_module, "adapter_class": base_verify.adapter_class}`（仅供人读，不进契约校验） |
| `evidence` | `{"path": "round_<round>/adapt_evidence.json", "sha256": <第 2 步文件哈希>}` |
| `fingerprint` | `adapt_plan.json` 的五维原样搬过来（不要重算、不要加维度） |
| `stages` | 第 2 步证据包里的七格 `status` 摊平（`{"REUSE":"ok", ...}`） |
| `updated_at` | UTC ISO8601 |

- 不要写 `adapter_kind`：它与 `conversion.kind` 重复，也不进契约校验；旧产物里出现过，新产物不再带。

### observation

| 字段 | 取值 |
|---|---|
| `status` | `ok` / `failed`（本状态没有跳过边） |
| `round` | 本轮轮次，与 `context.round` 一致 |
| `adapt_result_path` / `adapt_evidence_path` | 相对 `main_workdir` 的交付件与证据包路径 |
| `adapt_result_sha256` | 交付件文件字节的 sha256 |
| `adapter` / `protocols` / `stages` | 与交付件同名字段同值 |
| `evidence[]` | **只能**用 `{workdir}` 内的文件；`ok` 至少带 `adapt_plan.json` |
| `state_failure` | 仅 `failed` 时写，取值见「失败码」 |

## 执行步骤

本状态没有脚本，按下面四步手工产出交付件（口径都写在本文档里，**不要自由发挥字段**）。

### 第 1 步：定位目录

- run 目录：`<runs-dir>/<run id>`，里面有 `state.json`；
- workdir：`<run 目录>/work`，七个 verify 与 `adapt_plan.json` 都在这里；
- 交付目录：`<main_workdir>/round_<round>/`（在 workdir 之外，交付件与证据包写在这里）。
  这两个值从 `state.json` 的 `context` 取；取不到就交 `adapt_context_missing`，不要自己猜路径。

### 第 2 步：先写证据包 `adapt_evidence.json`

```json
{
  "schema_version": 2,
  "stages": {
    "REUSE":  {"status": "ok",      "adapt_plan":      {"path": "adapt_plan.json",    "sha256": "..."}},
    "BASE":   {"status": "ok",      "verify":          {"path": "base_verify.json",  "sha256": "..."}},
    "CALIB":  {"status": "ok",      "verify":          {"path": "calib_verify.json", "sha256": "..."}},
    "UNPACK": {"status": "skipped", "verify":          {"path": "unpack_verify.json","sha256": "..."}},
    "SMOOTH": {"status": "skipped", "verify":          {"path": "smooth_verify.json","sha256": "..."}},
    "ROTATE": {"status": "skipped", "verify":          {"path": "rotate_verify.json","sha256": "..."}},
    "EP":     {"status": "skipped", "verify":          {"path": "ep_verify.json",    "sha256": "..."}}
  },
  "adapt_plan_sha256": "...",
  "fingerprint": {"model_fingerprint": "...", "algorithm": "...", "adapter_version": "...",
                  "interface_version": "...", "calibration_fingerprint": "..."}
}
```

- `status` 的取法：该阶段的 `<stage>_verify.json` 里有 `skipped` 字段 → `skipped`，否则 `ok`；
  `adapt_plan.reused` 覆盖的某阶段，该格写 `reused`；
- `sha256` 用文件字节算（`sha256sum` / `hashlib`），**不要**用 JSON 重新序列化后的哈希；
- **本轮没有该阶段 verify 文件时，按 `adapt_plan.json` 与历史交付件继承**，不要判 `adapt_incomplete`：
  - `adapt_plan.reused` 含该阶段 → 证据包写 `reused`；
  - `adapt_plan.skipped` 含该阶段 → 证据包写 `skipped`；
  - 继承格要带来源：`{"status": "reused", "from": {"round": 1, "path": "round_1/adapt_result.json", "sha256": "..."}}`，
    `round` 取命中的历史轮次（`adapt_plan.fingerprint` 与历史 `stages` 都记在 `round_<M>/adapt_result.json` 里），
    路径相对 `main_workdir`；历史条目里该格本来就是 `skipped` 的，继承成 `skipped` 并同样记 `from`；
  - 继承只改 `stages`、不改 `adapt_result.json` 的其余字段来源（`model_path`/`model_type`/`adapter`/`protocols`
    仍从 `base_verify.json`/`calib_verify.json` 取，全命中时从 `round_<M>/adapt_result.json` 的对应字段原样搬）。
- 既没有 verify 文件、`adapt_plan` 也没把它列进 `reused`/`skipped`、历史里也找不到 → 才交 `adapt_incomplete`。

### 第 3 步：再写交付件 `adapt_result.json`

按「输出 → 交付物」的字段来源表逐项填，不增不改。

### 第 4 步：原子落盘再提交

先写 `adapt_evidence.json`、算它的哈希，再写 `adapt_result.json`；两个文件都**先写同目录临时文件再改名**
（`os.replace` / `mv`），保证任何时刻读到的都是完整文件。写不进去交 `adapt_write_failed`。

## 提交

按 [`templates/observation.json`](templates/observation.json) 填一份提交。

| `status` | 必填 | 必不填 |
|---|---|---|
| `ok` | `adapt_result_path`、`adapt_evidence_path`、`adapt_result_sha256`、`evidence[]` | `state_failure` |
| `failed` | `state_failure`、`evidence[]` | — |

提交前对一遍第 4 步的字段表：哈希自己复算，字段与证据包、`<stage>_verify.json` 逐项对齐；对不上按「失败码」处置。

## 状态职责（做什么 / 不做什么）

做什么：

1. **完整性**：七个阶段（REUSE/BASE/CALIB/UNPACK/SMOOTH/ROTATE/EP）都要有结论，缺证据直接失败；
2. **一致性**：`stages.<S>` 与 `context.states.<S>` 的 `status` 必须一致，verify 文件哈希记进证据包；
3. **派生顶层契约字段**：`model_path`/`model_type`/`adapter`/`protocols`/`conversion` 从 `base_verify.json`、`calib_verify.json` 取；
4. **原子写交付件**：先证据、后结果，`evidence.sha256` 回填；
5. **失败收口**：写不出/对不上时交 `status=failed` + `state_failure`。

不做什么：不重算 skip 理由、不重跑阶段、不改适配器源码、不判断"是否支持量化"、不做精度评价、不产评审包。

## 失败码

| 码 | 什么时候写 |
|---|---|
| `adapt_context_missing` | context 缺 `main_workdir`/`round`，或读不到 `state.json` |
| `adapt_incomplete` | 某阶段缺 `<stage>_verify.json`（且不在 `adapt_plan.reused` 里），七格凑不齐 |
| `adapt_evidence_mismatch` | verify 结论与 context 投影对不上，或 `calib_verify.json` 没记 `protocols` 且 `base_verify.json` 没证明接口实现 |
| `adapter_invalid` | `base_verify.json` 显示 `adapter.registered` 非真，或落到 `default` 兜底 |
| `adapt_write_failed` | 交付件写不进去（磁盘/权限） |

不写就当作成功。

## 提交前自检

- `status=ok` 时 `adapt_result.json` 必须已存在、且它自己的 `status` 也是 `ok`；
- `stages` 七格齐全，取值只能是 `ok` / `skipped` / `reused`；
- `model_path`、`model_type`、`adapter` 非空，`adapter.source` 只能是 `builtin` 或 `added`；
- `evidence[]` 里每个文件都真实存在，`sha256` 与文件内容相符。
