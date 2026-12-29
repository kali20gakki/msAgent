# Fingerprint Contract

本文档只定义适配缓存（`adapt_result.json`）的**五维指纹、缓存键策略与计算要点**。产物本身的字段与格式见对应状态的 `states/<STATE>/SKILL.md` 与 `tests/fixtures/`，本文不再重复。
所有 fingerprint 字段都是确定性哈希——相同输入必须产生相同输出，不依赖机器、路径或时间。

## 1. 五维定义

| # | 维度 | 计算来源 | 输出类型 |
|---|------|----------|----------|
| 1 | `model_fingerprint` | 模型 config.json 原始文件内容 | sha256 hex |
| 2 | `algorithm` | practice 配置的 `spec.process[*].type` 按序连接 | 字符串 |
| 3 | `adapter_version` | 适配器三件套源码 | sha256 hex |
| 4 | `interface_version` | msmodelslim pip 包版本 | 字符串 |
| 5 | `calibration_fingerprint` | 校准数据内容 | sha256 hex 或 `'data_free'` |

### 1.1 model_fingerprint

对模型目录的 `config.json` **原始文件内容**取 sha256：

```python
sha256(Path(config_json_path).read_bytes()).hexdigest()
```

**计算规则**：
- 直接读取 config.json 文件的原始字节，取 sha256 hexdigest
- 不解析、不过滤、不重排 JSON——文件内容不变则指纹不变

**不变量**：config.json 文件字节不变则 model_fingerprint 不变。文件被重新保存（即使语义相同但字节不同）会产生新指纹。

### 1.2 algorithm

取 practice 配置（子 run context 的 `practice_path` 指向主流程 `round_<N>/quant_config.yaml`）里 `spec.process[*].type`，
按出现顺序用 `+` 连接，例如 `linear_quant`、`flex_smooth_quant+quarot+linear_quant`。
stage 家族（smooth / rotate）只用于判 skip，不再参与 `algorithm` 取值，
避免"同一份配置对不同 stage 给出不同的算法名"这种歧义。

**不变量**：同一份 practice 配置产出的 `algorithm` 字符串相同。

**已知限制**：`algorithm` 只看 process 的算法名，不看量化配置的其余内容
（`include`/`exclude`/`qconfig`）。同一 stage 用同一算法、只改 `exclude` 的两份
practice.yaml 会得到同一个 `algorithm`，五维指纹相同。量化配置的区分目前由
`quant_config_sha256` 承担（它在 run 的 context 里，`stages.<S>` 的缓存命中不查它）。
因此调优轮次之间不要仅靠 `exclude` 变化去期待 REUSE 自动失效——REUSE 复用判断
仍以指纹为准，阶段内的具体配置由调用方随 `adapt_plan.json` 一起显式给出。

### 1.3 adapter_version

对适配器三件套源码文件取 sha256：

```
<adapter_package>/__init__.py
<adapter_package>/loader.py
<adapter_package>/model_adapter.py
```

**计算规则**：
- 拼接三个文件的内容（按上述顺序），用 `\n` 分隔
- `sha256(content.encode('utf-8')).hexdigest()`
- 如果文件不存在，该文件内容视为空字符串

**不变量**：源码不变则 adapter_version 不变。仅注释修改也改变哈希（刻意为之，确保语义安全）。

### 1.4 interface_version

```bash
pip show msmodelslim | grep Version | awk '{print $2}'
```

取 msmodelslim 包的 pip 版本字符串。

**不变量**：同一环境同一包版本恒定。

### 1.5 calibration_fingerprint

两种模式，由 practice.yaml 的 `calib.mode` 决定：

#### data_free 模式

固定字符串 `'data_free'`（不哈希）。

#### full 模式

计算校准数据集内容的 sha256：

| 数据来源 | 计算方式 |
|----------|----------|
| 本地文件 | `sha256(file_bytes)` |
| 本地目录 | 遍历目录内所有文件，按路径排序，逐文件 sha256 → 拼接 → 再 sha256 |
| HF ref | `sha256(ref_string.encode('utf-8'))` — 对引用字符串本身取哈希 |

**不变量**：数据内容不变则 calibration_fingerprint 不变。路径变化不影响。

## 2. 缓存键策略

不同 stage 使用不同维度的子集作为缓存键：

| Stage | 缓存键维度 | 理由 |
|-------|------------|------|
| BASE | model + adapter + interface | 基础适配不依赖算法或校准数据 |
| CALIB | model + adapter + interface | 校准验证结构层面，不含算法特定 |
| UNPACK | model + adapter + interface | 权重拆包与算法、校准数据无关 |
| SMOOTH | model + algorithm + adapter + interface + calibration | 算法特定 + 校准数据敏感 |
| ROTATE | model + algorithm + adapter + interface + calibration | 同上 |
| EP | model + algorithm + adapter + interface + calibration | 同上 |

**BASE/CALIB/UNPACK 为 3 维键**：基础适配和校准验证关注的是"适配器能否正确加载和前向"，与具体算法无关。

**SMOOTH/ROTATE/EP 为 5 维键**：这些 stage 的算法适配依赖具体算法类型和校准数据。

## 3. 指纹计算实现要点

指纹计算按 §1 的定义在 REUSE 状态内完成（当前没有独立脚本），需满足：

1. **纯函数**：给定输入路径/内容，输出确定，无副作用
2. **不依赖网络**：model_fingerprint 只读 config.json 文件；adapter_version 只读源码文件；interface_version 只读 pip 元数据
3. **不依赖权重**：model_fingerprint 只取 config.json 文件内容，不读权重文件
4. **原始字节哈希**：model_fingerprint 直接对 config.json 文件字节取 sha256，不做 JSON 解析或字段过滤
5. **缺失字段容错**：config.json 文件本身存在即可；字段缺失不影响（直接对文件取哈希）
