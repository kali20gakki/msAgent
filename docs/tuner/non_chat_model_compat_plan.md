# msagent 兼容非 chat 模型调优的适配方案

> 日期：2026-12-21  
> 范围：只解决“新增的兼容性判断、配置校验不得成为 tuner 新中断点”这一目标。  
> 边界：不改变现有模型加载、服务健康、AISBench 证据、数据集缺失等硬门，也不在本方案中引入 `best_effort` 降级模式。

## 0. 结论

可以做到：

- **兼容性探测失败时不中断 tuner**：探测结果只用于选择 `chat` / `completion` 模式，不用于拒绝执行。
- **新配置字段全部可选**：旧 `e2e_config.yaml`、旧 top_input、旧 run 仍然合法。
- **无效或不兼容的组合自动归一化**：记录 warning/limitation，选择可用组合，不新增 `raise`。
- **非 chat 模型走一等公民路径**：`gpqa_gen_0_shot_str` + `VLLMCustomAPI`，请求 `/v1/completions`。
- **性能路径不需要改**：baseline、kernel、hyperparam、post-run、FINAL_BENCH 的整网性能已经使用 AISBench perf + `VLLMCustomAPI`。

本方案不保证、也不改变以下现有硬门的语义：模型加载失败、服务起不来、端口/资源不可用、数据集不存在、AISBench 原生证据缺失或未验证、已有任务冻结件不一致。这些不是本次新增的兼容性校验。

## 1. 现役机制和缺口

### 1.1 主流程

`run.py tuner` 的主流程是：

```text
PRELUDE/BASELINE
  → baseline.aisbench_perf
  → baseline.aisbench_gpqa
  → 域链 quant / kernel / hyperparam
  → FINAL_BENCH（final.compose → 再跑 perf + gpqa）
  → CLOSE
```

主基线和 FINAL_BENCH 共用 [handlers.py](../../src/tuner/phases/handlers.py) 的 `_run_baseline_eval()`：

- `baseline.aisbench_perf`：AISBench perf，synthetic 数据集；
- `baseline.aisbench_gpqa`：AISBench accuracy，GPQA-Diamond 全量；
- `report.baseline_summary`：把两个读数组装成 baseline。

### 1.2 AISBench 配置生成层

主基线由 [aisbench_baseline.py](../../src/tuner/executors/aisbench_baseline.py) 构造 top_input，并通过 AISBench subagent 执行。

当前精度 top_input 在 [aisbench_baseline.py:390](../../src/tuner/executors/aisbench_baseline.py#L390) 硬编码：

```python
"task": "gpqa_gen_0_shot_cot_chat_prompt"
```

AISBench CLI 的配置生成器 [aisbench_cli.py](../../src/domain_agents/aisbench/ascend_llm_cli/src/deploy_eval_v2/aisbench_cli.py) 又固定：

- `write_accuracy_config()`：生成 `VLLMCustomAPIChat`，请求 `/v1/chat/completions`；
- `write_perf_config()`：生成 `VLLMCustomAPI`，请求 `/v1/completions`。

因此当前的缺口不是“没有字符串 prompt task”，而是：

1. 精度配置生成器不读取模型的 API 模式，永远使用 Chat 包装器；
2. `gpqa_gen_0_shot_str` 虽然能改 prompt/判分，但仍是 `VLLMCustomAPIChat`；
3. 主基线精度 task 硬编码为 chat prompt；
4. 没有 chat_template 的 base tokenizer 在 `/v1/chat/completions` 上无法渲染对话模板。

### 1.3 各阶段当前测量工具

| 阶段 | 性能 | 精度 |
|---|---|---|
| BASELINE | AISBench perf，`VLLMCustomAPI` | AISBench GPQA chat task，`VLLMCustomAPIChat` |
| QUANT | 不测性能 | AISBench `deploy_and_eval/acc`；默认 `gpqa_gen_0_shot_str`，但仍用 `VLLMCustomAPIChat` |
| KERNEL | 算子级用 Kernel 自身 harness；整网性能用 AISBench perf | 算子级用 Kernel 自身 harness；`kernel/aisbench.py` 没有整网 accuracy |
| HYPERPARAM/OptiX | OptiX trial 直接调用 AISBench perf，`VLLMCustomAPI` | 搜索环不测精度；可选 post-run accuracy，默认关闭 |
| POST-RUN | AISBench `deploy_only` + `eval_only/perf` | AISBench `eval_only/acc`，复用 baseline 的精度入口 |
| FINAL_BENCH | 与 BASELINE 相同 | 与 BASELINE 相同 |

结论：

- 性能路径已经是 completions，不需要为 base 模型增加新的测量实现；
- 精度路径分布在 BASELINE、FINAL_BENCH、POST-RUN、QUANT，需要统一接通 completion 模式；
- Kernel 的算子级精度与 AISBench 无关，不能和整网 GPQA 混为一种口径；
- Quant 默认 task 与主基线 task 不同，二者精度数字不可直接横向比较，应在元数据里明确记录。

### 1.4 现有硬门与新增校验的关系

以下位置当前会以异常或任务失败方式结束流程：

- top_input / plan / bindings 的 schema、语义校验；
- AISBench 配置生成和预检；
- 服务启动、健康检查、端口、资源；
- AISBench 原生结果证据校验；
- 冻结 top_input 的 resume 对账；
- setup 的配置校验。

本方案新增的所有兼容性判断都必须避开这些位置的“新增必填/新增拒绝”语义：它们只能产生 warning、limitation、默认值或可执行的回退组合。

## 2. 设计原则

1. **能力探测是观察，不是门禁。**
   - 读取 tokenizer/模型配置，得到 `chat_template` 是否存在；
   - 读取失败、字段缺失、路径不可读都返回 `unknown`；
   - 不抛异常，不让 PREFLIGHT/BASELINE 新增失败分支。

2. **新模式是可选配置，不是必填输入。**
   - 旧配置没有新字段时保持旧行为；
   - 旧 top_input、旧 plan/bindings 仍然通过 schema；
   - 旧 run 的冻结件不重新计算。

3. **无效组合自动归一化，不拒绝执行。**
   - 例如 `api_mode=completion` 配了 chat prompt task 时，自动改成兼容的字符串 prompt task 并记 warning；
   - 不新增“组合不匹配直接失败”的校验。

4. **所有调用方消费同一个有效配置。**
   - 先由统一逻辑确定 effective `api_mode` + effective `task`；
   - 再冻结进 `resolved` / top_input / goal；
   - 避免 baseline、quant、AISBench CLI 各自判断导致漂移。

5. **completion 是一等公民路径。**
   - `VLLMCustomAPI` 不是 perf 专用；
   - 精度任务中字符串 prompt 的 task 应能使用 `VLLMCustomAPI`。

6. **不改变现有硬门，不引入 best_effort。**
   - 本方案不处理“证据失败也继续”的需求；
   - 现有证据/服务/数据硬门继续按原语义工作。

## 3. 统一模型能力画像

### 3.1 画像字段

建议新增一个只读画像，并允许以可选字段形式放入 `resolved`（或独立落一份 baseline 侧快照）：

```json
{
  "schema_version": 1,
  "model_path": "/models/GLM-4-9B-HF",
  "chat_template_available": false,
  "accuracy_api_mode": "completion",
  "accuracy_task": "gpqa_gen_0_shot_str",
  "source": "auto",
  "warnings": []
}
```

字段含义：

- `chat_template_available`：`true` / `false` / `null`（未知）；
- `accuracy_api_mode`：最终生效模式，只有 `chat` / `completion`；配置层的 `auto` 在解析阶段展开，探测无法判断时回退到 `chat` 并记 warning，不把 `unknown` 写进最终配置；
- `accuracy_task`：effective task 名；
- `source`：`explicit` / `auto` / `legacy`；
- `warnings`：兼容性探测或归一化产生的非致命提示。

### 3.2 探测方式和非致命语义

探测只读取：

- 目标 tokenizer 目录下的 `tokenizer_config.json`；
- 是否存在 `chat_template.jinja` / `chat_template.json`；
- 不加载权重，不执行 `trust_remote_code`，不下载模型。

建议用公共只读函数实现，供 setup、config resolver、AISBench CLI 复用。规则：

```text
明确有 chat_template  → 建议 chat
明确没有 chat_template → 建议 completion
读取失败或无法判断    → unknown，沿用旧行为 chat，记 warning
```

探测函数不得抛出影响 tuner 主流程的异常；内部捕获 `OSError`、`JSONDecodeError`、字段类型错误等。

注意：`chat_template` 存在只说明技术上有对话模板，不代表模型经过指令微调。base 模型如果自带 chat_template、但用户仍希望走 completion，应允许显式覆盖：

```yaml
aisbench:
  accuracy_api_mode: completion
  accuracy_task: gpqa_gen_0_shot_str
```

### 3.3 配置解析优先级

建议支持两个可选配置：

```yaml
aisbench:
  accuracy_api_mode: auto      # auto | chat | completion；默认 auto
  accuracy_task: auto          # auto 或具体 task 名
```

这里的 `auto` **不是运行时“先试 chat，失败再重试 completion”**。它是在冻结配置前，根据 tokenizer 能力做一次预选择；选中后本 run 固定使用该模式，结果里带有效模式，便于审计。

解析规则：

1. 显式 `accuracy_api_mode` + 显式 `accuracy_task`；
2. 显式 mode + `task=auto`：按 mode 选默认 task；
3. `mode=auto` + 显式 task：显式 task 保留；mode 仍按 tokenizer 能力探测决定（探测未知时按旧 `chat`），只有能力为 completion 且 task 不兼容时才归一化 task；
4. 两者都是 `auto`：按能力探测决定；
5. 组合不兼容：自动归一化到兼容组合并记 warning，不报错。

默认 task 建议：

- `chat` → `gpqa_gen_0_shot_cot_chat_prompt`
- `completion` → `gpqa_gen_0_shot_str`

归一化示例：

```text
completion + gpqa_gen_0_shot_cot_chat_prompt
  → completion + gpqa_gen_0_shot_str
  warning: requested chat prompt task is incompatible with completion mode
```

```text
unknown + 任意 task
  → 保留显式 task，mode 按旧行为 chat
  warning: model capability probe unavailable
```

### 3.4 兼容旧配置和旧 run

- 旧配置没有 `accuracy_api_mode` / `accuracy_task`：可以按默认 `auto` 处理；
- 旧 run 已有冻结 `top_input.json`：resume 时直接复用冻结件，不重新做能力探测、不改变原 task/mode；
- 新逻辑只在生成新 top_input / 新 run 的冻结阶段生效；
- 不新增必填字段，因此旧 top_input 仍应通过 schema。

### 3.5 `accuracy_api_mode` 的三种配置值

`accuracy_api_mode` 是精度评测调用模型服务时使用的接口模式。它最容易和“prompt 模板是什么”混淆，实际区别如下：

| 值 | 含义 | 请求接口 | 适用场景 |
|---|---|---|---|
| `auto` | 根据 tokenizer 能力自动预选择；无法判断时按旧行为 `chat` 并记 warning | 由最终 effective 模式决定 | 默认值；不确定模型类型时使用 |
| `chat` | 使用对话接口：消息按角色（user/assistant）发送，由服务端按 tokenizer 的 `chat_template` 渲染成对话格式 | `/v1/chat/completions` | 有 `chat_template` 的 chat/instruct 模型；保持现有行为 |
| `completion` | 使用补全接口：直接发送原始文本 prompt，不使用对话角色和 chat_template | `/v1/completions` | 没有 `chat_template` 的 base 模型，或非对话微调模型 |

说明：

- **`auto`**：不是运行时重试策略；只在配置冻结前探测一次。它不能判断模型是否经过指令微调，只能判断 tokenizer 是否有 chat_template。
- **`chat`**：当前精度路径的默认模式。它要求模型服务能按 chat_template 渲染消息；没有 chat_template 的 base 模型会在这里失败。
- **`completion`**：用于没有 `chat_template` 的模型。它要求使用字符串 prompt 的 task（例如 `gpqa_gen_0_shot_str`），不要把 chat prompt task 直接配在 completion 下；本方案会自动归一化并记录 warning。
- **`unknown` 不是 e2e_config 的配置值**，只是能力探测内部结果；最终 effective 配置只有 `chat` / `completion`。

**`completion` 只适合没有 `chat_template`、非对话微调的模型，不是通用推荐值。**

- 一般 chat/instruct 模型应继续使用 `chat`，不要为了“看起来简单”改成 `completion`；
- base 模型即使 tokenizer 恰好带了 chat_template，也不代表它经过指令微调；如果明确要走 completion，应显式写 `accuracy_api_mode: completion`；
- `completion` 与 `chat` 的 prompt、采样默认值、判分方式可能不同，两者的 accuracy 不可直接横向比较；
- 无论选哪种模式，性能测试仍使用 AISBench perf 的 completions 协议，不受该字段影响。

## 4. AISBench CLI 的适配

### 4.1 精度配置生成分支

修改 `write_accuracy_config()`：

- `api_mode == "chat"`：保持现状，使用 `VLLMCustomAPIChat`；
- `api_mode == "completion"`：
  - import `VLLMCustomAPI`；
  - 生成 `models = [dict(type=VLLMCustomAPI, ...)]`；
  - 使用字符串 prompt 模板；
  - 请求 `/v1/completions`；
  - 不生成 `messages` 字段；
- `api_mode` 缺失或为 `auto`：
  - 优先使用有效画像/任务定义；
  - 若仍无法确定，采用旧行为 chat 或任务默认，并记录 warning；
  - 不为了“判断模式失败”新增异常。

### 4.2 输入契约与 schema

- `evaluation.tester.datasets.<id>` 增加可选的 `api_mode` 字段（`chat` / `completion` / `auto`），缺省合法；
- `evaluation.dataset` 保持只能为 `{id, split, scope}`，不能把 task/mode 放到这里；
- `eval-bindings.schema.json`、`deploy-bindings.schema.json` 允许该可选字段；
- 旧输入不带 `api_mode` 仍然合法；
- `accuracy_dataset_for()` 保留并透传 `api_mode`，不再只依赖 task 名。

### 4.3 结果与证据

- `accuracy_evidence` 继续记录 `task`；建议增加 effective `api_mode`，便于审计；
- 结果校验不要新增“task 必须等于 chat task”之类的 fatal 检查；
- 如果 outer 期望 task 与返回 task 不一致，建议先记 warning/limitation，不直接让 tuner 停车；
- 不同 task 的精度数字不可横向比较，报告中应保留 task/mode 元数据。

## 5. 各调用方的适配

### 5.1 BASELINE、FINAL_BENCH、POST-RUN

在 `aisbench_baseline._request()` 中读取有效配置：

```python
accuracy_task = ais.get("accuracy_task", ...)
accuracy_api_mode = ais.get("accuracy_api_mode", ...)
```

写入：

```python
tester["datasets"]["gpqa"] = {
    "type": "aisbench_task",
    "task": accuracy_task,
    "api_mode": accuracy_api_mode,
    "path": str(gpqa),
}
```

同时保持：

```python
evaluation["dataset"] = {
    "id": "gpqa",
    "split": "diamond",
    "scope": "full",
}
```

效果：

- `baseline.aisbench_gpqa` 自动支持 completion；
- FINAL_BENCH 复用 `_request`，自动支持；
- post-run accuracy 调用同一 `_request`，自动支持；
- 不需要在这三处分别维护“非 chat 判断”。

要求：

- 不新增 task/mode 相关的 `raise`；
- 已有服务、证据、数据集、冻结件校验保持原样；
- 增加测试确认 `final_bench/resolved.json` 保留了 `aisbench_args` 中的 task/mode。

### 5.2 QUANT

Quant 的精度工单不是从 `aisbench_baseline._request()` 生成的，而是 quant 域按 goal 构造 top_input。当前默认 task 为 [mapping.py:55](../../src/domain_agents/quant/mapping.py#L55) 的 `gpqa_gen_0_shot_str`，但 AISBench 配置仍使用 Chat 包装器。

适配：

- 在 quant 的 `accuracy_datasets` / `goal.json` 中携带可选的 `api_mode`；
- `brief_to_goal()`、`_accuracy_datasets()`、quant 的 `FP_EVAL` / `EVALUATE` 技能和 `quant/agent.md` 透传 `api_mode`；
- 没有显式 `api_mode` 时，允许 AISBench CLI 按模型能力做软 auto 回退；
- 统一 `quant/agent.md` 中默认 task 的矛盾描述；
- quant 精度未达门槛仍是现有 quant 域结果，不因本适配新增中断语义。

### 5.3 KERNEL

- 算子级精度/性能：Kernel 自身 harness，不受 chat_template 影响，不需要适配；
- 整网性能：`kernel/aisbench.py` 走 AISBench perf，已经是 `VLLMCustomAPI`，不需要改；
- 整网精度：Kernel 的 `aisbench.py` 没有 accuracy 路径；如需要候选级整网 GPQA，可开启 post-run accuracy；否则由 FINAL_BENCH 测；
- 不新增 Kernel 内部的 chat_template 校验。

### 5.4 HYPERPARAM / OptiX

- 搜索期性能：OptiX trial 直接调用 AISBench perf，已经是 `VLLMCustomAPI`，不需要改；
- 搜索期没有精度测试；
- 如需候选级精度，开启 `post_run_accuracy_test`，继承 `_request` 的 task/mode；
- 否则由 FINAL_BENCH 统一测；
- 不新增任何“必须支持 chat”的校验。

### 5.5 POST-RUN VERIFIER

- 精度/性能都通过 `aisbench_baseline._request()` 或等价路径构造；
- 复用有效 task/mode 即可；
- 当前各角色的 post-run 开关按现有配置决定，不因为非 chat 适配强制打开；
- 不新增 post-run 的 chat_template 硬门。

### 5.6 `trust_remote_code` 全阶段适配

新增可选配置 `aisbench.trust_remote_code`（`auto`/`true`/`false`，默认 `auto`），统一解析后写入 `evaluation.tester.trust_remote_code`，复用该字段的各阶段不需要各自选择：

- BASELINE / FINAL_BENCH / POST-RUN / HYPERPARAM(OptiX) / KERNEL：`aisbench_baseline._request()` 生成 tester，解析顺序为显式值 → 起服参数 `--trust-remote-code` → tokenizer/config `auto_map` → false；
- AISBench CLI：`evaluate.py` 将 tester 字段解析为有效值；精度/性能配置的模型字段写 `trust_remote_code=<bool>`，synthetic 数据集配置写 `TrustRemoteCode=<bool>`；preflight、native postflight 与 setup prompt 测量同步使用；
- QUANT：`mapping.py` 的 `goal.json` 同步 `trust_remote_code`，精度工单写入 `evaluation.tester.trust_remote_code`，量化/适配脚本（`quantize.py`、`adapt_ok.py`）也使用同一值；
- 任意探测失败、非法值或缺失字段都回退 `auto`/false 并记 warning，不新增基于新字段的异常或流程中断。

## 6. Setup、模型和文档适配

### 6.1 Setup 向导

**实现状态：本次已适配 `msagent-setup`。** setup contract 已允许 `accuracy_api_mode` / `accuracy_task`，生成器默认写入 `auto`；探测到 tokenizer 有/没有 `chat_template` 时分别推荐 `chat`/`completion` 并写入对应 task。`probe_environment.py` 会输出 `chat_template_available`（true/false/unknown），引导页/文档会说明 completion 的适用限制。

`e2e_config.yaml` 的新增内容是**两个可选字段**（旧配置不写仍然合法）：

```yaml
aisbench:
  accuracy_api_mode: auto      # auto | chat | completion
  accuracy_task: auto          # auto 或具体 task 名
```

给 base 模型的显式配置示例：

```yaml
aisbench:
  accuracy_api_mode: completion
  accuracy_task: gpqa_gen_0_shot_str
  accuracy_max_out_len: 16384
  accuracy_generation_kwargs:
    temperature: 0
  gpqa_dataset_dir: /workspace/datasets
  perf:
    num_prompts: 240
    input_len: 128
    output_len: 128
    batch_size: 16
    request_rate: 0
    seed: 0
    temperature: 0
    num_warmups: 16
  performance_metric_stage: stable
```

`msagent-setup` 的适配要求：

- setup contract、配置校验允许 `accuracy_api_mode` / `accuracy_task` 两个可选字段；缺省合法，旧配置不受影响；
- 向导探测 tokenizer 是否有 chat_template，给出推荐值：
  - 有 chat_template：默认/推荐 `chat`；
  - 没有 chat_template：推荐 `completion` + `gpqa_gen_0_shot_str`；
  - 探测失败：保留 `auto`/旧行为 `chat` 并显示 warning，不阻止配置生成；
- 生成 YAML 时写入这两个字段（或在采用旧值时可省略但展示 effective 模式）；确认页展示最终 effective 的 `api_mode`、`accuracy_task` 和 warnings；
- **必须在向导说明中写明限制**：
  - `completion` 适合没有 `chat_template`、非对话微调的模型；
  - 一般 chat/instruct 模型应使用 `chat` 或 `auto`，不要为了简化改成 `completion`；
  - `auto` 只根据 tokenizer 的 chat_template 判断技术接口，不能判断模型是否经过指令微调；
  - base 模型如果自带 chat_template 但仍希望非对话评测，需要显式选择 `completion`；
- 向导/文档中提供两种典型配置示例（chat 模型、base 模型），避免用户误把 completion 当成通用默认值；
- [measure_gpqa_prompt.py](../../skills/msagent-task-setup/scripts/measure_gpqa_prompt.py) 增加 completion 模式测量：
  - 使用 `gpqa_gen_0_shot_str` 的原始字符串 prompt；
  - 直接 `tokenizer.encode()`，不调用 `apply_chat_template()`；
- 如果 tokenizer 无法加载或无法编码：
  - 返回 unavailable / warning；
  - 允许用户提供有来源的保守 token 上界；
  - 不因为“没有 chat_template”直接判定配置非法；
- `probe_environment.py` 记录 tokenizer 是否有 chat_template；
- 更新 `benchmark-policy.md`、`input.md`、`environment.md`、`e2e_config_reference.md` 等项目内文档中的 chat-template 假设和字段说明。

### 6.2 模型侧

- 优先使用 HF 格式的 base 模型（例如 `ZhipuAI/glm-4-9b-hf`）：
  - `model_type=glm`、`GlmForCausalLM`；
  - `PreTrainedTokenizerFast`；
  - 无 `chat_template`；
- vLLM 0.30.0 的模型注册表包含 `ChatGLMModel`/`ChatGLMForConditionalGeneration` 架构映射，原始 `ZhipuAI/glm-4-9b` 可在 `--trust-remote-code` 下由 vLLM 加载（依赖其自定义 `tokenization_chatglm.py` / `ChatGLM4Tokenizer`）；但该 tokenizer 没有 `chat_template`，所以 vLLM 只能走 completion，msagent 还需同步处理 tokenizer 的 `trust_remote_code` 传递。HF 转换版 `ZhipuAI/glm-4-9b-hf` 仍是可选且更简单的格式；
- 前述原始 `chatglm` 模型经实测可以部署并响应 `/v1/completions`，`/v1/chat/completions` 因无 chat_template 返回 400；不能把“未在 vllm-ascend 支持矩阵中单独收录”等同于“vLLM 没有实现”；
- 下载模型后更新 `model_path` / `served_model_name`，先做 `/v1/completions` 冒烟；
- base 模型没有指令微调，GPQA 精度可能很低；这属于结果质量，不在本方案的“不新增中断点”范围内。

### 6.3 AISBench agent 契约和模板

- 更新 `ascend-llm-router` 的 top-input 契约：
  - 明确 task 必须放在 `evaluation.tester.datasets.<id>`；
  - 明确 `api_mode` 可选；
  - 说明 `completion` 模式对应字符串 prompt + `/v1/completions`；
- 更新 `ascend-llm-plan` 的数据集模板：
  - 不再只有硬编码 chat task 的模板；
  - 增加或参数化 `gpqa_gen_0_shot_str` + `api_mode=completion` 形态；
- 更新 `ascend-llm-eval` 技能和 `templates.md`：
  - 区分 chat task 和 string prompt task；
  - 说明不同 task 的 accuracy 不可直接比较；
- 更新 `quant` 文档，修正：
  - `quant/agent.md` 中默认 `gpqa_gen_0_shot_str` 与 `gpqa_gen_0_shot_cot_chat_prompt` 的矛盾。

## 7. “不新增中断点”检查清单

| 位置 | 新增行为 | 出现异常/未知时的行为 |
|---|---|---|
| 模型能力探测 | 读取 tokenizer 配置、判断 chat_template | unknown，回退旧行为 chat，记 warning，不抛异常 |
| 配置解析 | 解析 `accuracy_api_mode` / `accuracy_task` | 未知值按 auto/旧行为处理；冲突组合归一化，记 warning |
| e2e config / setup contract | 新增可选字段 | 缺省合法；旧配置不报错 |
| top_input / plan / bindings schema | 新增可选 `api_mode` | 缺省合法；旧 top_input 继续通过 |
| AISBench 配置生成 | completion 模式生成 `VLLMCustomAPI` | 模式缺失时走任务默认/auto；不因缺少 chat_template 抛新异常 |
| `aisbench_baseline._request` | 读取 effective task/mode | 不新增基于 mode/task 的 raise；原有硬门保持原样 |
| FINAL_BENCH / post-run | 继承有效配置 | 与 baseline 同源；不新增独立拒绝条件 |
| QUANT | goal/top_input 透传 `api_mode` | 缺省时软 auto；不新增 chat_template 必填校验 |
| KERNEL / HYPERPARAM | 性能路径不变 | 不新增精度/chat 必填校验；post-run 仍按开关 |
| Setup | 探测推荐 mode/task，生成可选配置，completion prompt 测量 | 探测失败保留 auto/旧行为并记 warning；测量失败允许 unavailable/保守上界；不因无 chat_template 直接判定失败 |
| 结果收集 | 记录 task/mode | 不一致先记 warning/limitation，不新增 fatal 校验 |
| 旧 run | 不重算画像 | 复用冻结 top_input；旧 chat 行为不变 |

以上新增行为均不得改变以下现有硬门：

- 模型加载/服务启动/健康检查；
- 端口、资源、容器/SSH 连接；
- 数据集存在性和 AISBench 原生证据完整性；
- 现有冻结 top_input 的 resume 对账；
- 现有 accuracy 证据验证。

## 8. 测试与验收

### 8.1 单元测试

- 能力探测：
  - 有 `chat_template` → chat；
  - 无 `chat_template` → completion；
  - 配置缺失/非法 JSON/路径不可读 → unknown + warning，不抛异常。
- 配置解析：
  - `auto`、`chat`、`completion` 三值；
  - 显式 task + mode 兼容/不兼容归一化；
  - 旧配置不带新字段仍然合法。
- AISBench CLI：
  - completion 模式生成 `VLLMCustomAPI`、字符串 prompt、无 `messages`；
  - chat 模式配置保持不变；
  - `gpqa_gen_0_shot_str` 的 `first_option_postprocess` 正确；
  - 旧 task 配置仍能通过。
- `aisbench_baseline._request`：
  - baseline accuracy 的 task/mode 来自有效配置；
  - FINAL_BENCH / post-run 继承；
  - 不新增由于 mode/task 产生的异常。
- QUANT：
  - goal/top_input 透传 `api_mode`；
  - 默认 task 与文档一致；
  - 无显式 mode 时仍能软回退。
- Setup：
  - 有 chat_template → 推荐/保持 `chat`；
  - 无 chat_template → 推荐 `completion` + `gpqa_gen_0_shot_str`；
  - 生成的 `e2e_config.yaml` 包含两个可选字段，旧配置不写仍合法；
  - completion prompt 测量不调用 `apply_chat_template`；
  - 测量失败返回 warning/unavailable；
  - 保守上界路径可用；
  - 向导/文档渲染出“completion 仅适合没有 chat_template、非对话微调的模型”的说明。

### 8.2 回归与集成

- 原有 chat 模型：config 不变、task 不变、精度路径仍为 `VLLMCustomAPIChat`；
- 新 base HF 模型：`/v1/completions` 冒烟成功，AISBench 精度配置生成 `VLLMCustomAPI`；
- 跑一次小规模 GPQA，确认 prediction/results 证据校验通过；
- 旧 run：不重新探测 profile，resume 仍复用冻结 top_input；
- 兼容性失败注入：
  - 删除 tokenizer_config 中的 chat_template；
  - 制造不可读 tokenizer 配置；
  - 使用不兼容 mode/task 组合；
  - 断言 tuner 不新增中断事件/错误码，只有 warning/limitation。

### 8.3 验收标准

- 新增能力探测、配置解析、task 选择逻辑不产生新的 tuner fatal 错误；
- 无 chat_template 的模型不会因为“缺少 chat_template”触发新的配置/预检失败；
- 旧 chat 配置和旧 run 行为不回退；
- completion 模式精度配置确实请求 `/v1/completions`；
- 性能路径不因本次改动改变测量口径。

## 9. 推荐实施顺序

1. **共享能力探测函数**：只读、捕获异常、返回画像/warnings。
2. **AISBench CLI completion 分支**：先在 `write_accuracy_config()` 支持 `VLLMCustomAPI`，补单测。
3. **schema 可选字段**：允许 `api_mode`，旧输入保持合法。
4. **tuner 侧有效配置**：`resolve_e2e_config` 产生 effective 值，`_request` 读取；FINAL_BENCH/post-run 继承。
5. **QUANT 透传**：goal/top_input/文档，确保 base 模型 quant 精度走 completion。
6. **Setup**：非 chat prompt 测量和向导字段。
7. **AISBench 文档/模板**：更新 top-input/plan/eval 契约。
8. **模型验证**：下载 HF base，做 perf/GPQA 冒烟，再跑完整 run。
9. **回归**：chat 模型、旧 run、新 base、异常探测注入。

## 10. 本方案明确不做

- 不新增 `chat_template` 必填校验；
- 不新增 `api_mode` 必填字段；
- 不因为能力探测失败让 PREFLIGHT/BASELINE 停车；
- 不改变模型加载、服务、证据、数据集等现有硬门；
- 不引入 `best_effort` 精度降级模式；
- 不把 Kernel 的算子级精度与整网 GPQA 混为同一指标；
- 不承诺不同 task 的 accuracy 可以直接比较。
