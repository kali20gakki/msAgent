# EP 验证（结构检查 Check 1–6 与数值检查 Check 7）

本文说明多卡 MoE 模型完成 EP 适配后如何自验：先做结构检查，全部通过后再做数值检查；数值检查不通过时，才用逐层诊断定位误差。非 MoE 或单卡场景的跳过规则由执行步骤判定，本文不重复。EP 改造实现细节见 [ep-implementation-guide.md](ep-implementation-guide.md)。

## 1. 验证总览

| 检查 | 检查内容 | 产物 | 通过条件 | 不通过时失败码 |
|---|---|---|---|---|
| Check 1 | 每卡专家数 | `ep_check.log` | 每卡已物化专家数等于 `total_experts / ep_size` | `ep_check_failed` |
| Check 2 | 专家区间覆盖 | `ep_check.log` | 各 rank 区间连续覆盖 `[0, total_experts)`，无重复、无遗漏 | `expert_coverage_miss` |
| Check 3 | 非本地专家不驻留 | `ep_check.log` | 非本地专家为 `None`、meta 或未物化，不在每卡保留全量专家 | `ep_check_failed` |
| Check 4 | 专家权重按 rank 加载 | `ep_check.log` | 每卡只读取本地专家 key，不读取其他 rank 的权重 | `ep_check_failed` |
| Check 5 | mapping 只访问本地专家 | `ep_check.log` | 平滑、旋转、Up/Down、LN fuse 等 mapping 与逐层加载只用本地区间；共享 norm 且 target 包含需本地化 expert linear 的 norm-linear 子图应整体删除，不生成映射 | `ep_check_failed` |
| Check 6 | 多卡日志与汇总 | `ep_check.log` | 所有 rank 的 `[EP_CHECK]` 事实行与 Check 1–6 汇总结论齐全 | `ep_check_failed` |
| Check 7 | 单卡量化 vs 多卡 EP 量化数值一致 | `single_quant_logits.npy`、`ep_quant_logits.npy` | `cosine >= 0.999` 且 `norm_dev <= 1e-3` | `logits_mismatch` |

执行顺序固定为：

```text
Check 1 → Check 2 → Check 3 → Check 4 → Check 5 → Check 6 → Check 7
```

- 任一结构检查（Check 1–6）不通过：立即停止，记录日志与失败原因，不进入 Check 7。
- Check 7 不通过：提交 `failed`，需要定位误差时再执行第 4 节逐层诊断。
- 全部检查由 agent 自己执行、读取实际结果，并把结果写入 `ep_check.log` 与 `ep_verify.json`。

## 2. 结构检查（Check 1–6）

结构检查在真实多卡 EP 环境执行，目标是证明专家确实按 rank 分片、权重只按 rank 加载、所有引用专家编号的映射都只访问本地区间。

### 2.1 Check 1：每卡专家数

```text
expected_local_experts = total_experts / ep_size
actual_local_experts   = 该 rank 已物化的非 None routed expert 数
```

通过条件：

- `total_experts` 能被 `ep_size` 整除；
- 每个 rank 的 `actual_local_experts == expected_local_experts`。

失败表现：某卡仍持有全部专家、专家数为 0、或各卡专家数不相等。失败码 `ep_check_failed`。

### 2.2 Check 2：专家区间覆盖

从每个 rank 读取专家区间 `[start, end)`，检查：

```text
first.start == 0
last.end == total_experts
rank_i.end == rank_{i+1}.start
```

通过条件：所有区间连续覆盖 `[0, total_experts)`，无遗漏、无非预期重复。

失败表现：区间重叠、断层、起点不是 0、终点不是 `total_experts`。失败码 `expert_coverage_miss`。

### 2.3 Check 3：非本地专家不驻留

逐个检查 rank 的专家容器：

- 非本地专家槽位为 `None`、meta 设备或未物化参数；
- 不能出现每张卡仍持有全部 routed expert 权重的情况；
- 允许使用全长度的专家列表，但非本地槽位必须不驻留实际权重。

失败表现：为了复用模块结构仍构造了全部专家并加载权重。失败码 `ep_check_failed`。

### 2.4 Check 4：专家权重按 rank 加载

通过加载日志、`state_dict` 或权重读取路径确认：

- rank N 只读取 `local_expert_ids` 对应的 checkpoint key；
- 不读取其他 rank 的专家权重后再丢弃；
- checkpoint 中专家权重为 packed 张量时，只切片加载本地区间。

失败表现：加载完全部专家权重、只按 rank 物化部分模块，或加载 key 区间与 Check 2 不一致。失败码 `ep_check_failed`。

### 2.5 Check 5：mapping 只访问本地专家

检查所有引用专家编号的 mapping 是否使用本地区间（如 `_get_expert_range()` / `local_expert_ids`），而不是 `range(total_experts)`：

| 项目 | 结果 | 说明 |
|---|---|---|
| 平滑 mapping（如适用） | PASS / FAIL / N/A | 专家 target 只覆盖本地专家 |
| 旋转 mapping（如适用） | PASS / FAIL / N/A | 专家 target 只覆盖本地专家 |
| Up/Down mapping（如适用） | PASS / FAIL / N/A | 专家 target 只覆盖本地专家 |
| LN fuse mapping（如适用） | PASS / FAIL / N/A | 专家 target 只覆盖本地专家 |
| 共享 norm 且 target 含需本地化 expert linear 的 norm-linear（如适用） | PASS / FAIL / N/A | 必须整体删除该 `norm-linear` 子图（不加入 AdapterConfig，不生成映射） |
| 逐层权重加载 | PASS / FAIL / N/A | 只构造、只加载本地专家 |

通过条件：所有适用项均为 PASS。失败表现：某个 mapping 仍按全部专家生成 target，或逐层加载处理了非本地专家；或共享 norm 且 target 含需本地化 expert linear 的 norm-linear 子图仍存在（无论做本地化、保留全量消费者，还是裁成 router/shared 或只声明部分消费者）。失败码 `ep_check_failed`。

### 2.6 Check 6：多卡日志与汇总

每个 rank 输出自己的专家结构事实行，并在 `ep_check.log` 中汇总 Check 1–6 的结论。

每个 rank 的事实行格式：

```text
[EP_CHECK] ep_size=4 total_experts=256
[EP_CHECK] rank=0 ep_rank=0 ep_size=4 layer=3 total_experts=256 local_experts=64 expert_range=[0,64) non_local_experts=192
[EP_CHECK] rank=3 ep_rank=3 ep_size=4 layer=3 total_experts=256 local_experts=64 expert_range=[192,256) non_local_experts=192
```

汇总结论格式：

```text
[EP_CHECK] Check 1: PASS
[EP_CHECK] Check 2: PASS
[EP_CHECK] Check 3: PASS
[EP_CHECK] Check 4: PASS
[EP_CHECK] Check 5: PASS
[EP_CHECK] Check 6: PASS
```

通过条件：

- 日志中有 `[EP_CHECK]`，且 `ep_size >= 2`；
- 所有 rank 都有事实行，`expert_range` 连续覆盖 `[0, total_experts)`；
- Check 1–6 的汇总行全部为 `PASS`，且没有 `FAIL`。

生成日志时注意：msmodelslim 的分布式日志过滤器会过滤非 0 rank 的非 DEBUG 日志，`logger.info` 可能只留下 rank0 的输出。应使用 `print(..., flush=True)`、各 rank 写独立文件后再合并，或由各 rank 收集后汇总到 rank0 输出，确保所有 rank 的事实行都进入 `ep_check.log`。

失败表现：缺少 `[EP_CHECK]`、`ep_size < 2`、某个 rank 无事实行、区间不连续，或 Check 1–6 任一为 `FAIL`。失败码 `ep_check_failed`（仅覆盖问题时为 `expert_coverage_miss`）。

## 3. 数值检查（Check 7）

前置条件：Check 1–6 全部通过。

### 3.1 基线与候选

- **基准**：单卡量化模型，使用目标量化配置、同一份权重和同一校准条件。
- **候选**：多卡 EP 量化模型，使用相同权重、量化配置和校准条件，仅并行方式不同。
- 两侧使用**同一份固定输入**（同一批 token、同一 dtype、同一 attention_mask/position_ids；校准与采集不重新随机取样）。
- 若多卡 EP 把 token 切分到不同 rank，采集最终 logits 时必须先收集并按原始顺序拼接回完整序列，再与单卡 logits 比较。数值检查使用 `seq_len >= 2` 的输入以覆盖 token 收集与切分；`seq_len=1` 只适合第 4 节逐层诊断的简化场景。
- **减层模型**：可以使用减层模型做 Check 7 数值验证；层数较多或模型很大时建议默认使用（通常保留前 3–5 层）。截断目录保留 embedding、前 N 层 decoder、最终 norm、lm_head，更新 `num_hidden_layers` 及嵌套 config，单卡与 EP 使用同一个截断目录。截断只减少层数，不减少 `total_experts`、`ep_size`、hidden/intermediate 尺寸或专家结构；至少保留一个 MoE 层，若模型同时有 dense 与 MoE 层，还应保留至少一个 dense 层。带 MTP/nextn 的模型若在截断时丢弃了含 MoE 的辅助层，必须另行检查该部分，不能视为已覆盖。
- 结构检查与数值检查的覆盖范围分开记录：结构检查中总专家数、专家区间、mapping 和加载路径仍按全模型配置/代码检查；在减层模型上执行的运行时物化检查只证明所保留的层，不能声称覆盖被截掉的层。

### 3.2 采集流程（直接驱动适配器 + 手动量化）

本流程不依赖模型专用采集脚本：直接使用适配器初始化的模型，沿适配器已有的逐层前向接口（通常为 `generate_model_forward`）逐层执行，在每层上卡时接入目标量化器，执行后清理并下卡，最后只计算最终 logits。模型相关的模块名、模块类型、输入字段和最终尾部必须从该模型的适配器与 `modeling_*.py` 读取，不得从其他模型的示例硬抄。

1. **固定输入与量化配置**
   - 两侧使用同一份输入；优先取目标 practice 的校准集固定 1 条样本（这里的 N=1 是样本条数，不是 token 数），记录来源与 sha256，禁止随机生成或两侧分别取样。若校准集样本不足 2 个 token 或不可用，用 tokenizer 构造固定多 token 输入并记录。
   - 输入字段按模型实际前向所需准备（如 `input_ids`、`attention_mask`、`position_ids`、`cache_position`、`pixel_values` 等），不要写死只支持 `input_ids` + `attention_mask`。
   - 数值检查使用多 token 输入（至少 `seq_len >= 2`）覆盖 token 收集与路由；`seq_len=1` 只适合作为定位问题的简化输入，不能作为多卡数值检查的输入。
   - 目标量化配置取对应 practice 或显式 qconfig；单卡和 EP 使用同一份配置，不能一侧一种配置。
   - 若模型包含 `post_attention_layernorm` 等共享 norm 的 `norm-linear` 子图且其 target 含需本地化的 expert linear（EP 适配规则要求直接删除该子图），采集单卡/EP 比对 logits 时应在该 yaml（practice/量化配置）中 `exclude` 该子图；单卡与 EP 使用同一份排除后的配置，避免该子图在单卡与 EP 下生成不同 Smooth 参数而干扰比对。

2. **模型准备**
   - 使用适配器已有的 `init_model` 和逐层加载机制；不要另建 `init_empty_weights` + `to_empty` 的初始化路径，也不要一次性把完整模型加载到单卡（全量专家可能超显存）。
   - 若使用减层模型，截断目录必须能被适配器按正常 `model_type` 加载，并同步更新 `model.safetensors.index.json` 与 config，不能只删除权重文件。可参考 [make_truncated_model.py](../common/capture_logits/scripts/make_truncated_model.py)，但它只处理 `model.layers` + 顶层 `num_hidden_layers` 的标准文本 checkpoint；VLM 或层名/config 嵌套在其他字段的模型需按同样规则扩展保留规则并同步嵌套 config，不能直接套用。
   - 若模型在 EP 下按 rank 物化专家，确认非持久 buffer（如 RoPE 的 `inv_freq`）按正常构造流程初始化；不能空初始化后只加载 parameter，留下未初始化 buffer。
   - 模型设为 `eval()`，前向加 `torch.no_grad()`；保持单卡与 EP 的随机状态/确定性策略一致。

3. **逐层驱动适配器前向**
   - 调用适配器提供的逐层前向生成器（如 `generate_model_forward(model, inputs)`），不要直接调用 `model(**inputs)`，否则可能绕开逐层加载/下卡逻辑，或需要一次性驻留全部参数。
   - 对生成器产出的每个 `ProcessRequest`：把 `module`、`args`、`kwargs` 中的张量移到当前设备，执行模块，再把**生成器要求的返回值原样** `gen.send(...)` 回去（可能是 hidden tensor、dict、tuple，不能统一假设为 hidden）。
   - 生成器可能包含非 decoder 模块（如视觉编码/merger、MTP/nextn 层、embedding 前置计算）。按生成器语义送回其输出，但不要把辅助层输出当作主 decoder 的最终隐状态。
   - 主 decoder 的最后一层隐状态按生成器/适配器语义记录；不要用“最后一个 yield 的模块”推断尾部。
   - 每层处理结束后清理量化状态，把当前模块搬回 CPU 并释放缓存；不要同时把多层留在卡上。

4. **量化接入**
   - 哪些模块量化、使用哪种量化器/配置，必须与目标量化 practice 一致；优先复用框架中该配置对应的 quantizer/processor（如 `linear_quant` 的配置解析与模块选择），不要把“递归把全部 `nn.Linear` 换成 `LinearQuantizer`”当作通用方案套到所有模型。
   - 必须遵守配置中的 `include`/`exclude`，并按模型实际展开后的结构处理量化模块：packed 3D 专家按适配器既有约定拆成逐专家模块后再量化；自定义 Linear/MoE、带 `.scale` 的 fp8 模块、融合 QKV/MLP 等不能用 `isinstance(module, nn.Linear)` 判断是否已覆盖。无法识别的量化目标必须报错或按框架配置处理，不能静默跳过。
   - 对共享模块（各 rank 复制同一份权重）以及依赖激活统计的量化器，安装和校准要遵守生产路径的分布式语义（如框架的 `dist_helper`/同步）；不能假设每个 rank 各自安装、各自统计就等价。只有 per-token 动态激活量化等不依赖跨 rank 统计的模式，才可按本地计算。
   - 最终 norm 与输出头是否量化，按目标量化配置决定，并且单卡与 EP 必须一致；不能一侧量化、另一侧保持原精度。
   - 若目标 practice 还包含平滑、旋转、融合等前置变换，必须按目标量化流程的顺序应用，或复用对应 processor 的层处理；只安装线性量化器会漏掉这些变换，不能代表实际适配后的量化模型。
   - 量化器只对当前层生效；每层完成后清理或还原，避免残留到下一层或被后续层错误复用。

5. **计算最终 logits**
   - 从最后一个**主 decoder** 的隐状态出发，按该模型真实前向的尾部计算 logits（最终 norm + LM head/输出投影）。VLM 只走文本塔的尾部；带 MTP/nextn 的模型不要把辅助头输出混入主 logits。
   - 尾部实现从该模型 `modeling_*.py` 的 `forward` 或适配器已有尾部确认；不要硬编码 `model.model.language_model.norm`、`model.lm_head` 这类具体路径。适配器尚未提供统一尾部时，可在直驱脚本中临时实现并在证据中记录依据。
   - logits 转为 fp32、detach 到 CPU 后保存；检查形状、dtype 与 NaN/Inf。

6. **多卡 EP 驱动**
   - 每个 rank 在各自设备上执行同一份脚本、同一份输入和同一层遍历顺序；所有 rank 必须同步经过每个前向层和集合通信点，不能只有 rank0 运行，也不能某个 rank 提前 break（截层调试时各 rank 的截断层数必须一致）。
   - EP 的 token 收集、切片由 MoE 前向内部完成；采集层拿到本地 token 切片时，先按原始 token 顺序使用 `all_gather`/`gather_variable_shapes` 恢复完整序列，再与单卡 logits 比较；`seq_len > 1` 时必须执行这一步。
   - 启动时按环境设置分布式与 HCCL 变量（如 `MASTER_ADDR`、`MASTER_PORT`、`RANK`、`LOCAL_RANK`、设备可见性、通信网卡/端口范围），不要把单卡环境当作可直接跑 EP。
   - 每个 rank 写自己的日志/临时文件后再合并，或通过 `all_gather_object` 汇总到 rank0；不要依赖只输出 rank0 的分布式日志过滤器来收集其他 rank 的事实行。
   - 记录 `ep_size`、rank 数、每个 rank 的设备、输入与量化配置。

7. **产物与回退**
   - 单卡运行保存 `single_quant_logits.npy`，多卡运行保存 `ep_quant_logits.npy`；两份 logits 的形状和 token 顺序必须一致，且不含 NaN/Inf。
   - 证据至少包含：采集脚本/命令、输入样本及 sha256、量化配置、模型路径与适配器版本、每 rank 的设备与日志、logits 形状/dtype、NaN/Inf 检查结果。使用减层模型时还要记录源模型、截断目录、截断层数、覆盖的层类型以及 MTP/nextn 的处置方式。
   - 采集完成后按适配器源码恢复临时改动；不要把一次性直驱脚本中的模型名、模块名或输出头路径留在正式适配器逻辑中。
   - 直驱只保存最终 logits，不顺带 hook 每个 decoder layer；逐层激活只在 Check 7 不通过后的第 4 节诊断中启用。
   - 任一量化运行未产出 logits、读取失败、形状不符或含非法数值，按失败码 `capture_failed` 记录，不做数值判定。

### 3.3 指标与判定

对两份 logits 计算余弦相似度 `cosine` 与幅度偏差 `norm_dev`：

```python
import numpy as np

def cosine(a, b):
    fa = a.reshape(-1).astype(np.float64)
    fb = b.reshape(-1).astype(np.float64)
    na = float(fa @ fa) ** 0.5
    nb = float(fb @ fb) ** 0.5
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(fa @ fb) / (na * nb)

def norm_dev(a, b):
    fa = a.reshape(-1).astype(np.float64)
    fb = b.reshape(-1).astype(np.float64)
    na = float(fa @ fa) ** 0.5
    nb = float(fb @ fb) ** 0.5
    if na == 0.0:
        return float("inf")
    return abs(na - nb) / na
```

通过条件：

```text
cosine >= 0.999 且 norm_dev <= 1e-3
```

判定口径：

- 两项同时满足才通过；这是二元判定，不设中间通过档。
- `cosine` 在 `[0.99, 0.999)` 之间仍判不通过，可作为执行第 4 节逐层诊断的线索。
- 零范数不特殊放行：基准范数为 0 时 `norm_dev` 为无穷大、`cosine` 为 0，判定不通过；任一输出为全零或非法数值都按未通过处理。
- 不通过时提交 `failed`，失败码 `logits_mismatch`；不要用 `skipped` 掩盖。

### 3.4 结果写入

`ep_verify.json` 需要写入：

| 字段 | 说明 |
|---|---|
| `model_type` / `model_path` | 本次适配目标，原样回填 |
| `ep_size` | 实际使用的 EP 分片数 |
| `ep_check_log` | 结构检查日志路径，相对 workdir |
| `single_logits_path` | 单卡量化 logits 路径，相对 workdir |
| `ep_logits_path` | 多卡 EP 量化 logits 路径，相对 workdir |
| `first_diverged_layer` | 可选：Check 7 不通过并做过逐层诊断时填写 |

### 3.5 比对脚本自检

计算指标和比对的脚本自身需要先通过构造用例，再用于真实模型。每个用例的预期结果可以手算，不依赖模型输出：

| 用例 | 构造 | 期望结果 | 验证内容 |
|---|---|---|---|
| 全等 | `b = a` | `cosine = 1.0`、`norm_dev = 0` → 通过 | 主流程正确 |
| 翻倍 | `b = 2 * a` | `cosine = 1.0`、`norm_dev = 1.0` → 不通过 | 幅度偏差能检出整体缩放 |
| 错位/噪声 | `b` 为 `a` 的置换或加明显噪声 | `cosine < 0.99` → 不通过 | 相似度能检出路由/对齐错误 |
| 双零 | `a = 0, b = 0` | `cosine = 0.0`、`norm_dev = inf` → 不通过 | 零向量不被误判为通过 |
| 一零一非零 | `a = 0` 或 `b = 0` | 不通过且不崩溃 | 零向量边界 |
| 形状不一致 | `a` 与 `b` 形状不同 | 报错或显式对齐，不得静默计算 | 形状校验 |

要点：

- 任一用例未达预期，先修复脚本，不得通过放宽容差来绕过。
- 金标用例只做纯 tensor 运算，秒级完成，写完脚本立即执行。
- 金标通过后，可用很小的模型（如 2 专家 × 2 卡）端到端跑一次，与 `[EP_CHECK]` 结构日志交叉确认，再放大到目标模型。

## 4. 逐层诊断（仅 Check 7 失败后）

逐层诊断用于定位误差首次出现的层，不参与通过判定，也不产生新的通过档位。

### 4.1 激活收集器

```python
import torch
from torch import nn

class ActivationCollector:
    """在指定模块的输出上挂 forward hook，收集激活并 detach 到 CPU。"""

    def __init__(self, anchor_names):
        self.anchor_names = list(anchor_names)
        self.activations = {}
        self._handles = []

    def _hook(self, name):
        def fn(_module, _args, output):
            if isinstance(output, tuple):
                output = output[0]
            self.activations[name] = output.detach().to("cpu")
        return fn

    def attach(self, model):
        for name, module in model.named_modules():
            if name in self.anchor_names:
                self._handles.append(module.register_forward_hook(self._hook(name)))
        return self

    def detach(self):
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
```

### 4.2 锚点与比对

- 主要锚点：每层 decoder 输出（如 `model.layers.<i>` 的输出 hidden_states；实际模块名随模型结构适配）。
- 可选锚点：每层 MoE 块的输出，用于把 attention 误差与专家重组误差分开。
- 用同一份固定输入分别过单卡量化模型与多卡 EP 量化模型，对每个锚点计算 `cosine` 与 `norm_dev`。
- 记录最早不满足 `cosine >= 0.999` 或 `norm_dev <= 1e-3` 的锚点，写入 `first_diverged_layer`。

输出示例（仅作诊断记录）：

```text
[EP_LAYER_DIAG] anchor=model.layers.17 rank=0 cos=0.9912 norm_dev=3.2e-3
first_diverged_layer=model.layers.17
```

### 4.3 多 token 与逐层对齐

- `seq_len=1` 时，各 rank 经 token 收集后拿到同一条完整 token，逐层激活可以直接与单卡基准比较。
- `seq_len>1` 时，各 rank 只持有本地 token 切片；必须在每个锚点先通过 `all_gather` / `gather_variable_shapes` 恢复完整序列，再按原始 token 顺序与单卡基准比较。逐层诊断需要这一步，不能用不同切片直接比较。
- 逐层诊断覆盖的只是误差定位；最终是否通过仍以 Check 7 的单卡/多卡最终 logits 为准。

### 4.4 误差线索

若某层首次下降，优先检查该层的：

- 本地专家循环与专家选择；
- `all_reduce` 是否重复、遗漏或未按预期汇总；
- shared expert 是否只在正确位置相加一次；
- DP token 收集、切回与本地 token 区间；
- 量化 mapping 是否只注册到本地专家；
- 权重加载是否与该层专家区间一致。
