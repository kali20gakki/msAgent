# Smooth 采集与数值比对

本文件只管 smooth 口径：算法条目怎么取、比对阈值与档位、对照实验、报告结构。

采集机制（CLI 入口、YAML 约束、样本口径、采集尾部契约、减层工具、公共证据、失败模式）见
[`../common/capture_logits/SKILL.md`](../common/capture_logits/SKILL.md)（下称"公共 skill"），这里不重复。

## 1. 采集前准备

- 自验在 5 层截断模型上做：用公共 skill §6 的 `make_truncated_model.py` 截断到 5 层（层数按模型调整、通常取 5），两趟 before/after 都在同一截断目录上跑，禁止只截一趟；记录截断层数与截断目录。
- 采集尾部：按公共 skill §4 写进适配器。smooth 侧再加两条：不改权重、不第二次 `init_model()`；尾部必须对照当前模型实际的 `modeling_*.py`，禁止套用其他模型的模板。
- 两趟：before `spec.process: [{type: pass}]`；after `spec.process: [<当前这一个算法>, {type: pass}]`。`pass` 必须排在最后：Smooth processor 在 `postprocess` 里对当层权重做变换，`pass` 随后重跑该层，采集尾部拿到的才是变换之后的输出；`pass` 在前或缺失，采到的仍是变换前的分布。
- 只做浮点变换：`spec.save` 为空，且不得追加 `linear_quant`——那会把权重伪量化成 int8，logits 差异里混进量化误差，就分不清是算法变换错了还是量化噪声了。`flex_awq_ssz_default.qconfig` 是该算法内部调用真实 quantizer 估计平滑误差的必填参数，保留它不等于运行 `linear_quant`，两趟前后模型仍是浮点模型。
- 算法条目：只从 practice 的 smooth 家族那一条取 `type` 与 `qconfig`；`enable_subgraph_type` / `include` / `exclude` 不要照抄——验证范围是 `subgraph_map.json` 里的全部子图。practice 没给出的字段，用 msModelSlim 自带 `msmodelslim/core/tune_strategy/common/config_builder/expert_experience/expert_experience.yaml` 的同名 `*_default` 补缺省。
- 样本：按公共 skill §3 取该模型 practice 校准集的固定前 1 条，两趟引用同一份。纯文本样本不经过视觉塔——映射里如果声明了 `visual.*`，必须再补一次带图样本的比对。
- 两趟模板见 [`../common/capture_logits/templates/`](../common/capture_logits/templates/)；模板里只放被测算法和 `pass`，不加其它 processor。
- 包安装方式见 [interface-quick-reference.md](interface-quick-reference.md) 的「安装与生效」：工作期用 editable 安装，改完适配器无需重装；只有改 `config.ini` 注册或交付验收时才重装（`install.sh` 恢复 copy 安装）。

## 2. 数值比对

```
python ../common/scripts/compare_logits.py --algorithm <algorithm> \
  --before <output_dir>/logits-before.safetensors \
  --after <output_dir>/logits-after.safetensors \
  --output <output_dir>/final_logits_comparison.<algorithm>.json
```

只取最后一个位置（next-token 预测）比对，不做整段序列比对。两个量：

- `relative_mse = ||after - before||^2 / ||before||^2`；
- `cosine`：末位分布的余弦相似度。

它们是**数量级参考**，不是开关。同一套正确的变换，误差只来自 bf16 权重重缩放的舍入，并随深度累积：实测 Qwen3.8-27B 只放末两层 `4.62e-5 / 0.999978`，放首两层 `2.32e-3`，64 层全量 `3.276e-3 / 0.998426`；GLM-4.7-Flash 47 层全量 `3.2e-5 / 0.999998`。所以 `relative_mse` 到 `e-3`、`cosine` 到 `0.998` 都还属正常累积，不能只凭这两个数就判失败。

判定按两列各自落档、**取更严重的一档**：

| 档 | relative_mse | cosine | 处置 |
|---|---|---|---|
| 与舍入同量级 | ≲1e-4 | ≳0.9999 | 判通过 |
| 正常累积 | 1e-4 ~ 1e-2 | 0.998 ~ 0.9999 | 判通过，报告里记录量级来源（层数、实测数值） |
| 灰区 | 1e-2 ~ 1e-1 | 0.99 ~ 0.998 | 必须做对照实验后再判断 |
| 明显不一致 | ≳1e-1 | ≲0.99 | 判失败 |

灰区不等于失败：用对照实验区分"映射写错"与"累积漂移"——逐类关闭 `enable_subgraph_type`、或把 `include` 缩到少数层，每组配置和两个数字原样记进报告（字段见第 3 节），并给出读法与结论。没有对照实验时不得把灰区判成通过。

结构性错误通常一侧就掉得很远，但两侧要都看：词表置换实测 `relative_mse 6.877e-2 / cosine 0.9657`（relative_mse 还在灰区，cosine 已进明显不一致）；把 `after` 整体乘 1.5 实测 `relative_mse 2.555e-1 / cosine 0.999915`（cosine 几乎不变，只有 relative_mse 抓得住）。

shape 与有限值是前置硬检查，失败直接终止，不进档位判断。绝对 MSE、max/mean absolute error 仅作诊断，不参与判定。

MoE 单样本只点亮 top-k 专家，部分 `up-down` 子图会因 `No statistics collected` 跳过（GLM 实测 `1033/2991 = 34.5%`，另一份样本 `1180/3132 = 37.7%`），这是正常的。`max_abs_error` 到 `1.0` 是 bf16 的 1~2 ulp（logits 量级约 100、刻度 0.5），只作诊断，不参与判定。

单次运行里有多个算法时，某项失败不得阻止其他算法继续，每项保留独立状态、失败原因与各自的档位结论。

## 3. 收尾与交付

采集期间适配器上同时有**两类**改动，收尾时必须分清：

- 补全的 subgraph 映射属于交付内容，**永久保留**；
- 采集尾部只为采证据，采完删掉。

两类改动分别打补丁、收尾只回退后者——用整份备份还原会把映射一起退回去（GLM 实测采集版 `mapping_count 3226`，退回原版 `3132`）。`smooth_verify.json` 记两份 sha：`adapter_captured_sha256`（映射 + 尾部）与 `adapter_delivered_sha256`（交付版）。

最终生成 `anti_outlier_report.md`，至少包含：

- 模型、checkpoint、前置证据来源、实际检查项、Smooth 算法列表及其来源；
- 两次采集的 YAML/process 与 SHA256（含两趟耗时）、Adapter 完整类名、logits 形状与层数截断说明；
- 采集版 adapter 副本路径（`evidence/adapter.captured.py`）与恢复后的 sha256；
- 每项 Smooth 算法一行：processor 执行状态、relative MSE、cosine、绝对 MSE、max absolute error、落档（与舍入同量级 / 全量累积 / 灰区 / 明显不一致）、判定结论与失败阶段；
- 每项算法引用的 `interface_validation.<interface-name>.json` 及 hash；
- `final_logits_comparison.<algorithm>.json` 链接；
- 判定结论（判通过 / 判失败）及其依据：落到哪一档、为什么这个量级可以接受或不可以；
- 对照实验（灰区判定时必填）：每组配置（`enable_subgraph_type` 或 `include` 范围）、`relative_mse` 与 `cosine`、读法、结论；
- 未执行、失败或 `UNSUPPORTED` 项的具体原因。

报告不得只给机器可读 JSON 路径。
