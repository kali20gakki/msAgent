# 输入与评分契约（schema_version=2）

`assets/chain.schema.json` 描述允许的字段和类型；脚本还校验算子/张量 ID 唯一、生产者和消费者引用、执行顺序及有限非负数。未知字段报错，避免拼写错误被静默忽略。可省略尚未取得的证据字段；缺失不是零，不要填虚构测量值。旧版 `operators`/`intermediates` 部分输入仍可读取，但不会因为链长自动得到高分。

## 证据与可融合性

- `operators[].name` 是本次调用的唯一实例 ID，同名重复调用需用不同 ID；列表按真实执行顺序排列。`kind` 只作说明，不给 cache/quant 特殊加分。`output_bytes` 是原输出大小，仅作背景，不能替代实际可消除张量清单。
- `verification.dependencies_verified`：通过源码/关联 trace 核验完整读写依赖、链外消费者、别名和生命周期，确保所选边界可独立替换。独立小计算合并也要说明依赖闭合，不要求强行构造线性依赖链。
- `side_effects_safe`：原地写、cache scatter、RNG、重复 slot、通信或同步语义已核查可保留。
- `same_stream`：候选在同一 stream 且无跨 stream/sync 边界；false 时先缩小边界或单独设计同步方案。
- `on_chip_feasible`：具体 tile 的 UB/L1/寄存器存活集、并行度、所需同步与物化预算已有可行设计。不是“整个 tensor 可以塞入 UB”。
- `verification.evidence_refs` 指向上述核查依据。true 是调用者根据证据提供的声明，脚本不自动证明图等价，也不解释证据内容。CLI 会检查引用的文件已存在且非空并记录 SHA256；必须先完成证据再评估，不能引用稍后补写的报告。相对路径以 chain.json 目录为基准，可用 --evidence-root 覆盖；# 后的内容仅作定位标记，不验证锚点。
- `context` 记录 model/hardware/dtype/shape/layout；多 shape/stream/实现不同的候选应拆开分析。`calls_per_step` 是该组合在冻结工作负载中每 step 的调用次数，明确分母，不累加不同 rank 冒充关键路径。
- `baseline.accuracy_checked=true` 表示基线精度已通过，false 表示失败，未测则省略。`kernel_us` 是未融合链条同窗设备时间；`evidence_ref` 指向基线与计时口径。

任一明确安全条件为 false 或基线精度失败输出 reject。融合约束或上下文缺失输出 needs-evidence。可行性通过即可登记原型。测量不齐时输出 measure-first，分数留空，在同一任务内补原链基线并做配对实测。0–100 分用于安排实验顺序。采用前须通过精度验证和模型实测。

### 最终输出与资源预算

`outputs[]` 列全部边界外可见的结果/状态区域：`id`、`consumers`（外部 kernel/调用者）、`materialized`、`evidence_ref`。边界外消费者需要读的输出必须 `materialized=true`，否则 reject；遗漏输出信息时 needs-evidence。此表包含最终 norm 输出和原样转发值，不只包含 `intermediates`。脚本无法发现被调用者遗漏的消费者，必须回查源码。

`resources[]` 按目标资源分别预算：`id`（如每核 UB）、`capacity_bytes`、`reserve_bytes`、`evidence_ref`、`buffers[]`。每个 buffer 填 `id`、`bytes`（该 tile 已含 padding 的单份字节数）、`copies`（如双缓冲为 2）。保守地将所列缓冲视为同时存活，计算 `Σ(bytes×copies)+reserve_bytes`；超过该资源容量 reject，缺容量、缓冲或依据 needs-evidence。生命周期复用要先在依据中证明，再选实际同时存活峰值；不同资源分别登记，不相加容量。证据须说明目标 SoC/编译配置、容量来源、tile 索引及缓冲类型；已有 kernel 的最大 block 宽度不能作为容量证据。

预算 fit 只校验调用者给定的算术，不证明资源清单完整或编译后无 spill。所有相关资源、同步和并行度未核实时不填 on_chip_feasible。`outputs/resources` 缺省保持部分输入兼容，但不可得到 verified/优先级分数；数组类型错误或未知字段报错。

直接复用已有 API 时，资源项可填 `kind=existing_api`，用 `api` 标明实际入口，`evidence_ref` 记录适用版本、设备、输入与启用条件，`validation_ref` 引用目标 shape 和图模式的成功运行记录。此项不填容量、缓冲和保留空间，避免猜测闭源内部资源；脚本只核对声明与文件引用，不把运行成功解释为无 spill。尚无运行证据时仍 needs-evidence，先做不改模型的接口探针补证。新增 kernel 或缓冲仍使用默认 `kind=tile` 的资源预算。

## 数值来源

为每个已填数值在 `provenance` 中用完整字段名登记来源：`baseline.kernel_us`、`context.calls_per_step`、`operators.<实例ID>.launch_us`、`estimate.fused_launch_us`、`estimate.effective_gm_bandwidth_gbps`、`estimate.extra_device_us`。记录包括：

```json
"estimate.extra_device_us": {
  "kind": "estimated",
  "evidence_ref": "cost-model.md",
  "method": "resource_model",
  "implementation_match": true
}
```

`kind` 为 measured / estimated / historical；`method` 说明计时或估算方法，`evidence_ref` 指向已有依据。`implementation_match=true` 表示已核对实现、shape、负载及计时口径匹配。基线时间、频次和原操作 Host 下发只接受 measured；融合下发、有效带宽及成本可为有依据的 estimated。历史数据、实现不匹配或缺来源的值保留展示，但不进入相应计算，不评分。不要将历史片段的 kernel 均值拼成当前链条基线。

额外成本的 method 限 `isolated_measurement`（隔离新增工作实测）或 `resource_model`（资源/同步等成本模型）；具体方法和假设写在证据中。净耗时下降不证明额外成本为零，没有独立依据就省略 extra_device_us。脚本校验声明，无法判别虚假实测声明，结论仍需检查原始记录。示例中的数值和 example-only 文件均为演示，不能复制成当前证据。

## 张量流量

每个 `intermediates` 项表示一块独立存储或有证据的互不重叠字节区域，重叠别名必须合并，不能重复计数。`after` 是链内生产者；`consumers` 列出完整读取该区域的链内算子一次；`external_consumers` 列出读取该区域的链外消费者 ID；`is_graph_output` 和 `preserve_write` 明确该区域的输出与其他必须物化情况（调试/状态/别名等）。后两项和消费者字段都须显式提供，未知时不计该区域的节省量。脚本不验证区域是否重叠，调用者须在证据中保存范围、读取者和物化要求。

```text
可消除读取次数 = 链内消费者数（假设 tile 内转发可行）
可消除写入次数 = 有链内读取且没有链外消费者、图输出和保留写要求时为 1，否则 0
节省字节 = bytes × (可消除读取次数 + 可消除写入次数)
```

外部消费者的读取不计入节省，保留输出写回。脚本假设每个链内消费者一次逻辑完整读取，不处理多次访问、部分切片、L2 命中和别名推导；不满足时先缩小范围/补精确设计，不能以此数字宣称实测带宽收益。`intermediates: []` 可表达无中间流量收益的独立操作合并，省略整个字段则表示流量证据未知。

例如 BF16 packed Q/K 各 1024 元素，两个 norm 分别只读 Q 或 K：拆成两个 2048 B 区域，各有一个内部消费者且无保留写，合计节省 `2048×2 + 2048×2 = 8192 B`。将整个 4096 B 区域填两个消费者会错误得到 12288 B；这违反完整读取假设，不能称为可信上界。packed V 若对外保留则不计其写回节省。必须再与原始/融合逐项读写差额核对。

## 收益与排序

以下设备公式只表示“逻辑中间访存消除减去输入的额外成本”的条件估算，不是通用设备性能预测。它不自动估计计算消除、计算与访存重叠或模型收益；这些在源码证据/开发简报中单独分析。Host 和设备节省保留负值，表示预计退化；即使另一项为正，也须测量后再决定。

`operators[].launch_us` 是一次调用的 Host dispatch 开销，不是 profiler 的 kernel device duration。`estimate.fused_launch_us` 是候选融合后的下发开销假设，必须在简报解释依据。`effective_gm_bandwidth_gbps` 使用十进制 GB/s、目标设备有效带宽；`extra_device_us` 是寄存器压力、同步、重算等预计额外稳态设备成本，显式 0 也需要依据。JIT/编译时间单独记录，不混入稳态。

```text
Host 节省 = sum(launch_us) - fused_launch_us  # 保留负值，表示下发退化
GM 时间项(µs) = 节省字节 / (有效 GB/s × 1000)
设备净节省 = min(GM 时间项, baseline.kernel_us) - extra_device_us
排序代理值 = max(Host 节省, max(0, 设备净节省)) × calls_per_step
score = 100 × 排序代理值 / (排序代理值 + 10 µs/step)
```

10 µs/step 仅是分数缩放常数；60/35 是实验顺序分档，不是采用门槛。Host/设备可能重叠，因此不相加。该代理值没有刻画关键路径，既不保证收益上界也不保证下界，不能换算预期 E2E 百分比；跨 workload 的分数不可直接比较。设备净节省为负或预计融合后的 Host 下发更慢时，脚本记录 risks 并将 decision 设为 measure-first，即使分数较高也不能覆盖该风险。高分仅用于选择待实测候选，不封杀低分/未知候选；结合关键路径占比、证据置信度、实现成本与现有模型候选台账决定顺序。
