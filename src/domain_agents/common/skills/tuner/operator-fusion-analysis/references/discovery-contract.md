# 三条候选发现路线

本入口读取已有画像和明确指定的源码文件，不采集、不启动模型、不修改源码或框架状态。输出仅是线索；三路都不证明张量依赖、bound 或收益。

| 路线 | 脚本实际完成的工作 | Agent 接下来做什么 |
| --- | --- | --- |
| pattern | 用结构化六类模式卡的分类、源码搜索词、已有融合标记输出文件/行号；保存未命中原因和逐目标类别耗时 | 核对实际执行分支、具体操作实例、已有融合 dispatch |
| timeline | 适配 CSV/trace，按目标、rank、device、stream 排序分段，提取重复小操作子链 | 按代表事件定位源码，追踪是不是同一张量及所有消费者 |
| hotspot | 接收 Kernel 已选热点及其证据，不按名字猜源码 | hotspot-op-attribution 闭合加载链，再沿输入输出变量分析融合范围 |

## 输入与运行

从 [输入示例](../assets/discovery-manifest.example.json) 建立 `discovery-manifest.json`，只填写已取得的信息。路径相对 manifest；支持绝对路径。`targets`、`source_files`、`selected_hotspots` 均可缺省；缺少某路输入会报告 unavailable/not-supplied，不表示没有融合机会。不要将示例的身份/图模式当实测。

```bash
python <skill>/scripts/discover_fusion_candidates.py \
  --manifest discovery-manifest.json --output-dir fusion-discovery
```

`targets[]` 必须明确 `target`（host/容器身份）、`rank`、`device`、`format`、`path`。可选 `phase`、`graph_mode`、绝对微秒窗口 `window_us: [start,end]`。同一 target/rank/device 只选择一种任务来源；CSV 和 trace 可分别运行交叉核对，不能叠加计数。实现指纹和负载引用保存在 manifest 顶层，脚本不验证其与服务匹配，Kernel 必须先核对。

- `kernel_details.csv`：必需 Name、Start Time(us)、Duration(us)、Stream ID（或 Stream Id、Stream_id）；可读 Device_id、Type、Input Shapes、Input Data Types、Input Formats 及上下文列。
- `trace_view.json`：接受数组或 traceEvents 对象；流式解析并校验完整 JSON。通过 Ascend Hardware 的 process_name、Stream N 的 thread_name 或 Physic Stream Id 识别设备任务。一个目标文件须只有一个硬件进程，rank/device 由报告提供。仅 CPU、截断或非法设备时间时报 unavailable。
- 个别任务缺 stream 时，保留其时间和原始位置，作为本 rank/device 各队列的切分边界，覆盖信息记录 `missing_stream_events`。选定范围内没有任何已知 stream 的任务时，该时间线路线不可用。
- DB：尚无版本适配器，显式不支持。先由 profile-agent 导出 CSV/完整 trace。
- `source_files[]`：显式列源码 `path` 及可选 `context`，只读常见代码后缀；不递归扫描环境或凭据。文件内关键词同时出现仍只是检索线索，不能认为在同一函数/分支，不能因出现 fused 标记就自动排除。
- `selected_hotspots[]`：复制热点的 `id`、必要 metadata 和 `evidence_refs`，不改写私有 hotspots.json。无源码时保留待归因，不要求先找到源码才能登记。

参数：min_repeats≥2，max_ops=2..12，max_hints=1..200，gap_us≥0；默认2/6/20/100。参数只控制枚举规模，不是硬件收益阈值。

## 时间线的边界和统计

只在同队列内提取。通信、同步、未知任务、大 GEMM/Attention、step/model/context/graph/phase 改变、时间重叠和长空闲间隔均断开。大计算只保留为前后定位信息，不自动纳入融合范围。不同 step 可累计同类片段，但不会跨 step 拼链。

保留精确名称和 shape/dtype/layout，缺 metadata 与已知 metadata 分开。时间用 Decimal 解析，大时间戳减队列起点后输出代表区间。重复次数和设备 duration 逐队列统计，不产生 calls_per_step、Host 下发或模型收益。包含关系仅描述所保存代表实例，候选重叠耗时不能相加。名称分类规则有版本，未知名称不作为小算子放行。

输出 `fusion_hints.json`：manifest、规则/解析器版本、参数、逐输入覆盖和错误、三路状态、线索、尚未合并 ID；`summary.md` 是供 Agent 选择的摘要。每条 timeline 线索含队列、操作 metadata、次数、各操作累计设备耗时、最多3组原始事件/行号及前后任务。所有线索固定 `dependency_status=unconfirmed`。

## 三路汇合与开发交接

Agent 的核查顺序为 hotspot → pattern → timeline。脚本一次产生三路提示不表示调用链已定位；先定位选中热点，再检查该范围的模式，最后回查重复片段补充遗漏。在 `source-evidence.md` 记录每条路线的检查状态、原因和证据引用；无输入记录原因，不扩展现有热点工作账。分析产物统一放本轮 `tuning/<candidate-id>/`，命令记录可合用 run.log。

不要只按名字、shape 或模式名合并。Agent 确认具体操作实例及替换范围相同后，可写 `confirmed-boundaries.json`：

不同实现版本或 original/historical/fused 对照段即使替换范围相同，也不是同一操作实例。分别保存各组候选与来源；跨组关系只写在对照说明，不塞入同一候选的 discovery_sources。

```json
[
  {
    "hint_ids": ["pattern-实际ID", "timeline-实际ID", "hotspot-实际ID"],
    "operation_instances": ["model.py:forward:activation", "linear.py:apply:quant"],
    "boundary": ["input=activation_input", "output=int8,scale", "phase=decode", "target=host/rank0", "shape=实测shape"],
    "evidence_refs": ["source-evidence.md#实际调用与范围"]
  }
]
```

再次运行同一命令并加 `--confirmed-boundaries confirmed-boundaries.json`，生成保留多来源的 `candidates`，原 hints 仍保留。不同目标/shape/分支应在实例身份与 boundary 中区分；脚本校验引用但不证明调用者声明。未合并线索不丢弃，合并后也不设 dependencies_verified。

Kernel 在 `source-evidence.md` 记录 hint/candidate ID、`discovery_sources` 和操作范围；随后填写 chain.json，运行 fusion_candidate.py，再交 development-brief.md，并在框架候选账的 `pre_edit_analysis` 引用分析产物。纯热点入口、GEMM前后处理、并行分支和跨 stream 通算融合仍可分析，不受时间线小片段规则限制。
