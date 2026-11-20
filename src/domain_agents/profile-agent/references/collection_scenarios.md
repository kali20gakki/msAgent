# Profiling 典型场景与采集策略

## 1. 通用原则

1. **Workload 固定**：使用输入契约指定的 Workload、部署和环境信息；不自行更改输入/输出长度、并发、请求速率或服务配置。
2. **最小充分采集**：先复用已存在且覆盖目标的 Profiling 数据；需要新采集时，默认 `ProfilerLevel.Level1`、短窗口、关闭非必要额外选项。
3. **覆盖优先于时长**：采集窗口应包含足以回答目标问题的有效事件；优先在稳定运行阶段截取几秒级窗口，但不把固定秒数当成强制条件。窗口太短、没有目标事件或有效 Step 不足时，按需延长。
4. **先分析再补采**：第一轮数据能回答问题则直接分析；只有明确缺少某类证据时才进行补采，不默认连续执行所有场景。
5. **能力以运行版本为准**：核对目标 `torch_npu`、vLLM、vLLM-Ascend 的实际支持项。区分 Agent 期望配置与已启动服务实际生效的配置；不可动态修改的选项不得假装通过 Start/Stop API 生效。
6. **单机多 Rank**：根据目标判断是否需要多个 Rank；通信与负载不均衡分析应验证所需 Rank 的数据覆盖和可比窗口。本阶段不设计多机采集。
7. **避免干扰**：Profiler 采集存在开销，不用采集期间的服务延迟、吞吐直接替代未采集 Profiling 时的 Benchmark 结果。

## 2. 默认采集基线

| 选项 | 默认策略 | 按需开启/调整的条件 |
| --- | --- | --- |
| `profiler_level` | `Level1` | 需要额外 CANN Runtime 等数据且 Level1 证据不足时，考虑 `Level2` |
| `with_stack` | `false` | 需要追溯算子到 Python / 框架调用位置 |
| `record_shapes` | `false` | 需要分析算子输入 Shape、不同形状下的表现或对应调用模式 |
| `profile_memory` | `false` | 需要算子内存分配、释放或占用证据 |
| `with_modules` | `false` | 需要模块级调用层级，且当前版本支持 |
| `with_flops` | `false` | 默认不依赖该字段；有可靠版本支持和明确分析价值时另行确认 |
| 采集窗口 | 短窗口 | 以目标事件覆盖充分为准，必要时延长或更换允许的采集时机 |

以上是 **期望采集策略**，不是 vLLM-Ascend 所有版本都可直接传入的统一 JSON 配置。特别注意：vLLM 的 `torch_profiler_with_stack` 在部分版本默认是 `true`，应显式关闭并确认生效，而不是依赖框架默认值。

## 3. 典型场景

| 场景 / 分析目标 | 第一轮采集 | 需要补充证据时 |
| --- | --- | --- |
| 整网算子热点 | Level1、短窗口；优先获取算子/kernel 耗时与次数 | 需要 Shape 时启用 `record_shapes`；需要重复阶段时扩大窗口 |
| Prefill 算子性能 | Level1；若能识别 Prefill 则截取包含该阶段的窗口 | Shape 分析启用 `record_shapes`；必要时细化关联 |
| Decode 算子性能 | Level1；优先覆盖多个连续的有效 Decode Step | 需要 Shape 时开启 `record_shapes`；Step 不足时适当延长 |
| 算子调用来源 | 首先使用已有 Level1 数据确认关注算子 | 再启用 `with_stack`，采集更短的定向窗口 |
| 通信性能 / Rank 不均衡 | Level1；核对通信相关 Rank 数据及窗口 | 扩大到必要 Rank / 通信域 |
| 内存问题 | 首先检查已有内存证据是否足够 | 有明确内存问题时启用 `profile_memory` |


## 4. 窗口选择与补采决策

### 初次采集

- 基于目标选取最小必要采集范围，尽量避开服务启动、首次编译和无关流量（若无法避开则记录）。
- 优先采集一个短且有代表性的窗口；若目标为 Decode，检查是否确实覆盖了多个 Decode Step；若目标为 Prefill，检查是否包含相应事件。
- **开窗先于负载**：`start_profile` 全部成功后才发负载，负载完成后 `stop_profile`；不得以负载进程的 stdout 标记对齐 `start_profile`——管道块缓冲可让标记滞后数十秒，窗口落在空闲引擎上＝空采集（kernel_details/op_statistic/step_trace_time 缺失）。
- 如果服务只支持粗粒度 Start/Stop，则通过现有接口控制采集，不推断其能够准确按阶段过滤。
- 完成后先检查实际采集数据、Rank、有效事件和工作负载阶段，再进行分析。

### 何时补采

仅当同时满足以下条件，才考虑再采集：

1. 当前证据不能回答一个具体问题；
2. 能明确指出下一轮缺少的字段、事件、Rank 或有效窗口；
3. 新采集可在**不改变固定 Workload**的前提下获得上述证据；
4. 采集能力与执行权限允许。

补采策略优先级：**延长或调整允许的采集窗口 → 增加必要 Rank/事件覆盖 → 开启 `record_shapes` / `with_stack` / `profile_memory` 等特定选项 → 在确有必要时升级 Level2**。这是一条默认指导顺序，不应机械执行：如果缺少的是调用栈，就直接提出 `with_stack` 需求。


## 参考

- 昇腾 `torch_npu.profiler.ProfilerLevel` 文档：<https://www.hiascend.com/document/detail/zh/Pytorch/730/apiref/torchnpuCustomsapi/docs/context/torch_npu-profiler-ProfilerLevel.md>
- 昇腾 PyTorch Profiler 参数文档：<https://www.hiascend.com/document/detail/zh/Pytorch/720/apiref/torchnpuCustomsapi/context/torch_npu-profiler-ExportType.md>
- vLLM-Ascend Service Profiling Guide：<https://docs.vllm.ai/projects/ascend/en/main/developer_guide/performance_and_debug/service_profiling_guide.html>
- vLLM ProfilerConfig：<https://docs.vllm.ai/en/latest/api/vllm/config/profiler/>
