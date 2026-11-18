---
name: model-profiling-analysis
description: 在 Ascend 模型稳态负载下采集整网 profiling，逐 rank 离线解析和校验，并分析计算、通信、搬运及 Host 瓶颈，形成带真实 shape 的热点清单。
---

# 整网 profiling 采集与瓶颈分析

输入：指定实现的健康服务、profiler 输出位置、冻结负载形状/窗口、资源、预算及已有 profile。输出：manifest、逐 rank 解析件、完整性报告、瓶颈证据和热点清单。模型起停由 vllm-model-service 执行，持续供载使用 aisbench-model-benchmark，选热点后源码归因由 hotspot-op-attribution 执行。此技能不决定模型循环停止。

## 1. 采集准备与窗口

确认启动时启用了本机 vLLM/torch_npu 支持的 profiler 配置，输出在本次可写目录。核对栈版本、卡/rank/TP 布局、模型/实现指纹和固定负载；复用已有数据须全部匹配，缺 rank 不当完整画像。

每种冻结负载独立采集。典型分析可覆盖 decode 和 prefill（如 128/128、2048/512），但它们只是示例，不能覆盖本次真实形状。窗口通常 30–120 秒、不得超过 300 秒；明确的冻结窗口优先，无法执行则报告原因。pressure-time 覆盖窗口与实际爬坡/停止余量（常用窗口+30秒），启动前核剩余预算及磁盘。

先请求预热排除 JIT，再用已装载 aisbench-model-benchmark 的 gen_aisbench_cmd.py --mode pressure 持续供载。记录负载 PID/PGID，确认并发进入稳态；不能把固定等待等同达峰。随后：

```bash
curl --fail -X POST http://<host>:<port>/start_profile
# 记录实际开始，在稳态窗口内持续采集
curl --fail -X POST http://<host>:<port>/stop_profile
```

即使异常，也在 finally 尝试停止本次已开启采集并结束本次负载，保存 HTTP 错误和实际窗口。采集必须完全处于持续流量区间，不能负载已结束仍记成功。

## 2. 离线解析与交付校验

stop 后等待实际文件落盘。torch_npu 服务 daemon 内可能不能解析，每 rank 使用带 torch_npu 的独立 Python：

```bash
python -c "from torch_npu.profiler.profiler import analyse; analyse('<明确的本次 ascend_pt 目录>')"
```

大数据解析可能耗时很长，记录 PID、日志和完成/失败信号，按剩余预算跟踪；目录出现不等于解析完成。一般核对预期 rank 的 ASCEND_PROFILER_OUTPUT/trace_view.json、op_statistic.csv、kernel_details.csv，按版本补充 DB、operator_details、通信与 step 文件。某些 prefill/版本只生成时间线级 trace_view、api_statistic、task_time：按实际采集能力在 manifest 声明 timeline_only 及依据，不强行判为采集失败，也不假造算子表。算子统计由同一实现的 decode 画像或其他真实数据补齐；若目标 prefill 热点仍缺可归因 shape/算子数据，明确分析限制并补采。所有期望件均检查非空、关键列、时间范围、解析错误、体积/行数异常和 rank 截断，不能仅信退出码。

manifest 记每负载/rank 的原始与解析路径、版本、实现 hash、设备/rank、真实窗口、负载配置/hash、命令、原始日志与校验结果；只引用本次文件，不误取上次目录。原始件保留，不执行旧“只留两轮”自动清理。

## 3. 全局分析与热点交接

先轻量 CSV、再按需 DB/Timeline。优先实际装载的 msprof MCP 按真实 schema 查询；无该工具时仅解析授权数据，不杜撰调用。按问题读取已装载的 ascend-profiler-data-validation、ascend-profiler-db-explorer、ascend-computation-analysis、ascend-communication-analysis、ascend-schedule-analysis、ascend-msprof-analyze-cli；需要采集适配时读 ascend-profiler-collect-adaption。多 rank 问题再使用已装载的快慢卡分析能力。

1. 先读 ascend-profiler-data-validation 校验数据，再按单卡/多 rank 路由。单卡先全局计算/通信/Host 概览；多 rank 先用 ascend-msprof-analyze-cli 生成集群时间/通信/快慢卡概览，按 ascend-cluster-fast-slow-rank-detector 定位慢 rank/慢链路，再钻取对应 rank 的计算、通信或下发。advisor 作为交叉核验，不以 Top1 kernel 替代全局分析。对齐 step/时间窗、有效 rank 和单机/多卡语义，区分 computing/communication/overlap/idle/Host。核对分母，重叠区间不能直接把耗时求和当墙钟比例。
2. 计算热点看总耗时、调用次数、单次耗时、形状和长尾。op_statistic 可能不含通信，需结合 kernel_details 的 COMMUNICATION 行与通信/Timeline 文件；不能仅凭一个表宣称通信占比为零。
3. 区分计算、访存、搬运、通信等待、下发/同步、调度与内存问题。给数据源、字段、反证、置信度和待补项；不把 Top1 耗时直接当根因。
4. 按总影响与可落地性形成热点清单，保留原始 kernel 名、shape/dtype/stride、次数、总/均值/最大时间、stream、逐 rank 分布、来源文件与行/查询。轻量件缺 shape 时深挖授权 DB/真实调用，不拿 smoke shape 补造。
5. 交给 hotspot-op-attribution 做三来源能力映射、源码定位和单候选准入。通信通算融合/卡间流水、搬运浪费不能预排除；纯策略/Host 等问题标明可移交方向。

输出 analysis.md 与 hotspots.json（角色内部件），记录未分析 rank、缺件和解析推演。只有修改实现后重新采集，才可声称热点分布已变化；单算子 msOpProf 另由 msot-msopprof-operator-profiler 执行。

需要按模型阶段/forward step 解释耗时、排除 prefill/compile 热身或比较两个 run 时，读取 model-profiler-breakdown，使用其 decompose.py、db_query.py、compare_runs.py 及场景资源。输出 breakdown.json、HTML、逐 step 明细及置信度。框架/场景来自冻结输入；缺少 MSTX/锚点时披露未覆盖阶段，不能把未知时间硬归入计算。compare_runs 的 XLSX 输出另需 openpyxl，核心拆解仅使用标准库。
