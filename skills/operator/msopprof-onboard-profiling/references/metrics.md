# 上板逐核指标

在同一算子结果目录中，用 `block_id`、`sub_block_id` 和核类型关联各组 CSV。AIC 对应 Cube，AIV 对应 Vector。先核对机型和实际表头，再按目录中的 `platform_headers`、`platform_details` 和 `na_conditions` 查询列名、单位、公式与依赖。[指标字段目录](../assets/metric-catalog.json)

任务耗时取 `OpBasicInfo*.csv` 的 `Task Duration(us)`，逐核时长取指标行的 `aic_time(us)` 或 `aiv_time(us)`。MIX 的 Cube 和 Vector 活动可以重叠。原始比值如 `0.5` 表示 50%，带 `(%)` 的列按百分数读取。分别保留有效零值、`NA` 和缺失列，缺失原因按平台、采集项和字段依赖判断。

## ArithmeticUtilization

`ArithmeticUtilization*.csv` 记录 Cube、Vector 的活跃周期占比、指令数和平台支持的算量字段。结合对应核的总周期、活跃占比和指令数判断各 Block 的计算负载。A2/A3 有按精度统计的占比和算量。A5 的 SIMD VF 和 SIMT VF 占比分别读取 `aiv_vec_vf_ratio` 和 `aiv_vec_simt_vf_ratio`，分母为该 AIV 的总周期。

## Memory

`Memory*.csv` 覆盖主存读写、AIC L1、AIV UB、MTE 指令和通路带宽利用率。先确认通路方向，再结合搬运量和统计时长读取平均带宽。MIX 带宽可能采用任务级时长，反算前按平台和采集模式核对字段分母。A5 的 GM → UB 计数按字段公式扣除 DCache 修正项，修正后的负值截为零。A2/A3 的 `L1_to_GM` 估算列引用时保留估算标记。

## MemoryL0

`MemoryL0*.csv` 的专用带宽列适用于 AIC，覆盖 L0A、L0B 读写及 L0C 与 Cube 的数据通路。比较时对齐通路、统计时长和频率，再与 Cube 活跃时间及 MTE 搬运量对读。

## MemoryUB

`MemoryUB*.csv` 的专用带宽列适用于 AIV。A2/A3 查看 Vector 与 Scalar 访问 UB 的带宽，A5 查看 Vector 与 GM 相关通路。A5 的 `aiv_ub_read_bw_gm(GB/s)` 表示 UB → GM，依赖当前 Block 的有效动态插桩搬运记录。`aiv_ub_write_bw_gm(GB/s)` 表示 GM → UB。

## L2Cache

`L2Cache*.csv` 按 AIC 和 AIV 分别记录读写命中。A2/A3 的读统计汇总 R0 与 R1，命中率分母还包含分配和未分配缓存行的未命中计数。A5 的读写命中率分别用近端与远端命中数之和除以该方向的近端与远端命中、未命中及 Victim 计数之和。需要跨核汇总时，以同口径的总命中数和总请求数计算。

## PipeUtilization

`PipeUtilization*.csv` 记录各 Pipe 的活跃时长、活跃占比、指令缓存未命中率及可用的等待或活跃带宽。活跃带宽使用对应 Pipe 的活跃时长作为分母。A2/A3 的部分 MTE 活跃带宽依赖 `MemoryDetail` 的搬运记录。要定位忙碌区间、空档和 Pipe 重叠，可关联同一采样核的流水。[流水读取](timeline.md)

## ResourceConflictRatio

`ResourceConflictRatio*.csv` 记录 Cube、MTE 或 Vector 的冲突及等待。比例使用对应核的总周期作为分母。A2/A3 可检查 Vector Bank、Bank Group 和资源冲突。A5 可检查 STU、LDU 和 SFU 冲突，其中 `aiv_vec_sfu_cflt_ratio` 汇总 SFU 读写、读读、写写和读改写冲突周期。结合该核的耗时和相关 Pipe 的活跃区间判断影响。
