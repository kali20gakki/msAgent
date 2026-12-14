# msOpProf 上板采集

## 确认输入与能力

确认应用路径、运行目录、参数、目标 NPU 与算子筛选条件。配置输入使用引用已编译算子 `.o` 的 JSON。应用和 `--config` 按实际输入二选一。查本机 `msopprof --help` 或 `msprof op --help`，档位使用本机支持的 `--list-sets` 查询。

档位、参数组合与重放支持以本机帮助为准。采集项与产物的对应关系见 [上板摘要与专项数据说明](summary.md)。

## 按问题选择采集项

| 问题 | 采集项 |
| --- | --- |
| 算子名、设备及任务耗时 | `BasicInfo` |
| 逐核计算、访存、流水利用率和冲突 | `Default` |
| 计算、带宽上限和实测点 | `Roofline`，参考版本同时包含 `Default` |
| 核间负载或缓存访问详情 | 分别用 `Occupancy` 或 `MemoryDetail` |
| 源码和指令热点 | `Source`，源码行映射需对应构建的调试信息 |
| A5 Pipe 活跃区间、上板指令时序 | 分次采集 `PipeTimeline` 和 `InstrTimeline` |
| A5 SIMT 等待热点 | 本机支持的 `PcSampling` 拼写 |

`--set` 与显式 `--aic-metrics` 或 range 重放互斥。Kernel 重放默认按目标 Kernel 执行。Application 重放重跑整个应用，需要确认应用适合重复运行。Range 重放需要匹配的 MSTX 区间和 `--mstx=true`，支持项随平台而异。

## 命令示例

从应用正常运行的工作目录执行，替换应用、筛选和输出路径。

```bash
msprof op --aic-metrics=BasicInfo --kernel-name='Add' --launch-count=1 \
  --output=./out_basic ./execute_add_op
```

配置输入的示例。

```bash
msprof op --config=./add_test.json --aic-metrics=Roofline --output=./out_roofline
```

采集后用落盘的 `Op Name` 和 `Device Id` 核对目标，并检查该指标的实际文件和有效记录。退出码为零但目标未命中、指标文件缺失或数据为空时，记录具体原因和已有日志。[上板摘要](summary.md#查算子任务摘要)

上游资料见 [msOpProf 使用指南](https://gitcode.com/Ascend/msopprof/blob/6a12f17235dca12d62d632ab5e5117c76cb3bd44/docs/zh/user_guide/msopprof_user_guide.md)。
