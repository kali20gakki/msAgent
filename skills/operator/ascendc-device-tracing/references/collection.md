# 采集与导出

在可运行目标 workload 的环境中，沿用工程的构建和启动命令。先用一个已知正确的小输入确认探针和回收，再扩大采集范围。核对 CANN 环境、设备可见性和动态库加载路径。

## 生成 Chrome Trace JSON

以下为通用命令模板，将 `skill_dir`、`kernel_source_dir`、`output_dir` 设为实际目录。将 `target_entry` 改成 collector 登记的入口名，`target_workload.py` 改为可实际运行并回收记录的用例；也可以使用原生二进制或推理 worker 启动命令。

```bash
trace_cli="$skill_dir/scripts/stage_trace.py"
python3 "$trace_cli" run -o "$output_dir/trace.json" \
    --source "$kernel_source_dir" --max-launches 1 --op target_entry -- \
    python3 target_workload.py
```

- `--source` 指向实际参与设备编译且包含打点的 C/C++ 源码树。打点分布在不同目录时，选涵盖它们的源码根并排除其他版本。新增文件扩展名时，核对扫描器的支持列表。
- `--op` 匹配登记的入口名子串。随包 Host 采集器在每进程保留前 N 次匹配调用，预热命中也计数。按实际预热计划选采集上限，或由框架限制采集窗口。
- 运行器传入采集环境变量并等待目标命令结束。目标进程必须在真实 worker 中完成 flush，再让启动命令退出。命令失败时保留退出状态，已有记录可部分导出。命令成功但无有效区间时返回 2。

原始目录名为 `<JSON 文件名去掉后缀>_records_*`，其中包含 `point_map.json`、`run_status.json`、紧凑二进制及可选的 `pid*_status.json`。保留原始目录可在 CPU 环境重导出，运行退出状态会随原始目录保留。

```bash
python3 "$trace_cli" parse "$raw_dir" -o "$output_dir/trace-reexport.json"
```

## 检查真实结果

```bash
python3 "$skill_dir/scripts/check_trace.py" "$output_dir/trace.json" \
    --op target_entry --stage kernel --stage compute_issue
```

改用实际阶段名称。检查返回码和 `otherData.diagnostics`。按 `pid`、`tid`、`args.rank`、`args.launch` 对照执行日志，确认目标阶段出现在预期的 launch、rank、设备及 AIC/AIV 泳道，并检查用例正确性。用 Perfetto 打开生成的 [Chrome Trace JSON](https://perfetto.dev/docs/getting-started/other-formats#chrome-json-format)。

普通探针的 `ts`、`dur` 以微秒记录，时差反映 scalar 到达探针的时间，其中含插桩开销及中间等待。不同进程和设备使用独立时间起点。最终性能应在关闭插桩的构建上测量。

| 现象 | 优先核对 |
| --- | --- |
| 原始目录没有有效记录 | 实际加载的 Host/kernel/扩展版本、执行分支、过滤名、采集窗口、worker flush 和真实 stream |
| 只有 `kernel` 或出现未知标签 | 当前执行分支是否经过目标阶段，编译时源码与扫描目录是否一致 |
| 只剩最后一次调用或出现重复记录 | workspace 在 executor/graph 中的复用，以及快照与下一次 launch 的先后关系 |
| dropped 或未配对 | 提前返回路径和 B/E 的 index。容量不足时先抽样，再按需[扩容](operator.md#按需扩展每核容量) |
| 核数、时长或泳道异常 | block 编号、槽范围、编译架构、计数器频率及 stream |

带诊断的 JSON 可用于排障，验收时以重采结果及目标 workload 的验证为准。
