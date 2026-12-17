# 融合候选配对性能记录

本文件规定融合候选的双侧配对计时记录，正确性与测试覆盖见[验证矩阵](design-guide.md#验证矩阵)。

- 原链和候选使用同一 harness，计时包含相同输入到全部最终输出的完整操作边界，不能混用模型 trace 均值、独立 profiler replay 与 eager 墙钟。
- 图回放先使用变化后的输入执行 replay，同步后再核对输出；捕获成功或回放前比较不能证明 replay 正确。
- 算子收益与模型收益分别报告。服务 worker 的加载指纹、实际 dispatch、fallback 和生产图模式须在模型对照中确认，微基准通过不代表模型已采用。

在本轮证据目录保存 `paired-performance.json`，供 implement 提交及状态链重放读取。baseline 与 candidate 必须使用相同计时口径；融合后的 kernel 组成允许不同。

```json
{
  "schema_version": 1,
  "candidate_id": "当前候选ID",
  "baseline": {
    "implementation": "原实现指纹",
    "protocol": {
      "hardware": "设备",
      "software": "软件栈版本",
      "shape": [8, 5120], "dtype": "bf16", "stride": [8192, 1],
      "graph_mode": "graph_replay", "timing_method": "npu_event",
      "scope": "完整原链与全部输出",
      "warmup": 10, "repeats": 100,
      "allocation": "图捕获时分配，计时仅 replay",
      "synchronization": "同 stream 事件覆盖全部 replay"
    },
    "samples_us": [12, 13],
    "evidence_refs": ["rNN/tuning/candidate/raw-paired.json"]
  },
  "candidate": {
    "implementation": "候选实现指纹",
    "protocol": {},
    "samples_us": [8, 9],
    "evidence_refs": ["rNN/tuning/candidate/raw-paired.json"]
  }
}
```

`candidate.protocol` 应复制本次 baseline 的完整 protocol。至少保留两组有效样本；样本数、形状、设备、图模式、计时边界、分配、预热和同步必须相同。原始记录与处理命令一并保存；若扣除空图耗时，双方必须同法处理并保留原始值。

```bash
python <skill>/scripts/check_paired_performance.py paired-performance.json --evidence-root <evidence_dir>
```

校验器核对必填字段、样本数量和证据文件，并从样本计算中位数、节省时间和加速比。它不验证计时数据是否真实，也不能替代对 harness 与原始日志的检查。implement 的 `results.local_performance.paired_performance` 指向该 JSON，路径和内部 evidence_refs 均相对 `<workspace>/evidence/`。将两侧中位数填入 baseline_us、candidate_us。常规 evidence_ref 仍相对工作区。candidate_id 必须与本轮 plan 的 selected_opportunity_id 一致。只有正确性通过且性能测量有效后，才进入模型对照。
