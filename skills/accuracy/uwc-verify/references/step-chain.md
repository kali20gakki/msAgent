# 训练 step 间权重 offload / resume 检查

## 为什么需要

RL 训练经常在 rollout 和训练之间把训练侧参数换出到 CPU，下一步训练开始前再换回
NPU。如果搬运、反序列化或缓冲区复用改写了权重，训练 loss 可能只是轻微漂移，很难
和模型计算误差区分。

`uwc-verify` 原有的五项检查覆盖“训练权重 → vLLM 推理”的同步链路，但不覆盖训练
step 内部的 offload / resume。这个可选检查把这条链路单独隔离出来。

## 三个采样点

运行时设置 `UWC_ENABLE=1` 和 `UWC_STEP_CHAIN=1`，跑正常训练命令即可。钩子只在
主 rank 写文件，每个 `(step, point)` 只采一次。

| 点位 | 时机 | 回答的问题 |
|---|---|---|
| `A_pre_offload` | `optimizer_step` 返回后 | 优化器更新后的权重是什么 |
| `A_offload` | `engine.to("cpu")` 返回后 | 搬到 CPU 后有没有被改写 |
| `B_resume` | `engine.to("npu"/"cuda")` 返回后 | 搬回设备后有没有被改写 |

输出目录：

```
<UWC_DUMP_DIR>/stage6_step_chain/
  A_pre_offload_step0_rank0.pt
  A_offload_step0_rank0.pt
  B_resume_step0_rank0.pt
  *.json
```

## 比较命令

```bash
python scripts/uwc_step_chain.py --dump-dir /path/to/uwc_dump --step 0
```

默认阈值 `atol=1e-3`；如果要严格证明逐位无损，加 `--exact`：

```bash
python scripts/uwc_step_chain.py --dump-dir /path/to/uwc_dump --step 0 --exact
```

产物：

- `stage6_step_chain/report.json`
- `stage6_step_chain/report.md`

退出码：`0` 通过，`1` 有数值不一致，`2` 快照缺失、快照读取/解析失败或报告写入失败。
`--allow-missing` 可以把“快照缺失”降级为 `0`，但仍会在报告里标 `partial`；读取/解析/
写入失败不受 `--allow-missing` 影响，始终返回 `2`。

## 三组比较怎么读

| 比较 | 通过意味着 | 失败优先查 |
|---|---|---|
| `optimizer_to_offload` | 搬到 CPU 不改变权重 | offload 的拷贝、dtype 转换、序列化 |
| `offload_to_resume` | 搬回设备不改变权重 | resume 加载、缓冲区复用、原地覆盖 |
| `optimizer_to_resume` | 整个 step 边界无损 | 前两项都通过但这项失败时，查跨 step 保存/恢复 |

## 限制

- 只覆盖 Megatron 引擎类里定义了 `optimizer_step` 和 `to` 的路径；FSDP2 或其他
  引擎需要把对应模块加入 `CORE_TARGETS`，并确认方法名。
- 如果训练脚本用自定义函数完成 offload/resume，而不是 `engine.to(...)`，钩子不会
  触发；此时按 `step-chain.md` 的采样点手动调用 `stage6_step_chain_collector.collect`。
- 快照是 CPU 全量权重，大模型会占较多主机内存；建议只采一个 step，或按层过滤
  （当前脚本不自动过滤，保持“全量证据”优先）。
- 该检查不判断权重“应该是什么”，只判断搬运前后是否一致；权重更新是否正确仍由
  loss、梯度和训练回放检查负责。