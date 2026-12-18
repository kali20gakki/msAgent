# 常见问题排查

## 1. 所有打点都落在 SCALAR

**现象**

`trace.json` 中所有手动区间都是 `tid: "SCALAR"`，没有 CUBE/FIXP/VECTOR/MTE2/MTE3。

**原因**

- 使用了单参数 `TRACE_START(id)`，它等价于 `PIPE_S`。
- 使用了双参数 `TRACE_START(pipe, id)`，但当前工具链的双参数宏退化为 `PIPE_S`。
- 或者只构建了旧的 kernel，新的 pipe 打点代码没有进入产物。

**处理**

```cpp
// 对 A5 及后续代际直接调用底层接口
__asc_aicore::asc_mark_stamp<pipe>(static_cast<uint16_t>(id) | 0x400);
__asc_aicore::asc_mark_stamp<pipe>(static_cast<uint16_t>(id) | 0xc00);
```

确认编译宏：

```text
--ops-compile-options=-DASCENDC_TRACE_ON
```

确认重新编译：修改 kernel 后做干净构建，或删除对应 tiling key 的 kernel 产物，避免增量构建复用旧 `.o`。

## 2. 手动区间明显大于真实 pipe busy

**现象**

例如 `Softmax_V` 平均 2.1 us，但区间内 VECTOR busy 只有 0.45 us。

**原因**

区间包住了等待或其他 pipe：

- `WaitCrossCore` 等 QK/PV 结果
- P 的 MTE3 写回
- 输出 Cast / MTE3
- scalar 地址计算、循环控制
- buffer 申请与事件等待

**处理**

- V 区间应收敛到当前 kernel 中真正执行向量计算的函数；`ProcessVec1Vf`、`FlashUpdateNew`、`LastDivNew`、`Cast` 只是常见示例，不是强制清单。
- P 写回使用单独的 `PIPE_MTE3` 区间。
- Out Cast 与 Out Writeback 分开打点。
- 用 `scripts/analyze_pipe_trace.py` 复核 busy ratio；目标应接近 90% 以上，除非确实有同步等待。

## 3. 某个阶段没有事件

**可能原因**

- 该阶段在当前 tiling/分支下没有执行。
- 打点代码被编译期 `if constexpr` 或 `#if` 裁剪。
- `--custom-input` 映射 key 不存在（例如 ID 写错）。
- 该 pipe 的区间没有闭合，被解析器丢弃。
- 增量构建复用了旧 kernel。

**处理**

- 检查 `trace_config.descid_display` 的 key 与代码中 ID 一致。
- 检查 `tid` 是否出现目标 pipe。
- 检查 START/STOP 是否成对且同 pipe。
- 做一次干净构建确认产物更新。

## 4. 区间数量比预期少

**现象**

例如 QK Mmad 有 20 个，但 Fixpipe 只有 19 个。

**原因**

- 首/尾区间跨采样窗口，START/STOP 没有同时落在采集范围内。
- 某个分支没有走到。
- 同一 pipe 区间嵌套导致配对失败。

**处理**

- 略微增加 warmup 或采集范围。
- 检查是否存在同一 pipe 的嵌套 START/STOP。
- 对边界阶段单独确认执行次数。

## 5. 算子 kernel 已完成但应用不退出

**现象**

kernel 已经同步完成，但进程卡在 `aclrtMemcpy`、`aclrtDestroyTensor` 或 `aclFinalize`。

**处理**

在只做 profiling 的探针程序中，可以在 kernel 同步完成后跳过输出拷贝并直接退出：

```cpp
// profiling probe only
printf("kernel finished\n");
fflush(stdout);
_exit(0);
```

注意：这会跳过 ACL 清理，只用于性能采集探针；不要用于功能/精度验证。

## 6. tiling key / 构建范围

- 先用目标 shape 确认实际 tiling key，再构建对应 kernel。
- `--tiling_key` 可以减少目标 kernel 编译，但不同构建脚本行为可能不同；构建后检查实际 `.o` 和 kernel json 是否更新。
- CPU 紧张时使用 `-j8`，避免占满整机。

## 7. 旧版本 msopprof 不支持区间名映射

**现象**

`--custom-input` 已配置，但 `trace.json` 中仍显示 `Region<id>` / `region_<id>`。

**原因**

旧版本 msopprof 尚未解析 PipeTimeline 的 `trace_config.descid_display`。
先检查 `msopprof --help` 中 `--custom-input` 描述是否包含
`Supports timeline interval mapping`；可使用 `scripts/check_msopprof_support.sh`。

**处理**

使用 `scripts/patch_trace_names.py` 在采集后手动替换：

```bash
python3 scripts/patch_trace_names.py \
  --trace trace.json \
  --bin visualize_data.bin \
  --mapping trace_config.json \
  --out-dir patched
```

确认 `patched/trace.json` 和 `patched/visualize_data.bin` 后再替换原文件；
若未指定 `--out-dir`，输出文件才带 `.patched` 后缀。新版本 msopprof 应优先使用原生 `--custom-input` 映射。

## 8. 分析时误读 SCALAR 事件

手动打点会同时在 `SCALAR` 和真实 pipe 上留下事件：

- `SCALAR`：打点指令的发射侧
- 真实 pipe：标记执行的侧

统计 pipe busy 时只使用 `tid` 为 `CUBE` / `FIXP` / `VECTOR` / `MTE1` / `MTE2` / `MTE3` 的事件。
