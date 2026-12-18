# 打点代码模板

> 以下是**示例写法**，不是强制 API 清单。不同算子、模板特化和分支可能使用不同函数；
> 使用本 skill 的 agent 应先阅读 kernel 语义和数据流，再决定每个 pipe 的边界和需要包住的 API。
> 示例只演示“如何把区间收敛到目标 pipe”这一原则。

## 1. 跨 pipe 的 TRACE 宏

本方法用于 A5 及后续代际（A5=`DAV_3510`，A6=`DAV_9201/9202`，后续以 SDK 支持为准）。优先直接调用 `asc_mark_stamp<pipe>`，
避免双参数 `TRACE_START(pipe, id)` 在部分工具链上退化为 `PIPE_S`。

```cpp
#ifndef FIA_TRACE_PROBE_ARCH35_H_
#define FIA_TRACE_PROBE_ARCH35_H_

#include "kernel_prof_trace_intf.h"

// A5 及后续代际；如目标 SDK 使用不同架构编号，按 SDK 实际宏调整
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ >= 3510)
#define FIA_TRACE_START(pipe, id) \
    __asc_aicore::asc_mark_stamp<pipe>(static_cast<uint16_t>(id) | 0x400)
#define FIA_TRACE_STOP(pipe, id) \
    __asc_aicore::asc_mark_stamp<pipe>(static_cast<uint16_t>(id) | 0xc00)
#else
#define FIA_TRACE_START(pipe, id) do {} while (0)
#define FIA_TRACE_STOP(pipe, id) do {} while (0)
#endif

#endif
```

编译时确保启用 trace 宏：

```text
--ops-compile-options=-DASCENDC_TRACE_ON
```

## 2. 示例：把 M 区间收敛到内部矩阵计算

共享的 Matmul helper 往往同时包含 MTE1 加载和矩阵计算。如果直接在整个 Matmul 调用外打 M 点，区间可能包含 MTE1 等待；此时可考虑通过 traceId 或包装函数把 M 点下沉到内部矩阵计算。具体是否可行取决于 kernel 结构。

```cpp
struct MMParam {
    // ...
    uint16_t traceId = 0;
};
```

```cpp
#define MMAD_TRACE_START(id)                                                   \
    do {                                                                       \
        if ((id) != 0) {                                                       \
            __asc_aicore::asc_mark_stamp<PIPE_M>(                              \
                static_cast<uint16_t>(id) | 0x400);                            \
        }                                                                      \
    } while (0)

#define MMAD_TRACE_STOP(id)                                                    \
    do {                                                                       \
        if ((id) != 0) {                                                       \
            __asc_aicore::asc_mark_stamp<PIPE_M>(                              \
                static_cast<uint16_t>(id) | 0xc00);                            \
        }                                                                      \
    } while (0)
```

```cpp
MMAD_TRACE_START(param.traceId);
Mmad(cL0Tensor, L0ATensor, L0BTensor, mmadParams);
MMAD_TRACE_STOP(param.traceId);
```

调用侧：

```cpp
MMParam param = MakeMMParam(...);
param.traceId = 1001;   // QK
MatmulBase(...);

// 另一个调用点
param.traceId = 1003;   // PV
MatmulFull(...);
```

## 3. 示例：MTE2 / MTE3 / FIX 的搬运与 Fixpipe 边界

```cpp
// Q/K/V Load
FIA_TRACE_START(PIPE_MTE2, 1009);
CopyQueryTile(mm1ATensor, runInfo);
FIA_TRACE_STOP(PIPE_MTE2, 1009);

// P 写回 L1
FIA_TRACE_START(PIPE_MTE3, 1012);
DataCopy(mm2AL1Tensor, stage1CastTensor, copyParams);
FIA_TRACE_STOP(PIPE_MTE3, 1012);

// Fixpipe
FIA_TRACE_START(PIPE_FIX, 1002);
FixpipeMm1(output, l0C, runInfo);
FIA_TRACE_STOP(PIPE_FIX, 1002);
```

## 3.1 示例：MTE1 L1 → L0 装载

```cpp
// LoadDataToL0A / LoadDataToL0B 内部
FIA_TRACE_START(PIPE_MTE1, 1015);
LoadData(L0ATensor, L1ATensor, loadParams);
FIA_TRACE_STOP(PIPE_MTE1, 1015);
```

如果 `LoadData` 在循环中多次调用，每次 START/STOP 顺序闭合；不要用外层循环把多次 LoadData 和一个 Mmad 包在一起。

## 3.2 示例：SCALAR 标量区间

```cpp
// 仅在需要单独观察标量地址/控制开销时使用
FIA_TRACE_START(PIPE_S, 1016);
ScalarAddressCalculation();
FIA_TRACE_STOP(PIPE_S, 1016);
```

不要把整个阶段包在 `PIPE_S` 中，否则会退化成“阶段墙钟时间”。

## 4. 示例：V 区间只覆盖向量计算

常见反例：把整个 `ProcessVec1` 包住。

```cpp
// 反例：区间会包含 WaitCrossCore、P 的 MTE3 写回、scalar 开销
FIA_TRACE_START(PIPE_V, 1005);
vecBlock.ProcessVec1(...);
FIA_TRACE_STOP(PIPE_V, 1005);
```

参考写法：把区间收敛到向量计算分支；实际函数名按 kernel 选择。

```cpp
FIA_TRACE_START(PIPE_V, 1005);
if (isFirstS2Loop) {
    ProcessVec1Vf<...>(...);
} else {
    ProcessVec1Vf<...>(...);
}
FIA_TRACE_STOP(PIPE_V, 1005);

// P 写回单独用 MTE3 打点
FIA_TRACE_START(PIPE_MTE3, 1012);
DataCopy(pL1, pUb, params);
FIA_TRACE_STOP(PIPE_MTE3, 1012);
```

Online Update：

```cpp
WaitFlag<HardEvent::MTE3_V>(...);
FIA_TRACE_START(PIPE_V, 1007);
if (isFirstS2Loop) {
    DataCopy(vec2ResUb, mmRes, size);
} else {
    FlashUpdateNew<...>(...);
}
if (isLastS2Loop) {
    LastDivNew<...>(...);
}
FIA_TRACE_STOP(PIPE_V, 1007);

CopyOutAttentionOut(...);   // 这里还会做 Cast + MTE3
```

输出 Cast 单独打点：

```cpp
FIA_TRACE_START(PIPE_V, 1014);
Cast(attenOut, vec2ResUb, RoundMode::CAST_ROUND, size);
FIA_TRACE_STOP(PIPE_V, 1014);

FIA_TRACE_START(PIPE_MTE3, 1013);
DataCopy(...);   // UB -> GM
FIA_TRACE_STOP(PIPE_MTE3, 1013);
```

## 5. 采集

按目标工程自身方式重新编译 kernel，确认产物更新后，用 msopprof 采集：

```bash
msopprof \
  --aic-metrics=PipeTimeline \
  --warm-up=0 --launch-count=1 \
  --custom-input=<trace_config.json> \
  --output=<out_dir> \
  <app>
```

本 skill 不绑定具体代码仓的构建命令；ops-transformer 的完整构建与安装示例见
[ops-transformer-example.md](ops-transformer-example.md)。

## 6. 可选校验

`scripts/analyze_pipe_trace.py` 是可选辅助，用于快速查看手动区间与真实 pipe busy 的比值：

```bash
python3 scripts/analyze_pipe_trace.py <out_dir>/trace.json
```

没有脚本时，也可以直接在 trace 中对比同名区间和 `tid=CUBE/FIXP/VECTOR/MTE1/MTE2/MTE3` 的事件。

## 7. 注意

- 不要在 SDK 安装目录内修改代码或写文件。
- 打点 ID 建议集中在 `1001-1023`，便于统一配置。
- 同一 pipe 不要嵌套 START/STOP；不同 pipe 可以重叠。
- 修改 kernel 后增量构建可能复用旧 kernel，必要时清理 kernel 产物或干净构建。
- 本文件中的 API 名称只用于说明边界思想，不是跨算子通用规则。
