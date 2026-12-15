# 算子接入

## 随包资源

| 文件 | 作用 |
| --- | --- |
| `assets/include/stage_trace_layout.h` | Host 与 kernel 共用的 workspace 布局及记录版本 |
| `assets/include/stage_trace_device.h` | kernel recorder 和设备探针宏 |
| `assets/include/stage_trace_host.h` | 可用于 ATen byte tensor 的 Host 采集器 |
| `scripts/stage_trace.py` | 启动现有 workload、扫描标签、导出 Chrome Trace JSON |

按目标工程布局取用需要的文件，保留源码中的版权声明。布局头、设备探针、Host 采集和解析器使用同一协议版本。上板前按目标芯片和 CANN 核对计数器、核编号、缓存刷写及编译宏。当前设备头在 `__NPU_ARCH__ == 3510` 使用 1 GHz，其余分支使用 50 MHz。目标频率或协议若需调整，联动检查设备头、Host 导出和解析器。

## 建立共享 workspace 合同

- 设原 user workspace 为 `U`、系统区为 `S`、实际启动的 Cube 基准核数为 `C`。只在目标 tiling 路径的 user 区末尾追加 trace。保留系统区大小及原有 user 区内偏移，避免重复把系统区加到 `U`。若分配包含其他子算子，核对 trace 区在整个 executor 中是否独占。
- Host/device 复用布局头和同一组 `U`、`C`。用真正传给 launch 的 block 计划推导 `C`。参考布局范围为 `AIC block < C`、`AIV block < 2*C`，AIC 编号超出其区间会与 AIV 槽冲突。纯 AIV、MIX 或其他架构的 block 语义不同，先核对实际编号及槽位唯一性。纯 AIV 可以在编号符合范围时用一致的基准槽数，采用其他布局时成套调整协议。
- 开启时在 `Align512(U)` 起预留 `3*C` 个槽，默认每槽 8704 字节。关闭时原 user 大小严格为 `U`。检查分配大小、对齐、核编号和用户区偏移覆盖实际 shape 与 tiling key。

Host tiling 使用 `StageTrace::TryWorkspaceBytes(systemBytes, originalUserBytes, cubeBaseCores, totalBytes)` 计算总大小。返回 false 时，通过工程已有的 tiling 错误路径终止。成功后还需核对工程允许的 workspace 上限，再把 `totalBytes` 写入 workspace size 数组。如果工程已有等价的溢出检查，可沿用下列计算：

```cpp
#include "stage_trace_layout.h"

workspaces[0] = systemBytes + STAGE_TRACE_USER_BYTES(originalUserBytes, cubeBaseCores);
```

在进入被插桩的 kernel 路径后初始化，同一作用域收尾。现有算子对 user workspace 的使用照旧：

```cpp
#include "stage_trace_device.h"

STAGE_TRACE_INIT(workspaceGM, originalUserBytes, cubeBaseCores);
STAGE_TRACE_BEGIN("compute_issue", tileIndex);
Compute();
STAGE_TRACE_END("compute_issue", tileIndex);
STAGE_TRACE_FINISH();
```

`STAGE_TRACE_INIT` 内部调用 `AscendC::GetUserWorkspace`，接收原始 GM workspace。若直调入口已经持有纯 user 区，先确认 SDK 行为。已有纯 user 指针时，可在适配层复用 `StageTrace::Recorder::Init(userGM, U, C)` 与 `Finish()`，通过同一个编译开关包住 recorder 声明和调用，保持关闭版本可编译。

`INIT` 自动形成 `kernel` 区间，每核限一个活动 recorder。检查每条已初始化的退出路径都执行 `FINISH`。阶段用成对的 ASCII 字符串字面量（建议用字母、数字、下划线和点），B/E 的标签和 index 一致。循环任务以 task/tile 序号标识，省略 index 时为 0。优先选现有同步边界，异步发射阶段用 `*_issue`。显式 `*_SYNC` 会增加 `PIPE_ALL`，只在确实要测完成边界时使用并记录这一改动。

## 让构建开关贯穿 Host 和设备

沿用工程的编译开关机制，默认关闭，将相同的 `STAGE_TRACE_ENABLED=1` 和 include 路径传给 Host tiling 和实际编译设备 kernel 的目标。普通 CMake Host target 的编译定义未必传到设备编译或 prepare 子工程，检查实际编译命令。配套构建 Host/kernel 及涉及的扩展，记录生成的产物路径。

### 按需扩展每核容量

默认每核每次 kernel 调用记录 256 个事件，含自动 kernel B/E，最多容纳 127 对自定义打点。发生 `dropped` 时，先考虑减小采集范围或按 tile 抽样。确实需要保留更多事件时，为 Host tiling 和设备编译同时设置相同的 `-DSTAGE_TRACE_EVENTS_PER_LANE=512`，再重新构建并部署匹配的产物。容量至少为 2，推荐用偶数容纳完整的自定义区间。

每槽大小为 `Align512(128 + 32 × 每核事件数)`。例如 24 个基准核时，512 个事件可容纳 255 对自定义打点，trace 槽预留量从 612 KiB 增至 1188 KiB，另计原 workspace 的对齐填充。扩容后核对总 workspace 和并发调用的内存占用。设备记录头携带槽大小和容量，Host 回收和离线解析自动识别。溢出时记录丢点数，并为 kernel END 保留一条记录。

## 安装构建产物并确认生效

- 自定义算子包按工程已有安装入口安装本次生成的 OPP，加载对应 vendor 环境。涉及 Python 扩展时，用待测进程使用的解释器安装本次构建的扩展，并检查导入路径。
- 直调二进制、原生共享库或推理框架插件，按项目的安装或加载方式将本次产物放入待测 worker 可见的目录。允许直接运行构建产物时，显式使用本次生成的可执行文件和库搜索路径。
- 优先复用现有测试环境或可隔离安装位置。在真正执行算子的 worker 中核对包、库或插件的加载路径与目标后端选路。已有进程缓存旧库时，重新启动本次测试进程后再采集。
