---
name: ops-pipe-timeline-marking
description: >-
  Ascend C 算子 PipeTimeline 精确打点方法论，适用于 A5 及后续代际（A5=DAV_3510，A6=DAV_9201/DAV_9202，后续以 SDK 支持为准）。
  用于把算子阶段映射到真实 pipe，通过 TRACE_START/TRACE_STOP 与 msopprof --custom-input 生成可解释的流水图；
  当用户希望查看算子全局流水排布、把大粒度流水段对应到 kernel 中的具体操作、分析 pipe 等待/重叠，或排查“手动打点区间远大于 pipe 活跃时间”时使用；不用于单条底层指令间的时序分析。
  触发词：PipeTimeline、流水图、打点、TRACE_START、TRACE_STOP、custom-input、pipe 活跃。
---

# PipeTimeline 精确打点方法论

> **适用平台：A5 及后续代际**
>
> - A5：`DAV_3510` / Ascend 950 系列
> - A6：`DAV_9201` / `DAV_9202`
> - 后续代际：以目标 SDK 是否提供 `asc_mark_stamp<pipe>` / 对应 Trace 接口为准
> - 不适用于 A2/A3；如目标工程使用历史架构宏，先按目标 SDK 确认实际代际，再决定是否套用。

## 版本能力判断（必读）

在使用本方法前，先确认当前 msopprof 是否支持通过 `--custom-input` 映射 PipeTimeline 区间名。
判断依据：`--help` 中 `--custom-input` 的描述是否包含下面的文案。
随 CANN 包分发的 msopprof 可能早于帮助文案更新，不要假设默认版本支持，必须以实际 `--help` 为准。

```text
Supports timeline interval mapping
```

检查命令：

```bash
msopprof --help 2>&1 | grep -A3 -- '--custom-input' | grep 'Supports timeline interval mapping'
```

也可以使用脚本：

```bash
bash scripts/check_msopprof_support.sh [msopprof-path]
```

- 输出 `supported`：直接使用 `--custom-input` 原生映射。
- 输出 `unsupported`：使用 `scripts/patch_trace_names.py` 在采集后手动替换区间名。

## 适用场景

- 希望看到**算子全局的流水排布**，而不是单个函数的局部耗时。
- 需要把**大粒度流水段**对应回 kernel 流程中的具体操作，例如 QK、Softmax、PV、Online Update、Load、Fixpipe、Writeback。
- 需要判断某个阶段主要落在哪个 pipe、与哪些阶段重叠、等待发生在哪。
- **暂时不需要**深入关注单条底层指令之间的时序关系；指令级时序过于繁杂，容易掩盖全局流水结构。
- 如果目标转为分析单条指令的调度、stall 或指令级空泡，应改用指令级流水工具/`InstrTimeline`，不要用本方法强行下钻。

目标：让流水图回答“每个阶段在哪个 pipe 执行、耗时多少、等待在哪里”，而不是只看到一条笼统的采样流水。

## 核心原则

1. **区间只包目标 pipe 的真实操作**：具体包住哪个函数/API，由 agent 阅读 kernel 语义后决定；本 skill 只提供 pipe 职责和 API 选择建议，不提供强制 API 清单。
2. **一个阶段可以拆到多个 pipe**：如果一段逻辑同时包含计算和搬运，可以拆成多个 ID，分别打在不同 pipe；也可以先打阶段区间，再按 trace 结果细化。
3. **同一 pipe 不嵌套**：同一 pipe 的 START/STOP 必须顺序闭合；不同 pipe 可以时间重叠。
4. **用 `--custom-input` 做可读映射**：统一维护 `trace_config.descid_display`，不要依赖默认 `Region<id>`。
5. **手动区间不是 pipe 活跃时间**：必须用 trace 中真实 pipe 事件复核；区间偏大通常说明包进了等待、其他 pipe 或过大的函数边界。

## target pipe 与 API 选择建议

下表只说明各 pipe 的职责和寻找 API 的线索。**示例 API 不是强制清单，也不保证是当前 kernel 的最低层发射点。**
agent 必须根据 kernel 的实际数据流和调用链选择边界。

| pipe | trace 轨道 | 该 pipe 通常负责 | API 选择线索（示例，非强制） |
|---|---|---|---|
| `PIPE_S` | `SCALAR` | 标量控制、地址计算、事件发射 | 只在需要单独观察标量开销时选择；不要把整个阶段包进来 |
| `PIPE_M` | `CUBE` | 矩阵乘/矩阵计算 | 找到真正发射矩阵计算的底层调用；高层 Matmul 封装可能同时包含 MTE1 |
| `PIPE_V` | `VECTOR` | 向量计算/激活/归约/Cast | 选择实际执行向量指令的函数；避开等待、搬运和输出写回 |
| `PIPE_MTE1` | `MTE1` | L1 → L0 装载 | 找到 `LoadData`/`LoadData3D` 等装载点；注意每次装载边界 |
| `PIPE_MTE2` | `MTE2` | GM → L1/UB 装载 | 找到输入 load 的 `DataCopy` 或封装函数；避开计算和同步 |
| `PIPE_MTE3` | `MTE3` | UB → L1/GM 写回 | 找到 P/Out 等写回点；与计算区间分开 |
| `PIPE_FIX` | `FIXP` | L0C → UB | 找到 `Fixpipe` 类调用；不要包住 Mmad 或后续 Vector 消费 |

不要使用 `PIPE_ALL` 作为打点 pipe。

### 边界如何决定

1. 先确认该操作的**目标 pipe**，再在当前 kernel 调用链中找到真正发射该 pipe 操作的底层点。
2. 如果高层 API 是复合操作（例如同时包含 MTE1 和 M），不要默认把整个高层 API 标成 M；要么找到内部 M 发射点，要么明确标注测到的是“复合阶段”而不是“纯 M”。
3. START 应尽量靠近目标 pipe 工作入队点，STOP 应尽量靠近目标 pipe 工作完成点；异步 API 要确认 STOP 是否真的排在该 pipe 队列中。
4. 不同 kernel、不同分支、不同模板特化可能有不同 API 名称；按语义和数据流选择，不要按函数名硬套。
5. 用 trace 的 busy ratio 反向验证：区间偏大就继续缩小；区间小于 pipe busy 就扩大或调整边界。

## 工作流程（工具操作）

1. **确认平台与目标**
   - 只对 A5 及后续代际使用本流程。
   - 确认算子的实际 tiling、分支和 kernel 实现，避免给未执行路径打点。
2. **画数据通路**
   - 标出 GM/L1/L0A/L0B/L0C/UB 的生产者/消费者，以及 MTE1/MTE2/MTE3/M/FIX/V 的职责。
   - 不要用函数边界直接代替 pipe 边界。
3. **选择阶段粒度**
   - 高层：QK、Softmax、PV、Online Update。
   - 细粒度：输入装载、L0 装载、矩阵计算、L0C→UB、P 写回、Out Cast、Out Writeback。
4. **在目标 pipe 操作处插入 TRACE_START/TRACE_STOP**
   - 使用 `TRACE_START(pipe, id)` / `TRACE_STOP(pipe, id)`；ID 建议在 `1001-1023`。
   - 只包真实操作，不包 `WaitCrossCore`、跨 pipe 搬运、循环控制和 buffer 申请。
   - A5 及后续代际上如双参数宏不可用或退化，直接调用 `__asc_aicore::asc_mark_stamp<pipe>(id | 0x400/0xc00)`。
5. **配置名称映射**
   - 在 `--custom-input` 的 `trace_config.descid_display` 中把 ID 映射为阶段名。
6. **重新编译并确认产物更新**
   - 按目标工程自身方式重新编译 kernel；本 skill 不绑定具体代码仓的构建命令。
   - 增量构建可能复用旧 kernel；修改打点后必须确认实际执行的 kernel 已更新。
7. **采集 PipeTimeline**
   ```bash
   msopprof --aic-metrics=PipeTimeline --warm-up=0 --launch-count=1 \
     --custom-input=<trace_config.json> --output=<out_dir> <app>
   ```
8. **校验与解释**
   - 每个名称应出现在预期 `tid`：M→CUBE、V→VECTOR、MTE1→MTE1、MTE2→MTE2、MTE3→MTE3、FIX→FIXP。
   - `SCALAR` 上的同名事件只是打点发射侧，分析时排除。
   - 若手动区间远大于 pipe 活跃时间，继续缩小范围。

## 配置示例

```json
{
  "trace_config": {
    "descid_display": {
      "1001": "QK_Matmul_M",
      "1002": "QK_Fixpipe_FIX",
      "1005": "Softmax_V",
      "1012": "P_Writeback_MTE3",
      "1003": "PV_Matmul_M",
      "1004": "PV_Fixpipe_FIX",
      "1007": "OnlineUpdate_V",
      "1013": "Out_Writeback_MTE3"
    }
  }
}
```

## 打点模式

详细代码模板见 [references/instrumentation_patterns.md](references/instrumentation_patterns.md)，包括：

- A5 及后续代际的 TRACE 宏与 pipe 兼容写法
- 示例：通过 `MMParam.traceId` 把 M 区间下沉到内部矩阵计算
- 示例：MTE1/MTE2/MTE3/FIX 的搬运和 Fixpipe 边界
- 示例：V 侧收敛到实际向量计算函数
- 同一 pipe 不嵌套、不同 pipe 可重叠的写法

## 旧版本 msopprof 兼容

如果 `--help` 中没有 `Supports timeline interval mapping`，说明当前 msopprof 不支持原生映射，
可以用脚本在采集后手动替换区间名：

```bash
python3 scripts/patch_trace_names.py \
  --trace trace.json \
  --bin visualize_data.bin \
  --mapping trace_config.json \
  --out-dir patched
```

脚本会处理：

- `Region<id>` / `region_<id>` → 映射名称
- `trace.json` 和 `visualize_data.bin` 的 TRACE 段

不指定 `--out-dir` 时输出 `.patched` 文件；指定 `--out-dir` 时输出到该目录下的同名文件。
默认不覆盖原文件；确认无误后再用 `--in-place` 或覆盖原文件。
脚本只替换区间名；`MarkStamp<id>` / `Mark 0x<id>` 点事件保留原样，避免下游分析误判且避免同一阶段出现重复可读名。
重命名计数会包含 `SCALAR` 发射侧镜像事件，因此通常大于实际区间数。
这是旧版本兼容手段，不是首选流程；新版本 msopprof 应优先使用 `--custom-input` 原生映射。

## 可选辅助脚本

`scripts/analyze_pipe_trace.py` 是可选辅助，不是强制步骤：

- 作用：快速汇总手动区间与真实 pipe busy 的比值，帮助发现“区间包大了”。
- 局限：依赖 trace 事件命名；不同工具输出格式不同，不能替代人工判断。
- 核心流程不依赖该脚本；没有脚本时可以直接在 trace 中对比同名区间和真实 pipe 事件。

```bash
python3 scripts/analyze_pipe_trace.py <trace.json>
```

`scripts/patch_trace_names.py` 是旧版本兼容脚本，见上方“旧版本 msopprof 兼容”。

## 参考资料

- [references/instrumentation_patterns.md](references/instrumentation_patterns.md) — 各 pipe 打点代码模板
- [references/troubleshooting.md](references/troubleshooting.md) — 全落 SCALAR、区间偏大、事件缺失等问题
- [references/ops-transformer-example.md](references/ops-transformer-example.md) — ops-transformer / FIA 的完整示例，包括构建、安装、采集和预期结果
