# ops-transformer / FIA 示例

本示例来自 `ops-transformer` 的 `fused_infer_attention_score`（FIA）A5 非量化 GQA prefill 路径。
只作为参考，不构成 skill 的强制构建方式，也不构成强制 API 清单；其他算子按目标工程自身构建流程和 kernel 语义执行。

## 1. 场景

```text
算子: fused_infer_attention_score
平台: Ascend950 / A5
布局: BNSD
dtype: FP16
shape: Q[1,8,512,128], K/V[1,2,512,128]
GQA: numHeads=8, numKVHeads=2
sparseMode: 0, no pse, no attenMask
tiling key: 34492121856
```

对应模板：

```text
inOutLayoutType=0 (BNSD)
config=3 (S1Aligned128_S2Aligned128_DAligned128_DVAligned128)
pseMode=9 (NONE)
quantMode=31 (NoQuant)
hasAttenMask=0, hasRope=0, kvLayoutType=0
isFd=0, enableS1OutSplit=0, isReconstructTemp=1
```

## 2. 打点位置示例

以下边界是**本示例的选择**，用于说明“阶段 → pipe → API”的映射方法，不是跨算子规则。
使用时应重新阅读目标 kernel，找到实际的 pipe 发射点。

| ID | 名称 | pipe | 位置示例 |
|---:|---|---|---|
| 1009 | `Q_Load_MTE2` | MTE2 | `CopyQueryTile` / `CopyQuerySlice` |
| 1010 | `K_Load_MTE2` | MTE2 | `CopyKeyTile` / `CopyKeySlice` |
| 1001 | `QK_Matmul_M` | M | `MatmulBase` 内部的 `Mmad` |
| 1002 | `QK_Fixpipe_FIX` | FIX | `FixpipeMm1` |
| 1005 | `Softmax_V` | V | `ProcessVec1Vf` 分支 |
| 1012 | `P_Writeback_MTE3` | MTE3 | P 的 `DataCopy` 到 L1 |
| 1011 | `V_Load_MTE2` | MTE2 | `CopyValueTile` / `CopyValueSlice` |
| 1003 | `PV_Matmul_M` | M | `MatmulFull` 内部的 `Mmad` |
| 1004 | `PV_Fixpipe_FIX` | FIX | `FixpipeMm2PartialN` |
| 1007 | `OnlineUpdate_V` | V | `FlashUpdateNew` / `LastDivNew` |
| 1014 | `Out_Cast_V` | V | 输出 `Cast` |
| 1013 | `Out_Writeback_MTE3` | MTE3 | 输出 `DataCopy` 到 GM |

对应配置见 [trace_config.json](trace_config.json)。

## 3. 构建与安装（参考）

```bash
source $ASCEND_HOME_PATH/set_env.sh

# CPU 紧张时限制 -j8；只指定目标 tiling key
bash build.sh \
  --pkg --soc=ascend950 \
  --ops=fused_infer_attention_score \
  --tiling_key=34492121856 \
  --ops-compile-options=-DASCENDC_TRACE_ON \
  --cann_3rd_lib_path=<ops-transformer>/third_party \
  -j8

# 安装到临时目录，避免污染系统目录
./build_out/cann-ops-transformer-custom_linux-x86_64.run \
  --install-path=<tmp_opp> --quiet --force
```

注意：增量构建可能复用旧 kernel；修改打点后确认 kernel 产物时间戳或做干净构建。不同构建脚本对 `--tiling_key` 的过滤行为可能不同，以实际产物为准。

## 4. 运行探针

示例程序使用 aclnn 调用 FIA。当前环境可能出现 kernel 已完成、但 `aclrtMemcpy`/`aclFinalize` 挂起的情况；仅做 profiling 时，可以在 `aclrtSynchronizeStream` 成功后跳过输出拷贝并直接退出：

```cpp
printf("FIA kernel execution finished\n");
fflush(stdout);
_exit(0);
```

不要把这个写法用于功能或精度验证。

## 5. 采集

```bash
export ASCEND_CUSTOM_OPP_PATH=<tmp_opp>/vendors/custom_transformer

msopprof \
  --aic-metrics=PipeTimeline \
  --warm-up=0 --launch-count=1 \
  --custom-input=trace_config.json \
  --output=out_dir \
  ./fia_probe
```

产物：

```text
out_dir/OPPROF_*/trace.json
out_dir/OPPROF_*/visualize_data.bin
```

## 6. 预期结果

目标 pipe 事件数量应接近：

| 名称 | pipe | 数量 |
|---|---|---:|
| `QK_Matmul_M` | CUBE | 20 |
| `QK_Fixpipe_FIX` | FIXP | 19-20 |
| `Q_Load_MTE2` | MTE2 | 5 |
| `K_Load_MTE2` | MTE2 | 20 |
| `Softmax_V` | VECTOR | 40 |
| `P_Writeback_MTE3` | MTE3 | 40 |
| `PV_Matmul_M` | CUBE | 20 |
| `PV_Fixpipe_FIX` | FIXP | 20 |
| `V_Load_MTE2` | MTE2 | 20 |
| `OnlineUpdate_V` | VECTOR | 40 |
| `Out_Cast_V` | VECTOR | 10 |
| `Out_Writeback_MTE3` | MTE3 | 10 |

实际验证中，手动区间与目标 pipe busy 的比值约为 91%-100%，说明打点范围已贴近真实 pipe 操作。

## 7. 工具链宏说明

`ops-transformer` 的 `--soc=ascend950` 构建链在部分 CANN 版本中可能使用历史架构宏
（例如 `dav-c310` 对应的 `__NPU_ARCH__` 值）。如果双参数 `TRACE_START(pipe, id)` 在该工具链上退化为
`PIPE_S`，可在确认目标为 A5 及后续代际后，直接调用：

```cpp
__asc_aicore::asc_mark_stamp<pipe>(static_cast<uint16_t>(id) | 0x400);
__asc_aicore::asc_mark_stamp<pipe>(static_cast<uint16_t>(id) | 0xc00);
```

不要仅凭历史宏名称推断平台代际；以目标 SDK 和设备为准。
