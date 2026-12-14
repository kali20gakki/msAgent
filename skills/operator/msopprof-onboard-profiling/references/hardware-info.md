# 上板设备信息

在 `OPPROF_*` 中定位目标算子记录，按结果目录和逻辑设备编号读取设备信息。原始来源包括 `dump/op_basic_info.txt`（逐行 `key=value`）、`OpBasicInfo*.csv` 和 `visualize_data.bin` 的基础信息区段 5。已有解析结果可用 `hardware-info.json` 中的 `sources` 回查原始路径、行号或区段偏移。[硬件字段目录](../assets/hardware-info-catalog.json)

| 信息 | 原始字段 | 解读 |
| --- | --- | --- |
| 运行机型 | `Run Soc Version`、`Soc Version` 或 `soc` | 比较前核对完整机型。目录定义将 `Ascend910_93xx` 识别为 A3，将 `Ascend950DT/PR` 识别为 A5。报告应注明平台判断来源。 |
| 逻辑设备编号 | `Device Id` 或 `device_id` | 用于关联同一设备上的算子记录、汇总及逐核 CSV。 |
| AI Core 频率 | `Current Freq` / `cur_freq` 和 `Rated Freq` / `rated_freq` | 单位 MHz。当前频率反映采集时状态，两值均有效时可计算 `100 × 当前频率 / 额定频率`。跨次比较保留原始频率。 |
| 设备 AI Core 数量 | `AI Core Num`、`AI Core Count` 或 `ai_core_num` | 原始文件明确提供时引用。 |
| 逻辑启动规模 | `Block Dim` / `block_dim` 和 `Mix Block Dim` / `mix_block_dim` | 前者为本次算子的逻辑 Block 数，后者为上板工具根据有效记录统计的 MIX Vector Block 数。 |
| 逐核覆盖 | 指标 CSV 的 `block_id` 和 `sub_block_id` | 对 Block ID 去重得到观察到的逻辑 Block 数。按 AIC 和 AIV 分别对两列的组合去重，得到各侧已记录的子核数。 |

比较结果时分别引用设备配置、逻辑启动规模和逐核覆盖。合并结果中的 `null` 表示字段缺失、无效或来源冲突，可回查 `sources` 和 `warnings`。主机配置、设备侧 CPU 和 HBM 状态可从同次采集的独立环境记录补充，报告中注明来源。
