# EP

EP 并行适配；只在 MoE + 多卡时执行。

## 输入

- `analysis.moe`
- `goal.quant_device_scope`（多卡）
- Model/Calib/Quant 组合协议

## 执行

- 读取/生成 EP 配置
- 运行 `[EP_CHECK]`
- 专家覆盖/设备映射
- 不退 DP

## 输出

- `ep_verify.json`
- `[EP_CHECK]` 日志
- device map / 专家覆盖

## 跳过

`non_moe` 或 `single_card`：`skip_reason` 记录，不跑。

## 来源参考

旧 `msmodelslim-ep-parallel-adaptation` skill 仅作只读参考，不在本包复制。
