# CALIB

校准/加载验证；只在 `needs_calibration=true` 时执行。

## 输入

- 模型路径
- `calib_dataset`（仅校准量化需要）
- device scope
- adapter

## 执行

- `init_model`
- `handle_dataset`
- `generate_model_visit`
- `generate_model_forward`
- `enable_kv_cache`（如需要）
- 一次 forward，记录 shape/dtype/finite

## 输出

- `calib_verify.json`
- `forward_outputs.npy` / shape/dtype
- 校准集指纹、样本数

## 跳过

数据无关量化/转换：`skip_reason=data_free`，但仍需 `VERIFY` 证明能跑量化。

## 失败

`dataset_missing` / `load_failed` / `forward_failed` / `kv_failed` → 重试或上报。
