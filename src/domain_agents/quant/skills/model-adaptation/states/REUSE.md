# REUSE

适配缓存检查。算法只适配一次，不按轮次重复。

## 缓存键

```text
model_fingerprint
algorithm
adapter_version / interface_version
calibration_fingerprint   # 依赖校准的算法
adapt_config
```

## 判定

- 全部命中：`adapt_result(reused=true)`，记录历史证据哈希；跳过 BASE/CALIB/SMOOTH/ROTATE/EP。
- 部分命中：只跑缺失算法的阶段；已有算法复用。
- 无命中：进入 BASE，再按 plan 跑阶段。

## 输出

`adapt_plan.json`：

```json
{
  "reused": ["iter_smooth"],
  "required": ["ROTATE"],
  "skipped": {"CALIB": "data_free", "EP": "non_moe"},
  "new": ["quarot"]
}
```
