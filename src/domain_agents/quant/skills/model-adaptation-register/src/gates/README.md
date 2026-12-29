# 门禁方言（对齐 agfsm 0.6）

每个门禁一份 JSON，字段与 agfsm 上游一致：

```json
{
  "kind": "script",
  "script": "gates/calib_route.py",
  "expect": "pass",
  "gating": true,
  "mode": "success"
}
```

| 字段 | 含义 |
| --- | --- |
| `kind` | 目前只有 `script` |
| `script` | 相对 flow 根的脚本路径 |
| `expect` | `pass`；脚本输出 `pass: true` 即视为该边可用 |
| `gating` | 建 lock 时校验 `cases/<gate>/{accept,reject}/case.json` 存在，不参与运行期选边 |
| `mode` | 脚本自己解释的标签，本 flow 用 `success` / `skip` / `reuse_all` / `needs_base` / `retry` / `failure` |
| `state_failures` | 仅 `failure`：允许匹配的 `observation.state_failure`；空数组=任意失败 |
| `budget_key` | 仅 `retry`：重试预算键，取自 payload `budget`（如 `calib_retries`） |

观测协议：`observation.status` ∈ `ok` / `skipped` / `failed`；失败时带 `state_failure`
与 `source{kind,code}`。`decision` 字段已废弃——是否跳过由 `status` 表达。

选边不由门禁决定：所有通过的门禁边交给 `routing/route.py`，按状态内优先级选一条。
