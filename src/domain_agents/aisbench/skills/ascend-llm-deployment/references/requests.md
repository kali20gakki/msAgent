# 阶段请求

请求体先落盘为唯一文件，再用 `--request <file>` 执行；`<...>` 为占位符，必须替换为冻结产物或上一响应的真实值。

## check-ready / publish-task

两者字段相同：

```json
{
  "task_ref": "<task_id>",
  "runtime_archive": "<本地>/work/runtime.zip",
  "input_directory": "<本地>/work/frozen",
  "runtime_sha256": "<package-runtime 返回值>",
  "bundle_sha256": "<freeze-inputs 返回值>"
}
```

- `runtime_sha256` 与 `bundle_sha256` 必须来自本任务本轮的冻结产物，不得跨任务复用。
- 路径指向本地冻结目录；上传由 CLI 负责，不要手工打包或改写归档。

## start-task

```json
{
  "task_ref": "<task_id>",
  "runtime_sha256": "<package-runtime 返回值>",
  "bundle_sha256": "<freeze-inputs 返回值>",
  "nonce": "<本任务生成的 64 位小写十六进制启动身份>"
}
```

`nonce` 不是 CLI 返回值：用控制端 Python `secrets.token_hex(32)` 生成一次并保存，后续 stop-runtime 复用同一值；不能复用旧任务的值，也不能因为结果未知而换一个 nonce 重试（先按身份查询状态）。`start-task` 只拉起生命周期 server 并校验收据，不产生部署事件；成功后立即提交 `deploy`，不要用 `wait-event` 等部署。

## deploy

```json
{
  "task_ref": "<task_id>",
  "plan_ref": "<bundle_sha256>",
  "request_id": "deploy-001",
  "expected_version": 0
}
```

- 首次执行 `expected_version=0`；恢复时重读 `get-status`，版本冲突不重放旧值。
- `request_id` 在重试时保持不变，保证幂等。

## model-sync

existing 双机 PD / 双机混部默认在 `deploy` 前执行 `mode=sync`；`deployment.model_sync.mode=off` 时跳过。`mode=check` 只读，`mode=sync` 幂等复制：

```json
{
  "task_ref": "<task_id>",
  "input_directory": "<本地>/work/frozen",
  "runtime_sha256": "<package-runtime 返回值>",
  "bundle_sha256": "<freeze-inputs 返回值>",
  "mode": "check"
}
```

- 源固定为 self 节点的 `model_paths`，目标为对端节点的同名路径；
- 目标不存在才复制；已存在且一致跳过；其余直接失败，不覆盖；
- 证据写入 `task_root/evidence/model-sync/`。

## get-status / wait-event

```text
deploy-eval-v2 get-status --task-ref <task_id>
deploy-eval-v2 wait-event --task-ref <task_id> --after-seq <next_cursor> --wait-ms 30000
```

`--wait-ms` 上限 30000；返回 WAIT_TIMEOUT 不等于失败，按游标继续等待。

## stop-runtime

该子命令需要 `--config` 与 `--request`，字段随 launcher 配置变化，见 [Python runtime](launcher.md)；使用原启动 nonce，不猜 PID、不手工 kill。
