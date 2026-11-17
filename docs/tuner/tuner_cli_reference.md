# tuner 命令参考（现役版）

在仓库根目录用 `python src/run.py tuner <动词> …` 调用；装好的环境用 `python -m tuner <动词> …`，动词一致。安装包不提供独立可执行命令。退出码通常是 0＝成功或正常停泊，1＝失败或阻塞，2＝参数错误；具体输出以命令结果为准。`<run_dir>` 是一次任务的记录目录，不要指向别的 run。

## 现役命令

| 动词 | 用途 | JSON 输出 |
|---|---|---|
| `run` | 创建并运行新任务 | `--json` |
| `resume` | 恢复停泊任务 | `--json` |
| `status` | 查询状态和最新事件序号 | `--json` |
| `events` | 按序号读取事件，可持续跟随 | `--json`（逐行） |
| `follow` | 终端实时看板 | 无 |
| `report` | 读取终报或指定轮报告 | `--json` |
| `replay` | 用**现役**判定器复核可重算的相位决策 | `--json` |
| `code-id` | 查询实际导入的代码版本 | `--json` |
| `pause` | 下一 tick 边界优雅暂停 | `--json` |
| `stop` | 立即停止任务进程 | `--json` |

旧版的 `approve`、`retest`、`handoff-prompt`、`retire` 不再是现役命令。**不要**为验证本次重构而手动清理老 run。旧七阶段的历史事件可作为档案读取，但现役 `replay` 不保证完整复算已删除的旧算子判定器；旧相位的 run 不能用新版本直接续跑。

## 创建和恢复

```bash
python src/run.py tuner run --model Qwen3-30B-A3B --config e2e_config.yaml \
  --runs-root /data1/xm/orch-smoke --detach --json
python src/run.py tuner resume <run_dir> --unblock --detach --json
```

`run` 必须给 `--model`。`--run-dir` 指定目录；不指定时在 `--runs-root` 下生成（默认当前目录）。非空目录拒绝创建，已有任务用 `resume`。可选参数：`--config`（默认 `e2e_config.yaml`）、`--goal`（默认 5.0）、`--dataset`、`--npu-devices`、`--port`、`--budget-minutes`（默认不设）、`--max-rounds`（默认不设）、`--max-ticks`（默认 1000）、`--agent-max-turns`（外部 kernel agent 单次预算）、`--json`。

`--skip-domains serving,quant` 跳过已接入的可选域；缺省全跑，不能跳过 kernel。名单随任务保存，`resume` 沿用，不通过恢复参数更改。`--mode` 仅接受 `full_loop`。`--dry-run` 只预览首步，与 `--detach` 互斥。`resume --unblock` 只在阻塞原因已排除后使用；`--accept-artifact <相对路径>` 可多次指定，须先人工核实变更，才重新登记产物摘要。`resume` 也支持 `--max-ticks`、`--agent-max-turns`、`--detach`、`--json`。

`--detach` 将 run/resume 转给后台进程并立即返回；先检查是否已有活进程，避免双驱动。先装机、再用 `code-id` 验装、最后发车；运行中的 NPU run 不装机。

## 查询与报告

```bash
python src/run.py tuner code-id --expect 'E_PRIME_REPROFILE' --json
python src/run.py tuner status <run_dir> --json
python src/run.py tuner events <run_dir> --since 540 --limit 50 --json
python src/run.py tuner events <run_dir> --type phase_decision --follow
python src/run.py tuner follow <run_dir> --observe-only

# 自起模式：这个命令自己拉起子进程跑 run；Ctrl-C 会把 run 优雅停住
python src/run.py tuner follow <run_dir> -- --model X --config e2e_config.yaml
```

| 参数 | 必选？ | 说明 |
|---|---|---|
| `<run_dir>` | **必选** | run 目录 |
| `--observe-only` | 可选 | 纯观察：只渲染、不拉子进程；Ctrl-C 只退出画面，不影响 run |
| `--` 之后的透传参数 | 自起模式**必填**（至少 `--model`） | 透传给 `tuner run` 的参数（`--model`/`--config` 等）。**必须用 `--` 分隔**，否则会被 follow 自己的参数解析吞掉。观察模式不要给 |

画面内容：阶段切换时间线、基线读数卡（吞吐/噪声带）、热点排行、kernel agent
的工作面板（基线测量→逐个候选的编辑/精度/耗时→取舍→收卷结论→AI 会话的工具
调用序列）、每个关键决策的理由。数据全部来自事件流和 agent 落盘的文件，
follow 只读不动（不碰 run 的内部状态）。


自启动模式要求指定新的空 run 目录，follow 会将该目录作为绝对路径传给子进程；
若透传了不一致的 --run-dir，或使用 --detach / --dry-run，会在启动前报错。
子进程 stdout/stderr 写入与 run 目录同级的 <run目录名>.follow.log，避免干扰实时画面。
follow 等待子进程结束并返回其真实退出码，退出前刷新最终状态。
--observe-only 继续仅观察已有运行，不启动子进程。

KERNEL agent 面板展示当前槽位的 SDK 主角色与子角色、父子关系和最近 8 条活动摘要，
每条活动正文约 72 字符；支持探测 run 根目录、槽位工作目录及其一层子目录中的
agent-sdk/invocations，并按最近的根调用选择对应角色树，避免混入旧重试记录。
Agent output 单独展示最近 5 条 Agent 文字，包括过程说明、子角色回答和最终总结，
静态渲染保留完整文字；实时画面按终端高度保留输出尾部，并明确提示省略行数。
不包含模型内部思考，完整历史仍以 SDK trace 为准。
轮次按主角色 AssistantMessage 计数，显示已完成轮次/预算；子角色活动单独归属到对应角色。

```bash
python src/run.py tuner report <run_dir> [--round 2] [--json]
python src/run.py tuner replay <run_dir> --json
```

`events --since` 只返回序号大于给定值的事件，配合 `status` 里的最新序号作书签；`--type` 过滤类型，`--limit` 默认 1000。`--follow` 不会自行结束，程序轮询不要用。`follow --observe-only` 只观察；自起模式为 `follow <run_dir> -- --model X ...`，`--` 后透传给 `run`。`report` 默认优先终报，否则最新轮；尚无报告返回 1。`code-id` 是唯一无需 run 目录的命令，`--expect` 可重复以核实安装体。

`replay` 对带冻结判定输入的迁移使用当前判定器复算；无输入时注明无法重算，不应把旧判定器已删除后的不一致解释为当年 run 执行失败。

## 暂停与停止

```bash
python src/run.py tuner pause <run_dir> --json
python src/run.py tuner stop <run_dir> --grace 10 --json
```

`pause` 等当前 tick 结束；`stop` 请求立即结束，POSIX 系统会先等 `--grace` 秒再强制终止。正在执行的工作可能被截断，恢复时由编排器对账。没有活进程时命令会报告失败。
