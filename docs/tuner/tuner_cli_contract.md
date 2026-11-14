# tuner CLI 契约（对外接口档）

> **给谁看**：要把 tuner 编排器接进自己工具的调用方——Claude 插件、监控
> 面板、脚本作者。
> **这份档管什么**：命令怎么调、输出怎么读、有哪些必须遵守的纪律。命令的
> 含义和参数细节以 `tuner_cli_reference.md`（参考篇）为准；**本篇钉住的是
> 接口约定本身**——哪些命令存在、JSON 长什么样、退出码什么意思。改任何
> 一项都要提前通知调用方（见 §7），不能悄悄改。
> **配套**：`domain_agent_io_contract.md`（域 agent 的输入输出约定）、
> `domain_plugin_guide.md`（域 agent 接入实操）。

---

## 1. 命令总表（14 个）

统一形态：`python run.py tuner <动词> …`（装了包的环境 `msagent tuner …` 等价）。
退出码总纲：**0＝成功或预期停下；1＝失败或阻塞；2＝命令写错**。

| 动词 | 干什么 | 有 `--json` | 退出码细则 |
|---|---|---|---|
| `run` | 启动新任务 | ✓ | 0＝正常结束／等 AI 接管／人工暂停；1＝失败或阻塞；2＝用法错 |
| `resume` | 继续跑（恢复／解除阻塞／交接后续跑） | ✓ | 同上 |
| `status` | 状态快照（含最新事件序号） | ✓ | 0；1＝目录不存在或不是 run 目录 |
| `events` | 事件流水账（书签式续看） | ✓（逐行） | 0；1＝目录不对 |
| `follow` | 终端实时进度画面 | 无（纯人看） | 0 |
| `report` | 看报告（结束总结优先） | ✓ | 0；1＝还没有任何报告 |
| `replay` | 离线复核历史决策 | ✓ | 0＝全部一致；**1＝有判定不一致** |
| `handoff-prompt` | 交接提示词／状态投影 | ✓ | 0；1＝没有 run 记录；2＝阶段名写错 |
| `code-id` | 查实际安装的代码身份 | ✓ | 0；1＝`--expect` 有未命中 |
| `approve` | 审批回填 | ✓ | 0；1＝审批编号不在待决清单 |
| `pause` | 优雅暂停 | ✓ | 0；1＝没有活进程 |
| `stop` | 硬停 | ✓ | 0；1＝没能确认进程已退出 |
| `retest` | 环境类阻塞的两侧重测 | ✓ | 0；1＝不满足重测条件 |
| `retire` | 退役清理 | ✓ | 0＝清干净；1＝有需要人裁决的残留；活 run 直接拒 |

## 2. follow（实时进度画面）

```bash
# 纯观察（挂一个已经在跑的 run——看进度主力形态）
python run.py tuner follow <run_dir> --observe-only

# 自起模式（本命令拉起子进程跑 run；Ctrl-C＝把 run 优雅停住）
python run.py tuner follow <run_dir> -- --model X --config e2e_config.yaml --budget-minutes 240
```

follow 画面消费的事件（这也是「哪些事件是进展信号」的官方清单——外接监控
面板照这张表对）：

| 事件类型 | 意思 | 关键字段 |
|---|---|---|
| `phase_decision` | 换阶段了／为什么这么走 | `payload.target`（去哪）、`payload.reason`（为什么） |
| `agent_invoked` / `agent_finished` | 一次 AI 会话的开始／结束 | `payload.role`、`payload.turns` |
| `kernel_brief_materialized` | kernel agent 的任务书已生成（工作区定位锚） | `payload.path`（任务书路径，工作区取它的父目录） |
| `kernel_result_materialized` | kernel 内置实现交卷 | `payload.status` |
| `kernel_impl_notice` | ⚠ 出现冻结的旧实现（新 run 里见到＝配置异常） | `payload.impl` |
| `run_stopped` / `service_released` | 结束原因／服务已回收 | `payload.reason` |
| `op_baseline_result` / `op_decision` | 算子级读数／判定 | 读数字段 |

kernel agent 工作面板的数据源（按文件是否存在自适应）：工作区里
`evidence/tests/*/validation.json`（逐个候选的测量结果）、`evidence/selection.json`
（选了谁、连续几轮没收益）、`agent-sdk/invocations/*/events.jsonl`（AI 会话
每次工具调用的记录）。**全部是 agent 自己落盘的文件**——follow 只读不动，
不碰任何内存状态。

## 3. JSON 输出形状（写类命令）

`--json` 输出纯 JSON 文本、没有任何装饰（程序可以直接解析）。

- **run/resume（前台跑完）**：`{run_dir, phase, round_no, ticks, stop_reason, detail}`，
  交接时多一个 `handoff_phase`，阻塞时多一个 `blocked_reason`；
- **run/resume（`--detach` 后台起跑）**：`{spawned: true, run_dir, pid, log_path,
  started_at, argv, next_steps[]}`（进程已起、立即返回）；
- **approve**：`{approval_id, decision, remaining[]}`；编号不在待决清单时
  `{error, pending[]}`＋退出码 1；
- **pause**：成功 `{requested: true, pid}`；失败 `{error, stop_reason}`；
- **stop**：`{terminated, pid, grace_seconds}`；
- **retest／retire**：完整报告原样输出（retest：作废了多少条记录、路由到
  哪个阶段；retire 另带 `trees_ok`／`artifacts_ok` 两个总括布尔，和退出码
  同源）。

## 4. `--detach`（转后台）

- 只对 **run／resume** 有效；和 `--dry-run` 互斥（预览是前台的事）；
- 命令立即返回，任务转给后台子进程跑（和前台跑的是同一条代码路径）；
  `run.pid`、`run.proc.json`、`logs/run.log` 自动落盘；
- 起跑前先检查：run 是「目录已非空」（run）或「还有活进程」（resume）就
  拒绝——防止两个进程同时驱动一个 run；
- 后台起来后，进度一律用 `status`／`events` 轮询看。

## 5. 使用纪律（外接工具必须遵守的六条）

1. **启动和续跑一律加 `--detach`**——前台跑是小时级的，工具调用会挂到
   超时。起跑后用 `status`／`events` 轮询进度；
2. **`events` 别用 `--follow`**（它永不自动结束，程序会卡死）。程序化看进度
   的正确姿势：`status` 拿最新序号 → `events --since <序号> --limit N`，
   下一轮把序号前移；
3. **`approve` 的同意/拒绝必须由人决定**——命令只是把人的决定写回去的
   入口，AI 不得代替人做决定；
4. **`pause` 和 `stop` 别混用**：pause 等当前工作干完再停（可能等几分钟到
   几小时）；stop 立即杀（善后下次续跑时自动处理）；
5. **装完代码先验证再启动**：发车前先
   `python run.py tuner code-id --expect <新代码的标志性文本> --json`，
   确认装的是你以为的那份；
6. **外部环境没有「当前目录」概念**——插件/脚本里必须显式给 `--run-dir`
   或 `--runs-root` 之一，别依赖运行目录碰巧在 run 区。

## 6. 最小联调全链（脚本可直接抄）

```bash
# ① 验装（标志性文本＝预期新版本的代码片段）
python run.py tuner code-id --expect "E_PRIME_REPROFILE" --json

# ② 后台发车（run 区根目录显式给）
python run.py tuner run --model Qwen3-30B-A3B \
  --runs-root /data1/xm/orch-smoke --detach --json

# ③ 轮询到停（每轮把 --since 的序号前移）
python run.py tuner status <run_dir> --json
python run.py tuner events <run_dir> --since 0 --limit 50 --json

# ④ 收卷
python run.py tuner report <run_dir> --json
```

## 7. 变更纪律（我们怎么对待这份契约）

- 契约面＝**命令清单／JSON 形状／退出码**。改任何一项＝先更版本号、写变更
  说明通知调用方，再动代码；
- 只加新的可选参数（不动现有命令的含义和输出）不算破坏性变更；
- 参考篇（`tuner_cli_reference.md`）与本篇同源：改接口时两份一起改、和代码
  同一个提交，不留漂移窗口。
