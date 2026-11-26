---
name: agfsm-run
type: mechanism
description: >
  【机制】用 agfsm 跑一次已就绪的流程：建执行、推进、提交观测、在岔路口选边、收作业、查审计。
  只操作运行状态，不改流程定义。
---

# 跑一次流程（agfsm-run）

先确认能跑：

```powershell
agfsm --version                 # 有版本号，说明 agfsm 可用
agfsm flows --list              # 能看到要跑的 flow，且 available=true
```

任一不满足，这次执行就起不来：先解决安装，再回来跑。

每条命令都要带 `--runs-dir <目录>`（运行记录放哪）和 `--flow <flow-id>`（跑哪个流程）；漏了 `--runs-dir` 会在当前目录建 `runs/`。

## 命令

| 命令 | 干什么 | 会推进吗 |
|---|---|---|
| `init --run-id <r> [--context-file <ctx.json>]` | 建一次执行；流程声明了上下文时必须给文件 | 否 |
| `status --run-id <r>` | 看当前状态、任务单、观测、候选边、作业 | 否 |
| `advance --run-id <r>` | **唯一的推进**：收作业、过门禁、走边 | **是** |
| `submit --run-id <r> --observation <obs.json>` | 交智能体或人的观测，记进审计 | 否 |
| `choose --run-id <r> --edge <e> --by agent\|script` | 岔路口记一条选择；`--by` 用 `status` 里允许的角色 | 否 |
| `stop --run-id <r>` | 中止后台作业 | 否 |
| `runs` | 列出所有执行 | 否 |
| `runs --delete <r> [--force]` | 删执行，默认只删已结束的 | 否 |
| `audit --run-id <r>` | 校验审计链 | 否 |
| `export --run-id <r> --to <目录>` | 导出审计链 | 否 |
| `flows --list` | 列出已装流程，并检查是否可运行 | 否 |

只有 `advance` 推进；`submit` / `choose` / `stop` 只记录，之后还要 `advance`。

`choose` 的 `--by` 看这个状态允许谁来选：

- `agent`：由你选，就填 `agent`；
- `script`：由外部脚本或程序选，就填 `script`；如果流程自带自动选项脚本，`advance` 会直接选好，不会停在 `routing`，也就不需要 `choose`。

## 一次执行的顺序

```powershell
# 1. 建执行
agfsm --runs-dir runs --flow my_flow init --run-id r1 --context-file ctx.json   # 流程没声明上下文时可省略

# 2. 推进到第一个阻塞点
agfsm --runs-dir runs --flow my_flow advance --run-id r1

# 3. 看它停在哪、下一步谁做什么
agfsm --runs-dir runs --flow my_flow status --run-id r1

# 4. 该你做：做事 → 交观测 → 再推进
agfsm --runs-dir runs --flow my_flow submit --run-id r1 --observation obs.json
agfsm --runs-dir runs --flow my_flow advance --run-id r1

# 5. 到终态
agfsm --runs-dir runs --flow my_flow status --run-id r1    # state 是终态、带 verdict
agfsm --runs-dir runs --flow my_flow audit --run-id r1
```

`advance` 会停在五种地方，看返回的 `status`：

| `status` | 停在哪 | 下一步 |
|---|---|---|
| `agent_required` / `human_required` | 该智能体或人做事，任务单在 `status.task` | 做事 → `submit` → `advance` |
| `routing` | 多条边都能走，要选一条，候选在 `candidates` | `choose` → `advance` |
| `running` | 后台脚本还在跑 | 过一会儿再 `advance` 收 |
| `action_done` | 同步脚本刚跑完 | 再 `advance` |
| `terminal` | 结束了，带 `state` 和 `verdict` | 结束；要留证跑 `audit` |

如果 `state=UNEXPECTED`，说明流程本身有问题：把 `status` 里的 `reason` 交给流程作者，不要自己改流程。

## 交观测

- 只写事实：做了什么、产出在哪、指标是多少；不要写「通过 / 不通过」；
- `status.task` 里的 `workdir` 是这次产出的目录，证据路径相对它写；
- 观测可带 `evidence: [{path, sha256}]`；路径或哈希对不上会被拒绝；
- 被拒时看返回的 `reason`，改好观测文件再 `submit`。

## 常见问题

| 现象 | 原因 | 怎么办 |
|---|---|---|
| `submit` 返回 `recorded` 但状态没动 | `submit` 只记录 | 接着跑 `advance` |
| `choose` 报「不允许由 … 选择」 | `--by` 与该状态允许的角色不一致 | 用 `status` 看允许谁来选 |
| `advance` 一直返回 `running` | 后台作业还没结束 | 等一会儿再 `advance`；不要另起进程 |
| 后台作业进程没了 | 主机重启或进程被杀 | `advance` 会收成失败观测，再按图走 |
| 提示版本不一致 | 流程已更新，与本次执行记录的版本不同 | 找流程作者重新发布，执行侧不要动 |
| 报 `context 文件不存在` / 缺字段 | `init` 的上下文不符合流程定义 | 按报错补上下文文件 |
| 忘了 `--runs-dir`，多出一个 `runs/` | 默认落在当前目录 | 每次命令都带上该参数 |
| 终端断了，作业还在跑 | 作业是后台进程，不受终端影响 | 新会话先 `runs`，再 `advance` 收 |

## 不要做

- 不要改流程定义——找作者；
- 不要手工改运行文件，只用上面的命令；
- 不要自己另起后台进程绕开 `advance`；
- 不要在观测里写结论。
