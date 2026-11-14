# tuner CLI 命令与参数参考

> **怎么调**：一律 `python run.py tuner <动词> …`（在仓库根目录执行；`run.py`
> 会自动把源码目录挂进 python 路径，不需要先安装包。装了包的环境里
> `msagent tuner …` 是同一个命令，两种写法等价，团队统一用 `run.py` 形态）。
>
> **退出码**：0＝成功，或 run 以预期方式停下（正常结束、等 AI 接管、人工暂停）；
> 1＝失败或阻塞；2＝命令写错了（用法错误）。脚本里可以用它判断结果。
>
> **`--json`**：加上就输出 JSON（给程序读）；不加就打印给人看的文本。
>
> **`<run_dir>`**：run 目录——一次调优任务的全部记录（数据库、日志、报告）
> 都存在这个目录里。除 `code-id` 外，所有命令都要给这个目录的路径。
>
> **名词速查**：tick＝编排器循环的一拍（取任务→执行→记账）；事件流＝run
> 过程的大事流水账，每条带递增序号；终报＝run 结束后的总结报告；投射报告＝
> 每轮结束后的阶段报告。

---

## 总表：14 个动词

| 动词 | 干什么 | 常用度 |
|---|---|---|
| `run` | 启动一次新的调优任务 | ★★★ |
| `resume` | 继续一个停着的 run（中断恢复／解除阻塞／AI 交接完续跑） | ★★★ |
| `status` | 看当前状态（含最新事件序号，可以当 `events` 的书签） | ★★★ |
| `events` | 看事件流水账（支持从上次看到的地方继续看） | ★★★ |
| `follow` | 终端实时进度画面（人盯守用，无 JSON 输出） | ★★★ |
| `report` | 看报告（结束总结优先，没有就看最新一轮的） | ★★ |
| `approve` | 审批回填（把人对某件待决事项「同意/拒绝」的决定写回去） | ★★ |
| `code-id` | 查「机器上实际安装的代码」是哪个版本（装机后、发车前必跑） | ★★ |
| `pause` | 优雅暂停（等当前这一拍干完再停） | ★ |
| `stop` | 硬停（立即终止进程，可能截断正在跑的活） | ★ |
| `retest` | 环境类阻塞后的两侧同窗重测 | ★ |
| `replay` | 离线复核历史决策（拿当时的判断依据重新算一遍，对答案） | ★ |
| `handoff-prompt` | 打印交接给 AI 会话的提示词（或状态投影，排查用） | ★ |
| `retire` | 退役清理（把 run 在代码树里登记过的改动精确回退） | ★ |

---

## run — 启动新任务

```bash
python run.py tuner run --model Qwen3-30B-A3B --config e2e_config.yaml \
    --dataset golden.jsonl --goal 5 --budget-minutes 240 --auto-agent --detach
```

| 参数 | 必选？ | 不写时的默认 | 作用 |
|---|---|---|---|
| `--model <名>` | **必选** | — | 模型名，用来给 run 目录命名、写记录 |
| `--config <路径>` | 可选 | `e2e_config.yaml` | 配置文件（起服方式、压测口径、调优参数都在里面） |
| `--run-dir <目录>` | 可选 | 按 `tuner-<模型>-<时间戳>` 自动生成 | 指定 run 目录。注意：目录已非空会被拒——继续旧 run 用 `resume` |
| `--runs-root <目录>` | 可选 | 当前目录 | run 目录的父目录（自动命名的 run 放它下面；给了 `--run-dir` 就不用给这个） |
| `--mode <模式>` | 可选 | `full_loop` | `full_loop` 完整流程／`analysis_only` 只做分析／`operator_only` 只做算子优化 |
| `--goal <数>` | 可选 | `5.0` | 目标：吞吐提升百分之几 |
| `--budget-minutes <分钟>` | 可选 | 不设（不限时） | 总时间预算。设了就到点停；续跑时按登记的值继续计时 |
| `--max-rounds <轮数>` | 可选 | 不设 | 最多跑几轮。不设＝不按轮数停，按「达标／候选穷尽／连续无收益」这些条件停 |
| `--dataset <路径>` | 可选 | 无 | golden 问答数据集（精度比对用） |
| `--npu-devices <卡号>` | 可选 | 用配置文件里的值 | 覆盖可见卡号 |
| `--port <端口>` | 可选 | 用配置文件里的值 | 覆盖起服端口 |
| `--max-ticks <数>` | 可选 | 1000 | 循环拍数上限（防失控的保险丝） |
| `--dry-run` | 可选，与 `--detach` 二选一 | 关 | 只打印「将先做什么」，不真跑 |
| `--detach` | 可选，与 `--dry-run` 二选一 | 关 | 转后台跑、命令立即返回（会写 `run.pid` 等记录，`pause`/`stop` 靠它找进程）；之后用 `status`/`events` 看进度 |
| `--json` | 可选 | 关 | 输出 JSON |
| `--auto-agent` | 可选 | 关 | 到交接阶段自动调起对应角色的 AI 会话（默认关＝由人接管） |
| `--agent-max-turns <数>` | 可选 | 按角色取（120） | 单次 AI 会话的步数上限 |
| `--agent-run-test-budget <数>` | 可选 | 不设 | 单次会话里测量次数上限（只对 operator 角色生效） |
| `--agent-approval <策略>` | 可选 | `approve` | AI 会话里工具审批怎么处理：`approve` 自动放行（危险命令仍会被拒）／`reject` 一律拒／`error` 当失败转人工 |

## resume — 继续跑

```bash
python run.py tuner resume <run_dir> --auto-agent [--unblock]
```

| 参数 | 必选？ | 不写时的默认 | 作用 |
|---|---|---|---|
| `<run_dir>` | **必选** | — | run 目录 |
| `--max-ticks <数>` | 可选 | 1000 | 循环拍数上限 |
| `--unblock` | 可选 | 关 | 解除阻塞后继续。注意：先把阻塞原因排除了再用；解除后失败计数重新开始算（不会让旧失败压死新尝试） |
| `--accept-artifact <相对路径>` | 可选，可多次 | 无 | 防篡改门报「某产物文件被改过」而你确认改动是授权的，就登记它、解除拦截 |
| `--auto-agent`／`--agent-max-turns`／`--agent-run-test-budget`／`--agent-approval` | 可选 | 同 `run` | 同 `run` |
| `--detach` | 可选 | 关 | 同 `run`。额外有一道保险：起跑前先探测，run 还有活进程在跑就直接拒（防止两个进程同时驱动一个 run） |
| `--json` | 可选 | 关 | 输出 JSON |

## status — 看状态

```bash
python run.py tuner status <run_dir> [--json]
```

| 参数 | 必选？ | 说明 |
|---|---|---|
| `<run_dir>` | **必选** | run 目录 |
| `--json` | 可选 | JSON 输出（含最新事件序号——程序轮询时用它做 `events --since` 的书签） |

## events — 看事件流水账

```bash
python run.py tuner events <run_dir> [--since 540] [--type phase_decision] [--limit 50] [--follow] [--json]
```

| 参数 | 必选？ | 不写时的默认 | 作用 |
|---|---|---|---|
| `<run_dir>` | **必选** | — | run 目录 |
| `--since <序号>` | 可选 | 0 | 只取序号大于它的事件（书签式续看：先 `status` 记下最新序号，下次从这续） |
| `--type <类型>` | 可选 | 不过滤 | 只看某一类（`phase_decision` 阶段决策／`task_done` 任务完成／`run_stopped` 结束……） |
| `--limit <条数>` | 可选 | 1000 | 最多取多少条 |
| `--follow` | 可选 | 关 | 打印完已有事件后持续等新事件（Ctrl-C 退出）。**程序化调用别用这个**——它永不自动结束 |
| `--json` | 可选 | 关 | 每行一个 JSON |

## follow — 终端实时进度画面

```bash
# 纯观察：挂一个已经在跑的 run（看进度主力形态）
python run.py tuner follow <run_dir> --observe-only

# 自起模式：这个命令自己拉起子进程跑 run；Ctrl-C 会把 run 优雅停住
python run.py tuner follow <run_dir> -- --model X --config e2e_config.yaml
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

## report — 看报告

```bash
python run.py tuner report <run_dir> [--round 2] [--json]
```

| 参数 | 必选？ | 不写时的默认 | 作用 |
|---|---|---|---|
| `<run_dir>` | **必选** | — | run 目录 |
| `--round <轮号>` | 可选 | 终报优先，没有就看最新一轮 | 看指定轮的阶段报告 |
| `--json` | 可选 | 关 | JSON 输出（报告路径＋正文） |

还没有任何报告时退出码 1（不是错误操作，只是没东西可报）。

## approve — 审批回填

```bash
python run.py tuner approve <run_dir> <approval_id> <approved|denied> [--json]
```

| 参数 | 必选？ | 说明 |
|---|---|---|
| `<run_dir>` | **必选** | run 目录 |
| `<approval_id>` | **必选** | 审批编号（`status` 的待决清单里能看到） |
| `<decision>` | **必选**，二选一 | `approved` 同意／`denied` 拒绝。**决定必须由人做出**——这个命令只是把人的决定写回去的入口，不能代替人做决定 |
| `--json` | 可选 | JSON 输出（含剩余待决清单） |

## code-id — 查安装代码身份

```bash
python run.py tuner code-id [--expect "标志性代码文本"] [--json]
```

| 参数 | 必选？ | 说明 |
|---|---|---|
| （无） | — | **唯一不需要 run 目录的命令**——它查的是「机器上装的代码是哪份」，跟哪个 run 无关 |
| `--expect <文本>` | 可选，可多次 | 断言这段文本出现在**装好的**代码里；有一条没找到就退出码 1。用来回答「装进去的是不是我以为的那份」（查仓库不算数，查安装才算） |
| `--json` | 可选 | JSON 输出 |

## handoff-prompt — 交接提示词

```bash
python run.py tuner handoff-prompt <run_dir> [--phase X] [--round 2] [--out 文件] [--json]
```

| 参数 | 必选？ | 不写时的默认 | 作用 |
|---|---|---|---|
| `<run_dir>` | **必选** | — | run 目录 |
| `--phase <阶段>` | 可选 | 当前阶段 | 看指定阶段的提示词（阶段名写错退出码 2） |
| `--round <轮号>` | 可选 | 当前轮 | 看指定轮 |
| `--out <文件>` | 可选 | 打印到屏幕 | 写进文件（方便直接喂给 AI 会话） |
| `--json` | 可选 | 关 | 输出状态投影（AI 会看到的全部事实数据，排查提示词问题用） |

## pause / stop — 停

```bash
python run.py tuner pause <run_dir> [--json]     # 优雅停
python run.py tuner stop <run_dir> [--grace 10] [--json]   # 硬停
```

| 参数 | 必选？ | 说明 |
|---|---|---|
| `<run_dir>` | **必选** | run 目录（两个命令都是） |
| `--grace <秒>`（仅 stop） | 可选，默认 10 | Linux 上先发温和终止信号、等这么多秒还活着再强杀；Windows 对非子进程没有温和信号，直接终止 |

两者区别：**pause** 等当前这一拍干完再停（一拍可能是几分钟到几小时，等不及就用
stop）；**stop** 立即终止（正在跑的活被截断，善后由下次 `resume` 自动处理）。
run 没有活进程时两个都退出码 1。

## retest — 环境阻塞后的两侧重测

```bash
python run.py tuner retest <run_dir> [--json]
```

| 参数 | 必选？ | 说明 |
|---|---|---|
| `<run_dir>` | **必选** | run 目录（必须停在「环境不可比」这类阻塞上；失败熔断类走 `resume --unblock`，不是这个命令） |

作用：把两侧旧记录作废、清出重测通路；实际重跑由 `resume` 驱动。注意两条
前置：重测前代码树要已回退本轮改动（否则基线量的是改过的代码）；基线测完、
重走到达重新部署前要把改动贴回树上。

## replay — 离线复核历史决策

```bash
python run.py tuner replay <run_dir> [--json]
```

| 参数 | 必选？ | 说明 |
|---|---|---|
| `<run_dir>` | **必选** | run 目录 |

事件里记了每次阶段切换当时的判断依据；本命令重新算一遍并与当时结论比对。
**退出码会说话**：0＝全部一致；1＝有不一致（说明判定逻辑在这期间改过，逐条
列出是哪次决策受影响）。

## retire — 退役清理

```bash
python run.py tuner retire <run_dir> [--purge] [--provenance-root <目录>] [--json]
```

| 参数 | 必选？ | 说明 |
|---|---|---|
| `<run_dir>` | **必选** | run 目录（**run 还活着会被拒**——先 stop 再清） |
| `--purge` | 可选 | 默认只盘点报告「可以删什么」；加了这个才真删（删的是本 run 构建产生、且没被后续构建覆盖的产物） |
| `--provenance-root <目录>` | 可选，可多次 | 对照目录：盘点出的「来历不明」文件如果在这个目录里有同名件，就标成「出厂自带嫌疑、勿删」（防止把系统自带的文件当垃圾误删） |

清理范围纪律：只回退/删除 run 自己登记过的改动（「账内」）；没登记过的只报告
不动。退出码 0＝清干净了；1＝有需要人裁决的残留。

---

## 使用建议

1. **装完代码先验再启动**：`code-id --expect "某段新代码的标志性文本"`，
   确认装的是新版本，再 `run`/`resume`；
2. **别在 run 跑着的时候动机器**（装新代码等操作等 run 停了再做）；
3. **前台还是后台**：想盯着看就用 `follow`；无人值守的长任务用 `--detach`；
4. **follow 只是看板**：run 停着等审批时，另开命令行窗口跑 `approve`/`resume`；
5. **续看事件用书签**：`status` 记下最新序号，下次 `events --since <序号>`，
   别每次从头全量读。

> 改动纪律：加/改命令或参数，先改 `tuner_cli_contract.md`（契约档）再动
> `cli.py`，文档和代码同一个提交落——两边不许有谁先行漂移。
