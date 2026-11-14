# tuner CLI 命令与参数参考

> 调起形态：**一律 `python run.py tuner <动词> …`**（源码树薄壳；`msagent`
> 前门随仓瘦身退役，本档不使用该形态）。`run.py` 把仓 `src/` 直插
> `sys.path` 后进同一 CLI，与历史 `msagent tuner` 命令面完全同构。
>
> 退出码总纲：**0＝成功／预期停泊；1＝失败或阻塞；2＝用法错误**。
> `--json`＝机器可读出口（写类动词附产物路径；缺省打印人读文本）。
> 全部动词均只对单个 run 目录操作；`<run_dir>`＝run 目录路径。

---

## 总表：14 动词

| 动词 | 干什么 | 常用度 |
|---|---|---|
| `run` | 发新车（新 run 从 INIT 起全弧） | ★★★ |
| `resume` | 续跑/解阻塞/接管交接点 | ★★★ |
| `status` | 状态快照（含最后事件序号，可做 events 游标） | ★★★ |
| `events` | 事件流读取/尾随 | ★★★ |
| `follow` | 终端实时进度视图（本仓新加） | ★★★ |
| `report` | 人读报告（终报优先，否则最新投射报告） | ★★ |
| `approve` | 人面审批回填 | ★★ |
| `code-id` | 装好的代码身份核对 | ★★（装机/发车前必跑） |
| `pause` | 优雅停泊（tick 边界生效） | ★ |
| `stop` | 硬停机闸（立即终止） | ★ |
| `retest` | BLOCKED_ENV 两侧同窗重测 | ★ |
| `replay` | 历史判定离线重算 | ★ |
| `handoff-prompt` | 当前交接提示词/状态投影 | ★ |
| `retire` | 退役清理（账内撤销、账外报告） | ★ |

---

## run — 发车

```bash
python run.py tuner run --model Qwen3-30B-A3B --config e2e_config.yaml \
    --dataset golden.jsonl --goal 5 --budget-minutes 240 --auto-agent
```

| 参数 | 缺省 | 作用 |
|---|---|---|
| `--model <名>` | 无 | 模型名（run 目录命名与账本记录用） |
| `--config <路径>` | `e2e_config.yaml` | e2e 配置文件路径 |
| `--run-dir <目录>` | 按模型名＋时间戳生成 | 指定 run 目录 |
| `--mode <模式>` | `full_loop` | 意图模式：`full_loop` 完整循环／`analysis_only` 仅分析／`operator_only` 仅算子优化 |
| `--goal <百分比>` | `5.0` | 目标收益百分比（user_goal 声明后快速通道生效） |
| `--budget-minutes <分>` | 不设 | 墙钟预算；缺省不设（无硬截断），显式传值才开预算窗。**存量 run 登记值随 resume 重臂** |
| `--max-rounds <数>` | 不设 | 轮次上限；缺省不设（与 skill 模式停止条件同口径，仅按 goal/噪声带/候选耗尽等判定），显式配置才生效 |
| `--dataset <路径>` | 无 | golden 问答数据集路径（PREFLIGHT 金样例门要求在场） |
| `--npu-devices <卡串>` | 无 | NPU 可见卡面 |
| `--port <端口>` | 无 | 起服端口 |
| `--max-ticks <数>` | `1000` | tick 次数上限（防失控护栏） |
| `--dry-run` | 关 | 只规划不执行（打印任务清单） |
| `--detach` | 关 | 转投后台（落 run.pid，供 stop/pause 用）；缺省前台 |
| `--runs-root <目录>` | 当前目录 | run 根目录（`tuner-<模型>-<时间戳>` 落其下） |
| `--json` | 关 | JSON 出口 |
| `--auto-agent` | 关 | 交接阶段自动调起对应角色的 AI 会话（缺省关＝人接管） |
| `--agent-max-turns <数>` | 角色缺省（120） | 单次调起的轮次上限 |
| `--agent-run-test-budget <分>` | 不设 | 会话内 run_test 时间上限（只对 operator 有效） |
| `--agent-approval <策略>` | `approve` | 会话内审批策略：`approve` 自动放行／人工面板／`reject` 一票拒／`error` 失败转人工 |

## resume — 续跑

```bash
python run.py tuner resume <run_dir> --auto-agent [--unblock]
```

| 参数 | 缺省 | 作用 |
|---|---|---|
| `<run_dir>` | 必填 | run 目录 |
| `--max-ticks <数>` | `1000` | tick 上限 |
| `--unblock` | 关 | 解除 BLOCKED 停车态并重置失败计数分界（熔断类不进机器 BLOCKED 的用 run 级旗标；**先修因再解**：解除后同量具再两连败先停派递修法） |
| `--accept-artifact <id>` | 无 | 人工核对后按当前盘面登记产物摘要、解除防篡改门（与 --unblock 分开用） |
| `--auto-agent`／`--agent-max-turns`／`--agent-run-test-budget`／`--agent-approval` | 同 run | 同 run |
| `--detach`／`--json` | 同 run | 同 run |

## status — 状态快照

```bash
python run.py tuner status <run_dir> [--json]
```

出当前相位/轮号/最后事件序号（`--json` 带机器面）。最后序号可做 `events --since` 游标。

## events — 事件流

```bash
python run.py tuner events <run_dir> [--since 540] [--type phase_decision] [--limit 50] [--follow] [--json]
```

| 参数 | 缺省 | 作用 |
|---|---|---|
| `--since <seq>` | 0 | 只取序号大于它的事件（游标；配合 status 记下的最后序号续看） |
| `--type <类型>` | 无 | 过滤单类型（`phase_decision`/`task_done`/`run_stopped`…） |
| `--limit <数>` | 1000 | 条数上限（非 follow 模式） |
| `--follow` | 关 | 打印完已有事件后持续尾随新增（Ctrl-C 退出） |
| `--json` | 关 | 逐行 JSON 输出 |

## follow — 终端实时进度视图（新）

```bash
# 纯观察（挂已在跑的 run——demo/盯守主力形态）
python run.py tuner follow <run_dir> --observe-only

# 自起模式（本工具拉起子进程跑 run；Ctrl-C 转发 SIGTERM＝run 走停泊）
python run.py tuner follow <run_dir> -- --model X --config e2e_config.yaml
```

| 参数 | 缺省 | 作用 |
|---|---|---|
| `<run_dir>` | 必填 | run 目录 |
| `--observe-only` | 关 | 纯观察：只渲染不拉子进程；Ctrl-C 只退观察、不碰 run |
| （透传 `run` 参数） | — | 非观察模式下 `--` 之后透传给 `tuner run`（`--model`/`--config` 等） |

**展示内容**：相位切换时间线、baseline 读数卡（throughput/noise band）、
profiling 热点、kernel agent 内环工作流面板（baseline 测量→逐 candidate
编辑/精度/耗时→selection keep/淘汰→stop verdict→SDK 会话工具序列→交卷
status）、决策路由（keep_continue/域接手/收口/needs_input 停车）。
数据源＝脊柱事件流＋agent 自己落盘的产物（严格只读，黑盒不可见纪律）。

## report / approve / code-id / handoff-prompt

| 动词 | 形态 | 参数 |
|---|---|---|
| `report` | `report <run_dir> [--round N] [--json]` | 人读报告；`--round` 指定轮的投射报告（缺省终报优先） |
| `approve` | `approve <run_dir> <approval_id> <decision> [--json]` | 人面审批回填（id 在 status 的待决清单可见；decision 与 store 语义一致） |
| `code-id` | `code-id [--expect <锚文本>] [--json]` | 装好的代码身份；`--expect` 核对锚文本（装进去的是什么——装机后必跑） |
| `handoff-prompt` | `handoff-prompt <run_dir> [--phase X] [--round N] [--out <文件>] [--json]` | 交接提示词/状态投影；`--phase` 缺省取当前；`--out` 写文件（供外部会话直接喂） |

## pause / stop / retest / replay / retire

| 动词 | 形态 | 说明 |
|---|---|---|
| `pause` | `pause <run_dir> [--json]` | 优雅停泊：tick 边界生效（不打断测量中段） |
| `stop` | `stop <run_dir> [--grace 10] [--json]` | 硬停机闸：POSIX 先 SIGTERM 宽限再 SIGKILL（Windows 子进程无组合信号直接终止） |
| `retest` | `retest <run_dir> [--json]` | BLOCKED_ENV 两侧同窗重测（只对通道类阻塞；熔断类走 resume --unblock） |
| `replay` | `replay <run_dir> [--json]` | 历史判定离线重算（事件带判定输入，可脱离运行环境复算） |
| `retire` | `retire <run_dir> [--purge] [--provenance-root <目录>] [--json]` | 退役清理：账内改动精确撤销、账外只报告；`--purge` 才删产物（mtime 分界防误删已被复用件）；`--provenance-root` 对照目录判「出厂标配嫌疑/来历不明」；活 run 拒收（先停再清） |

---

## 用法纪律（照录自契约档，全部适用）

1. **装→验→起三步分开**：装机后 `code-id --expect` 核对，再发车/resume——
   验的是装进去的那份；
2. **mid-run 勿装机**：run 进行中不动 NPU 机现场；装机排停泊窗；
3. **--detach 与前台的选择**：要挂 follow/盯日志用前台或 `follow` 自起；
   无人值守长弧用 `--detach`（落 pid，pause/stop 才够得着）；
4. **暂停类交互**：follow 是纯观察者——run 停泊等审批时，另开
   `approve`/`resume` 命令处理，不同屏代点；
5. **游标纪律**：跨窗口盯守用 `status` 记最后序号＋`events --since` 续看，
   不重复全量读。

> 词面变更＝契约变更：加动词/加旗标/改退出码须先过
> `docs/tuner/tuner_cli_contract.md` 评审再动 `cli.py`——同 commit 落，
> 不留漂移窗口。
