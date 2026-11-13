# tuner CLI 契约（对外接口档）

> **面向对象**：把 tuner 编排器接进自己工作台的调用方（Claude 插件、
> 监控壳、脚本）——命令怎么调、输出怎么读、纪律是什么。
> **定位**：CLI 即契约——动词语义是编排器侧的地盘，本档是两家的边界碑；
> 契约面（词表／JSON 形状／退出码）变更＝版本化呈调用方，不搞静默漂移。
> **配套**：`domain_agent_io_contract.md`（域代理 I/O 契约）、
> `domain_plugin_guide.md`（域插件接入实操）。

---

## 1. 词表：13 动词

| 动词 | 干什么 | `--json` | 退出码 |
|---|---|---|---|
| `run` | 发新车 | ✓（RunOutcome／SpawnInfo） | 0＝closed·handoff·paused；1＝其余；2＝用法错 |
| `resume` | 续跑/解阻塞/接管交接 | ✓（同上） | 同上 |
| `status` | 状态快照（含最后事件序号） | ✓ | 0／1（不是 run 目录） |
| `events` | 事件流（`--since` 游标快照） | ✓（逐行） | 0 |
| `report` | 人读报告（终报优先） | ✓（路径＋正文） | 0／1（无报告） |
| `replay` | 历史判定离线重算 | ✓ | 0 |
| `handoff-prompt` | 当前交接提示词/状态投影 | ✓（投影） | 0 |
| `code-id` | 装好的代码身份 | ✓ | 0／1（--expect 未中） |
| `approve` | 人面审批回填 | ✓ | 0／1（不在待决清单） |
| `pause` | 优雅停泊（tick 边界生效） | ✓ | 0／1（无活进程） |
| `stop` | 硬停机闸（立即终止） | ✓ | 0／1（未能确认退出） |
| `retest` | BLOCKED_ENV 两侧同窗重测 | ✓（报告 dict） | 0／1（拒收） |
| `retire` | 退役清理（账内撤销、账外报告） | ✓（报告 dict＋概览布尔） | 0＝树面全收口且产物面无未竟；1＝需人裁决 |

**退出码总纲**：0＝成功／预期停泊；1＝失败或阻塞；2＝用法错误。

## 2. 机器可读出口（`--json`）

一律 `print` 纯 JSON、不经渲染器；写类动词的形状：

- **run/resume（前台）**：`{run_dir, phase, round_no, ticks, stop_reason,
  detail, handoff_phase?, blocked_reason?}`（`?`＝在场才带）。
- **run/resume（`--detach`）**：`{spawned: true, run_dir, pid, log_path,
  started_at, argv, next_steps[]}`。
- **approve**：`{approval_id, decision, remaining[]}`；不在待决清单＝
  `{error, pending[]}`＋exit 1。
- **pause**：`{requested: true, pid}`／`{error, stop_reason}`。
- **stop**：`{terminated: bool, pid, grace_seconds}`。
- **retest/retire**：报告 dict 原样（retest：ok/reason/invalidated/
  routed_to…；retire 另带 `trees_ok`／`artifacts_ok` 概览布尔，与退出码
  判定同源）。

## 3. `--detach`（脱管起跑）

- 只挂 **run/resume**；与 `--dry-run` 互斥（用法错误 exit 2）。
- 子进程跑**现行前台路径零改**：同一子命令＋全部旗标（剥 `--detach`）＋
  `--run-dir <解析后的绝对路径>`；`--runs-root`／`--json` 不进子进程。
- 父侧起跑前 fail-fast：目录非空拒（run）／**活进程探活拒**（resume——
  双驱动写同一控制态＝双派发风险）；`run.pid`＋`run.proc.json`＋
  `logs/run.log` 自动落盘。
- 平台差异（POSIX `start_new_session`／Windows detached）由起跑器处理。

## 4. 用法钉（插件提示词必须教的纪律）

1. **launch/resume 一律 `--detach`**——前台驱动是小时级循环，工具调用会
   挂到超时；起跑后用 status／events 轮询。
2. **events 禁 `--follow`**（阻塞流永不自止）——轮询形态＝
   `--since <last_seq> --limit N`，游标从 status／上一轮 events 的最大
   seq 取。
3. **approve 的决定必须由人给出**——工具/命令只是回填入口，不代行审批。
4. **pause vs stop 不混用**：pause＝tick 边界优雅停泊（tick 可为分钟到
   小时级）；stop＝硬停机闸（截断在跑任务，善后归下次 resume 校准）。
5. **装→验→起三步分开**：launch 前先跑
   `msagent tuner code-id --expect <锚文本>` 验「装进去的是什么」，
   再发车。
6. **插件面必须显式给 `--run-dir` 或 `--runs-root` 之一**——会话 cwd 与
   run 区没有天然绑定（机器不强制，插件侧纪律）。

## 5. 最小联调配方（Bash 全链）

```bash
# ① 验装（锚文本＝预期码面的标志性字符串）
msagent tuner code-id --expect "E_PRIME_REPROFILE" --json

# ② 脱管发车（run 区根显式给）
msagent tuner run --model Qwen3-30B-A3B \
  --runs-root /data1/xm/orch-smoke --detach --json

# ③ 轮询到停泊（seq 游标逐轮前移）
msagent tuner status <run_dir> --json
msagent tuner events <run_dir> --since 0 --limit 50 --json

# ④ 收卷
msagent tuner report <run_dir> --json
```

## 6. 变更纪律

- 契约面＝词表／JSON 形状／退出码。改任何一项＝**版本化呈调用方**
  （本档更版＋变更说明），不搞静默漂移。
- 加旗标（非契约面的宽松化，如新增可选参数）不构成更版；改语义、
  改形状、改退出码构成。
- 上游语义单源在 `cli.py` 与本档——监控壳 skill 的命令教学以本档为准
  （修订批候排）。
