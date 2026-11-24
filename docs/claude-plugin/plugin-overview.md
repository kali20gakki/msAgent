# msagent-tuner2 插件现状总览

> 历史注记：本文写于插件独立目录形态时期（`plugins/claude/msagent-tuner2/` 自带
> `msagent/` 冻结副本）。插件现已合入 tuner-orchestration 仓根（插件根 = 仓根 =
> 工程根），文中插件目录路径对应现在的仓检出根，口径以 [README.md](../../README.md) 为准。

> 第二代本地插件与上游工程的关联、改造封装、远程环境与传输方式的一页速览。
> 步骤目录（checklist）的设计细节见 `step-catalog-design.md`（已实施）。

## 0. 为什么有两代插件

上游 tuner-orchestration 分支在旧插件封装之后有大量更新（kernel 重构、中断续跑、
OptiX 域接入、异常兜底，121 文件 ±8k 行），担心新引擎让旧插件失效。做法是**两代共存**：
旧 `msagent-tuner` 原样保留作回退，新 `msagent-tuner2` 基于新代码独立成包。两代命令
（`/msagent-tuner` vs `/msagent-tuner2`、`/msagent-watch` vs `/msagent-watch2`、
`/msagent-close` vs `/msagent-close2`）、pane id、设置键（`msagent-tuner@inline` vs
`msagent-tuner2@inline`）互不冲突，可同装同用。

| | msagent-tuner（旧，勿动） | msagent-tuner2（本插件） |
|---|---|---|
| 冻结副本基线 | `3c3e646`（11 月中旬） | `b91407b`（2026-11-23 同步，`tuner-orchestration`） |
| 引擎形态 | kernel 走 `E_PRIME_REPROFILE` 相位 | kernel 进域链为 `DOMAIN_KERNEL`（首位）；PROFILE 相位退役（画像移进 kernel agent 的 profile-agent 原生子代理，控制面只留恢复入口）；域回账件 v1.3（`result.json`，`domain_verdict.json` 下线）；hyperparam 由 optix agent 承接（role `optix`）；多设备生命周期 |
| 自带 git | 有（gitcode.com/melina/msagent-tuner-plugin.git） | 无（纯交付物） |

2026-11-21 适配核对：插件分支外层已包含 `tuner-orchestration` 的 `679fe80`，
但内置副本仍停在旧版 `30d7d22`。本次同步内置 `src/` 到 `679fe80`，保留四个
进度展示补丁文件，补齐此前被忽略规则漏掉的 Kernel、OptiX 和 profile-agent 提示词。
包含 Kernel 多算子任务循环、`kernel:` 配置、吞吐声明、异常收尾；源码基线和补丁
清单记录在 `msagent/upstream.json`。外层业务源码未改。

2026-11-23 二次同步（`679fe80` → `b91407b`，11 个提交）：上游把 optix 域的 PD
寻优重构为 OptiX 原生 Skill 工作流（`pd_search`/`pd_delta`/`pd_benchmark` 退役，
新增 `pd_inputs`/`pd_round`/`pd_delivery`/`pd_guard`/`pd_resources`），result
schema 新增 `pd_parameter_delta` 提案类型，域执行器加 PD 端口授权校验。同步
17 个 src 文件；四个展示补丁文件未被上游触碰，零三方合并。插件侧适配仅一处：
`model.ts` 段表"实测"正则补认 `pd_round`（`pd_delivery` 天然命中 `deliver`）；
桥接层无改动（相位词、invocation 命名、result 版本 1.3 均未变）。同期 rebase
合入同事三个 kernel 侧补丁提交（`98d921c`/`c22b2c7`/`3a69f39`：perf 轮次约束、
profiling 归属、部分部署释放），插件侧补丁总账以 `msagent/upstream.json`
为准（12 modified + 6 added）。

## 1. 与原工程的关联：一层壳 + 一个冻结副本

```
<checkout>/                        ← 分支 tuner-orchestration-claude-plugin
├── src/                            ← 上游源码（合并后），勿直接改
└── plugins/claude/
    ├── msagent-tuner/              ← 旧插件（独立 git，勿动）
    └── msagent-tuner2/             ← 本插件（随分支入库，可独立交付）
        ├── hooks/                  ← TS：register / model / view（pane 渲染与状态）
        ├── bridge/                 ← Python：watcher（轮询推协议行）/ launcher（起 run）
        ├── skills/、scripts/、tests/
        ├── step-catalog-design.md  ← 步骤目录方案文档（已实施）
        └── msagent/                ← 冻结副本：b91407b 的 src + pyproject + uv.lock
```

关键事实：

- 冻结副本 = `b91407b` 的源码 + 与旧插件同套的 fork 式修改（见下表）
- `version.info` 记录 `Commit=679fe80, Date=2026-11-21`
- 冻结副本相对上游的改动集中在：

| 文件 | 改动 |
|---|---|
| `msagent/src/tuner/state/progress.py`（新增） | `PHASE_CATALOG`（kernel 条目 phase 指向 `DOMAIN_KERNEL`；profile 条目改为恢复入口文案）+ `STEP_TITLES` + `RunProgress`（进度文件生命周期；2026-11 起 `STATE_FILE` 改道 `state/progress.json`——run 根 `state.json` 让位给上游 PR #29 的 Workflow 快照，旧位 `LEGACY_STATE_FILE` 只作装载回退）；SUMMARIZERS 适配 v1.3——kernel 读 `kernel_result.json`、域读 `domains/<slot>/…/result.json`，实测/累计改读脊柱账本（`round-N/round-N.json` 的 `e2e.gain_vs_baseline_pct`、`state/verdict-N.json` 的 `derived_state.cumulative_gain_vs_baseline_pct`，见 `_measured_gains`）；`expand_plan_rounds` 随 profile 退役删除 |
| `msagent/src/tuner/state/progress_catalog.py`（新增） | AST 解析 handlers.py 出步骤骨架；`HANDLER_OF_PHASE` 只路由 `_init/_preflight/_baseline/_close`（PROFILE 无规划函数、域函数不进步骤目录） |
| `msagent/src/tuner/coordinator.py`（挂点，保留上游 crashed 收尾） | 起跑置 running、`_apply_decision` 走 `_progress_transition`、CLOSE 分支 final_report 收账、`_dispatch_planned` begin_step/note、unblock 重入、`_record_stop` 收口；expand 钩子随 profile 退役移除 |
| `msagent/src/tuner/executors/benchmark.py`（小改） | golden metrics 补 `repeat` / `prediction_samples`（`_count_samples`；perf 侧 repeat 已上游化） |

- 插件侧（不在冻结副本里）对新引擎的适配：
  - `bridge/watcher.py`：`TERMINAL_REASONS` 增加 `"crashed"`（不加 pane 会等死进程）；
    `PROFILE_PHASES` 保留 `E_PRIME_REPROFILE` 仅为挂看旧 run 目录
  - `hooks/view.tsx`：`DOMAIN_KERNEL` / 旧 `E_PRIME_REPROFILE` 都按 `agent N` 面包屑画
  - `hooks/model.ts`：agent 进度行推广——每个在跑的 agent 一行（相位 agent 先、委派子代理
    随后，非 agent 相位也画）；段表按角色分派（kernel 归因/提案/实测/判定、profile-agent
    理解/采集/分析、其余域 agent 预检/准备/实测/交卷）；hyperparam 槽由 role `optix` 认领
  - 测试：spine 主路径走 `DOMAIN_KERNEL`，另留 legacy `E′` 兼容断言；夹具
    `tests/fixtures/tuner-test-run/` 是旧引擎录制数据（steps 键序断言不受相位改名影响，保持原样）

## 2. 插件做了什么（封装面，与旧插件同构）

- `/msagent-tuner2` 命令：launcher 起 run + pane 跟随；`/msagent-watch2 <dir>` 挂看已有
  run、`/msagent-close2` 关 pane；skill `/msagent-tuner2:msagent-tuner2-setup`
- repo 解析回退链 / python 解析链 / pane 展示 / 数据流与旧插件完全一致，见旧插件
  `../msagent-tuner/README.md`（本插件 README 同文，仅标识不同）

## 3. 历史远程环境（本次更新未部署）

```
ssh root@1.95.169.72（8× Ascend 910B4）
容器：docker exec -it pjx-tuner（vllm-ascend v0.23.0，CANN 9.1.0）
挂载：宿主 /root/pjx ←→ 容器 /workspace
```

旧插件已在远端（`pluginConfigs["msagent-tuner@inline"]` 等见 `../msagent-tuner/plugin-overview.md`）。
**本插件已部署（2026-11-20）**，两代隔离事实：

| 面 | msagent-tuner（旧） | msagent-tuner2（新） |
|---|---|---|
| 插件目录 | `/root/pjx/msagent/plugins/claude/msagent-tuner` | `…/msagent-tuner2` |
| run 产物 | 插件内 `msagent/artifacts/plugin-runs/` | 自己的 `msagent/artifacts/plugin-runs/`（两棵树互不相见） |
| e2e config | `/root/pjx/conf/e2e_config.yaml`（端口 8007） | `/root/pjx/conf/e2e_config_tuner2.yaml`（端口 8008；`npu_devices` 同为 6,7） |
| venv | `/root/pjx/envs/msagent`（**两代共用**——两版 uv.lock/pyproject 逐字节相同，远端 import 烟测与 pytest 已验证，不做任何 sync） | 同左（只读使用） |

再部署（本地有改动时同步）：

```bash
cd /Users/melinapan/Desktop/msagent-plugin/msagent-melina/msagent
# 只同步本插件目录——整目录 rsync 会连旧插件一起覆盖，旧插件是回退路径，保持原样
# --delete 清掉上游已删除的旧文件（防 6f7028e 残留文件被 import）；artifacts/ 排除保护
rsync -av --delete --exclude='__pycache__' --exclude='.DS_Store' --exclude='*.pyc' \
  --exclude='.pytest_cache' --exclude='.openbitfun' --exclude='*.tsbuildinfo' \
  --exclude='msagent/artifacts/' \
  plugins/claude/msagent-tuner2 root@1.95.169.72:/root/pjx/msagent/plugins/claude/
```

容器侧 `pluginConfigs["msagent-tuner2@inline"]` 已配置（python `/workspace/envs/msagent/bin/python`
/ model `Qwen3-0.6B` / dataset `/workspace/conf/golden_prompts.jsonl` / pathPrefix
`/workspace/envs/aisbench/bin` / config `/workspace/conf/e2e_config_tuner2.yaml`；
改前备份在容器 `settings.json.bak-tuner2-deploy`）。启动：
容器内 `cd /workspace/msagent && CLAUDE_CODE_ENABLE_FUNCTION_HOOKS=1 claude --plugin-dir plugins/claude/msagent-tuner2`。

## 4. 历史测试面（2026-11-20，30d7d22 适配后）

| 面 | 命令 | 结果 |
|---|---|---|
| 插件 Python（本地） | 插件目录 `python3 -m pytest tests -q` | 174 passed |
| 插件 Python（远端容器） | `ssh root@1.95.169.72 "docker exec pjx-tuner bash -lc 'cd /workspace/msagent/plugins/claude/msagent-tuner2 && python3 -m pytest tests -q'"` | 174 passed（2026-11-20 部署后实测） |
| 插件 TS | 仓根 `claude plugin test plugins/claude/msagent-tuner2` | 183 pass / 0 fail |
| 结构校验 | 仓根 `claude plugin validate plugins/claude/msagent-tuner2 --strict` | 通过 |
| 部署核验 | md5 对照 coordinator.py/progress.py/model.ts/view.tsx；共享 venv 导入烟测 | 一致 / 通过 |

注意：pytest 要在**插件目录**跑——仓根的测试面是 msagent 上游自己的（本机 python 3.9
跑不了上游面，需 3.11+ 与 claude-agent-sdk 等）；冻结副本 `compileall` 通过。

## 5. 本次同步验证与后续升级

2026-11-21 Windows 验证（全部显式从 `msagent/src` 导入，避免误测外层源码）：

- 插件 Python：175 passed；5 项依赖 Linux PATH、`/tmp`、路径分隔符或进程组的旧测试未运行。
- 内置 Kernel、协调器、CLI、相位机、域结果与收账回归：473 passed、14 skipped，613 subtests passed。
- 新增源码一致性测试：除了清单中的四个展示文件，内置与外层源码逐文件一致；三套角色提示词完整。
- 新增崩溃贯通测试：故障后 run 和 pane 均收口为 crashed，并调用服务回收。
- 本机没有 Claude Code CLI，未重跑 pane TS 测试、插件 strict 校验或 NPU 端到端实验。

复验时先设置 `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`、`PYTHONUTF8=1`，并将
`PYTHONPATH` 指向插件的 `msagent/src`；pytest 加 `-o pythonpath=` 防止仓根配置覆盖。
插件测试与仓根测试分进程执行，避免同名测试模块和包混入。

后续升级按以下顺序执行：

1. fetch 后核对分支关系，把最新上游提交合入插件分支，保留插件独立提交。
2. 同步内置源码及依赖文件；`upstream.json` 的 `modified_sources` 两项人工合并，
   `added_sources` 两项保留。不要删除运行产物、配置或本地环境。
3. 更新 `upstream.json` 和 `version.info`；确认角色提示词仍被 Git 跟踪。
4. 运行源码一致性、插件及内置运行时回归；Linux 上补跑完整 bridge 测试，
   安装 Claude Code 后执行 README 的 pane test 与 strict 校验，再发布插件。

`kernel.goal_throughput_pct` 只作用于 Kernel；pane 的顶部目标仍来自外层 run。
示例默认 null，沿用 brief，避免两个目标不一致。`max_rounds` 是本次 Kernel 的
算子任务数，区别于外层域调用轮数和 `--agent-max-turns`。
