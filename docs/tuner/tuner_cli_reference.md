# tuner 命令参考（现役版）

本档是**参数级**查表面：每个动词有哪些参数、哪些必选、缺省是什么、语义是什么。
程序化调用的约定（JSON 形状、轮询纪律）见 [命令契约](tuner_cli_contract.md)；
域 agent 的文件接口见 [I/O 规约](domain_agent_io_contract.md)。

本档与 `src/tuner/cli.py` 的解析器**同 commit 同版**：旗标增删改要同时改这里。

---

## 0. 入口与全局面

| 入口形态 | 命令 | 适用 |
|---|---|---|
| 裸检出引导器 | `python src/run.py tuner <动词> …` | 在仓库根目录执行（引导器把 `src/` 挂进 `sys.path`） |
| 安装态模块入口 | `python -m tuner <动词> …` | `pip/uv install -e .` 过的环境，动词与旗标完全一致 |

安装包**不提供**独立可执行命令（旧 `msagent` 命令已随工作台退役）。

**根层参数**（在 `tuner` 之前给）：

| 参数 | 必选？ | 说明 |
|---|---|---|
| `-h` / `--help` | 可选 | 打印总览帮助并退出 0 |
| `-V` / `--version` | 可选 | 打印版本横幅（版本/commit/构建日期/仓库）并退出 0 |

不带任何参数执行＝打印总览帮助、退出 0；给了 `tuner` 但没给动词＝点名可用动词、
**退出 2**（用法错误）。`python src/run.py tuner --help` 以及
`python src/run.py tuner run --help` 走 argparse 原生帮助。

**退出码口径**（三值，全动词统一）：

| 码 | 含义 |
|---|---|
| 0 | 成功，或预期停泊（`closed`/`handoff`/`paused`） |
| 1 | 失败、阻塞、读取不到（run 记录缺席、报告缺席、目录不是 run 目录、`--expect` 有一项不命中、`replay` 有重算不一致、`pause`/`stop` 没有活进程） |
| 2 | 用法错误（动词缺席、`--skip-domains` 名字不在登记表、`follow` 自起模式参数冲突） |

`--json` 输出供程序读，诊断文本可能走 stderr——**调用方必须同时看退出码**，
不可只凭输出里出现某字段判成功。

`<run_dir>` 是一次任务的记录目录；不要把别的 run 的目录传进来。

---

## 1. 动词总表

| 动词 | 用途 | 需要 run_dir | JSON 输出 |
|---|---|---|---|
| `run` | 新建并驱动一次 run | 否（`--run-dir`/`--runs-root` 指定落位） | `--json` |
| `resume` | 续跑停泊/中断的 run | **是** | `--json` |
| `status` | 当前状态＋最新事件序号 | **是** | `--json` |
| `events` | 按序号读事件流，可持续尾随 | **是** | `--json`（逐行） |
| `follow` | 终端实时看板（可自起 run） | **是** | 无 |
| `report` | 读终报或指定轮报告 | **是** | `--json` |
| `replay` | 用**现役**判定器复核可重算的相位决策 | **是** | `--json` |
| `code-id` | 查实际导入的代码身份 | **否**（唯一不需要） | `--json` |
| `pause` | 下一 tick 边界优雅暂停 | **是** | `--json` |
| `stop` | 立即停止 run 进程 | **是** | `--json` |

旧版 `approve`、`retest`、`handoff-prompt`、`retire` 已不是现役命令。
**不要**为验证重构手动清理老 run。旧七阶段的历史事件可当档案读，但现役
`replay` 不保证复算已删除的旧算子判定器；旧相位的 run 不能用新代码直接续跑。

---

## 2. `run`——新建并驱动

```bash
python src/run.py tuner run --model Qwen3-30B-A3B --config e2e_config.yaml \
  --runs-root /data1/xm/orch-smoke --json
```

| 参数 | 必选？ | 缺省 | 语义 |
|---|---|---|---|
| `--model <名>` | **必选** | — | 模型名（用于 run 目录命名与记录） |
| `--config <路径>` | 可选 | `e2e_config.yaml` | e2e 配置文件路径 |
| `--run-dir <路径>` | 可选 | 按模型名＋时间戳生成 | 显式指定 run 目录 |
| `--runs-root <路径>` | 可选 | 当前目录 | 在其下生成 `tuner-<模型>-<时间戳>`；目录解析是父侧一次性职责，不进 intent、不传子进程 |
| `--mode <值>` | 可选 | `full_loop` | 意图模式，**词表只有 `full_loop`** |
| `--budget-minutes <浮点>` | 可选 | **不设** | 墙钟预算（分钟），覆盖 YAML total_minutes。缺省无墙钟截断（与 skill 模式同口径）；显式传值才开预算窗，`resume` 按 runs 表登记值重臂 |
| `--total-rounds <整数>` | 可选 | **不设** | 总业务轮数上限，覆盖 YAML total_rounds；默认权重 quant 0.50、kernel／hyperparam 各 0.25，serving 不参与 |
| `--max-rounds <整数>` | 可选 | **不设** | 轮次上限。缺省不硬编码轮数，靠候选耗尽/连续无收益判停；显式传值才开上限窗 |
| `--max-ticks <整数>` | 可选 | `1000` | tick 数上限（防御性） |
| `--agent-max-turns <整数>` | 可选 | 旧调用随 brief 缺省（250） | 旧调用的 SDK turns 上限；新 budget_control 模式不作为业务轮数上限 |
| `--dataset <路径>` | 可选 | 无 | 可选的问答数据集引用；GPQA 基线使用 YAML 的 `aisbench.gpqa_dataset_dir` |
| `--npu-devices <逗串>` | 可选 | 随配置解析 | 覆盖可见卡号 |
| `--port <整数>` | 可选 | 随配置解析 | 覆盖服务端口 |
| `--skip-domains <逗串>` | 可选 | 全跑 | 跳过已接入的可选域 agent，见下 |
| `--dry-run` | 可选 | 关 | 只规划不执行，前台直接打印将派发的首步（不转投——后台日志无人看） |
| `--foreground` | 可选 | 关 | 前台跑：输出直打终端，Ctrl-C 即停。**缺省＝后台 detached**（会话拆线不连带杀驱动） |
| `--json` | 可选 | 关 | 以 JSON 输出 |

**缺省 detached（1209 死因刀）**：`run`/`resume` 不带 `--foreground` 时驱动进程
经独立会话（`start_new_session=True`）起跑——终端退出、ssh 拆线、Ctrl-C 都不
连带杀驱动。历史教训：前台跑在 `docker exec` 会话里，客户端拆线 → dockerd
`broken pipe` → SIGHUP 连带杀驱动且任何进程内兜底都来不及落账（事件流戛然
而止、死因只能事后翻 dockerd journal 取证）。盯画面/调试才用 `--foreground`；
旧脚本里的 `--detach` 仍是合法旗标（隐藏兼容），语义与缺省一致。

**目录落位解析序**：`--run-dir` 显式值 ＞ `--runs-root` 下生成 ＞ 当前目录下生成。
新建要求目录为空（或不存在）；目录已非空＝拒绝创建、退出 1，续跑请用 `resume`。

### 执行环境（existing-container）

当前仓库只承诺 existing-container：两个环境入口都是容器内绝对路径，直接在 `e2e_config.yaml` 声明。

```yaml
envs:
  cli_runtime:
    python: /workspace/envs/msagent/bin/python        # 控制面 + 控制节点 worker（复用 msagent）
  aisbench_env:
    python: /opt/aisbench-env/bin/python              # 部署 + 评测共用（镜像 venv）
    environment: { }                                  # 可选；作用于 preflight/eval/postflight
```

- `envs` **恰好两个键**：`cli_runtime` 与 `aisbench_env`。
- `cli_runtime`：Tuner / AISBench agent / CLI / 控制节点 worker（Python ≥3.11 + `jsonschema` + `deploy-eval-v2`）；缺省 `sys.executable`，显式给出时必须与当前控制进程解释器一致。
- `aisbench_env`：vllm / PD proxy / preflight / AISBench 原生 / postflight 共用；必须能 import `vllm`、`torch_npu`、`ais_bench`、`mmengine`、`transformers`、`jsonschema`，且**不装** `deploy-eval-v2`。
- 派生规则：控制节点 worker=`cli_runtime`；对端节点 worker、serving、tester 都用 `aisbench_env`；`ais_bench` 由 `aisbench_env.python` 同目录派生。
- `deployment.nodes[].python` / `serving_python` 仍作为 model-service 配方的现场事实存在，但不再进入 `top_input`；AISBench 派单以 `envs` 为准。若节点 `serving_python` 与 `envs.aisbench_env.python` 冲突，解析时按 envs 覆盖并在 `warnings` 记录。
- 旧 `runtime` / `serving` / `aisbench.tester` 槽位与 `aisbench.python` / `aisbench.env_cmd` 已删除，出现即报错；缺失 `aisbench_env` 写入 `resolved.environment.unverified`，生产入口拒绝。
- `torch_npu_python` **不是环境入口**，是可选的 profiling/torch_npu 解释器提示；缺省优先取 `envs.aisbench_env.python`，需要单独解释器时才显式给。
- 这些字段只做声明与结构校验（绝对路径）；存在性与导入能力由现场 preflight 和依赖探针验证。

**`--skip-domains` 纪律**：逗号分隔，名字必须在代码登记表 `BUILTIN_AGENTS` 内
（不在＝退出 2，不带着错名单跑）；kernel 可跳过（量化前置后"只跑量化"是常用
调试跑法，链序入口随首个在场槽位走）。名单随 run 入库，`resume` 自动沿用——
**resume 没有这个旗标**，改名单＝对运行中 run 的干预，走手工改库流程。

**域执行顺序**由部署源码中的 `src/tuner/phases/domain_chain.yaml` 定义。调整
`chain_order` 后，同步调整 `transitions` 中的前向边与返回链首的边。顺序在新建批次时
写入 `state/domain_chain.json`，Claude Code 的 `/msagent-tuner` 和 `/msagent-watch`
均按该批次的顺序显示。

**延迟 SLO 只在 hyperparam**：TTFT/TPOT 上限不再是 run 旗标，而是
`e2e_config.yaml` 的 `optix.ttft_limit_ms` / `optix.tpot_limit_ms`。只有
hyperparam 的 brief 携带 `objective.constraints.latency_slo`（OptiX 自行消费）；
kernel/quant 的 brief 该约束为空，kernel 评估器不会因延迟上限回退候选。缺省
不设＝hyperparam 无延迟约束（OptiX 按 prior/baseline 延迟自行取值）。

**已删除：`--goal`**（11-25 用户裁）：编排器不再有吞吐目标声明面，也没有
"目标达成即收口"的判据——域链走完的收口理由是 `stop_chain_completed`。
判卷函数库仍保留可选的 goal 能力（skill 线 `tuner-workflow-controller` 的
legacy 壳子仍以 `cli_params.goal_throughput_pct` 读它），但编排器从不传该键。

**detached 两段式（缺省路径）**：父侧先探活（已有活进程即拒，防双驱动写同一
控制态）→ 验空目录 → 建目录＋装 `/tuner` 监控壳 → spawn 子进程并立即返回。进度走
`status`／`events`。子进程自带隐藏旗标 `--detached-child`（`argparse.SUPPRESS`，
人不用给）跳过父侧已判过的空目录门——它是两段式起跑的内部接线，不属对外契约。

发车三步分开：**先装机、再 `code-id` 验装、最后发车**；运行中的 NPU run 不装机。

**BASELINE 起服**：单机混部、单机 PD 和双机 PD 都交给 AISBench `deploy-eval-v2`。
PD 要使用现有容器，Tuner 运行在其中一个容器内。冻结配方需给一组 Prefill、Decode 和
router 的显式 argv：模型用 `vllm serve`（含服务名、HTTP 端口、完整 KV 配置），router
用 `python3 /绝对路径/proxy.py`（含代理端口及与容器 IP 匹配的 P/D 路由参数）。
远端宿主与容器卡号须一致，两侧容器网络须互通。`aisbench.pd_guard_root` 可指定现场统一的
可写资源守卫路径，默认 `/var/lib/deploy-eval-v2/guard`。Shell 包装脚本、多副本和其他
分布式拓扑暂不能转换，预检会报出原因。PD 首测留服供 GPQA 使用，结束时由原 AISBench
任务释放服务，Tuner 直接采用 AISBench 的释放结果。AISBench 确认释放后，后台进程退出失败会单独记日志。
现有 shell 示例需要先展开成上述显式配方才能用于新 BASELINE。


---

## 3. `resume`——续跑

```bash
python src/run.py tuner resume <run_dir> --unblock --json
```

| 参数 | 必选？ | 缺省 | 语义 |
|---|---|---|---|
| `<run_dir>` | **必选**（位置参数） | — | run 目录；下面没有 run 记录＝退出 1 |
| `--unblock` | 可选 | 关 | 解除阻塞态后继续，**仅在已排除阻塞原因后使用**。解除即失败账分界点：熔断计数自此重起（人工断言条件已变，旧失败不压新条件头上）；量具类失败重试中同量具两连败会先停派、把修法递给 agent 会话 |
| `--accept-artifact <相对路径>` | 可选（**可重复**） | 无 | 人工复核后按当前内容重登记产物摘要（配合 `--unblock`）。用于门禁报「产物已被改动」而改动确属授权修正的场合——**必须先人工核实** |
| `--max-ticks <整数>` | 可选 | `1000` | tick 数上限 |
| `--agent-max-turns <整数>` | 可选 | 随登记值 | 外部 kernel agent 单次调起的轮次预算 |
| `--foreground` | 可选 | 关 | 前台续跑（Ctrl-C 即停）。**缺省＝后台 detached**（起跑前探活，活进程在场即拒；会话拆线不连带杀驱动） |
| `--json` | 可选 | 关 | 以 JSON 输出 |

预算、轮次上限、跳过名单、配置路径等 run 级输入**按首次登记的 intent 重臂**，
不通过 resume 参数更改。

续跑会校验域链快照。若部署中的顺序、成员或边已改变，请恢复到该批次起跑时的域链后
再续跑，或使用新域链新建批次。

---

## 4. 查询与报告

```bash
python src/run.py tuner code-id --expect 'DOMAIN_KERNEL' --json
python src/run.py tuner status <run_dir> --json
python src/run.py tuner events <run_dir> --since 540 --limit 50 --json
python src/run.py tuner events <run_dir> --type phase_decision --follow
python src/run.py tuner report <run_dir> --round 2 --json
python src/run.py tuner replay <run_dir> --json
```

### `code-id`（唯一不需要 run 目录）

| 参数 | 必选？ | 缺省 | 语义 |
|---|---|---|---|
| `--expect <文本>` | 可选（**可重复**） | 无 | 断言这段文本出现在装好的包源码里（扫 `tuner` 与 `domain_agents` 两个顶层包，与 code_id 同覆盖）。有一项不命中＝退出 1。用于「装完先验装进去的是什么」——**验仓库不算验安装** |
| `--json` | 可选 | 关 | 以 JSON 输出（裸调是人读格式） |

### `status`

| 参数 | 必选？ | 语义 |
|---|---|---|
| `<run_dir>` | **必选** | run 目录 |
| `--json` | 可选 | 以 JSON 输出 |

给当前相位/轮号/停泊原因与**最新事件序号**——该序号是 `events --since` 的书签。

### `events`

| 参数 | 必选？ | 缺省 | 语义 |
|---|---|---|---|
| `<run_dir>` | **必选** | — | run 目录 |
| `--type <类型>` | 可选 | 全类型 | 只看该类型（`phase_decision` / `task_done` / `run_stopped`…） |
| `--since <整数>` | 可选 | `0` | 只取序号**大于**它的事件（follow 游标；配合 `status` 记下的最后序号续看） |
| `--limit <整数>` | 可选 | `1000` | 条数上限（非 follow 模式） |
| `--follow` | 可选 | 关 | 打印完已有事件后持续尾随新增（Ctrl-C 退出），跟随的是 jsonl 文件。**不会自行结束，程序轮询不要用** |
| `--json` | 可选 | 关 | 逐行以 JSON 输出 |

### `report`

| 参数 | 必选？ | 缺省 | 语义 |
|---|---|---|---|
| `<run_dir>` | **必选** | — | run 目录 |
| `--round <整数>` | 可选 | 终报优先，否则最新一轮 | 看指定轮的投射报告 |
| `--json` | 可选 | 关 | 以 JSON 输出（路径与正文），而非直接打印报告原文 |

尚无任何报告＝退出 1。

FINAL_BENCH 使用 `final_bench/resolved.json` 中的起服配置复测。量化模型取自
`state/delivered-model.json`，启动参数和环境变量按已收账的提案合并。
Kernel 的 `collected` 表示已收账，复测直接使用当前运行环境，不重新核验安装源码。
缺失或无法应用的优化项会跳过，其他可用配置继续生效。可在
`final_bench/composition.json` 的 `warnings` 及最终报告中查看具体原因。

### `replay`

| 参数 | 必选？ | 语义 |
|---|---|---|
| `<run_dir>` | **必选** | run 目录 |
| `--json` | 可选 | 以 JSON 输出 |

对带冻结判定输入（`predicate_inputs`）的迁移用**当前**判定器复算；无输入的记录
明确标「无法重算」。有重算不一致＝退出 1。旧判定器已删除后的不一致**不等于**
当年 run 执行失败。

---

## 5. `follow`——实时看板（两形态）

```bash
# 观察模式：挂既有 run 只渲染
python src/run.py tuner follow <run_dir> --observe-only

# 自起模式：这个命令自己拉起子进程跑 run；Ctrl-C 会把 run 优雅停住
python src/run.py tuner follow <run_dir> -- --model X --config e2e_config.yaml
```

| 参数 | 必选？ | 语义 |
|---|---|---|
| `<run_dir>` | **必选** | run 目录 |
| `--observe-only` | 可选 | 纯观察：只渲染、不拉子进程；Ctrl-C 只退画面，不影响 run |
| `--` 之后的透传参数 | 自起模式**必填**（至少 `--model`） | 原样透传给 `tuner run`。**必须用 `--` 分隔**，否则会被 follow 自己的旗标解析吞占；观察模式不要给 |

自起模式的硬门（违反即退出 2 或 1）：

- run 目录须为**新的空目录**（非空＝退出 1，观察既有 run 请用 `--observe-only`）；
- follow 会把该目录以**绝对路径**传给子进程，透传里给了不一致的 `--run-dir`＝退出 2；
- 透传里带 `--foreground` 或 `--dry-run`＝退出 2（前台/预览与看板语义冲突；
  后台已是缺省，无需透传）。

子进程 stdout/stderr 写入与 run 目录同级的 `<run目录名>.follow.log`，不干扰画面。
follow 等子进程结束并**返回其真实退出码**，退出前刷新最终状态。

画面内容：阶段切换时间线、基线读数卡（吞吐/噪声带）、热点排行、kernel agent
工作面板（基线测量→逐个候选的编辑/精度/耗时→取舍→收卷结论→AI 会话的工具
调用序列）、每个关键决策的理由。数据全部来自事件流和 agent 落盘的文件，
follow 只读不动（不碰 run 的内部控制态）。

KERNEL agent 面板展示当前槽位的 SDK 主角色与子角色、父子关系和最近 8 条活动摘要，
每条活动正文约 72 字符；支持探测 run 根目录、槽位工作目录及其一层子目录中的
`agent-sdk/invocations`，并按最近的根调用选择对应角色树，避免混入旧重试记录。
Agent output 单独展示最近 5 条 Agent 文字（过程说明、子角色回答、最终总结）；
静态渲染保留完整文字，实时画面按终端高度保留输出尾部并提示省略行数。不含模型
内部思考，完整历史以 SDK trace 为准。轮次按主角色 AssistantMessage 计数，显示
已完成轮次/预算；子角色活动单独归属到对应角色。

---

## 6. 暂停与停止

```bash
python src/run.py tuner pause <run_dir> --json
python src/run.py tuner stop <run_dir> --grace 10 --json
```

| 动词 | 参数 | 必选？ | 缺省 | 语义 |
|---|---|---|---|---|
| `pause` | `<run_dir>` | **必选** | — | run 目录 |
| | `--json` | 可选 | 关 | 以 JSON 输出 |
| `stop` | `<run_dir>` | **必选** | — | run 目录 |
| | `--grace <浮点>` | 可选 | `10.0` | POSIX 上 SIGTERM 后等进程退出的宽限秒数（超时 SIGKILL）；**Windows 对非子进程没有温和信号，直接终止** |
| | `--json` | 可选 | 关 | 以 JSON 输出 |

`pause` 等当前 tick 结束；`stop` 请求立即结束。正在执行的工作可能被截断，
恢复时由编排器对账。**没有活进程时两个命令都报告失败（退出 1）**。

---

## 7. 环境变量（覆盖口，不是必配项）

角色配置与技能都随代码走，**缺省零配置**；下面三个只是换 profile / 非标准
部署位置的覆盖口。

| 变量 | 读取方 | 语义 |
|---|---|---|
| `TUNER_KERNEL_AGENT_CONFIG` | kernel agent 弹头 | 换 kernel 角色配置（`agent-sdk.yaml`）。解析序＝`--config` 显式值 ＞ 本变量 ＞ **随包分发的 `domain_agents/kernel/agent-sdk.yaml`** |
| `TUNER_DOMAIN_AGENT_CONFIG` | 域 agent SDK 弹头 | 同上，域侧的覆盖口 |
| `TUNER_CLAUDE_EXE` | 域执行器 | 钉非缺省的 claude CLI 路径；同值透传给 CC 运行时发现面（已显式给过 `CLAUDE_CODE_EXECUTABLE` 的机器不被覆盖） |
| `MSAGENT_TUNER_SCRIPTS_ROOT` | 脚本执行器 | 覆盖技能脚本根目录，供部署位置非标准时使用（变量名保留历史前缀） |

**覆盖口是 fail-loud 的**：指向不存在的路径会当场报错而非静默回落随包那份
（真机实证：长命 shell 残留的旧路径曾导致 agent 连崩）。排查 agent 起不来时
先 `env | grep TUNER_`。

编排器**注入给 agent** 的那五个变量（`NPU_VISIBLE_DEVICES` /
`ASCEND_RT_VISIBLE_DEVICES` / `TUNER_DOMAIN_E2E_TIMEOUT_S` /
`TUNER_DOMAIN_REAP_MARK` / `TUNER_COMPONENT`）不是操作者配置面，
见 [I/O 规约 §2](domain_agent_io_contract.md)。
