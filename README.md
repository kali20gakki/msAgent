<h1 align="center">msagent · Ascend NPU 调优编排器</h1>

本仓是面向昇腾 Ascend NPU 的**模型调优编排器**（tuner orchestrator）。脊柱以
tick 循环＋相位机驱动「环境检查 / 版本快照 / 量具口径冻结 → 基线（吞吐/噪声带）
→ 域 agent 链（kernel → hyperparam）→ 判定收口」，实际只运行
已登记且未跳过的槽位。kernel 与各域的优化工作全部由**外部租借型 agent** 承担：
编排器把任务书（handoff brief）落盘、按登记表调起 agent 子进程并验收结果件；
agent 在租期内自行组织 profiling、部署、测量和最佳方案选择，交付唯一完整快照。
当前域轮不由编排器逐提案重新部署和复测。

仓库同时是一个 **Claude Code 插件**（`msagent-tuner`）：在 Claude Code 里用
`/msagent-tuner` 起一个 run，并在 pane 里实时看它跑——阶段、任务、以及 Agent SDK
那棵 agent／subagent 树上每个实例正在说什么、调了什么工具、最后判成什么。
插件不改 run 的任何业务语义：bridge 只读 run 写到盘上的产物，pane 只画协议行。

## 运行

```bash
# 仓库根执行（不提供独立可执行命令；装好的环境同样经 Python 调起）
python src/run.py tuner run --model <模型名> --config <e2e_config.yaml> --detach
python src/run.py tuner status <run_dir> --json      # 状态与最新事件序号
python src/run.py tuner follow <run_dir> --observe-only   # 实时看板
python src/run.py tuner events <run_dir> --since <序号>   # 事件流游标续看
```

装好的环境（非仓内检出）用 `python -m tuner …`，动词一致。

kernel agent 的角色配置与提示词随包分发（`src/domain_agents/kernel/agent-sdk.yaml`），缺省
零配置；`--config` 与 `TUNER_KERNEL_AGENT_CONFIG` 仅为换 profile 的覆盖口。

## Claude Code 插件

插件根就是本仓根。

环境搭建（NPU 机器、容器、控制面与 AISBench venv、e2e config、GPQA-Diamond 数据集）、
安装步骤、命令参数、配置项、pane 使用说明与排障，见
[setup.md](docs/claude-plugin/setup.md)。环境就绪后的最小用法：

```sh
CLAUDE_CODE_ENABLE_FUNCTION_HOOKS=1 claude --plugin-dir /path/to/msagent
```

在会话里用 `/msagent-tuner` 起 run；参数与各项配置见 setup.md。命令一览：

| 命令 | 作用 |
|---|---|
| `/msagent-tuner` | 起一个 run，pane 跟随它（不带任何参数即可，模型与 e2e 配置从配置里读） |
| `/msagent-resume <run-dir> [--unblock]` | 续跑一个停下或等人接手的 run，pane 从当前处跟随（参数即 `tuner resume` 的参数） |
| `/msagent-watch <run-dir>` | 挂看一个已经在跑的 run |

收起窗口用引擎自己的关闭（pane 上的关闭标记或引擎的关闭键），插件不再提供按钮；窗口关掉后，底栏上方那一行的 `show tuner` 再打开（run 照跑）。

**起 run 到底要什么**：命令行怎么写，会话里就怎么写——`/msagent-tuner` 接受的参数**就是** `tuner run` 自己的参数，原样、按顺序传给 `python src/run.py tuner run`。插件不做白名单、不改名，所以 `--goal`、`--max-rounds`、`--total-rounds`、`--dataset`、`--skip-domains`、`--ttft-limit-ms`、`--dry-run` 等等的语义与 CLI 文档逐字相同。

插件只从行上**代填三项**（没写才补，写了就用你的）：

| 参数 | 不写时用什么 | 为什么插件要它有值 |
|---|---|---|
| `--model` | YAML 的 `served_model_name`（其次 `model_path` 末段） | 原生 `tuner run --model` 是必填；它只是 run 的名字，YAML 里已经写着服务的是哪个模型 |
| `--config` | 插件设置里的 config（缺省 `e2e_config.yaml`） | 原生缺省是相对**工程根**的 `e2e_config.yaml`；你的 YAML 常在别处，所以设置里给的是绝对路径 |
| `--run-dir` | `runs/<模型名>-<MMDDHHMM>`（同分钟重名加序号） | pane 要知道跟哪个目录 |

一个空行就能起：模型与 e2e 配置都从上面两处读。run 的 PATH 就是你启动 Claude Code 的那个 shell 的 PATH，与手敲命令完全一致。

run 产物落在仓根的 `runs/<模型名>-<MMDDHHMM>/`（如 `runs/Qwen3-0.6B-11270304/`），
同一分钟内再起一个 run 会在名字后加序号；行上显式给了 `--run-dir` 则用它，不再加序号。

## 文档

通过 `claude --plugin-dir <仓库目录>` 加载插件后，使用 `/msagent-tuner:msagent-setup <模型、目标机器/容器、权重路径、GPQA目录>` 生成配置。Claude Code 为插件命令添加插件名前缀。若仅需要独立的短命令 `/msagent-setup`，可将整个 `skills/msagent-task-setup` 作为项目 Skill 放到 `.claude/skills/msagent-setup/`，在该副本中将名称改为 `msagent-setup` 并删除 `user-invocable: false`。无需同时安装两种入口。

向导核对指定环境，在对话中展示完整草稿和可选配置表，确认后保存。另用 `/msagent-tuner` 启动调优。参见[向导入口](skills/msagent-task-setup/SKILL.md)、[配置字段与处理规则](skills/msagent-task-setup/references/yaml-fields.md)和[设计说明](docs/tuner/msagent_setup_design.md)。

- Role 接入开发指南（接入步骤、配置与交付示例）：[role_integration_guide](docs/tuner/role_integration_guide.md)
- 接入外部 agent：[domain_plugin_guide](docs/tuner/domain_plugin_guide.md)
  ｜接口规约：[domain_agent_io_contract](docs/tuner/domain_agent_io_contract.md)
- 命令参考：[tuner_cli_reference](docs/tuner/tuner_cli_reference.md)
  ｜CLI 契约：[tuner_cli_contract](docs/tuner/tuner_cli_contract.md)
- Agent SDK（角色调起底座）：[agent-sdk](docs/agent-sdk.md)
- Claude Code 插件：安装与使用 [setup.md](docs/claude-plugin/setup.md)
  ｜步骤目录设计 [step-catalog-design.md](docs/claude-plugin/step-catalog-design.md)
- 文档站：中文实践与设计文档在 `docs/zh/`，全部文档经 ReadTheDocs 发布。

## Skills

技能随包分发：**共享池**（tuner／accuracy／profiler／basic／benchmark）在
`src/domain_agents/common/skills/`，**kernel 专属的 operator 类目**在
`src/domain_agents/kernel/skills/`，人面 **/tuner 监控壳**在
`src/tuner/skills/`；角色按 `agent-sdk.yaml` 选择器装载，清单见
[skills/README](src/domain_agents/common/skills/README.md)。

## 安全

- 凭据仅经启动环境变量传入，**不写入 `.env`**、不打印。
- 运行中的 NPU 任务不更新安装体（装 → `code-id` 验装 → 起三步分开）。

许可证与法律声明见 [LICENSE](LICENSE) 与 `docs/zh/legal/`。
