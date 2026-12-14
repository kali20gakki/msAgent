# tuner Python 命令契约

本档面向外部脚本和监控工具。入口两形态：仓库根 `python src/run.py tuner <动词> …`（裸检出引导器）／装好环境 `python -m tuner <动词> …`；安装包不提供独立可执行命令。参数说明见 [命令参考](tuner_cli_reference.md)。域 agent 的文件接口见 [I/O 规约](domain_agent_io_contract.md)。

## 命令清单

| 动词 | 用途 | 程序化读取 |
|---|---|---|
| `run` / `resume` | 启动新任务／恢复停泊任务 | `--json`（缺省已后台 detached；`--foreground` 转前台） |
| `status` / `events` | 查询状态／按序号读事件 | `--json`；events 为逐行 JSON |
| `follow` | 人看的实时终端画面 | 无 JSON |
| `report` | 读取终报或轮报告 | `--json` |
| `replay` | 用当前判定器复核可重算的相位迁移 | `--json` |
| `code-id` | 核实当前导入的代码 | `--json` |
| `pause` / `stop` | 优雅暂停／停止进程 | `--json` |

`approve`、`retest`、`handoff-prompt`、`retire` 已从命令入口移除。`run` 缺省执行全部已接入的可选域；`--skip-domains` 可跳过指定域，但不能跳过外部 kernel agent。恢复时沿用新建 run 时保存的跳过名单。

## 退出码与数据

0 表示成功或预期停泊，1 表示失败／阻塞，2 表示命令参数错误；报告缺席、目录无效等读取失败也返回 1。`--json` 输出给程序读取，诊断错误可能走 stderr；调用方须同时检查退出码，不可仅凭输出中出现某个字段判成功。

- `run`／`resume` 前台结果包含 `run_dir`、`phase`、`round_no`、`ticks`、`stop_reason`、`detail`；阻塞时还可能有 `blocked_reason`。
- 后台起跑返回 `spawned`、`run_dir`、`pid`、`log_path`、`started_at`、`argv`、`next_steps`，表示进程已启动，**不表示调优已完成**。
- `status` 给当前状态和最新事件序号；`events --since <序号>` 只读后续事件。事件是记录，不是对运行中服务健康的独立保证。
- `replay` 对有 `predicate_inputs` 的决策用当前判定器重算；缺失输入的记录明确标「无法重算」。旧七阶段判定器已删除，历史不一致不等于当时执行失败，旧相位 run 不允许用新代码直接续跑。

## 外部调用纪律

1. `run`／`resume --json` 已缺省后台 detached（独立会话起跑，会话拆线不连带杀驱动），再用 `status` 和 `events --since` 轮询。程序不要调用 `events --follow` 或终端看板 `follow` 等待结束。
2. 给 `--run-dir` 或 `--runs-root` 显式路径，避免调用方工作目录决定记录位置。新 run 目录须为空；已有 run 用 `resume`，活进程不能双驱动。
3. 装机、`code-id --expect <标志文本>` 验装、发车分三步；运行中的 NPU run 不更新安装体。
4. `--unblock` 前先排除阻塞原因；`--accept-artifact` 必须由人工核实后才用。不要手动清理老 run。
5. 接入配置在代码登记表 `BUILTIN_AGENTS`，不是 run 目录的 `domain_plugins.json`；不得靠改旧 JSON 文件决定哪个 agent 运行。

```bash
python src/run.py tuner code-id --expect DOMAIN_KERNEL --json
python src/run.py tuner run --model Qwen3-30B-A3B --runs-root /data1/xm/orch-smoke --json
python src/run.py tuner status <run_dir> --json
python src/run.py tuner events <run_dir> --since 0 --limit 50 --json
python src/run.py tuner report <run_dir> --json
```

命令或 JSON 形状变更时，同时修改本档、参考篇和对应测试；不能只改其中一面。
