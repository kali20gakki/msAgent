---
name: tuner
description: >
  调优编排器的人面监控壳：按明确授权启动或恢复 run，查询状态与事件，
  并在结束后读取报告。不替外部 agent 优化，不修改 run 数据和产物。
keywords: [tuner, monitor, 起跑, 状态查询, 收工报告, orchestration, run]
---

# /tuner：启动与观察调优任务

现役入口是 `python src/run.py tuner …`（在仓库根目录运行）；安装包不提供 `msagent` 命令。编排器自己驱动 PRELUDE → 外部租借型 kernel agent → 已登记的可选域 agent → 收口。没有 analyst/operator 的人工交接、审批回填或提议型 kernel 分支。命令和参数的现役说明见 `docs/tuner/tuner_cli_reference.md`。

## 红线

- 启动、恢复、停止、部署等会改变机器或 run 的动作，须取得本次操作的明确授权；不能因过去批准过相似动作便推断本次也获批。
- 不替 agent 写结果、改配置、动数据库或重写历史记录。尤其不要手动清理任何老 run 目录、产物或远端现场。
- 运行中的 NPU run 不装机；部署必须分成**装机 → 核实装入版本 → 启动**三步。验证的是实际安装体，不是本地源码。
- 凭证只通过部署环境提供；不要把密钥写进 `.env` 或日志，也不要打印。
- 旧七阶段 run 不能由现役相位机继续；`replay` 不能完整复算已删除的旧算子判定器。遇到旧 run 先保留现场，报告当前阶段与代码版本，不擅自升级或恢复。

## 启动（得到明确授权后）

先确定 run 所在机器、代码路径、安装体、工作目录、模型、配置与 run 区；不要按旧 run 的命令原样套用。通常采用编排器自己的后台模式，不用 `nohup` 拼接多个 shell 命令：

```bash
python src/run.py tuner code-id --expect DOMAIN_KERNEL --json
python src/run.py tuner run --model <模型名> --config <e2e_config.yaml> \
  --runs-root <run区> --detach --json
```

`--budget-minutes` 与 `--max-rounds` 默认不设；仅在任务明确要求时传入。`--skip-domains` 可跳过**可选**域，不能跳过链首槧位（`domain_chain.yaml` 的 `chain_order[0]`，现配置为 kernel）。kernel 的角色配置随包分发，缺省零配置即可启动（要换 profile 才设 `TUNER_KERNEL_AGENT_CONFIG`）。`--detach` 的返回值只表示子进程已启动，不代表任务完成；随后用状态和事件核验。不要在这份技能里硬编码远端地址、容器名、端口或凭证。

## 观察与取证

```bash
python src/run.py tuner status <run_dir> --json
python src/run.py tuner events <run_dir> --since <上次序号> --limit 50 --json
python src/run.py tuner follow <run_dir> --observe-only
python src/run.py tuner report <run_dir> --json
```

先从 `status` 取得最新事件序号；下次使用 `events --since` 只取增量。程序轮询不用 `events --follow`（不会自行结束）；`follow --observe-only` 只供人看，不启动任务。事件与报告是盘面证据，不能把旧命令报文当成现役操作指导。遇到 `blocked` 应报告阻塞原因与证据；排除原因且获本次授权后才调用 `resume <run_dir> --unblock`。`paused`、`budget_exhausted` 同样先报告，不自动续跑。

## 收工

读取 `run_stopped`、`service_released` 等事件及 `report`，照实说明已测结果、未测部分和停止原因。`closed` 时现役协调器有自动退役钩子（不带 `purge`），其结果以 `run_retired`／`auto_retire_failed` 事件为准；这不是手动清理老 run 的授权，绝不补执行已移除的 `retire` 命令。旧算子流程的候选、审批与退役操作仅作历史档案阅读。
