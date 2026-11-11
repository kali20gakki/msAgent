---
name: tuner
description: >
  tuner 调优 run 的人面监控壳（驱动形态 A，已裁：脊柱自驱跑到底，本 skill 只监控
  不控制——控制流 100% 在脊柱 Python，LLM 不进控制链路）。四职能：起跑（detached
  起脊柱进程，ssh/容器两形态）／状态查询（status＋events 游标续看＋DB 直读取证）／
  审批转达（pending_approvals 呈人面、approve 回填）／收工报告（report＋终态判读）。
  一切动作都是只读查询或 CLI 转达，不代行 analyst/operator 会话内的任何工作。
  在与 run 同机（或可 ssh 到 run 机）的 Claude 会话里以 /tuner [任务说明] 调起。
keywords: [tuner, monitor, shell, 起跑, 状态查询, 审批, 收工报告, orchestration, run]
---

# tuner 监控壳（/tuner）

## 定位与红线

脊柱（tick 循环＋相位机）自驱跑到底；本 skill 是人面监控壳：**起跑、看状态、转
达审批、收工报告**，仅此四件。红线：

- **不进控制路径**：不代行 analyst/operator 会话内的工作（人工角色禁代行），
  不改控制态、不动 DB、不碰工作树；一切对 run 的写入只有两处——起跑命令本身
  与 `msagent tuner approve` 回填审批。
- **报文不信，盘上取证**（OT-3b 铁律）：执行器报文只当线索；事实以
  `events/events.jsonl` 与 `state/coordinator.db`（SQLite，取证真源）为准。
- **mid-run 勿装机**：run 进行中不动 NPU 机现场；装机排 post-run/停泊窗。
- **装→验→起三步分开**：验的是装进去的那份（`code-id` 先行），合并执行曾换来
  一整轮白跑。

`/tuner` 后面的任务说明就是人面的当次点名：翻译成下面的命令形态、呈报确认后
执行，超出四职能的要求（改配置、动产物、装机）一律呈报不代做。

## 起跑（detached 起脊柱进程）

1. **装机核对**（新装/换码面后必做；已核对过的码面可跳过）：

   ```
   msagent tuner code-id
   ```

   确认装进去的 commit 与预期一致（发车/resume 前必核——双装机面漂移实录：
   同机 uv tool 面与源码树面各自演化，跑错面等于白跑一轮）。

2. **翻译任务说明为起跑命令**。关键缺省与调优纪律对齐（缺省不设、显式才生效）：

   ```
   msagent tuner run --model <模型名> --config <e2e_config.yaml> \
       [--goal 5.0] [--budget-minutes <N>] [--max-rounds <N>] --auto-agent
   ```

   - `--auto-agent` 是驱动形态 A 的必需项：交接阶段自动调起对应角色会话，脊柱
     自驱到底；**不带它会在交接阶段等人接管**。
   - `--budget-minutes` / `--max-rounds` **缺省不设**（与 skill 模式停止条件同
     口径）；用户没在任务说明里点名预算就不要替他设。
   - run 目录缺省按 `<模型名>-<时间戳>` 生成在当前工作目录下，也可
     `--run-dir` 显式指定（须为空目录）。

3. **detached 执行**（进程要活得过 ssh 会话退出）：

   - 容器面（如 115 container_xm，run 区在容器内）：

     ```
     ssh root@115.120.29.0 'docker exec container_xm bash -lc \
       "cd /data1/xm/orch-smoke && nohup msagent tuner run --model <M> \
        --config <cfg> --auto-agent > <run_dir>/launch.log 2>&1 &"'
     ```

   - 宿主面（如 1.95）：

     ```
     ssh root@1.95.122.2 'cd /data1/xm/orch-smoke && \
        nohup msagent tuner run --model <M> --config <cfg> --auto-agent \
        > <run_dir>/launch.log 2>&1 &'
     ```

   起跑命令先呈人面确认一句（发车属机器面动作），确认后执行。

4. **起跑自验**（一两分钟内）：`events/events.jsonl` 落首事件（含 code_change
   码面对号）；`msagent tuner status <run_dir>` 读到相位。起服后 vllm 冷加载约
   5 分钟才 healthy，等服不算异常。

## 状态查询（读 DB＋events）

- 一眼态：`msagent tuner status <run_dir>`——相位、轮次、最后事件序号、待决
  审批；`--json` 供机器解析。
- 事件流：`msagent tuner events <run_dir> --since <最后序号>`（游标续看，配合
  status 里记的序号；`--follow` 尾随；`--type phase_decision` 等可过滤）。
- 深挖取证：SQLite 直读 `state/coordinator.db`（任务 params/报文/状态——DB
  直读优先）；轮状态看 `state/op-rN.json`、`health.json`。
- **停泊形态判读**：`blocked`（熔断——先取证定根因，排除后
  `msagent tuner resume <run_dir> --unblock`，失败计数自解除重起）、
  `paused`（预期操作，`resume` 续）、`budget_exhausted`（预算尽，人裁）。
  处置呈人面，不自作主张 resume——resume 是机器面动作，须点名。

## 审批转达（pending_approvals → 人面）

status 里出现「待决审批：…」时：

1. 取详情（DB 直读 approvals 行）＋相关事件，**原样呈给人面**：审批标识、什么
   动作、为什么触发、拒了会怎样。
2. 人面给出决定后回填：

   ```
   msagent tuner approve <run_dir> <approval_id> approved|denied
   ```

   只转达不代决：决定权在人。LLM 不替人答——审批的「人工」环节正是这道门存在
   的理由。

## 收工报告

run 落终态（`run_stopped` 事件；closed 族 or 停泊）即收工：

1. `msagent tuner report <run_dir>`——终报优先（final_report.md 内联），无终
   报则最新一轮；`--round N` 看指定轮。
2. 呈报要点：终态与 stop_reason、增益结论（正/负结果均正式——负结果走
   REJECT_DECLARED_NEGATIVE 占位披露，零候选读数必须在终报披露）、判死候选
   边界（run 级，新 run 可复选）。
3. 退役清理指路（须点名才执行）：`msagent tuner retire <run_dir>` 按账收树面
   改动（账外只报告）；`--purge` 连产物删、`--provenance-root` 判出厂标配。
   closed 终态会自动退役（purge=False），报文见 run_retired 事件。

## 监控节奏

长相位（起服、基线、E2E）按 10–15 分钟一档拉 `events --since <游标>`；调起
窗口（ATTRIBUTION/OPERATOR_TUNING 相位迁移、task_done 密集期）加密。只推进
游标、不重复拉全量；发现待决审批立即转达、发现停泊立即呈报，其余时刻静默盯守。
