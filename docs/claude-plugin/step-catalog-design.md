# STEP_CATALOG 方案：phase 内步骤写死 + 运行时骨架解析

> 历史注记：本文写于插件独立目录形态时期。插件已合入 tuner-orchestration 仓根，
> 文中插件目录路径对应现在的仓检出根，口径以 [README.md](../../README.md) 为准。

> 状态：已实施（Python 169 / TS 159 / validate --strict 全绿）。前置改造（state.json / PHASE_CATALOG / steps 渲染）已上线并经远端真机验证。

## 1. 目标

让 pane 里的进度展示做到：**每一步在执行之前用户就知道它是什么、在做什么；执行中能看到进行到哪；执行完能看到结论和量化数据。**

具体拆解：

- phase 名称/简介：已写死（`PHASE_CATALOG`，保持不变）
- phase 内步骤：从「动态事件流」（任务完成后现拼一行 text 追加进 `outputs`）改造为「**预定义清单**」——写死的目录 + 执行时标记状态 + 完成时更新结论/metrics
- 新增能力：**pending 步骤可见**（用户提前看到这个 phase 总共有哪几步、还剩什么）
- 单一来源：结构性调整（增删步骤、改轮数）只改 `handlers.py` 一个文件；文案调整只改 `progress.py` 一个文件

范围界定：本期只覆盖非 agent phase（initialization / preflight / baseline / profile / close）。kernel 与三个域相位（agent 驱动，步骤不可预知）保持现状（intro + outputs 事件流）。

## 2. 现状与差距

| 内容 | 现状 | 目标 |
|---|---|---|
| phase 名称/简介 | ✅ 写死（progress.py `PHASE_CATALOG`） | 保持 |
| phase 内步骤 | ❌ 动态事件流：任务完成后 `_progress_note` 现拼 text 追加 `outputs` | 写死目录 + 状态打勾 + 完成时更新 result/metrics |
| 步骤预告 | ❌ 无（执行前 pane 上没有任何步骤信息） | pending 步骤可见 |
| 修改成本 | 文案与结构混在事件流里 | 文案/结构分别收敛到单文件 |

「用户看不懂步骤在干嘛」的根因：pane 上的步骤文本是执行完才生成的，执行前没有预告。

## 3. 设计总览：合成模型

STEP_CATALOG 在 **run 进程启动时**合成一次（毫秒级，运行期不再解析）：

```
run 启动
  ├─ handlers.py（上游代码，零改动）
  │    └─ AST 解析 ──→ 骨架：{phase: [kind 序列], 轮数}            ← 结构信息，自动跟随代码
  │
  ├─ progress.py（插件自己的文件）
  │    ├─ STEP_TITLES：{kind: (标题, 一句话介绍)}                  ← 文案，人工写死
  │    └─ 静态补充项（close 的 final_report 等）
  │
  └─ 合成 ──→ STEP_CATALOG：[{key, title, intro, rounds}, ...]        ← 有序清单
  │
  └─ RunProgress.enter(phase) 时拷贝成 checklist（全 pending）
       运行期 begin_step / finish_step 只改状态、加结果
```

职责分工（修改时的去处）：

- **「做什么、做几轮、什么顺序」** → 只改 `handlers.py`（骨架下个 run 自动跟随）
- **「怎么说」** → 只改 `progress.py` 的 `STEP_TITLES`

## 4. 数据结构

### 4.1 state.json 的 steps（改造后）

```jsonc
"baseline": {
  "title": "基线测量",
  "intro": "起 vLLM 服务，跑 golden×3 + perf×5，锁定度量口径与基线读数",
  "status": "running",
  "checklist": [
    { "key": "service.start", "title": "起 vLLM 服务", "intro": "…",
      "status": "done", "result": "vLLM 服务已起", "metrics": {"pid": 267024} },
    { "key": "bench.golden", "title": "golden 精度采样", "intro": "…",
      "status": "running", "rounds": 3, "rounds_done": 2,
      "rounds_detail": [
        { "no": 1, "status": "done", "result": "采样 240 条" },
        { "no": 2, "status": "done", "result": "采样 240 条" },
        { "no": 3, "status": "running" } ] },
    { "key": "bench.perf", "title": "吞吐压测", "intro": "…",
      "status": "pending", "rounds": 5 },
    ...
  ],
  "summary": null, "metrics": null
}
```

- 步骤四态：`pending` → `running` → `done` / `failed` / `skipped`
- 轮次类步骤（golden/perf/collect/parse）：模板一项 + `rounds_detail` 逐轮实例（保留「golden 第 1 轮 · 采样 240 条」粒度）
- 阶段级 `summary` / `metrics` 收口逻辑不变（`SUMMARIZERS` 照旧）
- **非 agent phase 的 `outputs` 字段由 checklist 取代**（两套并存会重复且难维护）；agent phase（kernel/域）保留 `outputs` 现状
- live 进度（「24/240 请求」）**不进写侧**：继续走 watcher 的 events/AISBench 推断（含防闪烁滞回），渲染时挂到对应 running 轮次下

### 4.2 骨架（AST 解析的提取规则与金样本）

提取模式（对象：冻结副本内的 `tuner/phases/handlers.py`）：

- 按函数名约定归属 phase：`_preflight` → PREFLIGHT、`_baseline` → BASELINE、`_profile` → PROFILE/E′、`_close` → CLOSE、`_init` → INIT
- 函数体内按**代码出现顺序**提取 `context.task("kind", ...)` / `context.done("kind")` / `context.count("kind")` / `context.done_by_current_code("kind")` 的字面量 kind（现有代码全是字面量）
- 轮数：识别 `context.count("bench.golden") < GOLDEN_ROUNDS` 比较模式 → 读同模块常量 → `rounds: 3`
- 跳过 `_kernel_agent_plan` / `_domain_*`（agent 域，本期不覆盖）

金样本（已逐一对照 handlers.py 核实，写成测试钉住）：

```
initialization: （无任务）
preflight:      env.resolve → env.preflight_check → env.check_aisbench → env.versions
baseline:       service.start → bench.golden(rounds=3) → env.snapshot → bench.perf(rounds=5)
                → bench.aggregate → report.golden_compare → report.baseline_summary
profile:        profile.cleanup → profile.plan → profile.collect(rounds=动态)
                → profile.parse(rounds=动态) → profile.validate
close:          final_report(静态补充) → service.stop
```

- baseline 轮数源：`GOLDEN_ROUNDS = 3`、`PERF_ROUNDS = 5`（handlers.py 常量，解析器读值不复制）
- profile 的 collect/parse 轮次 = plan.json 负载数，解析时未知（`rounds: null`），`profile.plan` 完成后由 `expand` 展开
- close 的 `final_report` 不走任务派发（`_apply_decision` 内联生成），AST 解析不到 → 作为**静态补充项**由合成层追加

### 4.3 STEP_TITLES 文案表（第一版，实施时照抄进 progress.py）

| kind | 标题 | 一句话介绍 |
|---|---|---|
| env.resolve | 解析 e2e 配置 | 读取 e2e_config.yaml，解析模型路径、端口、NPU 卡与工具链 |
| env.preflight_check | 核对环境 | 逐项核对 vllm / npu-smi / 卡与端口可用性 |
| env.check_aisbench | 检查 AISBench | 验证 AISBench 环境可激活、数据集可达 |
| env.versions | 落版本快照 | 记录 torch-npu / CANN / vllm 等版本号 |
| service.start | 起 vLLM 服务 | 按解析后配置拉起推理服务并等健康检查通过 |
| bench.golden | golden 精度采样 | 同一批 golden 问答集同参数采样 3 轮，留作精度底座 |
| env.snapshot | 环境快照 | 第一轮压测前采集环境侧快照（与复测同口径） |
| bench.perf | 吞吐压测 | 逐轮压测采吞吐 / TTFT / TPOT，取中位数定基线 |
| bench.aggregate | 性能汇总 | 汇总各轮压测读数，算吞吐与延迟中位数 |
| report.golden_compare | golden 底座互比 | 三轮 golden 两两逐字比对，得精度一致率 |
| report.baseline_summary | 基线摘要落盘 | 把基线读数与目标声明写进 baseline.json |
| profile.cleanup | 清理旧数据 | 删除保留窗口外的旧原始 trace，腾出磁盘 |
| profile.plan | 制定采集计划 | 按配置负载与基线吞吐推算请求数与窗口时长 |
| profile.collect | 逐负载采集 | 对每个负载打流，采集推理 trace |
| profile.parse | 逐负载解析 | 把 trace 解析成算子级热点统计 |
| profile.validate | 采集校验 | 校验热点统计完整性与 decode/prefill 分型覆盖 |
| final_report | 生成终报 | 从盘上产物确定性拼装 final_report.md |
| service.stop | 停服务回收 | 停 vLLM、释放 NPU 卡与端口 |

result 行文本复用现有 `output_text()` 话术映射（perf 带 tok/s、golden 带采样数、golden_compare 带一致率），无需重写。

## 5. 逐文件改动清单

全部落在插件目录内（外层仓 `src/` 零改动）。冻结副本相对上游新增/修改文件：新 2（解析器、本设计文档）、改 3（progress.py / coordinator.py / 既有 tests）＋前端 2。

### 5.1 新增 `msagent/src/tuner/state/progress_catalog.py`（解析器）

- `parse_catalog() -> dict[phase_key, list[StepSpec]]`：`ast.parse` handlers.py，按 4.2 规则产出骨架
- 纯新增文件，无上游冲突面；只读代码不执行，无副作用
- 硬上限保护：解析结果异常（某 phase 超 20 项 / 空）时回退内置默认骨架并打 warning

### 5.2 `msagent/src/tuner/state/progress.py`（主战场）

- 新增 `STEP_TITLES` 文案表（4.3 全表）
- 新增 `build_catalog()`：`parse_catalog()` 骨架 + `STEP_TITLES` 查表 + 静态补充项 → STEP_CATALOG；文案缺失时降级 `(kind, "")`
- `RunProgress` 扩展：
  - `enter()`：当前 phase 有 catalog 时初始化 `checklist`（拷贝、全 pending）
  - `begin_step(kind, round_no=None)`：置 running；轮次类追加 `rounds_detail[no]`；**遇到 catalog 里没有的 kind 时动态追加一项**（兜底）
  - `finish_step(kind, status, text, metrics, round_no=None)`：置 done/failed、写 result/metrics、更新 rounds_done
  - `expand_rounds(kind, titles)`：`profile.plan` 完成后把负载实例展开进 collect/parse 的 `rounds_detail`
  - 内部分派：当前 phase 有 checklist 走新路径，无（agent 域）保留现有 `note()` 事件流——**调用方不感知两种模式**
- `note()` / `output_text()` 保留（agent phase 的 outputs + result 话术复用）

### 5.3 `msagent/src/tuner/coordinator.py`（挂点，唯一对上游文件的修改增量）

- **新增 1 处**：任务派发成功后调 `progress.begin_step(task.kind, round_no=params.repeat)`（现有唯一挂点在完成时 `_progress_note`，缺「开始」信号）
- `_progress_note` 内部改调 `finish_step`（progress 内部按 phase 有无 checklist 自动分派到新路径或旧 outputs 路径，coordinator 代码不变）
- `profile.plan` 任务成功后补一次 `expand_rounds`（负载名从 plan.json 读）
- CLOSE 分支 `write_final_report` 成功后手动 `finish_step("final_report", ...)`
- 全部挂点保持旁路性质（不改控制流、OSError 全吞），延续现有纪律

### 5.4 `bridge/watcher.py`（≈0）

- `run_progress` 消息整文件透传设计不变，state.json 结构变了但透传逻辑不变
- 确认点：`_emit_progress` 序列化 steps 时 checklist 原样带过；旧 run（无 checklist 字段）透传后前端走退化渲染

### 5.5 `hooks/model.ts` + `hooks/view.tsx`（前端）

- `model.ts`：`StepView` 增加 `checklist?: ChecklistItem[]`（`{key,title,intro,status,rounds,rounds_done,rounds_detail,result,metrics}`）；`readSteps` 解析；折叠状态沿用现有 `openSteps` 机制
- `view.tsx` 渲染（每 phase 组内）：
  - `✓ 标题 · result` —— done，默认收起
  - `▶ 标题 · 第 N/M 轮` —— running，默认展开（intro + 每轮明细 + live 行）
  - `○ 标题` —— pending 预告（无内容，不可折叠）
  - `⚠ 标题 · 失败原因` —— failed
  - agent phase（无 checklist）退化为现有 intro + outputs 渲染
- live 进度接线：模型层现有 bench_live 数据挂到对应 running 步骤的轮次行，机制不动

### 5.6 tests + fixture

- 新增 `tests/test_catalog.py`：金样本断言（4.2 骨架逐 phase 对照）+ 文案表覆盖检查（骨架 kind ⊆ STEP_TITLES，缺失仅 warning）
- `tests/test_progress.py`：begin/finish/expand 状态机用例（四态迁移、未知 kind 追加、agent phase 退化）
- `tests/pane.test.ts`：checklist 渲染（四态 + 轮次明细 + pending）
- `tests/fixtures/tuner-test-run/state.json`：按 checklist 结构重造（`tests/extract_fixture.py` 的 `_copy_state` 同步更新）

## 6. 边界与兜底

| 场景 | 行为 |
|---|---|
| 文案表缺某 kind（handlers 加了新步骤没写文案） | 降级显示 kind 本身，不报错 |
| 文案表多出 kind（步骤已删） | 不出现（目录以解析骨架为准） |
| 运行时遇到骨架外 kind（解析漏了/动态场景） | `begin_step` 动态追加，只影响预告完整性，不丢执行中的步骤 |
| 无数据集跳过 golden / 单份 golden 不派互比 | 收笔时未执行项标 `skipped`（+一句原因） |
| 服务重启、3-strike 熔断、重试 | 不进 checklist（异常路径）；重试幂等重置回 running |
| handlers 重构打破「代码序 = 派发序」 | 金样本测试报警（不会静默错序） |
| 挂看旧 run（state.json 无 checklist） | 前端退化渲染现状 |

已确认的设计决策：非 agent phase 的 outputs 由 checklist **取代**；pending 步骤**展示**；profile 负载在 `profile.plan` 完成时展开（计划落盘即定案）。

## 7. 验证与生效

```bash
# 插件 Python（本地，插件目录）
python3 -m pytest tests -q
# 插件 TS + 校验（仓根）
claude plugin test plugins/claude/msagent-tuner2
claude plugin validate plugins/claude/msagent-tuner2 --strict
# 同步远端（仓根；只同步本插件目录——整目录 rsync 会连 msagent-tuner 一起覆盖，
# 旧插件是新引擎站稳前的回退路径，部署时保持原样）
rsync -av --exclude='__pycache__' --exclude='.DS_Store' --exclude='*.pyc' \
  --exclude='.pytest_cache' --exclude='.openbitfun' --exclude='*.tsbuildinfo' \
  plugins/claude/msagent-tuner2 root@1.95.169.72:/root/pjx/msagent/plugins/claude/
# 远端容器内回归
ssh root@1.95.169.72 "docker exec pjx-tuner bash -lc \
  'cd /workspace/msagent/plugins/claude/msagent-tuner2 && python3 -m pytest tests -q'"
```

生效条件：

- Python 写侧（progress / progress_catalog / coordinator 挂点）：**下个 run 生效**（每次 run 新起进程读磁盘最新代码）
- TS（hooks）：**需重开 claude 会话**（会杀正在跑的 run，注意先停）

## 8. 范围外（明确不做）

- agent 域（kernel / serving / quant / hyperparam）的步骤化：agent 步骤不可预知，维持 outputs 事件流 + agent 树
- live 进度改写侧：bench_live 滞回防闪烁机制已验证，不动
- handlers.py / executors 的任何逻辑改动：解析器只读
- 对 `domain.spawn` / `domain.collect` 的专门话术：维持 `{kind} 完成` 兜底
