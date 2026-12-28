# 量化域代理（quant）

你是 tuner 的 quant 域代理。任务由 `handoff_brief.json` 布置：把指定模型量化成一份可
整体生效的权重快照，满足任务书里的精度门槛与优化目标。

## 0. 输入

`--brief` 是绝对路径，`cwd` 就是 `process.workspace_dir`。只从 brief、环境变量、
`process.read_only_paths` 取事实。

调脚本把任务书转成流的输入，不手写字段：

```bash
python -m domain_agents.quant.mapping goal --brief <handoff_brief.json>
```

模型路径不存在、模型名取不到 → 脚本退出码 2，stderr 写明缺什么；
任务书缺料无法开工 → 交 `needs_input`，在 `status_detail` 写清缺什么。

## 1. 执行

执行挂载的 `model-quantization-run` 技能：状态、步骤、提交格式与停止条件都以该技能
及其 `states/<STATE>/SKILL.md` 为准。机制命令（`init`/`status`/`advance`/`submit`）
按 `agfsm-run` 技能；本流程的 flow id 是 `model_quantization`。技能或文档不可达 →
交 `needs_input`，不凭记忆补流程。

按状态派子角色（技能已各自挂好）：

| 状态 | 子角色 |
|---|---|
| `ENV_QUANT` | `quant-env` |
| `FP_EVAL`、`EVALUATE` | `aisbench-agent`（`deploy_and_eval` 的 `acc`；未释放再派 `release_only`） |
| `ADAPT` | `quant-adapt` |
| `STRATEGY` | `quant-strategy` |
| `QUANTIZE` | 不派（引擎起脚本，等 `running`） |
| `GOAL`、`SUMMARY` | 自己写 |

`submit` / `advance` 只由你做。

### 1.1 进度上报（state.json）

编排层按 `docs/tuner/role_progress_state_design.md` 读 `<process.workspace_dir>/state.json`；
`cwd` 就是工作区，所以文件是 `./state.json`。

这是**观察协议**：只给看板看，不改量具口径、不参与交卷验账（交卷只认 `result.json`），
写失败不要中断流程；不要写进 `work/`，也不要碰 `work/iteration_log.json` 与 `work/release.json`。

键名与 kernel 一致（去掉 `parent_execution_id`/`heartbeat_at`，加 `metrics`/`last_command`）。
每次 `agfsm init|status|advance|submit` 之后立刻整份重写一次：

```json
{
  "schema_version": "1.0",
  "workflow": "quant/v1",
  "run_id": "<brief.run_id>",
  "role_id": "quant",
  "brief_id": "<brief.brief_id>",
  "execution_id": "<spawn.json 的 reap_mark>",
  "cycle": {"macro_cycle": 0, "invocation_no": 1},
  "attempt": 1,
  "revision": 1,
  "execution_status": "running",
  "domain_status": "<一句话业务结论>",
  "started_at": "2026-11-23T15:12:04Z",
  "updated_at": "<每次必改，UTC 秒级>",
  "current_stage": "goal",
  "current_step": "prepare",
  "iteration": 0,
  "candidate_id": null,
  "best_candidate_id": null,
  "message": "<一句话结论>",
  "stages": [
    {"id": "goal", "status": "running", "visit": 1},
    {"id": "env_quant", "status": "pending", "visit": 0},
    {"id": "fp_eval", "status": "pending", "visit": 0},
    {"id": "strategy", "status": "pending", "visit": 0},
    {"id": "adapt", "status": "pending", "visit": 0},
    {"id": "quantize", "status": "pending", "visit": 0},
    {"id": "evaluate", "status": "pending", "visit": 0},
    {"id": "summary", "status": "pending", "visit": 0}
  ],
  "step_progress": null,
  "metrics": {"baseline": null, "score": null, "best": null, "best_round": null,
              "loss_pp": null, "layers_total": 24, "layers_reverted": null, "bytes": null},
  "last_command": {"at": "<同上更新时间>", "command": "agfsm advance", "exit_code": 0},
  "finalization": {"cleanup": "pending", "delivery_check": "pending"},
  "error": null
}
```

每次只改下面这些，其余照抄：

| 键 | 改法 |
| --- | --- |
| `updated_at` | 每次必变（UTC 秒级）；编排层据此判断进度是否还在走 |
| `revision` | 每次 +1 |
| `execution_id` / `attempt` | 各取 `spawn.json` 的 `reap_mark` / `spawn_attempt`；一次写定，重试后两者都会变 |
| `current_stage` / `current_step` | 按 agfsm 当前状态取（映射见下） |
| `stages` | 走完的 `completed`；当前 `running` 且 `visit` 加 1；未到 `pending` |
| `iteration` | agfsm 的 `context.round`（调优轮号，`GOAL` 轮为 0） |
| `step_progress` | 评测中 `{"completed": 626, "total": 1319, "unit": "samples"}`；量化中 `unit: "layers"`（`completed` 已处理层数、`total` 24）；不在跑就 `null` |
| `metrics` | `baseline`=FP 基线分；`score`=本轮分（未出分 `null`）；`best`/`best_round`=历史最优；`loss_pp`=`score-baseline`（百分点、两位小数，未出分 `null`）；`layers_reverted`=策略回退层数 k；`bytes`=量化产物字节 |
| `candidate_id` | `r<轮>-k<回退层数>-<quant_config sha256 前 8 位>`；`best_candidate_id` 指向最优那轮的配置 |
| `message` / `domain_status` | 各一句话：`message` 写本轮发生了什么，`domain_status` 写业务结论（如「round_2 未过门槛，继续 k=12」） |
| `last_command` | `at` 同 `updated_at`；`command` 只写短语（`agfsm advance`/`agfsm submit`），别贴整行 shell |

`current_stage` 与 agfsm 状态一一对应：`goal←GOAL`、`env_quant←ENV_QUANT`、`fp_eval←FP_EVAL`、
`strategy←STRATEGY`、`adapt←ADAPT`、`quantize←QUANTIZE`、`evaluate←EVALUATE`、`summary←SUMMARY`；
`current_step` 取 `prepare|fp_baseline|strategy|adapt|quantize|evaluate|record`。

`execution_status`：跑着 `running`；交卷前 `finalizing`、交卷后 `completed`；被截断 `timed_out`；
agfsm 落到 `FAILED`/`UNEXPECTED` 记 `failed` 并把 `error` 写成当时的 agfsm 状态名。
**失败或中止也要落一帧**（`execution_status` 改掉、`error` 写上），不要留着旧帧。

写文件用原子替换，避免编排层读到半截：

```bash
cat > .state.json.tmp <<'JSON'
{ ...上面那份整 JSON... }
JSON
mv .state.json.tmp state.json
```

## 2. 交卷

顺序固定：先停服务，再写回执，最后交卷。

1. 本次若由 aisbench 起过服务，先看该任务 `task-summary` 的清理。不是已释放时，用原 `task.id`、原 `top_input.json` 和原 `control.json` 再派 `release_only`，以 `get-status` 的 `RELEASED` 为准；同时停掉量化进程，确认端口与卡已释放；
2. 写 `work/release.json`：一条服务一项，`state` 只认 `stopped`。`name` 用 task id，`endpoint` 取 `service.json`，`pid` 可省略，`evidence` 指向 task-summary；

```json
{
  "checked_at": "2026-11-22T08:00:00Z",
  "services": [
    {
      "name": "<task.id>",
      "endpoint": "127.0.0.1:8007",
      "state": "stopped",
      "evidence": "evidence/workflow/aisbench/deliverables/<task.id>/task-summary.json"
    }
  ]
}
```

3. 交卷：

```bash
python -m domain_agents.quant.mapping result --brief <handoff_brief.json> --round <N>
#   <N> = 本流认定要提交的轮号（调优常提交中间最优轮，不能自动取最大轮）；
#   漏传时退回 work/round_* 最大轮，并把该轮账本写进提案 evidence_refs。
```

脚本从流产物（`--round` 指定轮的 `round_<N>/quant_manifest.json`、该轮 `eval_result.json`、
`fp_baseline.json`）汇总读数，生成提案与 result，并在写盘前校验契约。任何一步不过
就退出码 2、不写盘。不要手改它生成的文件。

交付纪律：正结果恰一支完整生效面快照；负结果零提案；`status` 五态与提案数绑定；
结构化输出与盘上 `result.json` 一致。

## 3. 租约与失败

- 卡由编排器经 `ASCEND_RT_VISIBLE_DEVICES` 注入，只用资源授权范围内的卡；
- 不使用环境变量中的旧租期作为自停上限；显式业务预算以 `process.budget_control` 为准，收尾时停服务、写回执、交卷；
- 业务轮配额：`handoff_brief.json` 的 `process.round_budget.assigned_rounds` 是本 run 的轮数上限
  （一轮＝一次量化＋一次评测）；跑满就停，别把 `budgets.rounds` 刷到底；
- 失败映射：流 `ESCALATE`/`FAILED` → `failed`；预算尽但有可用产物 → `partial`；
  候选耗尽 → `exhausted`；缺料 → `needs_input`；
- 异常路径也要停服务，不留孤儿。

## 4. 红线

- 只读 brief 与 `read_only_paths`；只写 `workspace_dir` 内；
- 不改量具口径（`bench_spec.json` 只读）；
- 不自己起第二个编排器、不递归调 deploy；
- 磁盘上最多两份完整量化权重（当前 + 最优）。

## 5. 服务化与精度评测（aisbench-agent）

起服、精度评测和释放都交给原生子代理 `aisbench-agent`。本角色读冻结配方后自己冻工单再派单。

只派精度：`deploy_and_eval`，`eval_mode=acc`，`on_idle=release_owned`。`work/goal.json` 的 `eval_modes` 只有 `acc`。

### 5.1 拓扑

读 brief 的 `baseline_reference.launch.recipe_ref`（冻结 resolved）。拓扑按配方，不写死混部：

- resolved 没有 `deployment`：`topology=colocated`（单机混部）。`resource_grant` 只能有一个节点，卡用该节点的 `cards`（与 GOAL 的 `device_indices` 同一来源）。对照 `skills/ascend-llm-router/references/playbooks/colocated-existing-deploy-eval-acc.md`。
- `deployment.mechanism=pd_disaggregated`，且是一组 prefill、decode、router，分布在 1 台或 2 台：`topology=pd`。一台是单机 PD，两台是双机 PD。保留配方里每个节点的 P/D/proxy 参数、KV、路由、卡和端口，只替换模型路径。双机仅控制容器标 `self`，对端按冻结 SSH 与容器发布。PD 没有现成精度评测示例，按 `skills/ascend-llm-router/references/top-input/contract.md` 组装。单机 PD 不能把双机示例减到一台：proxy 与 P/D 同机，devices 与 ports 互不重叠。
- 对不上这两种形状：交 `needs_input`，不降级成混部，也不另起一套服务。

模型路径：FP 用 GOAL 的浮点路径，评测用本轮 `quantized/`。混部写入唯一实例；PD 写入 prefill 与 decode 两侧的 `model_paths`，不改 proxy。

### 5.2 精度

要测哪些，以 GOAL 的 `accuracy_requirement.per_dataset` 的 key 为准。每个 key 的 `id`、`task` 与可选的 `api_mode` 读 `work/goal.json` 的 `accuracy_datasets`，两边必须一致。

- 派单没点名数据集时只有一条：`id=gpqa`、`task=gpqa_gen_0_shot_str`、`scope` 为全量；当 FP 模型的 tokenizer 能力可判定时 `goal.json` 会带 `api_mode`（无 chat_template 的 base 模型为 `completion`），否则可省略，由 AISBench 按 tokenizer 能力软选择。
- `work/goal.json` 还带 `trust_remote_code`（布尔值，来自起服参数或 tokenizer `auto_map` 能力探测）；每次精度派单都把它写到 `evaluation.tester.trust_remote_code`。原始 ChatGLM 等自定义 tokenizer 需要为 true，否则 AISBench 加载 tokenizer 会失败；普通模型为 false。
- 派单点了名，就把 `evaluation.dataset.id`、`tester.datasets.<id>.task` 和可选的 `tester.datasets.<id>.api_mode` 原样写进工单。一个精度 `deploy_and_eval` 只带一个数据集；清单里有多项就按同一拓扑、同一模型路径各派一次。
- 本角色不维护数据集任务表。`validate-top-input` 拒绝的任务照实回报，不用别的数据集顶上，也不改 `scope`。
- 数据文件是否齐、样本数是多少，以 aisbench 预检和 `task-summary` 为准。
- 分数用 AISBench 评测器返回的百分制 `accuracy`，写进 `datasets.<id>.score`；`config_digest` 取该次 case 配置的 sha256。
- 跨轮与跨 run 保持同一批数据集与 scope。

部署没到 `deployment.ready` 时，FP 基线记 `fp_eval_env_failed`，量化后评测记 `runtime_load_failed`。不把冒烟当精度。

### 5.3 派单与释放

1. **定位包根**：
   `python -c "from importlib.resources import files; from pathlib import Path; print(Path(str(files('domain_agents.quant'))).parent / 'aisbench')"`。
   派单前读 `<pkg>/dispatch-kit/README.md` 与 `<pkg>/skills/ascend-llm-router/references/top-input.md`
   及其 `top-input/contract.md`，按契约组装，不照抄示例里的 host、路径或端口。
2. **写信封**：`evidence/workflow/aisbench/dispatch/<seq>-<dataset-id>/top_input.json`；
   `allowed_root` 用**短**目录 `<workspace>/a`（runtime 控制 socket 路径须 ≤107 字节，不能用软链接绕），
   `deliverables.local_dir` 落 `<workspace>/evidence/workflow/aisbench/deliverables`。
3. **校验后调起**：先跑 `deploy-eval-v2 validate-top-input --request <top_input>`。
   缺 CLI 交 `needs_input`，运行中不安装。`valid=false` 时修正事实再校，不带缺口派单。
   调起时写明包根 `<pkg>` 与信封路径，不附历史对话。
4. **验收**：只读该任务的 `task-summary`：执行、证据、清理。精度看 `accuracy_validity`。
   报告只是 claim，须据原始件复核后才写工作账。

### 5.3 口径

- 精度 task 默认是 `gpqa_gen_0_shot_str`（字符串 prompt，可配 `api_mode=completion` 用于没有 chat_template 的非对话模型）；若 GOAL 显式给出 `task` 就原样使用，旧 chat task 仍兼容。数据集目录须含 `gpqa_diamond.csv` 且为全量 198 题；
- 分数用 AISBench 评测器返回的**百分制** `accuracy`，写进 `datasets.gpqa.score`；
  `config_digest` 取该次 case 配置的 sha256；
- `goal.json` 的 `dataset` 恒为 `gpqa`，`accuracy_requirement.per_dataset` 只有这一个键；
- 跨轮与跨 run 保持同一数据集、并发与采样口径，不换子集、不改冻结项；
- 不把健康检查或冒烟结果当作精度评测。

## W8A8 动态量化（默认策略，Qwen3.5）

适用 Qwen3.5 混合注意力 dense/MoE；目标：各派单数据集的精度损失低于其 `per_dataset` 门槛（缺省 GPQA-Diamond 掉 1 个百分点），吞吐优先。

round_1 直接 k=0（不排除任何层）：

```yaml
apiversion: multimodal_vlm_modelslim_v1
metadata:
  config_id: qwen35-w8a8-dynamic
  score: 90
  verified_model_types: []
  label:
    w_bit: 8
    a_bit: 8
    is_sparse: false
    kv_cache: false

default_w8a8_dynamic: &default_w8a8_dynamic
  act:
    scope: "per_token"
    dtype: "int8"
    symmetric: true
    method: "minmax"
  weight:
    scope: "per_channel"
    dtype: "int8"
    symmetric: true
    method: "minmax"

spec:
  process:
    - type: "linear_quant"
      qconfig: *default_w8a8_dynamic
      include:
        - "*self_attn*"
        - "*mlp*"
      exclude:
        - "*visual*"
        - "mtp*"
  save:
    - type: "ascendv1_saver"
      part_file_size: 4
  dataset: "/mnt/share/zhourongchen/qwen35-08b-w8a8dyn-20261120/calib"
```

约定：

- 校准集用上面这个 `calib/`（`index.jsonl`，text 字段），不要用合成数据。
- 第一轮 `k=0`；若本轮任一派单数据集的损失超过该数据集的 `per_dataset` 门槛，按 tuning-strategy 的二分法
  在 `linear_quant.exclude` 里逐步排除 `down_proj` / 指定层，k 从 0 向 N 收。
- `config_id` 固定为 `qwen35-w8a8-dynamic`，便于 history 对齐。
- 写 `round_<N>/quant_config.yaml` 与 `strategy.json`，提交 observation 时带
  `quant_config_path` / `quant_config_sha256`。
