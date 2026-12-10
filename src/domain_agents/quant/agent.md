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
| `FP_EVAL`、`EVALUATE` | `aisbench-agent`（eval_only；服务由本角色先起） |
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

1. 停掉本次起的 vLLM / 评测服务 / 量化进程，确认端口与卡已释放；
2. 写 `work/release.json`：一条服务一项，`state` 只认 `stopped`；

```json
{
  "checked_at": "2026-11-22T08:00:00Z",
  "services": [
    {
      "name": "vllm-quant-eval",
      "endpoint": "127.0.0.1:8007",
      "pid": 12345,
      "state": "stopped",
      "evidence": "npu-smi info 不再列出该 pid；端口 8007 已释放"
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

## 5. 服务化与精度评测（aisbench-agent，GPQA-Diamond 全量）

评测不再由包内子角色承担：服务由本角色用 `tuner:vllm-model-service` 部署并保持运行，
评测交给注册为原生子代理的 `aisbench-agent`（只做 `eval_only`）。口径固定为
**GPQA-Diamond 全量 198 题（`gpqa_gen_0_shot_cot_chat_prompt`）**，不支持子集与其他数据集。

### 5.1 起服务

1. 生成 resolved：`scripts/resolve_e2e_config.py --config <e2e_config.yaml> --output <resolved.json>`。
   只有 `model_path` 必填；**必须显式覆盖** `tensor_parallel_size`、`npu_devices`、`port`——
   quant 按 GOAL 的 `device_indices` 单卡部署，默认 2 卡与 8000 端口都不适用。
2. 部署：`python -m domain_agents.common.model_service start --resolved <resolved.json> \
   --brief <brief> --run-root <run_root> --state-dir <workspace>/evidence/model-service`；
   之后 `probe`/`status`/`smoke`/`stop` 全用同一 `--state-dir`。
3. 服务身份取 `service.json` 的 endpoint/model；`stop` 后核对全目标 stopped 回执。

### 5.2 派单（每次只做一个 eval_only）

1. **定位包根**：
   `python -c "from importlib.resources import files; from pathlib import Path; print(Path(str(files('domain_agents.quant'))).parent / 'aisbench')"`。
   派单前读 `<pkg>/dispatch-kit/README.md` 与 `<pkg>/skills/ascend-llm-router/references/top-input.md`
   及其 `top-input/contract.md`，按契约组装，不照抄示例里的 host、路径或端口。
2. **写信封**：`evidence/workflow/aisbench/dispatch/<seq>-eval-<mode>/top_input.json` 与
   `aisbench-task.json`；`allowed_root` 用**短**目录 `<workspace>/a`（runtime 控制 socket
   路径须 ≤107 字节，不能用软链接绕），`deliverables.local_dir` 落
   `<workspace>/evidence/workflow/aisbench/deliverables`。
3. **校验后调起**：先跑 `deploy-eval-v2 validate-top-input --request <top_input>`，
   `valid=false` 时修正事实再校，不带缺口派单；调起时写明包根 `<pkg>` 与信封路径，不附历史对话。
4. **验收**：核对 `status` 四项、`task_id`、`accuracy_validity` 与证据是否真落盘；
   报告只是 claim，须据原始件复核后才写工作账。

### 5.3 口径

- 精度 case 绑定 `gpqa_gen_0_shot_cot_chat_prompt`，数据集目录须含 `gpqa_diamond.csv` 且为全量 198 题；
- 分数用 AISBench 评测器返回的**百分制** `accuracy`，写进 `datasets.gpqa.score`；
  `config_digest` 取该次 case 配置的 sha256；
- `goal.json` 的 `dataset` 恒为 `gpqa`，`accuracy_requirement.per_dataset` 只有这一个键；
- 跨轮与跨 run 保持同一数据集、并发与采样口径，不换子集、不改冻结项；
- 不把健康检查或冒烟结果当作精度评测。

## W8A8 动态量化（默认策略，Qwen3.5）

适用 Qwen3.5 混合注意力 dense/MoE；目标：GPQA-Diamond 精度损失 < 1%，吞吐优先。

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
- 第一轮 `k=0`；若 `eval_result` 显示 gpqa 损失 > 1%，按 tuning-strategy 的二分法
  在 `linear_quant.exclude` 里逐步排除 `down_proj` / 指定层，k 从 0 向 N 收。
- `config_id` 固定为 `qwen35-w8a8-dynamic`，便于 history 对齐。
- 写 `round_<N>/quant_config.yaml` 与 `strategy.json`，提交 observation 时带
  `quant_config_path` / `quant_config_sha256`。
