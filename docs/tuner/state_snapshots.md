# Workflow 与 Kernel 状态快照

实现参考 Hyperloom 的 SharedState：集中定义状态，通过统一入口加载和保存，用同目录临时文件及原子替换发布。字段沿用状态设计及 Role 进度方案。

字段释义、各阶段记录方式及完整示例见 [两层 state.json 设计](state_management_design.md)。

| 文件 | 谁写 | 记录什么 |
|---|---|---|
| `<run_dir>/state.json` | Coordinator | contract、现有阶段与轮次、阻塞/停止原因、基线、current_best |
| `<kernel_workspace>/state.json` | RoleStateStore | 执行身份、七个阶段、当前步骤/候选、best、心跳、收尾 |

Workflow 阶段直接投影现有 PhaseState；任务、域子状态、租约和完整历史继续在原有账本中。contract 在 resolved 首次生成后冻结；解析前为 null，恢复时若固定输入不同则告警并保持旧快照。基线首次测完后初始化 current_best，整网精度未测用 null。

外层顶层 `current_step` 从原任务账本读取正在执行的任务类型，例如 `service.start`、`bench.perf`、`domain.collect`；并发时展示最新创建的运行任务。无运行任务、阻塞或结束时清为 null。具体 Kernel 内部步骤仍读取内层快照，不改变调度逻辑。

同步任务派发执行前写入步骤，执行返回后立即刷新，不等 tick 结束；同类任务连续执行时字段可保持不变。

**state 只记录已有结果，不改变原逻辑。** 基线初始化 current_best；Kernel 正常交付后，读取已有模型 best 判定、历史、调用回执和唯一完整 config_snapshot，同步吞吐与对应 launch。optimization_stack 记录完整提案及证据引用，累计收益按最佳吞吐相对原始基线计算；精度未评分保持 null。不新增复测、门禁或拒收条件；缺失/损坏的观察记录仅告警、保留旧 best，原收账结果不变。claimed_summary、本地 op_best 和暂留候选不直接更新外层，模型 best 同步也不代表框架另做部署采用。

启动参数复用现有解析器，保留未来框架开关；端口、设备号和凭据不复制到可移交配置。不能推导的并行数保持 null；多服务部署仍以冻结 recipe 为准，第一版不把部署计划自动转换成 PD 配置。

## Kernel 阶段

```text
intake → source_mapping → baseline → analysis
       → optimization → e2e_self_test → delivery
```

模型准备/整网画像通过 source_mapping 下的 model_start/model_baseline/model_profile/attribution 表达；算子改测使用 optimization 下的 plan/edit/build/effective/align/accuracy/performance/evaluate/restore；回灌和整网性能复验使用 e2e_self_test。允许重入，visit 递增，不能用阶段顺序强制跳过原流程。

模型通过已绑定身份的 report_progress 工具报告语义阶段，只能写 reported；测试支持库记录 observed 的真实步骤和 selection 中的 best。launcher 在启动、心跳、finalizing、验账和清场后更新执行状态。执行 completed 与业务 completed/partial/exhausted/needs_input/failed 分开。

operator-start/finish 从真实任务账本更新 iteration/candidate_id；workflow-evaluate 从确定性判定更新 best_candidate_id。模型循环的 best 使用 baseline 或 model-round-NNN；本地 self-test 使用 selection 的 baseline/candidate-NNN，两种范围由证据引用区分；正常交付的模型 best 在外层收账后同步，本地 best 不同步。带 step 的 complete/skip 只结束子步骤，省略 step 才结束整个阶段。自定义脚本未接适配器时保留 reported，不推测其执行事实。

共享 model_service CLI 在 Kernel 调用的 start/smoke 操作前后自动记录模型启动或候选集成；失败记录 issue，成功仅结束子步骤。status/stop 查询和清理不据此改写业务阶段。

AISBench 脚本同时传 `--brief/--run-root` 后，实际执行自动记录基线/候选测量、profiling 供载或精度生成步骤；dry-run 不更新测量进度。命令完成不代表测量有效或精度通过。

每次更新持跨进程锁，核对 execution_id 和 revision；重试归档上一帧并创建新身份，迟到更新拒绝写入。快照不是安全沙箱：同账号拥有直接文件写权限时仍可能绕过工具，现有 brief/结果验账继续独立执行。

## 恢复与观察

进度不驱动调度，也不替代 kernel_exit.json 或 .kernel-checkpoints/latest.json。恢复以原检查点、源码和载体证据为准。本版不修改看板；后续读取应按已登记工作区和 attempt_id 关联，避免展示旧执行帧。心跳过期不能单独证明进程死亡。

续跑在业务检查点恢复成功后，从已恢复的 selection 或模型判定、候选账本补回轮次与 best，当前步骤标为 restore；没有对应证据则保持未知，不照抄旧进度，也不把检查点轮次当作模型测试轮次。

编排器重启、收账、重试和人工中断沿用原逻辑；快照只记录现有执行结果，不调整恢复判定。

业务变更写 updated_at，心跳只写 heartbeat_at。最终状态不会自动将未执行阶段补为 completed。文件写入失败显式告警，不能改变业务判定或阻止清场。

## 精简示例

Workflow 结构示例（数值为示例，省略历史和合同中的其他字段）：

```json
{
  "schema_version": 1,
  "contract": {"model": "/models/Qwen3-30B-A3B", "isl": 128, "osl": 16, "conc": 2},
  "phase": "DOMAIN_KERNEL",
  "current_step": "domain.collect",
  "outer": "DOMAIN_KERNEL",
  "inner": null,
  "round_no": 2,
  "macro_cycle": 0,
  "baseline_tput": 100.0,
  "baseline_accuracy": null,
  "current_best": {
    "throughput": 100.0,
    "accuracy": null,
    "launch": {"parallel": {"nodes": 1, "tp": 2, "dp": null, "pp": null, "ep": null}, "args": {}, "env": {}, "pd": null}
  },
  "optimization_stack": [],
  "cumulative_gain_validated": 0.0,
  "stop_reason": null
}
```

Kernel 工具上报，身份由 launcher 绑定，不能由模型指定：

```json
{
  "action": "enter",
  "stage": "optimization",
  "step": "accuracy",
  "iteration": 2,
  "candidate_id": "op1-candidate-002",
  "message": "验证当前候选精度",
  "step_progress": {"completed": 12, "total": 20, "unit": "cases"}
}
```

工具返回 revision/current_stage/current_step；该报告在 state 中标为 reported。编译/测试支持库执行的步骤标为 observed，引用实际 validation 产物。证据路径必须已经存在，不能先填尚未生成的文件。
