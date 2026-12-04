# 超参寻优多机适配说明

本文说明 `tuner-multi-device-test` 分支中固定 P/D 多机超参寻优的实现、代码修改、运行方式和验收边界。功能依据为适配提交 `e7f7921`；PR #22 合并提交 `2fdcce7` 提供了其中复用的 PD 辅助模块。后续 SDK 收尾修复 `30d7d22` 属于通用运行时修复，不属于本文的超参寻优功能改动。

## 1. 这次适配解决什么问题

这里的“超参寻优”是调整推理服务的运行参数，通过实际压测找到更合适的配置，不训练模型，也不修改模型权重。例如：每次批处理最多容纳多少 token，同时最多处理多少条序列。参数变大可能提高吞吐，也可能增加延迟或显存占用，所以不能只改配置而不测量。

P/D 分离将处理输入提示词的 prefill（P）与逐 token 生成输出的 decode（D）拆成不同服务；router 接收请求并路由到这些服务。一次完整推理依赖整个服务图。调一个 P 服务的参数，需要启动并测量完整 P/D/router 链路，不能用该 P 服务单独的性能代替整网性能。

原有框架已经具备多节点部署、SSH/Docker 执行、资源租约、全图健康检查和 Kernel 多目标调优能力。但“框架能启动多机服务”不等于“超参寻优模块能在多机上执行候选”。PR #22 合并后具备读取 PD 基线、比较参数差异的辅助函数，OptiX 准备入口仍会拒绝多节点资源，生产执行链尚未接通。

本次增加固定 P/D 部署的候选执行器，将角色生成的参数候选，接入完整的远程起服、成对压测、约束判定、清理和最佳配置导出流程。单机继续走原 OptiX 流程。

## 2. 支持范围与明确限制

### 2.1 功能矩阵

| 项目 | 当前行为 |
| --- | --- |
| 多机部署类型 | 超参寻优新增支持 `deployment.mechanism=pd_disaggregated`，要求包含 prefill、decode、router |
| 可调参数 | 逐个 P/D 服务调整 `max-num-batched-tokens`、`max-num-seqs` |
| 多服务候选 | 一个候选可同时修改多个已有 P/D 服务，也可只修改其中一个；键必须使用实际 service ID |
| 拓扑与 P:D 比例 | 固定；不添加、删除服务，不搜索 P:D 实例数量比例 |
| 节点与设备 | 固定节点、物理卡、runtime 设备映射、SSH/容器绑定和节点工作目录 |
| 并行模式 | 保留基线中的 TP/DP/PP 等配置；不搜索并行度，不转换并行模式 |
| 其他部署字段 | 模型、环境变量、端口、路由、KV 传输、服务依赖均保持基线值 |
| 压测入口 | 控制端运行 AISBench，访问部署的统一 `endpoint`，在 PD 配方中应为 router 入口 |
| 性能比较 | 每个候选重新测一次完整基线图，再测完整候选图；每侧 warmup 后至少三轮正式测量 |
| 约束 | 支持 TTFT/TPOT 绝对延迟上限、指定轴不超过 5% 的回退、吞吐噪声门禁、按要求执行 golden |
| 配置交付 | 导出一个包含完整 resolved JSON 的 `config_snapshot` 提案，不自动替换基线 |
| 单机 OptiX | 保留原准备、寻优与交付路径，本次未将它替换成 PD 执行器 |
| `replicated` / `distributed` 多机寻优 | 当前未接入；不能仅因共享管理器支持这些部署类型就认为超参寻优也支持 |

`max-num-batched-tokens` 是服务批处理 token 数量的上限；`max-num-seqs` 是服务同时处理的序列数量上限。它们是服务端调度参数，与压测的并发数不同。此次只调整前者，压测并发等负载必须冻结。

“保留 TP/DP/PP”表示执行器不改动这些命令参数。如果一份合法、已可运行的 PD 基线本身使用某种并行设置，候选会沿用它。**这不等于已经验证所有 TP/DP/PP 组合，也不代表新增了独立 `distributed` 拓扑的超参寻优支持。**并行配置能否运行仍取决于共享部署计划、模型、推理后端和实际环境。

### 2.2 与 OptiX 算法的关系

角色使用 `optix-assistant` 知识和实测反馈提出下一组候选；新增适配器负责验证、执行和比较候选。没有为外部 OptiX 单服务优化器编写分布式 PSO 插件，也不调用它的单机起服流程。

因此，这次新增的是“固定多机部署上的可测量寻优闭环”，没有增加自动搜索机器分配、卡分配、TP/DP/PP 或 P:D 比例的算法。若后续要搜索这些维度，需要扩展候选模型、资源和拓扑约束、起服/测量/恢复及提案表达，超出了此次适配范围。

### 2.3 命令与候选边界

P/D 服务启动命令必须是可解析的 argv：`["vllm", "serve", "<model>", "--flag", "value", ...]`。不接受重复旗标、`--flag=value` 等号形式、歧义 token 或其他启动器。准备阶段检查基线，候选阶段再次检查，避免修改错误位置。

候选只能包含非空 `services` 映射，每个服务只能提交上述两个参数的非空子集。参数必须是 `1..2147483647` 的整数，布尔值不视为整数。候选不能指定 router、不存在的服务、环境变量或其他字段；brief 禁止修改的参数也不能提交。原命令中已有该参数时替换值，没有时追加旗标和值；不修改冻结基线对象。完全不产生实际变化的候选会被拒绝。

## 3. 执行链路与职责

```text
Tuner hyperparam 槽位
  → domain_agents.optix.entry
  → 通用 domains.sdk_entry 启动 optix 角色
  → 角色读取 optix-assistant 知识和任务书
  → optix.prepare
      ├─ 无 multi_node：原单机 OptiX 准备/执行/交付
      └─ 有 multi_node：prepare_pd 冻结 PD 上下文
          → 角色写 candidate.json
          → pd_search trial
              → 校验候选、锁定试验、记录意图
              → 启动完整基线图 → 压测/golden → 停止
              → 启动完整候选图 → 压测/golden → 停止
              → 判定 eligible、记录收益和淘汰原因
          → 根据反馈继续候选，受候选数及绝对截止时间限制
          → pd_search export 重验获胜证据并导出提案
  → 角色写领域结果，通用入口及 collect 再做清理兜底
  → Tuner 按域契约验收
```

角色负责提出候选、阅读反馈和交付领域结果；`PDSearch` 负责实际试验与证据；共享 `DeploymentManager` 负责按依赖顺序启动、全图检查、远端进程身份和停止；`AISBench` 负责冻结压测的命令生成、执行及结果解析。这些职责不是由角色在 shell 中重新实现一套多机管理。

## 4. 输入、环境与预检

### 4.1 必需输入

| 输入 | 校验与用途 |
| --- | --- |
| `handoff_brief.json` | 必须通过领域任务书校验且 `domain=hyperparam`；brief 的直接父目录必须是 `process.workspace_dir` |
| 基线 resolved JSON | `baseline_reference.launch.recipe_ref` 必须出现在 `process.read_only_paths`，其中包含完整 `deployment` |
| 资源授权 | 基线节点和端口集合必须与 `resource_grant` 一致；部署还要通过共享计划校验 |
| 多机声明 | `baseline_reference.launch.multi_node.mechanism` 与基线一致，`workers` 与基线 `services` 一致 |
| 冻结 benchmark | spec 路径获准只读；SHA256、schema/tool 版本、AISBench 版本及 ISL/OSL/并发必须与 brief 一致 |
| 控制端 tokenizer | `resolved.aisbench_args.model_path` 在控制端可读，包含 `tokenizer_config.json`；可与远端模型路径不同 |
| golden 数据 | 被 brief 要求时，spec 必须包含真实 JSONL 数据集引用、SHA256 和完整固定生成设置 |

`prepare_pd()` 只准备上下文，不连接远端、不启动服务。它会拒绝非 PD 部署、未知约束、缺少 tokenizer/golden、无效预算和不支持的压测语义。对于角色能识别的缺输入情况，应按域契约交 `needs_input`；准备/试验 CLI 本身出错会以非零退出码报告，不会自动生成领域结果。

### 4.2 执行环境

控制端需要 Tuner Python、可用模型运行时认证、`optix-assistant` Skill，以及与冻结版本一致的 `ais-bench-benchmark`。默认角色 YAML 从 `${MSMODELING_ROOT}/.agents/skills/optix-assistant` 加载知识，因此仍需正确配置 `MSMODELING_ROOT` 和该目录。PD 路径不需要 `OPTIX_PYTHON`、`OPTIX_DEPLOY_PATH`；它不启动外部 OptiX 的单机优化程序。

AISBench 环境遵循 `envs.aisbench_env`（解析产物为 `resolved.environment.profiles.aisbench_env`），把其 bin 目录放到压测命令 PATH。每次实际执行前检查安装的 `ais-bench-benchmark` 版本。远端解释器、模型路径、SSH 目的地、容器和设备绑定来自部署计划，不从控制端路径猜测。

### 4.3 预算与延迟约束

| 设置 | 实际语义 |
| --- | --- |
| `TUNER_DOMAIN_E2E_TIMEOUT_S` | 角色自停预算；PD 准备要求大于 300 秒 |
| `TUNER_OPTIX_DEADLINE_EPOCH` | 入口在启动角色前写入绝对截止时间，子命令继承；避免每次命令重置完整时长 |
| PD 实际 deadline | 取入口绝对截止时间、准备时刻加自停预算、准备时刻加资源租约三者中的最早值 |
| 清理预留 | 固定 300 秒；试验可用时间扣除预留，服务租约也限制到试验截止时刻 |
| `TUNER_OPTIX_MAX_ROUNDS` | 正整数，默认 2；PD 最大候选数为其两倍，默认 4，不是正式压测重复次数 |
| 正式压测次数 | `max(3, measurement_protocol.measure_runs)`；warmup 次数来自任务书 |
| 绝对延迟 SLO | 优先 `objective.constraints.latency_slo`，单位毫秒；未声明的轴可用 `TUNER_OPTIX_TTFT_SLO` / `TUNER_OPTIX_TPOT_SLO` 的秒值补充 |
| 延迟不回退轴 | `no_regression_axes` 仅支持 `ttft`、`tpot`，允许候选相对配对基线上涨不超过 5% |

不会猜测缺失的延迟上限；没有声明也没有环境补充的轴，不执行该轴绝对 SLO 门禁。`forbidden_changes` 当前接受两种批处理参数及 `tp_degree`；其他禁止项会明确拒绝，而不是假装已保留未知约束。

上下文存在时拒绝再次 prepare，防止重置租约或试验账。已写入试验意图的失败候选也计入候选上限。相同 brief 可以重新构造执行器读取已有上下文，但这不是自动断点续跑承诺：已有候选目录会阻止重复试验，未确认清理会阻止后续试验。

## 5. 运行示例

正常编排由 hyperparam 角色调用这些入口。下面命令用于已经获得授权的域工作区，假定 `handoff_brief.json`、环境和冻结输入均已准备好。

```bash
cd <process.workspace_dir>
"$TUNER_PYTHON" -m domain_agents.optix.prepare --brief handoff_brief.json
```

PD 准备返回 `mode=pd_disaggregated`、基线、证据目录、绝对截止时间、候选上限、压测次数和允许搜索的参数。它不会生成单机 OptiX config/context。

在工作区写入 `candidate.json`，示例中的 `prefill`、`decode` 必须替换为实际服务 ID（如果恰好同名则无需替换）：

```json
{
  "services": {
    "prefill": {"max-num-batched-tokens": 8192},
    "decode": {"max-num-seqs": 128}
  }
}
```

数值仅示意，不是推荐值或默认值。既可以只改一个服务，也可以为一个服务同时设置两个参数。

```bash
"$TUNER_PYTHON" -m domain_agents.optix.pd_search trial \
  --brief handoff_brief.json --candidate candidate.json
```

一次成功完成的 `trial` 返回完整记录，包括 `candidate`、`deployment`、逐服务 `delta`、基线与候选实测、`effect`、`golden_pass`、`eligible`、`rejection_reasons`。`eligible=false` 表示试验完成但不符合交付条件，不应当作部署成功且有收益。起服、测量或清理异常会导致命令失败，原因保留在试验记录中。

角色根据反馈创建下一份候选文件并再次执行 trial。最终运行：

```bash
"$TUNER_PYTHON" -m domain_agents.optix.pd_search export --brief handoff_brief.json
```

导出成功返回 `proposal=proposals/optix-best.json`、`candidate=optix-pd-best`。没有合格候选时导出失败，不会输出一个冒充最佳的基线提案；角色应依据原因交 `exhausted` 或其他适用的领域状态。不要直接调用单机 `optix.delivery` 来导出 PD 结果。

## 6. 一次候选试验具体做什么

### 6.1 配对整网实测

1. 获取共享注册表独占锁，锁覆盖整个“基线—候选”试验，防止另一个控制器插入生命周期操作。
2. 检查上次部署已确认 `stopped`、剩余租约和候选上限；验证服务和参数，拒绝无变化或重复候选。
3. 先写 `trial.json` 意图记录，保证执行中断后仍知道该候选已尝试。
4. 启动完整基线部署，按服务依赖检查健康，执行 warmup 和正式性能测量；需要 golden 时执行 golden；最后停止基线全部服务。
5. 以相同负载启动并测量完整候选部署，再停止全部候选服务。
6. 比较两侧实际节点/容器绑定，计算吞吐、噪声、延迟和 golden 门禁，并持久化结论。

每一个候选都有自己的配对基线，不把先前某次历史基线数字直接当成本次对照。基线与候选各自重启，因此不要求两侧 PID 相同；要求的是每一侧测量期间部署身份稳定，以及两侧节点/容器绑定一致。

### 6.2 负载和指标口径

复用现有 `benchmark_spec.perf_args()` 和 AISBench 生成器，固定输入/输出长度、并发、正式请求数、请求速率、温度、seed、warmup 和稳态统计等设置。适配器不会通过降低负载获得“收益”。当前映射要求共享前缀比例为 0、`reset_cache=false`、`steady_state=true`、`ignore_eos=true`，拒绝未知 perf 字段、非空 `timeout_seconds` 或自定义 `aisbench_config` 覆盖；执行超时由外层预算控制。

每轮结果必须为 `metric_stage=stable`、`failed_requests=0`、`stable_confidence_ok=true`，且稳态样本数至少 10。`output_throughput`、`median_ttft_ms`、`median_tpot_ms` 必须是正有限数值。压测输出目录必须是本次新生成、且只对应一份目标负载，不能误读旧目录或多份混合结果。

正式多轮吞吐取 `output_throughput` 的中位数；TTFT、TPOT 分别取每轮中位延迟的中位数。此处优化的是**输出 token/s**。为兼容现有 brief，接受 `maximize=throughput_qps` 或 `output_tokens_per_second`；当前这条链中的前者沿用输出 token 吞吐口径，不能解释为请求/s。

收益和噪声门禁为：

```text
收益百分比 = (候选吞吐中位数 / 基线吞吐中位数 - 1) × 100
每侧噪声带 = (该侧正式吞吐最大值 - 最小值) / 该侧吞吐中位数 × 100
最终噪声带 = max(配对基线噪声带, 候选噪声带, brief 原始噪声带)
候选合格需：收益百分比 > 最终噪声带，并通过全部延迟/golden 约束
```

这是保守的实测极差门禁，不是置信区间检验，也不声称统计显著性。多个合格候选中，按候选实测输出吞吐中位数最高者导出，不按预测值或仅按收益百分比选取。

### 6.3 部署身份与 golden

每轮测量前后检查全图健康和租约，保存 session、plan hash 及各服务 PID/PGID/start 身份。图内服务重启、缺失回执、部署图变化或过期都会使试验失败。只有 router 存活不足以通过检查。配对两侧如果 Docker 名称解析到了不同容器，也会使比较失效。

golden 被要求时，必须使用冻结数据集与生成设置：`mode=golden`、`batch=1`、`temperature=0`，并具有有效的输出长度、请求速率、模型任务和 seed。校验数据集 SHA256、预测条数与非空文本；比较的是本次配对基线和候选的逐请求输出文本是否完全一致，**不是计算相对数据集答案的正确率**。文本或数值随机抖动也可能被保守淘汰，当前没有容差比较。

## 7. 清理、异常与交付

### 7.1 多层清理

服务注册表统一位于 `<workspace>/evidence/model-service`，PD 超参寻优复用 Kernel 的共享生命周期实现，但使用自己工作区内的注册表，不跨工作区停止服务。

| 层级 | 收尾行为 |
| --- | --- |
| 单侧测量 | `_measure()` 的 `finally` 停止已尝试启动的整图服务并写 `cleanup.json` |
| 下一候选与导出 | 仅在注册表确认 `stopped` 时继续；未知停止结果不能当成已释放资源 |
| 域入口 | `sdk_entry` 在 hyperparam 角色正常或异常返回路径上调用 `cleanup_workspace()` |
| 编排 collect | `_cleanup_model_services()` 将 hyperparam 纳入兜底；远端停止未确认则报告环境失败 |
| 远端服务 | 共享 supervisor 按绝对租约约束服务存活，构成控制端中断之外的兜底 |
| 压测进程 | 超时或退出时回收压测进程树；Linux 按进程组清理，Windows 使用 taskkill 兜底 |

本次适配复用上述远程 transport、worker 和 supervisor，没有为 OptiX 再写一套 SSH/Docker 起停器。机器失联等情况下，清理结果可能未知；这时必须阻止继续，不能仅凭本地命令结束或路由不可达推断远端已停止。

### 7.2 证据目录

```text
<workspace>/
  evidence/
    model-service/                    # 共享生命周期注册表和回执
    optix-pd/
      context.json                    # 冻结基线、协议、预算和参数白名单
      trial-<候选部署指纹前16位>/
        trial.json                    # 候选、delta、双侧实测、门禁或错误
        baseline/
          perf-0/                     # 示例；序号从0起，前若干轮可为warmup
            deployment-before.json
            deployment-after.json
            command.log
            raw/                      # AISBench 原始输出及命令日志
            normalized.json
            metrics.json
          golden/                     # 仅当要求golden时
            deployment-before.json
            deployment-after.json
            predictions.json
            raw/
          cleanup.json
        candidate/                    # 与baseline相同结构
      best_result.json                # 仅成功export后写入
  proposals/
    optix-best.json                    # 唯一提案
```

目录结构示意不保证异常路径下文件齐全。warmup 也会保存指标，但不进入正式样本聚合。不得手写或修改 context、metrics、trial、身份或清理回执来跳过门禁。

### 7.3 最佳提案如何表达

`export()` 不直接相信 `eligible=true`：会重新构造候选部署，核对冻结协议、正式样本数量、聚合指标、每轮指标文件、前后部署身份、golden 预测、双侧停止回执，并重新执行门禁。获胜配置写成 `kind=config_snapshot`，通过 `change.files` 内嵌完整 resolved JSON 内容及 SHA256，目标路径为 `deployment/optix-pd-resolved.json`。

每个 P/D 服务的参数保留在 `deployment.services[*].argv` 内；不能把不同服务参数压成一个全局 `serving_flags`。导出还保留实际测量时解析出的容器不可变 ID，并从获胜 prefill 服务派生兼容字段 `serve_command`、`env`；完整 `deployment` 仍是权威配置。

提案的 `internal_validation.observed` 保留含逐服务差异的试验记录；提案还带有试验证据引用和实测收益，confidence 为 `low`。这是域内实测声明，不等于 Tuner 已独立复验或批准部署。适配器不自动替换当前基线，不把候选长期留在服务器上，也不自动发布到其他环境。

## 8. 修改文件与各自职责

以下将“PR 已有辅助模块”“本次新增/修改”“沿用依赖”分开列出，避免将框架原有能力记作本次实现。

### 8.1 PR #22 合并保留的辅助模块（`2fdcce7`）

| 文件 | 提供的能力及本次用法 |
| --- | --- |
| [`src/domain_agents/optix/pd_baseline.py`](../src/domain_agents/optix/pd_baseline.py) | `load_pd_baseline()` 读取获准 resolved，校验 PD 类型、租借节点/端口、brief 与 services 一致；本次接入 prepare/执行器 |
| [`src/domain_agents/optix/pd_delta.py`](../src/domain_agents/optix/pd_delta.py) | 提取逐服务参数差异、拒绝拓扑和连接身份变化；在冻结负载相同的前提下计算实测吞吐收益；本次由 trial/export 调用 |
| [`tests/tuner/test_optix_pd_baseline.py`](../tests/tuner/test_optix_pd_baseline.py) | 验证基线只读授权、资源/服务一致性 |
| [`tests/tuner/test_optix_pd_delta.py`](../tests/tuner/test_optix_pd_delta.py) | 验证参数差异、拓扑/网络变更拒绝及收益比较口径 |

`pd_delta.py` 是通用差异辅助函数，不等于寻优参数授权表；实际 trial 入口仍由 `candidate_plan()` 限定只改两个批处理参数，不能因辅助函数能描述其他差异就提交其他参数。

### 8.2 本次多机适配的全部文件（`e7f7921`，12 个路径）

| 文件 | 类型 | 具体修改及目的 |
| --- | --- | --- |
| [`src/domain_agents/optix/pd_search.py`](../src/domain_agents/optix/pd_search.py) | 新增 | 定义参数白名单、上下文准备、预算和约束检查、候选重写、独占成对试验、身份核验、聚合与门禁、证据重验、最佳完整部署提案，以及 trial/export CLI |
| [`src/domain_agents/optix/pd_benchmark.py`](../src/domain_agents/optix/pd_benchmark.py) | 新增 | 新增控制端 AISBench 边界：使用统一 endpoint，映射冻结负载和环境，核对工具版本，限制进程树运行时间，调用现有生成/解析脚本，提取 golden 预测 |
| [`src/domain_agents/optix/prepare.py`](../src/domain_agents/optix/prepare.py) | 修改 | 在旧单节点校验前识别 `launch.multi_node` 并分发至 `prepare_pd()`；无多机声明则继续原单机流程 |
| [`src/domain_agents/optix/entry.py`](../src/domain_agents/optix/entry.py) | 修改 | 在模型推理和准备之前固定绝对 deadline，传入明确的 `TUNER_PYTHON`；退出时恢复原环境值 |
| [`src/domain_agents/optix/agent.md`](../src/domain_agents/optix/agent.md) | 修改 | 告知角色按 mode 选择多机路径，限定服务级候选，调用 trial/export，阅读实测反馈，遵守预算、输入缺失及证据不可篡改规则；保留单机流程 |
| [`src/domain_agents/common/model_service/manager.py`](../src/domain_agents/common/model_service/manager.py) | 修改 | 增加 `exclusive()`，让同一锁覆盖多个生命周期操作组成的完整试验；将 cleanup 说明和错误文字从 Kernel 专用改为通用域 |
| [`src/tuner/domains/sdk_entry.py`](../src/tuner/domains/sdk_entry.py) | 修改 | hyperparam 调用角色外加 `try/finally`，正常/异常结束均尝试回收工作区注册的模型服务 |
| [`src/tuner/executors/domain.py`](../src/tuner/executors/domain.py) | 修改 | 编排 collect 清理范围从 kernel 扩至 kernel/hyperparam，停止未确认时返回对应域环境错误 |
| [`tests/tuner/test_optix_entry.py`](../tests/tuner/test_optix_entry.py) | 修改 | 增加入口固定 deadline、明确 Tuner Python 及恢复环境的测试 |
| [`tests/tuner/test_optix_pd_search.py`](../tests/tuner/test_optix_pd_search.py) | 新增 | 覆盖生产入口、完整成对服务图、测量映射、门禁、异常清理、证据重验、锁、预算、重复候选和导出等 |
| [`docs/kernel_agent/multi_node.md`](kernel_agent/multi_node.md) | 修改 | 更新 hyperparam 支持边界：固定 PD 可用，其他多机拓扑仍不支持该槽位，并链接本文 |
| [`docs/optix_multi_node.md`](optix_multi_node.md) | 新增并补充 | 记录适配范围、代码清单、操作、交付及验证边界；本次文档补充不修改产品代码 |

### 8.3 复用但未在适配提交中改写的能力

| 模块 | 沿用内容 |
| --- | --- |
| `common/model_service/plan.py`、`worker.py` 及 `manager.py` 原有的 `host_command/_rpc` | 结构化部署、资源与命名空间、依赖、SSH/Docker RPC、远端服务与租约机制 |
| `optix/benchmark_spec.py` | 冻结 spec 的 hash/语义检查及 AISBench 参数映射；PD 使用 `perf_args()`，不使用单机 named config 安装路径 |
| `optix/delivery.py` | 复用 `_flags()` 的严格 argv 解析；单机提案转换保留，PD 用自己的 export |
| `common/skills/tuner/aisbench-model-benchmark/scripts/` | `gen_aisbench_cmd.py`、`parse_aisbench_result.py`、`compare_aisbench_predictions.py` 的命令生成、实际指标解析和预测提取 |
| `tuner/executors/benchmark.py` | 复用 `_deployment_identity()`，保持与框架其他测量环节相同的身份口径 |
| `tuner/domains/registry.py`、`optix/agent-sdk.yaml` | 沿用已有 hyperparam 登记、optix 角色与外部 Skill 配置，不重复增加新槽位 |

## 9. 测试覆盖与验收状态

### 9.1 已有自动化覆盖

| 场景 | 对应测试/验证点 |
| --- | --- |
| 完整生产链 | 真实 brief 构建与 schema 校验，经 prepare → trial → export 生成完整配置快照 |
| 成对整网执行 | 基线和候选都启动 P/D/router，执行 warmup、正式测量及要求的 golden，最后服务全部停止 |
| 候选限制 | 非法服务/参数、禁止修改项、无变化、重复候选、超过数量上限，在起服前拒绝 |
| 测量质量 | 版本/冻结参数映射、真实解析器、非稳态/失败请求/无效指标、服务重启或过期 |
| 约束淘汰 | 延迟 SLO、不回退、golden 不一致、收益未超过噪声均不能交最佳提案 |
| 异常与清理 | 起服失败、压测失败、图漂移、过期、清理未知；SDK 正常/异常返回以及 collect 清理 |
| 证据重验 | 篡改部署、样本、身份、golden 或清理回执时导出拒绝 |
| 并发和预算 | 整对试验排他、容器绑定变化拒绝、上下文不能重置截止时间与候选账 |
| 兼容 | 原单机准备、benchmark 映射、轮数预算、delivery 和共享多机生命周期回归 |

上述测试使用真实部署管理器和状态文件，模拟 SSH/Docker transport、远端结果或压测执行边界；其中包含生产 AISBench 命令映射和真实结果解析。它们验证执行逻辑，不是实际服务器上的性能收益证明。

### 9.2 已记录的验证结果

适配提交时专项测试为 124 passed / 1 skipped；全量为 1802 passed / 21 skipped / 11 failed，另有 601 subtests passed。按当时记录，这 11 项位于适配前已确认的失败清单，涉及 Windows 存储布局和可用磁盘低于健康阈值；不能将此结果表述为全量无失败。历史日志位于本地忽略目录 `artifacts/optix-pd-focused.txt`、`artifacts/optix-pd-final-regression.txt`，不随源码分发。当时没有 ruff，未执行 lint。

本次文档补充时，在 `tuner-multi-device-test` 最新基线上重新运行以下现有测试，结果为 **113 passed / 1 skipped**，并校验文内相对文件链接及 JSON 候选示例。本次仅修改本文，不增加产品代码或测试代码。

```bash
python -m pytest -p pytest_asyncio.plugin \
  tests/tuner/test_optix_entry.py \
  tests/tuner/test_optix_pd_baseline.py \
  tests/tuner/test_optix_pd_delta.py \
  tests/tuner/test_optix_pd_search.py \
  tests/tuner/test_optix_benchmark_spec.py \
  tests/tuner/test_optix_delivery.py \
  tests/tuner/test_optix_round_budget.py \
  tests/tuner/test_multi_node_deployment.py -q
```

本地使用忽略目录 `artifacts/pr22-test-deps` 中的依赖，并设置 `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` 避免本机无关 pytest 插件干扰；在已安装项目依赖的环境可按常规测试方式运行。

本文描述的 PD 超参寻优尚未在真实多机 NPU/SSH 环境完成端到端验收。此前对 Kernel 多机任务或 SDK 卡住问题的服务器排查，不能代替这条超参寻优链的验收。实际使用前仍需确认基线 P/D 全图可运行、router API 和 KV 链路可达、控制端 tokenizer 与 AISBench 环境正确、显存及启动耗时适合所给租约，并验证候选能按要求清理和导出。

非 PD 多机拓扑在新建 run 时可使用 `--skip-domains hyperparam`，保留其余域链。不能通过省略 multi_node、伪装单节点 grant、放宽证据或省略必需 golden 绕过当前能力边界。
