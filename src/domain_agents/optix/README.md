# Tuner Hyperparam 联调说明

Hyperparam 通过同一个 OptiX 域入口启动。每次搜索和独立复测使用 dispatch 准备工单，由 OptiX Agent 原生委派 AISBench Agent 完成起服、压测和释放，再使用 collect 验账。OptiX 方法卡和组合规则以独立知识目录提供。

| 文件 | 职责 |
| --- | --- |
| `entry.py`、`agent-sdk.yaml`、`SKILL.md` | Hyperparam 入口、角色注册和候选生成流程 |
| `prepare.py`、`settings.py` | 从 brief 和部署配方读取基线、压测口径及寻优配置 |
| `capabilities.py` | 从各服务实际运行环境探测 vLLM 参数类型 |
| `metrics-diagnosis.md` | 指标证据、瓶颈假设、鉴别条件及已有方法卡路由，由角色配置加载 |
| `observability.py` | 复用 AISBench Metrics 采集，按服务实例汇总压测窗口内的指标 |
| `history.py` | 从已有候选和实测记录重建方法卡探索历史 |
| `trial.py` | 应用候选差异，调用 Tuner 起停服务和 AISBench，记录搜索及复测结果 |
| `delivery.py`、`selection.py` | 生成候选提案和选优凭据，供 Tuner 复测与最终配置重放 |
| `progress.py` | 结合角色上报和 `trials/` 实测记录展示进度 |
| `cleanup.py` | 识别历史运行的未清理标记，阻止交割仍可能被占用的资源 |

在运行 Tuner 的容器中设置以下路径，再使用现有 Tuner 命令和 YAML。

    export TUNER_OPTIX_KNOWLEDGE=/path/to/knowledge
启动时按服务探测 `vllm serve --help=all` 支持的参数，将参数类型冻结进 `trials/inputs.json`。Agent 结合知识库和实测自主选择参数与取值。value 接收标量或 JSON，switch 是单向开关，boolean 支持正反开关。

- 单机混部沿用主流程的服务和卡分配。单机和双机 PD 使用原有的显式部署配方。按服务 ID 提交 flags、env，以及需要时的 cards 差异。
- TP、DP、PCP 调整遵守 brief 禁改项和授予卡。PD 单服务的 TP × DP × PCP 要等于该服务的配卡数。EP 由知识库确认模型与组合适用性；DCP 必须整除 TP，PD DCP 需要显式匹配 KV interleave 与 block size。PP 仍受现有 Tuner 部署能力限制。DP RPC 端口由主流程既有部署计划明确预留。服务 HTTP、KV、Router 等端口、网络绑定和租约按该计划校验。
- optix.allow_concurrency_search 控制搜索中的客户端并发。基线复测使用原始并发，候选复测使用该候选的并发。未指定 optix.search_trials 或设为 null 时默认 20 次搜索候选。每次发起的候选均计入次数，包括已发起后失败的候选，基线与复测另计。正常流程达到配置轮数后进入复测和交付；Tuner 搜索截止后可用已完成的证据继续复测和交付。
- Agent 在 trials/ 下保留候选、部署计划、指标和清理回执，AISBench 原始结果在 `trials/<id>/benchmark/`。正式提案仍使用现有 config_snapshot 或 pd_parameter_delta。复测与最终合成都基于同一份候选差异重放。

每轮结束自动更新 `trials/method-history.json`，启动或恢复时从已有记录重建。索引关联方法卡、候选组合、并发、实测指标、执行状态和证据路径，Agent 下一轮读取历史自主选方向。组合收益归属完整候选，未完成记录保留状态。当 YAML 设置 `optix.metrics_enabled: true`（默认 false）时启用连续采样，`optix.metrics_interval_seconds` 默认 1.0 秒。仅在 AISBench 原生压测阶段采样，基线、搜索和复测使用同一观测配置。每轮的 `observability/summary.json` 关联 P/D 或混部实例、实际 AISBench CLI 窗口及指标摘要，采样原件按实例归档。每实例附 `metric-catalog.json`（TYPE、HELP、UNIT、实际指标名）以及 `series.json`（标签独立、样本质量、时间覆盖率、四段趋势、Counter 增量和速率或 Gauge 统计）。采样值 P95 不作为请求延迟 P95，正式性能判定仍取 AISBench。观测窗口包含原生 warmup，未获取足够采样时标记 unverified。观测证据用于寻优决策，正式 proposal 验收仍依赖 AISBench 性能证据；原始观测文件不进入正式交付冻结。

设备联调先核对单机混部和单机 PD，再核对双机 PD 的跨机启动、数据传输和停服。重点验证 TP/DP 变化后的卡和 RPC 端口，环境变量重放，搜索并发及基线并发复测，以及验收使用的服务参数。此分支当前仅做静态核对。

启用并发探索后，服务参数和客户端并发组成同一候选，获选后按其实际并发复测。联合候选的并发建议绑定服务提案，仅在该提案被 Tuner 应用时供 FINAL_BENCH 使用。纯并发候选通过独立复测与选优后可单独交付。FINAL_BENCH 仅跑一组性能测试，结果记录实际并发及是否与初始基线同并发。跨并发收益代表整套方案效果。
