# Tuner Hyperparam 联调说明

Hyperparam 通过同一个 OptiX 域入口启动。搜索执行由 Tuner 的 DeploymentManager 和 AISBench 外部评测完成。OptiX 方法卡和组合规则以独立知识目录提供。

| 文件 | 职责 |
| --- | --- |
| `entry.py`、`agent-sdk.yaml`、`SKILL.md` | Hyperparam 入口、角色注册和候选生成流程 |
| `prepare.py`、`settings.py` | 从 brief 和部署配方读取基线、压测口径及寻优配置 |
| `trial.py` | 应用候选差异，调用 Tuner 起停服务和 AISBench，记录搜索及复测结果 |
| `delivery.py`、`selection.py` | 生成候选提案和选优凭据，供 Tuner 复测与最终配置重放 |
| `progress.py` | 结合角色上报和 `trials/` 实测记录展示进度 |
| `cleanup.py` | 识别历史运行的未清理标记，阻止交割仍可能被占用的资源 |

在运行 Tuner 的容器中设置以下路径，再使用现有 Tuner 命令和 YAML。

    export TUNER_OPTIX_KNOWLEDGE=/path/to/knowledge
    export TUNER_OPTIX_PARAMETERS=/path/to/parameters.json

参数表描述当前后端版本允许的服务参数类型。示例为格式说明。

    {"max-num-seqs":"value","max-num-batched-tokens":"value","async-scheduling":"boolean"}

value 接收数值、字符串或 JSON。switch 是单向开关。boolean 支持正反开关。TP、DP 和本机 DP 为数值类型，由入口提供。

- 单机混部沿用主流程的服务和卡分配。单机和双机 PD 使用原有的显式部署配方。按服务 ID 提交 flags、env，以及需要时的 cards 差异。
- TP、DP 调整遵守 brief 禁改项和授予卡。PD 单服务的 TP × DP 要等于该服务的配卡数。DP RPC 端口由主流程既有部署计划明确预留。服务 HTTP、KV、Router 等端口、网络绑定和租约按该计划校验。
- optix.allow_concurrency_search 控制搜索中的客户端并发。基线与独立复测使用基线并发。未指定 optix.search_trials 或设为 null 时默认 20 次搜索候选。每次发起的候选均计入次数，包括已发起后失败的候选，基线与复测另计。正常流程达到配置轮数后进入复测和交付；Tuner 搜索截止后可用已完成的证据继续复测和交付。
- Agent 在 trials/ 下保留候选、部署计划、指标和清理回执，AISBench 原始结果在 `trials/<id>/benchmark/`。正式提案仍使用现有 config_snapshot 或 pd_parameter_delta。复测与最终合成都基于同一份候选差异重放。

设备联调先核对单机混部和单机 PD，再核对双机 PD 的跨机启动、数据传输和停服。重点验证 TP/DP 变化后的卡和 RPC 端口，环境变量重放，搜索并发及基线并发复测，以及验收使用的服务参数。此分支当前仅做静态核对。

启用并发探索时，若某轮改动并发后满足 SLO、且吞吐高于 OptiX 测得的搜索基线，交付时会在域目录写入 `workload-recommendation.json`。没有服务参数提案时也会保留。建议记录搜索轮的配置证据和实测指标。FINAL_BENCH 有有效建议时直接使用建议并发测一组，结果仍写入 `final_bench/e2e/perf_summary.json`，并记录实际并发及是否与初始基线同并发。没有建议时沿用冻结并发。服务参数收益仍由 OptiX 的同并发配对复测判断。
