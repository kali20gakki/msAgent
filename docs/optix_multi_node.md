# 超参寻优多机适配

hyperparam 槽位现在支持固定 `pd_disaggregated` 部署图。它复用共享模型服务管理器，经 SSH / Docker 在各节点启动 prefill、decode 和 router，按依赖顺序检查全图健康。单机仍使用原 OptiX 执行流程。

## 支持范围

P/D 每个服务可独立调整 `max-num-batched-tokens` 和 `max-num-seqs`。节点、物理卡与 runtime 设备映射、TP/DP、模型、环境变量、端口、路由、KV 传输和服务依赖均固定。当前不搜索 P:D 实例比例，不改变拓扑，不支持 replicated/distributed 类型的超参寻优。

P/D 起服 argv 当前支持 `vllm serve <model> --flag value` 形式；重复旗标、等号形式或其他启动器会在准备/候选校验时明确拒绝，避免错误改写命令。

OptiX 角色使用 optix-assistant 知识和实测反馈生成候选，多机适配器负责执行。该实现没有为外部 OptiX 的单服务优化器添加分布式 PSO 插件，不调用它的单机起服逻辑。

## 输入

- 合法 hyperparam brief，其 `baseline_reference.launch.recipe_ref` 指向包含完整 `deployment` 的 resolved.json，并位于 `process.read_only_paths`。`multi_node.workers` 必须与部署计划一致。
- 冻结 AISBench spec，SHA256、版本和负载须与 brief 一致。控制机 `resolved.aisbench_args.model_path` 必须可读且含 tokenizer_config.json；该路径与远端模型路径可以不同。
- golden 被要求时，冻结 spec 必须引用真实 golden JSONL 数据集及 SHA256。缺失时返回缺输入，不能跳过精度校验。
- 控制机可执行与冻结版本一致的 `ais-bench-benchmark`；支持 resolved 中的 `aisbench_args.env_cmd` 或 `python` 环境配置。远端使用部署计划中的 Python、模型路径及 SSH/容器绑定。
- `TUNER_DOMAIN_E2E_TIMEOUT_S` 提供自停预算，角色启动时固定绝对截止时间。预留 300 秒用于清理和交卷。`TUNER_OPTIX_MAX_ROUNDS` 默认 2，最多试验其两倍数量的候选。
- 延迟上限优先取 brief 的 `objective.constraints.latency_slo`（毫秒）。兼容 `TUNER_OPTIX_TTFT_SLO` / `TUNER_OPTIX_TPOT_SLO`（秒），仅用于 brief 未声明的轴；不猜测缺失上限。`no_regression_axes` 支持 ttft/tpot，候选较配对基线增长超过 5% 时淘汰。

## 运行

域角色会自动调用入口，也可在已获授权的域工作区内执行：

```bash
"$TUNER_PYTHON" -m domain_agents.optix.prepare --brief handoff_brief.json
```

多机返回 `mode=pd_disaggregated`、baseline、run_dir、deadline_epoch、max_trials 和可搜索参数。准备不启动服务；已有 context 时拒绝重建，避免重置租约或试验账。

候选使用实际服务 ID，可修改一个或多个 P/D 服务：

```json
{
  "services": {
    "prefill": {"max-num-batched-tokens": 8192},
    "decode": {"max-num-seqs": 128}
  }
}
```

上述数值仅示意，不是推荐值或隐含默认值。

```bash
"$TUNER_PYTHON" -m domain_agents.optix.pd_search trial --brief handoff_brief.json --candidate candidate.json
"$TUNER_PYTHON" -m domain_agents.optix.pd_search export --brief handoff_brief.json
```

每个试验重新测量完整基线图，再测候选图；各侧执行 brief 指定 warmup 和至少三轮正式压测，取输出 token/s 的中位数。压测访问 router，冻结所有负载参数，检查实际 AISBench 版本、稳态阶段、零失败请求、至少十个稳态样本和稳态置信度。每次测量前后记录全图 session / plan / PID / PGID / start 等身份，拒绝服务重启或图漂移。golden 使用冻结采样，当前采用严格逐请求文本一致性，存在随机数值抖动时可能保守淘汰候选。

只有吞吐提升超过双方实测极差噪声带及 brief 原噪声带、且全部延迟和精度约束通过，候选才有资格导出。此处使用保守极差门禁，不声称统计显著性。所有数值仍按域内 `internal_validation` 声明交付。

## 清理与交付

服务注册表位于 workspace/evidence/model-service，与 Kernel 的共享生命周期兼容；单个试验独占控制锁。启动失败、压测失败及超时均尝试停止全部已启动服务。清理未知会阻止下一候选和导出；SDK 正常/异常退出与编排 collect 均有清理兜底。远端 supervisor 仍受绝对租约约束，不能用路由存活代替全图健康或停止确认。

证据保存于 workspace/evidence/optix-pd/trial-*，含基线/候选完整部署、每轮指标和部署身份、清理回执、golden 输出及淘汰原因。export 重验候选、实测样本、部署身份和清理回执，并选择合格候选中实测吞吐最高的一支。

唯一提案为 `proposals/optix-best.json`，通过现有 config_snapshot 的 files 字段携带完整 resolved JSON 与 SHA256；P/D 参数保留在各自 service.argv 内，不压成全局 serving_flags。没有合格候选时不输出最佳提案。配置快照作为可审阅交付物，不自动替换 Tuner 基线或部署到外部环境。

## 验证边界

离线测试使用真实部署管理器和状态文件、模拟 SSH/Docker transport 与压测边界，并覆盖生产 AISBench 命令生成映射和真实结果解析。尚未在真实多机 NPU / SSH 环境完成端到端验收；上线使用前需要用实际模型核实路由 API、KV 连接、显存和启动耗时。

本次本地验证：专项测试 124 passed / 1 skipped；全量 1802 passed / 21 skipped / 11 failed，另 601 subtests passed。11 个失败均在适配前已确认的失败清单内，涉及 Windows 存储布局与本机可用磁盘空间低于健康检查阈值；本次未发现新增失败。日志保存在本地 artifacts/optix-pd-focused.txt 和 artifacts/optix-pd-final-regression.txt（忽略产物，不随源码提交）。当前环境没有 ruff，未执行 lint。
