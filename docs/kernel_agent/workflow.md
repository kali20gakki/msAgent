# Kernel 的完整模型优化循环

`src/domain_agents/kernel/agent.md` 是角色流程入口。Kernel 读取冻结 brief，在授予的节点、卡、端口与租期内工作，使用 SDK 插件加载技能，并按 result 协议交付。

## 模型与算子两层循环

模型准备与测量预检 → vllm-model-service 部署 → aisbench-agent 测量建立 original 性能与 GPQA-Diamond 精度自测锚 → profile-agent 采集分析 → 选择热点 → 算子基线、Bound、修改、精度与性能迭代 → 回灌和集成验证 → 模型性能与精度复验 → 保留或回退。继续时在当前调用内重新画像并选择下一热点。单算子停止不代表模型循环完成。

模型区分 original、model_best、candidate，算子区分 baseline、op_best、candidate。保留后累计修改；失败只撤销本轮变化，恢复上一 model_best 的源码和载体并复验。交付包含全部已保留修改，不能只交最后一次 diff。整网精度用 GPQA-Diamond 全量 198 题测量，每次 Q 复验相对自测锚判门（`kernel.accuracy_max_drop_pp`，缺省 3.0 个百分点；截断占比超过 `kernel.accuracy_max_truncated_pct` 的读数锚拒收、候选判失败）；算子全集精度和回灌集成验证仍须留证，健康或冒烟不构成精度证明。

## 操作技能与资源归属

共享操作技能位于 `src/domain_agents/common/skills/tuner/`，profile-agent 与 aisbench-agent（`src/domain_agents/aisbench/AGENT.md` + 其 router/plan/eval 三个阶段技能）位于独立模块。SDK 将技能目录复制到调用插件，脚本从当前插件定位，不假定源码仓存在于运行机。

| 技能或模块 | 职责 |
|---|---|
| vllm-model-service / common.model_service | 完整 recipe 的本地、SSH、Docker 起停；依赖图、租期、健康、冒烟与故障补偿 |
| aisbench-agent 子代理 | 经 deploy-eval-v2 `eval_only` 测量整网性能与 GPQA-Diamond 精度（含截断统计）；Kernel 写派单信封与 top_input |
| profile-agent 子代理 | 按自身任务协议采集、解析和分析；服务生命周期与模型循环由 Kernel 控制 |
| hotspot-op-attribution | 热点能力映射、真实 shape、逐目标源码和加载链定位 |
| ascend-op-rebuild / vllm-operator-e2e-test | 隔离编译、逐目标载体分发、生效与集成验证、恢复 |
| tuning-evidence-report | 算子、集成、模型证据以及累计效果、增量、缺口和回退报告 |
| tuner-workflow-controller | 根据冻结目标与实测历史计算模型轮次判定 |

算子微循环使用 ops-performance-tuning、msot-msopprof-operator-profiler、两个 suite-generator、glue-waste-elimination、triton-pattern-cards 与 cannbot。整网画像与单算子 msOpProf 分别留证。目标映射和 collective 执行见 [多机算子执行](multi_node.md)；完整模型服务配方见 [多机模型部署](model_deployment.md)。

模型轮次必须执行 `tuner-workflow-controller/scripts/tuner_workflow_eval.py`。每轮 Q 运行；未发生 Q、候选耗尽或轮间预算不足时使用 checkpoint。continue 继续当前模型循环，stop 恢复最佳版本并清场交付，blocked 补证或报告缺口。宿主尚未逐阶段强制校验这些脚本回执。

## 编排与协议边界

Coordinator 的 PRELUDE 只执行配置解析、环境核对和模型基线，随后进入 Kernel，再进入其他注册角色。编排层不采集或解析 profiling，不依赖画像交付件，也不自动授权历史画像目录；已有证据通过 brief 显式传递。角色内部按需组织画像。

编排模型测试与 Kernel 使用同一 AISBench 技能，通过冻结 endpoint 测量整个多机服务。编排测试前后核验所有角色健康和进程身份，部署重启参与多轮汇总检测。每轮原始结果保存完整部署快照；控制机 tokenizer 路径与目标模型路径分别声明。

Kernel 内部证据位于工作区 evidence/workflow。领域 I/O、唯一 config_snapshot、SDK.data/result 镜像、清场与独立审查约束见 [输入输出约定](contract_reference.md)。角色自测属于 claim；当前 Kernel 槽位回账不自动执行独立模型 pair，不能把 completed 当正式框架 KEEP。其他域的模型验收链使用编排基准执行器。

共享生命周期与支持库提供配置、授权、传输和证据校验，框架通信、KV connector、真实构建程序及版本配套仍由明确配方提供。离线测试不能替代真实多机/NPU、模型性能与故障恢复验收。
