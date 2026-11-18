# Kernel role 改造评审与本地 SDK 适配

> 历史审查记录：其中技能数量、tuner:*、混合 E2E 参考路径已被后续结构调整替代。当前流程与资源归属见 [workflow.md](workflow.md)，装载配置见 [yaml_integration.md](yaml_integration.md)。

本文下方问题与复现属于修复前评审快照，当前修复状态见文末；不应把历史行为当作当前实现。

评审对象：`tuner-agent-sdk` 上的 `760156f feat(kernel-agent): add standalone role and domain I/O support`，对比其父提交 `bf6d05f` 的 operator/Tuner；SDK 接口以当前本地未提交版本为准。本文分析当前检出代码，不把另一分支的框架状态当作已经实现。没有进行真实模型调用、NPU 调优或整网验收。

## 结论

把算子优化封装成接受冻结 brief、返回领域 result 的独立 role，方向合理；新 agent.md 也保留并补强了大量工程纪律。但是当前交付是“独立角色说明 + SDK 注册 + 有限的本地测试/打包支持库”，尚不等价于原 operator 背后的整套确定性流程。

**原优化知识基本保留，原控制机制没有全部迁入。** 旧 operator、执行器、状态机都还在，原路径没有被这次提交删除；以下能力缺口指选择新 kernel 路径后，不能自动继承旧路径的保证。

最应先补的是：候选选择/回退与证据验收、编译载体生效及参考对齐、完整 launcher 接线。否则即使模型遵循提示词，也不能仅凭 `SDK completed` 或本地 `contract_validated` 宣称“优化成功且可以应用”。

## 当前配置与调用

源码仅保留 `src/domain_agents/kernel/agent-sdk.yaml`，显式指定 `AgentSDK(config_path=checkout / "src/domain_agents/kernel/agent-sdk.yaml")`。源码无 `.tuner`，旧 kernel-agent-sdk.yml 已删除。kernel 使用 `tuner:*` 加必要的其他分组技能，当前 18 项；模型继承公共 CLAUDE_MODEL，资源和 .env 相对配置目录解析。详见 [调用说明](yaml_integration.md)。

下面保留对原始提交的职责迁移分析；其中“尚未实现”的描述是修复前状态，当前实现状态见文末。原编排没有接入这些独立接口。

## 角色职责与流程发生了什么变化

旧流程的职责链：

```text
Coordinator/phase → analyst 归因并选择算子
                 → operator 提出 plan/bound/edit、触发 run_test
                 → 执行器重建/核实载体/对齐/精度/性能
                 → op_machine/独立 critic/停止判定
                 → REDEPLOY → E2E_VALIDATE → DECIDE/ROLLBACK
```

新角色的意图：

```text
调用方冻结 brief/授权资源 → SDK.run_role(kernel)
  → 模型自行定位/分析/编辑/编译/测试/回退/选择候选
  → 可选择调用 kernel_agent CLI 支持库
  → result.json + SDK.data 镜像 → 外层正式验收及 KEEP/REJECT
```

当前缺少的是第二条链的生产调用方实现：新 Python 包没有生产 run_role 调用；接入文档只有示例。当前 `tuner_orchestrator/phases/model.py` 仍声明 OPERATOR_TUNING、REDEPLOY、E2E_VALIDATE 等旧相位，未注册 DOMAIN_KERNEL。YAML 注册解决“能否按角色名装配”，不会自动改变 Coordinator 路由。

原 operator 只处理选中算子和回灌职责；新 kernel 将热点源码定位、内部选型、改测、可选 E2E 收进一个角色。内部决策可以黑盒化，但多候选的优先级、淘汰历史、机制闭环、回滚到哪一版，需要在领域内部有自己的可靠实现，不能因删除外部状态耦合而消失。

## 能力对照：知识与执行保障分开看

| 能力 | 原路径具体实现 | 新路径具体实现与判断 |
|---|---|---|
| 技术路线/DSL/调试 | registry.py operator 的 11 项具名技能，及 basic/default 分组 | 11 项具名技能保留，basic 实际 github-raw-fetch 保留，新增 5 项，共 17。AscendC/CATLASS/Triton/TileLang/PyPTO/SHMEM 等知识没有因重命名删除；不能由此认定各后端真实适配已完成 |
| 源码与热点归因 | analyst + hotspot-op-attribution，选择结果传给 operator | agent.md §3 承接热点→wrapper→注册链→调用点，或指定算子。职责扩大，源码定位知识保留；候选准入/排序不再经过原状态机 |
| 搬运消除/融合/缓存 | glue-waste-elimination、triton-pattern-cards、调用方反查工具 | 两技能保留，并增加缓存 key、fallback、ABI 纪律；caller_scan 变为自行检索，旧受控反查产物不再自动生成 |
| Bound 与反证 | tasks/bound_tools.py 与 op.bound_verdict 的纪元/证据落盘 | agent.md §5 要求证据、反证、置信度；未注册 bound_analyze/bound_verdict。独立 bound_analyzer 脚本仍在技能中，但新库不强制调用/验证证据结构与新鲜度 |
| 改测绑定 | run_test、编辑指纹、op_machine 拒绝陈旧测量 | testing.py/pack 绑定计划摘要、源码清单和测前测后 hash，保留了部分保障；不覆盖依赖/二进制/JIT/运行时实际加载对象 |
| 编译/载体/参考对齐 | executors/operator.py 在精度与性能前依次调用 ensure_rebuilt、ensure_effective、ensure_aligned；rebuild.py 含 LD_DEBUG 载体证据 | agent.md §6 写得较完整；testing.py 仅可选 build 命令 + 返回码。源码变化但 build 使用旧缓存/旧 .so 时，没有对应确定性拦截 |
| 三道精度门禁 | 原 prompt + suite/执行器 + delta_report + critic/提交校验 | agent.md §7 保留基线、每轮、最终门禁和真实 shape 要求。支持库仅读取 accuracy JSON 中 precision=pass，未验证全集/参考独立/误差阈值/逐 shape 结果，最终交付也不强制 comparison.md |
| 性能口径与噪声 | 原受控量具、基线/当前轮证据；skill 的 timing 元数据与 delta_report 校验 | 新库读一个正有限标量并比较计划描述是否一致；warmup、重复、中位数、交替 pair、逐 shape 回退依赖外部 argv harness，未核验实际执行次数与数据分布 |
| 小收益累积 | 原 operator 要求正收益保留，最终由累积与 E2E 裁决 | agent.md 保留小收益 patch，区分噪声内观察与稳定 best，合理；但支持库没有 best 状态机与自动累计/恢复，不能保证实际交付最佳版本 |
| 停止准则 | op.stop_eval → stop_condition_eval.py；候选机制闭环、审查与历史状态参与收口 | 新 prompt 让模型按预算/目标自行决定。ops-performance-tuning 仍要求每轮调用独立 stop_condition_eval；该脚本可独立运行，不应与导入旧 Tuner 的 tuner_workflow_eval 混为一谈。当前缺少明确统一的执行/采信方式 |
| 回退 | 原执行器/状态机、回灌恢复与复验 | agent.md §9 要求源码/二进制/环境/服务整体恢复；prepare 只保存基线，库未实现候选回退或恢复后验证。记录 reversible=true 不是回退证明 |
| E2E | REDEPLOY/E2E_VALIDATE/DECIDE 的受控服务与正式验收 | 新角色按资源授权自行 E2E 合理；本地 runner 仅单机，deliver 硬编码 e2e_measured=false、E2E 汇总 null，不包含自动起服/分发/整网测量/回收链 |
| 独立审查 | registry 独立 critic，op_machine._critic_gate | 新角色无 critic/subagent，仅自检并交由外层。边界说明诚实，但现分支没有新角色接入后的外层审查实现，不能认为独立审查已经迁移完成 |
| 外部工具与知识 | session_config.external_mcp_servers 读取默认 config.mcp.json，msprof-mcp、cannbot-skills enabled=true | 新配置 mcp_servers/mcp/tools.mcp 均为空；本地 CLI 可替代部分采集执行，无法自动替代 cannbot 外部 ops/graph 技能库检索。确有默认能力入口缩减，应按部署显式恢复真实连接与精确工具授权 |

## agent.md 与技能描述是否合理

合理的部分：固定输入不可自行重写，授权和占卡分开；说明旧 emit_intent/run_test/op_state 不再是当前接口；同源 golden、异常吞噬、缓存 key、ABI、计时区外搬移等风险都明确约束；不把单算子 speedup 当整网收益；区分角色自检与独立审查；保留原始基线与历史累积改动。这些比只换 SDK 入口更完整。

仍需明确的部分：

1. **“完整能力”容易被理解为代码保障齐备。** 当前很多能力是职责与知识，只有有限支持库。README 已列限制，生产接入文档应同时给验收矩阵，不能只展示 role 能装配。
2. **停止接口存在双重语义。** 新 agent.md §5 允许自主停止，旧主技能 Step 7 要求每轮调用 stop_condition_eval。建议保留独立评估器的结构化状态/判定，预算、噪声、目标由 brief 映射，而非静默使用脚本默认 5% 或固定轮数；若决定模型自行判断，也应明确替代旧 MUST 并留下可审计理由。
3. **跨技能依赖未闭合。** 本次已补 get_skill 的替代说明，但 vllm-operator-e2e-test/references/e2e-perf-benchmark.md 仍引用未注册的 benchmark:run-aisbench-evaluation。该引用是可选疑难排障，且主技能自带执行脚本，不能说整个 E2E 因此必坏；独立部署时对应 CLI 映射知识却不自动随 17 项插件发布。应显式装载、内聚所需说明，或由调用方提供授权路径。
4. **外部 cannbot 不是改读本地 Skill 就等价。** hotspot-op-attribution 明确依赖三来源能力映射，含通信/图融合知识。新 prompt 正确禁止虚构 MCP，但“不能调用”意味着可探索的优化路线可能减少，应把该项作为部署能力差异报告。
5. **生成器是起点。** accuracy runner 默认 dry-run，需要 --exec；benchmark generator 中仍有 op/args、ACL context、工程 build/run 的 TODO。prompt 已明确警告，实际接入仍须有填完并真正执行的 harness。
6. **纯算子任务的输入成本增加。** validate_brief 强制完整 model/framework/hardware、serving launch、baseline 指标和租约语义，即使只优化一个 kernel。统一域协议可以保留，但调用方必须有适配器生成真实字段，不能让模型伪造；kernel 特有 shape/参考/源码计划则经 prior_artifacts 显式交接。

## 重点问题与验证证据

### P1：最佳候选与负优化回退缺少执行保障

位置：artifacts.py::pack（约 92 行起）、delivery.py::deliver（约 41 行起）。pack 要求基线和候选测试均 ok、精度通过、计划/源码匹配；随后直接计算收益并打包，没有 `candidate < baseline` 或多轮 best 选择。deliver 将指定 label 设为 best_proposal_id，并把其轮次标为 kept_internally；不依据收益验证该选择。

使用 tests/domain_agents/kernel/test_support.py 的 create_fixture，prepare → baseline → 将 kernel.py 从 FACTOR=1 改为 FACTOR=0.5 → candidate-001 → deliver，实测得到：

```json
{"baseline_ok": true, "candidate_ok": true,
 "baseline_us": 100.0, "candidate_us": 200.0,
 "latency_reduction_pct": -100.0,
 "result_status": "completed", "output_validated": true}
```

这是 CPU 合成数值验证代码行为，不代表真实 NPU。completed 的契约本身不承诺优化成功，所以不能简单在通用领域 schema 中禁止所有负收益提案；但当前角色要求“最佳候选交付”、deliver 标记 best/kept，与无选择校验不一致。应在领域内按任务目标和逐 shape 约束做选择/恢复，允许有明确理由的试验性提案，并避免默认标为最佳。不能用一个硬编码 5% 门槛代替。

### P1：重建成功与实际生效/精度充分性被混为一层

位置：testing.py::self_test，约 91–140 行；对照 executors/operator.py 的 1364/1378/1393 与 1640/1652/1666 行调用。

新支持库的 build 是可选 argv。成功退出不说明候选载体被加载；accuracy 的 precision=pass 也不说明真实 TopN/边界、独立 golden、误差阈值全部过关。pack 只验证记录和源码，无法补救该缺口。旧的 rebuild/effective/aligned 是解决过具体故障的机制，独立化后应把规则抽到领域 harness，或由可复用执行器产出足够证据；只在 MD 复述不能视为等效迁移。外层 E2E golden 也不一定覆盖低频 shape/异常流。

### P1：新角色尚未接入生产编排与生命周期

位置：kernel_agent/context.py::start/remaining、agent_sdk/sdk.py::run_role、docs/kernel_agent/yaml_integration.md 示例。

支持库从第一次 start 计算相对时限，非从模型调用开始；模型在此前花费的时间不会自动扣除。process.budget.max_turns 只做输入类型检查，SDK 的 max_calls 是角色调用次数，不是 LLM turns。turns_used 由调用方显式传入，库不能获取真实 SDK 用量。SDK 超时并不自动证明服务和多机 worker 已释放；run_command 的进程树清理只覆盖它自己超时的情形。

生产 launcher 需在调 SDK 前冻结输入、启动统一预算、建立隔离与资源归属；结束后依据真实 usage/时间、处理异常/取消、回收资源、检查文件/data 一致、逐支验收/应用，之后再走正式 pair/golden/审查。上述职责不能交给任意 shell 的路径说明来强制实现。

### P2：validate-output 顶层通过不能表示存在有效提案

位置：artifacts.py::inspect_output，约 22–80 行；cli.py 约 93 行。非租借模式允许坏一支只拒一支，但没有要求 positive 结果至少一支可读。已用 completed + proposals=["missing.json"] 复现：

```json
{"structurally_readable": true, "contract_validated": true,
 "framework_accepted": false, "errors": [],
 "proposals": [{"path": "missing.json", "readable": false}]}
```

CLI 因只看 structurally_readable 会 exit 0。commit_result 比 inspect_output 严格，会拒任何坏提案，所以默认 deliver 不会通过它写出缺失提案；但模型可自行写 result，而宿主正需要 validate-output 验收该路径。建议区分 envelope_valid、可用提案数和整包可交付，保留“部分坏提案不影响好提案”，同时拒绝 completed/partial 全部不可用。

### P2：打包范围比完整优化工程窄

context.py::plan 要求源码树所有文件与声明清单完全一致；artifacts.py::pack 只处理已有文件内容差异；delivery.py 将其作为 UTF-8 内联。新增/删除、生成物、二进制、多机分发都不覆盖。租借型已有 code_edits 时又因缺完整清单拒绝快照。真实工程第二轮累计交付、增加新 kernel/构建文件等很容易触碰限制。prompt 允许替代交付器，但没有相应生产实现；应明确“支持库不支持”和“角色可以自行完成”的差别，并验证补丁基点、应用、累计清单和恢复。

## 与 Hyperloom 的参考关系

Hyperloom 的 `docs/reference/kernel-execution-path.md` 明确：Kernel REQUEST 由 Coordinator 分派到 Python handler；KERNEL phase 持有 server_lifecycle/workspace_mutation/benchmark_lane，内部调 GEAK/Forge，集成仍经过 patch、re-baseline、KEEP/REVERT。其历史约束表还列出真实 Python 执行点，停止旧 prompt 不等于取消约束。

因此可借鉴的是“领域内部拥有优化策略、外层持有资源和正式采纳”；不宜把“领域黑盒”理解成“所有工程保证都移到 agent.md”。msagent 可以采用不同实现，但独立 kernel 域仍需要负责候选测量可信度、best/回退、补丁可重放；外层负责调度/租约/应用和正式整网验收。两层边界清楚，才算完成职责迁移。

## 建议落地顺序

1. 先定义新域内部验收标准：真实载体与独立参考证据、逐 shape 精度/性能、best 与回退、停止判定和最终报告；复用或抽出已有独立脚本规则，不直接启动旧 Coordinator。
2. 补齐可调用 launcher 与实际目标编排版本的 phase 接线，统一时间/turns/取消与资源回收；核验固定域协议和真实文件 apply API。目前引用的 36d6a2d 规范不在当前树内，不能宣称跨分支兼容已测。
3. 修正输出检查的全坏提案情形，扩展打包的新增/删除/累计基线覆盖；明确外部 MCP 和可选技能依赖如何部署。
4. 再做真实工程验收：Python/Triton、至少一类编译载体、多 shape、负优化/精度失败回滚、连续小收益累积、取消/超时回收、租借 E2E。CPU fixture 和 SDK 装配通过不足以替代这些验收。

初次评审仅做接口适配；本轮按要求补齐独立实现中的问题，未修改旧 Tuner 状态机。当前修复见文末。

## 验证记录

- 当前本地环境：`tests/domain_agents/kernel` 与 `tests/domain_agents/common/agent_sdk` 合跑；禁用全局 pytest 插件自动加载，并将 Windows TEMP/TMP 规范为 resolve 后路径，避免短用户名路径的比较偏差。
- 适配后测试覆盖配置解析、技能资源复制、默认与显式 run_role 装配，以及现有领域支持库/SDK 回归；未调用真实 Claude 或 NPU。
- 最终结果：154 passed、1 skipped、596 subtests passed；`git diff --check` 通过。
- CPU fixture 额外复现了负优化可交付及唯一坏提案顶层通过，两者均在独立临时目录执行，未修改工程测试数据。


## 后续修复状态（独立实现，未接旧流程）

- 源码配置统一到 src/domain_agents/kernel/agent-sdk.yaml，删除源码 .tuner 配置与 kernel-agent-sdk.yml；tuner:* 覆盖全部 tuner 技能，并增加 AISBench 引用依赖，当前18项。
- 恢复 msprof/cannbot 精确 MCP 接口授权；服务/版本由部署提供，SDK实际连接检查，不掩盖缺依赖。
- kernel-local-v0.2 强制载体/独立参考/逐case精度/样本及同窗基线证据；compiled 强制构建产物、生效与参考对齐，NPU 需有指纹的 Bound 证据。
- 保存每轮源码和载体，维护双基线与 best；失败、负优化或逐case回退自动恢复并复验，小正收益保留。每轮复用独立停止脚本，明确 brief 噪声；取消“首次超噪声即达标”的隐式目标，保留原始与适配 verdict，生成 comparison.md。
- 打包/模板和实测改动绑定，累计支持新增/删除/二进制，并提供显式隔离树的应用与反向恢复。领域v1.2无法表达的交付仍明确拒绝，不改远端协议、不漏历史修改。
- 全坏提案、非法文件路径与悬空 best 引用拒绝。独立 launcher 统一预算、原生 max_turns、清场接口、文件/data一致、真实用量 receipt 和独立审查接口。
- 没有改旧 Coordinator、registry、op_machine、原技能或旧执行器。真实多机/E2E适配和未来phase接线留待后续；通用证据检查仍依赖可信 harness 与部署隔离，不能宣称任意工程已经验收。

当前接口与执行规范以 README、yaml_integration.md、contract_reference.md 为准。


## 本轮最终验证

- tests/domain_agents/kernel 与 tests/domain_agents/common/agent_sdk：179 passed、1 skipped、601 subtests passed。Windows 跳过 POSIX 专属进程树检查。
- 新增独立 iterations/launcher/package/stopping/validation 模块 Ruff 检查通过；git diff --check 通过。
- 覆盖首次稳定收益不提前停止、连续小收益的保留/收敛、候选耗尽、载体指纹错误、同窗基线漂移、构造失败/异常/取消清场等回归分支。
- 旧 src/tuner 与 skills 无本轮差异，也无 SDK/kernel 入口接线；未调用真实模型、MCP 服务或 NPU/E2E。
