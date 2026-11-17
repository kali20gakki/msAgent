# Role 执行进度与 state.json 方案

状态：设计建议，尚未实施。适用当前 `impl=agent` 的 Kernel，以及后续域 Role。

## 1. 设计结论

建议固定 Kernel 的七个一级阶段，在“算子优化”中展示可重复的候选循环。每次 Role 执行在自身工作区维护 `state.json`，编排层统一读取并渲染。

文件由 **Role 的运行时负责创建和维护**。模型通过结构化进度工具报告语义阶段，支持脚本报告真实操作，launcher 负责生命周期和异常收尾；全部通过同一个状态存储组件更新。不要让模型用 Write/Edit 自由改写整份 JSON。

这是观察协议，不是新的调度状态机。控制面相位、结果验账、资源租约与正式 KEEP/REJECT 继续使用现有机制，不能由进度文件驱动。

## 2. 当前 Kernel 实际执行方式

当前接入链：

```text
Coordinator / domain.spawn
  → kernel_agent_entry
  → kernel_agent.launcher.invoke_kernel
  → AgentSDK.run_role("kernel")
  → 模型按 kernel/agent.md 与装载的 Skill 自主执行
  → result 文件 + SDK.data
  → launcher 清场、检查冻结输入、数据一致性、契约和独立审查
  → domain.collect 收账
  → 框架独立应用、测量与判定
```

关键事实：

- `resources/configs/default/prompts/roles/kernel/agent.md` 已规定源码定位、基线、分析、改测循环、生效检查、E2E 自测、回退与交付，但目前没有统一的内部阶段上报接口。
- `kernel_agent/testing.py` 的 `prepare()` 保存原始源码；`self_test()` 按 build → effective → align → accuracy → perf 执行。build/align 按实现类型适用。
- `kernel_agent/iterations.py` 负责 best 选择、恢复源码和载体、恢复后复验；停止判定由 `stopping.py` 承担。
- `artifacts.py`、`delivery.py` 负责打包、结果检查与交付。上述支持库不是任意工程自动适配器，角色也可能运行其自行准备的真实工程脚本。
- `.kernel-local-session.json` 保存预算起点与 brief 指纹；`selection.json`、`validation.json` 保存业务证据。它们都不能直接替代统一进度文件。
- 现有看板解析事件、SDK trace 和部分 evidence，没有正式的 Role 阶段快照协议。

## 3. 推荐固定的七个一级阶段

| 顺序 | ID | 界面名称 | 工作内容与完成依据 |
|---|---|---|---|
| 1 | `intake` | 输入与环境检查 | 核对冻结 brief、授权、预算、依赖、读写范围和历史材料；输入无效由 launcher 拒绝启动，业务缺料形成 needs_input |
| 2 | `source_mapping` | 算子定位与复现 | 从热点追踪源码、wrapper、注册/dispatch 与实际加载路径；明确 shape/dtype/stride、独立参考和复现命令 |
| 3 | `baseline` | 算子基线 | 保存原始源码与载体；确认基线生效、精度和同口径性能，绑定用例、指纹及噪声口径 |
| 4 | `analysis` | 瓶颈分析与优化选型 | 消费或采集 profiling，形成 Bound、证据、反证和置信度；提出修改机制、风险与验证方式 |
| 5 | `optimization` | 算子优化与验证 | 执行多轮单变量改测、best 选择、失败恢复和停止判定；维护当前候选、历史 best 与迭代记录 |
| 6 | `e2e_self_test` | 整网自测（可选） | 仅在授权、服务和量具完整时，在隔离环境进行精度及同口径性能自测；不具备条件则明确 skipped |
| 7 | `delivery` | 最佳候选整理与交付 | 确认 best、整理累计修改与证据、打包并原子写 result；无有效提案时交付明确的负结果 |

这里的 baseline 是 **Kernel 本地算子基线**。Tuner PRELUDE 的整网基线已作为 `baseline_reference` 输入，不应在界面混成同一个阶段。

固定的是阶段名称和默认展示顺序，不强制角色严格单向执行。例如 NPU 本地计划的校验需要 Bound 证据，可能先完成必要分析再跑基线；修改量具后可能重建基线；候选失败后可能返回分析。上报协议允许记录这些实际顺序和重新进入，不因界面阶段编号限制业务。

提议型调用没有硬件租约，硬件基线/实测按条件标记 skipped，并说明“仅形成提案，未硬件实测”。CPU fixture 可记录为合成测试，但必须标明 measurement scope，不能显示成 NPU 验证通过。

### 3.1 优化阶段内层循环

```text
选择本轮机制 → 修改源码 → 编译/生效检查 → 精度验证
                                      ↓ 精度通过
                                  性能验证 → 结果比较/停止评估
                                      ├─ 保留 best → 下一轮或交付
                                      └─ 淘汰候选 → 恢复 best 并复验 → 下一轮或交付
```

推荐子步骤 ID：`plan`、`edit`、`build`、`effective`、`align`、`accuracy`、`performance`、`evaluate`、`restore`。

- 顶层 `optimization` 在整个循环期间保持 running。
- 用 `iteration`、`candidate_id`、`current_step` 表示当前循环位置。
- 候选精度失败是本轮子步骤失败；若成功恢复并继续，不将整个 Role 直接标记失败。
- 每轮证据留在已有 tests/iteration_log 中，state 只保存当前状态和引用，不复制大量历史测量。
- 重新进入已完成的分析或基线时增加该阶段 `visit`；过去的完成事件保留，当前阶段重新显示 running。

## 4. 谁创建、谁更新

| 参与方 | 职责 |
|---|---|
| Role launcher / 宿主适配器 | 校验身份、确定工作区后、调用模型前创建完整阶段列表；绑定本次 execution_id；维护执行状态、心跳、超时/取消/异常、清场和交付检查 |
| 模型 | 通过 `report_progress` 工具报告进入分析/选型/改码等语义阶段、当前意图、简短说明、进度和证据引用；不控制执行终态 |
| 支持脚本 / 测试适配器 | 在实际命令开始、完成、失败时报告 build/effective/accuracy/performance/restore 等事实；只有完成对应检查后才上报 observed 完成 |
| 通用 `RoleStateStore` | 校验更新、绑定身份和固定路径、跨进程串行化、revision 递增、原子写文件；这是唯一的文件写入实现 |
| 编排层 / 看板 | 读取当前执行的 state，与 spawn/collect/进程状态组合展示；不替模型推断或改写业务阶段 |

“Role 自己维护”是运行时拥有进度文件；不是让模型独自承担文件可靠性。

### 4.1 为什么不能只靠模型

模型适合判断“开始分析瓶颈”“换一种机制”“这一轮探索结束”，但可能忘记更新，也无法在超时、断流或强杀后完成收尾。模型说“精度通过”也不能直接等同测试实际通过。

反过来，仅解析 Bash 命令、文件名或自然语言也无法稳定判断业务阶段。因此采用语义上报与执行事实结合的方式。

每条阶段更新记录 `source=model|runtime` 和 `verification=reported|observed`：

- 分析说明通常是 reported；源码映射等可携带分析产物引用。
- 通过支持库实际执行并验证的基线、精度、性能是 observed。
- 自定义 harness 尚未接适配器时允许 reported，但界面显示“Agent 已报告”，不能标为独立验收通过。
- observed 仅指运行时观察到相应操作及检查，仍不是 Framework 正式测量结论。

模型不能提交其他 Role 的路径、身份、execution_id、心跳或运行终态，这些由工具闭包和宿主上下文绑定。现有 kernel 的 application 工具为空，实施时须显式新增和授权进度工具。

### 4.2 建议上报接口

```json
{
  "action": "enter",
  "stage": "analysis",
  "message": "分析转置算子的搬运与同步开销",
  "evidence_refs": ["evidence/profiling/summary.json"]
}
```

模型接口 action 可取 `enter`、`update`、`complete`、`skip`、`issue`。运行时接口另提供开始/完成/失败子步骤与执行终结能力。工具返回已经接受的 revision 和当前阶段，便于模型确认。

跳过必须给原因；进入下阶段不自动把此前所有阶段标为完成。分析中的普通文本更新不应每 token 写文件，只在阶段、候选、关键操作或结论发生变化时更新。

## 5. 放在哪里：每次 Role 调用的工作区

沿用当前工作区布局，固定约定 `<process.workspace_dir>/state.json`，不增加封闭 brief/result 的字段：

```text
<run_dir>/
  state/coordinator.db                  # 现有控制面账本
  kernel/c0-r1/
    kernel_brief.json
    state.json                         # 当前 Kernel 执行进度
    progress/
      events.jsonl                     # 可选：进度变化记录
      attempts/<execution_id>/state.json  # 重试前归档的上一执行快照
    evidence/
    scratch/
    kernel_result.json
  domains/serving/c0-r1/state.json
  domains/quant/c0-r1/state.json
  domains/hyperparam/c0-r1/state.json
```

- 路径以 brief 中的 workspace 为准，不由模型拼接，不硬编码机器路径。
- `c0-r1` 中 r 是该槽位的调用序号，不是候选迭代次数，也不保证等同 SDK 调用 ID。
- 同槽位失败重试可能复用工作区，因此还必须有独立 `execution_id` / attempt；不能仅靠 role_id 和 c/r 判断新旧。
- spawn/宿主为每次启动生成非敏感执行标识，并与 spawn 记录、launcher 和 state 绑定。不要将 REAP 资源标记直接暴露给模型充当进度参数。
- 重试前等待旧进程与其资源清场，归档旧 state，然后初始化新执行。旧执行的迟到更新在写入时因身份不一致被拒绝。
- SDK 子 Agent 未来可能共享 cwd；其状态应放到宿主分配的独立路径（例如当前 Role 工作区 `roles/<invocation_id>/state.json`）。由真实调用身份绑定，不能让多个子 Agent 写同一根文件，也不能只按 role 名命名。
- `private_state` 用于业务续跑材料，进度快照不自动等同可恢复检查点。不要复用它来修改现有交付协议。

## 6. state.json 示例

下面是第 2 个候选正在精度验证的精简快照，时间仅为格式示例：

```json
{
  "schema_version": "1.0",
  "workflow": "kernel/v1",
  "run_id": "tuner-example",
  "role_id": "kernel",
  "brief_id": "kernel-c0-r1",
  "execution_id": "exec-002",
  "parent_execution_id": null,
  "cycle": {"macro_cycle": 0, "invocation_no": 1},
  "attempt": 2,
  "revision": 18,
  "execution_status": "running",
  "domain_status": null,
  "started_at": "2026-11-16T02:00:00Z",
  "updated_at": "2026-11-16T02:05:00Z",
  "heartbeat_at": "2026-11-16T02:05:05Z",
  "current_stage": "optimization",
  "current_step": "accuracy",
  "iteration": 2,
  "candidate_id": "candidate-002",
  "best_candidate_id": "candidate-001",
  "message": "candidate-002 已生效，正在验证完整精度用例",
  "stages": [
    {"id": "intake", "status": "completed", "visit": 1, "source": "runtime", "verification": "observed"},
    {"id": "source_mapping", "status": "completed", "visit": 1, "source": "model", "verification": "reported"},
    {"id": "baseline", "status": "completed", "visit": 1, "source": "runtime", "verification": "observed", "evidence_refs": ["evidence/tests/baseline/validation.json"]},
    {"id": "analysis", "status": "completed", "visit": 1, "source": "model", "verification": "reported"},
    {"id": "optimization", "status": "running", "visit": 1, "source": "runtime", "verification": "observed"},
    {"id": "e2e_self_test", "status": "pending", "visit": 0},
    {"id": "delivery", "status": "pending", "visit": 0}
  ],
  "step_progress": {"completed": 12, "total": 20, "unit": "cases"},
  "finalization": {"cleanup": "pending", "delivery_check": "pending"},
  "error": null
}
```

实施时，阶段对象还应统一支持 `started_at`、`finished_at`、`message`、`reason` 和 `evidence_refs`。示例为简洁省略部分可选字段。

### 6.1 状态词表

- 阶段：`pending / running / completed / skipped / failed / interrupted`。
- Role 执行：`starting / running / finalizing / completed / failed / timed_out / cancelled / interrupted`。
- `domain_status`：仅从已交付且经本地检查的 result 转录 `completed / partial / exhausted / needs_input / failed`；未交付时为 null。不得因 SDK completed 自行生成领域成功。
- `finalization`：清场与交付检查分别记录 `pending / running / completed / failed / skipped`。
- 正式 collect 是否验账通过、是否 KEEP/REJECT，由控制面的记录单独显示，不写成 Role 自证的 accepted。

执行 completed 表示该次运行和收尾正常结束，可能交付 needs_input 或 exhausted。阶段 completed 表示该项工作结束，也不等于发现了正收益。界面必须结合领域结果解释。

## 7. 生命周期、并发和异常

1. **创建时机**：launcher 完成最基本的身份/路径校验后，在配置加载、MCP 连接和模型请求之前创建 state。所有阶段先 pending，execution_status=starting。配置或认证失败也能留下错误状态。
2. **输入无效**：不能解析可信工作区时，不按未知路径创建 state；沿用 spawn/进程错误展示“启动失败”。
3. **执行更新**：模型语义上报和支持脚本实际步骤共同调用通用存储；心跳由 launcher 每约 10 秒更新，不需要模型调用工具。
4. **单一写入实现**：RoleStateStore 在每次读改写时持有跨进程文件锁；核对 execution_id、revision/预期阶段后再更新。同进程异步锁不够，因为测试命令在其他进程。
5. **原子替换**：同目录唯一临时文件写完后 flush/fsync，再 replace；避免看板读到半份 JSON。事件记录若启用，也在锁内追加，并与 revision 关联；快照是看板主读取面。
6. **收尾**：模型返回后状态进入 finalizing；launcher 包围现有 cleanup、SDK 关闭、冻结输入/结果镜像/契约/独立审查全过程，逐项记录。只有这些步骤按对应业务路径结束才写执行终态。
7. **超时与取消**：launcher 在异常处理/finally 中记录真实原因，运行中的阶段标 interrupted；后续 pending 保持“未执行”，不得自动补 completed。
8. **强杀**：SIGKILL/断电时不能保证刷新。看板以心跳和进程/collect 事实显示“进度失联”或“执行已中断”，同时保留最后已报告阶段。仅心跳过期不能认定失败。编排层不回写 Role 的 state。
9. **读写失败**：缺文件显示“暂未上报”；坏 JSON 保留最近有效帧并提示；不支持的版本显示“进度协议暂不支持”。进度写入失败应显式告警并降级，不改变已有测量/结果验账结论，也不能拦截必要清场。
10. **恢复**：恢复展示可以直接读取快照；继续执行仍须核对 brief、源码、载体和业务证据，不能从 current_stage 直接跳过基线或验证。

阶段时间戳用于展示耗时；runtime heartbeat 表示执行壳存活，updated_at 表示业务进度变化，二者分开。长分析或编译没有新进度时，界面可同时显示“运行时在线；本阶段已持续 N 分钟”。

## 8. 看板如何消费以及如何扩展其他 Role

新增通用 `RoleProgressSnapshot`，至少包含 role、execution、workflow、stages、current_stage/current_step、iteration、message、心跳、领域结果和 finalization。

看板从当前已登记的槽位工作区读取 state；活动执行身份以 spawn/collect 记录为准，不依赖递归扫描所有 state 再按 mtime 猜“最新”。重试初始化前尚无匹配文件时显示“等待当前执行上报”，不能展示上次 completed 为当前结果。

```text
KERNEL · c0-r1 · attempt 2                  运行中
✓ 输入检查  ✓ 算子定位  ✓ 算子基线  ✓ 分析选型
▶ 算子优化  ○ 整网自测  ○ 交付

第 2 轮 · candidate-002 · 精度验证 12/20
已保留：candidate-001
运行时在线 · 当前步骤持续 38 秒
```

- 一级阶段展示已完成、进行中、未执行、跳过和失败；子步骤展示本轮动态活动。
- 界面不计算“七阶段完成四个=57% 总任务进度”；优化轮数未知、阶段耗时也不等。只有有实际分母的 cases 等使用百分比。
- 现有 trace 活动、Agent output 和证据卡继续保留，作为状态说明与诊断补充；不再用自然语言猜正式阶段。
- 首期可由 Role profile 注册固定阶段标题，看板按通用字段渲染；未知 workflow 仍可显示阶段 ID，不把 kernel 业务词写入通用解析器。
- serving/quant/hyperparam 后续提供自己的 workflow 和阶段列表，复用同一存储、工具、生命周期和 UI。注册新 Role 不应要求改一套 kernel 专用 monitor。
- 此“固化”只规范阶段目录和上报语义；若将来要求模型绝不能跳步，需要另立执行约束方案，不能声称仅有 state.json 就实现了强制工作流。

## 9. 建议实施顺序与验收

### 第一步：通用协议与 Kernel 最小闭环

- 新增独立于 tuner 控制态的通用进度模块、JSON Schema 和 RoleStateStore。
- 增加 Kernel 七阶段 profile；launcher 在开始时初始化，并维护心跳和终态。
- 为 kernel 显式注册、授权 `report_progress`，提示词规定阶段进入/退出时上报；初始化时由宿主注入实际存储绑定。
- 在 prepare/self_test/select/restore/pack/deliver 接入实际操作更新。CLI 子进程通过宿主绑定的执行身份使用同一存储，不能创建任意 Role 的进度。
- 对自行运行的工程脚本提供轻量进度适配入口，未适配的步骤如实保留 reported。

### 第二步：通用看板

- 在 monitor 中读取匹配当前 execution 的状态，构造通用 RoleProgressSnapshot。
- 在 monitor_render 中增加阶段条、内层步骤、信息来源和失联提示，兼容没有 state 的历史 run。
- 将 finalizing、领域结果和控制面正式验收分别显示。

### 第三步：扩展与演示

- 给通用 domains/sdk_entry 增加同样生命周期包装，其他 Role 只提供 workflow/profile 和语义上报点。
- 在隔离测试夹具中验证多角色各自维护进度及父子展示。
- 最后选择真实 Kernel 场景做全链验证，确认长编译、失败恢复与模型预算耗尽都能显示准确状态。

验收至少覆盖：模型启动前即有文件；基线与候选进度区分；精度失败不会继续本轮性能；候选失败恢复后可以继续；可选步骤明确跳过；模型输出结束但清场未完仍显示 finalizing；超时/取消有终态；强杀可被识别为失联；重试拒绝旧执行更新；多 Role/同名多次调用不串状态；读到半写/坏文件时界面不崩；进度不能改变 collect 或 KEEP 判定。
