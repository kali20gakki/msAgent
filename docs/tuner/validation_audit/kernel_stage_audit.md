# Kernel 阶段逐项审计｜从上一步验收完成到下一步接管

**结论先看这三件事。** Kernel 交了可读提案，启动器仍可能在身份回显、证据、独立审查处拒绝，完全没有写服务端文件。启动器把文件写完后，Tuner 还会重新验收，轮次不一致也能让这次交付失败，此时文件可能仍在服务目录。即使 Kernel 最终记为失败，只要有可用后继并满足切换条件，整次调优仍可继续。因此，看见“已转超参”或“正常结束”，都不能证明 Kernel 优化已生效。

**审计基准**　`tuner-orchestration`，提交 `2cc488f462bae4c010b969721ae85c184a453c5d`。以仓库中内置 Kernel 的受监管启动方式为主，标出兼容、重试、降级路径。下文的源码直接摘自该版本。实验部分使用已有事件、结果与回执记录，现场运行版本可能不同，本次没有重跑模型或重新操作服务器。

**起止边界**　上一阶段已验收，从选择 Kernel、移交资源开始，直到 Tuner 确定后继、落下阶段状态并准备移交。进入时会复用的预算与部署规则也列出。包括入口、启动器、SDK 调用边界、返回和异常、安装、验收、可选后置验证和所有阶段共用的停机条件。跳过 CC SDK 会话里 Agent 自己的规划、改代码、测试和内部状态校验。只在宿主读历史、取交付或重算用量时说明状态记录。后继超参和 FINAL_BENCH 内部执行不在范围内。

## 一分钟定位发生了什么

```text
上一阶段已验收
  ↓
A  选角色、核预算、交还服务 YIELD ── 无配额或窗口太短 → 跳过或收尾
  ↓
B  取上一阶段的模型和指标，组装或复用 Kernel 任务书
  ↓
D  准备派发 SPAWN，按 C 规则审任务书、审旧现场、确认卡、写交接文件
  ├─ 可复用的旧结果或安装完成 → 直接交给父进程验收
  ├─ 上次被拒 → 可能改名隔离原结果 → 续跑时可能找不到原引用
  └─ 拉起子进程，写 spawn.json
      ├─ 父进程 I01～I05 同时开始轮询、计量、等待、按条件清理
      └─ 子进程 E 入口加载任务书 → 执行锁和恢复 → 启动器再次按 C 校验
           ├─ 旧安装需恢复 → H
           ├─ 有合格的收尾检查点 → 跳过 SDK，重做收尾
           └─ 调用 CC SDK → 【Agent 会话内部略】 → 返回、抛错或被中断
                ↓
F  核输入未变 → 清理 → SDK 状态及交互数 → 取终态 → 写检查点和正式结果
   → 本地字段、身份、提案、证据检查 → 正向交付做独立审查
  ↓
G  有文件才安装 → 确认目标 → 全部节点预检和备份 → 逐机记录意图、替换、回读
   → 全部提交 installed，普通异常尝试逆序回滚
  ↓
H  启动器写交付回执、退出报告。若中途退出，父进程或下次启动可能先恢复
  ↓
I  父进程 COLLECT 判退出性质 → 清理 → 重新读结果 → 通用复验 → 安装复验
  ↓
J  复核用量和记账 → 收集结果。意外异常另有降级入口
  ↓
K  若启用，安排本次调用的精度或性能后置验证、清理
  ↓
L  按结果决定重试或 CONTROL → 补输入、阻塞、切后继、复测、收尾
  ↓
等待在途任务 → 更新阶段记录 → 下一阶段准备接管

M  从头到尾都可能介入的调度、环境、存储、人工停止和异常退出
```

上图是正常主线和主要旁路。失败不会依次走完余下步骤。比如 F12 拒绝就没到 G，G23 后 H06 写回执失败则文件可能已经全部写完。I 与子进程并行，K 按任务插入调度循环，H 的恢复入口也会被 D、E、I 提前调用。

### 如果只排查“为什么没有装上”

|最后一个可确认的现象|更可能停在哪一步|接下来要区分什么|
|---|---|---|
|连本次启动记录也没有|A～D|角色被跳过、让渡失败、组装或下发被拒、启动后登记失败均有可能。先看进程是否仍在。|
|有结果或提案，只有原始快照|E06、F01～F27、G01～G11|先看首次退出错误和 `contract_validated`。有无 `approve`、有无实际文件项、是否在构造安装任务时已失败。单凭没有回执不能定位。|
|只见 `not_required`|F11、G01、H06|业务状态可能不要求安装，或快照只改参数、环境。没有文件就不会发生源码替换。|
|见 `preparing`|G11～G23、H05|先查 `writing_nodes` 中哪些节点可能写过，再比 `nodes` 和实际文件。不能直接重复写。|
|见 `rolled_back`|G15～G25|原故障看 `error`。可能只做过准备，也可能已改后撤回。|
|见 `rollback_failed`|G24～G25、H01～H05|看 `rollback_errors`、备份及每台文件的当前摘要。可能混有新旧文件，自动恢复会受限。|
|见 `installed` 仍被判失败|H06～J07、M08|区分交付回执写失败、退出核对失败、重读时文件变化、用量拒收和产物登记失败。父进程拒收不自动撤销已提交安装。|
|父进程验收成功，收益却没体现|G07～G08、I14～I17、J09～J10、K|查有无降级收集、回执时间、目标解释器和节点、是否重启加载、是否进行了同条件实测。不能凭文件存在断定运行中进程用了它。|

这里的“安装”是用服务解释器找到默认 `vllm_ascend` 包，替换其中**已经存在的 Python 文件**。没有重装 wheel、编译新算子包或强制刷新所有运行中 Python 进程的步骤。磁盘上的文件、Tuner 接受交付、后续服务实际加载是三件需要分开取证的事。

### 哪些错误会结束整次调优

|范围|触发方式与关键例子|结果|
|---|---|---|
|一次即可要求人工介入|D04、D05、D09 的异常恢复，E03 形成无效状态后被 I08 认定，I04、I10 或 K 的清理无法确认|普通任务若返回失败且带非空 `human_required`，调度器可直接记 `blocked`。注意 I09 的豁免和 K 的专门处理。|
|一次即可走阶段阻塞|A11～A13 让渡失败、D10～D11 卡忙、L05 缺输入，或 M11～M14 的现场和状态问题|按优先级决定。可能先被时间条件接管，也可能进入 `BLOCKED_ENV`、`BLOCKED_KERNEL_NEEDS_INPUT` 等状态。|
|异常离开协调器|A03～A07、B11、M16|预算专用异常、其他未捕获异常分别可能得到 `budget_insufficient`、`crashed`。同样的异常在任务执行器内可能只记一条失败。|
|相同死因重复|I08～I09|达到归档比对条件即可要求人工处理。该规则独立于同类任务失败三次的判断。|
|失败累计|M09～M10|同阶段、同顶层轮号、同动作类型有 3 条计入的失败才触发这一条。排除项见 M10，不能将全程的错误行相加。|
|等待变成退出|M03、M14～M15|队列积压、重复非法迁移、空闲分支累计 3 次无进展或用完调度次数都可能结束本次执行。默认调度上限 1000 次。|
|人为或外部中断|M17～M18|暂停、信号、强杀或重启。强杀可能没有任何正常收尾事件。|
|可继续但丢失成果|F、G、I、J 后进入 L|一次拒收可重试，普通尝试耗尽仍可转下一角色。也可能走完正常收尾，但后继用的是未优化的插件。|
|按预算正常结束|A08、L07～L10|未达到下一步时间门槛可直接收尾。与程序崩溃、交付格式错误分开统计。|

**四种计数不要混用。** M07 是一次调度任务内对特定临时故障默认最多执行 2 次。L03 是 Kernel 通常共 2 次启动机会，人工停止另算。M09 统计符合条件的任务失败记录。M15 统计空闲无进展和调度总次数。另有 SDK 交互数 `num_turns`、业务优化轮数 `completed_rounds`、Tuner 顶层轮号 `round_no`，三者都不能互相代填。

### 一次交付留下哪些证据

|文件或记录|谁使用、说明什么|单独不能证明什么|
|---|---|---|
|`kernel_brief.json`、`handoff_brief.json`|前者是组装或复用的任务书，后者用于正式交接。检查身份、授权、预算和当前调用。|不保证已经启动，补进时钟后两份内容可能有差异。|
|`spawn.json`|父进程登记 PID、尝试号、回收标记、日志与结果位置。|进程是否成功结束。|
|`states/`、`kernel_result.json`、提案 JSON|宿主从已提交状态取结果，提案列出参数、环境和文件。|可读不保证合格，合格也可能没有源码变更。|
|`evidence/workflow/runtime-baseline.json`|每个服务节点上安装前的包根目录、原始摘要及任务书关联。|没有说明写入过候选。|
|`evidence/workflow/launcher-finalization.json`|冻结 SDK 返回、终态、结果和交互数，用于只重做收尾。|原始引用已被改名时仍可能无法恢复。|
|`evidence/workflow/runtime-install.json`|准备、写入意图、节点回读、提交、回滚情况。|需要关联当次摘要、时间和实机文件，不能单凭后来出现的文件倒推历史。|
|`evidence/workflow/launcher-delivery.json`|启动器接受状态及是否需要安装。旧式 `evidence/invocation_receipt.json` 另有兼容和恢复用途。|父进程是否按正常路径验收、有没有通过用量检查。|
|`kernel_exit.json`|进程退出、尝试标识、死因、信号、最后轮号和可能保留的真实退出码。|成功退出不能代替安装证明。|
|`domain.collect`、阶段事件、用量账、可选测量记录|确认是否降级、是否接受、是否重试、何时切出、是否做了可比复测。|真正加载还要结合启动时使用的节点、容器、解释器与模块路径。|

路径按标准工作区写法展示，具体结果、证据目录由本次任务书决定。文中“对象摘要”指对 JSON 对象按规定序列化后计算的 SHA‑256，输入排版可被消除。“文件摘要”针对原始字节，换行差异也算变化。不同用途有不同序列化规定，不宜把两种摘要直接比较。

## 四次历史实验还原

以下编号带 # 的是各自实验中的事件序号，时间按已有记录的 UTC 表示。字母加数字为本文审计点。历史现场的报错只用来说明当时确认的现象，正文每点配的是本次基准版本源码。

### GLM‑4.5‑Air｜一项回显不同，六个文件没有进入安装

实验 `/data1/msagent-glm-1217/workspaces/air/runs/20261221/tuner-glm-4.5-air-cf4b4560-ef7`。

|核对项|任务书给出的值|角色返回|启动器判断|
|---|---|---|---|
|本次任务书编号|brief-kernel-c0-r1|相同|通过|
|模型和框架|GLM-4.5-Air、vllm-ascend|相同|通过|
|框架版本|取 `identity.framework.versions.vllm_ascend`，值为 `unknown`|在 `identity_echo.framework_version` 填了 `0.30.0`，与主程序 `versions.vllm` 相同|**拒绝整个结果**|
|主机及卡|devserver-a7ec，按 0 到 7 排列|相同|通过|

```text
#1952  partial，提案可读数 1，涉及 6 个文件
  → F12 唯一错误 identity_echo differs from brief identity
  → contract_validated=false，不进入 F24 独立审查和 G 安装
#1954～#1957  重试时 D07 将原结果改名隔离
  → #1960  E06 恢复时仍按旧路径读，文件找不到
  → #1962～#1963  Kernel 记失败，L08 仍然切到超参
#2179  最终组合跳过 Kernel，#2189 整次实验正常结束
```

首次收尾记录中的任务书、结果摘要与对应的任务书、隔离文件相符。能确认首次启动器在安装前拒绝，第二次也没能重审。这次有两处独立问题。第一处把未知的插件版本当成必须逐字回填的值。第二处重试改动了恢复所依赖的文件名。即使第二次解决路径，原版本差异仍需处理。现场另带用量声明，首次错误尚未进入用量验收。

### Qwen3‑Next‑80B｜声明格式合法，父进程没有对应授权

实验 `/data1/msagent-orch-qwen3next/exp-qwen3next-1217/msagent/tuner-qwen3-next-80b-a3b-instruct-20261217151701`。交付声明为 `completed`、结果版本 1.4、提案有 5 项文件变更。历史记录中这组值最能说明 F18 和 J01 的区别。

```json
{
  "allocation_id": "kernel-c0-r1",
  "assigned_rounds": null,
  "completed_rounds": 5,
  "quota_status": "finished",
  "shortfall_reason": "candidates_exhausted",
  "state_ref": "states/"
}
```

```text
F18  六个键齐全，声明无固定轮数，已完成 5 轮，因候选耗尽停止
  → 结构本身可以通过，但声明不能自行给这次调用分配轮数
J01  任务书没有对应轮次授权，Tuner 没有冻结计划
  → #528、#534 两次 contract_violation
  → round budget verification failed: round usage without a frozen plan
  → spawn_attempts=2，round_outcome=failed
  → #536 转超参，#932 超参完成，#945 最终评测转收尾
```

当时只找到原始快照，缺少对应安装回执。能确认两次父进程拒收，不能认定五个文件已加载，也不能据此断定安装器一定运行过。更早的 `domain_contract` 报错缺少能定位具体字段的原始证据。另有套接字路径过深、缺少服务解释器的工具记录，不能把它们直接串成同一次安装的因果链。按当前分支正常收集路径，有文件的正向交付会先经 I14～I17 复验安装，缺回执可能更早失败。

### ChatGLM3‑6B｜交付时间与现在看到的安装记录不一致

实验 `/data1/msagent-orch-50-146/exp-msagent-1218/runs/chatglm3-6b-full-1219`。#464 收到一份提案，#466 在 12 月 19 日 11:09:49 切到超参。结果版本 1.3，无 `round_usage`。退出报告有 `succeeded`、`exit_code=0`，同时保留 `observed_returncode=1`。H08 解释这种组合在当前代码下如何出现。

工具输出出现过 `model service node local missing serving_python`。现存安装回执标为 `installed`，覆盖 `linear_op.py`、`rotary_embedding.py`、`w8a8_dynamic.py`。其最后修改时间 12:20:04 比切阶段晚约 70 分钟。无法仅凭此确认切换当时已安装或已加载，也不能认定解释器字段是唯一原因。当前单机解释器选择见 G08，实际包查找见 G13。#630 缺少 AISBench 服务登记发生在最终复测，不计作 Kernel 中断。

### GLM4‑9B‑Chat r5｜默认包找不到，后续出现安装回执

实验 `/data1/msagent-orch-ascend8/exp-msagent-1218/runs/glm4-9b-chat-1219-r5`。#545 Kernel 收集完成，#547 在 12 月 19 日 15:20:06 切超参。曾记录 `default vllm_ascend import is unavailable`。G08 选定解释器后，G13 在目标机或容器查默认包。这里失败时要核实该解释器能看到的包，控制机能导入没有证明力。

现存回执在 15:44:16 写入，比切换晚约 24 分钟，覆盖 `utils.py`、`ops/linear.py`、`ops/triton/rope.py`。退出记录也有成功与原始返回码 1 并存。r5 结果带 `round_usage`，任务书没有对应 `round_budget`，历史收集却通过。此差异说明要按运行时版本解释，不宜把 J01 倒套回每台机器。更早的 r4 基线 `top_p` 冻结冲突出现在进入 Kernel 之前。K12 仅说明相似的负载核验如何影响可选后置验证。

## 审计口径与分段清单

按可独立解释的操作或判定分成 **212 个审计点**。其中 **160 个以校验或分支判断为主，52 个以执行、异常与恢复为主**。两类按主要作用互斥统计。一点可包含多个字段和多个条件，同一规则在不同阶段重复执行时会说明第二次的后果。这里没有把每个字段、每个异常或每次重复校验算成一个独立停机点。

|章节及范围|发生位置|校验与判断|执行与异常|合计|字段或步骤明细行|
|---|---|---:|---:|---:|---:|
|A01～A13|接手上一阶段，确定能否进入 Kernel|10|3|13|18|
|B01～B11|准备工作区、模型、指标和任务书|9|2|11|7|
|C01～C22|逐字段查部署和任务书|22|0|22|116|
|D01～D18|父进程派发、旧结果处置与进程登记|12|6|18|9|
|E01～E13|子进程入口与 SDK 调用前的恢复|8|5|13|17|
|F01～F27|SDK 返回后，能否把结果交给安装器|23|4|27|78|
|G01～G25|把优化写入 vLLM-Ascend，失败时如何撤销|16|9|25|36|
|H01～H08|恢复之前的安装，确认交付和退出|5|3|8|11|
|I01～I17|父进程轮询、清理、判定死因并复验安装|14|3|17|16|
|J01～J10|父进程核对轮数、保存收益与异常降级|7|3|10|0|
|K01～K17|可选的阶段后置验证与清理|12|5|17|0|
|L01～L13|决定重试、停下或把控制权交给下一阶段|11|2|13|0|
|M01～M18|任何一步都可能遇到的调度和系统故障|11|7|18|0|
|合计|宿主处理全程|160|52|212|308|

字段明细行只统计逐点表格内的条目，部分相关键合在一行。无表格的点直接在文字里解释条件。每节先给简表，再逐点配原始源码片段。影响栏按常见调用路径概括，条件、例外和先后顺序以该点正文为准。源码中的旧编号和注释沿用原文，本文编号只用于本次审计。片段保留原文件缩进，省略无关上下文，不是独立可运行的脚本。

## A　接手上一阶段，确定能否进入 Kernel

这一段由 Tuner 决定。预算可能在此前已经冻结，进入 Kernel 时会沿用或复核。让渡服务是为了把设备交给 Kernel。先确认是否选中了这个角色，再区分预算跳过、服务停不掉和调度停滞。

|编号|检查或动作|主要影响|
|---|---|---|
|A01|上一阶段结束后选中的是谁|按条件跳过、重试、继续或改走其他路径|
|A02|本次 Kernel 认哪些启动和验收能力|按条件跳过、重试、继续或改走其他路径|
|A03|究竟有没有轮次计划|异常若穿过协调器，可直接结束整次运行|
|A04|计划被改过或新旧账不一致|异常若穿过协调器，可直接结束整次运行|
|A05|分配输入合法性|异常若穿过协调器，可直接结束整次运行|
|A06|分配为零与剩余时间不够|按条件跳过、重试、继续或改走其他路径|
|A07|冻结计划落盘、丢账后重建|异常若穿过协调器，可直接结束整次运行|
|A08|当前还能启动吗|按条件跳过、重试、继续或改走其他路径|
|A09|初始化本轮状态和尝试号|暂不推进，持续等待可能停滞或耗尽调度次数|
|A10|从历史取前一阶段的结果和证据|按条件跳过、重试、继续或改走其他路径|
|A11|交还上一阶段的服务|命中阻塞条件可暂停整次运行|
|A12|AISBench 服务是否真的归本次任务且已释放|命中阻塞条件可暂停整次运行|
|A13|自家服务的成功标记和状态机判断|暂不推进，持续等待可能停滞或耗尽调度次数|

### A01　上一阶段结束后选中的是谁

**校验与判断**　按条件跳过、重试、继续或改走其他路径。

基线验收通过后取第一个可用角色。若上一阶段是量化等角色，正常可推进结果会转下一个角色，量化缺输入且有后继时也允许继续。先按跳过名单、冻结分配筛选，再按当前周期的访问历史向后找。没有可用角色时可能直接收尾或复测，根本没有 Kernel 进程。

**本点源码**　`src/tuner/phases/predicates.py` 第 582～586 行

```python
    if all(gates.values()):
        if is_final:
            return _decision(CLOSE, ExitReason.FINAL_BENCH_READY, gates, inputs)
        target = inputs.get("domain_next_phase", DOMAIN_KERNEL)
        return _decision(target or CLOSE, ExitReason.BASELINE_READY, gates, inputs)
```

**本点源码**　`src/tuner/phases/predicates.py` 第 590～595 行

```python
    artifact_gates = {"BL-2": gates["BL-2"], "BL-3": gates["BL-3"], "BL-4": gates["BL-4"]}
    if all(artifact_gates.values()) and inputs.get(f"{prefix}_present"):
        if is_final:
            return _decision(CLOSE, ExitReason.FINAL_BENCH_READY, gates, inputs)
        target = inputs.get("domain_next_phase", DOMAIN_KERNEL)
        return _decision(target or CLOSE, ExitReason.BASELINE_READY, gates, inputs)
```

**本点源码**　`src/tuner/phases/domain_machine.py` 第 506～517 行

```python
    if slot == "quant":
        next_phase = inputs.get("next_domain_phase")
        if isinstance(next_phase, str) and next_phase:
            return pm.Decision(
                target=next_phase,
                reason=pm.ExitReason.SWITCH_DOMAIN,
                gate_results={"KA-1": True},
                predicate_inputs=inputs,
                detail=detail_text
                + "——量化域缺料未交出权重：按 D2-A 回落原始 FP 模型继续下一域"
                "（终报「量化底座」段会点名未启用）",
            )
```

**本点源码**　`src/tuner/phases/domain_machine.py` 第 659～672 行

```python
    next_phase = inputs.get("next_domain_phase")
    if (
        outcome in CHAIN_ADVANCING_OUTCOMES
        and isinstance(next_phase, str)
        and next_phase
    ):
        return pm.Decision(
            target=next_phase,
            reason=pm.ExitReason.SWITCH_DOMAIN,
            gate_results=gates,
            predicate_inputs=inputs,
            detail=f"域轮终局（{outcome}）＋链内未访域——链序前向推进"
            "（脊柱自判：五裁①）",
        )
```

**本点源码**　`src/tuner/coordinator.py` 第 779～784 行

```python
        registry = dreg.builtin_registry(skip=self._skip_domains())
        plan = self._round_plan()
        if plan is not None:
            registry = dreg.DomainRegistry({s: e for s, e in registry.entries.items()
                                           if s in plan["allocations"] and not plan["allocations"][s].get("skipped", False)})
        return registry, []
```

**本点源码**　`src/tuner/coordinator.py` 第 884～895 行

```python
        if registry is None or not registry.is_active:
            return None
        chain = registry.slots_in_order()
        if not chain:
            return None
        # 只有显式 reloop 开启新周期；普通换域进入 kernel 仍是同一周期。
        visited = self._domain_visited_slots()
        start = 0 if current_slot is None or current_slot not in chain else chain.index(current_slot) + 1
        for slot in chain[start:]:
            if slot not in visited:
                return pm.domain_phase_name(slot)
        return None
```

**本点源码**　`src/tuner/coordinator.py` 第 899～906 行

```python
        visited: set[str] = set()
        for entry in reversed(self.machine.state.history):
            slot = pm.domain_slot_of(str(entry.get("to") or ""))
            if slot:
                visited.add(slot)
            if entry.get("reason") == pm.ExitReason.RELOOP_SELF:
                break
        return visited
```

### A02　本次 Kernel 认哪些启动和验收能力

**校验与判断**　按条件跳过、重试、继续或改走其他路径。

内置注册同时给出启动模块、配置来源、结果复验器、轮数单位和用量重算器。角色已被过滤、无注册或当前尝试已有成功派发记录就不再派。已进入阶段但找不到有效注册时可能一直没有任务，触发停滞。

**本点源码**　`src/tuner/domains/registry.py` 第 148～166 行

```python
    pm.KERNEL_SLOT_KEY: {
        "entry": "kernel-agent",
        "result_validator": "domain_agents.kernel.runtime_install:validate_delivery",
        "sdk_config_package": "domain_agents.kernel",
        "sdk_role": "kernel",
        "sdk_config_env": "TUNER_KERNEL_AGENT_CONFIG",
        "round_protocol": "round_budget/v1",
        "round_unit": "kernel_operator_e2e/v1",
        "round_validator": "domain_agents.kernel.round_budget:verify_usage",
        "invocation": (
            PYTHON_PLACEHOLDER,
            "-m",
            "domain_agents.kernel.kernel_agent_entry",
            "--brief",
            BRIEF_PLACEHOLDER,
            "--run-root",
            RUN_ROOT_PLACEHOLDER,
        ),
    },
```

**本点源码**　`src/tuner/phases/handlers.py` 第 607～616 行

```python
    inputs = context.inputs
    attempt = int(inputs.get("spawn_attempts") or 1)
    if context.done_with("domain.spawn", {"spawn_attempt": attempt}):
        return []
    # 网关瞬时抖动退避（B24）：上一次 collect 判定为共享网关自愈窗口内的
    # 瞬时信号时，新发车按递增退避等够时间——真错误（非此 error_class）
    # 不受影响，仍原速进入下面的发车/熔断
    backoff_s = context.gateway_backoff_remaining_s("domain.collect")
    if backoff_s > 0:
        return []
```

**本点源码**　`src/tuner/phases/handlers.py` 第 619～630 行

```python
    slot = str(inputs.get("slot") or "")
    registry = dreg.builtin_registry(skip=context.store_skip_domains())
    from tuner.round_budget import read_plan
    frozen_plan = read_plan(context.store.run_dir)
    if frozen_plan is not None:
        registry = dreg.DomainRegistry({s: e for s, e in registry.entries.items()
                                       if s in frozen_plan["allocations"] and not frozen_plan["allocations"][s].get("skipped", False)})
    if registry is None or not registry.is_active:
        return []  # 老 run（键缺席）或登记表空（全跳过）＝域相位不存在
    entry = registry.entry_for(slot) if slot else None
    if entry is None:
        return []
```

### A03　究竟有没有轮次计划

**校验与判断**　异常若穿过协调器，可直接结束整次运行。

恢复有计划却没有原始有效配置、旧轮数选项和新选项混用、Kernel 老轮数上限和新计划冲突，均可能在规划任务之前抛错。未明确配置轮数且没有旧计划时有直接返回空计划的路径。不能凭默认值推断已分配。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`resolved`|预检得到的有效配置|已有计划却读不到原始配置会抛错。首次冻结还须等 baseline/baseline.json 就绪。|
|`value_source.round_budget`|轮数配置来源|无 CLI 总轮数、无旧计划且来源表标为非 file 时可不建计划。不能仅凭缺计划文件判断异常。|
|`--max-rounds`|旧轮数开关|与 round_budget、--total-rounds 冲突。配置了 round_budget 时 kernel.max_rounds 也不能有值。|
|`round_budget.total_rounds`|全局业务轮数|可空，否则正整数。CLI --total-rounds 覆盖此项。布尔值、浮点数、0 和负数均拒绝。|

**本点源码**　`src/tuner/coordinator.py` 第 789～798 行

```python
        existing = read_plan(self.run_dir)
        resolved = self._load_resolved()
        if not resolved:
            if existing is not None:
                raise ValueError("frozen round plan requires the original resolved configuration")
            return existing
        raw = resolved.get("round_budget")
        if self.params.get("max_rounds") is not None and raw is not None:
            raise ValueError("--max-rounds conflicts with round_budget")
        total = self.params.get("total_rounds")
```

**本点源码**　`src/tuner/coordinator.py` 第 803～826 行

```python
        if (
            total is None
            and existing is None
            and isinstance(resolved.get("value_source"), dict)
            and (resolved.get("value_source") or {}).get("round_budget") != "file"
        ):
            return None
        if total is not None:
            if self.params.get("max_rounds") is not None:
                raise ValueError("--total-rounds conflicts with --max-rounds")
            raw = {**(raw or {}), "total_rounds": total}
        if existing and existing.get("version") == 1:
            return ensure_plan(self.run_dir, raw or {}, builtin_registry(skip=self._skip_domains()))
        clock = dict(resolved.get("time_budget") or {})
        if self.params.get("budget_minutes") is not None:
            clock["total_minutes"] = self.params["budget_minutes"]
        # resolved.json precedes model loading: validate now, freeze after baseline.
        from domain_agents.common.budget import options
        options(raw or {})
        options(clock, time=True)
        if raw is not None and (resolved.get("kernel") or {}).get("max_rounds") is not None:
            raise ValueError("round_budget conflicts with kernel.max_rounds")
        if existing is None and not (self.run_dir / "baseline/baseline.json").is_file():
            return None
```

### A04　计划被改过或新旧账不一致

**校验与判断**　异常若穿过协调器，可直接结束整次运行。

旧文件迁移前比较解析后的内容。新旧都在且不等、计划摘要不符、旧版分配规则或第二版配置和注册能力变化，都会中断恢复。这里在协调器内读计划时异常可能直接终止实验。同一读取若发生在任务内，先按任务失败处理。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`state/budget-plan.json`|冻结计划|旧 round-plan.json 与新文件同时存在且解码后不同则拒绝迁移。round-usage.json 和 budget-usage.json 同理。损坏 JSON 也会中断读取。|
|`sha256`|计划完整性摘要|删除计划自身的 sha256 键，重新对排序紧凑 JSON 计算摘要。缺失或不等报 round plan checksum mismatch。|
|`version / config`|协议代际与冻结参数|V1 比 total_rounds、weights、exact_rounds。V2 比规范化后的 rounds 和 time 整体，恢复时改配置报 changed after plan freeze。|
|`allocations.<role>.unit`|本域一轮如何计数|已冻结域必须仍有注册项。有验证器时，注册协议 round_budget/v1、计数单位和核验方式必须与冻结值相符。|
|`allocations.<role>.validator`|重算已用轮数的规则|路径或能力变化拒绝恢复。V2 无验证器的域有独立的未验证分支，见 J01～J07。|
|`allocations.<role>.skipped`|本域是否跳过|被跳过或无验证器时 V2 不生成正式轮次授权。旧版计划查不到对应分配则报 no frozen round allocation。|

**本点源码**　`src/tuner/round_budget.py` 第 27～41 行

```python
def read_plan(run_dir):
    path = Path(run_dir) / PLAN
    for old_name, new_name in (("state/round-plan.json", PLAN), ("state/round-usage.json", USAGE)):
        old, new = Path(run_dir) / old_name, Path(run_dir) / new_name
        if old.exists():
            if new.exists() and json.loads(old.read_text(encoding="utf-8")) != json.loads(new.read_text(encoding="utf-8")):
                raise ValueError("conflicting old and new budget state")
            old.replace(new)
    if not path.exists():
        return None
    plan = json.loads(path.read_text(encoding="utf-8"))
    signed = {k: v for k, v in plan.items() if k != "sha256"}
    if plan.get("sha256") != digest(signed):
        raise ValueError("round plan checksum mismatch")
    return plan
```

**本点源码**　`src/tuner/round_budget.py` 第 44～64 行

```python
def ensure_plan(run_dir, raw, registry):
    existing = read_plan(run_dir)
    if existing is None or existing.get("version") == 2:
        from tuner.budget import ensure_plan as unified_plan
        return unified_plan(run_dir, raw, None, registry)
    if existing is not None:
        # Version 1 used a default total of ten and four roles. Keep its signed
        # configuration, even though new tasks have different defaults/semantics.
        original = existing["config"]
        requested = {"total_rounds": raw.get("total_rounds", 10),
                     "weights": raw.get("weights", {}), "exact_rounds": raw.get("exact_rounds", {})}
        if original != requested:
            raise ValueError("round_budget changed after plan freeze")
        # New registry entries never change a frozen allocation; lost capabilities fail closed.
        for slot, allocation in existing["allocations"].items():
            e = registry.entry_for(slot)
            if not e or (e.round_protocol, e.round_unit, e.round_validator) != (PROTOCOL, allocation["unit"], allocation["validator"]):
                raise ValueError(f"{slot}: frozen round capability unavailable")
        if not (Path(run_dir) / USAGE).exists():
            rebuild_usage(run_dir)
        return existing
```

**本点源码**　`src/tuner/budget.py` 第 44～59 行

```python
    cfg = {"rounds": options(rounds or {}), "time": options(clock or {}, time=True)}
    existing = read_plan(root)
    if existing:
        if existing.get("version") != 2:
            return existing
        if existing["config"] != cfg:
            raise ValueError("budget configuration changed after plan freeze")
        for role, allocation in existing["allocations"].items():
            entry = registry.entry_for(role)
            if role not in registry.slots_in_order() or entry is None or allocation["validator"] and (
                    entry.round_protocol, entry.round_unit, entry.round_validator) != (
                    PROTOCOL, allocation["unit"], allocation["validator"]):
                raise ValueError(f"{role}: frozen budget capability unavailable")
        if not (root / USAGE).exists():
            rebuild(root)
        return existing
```

### A05　分配输入合法性

**校验与判断**　异常若穿过协调器，可直接结束整次运行。

轮数、时间、权重和固定份额分别检查。配置有误会在冻结计划前被拒绝，Kernel 即使排在最后也可能受其他角色的错误配置牵连。尤其注意固定时长加预留超出总量时，配置检查抛的是普通 ValueError，虽然消息包含 budget_insufficient，只有专门的 BudgetInsufficient 异常才会按预算不足结案。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`time_budget.total_minutes`|全局分钟数|可空，否则有限正数。CLI budget_minutes 可覆盖。轮数与时间配置各只接受自己的 total、exact 和 weights 三个键。|
|`round_budget.exact_rounds.<role>`|固定给该域的轮数|非负整数，总和不能超过已设总轮数。role 仅 quant、kernel、hyperparam，显式配置的角色须可用且未跳过。|
|`time_budget.exact_minutes.<role>`|该域固定分钟数|有限非负数。设总时长时，固定分钟总数加 30 分钟预留不能超过总时长。运行时还要扣掉实际已用时间。|
|`round_budget.weights.<role>`|分剩余轮数的权重|有限非负数，有权重必须设总轮数。同一域不可既给权重又给固定轮数。默认 quant、kernel、hyperparam 比例为 2∶1∶1。|
|`time_budget.weights.<role>`|分剩余秒数的权重|规则同上，依赖总分钟数。默认各域等权。扣除固定分配后还有余额且有未固定域，却没有正权重接收者，会分配失败。|
|`explicit_zero`|显式跳过该域|任一种固定值或权重为 0，同时又有正分配会报冲突。轮数分配取整后为 0 且固定时间为正也拒绝。|

**本点源码**　`src/domain_agents/common/budget.py` 第 15～49 行

```python
def number(value, name, *, minimum=0):
    if type(value) not in (int, float) or not math.isfinite(value) or value < minimum:
        raise ValueError(f"{name} must be a finite number >= {minimum}")
    return value


def options(raw, *, time=False):
    total, exact = ("total_minutes", "exact_minutes") if time else ("total_rounds", "exact_rounds")
    if not isinstance(raw, dict) or raw.keys() - {total, exact, "weights"}:
        raise ValueError(f"budget accepts only {total}, {exact}, weights")
    value = raw.get(total)
    if value is not None:
        number(value, total, minimum=0)
        if value <= 0 or not time and type(value) is not int:
            raise ValueError(f"{total} must be positive" + (" integer" if not time else ""))
    result = {total: value}
    for key in ("weights", exact):
        values = raw.get(key, {})
        if not isinstance(values, dict) or values.keys() - set(ORDER):
            raise ValueError(f"{key}: supported roles are kernel, quant, hyperparam; serving is excluded")
        for role, item in values.items():
            number(item, f"{key}.{role}")
            if key == exact and not time and type(item) is not int:
                raise ValueError(f"{key}.{role} must be an integer")
        result[key] = dict(values)
    if result["weights"].keys() & result[exact].keys():
        raise ValueError("a role cannot have both explicit weight and fixed allocation")
    if value is None and result["weights"]:
        raise ValueError(f"weights require {total}")
    fixed = sum(result[exact].values())
    if value is not None and fixed > value:
        raise ValueError(f"{exact} sum exceeds {total}")
    if time and value is not None and fixed * 60 + MEASUREMENT_RESERVE_S + CLOSING_RESERVE_S > value * 60:
        raise ValueError("budget_insufficient: fixed role times plus 20-minute measurement and 10-minute closing exceed total")
    return result
```

**本点源码**　`src/tuner/budget.py` 第 60～71 行

```python
    roles = registry.slots_in_order()
    explicit = set().union(*(set(c[k]) for c in cfg.values() for k in c if k in {"weights", "exact_rounds", "exact_minutes"}))
    if explicit - set(roles):
        raise ValueError(f"explicit allocation for unavailable/skipped role: {sorted(explicit - set(roles))}")
    # A zero explicit allocation skips the role in both dimensions.
    explicit_zero = {s for s, n in cfg["rounds"]["exact_rounds"].items() if n == 0}
    explicit_zero |= {s for s, n in cfg["time"]["exact_minutes"].items() if n == 0}
    explicit_zero |= {s for c in cfg.values() for s, n in c["weights"].items() if n == 0}
    for s in explicit_zero:
        other = cfg["time"]["exact_minutes"].get(s, 0) or cfg["rounds"]["exact_rounds"].get(s, 0)
        if other or cfg["rounds"]["weights"].get(s, 0) or cfg["time"]["weights"].get(s, 0):
            raise ValueError(f"{s}: conflicting zero and positive allocations")
```

### A06　分配为零与剩余时间不够

**校验与判断**　按条件跳过、重试、继续或改走其他路径。

显式为零、整数分配后为零或实际可分秒数为零都能跳过 Kernel。正固定时间与零轮数冲突是配置错误。剩余时间为负或时间分配失败则是单独的 budget_insufficient 退出路径。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`pool`|此刻还能分给域的整秒数|总分钟数换算成秒后，扣掉已用秒数和 1800 秒预留，再取整数部分。为负，或剩余秒数无法满足固定时间等分配条件时会以预算不足（BudgetInsufficient）退出。例如总共 60 分钟，已用 25 分钟，只能再分 5 分钟。|

**本点源码**　`src/tuner/budget.py` 第 77～94 行

```python
    counts = distribute(without_zero(rounds or {}, "exact_rounds"), active, order=roles)
    # Integer rounding can also assign zero business rounds; no role invocation.
    zero_rounds = {s for s, n in counts.items() if n == 0}
    if any(cfg["time"]["exact_minutes"].get(s, 0) > 0 for s in zero_rounds):
        raise ValueError("positive fixed time conflicts with zero allocated business rounds")
    active = tuple(s for s in active if s not in zero_rounds)
    total = cfg["time"]["total_minutes"]
    started = started_epoch if started_epoch is not None else _started(root)
    elapsed = max(0, now - started)
    pool = int(total * 60 - elapsed - MEASUREMENT_RESERVE_S - CLOSING_RESERVE_S) if total is not None else None
    if pool is not None and pool < 0:
        raise BudgetInsufficient(f"budget_insufficient: total={total * 60}s elapsed={elapsed:.0f}s measurement=1200s closing=600s available={pool}s")
    explicit_zero |= zero_rounds
    clock_raw = without_zero(clock or {}, "exact_minutes")
    try:
        durations = distribute(clock_raw, active, time=True, pool=pool, order=roles)
    except ValueError as exc:
        raise BudgetInsufficient(str(exc)) from exc
```

**本点源码**　`src/tuner/budget.py` 第 97～106 行

```python
    for role in roles:
        entry = registry.entry_for(role)
        supported = bool(entry.round_protocol == PROTOCOL and entry.round_validator and entry.round_unit)
        allocations[role] = {
            "allocation_id": f"{plan_id}:{role}", "assigned_rounds": counts.get(role, 0),
            "max_s": durations.get(role, 0), "unit": entry.round_unit if supported else f"{role}/unverified",
            "validator": entry.round_validator if supported else None,
            "semantics": "cap", "attempt_limit": None,
            "skipped": role in explicit_zero or counts.get(role) == 0 or durations.get(role) == 0,
        }
```

**本点源码**　`src/domain_agents/common/budget.py` 第 52～79 行

```python
def distribute(raw, roles, *, time=False, pool=None, order=ORDER):
    """Largest remainders in stable chain order; fixed values are never shrunk."""
    cfg = options(raw, time=time)
    total, exact = ("total_minutes", "exact_minutes") if time else ("total_rounds", "exact_rounds")
    roles = tuple(s for s in order if s in roles)
    explicit = cfg["weights"].keys() | cfg[exact].keys()
    if explicit - set(roles):
        raise ValueError(f"explicit allocation for unavailable/skipped role: {sorted(explicit - set(roles))}")
    scale = 60 if time else 1
    counts = {s: int(Decimal(str(n)) * scale) for s, n in cfg[exact].items()}
    if cfg[total] is None:
        return {s: counts.get(s) for s in roles}
    amount = int(Decimal(str(cfg[total])) * scale) if pool is None else int(pool)
    left = amount - sum(counts.values())
    if left < 0:
        raise ValueError(f"budget_insufficient: available={amount}s, fixed={sum(counts.values())}s, shortfall={-left}s"
                         if time else "exact_rounds sum exceeds total_rounds")
    weights = (TIME_WEIGHTS if time else ROUND_WEIGHTS) | cfg["weights"]
    eligible = [s for s in roles if s not in counts and weights[s] > 0]
    if left and not eligible and any(s not in counts for s in roles):
        raise ValueError("remaining budget has no role with a positive weight")
    if eligible:
        denominator = sum(Decimal(str(weights[s])) for s in eligible)
        shares = {s: Decimal(left) * Decimal(str(weights[s])) / denominator for s in eligible}
        counts.update({s: int(n) for s, n in shares.items()})
        for s in sorted(eligible, key=lambda s: (-(shares[s] - int(shares[s])), roles.index(s)))[:left - sum(int(n) for n in shares.values())]:
            counts[s] += 1
    return {s: counts.get(s, 0) for s in roles}
```

### A07　冻结计划落盘、丢账后重建

**执行与异常**　异常若穿过协调器，可直接结束整次运行。

写计划和重建用量是两次操作。后者扫描已有交接文件。同一配额重复绑定会抛错，计量证据不可读等被捕获的错误先写入 verification_error。中途断电、权限或存储异常可能留下计划在而用量账不在的状态。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`budget-usage.json.plan_id`|用量归属的计划|必须等于计划 plan_id，记录用量的域必须在 allocations 中。缺用量账可重建，重建发现同一 allocation_id 绑定多次调用则抛错。|

**本点源码**　`src/tuner/budget.py` 第 115～118 行

```python
    plan["sha256"] = digest(plan)
    atomic_write_json(root / PLAN, plan)
    rebuild(root)
    return plan
```

**本点源码**　`src/tuner/budget.py` 第 197～229 行

```python
    if path.exists():
        return
    domains = {}
    for role, allocation in plan["allocations"].items():
        domains[role] = {"completed_rounds": None, "verified": False, "status": "skipped" if allocation["skipped"] else "pending"}
        folders = [Path(root) / "domains" / role, Path(root) / "kernel"] if role == "kernel" else [Path(root) / "domains" / role]
        seen = False
        for folder in folders:
            for brief_path in folder.glob("*/handoff_brief.json"):
                brief = _read(brief_path)
                budget = brief.get("process", {}).get("budget_control")
                if not budget or budget["allocation_id"] != allocation["allocation_id"]:
                    continue
                if seen:
                    raise ValueError(f"{role}: one allocation cannot belong to multiple invocations")
                seen = True
                domains[role].update(started_epoch=budget["started_epoch"], deadline_epoch=budget["deadline_epoch"], status="running")
                result = Path(root) / brief["process"]["result_path"]
                spawn = _read(brief_path.parent / "spawn.json") if (brief_path.parent / "spawn.json").exists() else {}
                from tuner.executors.domain import _pid_alive
                alive = bool(spawn.get("pid") and _pid_alive(spawn["pid"]))
                if result.exists() and not alive:
                    domains[role].update(ended_epoch=result.stat().st_mtime, status="finished")
                if allocation["validator"]:
                    module, name = allocation["validator"].split(":")
                    try:
                        claimed = _read(result).get("round_usage") if result.exists() and not alive else None
                        usage = getattr(importlib.import_module(module), name)(brief, Path(root), claimed)
                    except (ValueError, OSError, KeyError) as exc:
                        domains[role]["verification_error"] = str(exc)
                    else:
                        domains[role].update(usage, verified=True)
    atomic_write_json(path, {"version": 2, "plan_id": plan["plan_id"], "domains": domains})
```

### A08　当前还能启动吗

**校验与判断**　按条件跳过、重试、继续或改走其他路径。

可支配秒数为剩余时间减去复测 1200 秒和收尾 600 秒。无时限或缺最小窗口时放行。通常按注册的 3600 秒，第二版计划用 1 秒。刚好等于门槛可过。已经启动或有可复用结果时先进入验收，不因这次重算撤销它。

**本点源码**　`src/tuner/phases/domain_machine.py` 第 232～237 行

```python
CLOSING_RESERVE_SEC = 600
MEASUREMENT_ROUND_SEC = 1200

# 进程纪律：验账拒/无卷退出/租约到期重试一次（契约 §2 failed 路「进程纪律
# 内重试一次」）——初发＋一次重试
MAX_DOMAIN_SPAWN_ATTEMPTS = 2
```

**本点源码**　`src/tuner/phases/domain_machine.py` 第 278～280 行

```python
    if remaining_disposable_s is None or min_run_window_s is None:
        return True
    return float(remaining_disposable_s) >= float(min_run_window_s)
```

**本点源码**　`src/tuner/phases/domain_machine.py` 第 394～407 行

```python
    if state == DOMAIN_SPAWN:
        spawn_outcome = inputs.get("spawn_outcome")
        if spawn_outcome in ("launched", "already_finished"):
            return _decision(DOMAIN_COLLECT, DomainReason.SPAWNED, inputs)
        # 发车闸（预算门复核——派发前后各核一次，闸面同源）
        if not dispatch_gate_open(
            inputs.get("dispatch_available_s", inputs.get("remaining_budget_s")), inputs.get("min_run_window_s")
        ):
            return _decision(
                DOMAIN_CONTROL,
                DomainReason.BUDGET_GATE_REFUSED,
                inputs,
                gates={"dispatch_gate": False},
            )
```

**本点源码**　`src/tuner/domains/registry.py` 第 68 行

```python
DEFAULT_MIN_RUN_WINDOW_S = 3600
```

**本点源码**　`src/tuner/coordinator.py` 第 1072～1075 行

```python
        remaining = self._remaining_budget_s()
        if remaining is None:
            return None
        return remaining - (dm.CLOSING_RESERVE_SEC + dm.MEASUREMENT_ROUND_SEC)
```

**本点源码**　`src/tuner/coordinator.py` 第 1161～1169 行

```python
        rounds = round_summary(self.run_dir)
        if entry is not None:
            min_window = 1 if self._round_plan() and self._round_plan().get("version") == 2 else int(entry.min_run_window_s)
        else:
            from tuner.domains.registry import (
                DEFAULT_MIN_RUN_WINDOW_S,
            )

            min_window = DEFAULT_MIN_RUN_WINDOW_S
```

### A09　初始化本轮状态和尝试号

**执行与异常**　暂不推进，持续等待可能停滞或耗尽调度次数。

每个顶层轮号有自己的状态文件。新建时从交还服务开始，尝试号为 1。文件已存在直接沿用，缺字段、损坏、错轮或写入异常可能导致停留、计数错位或调度异常。这里的尝试号并不证明已经拉起过 Agent。存在性检查不能证明内容有效。取状态失败时可退回空对象，写入的 OSError 可能被忽略。另有任务行解码失败会按空参数参与筛选，让已执行动作看起来像未执行。

**本点源码**　`src/tuner/coordinator.py` 第 1261～1309 行

```python
    def _read_domain_state(self, round_no: int) -> dict[str, Any]:
        """入：轮号。出：该轮域子状态；无文件/坏件＝{}（freeze 走「未起笔」分支，
        _ensure_domain_state 负责起笔）。"""
        try:
            data = json.loads(
                dm.domain_state_path(self.run_dir, round_no).read_text(
                    encoding="utf-8"
                )
            )
        except (OSError, json.JSONDecodeError):
            data = {}
        return data if isinstance(data, dict) else {}

    def _write_domain_state(self, round_no: int, state: dict[str, Any]) -> None:
        """入：轮号、域子状态。出：无（原子写；失败不中断循环——恢复时按盘上
        旧态重走，未完成分支由 decide 的「停留」兜住，不双写不跳格）。"""
        from tuner.state.artifacts import atomic_write_json

        try:
            atomic_write_json(dm.domain_state_path(self.run_dir, round_no), state)
        except OSError:
            pass

    def _ensure_domain_state(self, round_no: int, phase: str) -> None:
        """落域轮初始子状态（幂等——文件在场即跳过）。

        初值为 YIELD（先让渡资源），spawn_attempts=1。注册面失活或条目
        缺席时不落笔，由相位谓词具名停车。
        """
        if dm.domain_state_path(self.run_dir, round_no).is_file():
            return
        registry, errors = self._domain_registry()
        if errors or registry is None or not registry.is_active:
            return
        slot = pm.domain_slot_of(phase)
        entry = registry.entry_for(slot) if slot else None
        if entry is None:
            return
        self._write_domain_state(
            round_no,
            {
                "domain_state": dm.DOMAIN_YIELD,
                "slot": slot,
                "macro_cycle": int(
                    getattr(self.machine.state, "macro_cycle", 0) or 0
                ),
                "spawn_attempts": 1,
            },
        )
```

**本点源码**　`src/tuner/phases/domain_machine.py` 第 915～929 行

```python
    base = Path(run_dir)
    state = _read_json(domain_state_path(base, round_no)) or {}

    inputs: dict[str, Any] = {
        "phase": phase,
        # S4a-8 分层键（与 "phase"/"round_no" 同属游标身份面、随 domain_decision
        # 事件存档）——通用键湖 freeze_predicate_inputs 同款约定
        "outer": pm.outer_of(phase),
        "inner": pm.inner_of(phase),
        "run_dir": str(run_dir),
        "round_no": int(round_no),
        "domain_state": state.get("domain_state"),
        "slot": state.get("slot"),
        "macro_cycle": int(state.get("macro_cycle") or 0),
        "spawn_attempts": int(state.get("spawn_attempts") or 0),
```

**本点源码**　`src/tuner/phases/domain_machine.py` 第 940～948 行

```python
    attempt = inputs["spawn_attempts"]
    collect_row = _latest_task(
        task_rows, "domain.collect", equals=("spawn_attempt", attempt)
    )
    spawn_row = _latest_task(
        task_rows, "domain.spawn", equals=("spawn_attempt", attempt)
    )
    inputs["collect_outcome"] = _collect_outcome_of(collect_row)
    inputs["spawn_outcome"] = _spawn_outcome_of(spawn_row)
```

**本点源码**　`src/tuner/coordinator.py` 第 1035～1050 行

```python
        rows: list[dict[str, Any]] = []
        for row in self.store.tasks_by_round(round_no):
            try:
                params = Task.from_row(row).params
            except (KeyError, ValueError):
                # 坏行按空参处理：equals 行键过滤不认它＝「未做」侧，重派
                params = {}
            rows.append(
                {
                    "kind": row.get("kind"),
                    "state": row.get("state"),
                    "params": params,
                    "metrics": self.store.task_metrics(row["task_id"]),
                }
            )
        return rows
```

### A10　从历史取前一阶段的结果和证据

**校验与判断**　按条件跳过、重试、继续或改走其他路径。

从后往前找前一个不同角色，按它自己的调用次数重建目录。恢复解除阻塞不算新调用。没有结果文件就传空，引用不存在的提案会被略过。文件存在只表明可以引用，未证明上一阶段成果已在服务中生效。

**本点源码**　`src/tuner/coordinator.py` 第 915～927 行

```python
        target = entry.get("to")
        if not isinstance(target, str) or not pm.is_domain_phase(target):
            return None
        source = str(entry.get("from") or "")
        if source == pm.BLOCKED:
            # 解除（unblock）恒回到 blocked_from 记的那个相位（machine.unblock
            # 的 target 单源），从未代表「进槧位」的新调起——它是
            # 恢复进 BLOCKED 前正在进行的那次调用，不是第二次。不排除会把
            # BLOCKED→域相位的解除边误计成新调起（005059
            # 真机实锤：needs_input 停车解除后 invocation_no 被多算一次，
            # brief 写进了错的工作区）。
            return None
        return pm.domain_slot_of(target)
```

**本点源码**　`src/tuner/coordinator.py` 第 955～967 行

```python
        history = self.machine.state.history
        for index in range(len(history) - 2, -1, -1):
            slot_name = self._entry_slot_name(history[index])
            if slot_name is None or slot_name == current_slot:
                continue
            macro_cycle = int(history[index].get("macro_cycle") or 0)
            invocation_no = sum(
                1
                for earlier in history[: index + 1]
                if self._entry_slot_name(earlier) == slot_name
            )
            return self._slot_result_artifacts(slot_name, macro_cycle, invocation_no)
        return (), None
```

**本点源码**　`src/tuner/coordinator.py` 第 987～1000 行

```python
        if not result_path.is_file():
            return (), None
        result = self._json_or_none(result_path)
        artifacts: list[str] = []
        if isinstance(result, dict) and isinstance(result.get("proposals"), list):
            for rel in result["proposals"]:
                if not isinstance(rel, str) or not rel.strip():
                    continue
                path = Path(rel)
                if not path.is_absolute():
                    path = workspace / path
                if path.is_file():
                    artifacts.append(str(path))
        return tuple(artifacts), str(result_path)
```

**本点源码**　`src/tuner/coordinator.py` 第 1212～1225 行

```python
            extras["slot_invocation_no"] = self._slot_invocation_count(slot)
            if slot == pm.KERNEL_SLOT_KEY:
                # 缺少前序结果不代表 Kernel 是首个角色。解除 BLOCKED 也不算新调用。
                extras["kernel_previous_phase"] = next(
                    (edge.get("from") for edge in reversed(self.machine.state.history)
                     if self._entry_slot_name(edge) == slot),
                    None,
                )
            prior_artifacts, prior_result_path = self._prior_slot_artifacts(slot)
            extras["prior_slot_artifacts"] = list(prior_artifacts)
            extras["prior_slot_result_path"] = prior_result_path
            own_prior = self._own_prior_result(slot)
            extras["prior_own_workspace"] = own_prior[0] if own_prior else None
            extras["prior_own_result"] = own_prior[1] if own_prior else None
```

### A11　交还上一阶段的服务

**执行与异常**　命中阻塞条件可暂停整次运行。

先派 service.stop。已有部署走部署管理器，AISBench 服务走所有权校验，否则按本实验记录的进程组停止。普通服务默认等 30 秒，AISBench 至少给 180 秒。普通进程超时后会强制终止。没有在运行也可成功。任务未成功时先记让渡失败，走 CONTROL 后通常阻塞环境，预算退出可能更早。

**本点源码**　`src/tuner/phases/handlers.py` 第 540～546 行

```python
    if context.done("service.stop"):
        return None
    return context.task(
        "service.stop",
        {"timeout_sec": context.params.get("stop_timeout_sec", 30)},
        side_effects=["service_lifecycle"],
    )
```

**本点源码**　`src/tuner/executors/service.py` 第 83～94 行

```python
    params: dict[str, Any] = context.task.params
    manager = deps.service_manager()
    from tuner.resources.service import ServiceManager

    aisbench_owned = isinstance(manager, ServiceManager) and manager.deployed_service() is not None
    try:
        acted = manager.stop(timeout_sec=float(params.get("timeout_sec", 30.0)))
    except (OSError, ValueError) as exc:
        return failed(f"服务未全部确认停止：{exc}", ERROR_ENVIRONMENT)
    if not aisbench_owned and manager.is_running():
        return failed("服务在强制终止后仍存活", ERROR_ENVIRONMENT)
    return succeeded(metrics={"stopped": acted})
```

**本点源码**　`src/tuner/resources/service.py` 第 307～345 行

```python
        registered = self.deployment_manager.read()
        if registered and registered["state"] != "stopped":
            self.deployment_manager.stop()
            self._clear_pid_file()
            return True
        record = aisbench_service_record(self.run_dir)
        if record is not None:
            runtime, deployed = record
            from tuner.resources.aisbench_release import stop

            scope_dir = "final_bench" if runtime.name.startswith(("fb-", "fpd-")) else "baseline"
            config = self.run_dir / scope_dir / "aisbench/delivery" / runtime.name / "control.json"
            try:
                return stop(runtime, deployed, max(timeout_sec, 180.0), config=config)
            except (KeyError, TypeError, ValueError, subprocess.SubprocessError) as exc:
                raise OSError(f"AISBench BASELINE 服务未确认释放：{exc}") from exc
        pid = self.read_pid()
        if pid is None:
            return False

        from tuner.state.reconcile import _pid_alive

        if not _pid_alive(pid):
            self._clear_pid_file()
            return False

        _signal_group(pid, signal.SIGTERM)
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            if not _pid_alive(pid):
                self._clear_pid_file()
                return True
            time.sleep(0.5)

        # 优雅退出超时：强制终止整组
        _signal_group(pid, FORCE_KILL_SIGNAL)
        time.sleep(1.0)
        self._clear_pid_file()
        return True
```

**本点源码**　`src/tuner/phases/domain_machine.py` 第 966～968 行

```python
    stop_row = _latest_task(task_rows, "service.stop")
    inputs["service_stopped"] = _task_succeeded(stop_row)
    inputs["stop_failed"] = bool(stop_row) and not _task_succeeded(stop_row)
```

**本点源码**　`src/tuner/phases/domain_machine.py` 第 384～392 行

```python
    if state == DOMAIN_YIELD:
        if inputs.get("stop_failed"):
            # 自家 serve 停不掉＝现场问题（外部依赖/僵尸占用），相位层 BLOCKED
            return _decision(
                DOMAIN_CONTROL, DomainReason.YIELD_FAILED, inputs
            )
        if inputs.get("service_stopped"):
            return _decision(DOMAIN_SPAWN, DomainReason.YIELD_DONE, inputs)
        return None
```

### A12　AISBench 服务是否真的归本次任务且已释放

**校验与判断**　命中阻塞条件可暂停整次运行。

分两步看。第一步释放模型服务。已有确认文件且服务 ID 相同、状态为 RELEASED 就直接返回，无需再停。否则核对控制文件、运行目录、任务及服务身份。需要恢复、首次创建释放请求时仍有在途操作、旧请求属于其他服务、释放未确认、命令超时或未返回 JSON 对象都可能令让渡失败。第二步在释放确认已写入后才停止 AISBench 控制进程。此时任务身份或随机标识有误、未确认停止等落入列出的异常会只记告警，仍返回成功，可能遗留控制进程。不能把这个告警当作模型服务释放失败。

**本点源码**　`src/tuner/resources/aisbench_release.py` 第 20～34 行

```python
def _cli(config, deadline, *args):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise ValueError('AISBench release timed out')
    result = subprocess.run(['deploy-eval-v2', '--config', str(config), *args],
                            capture_output=True, encoding='utf-8', timeout=remaining, check=False)
    try:
        reply = json.loads(result.stdout)
    except ValueError:
        raise ValueError(f'AISBench {args[0]} did not return a JSON result') from None
    if not isinstance(reply, dict):
        raise ValueError(f'AISBench {args[0]} did not return a JSON object')
    if result.returncode or reply.get('status') == 'ERROR':
        raise ValueError(f'AISBench {args[0]}: {reply.get("error", "unknown outcome")}')
    return reply
```

**本点源码**　`src/tuner/resources/aisbench_release.py` 第 37～98 行

```python
def stop(runtime: Path, service: dict, timeout_sec: float, *, config: Path | None = None) -> bool:
    """Use the public CLI and keep receipts; never fall back to a local kill for PD."""
    task = runtime.name
    state = runtime / 'tuner-release.json'
    completed = runtime / 'tuner-release-confirmed.json'
    if completed.is_file():
        receipt = _read(completed)
        if receipt.get('service_id') == service['service_id'] and receipt.get('task_state') == 'RELEASED':
            return False
    deadline = time.monotonic() + timeout_sec
    if config is None:
        # Compatibility for callers which have no persisted control binding.
        config = runtime / 'tuner-release-control.json'
        atomic_write_json(config, {'tasks': {task: {'host': 'local', 'self': True, 'root': str(runtime),
                                                   'allowed_root': str(runtime.parent), 'python': sys.executable}}})
    else:
        binding = _read(config)['tasks'][task]
        if (binding.get('self') is not True or Path(binding['root']) != runtime
                or binding.get('task_root') != str(config.parent)
                or service.get('task_id') != task):
            raise ValueError('AISBench release config does not own the baseline task')

    def status():
        result = _cli(config, deadline, 'get-status', '--task-ref', task)
        if result.get('task_id') != task or result.get('service_id') != service['service_id']:
            raise ValueError('AISBench release runtime does not own the registered service')
        return result

    current = status()
    if current['task_state'] != 'RELEASED':
        if current['task_state'] not in {'READY', 'EVALUATED'} and not current.get('operation_id'):
            raise ValueError(f'AISBench release requires recovery: {current["task_state"]}')
        if not state.is_file():
            if current.get('operation_id'):
                raise ValueError('AISBench runtime still has an active operation; recover it before releasing')
            atomic_write_json(state, {'task_ref': task, 'service_id': service['service_id'],
                                      'request_id': 'tuner-baseline-release',
                                      'expected_version': current['task_version'], 'wait_ms': 0})
        elif _read(state).get('service_id') != service['service_id']:
            raise ValueError('AISBench release request belongs to a different service')
        _cli(config, deadline, 'release', '--request', str(state))
        while current['task_state'] != 'RELEASED':
            current = status()
            if current['task_state'] in {'FAILED', 'RECOVERY_REQUIRED', 'CANCELLED'}:
                raise ValueError(f'AISBench release was not verified: {current["task_state"]}')
            if current['task_state'] == 'RELEASED':
                break
            wait = max(0, min(1000, int((deadline - time.monotonic() - 0.5) * 1000)))
            _cli(config, deadline, 'wait-event', '--task-ref', task, '--after-seq', str(current['next_cursor']),
                 '--wait-ms', str(wait))
    atomic_write_json(completed, {'service_id': service['service_id'], 'task_state': current['task_state']})
    try:
        identity = _read(runtime / '.runtime/launch-identity.json')
        if not isinstance(identity, dict) or identity.get('task_id') != task:
            raise ValueError('AISBench runtime nonce belongs to a different task')
        request = runtime / 'tuner-stop-runtime.json'
        atomic_write_json(request, {'task_ref': task, 'nonce': identity['nonce']})
        if _cli(config, deadline, 'stop-runtime', '--request', str(request)).get('runtime_stopped') is not True:
            raise ValueError('AISBench did not confirm runtime stop')
    except (OSError, KeyError, ValueError, subprocess.SubprocessError) as exc:
        logging.getLogger(__name__).warning('AISBench service released; runtime stop failed (%s): %s', runtime, exc)
    return True
```

**本点源码**　`src/tuner/resources/service.py` 第 319～322 行

```python
            try:
                return stop(runtime, deployed, max(timeout_sec, 180.0), config=config)
            except (KeyError, TypeError, ValueError, subprocess.SubprocessError) as exc:
                raise OSError(f"AISBench BASELINE 服务未确认释放：{exc}") from exc
```

### A13　自家服务的成功标记和状态机判断

**校验与判断**　暂不推进，持续等待可能停滞或耗尽调度次数。

状态机看停止任务是否成功，不看 stopped 这个值本身。没有停止记录时继续等。注意这里把已有但非成功的停止行判成 stop_failed，没有像收集那样专门排除在途行。真实影响取决于冻结时看到的最新记录。

**本点源码**　`src/tuner/executors/service.py` 第 87～94 行

```python
    aisbench_owned = isinstance(manager, ServiceManager) and manager.deployed_service() is not None
    try:
        acted = manager.stop(timeout_sec=float(params.get("timeout_sec", 30.0)))
    except (OSError, ValueError) as exc:
        return failed(f"服务未全部确认停止：{exc}", ERROR_ENVIRONMENT)
    if not aisbench_owned and manager.is_running():
        return failed("服务在强制终止后仍存活", ERROR_ENVIRONMENT)
    return succeeded(metrics={"stopped": acted})
```

**本点源码**　`src/tuner/phases/domain_machine.py` 第 805～811 行

```python
def _task_succeeded(row: dict[str, Any] | None) -> bool:
    """任务行状态判成功（行形态＝归一化任务行：state 字段）。

    列名以 store.tasks 表 schema 为准（``state``）；⑦ 期测试夹具曾自造
    ``status`` 键——与盘面不符，夹具已随本修正在案。
    """
    return bool(row) and str(row.get("state") or "") == "succeeded"
```

**本点源码**　`src/tuner/phases/domain_machine.py` 第 966～968 行

```python
    stop_row = _latest_task(task_rows, "service.stop")
    inputs["service_stopped"] = _task_succeeded(stop_row)
    inputs["stop_failed"] = bool(stop_row) and not _task_succeeded(stop_row)
```

**本点源码**　`src/tuner/phases/domain_machine.py` 第 384～392 行

```python
    if state == DOMAIN_YIELD:
        if inputs.get("stop_failed"):
            # 自家 serve 停不掉＝现场问题（外部依赖/僵尸占用），相位层 BLOCKED
            return _decision(
                DOMAIN_CONTROL, DomainReason.YIELD_FAILED, inputs
            )
        if inputs.get("service_stopped"):
            return _decision(DOMAIN_SPAWN, DomainReason.YIELD_DONE, inputs)
        return None
```

## B　准备工作区、模型、指标和任务书

任务书是宿主向角色交付的冻结输入。这里决定优化的是哪套权重、参考哪次成绩、可用哪些机器。缺数据有时会退回默认值，任务能启动也可能用错底座。

|编号|检查或动作|主要影响|
|---|---|---|
|B01|本次沿用旧任务书还是创建新任务书|按条件跳过、重试、继续或改走其他路径|
|B02|上一阶段的吞吐是否可作为 Kernel 基准|按条件跳过、重试、继续或改走其他路径|
|B03|噪声、卡型、目标和只读输入怎样兜底|按条件跳过、重试、继续或改走其他路径|
|B04|权重是不是上一阶段真正交付的量化模型|按条件跳过、重试、继续或改走其他路径|
|B05|量化模型和启动命令能否一致替换|通常先影响本次任务，计入的同类失败累计可停|
|B06|同一执行配方指纹是否对应同一配置|通常先影响本次任务，计入的同类失败累计可停|
|B07|卡、启动命令、模型标识和四项版本|通常先影响本次任务，计入的同类失败累计可停|
|B08|部署多台机器时授权是否一致|通常先影响本次任务，计入的同类失败累计可停|
|B09|冻结的性能负载有没有被改变|通常先影响本次任务，计入的同类失败累计可停|
|B10|旧配额下能否留出 Kernel 的时间|通常先影响本次任务，计入的同类失败累计可停|
|B11|组装失败最终是任务失败还是调度器退出|通常先影响本次任务，计入的同类失败累计可停|

### B01　本次沿用旧任务书还是创建新任务书

**执行与异常**　按条件跳过、重试、继续或改走其他路径。

按大周期和 Kernel 自己的调用序号定位工作区。kernel_brief.json 能解成对象就原样复用，旧值不会自动跟随新配置。首次生成后还要读回并记录事件。派发给子进程的是后续写出的 handoff_brief.json，启动时钟可能已补入，不能把两份文件的所有差异都判为篡改。

**本点源码**　`src/tuner/phases/handlers.py` 第 853～862 行

```python
    inputs = context.inputs
    run_dir = context.store.run_dir
    macro_cycle = int(inputs.get("macro_cycle") or 0)
    invocation_no = int(inputs.get("slot_invocation_no") or 1)
    workspace = dbrief.kernel_round_dir(run_dir, macro_cycle, invocation_no)
    brief_path = workspace / "kernel_brief.json"
    existing = _json_or_none(brief_path)
    if isinstance(existing, dict):
        _announce_kernel_brief(context, brief_path, macro_cycle, invocation_no)
        return existing
```

**本点源码**　`src/tuner/phases/handlers.py` 第 871～903 行

```python
    own_prior = inputs.get("prior_own_result")
    if prior_result_path is None and isinstance(
        inputs.get("prior_own_workspace"), str
    ):
        prior_result_path = (
            Path(inputs["prior_own_workspace"]) / kernel_slot.KERNEL_RESULT_NAME
        )
    kernel_slot.materialize_kernel_brief(
        run_dir=run_dir,
        resolved=context.resolved or {},
        params=context.params,
        previous_phase=inputs.get("kernel_previous_phase"),
        previous_result=inputs.get("prior_slot_result_path"),
        macro_cycle=macro_cycle,
        invocation_no=invocation_no,
        # 首入＝本槧位第一次调用；此后（reloop/再调起）都算 reloop 形
        entry="first" if invocation_no <= 1 else "reloop",
        code_id=str(
            (_json_or_none(run_dir / "state" / "code_id.json") or {}).get(
                "code_id"
            )
            or ""
        ),
        time_budget=inputs.get("time_budget"),
        prior_artifacts=prior_artifacts,
        prior_state=(
            str(prior_result_path) if prior_result_path is not None else None
        ),
        prior_private_state=_anchor_prior_private_state(
            own_prior, inputs.get("prior_own_workspace")
        ),
        prior_workspace=inputs.get("prior_own_workspace"),
    )
```

**本点源码**　`src/tuner/phases/handlers.py` 第 904～911 行

```python
    brief = _json_or_none(brief_path)
    if not isinstance(brief, dict):
        raise ValueError(
            f"kernel brief 物化后读不出（{brief_path}）"
            "——盘面异常，核工作区"
        )
    _announce_kernel_brief(context, brief_path, macro_cycle, invocation_no)
    return brief
```

**本点源码**　`src/tuner/domains/kernel_slot.py` 第 238～245 行

```python
    brief = dbrief.build_domain_brief(sources)
    workspace = dbrief.kernel_round_dir(run_dir, int(macro_cycle), int(invocation_no))
    workspace.mkdir(parents=True, exist_ok=True)
    path = workspace / "kernel_brief.json"
    path.write_text(
        json.dumps(brief, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return path
```

**本点源码**　`src/tuner/executors/domain.py` 第 1129～1137 行

```python
    if budget is not None:
        budget = control(deps.run_dir, slot, start=True)
        brief["process"]["budget_control"] = budget
    if not retry:
        brief_path.write_text(
            json.dumps(brief, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    for sub in ("scratch", "evidence"):
        (workspace / sub).mkdir(parents=True, exist_ok=True)
```

### B02　上一阶段的吞吐是否可作为 Kernel 基准

**校验与判断**　按条件跳过、重试、继续或改走其他路径。

直接从基线进入时只接受正吞吐，延迟各轴单独剔除非法值。量化只测精度，传空指标。若上一步是超参，要求完成或部分完成、选中本次提案且有可信正读数，优先 judge.value，再选同份提案的 generate_speed 或 winner。缺测不拿原始模型成绩冒充。

**本点源码**　`src/tuner/domains/kernel_slot.py` 第 31～58 行

```python
def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        return float(value) if math.isfinite(value) else None
    except OverflowError:
        return None


def _optix_throughput(result_path: Path) -> float | None:
    """只读本次交付。被拒绝的候选也有 judge.value，不能当成胜选读数。"""
    result = _json_or_none(result_path) or {}
    proposals = result.get("proposals")
    if result.get("status") not in ("completed", "partial") or not isinstance(proposals, list) or not proposals:
        return None
    workspace = result_path.parent
    decision = _json_or_none(workspace / "evidence/workflow/decision.json") or {}
    if decision.get("selected") is not True:
        return None
    ref = decision.get("proposal")
    if ref is None and len(proposals) == 1:
        ref = proposals[0]
    if not isinstance(ref, str) or ref not in proposals:
        return None
    judge = decision.get("judge")
    value = _number(judge.get("value")) if isinstance(judge, dict) else None
    if value is not None and value > 0:
        return value
```

**本点源码**　`src/tuner/domains/kernel_slot.py` 第 61～75 行

```python
    try:
        path = (workspace / ref).resolve()
        if not path.is_relative_to(workspace.resolve()):
            return None
    except (OSError, ValueError, RuntimeError):
        return None
    proposal = _json_or_none(path) or {}
    validation = proposal.get("internal_validation")
    observed = validation.get("observed") if isinstance(validation, dict) else None
    if isinstance(observed, dict):
        for key in ("generate_speed", "winner"):
            value = _number(observed.get(key))
            if value is not None and value > 0:
                return value
    return None
```

**本点源码**　`src/tuner/domains/kernel_slot.py` 第 81～98 行

```python
    if previous_phase == pm.BASELINE:
        throughput = _number(perf.get("throughput_median"))
        if throughput is not None and throughput > 0:
            latency = perf.get("latency")
            if isinstance(latency, dict):
                # Kernel 复用时要求延迟非负。异常读数按缺测处理，保留吞吐和其他有效轴。
                latency = {
                    key: value
                    for key, raw in latency.items()
                    if (value := _number(raw)) is not None and value >= 0
                }
            return dbrief.baseline_axes(throughput, latency)
    elif previous_phase == pm.DOMAIN_HYPERPARAM and previous_result:
        throughput = _optix_throughput(Path(previous_result))
        if throughput is not None:
            return {dbrief.DEFAULT_MAXIMIZE_AXIS: throughput}
    # Quant 只测精度。缺测或前序不明时不回填原始模型的读数。
    return {}
```

### B03　噪声、卡型、目标和只读输入怎样兜底

**校验与判断**　按条件跳过、重试、继续或改走其他路径。

协议是 aisbench-subagent/v1 或噪声缺失、为负时取 2%。取不到卡名用 unknown。普通生成路径给 Kernel 空时延门槛和空不退化轴。可选 kernel_context 内文件和历史工作区影响读取范围，目录遍历失败可能从规划层抛出。

**本点源码**　`src/tuner/domains/kernel_slot.py` 第 127～145 行

```python
    run_dir = Path(run_dir)
    perf = _json_or_none(run_dir / "baseline" / "e2e" / "perf_summary.json") or {}
    metrics = _kernel_metrics(previous_phase, previous_result, perf)
    if not metrics and previous_phase != pm.DOMAIN_QUANT:
        logging.getLogger(__name__).warning("Kernel 前序 %s 无可用整网吞吐，传空指标", previous_phase)
    noise_band = _number(perf.get("noise_band_pct"))
    if perf.get("baseline_protocol") == "aisbench-subagent/v1" or noise_band is None or noise_band < 0:
        noise_band = 2.0

    # 硬件面：健康快照的设备名（与域槽位同源同款；快照缺席＝unknown）
    npu_type = "unknown"
    health = _json_or_none(run_dir / "state" / "health.json") or {}
    latest = health.get("latest")
    if isinstance(latest, dict):
        values = latest.get("values")
        if isinstance(values, dict) and isinstance(values.get("npu_devices"), list):
            devices = values["npu_devices"]
            if devices and isinstance(devices[0], dict) and devices[0].get("name"):
                npu_type = str(devices[0]["name"])
```

**本点源码**　`src/tuner/domains/kernel_slot.py` 第 149～150 行

```python
    latency_slo: dict[str, float] = {}
    no_regression_axes: tuple[str, ...] = ()
```

**本点源码**　`src/tuner/domains/kernel_slot.py` 第 157～178 行

```python
    artifacts: list[str] = list(prior_artifacts)
    curated = run_dir / "kernel_context"
    if curated.is_dir():
        artifacts.extend(
            str(item) for item in sorted(curated.rglob("*")) if item.is_file()
        )
    # 只从调用方的配置与历史调用传递读取范围，不探测/放行整个安装目录。
    # ``tokenizer`` 是 resolver 落盘的键（``tokenizer_path`` 是历史别名，两读）。
    read_only = [str(value) for key in (
        "vllm_ascend_root", "vllm_root", "model_path", "tokenizer", "tokenizer_path",
    ) if isinstance((value := resolved.get(key)), str) and value.strip()]
    knowledge = resolved.get("knowledge", {})
    if isinstance(knowledge, dict) and knowledge.get("enabled", True) is True:
        checker = str(Path(__file__).resolve().parents[3] / "knowledge/operator_kb/selfcheck.py")
        if isinstance(checker, str) and Path(checker).is_absolute():
            read_only.append(str(Path(checker).parent))
        # Invalid optional KB settings are diagnosed by the host adapter, not a launch failure.
    aisbench = resolved.get("aisbench_args") or {}
    for value in (aisbench.get("model_path"), aisbench.get("custom_dataset_path"),
                  params.get("custom_dataset_path"), prior_workspace):
        if isinstance(value, str) and value.strip() and value not in read_only:
            read_only.append(value)
```

**本点源码**　`src/tuner/domains/brief.py` 第 711～730 行

```python
    read_only: list[str] = []
    for candidate in (
        str(resolved_path),
        baseline_dir,
        *base_read_only,
        *sources.prior_artifacts,
        *sources.read_only_paths,
        sources.prior_state,
    ):
        if candidate and candidate not in read_only:
            read_only.append(candidate)
    # §2 段语义 4：同域上轮 private_state 盲转——唯一脊柱动作＝原样挂入
    # 下一轮读侧白名单（不解析、不校验、不进任何门；锚定责任在调起方，
    # 装配侧只直通；缺席＝无私载、合法）。
    if sources.prior_private_state and sources.prior_private_state not in read_only:
        read_only.append(sources.prior_private_state)
    # 量具口径冻结件进读侧白名单——引用形 bench_protocol 的指针配套（指针
    # 不进白名单＝死链，与 recipe 同一条装配期纪律）
    if spec_path.is_file() and str(spec_path) not in read_only:
        read_only.append(str(spec_path))
```

### B04　权重是不是上一阶段真正交付的量化模型

**校验与判断**　按条件跳过、重试、继续或改走其他路径。

先读稳定交付记录。记录坏、模型目录不存在、缺 config.json 或没有认可的权重文件均返回空，后续可继续用原始配置。会出现流程正常、实际底座却与预想不同。此处未逐文件证明权重内容正确。

**本点源码**　`src/tuner/delivery.py` 第 341～351 行

```python
    try:
        data = json.loads(record_path(run_dir).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None

    relative = data.get("model_path_rel")
    if isinstance(relative, str) and relative.strip():
        data["model_path"] = str(run_dir / relative)
    return data
```

**本点源码**　`src/tuner/delivery.py` 第 356～371 行

```python
    data = read_base_record(run_dir)
    if not data or not data.get("model_path"):
        return None
    path = Path(str(data["model_path"]))
    if not path.is_dir():
        return None
    if not (path / "config.json").is_file():
        return None
    if not any(
        item.is_file() and item.suffix.lower() in _WEIGHT_SUFFIXES
        for item in path.rglob("*")
    ):
        return None

    data["model_path"] = str(path)
    return data
```

**本点源码**　`src/tuner/domains/kernel_slot.py` 第 209～211 行

```python
    from tuner.execution import freeze_recipe
    model_base = delivery.load_base(run_dir)
    _, recipe = freeze_recipe(run_dir, resolved, model_base)
```

**本点源码**　`src/tuner/execution.py` 第 10～15 行

```python
def freeze_recipe(run_dir, resolved, model=None):
    """Keep original baseline immutable; downstream roles read a stage snapshot."""
    effective = bind_model(resolved, model)
    if model is None:
        return effective, Path(run_dir) / "baseline" / "resolved.json"
    path = Path(run_dir) / "state" / "execution" / (fingerprint(effective) + ".json")
```

### B05　量化模型和启动命令能否一致替换

**校验与判断**　通常先影响本次任务，计入的同类失败累计可停。

需要在命令中定位原模型，正确处理模型节点、分词器和量化配置。没有原模型参数、模型元数据不是对象、引用未知节点、没有模型服务等都会拒绝绑定。参数和文件必须对应同一个实际底座。

**本点源码**　`src/domain_agents/common/model_service/inputs.py` 第 10～22 行

```python
def replace_model(argv, original, replacement):
    """Replace the model argument, preserving tokenizer and endpoint identities."""
    out = list(argv)
    def normalize(value):
        return str(value).rstrip("/\\")
    for i, token in enumerate(out):
        if token.startswith("--model=") and normalize(token.split("=", 1)[1]) == normalize(original):
            out[i] = "--model=" + replacement
            return out
        if i and out[i - 1] in {"serve", "chat", "--model"} and normalize(token) == normalize(original):
            out[i] = replacement
            return out
    raise PlanError(f"serve_command 里找不到模型 token: {original!r}; pass an explicit launch argv")
```

**本点源码**　`src/domain_agents/common/model_service/inputs.py` 第 46～108 行

```python
def bind_model(resolved, model=None):
    """Apply explicitly supplied model metadata once, before freezing a stage.

    Target paths are checked by the deployment probe, never on the controller.
    Per-node model/tokenizer paths can be supplied through ``model.nodes`` for
    targets whose mounts differ. Benchmark tokenizer settings stay independent.
    """
    out = copy.deepcopy(resolved)
    if model is None:
        return out
    if not isinstance(model, dict):
        raise PlanError("model metadata must be an object")
    replacement = model.get("model_path")
    if not isinstance(replacement, str) or not replacement.strip():
        raise PlanError("model_base 缺 model_path")
    original = resolved.get("model_path")

    def command(argv, old, new, tokenizer, explicit_tokenizer=None):
        result = replace_model(argv, old, new)
        quant = model.get("quantization")
        if isinstance(quant, str) and quant.strip():
            result = flag(result, "--quantization", quant.strip())
        if explicit_tokenizer:
            name = "--tokenizer-path" if has_flag(result, "--tokenizer-path") else "--tokenizer"
            result = flag(result, name, explicit_tokenizer)
        elif not model.get("tokenizer_included", False) and not any(
            has_flag(result, key) for key in ("--tokenizer", "--tokenizer-path")
        ):
            result += ["--tokenizer", tokenizer]
        return result

    tokenizer = resolved.get("tokenizer_path") or resolved.get("tokenizer") or original
    out["model_path"] = replacement
    if out.get("deployment") is None:
        out["serve_command"] = command(out.get("serve_command", []), original, replacement, tokenizer,
                                       model.get("tokenizer_path"))
    else:
        plan = validate_plan(out["deployment"])
        nodes = {n["id"]: n for n in plan["nodes"]}
        overrides = model.get("nodes") or {}
        if not isinstance(overrides, dict) or set(overrides) - set(nodes):
            raise PlanError("model.nodes must reference declared deployment nodes")
        if any(not isinstance(entry, dict) for entry in overrides.values()):
            raise PlanError("model.nodes entries must be objects")
        compute = {"model", "head", "worker", "prefill", "decode"}
        rebound = set()
        for service in plan["services"]:
            if service["role"] not in compute:
                continue
            node = nodes[service["node"]]
            entry = overrides.get(node["id"], {})
            old = node.get("model_path") or original
            new = entry.get("model_path") or replacement
            service["argv"] = command(service["argv"], old, new, old,
                                       entry.get("tokenizer_path") or model.get("tokenizer_path"))
            rebound.add(node["id"])
        if not rebound:
            raise PlanError("deployment has no model services to bind")
        for key in rebound:
            nodes[key]["model_path"] = overrides.get(key, {}).get("model_path") or replacement
        out["deployment"] = validate_plan(plan)
        out["serve_command"] = next(s["argv"] for s in plan["services"] if s["role"] in compute)
    return out
```

**本点源码**　`src/tuner/domains/brief.py` 第 529～542 行

```python
    if base is not None:
        resolved = bind_model(resolved, base)
        argv = _argv_from_resolved(resolved)
        model_path = resolved["model_path"]
        base_read_only.append(model_path)
        config = base.get("quant_config") or {}
        if config.get("path"):
            base_read_only.append(config["path"])
        if not base.get("tokenizer_included", False):
            tokenizer_path = (sources.resolved.get("tokenizer") or original_model_path)
            base_read_only.append(tokenizer_path)
        for node in (resolved.get("deployment") or {}).get("nodes", []):
            if node.get("model_path"):
                base_read_only.append(node["model_path"])
```

### B06　同一执行配方指纹是否对应同一配置

**校验与判断**　通常先影响本次任务，计入的同类失败累计可停。

原始模型直接引用基线配置。量化后按生效配置指纹写独立文件。旧文件能读但内容不同会报错，解析失败或原子写入失败也会拦住后续。未被捕获的读写异常可能直接终止调度。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`execution recipe`|本次实际起服配置|无替换底座时引用 baseline/resolved.json。有底座时按配置指纹生成 `state/execution/<指纹>.json`。旧文件解码后不等于新配置会拒绝复用。|

**本点源码**　`src/tuner/execution.py` 第 10～22 行

```python
def freeze_recipe(run_dir, resolved, model=None):
    """Keep original baseline immutable; downstream roles read a stage snapshot."""
    effective = bind_model(resolved, model)
    if model is None:
        return effective, Path(run_dir) / "baseline" / "resolved.json"
    path = Path(run_dir) / "state" / "execution" / (fingerprint(effective) + ".json")
    if path.exists():
        import json
        if json.loads(path.read_text(encoding="utf-8")) != effective:
            raise ValueError("frozen execution recipe differs from its fingerprint")
    else:
        atomic_write_json(path, effective)
    return effective, path
```

### B07　卡、启动命令、模型标识和四项版本

**校验与判断**　通常先影响本次任务，计入的同类失败累计可停。

卡号必须能逐个转成整数，启动命令必须是非空列表。版本优先取快照 values，四个值不能缺。unknown 是有效文本，后来身份回显会逐字比较它。模型路径、名称不可缺。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`npu_devices`|需要组装成硬件清单的卡号|拆分后须能逐个转整数且至少一张。按主机生成授权时不能有完全无卡的主机。|
|`serve_command`|复现启动命令|非空列表才可转成 launch.argv。缺 model_path 或无法确定模型名时也拒绝生成。|
|`env_versions.json`|实际框架版本来源|优先读取 values 下的版本，兼容顶层键和别名。vllm、vllm_ascend、torch_npu、cann 任一缺失或值为空都报错。字符串 unknown 可通过并会写入身份。|

**本点源码**　`src/tuner/domains/brief.py` 第 411～426 行

```python
    raw = resolved.get("npu_devices")
    if isinstance(raw, str):
        parts = [p.strip() for p in raw.split(",") if p.strip()]
    elif isinstance(raw, (list, tuple)):
        parts = [str(p).strip() for p in raw]
    else:
        parts = []
    try:
        cards = tuple(int(p) for p in parts)
    except ValueError as exc:
        raise ValueError(
            f"npu_devices 解析不出卡号坐标（{raw!r}）——brief 的硬件面不能装糊涂"
        ) from exc
    if not cards:
        raise ValueError("npu_devices 为空——不知道在哪干，brief 不生成")
    return cards
```

**本点源码**　`src/tuner/domains/brief.py` 第 435～441 行

```python
    serve_command = resolved.get("serve_command")
    if not isinstance(serve_command, list) or not serve_command:
        raise ValueError(
            f"resolved.serve_command 不成形（{serve_command!r}）——launch.argv "
            "单源不齐，brief 不生成"
        )
    return [str(a) for a in serve_command]
```

**本点源码**　`src/tuner/domains/brief.py` 第 452～477 行

```python
    flat = dict(env_versions)
    nested = env_versions.get("values")
    if isinstance(nested, dict):
        flat = {**flat, **nested}
    normalized = {
        _VERSION_KEY_ALIASES[key]: value
        for key, value in flat.items()
        if key in _VERSION_KEY_ALIASES
    }
    missing = [k for k in ("vllm", "vllm_ascend", "torch_npu", "cann") if not normalized.get(k)]
    if missing:
        raise ValueError(
            f"env_versions 快照缺版本键：{'、'.join(missing)}"
            "——identity 的版本面单源不齐，brief 不生成（先补快照）"
        )
    return {
        key: str(normalized[key])
        for key in ("vllm", "vllm_ascend", "torch_npu", "cann")
    }


def _model_name_from_resolved(resolved: dict[str, Any]) -> str:
    name = resolved.get("served_model_name") or resolved.get("model_path")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("resolved 缺 served_model_name/model_path——模型身份不齐")
    return name.strip()
```

**本点源码**　`src/tuner/domains/brief.py` 第 516～521 行

```python
    cards = _cards_from_resolved(resolved)
    versions = _versions_from_snapshot(sources.env_versions)
    argv = _argv_from_resolved(resolved)
    original_model_path = resolved.get("model_path")
    if not isinstance(original_model_path, str) or not original_model_path.strip():
        raise ValueError("resolved 缺 model_path——模型身份不齐")
```

### B08　部署多台机器时授权是否一致

**校验与判断**　通常先影响本次任务，计入的同类失败累计可停。

按实际部署生成主机和卡列表，比较主机到卡集合、主机到端口集合。没有显式授权、存在未授权卡或端口、映射不等都无法组装。此处集合相等不代表后面按顺序比较也相等。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`grant`|显式资源凭证|缺失拒绝。多机按主机聚合后的卡集合、端口集合都必须与 deployment 相等。|

**本点源码**　`src/tuner/domains/brief.py` 第 150～168 行

```python
def lease_from_resolved(
    resolved: dict, lease_window_s: int | None = None
) -> LeaseGrant:
    """Resolve authorization coordinates once, preserving legacy scalar inputs.

    ``lease_window_s`` 缺省/``None``＝不设租约上限——凭证照旧带该键，
    值为 ``null``（brief 形状不变，语义是「没有到期时刻」）。
    """
    if resolved.get("deployment") is not None:
        from domain_agents.common.model_service.plan import resources, validate_plan
        plan = validate_plan(resolved["deployment"])
        nodes, ports = resources(plan)
        if any(not node["cards"] for node in nodes):
            raise ValueError("handoff hardware/grant requires NPU cards on each host; place CPU-only router on an allocated compute host")
        return LeaseGrant(cards=tuple(nodes[0]["cards"]), service_ports=tuple(ports[nodes[0]["host"]]),
                          lease_window_s=lease_window_s, host=nodes[0]["host"],
                          nodes=tuple(nodes), ports_by_host=ports)
    return LeaseGrant(cards=_cards_from_resolved(resolved), service_ports=(int(resolved["port"]),),
                      lease_window_s=lease_window_s)
```

**本点源码**　`src/tuner/domains/brief.py` 第 609～623 行

```python
    if sources.grant is None:
        raise ValueError(
            "DomainBriefSources.grant 缺席——所有 agent 均为租借型，"
            "任务书必须带卡/端口/租期；调起方须先解析出租借凭证"
        )
    grant_host = sources.grant.host or host
    grant_section: dict[str, Any] = {
        "nodes": list(sources.grant.nodes) or [{"host": grant_host, "cards": list(sources.grant.cards)}],
        "service_ports": sources.grant.ports_by_host or {grant_host: list(sources.grant.service_ports)},
        # 键保留、值可为 None（不设租约上限）
        "lease_window_s": sources.grant.lease_window_s,
        "ownership": _OWNERSHIP_TERMS,
        "release_terms": _RELEASE_TERMS,
        "self_test": _SELF_TEST_TERMS,
    }
```

**本点源码**　`src/tuner/domains/brief.py` 第 649～668 行

```python
    deployment = None
    if resolved.get("deployment") is not None:
        from domain_agents.common.model_service.plan import hardware_nodes, validate_plan
        # Validate resource authorization independently of execution duration.
        deployment = validate_plan(resolved["deployment"])
        hardware["nodes"] = hardware_nodes(deployment)
        hardware["topology"] = "multi_node" if len(hardware["nodes"]) > 1 else "single_node"
        if deployment.get("interconnect") is not None:
            hardware["interconnect"] = dict(deployment["interconnect"])
        declared = {n["host"]: set(n["cards"]) for n in hardware["nodes"]}
        granted = {n["host"]: set(n["cards"]) for n in grant_section["nodes"]}
        if declared != granted:
            raise ValueError("deployment resources differ from the explicit multi-node grant")
        from domain_agents.common.model_service.plan import resources
        _, ports = resources(deployment)
        expected_ports = {h: set(p) for h, p in ports.items()}
        if expected_ports != {h: set(p) for h, p in grant_section["service_ports"].items()}:
            raise ValueError("deployment ports differ from the explicit grant")
        anchor = next(n for n in hardware["nodes"] if n["cards"])
        host, cards = anchor["host"], tuple(anchor["cards"])
```

### B09　冻结的性能负载有没有被改变

**校验与判断**　通常先影响本次任务，计入的同类失败累计可停。

从当前输入长度、输出长度、并发生成 isl、osl、conc。已有 bench_spec.json 时取其 perf 三个对应值，任一不同则拒绝。文件不存在走内嵌参数。这里不重新运行基线，也没有在这一步比对所有采样参数。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`bench_spec.json`|已冻结的负载形状|存在时必须可读。perf.input_tokens、output_tokens、concurrency 分别等于工作负载 isl、osl、conc。任一不符在创建任务书时拒绝。|

**本点源码**　`src/tuner/domains/brief.py` 第 561～569 行

```python
    perf = dict((resolved.get("aisbench_args") or {}).get("perf") or {})
    # bench_protocol 两形：spec 冻结件在场＝引用形（量具口径单源外挂，各域
    # 同引同 hash）；缺席＝内联形（spec 冻结面之前的存量 run resume——按
    # 现行 resolved 面走，不回改不补冻）
    spec_path = run_dir / bench_spec.SPEC_REL
    if spec_path.is_file():
        bench_protocol = bench_spec.spec_reference(spec_path)
    else:
        bench_protocol = {"tool": "aisbench", **perf}
```

**本点源码**　`src/tuner/domains/brief.py` 第 670～677 行

```python
    workload: dict[str, Any] = {
        "isl": int(perf.get("input_len", 0)),
        "osl": int(perf.get("output_len", 0)),
        "conc": int(perf.get("batch_size", 0)),
        "anchor_point": _anchor_point(host, cards),
    }
    if sources.dataset_ref:
        workload["dataset_ref"] = sources.dataset_ref
```

**本点源码**　`src/tuner/domains/brief.py` 第 682～707 行

```python
    if spec_path.is_file():
        try:
            frozen_spec = json.loads(spec_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(
                f"bench_spec.json 不可读（{spec_path}）：{exc}"
                "——引用面须可对账，先修复或重冻 spec"
            ) from exc
        frozen_perf = frozen_spec.get("perf") if isinstance(frozen_spec, dict) else {}
        drifted = [
            f"{key}: spec={frozen_perf.get(key)!r} vs resolved={workload[short]!r}"
            for key, short in (
                ("input_tokens", "isl"),
                ("output_tokens", "osl"),
                ("concurrency", "conc"),
            )
            if not isinstance(frozen_perf, dict)
            or frozen_perf.get(key) != workload[short]
        ]
        if drifted:
            raise ValueError(
                "bench_spec.json 与当前 resolved 的负载形状不一致（"
                + "；".join(drifted)
                + "）——spec 是过期冻结件：e2e_config 变更后须重发车重冻，"
                "不得带双源漂移的量具口径进 brief"
            )
```

**本点源码**　`src/tuner/domains/bench_spec.py` 第 162～173 行

```python
def spec_reference(spec_path: Path) -> dict[str, Any]:
    """出：brief 的 ``bench_protocol`` 引用形——tool/tool_version 取自 spec 本体，
    ``spec_file`` 带路径与内容 sha256（读方按 hash 对账）。"""
    data = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    return {
        "tool": str(data.get("tool") or TOOL),
        "tool_version": data.get("tool_version"),
        "spec_file": {
            "path": str(spec_path),
            "sha256": sha256_of(Path(spec_path)),
        },
    }
```

### B10　旧配额下能否留出 Kernel 的时间

**校验与判断**　通常先影响本次任务，计入的同类失败累计可停。

只有第一版计划且有总时间快照才额外检查。扣掉其余已分配角色的最小时间窗后取整数，达不到 Kernel 的最小窗口便拒绝。此处会遍历其他已分配角色，并未按它们是否已经完成再过滤。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`remaining_disposable_s`|扣除终测和收尾后的余量|仅旧 V1 且有时间预算时，再扣其他已分配角色最小窗口，剩余取整小于 Kernel 最小窗口则拒绝构造。|

**本点源码**　`src/tuner/domains/kernel_slot.py` 第 184～199 行

```python
    from tuner.round_budget import read_plan
    plan = read_plan(run_dir)
    if plan is not None and plan.get("version") == 1 and time_budget is not None:
        from tuner.domains.registry import builtin_registry
        registry = builtin_registry()
        # kernel 可能被 --skip-domains 跳过（量化前置后"只跑量化"是常用调试
        # 跑法）——不在场时不参与 reserve 计算，不能直接解引用 None。
        reserve = sum(
            entry.min_run_window_s
            for s in plan["allocations"]
            if s != "kernel" and (entry := registry.entry_for(s)) is not None
        )
        window_s = int(time_budget["remaining_disposable_s"] - reserve)
        kernel_entry = registry.entry_for("kernel")
        if kernel_entry is not None and window_s < kernel_entry.min_run_window_s:
            raise ValueError("time budget cannot provide Kernel minimum window after reserving later roles")
```

### B11　组装失败最终是任务失败还是调度器退出

**执行与异常**　通常先影响本次任务，计入的同类失败累计可停。

组装抛 ValueError 时会生成带 assembly_error 的启动任务，执行器直接拒绝，未启动 Agent。其他未捕获的路径、键、类型、读写错误可越过派发器导致整次 crashed。重复派相同错误内容不会修复原配置。

**本点源码**　`src/tuner/phases/handlers.py` 第 640～644 行

```python
    try:
        if slot == pm.KERNEL_SLOT_KEY:
            brief = _kernel_brief_at_plan(context)
        else:
            brief = _domain_brief(context, entry, None)
```

**本点源码**　`src/tuner/phases/handlers.py` 第 649～660 行

```python
        lease_window_s = None
        params["lease_window_s"] = lease_window_s
        params["brief"] = brief
        # grant_cards 是执行器租借闸/设备注入面的参数侧；卡号坐标从装配
        # 好的 brief 取（v1.2 翻 nodes[]：resource_grant.nodes[0].cards
        # 与 hardware.nodes[0].cards 同源——生成器内部单源解析，派发面
        # 不第二次解析）
        grant = brief.get("resource_grant") or {}
        nodes = grant.get("nodes") or []
        params["grant_cards"] = list(nodes[0]["cards"]) if nodes else []
    except ValueError as exc:
        params["brief"] = {"assembly_error": str(exc)}
```

**本点源码**　`src/tuner/executors/domain.py` 第 820～833 行

```python
    if isinstance(brief, dict) and brief.get("assembly_error"):
        reason = str(brief.get("assembly_error"))
        return failed(
            f"任务书装配失败（生成面 fail-closed，未发车）：{reason}"
            "——按生成面单源补齐 resolved／底座记账后重跑（resume 重派）",
            ERROR_CONTRACT,
            metrics={"assembly_error": reason},
        )
    if not isinstance(brief, dict):
        return failed(
            "缺少 brief（生成器产物）——spawn 只发车装配好的委任状，"
            "不接受半成品；核对生成面（build_domain_brief）补齐后重提",
            ERROR_CONTRACT,
        )
```

**本点源码**　`src/tuner/coordinator.py` 第 1473～1476 行

```python
        ran_any = False
        any_ok = False
        for task in handlers.plan_tasks(context):
            ran_any = True
```

## C　逐字段查部署和任务书

这是一组会在不同时间执行的规则。C01～C03 用在部署解析和安装准备。C04 起的通用检查由父进程在 D 派发时执行。Kernel 本地规则由 E01、E05 两次加载执行，父进程验收时重建上下文也可再次遇到。表内标明额外限制。标作“派发”的项目若到子进程才不合格，直接后果是启动失败。

|编号|检查或动作|主要影响|
|---|---|---|
|C01|部署模式、节点和连接身份|通常先影响本次任务，计入的同类失败累计可停|
|C02|节点目录、Python、物理卡映射与预留端口|通常先影响本次任务，计入的同类失败累计可停|
|C03|服务资源、探活、依赖与公开端点|通常先影响本次任务，计入的同类失败累计可停|
|C04|父进程首先看任务书整体|通常先影响本次任务，计入的同类失败累计可停|
|C05|子进程的类型和封闭字段规则|先影响子进程，再由父进程决定重试、拒收或阻塞|
|C06|文本、布尔值和数字能否混写|先影响子进程，再由父进程决定重试、拒收或阻塞|
|C07|任务归属、协议与周期|通常先影响本次任务，计入的同类失败累计可停|
|C08|模型与并行参数|通常先影响本次任务，计入的同类失败累计可停|
|C09|框架名和框架版本|通常先影响本次任务，计入的同类失败累计可停|
|C10|硬件拓扑、机器、卡号和容器|通常先影响本次任务，计入的同类失败累计可停|
|C11|优化目标、约束与时延上限|通常先影响本次任务，计入的同类失败累计可停|
|C12|负载长度、并发与比较锚点|通常先影响本次任务，计入的同类失败累计可停|
|C13|生效配置、基线指标和证据|通常先影响本次任务，计入的同类失败累计可停|
|C14|实际起服命令、环境与部署描述|通常先影响本次任务，计入的同类失败累计可停|
|C15|评分方式、测量次数和评测规格引用|通常先影响本次任务，计入的同类失败累计可停|
|C16|授权主体、端口和租期|通常先影响本次任务，计入的同类失败累计可停|
|C17|授权资源是否越界|先影响子进程，再由父进程决定重试、拒收或阻塞|
|C18|共享证据、工作目录与只读范围字段|通常先影响本次任务，计入的同类失败累计可停|
|C19|解析真实路径后再次限制写入位置|先影响子进程，再由父进程决定重试、拒收或阻塞|
|C20|SDK 交互上限与实验时间快照|通常先影响本次任务，计入的同类失败累计可停|
|C21|是否分配业务轮数以及协议兼容|通常先影响本次任务，计入的同类失败累计可停|
|C22|每个角色的时钟是否与轮数授权配套|通常先影响本次任务，计入的同类失败累计可停|

### C01　部署模式、节点和连接身份

**校验与判断**　通常先影响本次任务，计入的同类失败累计可停。

显式部署在生成任务书时检查，安装时重读配方再检查。下面各项如果在安装前才发现，一律先挡住本次安装。节点 ID 与机器地址用途不同，SSH 地址不能借别名误指别的主机。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`schema_version / mechanism`|部署协议与模式|协议 model-service-v1。模式 single、replicated、distributed 或 pd_disaggregated。PD 至少有 prefill、decode、router 三类服务。|
|`health_timeout_seconds`|健康检查秒数|默认 900，正有限数。nodes、services 必须均为非空对象列表。|
|`nodes[].id / host`|节点 ID 和主机名|ID 只含字母、数字、下划线或短横线且唯一。host 为非空无 NUL 文本。|
|`nodes[].transport`|执行方式|只接受 local、ssh。后者的 ssh.destination 必须指向声明主机，不得以短横线开头或含空白。ssh.port 默认 22，须为 1～65535 整数。|
|`nodes[].container`|运行容器|只允许 name、id、image。指定 ID 要 64 位小写十六进制。名称首位字母数字，后续允许字母数字、下划线、点和短横线。|

**本点源码**　`src/domain_agents/common/model_service/plan.py` 第 78～126 行

```python
def validate_plan(value, grant=None):
    if not isinstance(value, dict):
        raise PlanError("deployment must be an object")
    plan = copy.deepcopy(value)
    if set(plan) - {"schema_version", "mechanism", "lease_seconds", "health_timeout_seconds", "nodes", "services", "endpoint", "interconnect"}:
        raise PlanError("unknown deployment fields")
    if plan.get("schema_version") != "model-service-v1":
        raise PlanError("deployment.schema_version must be model-service-v1")
    if plan.get("mechanism") not in {"single", "replicated", "distributed", "pd_disaggregated"}:
        raise PlanError("unknown deployment mechanism")
    # Legacy lease fields are accepted for stored recipes; execution is unbounded.
    if plan.get("lease_seconds") is not None:
        number(plan["lease_seconds"], "lease_seconds")
    plan["lease_seconds"] = None
    number(plan.get("health_timeout_seconds", 900), "health_timeout_seconds")
    nodes = plan.get("nodes")
    services = plan.get("services")
    if not isinstance(nodes, list) or not nodes or not isinstance(services, list) or not services:
        raise PlanError("deployment requires nonempty nodes and services")
    ids, namespaces, assigned = set(), set(), {}
    for node in nodes:
        if not isinstance(node, dict):
            raise PlanError("nodes must contain objects")
        if set(node) - {"id", "host", "transport", "ssh", "container", "python", "serving_python", "workspace", "cards", "runtime_device_ids", "ports", "env", "model_path", "tools", "role", "npu", "memory_gb_per_card"}:
            raise PlanError("unknown node fields")
        key = text(node.get("id"), "node.id")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", key) or key in ids:
            raise PlanError("node IDs must be unique safe names")
        ids.add(key)
        host = text(node.get("host"), "node.host")
        if node.get("transport") not in {"local", "ssh"}:
            raise PlanError("node.transport must be local or ssh")
        if node["transport"] == "ssh":
            ssh = node.get("ssh", {})
            if not isinstance(ssh, dict) or set(ssh) - {"destination", "port"}:
                raise PlanError("ssh must contain destination/port only")
            destination = text(ssh.get("destination", host), "ssh.destination")
            if destination.startswith("-") or destination.split("@")[-1] != host or any(c.isspace() for c in destination):
                raise PlanError("SSH destination must identify the declared host; use ~/.ssh/config for credentials")
            port(ssh.get("port", 22))
        container = node.get("container")
        if container is not None:
            if not isinstance(container, dict) or set(container) - {"name", "id", "image"}:
                raise PlanError("container must contain name/id/image only")
            text(container.get("id") or container.get("name"), "container identity")
            if "id" in container and not re.fullmatch(r"[0-9a-f]{64}", container["id"]):
                raise PlanError("container.id must be a full immutable Docker ID")
            if "name" in container and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", container["name"]):
                raise PlanError("invalid Docker container name")
```

### C02　节点目录、Python、物理卡映射与预留端口

**校验与判断**　通常先影响本次任务，计入的同类失败累计可停。

serving_python 指服务实际使用的解释器，提供时须为绝对路径。通过路径格式检查并不证明容器里存在它。节点目录重叠会导致备份或临时文件互相污染，物理卡和容器内编号也不能错位。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`nodes[].python`、`nodes[].serving_python`|节点执行命令的解释器、专门用于模型服务的解释器|前者必须有非空文本，后者若声明必须是绝对路径。不能以空值占位。|
|`nodes[].workspace`|节点任务目录|独立绝对 POSIX 路径，含根在内至少 4 个路径段，无 ..。同一命名空间内不能相同或互相包含。|
|`nodes[].cards / runtime_device_ids`|物理卡和容器卡映射|各列表均为不重复的非负整数，一一对应，长度相等。同一主机不同节点不得重复占用物理卡。|
|`nodes[].ports`|预留端口|非空不重复列表，每项 1～65535 整数。tools 为工具名列表，每项非空字符串。指定 model_path 时为绝对路径。|

**本点源码**　`src/domain_agents/common/model_service/plan.py` 第 34～43 行

```python
def port(value):
    if type(value) is not int or not 1 <= value <= 65535:
        raise PlanError("port must be an integer in 1..65535")
    return value


def integers(values, name):
    if not isinstance(values, list) or any(type(v) is not int or v < 0 for v in values) or len(set(values)) != len(values):
        raise PlanError(f"{name}: expected unique nonnegative integer IDs")
    return values
```

**本点源码**　`src/domain_agents/common/model_service/plan.py` 第 127～159 行

```python
        text(node.get("python"), "node.python")
        if "serving_python" in node:
            if not PurePosixPath(text(node.get("serving_python"), "node.serving_python")).is_absolute():
                raise PlanError("node.serving_python must be an absolute target path")
        root = text(node.get("workspace"), "node.workspace")
        if not PurePosixPath(root).is_absolute() or len(PurePosixPath(root).parts) < 4 or ".." in PurePosixPath(root).parts:
            raise PlanError("node.workspace must be an absolute dedicated POSIX directory")
        namespace = (host, (container or {}).get("id") or (container or {}).get("name"))
        for other_ns, other_root in namespaces:
            if other_ns == namespace and (root == other_root or root.startswith(other_root.rstrip("/") + "/") or other_root.startswith(root.rstrip("/") + "/")):
                raise PlanError("node workspaces must not overlap in the same namespace")
        namespaces.add((namespace, root))
        cards = integers(node.get("cards"), "node.cards")
        if set(cards) & assigned.get(host, set()):
            raise PlanError("node bindings overlap physical cards")
        assigned.setdefault(host, set()).update(cards)
        runtime = integers(node.get("runtime_device_ids", cards), "runtime_device_ids")
        if len(cards) != len(runtime):
            raise PlanError("physical cards must map one-to-one to runtime IDs")
        node["runtime_device_ids"] = runtime
        ports = node.get("ports")
        if not isinstance(ports, list) or not ports or any(type(p) is not int for p in ports) or len(set(ports)) != len(ports):
            raise PlanError("each node must explicitly reserve ports")
        for entry in ports:
            port(entry)
        env_map(node.get("env", {}))
        if "model_path" in node:
            if not PurePosixPath(text(node["model_path"], "node.model_path")).is_absolute():
                raise PlanError("node.model_path must be an absolute target path")
        if "tools" in node and (not isinstance(node["tools"], list) or any(not isinstance(t, str) or not t for t in node["tools"])):
            raise PlanError("node.tools must be a string list")
    mapping = {n["id"]: n for n in nodes}
    service_ids, endpoints, roles = set(), set(), set()
```

### C03　服务资源、探活、依赖与公开端点

**校验与判断**　通常先影响本次任务，计入的同类失败累计可停。

服务不能脱离声明节点，端口不能跨服务冲突。健康检查不能探测另一服务的端口，依赖不能成环。PD 是预填充与解码分开部署，还必须有路由服务。安装目标的推导同样依赖这份计划。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`nodes[].env / services[].env`|启动环境|变量名非空、不含等号，值为字符串，均不含 NUL。不能注入 TUNER_DOMAIN_REAP_MARK、TUNER_SERVICE_TOKEN 或覆盖由配卡派生的 ASCEND_RT_VISIBLE_DEVICES、NPU_VISIBLE_DEVICES。|
|`services[].id / node / role`|服务 ID、所在节点 ID、职责|服务名按节点 ID 同样的字符规则且唯一。必须引用已声明节点，role 非空，每个节点至少承担一个服务。|
|`services[].argv / cwd`|实际启动命令和目录|非空参数列表，每项为无 NUL 非空字符串。非空工作目录须为绝对路径。|
|`services[].cards / ports`|服务占用资源|卡号是节点子集，端口非空且是节点预留的子集。同一主机端口不能多次占用。|
|`services[].readiness.kind`|服务就绪判据|http 的 url 必须用 http 和已声明端口。tcp 的 host 和 port 必须有效且端口已声明。command 要有效 argv。process 按进程检查。|
|`services[].depends_on`|依赖的服务 ID|字符串列表。未知依赖或依赖环导致无法分层启动。|
|`endpoint.service / host / port / model`|公共服务、主机、端口、模型名|service 引用存在服务，host、model 非空，port 属于其保留端口。interconnect 如提供，type 是互联类型，hccl 是可选通信库说明。|

**本点源码**　`src/domain_agents/common/model_service/plan.py` 第 46～75 行

```python
def env_map(values):
    if not isinstance(values, dict):
        raise PlanError("env must be a string map")
    for key, value in values.items():
        text(key, "env key")
        if "=" in key or not isinstance(value, str) or "\0" in value:
            raise PlanError("invalid environment variable")
        if key in {"TUNER_DOMAIN_REAP_MARK", "TUNER_SERVICE_TOKEN"}:
            raise PlanError("cannot supply process ownership variables")


def argv(values, name):
    if not isinstance(values, list) or not values:
        raise PlanError(f"{name}: expected a nonempty argv list")
    for value in values:
        text(value, name)


def layers(plan):
    pending = {s["id"]: set(s.get("depends_on", [])) for s in plan["services"]}
    done, result = set(), []
    while pending:
        ready = [key for key, deps in pending.items() if deps <= done]
        if not ready:
            raise PlanError("service dependencies contain a cycle or unknown service")
        result.append(ready)
        done.update(ready)
        for key in ready:
            del pending[key]
    return result
```

**本点源码**　`src/domain_agents/common/model_service/plan.py` 第 160～228 行

```python
    for service in services:
        if not isinstance(service, dict):
            raise PlanError("services must contain objects")
        if set(service) - {"id", "node", "role", "argv", "env", "cwd", "cards", "ports", "readiness", "depends_on"}:
            raise PlanError("unknown service fields")
        if service.get("cwd") is not None and (not isinstance(service["cwd"], str) or not PurePosixPath(service["cwd"]).is_absolute()):
            raise PlanError("service.cwd must be an absolute target path")
        key = text(service.get("id"), "service.id")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", key) or key in service_ids:
            raise PlanError("service IDs must be unique safe names")
        service_ids.add(key)
        if service.get("node") not in mapping:
            raise PlanError("service references an unknown node")
        node = mapping[service["node"]]
        roles.add(text(service.get("role"), "service.role"))
        argv(service.get("argv"), "service.argv")
        env_map(service.get("env", {}))
        for candidate in (node.get("env", {}), service.get("env", {})):
            if set(candidate) & {"ASCEND_RT_VISIBLE_DEVICES", "NPU_VISIBLE_DEVICES"}:
                raise PlanError("device visibility is derived from service.cards/runtime_device_ids")
        cards = integers(service.get("cards", node["cards"]), "service.cards")
        if not set(cards) <= set(node["cards"]):
            raise PlanError("service cards exceed node allocation")
        service["cards"] = cards
        requested = service.get("ports")
        if not isinstance(requested, list) or not requested or any(type(p) is not int for p in requested) or not set(requested) <= set(node["ports"]):
            raise PlanError("service ports must be explicit subsets of the node reservation")
        for reserved in requested:
            coordinate = (node["host"], reserved)
            if coordinate in endpoints:
                raise PlanError("services cannot share a host port")
            endpoints.add(coordinate)
        readiness = service.get("readiness")
        if not isinstance(readiness, dict) or readiness.get("kind") not in {"http", "tcp", "command", "process"}:
            raise PlanError("service.readiness requires http/tcp/command/process")
        if readiness["kind"] == "http":
            parsed = urlparse(text(readiness.get("url"), "readiness.url"))
            if parsed.scheme != "http" or parsed.port not in requested:
                raise PlanError("health HTTP URL must use a declared service port")
        if readiness["kind"] == "tcp":
            text(readiness.get("host"), "readiness.host")
            if port(readiness.get("port")) not in requested:
                raise PlanError("health TCP port must be declared")
        if readiness["kind"] == "command":
            argv(readiness.get("argv"), "readiness.argv")
        deps = service.get("depends_on", [])
        if not isinstance(deps, list) or any(not isinstance(v, str) for v in deps):
            raise PlanError("depends_on must be a list of service IDs")
    if {s["node"] for s in services} != set(mapping):
        raise PlanError("every declared node must participate in deployment")
    endpoint = plan.get("endpoint")
    if not isinstance(endpoint, dict) or endpoint.get("service") not in service_ids:
        raise PlanError("endpoint.service must identify the public API service")
    text(endpoint.get("host"), "endpoint.host")
    public = next(s for s in services if s["id"] == endpoint["service"])
    if port(endpoint.get("port")) not in public["ports"]:
        raise PlanError("endpoint.port must be reserved by the public service")
    if not isinstance(endpoint.get("model"), str) or not endpoint["model"]:
        raise PlanError("endpoint.model must identify the served model")
    if plan["mechanism"] == "pd_disaggregated" and not {"prefill", "decode", "router"} <= roles:
        raise PlanError("PD deployment requires explicit prefill, decode and router services")
    interconnect = plan.get("interconnect")
    if interconnect is not None:
        if not isinstance(interconnect, dict) or set(interconnect) - {"type", "hccl"}:
            raise PlanError("interconnect must contain type/hccl only")
        text(interconnect.get("type"), "interconnect.type")
        if interconnect.get("hccl") is not None:
            text(interconnect["hccl"], "interconnect.hccl")
    layers(plan)
```

### C04　父进程首先看任务书整体

**校验与判断**　通常先影响本次任务，计入的同类失败累计可停。

先更新预算控制对象，再核对标准字段。不是对象、缺顶层字段、旧字段、多出未认可字段都会有错误。必填项缺失时可能不再查内层，派发错误只展示前 6 条。修完一条后可能冒出另一条。

**本点源码**　`src/tuner/executors/domain.py` 第 834～847 行

```python
    brief = json.loads(json.dumps(brief))
    from tuner.budget import control
    budget = control(deps.run_dir, str(brief.get("domain") or ""))
    if budget is not None:
        brief["process"]["budget_control"] = budget
    errors = validate_domain_brief(brief, path="handoff_brief.json")
    if errors:
        return failed(
            "brief 不过词表门（生成面 bug——校验器会拒的件就不该派到 spawn；"
            "核对生成面的单源输入后重提）："
            + "；".join(f"{e.field}: {e.message}" for e in errors[:6]),
            ERROR_CONTRACT,
            metrics={"validation_errors": [f"{e.field}: {e.message}" for e in errors]},
        )
```

**本点源码**　`src/tuner/domains/handoff.py` 第 191～217 行

```python
    if not isinstance(data, dict):
        return [
            FieldError(
                path, "<root>", f"应为 JSON 对象，实际为 {type(data).__name__}"
            )
        ]

    for key in [
        k for k in data if k not in BRIEF_TOP_LEVEL and k not in _BRIEF_OPTIONAL_KEYS
    ]:
        errors.append(
            FieldError(
                path,
                key,
                "不在 brief 顶层词表内（顶层加键是契约变更，先过 schema 评审）",
            )
        )
    missing = [key for key in BRIEF_TOP_LEVEL if key not in data]
    for key in missing:
        errors.append(
            FieldError(path, key, "缺失（必填——十段各答一个不可合并的问题面）")
        )
    if missing:
        return errors  # 顶层缺段＝根因已点名，段内级联只会出噪音

    _check_meta(data, path=path, errors=errors)
    _check_identity(data["identity"], path=path, errors=errors)
```

**本点源码**　`src/tuner/domains/handoff.py` 第 237～241 行

```python
    _check_shared_evidence(data["shared_evidence"], path=path, errors=errors)
    _check_process(data["process"], path=path, errors=errors)
    if isinstance(data["process"], dict) and "round_budget" in data["process"] and data.get("schema_version") != "1.5":
        errors.append(FieldError(path, "schema_version", "round_budget requires brief schema 1.5"))
    return errors
```

### C05　子进程的类型和封闭字段规则

**校验与判断**　先影响子进程，再由父进程决定重试、拒收或阻塞。

Kernel 独立解析时会递归检查整个 JSON，包括允许自定义键的对象。非有限数、循环、非文本键、嵌套太深均拒绝。声明为封闭对象的地方，额外说明字段也会拒绝。下面同一套类型规则在返回结果和提案中再次使用，届时会挡在安装之前。

**本点源码**　`src/domain_agents/kernel/domain_contract.py` 第 27～50 行

```python
def _json(value, path: str, ancestors: set[int]) -> None:
    """Reject non-JSON inputs and non-finite numbers even inside open maps."""
    if value is None or type(value) in (str, bool, int):
        return
    if type(value) is float:
        if not math.isfinite(value):
            _fail(path, "expected finite number")
        return
    if type(value) not in (dict, list):
        _fail(path, "expected JSON value")
    if id(value) in ancestors:
        _fail(path, "cyclic JSON value")
    ancestors.add(id(value))
    try:
        if isinstance(value, dict):
            for key, item in value.items():
                if type(key) is not str:
                    _fail(path, "expected string object keys")
                _json(item, f"{path}.{key}", ancestors)
        else:
            for index, item in enumerate(value):
                _json(item, f"{path}[{index}]", ancestors)
    finally:
        ancestors.remove(id(value))
```

**本点源码**　`src/domain_agents/kernel/domain_contract.py` 第 53～71 行

```python
def _document(data, path: str) -> None:
    try:
        _json(data, path, set())
    except RecursionError as exc:
        raise ContractError(f"{path}: JSON nesting too deep") from exc


def _object(value, required: str, optional: str = "", *, path: str) -> dict:
    if type(value) is not dict:
        _fail(path, "expected object")
    needed = set(required.split())
    allowed = needed | set(optional.split())
    missing = needed - value.keys()
    unknown = value.keys() - allowed
    if missing:
        _fail(path, f"missing required keys: {', '.join(sorted(missing))}")
    if unknown:
        _fail(path, f"unknown keys: {', '.join(sorted(unknown))}")
    return value
```

### C06　文本、布尔值和数字能否混写

**校验与判断**　先影响子进程，再由父进程决定重试、拒收或阻塞。

默认字符串去空白后不能为空。只接受真正的整数时，2.0、文本“2”、true 都无法替代整数 2。允许 null 是允许明写空值，未必允许省略整个键。有限数不接受布尔值。

**本点源码**　`src/domain_agents/kernel/domain_contract.py` 第 74～104 行

```python
def _str(value, path: str, *, empty: bool = False) -> None:
    if type(value) is not str or (not empty and not value.strip()):
        _fail(path, "expected string" if empty else "expected nonempty string")


def _int(value, path: str, low: int = 0) -> None:
    if type(value) is not int or value < low:
        _fail(path, f"expected integer >= {low} (not bool)")


def _optional_int(value, path: str, low: int = 0) -> None:
    """``None``＝显式「不设上限」（租约/墙钟），其余照整数门校验。"""
    if value is None:
        return
    _int(value, path, low)


def _num(value, path: str, low=None) -> None:
    if type(value) not in (int, float):
        _fail(path, "expected finite number (not bool)")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite or (low is not None and value < low):
        _fail(path, f"expected finite number" + (f" >= {low}" if low is not None else ""))


def _bool(value, path: str) -> None:
    if type(value) is not bool:
        _fail(path, "expected boolean")
```

**本点源码**　`src/domain_agents/kernel/domain_contract.py` 第 107～131 行

```python
def _list(value, path: str, *, nonempty: bool = False) -> list:
    if type(value) is not list or (nonempty and not value):
        _fail(path, "expected " + ("nonempty " if nonempty else "") + "list")
    return value


def _strings(value, path: str, *, nonempty: bool = False, empty: bool = False) -> None:
    for index, item in enumerate(_list(value, path, nonempty=nonempty)):
        _str(item, f"{path}[{index}]", empty=empty)


def _map(value, path: str, *, nonempty: bool = False) -> None:
    if type(value) is not dict or (nonempty and not value):
        _fail(path, "expected " + ("nonempty " if nonempty else "") + "object")


def _enum(value, choices: tuple, path: str) -> None:
    if type(value) is not str or value not in choices:
        _fail(path, f"expected one of {choices}")


def _optional_strings(data: dict, keys: str, path: str, *, nullable: bool = False) -> None:
    for key in keys.split():
        if key in data and not (nullable and data[key] is None):
            _str(data[key], f"{path}.{key}")
```

### C07　任务归属、协议与周期

**校验与判断**　通常先影响本次任务，计入的同类失败累计可停。

通用规则先认注册域。子进程还要求路由恰好是 kernel。回到同一工作区续跑和进入新周期的 entry 不是一回事。父进程能过而子进程拒绝时按启动失败处理。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`schema_version`|任务书协议版本|字符串 1.4 或 1.5。有 process.round_budget 必须为 1.5。与结果版本号分开。|
|`brief_id`|本次任务书 ID|非空字符串。重试用它绑定原调用，F12 要求结果原样回显。|
|`run_id`|整个实验标识|非空字符串。用于关联运行目录和退出报告。|
|`domain`|注册的调优域|非空字符串，须在域词表中。Kernel 本地固定为 kernel，OptiX 使用 hyperparam。|
|`caller`|发起调优的调用方|非空字符串。|
|`entry`|首次进入还是再次进入|可省。仅 first 或 reloop。与进程崩溃后的 --resume 含义不同。|
|`cycle.macro_cycle`|域链大循环序号|非负整数，从 0 开始。|
|`cycle.round`|本域轮号|正整数，从 1 开始。与事件的顶层 round_no 区分。|

**本点源码**　`src/tuner/domains/handoff.py` 第 415～453 行

```python
    if data["schema_version"] not in (BRIEF_SCHEMA_VERSION, "1.5"):
        _err(
            errors,
            path,
            "schema_version",
            f"本脊柱只认 {BRIEF_SCHEMA_VERSION}（更版＝契约变更，须过 schema 评审），"
            f"实际为 {data['schema_version']!r}",
        )
    for key in ("brief_id", "run_id", "domain", "caller"):
        _check_str_at(data, key, where=path, errors=errors)
    # ``domain`` 填的是**槽位名**（注册清单键），不是相位名——词表取
    # DOMAIN_SLOT_NAMES。相位机退休的槽位（serving/framework）仍是合法键：
    # 历史 brief 与参考桩都用它；收窄到 DOMAIN_PHASE_NAMES 会把任务书词表绑死
    # 在相位表上（上游 aafcd981 退休 serving 后正是因此打红了 11 支契约测试）。
    from tuner.domains import DOMAIN_SLOT_NAMES

    valid_domains = tuple(dict.fromkeys((*DOMAIN_SLOT_NAMES, pm.KERNEL_SLOT_KEY)))
    if _is_str(data.get("domain")) and data["domain"] not in valid_domains:
        _err(
            errors,
            path,
            "domain",
            f"不在槧位词表内（域注册键或 \"kernel\"：{list(valid_domains)}）",
        )
    if "entry" in data and data["entry"] not in _ENTRY_VALUES:
        _err(
            errors,
            path,
            "entry",
            f"槽位调用形态词表为 first|reloop，实际为 {data['entry']!r}",
        )
    cycle = data["cycle"]
    if not isinstance(cycle, dict):
        _err(errors, path, "cycle", f"类型应为对象（宏周期号＋轮号），实际为 {type(cycle).__name__}")
        return
    _reject_unknown(cycle, _CYCLE_KEYS, where="cycle", errors=errors)
    _require(cycle, ("macro_cycle", "round"), where="cycle", errors=errors)
    _check_int_at(cycle, "macro_cycle", where="cycle", errors=errors, low=0)
    _check_int_at(cycle, "round", where="cycle", errors=errors, low=1)
```

**本点源码**　`src/domain_agents/kernel/domain_contract.py` 第 163～179 行

```python
def validate_brief(data: dict, *, expected_domain='kernel') -> None:
    """Validate one brief; routing expectations are local, not a slot registry."""
    _document(data, "brief")
    _object(data, "schema_version brief_id run_id domain cycle caller identity objective "
            "workload baseline_reference measurement_protocol resource_grant shared_evidence process",
            "entry", path="brief")
    _enum(data["schema_version"], ("1.4", "1.5"), "schema_version")
    for key in ("brief_id", "run_id", "domain", "caller"):
        _str(data[key], key)
    _str(expected_domain, "expected_domain")
    if data["domain"] != expected_domain:
        _fail("domain", f"expected {expected_domain} local routing")
    if "entry" in data:
        _enum(data["entry"], ("first", "reloop"), "entry")
    cycle = _object(data["cycle"], "macro_cycle round", path="cycle")
    _int(cycle["macro_cycle"], "cycle.macro_cycle")
    _int(cycle["round"], "cycle.round", 1)
```

### C08　模型与并行参数

**校验与判断**　通常先影响本次任务，计入的同类失败累计可停。

这里检查模型信息结构。权重目录与量化模型有效性另由装配步骤负责。0 可通过部分非负整数结构检查，并不代表实际部署能用这种并行度。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`identity.model.name`|模型名|非空字符串。F12 对应 model_name。|
|`identity.model.path`|模型权重位置|非空字符串。这里只验文本，不在此处逐个打开模型权重。|
|`identity.model.dtype`|计算或权重数据类型|可省，非空字符串。|
|`identity.model.quantization`|量化方式|可省可空，否则非空字符串。|
|`identity.model.parallelism`|并行度对象|可省可空。仅允许以下三个可选键。|
|`identity.model.parallelism.tp`|张量并行度|可省，非负整数。|
|`identity.model.parallelism.ep`|专家并行度|可省，非负整数。|
|`identity.model.parallelism.pp`|流水线并行度|可省，非负整数。|

**本点源码**　`src/tuner/domains/handoff.py` 第 469～486 行

```python
    model = group.get("model")
    if not isinstance(model, dict):
        _err(errors, path, "identity.model", "类型应为对象（模型身份）")
    else:
        _reject_unknown(model, _MODEL_KEYS, where="identity.model", errors=errors)
        _check_str_at(model, "name", where="identity.model", errors=errors)
        _check_str_at(model, "path", where="identity.model", errors=errors)
        _check_str_at(
            model, "dtype", where="identity.model", errors=errors, required=False
        )
        quantization = model.get("quantization")
        if quantization is not None and not _is_str(quantization):
            _err(
                errors,
                "identity.model",
                "quantization",
                f"应为 null 或非空字符串（量化态），实际为 {quantization!r}",
            )
```

**本点源码**　`src/tuner/domains/handoff.py` 第 493～511 行

```python
                    "parallelism",
                    f"类型应为对象（并行度），实际为 {type(parallelism).__name__}",
                )
            else:
                _reject_unknown(
                    parallelism,
                    _PARALLELISM_KEYS,
                    where="identity.model.parallelism",
                    errors=errors,
                )
                for key in ("tp", "ep", "pp"):
                    _check_int_at(
                        parallelism,
                        key,
                        where="identity.model.parallelism",
                        errors=errors,
                        low=0,
                        required=False,
                    )
```

**本点源码**　`src/domain_agents/kernel/domain_contract.py` 第 181～188 行

```python
    identity = _object(data["identity"], "model framework hardware", path="identity")
    model = _object(identity["model"], "name path", "dtype quantization parallelism", path="identity.model")
    _optional_strings(model, "name path dtype", "identity.model")
    _optional_strings(model, "quantization", "identity.model", nullable=True)
    if model.get("parallelism") is not None:
        parallel = _object(model["parallelism"], "", "tp ep pp", path="identity.model.parallelism")
        for key, value in parallel.items():
            _int(value, f"identity.model.parallelism.{key}")
```

### C09　框架名和框架版本

**校验与判断**　通常先影响本次任务，计入的同类失败累计可停。

四个版本的键各自独立，未知值写成字符串仍可过。Kernel 返回时只用其中的昇腾插件版本构造期望值。这是 GLM-4.5-Air 后续误拦的输入来源。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`identity.framework.name`|推理框架名|非空字符串，对应 framework_name。|
|`identity.framework.versions.vllm`|vLLM 主包版本|非空字符串。不能用这个值代替插件版本。|
|`identity.framework.versions.vllm_ascend`|Ascend 适配包版本|非空字符串。F12 唯一用于构造 framework_version 的版本字段。|
|`identity.framework.versions.torch_npu`|PyTorch NPU 扩展版本|非空字符串。|
|`identity.framework.versions.cann`|CANN 软件栈版本|非空字符串。|

**本点源码**　`src/tuner/domains/handoff.py` 第 513～546 行

```python
    framework = group.get("framework")
    if not isinstance(framework, dict):
        _err(errors, path, "identity.framework", "类型应为对象（框架身份）")
    else:
        _reject_unknown(
            framework, _FRAMEWORK_KEYS, where="identity.framework", errors=errors
        )
        _check_str_at(framework, "name", where="identity.framework", errors=errors)
        versions = framework.get("versions")
        if not isinstance(versions, dict):
            _err(
                errors,
                "identity.framework",
                "versions",
                f"类型应为对象（版本四键——单源抄送 env_versions.json），"
                f"实际为 {type(versions).__name__}",
            )
        else:
            _reject_unknown(
                versions,
                _VERSION_KEYS,
                where="identity.framework.versions",
                errors=errors,
            )
            _require(
                versions,
                ("vllm", "vllm_ascend", "torch_npu", "cann"),
                where="identity.framework.versions",
                errors=errors,
            )
            for key in ("vllm", "vllm_ascend", "torch_npu", "cann"):
                _check_str_at(
                    versions, key, where="identity.framework.versions", errors=errors
                )
```

**本点源码**　`src/domain_agents/kernel/domain_contract.py` 第 189～192 行

```python
    framework = _object(identity["framework"], "name versions", path="identity.framework")
    _str(framework["name"], "identity.framework.name")
    versions = _object(framework["versions"], "vllm vllm_ascend torch_npu cann", path="identity.framework.versions")
    _optional_strings(versions, "vllm vllm_ascend torch_npu cann", "identity.framework.versions")
```

### C10　硬件拓扑、机器、卡号和容器

**校验与判断**　通常先影响本次任务，计入的同类失败累计可停。

通用校验先查格式，子进程还会按主机查重，卡不能在同一主机重复。硬件清单是整批可见硬件，授权只能从中选取。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`identity.hardware.topology`|单机或多机拓扑说明|非空字符串。|
|`identity.hardware.nodes[]`|物理节点清单|非空对象列表。Kernel 禁止 host 重复。|
|`identity.hardware.nodes[].host`|主机标识|非空字符串。授权、身份回显均按此标识关联。|
|`identity.hardware.nodes[].role`|节点分工|非空字符串，例如 head。|
|`identity.hardware.nodes[].npu`|加速卡型号|非空字符串。|
|`identity.hardware.nodes[].cards[]`|该机可见物理卡号|非空列表，每项非负整数。Kernel 禁止同节点重复。回显要保持原顺序。|
|`identity.hardware.nodes[].memory_gb_per_card`|单卡内存 GB|可省，非负数。|
|`identity.hardware.nodes[].container`|容器身份|可省可空。image 为镜像名，name 为容器名，两者各自可省，提供时为非空字符串。|
|`identity.hardware.interconnect`|节点互联信息|可省可空。非空时 type 为必填非空字符串，hccl 为通信库信息，可省可空，否则非空字符串。|

**本点源码**　`src/tuner/domains/handoff.py` 第 560～576 行

```python
        nodes = hardware.get("nodes")
        if (
            not isinstance(nodes, list)
            or not nodes
            or any(not isinstance(n, dict) for n in nodes)
        ):
            _err(
                errors,
                "identity.hardware",
                "nodes",
                "应为非空的对象列表（v1.2④——单机＝恰一项，多机＝逐节点）",
            )
        else:
            for index, node in enumerate(nodes):
                _check_hardware_node(
                    node, where=f"identity.hardware.nodes[{index}]", errors=errors
                )
```

**本点源码**　`src/tuner/domains/handoff.py` 第 610～649 行

```python
def _check_hardware_node(node: dict, *, where: str, errors: list[FieldError]) -> None:
    """hardware.nodes[] 单节点：host/role/npu/cards（v1.2④——多机坐标的节点面）。

    npu/cards 从 hardware 层下放到节点层（单机＝恰一项节点携带全部）；容器面
    同步下放。旧 flat 形态（hardware.npu/hardware.cards）已废弃。
    """
    _reject_unknown(node, _NODE_KEYS, where=where, errors=errors)
    _check_str_at(node, "host", where=where, errors=errors)
    _check_str_at(node, "role", where=where, errors=errors)
    _check_str_at(node, "npu", where=where, errors=errors)
    _check_cards(node.get("cards"), where=where, errors=errors)
    _check_num_at(
        node,
        "memory_gb_per_card",
        where=where,
        errors=errors,
        low=0,
        required=False,
    )
    container = node.get("container")
    if container is not None:
        if not isinstance(container, dict):
            _err(
                errors,
                where,
                "container",
                f"类型应为对象（容器面），实际为 {type(container).__name__}",
            )
        else:
            _reject_unknown(
                container, _CONTAINER_KEYS, where=f"{where}.container", errors=errors
            )
            for key in ("image", "name"):
                _check_str_at(
                    container,
                    key,
                    where=f"{where}.container",
                    errors=errors,
                    required=False,
                )
```

**本点源码**　`src/domain_agents/kernel/domain_contract.py` 第 134～149 行

```python
def _nodes(value, path: str, *, hardware: bool = False) -> None:
    for index, node in enumerate(_list(value, path, nonempty=True)):
        where = f"{path}[{index}]"
        _object(node, "host cards role npu" if hardware else "host cards",
                "memory_gb_per_card container" if hardware else "", path=where)
        _str(node["host"], where + ".host")
        for i, card in enumerate(_list(node["cards"], where + ".cards", nonempty=True)):
            _int(card, f"{where}.cards[{i}]")
        if hardware:
            for key in ("role", "npu"):
                _str(node[key], f"{where}.{key}")
            if "memory_gb_per_card" in node:
                _num(node["memory_gb_per_card"], where + ".memory_gb_per_card", 0)
            if node.get("container") is not None:
                container = _object(node["container"], "", "image name", path=where + ".container")
                _optional_strings(container, "image name", where + ".container")
```

**本点源码**　`src/domain_agents/kernel/domain_contract.py` 第 193～200 行

```python
    hardware = _object(identity["hardware"], "topology nodes", "interconnect", path="identity.hardware")
    # Upstream validates topology/framework/metric/op as strings, not new enums.
    _str(hardware["topology"], "identity.hardware.topology")
    _nodes(hardware["nodes"], "identity.hardware.nodes", hardware=True)
    if hardware.get("interconnect") is not None:
        interconnect = _object(hardware["interconnect"], "type", "hccl", path="identity.hardware.interconnect")
        _str(interconnect["type"], "identity.hardware.interconnect.type")
        _optional_strings(interconnect, "hccl", "identity.hardware.interconnect", nullable=True)
```

**本点源码**　`src/domain_agents/kernel/context.py` 第 53～58 行

```python
        hardware = brief["identity"]["hardware"]
        hosts = {}
        for node in hardware["nodes"]:
            if node["host"] in hosts or len(node["cards"]) != len(set(node["cards"])):
                raise ContractError("hardware nodes/cards must not contain duplicates")
            hosts[node["host"]] = set(node["cards"])
```

### C11　优化目标、约束与时延上限

**校验与判断**　通常先影响本次任务，计入的同类失败累计可停。

声明了具体数值目标时必须能读取指标、比较关系和阈值。时延只认首 token 和后续每 token 两条轴，单位毫秒，不能为零。普通 Kernel 生成路径传空时延表。这些是配置语义检查，不会用返回的收益数字直接决定是否安装。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`objective.user_goal.declared`|用户是否明确指定数值目标|布尔值。true 时下三项同时必填。false 时可省，Kernel 仍检查已提供的值。|
|`objective.user_goal.metric`|考核指标名|非空字符串。|
|`objective.user_goal.op`|目标比较运算符|非空字符串。这层未限定具体操作符集合。|
|`objective.user_goal.value`|目标阈值|非负数。|
|`objective.maximize`|要最大化的指标|非空字符串。|
|`objective.constraints.golden_pass_required`|是否要求通过精度对照|布尔值，不能用 0、1 或字符串代替。|
|`objective.constraints.no_regression_axes`|不允许退化的指标列表|列表，Kernel 逐项要求非空字符串。|
|`objective.constraints.forbidden_changes`|禁止修改的项目|列表，Kernel 逐项要求非空字符串。|
|`objective.constraints.latency_slo`|时延上限，毫秒|对象，可为空。只允许 ttft（首 token 时延）和 tpot（每个输出 token 时延），各自可省，出现时必须是正数。|

**本点源码**　`src/tuner/domains/handoff.py` 第 672～716 行

```python
        _reject_unknown(
            user_goal, _USER_GOAL_KEYS, where="objective.user_goal", errors=errors
        )
        _check_bool_at(
            user_goal, "declared", where="objective.user_goal", errors=errors
        )
        if user_goal.get("declared") is True:
            # 已声明：判式三键全必填
            _require(
                user_goal,
                ("metric", "op", "value"),
                where="objective.user_goal",
                errors=errors,
            )
            _check_str_at(
                user_goal, "metric", where="objective.user_goal", errors=errors
            )
            _check_str_at(user_goal, "op", where="objective.user_goal", errors=errors)
            _check_num_at(
                user_goal,
                "value",
                where="objective.user_goal",
                errors=errors,
                low=0,
            )

    _check_str_at(group, "maximize", where="objective", errors=errors)

    constraints = group.get("constraints")
    if not isinstance(constraints, dict):
        _err(errors, "objective", "constraints", "类型应为对象（硬约束组）")
    else:
        _reject_unknown(
            constraints, _CONSTRAINTS_KEYS, where="objective.constraints", errors=errors
        )
        _check_bool_at(
            constraints,
            "golden_pass_required",
            where="objective.constraints",
            errors=errors,
        )
        for key in ("no_regression_axes", "forbidden_changes"):
            _check_list_at(
                constraints, key, where="objective.constraints", errors=errors
            )
```

**本点源码**　`src/tuner/domains/handoff.py` 第 728～758 行

```python
    if slo is None:
        _err(errors, where, "latency_slo", "缺失（必填；未声明写空对象 {}）")
        return
    if not isinstance(slo, dict):
        _err(
            errors,
            where,
            "latency_slo",
            f"类型应为对象（轴→毫秒上限），实际为 {type(slo).__name__}",
        )
        return
    for axis, limit in slo.items():
        if axis not in _LATENCY_SLO_AXES:
            _err(
                errors,
                where,
                f"latency_slo.{axis}",
                f"轴名不在词表内（可选：{sorted(_LATENCY_SLO_AXES)}）",
            )
            continue
        if isinstance(limit, bool) or not isinstance(limit, (int, float)):
            _err(
                errors,
                where,
                f"latency_slo.{axis}",
                f"类型应为数值（毫秒），实际为 {type(limit).__name__}",
            )
        elif float(limit) <= 0:
            _err(
                errors, where, f"latency_slo.{axis}", f"应为正数，实际为 {limit}"
            )
```

**本点源码**　`src/domain_agents/kernel/domain_contract.py` 第 152～160 行

```python
def _validate_user_goal(value, path: str) -> None:
    _object(value, "declared", "metric op value", path=path)
    _bool(value["declared"], path + ".declared")
    if value["declared"]:
        _object(value, "declared metric op value", path=path)
    # Optional predicate fields still have types when declared=false.
    _optional_strings(value, "metric op", path)
    if "value" in value:
        _num(value["value"], path + ".value", 0)
```

**本点源码**　`src/domain_agents/kernel/domain_contract.py` 第 202～220 行

```python
    objective = _object(data["objective"], "user_goal maximize constraints", path="objective")
    _validate_user_goal(objective["user_goal"], "objective.user_goal")
    _str(objective["maximize"], "objective.maximize")
    constraints = _object(objective["constraints"],
                          "golden_pass_required no_regression_axes forbidden_changes latency_slo",
                          path="objective.constraints")
    _bool(constraints["golden_pass_required"], "objective.constraints.golden_pass_required")
    for key in ("no_regression_axes", "forbidden_changes"):
        _strings(constraints[key], f"objective.constraints.{key}")
    # v1.4 latency_slo: absolute latency ceilings {axis: ms}; empty = undeclared.
    # Axis vocabulary is closed upstream; a limit we cannot read as a positive
    # number would silently drop the user's SLO, so reject it here too.
    slo = constraints["latency_slo"]
    _map(slo, "objective.constraints.latency_slo")
    for axis, limit in slo.items():
        _enum(axis, ("ttft", "tpot"), "objective.constraints.latency_slo axis")
        _num(limit, f"objective.constraints.latency_slo.{axis}", 0)
        if limit <= 0:  # a zero ceiling is not a ceiling (upstream requires > 0)
            _fail(f"objective.constraints.latency_slo.{axis}", "expected positive ms")
```

### C12　负载长度、并发与比较锚点

**校验与判断**　通常先影响本次任务，计入的同类失败累计可停。

通用和本地的结构检查允许非负值。配方已经冻结时还要与实际规格比对，填成 0 并不能通过所有步骤。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`workload.isl`|输入序列长度|非负整数。|
|`workload.osl`|输出序列长度|非负整数。|
|`workload.conc`|请求并发度|非负整数。|
|`workload.dataset_ref`|数据集引用|可省，非空字符串。|
|`workload.anchor_point`|对比负载的锚点名称|可省，非空字符串。|

**本点源码**　`src/tuner/domains/handoff.py` 第 764～773 行

```python
def _check_workload(group: Any, *, path: str, errors: list[FieldError]) -> None:
    """workload：单一源——抄 resolved.json 的负载口径三件套，不另立。"""
    if not isinstance(group, dict):
        _err(errors, path, "workload", f"类型应为对象，实际为 {type(group).__name__}")
        return
    _reject_unknown(group, _WORKLOAD_KEYS, where="workload", errors=errors)
    for key in ("isl", "osl", "conc"):
        _check_int_at(group, key, where="workload", errors=errors, low=0)
    for key in ("dataset_ref", "anchor_point"):
        _check_str_at(group, key, where="workload", errors=errors, required=False)
```

**本点源码**　`src/domain_agents/kernel/domain_contract.py` 第 221～224 行

```python
    workload = _object(data["workload"], "isl osl conc", "dataset_ref anchor_point", path="workload")
    for key in ("isl", "osl", "conc"):
        _int(workload[key], f"workload.{key}")
    _optional_strings(workload, "dataset_ref anchor_point", "workload")
```

### C13　生效配置、基线指标和证据

**校验与判断**　通常先影响本次任务，计入的同类失败累计可停。

只有 Kernel、空指标对象、目标正好为未声明三者同时满足，通用层才放宽空指标。多写一个目标说明可能改变这个判断。本地层只要求指标是对象。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`baseline_reference.effective_config.serving_flags`|基线实际起服参数|对象，允许空对象。|
|`baseline_reference.effective_config.env`|生效环境变量|对象，允许空对象。|
|`baseline_reference.effective_config.launch_recipe`|生效配方路径|非空字符串，E01、E05 解析后必须等于只读路径或位于其下。|
|`baseline_reference.effective_config.code_edits`|已有代码改动|列表，Kernel 逐项要求对象。|
|`baseline_reference.metrics`|性能基准值集合|Tuner 通常要求非空对象。仅 domain=kernel 且 user_goal 恰为 {"declared":false} 时允许空对象。|
|`baseline_reference.noise_band_pct`|基准噪声带宽百分比|非负数，不接受负值。|
|`baseline_reference.artifacts_dir`|基线证据目录|非空字符串。|

**本点源码**　`src/tuner/domains/handoff.py` 第 220～228 行

```python
    baseline = data["baseline_reference"]
    allow_empty_metrics = (
        data["domain"] == "kernel"
        and isinstance(baseline, dict)
        and baseline.get("metrics") == {}
        and isinstance(data["objective"], dict)
        and data["objective"].get("user_goal") == {"declared": False}
    )
    _check_baseline_reference(baseline, path=path, errors=errors, allow_empty_metrics=allow_empty_metrics)
```

**本点源码**　`src/tuner/domains/handoff.py` 第 800～852 行

```python
    effective = group.get("effective_config")
    if not isinstance(effective, dict):
        _err(
            errors,
            "baseline_reference",
            "effective_config",
            "类型应为对象（完整生效面）",
        )
    else:
        _reject_unknown(
            effective,
            _EFFECTIVE_KEYS,
            where="baseline_reference.effective_config",
            errors=errors,
        )
        _require(
            effective,
            ("serving_flags", "env", "launch_recipe", "code_edits"),
            where="baseline_reference.effective_config",
            errors=errors,
        )
        _check_dict_at(
            effective,
            "serving_flags",
            where="baseline_reference.effective_config",
            errors=errors,
            allow_empty=True,
        )
        _check_dict_at(
            effective,
            "env",
            where="baseline_reference.effective_config",
            errors=errors,
            allow_empty=True,
        )
        _check_str_at(
            effective,
            "launch_recipe",
            where="baseline_reference.effective_config",
            errors=errors,
        )
        _check_list_at(
            effective,
            "code_edits",
            where="baseline_reference.effective_config",
            errors=errors,
        )

    _check_dict_at(group, "metrics", where="baseline_reference", errors=errors, allow_empty=allow_empty_metrics)
    _check_num_at(
        group, "noise_band_pct", where="baseline_reference", errors=errors, low=0
    )
    _check_str_at(group, "artifacts_dir", where="baseline_reference", errors=errors)
```

**本点源码**　`src/domain_agents/kernel/domain_contract.py` 第 226～238 行

```python
    baseline = _object(data["baseline_reference"], "effective_config metrics noise_band_pct artifacts_dir launch",
                       path="baseline_reference")
    effective = _object(baseline["effective_config"], "serving_flags env launch_recipe code_edits",
                        path="baseline_reference.effective_config")
    for key in ("serving_flags", "env"):
        _map(effective[key], f"baseline_reference.effective_config.{key}")
    _str(effective["launch_recipe"], "baseline_reference.effective_config.launch_recipe")
    for i, edit in enumerate(_list(effective["code_edits"], "baseline_reference.effective_config.code_edits")):
        _map(edit, f"baseline_reference.effective_config.code_edits[{i}]")
    # metrics 允许为空表：上游（tuner）未传基线时，domain 在 setup 自测（measured_fresh）。
    _map(baseline["metrics"], "baseline_reference.metrics")
    _num(baseline["noise_band_pct"], "baseline_reference.noise_band_pct", 0)
    _str(baseline["artifacts_dir"], "baseline_reference.artifacts_dir")
```

### C14　实际起服命令、环境与部署描述

**校验与判断**　通常先影响本次任务，计入的同类失败累计可停。

检查参数列表、环境、配方引用和可选多节点描述。这里通过不等于已经在每个节点执行过解释器，也不证明服务可以成功启动。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`baseline_reference.launch.argv`|复现起服的命令和参数|非空字符串列表，不接受整段命令字符串。|
|`baseline_reference.launch.env`|复现起服时的环境|对象，允许空对象。|
|`baseline_reference.launch.recipe_ref`|实际部署配方文件|非空字符串。G01～G12 会打开文件并从中确定目标节点和 Python。|
|`baseline_reference.launch.multi_node`|多节点启动描述|可省可空。mechanism 为非空机制名，workers 为非空的工作节点列表。|

**本点源码**　`src/tuner/domains/handoff.py` 第 855～925 行

```python
    launch = group.get("launch")
    if not isinstance(launch, dict):
        _err(
            errors,
            "baseline_reference",
            "launch",
            "类型应为对象（v1.2①——完整可复现起服面）",
        )
    else:
        _reject_unknown(
            launch, _LAUNCH_KEYS, where="baseline_reference.launch", errors=errors
        )
        _check_list_at(
            launch,
            "argv",
            where="baseline_reference.launch",
            errors=errors,
            allow_empty=False,
        )
        if isinstance(launch.get("argv"), list) and any(
            not isinstance(a, str) for a in launch["argv"]
        ):
            _err(
                errors,
                "baseline_reference.launch",
                "argv",
                "应为字符串列表（起服命令行——冻结件解析产物）",
            )
        _check_dict_at(
            launch,
            "env",
            where="baseline_reference.launch",
            errors=errors,
            allow_empty=True,
        )
        _check_str_at(
            launch,
            "recipe_ref",
            where="baseline_reference.launch",
            errors=errors,
        )
        multi_node = launch.get("multi_node")
        if multi_node is not None:
            if not isinstance(multi_node, dict):
                _err(
                    errors,
                    "baseline_reference.launch",
                    "multi_node",
                    f"应为 null（单机）或对象（多机起服面），实际为 "
                    f"{type(multi_node).__name__}",
                )
            else:
                _reject_unknown(
                    multi_node,
                    _MULTI_NODE_KEYS,
                    where="baseline_reference.launch.multi_node",
                    errors=errors,
                )
                _check_str_at(
                    multi_node,
                    "mechanism",
                    where="baseline_reference.launch.multi_node",
                    errors=errors,
                )
                _check_list_at(
                    multi_node,
                    "workers",
                    where="baseline_reference.launch.multi_node",
                    errors=errors,
                    allow_empty=False,
                )
```

**本点源码**　`src/domain_agents/kernel/domain_contract.py` 第 239～246 行

```python
    launch = _object(baseline["launch"], "argv env recipe_ref", "multi_node", path="baseline_reference.launch")
    _strings(launch["argv"], "baseline_reference.launch.argv", nonempty=True, empty=True)
    _map(launch["env"], "baseline_reference.launch.env")
    _str(launch["recipe_ref"], "baseline_reference.launch.recipe_ref")
    if launch.get("multi_node") is not None:
        multi = _object(launch["multi_node"], "mechanism workers", path="baseline_reference.launch.multi_node")
        _str(multi["mechanism"], "baseline_reference.launch.multi_node.mechanism")
        _list(multi["workers"], "baseline_reference.launch.multi_node.workers", nonempty=True)
```

### C15　评分方式、测量次数和评测规格引用

**校验与判断**　通常先影响本次任务，计入的同类失败累计可停。

通用层区分直接传参数与引用冻结文件。带 spec_file 时检查工具、版本和引用结构。对字段形式的认可不能替代读取并验证文件内容。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`measurement_protocol.scoring`|指标计分方式|非空字符串。|
|`measurement_protocol.warmup_runs`|预热次数|非负整数。|
|`measurement_protocol.measure_runs`|正式测量次数|正整数。|
|`measurement_protocol.golden_check`|是否执行精度测量|布尔值。|
|`measurement_protocol.note`|测量说明|可省，非空字符串。|
|`measurement_protocol.bench_protocol.tool`|评测工具名|非空字符串。没有 spec_file 时允许内联口径。|
|`measurement_protocol.bench_protocol.tool_version`|工具版本|引用文件时必填非空字符串。此模式仅允许 tool、tool_version、spec_file。|
|`measurement_protocol.bench_protocol.spec_file.path`|冻结的 bench_spec.json 路径|引用对象必须有 path 和 sha256 两个非空字符串，不接受其他键。|
|`measurement_protocol.bench_protocol.spec_file.sha256`|该文件的内容摘要|通用检查要求非空字符串。后置验证冻结输入时还会核对文件字节摘要。|

**本点源码**　`src/tuner/domains/handoff.py` 第 941～960 行

```python
    where = "measurement_protocol.bench_protocol"
    if not isinstance(value, dict):
        _err(errors, where, "bench_protocol", "类型应为对象（量具口径）")
        return
    if "spec_file" not in value:
        _check_str_at(value, "tool", where=where, errors=errors)
        return
    _reject_unknown(value, _BENCH_PROTOCOL_REF_KEYS, where=where, errors=errors)
    _require(value, ("tool", "tool_version", "spec_file"), where=where, errors=errors)
    _check_str_at(value, "tool", where=where, errors=errors)
    _check_str_at(value, "tool_version", where=where, errors=errors)
    spec_file = value.get("spec_file")
    file_where = f"{where}.spec_file"
    if not isinstance(spec_file, dict):
        _err(errors, where, "spec_file", "类型应为对象（{path, sha256}）")
        return
    _reject_unknown(spec_file, _SPEC_FILE_KEYS, where=file_where, errors=errors)
    _require(spec_file, ("path", "sha256"), where=file_where, errors=errors)
    _check_str_at(spec_file, "path", where=file_where, errors=errors)
    _check_str_at(spec_file, "sha256", where=file_where, errors=errors)
```

**本点源码**　`src/tuner/domains/handoff.py` 第 967～990 行

```python
    if not isinstance(group, dict):
        _err(
            errors,
            path,
            "measurement_protocol",
            f"类型应为对象，实际为 {type(group).__name__}",
        )
        return
    _reject_unknown(group, _PROTOCOL_KEYS, where="measurement_protocol", errors=errors)

    _check_str_at(group, "scoring", where="measurement_protocol", errors=errors)
    _check_int_at(
        group, "warmup_runs", where="measurement_protocol", errors=errors, low=0
    )
    _check_int_at(
        group, "measure_runs", where="measurement_protocol", errors=errors, low=1
    )
    _check_bool_at(
        group, "golden_check", where="measurement_protocol", errors=errors
    )
    _check_bench_protocol(group.get("bench_protocol"), errors=errors)
    _check_str_at(
        group, "note", where="measurement_protocol", errors=errors, required=False
    )
```

**本点源码**　`src/domain_agents/kernel/domain_contract.py` 第 248～255 行

```python
    protocol = _object(data["measurement_protocol"], "scoring warmup_runs measure_runs golden_check bench_protocol",
                       "note", path="measurement_protocol")
    _str(protocol["scoring"], "measurement_protocol.scoring")
    _int(protocol["warmup_runs"], "measurement_protocol.warmup_runs")
    _int(protocol["measure_runs"], "measurement_protocol.measure_runs", 1)
    _bool(protocol["golden_check"], "measurement_protocol.golden_check")
    _map(protocol["bench_protocol"], "measurement_protocol.bench_protocol", nonempty=True)
    _optional_strings(protocol, "note", "measurement_protocol")
```

### C16　授权主体、端口和租期

**校验与判断**　通常先影响本次任务，计入的同类失败累计可停。

通用层拒绝空授权。Kernel 本地的授权字段集合更窄。典型差异是 listed 在通用层可过，本地却不接收 port_policy 这个键。所以通过第一层仍可能启动失败。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`resource_grant`|借用资源的凭证|Tuner 必须收到对象。Kernel 独立形状检查允许 null，但不能据此跳过 Tuner 授权。|
|`resource_grant.nodes[].host`|获准使用的主机|非空列表中每项仅含 host、cards。host 为非空字符串。Kernel 要求来自硬件清单且不重复。|
|`resource_grant.nodes[].cards[]`|允许使用的卡号|非空非负整数列表。Kernel 要求同机卡号唯一且为硬件卡号的子集。|
|`resource_grant.service_ports.<host>[]`|主机允许使用的端口|非空映射。主机键非空，值为非空非负整数列表。Kernel 禁止引用未授权主机。实际端口范围见 C01～C03。|
|`resource_grant.port_policy`|端口授权模式|Tuner 可省，否则 listed 或 all。all 仅 hyperparam。Kernel 自身允许键集合不含 port_policy，即便 listed 也可能在 E01 被拒。|
|`resource_grant.lease_window_s`|凭证上的租期秒数|可省可空，否则正整数。和 spawn 参数中的同名字段分开检查。|
|`resource_grant.ownership`|服务所有权说明|非空字符串。|
|`resource_grant.release_terms`|交还服务、卡和端口的要求|非空字符串。|
|`resource_grant.self_test`|域内自测的用途说明|非空字符串。|

**本点源码**　`src/tuner/domains/handoff.py` 第 1005～1028 行

```python
    if grant is None:
        _err(
            errors,
            path,
            "resource_grant",
            "缺席（必填）——所有 agent 均为租借型，任务书必须带卡/端口/租期",
        )
        return
    if not isinstance(grant, dict):
        _err(
            errors,
            path,
            "resource_grant",
            f"应为租借凭证对象，实际为 {type(grant).__name__}",
        )
        return
    _reject_unknown(grant, _GRANT_KEYS, where="resource_grant", errors=errors)
    _require(
        grant,
        ("nodes", "service_ports", "ownership", "release_terms", "self_test"),
        where="resource_grant",
        errors=errors,
    )
    nodes = grant.get("nodes")
```

**本点源码**　`src/tuner/domains/handoff.py` 第 1041～1076 行

```python
        for index, node in enumerate(nodes):
            where = f"resource_grant.nodes[{index}]"
            _reject_unknown(node, _GRANT_NODE_KEYS, where=where, errors=errors)
            _check_str_at(node, "host", where=where, errors=errors)
            _check_cards(node.get("cards"), where=where, errors=errors)
    ports = grant.get("service_ports")
    if not isinstance(ports, dict) or not ports:
        _err(
            errors,
            "resource_grant",
            "service_ports",
            "应为非空的对象（v1.2④——逐节点 {host: [port, …]}）",
        )
    else:
        for host, host_ports in ports.items():
            if not _is_str(host) or not isinstance(host_ports, list) or not host_ports or any(
                isinstance(p, bool) or not isinstance(p, int) or p < 0
                for p in host_ports
            ):
                _err(
                    errors,
                    "resource_grant",
                    "service_ports",
                    f"键 {host!r} 应映射非空的非负整数端口列表",
                )
    _check_int_at(
        grant,
        "lease_window_s",
        where="resource_grant",
        errors=errors,
        low=1,
        required=False,
        allow_none=True,
    )
    for key in ("ownership", "release_terms", "self_test"):
        _check_str_at(grant, key, where="resource_grant", errors=errors)
```

**本点源码**　`src/tuner/domains/handoff.py` 第 231～236 行

```python
    grant = data["resource_grant"]
    if isinstance(grant, dict) and "port_policy" in grant:
        if grant["port_policy"] not in ("listed", "all"):
            errors.append(FieldError(path, "resource_grant.port_policy", "应为 listed 或 all"))
        if grant["port_policy"] == "all" and data.get("domain") != "hyperparam":
            errors.append(FieldError(path, "resource_grant.port_policy", "all 仅允许用于 hyperparam"))
```

**本点源码**　`src/domain_agents/kernel/domain_contract.py` 第 256～266 行

```python
    grant = data["resource_grant"]
    if grant is not None:
        _object(grant, "nodes service_ports ownership release_terms self_test", "lease_window_s", path="resource_grant")
        _nodes(grant["nodes"], "resource_grant.nodes")
        _map(grant["service_ports"], "resource_grant.service_ports", nonempty=True)
        for host, ports in grant["service_ports"].items():
            _str(host, "resource_grant.service_ports host")
            for i, port in enumerate(_list(ports, f"resource_grant.service_ports.{host}", nonempty=True)):
                _int(port, f"resource_grant.service_ports.{host}[{i}]")
        _optional_int(grant.get("lease_window_s"), "resource_grant.lease_window_s", 1)
        _optional_strings(grant, "ownership release_terms self_test", "resource_grant")
```

### C17　授权资源是否越界

**校验与判断**　先影响子进程，再由父进程决定重试、拒收或阻塞。

逐台核对授权主机存在且唯一，授权卡是硬件卡的无重复子集，端口表不能另指未授权主机。授权不要求覆盖全部硬件，但返回身份清单按完整硬件比较。两处混用会拒收。

**本点源码**　`src/domain_agents/kernel/context.py` 第 54～69 行

```python
        hosts = {}
        for node in hardware["nodes"]:
            if node["host"] in hosts or len(node["cards"]) != len(set(node["cards"])):
                raise ContractError("hardware nodes/cards must not contain duplicates")
            hosts[node["host"]] = set(node["cards"])
        grant = brief["resource_grant"]
        if grant:
            seen = set()
            for node in grant["nodes"]:
                host, cards = node["host"], node["cards"]
                if (host in seen or host not in hosts or not set(cards).issubset(hosts[host])
                        or len(cards) != len(set(cards))):
                    raise ContractError("resource grant must be a unique subset of hardware nodes/cards")
                seen.add(host)
            if not set(grant["service_ports"]).issubset(seen):
                raise ContractError("service_ports references an ungranted node")
```

### C18　共享证据、工作目录与只读范围字段

**校验与判断**　通常先影响本次任务，计入的同类失败累计可停。

先检查字符串和列表的形式。Kernel 还会把路径解析成真实位置。空字符串列表元素和本身为空的列表要分开。通用层部分位置只检查元素类型，子进程要求非空文本。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`shared_evidence.prior_artifacts[]`|允许引用的已有证据|列表，可为空。Kernel 各元素须为非空路径串。|
|`process.workspace_dir`|角色专用工作区|非空字符串。Kernel 解析真实路径后必须是 run 根目录的严格子目录。|
|`process.result_path`|最终结果写入位置|非空字符串。Kernel 要求在工作区内，不能与只读区重叠。|
|`process.evidence_dir`|交付证据根目录|可省，默认工作区下 evidence。指定时为非空字符串，受同一写入边界约束。|
|`process.scratch_dir`|临时文件根目录|可省，默认工作区下 scratch。路径要求同上。|
|`process.read_only_paths[]`|不能覆盖的输入路径|字符串列表。Kernel 要求元素非空，拒绝写入只读路径、其子目录或包含它的父目录。|
|`process.prior_state`|上次私有状态引用|可省可空，否则非空字符串。|
|`process.deadline_wall_clock_s`|兼容的墙钟期限字段|可省可空，否则正整数。是否实际设置超时另看 E09。|

**本点源码**　`src/tuner/domains/handoff.py` 第 1104～1116 行

```python
    artifacts = group.get("prior_artifacts")
    if not isinstance(artifacts, list) or any(
        not isinstance(p, str) for p in artifacts
    ):
        _err(
            errors,
            "shared_evidence",
            "prior_artifacts",
            "应为字符串列表（上一轮产物件路径；首轮＝空数组）",
        )


# ---------------------------------------------------------------- process
```

**本点源码**　`src/tuner/domains/handoff.py` 第 1142～1164 行

```python
    _check_str_at(group, "workspace_dir", where="process", errors=errors)
    for key in ("scratch_dir", "evidence_dir"):
        _check_str_at(group, key, where="process", errors=errors, required=False)
    _check_str_at(group, "result_path", where="process", errors=errors)
    read_only = group.get("read_only_paths")
    if not isinstance(read_only, list) or any(
        not isinstance(p, str) for p in read_only
    ):
        _err(
            errors,
            "process",
            "read_only_paths",
            "类型应为字符串列表（读侧边界白名单）",
        )
    _check_int_at(
        group,
        "deadline_wall_clock_s",
        where="process",
        errors=errors,
        low=1,
        required=False,
        allow_none=True,
    )
```

**本点源码**　`src/tuner/domains/handoff.py` 第 1173～1183 行

```python
    prior_state = group.get("prior_state")
    if prior_state is not None and not _is_str(prior_state):
        _err(
            errors,
            "process",
            "prior_state",
            f"续跑指针应为 null（首轮）或非空字符串（上一轮 result.json 路径"
            f"——五裁①后插件自管记忆，脊柱只转写指针不转写内容），"
            f"实际为 {type(prior_state).__name__}",
        )
    _check_time_budget(group, errors=errors)
```

**本点源码**　`src/domain_agents/kernel/domain_contract.py` 第 267～271 行

```python
    shared = _object(data["shared_evidence"], "prior_artifacts", path="shared_evidence")
    _strings(shared["prior_artifacts"], "shared_evidence.prior_artifacts")
    process = _object(data["process"],
                      "workspace_dir result_path read_only_paths budget time_budget",
                      "scratch_dir evidence_dir prior_state round_budget budget_control deadline_wall_clock_s", path="process")
```

**本点源码**　`src/domain_agents/kernel/domain_contract.py` 第 295～298 行

```python
    _optional_strings(process, "workspace_dir result_path scratch_dir evidence_dir", "process")
    _optional_strings(process, "prior_state", "process", nullable=True)
    _strings(process["read_only_paths"], "process.read_only_paths")
    _optional_int(process.get("deadline_wall_clock_s"), "process.deadline_wall_clock_s", 1)
```

### C19　解析真实路径后再次限制写入位置

**校验与判断**　先影响子进程，再由父进程决定重试、拒收或阻塞。

工作区不能直接等于整个实验目录。配方要在只读白名单内。结果、临时文件和证据都必须留在本工作区，写入路径和只读路径不允许相等或互为祖先。即使文本路径看似合法，符号链接解析后越界仍会失败。

**本点源码**　`src/domain_agents/kernel/context.py` 第 19～27 行

```python
def contained(root: Path, value: str | Path) -> Path:
    root = root.resolve()
    candidate = Path(value)
    if not candidate.is_absolute():
        candidate = root / candidate
    candidate = candidate.resolve()
    if not candidate.is_relative_to(root):
        raise ContractError(f"path escapes {root}: {value}")
    return candidate
```

**本点源码**　`src/domain_agents/kernel/context.py` 第 70～96 行

```python
        root = run_root.resolve()
        process = brief["process"]
        workspace = contained(root, process["workspace_dir"])
        if workspace == root:
            raise ContractError("workspace must be a dedicated subdirectory of run root")
        def read_path(value: str) -> Path:
            path = Path(value)
            return path.resolve() if path.is_absolute() else contained(root, value)

        readonly = tuple(read_path(p) for p in process["read_only_paths"])
        recipe = read_path(brief["baseline_reference"]["effective_config"]["launch_recipe"])
        if not any(recipe == p or recipe.is_relative_to(p) for p in readonly):
            raise ContractError("launch_recipe must be covered by process.read_only_paths")
        context = cls(brief, root, workspace,
                      contained(workspace, contained(root, process.get("evidence_dir", str(workspace / "evidence")))),
                      contained(workspace, contained(root, process.get("scratch_dir", str(workspace / "scratch")))),
                      contained(workspace, contained(root, process["result_path"])),
                      readonly, warnings)
        for path in (context.evidence, context.scratch, context.result_path):
            context.writable(path)
        return context

    def writable(self, value: str | Path) -> Path:
        path = contained(self.workspace, value)
        if any(path == p or path.is_relative_to(p) or p.is_relative_to(path) for p in self.read_only):
            raise ContractError(f"write overlaps read_only_paths: {path}")
        return path
```

### C20　SDK 交互上限与实验时间快照

**校验与判断**　通常先影响本次任务，计入的同类失败累计可停。

max_turns 控制模型交互次数。time_budget 描述整次运行，不能当成本次 SDK 超时。剩余量为负能过结构校验，后续仍可提前收尾。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`process.budget.max_turns`|SDK 总交互轮数上限|键必填，可空，否则正整数。独立于业务轮数和重试次数。|
|`process.time_budget`|当前时间余量快照|键必填，可为 null。非空只接受下三项。|
|`process.time_budget.total_s`|整个 run 可用总秒数|非负数。|
|`process.time_budget.elapsed_s`|自运行开始已用秒数|非负数。|
|`process.time_budget.remaining_disposable_s`|扣除预留后可用于优化的秒数|数值，允许为负。负值能过结构校验，派发或重试和切换阶段的条件仍可能因时间不足关闭。|

**本点源码**　`src/tuner/domains/handoff.py` 第 1165～1172 行

```python
    budget = group.get("budget")
    if not isinstance(budget, dict):
        _err(errors, "process", "budget", "类型应为对象（插件 LLM 面预算）")
    else:
        _reject_unknown(budget, _BUDGET_KEYS, where="process.budget", errors=errors)
        _check_int_at(
            budget, "max_turns", where="process.budget", errors=errors, low=1, allow_none=True
        )
```

**本点源码**　`src/tuner/domains/handoff.py` 第 1186～1232 行

```python
def _check_time_budget(group: dict, *, errors: list[FieldError]) -> None:
    """time_budget：run 级时间账——常驻键，``null``＝本 run 不设预算墙。

    三键全必填（在场时）：``total_s`` 预算总量、``elapsed_s`` 已耗、
    ``remaining_disposable_s`` 可支配余量（已扣收尾窗与终审测量价）。
    余量允许为负（负值＝连收尾都吃紧，发车闸在脊柱侧已关——agent 读到
    负数即知「别开新工，收卷」）；总量/已耗不允许负。
    """
    where = "process"
    if "time_budget" not in group:
        _err(errors, where, "time_budget", "缺失（必填；不设预算墙写 null）")
        return
    budget = group["time_budget"]
    if budget is None:
        return
    if not isinstance(budget, dict):
        _err(
            errors,
            where,
            "time_budget",
            f"类型应为对象或 null（不设预算墙），实际为 {type(budget).__name__}",
        )
        return
    _reject_unknown(
        budget, _TIME_BUDGET_KEYS, where="process.time_budget", errors=errors
    )
    for key in ("total_s", "elapsed_s"):
        _check_num_at(
            budget, key, where="process.time_budget", errors=errors, low=0
        )
    if "remaining_disposable_s" not in budget:
        _err(
            errors,
            "process.time_budget",
            "remaining_disposable_s",
            "缺失（必填）",
        )
    else:
        value = budget["remaining_disposable_s"]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            _err(
                errors,
                "process.time_budget",
                "remaining_disposable_s",
                f"类型应为数值（秒；可为负＝连收尾都吃紧），"
                f"实际为 {type(value).__name__}",
            )
```

**本点源码**　`src/domain_agents/kernel/domain_contract.py` 第 299～308 行

```python
    budget = _object(process["budget"], "max_turns", path="process.budget")
    _optional_int(budget.get("max_turns"), "process.budget.max_turns", 1)
    # v1.4 time_budget: run-level clock account; null = no wall-clock budget.
    # remaining_disposable_s may be negative (closing reserve already eating in).
    if process["time_budget"] is not None:
        clock = _object(process["time_budget"], "total_s elapsed_s remaining_disposable_s",
                        path="process.time_budget")
        for key in ("total_s", "elapsed_s"):
            _num(clock[key], f"process.time_budget.{key}", 0)
        _num(clock["remaining_disposable_s"], "process.time_budget.remaining_disposable_s")
```

### C21　是否分配业务轮数以及协议兼容

**校验与判断**　通常先影响本次任务，计入的同类失败累计可停。

没有授权可整组省略。有授权必须升级任务书版本，不能漏计划或配额身份。Kernel 还要求固定计数单位和 attempt_limit 键，即使后者为 null。与普通角色可省略该键的规则存在差异。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`round_budget.plan_id`|计划 ID|非空字符串。|
|`round_budget.plan_sha256`|冻结计划摘要|非空字符串，派发时随完整授权对象比对。|
|`round_budget.allocation_id`|当前角色的配额 ID|非空字符串。同一配额不能绑定另一份逻辑调用。|
|`round_budget.unit`|业务轮计数单位|非空字符串。Kernel 要求 kernel_operator_e2e/v1。|
|`round_budget.semantics`|配额语义|可省，提供时只能是 cap，表示上限。|
|`round_budget.assigned_rounds`|分配轮数|正整数，仅 cap 模式允许 null。|
|`round_budget.attempt_limit`|业务尝试上限|通用可省，Kernel 要求键存在。可空，否则正整数。|

**本点源码**　`src/tuner/domains/brief.py` 第 818～826 行

```python
    from tuner.round_budget import grant
    allocation = grant(run_dir, slot)
    if allocation is not None:
        brief["schema_version"] = "1.5"
        brief["process"]["round_budget"] = allocation
    from tuner.budget import control
    budget = control(run_dir, slot)
    if budget is not None:
        brief["process"]["budget_control"] = budget
```

**本点源码**　`src/tuner/domains/handoff.py` 第 1129～1140 行

```python
    if "budget_control" in group:
        from domain_agents.common.budget import validate_control
        try:
            validate_control(group["budget_control"])
        except ValueError as exc:
            errors.append(FieldError(path, "process.budget_control", str(exc)))
    if "round_budget" in group:
        from domain_agents.common.round_budget import validate_grant
        try:
            validate_grant(group["round_budget"])
        except ValueError as exc:
            errors.append(FieldError(path, "process.round_budget", str(exc)))
```

**本点源码**　`src/domain_agents/common/round_budget.py` 第 30～43 行

```python
def validate_grant(value):
    required = {"plan_id", "plan_sha256", "allocation_id", "unit", "assigned_rounds"}
    if not isinstance(value, dict) or not required <= value.keys() or value.keys() - required - {"attempt_limit", "semantics"}:
        raise ValueError("invalid process.round_budget fields")
    for name in ("plan_id", "plan_sha256", "allocation_id", "unit"):
        if not isinstance(value[name], str) or not value[name].strip():
            raise ValueError(f"round_budget.{name} must be nonempty")
    cap = value.get("semantics") == "cap"
    if "semantics" in value and not cap:
        raise ValueError("semantics must be cap when present")
    if value["assigned_rounds"] is not None or not cap:
        positive_int(value["assigned_rounds"], "assigned_rounds")
    if "attempt_limit" in value and value["attempt_limit"] is not None:
        positive_int(value["attempt_limit"], "attempt_limit")
```

**本点源码**　`src/domain_agents/kernel/domain_contract.py` 第 278～287 行

```python
    if "round_budget" in process:
        if data["schema_version"] != "1.5":
            _fail("schema_version", "round_budget requires brief schema 1.5")
        from domain_agents.common.round_budget import validate_grant
        try:
            validate_grant(process["round_budget"])
            if process["round_budget"]["unit"] != "kernel_operator_e2e/v1" or "attempt_limit" not in process["round_budget"]:
                _fail("process.round_budget", "Kernel requires kernel_operator_e2e/v1 and attempt_limit")
        except ValueError as exc:
            raise ContractError(str(exc)) from exc
```

### C22　每个角色的时钟是否与轮数授权配套

**校验与判断**　通常先影响本次任务，计入的同类失败累计可停。

有时钟时七个字段必须齐全，截止点不能脱离开始时间或超过角色上限。Kernel 还要求上限模式、配额 ID 和分配轮数与时钟完全匹配。跨对象的差异可在子进程才暴露。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`budget_control.version`|控制协议号|必须等于数字 2。下列控制键都必须在场。|
|`budget_control.plan_id`|时钟归属的计划 ID|非空字符串。|
|`budget_control.allocation_id`|时钟绑定的配额|非空字符串。Kernel 必须与同一上限配额的 allocation_id 相等。|
|`budget_control.max_rounds`|角色轮数上限|可空，否则非负整数。Kernel 必须等于 assigned_rounds。|
|`budget_control.max_s`|该角色时间上限，秒|可空，否则非负有限数。|
|`budget_control.started_epoch`|首次启动的时间戳|可空，否则非负有限数。启动前可未赋值，D12 用 start=True 记录，Kernel 实际执行时不能仍为空。|
|`budget_control.deadline_epoch`|停止时间戳|可空，否则非负有限数。未启动不能先有截止时间。已启动且 max_s 有值时须有截止时间，且不晚于 started_epoch + max_s。|

**本点源码**　`src/domain_agents/common/budget.py` 第 82～99 行

```python
def validate_control(value):
    required = {"version", "plan_id", "allocation_id", "max_rounds", "max_s", "started_epoch", "deadline_epoch"}
    if not isinstance(value, dict) or set(value) != required or value["version"] != 2:
        raise ValueError("invalid process.budget_control")
    for key in ("plan_id", "allocation_id"):
        if not isinstance(value[key], str) or not value[key].strip():
            raise ValueError(f"budget_control.{key} must be nonempty")
    for key in ("max_rounds", "max_s", "started_epoch", "deadline_epoch"):
        if value[key] is not None:
            number(value[key], key)
    if value["max_rounds"] is not None and type(value["max_rounds"]) is not int:
        raise ValueError("max_rounds must be an integer or null")
    if value["started_epoch"] is None and value["deadline_epoch"] is not None:
        raise ValueError("deadline requires the original role start")
    if value["started_epoch"] is not None and value["max_s"] is not None and (
            value["deadline_epoch"] is None or value["deadline_epoch"] > value["started_epoch"] + value["max_s"]):
        raise ValueError("deadline must not extend the allocated role time")
    return value
```

**本点源码**　`src/domain_agents/kernel/domain_contract.py` 第 272～277 行

```python
    if "budget_control" in process:
        from domain_agents.common.budget import validate_control
        try:
            validate_control(process["budget_control"])
        except ValueError as exc:
            raise ContractError(str(exc)) from exc
```

**本点源码**　`src/domain_agents/kernel/domain_contract.py` 第 288～294 行

```python
    if "budget_control" in process:
        control = process["budget_control"]
        quota = process.get("round_budget", {})
        if (quota.get("semantics") != "cap"
                or control["allocation_id"] != quota.get("allocation_id")
                or control["max_rounds"] != quota.get("assigned_rounds")):
            _fail("process.budget_control", "requires matching cap grant")
```

## D　父进程派发、旧结果处置与进程登记

先处置前一次尝试，再决定是否需要启动新进程。重新派发可能只复用结果，恢复已有安装，也可能改名隔离结果后要求续跑。重试次数不能直接当成调用模型的次数。

|编号|检查或动作|主要影响|
|---|---|---|
|D01|token 拒发、重复启动和锁冲突|通常先影响本次任务，计入的同类失败累计可停|
|D02|命令、旧租期、卡列表、输出位置|通常先影响本次任务，计入的同类失败累计可停|
|D03|轮次授权是否属于同一次调用|通常先影响本次任务，计入的同类失败累计可停|
|D04|受监管入口与重试使用的交接文件|命中特定条件时可一次中断整次运行|
|D05|旧安装优先恢复|命中特定条件时可一次中断整次运行|
|D06|旧结果符合通用交付且没有上次退出错误吗|按条件跳过、重试、继续或改走其他路径|
|D07|拒收后的隔离改名|通常先影响本次任务，计入的同类失败累计可停|
|D08|归档上次失败，决定是否续跑|通常先影响本次任务，计入的同类失败累计可停|
|D09|已完成的尝试却没有结果文件|命中特定条件时可一次中断整次运行|
|D10|多节点交接时设备是否忙|命中阻塞条件可暂停整次运行|
|D11|普通卡检查的阈值和探测失败|命中阻塞条件可暂停整次运行|
|D12|开始计时、写正式交接文件|通常先影响本次任务，计入的同类失败累计可停|
|D13|SDK 配置加载会检查其他角色|通常先影响本次任务，计入的同类失败累计可停|
|D14|所选角色、工具和后端是否可解析|通常先影响本次任务，计入的同类失败累计可停|
|D15|应用工具与外部服务声明|通常先影响本次任务，计入的同类失败累计可停|
|D16|替换命令模板并冻结后置验证选项|通常先影响本次任务，计入的同类失败累计可停|
|D17|生成环境、日志并启动子进程|通常先影响本次任务，计入的同类失败累计可停|
|D18|启动已成功，进程登记仍可能失败|通常先影响本次任务，计入的同类失败累计可停|

### D01　token 拒发、重复启动和锁冲突

**校验与判断**　通常先影响本次任务，计入的同类失败累计可停。

明确耗尽时返回任务失败，探测自身抛异常在这里放行。创建进程前锁住本工作区，锁冲突转失败。已知受监管 PID 仍活着就返回 still_running 并带 PID，后续按已启动去轮询，避免重复拉起。

**本点源码**　`src/tuner/executors/domain.py` 第 747～765 行

```python
    params = context.task.params
    brief = params.get("brief")
    slot = params.get("slot") or (brief.get("domain") if isinstance(brief, dict) else None)
    if not slot:
        # 无槽位＝装配面坏任务——直走 _spawn 吃它的契约拒，不替它造
        # domains/<None>/ 的伪工作区
        return _spawn(context, deps)
    is_kernel = slot == pm.KERNEL_SLOT_KEY

    from domain_agents.kernel.lifecycle import KernelBusy, exclusive_lock

    workspace = (
        kernel_round_dir(Path(deps.run_dir), int(params.get("macro_cycle", 0)),
                         int(params.get("round_no", 0)))
        if is_kernel
        else domain_round_dir(Path(deps.run_dir), str(slot),
                              int(params.get("macro_cycle", 0)),
                              int(params.get("round_no", 0)))
    )
```

**本点源码**　`src/tuner/executors/domain.py` 第 770～793 行

```python
    from tuner import token_stop

    try:
        if token_stop.should_stop(deps.run_dir):
            return failed(
                "token 预算已耗尽——拒发新车(改预算 resume --token-budget 续跑,"
                "停牌豁免不等于无限重试)",
                ERROR_ENVIRONMENT,
                metrics={"token_budget_exhausted": True},
            )
    except Exception:  # noqa: BLE001 —— 拒发面自身故障不拦发车主路径
        pass
    try:
        with exclusive_lock(workspace / (".kernel-spawn.lock" if is_kernel else ".domain-spawn.lock")):
            previous = read_spawn_record(workspace) or {}
            pid = previous.get("pid")
            guarded = previous.get("kernel_exit_protocol") == 1 if is_kernel else True
            if guarded and isinstance(pid, int) and _pid_alive(pid):
                # Before the first result exists a duplicate spawn could already
                # erase the live child's PID and its unique REAP mark.
                return succeeded(metrics={"still_running": True, "pid": pid})
            return _spawn(context, deps)
    except KernelBusy as exc:
        return failed(str(exc), ERROR_SCRIPT)
```

**本点源码**　`src/domain_agents/kernel/lifecycle.py` 第 39～57 行

```python
def exclusive_lock(path: Path):
    # Keep the lock file in place. The OS releases the lock even on SIGKILL.
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as lock:
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
                raise KernelBusy(f"another kernel operation holds {path.name}") from exc
            raise
        yield
```

**本点源码**　`src/tuner/phases/domain_machine.py` 第 873～883 行

```python
    if not _task_succeeded(row):
        if _metrics_of(row).get("gpus_busy_at_handoff"):
            return "busy"
        if _metrics_of(row).get("budget_gate_refused"):
            return "budget_refused"
        return None  # 其余失败走熔断器
    if _metrics_of(row).get("already_finished"):
        return "already_finished"
    if _metrics_of(row).get("pid"):
        return "launched"
    return None
```

### D02　命令、旧租期、卡列表、输出位置

**校验与判断**　通常先影响本次任务，计入的同类失败累计可停。

启动模板空、租期为布尔或负值、首个节点没有分配卡、卡号转整数失败、目录或结果路径为空都会卡在创建进程之前。旧租期通过类型检查后仍清空。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`invocation`|注册角色的启动参数模板|非空列表或元组。展开时必须包含 {brief}，{run_root} 与 {python} 若出现必须有对应路径。失败返回任务错误。|
|`lease_window_s`|派发任务的旧租期参数|null 或非负整数，布尔值非法。通过后仍按没有固定租期处理，不强制切断角色。|
|`grant_cards`|本次下发卡号|逐项转成整数后列表不能为空。工作区路径和结果路径也都不能空。|

**本点源码**　`src/tuner/executors/domain.py` 第 853～896 行

```python
    if not isinstance(invocation, (list, tuple)) or not invocation:
        return failed(
            "缺少 invocation（注册件 argv 模板）——没有调起命令；"
            "核对域注册件后重派",
            ERROR_CONTRACT,
        )
    raw_lease = params.get("lease_window_s")
    if raw_lease is None:
        # 不设租约上限（现行缺省）：不产 deadline_epoch、不注入自停预算，
        # collect 不按租约到期收队。显式整数才恢复旧「租约帽」行为。
        lease_window_s: int | None = None
    elif (
        isinstance(raw_lease, bool)
        or not isinstance(raw_lease, int)
        or raw_lease < 0
    ):
        return failed(
            "lease_window_s 非法（应为非负整数秒，或 null＝不设上限）——"
            "机器层租约参数写坏了；核对后重派",
            ERROR_CONTRACT,
        )
    else:
        lease_window_s = None  # Legacy field is accepted, but cannot impose an execution deadline.

    grant_cards = params.get("grant_cards") or []
    grant_cards = [int(c) for c in grant_cards]
    # 租借凭证（分型退役后恒为租借型）：发车必须带卡——设备 env 无从钉
    # ＝租借边界的机器面落空
    if not grant_cards:
        return failed(
            "spawn 缺 grant_cards——设备面 env（开放点七）无从钉，"
            "租借边界的机器面落空；核对 §3.2 让渡序列带上卡集后重派",
            ERROR_CONTRACT,
        )

    process = brief.get("process") or {}
    workspace_str = str(process.get("workspace_dir") or "")
    result_str = str(process.get("result_path") or "")
    if not workspace_str or not result_str:
        return failed(
            "brief.process 缺 workspace_dir/result_path——工作区布局是发车前提；"
            "核对生成面 process 段后重派",
            ERROR_CONTRACT,
        )
```

**本点源码**　`src/tuner/phases/handlers.py` 第 649～658 行

```python
        lease_window_s = None
        params["lease_window_s"] = lease_window_s
        params["brief"] = brief
        # grant_cards 是执行器租借闸/设备注入面的参数侧；卡号坐标从装配
        # 好的 brief 取（v1.2 翻 nodes[]：resource_grant.nodes[0].cards
        # 与 hardware.nodes[0].cards 同源——生成器内部单源解析，派发面
        # 不第二次解析）
        grant = brief.get("resource_grant") or {}
        nodes = grant.get("nodes") or []
        params["grant_cards"] = list(nodes[0]["cards"]) if nodes else []
```

### D03　轮次授权是否属于同一次调用

**校验与判断**　通常先影响本次任务，计入的同类失败累计可停。

比较整个 round_budget 和冻结计划，再核对历史调用身份五元组。这里有意不比较随时间变化的快照。失败直接返回任务错误，角色尚未运行。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`process.round_budget`|与冻结分配二次比对|整个对象必须等于该角色原先获批的完整配额。存在旧调用时，brief_id、domain、cycle.macro_cycle、cycle.round、workspace_dir 这五项必须对应同一次调用。失败可累计。|

**本点源码**　`src/tuner/executors/domain.py` 第 899～923 行

```python
    if process.get("round_budget"):
        from tuner.round_budget import grant, invocation_briefs, invocation_identity
        try:
            if process["round_budget"] != grant(deps.run_dir, slot):
                raise ValueError("brief allocation differs from frozen plan")
            # 按调用身份比较（brief_id/domain/macro_cycle/round/workspace_dir），
            # 不比较整份 brief：process.time_budget 等随装配时刻变化的运行期账
            # 会让「同一委托的崩溃重试」被误判成另一份调用（11-24 缺陷报告：
            # quant 崩溃重试即熔断）。
            saved = {invocation_identity(item)
                     for item in invocation_briefs(deps.run_dir, slot)}
            if saved and invocation_identity(brief) not in saved:
                allocation_id = (process.get("round_budget") or {}).get(
                    "allocation_id", "<unknown>"
                )
                raise ValueError(
                    f"allocation {allocation_id} already belongs to a different "
                    "frozen invocation（同一配额只对应一次调用：重试须沿用原轮次"
                    "与原工作区，不得改指）"
                )
        except (ValueError, OSError, KeyError) as exc:
            return failed(
                f"轮次配额核对失败：{exc}——核对冻结配额的调用身份后重提",
                ERROR_CONTRACT,
            )
```

**本点源码**　`src/tuner/round_budget.py` 第 195～222 行

```python
def invocation_identity(brief):
    """出：一次逻辑调用的冻结身份（一份 allocation 只能绑定它）。

    ``process.time_budget``（``elapsed_s`` 随墙钟变化）、``prior_state``、发现式
    ``read_only_paths`` 都是每次装配都会变的运行期账；崩溃重试沿用原轮次和原
    工作区即可，**不能因为整份 brief 不逐字节相等就判成「另一份委托」**。
    """
    process = brief.get("process") or {}
    cycle = brief.get("cycle") or {}
    return (brief.get("brief_id"), brief.get("domain"),
            cycle.get("macro_cycle"), cycle.get("round"),
            process.get("workspace_dir"))


def invocation_briefs(run_dir, slot):
    root = Path(run_dir)
    folders = [root / "domains" / slot]
    if slot == "kernel":
        folders.append(root / "kernel")
    briefs = []
    for folder in folders:
        for path in folder.glob("*/handoff_brief.json"):
            brief = json.loads(path.read_text(encoding="utf-8"))
            if brief.get("domain") == slot and brief.get("process", {}).get("round_budget") == grant(root, slot):
                briefs.append(brief)
    if len(briefs) > 1:
        raise ValueError(f"{slot}: one allocation cannot be used by multiple invocations")
    return briefs
```

### D04　受监管入口与重试使用的交接文件

**校验与判断**　命中特定条件时可一次中断整次运行。

只有标准模块启动且符合协议和尝试号才进入这一重试保护。这里会整份比较交接文件，另查路径、标记和 PID。因此上一项五个字段相同也可能失败。命中 human_required 后协调器可直接停。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`spawn.json`|判断重试是否延续同一进程记录|受监管重试比较磁盘 brief 全对象、brief_path、result_path。reap_mark 必须非空，pid 必须正整数且非布尔。读取或核对失败设置 human_required，立即停机。|

**本点源码**　`src/tuner/executors/domain.py` 第 711～715 行

```python
def _is_kernel_entry(slot, argv):
    return slot == pm.KERNEL_SLOT_KEY and isinstance(argv, (tuple, list)) and any(
        flag == "-m" and module == "domain_agents.kernel.kernel_agent_entry"
        for flag, module in zip(argv, argv[1:])
    )
```

**本点源码**　`src/tuner/executors/domain.py` 第 924～946 行

```python
    workspace.mkdir(parents=True, exist_ok=True)
    brief_path = workspace / BRIEF_FILE_NAME
    supervised = _is_kernel_entry(slot, invocation)
    previous = (read_spawn_record(workspace) or {}) if supervised else {}
    prior_exit = None
    retry = previous.get("kernel_exit_protocol") == 1 and int(params.get("spawn_attempt") or 1) > 1
    if retry:
        from domain_agents.kernel.contracts import read_json

        # A retry belongs to the original handoff. In particular, never rewrite
        # the frozen input if a caller supplies a different resource grant or plan.
        try:
            if (read_json(brief_path) != brief or previous.get("brief_path") != str(brief_path)
                    or previous.get("result_path") != str(result_path) or not previous.get("reap_mark")
                    or type(previous.get("pid")) is not int or previous["pid"] <= 0):
                raise ValueError("previous spawn record or frozen brief differs")
            prior_exit = _kernel_exit(previous, brief_path, deps)
        except (OSError, ValueError, KeyError) as exc:
            return failed(
                f"算子重试无法核对原委任状（{exc}）。请使用原 run 的 brief 和进程记录重提",
                ERROR_CONTRACT,
                metrics={"human_required": "重试与原委任状/进程记录对不上——机器不许改冻结面"},
            )
```

### D05　旧安装优先恢复

**执行与异常**　命中特定条件时可一次中断整次运行。

有安装记录且原退出未确认成功时先恢复，持有本次工作区执行锁。已完成可直接交父进程验收。恢复明确失败返回 kernel_install_recovery_pending，不允许靠盲重试覆盖现场。恢复记录每种状态及控制路径见后面的安装恢复部分。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`runtime-install.json`|上次安装是否需要收尾|取得工作区独占权后恢复安装。成功可直接标为已完成。安装信息无效、读写失败或缺必要记录时，可因 kernel_install_recovery_pending 停机，细节见 G13～G25 及 H01～H05。|

**本点源码**　`src/tuner/executors/domain.py` 第 953～969 行

```python
    quarantine_metrics: dict[str, Any] | None = None
    install_evidence = Path(deps.run_dir) / brief["process"].get("evidence_dir", str(workspace / "evidence"))
    if (supervised and (prior_exit or {}).get("state") != "succeeded"
            and (install_evidence / "workflow/runtime-install.json").is_file()):
        from domain_agents.kernel.context import KernelContext
        from domain_agents.kernel.lifecycle import exclusive_lock
        from domain_agents.kernel.runtime_install import recover_install
        try:
            kernel_context = KernelContext.load(brief_path, Path(deps.run_dir))
            with exclusive_lock(workspace / ".kernel-attempt.lock"):
                recovered = recover_install(kernel_context, attempt_id=previous.get("reap_mark"))
            if recovered is not None:
                return succeeded(metrics={"already_finished": True, "result_path": str(result_path),
                                           "gate": "runtime_install_recovery"})
        except (ValueError, OSError, KeyError) as exc:
            return failed(f"Kernel 安装恢复失败：{exc}", ERROR_CONTRACT,
                          metrics={"human_required": "kernel_install_recovery_pending"})
```

### D06　旧结果符合通用交付且没有上次退出错误吗

**校验与判断**　按条件跳过、重试、继续或改走其他路径。

旧文件解析成对象，过通用验收且没有非空 Kernel 失败消息就返回 already_finished。这里还没做实机安装和用量验收。若原错误正是父进程最后的用量不匹配，下一次可能不重跑角色，原样再次被拒。

**本点源码**　`src/tuner/executors/domain.py` 第 545～562 行

```python
    errors = ["result.json 不是 JSON 对象"]
    try:
        result = json.loads(result_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        result = None
        errors = ["result.json 读不出/不是合法 JSON（半写卷或垃圾输出）"]
    if result is not None and not isinstance(result, dict):
        errors = [f"result.json 不是 JSON 对象（{type(result).__name__}）"]
        result = None
    if result is not None:
        errors = [
            f"{e.field}: {e.message}"
            for e in verify_domain_result(brief, result)
        ]
    if kernel_failure:
        errors.append(kernel_failure)
    if not errors:
        return "accepted", [], None
```

**本点源码**　`src/tuner/executors/domain.py` 第 970～986 行

```python
    if result_path.is_file():
        kernel_failure = None
        if previous.get("kernel_exit_protocol") == 1:
            exit_report = prior_exit or _kernel_exit(previous, brief_path, deps)
            if exit_report["state"] == "failed":
                kernel_failure = exit_report["message"]
        verdict, gate_errors, quarantined_path = _gate_crash_recovery(
            brief, result_path, kernel_failure
        )
        if verdict == "accepted":
            return succeeded(
                metrics={
                    "already_finished": True,
                    "result_path": str(result_path),
                    "gate": "crash_recovery",
                }
            )
```

### D07　拒收后的隔离改名

**执行与异常**　通常先影响本次任务，计入的同类失败累计可停。

解析不出或有拒绝原因时，把文件移到带纳秒后缀的文件名。改名失败先记启动任务失败，未直接设置人工标记。改名成功也有风险，恢复检查点仍读取原引用。GLM-4.5-Air 第二次失败出在这两步之间。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`result_path`|已有结果是否可复用|必须能解码为对象，通过交付通用验收，且不能有失败的 Kernel 退出消息。否则加 .rejected-<纳秒> 隔离。改名失败返回任务错误，改名成功也可能令 E06、E07 找不到原引用。|

**本点源码**　`src/tuner/executors/domain.py` 第 563～570 行

```python
    quarantined = result_path.with_name(
        f"{result_path.name}.rejected-{time.time_ns()}"
    )
    try:
        result_path.rename(quarantined)
    except OSError:
        return "quarantine_failed", errors, None
    return "quarantined", errors, quarantined
```

**本点源码**　`src/tuner/executors/domain.py` 第 987～1003 行

```python
        if verdict == "quarantine_failed":
            return failed(
                f"盘上 result.json 验账不过且隔离失败（{result_path}）——"
                "证据不能覆盖、重跑不能带坏卷；人工处置该件后重派",
                ERROR_SCRIPT,
                metrics={
                    "quarantine_failed": True,
                    "result_path": str(result_path),
                    "quarantine_reasons": gate_errors[:6],
                },
            )
        quarantine_metrics = {
            # 记改名后的证据件路径（原路径 rename 后已不存在——审计面
            # 跟指标走要能走到证据）
            "quarantined_result": str(quarantined_path or result_path),
            "quarantine_reasons": gate_errors[:6],
        }
```

**本点源码**　`src/domain_agents/kernel/launcher.py` 第 194～196 行

```python
    result_data = read_json(context.writable(
        context.workspace / tip.data["results"]["kernel_result_ref"]))
    return tip, result_data
```

**本点源码**　`src/domain_agents/kernel/launcher.py` 第 204～209 行

```python
    checkpoint = read_json(checkpoint_path)
    tip, result_data = _terminal_delivery(context)
    expected = {"brief_sha256": digest(context.brief), "terminal_sha256": tip.sha256,
                "result_sha256": digest(result_data), "sdk_status": "completed"}
    if any(checkpoint.get(key) != value for key, value in expected.items()):
        raise ContractError("Kernel finalization checkpoint differs from the frozen delivery")
```

### D08　归档上次失败，决定是否续跑

**执行与异常**　通常先影响本次任务，计入的同类失败累计可停。

清理工作区服务后保存上次退出报告，按旧标记回收进程。有状态链就续跑。没有状态链也可能因进程号和调用标记都匹配而加 --resume。写归档失败、检查状态失败会阻止再次拉起，清理未确认还可能要求人工处理。

**本点源码**　`src/tuner/executors/domain.py` 第 1008～1033 行

```python
    if retry and prior_exit["state"] == "failed":
        if cleanup := _cleanup_model_services(brief, deps.run_dir):
            return cleanup
        from domain_agents.kernel.contracts import atomic_json

        # Preserve the previous error before the entry publishes a new running
        # report. Clean orphaned descendants by the previous unique token only.
        history = workspace / f"kernel-exit-attempt-{int(params['spawn_attempt']) - 1}.json"
        atomic_json(history, prior_exit)
        retry_state = {"previous_attempt_id": previous["reap_mark"],
                       "previous_kernel_exit": str(history),
                       "retry_reaped_pids": reap_by_mark(previous["reap_mark"])}
        # If the child never reached its entrypoint there is no state to restore.
        # A matching running/failed boot record is handled by the CLI itself.
        # 续跑依据：states/ 状态链（含尚未 committed 的 setup draft）在场即可接。
        from domain_agents.kernel.state_machine.engine import state_chain_exists

        resume_kernel = state_chain_exists(workspace)
        if not resume_kernel:
            from domain_agents.kernel.lifecycle import REPORT_NAME
            try:
                saved = read_json(workspace / REPORT_NAME)
                resume_kernel = (saved.get("pid") == previous["pid"]
                                 and saved.get("attempt_id") == previous["reap_mark"])
            except ValueError:
                pass
```

### D09　已完成的尝试却没有结果文件

**校验与判断**　命中特定条件时可一次中断整次运行。

这一分支只在重试且前一退出未走失败分支时触发。旧回执必须能绑定旧尝试并明确是 needs_input 才允许移走后重开，否则要求人工确认。不要把所有缺文件情况都按此分支解释。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`attempt_id / domain_status`|已成功退出但缺结果的特例|只有旧回执 attempt_id 等于上次 reap_mark 且 domain_status=needs_input 才可按该特例重开。否则要求人工恢复。失败退出还需先清理服务。|

**本点源码**　`src/tuner/executors/domain.py` 第 1034～1056 行

```python
    elif retry and not result_path.exists():
        # The established needs_input recovery protocol moves the old result
        # after supplying input. Keep its receipt and permit this handoff only.
        from domain_agents.kernel.context import KernelContext

        session = KernelContext.load(brief_path, Path(deps.run_dir))
        receipt = session.writable(session.evidence / "invocation_receipt.json")
        archived = workspace / f"kernel-receipt-attempt-{int(params['spawn_attempt']) - 1}.json"
        try:
            previous_receipt = read_json(receipt if receipt.exists() else archived)
        except ValueError:
            previous_receipt = {}
        if (previous_receipt.get("attempt_id") != previous["reap_mark"]
                or previous_receipt.get("domain_status") != "needs_input"):
            return failed(
                "算子已完成，但工作区缺少已验收的结果。请核对并恢复原算子结果后重新收账",
                ERROR_CONTRACT,
                metrics={"human_required": "已交卷的终态结果不在场——盘上证据要人核对恢复"},
            )
        if receipt.exists():
            reopened_receipt = (receipt, archived)
        retry_state = {"previous_attempt_id": previous["reap_mark"], "previous_kernel_receipt": str(archived)}
        resume_kernel = True
```

**本点源码**　`src/tuner/executors/domain.py` 第 1181～1185 行

```python
    stdout_path = workspace / (f"spawn.{reap_mark}.stdout.log" if retry else STDOUT_LOG_NAME)
    stderr_path = workspace / (f"spawn.{reap_mark}.stderr.log" if retry else STDERR_LOG_NAME)
    try:
        if reopened_receipt:
            reopened_receipt[0].replace(reopened_receipt[1])
```

### D10　多节点交接时设备是否忙

**校验与判断**　命中阻塞条件可暂停整次运行。

从配方读取 deployment，读取失败被忽略时可能退到普通卡检查。显式部署按每台机器探测，任一明确忙返回带 gpus_busy_at_handoff 的失败。探测异常可先按任务失败。注意附加的 PD 端口等待仅适用于超参，不能认为 Kernel 也做过这次复核。

**本点源码**　`src/tuner/executors/domain.py` 第 1060～1089 行

```python
    recipe = (brief.get("baseline_reference") or {}).get("launch", {}).get("recipe_ref")
    deployment = None
    if recipe:
        try:
            deployment = json.loads(Path(recipe).read_text(encoding="utf-8")).get("deployment")
        except (OSError, ValueError):
            pass
    if deployment is not None:
        from domain_agents.common.model_service import DeploymentManager
        try:
            if slot == "hyperparam" and deployment.get("mechanism") == "pd_disaggregated":
                import copy
                probe_plan = copy.deepcopy(deployment)
                for node in probe_plan["nodes"]:
                    node["ports"] = sorted(set(node["ports"]) | set(brief["resource_grant"]["service_ports"][node["host"]]))
            else:
                probe_plan = deployment
            manager = DeploymentManager(workspace / "evidence/model-service-handoff")
            if slot == "hyperparam" and deployment.get("mechanism") == "pd_disaggregated":
                target_probe = _probe_optix_handoff_with_wait(manager, probe_plan)
            else:
                target_probe = manager.probe(probe_plan)
            by_id = {n["id"]: n for n in target_probe["deployment"]["nodes"]}
            for key, probe in target_probe["nodes"].items():
                node = by_id[key]
                if slot == "hyperparam" and deployment.get("mechanism") == "pd_disaggregated":
                    unavailable = [port for port in node["ports"] if probe.get("ports", {}).get(str(port)) is not True]
                    if unavailable:
                        return failed(f"目标 {key} 的 OptiX 授权端口不可用：{unavailable}", ERROR_ENVIRONMENT)
                verdict = busy_cards_from_smi(probe["npu_smi"], node["runtime_device_ids"])
```

**本点源码**　`src/tuner/executors/domain.py` 第 1095～1107 行

```python
                    return failed(
                        f"目标 {key} 的授予卡仍忙：{verdict}",
                        "gpus_busy_at_handoff",
                        metrics={
                            "gpus_busy_at_handoff": [
                                card for card, is_busy in verdict.items() if is_busy
                            ],
                            "hbm_verdict": {str(k): v for k, v in verdict.items()},
                            "target": str(key),
                        },
                    )
        except (OSError, ValueError) as exc:
            return failed(f"多目标让渡复核失败：{exc}", ERROR_ENVIRONMENT)
```

**本点源码**　`src/tuner/phases/domain_machine.py` 第 408～417 行

```python
        if spawn_outcome == "busy":
            # 卡面未清零（gpus_busy_at_handoff）：外部占用不抢——跳过域轮，
            # 相位层 BLOCKED（改好现场 resume --unblock 续走）
            return _decision(
                DOMAIN_CONTROL,
                DomainReason.SPAWN_BUSY_REFUSED,
                inputs,
                gates={"cards_free": False},
            )
        return None  # 在途/失败计数走熔断器
```

### D11　普通卡检查的阈值和探测失败

**校验与判断**　命中阻塞条件可暂停整次运行。

优先物理卡号，HBM 已用量严格大于 8192 MB 才认忙。默认最多等 60 秒，每 5 秒再查。超时仍忙才按现场问题阻止交接。无读数或工具失败可带警告继续，有进程竞争的风险。

**本点源码**　`src/tuner/executors/domain.py` 第 136～141 行

```python
FREE_CARD_THRESHOLD_MB = 8192

# 卡面交接的有界等待（spawn 三闸②）：上一个服务 release 后 HBM 回落有
# 几十秒延迟；等待只推迟拒绝、不放宽判据（超时仍忙→照旧拒绝）。
CARD_HANDOFF_WAIT_S = 60.0
CARD_HANDOFF_POLL_S = 5.0
```

**本点源码**　`src/tuner/executors/domain.py` 第 335～351 行

```python
    devices = parse_npu_smi(smi_text)
    by_id: dict[int, dict[str, Any]] = {}
    for device in devices:
        key = device.get("phy_id")
        if not isinstance(key, int):
            key = device.get("id")
        if isinstance(key, int):
            by_id[int(key)] = device
    verdict: dict[int, bool | None] = {}
    for card in cards:
        device = by_id.get(int(card))
        used = device.get("hbm_used_mb") if device else None
        if not isinstance(used, int):
            verdict[int(card)] = None  # 探不出：不猜
        else:
            verdict[int(card)] = used > threshold_mb
    return verdict
```

**本点源码**　`src/tuner/executors/domain.py` 第 403～408 行

```python
    verdict, error = check_cards_busy(deps, cards)
    deadline = clock() + max(0.0, timeout_s)
    while any(value is True for value in verdict.values()) and clock() < deadline:
        sleep(min(interval_s, max(0.0, deadline - clock())))
        verdict, error = check_cards_busy(deps, cards)
    return verdict, error
```

**本点源码**　`src/tuner/executors/domain.py` 第 1108～1126 行

```python
    elif grant_cards:
        verdict, probe_error = wait_cards_free(deps, grant_cards)
        if probe_error is not None:
            busy_note = f"卡忙探针没跑成（{probe_error}）——unverified，警告后继续"
        busy = [card for card, is_busy in verdict.items() if is_busy]
        if busy:
            return failed(
                f"租借卡忙（{busy}，HBM 占用超 {FREE_CARD_THRESHOLD_MB}MB）"
                "——gpus_busy_at_handoff：卡面未清零不交割，域轮跳过"
                "（§3.2 让渡序列的机器面没走完或外部占用）",
                "gpus_busy_at_handoff",
                metrics={
                    "gpus_busy_at_handoff": busy,
                    "hbm_verdict": {str(k): v for k, v in verdict.items()},
                },
            )
        unverified = [c for c, v in verdict.items() if v is None]
        if unverified and not busy_note:
            busy_note = f"卡 {unverified} 探不出忙闲（unverified）——警告后继续"
```

### D12　开始计时、写正式交接文件

**执行与异常**　通常先影响本次任务，计入的同类失败累计可停。

先核用量账的计划 ID，首次启动把最迟截止点固定为本角色时限和全局预留后截止点中的较早者。重试不重置。计时开始后才写交接文件和目录，写失败或稍后拉起失败也可能已经耗时。

**本点源码**　`src/tuner/budget.py` 第 124～157 行

```python
    plan = read_plan(root)
    if not plan or plan["version"] != 2 or role not in plan["allocations"]:
        return None
    allocation = plan["allocations"][role]
    path = Path(root) / USAGE
    if not path.exists():
        rebuild(root)
    data = _read(path)
    if data.get("plan_id") != plan["plan_id"]:
        raise ValueError("budget usage plan mismatch")
    if start:
        data.pop("ended_epoch", None)
        data.pop("workflow_stop_reason", None)
    value = data["domains"][role]
    if start:
        # A retry is the same logical invocation again: the previous attempt's
        # terminal reason must not keep describing a role that is running now.
        value.pop("stop_reason", None)
    if start and value.get("started_epoch") is None:
        now = time.time() if now is None else now
        deadlines = []
        if allocation["max_s"] is not None:
            deadlines.append(now + allocation["max_s"])
        if plan["time"]["deadline_epoch"] is not None:
            deadlines.append(plan["time"]["deadline_epoch"] - MEASUREMENT_RESERVE_S - CLOSING_RESERVE_S)
        value.update(started_epoch=now, deadline_epoch=min(deadlines) if deadlines else None, status="running")
        atomic_write_json(path, data)
    elif start:
        value.update(status="running")
        value.pop("ended_epoch", None)
        atomic_write_json(path, data)
    return {"version": 2, "plan_id": plan["plan_id"], "allocation_id": allocation["allocation_id"],
            "max_rounds": allocation["assigned_rounds"], "max_s": allocation["max_s"],
            "started_epoch": value.get("started_epoch"), "deadline_epoch": value.get("deadline_epoch")}
```

**本点源码**　`src/tuner/executors/domain.py` 第 1129～1137 行

```python
    if budget is not None:
        budget = control(deps.run_dir, slot, start=True)
        brief["process"]["budget_control"] = budget
    if not retry:
        brief_path.write_text(
            json.dumps(brief, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    for sub in ("scratch", "evidence"):
        (workspace / sub).mkdir(parents=True, exist_ok=True)
```

### D13　SDK 配置加载会检查其他角色

**校验与判断**　通常先影响本次任务，计入的同类失败累计可停。

派发前读取后置验证开关会先加载整份 Agent 配置。YAML 顶层不是对象、额外键、结构错误、工具定义不是映射、任何角色解析失败，都可能在 Kernel 尚未启动时拦住本次任务，即使坏配置属于另一个角色。

**本点源码**　`src/tuner/executors/post_run_verifier.py` 第 22～35 行

```python
def snapshot(entry):
    if not entry.sdk_config_package:
        return None
    from domain_agents.common.agent_sdk.config import AgentConfig

    override = os.environ.get(entry.sdk_config_env or "")
    path = Path(override or str(files(entry.sdk_config_package) / "agent-sdk.yaml")).resolve()
    config = AgentConfig.load(path)
    role = config.document["roles"].get(entry.sdk_role)
    if role is None:
        raise ValueError(f"Unknown SDK role {entry.sdk_role!r} in {path}")
    values = {f"post_run_{item}_test": role.get(f"post_run_{item}_test", False) for item in ITEMS}
    return {"config": str(path), "role": entry.sdk_role, "protocol": PROTOCOL, **values,
            "enabled": [item for item in ITEMS if values[f"post_run_{item}_test"]]}
```

**本点源码**　`src/domain_agents/common/agent_sdk/config.py` 第 116～143 行

```python
    def __init__(self, path: Path, document: dict):
        error = next(_CONFIG_VALIDATOR.iter_errors(document), None)
        if error is not None:
            location = ".".join(map(str, error.absolute_path)) or "config"
            label = "Unknown keys" if error.validator == "additionalProperties" else "Invalid configuration"
            raise ValueError(f"{label} at {location}: {error.message}")
        self.path = Path(path).resolve()
        # Installed assets and config travel together; paths never depend on the caller's cwd.
        self.root = self.path.parent
        self.environment = workspace_environment(self.path)
        self.document = document
        self.skill_roots = resolve_skill_roots(_expand(document.get("skill_roots", {}), self.environment), self.root)
        definitions = document.get("application_tools", {})
        if not isinstance(definitions, dict):
            raise TypeError("application_tools must be a mapping")
        self.application_tools = {name: self._application_tool(name, raw) for name, raw in definitions.items()}
        _keys(document.get("roles", {}), set(document.get("roles", {})), "roles")
        # 加载即校验全部角色，防止坏配置潜伏到某次委派才暴露。
        for role_id in document.get("roles", {}):
            self.resolve_role(role_id)

    @classmethod
    def load(cls, path: Path) -> AgentConfig:
        path = Path(path).resolve()
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(document, dict):
            raise TypeError("Agent SDK config must be a mapping")
        return cls(path, document)
```

### D14　所选角色、工具和后端是否可解析

**校验与判断**　通常先影响本次任务，计入的同类失败累计可停。

角色引用循环、角色不存在、模型或系统提示为空、未知内置工具、保留工具名、MCP 工具不是精确名称、超时无效、子角色缺描述等都会使配置无法使用。这些是宿主装载配置的检查。

**本点源码**　`src/domain_agents/common/agent_sdk/config.py` 第 145～224 行

```python
    def resolve_role(self, role_id: str, _stack: tuple[str, ...] = ()) -> ResolvedRole:
        # 配置图不得有环；运行时 max_depth 不能代替静态循环引用检查。
        if role_id in _stack:
            raise ValueError(f"Cyclic subagent roles: {' -> '.join((*_stack, role_id))}")
        if role_id not in self.document.get("roles", {}):
            raise ValueError(f"Unknown role: {role_id}")
        raw = _expand(self.document["roles"][role_id], self.environment)
        backend_id = raw.get("backend", self.document.get("backend", "claude"))
        backend = _expand(self.document.get("backends", {}).get(backend_id, {}), self.environment)
        source = {**self.environment, **backend.get("env", {})}
        model = raw.get("model", backend.get("model")) or source.get("CLAUDE_MODEL") or "sonnet"
        if not isinstance(model, str) or not model.strip():
            raise ValueError(f"Role {role_id} requires a configured claude backend and model")
        prompt = raw.get("system_prompt", {})
        _keys(prompt, {"files", "inline"}, "system_prompt")
        texts = [
            (self.root / file).read_text(encoding="utf-8")
            for file in _names(prompt.get("files", []), "system_prompt.files")
        ]
        texts.append(prompt.get("inline", ""))
        # 文件顺序保留，inline 最后追加，让角色职责可以分文件维护。
        system_prompt = "\n\n".join(texts).strip()
        if not system_prompt:
            raise ValueError(f"Role {role_id} needs a nonempty system prompt")
        tools = raw.get("tools", {})
        _keys(tools, {"builtin", "application", "mcp"}, "tools")
        builtin = tools.get("builtin", "default")
        policy = ToolPolicy(
            None if builtin == "default" else _names(builtin, "tools.builtin"),
            _names(tools.get("application", []), "tools.application"),
            _names(tools.get("mcp", []), "tools.mcp"),
        )
        if set(policy.builtin or ()) - BUILTIN_TOOLS.keys():
            raise ValueError(f"Unknown builtin tools: {sorted(set(policy.builtin) - BUILTIN_TOOLS.keys())}")
        if "delegate" in policy.application:
            raise ValueError("delegate is reserved; declare subagents instead")
        servers = tuple(self._server(name) for name in _names(raw.get("mcp", []), "mcp"))
        # 连接服务不等于开放全部工具；授权必须精确到已选择服务中的工具名。
        for name in policy.mcp:
            if "/" not in name or name.split("/", 1)[0] not in {s.id for s in servers} or "*" in name:
                raise ValueError(f"MCP tool must reference a selected server and exact tool: {name}")
        limits = raw.get("limits", {})
        _keys(limits, {"timeout_sec"}, "limits")
        timeout = limits.get("timeout_sec")
        if timeout is not None and (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("timeout_sec must be positive")
        description = raw.get("description", "")
        if "description" in raw and not description.strip():
            raise ValueError(f"Role {role_id} needs a nonempty description")
        children = {}
        references = raw.get("subagents", [])
        # Legacy mappings remain readable; a role's own description is canonical.
        references = references.items() if isinstance(references, dict) else (
            (name, "") for name in _names(references, "subagents")
        )
        for name, legacy_description in references:
            child = self.resolve_role(name, (*_stack, role_id))
            child_description = child.description or legacy_description
            if not child_description.strip():
                raise ValueError(f"Subagent {name} needs a description on its role definition")
            children[name] = replace(child, description=child_description)
        return ResolvedRole(
            role_id,
            BackendSpec(backend_id, model, claude_environment(model, backend.get("env", {}), self.environment)),
            system_prompt,
            resolve_skills(raw.get("skills", []), self.root, self.skill_roots),
            servers,
            policy,
            timeout,
            children,
            description=description,
            application_tools={
                name: self.application_tools[name] for name in policy.application if name in self.application_tools
            },
        )
```

### D15　应用工具与外部服务声明

**校验与判断**　通常先影响本次任务，计入的同类失败累计可停。

工具名、描述、输入对象、处理器类型、来源文件或模块、函数名需合法。外部服务名称不重复占保留名，启动方式和 URL、命令、头信息等字段不能互相冲突。此处只检查静态定义，不涉及会话内工具调用。

**本点源码**　`src/domain_agents/common/agent_sdk/config.py` 第 226～288 行

```python
    def _application_tool(self, name: str, raw: dict) -> ApplicationToolSpec:
        # 加载配置只校验声明，不执行工具模块；实际 import 推迟到所选角色 bind。
        if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]*", name) or name == "delegate":
            raise ValueError(f"Invalid or reserved application tool name: {name}")
        _keys(raw, {"description", "input_schema", "handler"}, f"application_tools.{name}")
        description = raw.get("description")
        if not isinstance(description, str) or not description.strip():
            raise ValueError(f"Application tool {name} needs a description")
        schema = raw.get("input_schema")
        if not isinstance(schema, dict) or schema.get("type") != "object":
            raise ValueError(f"Application tool {name} input_schema must have type object")
        Draft202012Validator.check_schema(schema)
        handler = raw.get("handler", {})
        if isinstance(handler, dict) and handler.get("type") == "command":
            return ApplicationToolSpec(
                name, description, schema, command_spec=parse_command(handler, schema, self.root, self.environment)
            )
        _keys(handler, {"type", "file", "module", "function"}, f"application_tools.{name}.handler")
        if handler.get("type", "python") != "python":
            raise ValueError(f"Unknown application handler type: {handler.get('type')}")
        source_keys = set(handler) & {"file", "module"}
        if len(source_keys) != 1:
            raise ValueError(f"Application tool {name} handler needs exactly one of file or module")
        function = handler.get("function")
        if not isinstance(function, str) or not function.isidentifier():
            raise ValueError(f"Application tool {name} needs a function name")
        source = handler[next(iter(source_keys))]
        if not isinstance(source, str) or not source.strip():
            raise ValueError(f"Application tool {name} needs a nonempty handler source")
        file = (self.root / source).resolve() if "file" in source_keys else None
        if file is not None and (file.suffix != ".py" or not file.is_file()):
            raise ValueError(f"Application tool {name} file must be an existing Python file: {file}")
        if file is None and not all(part.isidentifier() for part in source.split(".")):
            raise ValueError(f"Application tool {name} has an invalid module name")
        return ApplicationToolSpec(name, description, schema, function, file, source if file is None else None)

    def _server(self, name: str) -> MCPServerSpec:
        # application 留给 SDK 的进程内工具桥，外部服务不能占用这个名称。
        if not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]*", name) or name == "application":
            raise ValueError(f"Invalid or reserved MCP server ID: {name}")
        if name not in self.document.get("mcp_servers", {}):
            raise ValueError(f"Unknown MCP server: {name}")
        raw = _expand(self.document["mcp_servers"][name], self.environment)
        _keys(raw, {"transport", "command", "args", "cwd", "env", "url", "headers"}, "mcp_server")
        kind = raw.get("transport")
        if kind == "stdio":
            if not raw.get("command") or raw.get("url") or raw.get("headers"):
                raise ValueError(f"Invalid stdio server: {name}")
        elif kind in {"http", "sse"}:
            if not raw.get("url") or any(raw.get(key) for key in ("command", "args", "cwd", "env")):
                raise ValueError(f"Invalid remote server: {name}")
        else:
            raise ValueError(f"Unknown MCP transport: {kind}")
        return MCPServerSpec(
            id=name,
            transport=kind,
            command=raw.get("command"),
            args=_names(raw.get("args", []), "mcp.args", unique=False) if raw.get("args") else (),
            cwd=(self.root / raw["cwd"]).resolve() if raw.get("cwd") else None,
            env=raw.get("env"),
            url=raw.get("url"),
            headers=raw.get("headers"),
        )
```

### D16　替换命令模板并冻结后置验证选项

**校验与判断**　通常先影响本次任务，计入的同类失败累计可停。

缺任务书占位、需要运行根或解释器却无法提供、SDK 配置加载失败或找不到 kernel 角色均拒发。精度和性能后置验证各自默认关闭，选择结果记录在本次启动记录中，不能看到配置文件当前值就推断当时是否开启。

**本点源码**　`src/tuner/executors/domain.py` 第 185～205 行

```python
    argv = [str(a) for a in invocation]
    if not any(BRIEF_PLACEHOLDER in a for a in argv):
        raise ValueError(
            f"invocation 缺少 {BRIEF_PLACEHOLDER} 占位——brief 是唯一交付物，"
            "插件收不到委任状＝调起即白跑（登记表装配时已拦，此处兜底）"
        )
    if any(RUN_ROOT_PLACEHOLDER in a for a in argv):
        if run_root is None:
            raise ValueError(
                f"invocation 带 {RUN_ROOT_PLACEHOLDER} 占位但没有 run_root 可替换"
                "——核对派发面后重派"
            )
        argv = [a.replace(RUN_ROOT_PLACEHOLDER, str(run_root)) for a in argv]
    if any(PYTHON_PLACEHOLDER in a for a in argv):
        if python_executable is None:
            raise ValueError(
                f"invocation 带 {PYTHON_PLACEHOLDER} 占位但没有解释器可替换"
                "——核对派发面后重派"
            )
        argv = [a.replace(PYTHON_PLACEHOLDER, python_executable) for a in argv]
    return [a.replace(BRIEF_PLACEHOLDER, str(brief_path)) for a in argv]
```

**本点源码**　`src/tuner/executors/domain.py` 第 1140～1159 行

```python
        argv = resolve_invocation(
            invocation,
            brief_path,
            run_root=Path(deps.run_dir),
            python_executable=sys.executable,
        )
    except ValueError as exc:
        return failed(str(exc) + "——核对注册件 invocation", ERROR_CONTRACT)
    if resume_kernel and "--resume" not in argv:
        argv.append("--resume")

    from tuner.domains.registry import builtin_registry
    from tuner.executors.post_run_verifier import snapshot

    reap_mark = uuid.uuid4().hex
    entry = builtin_registry().entry_for(slot)
    try:
        verification = snapshot(entry) if entry is not None else None
    except (OSError, ValueError, TypeError) as exc:
        return failed(f"无法读取后置验证开关：{exc}。请核对注册角色和 agent-sdk.yaml 后重试", ERROR_CONTRACT)
```

**本点源码**　`src/tuner/executors/post_run_verifier.py` 第 17～35 行

```python
KIND = "domain.post_run_verifier"
PROTOCOL = "aisbench-post-run/v1"
ITEMS = ("accuracy", "performance")


def snapshot(entry):
    if not entry.sdk_config_package:
        return None
    from domain_agents.common.agent_sdk.config import AgentConfig

    override = os.environ.get(entry.sdk_config_env or "")
    path = Path(override or str(files(entry.sdk_config_package) / "agent-sdk.yaml")).resolve()
    config = AgentConfig.load(path)
    role = config.document["roles"].get(entry.sdk_role)
    if role is None:
        raise ValueError(f"Unknown SDK role {entry.sdk_role!r} in {path}")
    values = {f"post_run_{item}_test": role.get(f"post_run_{item}_test", False) for item in ITEMS}
    return {"config": str(path), "role": entry.sdk_role, "protocol": PROTOCOL, **values,
            "enabled": [item for item in ITEMS if values[f"post_run_{item}_test"]]}
```

### D17　生成环境、日志并启动子进程

**执行与异常**　通常先影响本次任务，计入的同类失败累计可停。

单机时注入可见卡号，显式部署时不全局钉卡。给本次进程独立回收标记，继承控制环境并调整导入路径。解释器损坏、日志不可写、创建进程失败、进程组建立失败都可导致任务失败。这里的控制环境与稍后安装的服务环境可能不同。

**本点源码**　`src/tuner/executors/domain.py` 第 283～306 行

```python
    table = dict(os.environ if base is None else base)
    table.pop(ENV_SELF_STOP_S, None)
    table.pop("TUNER_OPTIX_DEADLINE_EPOCH", None)
    for key in drop_env:
        table.pop(key, None)
    if drop_serving_env:
        for key in [key for key in table if _is_serving_env(key)]:
            del table[key]
        for key, value in (serving_env_overlay or {}).items():
            if isinstance(key, str) and isinstance(value, str):
                table[key] = value
    if cards:
        pin = ",".join(str(c) for c in cards)
        table["NPU_VISIBLE_DEVICES"] = pin
        table["ASCEND_RT_VISIBLE_DEVICES"] = pin
    table[ENV_REAP_MARK] = reap_mark
    table[ENV_COMPONENT] = component
    import_root = _tuner_import_root()
    if import_root:
        existing = table.get("PYTHONPATH") or ""
        parts = [p for p in existing.split(os.pathsep) if p]
        if import_root not in parts:
            parts.insert(0, import_root)
        table["PYTHONPATH"] = os.pathsep.join(parts)
```

**本点源码**　`src/tuner/executors/domain.py` 第 1160～1178 行

```python
    component = f"domain:{slot}:c{macro_cycle}-r{round_no}"
    self_stop_s = None
    hyperparam = slot == "hyperparam"
    baseline_env = (
        ((brief.get("baseline_reference") or {}).get("launch") or {}).get("env")
        if hyperparam else None
    )
    env = spawn_env_table(
        self_stop_s=self_stop_s,
        reap_mark=reap_mark,
        component=component,
        cards=None if deployment is not None else grant_cards or None,
        drop_serving_env=hyperparam,
        serving_env_overlay=baseline_env if isinstance(baseline_env, dict) else None,
    )

    started_epoch = time.time()
    # 租约 None＝不设上限：不产 deadline_epoch（记账键保留、值为 null）
    deadline_epoch = None
```

**本点源码**　`src/tuner/executors/domain.py` 第 1181～1198 行

```python
    stdout_path = workspace / (f"spawn.{reap_mark}.stdout.log" if retry else STDOUT_LOG_NAME)
    stderr_path = workspace / (f"spawn.{reap_mark}.stderr.log" if retry else STDERR_LOG_NAME)
    try:
        if reopened_receipt:
            reopened_receipt[0].replace(reopened_receipt[1])
        pid, proc = _launch(
            argv,
            env=env,
            cwd=workspace,
            stdout_path=stdout_path,
            stderr_path=stderr_path,
        )
    except OSError as exc:
        return failed(
            f"插件进程起不来（{type(exc).__name__}: {exc}）——argv 首项 "
            f"{argv[0]!r}（核对注册件 invocation 的可执行面）",
            ERROR_SCRIPT,
        )
```

**本点源码**　`src/tuner/executors/domain.py` 第 596～621 行

```python
    with stdout_path.open("a", encoding="utf-8") as out, stderr_path.open(
        "a", encoding="utf-8"
    ) as err:
        if os.name == "nt":
            proc = subprocess.Popen(  # noqa: S603 - argv 经注册件＋占位替换 seam
                argv,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=err,
                cwd=str(cwd),
                env=env,
                creationflags=(
                    subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
                ),
            )
        else:
            proc = subprocess.Popen(  # noqa: S603 - 同上
                argv,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=err,
                cwd=str(cwd),
                env=env,
                start_new_session=True,
            )
        return proc.pid, proc
```

### D18　启动已成功，进程登记仍可能失败

**执行与异常**　通常先影响本次任务，计入的同类失败累计可停。

写 spawn.json 在创建进程之后。写失败可能留下活着但调度器没法追踪的进程，下一次重试前必须区分“没有登记”和“没有启动”。协议号决定后续是否使用 Kernel 专用退出判定。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`spawn.json`|父进程轮询依据|记录 pid、argv、slot、entry、组件 component、尝试号 spawn_attempt、回收标识 reap_mark、开始和截止时间、post_run_verification、brief/result 路径、stdout_log/stderr_log。Kernel 写 kernel_exit_protocol=1。进程已启动但写盘失败时还会影响 I01、D04。|

**本点源码**　`src/tuner/executors/domain.py` 第 1200～1231 行

```python
    # （POSIX wait 只认生父；跨进程收尸被内核 ECHILD 拒）。dict 键＝pid，
    # 进程退出/崩溃随内存蒸发——那时收尸权一并移交 PID 1，与现状同义。
    _CHILD_PROCS[pid] = proc

    record = {
        "pid": pid,
        "argv": argv,
        "slot": slot,
        "entry": str(params.get("entry") or ""),
        "reap_mark": reap_mark,
        "component": component,
        "spawn_attempt": int(params.get("spawn_attempt") or 1),
        "started_epoch": started_epoch,
        "post_run_verification": verification,
        "deadline_epoch": deadline_epoch,
        "budget_observation_only": True,
        "lease_window_s": lease_window_s,
        "self_stop_s": self_stop_s if self_stop_s is not None and self_stop_s > 0 else None,
        "brief_path": str(brief_path),
        "result_path": str(result_path),
        "stdout_log": str(stdout_path),
        "stderr_log": str(stderr_path),
        **retry_state,
    }
    if supervised:
        from domain_agents.kernel.contracts import atomic_json
        record["kernel_exit_protocol"] = 1
        atomic_json(workspace / SPAWN_FILE_NAME, record)
    else:
        (workspace / SPAWN_FILE_NAME).write_text(
            json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
```

**本点源码**　`src/domain_agents/kernel/contracts.py` 第 41～53 行

```python
def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
        sync_directory(path.parent)
    finally:
        Path(name).unlink(missing_ok=True)
```

## E　子进程入口与 SDK 调用前的恢复

这里属于确定性宿主逻辑。第一次加载在入口，第二次在启动器。启动器可能直接修复收尾。普通启动在发出 SDK 请求处截止，E13 只记录宿主怎样报告进度。

|编号|检查或动作|主要影响|
|---|---|---|
|E01|必填启动参数和第一次读取任务书|先影响子进程，再由父进程决定重试、拒收或阻塞|
|E02|工作区执行锁和历史安装优先级|先影响子进程，再由父进程决定重试、拒收或阻塞|
|E03|能否在这个工作区新开或续跑|命中特定条件时可一次中断整次运行|
|E04|启动早期就死掉，能否从零恢复|按条件跳过、重试、继续或改走其他路径|
|E05|写运行状态、注入清理与审查、第二次读任务书|先影响子进程，再由父进程决定重试、拒收或阻塞|
|E06|只补收尾的入口和冻结交付|可阻止本次安装，整次是否停由父进程另判|
|E07|收尾恢复时的交互账及调用信息|可阻止本次安装，整次是否停由父进程另判|
|E08|有效配方与 Kernel 参数|先影响子进程，再由父进程决定重试、拒收或阻塞|
|E09|剩余交互额度与原始开始时刻|先影响子进程，再由父进程决定重试、拒收或阻塞|
|E10|宿主在调用前、取件时和算用量时能否重读状态记录|先影响子进程，再由父进程决定重试、拒收或阻塞|
|E11|启动前恢复隔离目录|先影响子进程，再由父进程决定重试、拒收或阻塞|
|E12|调用前组装恢复摘要和请求|先影响子进程，再由父进程决定重试、拒收或阻塞|
|E13|进度记录能否代表最终交付|按条件跳过、重试、继续或改走其他路径|

### E01　必填启动参数和第一次读取任务书

**校验与判断**　先影响子进程，再由父进程决定重试、拒收或阻塞。

缺命令参数由解析器拒绝。文件打不开、格式错误或前面列出的本地结构、主机、授权、路径检查任一失败，入口直接返回非零。此时甚至可能没写本次退出报告，所以不能保证错误一定呈现为 invalid_brief。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`--brief / --run-root`|输入文件与运行根目录|缺参数可返回 2。两次读取任务书时都执行 C04～C22 字段表及路径边界检查。入口加载异常通常返回 1。|

**本点源码**　`src/domain_agents/kernel/kernel_agent_entry.py` 第 175～187 行

```python
    parser.add_argument("--brief", required=True, help="handoff_brief.json 落盘路径")
    parser.add_argument("--run-root", required=True, help="run 目录绝对路径")
    parser.add_argument("--resume", action="store_true", help="从同一工作区最后完整轮次续跑")
    args = parser.parse_args(argv)
    try:
        from .context import KernelContext
        from .lifecycle import run_attempt

        context = KernelContext.load(Path(args.brief), Path(args.run_root))
        return run_attempt(context, lambda resume: _invoke(args, resume), resume=args.resume)
    except Exception as exc:  # noqa: BLE001 - 进程壳：任何失败都转 stderr＋非零退出
        print(f"{ENTRY_NAME}: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
```

**本点源码**　`src/domain_agents/kernel/context.py` 第 45～53 行

```python
    @classmethod
    def load(cls, brief_path: Path, run_root: Path) -> KernelContext:
        return cls.from_brief(read_json(brief_path), run_root)

    @classmethod
    def from_brief(cls, brief: dict, run_root: Path) -> KernelContext:
        """Use the same path and contract rules for execution and evidence verification."""
        warnings = check_brief(brief)
        hardware = brief["identity"]["hardware"]
```

**本点源码**　`src/domain_agents/kernel/contracts.py` 第 77～80 行

```python
def check_brief(data: dict) -> list[str]:
    from .domain_contract import validate_brief

    validate_brief(data)
```

### E02　工作区执行锁和历史安装优先级

**执行与异常**　先影响子进程，再由父进程决定重试、拒收或阻塞。

这把锁覆盖整次执行，与父进程只保护启动动作的锁不同。先解析原报告并处理安装恢复，命中已完成会改写成功报告直接退出。锁冲突、旧报告损坏或恢复失败可能发生在新运行报告落盘之前。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`.kernel-attempt.lock`|一个工作区仅容一个尝试|拿锁后先查旧退出报告和安装记录。恢复出匹配的成功安装可直接退出，不再调用 SDK。|

**本点源码**　`src/domain_agents/kernel/lifecycle.py` 第 184～197 行

```python
def run_attempt(context, invoke, *, resume):
    """Own the workspace until the final status and any committed round are visible."""
    from tuner.executors.domain import ENV_REAP_MARK

    path = context.writable(context.workspace / REPORT_NAME)
    with exclusive_lock(context.writable(context.workspace / ".kernel-attempt.lock")):
        from .runtime_install import recover_install
        previous = read_json(path) if path.is_file() else {}
        recovered = recover_install(context, attempt_id=previous.get("attempt_id"))
        if recovered is not None:
            previous.update(state="succeeded", reason=None, message="", exit_code=0)
            atomic_json(path, previous)
            return 0
        report = _report(context.brief, os.getpid(), os.environ.get(ENV_REAP_MARK) or uuid.uuid4().hex)
```

**本点源码**　`src/domain_agents/kernel/lifecycle.py` 第 45～56 行

```python
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
                raise KernelBusy(f"another kernel operation holds {path.name}") from exc
            raise
```

### E03　能否在这个工作区新开或续跑

**校验与判断**　命中特定条件时可一次中断整次运行。

新开却已有状态链、会话归属冲突、续跑找不到状态链、已有正式交付、旧回执不符合中间状态，都可能拒绝。新开冲突保留旧报告。续跑确认无效则写 invalid_state，父进程通常一次即停，仍有外部停止和网关例外。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`--resume`|沿用原工作区|新任务发现已有状态链、会话 brief_sha256 属于另一份任务书时拒绝。续跑要求存在状态链且没有正式交付回执。|
|`invocation_receipt.json`|兼容旧收尾记录|续跑时已有该文件，仅 state=deliver 且不含 result_sha256、sdk_status 才允许继续走收尾。存在正式 launcher-delivery.json 会拒绝重开。|

**本点源码**　`src/domain_agents/kernel/lifecycle.py` 第 140～158 行

```python
def _validate_attempt(context, *, resume):
    """states/ 状态链的存在性门禁（原 checkpoints.validate_attempt 的等价判定）。"""
    if not resume:
        if _has_state_chain(context.workspace):
            raise ContractError("kernel state chain already exists; resume the original brief with --resume")
        session = context.workspace / ".kernel-local-session.json"
        if session.exists() and read_json(session).get("brief_sha256") != digest(context.brief):
            raise ContractError("workspace already belongs to a different brief")
    elif not _has_state_chain(context.workspace):
        raise ContractError("no kernel state chain for this brief; start a fresh attempt")
    elif (context.evidence / DELIVERY_RECEIPT).exists():
        raise ContractError("kernel already delivered a final invocation receipt")
    elif (context.evidence / "invocation_receipt.json").exists():
        receipt = read_json(context.evidence / "invocation_receipt.json")
        # A state-machine deliver receipt is written before the launcher finishes.
        # Keep legacy final receipts and host fallback receipts terminal.
        if (receipt.get("state") != "deliver" or "result_sha256" in receipt
                or "sdk_status" in receipt):
            raise ContractError("kernel already delivered a final invocation receipt")
```

**本点源码**　`src/domain_agents/kernel/lifecycle.py` 第 198～205 行

```python
        try:
            resume = _resume_mode(context, resume, path)
        except ContractError as exc:
            if not resume:
                # A fresh attempt rejected because the workspace already holds
                # state is a stray spawn, not this workspace's history: leave
                # the previous attempt's terminal record exactly as it is.
                raise
```

**本点源码**　`src/domain_agents/kernel/lifecycle.py` 第 211～215 行

```python
            report.update(state="failed", reason="invalid_state",
                          message=f"{type(exc).__name__}: {exc}"[:4096], exit_code=1)
            atomic_json(path, report)
            print(f"kernel-agent-entry: {report['message']}", file=sys.stderr)
            return report["exit_code"]
```

### E04　启动早期就死掉，能否从零恢复

**校验与判断**　按条件跳过、重试、继续或改走其他路径。

要求正在续跑、原报告在场、结果和旧调用回执均不在、原任务书摘要相同、状态为运行中或失败。还要按新开重新检查。配额调用沿用原始时钟。条件不符回到上面的无效恢复处理。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`早期失败恢复`|没有可用状态链时的例外|只有续跑、旧退出文件在、结果和旧回执都缺失、同一 brief 摘要且旧状态 running 或 failed 才尝试按新任务重验。恢复拒绝可写 invalid_state。|

**本点源码**　`src/domain_agents/kernel/lifecycle.py` 第 161～181 行

```python
def _resume_mode(context, resume, path):
    try:
        _validate_attempt(context, resume=resume)
    except ContractError:
        # The entry can die between publishing "running" and creating the first
        # state. Only that same frozen invocation may restart from zero.
        if (not resume or not path.is_file() or context.result_path.exists()
                or (context.evidence / "invocation_receipt.json").exists()):
            raise
        previous = read_json(path)
        if (previous.get("brief_sha256") != digest(context.brief)
                or previous.get("state") not in {"running", "failed"}):
            raise
        _validate_attempt(context, resume=False)
        # start() records the session before the first manifest is published.
        # Legacy invocations renew their lease. Quota invocations keep the original
        # deadline, including an interruption before initial checkpoint publication.
        if (context.workspace / ".kernel-local-session.json").exists():
            context.start(renew=context.brief["process"].get("round_budget") is None)
        return False
    return resume
```

### E05　写运行状态、注入清理与审查、第二次读任务书

**执行与异常**　先影响子进程，再由父进程决定重试、拒收或阻塞。

选择显式配置、环境变量或随包配置。写 running 后才调用启动器。启动器再次载入文件并重复本地检查。此处没有直接比较两次载入的对象，不能保证两次之间的合法改动必被发现。有授权却没有清理能力会直接拒绝。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`cleanup`|启动器负责的清理步骤|有资源授权时必须提供。缺失在 SDK 前失败。|

**本点源码**　`src/domain_agents/kernel/lifecycle.py` 第 216～222 行

```python
        with _stop_signals() as received:
            try:
                atomic_json(path, report)
                invoke(resume)
                report.update(state="succeeded", exit_code=0)
            except (Exception, KeyboardInterrupt, asyncio.CancelledError, _Stopped) as exc:
                _exception_failure(report, exc)
```

**本点源码**　`src/domain_agents/kernel/kernel_agent_entry.py` 第 127～138 行

```python
    if cli_value:
        return cli_value
    env_value = os.environ.get(CONFIG_ENV_VAR)
    if env_value:
        return env_value
    packaged = packaged_config_path()
    if packaged is not None:
        return str(packaged)
    raise RuntimeError(
        f"{ENTRY_NAME}: 定位不到随包的 {CONFIG_RESOURCE_REL}，且未给 --config／"
        f"{CONFIG_ENV_VAR}——包资源面异常（装机不完整），请核安装体"
    )
```

**本点源码**　`src/domain_agents/kernel/kernel_agent_entry.py` 第 144～157 行

```python
    async def review(context: Any, result: dict[str, Any], check: dict[str, Any]) -> dict[str, Any]:
        return await spine_review(context.brief, result)

    asyncio.run(
        invoke_kernel(
            brief_path=Path(args.brief),
            run_root=Path(args.run_root),
            config_path=Path(resolve_config_path(args.config)),
            run_dir=Path(args.run_root),
            review=review,
            cleanup=kernel_cleanup,
            resume=resume,
        )
    )
```

**本点源码**　`src/domain_agents/kernel/launcher.py` 第 43～47 行

```python
    context = KernelContext.load(brief_path, run_root)
    async with execution_progress(context, _attempt_id(context)) as progress:
        return await _invoke_kernel(context=context, brief_path=brief_path, config_path=config_path,
                                    run_dir=run_dir, cleanup=cleanup, review=review, sdk=sdk,
                                    resume=resume, progress_store=progress)
```

**本点源码**　`src/domain_agents/kernel/launcher.py` 第 57～61 行

```python
    if context.brief["resource_grant"] is not None and cleanup is None:
        raise ContractError("leased standalone invocation requires a resource cleanup callback")
    checkpoint_path = context.writable(context.evidence / FINALIZATION_CHECKPOINT)
    if resume and checkpoint_path.is_file() and not (context.evidence / DELIVERY_RECEIPT).exists():
        return await _resume_finalization(context, checkpoint_path, cleanup, review, progress_store)
```

### E06　只补收尾的入口和冻结交付

**校验与判断**　可阻止本次安装，整次是否停由父进程另判。

必须是续跑、有收尾检查点且无正式交付回执。先重读已提交终态所指的结果，再核对任务书、终态、结果摘要和成功状态。旧文件被移动时更早就读失败，尚未进入摘要判断。这条路径不会再次调用模型。例如原结果是 kernel_result.json，改名成 kernel_result.json.rejected-… 后，终态里原先的路径不会自动跟着变。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`launcher-finalization.json`|仅重做收尾的入口|resume 且有此检查点且无正式回执才走。先读检查点，再按 F08 读取终态和原结果。结果被 D07 改名时这里即可报文件不存在。|
|`brief_sha256`|任务书内容摘要|须等于当前 brief 摘要，防止复用别的派单。|
|`terminal_sha256`|已提交终态摘要|须等于当前已提交终态的 sha256。仅有草稿不满足。|
|`result_sha256`|终态结果对象摘要|须等于重新读取的结果摘要。手改结果也会使旧检查点失配。|
|`sdk_status`|原 SDK 调用状态|必须为 completed。前四项任一不符报 checkpoint differs from the frozen delivery。|

**本点源码**　`src/domain_agents/kernel/launcher.py` 第 59～61 行

```python
    checkpoint_path = context.writable(context.evidence / FINALIZATION_CHECKPOINT)
    if resume and checkpoint_path.is_file() and not (context.evidence / DELIVERY_RECEIPT).exists():
        return await _resume_finalization(context, checkpoint_path, cleanup, review, progress_store)
```

**本点源码**　`src/domain_agents/kernel/launcher.py` 第 199～209 行

```python
async def _resume_finalization(context, checkpoint_path, cleanup, review, progress_store):
    """Retry only host-side finalization of the same successful SDK invocation."""
    from domain_agents.common.agent_sdk.models import AgentResult
    from .progress import finalizing

    checkpoint = read_json(checkpoint_path)
    tip, result_data = _terminal_delivery(context)
    expected = {"brief_sha256": digest(context.brief), "terminal_sha256": tip.sha256,
                "result_sha256": digest(result_data), "sdk_status": "completed"}
    if any(checkpoint.get(key) != value for key, value in expected.items()):
        raise ContractError("Kernel finalization checkpoint differs from the frozen delivery")
```

### E07　收尾恢复时的交互账及调用信息

**校验与判断**　可阻止本次安装，整次是否停由父进程另判。

前后计数必须单调且差值等于原调用量。磁盘账允许停在写前或写后。重建返回对象需要调用 ID 和跟踪路径，随后补账、再清理、重做交付检查。任何一步失败都可能消耗第二次机会。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`turns_before / turns_used`|原调用前计数和调用后累计计数|都是整数，0 ≤ 前值 ≤ 后值。磁盘账本须等于前值或后值。|
|`usage.num_turns`|本次实际交互数|整数且等于后值减前值。不匹配报 checkpoint differs from the turn ledger。|
|`invocation_id / trace_dir`|原调用标识和跟踪目录|复建返回对象时按字段读取，缺字段可抛错。backend_session_id 是可选会话 ID。恢复成功仍需写回轮数并清理，再进 F10～F23。|

**本点源码**　`src/domain_agents/kernel/launcher.py` 第 210～226 行

```python
    before, total = checkpoint.get("turns_before"), checkpoint.get("turns_used")
    usage = checkpoint.get("usage")
    turns = usage.get("num_turns") if isinstance(usage, dict) else None
    if (type(before) is not int or type(total) is not int or not 0 <= before <= total
            or type(turns) is not int or turns != total - before
            or read_turns(context.workspace) not in {before, total}):
        raise ContractError("Kernel finalization checkpoint differs from the turn ledger")
    result = AgentResult(role_id="kernel", run_id=context.brief["run_id"],
                       invocation_id=checkpoint["invocation_id"], status=checkpoint["sdk_status"],
                       text="", data=result_data, backend_session_id=checkpoint.get("backend_session_id"),
                       usage=usage, trace_dir=Path(checkpoint["trace_dir"]), error=None)
    record_turns(context.workspace, total)
    with finalizing(progress_store, cleanup is not None):
        if cleanup is not None:
            await cleanup(context)
    await _finish_delivery(context, result_data, total, checkpoint["sdk_status"], review)
    return result
```

### E08　有效配方与 Kernel 参数

**校验与判断**　先影响子进程，再由父进程决定重试、拒收或阻塞。

launch.recipe_ref 必须受只读范围覆盖。旧 tuning 分组拒绝，kernel 必须是对象。max_rounds 为轮数上限，no_gain_rounds 为无收益轮数，均为空或正整数。no_gain_pct 是非负有限百分比，不能为 null。cann_auto_clone 是布尔授权。旧目标字段会移除。还有旧轮数模式冲突检查。保存实际配置失败同样阻止调用。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`config / options`|SDK 配置和有效参数|按 --config、TUNER_KERNEL_AGENT_CONFIG、随包配置查找。加载、写 effective-kernel-config.json、构造请求、初始化 SDK 失败都无法发起本次调用。|

**本点源码**　`src/domain_agents/kernel/config.py` 第 13～31 行

```python
def load_config(context):
    ref = context.brief["baseline_reference"]["launch"]["recipe_ref"]
    path = Path(ref)
    path = path.resolve() if path.is_absolute() else contained(context.run_root, path)
    if not any(path == root or path.is_relative_to(root) for root in context.read_only):
        raise ContractError("Kernel recipe must be covered by read_only_paths")
    resolved = read_json(path)
    if "tuning" in resolved:
        raise ContractError("legacy tuning is removed; migrate to kernel using the setup tool")
    section = "kernel" if "kernel" in resolved else None
    raw = resolved.get("kernel", {})
    if not isinstance(raw, dict):
        raise ContractError("kernel must be an object")
    options = {"max_rounds": None,
               "no_gain_rounds": None, "no_gain_pct": 0,
               "cann_auto_clone": False}
    options.update(raw)
    # 不向 Agent 暴露已废弃的吞吐目标。
    options.pop("goal_throughput_pct", None)
```

**本点源码**　`src/domain_agents/kernel/config.py` 第 38～58 行

```python
    if (context.brief["process"].get("round_budget") is not None
            and not context.brief["process"].get("budget_control")
            and options["max_rounds"] is not None):
        raise ContractError("round_budget conflicts with kernel.max_rounds")
    for key in ("max_rounds", "no_gain_rounds"):
        value = options[key]
        if value is not None and (type(value) is not int or value < 1):
            raise ContractError(f"kernel.{key} must be a positive integer or null")
    for key in ("no_gain_pct",):
        value = options[key]
        if value is not None:
            finite_number(value, f"kernel.{key}")
            if value < 0:
                raise ContractError(f"kernel.{key} must be nonnegative")
        elif key == "no_gain_pct":
            raise ContractError("kernel.no_gain_pct cannot be null")
    if type(options["cann_auto_clone"]) is not bool:
        raise ContractError("kernel.cann_auto_clone must be boolean")
    brief = copy.deepcopy(context.brief)
    return {"options": options, "section": section, "recipe_ref": str(path),
            "recipe_sha256": digest(resolved), "brief": brief}
```

**本点源码**　`src/domain_agents/kernel/launcher.py` 第 65～69 行

```python
        from .config import load_config

        kernel_config = {k: v for k, v in load_config(context).items() if k != "brief"}
        atomic_json(context.writable(context.evidence / "workflow/effective-kernel-config.json"),
                    kernel_config)
```

### E09　剩余交互额度与原始开始时刻

**校验与判断**　先影响子进程，再由父进程决定重试、拒收或阻塞。

交互账缺文件按 0，坏文件或负值拒绝。非协作模式扣除此前交互数，剩余为零也不再发起。协作模式让角色按预算管理，SDK 不传硬交互上限和硬超时。会话摘要冲突、控制时钟未启动、系统时间倒退仍会拒绝。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`max_turns`|跨尝试可用轮数|非协作模式且设限时减去已用轮数，结果 ≤0 直接拒绝。budget_control 在场时走协作模式，SDK 的 max_turns 和 timeout_sec 传空。|
|`started_epoch`|原任务开始时刻|控制对象存在却尚未记录开始时间、工作区绑定摘要变化、系统时钟早于原会话开始，均可在计算剩余量时拒绝。|

**本点源码**　`src/domain_agents/kernel/turn_usage.py` 第 16～27 行

```python
def read_turns(workspace: Path | str) -> int:
    path = turn_usage_path(workspace)
    if not path.is_file():
        return 0
    try:
        data = read_json(path)
    except ContractError as exc:
        raise ContractError(f"Kernel turn usage file is unreadable: {exc}") from exc
    value = data.get("turns_used")
    if type(value) is not int or value < 0:
        raise ContractError("Kernel turn usage file is invalid: turns_used must be a nonnegative integer")
    return value
```

**本点源码**　`src/domain_agents/kernel/launcher.py` 第 70～79 行

```python
        used_turns = read_turns(context.workspace)
        cooperative = context.brief["process"].get("budget_control") is not None
        budget = context.brief["process"].get("budget") or {}
        max_turns = budget.get("max_turns")
        if cooperative or max_turns is None:
            maximum = None
        else:
            maximum = max_turns - used_turns
            if maximum <= 0:
                raise ContractError("shared Kernel turn budget exhausted")
```

**本点源码**　`src/domain_agents/kernel/context.py` 第 138～169 行

```python
        control = self.brief["process"].get("budget_control")
        if control is not None and control["started_epoch"] is None:
            raise ContractError("budget_control requires the original role start before execution")
        path = self.writable(self.workspace / ".kernel-local-session.json")
        signature = digest(self.brief)
        if path.exists():
            state = read_json(path)
            if state.get("brief_sha256") != signature:
                raise ContractError("workspace already belongs to a different brief; use a new workspace")
            if not renew:
                return state
        now = time.time()
        state = {"brief_sha256": signature, "started_epoch": now,
                 "started": datetime.fromtimestamp(now, UTC).isoformat(),
                 "brief_id": self.brief["brief_id"], "local_profile": LOCAL_PROFILE}
        atomic_json(path, state)
        return state

    def remaining(self, *, allow_expired: bool = False) -> float:
        state = self.start()
        started = state["started_epoch"]
        elapsed = time.time() - started
        if elapsed < 0:
            raise ContractError("clock moved backwards; refusing to extend execution window")
        control = self.brief["process"].get("budget_control")
        if control is not None:
            deadline = control["deadline_epoch"]
            remaining = deadline - time.time() if deadline is not None else float("inf")
            # Admission reads the actual clock; individual restore/validation commands
            # retain a window after expiry so a budget never prevents clean delivery.
            return remaining if allow_expired else max(120, remaining)
        return float("inf")
```

### E10　宿主在调用前、取件时和算用量时能否重读状态记录

**校验与判断**　先影响子进程，再由父进程决定重试、拒收或阻塞。

调用前、返回取件、用量重算三个入口都要读磁盘状态。无历史时可初始化。有历史则查链头、前后引用、摘要、次序、轮号、是否已提交、已存记录的结构和快照。文件游离、分叉、修改或快照丢失都可让宿主无法继续。返回后才读失败则阻止安装，计量时才读失败可能只记进度未验证或导致验收失败。这里仅列宿主读盘条件，不展开会话内各业务状态的校验。

**本点源码**　`src/domain_agents/kernel/launcher.py` 第 80 行

```python
        resume_digest = Engine(context.workspace, context.brief).resume()["digest"]
```

**本点源码**　`src/domain_agents/kernel/launcher.py` 第 179～181 行

```python
    engine = Engine(context.workspace, context.brief)
    chain = engine.load_chain()
    tip = chain.committed_tip
```

**本点源码**　`src/domain_agents/kernel/round_budget.py` 第 27～31 行

```python
def _chain(workspace, brief):
    try:
        return Engine(Path(workspace), brief).load_chain()
    except ContractError as exc:
        raise ContractError(f"round accounting requires a valid state chain: {exc}") from exc
```

**本点源码**　`src/domain_agents/kernel/state_machine/engine.py` 第 234～264 行

```python
    def load_chain(self) -> Chain:
        files: dict[str, StateFile] = {}
        if self.states_dir.is_dir():
            for path in sorted(self.states_dir.glob("*.json")):
                if parse_filename(path.name) is None:
                    continue
                data = read_json(path)
                files[path.name] = StateFile(
                    path.name, path, data, hashlib.sha256(path.read_bytes()).hexdigest())
        chain = Chain()
        if not files:
            return chain
        head = files.get("setup.json")
        if head is None:
            if set(files) == {"aborted.json"}:
                head = files["aborted.json"]
            else:
                raise ContractError("states/ 缺少链头 setup.json")
        ordered = [head]
        while True:
            successors = [f for f in files.values() if f.meta.get("prev_file") == ordered[-1].name]
            if len(successors) > 1:
                raise ContractError(f"状态链分叉: {ordered[-1].name} 存在多个后继")
            if not successors:
                break
            ordered.append(successors[0])
        if len(ordered) != len(files):
            orphans = sorted(set(files) - {f.name for f in ordered})
            raise ContractError(f"状态链存在游离文件: {orphans}")
        if head.meta.get("prev_file") is not None:
            raise ContractError("链头 prev_file 必须为 null")
```

**本点源码**　`src/domain_agents/kernel/state_machine/engine.py` 第 271～310 行

```python
            if meta.get("schema_version") != SCHEMA_VERSION:
                raise ContractError(f"{entry.name}: schema_version 应为 {SCHEMA_VERSION}")
            if meta.get("state") != state:
                raise ContractError(f"{entry.name}: meta.state 与文件名不符")
            # setup/deliver/aborted 文件名无轮号，轮号以 meta 为准
            round_no = meta.get("round") if state in ("setup", "deliver", "aborted") else file_round
            if meta.get("round") != round_no:
                raise ContractError(f"{entry.name}: meta.round 与文件名不符")
            prev = ordered[index - 1] if index else None
            if prev is not None:
                if meta.get("prev_file") != prev.name or meta.get("prev_sha256") != prev.sha256:
                    raise ContractError(
                        f"{entry.name}: prev_file/prev_sha256 与上一状态不符——历史链被篡改")
                if state not in TRANSITIONS[prev.state]:
                    raise ContractError(f"{entry.name}: 非法迁移 {prev.state} -> {state}")
                want_round = prev.meta["round"] + 1 if state == "plan" else prev.meta["round"]
                if round_no != want_round:
                    raise ContractError(f"{entry.name}: 轮号应为 {want_round}，实际为 {round_no}")
            elif state == "setup" and round_no != 0:
                raise ContractError("setup 轮号必须为 0")
            if index < len(ordered) - 1 and entry.status != "committed":
                raise ContractError(f"{entry.name}: 非链尾文件必须为 committed")
            if entry.status not in ("draft", "committed"):
                raise ContractError(f"{entry.name}: 非法 status {entry.status!r}")

            if entry.status == "committed":
                problems = self._compare_meta(
                    entry, self._meta_fields(state, round_no, prev, chain.ledger), committed=True)
                if problems:
                    raise ContractError(f"{entry.name}: meta 与链上重算不符（疑似篡改）: {problems}")
                schema_errors = schemas.validate(state, entry.data)
                if not schema_errors:
                    schema_errors = fusion.validate(self.workspace, chain.ledger, state, round_no,
                                                    entry.data, replay=True)
                if schema_errors:
                    first = schema_errors[0]
                    raise ContractError(
                        f"{entry.name}: 已提交文件结构校验失败（{len(schema_errors)} 处，"
                        f"首例 {first[0]}: {first[1]}）——历史链被篡改")
                self._apply(chain.ledger, state, round_no, entry.data)
```

**本点源码**　`src/domain_agents/kernel/state_machine/engine.py` 第 316～326 行

```python
        if ledger.original_fingerprint is not None:
            for name, want in (("original", ledger.original_fingerprint),
                               ("verified_best", ledger.verified_best_fingerprint),
                               ("working", ledger.working_fingerprint)):
                if not self.snapshots.exists(name):
                    raise ContractError(f"快照缺失: states/snapshots/{name}")
                actual = self.snapshots.fingerprint(name)
                if actual != want:
                    raise ContractError(
                        f"快照 {name} 指纹与状态链不符（链上 {want}，盘上 {actual}）——疑似篡改")
        return chain
```

### E11　启动前恢复隔离目录

**执行与异常**　先影响子进程，再由父进程决定重试、拒收或阻塞。

已有终态只返回恢复摘要。已有提交但下一步非法则拒绝。未完成的修改可能先备份差异再还原，部分阶段只告警。读写失败可能连 SDK 都没启动。这里还原的是候选隔离目录，不会替代对已安装插件的回滚。

**本点源码**　`src/domain_agents/kernel/state_machine/engine.py` 第 510～534 行

```python
        if not self.states_dir.is_dir() or not any(
                parse_filename(p.name) for p in self.states_dir.glob("*.json")):
            name = self._write_draft("setup", 0, None, Ledger())
            digest = self._digest(Chain(), situation="initialized_fresh",
                                  draft=f"states/{name}", warnings=warnings)
            return {"ok": True, "digest": digest}
        chain = self.load_chain()
        tip = chain.tip
        ledger = chain.ledger
        isolated = self._context(ledger, tip.meta["round"]).isolated_path()

        if tip.status == "committed":
            if tip.state in TERMINAL:
                situation = "terminal"
                draft_name = None
            else:
                next_state = tip.data.get("decision", {}).get("next_state")
                if next_state not in TRANSITIONS[tip.state]:
                    raise ContractError(
                        f"{tip.name}: decision.next_state={next_state!r} 非法，无法自动续跑")
                round_no = self._next_round(next_state, tip)
                draft_name = f"states/{self._write_draft(next_state, round_no, tip, ledger)}"
                situation = "resumed_from_committed"
        else:
            draft_name = f"states/{tip.name}"
```

**本点源码**　`src/domain_agents/kernel/state_machine/engine.py` 第 535～567 行

```python
            if tip.state == "implement":
                # 高危现场：先备份脏树 diff 再精确还原至 working
                rel = f"evidence/crash_recovery/r{tip.meta['round']:02d}_partial.diff"
                if isolated is not None and isolated.is_dir() and self.snapshots.exists("working"):
                    self.snapshots.backup_diff("working", isolated, self.workspace / rel)
                    partial_diff = rel
                    self.snapshots.restore("working", isolated)
                situation = "recovered_implement_draft"
            elif tip.state == "verify":
                if isolated is not None and isolated.is_dir() and self.snapshots.exists("working"):
                    self.snapshots.restore("working", isolated)
                situation = "recovered_verify_draft"
            elif tip.state == "deliver":
                if isolated is not None and self.snapshots.exists("verified_best"):
                    diffs = self.snapshots.diff_against("verified_best", isolated)
                    if diffs:
                        warnings.append(
                            f"isolated_source_root 与 verified_best 不一致（{len(diffs)} 处），"
                            "交付前须恢复一致")
                situation = "resume_deliver_draft"
            elif tip.state in ("setup", "plan"):
                if isolated is not None and self.snapshots.exists("working"):
                    diffs = self.snapshots.diff_against("working", isolated)
                    if diffs:
                        warnings.append(
                            f"isolated_source_root 与 working 不一致（{len(diffs)} 处）——"
                            "未提交改动将在 implement 恢复时被覆盖")
                situation = "resume_draft"
            else:
                situation = "resume_aborted_draft"
        digest = self._digest(chain, situation=situation, draft=draft_name,
                              warnings=warnings, partial_diff=partial_diff)
        return {"ok": True, "digest": digest}
```

### E12　调用前组装恢复摘要和请求

**执行与异常**　先影响子进程，再由父进程决定重试、拒收或阻塞。

取得恢复摘要，拼入完整任务书与配置，创建 SDK 并发起一次 kernel 调用。读取状态、序列化、依赖加载、配置初始化、请求发送或等待时出错均可能得不到正常返回。已有终态的普通续跑仍可能发起确认调用，区别于只补收尾。到 run_role 为止，后面跳过会话内执行。

**本点源码**　`src/domain_agents/kernel/launcher.py` 第 80～103 行

```python
        resume_digest = Engine(context.workspace, context.brief).resume()["digest"]
        prompt = (
            f"冻结输入文件：{brief_path}\nrun_root：{context.run_root}\n"
            f"支持命令的 Python 解释器：{sys.executable}\n"
            f"Kernel 有效配置：{json.dumps(kernel_config['options'], ensure_ascii=False)}\n"
            f"状态机 Resume Digest：{json.dumps(resume_digest, ensure_ascii=False)}\n"
            + ("本次为宿主续跑调用；凭 states/ 状态链接续，不要假设推理服务仍在线。\n" if resume else "")
            + ("状态链已达终态，请确认已有交付并结束本次 SDK 会话，不再启动寻优或改写交付。\n"
               if resume_digest["situation"] == "terminal" else "")
            + frozen
        )
        if sdk is None:
            from domain_agents.common.agent_sdk import AgentSDK
            # max_depth=1：装配注册的原生子代理（profile-agent）；max_calls=32：
            # 根调用与每次原生 spawn 各扣一次，须给子代理留预算（真机实锤）。
            sdk = AgentSDK(config_path=config_path, max_depth=1, max_calls=32)
        remaining_s = context.remaining()
        kwargs = {"prompt": prompt, "workspace": context.workspace, "run_dir": run_dir,
                  "run_id": context.brief["run_id"],
                  "timeout_sec": None if cooperative or not math.isfinite(remaining_s) else remaining_s,
                  "max_turns": maximum, "result_path": context.result_path}
        if cooperative:
            kwargs["cooperative_budget"] = True
        result = await sdk.run_role("kernel", **kwargs)
```

### E13　进度记录能否代表最终交付

**执行与异常**　按条件跳过、重试、继续或改走其他路径。

进入会话、心跳、清理、验收分别有进度状态。若调用或清理异常，更新状态后仍会抛出。进度写入的保护不能吞掉业务异常。只看到 finalizing、清理完成或心跳停止均不能推断安装成功。

**本点源码**　`src/domain_agents/kernel/progress.py` 第 71～96 行

```python
async def execution_progress(context, execution_id=None):
    store = RoleStateStore(context, execution_id or uuid4().hex)
    context._role_progress = store
    store.safe(store.initialize)
    store.safe(lambda: store.lifecycle("running"))
    heartbeat = asyncio.create_task(_heartbeat(store))
    try:
        yield store
        store.safe(lambda: _delivered(store))
    except BaseException as exc:
        status = "cancelled" if isinstance(exc, (asyncio.CancelledError, KeyboardInterrupt)) else "failed"
        if isinstance(exc, SDKInvocationError):
            status = {"timed_out": "timed_out", "cancelled": "cancelled"}.get(exc.status, "failed")
        elif not isinstance(exc, Exception) and status != "cancelled":
            status = "interrupted"
        error = {"type": type(exc).__name__, "message": str(exc)}
        def failed_check(state):
            if state["finalization"]["delivery_check"] == "running":
                state["finalization"]["delivery_check"] = "failed"
        store.safe(lambda: store.mutate(failed_check))
        store.safe(lambda: store.lifecycle(status, error=error))
        raise
    finally:
        heartbeat.cancel()
        with suppress(asyncio.CancelledError):
            await heartbeat
```

**本点源码**　`src/domain_agents/kernel/progress.py` 第 100～111 行

```python
def finalizing(store, has_cleanup):
    store.safe(lambda: store.lifecycle("finalizing"))
    store.safe(lambda: store.mutate(lambda state: state["finalization"].update(cleanup="running")))
    outcome = "completed" if has_cleanup else "skipped"
    try:
        yield
    except BaseException:
        outcome = "failed"
        raise
    finally:
        store.safe(lambda: store.mutate(lambda state: state["finalization"].update(cleanup=outcome)))
    store.safe(lambda: store.mutate(lambda state: state["finalization"].update(delivery_check="running")))
```

## F　SDK 返回后，能否把结果交给安装器

F01～F09 取回结果和清理。F10～F18 审整份结果。F19～F23 审提案及证据。F24～F27 对正向交付套用独立通用规则。任一强制条件失败都可能使全部文件无法安装。失败退出交 I 判断，不能由某个字段异常直接推断顶层停机。

|编号|检查或动作|主要影响|
|---|---|---|
|F01|会话一返回就检查输入有没有改|可阻止本次安装，整次是否停由父进程另判|
|F02|清理工作区、回收进程、关闭 SDK|可阻止本次安装，整次是否停由父进程另判|
|F03|清理时能否证明部署属于这个工作区|可阻止本次安装，整次是否停由父进程另判|
|F04|释放原生部署、处理离线现场|可阻止本次安装，整次是否停由父进程另判|
|F05|调用状态与硬截断特例|可阻止本次安装，整次是否停由父进程另判|
|F06|没来得及交结果时生成空交付|按条件跳过、重试、继续或改走其他路径|
|F07|交互次数有效性与累计上限|可阻止本次安装，整次是否停由父进程另判|
|F08|能否取得正式终态和它指向的结果|可阻止本次安装，整次是否停由父进程另判|
|F09|先存调用完成证据，再记账，再写正式结果|可阻止本次安装，整次是否停由父进程另判|
|F10|结果必须是对象且键名、版本合法|可阻止本次安装，整次是否停由父进程另判|
|F11|业务状态与提案个数是否相容|可阻止本次安装，整次是否停由父进程另判|
|F12|任务编号、模型、框架和插件版本回显|可阻止本次安装，整次是否停由父进程另判|
|F13|回显的节点与卡顺序|可阻止本次安装，整次是否停由父进程另判|
|F14|迭代日志和私有状态何时只告警|有可继续的分支，可能损失信息或留下偏差|
|F15|收益声明和最佳方案|可阻止本次安装，整次是否停由父进程另判|
|F16|时延与吞吐说明也可使整份结果失效|可阻止本次安装，整次是否停由父进程另判|
|F17|交付来源、时间、计量字段|可阻止本次安装，整次是否停由父进程另判|
|F18|round_usage 的六个键和两种模式|可阻止本次安装，整次是否停由父进程另判|
|F19|提案文件、编号、优先级和标题|可阻止本次安装，整次是否停由父进程另判|
|F20|变更类型与快照三部分|可阻止本次安装，整次是否停由父进程另判|
|F21|候选路径、摘要与内嵌字节|可阻止本次安装，整次是否停由父进程另判|
|F22|变更理由、预期效果、自测和可撤销声明|可阻止本次安装，整次是否停由父进程另判|
|F23|证据清单实际是否存在|可阻止本次安装，整次是否停由父进程另判|
|F24|独立审查是否明确通过|可阻止本次安装，整次是否停由父进程另判|
|F25|通用审查重新读结果结构与身份|可阻止本次安装，整次是否停由父进程另判|
|F26|通用审查重载提案并约束交付方式|可阻止本次安装，整次是否停由父进程另判|
|F27|两套提案词表不完全相同|可阻止本次安装，整次是否停由父进程另判|

### F01　会话一返回就检查输入有没有改

**校验与判断**　可阻止本次安装，整次是否停由父进程另判。

重新读参数路径中的交接文件，与本次调用前读入的对象整体比较。对象键顺序和缩进通常没有影响，数组顺序和字段变化可能拦截。文件丢失、读写异常也会失败。即便失败，仍会进入 finally 清理。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`frozen brief`|本次执行的输入是否被改动|重新读取磁盘 JSON 并与内存对象比较。缺文件、解析失败、任何字段或数组顺序变化都可能拦截。仅缩进变化不改变对象。|

**本点源码**　`src/domain_agents/kernel/launcher.py` 第 101～114 行

```python
        if cooperative:
            kwargs["cooperative_budget"] = True
        result = await sdk.run_role("kernel", **kwargs)
        if read_json(brief_path) != context.brief:
            raise ContractError("frozen brief was changed during invocation")
    finally:
        from .progress import finalizing
        with finalizing(progress_store, cleanup is not None):
            try:
                if cleanup is not None:
                    await cleanup(context)
            finally:
                if owned and sdk is not None:
                    await sdk.aclose()
```

### F02　清理工作区、回收进程、关闭 SDK

**执行与异常**　可阻止本次安装，整次是否停由父进程另判。

有返回值也必须先执行宿主清理。AISBench 清理明确失败会保留服务并重新抛错，有标记且无需保留才按标记回收。启动器自己创建的 SDK 还要关闭。清理或关闭抛错会覆盖前面的正常返回，也可能掩盖更早异常。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`工作区服务清理`|清除工作区所属服务|调用结束时执行。AISBenchCleanupError 会保留进程并继续抛错。即使 SDK 已成功，清理异常也能阻止后续审查。|
|`回收标记`|回收本次调起遗留的进程|未要求保留服务且有进程标记时执行。异常未捕获可打断。无标记不执行跨进程回收。|
|`关闭 SDK`|释放启动器自行创建的 SDK|结束清理时关闭。关闭抛错可使流程在检查 status 之前退出。|

**本点源码**　`src/domain_agents/kernel/launcher.py` 第 106～115 行

```python
    finally:
        from .progress import finalizing
        with finalizing(progress_store, cleanup is not None):
            try:
                if cleanup is not None:
                    await cleanup(context)
            finally:
                if owned and sdk is not None:
                    await sdk.aclose()
    turns = result.usage.get("num_turns") if isinstance(result.usage, dict) else None
```

**本点源码**　`src/domain_agents/kernel/kernel_agent_entry.py` 第 81～95 行

```python
    from tuner.executors.domain import ENV_REAP_MARK, reap_by_mark

    from domain_agents.common.model_service.aisbench_cleanup import AISBenchCleanupError
    from domain_agents.common.model_service.manager import cleanup_workspace

    preserve_service = False
    try:
        cleanup_workspace(context.workspace, context.run_root)
    except AISBenchCleanupError:
        preserve_service = True
        raise
    finally:
        mark = os.environ.get(ENV_REAP_MARK, "")
        if mark and not preserve_service:
            reap_by_mark(mark)
```

**本点源码**　`src/tuner/executors/domain.py` 第 453～473 行

```python
def reap_by_mark(mark: str) -> list[int]:
    """按 REAP 标记收割遗留进程，出：收割到的 pid 列表。

    spawn 打标（:data:`ENV_REAP_MARK`），collect 终态调用——插件 daemonize
    出自己进程组的子孙（「however it detached」）在这里收。直子与同组进程
    已被组信号/树杀盖住，本函数收的是**脱管的**：按 /proc 环境面扫标记。

    收割用 SIGKILL：走到这里的进程已经过了 TERM 宽限（或其先祖已被收队），
    是确认的遗留。Windows 无 /proc——返回空表（树杀盖直系、脱管孙进程
    收不到，照录局限；部署目标是 Linux 容器）。
    """
    if not mark:
        return []
    reaped: list[int] = []
    for pid in _reap_candidate_pids():
        environ = _proc_environ(pid)
        if environ is None or environ.get(ENV_REAP_MARK) != mark:
            continue
        if _reap_kill(pid):
            reaped.append(pid)
    return reaped
```

### F03　清理时能否证明部署属于这个工作区

**校验与判断**　可阻止本次安装，整次是否停由父进程另判。

工作区越界、目录或服务记录是符号链接、旧登记格式不认识、派单目录与输入记录不一致、任务或控制容器不属于当前工作区、部署根或交付路径越界，都可能阻止自动清理。父进程再次检查仍失败时会升级为人工阻塞。

**本点源码**　`src/domain_agents/common/model_service/manager.py` 第 394～420 行

```python
    workspace = Path(workspace).resolve()
    run_root = Path(run_root).resolve() if run_root is not None else workspace
    if not workspace.is_relative_to(run_root):
        raise PlanError("service workspace escapes run root")
    registry = workspace / "evidence/model-service"
    errors = []
    snapshot = None
    try:
        if registry.resolve() != registry:
            raise PlanError("domain service registry contains a symlink")
        record = read_record(registry / "service.json")
        if record is not None:
            if record.get("schema_version") == "1.0" and record.get("ownership") == "owned":
                snapshot = record  # Historical Kernel copied the AISBench receipt here.
            elif isinstance(record.get("state"), str):
                DeploymentManager(registry).stop()
            else:
                raise PlanError("unrecognized domain service registry format")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        errors.append(PlanError(f"Legacy service cleanup: {exc}"))
    try:
        stopped = release_deployments(workspace, run_root, snapshot)
    except PlanError as exc:
        errors.insert(0, exc)
    if errors:
        raise errors[0]
    return {"stopped": True, "aisbench_tasks": stopped}
```

**本点源码**　`src/domain_agents/common/model_service/aisbench_cleanup.py` 第 38～60 行

```python
def _dispatches(workspace, run_root, snapshot):
    dispatch = workspace / DISPATCH
    if dispatch.resolve() != dispatch:
        raise PlanError(f'AISBench dispatch directory contains a symlink: {dispatch}')
    allowed_roots = {workspace / 'a', run_root / 'a'}
    matched_snapshot = False
    folders = {path.parent for pattern in ('*/top_input.json', '*/aisbench-task.json')
               for path in dispatch.glob(pattern)}
    for folder in sorted(folders):
        if folder.is_symlink():
            raise PlanError(f'AISBench dispatch directory is a symlink: {folder}')
        top_path = folder / 'top_input.json'
        envelope = read_record(folder / 'aisbench-task.json')
        if envelope is not None:
            ref = envelope.get('top_input')
            ref_path = Path(ref) if isinstance(ref, str) and ref else None
            if ref_path is not None and not ref_path.anchor:
                ref_path = workspace / ref_path
            if ref_path != top_path:
                raise PlanError(f'AISBench top_input differs from its dispatch: {folder}')
        top = read_record(top_path)
        if top is None:
            raise PlanError(f'AISBench dispatch is missing its top_input: {folder}')
```

**本点源码**　`src/domain_agents/common/model_service/aisbench_cleanup.py` 第 62～87 行

```python
        if task.get('action') not in {'deploy_only', 'deploy_and_eval'}:
            continue
        task_id = task.get('id')
        if not isinstance(task_id, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}', task_id):
            raise PlanError(f'Invalid AISBench deployment task ID: {top_path}')
        control = top['nodes'][task['control_node']]
        if control.get('container', {}).get('self') is not True or (envelope is not None and control.get('host') != 'local'):
            raise PlanError(f'AISBench deployment lacks an owned local control task: {top_path}')
        root = Path(control['allowed_root'])
        runtime = root / task_id
        if root not in allowed_roots or runtime.resolve() != runtime:
            raise PlanError(f'AISBench deployment root is outside its allowed task directories: {runtime}')
        config = None
        if envelope is None:
            if task_id != kernel_task_id(workspace, folder.name, shared=root != workspace / 'a'):
                raise PlanError(f'AISBench task ID does not belong to this workspace dispatch: {top_path}')
            delivery = workspace / DELIVERY / task_id
            config = delivery / 'control.json'
            if Path(top['deliverables']['local_dir']) != delivery.parent or config.resolve() != config:
                raise PlanError(f'AISBench delivery is outside this workspace: {config}')
            entry = (read_record(config) or {}).get('tasks', {}).get(task_id, {})
            if (entry.get('self') is not True or entry.get('root') != str(runtime)
                    or entry.get('task_root') != str(delivery) or entry.get('allowed_root') != str(root)
                    or entry.get('host') != control['host']
                    or ('python' in control and entry.get('python') != control['python'])):
                raise PlanError(f'AISBench control binding differs from its dispatch: {config}')
```

**本点源码**　`src/domain_agents/common/model_service/aisbench_cleanup.py` 第 90～112 行

```python
            if (runtime / '.runtime/launch-identity.json').exists() or (runtime / 'state.json').exists():
                from tuner.resources.aisbench_release import require_no_unregistered_resources

                require_no_unregistered_resources(runtime)
            continue
        if service.get('ownership') != 'owned' or service.get('task_id') != task_id or not service.get('service_id'):
            raise PlanError(f'AISBench service identity differs from the deployment dispatch: {runtime}')
        if control['container'].get('id') not in {
            container.get('container_id') for container in service.get('containers', {}).values()
        }:
            raise PlanError(f'AISBench control container differs from the service record: {runtime}')
        report = read_record(folder / 'aisbench-report.json') or {}
        reported = report.get('service') or {}
        from_report = (report.get('task_id') == task_id and reported.get('service_id') == service['service_id']
                       and reported.get('service_json') == str(runtime / 'service.json'))
        from_snapshot = service == snapshot
        matched_snapshot |= from_snapshot
        if root != workspace / 'a' and not (from_report or from_snapshot or
                                            task_id == kernel_task_id(workspace, folder.name, shared=True)):
            raise PlanError(f'AISBench task in the run root lacks this workspace\'s ownership evidence: {runtime}')
        yield runtime, service, config
    if snapshot is not None and not matched_snapshot:
        raise PlanError('AISBench service reference has no matching deployment dispatch')
```

### F04　释放原生部署、处理离线现场

**执行与异常**　可阻止本次安装，整次是否停由父进程另判。

逐次处理本工作区有证据证明归属的部署。身份文件、任务状态、控制套接字必须相符。无服务记录且无明确清理凭证不能直接假定已释放。离线清理还依赖原控制容器、无在途操作和一致的服务身份。不能确认释放的错误会上抛。

**本点源码**　`src/domain_agents/common/model_service/aisbench_cleanup.py` 第 115～134 行

```python
def release_deployments(workspace, run_root, snapshot):
    from tuner.resources.aisbench_release import stop_owned

    tasks = {}
    error = None
    try:
        for runtime, service, config in _dispatches(workspace, run_root, snapshot):
            tasks[runtime] = service, config
    except (OSError, KeyError, TypeError, ValueError) as exc:
        error = exc
    for runtime, (service, config) in tasks.items():
        try:
            if config is None:
                stop_owned(runtime, service)
            else:
                stop_owned(runtime, service, config=config)
        except (OSError, KeyError, TypeError, ValueError, subprocess.SubprocessError) as exc:
            error = error or exc
    if error is not None:
        raise AISBenchCleanupError(f'AISBench cleanup: {error}') from error
```

**本点源码**　`src/tuner/resources/aisbench_release.py` 第 120～158 行

```python
def require_no_unregistered_resources(runtime):
    """A published task without a service can still have an interrupted deployment."""
    _identity(runtime)
    events = _events(runtime)
    if not any(e['type'] == 'command.accepted' and e['data'].get('kind') == 'deploy' for e in events):
        # Runtime may still be live. There is no deployed service to release.
        return
    last = events[-1]
    if last['type'] in {'operation.failed', 'operation.cancelled'} and last['data'].get('cleanup_status') == 'VERIFIED':
        return
    raise ValueError(f'AISBench deployment has no service record or verified cleanup: {runtime}')


def stop_owned(runtime, service, *, config=None):
    """Use normal release if reachable, or the frozen AISBench executor after a crash."""
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.process_io import probe_identity

    identity = _identity(runtime)
    if any(service.get(key) != identity[key] for key in ('task_id', 'bundle_sha256', 'runtime_sha256')):
        raise ValueError(f'AISBench service and launch identity differ: {runtime}')
    receipt = runtime / 'tuner-release-confirmed.json'
    if receipt.is_file() and _read(receipt) == {'service_id': service['service_id'], 'task_state': 'RELEASED'}:
        return
    state = _read(runtime / 'state.json')
    if state.get('task_id') != identity['task_id'] or state.get('service_id') != service['service_id']:
        raise ValueError(f'AISBench state does not match the registered service: {runtime}')
    if state.get('state') == 'RELEASED':
        return
    try:
        live = probe_identity(runtime, identity['task_id'], timeout=2)
    except (FileNotFoundError, ConnectionRefusedError):
        _release_offline(runtime, identity, service, receipt)
        return
    if live.get('identity') != identity:
        raise ValueError(f'AISBench socket belongs to another task: {runtime}')
    if config is None:
        stop(runtime, service, 180.0)
    else:
        stop(runtime, service, 180.0, config=config)
```

**本点源码**　`src/tuner/resources/aisbench_release.py` 第 171～180 行

```python
        # owned_container 模式没有 self 节点，释放就在控制宿主本地执行。
        return
    container_id = self_container.get('id')
    if not container_id:
        if not Path('/.dockerenv').exists():
            raise ValueError('AISBench offline release requires the original control container')
        return
    cgroup = Path('/proc/self/cgroup').read_text(encoding='ascii')
    if container_id not in re.findall(r'[0-9a-f]{64}', cgroup):
        raise ValueError('AISBench offline release requires the original control container')
```

**本点源码**　`src/tuner/resources/aisbench_release.py` 第 183～208 行

```python
def _release_offline(runtime, identity, service, receipt):
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.executor_factory import build_executor
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.remote_guard import exclusive

    # Use the same lock as AISBench's server. A live runtime may be unreachable
    # temporarily, and only one release path may operate on its frozen inventory.
    with exclusive(runtime / '.runtime/task.lock'):
        if receipt.is_file() and _read(receipt) == {'service_id': service['service_id'], 'task_state': 'RELEASED'}:
            return
        events = _events(runtime)
        state = _read(runtime / 'state.json')
        if (state.get('next_cursor') != len(events) or state.get('operation_id')
                or state.get('task_id') != identity['task_id'] or state.get('service_id') != service['service_id']):
            raise ValueError(f'AISBench has an unfinished operation or inconsistent journal: {runtime}')
        if state.get('state') == 'RELEASED':
            return
        # No socket is needed to release: the original runtime bundle supplies
        # the container IDs, task marker, resource inventory and guard nonce.
        executor = build_executor(runtime, identity)
        _require_self_container(executor.inputs()['bindings.json'])
        if executor.service() != service:
            raise ValueError(f'AISBench frozen service identity differs: {runtime}')
        command = {'kind': 'release', 'task_id': identity['task_id'], 'service_id': service['service_id']}
        event, outcome, _ = executor(command, 'tuner-' + uuid.uuid4().hex, threading.Event())
        if (event, outcome) != ('release.completed', 'RELEASED'):
            raise ValueError(f'AISBench did not confirm offline resource release: {runtime}')
```

### F05　调用状态与硬截断特例

**校验与判断**　可阻止本次安装，整次是否停由父进程另判。

SDK 状态和业务状态分别检查。SDK 非 completed 时通常抛错，已有合格交互数先记账。只有明确 error_max_turns 且约定位置没有结果时才走空交付分支。有文件也不会因此自动采用它。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`result.status`|SDK 运行状态|要求 completed。一般非完成状态抛 SDK 调用异常。它与业务结果 status=completed/partial 是两个不同字段。|
|`result.error.code`|超轮数时的特例|error_max_turns 且磁盘没有结果时，宿主写零提案的 failed（有 round_budget）或 exhausted（无），不安装。|

**本点源码**　`src/domain_agents/kernel/launcher.py` 第 115～150 行

```python
    turns = result.usage.get("num_turns") if isinstance(result.usage, dict) else None
    valid_turns = type(turns) is int and turns >= 0
    if result.status != "completed":
        if (
            result.error
            and result.error.get("code") == "error_max_turns"
            and not context.result_path.exists()
        ):
            # SDK 硬截断在 Agent 落卷之前——不落账会被 collect 当进程崩溃（B29
            # 真机实锤）。host 侧兜底走契约已有的 exhausted 出口。
            from .delivery import result_object
            max_turns_value = (context.brief["process"].get("budget") or {}).get("max_turns")
            if valid_turns:
                turns_used = used_turns + turns
            elif maximum is not None:
                turns_used = used_turns + maximum
            else:
                turns_used = used_turns
            record_turns(context.workspace, turns_used)
            exhausted = result_object(
                context, status="failed" if context.brief["process"].get("round_budget") else "exhausted",
                detail=f"轮数耗尽（max_turns={max_turns_value}）前未交付任何结构化结果——host 侧兜底落账",
                proposals=[], turns_used=turns_used, runtime="launcher:max_turns_exhausted",
                budget_exhausted=True,
            )
            atomic_json(context.writable(context.result_path), exhausted)
            atomic_json(context.evidence / "invocation_receipt.json", {
                "attempt_id": _attempt_id(context), "domain_status": exhausted["status"],
                "invocation_id": result.invocation_id, "turns_used": turns_used,
                "sdk_status": result.status, "independent_review": None,
                "framework_accepted": False,
            })
            return result
        if valid_turns:
            record_turns(context.workspace, used_turns + turns)
        raise SDKInvocationError(result.status, result.error)
```

### F06　没来得及交结果时生成空交付

**执行与异常**　按条件跳过、重试、继续或改走其他路径。

有合法交互数就累加。否则有本次最大交互数就按上限计，连上限也没有则沿用原账。带轮次授权写 failed，否则 exhausted。无提案，旧回执明确 framework_accepted=false，函数直接返回，不经过安装。进程可能正常结束，父进程还要决定该业务结果是否可接受。

**本点源码**　`src/domain_agents/kernel/launcher.py` 第 125～147 行

```python
            from .delivery import result_object
            max_turns_value = (context.brief["process"].get("budget") or {}).get("max_turns")
            if valid_turns:
                turns_used = used_turns + turns
            elif maximum is not None:
                turns_used = used_turns + maximum
            else:
                turns_used = used_turns
            record_turns(context.workspace, turns_used)
            exhausted = result_object(
                context, status="failed" if context.brief["process"].get("round_budget") else "exhausted",
                detail=f"轮数耗尽（max_turns={max_turns_value}）前未交付任何结构化结果——host 侧兜底落账",
                proposals=[], turns_used=turns_used, runtime="launcher:max_turns_exhausted",
                budget_exhausted=True,
            )
            atomic_json(context.writable(context.result_path), exhausted)
            atomic_json(context.evidence / "invocation_receipt.json", {
                "attempt_id": _attempt_id(context), "domain_status": exhausted["status"],
                "invocation_id": result.invocation_id, "turns_used": turns_used,
                "sdk_status": result.status, "independent_review": None,
                "framework_accepted": False,
            })
            return result
```

### F07　交互次数有效性与累计上限

**校验与判断**　可阻止本次安装，整次是否停由父进程另判。

正常返回必须能拿到实际非负整数，即使没有 max_turns 也要给。非协作模式累计严格超过上限先记账再报错。等于上限仍能进入收尾，但之后新调用可能无剩余次数。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`result.usage.num_turns`|本次实际消耗|usage 必须能取得非负整数，布尔、负数、缺字段、字符串均不合格。失败报 valid actual turn count。|
|`total_turns`|跨调用累计消耗|原已用量加本次 num_turns。非协作且设上限时，严格超过 max_turns 则记账后抛错。|

**本点源码**　`src/domain_agents/kernel/launcher.py` 第 115～116 行

```python
    turns = result.usage.get("num_turns") if isinstance(result.usage, dict) else None
    valid_turns = type(turns) is int and turns >= 0
```

**本点源码**　`src/domain_agents/kernel/launcher.py` 第 151～156 行

```python
    if not valid_turns:
        raise ContractError("runtime did not provide a valid actual turn count")
    total_turns = used_turns + turns
    if not cooperative and max_turns is not None and total_turns > max_turns:
        record_turns(context.workspace, total_turns)
        raise ContractError("runtime exceeded the turn budget")
```

**本点源码**　`src/domain_agents/kernel/turn_usage.py` 第 30～33 行

```python
def record_turns(workspace: Path | str, turns_used: int) -> None:
    if type(turns_used) is not int or turns_used < 0:
        raise ContractError("turns_used must be a nonnegative integer")
    atomic_json(turn_usage_path(workspace), {"turns_used": turns_used})
```

### F08　能否取得正式终态和它指向的结果

**校验与判断**　可阻止本次安装，整次是否停由父进程另判。

只接受已提交的终态。草稿即使已经可以提交也不算。只把最多五处草稿错误写入诊断。按终态的结果引用在工作区读取文件，路径越界、字段缺失、格式不合法都会阻断。这是宿主取件，聊天回复的成功文字没有替代作用。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`committed_tip.state`|已提交的最后状态|读取已提交链必须成功，存在末端且属于 TERMINAL。只有草稿时不能从 SDK 文本推断已有交付。|
|`results.kernel_result_ref`|终态指定的结果文件|在工作区解析并检查可写边界。缺字段、越界、覆盖只读路径、文件被隔离、非 UTF-8、非法 JSON、顶层非对象均中断。|

**本点源码**　`src/domain_agents/kernel/launcher.py` 第 157～161 行

```python
    try:
        tip, result_data = _terminal_delivery(context)
    except ContractError:
        record_turns(context.workspace, total_turns)
        raise
```

**本点源码**　`src/domain_agents/kernel/launcher.py` 第 177～196 行

```python
def _terminal_delivery(context):
    """Read the validated terminal state and its domain result."""
    engine = Engine(context.workspace, context.brief)
    chain = engine.load_chain()
    tip = chain.committed_tip
    if tip is None or tip.state not in TERMINAL:
        detail = ""
        if chain.draft is not None:
            check = engine.check()
            if not check["errors"]:
                detail = f"；draft states/{chain.draft.name} 已可提交"
            else:
                shown = "; ".join(f"{e['field']}: {e['location']}" for e in check["errors"][:5])
                detail = f"；draft states/{chain.draft.name} 校验未过: {shown}"
        raise ContractError(
            f"SDK 调用结束但状态机未达终态（committed tip={tip.name if tip else None}）"
            f"——以 --resume 重入续跑{detail}")
    result_data = read_json(context.writable(
        context.workspace / tip.data["results"]["kernel_result_ref"]))
    return tip, result_data
```

**本点源码**　`src/domain_agents/kernel/contracts.py` 第 17～31 行

```python
def read_json(path: Path) -> dict[str, Any]:
    def reject_constant(value: str) -> None:
        raise ContractError(f"non-finite JSON constant: {value}")

    try:
        value = json.loads(path.read_text(encoding="utf-8"), parse_constant=reject_constant)
    except (OSError, ValueError) as exc:
        raise ContractError(f"{path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ContractError(f"{path}: expected a JSON object")
    return value


def sync_directory(path: Path) -> None:
    """Persist directory entries on the Linux filesystems used by Kernel workers."""
```

### F09　先存调用完成证据，再记账，再写正式结果

**执行与异常**　可阻止本次安装，整次是否停由父进程另判。

生成 launcher-finalization.json 后写累计交互数，再把终态读出的对象写回约定结果路径。临时文件、JSON 序列化、同步、替换或目录同步失败都可能中断。检查点存在是一个恢复机会，不代表已审查、已安装。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`checkpoint / 记录用量`|冻结交付物与用量以支持恢复|保存 E06、E07 所列字段后写用量。临时文件、序列化、刷盘、替换、目录同步任一步异常都能阻止进入正式交付。|
|`context.result_path`|向约定位置写回结果|先原子写入，再执行 inspect_output。因此 kernel_result.json 存在只说明文件已写出。|

**本点源码**　`src/domain_agents/kernel/launcher.py` 第 162～174 行

```python
    # Persist successful SDK completion before the fallible review/install phase.
    # The turn ledger can be replayed if an interruption occurs between writes.
    atomic_json(checkpoint_path, {
        "brief_sha256": digest(context.brief), "terminal_sha256": tip.sha256,
        "result_sha256": digest(result_data), "sdk_status": result.status,
        "turns_before": used_turns, "turns_used": total_turns,
        "invocation_id": result.invocation_id, "usage": result.usage,
        "trace_dir": str(getattr(result, "trace_dir", context.evidence)),
        "backend_session_id": getattr(result, "backend_session_id", None),
    })
    record_turns(context.workspace, total_turns)
    await _finish_delivery(context, result_data, total_turns, result.status, review)
    return result
```

**本点源码**　`src/domain_agents/kernel/launcher.py` 第 229～236 行

```python
async def _finish_delivery(context, result_data, total_turns, sdk_status, review):
    """One finalization path for fresh and recovered terminal results."""
    atomic_json(context.writable(context.result_path), result_data)

    from .artifacts import inspect_output
    check = inspect_output(context, result_data)
    if not check["contract_validated"]:
        raise ContractError(f"invalid domain delivery: {check}")
```

**本点源码**　`src/domain_agents/kernel/contracts.py` 第 41～53 行

```python
def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
        sync_directory(path.parent)
    finally:
        Path(name).unlink(missing_ok=True)
```

### F10　结果必须是对象且键名、版本合法

**校验与判断**　可阻止本次安装，整次是否停由父进程另判。

核对 kernel_result.json。封闭顶层只允许列出的必填和可选键。比如额外加 notes 也会拒绝。结果版本独立于任务书版本，带 round_usage 必须是 1.4，即便用量本身正确也不能放在 1.3。必须有 schema_version、brief_id、status、identity_echo、proposals、claimed_summary、provenance 七项。只允许额外带 status_detail、iteration_log、private_state、round_usage。可省略不等于可以填 null。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`schema_version`|结果协议版本|字符串 1.3 或 1.4。带 round_usage 必须用 1.4。不能照抄任务书版本。|
|`round_usage`|本次业务轮次声明|可省。存在时必须通过六字段校验，见 F18。是否应该存在还要由 J01～J06 结合分配判断。|

**本点源码**　`src/domain_agents/kernel/artifacts.py` 第 40～50 行

```python
def inspect_output(context: KernelContext, result: dict | None = None) -> dict:
    if result is None:
        result = read_json(context.result_path)
    errors, warnings, proposals = [], [], []
    if not isinstance(result, dict):
        return {"structurally_readable": False, "contract_validated": False, "framework_accepted": False,
                "readable_proposal_count": 0, "errors": ["result must be an object"], "warnings": [], "proposals": []}
    try:
        validate_result(result)
    except ContractError as exc:
        errors.append(str(exc))
```

**本点源码**　`src/domain_agents/kernel/domain_contract.py` 第 327～340 行

```python
def validate_result(data: dict) -> None:
    """Validate result shape/status; do not load proposals or private payloads."""
    _document(data, "result")
    _object(data, "schema_version brief_id status identity_echo proposals claimed_summary provenance",
            "status_detail iteration_log private_state round_usage", path="result")
    _enum(data["schema_version"], ("1.3", "1.4"), "schema_version")
    if "round_usage" in data:
        if data["schema_version"] != "1.4":
            _fail("schema_version", "round_usage requires result schema 1.4")
        from domain_agents.common.round_budget import validate_usage
        try:
            validate_usage(data["round_usage"])
        except ValueError as exc:
            raise ContractError(str(exc)) from exc
```

### F11　业务状态与提案个数是否相容

**校验与判断**　可阻止本次安装，整次是否停由父进程另判。

完成或部分完成都必须有提案。耗尽、失败、需要补输入必须交空列表。状态写成 success、partial 却没提案、失败却保留一个候选，都会使整份交付不合格。负向业务状态本身可以是有效交付。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`status`|业务状态|completed、partial 是正向交付，必须有提案。exhausted、failed、needs_input 必须是空提案列表，跳过独立审查和安装。|
|`status_detail`|业务状态原因|可省，字符串，可为空字符串，不能为 null。|
|`proposals[]`|提案 JSON 文件引用|字符串列表，元素非空。Kernel 从工作区读取相对路径。数量与状态绑定，正向交付还要过 F20 的快照检查。|

**本点源码**　`src/domain_agents/kernel/domain_contract.py` 第 341～347 行

```python
    _str(data["brief_id"], "brief_id")
    _enum(data["status"], ("completed", "partial", "exhausted", "failed", "needs_input"), "status")
    if "status_detail" in data:
        _str(data["status_detail"], "status_detail", empty=True)
    _strings(data["proposals"], "proposals")
    if bool(data["proposals"]) != (data["status"] in ("completed", "partial")):
        _fail("proposals", "inconsistent with status (completed/partial require proposals; negative states forbid them)")
```

**本点源码**　`src/domain_agents/kernel/launcher.py` 第 237～245 行

```python
    review_result = None
    install_receipt = None
    if result_data["status"] in {"completed", "partial"}:
        if review is None:
            raise ContractError("positive delivery requires an independent review callback")
        # Only the delivery/evidence goes to the reviewer, never the model transcript.
        review_result = await review(context, result_data, check)
        if not isinstance(review_result, dict) or review_result.get("verdict") != "approve":
            raise ContractError(f"independent review did not approve delivery: {review_result}")
```

### F12　任务编号、模型、框架和插件版本回显

**校验与判断**　可阻止本次安装，整次是否停由父进程另判。

brief_id 单独比，身份对象整体比。版本取 vllm_ascend，不取 vllm。没有自动识别 unknown，也没有消除版本前缀或别名的步骤。即使提案可读，这一处也足以使 contract_validated 为假。GLM-4.5-Air 在这里被拒。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`brief_id`|本结果所属任务|非空字符串。F12 必须等于任务书 brief_id，否则报 brief_id differs from this invocation。|
|`identity_echo.model_name`|模型名回显|非空字符串，须等于 identity.model.name。|
|`identity_echo.framework_name`|框架名回显|非空字符串，须等于 identity.framework.name。|
|`identity_echo.framework_version`|插件版本回显|非空字符串，须等于 identity.framework.versions.vllm_ascend。无 unknown 通配、无主包版本兜底。|

**本点源码**　`src/domain_agents/kernel/domain_contract.py` 第 351～353 行

```python
    echo = _object(data["identity_echo"], "model_name framework_name framework_version nodes", path="identity_echo")
    _optional_strings(echo, "model_name framework_name framework_version", "identity_echo")
    _nodes(echo["nodes"], "identity_echo.nodes")
```

**本点源码**　`src/domain_agents/kernel/artifacts.py` 第 51～54 行

```python
    if result.get("brief_id") != context.brief["brief_id"]:
        errors.append("brief_id differs from this invocation")
    if result.get("identity_echo") != identity_echo(context):
        errors.append("identity_echo differs from brief identity")
```

**本点源码**　`src/domain_agents/kernel/artifacts.py` 第 112～118 行

```python
def identity_echo(context: KernelContext) -> dict:
    identity = context.brief["identity"]
    return {"model_name": identity["model"]["name"],
            "framework_name": identity["framework"]["name"],
            "framework_version": identity["framework"]["versions"]["vllm_ascend"],
            "nodes": [{"host": n["host"], "cards": list(n["cards"])}
                      for n in identity["hardware"]["nodes"]]}
```

**本点源码**　`src/domain_agents/kernel/artifacts.py` 第 106～109 行

```python
    return {"structurally_readable": not errors, "contract_validated": not errors,
            "readable_proposal_count": readable_count,
            "framework_accepted": False, "errors": errors, "warnings": warnings,
            "proposals": proposals}
```

**本点源码**　`src/domain_agents/kernel/launcher.py` 第 233～236 行

```python
    from .artifacts import inspect_output
    check = inspect_output(context, result_data)
    if not check["contract_validated"]:
        raise ContractError(f"invalid domain delivery: {check}")
```

### F13　回显的节点与卡顺序

**校验与判断**　可阻止本次安装，整次是否停由父进程另判。

每个节点只取 host 和 cards，不能把原硬件里的 npu、role 一起回填。按完整硬件及列表顺序比，不能只回获授权子集。相同卡集合但顺序变化也可能拒绝。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`identity_echo.nodes[].host`|硬件主机回显|nodes 是非空对象列表，每项只保留 host 和 cards。逐项等于 identity.hardware.nodes 的投影。不可增加 role、npu。|
|`identity_echo.nodes[].cards[]`|硬件卡号回显|非空非负整数列表。投影取硬件全量，不能只回显 resource_grant 子集。节点和卡号均按列表顺序比对。|

**本点源码**　`src/domain_agents/kernel/domain_contract.py` 第 134～149 行

```python
def _nodes(value, path: str, *, hardware: bool = False) -> None:
    for index, node in enumerate(_list(value, path, nonempty=True)):
        where = f"{path}[{index}]"
        _object(node, "host cards role npu" if hardware else "host cards",
                "memory_gb_per_card container" if hardware else "", path=where)
        _str(node["host"], where + ".host")
        for i, card in enumerate(_list(node["cards"], where + ".cards", nonempty=True)):
            _int(card, f"{where}.cards[{i}]")
        if hardware:
            for key in ("role", "npu"):
                _str(node[key], f"{where}.{key}")
            if "memory_gb_per_card" in node:
                _num(node["memory_gb_per_card"], where + ".memory_gb_per_card", 0)
            if node.get("container") is not None:
                container = _object(node["container"], "", "image name", path=where + ".container")
                _optional_strings(container, "image name", where + ".container")
```

**本点源码**　`src/domain_agents/kernel/artifacts.py` 第 53～54 行

```python
    if result.get("identity_echo") != identity_echo(context):
        errors.append("identity_echo differs from brief identity")
```

**本点源码**　`src/domain_agents/kernel/artifacts.py` 第 112～118 行

```python
def identity_echo(context: KernelContext) -> dict:
    identity = context.brief["identity"]
    return {"model_name": identity["model"]["name"],
            "framework_name": identity["framework"]["name"],
            "framework_version": identity["framework"]["versions"]["vllm_ascend"],
            "nodes": [{"host": n["host"], "cards": list(n["cards"])}
                      for n in identity["hardware"]["nodes"]]}
```

### F14　迭代日志和私有状态何时只告警

**校验与判断**　有可继续的分支，可能损失信息或留下偏差。

先检查字段类型与私有指针的路径形式，非法会拒绝交付。类型和路径格式合格后，迭代日志缺失、rounds 不是列表或私有文件找不到等只写警告，可能影响后续复查。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`iteration_log`|迭代日志引用|可省可空，否则非空字符串。字段类型错误会阻断。引用文件缺失由检查器记警告。|
|`private_state`|私有状态指针|可省可空，否则非空相对路径。Kernel 禁止空路径、盘符、冒号、NUL、绝对路径、父目录跳转和以空格或点结尾的歧义路径段。合法指针指向缺失文件通常只警告。|

**本点源码**　`src/domain_agents/kernel/domain_contract.py` 第 348～350 行

```python
    _optional_strings(data, "iteration_log", "result", nullable=True)
    if data.get("private_state") is not None:
        _relative_pointer(data["private_state"], "private_state")
```

**本点源码**　`src/domain_agents/kernel/domain_contract.py` 第 311～324 行

```python
def _relative_pointer(value, path: str) -> None:
    _str(value, path)
    # Both grammars on every host: also reject drive-relative C:foo, UNC,
    # device paths, ADS/colon paths, NUL and parent segments (mixed separators).
    if "\x00" in value or ":" in value:
        _fail(path, "expected workspace-relative path without drive/stream or NUL")
    posix, windows = PurePosixPath(value), PureWindowsPath(value)
    if posix.anchor or windows.anchor or ".." in posix.parts or ".." in windows.parts:
        _fail(path, "expected workspace-relative path without escape")
    if not posix.parts or not windows.parts:
        _fail(path, "expected relative file pointer, not workspace itself")
    # Win32 strips terminal spaces/dots, so '.. ' can become a parent step.
    if any(part.endswith((" ", ".")) for part in windows.parts):
        _fail(path, "ambiguous Windows path segment ending in space/dot")
```

**本点源码**　`src/domain_agents/kernel/artifacts.py` 第 91～109 行

```python
    iteration = result.get("iteration_log")
    if iteration:
        try:
            log = read_json(relative_path(context.workspace, iteration))
            if not isinstance(log.get("rounds"), list):
                raise ContractError("iteration rounds must be an array")
        except (ContractError, TypeError) as exc:
            warnings.append(f"iteration history unavailable (non-blocking): {exc}")
    state = result.get("private_state")
    if state:
        try:
            if not relative_path(context.workspace, state).is_file():
                warnings.append("private_state missing (non-blocking)")
        except ContractError as exc:
            warnings.append(f"private_state unavailable (non-blocking): {exc}")
    return {"structurally_readable": not errors, "contract_validated": not errors,
            "readable_proposal_count": readable_count,
            "framework_accepted": False, "errors": errors, "warnings": warnings,
            "proposals": proposals}
```

### F15　收益声明和最佳方案

**校验与判断**　可阻止本次安装，整次是否停由父进程另判。

claimed_summary 是必填对象，内部可以全部不填或为 null。写了就要按规定类型和词表。最优 ID 对照可读提案 ID，文件名或序号不能代替。允许负收益，并没有按收益大小决定能否安装。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`claimed_summary`|交付者自报的最佳结果|必填对象，可为空对象。下列子项均可省可空，不接受未列出的键。|
|`claimed_summary.best_proposal_id`|最佳提案标识|非空字符串，必须等于某个可读提案的 id。填写文件名或索引而未命中 id 会拒绝。|
|`claimed_summary.claimed_e2e_delta_pct`|声明的端到端收益百分比|有限数，可负。这里不设最低收益门槛。|
|`claimed_summary.claimed_vs`|收益对照对象|非空字符串。|
|`claimed_summary.best_round`|最佳结果所属迭代号|正整数，从 1 开始。|

**本点源码**　`src/domain_agents/kernel/domain_contract.py` 第 355～363 行

```python
    claimed = _object(data["claimed_summary"], "",
                      "best_proposal_id claimed_e2e_delta_pct claimed_vs best_round claimed_latency "
                      "claimed_throughput",
                      path="claimed_summary")
    _optional_strings(claimed, "best_proposal_id claimed_vs", "claimed_summary", nullable=True)
    if claimed.get("claimed_e2e_delta_pct") is not None:
        _num(claimed["claimed_e2e_delta_pct"], "claimed_summary.claimed_e2e_delta_pct")
    if claimed.get("best_round") is not None:
        _int(claimed["best_round"], "claimed_summary.best_round", 1)
```

**本点源码**　`src/domain_agents/kernel/artifacts.py` 第 77～84 行

```python
    positive = result.get("status") in {"completed", "partial"}
    readable_count = sum(p["readable"] for p in proposals)
    if positive and not readable_count:
        errors.append("positive delivery requires at least one readable proposal")
    claimed = result.get("claimed_summary")
    best = claimed.get("best_proposal_id") if isinstance(claimed, dict) else None
    if best is not None and best not in ids:
        errors.append("best_proposal_id does not identify a readable proposal")
```

### F16　时延与吞吐说明也可使整份结果失效

**校验与判断**　可阻止本次安装，整次是否停由父进程另判。

首 token 和后续 token 的毫秒数、吞吐绝对值不能为负。改善百分比可负。声明对象多一个未登记键或把数字写成带单位的文本也会拒绝。没有声明这些可选数字本身可以通过。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`claimed_summary.claimed_latency`|时延对比对象|可省可空，仅允许下列时延字段。各字段均可省可空。|
|`claimed_latency.ttft_ms`|候选首 token 延迟，毫秒|非负有限数。|
|`claimed_latency.tpot_ms`|候选每个输出 token 延迟，毫秒|非负有限数。|
|`claimed_latency.baseline_ttft_ms`|基线首 token 延迟|非负有限数。|
|`claimed_latency.baseline_tpot_ms`|基线每个输出 token 延迟|非负有限数。|
|`claimed_latency.ttft_reduction_pct`|首 token 延迟下降百分比|有限数，允许负值。|
|`claimed_latency.tpot_reduction_pct`|每 token 延迟下降百分比|有限数，允许负值。|
|`claimed_latency.measured_vs`|时延测量对照对象|非空字符串。|
|`claimed_summary.claimed_throughput`|吞吐对比对象|可省可空，仅允许下列吞吐字段。各字段均可省可空。|
|`claimed_throughput.throughput_qps`|候选吞吐|非负有限数。|
|`claimed_throughput.baseline_throughput_qps`|基线吞吐|非负有限数。|
|`claimed_throughput.measured_vs`|吞吐测量对照对象|非空字符串。|

**本点源码**　`src/domain_agents/kernel/domain_contract.py` 第 368～382 行

```python
    if claimed.get("claimed_latency") is not None:
        latency = _object(claimed["claimed_latency"], "",
                          "ttft_ms tpot_ms baseline_ttft_ms baseline_tpot_ms "
                          "ttft_reduction_pct tpot_reduction_pct measured_vs",
                          path="claimed_summary.claimed_latency")
        for key in ("ttft_ms", "tpot_ms", "baseline_ttft_ms", "baseline_tpot_ms"):
            if latency.get(key) is not None:
                _num(latency[key], f"claimed_summary.claimed_latency.{key}", 0)
        # Reduction: positive means faster; sign is not constrained (a slower
        # candidate is a legal claim).
        for key in ("ttft_reduction_pct", "tpot_reduction_pct"):
            if latency.get(key) is not None:
                _num(latency[key], f"claimed_summary.claimed_latency.{key}")
        _optional_strings(latency, "measured_vs", "claimed_summary.claimed_latency",
                          nullable=True)
```

**本点源码**　`src/domain_agents/kernel/domain_contract.py` 第 386～394 行

```python
    if claimed.get("claimed_throughput") is not None:
        throughput = _object(claimed["claimed_throughput"], "",
                             "throughput_qps baseline_throughput_qps measured_vs",
                             path="claimed_summary.claimed_throughput")
        for key in ("throughput_qps", "baseline_throughput_qps"):
            if throughput.get(key) is not None:
                _num(throughput[key], f"claimed_summary.claimed_throughput.{key}", 0)
        _optional_strings(throughput, "measured_vs", "claimed_summary.claimed_throughput",
                          nullable=True)
```

### F17　交付来源、时间、计量字段

**校验与判断**　可阻止本次安装，整次是否停由父进程另判。

角色信息、时间文本、自报耗时、交互轮数及是否耗尽是必填。此处不解析时间差，也不把自报交互数替代 SDK 实际交互数。即使耗时只多一个小数也可拒收。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`provenance.agent.name`|交付角色名|非空字符串。|
|`provenance.agent.version`|角色版本|非空字符串，与框架版本字段无关。|
|`provenance.agent.runtime`|运行方式或运行时标识|非空字符串。|
|`provenance.timing.started`|开始时间文本|非空字符串。该层不按日期格式重算。|
|`provenance.timing.ended`|结束时间文本|非空字符串。|
|`provenance.timing.wall_clock_s`|实际耗时秒数|非负整数，小数也会被拒。|
|`provenance.timing.turns_used`|交付者记录的交互轮数|非负整数。宿主 F07 单独读取 SDK 的 usage。|
|`provenance.budget_exhausted`|是否耗尽预算|必须为布尔值。|

**本点源码**　`src/domain_agents/kernel/domain_contract.py` 第 395～402 行

```python
    provenance = _object(data["provenance"], "agent timing budget_exhausted", path="provenance")
    agent = _object(provenance["agent"], "name version runtime", path="provenance.agent")
    _optional_strings(agent, "name version runtime", "provenance.agent")
    timing = _object(provenance["timing"], "started ended wall_clock_s turns_used", path="provenance.timing")
    _optional_strings(timing, "started ended", "provenance.timing")
    for key in ("wall_clock_s", "turns_used"):
        _int(timing[key], f"provenance.timing.{key}")
    _bool(provenance["budget_exhausted"], "provenance.budget_exhausted")
```

### F18　round_usage 的六个键和两种模式

**校验与判断**　可阻止本次安装，整次是否停由父进程另判。

这是第一次形状检查。必须六键齐全且不能多键。上限模式 running 不得带停止原因，finished 必须带。固定配额按已完成数等于或小于配额分别选 fulfilled 或 unfulfilled。实际完成不能超额。这里还不知道 Tuner 有没有给本次任务冻结计划。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`allocation_id`|本次消耗属于哪个配额|非空字符串。结构检查不核实归属，J01～J06 会核对实际分配。|
|`assigned_rounds`|被授予的轮数|正整数。running 或 finished 模式允许 null，表示无固定上限。|
|`completed_rounds`|已完成业务轮数|非负整数。分配有上限时不得超过 assigned_rounds。|
|`quota_status`|用量状态|上限模式使用 running、finished。固定配额完成数等于分配数时必须 fulfilled，未满必须 unfulfilled。|
|`shortfall_reason`|停止或未完成的原因|running、fulfilled 必须为 null。finished、unfulfilled 必须有允许的原因。finished 额外允许 max_rounds。|
|`state_ref`|用于重算用量的持久化状态引用|非空字符串。只通过字符串校验无法证明所指证据可用。|

允许的原因包括 `time_exhausted`（时间用尽）、`candidates_exhausted`（候选用尽）、`needs_input`（需输入）、`execution_failed`（执行失败）、`attempt_limit`（尝试上限）、`cancelled`（取消）、`goal_reached`（达标）、`no_gain`（无收益）、`insufficient_time_for_next_round`（剩余时间不够下一轮）、`estimate_unavailable`（无法估时）、`global_time_limit`（全局时间到）、`partial_delivery`（部分交付）。

**本点源码**　`src/domain_agents/common/round_budget.py` 第 9～16 行

```python
SHORTFALL_REASONS = frozenset({"time_exhausted", "candidates_exhausted", "needs_input",
                              "execution_failed", "attempt_limit", "cancelled", "goal_reached", "no_gain",
                              "insufficient_time_for_next_round", "estimate_unavailable", "global_time_limit", "partial_delivery"})


def positive_int(value, name, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum} (not bool)")
```

**本点源码**　`src/domain_agents/common/round_budget.py` 第 47～78 行

```python
def validate_usage(value):
    required = {"allocation_id", "assigned_rounds", "completed_rounds", "quota_status",
                "shortfall_reason", "state_ref"}
    if not isinstance(value, dict) or set(value) != required:
        raise ValueError("invalid round_usage fields")
    for key in ("allocation_id", "state_ref"):
        if not isinstance(value[key], str) or not value[key].strip():
            raise ValueError(f"round_usage.{key} must be nonempty")
    if value["quota_status"] in {"running", "finished"}:
        assigned = value["assigned_rounds"]
        if assigned is not None:
            positive_int(assigned, "assigned_rounds")
        completed = positive_int(value["completed_rounds"], "completed_rounds", 0)
        if assigned is not None and completed > assigned:
            raise ValueError("completed_rounds exceeds allocation")
        reason = value["shortfall_reason"]
        if reason is not None and reason not in SHORTFALL_REASONS | {"max_rounds"}:
            raise ValueError("invalid stop reason")
        if (value["quota_status"] == "finished") != (reason is not None):
            raise ValueError("finished usage requires a stop reason; running usage must not have one")
        return value
    assigned = positive_int(value["assigned_rounds"], "assigned_rounds")
    completed = positive_int(value["completed_rounds"], "completed_rounds", 0)
    if completed > assigned:
        raise ValueError("completed_rounds exceeds allocation")
    fulfilled = completed == assigned
    if value["quota_status"] != ("fulfilled" if fulfilled else "unfulfilled"):
        raise ValueError("quota_status disagrees with completed_rounds")
    reason = value["shortfall_reason"]
    if fulfilled and reason is not None or not fulfilled and (not isinstance(reason, str) or reason not in SHORTFALL_REASONS):
        raise ValueError("invalid shortfall_reason")
    return value
```

**本点源码**　`src/domain_agents/kernel/domain_contract.py` 第 333～340 行

```python
    if "round_usage" in data:
        if data["schema_version"] != "1.4":
            _fail("schema_version", "round_usage requires result schema 1.4")
        from domain_agents.common.round_budget import validate_usage
        try:
            validate_usage(data["round_usage"])
        except ValueError as exc:
            raise ContractError(str(exc)) from exc
```

### F19　提案文件、编号、优先级和标题

**校验与判断**　可阻止本次安装，整次是否停由父进程另判。

逐一从工作区解析相对路径，禁止绝对路径、父目录和真实路径逃逸。每份 JSON 必须是对象，所有顶层键都必填且不能额外加键。ID 和优先级在已读提案中都不能重复。一项失败记在单个提案的 error 下，外层可能只显示“没有可读提案”。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`proposals[i]`|提案相对路径|以工作区为根。禁止绝对路径、父目录和解析后越界。文件须能读取为 JSON 对象。单项异常在 proposals[i].error 中，顶层会另报可读数量不足。|
|`id`|唯一提案 ID|非空字符串，不得重复。|
|`priority`|执行优先级|正整数，不得重复。|
|`title`|提案标题|非空字符串。|

**本点源码**　`src/domain_agents/kernel/artifacts.py` 第 13～18 行

```python
def relative_path(root: Path, value: str) -> Path:
    if not isinstance(value, str) or not value or PureWindowsPath(value).is_absolute() or PurePosixPath(value).is_absolute():
        raise ContractError("artifact reference must be a nonempty relative path")
    if ".." in value.replace("\\", "/").split("/"):
        raise ContractError("artifact reference must not traverse parent directories")
    return contained(root, value)
```

**本点源码**　`src/domain_agents/kernel/artifacts.py` 第 57～64 行

```python
    if isinstance(refs, list):
        for ref in refs:
            entry = {"path": ref, "readable": False}
            try:
                proposal = read_json(relative_path(context.workspace, ref))
                validate_proposal(proposal)
                if proposal["id"] in ids or proposal["priority"] in priorities:
                    raise ContractError("duplicate proposal id or priority")
```

**本点源码**　`src/domain_agents/kernel/artifacts.py` 第 71～80 行

```python
                ids.add(proposal["id"])
                priorities.add(proposal["priority"])
                entry.update(readable=True, kind=proposal["kind"])
            except (ContractError, TypeError) as exc:
                entry["error"] = str(exc)
            proposals.append(entry)
    positive = result.get("status") in {"completed", "partial"}
    readable_count = sum(p["readable"] for p in proposals)
    if positive and not readable_count:
        errors.append("positive delivery requires at least one readable proposal")
```

**本点源码**　`src/domain_agents/kernel/domain_contract.py` 第 405～412 行

```python
def validate_proposal(data: dict) -> None:
    """Validate a single proposal, not cross-proposal uniqueness or application."""
    _document(data, "proposal")
    _object(data, "id priority title kind change rationale evidence_refs expected_effect internal_validation reversible artifacts",
            path="proposal")
    _optional_strings(data, "id title rationale", "proposal")
    _int(data["priority"], "proposal.priority", 1)
    _enum(data["kind"], ("config_snapshot", "serving_flags", "env", "files"), "proposal.kind")
```

### F20　变更类型与快照三部分

**校验与判断**　可阻止本次安装，整次是否停由父进程另判。

结构层承认四种类型，授权调优还必须交恰好一份可读取的完整快照。即使声明了最佳方案，多交一份也会被拒。服务参数、环境、文件三个键不能漏，至少一个非空。只交 files 型增量不通过最后一道检查。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`kind`|变更类型|Kernel 结构接受 config_snapshot、serving_flags、env、files。已授权正向交付必须恰有一份可读 config_snapshot。多份、零份、只有单项增量都拒绝。|
|`change.serving_flags`|起服参数表|必填对象。无改动用 {}。|
|`change.env`|启动环境变量表|必填对象。无改动用 {}。|
|`change.files`|候选文件列表|必填列表。config_snapshot 的三项至少一项非空。单项型要求对应项非空。只有环境或参数的快照可以过结构校验，但没有文件可安装。|

**本点源码**　`src/domain_agents/kernel/domain_contract.py` 第 412～415 行

```python
    _enum(data["kind"], ("config_snapshot", "serving_flags", "env", "files"), "proposal.kind")
    change = _object(data["change"], "serving_flags env files", path="proposal.change")
    for key in ("serving_flags", "env"):
        _map(change[key], f"proposal.change.{key}")
```

**本点源码**　`src/domain_agents/kernel/domain_contract.py` 第 424～428 行

```python
    if data["kind"] == "config_snapshot":
        if not any(change.values()):
            _fail("proposal.change", "config_snapshot must contain at least one nonempty face")
    elif not change[data["kind"]]:
        _fail(f"proposal.change.{data['kind']}", "declared change face must not be empty")
```

**本点源码**　`src/domain_agents/kernel/artifacts.py` 第 77～90 行

```python
    positive = result.get("status") in {"completed", "partial"}
    readable_count = sum(p["readable"] for p in proposals)
    if positive and not readable_count:
        errors.append("positive delivery requires at least one readable proposal")
    claimed = result.get("claimed_summary")
    best = claimed.get("best_proposal_id") if isinstance(claimed, dict) else None
    if best is not None and best not in ids:
        errors.append("best_proposal_id does not identify a readable proposal")
    # 租借（NPU）交付才要求整体快照；grant=null 的 CPU 夹具自测不声明 NPU
    # 验证，其交付形态不受快照纪律约束。
    if context.brief["resource_grant"] is not None and positive:
        if (len(proposals) != 1 or not proposals[0]["readable"]
                or proposals[0].get("kind") != "config_snapshot"):
            errors.append("leased positive delivery requires exactly one loadable config_snapshot")
```

### F21　候选路径、摘要与内嵌字节

**校验与判断**　可阻止本次安装，整次是否停由父进程另判。

文件项不接受未声明的键。摘要要求小写且正好 64 位。带 content 时先按 UTF-8 字节核验，换行变化也会失败。不带内容时本步骤先检查路径，实际打开读取和核对字节在安装清单阶段。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`change.files[].path`|文件路径|非空字符串，按工作区做边界检查。有内嵌内容也要验路径。G01～G12 进一步确定包内目标。|
|`change.files[].sha256`|候选文件字节摘要|严格为 64 个小写十六进制字符。大写或长度不符即拒。|
|`change.files[].content`|内嵌的候选源码|可省。提供时为字符串，UTF-8 字节摘要须与 sha256 一致。缺省时 G01～G12 改读工作区文件。换行差异也会改变摘要。|

**本点源码**　`src/domain_agents/kernel/domain_contract.py` 第 416～423 行

```python
    for index, entry in enumerate(_list(change["files"], "proposal.change.files")):
        path = f"proposal.change.files[{index}]"
        _object(entry, "path sha256", "content", path=path)
        _str(entry["path"], path + ".path")
        if type(entry["sha256"]) is not str or re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]) is None:
            _fail(path + ".sha256", "expected 64 lowercase hexadecimal characters")
        if "content" in entry:
            _str(entry["content"], path + ".content", empty=True)
```

**本点源码**　`src/domain_agents/kernel/artifacts.py` 第 65～68 行

```python
                for file in proposal["change"]["files"]:
                    relative_path(context.workspace, file["path"])
                    if "content" in file and hashlib.sha256(file["content"].encode("utf-8")).hexdigest() != file["sha256"]:
                        raise ContractError(f"content sha256 mismatch: {file['path']}")
```

**本点源码**　`src/domain_agents/kernel/runtime_install.py` 第 179～183 行

```python
        data = (entry['content'].encode() if 'content' in entry else
                relative_path(context.workspace, entry['path']).read_bytes())
        if hashlib.sha256(data).hexdigest() != entry['sha256']:
            raise ContractError('delivered runtime file hash differs from proposal')
        files[name] = {'data': base64.b64encode(data).decode(), 'sha256': entry['sha256']}
```

### F22　变更理由、预期效果、自测和可撤销声明

**校验与判断**　可阻止本次安装，整次是否停由父进程另判。

说明文字、预期可信度拼法、布尔类型都会影响整份能否使用。self_tested 为真时方法和观测不能为 null，不过空字符串或空对象此处并不因内容为空被拒。可撤销填 false 本身合法。通过声明检查不证明自测真实有效。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`rationale`|优化理由|非空字符串。|
|`evidence_refs[]`|证据说明或引用|必填列表，每项非空字符串。这里不逐个用它打开文件。|
|`expected_effect.metric`|预期收益指标|非空字符串。|
|`expected_effect.delta_pct`|预期变化百分比|有限数，可负。|
|`expected_effect.confidence`|预期可信度|仅 high、medium、low。|
|`expected_effect.conditions`|收益成立条件|字符串，可为空字符串。|
|`internal_validation.self_tested`|交付声明是否自测|布尔值。这里只核对声明的数据结构。|
|`internal_validation.protocol`|自测方法|self_tested=true 时必须存在且不为 null，否则可省或为 null。接受字符串、有限数、对象，不接受数组或布尔值。空字符串和空对象也可过这一项。|
|`internal_validation.observed`|自测观测值|出现条件和类型同 protocol。|
|`reversible`|是否可逆的声明|布尔值。false 本身可通过类型检查。|

**本点源码**　`src/domain_agents/kernel/domain_contract.py` 第 410～411 行

```python
    _optional_strings(data, "id title rationale", "proposal")
    _int(data["priority"], "proposal.priority", 1)
```

**本点源码**　`src/domain_agents/kernel/domain_contract.py` 第 429～448 行

```python
    for key in ("evidence_refs", "artifacts"):
        _strings(data[key], f"proposal.{key}")
    effect = _object(data["expected_effect"], "metric delta_pct confidence conditions", path="proposal.expected_effect")
    _str(effect["metric"], "proposal.expected_effect.metric")
    _num(effect["delta_pct"], "proposal.expected_effect.delta_pct")
    _enum(effect["confidence"], ("high", "medium", "low"), "proposal.expected_effect.confidence")
    _str(effect["conditions"], "proposal.expected_effect.conditions", empty=True)
    iv = _object(data["internal_validation"], "self_tested", "protocol observed", path="proposal.internal_validation")
    _bool(iv["self_tested"], "proposal.internal_validation.self_tested")
    for key in ("protocol", "observed"):
        value = iv.get(key)
        path = f"proposal.internal_validation.{key}"
        if value is None:
            if iv["self_tested"]:
                _fail(path, "required non-null when self_tested=true")
        elif type(value) not in (str, int, float, dict):
            _fail(path, "expected null, string, finite number or object (not bool)")
        elif type(value) in (int, float):
            _num(value, path)
    _bool(data["reversible"], "proposal.reversible")
```

### F23　证据清单实际是否存在

**校验与判断**　可阻止本次安装，整次是否停由父进程另判。

evidence_refs 只要求字符串列表。artifacts 则逐个按 evidence 目录下的相对路径解析。多写 evidence/、写绝对路径、上跳目录、文件丢失、指到目录都可能使提案不可读。没有在这里逐个复算证据里的测量值。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`artifacts[]`|需实际存在的证据文件|必填列表。每项非空，相对 evidence_dir，不能再以 evidence/ 开头，禁止绝对、父跳和越界，目标必须为普通文件。|

**本点源码**　`src/domain_agents/kernel/domain_contract.py` 第 429～430 行

```python
    for key in ("evidence_refs", "artifacts"):
        _strings(data[key], f"proposal.{key}")
```

**本点源码**　`src/domain_agents/kernel/artifacts.py` 第 21～37 行

```python
def resolve_artifact(evidence: Path, value: str) -> Path:
    """Resolve one proposal artifact; paths are relative to the evidence directory."""
    if not isinstance(value, str) or not value:
        raise ContractError("artifact reference must be a nonempty relative path")
    normalized = value.replace("\\", "/")
    if normalized.startswith("evidence/"):
        corrected = normalized[len("evidence/"):]
        raise ContractError(
            f"artifact path must be relative to evidence/ (use {corrected!r}, not {value!r})"
        )
    path = relative_path(evidence, value)
    if not path.is_file():
        raise ContractError(
            f"artifact missing: {value} (artifacts are relative to evidence/; "
            f"resolved to evidence/{normalized})"
        )
    return path
```

**本点源码**　`src/domain_agents/kernel/artifacts.py` 第 69～76 行

```python
                for artifact in proposal["artifacts"]:
                    resolve_artifact(context.evidence, artifact)
                ids.add(proposal["id"])
                priorities.add(proposal["priority"])
                entry.update(readable=True, kind=proposal["kind"])
            except (ContractError, TypeError) as exc:
                entry["error"] = str(exc)
            proposals.append(entry)
```

### F24　独立审查是否明确通过

**校验与判断**　可阻止本次安装，整次是否停由父进程另判。

本地通过后仅对 completed 和 partial 调用独立审查。缺审查能力、审查异常、返回非对象或 verdict 不是 approve 都拒绝。内置审查实际套用 Tuner 的通用验收，最多回报前 10 项错误，没有另一次模型推理或整网复测。

**本点源码**　`src/domain_agents/kernel/launcher.py` 第 233～251 行

```python
    from .artifacts import inspect_output
    check = inspect_output(context, result_data)
    if not check["contract_validated"]:
        raise ContractError(f"invalid domain delivery: {check}")
    review_result = None
    install_receipt = None
    if result_data["status"] in {"completed", "partial"}:
        if review is None:
            raise ContractError("positive delivery requires an independent review callback")
        # Only the delivery/evidence goes to the reviewer, never the model transcript.
        review_result = await review(context, result_data, check)
        if not isinstance(review_result, dict) or review_result.get("verdict") != "approve":
            raise ContractError(f"independent review did not approve delivery: {review_result}")
        from .runtime_install import install_best
        install_receipt = install_best(context, result_data, completion={
            "attempt_id": _attempt_id(context), "turns_used": total_turns,
            "sdk_status": sdk_status,
            "result_sha256": digest(result_data),
            "independent_review": review_result})
```

**本点源码**　`src/domain_agents/kernel/kernel_agent_entry.py` 第 61～71 行

```python
    from tuner.domains.verify import verify_domain_result

    errors = verify_domain_result(brief, result)
    if errors:
        return {
            "verdict": "reject",
            "errors": [
                f"{error.path}.{error.field}: {error.message}" for error in errors[:10]
            ],
        }
    return {"verdict": "approve", "reviewer": "spine-verify"}
```

### F25　通用审查重新读结果结构与身份

**校验与判断**　可阻止本次安装，整次是否停由父进程另判。

独立审查对传入的结果对象重新验证，不会在这里另读一份结果文件。它查版本、状态、身份结构、声明与来源等。Kernel 前面还比较了完整身份值。父进程稍后会重新从磁盘读结果，再跑同一通用规则。

**本点源码**　`src/tuner/domains/verify.py` 第 59～66 行

```python
    errors: list[FieldError] = []

    # ① 纯 schema 面（词表门/类型/枚举/交付纪律——错误并轨）
    errors.extend(validate_domain_result(result, path=_RESULT_PATH))

    # ② 交付纪律（快照不拆支）
    _check_delivery_discipline(brief, result, errors=errors)
    return errors
```

**本点源码**　`src/tuner/domains/result.py` 第 191～303 行

```python
    for key in [k for k in data if k not in RESULT_TOP_LEVEL]:
        errors.append(
            FieldError(
                path,
                key,
                "不在 result 顶层词表内（顶层加键是契约变更，先过 schema 评审；"
                "control/state_summary/requests 已出 v1——四动由脊柱自判，"
                "五裁①）",
            )
        )
    missing = [key for key in _RESULT_REQUIRED if key not in data]
    for key in missing:
        errors.append(FieldError(path, key, "缺失（必填）"))
    if missing:
        return errors  # 顶层缺段＝根因已点名，段内级联只会出噪音

    if "round_usage" in data:
        from domain_agents.common.round_budget import validate_usage
        try:
            validate_usage(data["round_usage"])
        except ValueError as exc:
            errors.append(FieldError(path, "round_usage", str(exc)))
        if data.get("schema_version") != "1.4":
            errors.append(FieldError(path, "schema_version", "round_usage requires result schema 1.4"))
    if data["schema_version"] not in (RESULT_SCHEMA_VERSION, "1.4"):
        errors.append(
            FieldError(
                path,
                "schema_version",
                f"本脊柱只认 {RESULT_SCHEMA_VERSION}（更版＝契约变更，须过 schema 评审），"
                f"实际为 {data['schema_version']!r}",
            )
        )
    _check_str(data, "brief_id", where=path, errors=errors)
    if data["status"] not in STATUS_VALUES:
        errors.append(
            FieldError(
                path,
                "status",
                f"不在五态词表内（completed/partial/exhausted/failed/needs_input），"
                f"实际为 {data['status']!r}",
            )
        )
        return errors  # status 是分流根——不合法时后续一致性无从谈起
    if "status_detail" in data and not isinstance(data["status_detail"], str):
        errors.append(
            FieldError(
                path, "status_detail", f"应为人可读字符串，实际为 {data['status_detail']!r}"
            )
        )

    proposals = _check_proposal_paths(data["proposals"], path=path, errors=errors)
    if "iteration_log" in data and data["iteration_log"] is not None and not _is_str(
        data["iteration_log"]
    ):
        errors.append(
            FieldError(
                path,
                "iteration_log",
                f"应为 null 或非空字符串（产物件路径，相对工作区——v1.2②），"
                f"实际为 {data['iteration_log']!r}",
            )
        )
    if "private_state" in data and data["private_state"] is not None:
        # §2 段语义 4：契约只钉「null 或相对工作区的非空路径串」——载荷
        # 本体（内容/格式/大小）全归代理、脊柱不解析不校验（盲转面）；
        # 坏路径＝无续跑记忆、代理自负其咎、不拦终审，故这里不查在场。
        pointer = data["private_state"]
        if not _is_str(pointer):
            errors.append(
                FieldError(
                    path,
                    "private_state",
                    f"应为 null 或非空字符串（载荷指针，相对工作区——"
                    f"v1.2 §2 段语义 4），实际为 {pointer!r}",
                )
            )
        elif _ABS_POINTER_RE.match(pointer):
            # 跨平台绝对形（POSIX / 前缀与 Windows 盘符）——锚定责任在
            # 脊柱侧（handlers 按上轮工作区锚定），代理侧声明即拒
            errors.append(
                FieldError(
                    path,
                    "private_state",
                    f"应为相对工作区路径（锚定在脊柱侧完成——v1.2 §2 段语义 4），"
                    f"实际为绝对路径 {pointer!r}",
                )
            )
    _check_identity_echo(data["identity_echo"], path=path, errors=errors)
    _check_claimed_summary(data["claimed_summary"], path=path, errors=errors)
    _check_provenance(data["provenance"], path=path, errors=errors)

    # status×proposals 交付纪律（§2 表的 schema 面；proposals＝路径串列表）
    has_proposals = bool(proposals)
    if data["status"] in ("completed", "partial") and not has_proposals:
        errors.append(
            FieldError(
                path,
                "proposals",
                f"status={data['status']} 而提案为空——交付面与状态面矛盾"
                "（有提案是这两个状态的定义），整份拒收",
            )
        )
    if data["status"] in ("exhausted", "failed", "needs_input") and has_proposals:
        errors.append(
            FieldError(
                path,
                "proposals",
                f"status={data['status']} 不得携带提案——负结果不带半成品、缺料"
                "没开工、崩了的交付不可信（还有料可交就用 partial）",
            )
        )
    return errors
```

**本点源码**　`src/tuner/domains/result.py` 第 612～633 行

```python
def _check_identity_echo(group: Any, *, path: str, errors: list[FieldError]) -> None:
    """identity_echo（v1.2④ 多机形态——nodes 逐节点）。

    与 brief.identity 的**比对**挂 v2（五裁⑤——字段保留、脊柱不强制拒收
    对账面）；本层钉形状：三键字符串＋nodes 列表（每节点 host 字符串、
    cards 非负整数列表）。回声残缺＝形状坏，仍是 schema 层的拒收面。
    """
    if not isinstance(group, dict):
        _err(
            errors,
            path,
            "identity_echo",
            f"类型应为对象，实际为 {type(group).__name__}",
        )
        return
    _reject_unknown(group, _ECHO_KEYS, where="identity_echo", errors=errors)
    for key in ("model_name", "framework_name", "framework_version"):
        _check_str(group, key, where="identity_echo", errors=errors)
    nodes = group.get("nodes")
    if (
        not isinstance(nodes, list)
        or not nodes
```

### F26　通用审查重载提案并约束交付方式

**校验与判断**　可阻止本次安装，整次是否停由父进程另判。

有授权才继续，负向结果在通用层也需要授权。正向要求声明数、可读数都为 1 且无拒绝项。文件已移动、JSON 结构变化、只交增量都会被拒。错误摘要只取前 3 个不可读项，每个截到 120 字符。PD 参数增量特例不适用于 Kernel。

**本点源码**　`src/tuner/domains/verify.py` 第 88～141 行

```python
    if brief.get("resource_grant") is None:
        errors.append(
            FieldError(
                _RESULT_PATH,
                "resource_grant",
                "brief 缺 resource_grant——租借凭证是生成面必产物（所有 agent"
                "均为租借型），缺席＝生成面 bug，当场点名不进场",
            )
        )
        return

    status = str(result.get("status") or "")
    if status not in ("completed", "partial"):
        return  # 负结果零提案：不变式归 schema 步，快照纪律只约束正交付

    proposals = result.get("proposals")
    if not isinstance(proposals, list):
        return  # 形态缺失由 schema 步点名
    workspace = Path(
        str(((brief.get("process") or {}).get("workspace_dir")) or "")
    )
    good, rejected = load_result_proposals(workspace, result)
    if len(proposals) != 1 or len(good) != 1 or rejected:
        detail = ""
        if rejected:
            detail = "（不可解析支：" + "；".join(
                f"{r.get('path')!r}: {'；'.join(r.get('errors') or [])[:120]}"
                for r in rejected[:3]
            ) + "）"
        errors.append(
            FieldError(
                _RESULT_PATH,
                "proposals",
                "租借型交付单元＝快照不拆支（开放点五）：恰一支、"
                "kind=config_snapshot（完整生效面）、产物件可解析"
                f"{detail}——脊柱对整体起服→pair→golden 终审，不拆增量逐支测"
                "（拆支浪费插件的组合判断，「不组合」规则对租借型失配）",
            )
        )
        return
    pd_delta = (
        good[0].get("kind") == "pd_parameter_delta"
        and brief.get("domain") == "hyperparam"
        and (((brief.get("baseline_reference") or {}).get("launch") or {}).get("multi_node") or {}).get("mechanism") == "pd_disaggregated"
    )
    if good[0].get("kind") != "config_snapshot" and not pd_delta:
        errors.append(
            FieldError(
                _RESULT_PATH,
                "proposals",
                f"租借型交付单元须 kind=config_snapshot（完整生效面），"
                f"实际为 {good[0].get('kind')!r}——开放点五：快照不拆支",
            )
        )
```

**本点源码**　`src/tuner/domains/result.py` 第 358～417 行

```python
            )
            continue
        artifact_path = Path(entry)
        if not artifact_path.is_absolute():
            artifact_path = workspace / artifact_path
        try:
            data = json.loads(artifact_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            rejected.append(
                {
                    "path": entry,
                    "errors": [
                        f"产物件读不出/不是合法 JSON（{type(exc).__name__}: {exc}）"
                    ],
                }
            )
            continue
        if not isinstance(data, dict):
            rejected.append(
                {
                    "path": entry,
                    "errors": [f"产物件不是 JSON 对象（{type(data).__name__}）"],
                }
            )
            continue
        errors = validate_domain_proposal(data, path=entry)
        # 跨支唯一性（装载层单点）：id 是账本/artifacts 的关联键、priority 是
        # 逐测次序键——后来者拒收记账，不拦先到者
        if not errors and _is_str(data.get("id")):
            if data["id"] in seen_ids:
                errors.append(
                    FieldError(
                        entry, "id", f"提案 id 重复（{data['id']!r}）——账本与产物的关联键"
                    )
                )
            elif isinstance(data.get("priority"), int) and not isinstance(
                data.get("priority"), bool
            ):
                if data["priority"] in seen_priorities:
                    errors.append(
                        FieldError(
                            entry,
                            "priority",
                            f"priority 重复（{data['priority']}）——按序逐测要求次序唯一",
                        )
                    )
                else:
                    seen_priorities.add(data["priority"])
            if data["id"] not in seen_ids:
                seen_ids.add(data["id"])
        if errors:
            rejected.append(
                {
                    "path": entry,
                    "errors": [f"{e.field}: {e.message}" for e in errors],
                }
            )
            continue
        good.append(data)
    return good, rejected
```

### F27　两套提案词表不完全相同

**校验与判断**　可阻止本次安装，整次是否停由父进程另判。

通用验收还认 changed_keys 和 baseline_flags，并检查前者非重复、后者的键属于前者。Kernel 的 change 只认三个字段。即使这些扩展在通用层合法，正常启动器会更早拒绝。通用验收同样要求完整快照非空。

**本点源码**　`src/tuner/domains/result.py` 第 797～833 行

```python
    for key in ("serving_flags", "env", "files"):
        if key not in change:
            _err(errors, f"{where}.change", key, "缺失（三面全在场、空面写空——apply 面不猜）")
    for key in ("serving_flags", "env"):
        if key in change and not isinstance(change[key], dict):
            _err(
                errors,
                f"{where}.change",
                key,
                "应为对象（旗标名/变量名→值；键形开放、结构封闭）",
            )
    files = change.get("files")
    if not isinstance(files, list):
        _err(errors, f"{where}.change", "files", "类型应为列表（文件补丁）")
    else:
        for i, entry in enumerate(files):
            _check_file_entry(entry, where=f"{where}.change.files[{i}]", errors=errors)

    # 差异可读面（可选）：changed_keys 是旗标名列表，baseline_flags 只覆盖这些键。
    # 两者缺席＝旧件（合法）；在场则须自洽，避免"改了 A 却标 B"的错账。
    changed = change.get("changed_keys")
    if changed is not None:
        if not isinstance(changed, list) or any(not _is_str(k) or not k for k in changed):
            _err(errors, f"{where}.change", "changed_keys", "应为非空字符串列表（旗标名）")
        elif len(set(changed)) != len(changed):
            _err(errors, f"{where}.change", "changed_keys", "旗标名重复")
    baseline_flags = change.get("baseline_flags")
    if baseline_flags is not None:
        if not isinstance(baseline_flags, dict):
            _err(errors, f"{where}.change", "baseline_flags", "应为对象（旗标名→基线值）")
        elif isinstance(changed, list) and not set(baseline_flags) <= set(changed):
            _err(
                errors,
                f"{where}.change",
                "baseline_flags",
                "只能覆盖 changed_keys 中的旗标",
            )
```

**本点源码**　`src/tuner/domains/result.py` 第 844～852 行

```python
    if kind == "config_snapshot":
        faces = [change.get(k) for k in ("serving_flags", "env", "files")]
        if all(not f for f in faces if isinstance(f, (dict, list))):
            _err(
                errors,
                f"{where}.change",
                "config_snapshot",
                "快照三面全空——完整生效面至少一面有内容",
            )
```

**本点源码**　`src/domain_agents/kernel/domain_contract.py` 第 413～415 行

```python
    change = _object(data["change"], "serving_flags env files", path="proposal.change")
    for key in ("serving_flags", "env"):
        _map(change[key], f"proposal.change.{key}")
```

## G　把优化写入 vLLM-Ascend，失败时如何撤销

G01～G11 准备清单和回执。G12～G16 全节点预检与备份。G17～G23 逐机写入、核验与提交。G24～G25 异常回滚。节点端 Python 片段来自安装器实际发送的 WORKER 文本。每台有多个文件，单文件替换成功与整批成功之间可能发生故障。

|编号|检查或动作|主要影响|
|---|---|---|
|G01|是否真的会进入源码安装|按条件跳过、重试、继续或改走其他路径|
|G02|原始基线快照能否对应这次任务|可阻止本次安装，整次是否停由父进程另判|
|G03|从候选路径推导包内目标|可阻止本次安装，整次是否停由父进程另判|
|G04|从哪里拿要安装的实际字节|可阻止本次安装，整次是否停由父进程另判|
|G05|按配方重建实际部署|可阻止本次安装，整次是否停由父进程另判|
|G06|节点清单是否相同，哪些机器真要写|可阻止本次安装，整次是否停由父进程另判|
|G07|默认包位置会不会被自定义导入路径改变|可阻止本次安装，整次是否停由父进程另判|
|G08|到底用哪个 Python 寻找插件|可阻止本次安装，整次是否停由父进程另判|
|G09|每台机器是否都有原始文件清单|可阻止本次安装，整次是否停由父进程另判|
|G10|重复安装与未完成的旧记录|需核实实际文件或进程，无法安全恢复时可阻塞|
|G11|记录安装开始|可阻止本次安装，整次是否停由父进程另判|
|G12|目标节点调用与回传|需核实实际文件或进程，无法安全恢复时可阻塞|
|G13|目标 Python 能不能解析默认插件|安装失败，尝试撤销已经或可能写入的节点|
|G14|目标文件和实际目录是否仍可信|安装失败，尝试撤销已经或可能写入的节点|
|G15|先核实所有节点原版和候选语法|安装失败，尝试撤销已经或可能写入的节点|
|G16|逐个备份，检查旧备份冲突|安装失败，尝试撤销已经或可能写入的节点|
|G17|写节点前持久化意图|安装失败，尝试撤销已经或可能写入的节点|
|G18|替换和回滚都会再检查并发改动|安装失败，尝试撤销已经或可能写入的节点|
|G19|真正落盘的字节还要核一次|安装失败，尝试撤销已经或可能写入的节点|
|G20|临时文件写入、同步及替换|安装失败，尝试撤销已经或可能写入的节点|
|G21|清理旧字节码和回读|安装失败，尝试撤销已经或可能写入的节点|
|G22|节点读回是否完全等于候选|安装失败，尝试撤销已经或可能写入的节点|
|G23|每台保存回执并最后提交 installed|安装失败，尝试撤销已经或可能写入的节点|
|G24|发生普通异常后按相反顺序撤销|安装失败，尝试撤销已经或可能写入的节点|
|G25|回滚结果是否可信|需核实实际文件或进程，无法安全恢复时可阻塞|

### G01　是否真的会进入源码安装

**校验与判断**　按条件跳过、重试、继续或改走其他路径。

install_best 首先看授权和业务状态。正常生产路径缺授权通常已在独立审查被拦。只读取唯一提案的第一项，不按收益再挑选。files 为空便直接返回，启动器可记 not_required。安装器不根据提案标题查找改过的文件。还要注意时间差。独立审查已从磁盘读过提案，安装器先重读一次决定是否有文件，再在 _jobs 里重读一次生成任务。这里没有将新读到的提案与独立审查当时的内容摘要逐项绑定。若文件在几次读取之间变化，可能跳过安装、报错，或实际写入与审查时看到的内容有差异。后续的候选摘要检查针对安装器本次读取的清单。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`resource_grant / status`|是否进入发布|无授权或状态不是 completed、partial，直接跳过安装。常规路径缺授权往往更早在 F24～F27 失败。|
|`proposals[0]`|最终采用的提案|再次以工作区为根打开第一个提案。文件被移动、无法解码或缺 change.files 时失败。|
|`change.files`|需要落盘的文件|空列表直接跳过安装，不复制文件。非空才建立逐节点安装任务。|

**本点源码**　`src/domain_agents/kernel/launcher.py` 第 239～251 行

```python
    if result_data["status"] in {"completed", "partial"}:
        if review is None:
            raise ContractError("positive delivery requires an independent review callback")
        # Only the delivery/evidence goes to the reviewer, never the model transcript.
        review_result = await review(context, result_data, check)
        if not isinstance(review_result, dict) or review_result.get("verdict") != "approve":
            raise ContractError(f"independent review did not approve delivery: {review_result}")
        from .runtime_install import install_best
        install_receipt = install_best(context, result_data, completion={
            "attempt_id": _attempt_id(context), "turns_used": total_turns,
            "sdk_status": sdk_status,
            "result_sha256": digest(result_data),
            "independent_review": review_result})
```

**本点源码**　`src/domain_agents/kernel/runtime_install.py` 第 194～203 行

```python
def install_best(context, result, *, rpc=None, completion=None):
    """Publish a validated positive delivery to every default install, or undo it."""
    if not context.brief.get('resource_grant') or result.get('status') not in {'partial','completed'}:
        return None
    from .artifacts import relative_path
    proposal = read_json(relative_path(context.workspace, result['proposals'][0]))
    entries = proposal['change']['files']
    if not entries:
        return None
    proposal, jobs, files = _jobs(context, result)
```

**本点源码**　`src/domain_agents/kernel/runtime_install.py` 第 165～171 行

```python
def _jobs(context, result):
    from .artifacts import relative_path
    proposal = read_json(relative_path(context.workspace, result['proposals'][0]))
    baseline = read_json(context.evidence / 'workflow/runtime-baseline.json')
    if baseline['brief_sha256'] != digest(context.brief):
        raise ContractError('runtime installation baseline differs from this brief')
    files = {}
```

**本点源码**　`src/tuner/domains/verify.py` 第 103～110 行

```python
    proposals = result.get("proposals")
    if not isinstance(proposals, list):
        return  # 形态缺失由 schema 步点名
    workspace = Path(
        str(((brief.get("process") or {}).get("workspace_dir")) or "")
    )
    good, rejected = load_result_proposals(workspace, result)
    if len(proposals) != 1 or len(good) != 1 or rejected:
```

### G02　原始基线快照能否对应这次任务

**校验与判断**　可阻止本次安装，整次是否停由父进程另判。

读取时需要已存在的 runtime-baseline.json。brief_sha256 必须与当前任务书对象摘要相同。缺快照、错误任务、读取失败都无法安全构造写入清单。它记录的是改动前的现场，绝非安装成功凭据。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`runtime-baseline.json`|隔离试验前采集的原始安装快照|须能从 evidence/workflow/ 读取。brief_sha256 必须等于本次任务书摘要，防止拿另一轮的原文件做回滚。|

**本点源码**　`src/domain_agents/kernel/runtime_install.py` 第 165～171 行

```python
def _jobs(context, result):
    from .artifacts import relative_path
    proposal = read_json(relative_path(context.workspace, result['proposals'][0]))
    baseline = read_json(context.evidence / 'workflow/runtime-baseline.json')
    if baseline['brief_sha256'] != digest(context.brief):
        raise ContractError('runtime installation baseline differs from this brief')
    files = {}
```

**本点源码**　`src/domain_agents/kernel/context.py` 第 30～31 行

```python
def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()
```

### G03　从候选路径推导包内目标

**校验与判断**　可阻止本次安装，整次是否停由父进程另判。

截取首个完整 vllm_ascend 路径段及其后缀。只有文件名、包名拼错、反斜杠没被按 POSIX 路径拆开、扩展名错误、两个来源截成同一目标均会失败。这一步还未向服务目录写入。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`files[i].path`|提取包内目标名|按 POSIX 路径段寻找第一个完整的 vllm_ascend，从该段向后截取。缺失报 needs an explicit vllm_ascend source path。只写 ops/linear.py 不够。|
|`目标文件名`|目标范围|截取后须为相对路径、首段 vllm_ascend、无 ..、扩展名 .py。新增文件、二进制和非包内文件不能通过目标节点的后续检查。|
|`destination`|同一目标不得重复|两个不同候选前缀截取后都落到 vllm_ascend/ops/linear.py 也会报 duplicate runtime install destination。|

**本点源码**　`src/domain_agents/kernel/runtime_install.py` 第 129～133 行

```python
def _name(value):
    path = PurePosixPath(value)
    if path.is_absolute() or '..' in path.parts or path.suffix != '.py' or path.parts[0] != 'vllm_ascend':
        raise ContractError('runtime files must be relative vllm_ascend/*.py source paths')
    return path.as_posix()
```

**本点源码**　`src/domain_agents/kernel/runtime_install.py` 第 172～178 行

```python
    for entry in proposal['change']['files']:
        parts = PurePosixPath(entry['path']).parts
        if 'vllm_ascend' not in parts:
            raise ContractError('runtime install needs an explicit vllm_ascend source path')
        name = _name('/'.join(parts[parts.index('vllm_ascend'):]))
        if name in files:
            raise ContractError('duplicate runtime install destination')
```

### G04　从哪里拿要安装的实际字节

**校验与判断**　可阻止本次安装，整次是否停由父进程另判。

有内嵌内容优先用它，否则从工作区读取。打开失败、权限不足、文件被修改、内容编码不一致都会使本次安装无法开始。摘要匹配后才做 Base64 传输编码。提案中声明了文件不等于还能读到原候选。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`content / path`|实际发送的候选字节|有 content 优先按 UTF-8 编码。无 content 则从工作区按原 path 读取字节。缺文件或不可读都会中止。|
|`sha256`|候选内容完整性|重新计算字节摘要，须与文件项声明一致，否则 delivered runtime file hash differs from proposal。通过后以 Base64 传输。|

**本点源码**　`src/domain_agents/kernel/runtime_install.py` 第 179～183 行

```python
        data = (entry['content'].encode() if 'content' in entry else
                relative_path(context.workspace, entry['path']).read_bytes())
        if hashlib.sha256(data).hexdigest() != entry['sha256']:
            raise ContractError('delivered runtime file hash differs from proposal')
        files[name] = {'data': base64.b64encode(data).decode(), 'sha256': entry['sha256']}
```

**本点源码**　`src/domain_agents/kernel/artifacts.py` 第 13～18 行

```python
def relative_path(root: Path, value: str) -> Path:
    if not isinstance(value, str) or not value or PureWindowsPath(value).is_absolute() or PurePosixPath(value).is_absolute():
        raise ContractError("artifact reference must be a nonempty relative path")
    if ".." in value.replace("\\", "/").split("/"):
        raise ContractError("artifact reference must not traverse parent directories")
    return contained(root, value)
```

### G05　按配方重建实际部署

**执行与异常**　可阻止本次安装，整次是否停由父进程另判。

重新打开 launch.recipe_ref。显式部署重走前面节点、服务、依赖、端点的完整检查。没有显式部署时用首机、工作目录、租期和基线参数合成单机计划。这里直接取 lease_window_s，缺键与显式 null 不同。单机的 npu_devices 会先转字符串再按逗号解析，列表形式可能前面过、这里失败。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`baseline_reference.launch.recipe_ref`|定位模型服务部署|读取后如有 deployment，按 C01～C03 重新验证。缺 deployment 则由配置、授权首机、scratch/model-service 和租期合成单机部署。|

**本点源码**　`src/domain_agents/kernel/runtime_install.py` 第 82～93 行

```python
def _plan(context):
    from domain_agents.common.model_service.plan import from_resolved, resources, validate_plan
    config = read_json(Path(context.brief['baseline_reference']['launch']['recipe_ref']))
    grant = context.brief['resource_grant']
    serving_python = _serving_python(config)
    if config.get('deployment') is None:
        plan = from_resolved(config, host=grant['nodes'][0]['host'],
                             workspace=str(context.scratch / 'model-service'),
                             lease_seconds=grant['lease_window_s'])
    else:
        plan = validate_plan(config['deployment'])
    nodes, _ = resources(plan)
```

**本点源码**　`src/domain_agents/common/model_service/plan.py` 第 313～334 行

```python
def from_resolved(resolved, *, host=None, workspace=None, lease_seconds=None):
    """Legacy single-process launch remains usable by the shared Kernel CLI."""
    if resolved.get("deployment") is not None:
        return validate_plan(resolved["deployment"])
    import socket
    import sys
    cards = [int(v) for v in str(resolved["npu_devices"]).split(",")]
    env = dict(resolved.get("env", {}))
    env.pop("ASCEND_RT_VISIBLE_DEVICES", None)
    env.pop("NPU_VISIBLE_DEVICES", None)
    endpoint = {"service": "model", "host": (resolved.get("aisbench_args") or {}).get("host", "127.0.0.1"),
                "port": int(resolved["port"]), "model": resolved["served_model_name"]}
    return validate_plan({"schema_version": "model-service-v1", "mechanism": "single", "lease_seconds": lease_seconds,
        "nodes": [{"id": "local", "host": host or socket.gethostname(), "transport": "local",
                   "python": sys.executable, "workspace": workspace or "/tmp/tuner/model-service",
                   "cards": cards, "runtime_device_ids": cards, "ports": [endpoint["port"]], "env": env,
                   "model_path": resolved["model_path"]}],
        "services": [{"id": "model", "node": "local", "role": "model", "argv": resolved["serve_command"],
                      **({"cwd": resolved["cwd"]} if resolved.get("cwd") is not None else {}),
                      "ports": [endpoint["port"]], "readiness": {"kind": "http",
                      "url": f"http://127.0.0.1:{endpoint['port']}/v1/models", "model": endpoint["model"]}}],
        "endpoint": endpoint})
```

**本点源码**　`src/tuner/domains/brief.py` 第 411～415 行

```python
    raw = resolved.get("npu_devices")
    if isinstance(raw, str):
        parts = [p.strip() for p in raw.split(",") if p.strip()]
    elif isinstance(raw, (list, tuple)):
        parts = [str(p).strip() for p in raw]
```

### G06　节点清单是否相同，哪些机器真要写

**校验与判断**　可阻止本次安装，整次是否停由父进程另判。

重建主机和卡后比较整个有序列表。节点次序不同也可能失败。选承担非 router 服务的节点，仅路由节点跳过。找不到目标则拒绝。注意这里只拿 resources 返回的第一项比，未在这里再用授权端口表逐个比对。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`resource_grant.nodes`|目标主机与卡|从实际部署配置整理的节点列表要与授权列表整体相等。主机、卡或列表顺序不同均可报 deployment differs from granted nodes/cards。|
|`services[].role / node`|哪些机器实际写入|只选择被非 router 服务引用的节点。没有模型服务目标报 requires a model service target。仅承载路由的节点不写入。|

**本点源码**　`src/domain_agents/common/model_service/plan.py` 第 288～310 行

```python
def hardware_nodes(plan):
    """Public handoff has host-level nodes; execution namespaces stay in recipe."""
    hosts = {}
    for node in plan["nodes"]:
        host = node["host"]
        item = hosts.setdefault(host, {"host": host, "role": node.get("role", "worker"),
                                      "npu": node.get("npu", "unknown"), "cards": []})
        item["cards"] = sorted(set(item["cards"]) | set(node["cards"]))
        if node.get("memory_gb_per_card") is not None:
            item["memory_gb_per_card"] = node["memory_gb_per_card"]
        if node.get("container") and "container" not in item:
            item["container"] = {k: v for k, v in node["container"].items() if k in {"name", "image"}}
            if not item["container"]:
                del item["container"]
    return list(hosts.values())


def resources(plan):
    nodes = [{"host": node["host"], "cards": node["cards"]} for node in hardware_nodes(plan)]
    ports = {}
    for node in plan["nodes"]:
        ports[node["host"]] = sorted(set(ports.get(node["host"], [])) | set(node["ports"]))
    return nodes, ports
```

**本点源码**　`src/domain_agents/kernel/runtime_install.py` 第 93～105 行

```python
    nodes, _ = resources(plan)
    if nodes != grant['nodes']:
        raise ContractError('runtime install deployment differs from granted nodes/cards')
    used = {s['node'] for s in plan['services'] if s['role'] != 'router'}
    targets = []
    for node in plan['nodes']:
        if node['id'] not in used:
            continue
        if config.get('deployment') is None:
            node = {**node, 'serving_python': serving_python}
        targets.append(node)
    if not targets:
        raise ContractError('runtime installation requires a model service target')
```

### G07　默认包位置会不会被自定义导入路径改变

**校验与判断**　可阻止本次安装，整次是否停由父进程另判。

先合并节点和服务的环境变量。非路由服务的 PYTHONPATH 若为非空即拒绝，避免将隔离环境误当默认安装。这里只看冻结环境，不能据此保证所有实际启动方式都用同一包。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`env.PYTHONPATH`|默认包的导入位置是否唯一|合并 node.env 和 service.env，服务值优先。非路由服务合并后 PYTHONPATH 为真就拒绝，避免向不确定的包写入。|

**本点源码**　`src/domain_agents/kernel/runtime_install.py` 第 108～115 行

```python
    for service in plan['services']:
        if service['role'] == 'router':
            continue
        node = next(n for n in targets if n['id'] == service['node'])
        env = {**node.get('env', {}), **service.get('env', {})}
        if env.get('PYTHONPATH'):
            raise ContractError('frozen model service uses PYTHONPATH; default-source promotion is ambiguous')
    return targets
```

### G08　到底用哪个 Python 寻找插件

**校验与判断**　可阻止本次安装，整次是否停由父进程另判。

单机从评测环境、控制环境、当前解释器中取首个非空路径。选到之后若导入失败，不会自动换第二个试。显式部署则按目标节点 serving_python 或 python。它可能与 Tuner 本身的解释器不同。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`serving_python`|执行目标包查找的解释器|无显式部署时依次选 environment.profiles.aisbench_env.python、cli_runtime.python、当前运行启动器的 Python 解释器。显式部署使用节点 serving_python 或 python。解释器路径有效仍可能导入不到目标包。|

**本点源码**　`src/domain_agents/kernel/runtime_install.py` 第 68～79 行

```python
def _serving_python(config):
    """Resolve the local serving environment from the recorded recipe."""
    environment = config.get('environment') if isinstance(config, dict) else None
    profiles = environment.get('profiles') if isinstance(environment, dict) else None
    if isinstance(profiles, dict):
        for name in ('aisbench_env', 'cli_runtime'):
            profile = profiles.get(name)
            if isinstance(profile, dict):
                python = profile.get('python')
                if isinstance(python, str) and python.strip():
                    return python
    return sys.executable
```

**本点源码**　`src/domain_agents/kernel/runtime_install.py` 第 99～103 行

```python
        if node['id'] not in used:
            continue
        if config.get('deployment') is None:
            node = {**node, 'serving_python': serving_python}
        targets.append(node)
```

**本点源码**　`src/domain_agents/kernel/runtime_install.py` 第 118～122 行

```python
def _rpc(context, node, request):
    from domain_agents.common.model_service.manager import host_command, run
    code = 'import base64;exec(base64.b64decode(' + repr(base64.b64encode(WORKER.encode()).decode()) + '))'
    command = [node.get('serving_python') or node['python'], '-B', '-c', code]
    container = node.get('container')
```

### G09　每台机器是否都有原始文件清单

**校验与判断**　可阻止本次安装，整次是否停由父进程另判。

为每个目标一次性组装所有文件。必须有节点 ID、原始根目录、每个目标对应的原始摘要。只给一台做过快照、目标文件多于快照覆盖范围等都可在第一个正式安装回执写出前失败。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`runtime-baseline.nodes.<id>.root`|原始目标包目录|每个模型节点必须有对应 id 和 root。实际导入目录须保持一致，不能把旧快照套到新虚拟环境。|
|`runtime-baseline.nodes.<id>.files.<name>`|该节点对应的原文件摘要|每个目标文件都必须有基线条目。缺节点或缺文件键在整理安装清单时就会失败。|
|`backup / token`|备份位置和写入临时文件标记|备份位于 `<node.workspace>/kernel-install-backups/<brief 摘要>/`，临时名使用摘要前 16 位。不可创建目录、空间不足或不可写会在准备或替换时失败。|

**本点源码**　`src/domain_agents/kernel/runtime_install.py` 第 184～191 行

```python
    jobs = []
    for node in _plan(context):
        original = baseline['nodes'][node['id']]
        request = {'files': {n: {**f, 'baseline_sha256': original['files'][n]} for n,f in files.items()},
                   'root': original['root'], 'token': digest(context.brief)[:16],
                   'backup': str(PurePosixPath(node['workspace']) / 'kernel-install-backups' / digest(context.brief))}
        jobs.append((node, request))
    return proposal, jobs, files
```

**本点源码**　`src/domain_agents/kernel/runtime_install.py` 第 203～208 行

```python
    proposal, jobs, files = _jobs(context, result)
    call = rpc or (lambda node, req: _rpc(context, node, req))
    receipt = {'brief_sha256': digest(context.brief), 'result_sha256': digest(result),
               'proposal_sha256': digest(proposal), 'state': 'preparing', 'nodes': {},
               'completion': completion, 'writing_nodes': []}
    path = context.writable(context.evidence / 'workflow/runtime-install.json')
```

### G10　重复安装与未完成的旧记录

**校验与判断**　需核实实际文件或进程，无法安全恢复时可阻塞。

已有 preparing 或 rollback_failed 拒绝另起一次覆盖。已有 installed 要匹配任务书、结果、提案三个摘要，再逐机读回。任何不一致拒绝重用。旧记录已回滚时可重新进入准备。直接安装入口与异常恢复入口对未知状态的处理不同，恢复入口明确拒绝。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`旧 state`|处理遗留安装|preparing、rollback_failed 要求先恢复。installed 时 brief_sha256、result_sha256、proposal_sha256 必须分别与当前三个对象相符，再逐节点读取实际文件。根目录与全部候选摘要相同才直接复用。|

**本点源码**　`src/domain_agents/kernel/runtime_install.py` 第 205～220 行

```python
    receipt = {'brief_sha256': digest(context.brief), 'result_sha256': digest(result),
               'proposal_sha256': digest(proposal), 'state': 'preparing', 'nodes': {},
               'completion': completion, 'writing_nodes': []}
    path = context.writable(context.evidence / 'workflow/runtime-install.json')
    if path.exists():
        previous = read_json(path)
        if previous.get('state') in {'preparing', 'rollback_failed'}:
            raise ContractError('unfinished runtime installation; recover it before another promotion')
        if previous.get('state') == 'installed':
            if any(previous.get(k) != receipt[k] for k in ('brief_sha256','result_sha256','proposal_sha256')):
                raise ContractError('an earlier installed delivery differs; restore it before promoting another result')
            for node, req in jobs:
                observed = call(node, {**req, 'action': 'capture'})
                if observed['root'] != req['root'] or observed['files'] != {n:f['sha256'] for n,f in files.items()}:
                    raise ContractError('previous installed delivery was modified')
            return previous
```

**本点源码**　`src/domain_agents/kernel/runtime_install.py` 第 261～267 行

```python
    saved = read_json(path)
    if saved.get('state') == 'rolled_back':
        return None
    if saved.get('state') == 'rollback_failed':
        raise ContractError('runtime rollback failed; automatic checkpoint restore is blocked')
    if saved.get('state') not in {'installed', 'preparing'}:
        raise ContractError('unknown runtime installation state')
```

### G11　记录安装开始

**执行与异常**　可阻止本次安装，整次是否停由父进程另判。

在工作区写 preparing 和空节点记录，附调用成功信息及三个摘要。路径受写权限边界约束。第一次写在安装异常回滚块之前，首次写失败不会走后面的回滚循环。若同步失败仍可能留下准备中文件。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`preparing`|新事务起点|写入三份对象摘要、completion、空 nodes 和空 writing_nodes。首次写回执失败时尚未进入写源码循环。|

**本点源码**　`src/domain_agents/kernel/runtime_install.py` 第 205～208 行

```python
    receipt = {'brief_sha256': digest(context.brief), 'result_sha256': digest(result),
               'proposal_sha256': digest(proposal), 'state': 'preparing', 'nodes': {},
               'completion': completion, 'writing_nodes': []}
    path = context.writable(context.evidence / 'workflow/runtime-install.json')
```

**本点源码**　`src/domain_agents/kernel/runtime_install.py` 第 221～226 行

```python
    atomic_json(path, receipt)
    installed = []
    try:
        # Preflight/backup every target before modifying any target.
        for node, req in jobs:
            call(node, {**req, 'action': 'prepare'})
```

**本点源码**　`src/domain_agents/kernel/contracts.py` 第 41～53 行

```python
def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
        sync_directory(path.parent)
    finally:
        Path(name).unlink(missing_ok=True)
```

### G12　目标节点调用与回传

**执行与异常**　需核实实际文件或进程，无法安全恢复时可阻塞。

按本地或 SSH 组装命令，必要时进入指定容器。Python 以 -B 执行，单次请求超时 60 秒。连接、容器、解释器、退出码、输出夹带额外文字或解析 JSON 失败均能打断。prepare 出错未进入正式写入。install 或 rollback 超时可能已经改了远端文件。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`节点调用`|进入节点执行写入或核验|按 transport 选择本地或远程。需要进入容器时优先按容器 ID 定位，没有 ID 再按名称定位。单次调用 timeout=60 秒。连接、容器、解释器、进程退出或标准输出 JSON 解析失败均能打断。|

**本点源码**　`src/domain_agents/kernel/runtime_install.py` 第 118～126 行

```python
def _rpc(context, node, request):
    from domain_agents.common.model_service.manager import host_command, run
    code = 'import base64;exec(base64.b64decode(' + repr(base64.b64encode(WORKER.encode()).decode()) + '))'
    command = [node.get('serving_python') or node['python'], '-B', '-c', code]
    container = node.get('container')
    if container:
        command = ['docker', 'exec', '-i', container.get('id') or container['name'], *command]
    output = run(host_command(node, command), payload=json.dumps(request), timeout=60)
    return json.loads(output)
```

**本点源码**　`src/domain_agents/kernel/runtime_install.py` 第 224～233 行

```python
        # Preflight/backup every target before modifying any target.
        for node, req in jobs:
            call(node, {**req, 'action': 'prepare'})
        for node, req in jobs:
            receipt['writing_nodes'].append(node['id'])
            atomic_json(path, receipt)  # Persist intent before an unknown transport outcome.
            installed.append((node, req))  # Include unknown transport outcomes in undo.
            observed = call(node, {**req, 'action': 'install'})
            if observed['root'] != req['root'] or observed['files'] != {n:f['sha256'] for n,f in files.items()}:
                raise ContractError('installed runtime fingerprint mismatch')
```

**本点源码**　`src/domain_agents/common/model_service/manager.py` 第 28～46 行

```python
def host_command(node, command):
    if node["transport"] == "ssh":
        connection = node.get("ssh", {})
        return ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
                "-p", str(connection.get("port", 22)), "--", connection.get("destination", node["host"]), shlex.join(command)]
    return command


def run(argv, *, payload=None, timeout=30):
    env = dict(os.environ)
    env.pop("TUNER_DOMAIN_REAP_MARK", None)
    try:
        result = subprocess.run(argv, input=payload, capture_output=True, text=True, encoding="utf-8",
                                errors="replace", timeout=timeout, env=env)
    except (OSError, subprocess.SubprocessError) as exc:
        raise PlanError(f"transport outcome unknown: {exc}") from exc
    if result.returncode:
        raise PlanError(f"transport failed ({result.returncode}): {result.stderr[-4000:]}")
    return result.stdout
```

### G13　目标 Python 能不能解析默认插件

**校验与判断**　安装失败，尝试撤销已经或可能写入的节点。

目标进程查询默认包。找不到模块或没有 origin 就报 default vllm_ascend import is unavailable。找到了才用入口文件的真实父目录作根。这是 GLM4-9B 记录里出现过的错误。定位成功也未执行模型推理。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`插件查找`|在目标服务解释器定位包|找不到 vllm_ascend 或 spec.origin 为空，报 default vllm_ascend import is unavailable。root 取 origin 解析后的父目录。|

**本点源码**　`src/domain_agents/kernel/runtime_install.py` 第 21～26 行

```python
q=json.load(sys.stdin)
spec=importlib.util.find_spec('vllm_ascend')
if spec is None or not spec.origin: raise RuntimeError('default vllm_ascend import is unavailable')
root=Path(spec.origin).resolve().parent
backup=Path(q['backup'])
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
```

### G14　目标文件和实际目录是否仍可信

**校验与判断**　安装失败，尝试撤销已经或可能写入的节点。

只改默认包内已存在的普通 Python 文件。不存在、新增文件、二进制文件、解析后越界均失败。capture 只返回现场值供上层比对。其他操作还要求实际根目录与原始快照相同。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`paths[name]`|检查实机文件|从包目录的上一级拼出路径，再解析真实文件位置。结果必须在 root 内、后缀 .py 且为已有普通文件。符号链接逃逸、目标不存在均失败。|
|`root`|防止导入位置漂移|先读取实际导入路径作为比较基准。prepare、install、rollback 时实际 root 必须等于请求 root，否则 default package import root changed。|

**本点源码**　`src/domain_agents/kernel/runtime_install.py` 第 27～35 行

```python
paths={}
for name in q['files']:
 p=(root.parent/name).resolve()
 if not p.is_relative_to(root) or p.suffix!='.py' or not p.is_file():
  raise RuntimeError('only existing Python files inside default vllm_ascend are supported: '+name)
 paths[name]=p
if q['action']=='capture':
 print(json.dumps({'root':str(root),'files':{n:sha(p) for n,p in paths.items()}}));sys.exit()
if str(root)!=q['root']:raise RuntimeError('default package import root changed')
```

### G15　先核实所有节点原版和候选语法

**校验与判断**　安装失败，尝试撤销已经或可能写入的节点。

所有节点完成准备后才写第一台。逐个比对原始摘要、严格解码、再核候选摘要和 Python 语法。哪怕最后一台准备失败，前面的节点也只可能已做备份。语法能编译不证明导入依赖、运行逻辑和精度正确。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`prepare.baseline_sha256`|防止覆盖他人改动|准备前每个实机原文件摘要必须等于该节点冻结值。变化报 installed source changed。|
|`prepare.data`|校验传输和语法|严格 Base64 解码，字节摘要必须等于候选 sha256，再进行 Python 语法检查。编译通过不保证导入依赖或运行正确。|

**本点源码**　`src/domain_agents/kernel/runtime_install.py` 第 223～231 行

```python
    try:
        # Preflight/backup every target before modifying any target.
        for node, req in jobs:
            call(node, {**req, 'action': 'prepare'})
        for node, req in jobs:
            receipt['writing_nodes'].append(node['id'])
            atomic_json(path, receipt)  # Persist intent before an unknown transport outcome.
            installed.append((node, req))  # Include unknown transport outcomes in undo.
            observed = call(node, {**req, 'action': 'install'})
```

**本点源码**　`src/domain_agents/kernel/runtime_install.py` 第 36～41 行

```python
if q['action']=='prepare':
 for n,p in paths.items():
  if sha(p)!=q['files'][n]['baseline_sha256']:raise RuntimeError('installed source changed: '+n)
  data=base64.b64decode(q['files'][n]['data'],validate=True)
  if hashlib.sha256(data).hexdigest()!=q['files'][n]['sha256']:raise RuntimeError('patch hash mismatch')
  compile(data,str(p),'exec')
```

### G16　逐个备份，检查旧备份冲突

**执行与异常**　安装失败，尝试撤销已经或可能写入的节点。

按节点工作区和任务书摘要建立目录。已有同名备份须匹配原始摘要。创建目录、读原文件、写备份、容量耗尽都可能失败。新写出的备份会在实际替换前再验一次。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`prepare.backup`|为每个文件建立原始备份|已有备份必须等于原摘要，不符报 backup conflict。不存在则复制原字节。所有节点准备完成后才写第一个目标。|

**本点源码**　`src/domain_agents/kernel/runtime_install.py` 第 185～190 行

```python
    for node in _plan(context):
        original = baseline['nodes'][node['id']]
        request = {'files': {n: {**f, 'baseline_sha256': original['files'][n]} for n,f in files.items()},
                   'root': original['root'], 'token': digest(context.brief)[:16],
                   'backup': str(PurePosixPath(node['workspace']) / 'kernel-install-backups' / digest(context.brief))}
        jobs.append((node, request))
```

**本点源码**　`src/domain_agents/kernel/runtime_install.py` 第 42～50 行

```python
 backup.mkdir(parents=True,exist_ok=True)
 for n,p in paths.items():
  dest=backup/n;dest.parent.mkdir(parents=True,exist_ok=True)
  if dest.exists() and sha(dest)!=q['files'][n]['baseline_sha256']:raise RuntimeError('backup conflict')
  if not dest.exists():dest.write_bytes(p.read_bytes())
elif q['action'] in ('install','rollback'):
 for n,p in paths.items():
  f=q['files'][n]; original=backup/n
  if sha(original)!=f['baseline_sha256']:raise RuntimeError('backup hash mismatch')
```

### G17　写节点前持久化意图

**执行与异常**　安装失败，尝试撤销已经或可能写入的节点。

每台先写 writing_nodes，再放入内存中待撤销清单，最后发 install。第一步失败时此节点尚未发请求。发送后断联时此节点也会被撤销。writing_nodes 代表可能动过，nodes 才是已收回校验结果的节点。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`writing_nodes`|持久化写入意图|先把节点 id 加入清单并写盘，再将其加入可撤销列表，最后发送 install。这样远程写入后连接中断也会尝试回滚该节点。|

**本点源码**　`src/domain_agents/kernel/runtime_install.py` 第 227～235 行

```python
        for node, req in jobs:
            receipt['writing_nodes'].append(node['id'])
            atomic_json(path, receipt)  # Persist intent before an unknown transport outcome.
            installed.append((node, req))  # Include unknown transport outcomes in undo.
            observed = call(node, {**req, 'action': 'install'})
            if observed['root'] != req['root'] or observed['files'] != {n:f['sha256'] for n,f in files.items()}:
                raise ContractError('installed runtime fingerprint mismatch')
            receipt['nodes'][node['id']] = observed
            atomic_json(path, receipt)
```

### G18　替换和回滚都会再检查并发改动

**校验与判断**　安装失败，尝试撤销已经或可能写入的节点。

正式写之前先检查本机所有备份，以及实机是原始版还是本次候选。出现第三种内容拒绝覆盖。此时别的节点可能已经更新。检查和实际文件替换仍分开，并没有跨实验的包目录全局锁。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`install.backup`|写入前再验备份|备份不可读或摘要不等于 baseline_sha256 报 backup hash mismatch 等错误。回滚前也做同一检查。|
|`install.current`|检查两次操作之间的并发修改|当前实机文件只能是原始摘要或候选摘要。出现第三种内容报 concurrent source change，拒绝覆盖。|

**本点源码**　`src/domain_agents/kernel/runtime_install.py` 第 47～51 行

```python
elif q['action'] in ('install','rollback'):
 for n,p in paths.items():
  f=q['files'][n]; original=backup/n
  if sha(original)!=f['baseline_sha256']:raise RuntimeError('backup hash mismatch')
  if sha(p) not in (f['baseline_sha256'],f['sha256']):raise RuntimeError('concurrent source change: '+n)
```

### G19　真正落盘的字节还要核一次

**校验与判断**　安装失败，尝试撤销已经或可能写入的节点。

安装用候选字节，撤销用备份原件，两种操作比较各自的预期摘要。前面准备过并不免除此检查。某个文件失败时，本机顺序更早的文件可能已经被替换。备份或候选摘要不对时，即使是撤销请求也不会直接拿未知字节覆盖服务文件。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`install.data`|检查真正要写的字节|安装使用候选，回滚读备份。再次计算摘要，安装须等于 sha256，回滚须等于 baseline_sha256。|

**本点源码**　`src/domain_agents/kernel/runtime_install.py` 第 52～56 行

```python
 for n,p in paths.items():
  f=q['files'][n]
  data=(backup/n).read_bytes() if q['action']=='rollback' else base64.b64decode(f['data'],validate=True)
  if hashlib.sha256(data).hexdigest()!=(f['baseline_sha256'] if q['action']=='rollback' else f['sha256']):
   raise RuntimeError('write content hash mismatch')
```

### G20　临时文件写入、同步及替换

**执行与异常**　安装失败，尝试撤销已经或可能写入的节点。

在目标目录写临时文件，刷新、同步、复制原权限、替换。只保证单文件替换。只读安装、权限变化、写满磁盘、系统杀进程都可能留下部分新文件。强杀未必给异常处理留下执行机会。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`write / fsync / replace`|逐文件替换|同目录写临时文件、刷新并同步到磁盘、复制原权限、替换原文件。权限、容量、文件系统或进程异常可使部分文件已写而本节点未成功。|

**本点源码**　`src/domain_agents/kernel/runtime_install.py` 第 57～59 行

```python
  tmp=p.with_name(p.name+'.msagent-'+q['token']+'.tmp')
  with tmp.open('wb') as stream:stream.write(data);stream.flush();os.fsync(stream.fileno())
  os.chmod(tmp,p.stat().st_mode);os.replace(tmp,p)
```

**本点源码**　`src/domain_agents/kernel/runtime_install.py` 第 227～231 行

```python
        for node, req in jobs:
            receipt['writing_nodes'].append(node['id'])
            atomic_json(path, receipt)  # Persist intent before an unknown transport outcome.
            installed.append((node, req))  # Include unknown transport outcomes in undo.
            observed = call(node, {**req, 'action': 'install'})
```

### G21　清理旧字节码和回读

**执行与异常**　安装失败，尝试撤销已经或可能写入的节点。

删除对应模块缓存，避免同尺寸旧缓存被复用。删除或重读失败也会发生在替换后。返回每个文件摘要、根目录和备份位置。旧服务进程内存中的已导入模块不会因删除缓存自动更新。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`__pycache__`|清理旧字节码|逐个删除对应模块的缓存。删除失败也可能在源码已替换后触发回滚。|

**本点源码**　`src/domain_agents/kernel/runtime_install.py` 第 59～64 行

```python
  os.chmod(tmp,p.stat().st_mode);os.replace(tmp,p)
  # Timestamp-based Python bytecode can otherwise reuse a same-size old file.
  cache=p.parent/'__pycache__'
  for cached in cache.glob(p.stem+'.*.pyc'):cached.unlink()
else:raise RuntimeError('unknown runtime installation action')
print(json.dumps({'root':str(root),'files':{n:sha(p) for n,p in paths.items()},'backup':str(backup)}))
```

### G22　节点读回是否完全等于候选

**校验与判断**　安装失败，尝试撤销已经或可能写入的节点。

逐节点核对返回的目录和完整文件到摘要的映射。缺项、多项、内容变了、路径漂移或响应缺键均可能使整个操作失败。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`observed.root / files`|写后读取实际目录和全部文件摘要|节点返回 root、files、backup。root 必须等于原目录，files 字典必须精确等于全部候选摘要。否则 installed runtime fingerprint mismatch。|

**本点源码**　`src/domain_agents/kernel/runtime_install.py` 第 231～235 行

```python
            observed = call(node, {**req, 'action': 'install'})
            if observed['root'] != req['root'] or observed['files'] != {n:f['sha256'] for n,f in files.items()}:
                raise ContractError('installed runtime fingerprint mismatch')
            receipt['nodes'][node['id']] = observed
            atomic_json(path, receipt)
```

### G23　每台保存回执并最后提交 installed

**执行与异常**　安装失败，尝试撤销已经或可能写入的节点。

每台通过后写一次，全部通过后才把最终状态写成 installed。即使所有源码已经替换，最后一次回执写盘失败仍在异常处理范围内，可触发逆序回滚。与稍后写正式交付回执失败的后果不同。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`nodes / installed`|提交节点和最终状态|每完成一台就保存 nodes[id]，全部成功才改 state=installed 并落盘。此段内的写盘异常也触发回滚。|

**本点源码**　`src/domain_agents/kernel/runtime_install.py` 第 234～250 行

```python
            receipt['nodes'][node['id']] = observed
            atomic_json(path, receipt)
        receipt['state'] = 'installed'
        atomic_json(path, receipt)
    except Exception as exc:
        errors = {}
        for node, req in reversed(installed):
            try:
                restored = call(node, {**req, 'action': 'rollback'})
                if restored['root'] != req['root'] or restored['files'] != {n:f['baseline_sha256'] for n,f in req['files'].items()}:
                    raise ContractError('rollback fingerprint mismatch')
            except Exception as undo:
                errors[node['id']] = str(undo)
        receipt.update(state='rollback_failed' if errors else 'rolled_back', error=str(exc), rollback_errors=errors)
        atomic_json(path, receipt)
        raise ContractError(f'runtime promotion failed; inspect {path}: {exc}; rollback={errors}') from exc
    return receipt
```

### G24　发生普通异常后按相反顺序撤销

**执行与异常**　安装失败，尝试撤销已经或可能写入的节点。

只对已登记到内存清单的节点撤销，包含请求已发但结果未知的节点。逐个读回并对比原始目录与全部原文件摘要。某台失败会记录错误并继续其他节点。撤销时仍要经过解释器、路径、并发改动与备份检查。这里捕获的是 Exception。强杀、断电或未被转换为普通异常的中断可能绕过撤销，按 H01～H05 判断现场。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`rollback`|反向撤销已尝试的节点|按安装尝试的反序执行，包含传输结果未知的节点。逐节点对照原目录和所有原始摘要。若在准备阶段就失败，撤销列表可能为空。|

**本点源码**　`src/domain_agents/kernel/runtime_install.py` 第 238～246 行

```python
    except Exception as exc:
        errors = {}
        for node, req in reversed(installed):
            try:
                restored = call(node, {**req, 'action': 'rollback'})
                if restored['root'] != req['root'] or restored['files'] != {n:f['baseline_sha256'] for n,f in req['files'].items()}:
                    raise ContractError('rollback fingerprint mismatch')
            except Exception as undo:
                errors[node['id']] = str(undo)
```

**本点源码**　`src/domain_agents/kernel/runtime_install.py` 第 47～59 行

```python
elif q['action'] in ('install','rollback'):
 for n,p in paths.items():
  f=q['files'][n]; original=backup/n
  if sha(original)!=f['baseline_sha256']:raise RuntimeError('backup hash mismatch')
  if sha(p) not in (f['baseline_sha256'],f['sha256']):raise RuntimeError('concurrent source change: '+n)
 for n,p in paths.items():
  f=q['files'][n]
  data=(backup/n).read_bytes() if q['action']=='rollback' else base64.b64decode(f['data'],validate=True)
  if hashlib.sha256(data).hexdigest()!=(f['baseline_sha256'] if q['action']=='rollback' else f['sha256']):
   raise RuntimeError('write content hash mismatch')
  tmp=p.with_name(p.name+'.msagent-'+q['token']+'.tmp')
  with tmp.open('wb') as stream:stream.write(data);stream.flush();os.fsync(stream.fileno())
  os.chmod(tmp,p.stat().st_mode);os.replace(tmp,p)
```

### G25　回滚结果是否可信

**校验与判断**　需核实实际文件或进程，无法安全恢复时可阻塞。

全部撤销成功或准备阶段就失败且无须撤销，记录 rolled_back。有任何撤销错误记 rollback_failed，error 保存原始故障，rollback_errors 逐台列出撤销问题。两种都会抛出安装失败。连这个回执也写不进去时，盘上可能仍是旧状态。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`error / rollback_errors`|原始错误与逐节点撤销错误|无撤销错误记 rolled_back，有错误记 rollback_failed。两者仍会抛 runtime promotion failed。若连错误回执也未写成，须按最后落盘状态判断。|

**本点源码**　`src/domain_agents/kernel/runtime_install.py` 第 245～250 行

```python
            except Exception as undo:
                errors[node['id']] = str(undo)
        receipt.update(state='rollback_failed' if errors else 'rolled_back', error=str(exc), rollback_errors=errors)
        atomic_json(path, receipt)
        raise ContractError(f'runtime promotion failed; inspect {path}: {exc}; rollback={errors}') from exc
    return receipt
```

## H　恢复之前的安装，确认交付和退出

H01～H05 是在启动、观察异常或重试时才进入的恢复分支。第一次正常成功直接写 H06 的正式交付回执。H07～H08 解释进程退出状态如何形成，以及为什么退出码和成功标记可以不一致。

|编号|检查或动作|主要影响|
|---|---|---|
|H01|恢复入口先辨认现场状态|需核实实际文件或进程，无法安全恢复时可阻塞|
|H02|恢复是否还能找回同一次交付|需核实实际文件或进程，无法安全恢复时可阻塞|
|H03|已安装记录有无成功调用凭据|需核实实际文件或进程，无法安全恢复时可阻塞|
|H04|已安装恢复时逐机核对并补旧回执|需核实实际文件或进程，无法安全恢复时可阻塞|
|H05|中断在 preparing 能否安全回到原版|需核实实际文件或进程，无法安全恢复时可阻塞|
|H06|安装操作结束后再写正式交付回执|本次交付可能被拒，已经提交的安装不会因此自动撤销|
|H07|退出时的信号、异常和最后轮号|先影响子进程，再由父进程决定重试、拒收或阻塞|
|H08|为什么 observed_returncode 非零却显示成功|按条件跳过、重试、继续或改走其他路径|

### H01　恢复入口先辨认现场状态

**校验与判断**　需核实实际文件或进程，无法安全恢复时可阻塞。

父进程准备重试、子进程进入工作区、父进程观察异常退出都可能调用恢复。无记录或已回滚返回空。回滚失败和未知状态禁止自动恢复。在重试入口可直接要求人工处理，在父进程观察时可变为 invalid_state，在子进程早期可能只有非零退出。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`state`|最近一次安装状态|无文件或 rolled_back 直接返回。rollback_failed 拒绝自动恢复。只接受 installed 或 preparing 继续，其他值报 unknown runtime installation state。|

**本点源码**　`src/tuner/executors/domain.py` 第 955～969 行

```python
    if (supervised and (prior_exit or {}).get("state") != "succeeded"
            and (install_evidence / "workflow/runtime-install.json").is_file()):
        from domain_agents.kernel.context import KernelContext
        from domain_agents.kernel.lifecycle import exclusive_lock
        from domain_agents.kernel.runtime_install import recover_install
        try:
            kernel_context = KernelContext.load(brief_path, Path(deps.run_dir))
            with exclusive_lock(workspace / ".kernel-attempt.lock"):
                recovered = recover_install(kernel_context, attempt_id=previous.get("reap_mark"))
            if recovered is not None:
                return succeeded(metrics={"already_finished": True, "result_path": str(result_path),
                                           "gate": "runtime_install_recovery"})
        except (ValueError, OSError, KeyError) as exc:
            return failed(f"Kernel 安装恢复失败：{exc}", ERROR_CONTRACT,
                          metrics={"human_required": "kernel_install_recovery_pending"})
```

**本点源码**　`src/domain_agents/kernel/lifecycle.py` 第 189～196 行

```python
    with exclusive_lock(context.writable(context.workspace / ".kernel-attempt.lock")):
        from .runtime_install import recover_install
        previous = read_json(path) if path.is_file() else {}
        recovered = recover_install(context, attempt_id=previous.get("attempt_id"))
        if recovered is not None:
            previous.update(state="succeeded", reason=None, message="", exit_code=0)
            atomic_json(path, previous)
            return 0
```

**本点源码**　`src/domain_agents/kernel/lifecycle.py` 第 303～315 行

```python
    if (context.evidence / "workflow/runtime-install.json").is_file():
        try:
            with exclusive_lock(context.writable(context.workspace / ".kernel-attempt.lock")):
                from .runtime_install import recover_install
                recovered = recover_install(context, attempt_id=attempt_id)
                if recovered is not None:
                    report.update(state="succeeded", reason=None, message="", exit_code=0,
                                  attempt_id=recovered["attempt_id"])
                    atomic_json(context.workspace / REPORT_NAME, report)
                    return report
        except (ValueError, OSError, KeyError) as exc:
            report.update(state="failed", reason="invalid_state", message=f"runtime installation recovery: {exc}", exit_code=1)
            return report
```

**本点源码**　`src/domain_agents/kernel/runtime_install.py` 第 258～267 行

```python
    path = context.evidence / 'workflow/runtime-install.json'
    if not path.exists():
        return None
    saved = read_json(path)
    if saved.get('state') == 'rolled_back':
        return None
    if saved.get('state') == 'rollback_failed':
        raise ContractError('runtime rollback failed; automatic checkpoint restore is blocked')
    if saved.get('state') not in {'installed', 'preparing'}:
        raise ContractError('unknown runtime installation state')
```

### H02　恢复是否还能找回同一次交付

**校验与判断**　需核实实际文件或进程，无法安全恢复时可阻塞。

installed 和 preparing 都先读正式结果，再重建候选清单、部署和原始快照。任务书、结果、提案摘要必须一致。即使只想回滚也依赖这些文件，丢失其中之一就可能还没执行撤销便被拦。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`brief_sha256 / result_sha256 / proposal_sha256`|同一冻结交付的三份对象摘要|重读原结果，重建安装清单。三者任一变化、原结果缺失、原文件快照损坏都可阻止恢复。|

**本点源码**　`src/domain_agents/kernel/runtime_install.py` 第 268～274 行

```python
    result = read_json(context.result_path)
    proposal, jobs, files = _jobs(context, result)
    expected = {'brief_sha256': digest(context.brief), 'result_sha256': digest(result),
                'proposal_sha256': digest(proposal)}
    if any(saved.get(k) != v for k, v in expected.items()):
        raise ContractError('runtime installation record differs from frozen delivery')
    call = rpc or (lambda node, req: _rpc(context, node, req))
```

**本点源码**　`src/domain_agents/kernel/runtime_install.py` 第 165～171 行

```python
def _jobs(context, result):
    from .artifacts import relative_path
    proposal = read_json(relative_path(context.workspace, result['proposals'][0]))
    baseline = read_json(context.evidence / 'workflow/runtime-baseline.json')
    if baseline['brief_sha256'] != digest(context.brief):
        raise ContractError('runtime installation baseline differs from this brief')
    files = {}
```

### H03　已安装记录有无成功调用凭据

**校验与判断**　需核实实际文件或进程，无法安全恢复时可阻塞。

优先用安装记录中的 completion。只有该值为 None 才尝试旧 invocation_receipt.json。结果摘要、调用状态、尝试编号必须满足要求。即使文件确实写好了，也可能因为缺少凭据而拒绝接管。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`installed.completion`|已提交调用的成功凭据|缺值时尝试 evidence/invocation_receipt.json。必须为对象，result_sha256 匹配，sdk_status=completed，attempt_id 非空且与给定尝试相同。|

**本点源码**　`src/domain_agents/kernel/runtime_install.py` 第 275～285 行

```python
    if saved['state'] == 'installed':
        completion = saved.get('completion')
        # Old installed records can only be recovered with their existing final receipt.
        final = context.evidence / 'invocation_receipt.json'
        if completion is None and final.is_file():
            completion = read_json(final)
        if (not isinstance(completion, dict) or completion.get('result_sha256') != digest(result)
                or completion.get('sdk_status') != 'completed'
                or not completion.get('attempt_id')
                or attempt_id is not None and completion['attempt_id'] != attempt_id):
            raise ContractError('installed delivery lacks a matching successful invocation')
```

### H04　已安装恢复时逐机核对并补旧回执

**执行与异常**　需核实实际文件或进程，无法安全恢复时可阻塞。

全部节点重新采集根目录和候选摘要。一致才补写 invocation_receipt.json 并返回成功，可避免重跑。此分支补的是旧式调用凭证，不能凭它声称 launcher-delivery.json 已经存在。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`installed.capture`|确认已安装内容仍在|每个节点重新读取安装目录 root 和候选文件摘要，任何不等拒绝恢复。匹配才补写调用回执，可跳过再次调优。|

**本点源码**　`src/domain_agents/kernel/runtime_install.py` 第 278～291 行

```python
        final = context.evidence / 'invocation_receipt.json'
        if completion is None and final.is_file():
            completion = read_json(final)
        if (not isinstance(completion, dict) or completion.get('result_sha256') != digest(result)
                or completion.get('sdk_status') != 'completed'
                or not completion.get('attempt_id')
                or attempt_id is not None and completion['attempt_id'] != attempt_id):
            raise ContractError('installed delivery lacks a matching successful invocation')
        for node, req in jobs:
            observed = call(node, {**req, 'action': 'capture'})
            if observed['root'] != req['root'] or observed['files'] != {n:f['sha256'] for n,f in files.items()}:
                raise ContractError('installed delivery was modified; checkpoint restore is blocked')
        atomic_json(final, completion)
        return completion
```

### H05　中断在 preparing 能否安全回到原版

**校验与判断**　需核实实际文件或进程，无法安全恢复时可阻塞。

writing_nodes 必须是列表，不能有未知节点。逆序遍历所有节点，可能写过的回滚，其他只采集。每台都要证明根目录与原始文件匹配。写回滚状态后仍有错误就抛出，要求先核实环境。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`preparing.writing_nodes`|可能写过文件的节点列表|必须是列表且每一项都是当前任务中的节点。无可靠写入意图就拒绝自动恢复。|
|`preparing.rollback`|恢复到原始状态|逆序处理所有节点。出现在 writing_nodes 的执行回滚，其余只采集现状。所有节点均须回到原目录和原始摘要。失败记录 rollback_failed 并抛异常。|

**本点源码**　`src/domain_agents/kernel/runtime_install.py` 第 292～307 行

```python
    writing = saved.get('writing_nodes')
    if not isinstance(writing, list) or any(n not in {node['id'] for node, _ in jobs} for n in writing):
        raise ContractError('interrupted installation has no reliable write intent')
    errors = {}
    for node, req in reversed(jobs):
        try:
            observed = call(node, {**req, 'action': 'rollback' if node['id'] in writing else 'capture'})
            if observed['root'] != req['root'] or observed['files'] != {n:f['baseline_sha256'] for n,f in req['files'].items()}:
                raise ContractError('interrupted installation baseline mismatch')
        except Exception as exc:
            errors[node['id']] = str(exc)
    saved.update(state='rollback_failed' if errors else 'rolled_back', rollback_errors=errors)
    atomic_json(path, saved)
    if errors:
        raise ContractError(f'interrupted runtime installation rollback failed: {errors}')
    return None
```

### H06　安装操作结束后再写正式交付回执

**执行与异常**　本次交付可能被拒，已经提交的安装不会因此自动撤销。

写 launcher-delivery.json 和安装器写 runtime-install.json 是两次独立操作。正式回执写失败已不在安装回滚范围内。framework_accepted=true 只表示启动器接收，runtime_install 还可能是 not_required，父进程也未必接收。若正式回执写失败，不能假定下一次会重新优化。父进程观察退出时可能据已完成安装补回旧式回执。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`launcher-delivery.json`|正式的启动器交付回执|写入 evidence/workflow/。schema_version=1.0，domain_status 是业务状态，runtime_install 取 installed 或 not_required。此处写失败可能发生在源码已安装之后。|

**本点源码**　`src/domain_agents/kernel/launcher.py` 第 247～266 行

```python
        install_receipt = install_best(context, result_data, completion={
            "attempt_id": _attempt_id(context), "turns_used": total_turns,
            "sdk_status": sdk_status,
            "result_sha256": digest(result_data),
            "independent_review": review_result})
    attempts = _attempt_id(context)
    atomic_json(context.evidence / DELIVERY_RECEIPT, {
        "schema_version": "1.0",
        "brief_sha256": digest(context.brief),
        "result_sha256": digest(result_data),
        "attempt_id": attempts,
        "sdk_status": sdk_status,
        "framework_accepted": True,
        "domain_status": result_data.get("status"),
        "runtime_install": (
            "installed" if isinstance(install_receipt, dict)
            and install_receipt.get("state") == "installed"
            else "not_required"
        ),
    })
```

**本点源码**　`src/domain_agents/kernel/launcher.py` 第 29～35 行

```python
def _attempt_id(context):
    path = context.workspace / REPORT_NAME
    if path.is_file():
        report = read_json(path)
        if report.get("pid") == os.getpid() and report.get("state") == "running":
            return report.get("attempt_id")
    return None
```

### H07　退出时的信号、异常和最后轮号

**执行与异常**　先影响子进程，再由父进程决定重试、拒收或阻塞。

取消、超时、SDK 失败、一般异常、内存不足和进程信号会形成不同的 reason。异常消息截到 4096 字符，信号可覆盖原分类。查询最后一轮失败另存 checkpoint_error。写退出记录失败时，父进程可能只能根据回执或进程状态推断。计算最后轮号时略过不识别的文件名、部分读不出的文件和非 committed 记录，在合格的整数轮号中取最大值。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`last_completed_round / checkpoint_error`|已发布的最后完整轮号及读取错误|只有读取轮号时向外抛出的指定异常才记 checkpoint_error。个别文件不可读可略过，轮号为空不等于检查点损坏。|
|`sdk_status / sdk_code`|调用状态和错误代码|SDK 调用异常按状态分类为 cancelled、timeout、sdk_error。其他异常常记 exception，内存耗尽可记 oom。错误文本最多保存 4096 个字符。|

**本点源码**　`src/domain_agents/kernel/lifecycle.py` 第 88～105 行

```python
def _round(context, report):
    from .state_machine.engine import published_round

    try:
        report["last_completed_round"] = published_round(context.workspace)
    except (OSError, ValueError, KeyError) as exc:
        # State-chain damage must not hide the cause of death.
        report["checkpoint_error"] = str(exc)


def _signal_failure(report, signum):
    try:
        name = signal.Signals(signum).name
    except ValueError:
        name = str(signum)
    reason = "interrupted" if signum == signal.SIGINT else "signal"
    report.update(state="failed", reason=reason, message=f"kernel received {name}",
                  signal=name, exit_code=128 + signum)
```

**本点源码**　`src/domain_agents/kernel/lifecycle.py` 第 114～132 行

```python
def _exception_failure(report, exc):
    if isinstance(exc, _Stopped):
        _signal_failure(report, exc.signum)
        return
    if isinstance(exc, KeyboardInterrupt):
        _signal_failure(report, signal.SIGINT)
        return
    message = f"{type(exc).__name__}: {exc}"
    reason = "exception"
    if isinstance(exc, asyncio.CancelledError):
        reason = "cancelled"
    elif isinstance(exc, SDKInvocationError):
        reason = {"cancelled": "cancelled", "timed_out": "timeout"}.get(exc.status, "sdk_error")
        report["sdk_status"] = exc.status
        report["sdk_code"] = exc.error.get("code")
    if (isinstance(exc, MemoryError) or isinstance(exc, OSError) and exc.errno == errno.ENOMEM
            or _OOM_ERROR.search(message)):
        reason = "oom"
    report.update(state="failed", reason=reason, message=message[:4096], exit_code=1)
```

**本点源码**　`src/domain_agents/kernel/lifecycle.py` 第 216～232 行

```python
        with _stop_signals() as received:
            try:
                atomic_json(path, report)
                invoke(resume)
                report.update(state="succeeded", exit_code=0)
            except (Exception, KeyboardInterrupt, asyncio.CancelledError, _Stopped) as exc:
                _exception_failure(report, exc)
            if received:
                _signal_failure(report, received[0])
            if report["state"] == "failed" and _delivery_committed(context, report["attempt_id"]):
                report.update(state="succeeded", reason=None, message="", signal=None,
                              observed_returncode=report["exit_code"], exit_code=0)
            _round(context, report)
            atomic_json(path, report)
        if report["state"] == "failed":
            print(f"kernel-agent-entry: {report['message']}", file=sys.stderr)
        return report["exit_code"]
```

**本点源码**　`src/domain_agents/kernel/state_machine/engine.py` 第 51～68 行

```python
    states = Path(workspace) / "states"
    best: int | None = None
    if not states.is_dir():
        return None
    for path in states.glob("*.json"):
        parsed = parse_filename(path.name)
        if parsed is None:
            continue
        try:
            meta = _json.loads(path.read_text(encoding="utf-8")).get("meta", {})
        except (OSError, ValueError):
            continue
        if not isinstance(meta, dict) or meta.get("status") != "committed":
            continue
        round_no = meta.get("round") if parsed[0] in (*TERMINAL, "setup") else parsed[1]
        if isinstance(round_no, int) and not isinstance(round_no, bool):
            best = round_no if best is None else max(best, round_no)
    return best
```

### H08　为什么 observed_returncode 非零却显示成功

**校验与判断**　按条件跳过、重试、继续或改走其他路径。

有可读结果和本次尝试 ID，正式回执要求接收标记、SDK 成功、尝试 ID、任务书及结果摘要都匹配。读不到正式回执才有旧式兼容机会。旧回执至少绑定尝试和结果摘要。只含提交状态的草稿回执不够。已交付证据可以把失败改判成功，保留原退出码。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`已交付判断`|异常退出时是否承认已交付|先要求 attempt_id 存在且结果可读。正式回执须 framework_accepted=true、sdk_status=completed、attempt_id 相同，brief_sha256 和 result_sha256 分别匹配。旧回执兼容分支至少绑定尝试 ID 和结果摘要。|
|`observed_returncode`|实际观察到的退出码|有匹配的已提交交付可将失败归为成功，保留原返回码。单看退出码无法证明是否安装。|

**本点源码**　`src/domain_agents/kernel/lifecycle.py` 第 225～229 行

```python
            if report["state"] == "failed" and _delivery_committed(context, report["attempt_id"]):
                report.update(state="succeeded", reason=None, message="", signal=None,
                              observed_returncode=report["exit_code"], exit_code=0)
            _round(context, report)
            atomic_json(path, report)
```

**本点源码**　`src/domain_agents/kernel/lifecycle.py` 第 247～276 行

```python
def _delivery_committed(context, attempt_id):
    """Only explicit launcher success or a legacy digest-bound receipt wins."""
    if not attempt_id:
        return False
    try:
        result = read_json(context.result_path)
    except ContractError:
        return False
    try:
        receipt = read_json(context.evidence / DELIVERY_RECEIPT)
    except ContractError:
        receipt = None
    if isinstance(receipt, dict):
        return (
            receipt.get("framework_accepted") is True
            and receipt.get("sdk_status") == "completed"
            and receipt.get("attempt_id") == attempt_id
            and receipt.get("brief_sha256") == digest(context.brief)
            and receipt.get("result_sha256") == digest(result)
        )
    try:
        legacy = read_json(context.evidence / "invocation_receipt.json")
    except ContractError:
        return False
    if "result_sha256" in legacy:
        # 旧式回执：attempt_id 与逐字节结果哈希双重绑定。
        return (legacy.get("attempt_id") == attempt_id
                and legacy["result_sha256"] == digest(result))
    # 状态机 deliver 回执只是提交事实，不证明 launcher review/install 已成功。
    return False
```

## I　父进程轮询、清理、判定死因并复验安装

I01～I05 与子进程可能重叠。后续先判受监管进程是否成功退出，再确认服务清理、读取交付，最后重查安装。这里会接触安装后的文件，普通拒收不会调用 G24 的安装事务回滚。

|编号|检查或动作|主要影响|
|---|---|---|
|I01|确定该等哪个进程、哪个结果|本次交付可能被拒，已经提交的安装不会因此自动撤销|
|I02|旧期限字段、活进程和超时的区别|暂不推进，持续等待可能停滞或耗尽调度次数|
|I03|运行中的 token 计量与要求停止|按条件跳过、重试、继续或改走其他路径|
|I04|后置验证开启时先确认清理|命中特定条件时可一次中断整次运行|
|I05|先刷新进度，再决定怎么读退出和结果|本次交付可能被拒，已经提交的安装不会因此自动撤销|
|I06|退出报告是否属于这个子进程|本次交付可能被拒，已经提交的安装不会因此自动撤销|
|I07|退出报告缺失、还是 running、与实际进程不符|本次交付可能被拒，已经提交的安装不会因此自动撤销|
|I08|哪类 Kernel 死因可直接停整次|命中特定条件时可一次中断整次运行|
|I09|网关临时错误与人工停止的豁免|按条件跳过、重试、继续或改走其他路径|
|I10|父进程再次清理，失败可覆盖原本的重试决定|命中特定条件时可一次中断整次运行|
|I11|进程死了但没有正式结果|本次交付可能被拒，已经提交的安装不会因此自动撤销|
|I12|读文件、解析 JSON、顶层对象|本次交付可能被拒，已经提交的安装不会因此自动撤销|
|I13|父进程重做通用验收|本次交付可能被拒，已经提交的安装不会因此自动撤销|
|I14|选择安装复验器和需要复验的文件|本次交付可能被拒，已经提交的安装不会因此自动撤销|
|I15|安装回执与三份摘要|本次交付可能被拒，已经提交的安装不会因此自动撤销|
|I16|安装回执的目标覆盖范围|本次交付可能被拒，已经提交的安装不会因此自动撤销|
|I17|目标机器现在的目录和文件还一致吗|本次交付可能被拒，已经提交的安装不会因此自动撤销|

### I01　确定该等哪个进程、哪个结果

**校验与判断**　本次交付可能被拒，已经提交的安装不会因此自动撤销。

父进程在子进程运行时已开始轮询，并非等到安装后才介入。缺角色、周期或轮号转换失败、找不到正式任务书、启动记录或整数 PID 都可能使本次收集失败。注意空结果路径先被转成 Path，空串可能成为当前目录的点号，后面的空文本判断不可靠，最终常表现为没有普通结果文件。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`slot / macro_cycle / round_no`|确定要轮询哪个域目录|slot 缺失、宏周期或轮次无法解析、目录对应的 brief 缺失、不可读或非对象均使本次收集失败。|
|`pid / result_path`|监控进程和预期结果文件|找不到 spawn.json、pid 不是整数、没有有效结果位置都无法完成验收。活进程返回 still_running 时不能提前把结果缺失判为失败。|

**本点源码**　`src/tuner/phases/handlers.py` 第 567～588 行

```python
    if state == dm.DOMAIN_COLLECT:
        attempt = int(inputs.get("spawn_attempts") or 1)
        # 收账毕的迁移在判定层；still_running＝有界轮询到点交还、下 tick 再
        # 派一次（done_with 只认成功行——still_running 也是成功行，故须以
        # collect_outcome 区分「收完了」与「还在跑」）
        if (
            context.done_with("domain.collect", {"spawn_attempt": attempt})
            and inputs.get("collect_outcome") != "still_running"
        ):
            return []
        return [
            context.task(
                "domain.collect",
                {
                    "slot": inputs.get("slot"),
                    "macro_cycle": int(inputs.get("macro_cycle") or 0),
                    "round_no": int(inputs.get("slot_invocation_no") or context.round_no),
                    "spawn_attempt": attempt,
                },
                side_effects=["domain_lease"],
            )
        ]
```

**本点源码**　`src/tuner/executors/domain.py` 第 1664～1716 行

```python
    params: dict[str, Any] = context.task.params
    slot = str(params.get("slot") or "")
    macro_cycle = int(params.get("macro_cycle", 0))
    round_no = int(params.get("round_no", 0))
    max_wait_s = float(params.get("max_wait_s", DEFAULT_COLLECT_MAX_WAIT_S))

    if not slot:
        return failed(
            "缺少 slot——收账要知道收到哪个域轮；派发参数带上 slot 后重派",
            ERROR_CONTRACT,
        )
    workspace = (
        kernel_round_dir(Path(deps.run_dir), macro_cycle, round_no)
        if slot == pm.KERNEL_SLOT_KEY
        else domain_round_dir(Path(deps.run_dir), slot, macro_cycle, round_no)
    )

    brief_path = workspace / BRIEF_FILE_NAME
    try:
        brief = json.loads(brief_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return failed(
            f"handoff_brief.json 读不出（{type(exc).__name__}: {exc}）——"
            "收账以盘上 brief 为对账基准，没有它验不了账；"
            "先跑 spawn 铺盘，再重派 collect",
            ERROR_CONTRACT,
        )
    if not isinstance(brief, dict):
        return failed(
            "handoff_brief.json 不是 JSON 对象——对账基准坏；"
            "核对盘上 spawn 产物后重派",
            ERROR_CONTRACT,
        )

    record = read_spawn_record(workspace)
    if record is None:
        return failed(
            f"spawn.json 记账缺失/坏（{workspace / SPAWN_FILE_NAME}）——"
            "没有 pid 与租约就无从判活与收队；先跑 spawn 铺盘，再重派 collect",
            ERROR_CONTRACT,
        )
    pid = record.get("pid")
    if not isinstance(pid, int):
        return failed(
            "spawn.json 缺 pid——记账不完整；核对 spawn.json 记账后重派",
            ERROR_CONTRACT,
        )
    result_path = Path(str(record.get("result_path") or ""))
    if not str(result_path):
        return failed(
            "spawn.json 缺 result_path——回账落点不明；核对记账后重派",
            ERROR_CONTRACT,
        )
```

### I02　旧期限字段、活进程和超时的区别

**校验与判断**　暂不推进，持续等待可能停滞或耗尽调度次数。

旧 deadline_epoch 仍检查类型和正值，不能传布尔值。当前常用路径写 null。单次轮询默认 60 秒，用尽可返回 still_running。结果已存在、预算时间已到都不等于进程已退出。deadline_epoch 与预算控制中的截止时间是两回事。确认进程已退后还会尝试结清最后的 token 计量。此处结算抛异常会被忽略，可能影响账面准确性。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`deadline_epoch`|旧租期字段|接受 null 或正数秒，不接受布尔值。max_wait_s 控制单次轮询等待，耗尽等待可转入下次轮询。|

**本点源码**　`src/tuner/executors/domain.py` 第 122 行

```python
DEFAULT_COLLECT_MAX_WAIT_S = 60.0
```

**本点源码**　`src/tuner/executors/domain.py` 第 1717～1742 行

```python
    raw_deadline = record.get("deadline_epoch")
    if raw_deadline is None:
        # 不设租约上限（``lease_window_s=None`` 的记账形态）：deadline_epoch
        # 键在但值为 null。不做「缺口/坏值」报错——没有租约就没有到期判定，
        # 收队只看进程是否还活着。老记账里显式坏值仍按坏记账拒。
        deadline_epoch: float | None = None
    elif (
        isinstance(raw_deadline, bool)
        or not isinstance(raw_deadline, (int, float))
        or float(raw_deadline) <= 0.0
    ):
        # 旧记账仍校验形状，但不能驱动执行时限或终止动作。
        return failed(
            "spawn.json 坏 deadline_epoch（应为正 epoch 秒或 null＝不设租约）"
            "——核对/修好旧记账后重派",
            ERROR_CONTRACT,
        )
    else:
        deadline_epoch = float(raw_deadline)
    supervised = slot == pm.KERNEL_SLOT_KEY and record.get("kernel_exit_protocol") == 1
    verification = record.get("post_run_verification") or {}
    verify = bool(verification.get("enabled"))
    extra = getattr(context, "extra", {})

    # 有界轮询只观察进程退出；写出结果或预算到期均不结束活角色。
    deadline_wait = time.monotonic() + max(0.0, max_wait_s)
```

**本点源码**　`src/tuner/executors/domain.py` 第 1776～1788 行

```python
        if time.monotonic() >= deadline_wait:
            break
        time.sleep(min(POLL_INTERVAL_S, max(0.1, deadline_wait - time.monotonic())))

    # ── 终态三分
    alive = _pid_alive(pid)
    if not alive:
        # 进程已死：最后一条在飞消息不会再有后续 chunk——终态收口落账
        # （幂等；失败不拦收账主路径）。
        try:
            token_meter.finalize(deps.run_dir)
        except Exception:  # noqa: BLE001
            pass
```

**本点源码**　`src/tuner/executors/domain.py` 第 1977～1992 行

```python
    # 最新进度面。
    refresh(deps.run_dir, slot)
    return succeeded(
        metrics={
            "still_running": True,
            "pid": pid,
            "result_path": str(result_path),
            "lease_remaining_s": (
                max(0.0, deadline_epoch - time.time())
                if deadline_epoch is not None
                else None
            ),
            "budget_exceeded": time.time() >= (budget_control.get("deadline_epoch") or float("inf")) if budget_control else False,
            "budget_observation_only": True,
        }
    )
```

### I03　运行中的 token 计量与要求停止

**执行与异常**　按条件跳过、重试、继续或改走其他路径。

已计费值或可信下界达到有效上限可发停止标记。计量不可用、缺必要数据时不触发停止。先写本次标记，再在轮询中检查宽限 60 秒后是否仍在，必要时请求强停。计量、标记、收尾失败在轮询中可能被忽略。宽限变量随单次轮询初始化，不应承诺超限后恰好 60 秒一定终止。

**本点源码**　`src/tuner/token_stop.py` 第 44 行

```python
TOKEN_STOP_GRACE_S = 60.0
```

**本点源码**　`src/tuner/token_stop.py` 第 50～58 行

```python
        data = json.loads((Path(run_dir) / "state" / "token-usage.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    if data.get("meter_error"):
        return None  # 计量失明:不点火(宁可不杀,不可错杀)
    face = data.get("budget")
    return face if isinstance(face, dict) else None
```

**本点源码**　`src/tuner/token_stop.py` 第 75～89 行

```python
    face = budget_face(run_dir)
    if not face:
        return False
    effective = face.get("effective_tokens")
    spent = face.get("spent_tokens")
    if effective is None or spent is None:
        return False
    if spent >= effective:
        return {"exhausted": True, "spent_tokens": spent,
                 "effective_tokens": effective, "signal": "metered"}
    lower_bound = face.get("lower_bound_spent_tokens")
    if lower_bound is not None and lower_bound >= effective:
        return {"exhausted": True, "spent_tokens": lower_bound,
                 "effective_tokens": effective, "signal": "lower_bound"}
    return False
```

**本点源码**　`src/tuner/executors/domain.py` 第 1753～1788 行

```python
    grace_deadline: float | None = None
    while True:
        alive = _pid_alive(pid)
        if not alive:
            break
        try:
            token_meter.refresh(deps.run_dir)
        except Exception:  # noqa: BLE001 —— 观察面绝不拦收账主路径
            pass
        try:
            if grace_deadline is None:
                verdict = token_stop.should_stop(deps.run_dir)
                if verdict:
                    mark = token_stop.mark_stop(
                        deps.run_dir, workspace, str(record.get("reap_mark") or ""), slot,
                        verdict=verdict)
                    if mark is not None:
                        grace_deadline = time.monotonic() + token_stop.TOKEN_STOP_GRACE_S
            elif time.monotonic() >= grace_deadline and _pid_alive(pid):
                from tuner.kernel_stop import stop_domain_attempts
                stop_domain_attempts(deps.run_dir, source=token_stop.STOP_SOURCE)
        except Exception:  # noqa: BLE001 —— 停牌面绝不拦轮询主路径
            pass
        if time.monotonic() >= deadline_wait:
            break
        time.sleep(min(POLL_INTERVAL_S, max(0.1, deadline_wait - time.monotonic())))

    # ── 终态三分
    alive = _pid_alive(pid)
    if not alive:
        # 进程已死：最后一条在飞消息不会再有后续 chunk——终态收口落账
        # （幂等；失败不拦收账主路径）。
        try:
            token_meter.finalize(deps.run_dir)
        except Exception:  # noqa: BLE001
            pass
```

### I04　后置验证开启时先确认清理

**校验与判断**　命中特定条件时可一次中断整次运行。

即将走后置验证时，先清理模型服务。明确失败写 post_run_cleanup_pending。服务清理返回成功但仍有同标记活进程时，先返回 cleaning_up 等下一轮。尚未到父进程正式验收结果的步骤。

**本点源码**　`src/tuner/executors/domain.py` 第 1789～1802 行

```python
    if verify and not alive:
        cleanup_error = _cleanup_model_services(brief, deps.run_dir)
        if cleanup_error is not None:
            cleanup_error.metrics["human_required"] = "post_run_cleanup_pending"
            return cleanup_error
        mark = str(record.get("reap_mark") or "")
        reap_by_mark(mark)
        if any((_proc_environ(child) or {}).get(ENV_REAP_MARK) == mark and _pid_alive(child)
               for child in _reap_candidate_pids()):
            return succeeded(metrics={"still_running": True, "pid": pid, "cleaning_up": True})
        result = _collect_terminal(deps, params, workspace, brief_path, brief, record,
                                   pid, result_path, deadline_epoch, supervised, False,
                                   cleaned=True)
        metrics = result.metrics
```

**本点源码**　`src/tuner/phases/domain_machine.py` 第 842～845 行

```python
    if not _task_succeeded(row):
        metrics = _metrics_of(row)
        if metrics.get("human_required") == "post_run_cleanup_pending":
            return None
```

### I05　先刷新进度，再决定怎么读退出和结果

**校验与判断**　本次交付可能被拒，已经提交的安装不会因此自动撤销。

有业务配额即刷新，进程还活着也可能执行。配额不符直接失败，部分重算错误先写 verification_error。第二版还会再读取 Kernel 状态补充开始的尝试、活跃尝试及交互数，另有异常可能在这个额外步骤才暴露。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`用量刷新`|进度记录|有 round_budget 时比对冻结 grant。适配器重算失败可被内部捕获，写 verification_error 和待核验状态。只有继续向外抛出的异常才在此变成 validation_errors。|

**本点源码**　`src/tuner/executors/domain.py` 第 1835～1846 行

```python
    if brief.get("process", {}).get("round_budget"):
        from tuner.round_budget import refresh_usage
        try:
            refresh_usage(deps.run_dir, brief, terminal_reason=(
                "execution_failed" if not alive and not result_path.is_file() else None))
        except (ValueError, OSError, KeyError) as exc:
            return failed(f"轮次进度核验失败：{exc}——核对冻结配额与检查点后重提", ERROR_CONTRACT,
                          metrics={"validation_errors": [str(exc)]})
    # A kernel can write its proposal before SDK finalization or host review fails.
    # Wait for the entry's terminal outcome before accepting that file.
    if supervised and not alive:
        report = _kernel_exit(record, brief_path, deps)
```

**本点源码**　`src/tuner/round_budget.py` 第 141～175 行

```python
    plan = read_plan(run_dir)
    if plan is None:
        return None
    slot = brief["domain"]
    if plan.get("version") == 2 and not plan["allocations"][slot]["validator"]:
        record_usage(run_dir, slot, {"completed_rounds": None, "verified": False})
        return None
    if brief["process"].get("round_budget") != grant(run_dir, slot):
        raise ValueError("progress brief differs from frozen allocation")
    module, name = plan["allocations"][slot]["validator"].split(":")
    try:
        value = validate_usage(getattr(importlib.import_module(module), name)(brief, Path(run_dir), None))
        expected = grant(run_dir, slot)
        if (value["allocation_id"], value["assigned_rounds"]) != (expected["allocation_id"], expected["assigned_rounds"]):
            raise ValueError("progress adapter returned a different allocation")
    except (ValueError, OSError, KeyError) as exc:
        # Never turn unverifiable state into a claimed completed round.
        value = {"completed_rounds": None if plan.get("version") == 2 else 0, "quota_status": "unfulfilled" if terminal_reason else "pending",
                 "shortfall_reason": terminal_reason, "verification_error": str(exc)}
    else:
        if value["quota_status"] != "fulfilled":
            value = {**value, "quota_status": ("finished" if plan.get("version") == 2 else "unfulfilled") if terminal_reason else "running",
                     "shortfall_reason": terminal_reason}
    if plan.get("version") == 2:
        value.update(verified="verification_error" not in value)
        if slot == "kernel" and value["verified"]:
            from domain_agents.kernel.context import KernelContext
            from domain_agents.kernel.round_budget import state
            progress = state(KernelContext.from_brief(brief, Path(run_dir)))
            value.update({k: progress[k] for k in ("active_attempt", "attempts_started", "turns_used")})
        from tuner.budget import record
        record(run_dir, slot, value, ended=terminal_reason is not None, reason=terminal_reason)
    else:
        record_usage(run_dir, slot, value)
    return value
```

### I06　退出报告是否属于这个子进程

**校验与判断**　本次交付可能被拒，已经提交的安装不会因此自动撤销。

受监管入口只在进程已退出时观察退出。重载任务书失败可得 invalid_brief。退出报告版本、PID、任务和运行编号、尝试编号必须匹配。正常匹配的成功记录可直接使用。这条 Tuner 调用只传 PID 和尝试号，没有总能拿到系统返回码和 OOM 证据。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`kernel_exit.json`|将退出报告绑定到本次进程|version=1、pid、brief_id、run_id 以及已给出的 attempt_id 均须匹配。成功报告还要考虑实际返回码和 OOM。匹配失败会尝试恢复安装或检查有效回执，再判 process_lost、process_exit、信号等。|
|`state / reason`|Kernel 退出分类|state=failed 时，invalid_brief 表示任务书不可加载，invalid_state 表示恢复状态非法。检查点读取错误见 checkpoint_error。此类可一次停机。|

**本点源码**　`src/tuner/executors/domain.py` 第 1384～1388 行

```python
def _kernel_exit(record, brief_path, deps):
    from domain_agents.kernel.lifecycle import observe_exit

    return observe_exit(brief_path, Path(deps.run_dir), pid=record["pid"],
                        attempt_id=record["reap_mark"])
```

**本点源码**　`src/tuner/executors/domain.py` 第 1843～1852 行

```python
    # A kernel can write its proposal before SDK finalization or host review fails.
    # Wait for the entry's terminal outcome before accepting that file.
    if supervised and not alive:
        report = _kernel_exit(record, brief_path, deps)
        # 人工来源以盘上已写的报告为准（_stop_attempt 落盘的 stop_source；
        # fresh 的 observe_exit 观察不含它）——human_required 判据与 metrics
        # 用同一份，豁免面不分叉
        stopped_by = stopped_by_human_source(workspace, record)
        if stopped_by and not report.get("stop_source"):
            report["stop_source"] = stopped_by
```

**本点源码**　`src/domain_agents/kernel/lifecycle.py` 第 287～302 行

```python
    try:
        context = KernelContext.load(brief_path, run_root)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        report = _report({}, pid, attempt_id)
        report.update(state="failed", reason="invalid_brief", message=str(exc), exit_code=returncode)
        return report
    report = _report(context.brief, pid, attempt_id)
    try:
        saved = read_json(context.writable(context.workspace / REPORT_NAME))
    except ContractError:
        saved = {}
    matched = (saved.get("version") == 1 and saved.get("pid") == pid
            and saved.get("brief_id") == report["brief_id"] and saved.get("run_id") == report["run_id"]
            and (attempt_id is None or saved.get("attempt_id") == attempt_id))
    if matched and saved.get("state") == "succeeded" and returncode in {None, 0} and not oom_killed:
        return saved
```

### I07　退出报告缺失、还是 running、与实际进程不符

**执行与异常**　本次交付可能被拒，已经提交的安装不会因此自动撤销。

优先尝试恢复已有安装，再看是否存在匹配的已提交回执。都不行时读取原失败或尝试获取退出码，区分 process_lost、非零退出、信号和有独立证据的 OOM。即使结果文件存在，明确失败的退出也能挡住正常结果读取。确认失败时，如有预算控制，还会先记录结束及 execution_failed，再读取 stderr 分类。记账或日志访问异常会影响后续处理。

**本点源码**　`src/domain_agents/kernel/lifecycle.py` 第 303～335 行

```python
    if (context.evidence / "workflow/runtime-install.json").is_file():
        try:
            with exclusive_lock(context.writable(context.workspace / ".kernel-attempt.lock")):
                from .runtime_install import recover_install
                recovered = recover_install(context, attempt_id=attempt_id)
                if recovered is not None:
                    report.update(state="succeeded", reason=None, message="", exit_code=0,
                                  attempt_id=recovered["attempt_id"])
                    atomic_json(context.workspace / REPORT_NAME, report)
                    return report
        except (ValueError, OSError, KeyError) as exc:
            report.update(state="failed", reason="invalid_state", message=f"runtime installation recovery: {exc}", exit_code=1)
            return report
    if matched:
        report["attempt_id"] = saved.get("attempt_id")
        _round(context, report)
        if _delivery_committed(context, report["attempt_id"]):
            report.update(state="succeeded", reason=None, message="", exit_code=0,
                          observed_returncode=returncode)
            return report
        if saved.get("state") == "failed":
            return saved
    if returncode is None:
        returncode = _zombie_returncode(pid)
    report.update(state="failed", reason="process_lost",
                  message="kernel exited without recording its terminal status", exit_code=returncode)
    if returncode is not None and returncode < 0:
        _signal_failure(report, -returncode)
    elif returncode:
        report.update(reason="process_exit", message=f"kernel exited with code {returncode}")
    if oom_killed:
        report.update(reason="oom", message="kernel process was killed by the OOM killer")
    return report
```

**本点源码**　`src/tuner/executors/domain.py` 第 1853～1865 行

```python
        if report["state"] == "failed":
            if brief.get("process", {}).get("budget_control"):
                from tuner.budget import record as record_budget
                record_budget(deps.run_dir, slot, ended=True, reason="execution_failed")
            stderr_tail = _tail(Path(str(record["stderr_log"])))
            error_class = _classify_exit_without_result(stderr_tail)
            spawn_attempt = int(params.get("spawn_attempt") or 1)
            human_required = kernel_human_required(
                report,
                workspace=workspace,
                spawn_attempt=spawn_attempt,
                error_class=error_class,
            )
```

**本点源码**　`src/tuner/executors/domain.py` 第 1897～1911 行

```python
            return failed(
                kernel_failure_text(
                    report,
                    workspace=workspace,
                    spawn_attempt=spawn_attempt,
                    stderr_log=str(record["stderr_log"]),
                ),
                error_class,
                metrics={"kernel_exit": report, "exit_without_result": not result_path.is_file(),
                         "pid": pid, "reaped_pids": [] if cleanup_pending else reap_by_mark(str(record["reap_mark"])),
                         "stdout_tail": _tail(Path(str(record["stdout_log"]))), "stderr_tail": stderr_tail,
                         **({"service_cleanup": cleanup_receipt} if cleanup_receipt is not None else {}),
                         **({"stopped_by_human": stopped_by} if stopped_by else {}),
                         **({"human_required": human_required} if human_required else {})},
            )
```

### I08　哪类 Kernel 死因可直接停整次

**校验与判断**　命中特定条件时可一次中断整次运行。

先排除临时网关错误和带停止来源的退出。正在处理其他失败退出时，invalid_brief、invalid_state 或非空 checkpoint_error 可第一次阻塞。其他失败从归档比较 reason、message、exit_code、signal，四项都一致也能阻塞。消息不同或读不到上次归档可能不会命中。此判据不适用于所有普通的字段拒收。还可以在事件 kernel_attempt_interrupted 查当次停止原因和人工标记，kernel_attempt_resumed 只代表重新拉起。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`message / exit_code / signal`|判别同因重试|与上一次退出的 reason、message、exit_code、signal 逐键比对。全部相同才按此规则停。瞬态网关故障或 stop_source 非空时豁免。|

**本点源码**　`src/tuner/executors/domain.py` 第 1409～1429 行

```python
_KERNEL_UNFIXABLE_REASONS = {
    "invalid_brief": "冻结委任状本身不可用——重试同一份必同死",
    "invalid_state": "恢复前的状态门拒收——重试换不出别的结果，要人裁工作区现状",
}


def _kernel_exit_archive(workspace: Path, spawn_attempt: int) -> dict[str, Any]:
    """出：上一尝试号的归档死因（spawn 重试路径所落）；无/坏＝空字典。"""
    if spawn_attempt <= 1:
        return {}
    path = workspace / f"kernel-exit-attempt-{spawn_attempt - 1}.json"
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return saved if isinstance(saved, dict) else {}


def _same_kernel_death(left: dict[str, Any], right: dict[str, Any]) -> bool:
    keys = ("reason", "message", "exit_code", "signal")
    return bool(left) and all(left.get(k) == right.get(k) for k in keys)
```

**本点源码**　`src/tuner/executors/domain.py` 第 1461～1473 行

```python
    if error_class == ERROR_GATEWAY_TRANSIENT:
        return ""
    if report.get("stop_source"):
        return ""
    unfixable = _KERNEL_UNFIXABLE_REASONS.get(str(report.get("reason") or ""))
    if unfixable:
        return unfixable
    checkpoint_error = report.get("checkpoint_error")
    if checkpoint_error:
        return f"检查点读不出（{checkpoint_error}）——续跑的依据已坏"
    if _same_kernel_death(_kernel_exit_archive(workspace, spawn_attempt), report):
        return "续跑后死因与上一尝试逐键一致——换不出路"
    return ""
```

**本点源码**　`src/tuner/coordinator.py` 第 1549～1559 行

```python
    def _apply_task_failure(self, outcome, kind, error, metrics) -> bool:
        human_required = str((metrics or {}).get("human_required") or "")
        repeated = self._repeated_failures(outcome.phase, outcome.round_no, kind)
        if not human_required and repeated < MAX_KIND_FAILURES:
            return False
        reason = f"一败即停（判据：{human_required}）" if human_required else f"已失败 {repeated} 次（L4 熔断账）"
        outcome.stop_reason = "blocked"
        outcome.detail = (f"{kind} 在 {outcome.phase} 第 {outcome.round_no} 轮{reason}：\n{error}\n"
                          "排除原因后 resume --unblock 续跑，失败计数自解除时刻重起")
        self._record_stop("blocked", outcome.detail)
        return True
```

**本点源码**　`src/tuner/coordinator.py` 第 1661～1688 行

```python
        metrics = result.metrics or {}
        exit_report = metrics.get("kernel_exit")
        if isinstance(exit_report, dict) and not result.ok:
            self.store.append_event(
                "kernel_attempt_interrupted",
                {
                    "spawn_attempt": metrics.get("spawn_attempt")
                    or (task.params or {}).get("spawn_attempt"),
                    "reason": exit_report.get("reason"),
                    "state": exit_report.get("state"),
                    "last_completed_round": exit_report.get("last_completed_round"),
                    "human_required": metrics.get("human_required") or None,
                    "error_class": result.error_class,
                },
                phase=task.phase,
                round_no=task.round_no,
            )
        elif metrics.get("kernel_resumed") and result.ok:
            self.store.append_event(
                "kernel_attempt_resumed",
                {
                    "spawn_attempt": metrics.get("spawn_attempt"),
                    "resumed_from_round": metrics.get("resumed_from_round"),
                    "pid": metrics.get("pid"),
                },
                phase=task.phase,
                round_no=task.round_no,
            )
```

### I09　网关临时错误与人工停止的豁免

**校验与判断**　按条件跳过、重试、继续或改走其他路径。

先查 stderr 尾部的固定字样或退出报告的停止来源。此处对 stop_source 只判断值是否为真，未限定必须是某一个人工停止字符串。命中会略过上一条人工判定，后续清理错误仍能阻塞。只做文本匹配，可能误判或漏判。网关连续失败会按 60、120、240、480 秒等待。等待不增加可用调优机会，也不保证不会先停滞。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`stderr_tail / stop_source`|网关瞬态识别与外部停机来源|尾日志不区分大小写匹配 401、429、503、invalid token、rate limit、rate_limit、overloaded、service unavailable、temporarily unavailable。匹配或 stop_source 非空时，不按这条规则要求人工处理。另有清理失败时仍可能即停。|

**本点源码**　`src/tuner/executors/domain.py` 第 1347～1357 行

```python
_GATEWAY_TRANSIENT_SIGNATURES = (
    "401",
    "429",
    "503",
    "invalid token",
    "rate limit",
    "rate_limit",
    "overloaded",
    "service unavailable",
    "temporarily unavailable",
)
```

**本点源码**　`src/tuner/executors/domain.py` 第 1366～1369 行

```python
    lowered = stderr_tail.lower()
    if any(signature in lowered for signature in _GATEWAY_TRANSIENT_SIGNATURES):
        return ERROR_GATEWAY_TRANSIENT
    return ERROR_SCRIPT
```

**本点源码**　`src/tuner/executors/domain.py` 第 1461～1467 行

```python
    if error_class == ERROR_GATEWAY_TRANSIENT:
        return ""
    if report.get("stop_source"):
        return ""
    unfixable = _KERNEL_UNFIXABLE_REASONS.get(str(report.get("reason") or ""))
    if unfixable:
        return unfixable
```

**本点源码**　`src/tuner/phases/handlers.py` 第 177～204 行

```python
        rows = [
            row
            for row in self.store.tasks_by_state("failed")
            if row.get("phase") == self.phase
            and int(row.get("round_no") or 0) == self.round_no
            and row.get("kind") == kind
        ]
        if not rows:
            return 0.0
        rows.sort(key=lambda r: str(r.get("finished_at") or r.get("created_at") or ""))
        streak = 0
        for row in reversed(rows):
            if row.get("error_class") != ERROR_GATEWAY_TRANSIENT:
                break
            streak += 1
        if streak == 0:
            return 0.0
        last_finished = rows[-1].get("finished_at") or rows[-1].get("created_at")
        if not last_finished:
            return 0.0
        try:
            finished_at = datetime.fromisoformat(str(last_finished))
        except ValueError:
            return 0.0
        schedule_s = (60.0, 120.0, 240.0, 480.0)
        delay_s = schedule_s[min(streak - 1, len(schedule_s) - 1)]
        elapsed_s = (datetime.now(timezone.utc) - finished_at).total_seconds()
        return max(0.0, delay_s - elapsed_s)
```

**本点源码**　`src/tuner/phases/handlers.py` 第 614～616 行

```python
    backoff_s = context.gateway_backoff_remaining_s("domain.collect")
    if backoff_s > 0:
        return []
```

**本点源码**　`src/tuner/executors/domain.py` 第 483～493 行

```python
    try:
        marker = json.loads(
            (workspace / STOP_MARKER_NAME).read_text(encoding="utf-8")
        )
    except (OSError, ValueError):
        return None
    if not isinstance(marker, dict):
        return None
    if marker.get("reap_mark") != record.get("reap_mark"):
        return None
    return marker
```

**本点源码**　`src/tuner/executors/domain.py` 第 507～516 行

```python
    try:
        written = json.loads((workspace / REPORT_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(written, dict):
        return None
    if written.get("attempt_id") != record.get("reap_mark"):
        return None
    source = written.get("stop_source")
    return str(source) if source else None
```

### I10　父进程再次清理，失败可覆盖原本的重试决定

**执行与异常**　命中特定条件时可一次中断整次运行。

失败退出时保留原死因并附服务清理回执。不能证明已停会设 kernel_service_cleanup_pending，优先于一般重试。正常有结果和无结果分支也会清理，失败会先返回，用户可能根本看不到后面的字段错误。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`service_cleanup.stopped`|服务是否确实释放|Kernel 未确认释放会覆盖普通失败原因，附 kernel_service_cleanup_pending。启用了后置验证时更早的清理失败见 I04。|

**本点源码**　`src/tuner/executors/domain.py` 第 1308～1336 行

```python
    if brief.get("domain") not in {"kernel", "hyperparam"}:
        return None
    from domain_agents.common.model_service.manager import cleanup_workspace
    try:
        workspace = Path(brief["process"]["workspace_dir"])
        workspace = workspace if workspace.is_absolute() else Path(run_dir) / workspace
        cleanup_workspace(workspace, run_dir)
        if brief.get("domain") == "hyperparam":
            from domain_agents.optix.cleanup import check_legacy_cleanup

            check_legacy_cleanup(workspace)
    except Exception as exc:  # noqa: BLE001 — 收账外设：清理失败降级为回执，不击穿收账
        # 真机实锤（gpt-oss run）：域末 collect 在"服务还活着"的释放路径上
        # 抛出非 (OSError, ValueError) 异常（AttributeError），异常穿透到
        # dispatcher，整轮 collect 判 crash、合法 result.json 随之丢失。
        # 清理是善后：失败要留下回执让调用方决定，而不是炸掉收账主路径。
        return {"stopped": False, "error": f"{type(exc).__name__}: {exc}"}
    return {"stopped": True}


def _cleanup_model_services(brief, run_dir):
    receipt = _stop_domain_services(brief, run_dir)
    if receipt is not None and not receipt.get("stopped"):
        return failed(
            f"{brief['domain']} 服务未确认释放：{receipt.get('error')}",
            ERROR_ENVIRONMENT,
            metrics={"human_required": "kernel_service_cleanup_pending"} if brief["domain"] == "kernel" else {},
        )
    return None
```

**本点源码**　`src/tuner/executors/domain.py` 第 1870～1873 行

```python
            cleanup_receipt = _stop_domain_services(brief, deps.run_dir)
            cleanup_pending = cleanup_receipt is not None and not cleanup_receipt["stopped"]
            if cleanup_pending:
                human_required = "kernel_service_cleanup_pending"
```

**本点源码**　`src/tuner/executors/domain.py` 第 1926～1931 行

```python
    if not alive:
        # 无卷退出：REAP 照做（死主进程也可能留着 daemonize 的子孙）
        cleanup_failure = None if cleaned else _cleanup_model_services(brief, deps.run_dir)
        if cleanup_failure is not None and brief.get("domain") == "kernel":
            return cleanup_failure
        reaped = reap_by_mark(str(record.get("reap_mark") or ""))
```

**本点源码**　`src/tuner/executors/domain.py` 第 2017～2023 行

```python
    cleanup_failure = None if cleaned else _cleanup_model_services(brief, deps.run_dir)
    if cleanup_failure is not None and brief.get("domain") == "kernel":
        return cleanup_failure
    reaped = reap_by_mark(str(record.get("reap_mark") or ""))
    slot = str(brief.get("domain") or "")
    if cleanup_failure is not None:
        return cleanup_failure
```

### I11　进程死了但没有正式结果

**校验与判断**　本次交付可能被拒，已经提交的安装不会因此自动撤销。

未找到文件时保留退出信息、回收标记、日志尾部。普通无结果按崩溃或缺失走重试。受监管入口若已经先认定退出失败，会走上面专用出口，文件是否存在不能改变该优先顺序。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`exit_without_result`|进程结束仍无结果|检查 stderr_log、stdout_log 和 reap_mark。磁盘存在但 UTF-8/JSON 读取失败或顶层非对象时，查 result_unparseable 和错误文本。|

**本点源码**　`src/tuner/executors/domain.py` 第 1904～1924 行

```python
                error_class,
                metrics={"kernel_exit": report, "exit_without_result": not result_path.is_file(),
                         "pid": pid, "reaped_pids": [] if cleanup_pending else reap_by_mark(str(record["reap_mark"])),
                         "stdout_tail": _tail(Path(str(record["stdout_log"]))), "stderr_tail": stderr_tail,
                         **({"service_cleanup": cleanup_receipt} if cleanup_receipt is not None else {}),
                         **({"stopped_by_human": stopped_by} if stopped_by else {}),
                         **({"human_required": human_required} if human_required else {})},
            )
    from tuner.budget import record as record_budget
    if budget_control := brief.get("process", {}).get("budget_control"):
        record_budget(deps.run_dir, slot, ended=not alive,
                      reason="execution_failed" if not alive and not result_path.is_file() else None)
    if result_path.is_file() and not alive:
        return _collect_result(
            brief,
            result_path,
            pid=pid,
            record=record,
            deps=deps,
            cleaned=cleaned,
        )
```

**本点源码**　`src/tuner/executors/domain.py` 第 1926～1942 行

```python
    if not alive:
        # 无卷退出：REAP 照做（死主进程也可能留着 daemonize 的子孙）
        cleanup_failure = None if cleaned else _cleanup_model_services(brief, deps.run_dir)
        if cleanup_failure is not None and brief.get("domain") == "kernel":
            return cleanup_failure
        reaped = reap_by_mark(str(record.get("reap_mark") or ""))
        # 人工来源核对：停机收队动过手会留痕迹（非 kernel 域＝stopped-by.json
        # 标记；kernel 域＝盘上退出报告的 stop_source；reap_mark/attempt_id
        # 对得上才算）——这类死亡不占发车预算、不进熔断账（死因是人的动作，
        # 不是失败模式）
        marker = read_stop_marker(workspace, record)
        stopped_by = (marker or {}).get("source") or stopped_by_human_source(
            workspace, record
        )
        if cleanup_failure is not None:
            return cleanup_failure
        stderr_tail = _tail(Path(str(record.get("stderr_log") or "")))
```

**本点源码**　`src/tuner/executors/domain.py` 第 1959～1972 行

```python
        return failed(
            f"插件进程退出但未交回账件（pid={pid}，{result_path} 不在场）——"
            "崩溃或被外部收割，域轮无产物。stdout/stderr 尾见 metrics"
            "（完整日志在 spawn.stdout.log/spawn.stderr.log）",
            error_class,
            metrics={
                "exit_without_result": True,
                "pid": pid,
                "reaped_pids": reaped,
                **({"stopped_by_human": stopped_by} if stopped_by else {}),
                "stdout_tail": _tail(Path(str(record.get("stdout_log") or ""))),
                "stderr_tail": stderr_tail,
            },
        )
```

### I12　读文件、解析 JSON、顶层对象

**校验与判断**　本次交付可能被拒，已经提交的安装不会因此自动撤销。

文件存在仍可能没有读权限、不是有效 JSON、顶层为列表或空值。错误记为结果读取或解析失败。乱码等非预期异常还可能触发后面的降级路径。不会对截断结果自动补齐。

**本点源码**　`src/tuner/executors/domain.py` 第 2024～2051 行

```python
    try:
        raw = result_path.read_text(encoding="utf-8")
    except OSError as exc:
        _log_runtime(
            deps.run_dir, slot, phase="failed",
            workspace=_rel(deps, result_path.parent),
            result_name=result_path.name,
            attempt=int(record.get("spawn_attempt") or 1),
            error_class=ERROR_SCRIPT,
            error=f"result.json 读不出（{type(exc).__name__}: {exc}）",
        )
        return failed(
            f"result.json 读不出（{type(exc).__name__}: {exc}）", ERROR_SCRIPT
        )
    try:
        result = json.loads(raw)
    except ValueError as exc:
        _log_runtime(
            deps.run_dir, slot, phase="failed",
            workspace=_rel(deps, result_path.parent),
            result_name=result_path.name,
            attempt=int(record.get("spawn_attempt") or 1),
            error_class=ERROR_SCRIPT,
            error=(
                f"result.json 不是合法 JSON（{exc}）——半写的卷"
                "（插件被杀在 flush 中途）或垃圾输出"
            ),
        )
```

**本点源码**　`src/tuner/executors/domain.py` 第 2052～2071 行

```python
        return failed(
            f"result.json 不是合法 JSON（{exc}）——半写的卷（插件被杀在 flush "
            "中途）或垃圾输出；机器层裁重跑或换轮",
            ERROR_SCRIPT,
            metrics={"result_unparseable": True, "tail": raw[-400:]},
        )
    if not isinstance(result, dict):
        _log_runtime(
            deps.run_dir, slot, phase="failed",
            workspace=_rel(deps, result_path.parent),
            result_name=result_path.name,
            attempt=int(record.get("spawn_attempt") or 1),
            error_class=ERROR_SCRIPT,
            error=f"result.json 不是 JSON 对象（{type(result).__name__}）",
        )
        return failed(
            f"result.json 不是 JSON 对象（{type(result).__name__}）",
            ERROR_SCRIPT,
            metrics={"result_unparseable": True},
        )
```

### I13　父进程重做通用验收

**校验与判断**　本次交付可能被拒，已经提交的安装不会因此自动撤销。

重新加载磁盘内容。通用规则要求结果字段、身份结构、授权和唯一快照。异常后的文件变化可能造成启动器刚过父进程又失败。消息显示前六项，validation_errors 中可保留更多。这里没有重新做启动器的逐值身份回显比较。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`通用验收`|父进程重读结果和提案|再次走 F24～F27 通用规则。检查后文件变化或重新读取失败仍可能拒收，不撤销已安装文件。|
|`validation_errors`|交付是否符合通用结构|字段规则见 F10～F27。没有可交付提案的结果也要求资源授权。正向交付解析不到唯一合格快照时拒收，提案内部字段错误会显示在提案加载错误中。|

**本点源码**　`src/tuner/executors/domain.py` 第 2073～2099 行

```python
    errors = verify_domain_result(brief, result)
    if errors:
        _log_runtime(
            deps.run_dir, slot, phase="failed",
            workspace=_rel(deps, result_path.parent),
            result_name=result_path.name,
            attempt=int(record.get("spawn_attempt") or 1),
            error_class=ERROR_CONTRACT,
            error=(
                "回账件验账不过（整份拒收）："
                + "；".join(f"{e.field}: {e.message}" for e in errors[:6])
            ),
            agent_status=result.get("status")
            if isinstance(result.get("status"), str)
            else None,
        )
        return failed(
            "回账件验账不过（§3 ①-④，整份拒收——半可信的回账比没有回账危险）；"
            "域代理按 validation_errors 逐条修齐后重提："
            + "；".join(f"{e.field}: {e.message}" for e in errors[:6]),
            ERROR_CONTRACT,
            metrics={
                "validation_errors": [f"{e.field}: {e.message}" for e in errors],
                "reaped_pids": reaped,
                "pid": pid,
            },
        )
```

**本点源码**　`src/tuner/domains/verify.py` 第 61～66 行

```python
    # ① 纯 schema 面（词表门/类型/枚举/交付纪律——错误并轨）
    errors.extend(validate_domain_result(result, path=_RESULT_PATH))

    # ② 交付纪律（快照不拆支）
    _check_delivery_discipline(brief, result, errors=errors)
    return errors
```

**本点源码**　`src/tuner/domains/verify.py` 第 88～141 行

```python
    if brief.get("resource_grant") is None:
        errors.append(
            FieldError(
                _RESULT_PATH,
                "resource_grant",
                "brief 缺 resource_grant——租借凭证是生成面必产物（所有 agent"
                "均为租借型），缺席＝生成面 bug，当场点名不进场",
            )
        )
        return

    status = str(result.get("status") or "")
    if status not in ("completed", "partial"):
        return  # 负结果零提案：不变式归 schema 步，快照纪律只约束正交付

    proposals = result.get("proposals")
    if not isinstance(proposals, list):
        return  # 形态缺失由 schema 步点名
    workspace = Path(
        str(((brief.get("process") or {}).get("workspace_dir")) or "")
    )
    good, rejected = load_result_proposals(workspace, result)
    if len(proposals) != 1 or len(good) != 1 or rejected:
        detail = ""
        if rejected:
            detail = "（不可解析支：" + "；".join(
                f"{r.get('path')!r}: {'；'.join(r.get('errors') or [])[:120]}"
                for r in rejected[:3]
            ) + "）"
        errors.append(
            FieldError(
                _RESULT_PATH,
                "proposals",
                "租借型交付单元＝快照不拆支（开放点五）：恰一支、"
                "kind=config_snapshot（完整生效面）、产物件可解析"
                f"{detail}——脊柱对整体起服→pair→golden 终审，不拆增量逐支测"
                "（拆支浪费插件的组合判断，「不组合」规则对租借型失配）",
            )
        )
        return
    pd_delta = (
        good[0].get("kind") == "pd_parameter_delta"
        and brief.get("domain") == "hyperparam"
        and (((brief.get("baseline_reference") or {}).get("launch") or {}).get("multi_node") or {}).get("mechanism") == "pd_disaggregated"
    )
    if good[0].get("kind") != "config_snapshot" and not pd_delta:
        errors.append(
            FieldError(
                _RESULT_PATH,
                "proposals",
                f"租借型交付单元须 kind=config_snapshot（完整生效面），"
                f"实际为 {good[0].get('kind')!r}——开放点五：快照不拆支",
            )
        )
```

### I14　选择安装复验器和需要复验的文件

**校验与判断**　本次交付可能被拒，已经提交的安装不会因此自动撤销。

按注册表选校验器。没有校验器可直接略过。内置 Kernel 在正向且有提案时重建上下文并读取每个提案，只有存在文件变更才走安装复验。结构合法但没有文件不应解释为安装过。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`文件变更`|是否需要实机复验|仅正向交付且有提案时进入。重建 Kernel 任务上下文，逐份读取提案，有 change.files 才核对实机安装情况。|

**本点源码**　`src/tuner/executors/domain.py` 第 1995～2004 行

```python
def _delivery_validation(brief, result, deps):
    from tuner.domains.registry import builtin_registry

    validator = builtin_registry().result_validator_for(brief.get("domain"))
    if validator is None:
        return None, None
    try:
        return None, validator(brief, result, Path(deps.run_dir))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return str(exc), None
```

**本点源码**　`src/tuner/executors/domain.py` 第 2101～2122 行

```python
    delivery_error, workload = _delivery_validation(brief, result, deps)
    if delivery_error:
        message = (
            "领域交付校验失败："
            f"{delivery_error}"
        )
        _log_runtime(
            deps.run_dir, slot, phase="failed",
            workspace=_rel(deps, result_path.parent),
            result_name=result_path.name,
            attempt=int(record.get("spawn_attempt") or 1),
            error_class=ERROR_CONTRACT,
            error=message,
            agent_status=result.get("status")
            if isinstance(result.get("status"), str)
            else None,
        )
        return failed(
            message,
            ERROR_CONTRACT,
            metrics={"validation_errors": [delivery_error]},
        )
```

**本点源码**　`src/tuner/domains/registry.py` 第 148～166 行

```python
    pm.KERNEL_SLOT_KEY: {
        "entry": "kernel-agent",
        "result_validator": "domain_agents.kernel.runtime_install:validate_delivery",
        "sdk_config_package": "domain_agents.kernel",
        "sdk_role": "kernel",
        "sdk_config_env": "TUNER_KERNEL_AGENT_CONFIG",
        "round_protocol": "round_budget/v1",
        "round_unit": "kernel_operator_e2e/v1",
        "round_validator": "domain_agents.kernel.round_budget:verify_usage",
        "invocation": (
            PYTHON_PLACEHOLDER,
            "-m",
            "domain_agents.kernel.kernel_agent_entry",
            "--brief",
            BRIEF_PLACEHOLDER,
            "--run-root",
            RUN_ROOT_PLACEHOLDER,
        ),
    },
```

**本点源码**　`src/domain_agents/kernel/runtime_install.py` 第 347～358 行

```python
def validate_delivery(brief, result, run_root):
    """Require installed runtime patches for positive Kernel deliveries."""
    if result.get("status") not in {"completed", "partial"} or not result.get("proposals"):
        return
    from .artifacts import relative_path
    from .context import KernelContext

    context = KernelContext.from_brief(brief, run_root)
    for ref in result["proposals"]:
        proposal = read_json(relative_path(context.workspace, ref))
        if (proposal.get("change") or {}).get("files"):
            verify_installed(context, result, proposal)
```

### I15　安装回执与三份摘要

**校验与判断**　本次交付可能被拒，已经提交的安装不会因此自动撤销。

有文件改动就必须存在安装回执。状态只能是 installed。任务书、结果、提案三者的对象摘要均须匹配。安装后只改说明文字也可能导致失败。回执缺失不会在此处重新安装。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`state / 摘要`|回执绑定|必须存在 runtime-install.json，state=installed，三份对象摘要必须与当前 brief、result、proposal 相符。|

**本点源码**　`src/domain_agents/kernel/runtime_install.py` 第 310～321 行

```python
def verify_installed(context, result, proposal):
    """Read-only verification of an installed runtime receipt and live files."""
    path = context.evidence / 'workflow/runtime-install.json'
    if not path.is_file():
        raise ContractError(
            'kernel delivery has file changes but workflow/runtime-install.json is missing'
        )
    saved = read_json(path)
    expected = {'brief_sha256': digest(context.brief), 'result_sha256': digest(result),
                'proposal_sha256': digest(proposal), 'state': 'installed'}
    if any(saved.get(k) != v for k, v in expected.items()):
        raise ContractError('runtime installation receipt does not match the frozen delivery')
```

### I16　安装回执的目标覆盖范围

**校验与判断**　本次交付可能被拒，已经提交的安装不会因此自动撤销。

重新映射目标路径、拒绝重复目标、按配方重算节点。节点集合必须完全一致，每台必须有对象和字符串 backup。这里不重新读取备份内容，不能证明之后一定能回滚。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`nodes`|回执覆盖范围|按 G01～G12 重建目标。nodes 必须为对象且节点 ID 集合精确相等。每个节点记录是对象，backup 为字符串。此处不验证备份内容。|

**本点源码**　`src/domain_agents/kernel/runtime_install.py` 第 322～338 行

```python
    files = {}
    for entry in (proposal.get('change') or {}).get('files') or []:
        parts = PurePosixPath(entry['path']).parts
        if 'vllm_ascend' not in parts:
            raise ContractError('verification requires an explicit vllm_ascend file path')
        name = _name('/'.join(parts[parts.index('vllm_ascend'):]))
        if name in files:
            raise ContractError('duplicate runtime install destination')
        files[name] = entry['sha256']
    targets = _plan(context)
    nodes = saved.get('nodes')
    if not isinstance(nodes, dict) or set(nodes) != {n['id'] for n in targets}:
        raise ContractError('installation receipt does not cover the deployment')
    for node in targets:
        saved_node = nodes[node['id']]
        if not isinstance(saved_node, dict) or not isinstance(saved_node.get('backup'), str):
            raise ContractError('runtime installation receipt node is incomplete')
```

### I17　目标机器现在的目录和文件还一致吗

**校验与判断**　本次交付可能被拒，已经提交的安装不会因此自动撤销。

重新发只读采集。现机根目录要与回执一致，实机文件和回执里的文件都要与提案期望完全一致。RPC 失败、安装后被改、插件目录改变都可能拒收。即使此处通过，也只证明磁盘文件一致，尚未证明新服务已加载。

|字段或步骤|含义|当前规则与不满足时的表现|
|---|---|---|
|`root / files`|回执与现机双向核对|重新规范化目标路径，拒绝重复。每台实际读取的 root 等于回执 root，实机 files 和回执 files 都等于提案的路径到摘要映射。失败报 installed candidate fingerprint changed 等。|

**本点源码**　`src/domain_agents/kernel/runtime_install.py` 第 339～344 行

```python
        observed = _rpc(context, node, {'action': 'capture', 'files': files,
                                        'backup': saved_node['backup']})
        if (observed.get('root') != saved_node.get('root')
                or observed.get('files') != files or saved_node.get('files') != files):
            raise ContractError('installed candidate fingerprint changed')
    return saved
```

**本点源码**　`src/domain_agents/kernel/runtime_install.py` 第 22～35 行

```python
spec=importlib.util.find_spec('vllm_ascend')
if spec is None or not spec.origin: raise RuntimeError('default vllm_ascend import is unavailable')
root=Path(spec.origin).resolve().parent
backup=Path(q['backup'])
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
paths={}
for name in q['files']:
 p=(root.parent/name).resolve()
 if not p.is_relative_to(root) or p.suffix!='.py' or not p.is_file():
  raise RuntimeError('only existing Python files inside default vllm_ascend are supported: '+name)
 paths[name]=p
if q['action']=='capture':
 print(json.dumps({'root':str(root),'files':{n:sha(p) for n,p in paths.items()}}));sys.exit()
if str(root)!=q['root']:raise RuntimeError('default package import root changed')
```

## J　父进程核对轮数、保存收益与异常降级

正常顺序中，有文件的交付先通过 I 的安装复验，再走这里。F18 只判断用量声明能不能读，J01～J07 决定能不能入账。J09～J10 是异常逃逸时的兼容路径，不能用于修复正常返回的校验失败。

|编号|检查或动作|主要影响|
|---|---|---|
|J01|父进程判断是否应该存在 round_usage|本次交付可能被拒，已经提交的安装不会因此自动撤销|
|J02|第二版有分配却没有核验能力的特殊路径|按条件跳过、重试、继续或改走其他路径|
|J03|冻结时钟、授权和本次编号|本次交付可能被拒，已经提交的安装不会因此自动撤销|
|J04|停止原因与业务状态|本次交付可能被拒，已经提交的安装不会因此自动撤销|
|J05|配额身份、证据目录与时间耗尽是否可信|本次交付可能被拒，已经提交的安装不会因此自动撤销|
|J06|重算业务轮次，再按整份对象比较|本次交付可能被拒，已经提交的安装不会因此自动撤销|
|J07|保存用量、结束时刻和停止原因|本次交付可能被拒，已经提交的安装不会因此自动撤销|
|J08|重新统计提案、观察收益和登记生效配方|有可继续的分支，可能损失信息或留下偏差|
|J09|验收程序自身崩溃时的降级入口|按条件跳过、重试、继续或改走其他路径|
|J10|降级成功究竟证明了什么|按条件跳过、重试、继续或改走其他路径|

### J01　父进程判断是否应该存在 round_usage

**校验与判断**　本次交付可能被拒，已经提交的安装不会因此自动撤销。

基准版本先找本次授权。没有计划且结果多了 round_usage，或者任务书 process 里残留 round_budget 键，就会报 round usage without a frozen plan。旧计划有文件但没有该角色分配时还可能更早报 no frozen round allocation。这些都发生在正常安装复验之后，拒绝不撤销安装。

**本点源码**　`src/tuner/executors/domain.py` 第 2101～2131 行

```python
    delivery_error, workload = _delivery_validation(brief, result, deps)
    if delivery_error:
        message = (
            "领域交付校验失败："
            f"{delivery_error}"
        )
        _log_runtime(
            deps.run_dir, slot, phase="failed",
            workspace=_rel(deps, result_path.parent),
            result_name=result_path.name,
            attempt=int(record.get("spawn_attempt") or 1),
            error_class=ERROR_CONTRACT,
            error=message,
            agent_status=result.get("status")
            if isinstance(result.get("status"), str)
            else None,
        )
        return failed(
            message,
            ERROR_CONTRACT,
            metrics={"validation_errors": [delivery_error]},
        )

    from tuner.round_budget import verify_usage, record_usage
    try:
        usage = verify_usage(deps.run_dir, brief, result)
        if usage is not None:
            record_usage(deps.run_dir, brief["domain"], usage)
    except (ValueError, OSError, KeyError) as exc:
        return failed(f"round budget verification failed: {exc}——核对原配额、检查点和引用证据，修复 round_usage 后重提，勿重置计数", ERROR_CONTRACT,
                      metrics={"validation_errors": [str(exc)]})
```

**本点源码**　`src/tuner/round_budget.py` 第 67～80 行

```python
def grant(run_dir, slot):
    plan = read_plan(run_dir)
    if plan is None:
        return None
    allocation = plan["allocations"].get(slot)
    if plan.get("version") == 2:
        if allocation is None or allocation["skipped"] or not allocation["validator"]:
            return None
        return {"plan_id": plan["plan_id"], "plan_sha256": plan["sha256"],
                **{k: allocation[k] for k in ("allocation_id", "assigned_rounds", "unit", "attempt_limit", "semantics")}}
    if allocation is None:
        raise ValueError(f"{slot} has no frozen round allocation")
    return {"plan_id": plan["plan_id"], "plan_sha256": plan["sha256"],
            **{k: v for k, v in allocation.items() if k != "validator"}}
```

**本点源码**　`src/tuner/round_budget.py` 第 83～99 行

```python
def verify_usage(run_dir, brief, result):
    expected = grant(run_dir, brief["domain"])
    if expected is None:
        plan = read_plan(run_dir)
        allocation = (plan.get("allocations") or {}).get(brief["domain"]) if plan is not None else None
        if allocation is not None and plan.get("version") == 2 and not allocation.get("skipped"):
            claimed = result.get("round_usage")
            if claimed is not None:
                value = validate_usage(claimed)
                if (value["allocation_id"], value["assigned_rounds"]) != (
                        allocation["allocation_id"], allocation["assigned_rounds"]):
                    raise ValueError("result allocation mismatch")
            record_usage(run_dir, brief["domain"], {"completed_rounds": None, "verified": False})
            return None
        if "round_usage" in result or "round_budget" in brief["process"]:
            raise ValueError("round usage without a frozen plan")
        return None
```

### J02　第二版有分配却没有核验能力的特殊路径

**校验与判断**　按条件跳过、重试、继续或改走其他路径。

计划里有该角色、未跳过且没有正式授权时，额外计量可能只核形状和分配编号、轮数，再记 verified=false。内置 Kernel 注册了重算器，不能把这个例外当成所有未下发轮次的兜底。

**本点源码**　`src/tuner/round_budget.py` 第 72～76 行

```python
    if plan.get("version") == 2:
        if allocation is None or allocation["skipped"] or not allocation["validator"]:
            return None
        return {"plan_id": plan["plan_id"], "plan_sha256": plan["sha256"],
                **{k: allocation[k] for k in ("allocation_id", "assigned_rounds", "unit", "attempt_limit", "semantics")}}
```

**本点源码**　`src/tuner/round_budget.py` 第 85～96 行

```python
    if expected is None:
        plan = read_plan(run_dir)
        allocation = (plan.get("allocations") or {}).get(brief["domain"]) if plan is not None else None
        if allocation is not None and plan.get("version") == 2 and not allocation.get("skipped"):
            claimed = result.get("round_usage")
            if claimed is not None:
                value = validate_usage(claimed)
                if (value["allocation_id"], value["assigned_rounds"]) != (
                        allocation["allocation_id"], allocation["assigned_rounds"]):
                    raise ValueError("result allocation mismatch")
            record_usage(run_dir, brief["domain"], {"completed_rounds": None, "verified": False})
            return None
```

**本点源码**　`src/tuner/domains/registry.py` 第 149～166 行

```python
        "entry": "kernel-agent",
        "result_validator": "domain_agents.kernel.runtime_install:validate_delivery",
        "sdk_config_package": "domain_agents.kernel",
        "sdk_role": "kernel",
        "sdk_config_env": "TUNER_KERNEL_AGENT_CONFIG",
        "round_protocol": "round_budget/v1",
        "round_unit": "kernel_operator_e2e/v1",
        "round_validator": "domain_agents.kernel.round_budget:verify_usage",
        "invocation": (
            PYTHON_PLACEHOLDER,
            "-m",
            "domain_agents.kernel.kernel_agent_entry",
            "--brief",
            BRIEF_PLACEHOLDER,
            "--run-root",
            RUN_ROOT_PLACEHOLDER,
        ),
    },
```

### J03　冻结时钟、授权和本次编号

**校验与判断**　本次交付可能被拒，已经提交的安装不会因此自动撤销。

第二版要求完整预算时钟与原始计量记录相同。授权对象必须完全一致，结果 brief_id 必须对应本任务书。已授权时省掉用量字段也会失败。复用旧结果而重置开始时间，可能已经写完文件才发现对不上。

**本点源码**　`src/tuner/round_budget.py` 第 100～107 行

```python
    plan = read_plan(run_dir)
    if plan.get("version") == 2:
        from tuner.budget import control
        if brief["process"].get("budget_control") != control(run_dir, brief["domain"]):
            raise ValueError("budget clock differs from the original invocation")
    if brief["process"].get("round_budget") != expected or result.get("brief_id") != brief["brief_id"]:
        raise ValueError("round allocation or invocation identity mismatch")
    value = validate_usage(result.get("round_usage"))
```

**本点源码**　`src/tuner/budget.py` 第 142～157 行

```python
    if start and value.get("started_epoch") is None:
        now = time.time() if now is None else now
        deadlines = []
        if allocation["max_s"] is not None:
            deadlines.append(now + allocation["max_s"])
        if plan["time"]["deadline_epoch"] is not None:
            deadlines.append(plan["time"]["deadline_epoch"] - MEASUREMENT_RESERVE_S - CLOSING_RESERVE_S)
        value.update(started_epoch=now, deadline_epoch=min(deadlines) if deadlines else None, status="running")
        atomic_write_json(path, data)
    elif start:
        value.update(status="running")
        value.pop("ended_epoch", None)
        atomic_write_json(path, data)
    return {"version": 2, "plan_id": plan["plan_id"], "allocation_id": allocation["allocation_id"],
            "max_rounds": allocation["assigned_rounds"], "max_s": allocation["max_s"],
            "started_epoch": value.get("started_epoch"), "deadline_epoch": value.get("deadline_epoch")}
```

### J04　停止原因与业务状态

**校验与判断**　本次交付可能被拒，已经提交的安装不会因此自动撤销。

partial_delivery 只能是 Kernel 的 partial。上限模式最终必须 finished 且有原因。needs_input 必须对应同名原因，failed 必须对应 execution_failed。固定配额没满时，completed、partial、exhausted 通常仅允许时间耗尽、候选耗尽、尝试到顶，另有 Kernel 部分交付特例。并非结构允许的每个原因都能通过业务核对。

**本点源码**　`src/tuner/round_budget.py` 第 108～125 行

```python
    if value["shortfall_reason"] == "partial_delivery" and not (
            brief.get("domain") == "kernel" and result.get("status") == "partial"):
        raise ValueError("partial_delivery is only valid for a Kernel partial result")
    if expected.get("semantics") == "cap":
        if value["quota_status"] != "finished" or not value["shortfall_reason"]:
            raise ValueError("final cap result requires finished usage and a stop reason")
        reason = value["shortfall_reason"]
        if (result.get("status") == "needs_input" and reason != "needs_input"
                or result.get("status") == "failed" and reason != "execution_failed"):
            raise ValueError("result status differs from budget stop reason")
    if value["quota_status"] not in {"fulfilled", "finished", "running"}:
        status, reason = result.get("status"), value["shortfall_reason"]
        if (status == "needs_input" and reason != "needs_input"
                or status == "failed" and reason != "execution_failed"
                or status in {"completed", "partial", "exhausted"} and reason not in {
                    "time_exhausted", "candidates_exhausted", "attempt_limit"}
                and not (brief.get("domain") == "kernel" and status == "partial" and reason == "partial_delivery")):
            raise ValueError("result status differs from round shortfall reason")
```

**本点源码**　`src/domain_agents/common/round_budget.py` 第 9～11 行

```python
SHORTFALL_REASONS = frozenset({"time_exhausted", "candidates_exhausted", "needs_input",
                              "execution_failed", "attempt_limit", "cancelled", "goal_reached", "no_gain",
                              "insufficient_time_for_next_round", "estimate_unavailable", "global_time_limit", "partial_delivery"})
```

### J05　配额身份、证据目录与时间耗尽是否可信

**校验与判断**　本次交付可能被拒，已经提交的安装不会因此自动撤销。

配额编号和分配轮数逐项相同。证据引用必须恰好是 states/，少一个斜杠也会失败。必须有真实目录。若称时间耗尽，截止点须是数字，且离截止不超过 900 秒。这个 15 分钟与调度器预留的 30 分钟用途不同。

**本点源码**　`src/tuner/round_budget.py` 第 126～131 行

```python
    if (value["allocation_id"], value["assigned_rounds"]) != (expected["allocation_id"], expected["assigned_rounds"]):
        raise ValueError("result allocation mismatch")
    module, name = plan["allocations"][brief["domain"]]["validator"].split(":")
    verified = getattr(importlib.import_module(module), name)(brief, Path(run_dir), value)
    if verified != value:
        raise ValueError("round_usage differs from verified persisted state")
```

**本点源码**　`src/domain_agents/kernel/round_budget.py` 第 22～24 行

```python
STATE_REF = "states/"
# 与 Engine 默认 e2e_reserve_s 一致：进入收尾窗口才允许申报 time_exhausted
RESERVE_SECONDS = 900.0
```

**本点源码**　`src/domain_agents/kernel/round_budget.py` 第 63～82 行

```python
def verify_usage(brief, run_root, claimed=None):
    """重放 states/ 状态链独立验账；返回值与 claimed 不符即被外层判伪。"""
    if claimed is not None and claimed["state_ref"] != STATE_REF:
        raise ContractError("unexpected Kernel round state reference")
    workspace = Path(brief["process"]["workspace_dir"]).resolve()
    if not (workspace / "states").is_dir():
        raise ContractError("missing state chain (states/)")
    reason = claimed["shortfall_reason"] if claimed else None
    if reason == "time_exhausted":
        control = (brief.get("process") or {}).get("budget_control") or {}
        deadline = control.get("deadline_epoch")
        if not isinstance(deadline, (int, float)) or deadline - time.time() > RESERVE_SECONDS:
            raise ContractError("time exhaustion differs from the original deadline")

    class _Context:  # 仅承载 usage() 需要的两个属性，避免装配完整 KernelContext
        def __init__(self):
            self.workspace = workspace
            self.brief = brief

    return usage(_Context(), reason=reason)
```

### J06　重算业务轮次，再按整份对象比较

**校验与判断**　本次交付可能被拒，已经提交的安装不会因此自动撤销。

从持久化状态记录重算已完成轮数，不能把 SDK 交互数填进去。按实际配额生成状态，停止原因部分取自声明，并非所有原因都有独立证明。加载失败、状态记录或交互账损坏、重算六字段不相等均可能拒收。配置的重算器无法导入等意外异常还可能进入降级收集。

**本点源码**　`src/domain_agents/kernel/round_budget.py` 第 27～42 行

```python
def _chain(workspace, brief):
    try:
        return Engine(Path(workspace), brief).load_chain()
    except ContractError as exc:
        raise ContractError(f"round accounting requires a valid state chain: {exc}") from exc


def _progress(workspace, brief):
    grant = (brief.get("process") or {}).get("round_budget") or {}
    ledger = _chain(workspace, brief).ledger
    return {"allocation_id": grant.get("allocation_id"),
            "assigned_rounds": grant.get("assigned_rounds"),
            "completed_rounds": ledger.completed_rounds,
            "attempts_started": ledger.attempts_started,
            "active_attempt": None,
            "turns_used": read_turns(workspace)}
```

**本点源码**　`src/domain_agents/kernel/round_budget.py` 第 50～60 行

```python
def usage(context, *, reason=None):
    grant = (context.brief.get("process") or {}).get("round_budget") or {}
    progress = state(context)
    base = {k: progress[k] for k in ("allocation_id", "assigned_rounds", "completed_rounds")}
    if grant.get("semantics") == "cap":
        return validate_usage({**base, "quota_status": "finished" if reason else "running",
                               "shortfall_reason": reason, "state_ref": STATE_REF})
    fulfilled = progress["completed_rounds"] == progress["assigned_rounds"]
    return validate_usage({**base, "quota_status": "fulfilled" if fulfilled else "unfulfilled",
                           "shortfall_reason": None if fulfilled else reason or "execution_failed",
                           "state_ref": STATE_REF})
```

**本点源码**　`src/domain_agents/kernel/round_budget.py` 第 65～82 行

```python
    if claimed is not None and claimed["state_ref"] != STATE_REF:
        raise ContractError("unexpected Kernel round state reference")
    workspace = Path(brief["process"]["workspace_dir"]).resolve()
    if not (workspace / "states").is_dir():
        raise ContractError("missing state chain (states/)")
    reason = claimed["shortfall_reason"] if claimed else None
    if reason == "time_exhausted":
        control = (brief.get("process") or {}).get("budget_control") or {}
        deadline = control.get("deadline_epoch")
        if not isinstance(deadline, (int, float)) or deadline - time.time() > RESERVE_SECONDS:
            raise ContractError("time exhaustion differs from the original deadline")

    class _Context:  # 仅承载 usage() 需要的两个属性，避免装配完整 KernelContext
        def __init__(self):
            self.workspace = workspace
            self.brief = brief

    return usage(_Context(), reason=reason)
```

**本点源码**　`src/tuner/round_budget.py` 第 128～132 行

```python
    module, name = plan["allocations"][brief["domain"]]["validator"].split(":")
    verified = getattr(importlib.import_module(module), name)(brief, Path(run_dir), value)
    if verified != value:
        raise ValueError("round_usage differs from verified persisted state")
    return value
```

### J07　保存用量、结束时刻和停止原因

**执行与异常**　本次交付可能被拒，已经提交的安装不会因此自动撤销。

计划 ID 错误、角色未分配、JSON 损坏、落账失败均可影响本次验收。核验与记录中被捕获的错误变成 validation_errors。后续额外的结束记录写失败可能走意外异常路径。已经通过安装检查的源码不会随之回滚。

**本点源码**　`src/tuner/round_budget.py` 第 178～192 行

```python
def record_usage(run_dir, slot, value):
    plan = read_plan(run_dir)
    if plan.get("version") == 2:
        from tuner.budget import record
        record(run_dir, slot, value)
        return
    path = Path(run_dir) / USAGE
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"plan_id": plan["plan_id"], "domains": {}}
    if data["plan_id"] != plan["plan_id"]:
        raise ValueError("round usage plan mismatch")
    if slot not in plan["allocations"]:
        raise ValueError("round usage for unallocated role")
    data["domains"][slot] = value
    data["completed_rounds"] = sum(v["completed_rounds"] for v in data["domains"].values())
    atomic_write_json(path, data)
```

**本点源码**　`src/tuner/budget.py` 第 160～178 行

```python
def record(root, role, usage=None, *, ended=False, reason=None):
    from tuner.round_budget import read_plan
    plan = read_plan(root)
    path = Path(root) / USAGE
    data = _read(path) if path.exists() else {"version": 2, "plan_id": plan["plan_id"], "domains": {}}
    if data["plan_id"] != plan["plan_id"]:
        raise ValueError("budget usage plan mismatch")
    if role not in plan["allocations"]:
        raise ValueError("budget usage for unallocated role")
    previous = data["domains"].get(role, {})
    value = {**previous, **(usage or {})}
    if ended:
        value.update(ended_epoch=previous.get("ended_epoch") or time.time(), status="finished", stop_reason=reason)
    data["domains"][role] = value
    known = [v.get("completed_rounds") for v in data["domains"].values()]
    data["completed_rounds"] = sum(n for n in known if n is not None)
    data["all_rounds_verified"] = all(n is not None for n in known)
    data["updated_epoch"] = time.time()
    atomic_write_json(path, data)
```

**本点源码**　`src/tuner/executors/domain.py` 第 2124～2139 行

```python
    from tuner.round_budget import verify_usage, record_usage
    try:
        usage = verify_usage(deps.run_dir, brief, result)
        if usage is not None:
            record_usage(deps.run_dir, brief["domain"], usage)
    except (ValueError, OSError, KeyError) as exc:
        return failed(f"round budget verification failed: {exc}——核对原配额、检查点和引用证据，修复 round_usage 后重提，勿重置计数", ERROR_CONTRACT,
                      metrics={"validation_errors": [str(exc)]})
    if brief.get("process", {}).get("budget_control"):
        # 别名导入：``record`` 是 spawn 记账参数（dict），裸导入同名函数会把
        # 局部名覆盖成函数，本函数后段 ``record.get("spawn_attempt")`` 就会
        # 抛 ``AttributeError: 'function' object has no attribute 'get'``
        # （gpt-oss run 两次域末 collect 崩溃的根因）。
        from tuner.budget import record as record_budget

        record_budget(deps.run_dir, brief["domain"], ended=True, reason=(usage or {}).get("shortfall_reason") or result.get("status"))
```

### J08　重新统计提案、观察收益和登记生效配方

**执行与异常**　有可继续的分支，可能损失信息或留下偏差。

先重读提案构造数量与拒绝明细。观察最佳值要求已提交的交付、对应吞吐和唯一快照。旧记录还要核历史、决策、提案和审查摘要。观察缺失或规定范围内的读取错误只丢失展示信息。自报提升百分比不等于实测收益。还有一个容易漏掉的副作用。收集器未传角色参数就尝试登记生效配方，默认查当前工作区的 hyperparam-resolved.json。缺文件、空对象、格式错误或捕获到读写错误只记未登记。若 Kernel 工作区意外有该文件且是非空对象，会写进运行目录的 state，可能影响后续使用的配方。

**本点源码**　`src/tuner/executors/domain.py` 第 2144～2150 行

```python
    workspace = Path(
        str(((brief.get("process") or {}).get("workspace_dir")) or "")
    )
    good, rejected = load_result_proposals(workspace, result)
    run_rel = _rel(deps, result_path)
    from tuner.state.kernel_best import observe_kernel_best
    observed_best = observe_kernel_best(deps.run_dir, brief, result, good)
```

**本点源码**　`src/tuner/executors/domain.py` 第 2202～2219 行

```python
    return succeeded(
        artifacts=[artifact(run_rel, "domain_result")],
        metrics={
            "status": result.get("status"),
            "proposals": len(good),
            "proposals_rejected": rejected,
            "best_proposal_id": claimed.get("best_proposal_id"),
            "claimed_e2e_delta_pct": claimed.get("claimed_e2e_delta_pct"),
            "reaped_pids": reaped,
            "pid": pid,
            **delivery_metrics,
            **({"workload_recommendation": workload} if workload is not None else {}),
            **({"workflow_best": observed_best} if observed_best is not None else {}),
        },
        evidence=[
            {"path": run_rel, "fields": ["status", "proposals"]}
        ],
    )
```

**本点源码**　`src/tuner/state/kernel_best.py` 第 24～44 行

```python
        deliver_path = workspace / "states" / "deliver.json"
        if deliver_path.is_file():
            deliver = read(deliver_path)
            if deliver.get("meta", {}).get("status") == "committed":
                verify_ref = deliver.get("results", {}).get("final_e2e_verify_ref")
                throughput = None
                verify_path = None
                if verify_ref:
                    verify_path = contained(workspace, verify_ref)
                    throughput = (read(verify_path).get("results", {}).get("metrics", {})
                                  .get("throughput_qps_median"))
                if throughput is None or len(proposals) != 1 or proposals[0]["kind"] != "config_snapshot":
                    return None
                change = proposals[0]["change"]
                launch = launch_from_resolved({"serve_args": change["serving_flags"], "env": change["env"],
                                               "deployment": {"nodes": brief["identity"]["hardware"]["nodes"]}})
                refs = [deliver_path, *([verify_path] if verify_path else [])]
                return {"throughput": throughput, "accuracy": None, "launch": launch,
                        "proposal_ref": contained(workspace, result["proposals"][0]).relative_to(root).as_posix(),
                        "evidence_refs": [p.relative_to(root).as_posix() for p in refs]}
            return None
```

**本点源码**　`src/tuner/state/kernel_best.py` 第 48～60 行

```python
        receipt = read(decision_path)
        verdict = receipt["verdict"]
        if verdict["action"] != "stop" or not verdict["best_round"]:
            return None
        history = read(evidence / "workflow/model-history.json")
        delivery = read(evidence / "invocation_receipt.json")
        if (receipt["brief_sha256"] != digest(brief) or receipt["history_sha256"] != digest(history)
                or verdict != read(evidence / "workflow/decision.json")
                or delivery["result_sha256"] != digest(result) or delivery["sdk_status"] != "completed"
                or (delivery.get("independent_review") or {}).get("verdict") != "approve"
                or len(proposals) != 1 or proposals[0]["kind"] != "config_snapshot"):
            raise ValueError("model decision does not match the delivered result")
        record = next(r for r in history if r["round"] == verdict["best_round"])
```

**本点源码**　`src/tuner/state/kernel_best.py` 第 68～70 行

```python
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError, StopIteration):
        log.exception("Kernel model best could not be observed; retaining Workflow best")
        return None
```

**本点源码**　`src/tuner/executors/domain.py` 第 2164～2166 行

```python
    # state/hyperparam-resolved.json 供 FINAL_BENCH 使用；缺席只记账，不拦收账。
    delivery_metrics["effective_recipe"] = _promote_effective_recipe(workspace, deps.run_dir)
    # 运行态账（用户实时查看面）：正常交卷——agent 自申报终态＋提案面＋
```

**本点源码**　`src/tuner/executors/domain.py` 第 2222～2237 行

```python
def _promote_effective_recipe(workspace: Path, run_dir: Path, slot: str = "hyperparam") -> dict[str, Any]:
    """域交付了 ``<slot>-resolved.json`` 就登记到 ``state/``；否则什么都不做。"""
    name = f"{slot}-resolved.json"
    source = Path(workspace) / name
    if not source.is_file():
        return {"promoted": False, "reason": "no_effective_recipe"}
    try:
        doc = json.loads(source.read_text(encoding="utf-8"))
        if not isinstance(doc, dict) or not doc:
            raise ValueError("not a non-empty JSON object")
        from tuner.state.artifacts import atomic_write_json

        atomic_write_json(Path(run_dir) / "state" / name, doc)
    except (OSError, ValueError) as exc:
        return {"promoted": False, "reason": f"invalid_effective_recipe: {exc}"}
    return {"promoted": True}
```

### J09　验收程序自身崩溃时的降级入口

**执行与异常**　按条件跳过、重试、继续或改走其他路径。

只在异常逃出正常验收逻辑时触发，先尝试写日志。普通 validation_errors 是正常返回的失败，不会被此分支挽救。若降级也不能恢复，原异常重新交给任务执行器。

**本点源码**　`src/tuner/executors/domain.py` 第 1532～1547 行

```python
    try:
        return _collect_impl(context, deps)
    except Exception as exc:  # noqa: BLE001 — 降级面见函数 docstring
        # 降级会吞掉异常（任务判 succeeded），traceback 必须留档；复用
        # dispatcher 的落盘面（同一条 logs/task-failures.log，同一格式），
        # 局部导入避免 tasks↔executors 的模块级环。
        try:
            from tuner.tasks.dispatcher import _log_task_failure

            _log_task_failure(Path(deps.run_dir), context.task, exc)
        except Exception:  # noqa: BLE001 — 诊断面自身故障不拦降级
            pass
        degraded = _degraded_collect(context, deps, exc)
        if degraded is not None:
            return degraded
        raise
```

**本点源码**　`src/tuner/executors/domain.py` 第 1560～1583 行

```python
    try:
        params = context.task.params
        slot = str(params.get("slot") or "")
        if not slot:
            return None
        macro_cycle = int(params.get("macro_cycle", 0))
        round_no = int(params.get("round_no", 0))
        workspace = (
            kernel_round_dir(Path(deps.run_dir), macro_cycle, round_no)
            if slot == pm.KERNEL_SLOT_KEY
            else domain_round_dir(Path(deps.run_dir), slot, macro_cycle, round_no)
        )
        brief = json.loads((workspace / BRIEF_FILE_NAME).read_text(encoding="utf-8"))
        record = read_spawn_record(workspace)
        if not isinstance(brief, dict) or record is None:
            return None
        result_path = Path(str(record.get("result_path") or ""))
        if not result_path.is_file():
            return None
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if not isinstance(result, dict):
            return None
        if verify_domain_result(brief, result):
            return None
```

**本点源码**　`src/tuner/executors/domain.py` 第 1625～1626 行

```python
    except Exception:  # noqa: BLE001 — 降级失败就走原异常
        return None
```

### J10　降级成功究竟证明了什么

**校验与判断**　按条件跳过、重试、继续或改走其他路径。

只要求能拿到任务书、启动记录、存在且可解析的结果和通用验收。提案重新计数失败可记零，清理与回收仅尽力执行。该分支未自行重新确认进程退场、专用安装核验、用量核对和后置验证。看到 degraded_collect 时，不能把成功状态当成所有步骤都已通过。

**本点源码**　`src/tuner/executors/domain.py` 第 1572～1599 行

```python
        brief = json.loads((workspace / BRIEF_FILE_NAME).read_text(encoding="utf-8"))
        record = read_spawn_record(workspace)
        if not isinstance(brief, dict) or record is None:
            return None
        result_path = Path(str(record.get("result_path") or ""))
        if not result_path.is_file():
            return None
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if not isinstance(result, dict):
            return None
        if verify_domain_result(brief, result):
            return None
        try:
            good, rejected = load_result_proposals(workspace, result)
        except Exception:  # noqa: BLE001 — 提案面只影响计数，不拦降级收账
            good, rejected = [], []
        reason = f"{type(exc).__name__}: {exc}"
        run_rel = _rel(deps, result_path)
        # 收账的"返回时世界干净"纪律在降级路径同样成立：清理/收割都做
        # best-effort（崩溃点很可能就在这里，再来一次失败也不再升级）。
        try:
            _cleanup_model_services(brief, deps.run_dir)
        except Exception:  # noqa: BLE001 — 清理失败降级，不拦降级收账
            pass
        try:
            reaped = reap_by_mark(str(record.get("reap_mark") or ""))
        except Exception:  # noqa: BLE001 — 收割失败只影响 reaped_pids 读数
            reaped = []
```

**本点源码**　`src/tuner/executors/domain.py` 第 1613～1626 行

```python
        return succeeded(
            artifacts=[artifact(run_rel, "domain_result")],
            metrics={
                "status": result.get("status"),
                "proposals": len(good),
                "proposals_rejected": rejected,
                "reaped_pids": reaped,
                "pid": record.get("pid"),
                "degraded_collect": reason,
            },
            evidence=[{"path": run_rel, "fields": ["status", "proposals"]}],
        )
    except Exception:  # noqa: BLE001 — 降级失败就走原异常
        return None
```

## K　可选的阶段后置验证与清理

这是本次角色调用的精度或性能检查，和全链结束后的 FINAL_BENCH 分开。仅列宿主如何派单、控制部署、读回结果、比较和清理。测量不通过、测量无法执行、测量后无法证明服务已停，三者的后果不同。

|编号|检查或动作|主要影响|
|---|---|---|
|K01|创建后置任务，区分无候选和目标冻结错误|可使本项后置验证失败，清理无法确认时还可能阻塞|
|K02|锁定要验证的输入文件|可使本项后置验证失败，清理无法确认时还可能阻塞|
|K03|验证任务何时插入主流程|暂不推进，持续等待可能停滞或耗尽调度次数|
|K04|恢复后置验证时是否存在另一个写入者|命中特定条件时可一次中断整次运行|
|K05|验证时间不足或配置越界|可使本项后置验证失败，清理无法确认时还可能阻塞|
|K06|快照可否变成实际起服参数|可使本项后置验证失败，清理无法确认时还可能阻塞|
|K07|已经安装文件却同时改了服务参数或环境|可使本项后置验证失败，清理无法确认时还可能阻塞|
|K08|部署后置验证服务|可使本项后置验证失败，清理无法确认时还可能阻塞|
|K09|冻结测量请求、运行目录与控制文件|可使本项后置验证失败，清理无法确认时还可能阻塞|
|K10|复用还是重新发起测量|可使本项后置验证失败，清理无法确认时还可能阻塞|
|K11|收回的任务摘要、会话和日志|可使本项后置验证失败，清理无法确认时还可能阻塞|
|K12|原生证据和冻结负载一致性|可使本项后置验证失败，清理无法确认时还可能阻塞|
|K13|性能窗口、单位与精度全量|可使本项后置验证失败，清理无法确认时还可能阻塞|
|K14|测量通过却没有可比收益|有可继续的分支，可能损失信息或留下偏差|
|K15|测量后的资源清理和结果保存|命中特定条件时可一次中断整次运行|
|K16|后置任务失败有没有否决原 Kernel 结果|按条件跳过、重试、继续或改走其他路径|
|K17|旧协议恢复的特殊行为|暂不推进，持续等待可能停滞或耗尽调度次数|

### K01　创建后置任务，区分无候选和目标冻结错误

**校验与判断**　可使本项后置验证失败，清理无法确认时还可能阻塞。

启用精度或性能后置验证才有本节。先按超时、拒收、无候选等记录退出原因。只有本次验收成功且恰好一份提案才冻结目标。冻结失败写 target_error，验证项目记失败。未给候选且无目标错误时写 skipped_no_candidate，任务可标成功，不能算测量通过。

**本点源码**　`src/tuner/executors/domain.py` 第 1799～1827 行

```python
        result = _collect_terminal(deps, params, workspace, brief_path, brief, record,
                                   pid, result_path, deadline_epoch, supervised, False,
                                   cleaned=True)
        metrics = result.metrics
        status = metrics.get("status")
        if metrics.get("lease_expired") or (metrics.get("kernel_exit") or {}).get("reason") == "timeout":
            terminal = "timeout"
        elif metrics.get("validation_errors") or metrics.get("result_unparseable") or (
            metrics.get("proposals_rejected") and not metrics.get("proposals")
        ):
            terminal = "delivery_rejected"
        elif result.ok and status in {"completed", "partial", "exhausted"} and not metrics.get("proposals"):
            terminal = "no_candidate"
        else:
            terminal = status or "failed"
        target = {}
        if verification.get("protocol") and result.ok and metrics.get("proposals") == 1:
            from tuner.executors.post_run_target import freeze

            try:
                target["target"] = freeze(deps.run_dir.resolve(), brief_path.resolve(), result_path.resolve())
            except (OSError, ValueError, KeyError, TypeError, IndexError, StopIteration) as exc:
                target["target_error"] = str(exc)
        metrics["post_run_book"] = {**verification, **target, "run_id": extra.get("run_id", deps.run_dir.name),
                                    "invocation_id": record["reap_mark"], "slot": slot,
                                    "terminal": terminal, "agent_status": status,
                                    "delivery_refs": [entry["path"] for entry in result.artifacts
                                                      if result.ok and entry.get("path")]}
        return result
```

**本点源码**　`src/tuner/executors/post_run_verifier.py` 第 284～292 行

```python
    if metrics is None:
        started = time.monotonic()
        metrics = {"protocol": PROTOCOL, "invocation_id": book["invocation_id"],
                   "slot": book.get("slot"), "test": item}
        if not book.get("target"):
            if book.get("target_error"):
                metrics.update(status="failed", detail=book["target_error"])
            else:
                metrics.update(status="skipped_no_candidate", detail="No accepted delivery to verify")
```

**本点源码**　`src/tuner/executors/post_run_verifier.py` 第 158～165 行

```python
def _execution_result(root, marker, metrics):
    refs = [marker.relative_to(root).as_posix(), *metrics.get("evidence_refs", [])]
    artifacts = [artifact(ref, "post_run_evidence") for ref in refs]
    if metrics["status"] in {"succeeded", "skipped_no_candidate"}:
        return succeeded(metrics=metrics, artifacts=artifacts)
    result = failed(metrics.get("detail", metrics["status"]), f"verification_{metrics['status']}", metrics=metrics)
    result.artifacts = artifacts
    return result
```

### K02　锁定要验证的输入文件

**校验与判断**　可使本项后置验证失败，清理无法确认时还可能阻塞。

检查结果状态、单份提案路径、配方、工作区和 bench_spec 摘要。有文件变更还必须把安装回执纳入冻结输入。任一文件越界、缺失、改动，或者规格与任务书不符，都会使目标冻结或复读失败。这里按文件字节计算，重新排版也可能影响。

**本点源码**　`src/tuner/executors/post_run_target.py` 第 16～54 行

```python
def bound_path(root, name):
    path = (root / name).resolve(strict=True)
    if not path.is_relative_to(root):
        raise ValueError(f"Verification input escapes its workspace: {name}")
    return path


def document(root, name):
    return json.loads(bound_path(root, name).read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(root, brief_path, result_path):
    workspace = brief_path.parent.resolve()
    result = document(workspace, str(result_path))
    (proposal_ref,) = result["proposals"]
    brief = document(root, str(brief_path))
    recipe = bound_path(root, brief["baseline_reference"]["launch"]["recipe_ref"])
    spec = bound_path(root, "bench_spec.json")
    workload = (brief["measurement_protocol"].get("bench_protocol") or {}).get("spec_file") or {}
    if workload.get("sha256") and workload["sha256"] != sha(spec):
        raise ValueError("Verification workload differs from the frozen brief")
    refs = {p.relative_to(root).as_posix(): sha(p) for p in
            (brief_path, result_path, bound_path(workspace, proposal_ref), recipe, spec)}
    proposal = document(workspace, proposal_ref)
    if result.get("status") not in {"completed", "partial"}:
        raise ValueError("Verification target requires an accepted positive result")
    if proposal["kind"] == "config_snapshot" and proposal["change"]["files"]:
        evidence = bound_path(workspace, str(bound_path(root, brief["process"]["evidence_dir"])))
        receipt_path = evidence / "workflow/runtime-install.json"
        if not receipt_path.is_file():
            raise ValueError(
                "kernel delivery has file changes but workflow/runtime-install.json is missing"
            )
        receipt = bound_path(evidence, "workflow/runtime-install.json")
        refs[receipt.relative_to(root).as_posix()] = sha(receipt)
```

**本点源码**　`src/tuner/executors/post_run_target.py` 第 263～276 行

```python
def load(root, workspace, target, lease_seconds):
    for ref, digest in target["files"].items():
        if sha(bound_path(root, ref)) != digest:
            raise ValueError(f"Accepted delivery input changed: {ref}")
    brief = document(root, target["brief"])
    resolved = document(root, target["recipe"])
    result = document(root, target["result"])
    agent_workspace = bound_path(root, target["brief"]).parent
    proposal = document(agent_workspace, target["proposal"])
    grant = copy.deepcopy(brief["resource_grant"])
    grant["lease_window_s"] = None
    plan = from_resolved(resolved, host=grant["nodes"][0]["host"], workspace=str(workspace / "nodes"),
                         lease_seconds=lease_seconds)
    payloads = {}
```

### K03　验证任务何时插入主流程

**执行与异常**　暂不推进，持续等待可能停滞或耗尽调度次数。

在同一轮按尝试 ID 和测试项目查记录。已有真正完成或失败的项目不重复，dead_holder 例外。正在执行则等，队列中则复用。真实验证有目标时还要申请服务和端口。验证结束后原 collect 如果失败，仍可能按原错误阻塞。

**本点源码**　`src/tuner/coordinator.py` 第 421～423 行

```python
        report = self.reconciler.run()
        if self._post_run_pending(outcome):
            return outcome
```

**本点源码**　`src/tuner/coordinator.py` 第 1524～1530 行

```python
            self._emit_kernel_attempt_event(task, result)
            if (result.metrics or {}).get("post_run_book") and self._post_run_pending(outcome):
                return "yield"
            if result.status == "blocked":
                # 资源被占用：本 tick 跳过，下一 tick 重试
                outcome.detail = result.error or "资源占用，推迟执行"
                return "yield"
```

**本点源码**　`src/tuner/coordinator.py` 第 1583～1623 行

```python
        if not pm.is_domain_phase(self.machine.phase):
            return False
        rows = self.store.tasks_by_round(self.machine.round_no)
        item_rows: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for row in rows:
            if row["kind"] == KIND:
                params = Task.from_row(row).params
                key = (params["book"]["invocation_id"], params["item"])
                item_rows.setdefault(key, []).append(row)
        for row in rows:
            if row["kind"] != "domain.collect":
                continue
            metrics = self.store.task_metrics(row["task_id"])
            book = metrics.get("post_run_book")
            if not book:
                continue
            for item in book["enabled"]:
                matches = item_rows.get((book["invocation_id"], item), [])
                if any(r["state"] in {"succeeded", "failed"} and r.get("error_class") != "dead_holder"
                       for r in matches):
                    continue
                if outcome is None:
                    return True
                queued = next((r for r in matches if r["state"] == "queued"), None)
                if any(r["state"] == "running" for r in matches):
                    outcome.progressed = True
                    return True
                real = book.get("protocol") == PROTOCOL
                timeout = TASK_LEDGER_LIMIT if real else 100
                resources = ["service", "port"] if real and book.get("target") else []
                if queued:
                    task = Task.from_row(queued)
                else:
                    task = self._plan_context(self.machine.phase, self.machine.round_no, {}).task(
                        KIND, {"book": book, "item": item}, resources=resources,
                        side_effects=["post_run_verification"], timeout_sec=timeout)
                    if not self.dispatcher.submit(task):
                        return True
                task.side_effects = ("post_run_verification",)
                task.requires_resources = resources
                task.timeout_sec = timeout
```

**本点源码**　`src/tuner/coordinator.py` 第 1636～1642 行

```python
            if (outcome is not None and row["state"] == "failed"
                    and Task.from_row(row).params.get("spawn_attempt")
                    == self._read_domain_state(outcome.round_no).get("spawn_attempts")
                    and row["task_id"] not in (self._unblock_stale_ids() or set())
                    and self._apply_task_failure(outcome, row["kind"], row["error"], metrics)):
                return True
        return False
```

### K04　恢复后置验证时是否存在另一个写入者

**校验与判断**　命中特定条件时可一次中断整次运行。

验证目录按调用编号摘要前 24 位建立。原任务书不同、旧部署后端仍有记录、没有项目结果但旧标记进程还活着都会要求先处理。读取、初始化、持久化异常逃出真实验证也按无法确认清理处理。

**本点源码**　`src/tuner/executors/post_run_verifier.py` 第 266～283 行

```python
    book, item = context.task.params["book"], context.task.params["item"]
    root = deps.run_dir.resolve()
    workspace = root / "post-run-verification" / hashlib.sha256(book["invocation_id"].encode()).hexdigest()[:24]
    workspace.mkdir(parents=True, exist_ok=True)
    brief = workspace / "brief.json"
    if brief.exists() and read(brief) != book:
        return _cleanup_pending(workspace, ValueError("Verification task book differs from its original invocation"))
    if not brief.exists():
        atomic_write_json(brief, book)
    marker = workspace / f"{item}.json"
    deployment = CandidateDeployment(root, workspace, book)
    if (workspace / "deployment/service.json").is_file():
        return _cleanup_pending(workspace, ValueError("Existing verification uses the previous deployment backend"))
    metrics = read(marker)
    if metrics is None and _marked_processes(book):
        # The previous SDK may still be writing to the original runtime. Never
        # launch a competing writer or kill its clients before reconciliation.
        return _cleanup_pending(workspace, ValueError("Previous SDK invocation is still alive"))
```

**本点源码**　`src/tuner/executors/post_run_verifier.py` 第 335～345 行

```python
def execute(context, deps):
    if context.task.params["book"].get("protocol") == PROTOCOL:
        try:
            return _execute_real(context, deps)
        except Exception as exc:
            # An unreadable receipt or failure to persist a terminal result
            # must never be interpreted by the dispatcher as a clean handoff.
            result = blocked(f"Verification state cannot be reconciled: {exc}")
            result.metrics["human_required"] = "post_run_verifier_cleanup_pending"
            return result
    return _execute_legacy(context, deps)
```

**本点源码**　`src/tuner/coordinator.py` 第 1631～1635 行

```python
                if result.status == "blocked" and result.metrics.get("human_required"):
                    outcome.stop_reason = "blocked"
                    outcome.detail = result.error
                    self._record_stop("blocked", outcome.detail)
                return True
```

### K05　验证时间不足或配置越界

**校验与判断**　可使本项后置验证失败，清理无法确认时还可能阻塞。

精度默认 7200 秒、性能 1800 秒，允许 1 至 86400 整数秒。另留启动 900 秒、清理 120 秒、报告 90 秒。按全局余额和启用项目比例确定上限，保留原截止点。没有原请求且已不够收尾时直接记该项超时。

**本点源码**　`src/tuner/executors/post_run_aisbench.py` 第 15～31 行

```python
TASK_LEDGER_LIMIT = 90000  # Dispatcher backstop; evaluation uses the frozen item deadline.
DEFAULT_LIMITS = {"accuracy": 7200, "performance": 1800}
CLEANUP_RESERVE = 120
SETUP_ALLOWANCE = 900
REPORT_ALLOWANCE = 90


def limits(settings):
    values = dict(DEFAULT_LIMITS)
    for item in values:
        key = f"post_run_{item}_timeout_seconds"
        if key in settings:
            value = settings[key]
            if type(value) is not int or not 1 <= value <= 86400:
                raise ValueError(f"aisbench.{key} must be an integer in 1..86400")
            values[item] = value
    return values
```

**本点源码**　`src/tuner/executors/post_run_verifier.py` 第 295～311 行

```python
                now = time.time()
                remaining = context.extra.get("post_run_seconds", float("inf"))
                recipe = document(root, book["target"]["recipe"])
                settings = ais.limits(recipe["aisbench_args"])
                horizon = (sum(settings[i] for i in book["enabled"]) + ais.SETUP_ALLOWANCE
                           + len(book["enabled"]) * (ais.CLEANUP_RESERVE + ais.REPORT_ALLOWANCE))
                schedule = workspace / "deadline.json"
                hard = read(schedule)
                if hard is None:
                    hard = now + min(remaining, horizon)
                    atomic_write_json(schedule, hard)
                hard = min(hard, now + remaining)
                mode = "acc" if item == "accuracy" else "perf"
                frozen = workspace / mode / "top_input.json"
                if hard - now <= ais.CLEANUP_RESERVE + ais.REPORT_ALLOWANCE and not frozen.exists():
                    raise TimeoutError("No verification time remains after reserving cleanup")
                resolved, _, candidate, fingerprint, payloads = load(root, workspace, book["target"], horizon)
```

**本点源码**　`src/tuner/executors/post_run_verifier.py` 第 175～187 行

```python
def _item_deadline(workspace, item, book, settings, run_deadline, now):
    from tuner.executors.post_run_aisbench import CLEANUP_RESERVE, REPORT_ALLOWANCE

    path = workspace / f"{item}.deadline.json"
    saved = read(path)
    if saved is None:
        following = book["enabled"][book["enabled"].index(item) + 1:]
        available = run_deadline - now - (CLEANUP_RESERVE + REPORT_ALLOWANCE) * (1 + len(following))
        # Leave a share for the next enabled test under a tight run budget.
        share = available * settings[item] / sum(settings[i] for i in [item, *following])
        saved = min(now + settings[item], now + share)
        atomic_write_json(path, saved)
    return min(saved, run_deadline - CLEANUP_RESERVE - REPORT_ALLOWANCE)
```

### K06　快照可否变成实际起服参数

**校验与判断**　可使本项后置验证失败，清理无法确认时还可能阻塞。

单服务不得省掉基线必要参数、产生歧义的重复选项、非法键值或擅改主机、外部模型名、模型及配置。端口只在与冻结端点一致的特例放行。多服务不能只靠一张全局表改各实例。设备绑定变量有专门保护。

**本点源码**　`src/tuner/executors/post_run_target.py` 第 82～125 行

```python
def _launch_flags(argv, baseline, flags):
    """Retain the trusted executable/model and unchanged arguments byte-for-byte."""
    if flags == baseline:
        return list(argv)
    if not set(baseline) <= set(flags):
        raise ValueError("Candidate launch omits frozen baseline flags")
    remaining = dict(flags)
    output = []
    i = 0
    while i < len(argv):
        token = argv[i]
        i += 1
        if not token.startswith("--"):
            output.append(token)
            continue
        key = token[2:].split("=", 1)[0]
        original = [token]
        if "=" not in token and i < len(argv) and not argv[i].startswith("--"):
            original.append(argv[i])
            i += 1
        if key not in remaining:
            if key in flags:
                raise ValueError(f"Ambiguous repeated launch flag: {key}")
            output.extend(original)
        elif remaining[key] == baseline.get(key):
            remaining.pop(key)
            output.extend(original)
        else:
            output.extend(_flag(key, remaining.pop(key)))
    for key, value in remaining.items():
        output.extend(_flag(key, value))
    return output


def _flag(key, value):
    if not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]*", key):
        raise ValueError(f"Unsupported flag: {key}")
    if value is True:
        return [f"--{key}"]
    if value is False:
        return []
    if value is None:
        raise ValueError(f"Ambiguous value for --{key}")
    return [f"--{key}={json.dumps(value) if isinstance(value, (list, dict)) else value}"]
```

**本点源码**　`src/tuner/executors/post_run_target.py` 第 128～150 行

```python
def _snapshot_plan(plan, brief, change):
    base = brief["baseline_reference"]["effective_config"]
    flags = change["serving_flags"]
    for warning in binding_warnings(base["env"], change["env"], "后置验证"):
        logging.getLogger(__name__).warning("%s", warning)
    # Keep node-specific bindings in the plan even when a snapshot is sparse.
    env = {k: v for k, v in change["env"].items() if k not in PROTECTED_ENV}
    base_env = {k: v for k, v in base["env"].items() if k not in PROTECTED_ENV}
    if len(plan["services"]) != 1:
        if flags != base["serving_flags"] or env != base_env:
            raise ValueError("Multi-service config_snapshot needs explicit per-service changes")
        return
    service = plan["services"][0]
    endpoint = plan["endpoint"]
    for key in {"port", "host", "served-model-name", "model", "config"}:
        if flags.get(key) != base["serving_flags"].get(key):
            if key != "port" or str(flags[key]) != str(endpoint["port"]):
                raise ValueError(f"Candidate changes frozen endpoint or model via --{key}")
    service["argv"] = _launch_flags(service["argv"], base["serving_flags"], flags)
    if env != base_env:
        node = next(n for n in plan["nodes"] if n["id"] == service["node"])
        node["env"] = {k: v for k, v in node.get("env", {}).items() if k not in base_env}
        service["env"] = {**{k: v for k, v in service.get("env", {}).items() if k not in base_env}, **env}
```

### K07　已经安装文件却同时改了服务参数或环境

**校验与判断**　可使本项后置验证失败，清理无法确认时还可能阻塞。

这是安装后才会出现的额外限制。带文件时 serving_flags 和 env 都要与原任务书完整相同，否则即使安装已成功也拒绝这项复测。再次核实已安装交付并按授权检查部署主机、卡和端口。该项失败不会自动回滚源码。

**本点源码**　`src/tuner/executors/post_run_target.py` 第 256～260 行

```python
def _verify_installed_delivery(context, result, proposal):
    """Read-only verification shared with kernel runtime installation."""
    from domain_agents.kernel import runtime_install

    runtime_install.verify_installed(context, result, proposal)
```

**本点源码**　`src/tuner/executors/post_run_target.py` 第 280～289 行

```python
    elif proposal["kind"] == "config_snapshot":
        _snapshot_plan(plan, brief, proposal["change"])
        if proposal["change"]["files"]:
            if (proposal["change"]["serving_flags"] != brief["baseline_reference"]["effective_config"]["serving_flags"]
                    or proposal["change"]["env"] != brief["baseline_reference"]["effective_config"]["env"]):
                raise ValueError("Installed file delivery cannot change its frozen launch environment")
            from domain_agents.kernel.context import KernelContext

            context = KernelContext.from_brief(brief, root)
            _verify_installed_delivery(context, result, proposal)
```

**本点源码**　`src/tuner/executors/post_run_target.py` 第 294～309 行

```python
    plan = validate_plan(plan, grant)
    resolved["deployment"] = plan
    if adapter is None and proposal["kind"] == "pd_parameter_delta":
        # Archived argv is a shell payload, not a vLLM argv. Recover any explicit
        # output capacity from the exact rendered command, clamped by the recipe.
        caps = [int(n) for files in payloads.values() for name, content in files.items() if name.endswith(".sh")
                for n in re.findall(r"--max-model-len(?:=|[ \t]+)['\"]?([0-9]+)\b", content)]
        if caps:
            resolved["serve_args"]["max_model_len"] = min(caps)
    endpoint = plan["endpoint"]
    resolved["aisbench_args"].update(host=endpoint["host"], port=endpoint["port"], model_name=endpoint["model"])
    if proposal["kind"] == "config_snapshot" and len(plan["services"]) == 1:
        flags = proposal["change"]["serving_flags"]
        if "max-model-len" in flags:
            resolved["serve_args"]["max_model_len"] = int(flags["max-model-len"])
    return resolved, grant, proposal["id"], fingerprint(proposal), payloads
```

**本点源码**　`src/domain_agents/common/model_service/plan.py` 第 226～243 行

```python
        if interconnect.get("hccl") is not None:
            text(interconnect["hccl"], "interconnect.hccl")
    layers(plan)
    if grant is not None:
        granted = {n["host"]: set(n["cards"]) for n in grant["nodes"]}
        assigned = {}
        for node in nodes:
            host = node["host"]
            if host not in granted or not set(node["cards"]) <= granted[host]:
                raise PlanError("deployment host/cards exceed resource_grant")
            if set(node["cards"]) & assigned.get(host, set()):
                raise PlanError("node bindings overlap physical cards")
            assigned.setdefault(host, set()).update(node["cards"])
            if not set(node["ports"]) <= set(grant["service_ports"].get(host, [])):
                raise PlanError("deployment ports exceed resource_grant")
        if assigned != granted:
            raise PlanError("deployment must cover the granted hosts/cards")
    return plan
```

### K08　部署后置验证服务

**执行与异常**　可使本项后置验证失败，清理无法确认时还可能阻塞。

准备输入、绑定环境、创建运行目录和启动任务都可能失败。已派过测量却找不到原部署请求、已有任务对应服务消失、部署不 READY、服务登记不归当前任务或服务 ID 不符，均使测量不能继续。

**本点源码**　`src/tuner/executors/post_run_deployment.py` 第 35～79 行

```python
    def _prepare(self, resolved, payloads, connector, deadline):
        plan, bindings, config, assets = post_run_deploy_plan.prepare(
            self.root, resolved, payloads, connector, self.task)
        plan['execution']['startup_timeout_seconds'] = min(
            plan['execution']['startup_timeout_seconds'], max(1, math.floor(deadline - time.monotonic())))
        self.directory.mkdir(parents=True, exist_ok=True)
        config['tasks'][self.task]['task_root'] = str(self.delivery)
        atomic_write_json(self.config, config)
        # Local preparations may be retried before publishing; never reuse a partial bundle.
        preparation = self.directory / f'prepare-{token_hex(6)}'
        inputs = self._request(deadline, 'prepare-inputs', {
            'stage': 'deploy', 'destination': str(preparation / 'prepared'), 'deployment': plan, 'bindings': bindings,
        })
        archive = preparation / 'runtime.zip'
        digest = self._request(deadline, 'package-runtime', {'destination': str(archive)})['runtime_package']['runtime_sha256']
        sources = {'plan': inputs['plan'], 'bindings': inputs['bindings'], 'runtime_sha256': digest}
        review_dir = preparation / 'review'
        self._request(deadline, 'draft-review', {**sources, 'destination': str(review_dir)})
        review_path = review_dir / 'review.json'
        # Approval is scoped to the already accepted and validated delivery (load()).
        review = ais.read(review_path)
        approved = preparation / 'review-approved.json'
        atomic_write_json(approved, {**review, 'status': 'APPROVED', 'evidence_refs': [sources['plan']]})
        frozen = self._request(deadline, 'freeze-inputs', {
            **sources, 'review': str(approved), 'destination': str(preparation / 'frozen'),
        })['input_bundle']
        identity = {'task_ref': self.task, 'runtime_sha256': digest, 'bundle_sha256': frozen['sha256']}
        upload = {**identity, 'input_directory': frozen['path'], 'runtime_archive': str(archive)}
        ready = self._request(deadline, 'check-ready', upload)
        if ready.get('readiness', {}).get('status') != 'READY_FOR_HOST_PREFLIGHT':
            raise ValueError(f'AISBench candidate readiness failed: {ready.get("readiness")}')
        post_run_deploy_plan.stage_assets(assets, timeout=max(0.01, deadline - time.monotonic()))
        self._request(deadline, 'publish-task', upload)
        atomic_write_json(self.directory / 'start-task.json', {**identity, 'nonce': token_hex(32)})

    def _start_runtime(self, deadline):
        startup = self.directory / 'start-task.json'
        if not (self.runtime / '.runtime' / 'launch-identity.json').exists():
            self._command(deadline, 'start-task', '--request', str(startup))
        status = self._status(deadline)
        if status['task_state'] != 'NEW' or status.get('operation_id'):
            raise ValueError('Expected an empty AISBench candidate deployment runtime')
        atomic_write_json(self.order, {'task_ref': self.task, 'plan_ref': ais.read(startup)['bundle_sha256'],
                                       'expected_version': status['task_version'], 'request_id': 'candidate-deploy',
                                       'wait_ms': 0})
```

**本点源码**　`src/tuner/executors/post_run_deployment.py` 第 84～108 行

```python
        deadline = time.monotonic() + min(SETUP_ALLOWANCE, deadline_epoch - time.time() - CLEANUP_RESERVE)
        if not self.order.exists():
            if existing:
                raise ValueError('Original AISBench candidate deployment has no deploy request')
            if not (self.directory / 'start-task.json').exists():
                self._prepare(resolved, payloads, connector, deadline)
            self._start_runtime(deadline)
        state = self._status(deadline)
        if state['task_state'] == 'NEW' and not state.get('operation_id'):
            if existing:
                raise ValueError('Interrupted evaluation no longer has its original candidate service')
            self._command(deadline, 'deploy', '--request', str(self.order))
            state = self._status(deadline)
        while state.get('operation_id'):
            wait = max(0, min(1000, int((deadline - time.monotonic() - 0.5) * 1000)))
            self._command(deadline, 'wait-event', '--task-ref', self.task, '--after-seq', str(state['next_cursor']),
                          '--wait-ms', str(wait))
            state = self._status(deadline)
        if state['task_state'] != 'READY':
            raise ValueError(f'AISBench candidate deployment ended in {state["task_state"]}')
        service = ais.read(self.runtime / 'service.json') or {}
        if (service.get('ownership') != 'owned' or service.get('task_id') != self.task
                or service.get('service_id') != state['service_id']):
            raise ValueError('AISBench did not register the original candidate service')
        return {'session_id': service['service_id'], 'service': service, 'deadline_epoch': deadline_epoch}
```

**本点源码**　`src/tuner/executors/post_run_verifier.py` 第 318～325 行

```python
                state = deployment.ready(resolved, payloads, connector, deadline_epoch=hard, existing=frozen.exists())
                metrics["service_session"] = state["session_id"]
                deadline = _item_deadline(workspace, item, book, settings, hard, time.time())
                metrics.update(_measure(root, workspace, book, item, resolved, state, deadline))
            except Exception as exc:
                metrics.update(status="timeout" if isinstance(exc, TimeoutError) else "failed", detail=str(exc))
        metrics["elapsed_sec"] = round(time.monotonic() - started, 2)
        atomic_write_json(marker, metrics)  # Persist the outcome before any cleanup side effect.
```

### K09　冻结测量请求、运行目录与控制文件

**校验与判断**　可使本项后置验证失败，清理无法确认时还可能阻塞。

已存在请求必须是支持的协议、属于原服务并与冻结输入一致。新请求须通过 AISBench 输入检查。交付目录、控制节点、运行目录不能越界，绑定不能变。派发或恢复使用不一致的文件会使该项失败。

**本点源码**　`src/tuner/executors/post_run_aisbench.py` 第 34～70 行

```python
def prepare(root, workspace, book, item, resolved, state, deadline):
    mode = "acc" if item == "accuracy" else "perf"
    folder = workspace / mode
    folder.mkdir(exist_ok=True)
    top = folder / "top_input.json"
    if (folder / "aisbench-task.json").exists():
        raise ValueError("This verification used the previous AISBench contract; do not resume it on this version")
    frozen = ais.read(top)
    if frozen is not None:
        receipt = ais.read(folder / "service.json") or {}
        if receipt.get("session_id") != state["session_id"]:
            raise ValueError("Interrupted AISBench task belongs to a different candidate service")
        if receipt.get("request_sha256") != fingerprint(frozen):
            raise ValueError("Frozen verification request changed")
        request = frozen
    else:
        spec = document(root, "bench_spec.json")["perf"]
        acc = None
        if mode == "perf" and "verification_concurrency" in resolved:
            spec = {**spec, "concurrency": resolved["verification_concurrency"]}
        if mode == "acc":
            baseline = ais.read(root / ais.ACCURACY_PATH)
            acc = {"concurrency": int(spec["concurrency"])}
            if baseline and baseline.get("baseline_protocol") == ais.PROTOCOL:
                acc["max_out_len"] = baseline["max_out_len"]
        task_id = ("va" if mode == "acc" else "vp") + hashlib.sha256(book["invocation_id"].encode()).hexdigest()[:16]
        request = ais._request(root, mode, resolved, {"id": state["session_id"]}, task_id=task_id,
                               delivery=workspace, spec=spec, accuracy_load=acc,
                               timeout_seconds=max(1, math.floor(deadline - time.time())),
                               service_prefix="candidate")
        request["evaluation"]["service"] = {key: state["service"][key]
                                            for key in ("service_id", "endpoint", "model", "health_path")}
        from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.top_input import validate

        checked = validate(request)
        if not checked["valid"]:
            raise ValueError(f"Invalid verification AISBench task: {checked['issues']}")
```

**本点源码**　`src/tuner/executors/post_run_aisbench.py` 第 92～128 行

```python
def _freeze(path, value):
    prior = ais.read(path)
    if prior is None:
        atomic_write_json(path, value)
    elif prior != value:
        raise ValueError(f"Frozen AISBench input changed: {path}")


def _control(root, request, *, create=False):
    task_id = request["task"]["id"]
    runtime = runtime_path(root, request)
    delivery = Path(request["deliverables"]["local_dir"]) / task_id
    config = delivery / "control.json"
    if config.resolve() != config or not delivery.is_relative_to(root) or delivery.is_relative_to(runtime.parent):
        raise ValueError("Verification AISBench delivery escaped its task directory")
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2 import environments

    control = request["task"].get("control_node", "control")
    node = request["nodes"][control]
    expected = {"tasks": {task_id: {"host": node["host"],
                                    "python": environments.node_python(request.get("envs"), control, control),
                                    "self": True,
                                    "root": str(runtime), "allowed_root": node["allowed_root"],
                                    "task_root": str(delivery)}}}
    if create:
        _freeze(config, expected)
    elif ais.read(config) != expected:
        raise ValueError("Verification AISBench control binding changed")
    return config


def runtime_path(root, request):
    work = request["nodes"]["control"]["allowed_root"]
    path = Path(work) / request["task"]["id"]
    if path.resolve() != path or path.parent != root / "a":
        raise ValueError("Verification AISBench runtime escaped run directory")
    return path
```

### K10　复用还是重新发起测量

**执行与异常**　可使本项后置验证失败，清理无法确认时还可能阻塞。

已有同次调用号就只取原始结果，不再次拉起。没有调用记录却有原生运行目录时拒绝重复执行。超过测量或报告期限可超时。即使调用失败也会先尝试读取原生交付。只分析宿主派单和取件，不展开验证角色内部。

**本点源码**　`src/tuner/executors/post_run_verifier.py` 第 193～217 行

```python
    request, top, config, prepared = ais.prepare(root, workspace, book, item, resolved, state, deadline)
    calls_path = workspace / "calls.json"
    calls = read(calls_path) or []
    prefix = f"post-run:{book['invocation_id']}:{item}:"
    if any(call.startswith(prefix) for call in calls):
        # The original task is authoritative; an interrupted SDK is never relaunched.
        return ais.collect(root, request, config)
    if ais.runtime_path(root, request).exists():
        raise ValueError("Verification already has a native runtime; reconcile the original task")
    if deadline <= time.time():
        raise TimeoutError("Verification budget exhausted before AISBench launch")
    sdk_deadline = min(deadline + ais.REPORT_ALLOWANCE,
                       state.get("deadline_epoch", float("inf")) - ais.CLEANUP_RESERVE)
    if sdk_deadline <= time.time():
        raise TimeoutError("Verification item budget exhausted")
    invocation = f"{prefix}{len(calls)}"
    atomic_write_json(calls_path, [*calls, invocation])
    result = run_coroutine(_run_aisbench(workspace, root, book, invocation,
                                       max(0.01, sdk_deadline - time.time()), top, config, prepared))
    try:
        return ais.collect(root, request, config)
    except (OSError, ValueError, KeyError) as exc:
        if result.status == "timed_out":
            raise TimeoutError("AISBench verification timed out") from exc
        raise
```

### K11　收回的任务摘要、会话和日志

**校验与判断**　可使本项后置验证失败，清理无法确认时还可能阻塞。

控制文件要属于冻结任务，任务摘要、用例集合、原生日志、唯一评测操作均要一致。等待超时、任务没有到终态或原生操作 ID 对不上会拒绝。后置路径使用 pending_cleanup，允许已测完等待清理的合法状态。

**本点源码**　`src/tuner/executors/post_run_aisbench.py` 第 192～215 行

```python
def collect(root, request, config):
    mode = request["task"]["eval_mode"]
    task_id = request["task"]["id"]
    evaluation = request["evaluation"]
    if config != _control(root, request):
        raise ValueError("Verification AISBench control path differs from the frozen task")
    runtime = runtime_path(root, request)
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2 import environments

    control_id = request["task"].get("control_node", "control")
    control = dict(request["nodes"][control_id])
    control["python"] = environments.node_python(request.get("envs"), control_id, control_id)
    doc, (metrics,), refs = aisbench_baseline_result.collect_cases(
        config, time.monotonic() + REPORT_ALLOWANCE, config.parent, runtime,
        control, mode, task_id, evaluation["service"], evaluation["params"],
        retain=False, case_ids=["gpqa" if mode == "acc" else "perf"], pending_cleanup=True,
    )
    (submitted,) = [e for e in _events(runtime, task_id)
                    if e["type"] == "command.accepted" and e["data"].get("kind") == "eval"]
    (operation,) = [op for op in doc["summary"]["operations"] if op["kind"] == "eval"]
    if operation["operation_id"] != submitted["operation_id"]:
        raise ValueError("Native evaluation journal does not match the frozen work order")
    summary = config.parent / "measurement-task-summary.json"
    atomic_write_json(summary, doc)
```

**本点源码**　`src/tuner/executors/aisbench_baseline_result.py` 第 110～144 行

```python
    # 派生证据丢了 source_binding，连带把 kernel 的合法交付卡死在封条上）。
    declared_python = node.get("python")
    if (binding.get("self") is not True or binding.get("root") != str(runtime)
            or binding.get("task_root") != str(delivery) or binding.get("host") != node["host"]
            or binding.get("allowed_root") != node["allowed_root"]
            or (declared_python is not None and binding.get("python") != declared_python)):
        raise ValueError("AISBench control entry does not match the frozen task")
    while True:
        doc = _cli(config, deadline, "task-summary", "--task-ref", task_id)
        summary = doc["summary"]
        if doc.get("schema_version") != "task-summary/1" or summary["task"].get("id") != task_id:
            raise ValueError("AISBench task-summary does not match the frozen task")
        state = summary["state"]
        journal = _path(runtime, "task.jsonl")
        events = Journal(runtime, task_id).events
        # 真源＝runtime 侧 journal 与原生 results。交付根摘要由 agent 会话写，
        # 目录形态逐 run 漂移，身份与证据一律不取自它。
        completed = [event for event in events if event["type"] == "evaluation.completed"]
        # 非终态＝评测还在跑，不能把「还没有 completed 事件」当成契约违规。
        if state.get("task_state") not in _PENDING_TASK_STATES:
            break
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(
                f"AISBench task {task_id} did not reach a terminal state before the deadline"
            )
        time.sleep(min(COLLECT_POLL_INTERVAL_SEC, remaining))
    if case_ids is None:
        if len(completed) != 1:
            raise ValueError("AISBench baseline requires one evaluation case")
        case_ids = [event["data"].get("case_id") for event in completed]
    by_case = {event["data"].get("case_id"): event for event in completed}
    if (len(completed) != len(case_ids) or set(by_case) != set(case_ids)
            or state.get("task_state") not in ("EVALUATED", "CANCELLED")):
        raise ValueError("AISBench results do not match the frozen evaluation cases")
```

**本点源码**　`src/tuner/executors/aisbench_baseline_result.py` 第 162～171 行

```python
    elif pending_cleanup and state.get("task_state") == "EVALUATED" and state.get("offline") is not True:
        if state.get("source") != "get-status" or state.get("operation_id"):
            raise ValueError("AISBench evaluation has not reached its terminal state")
    else:
        if (state.get("task_state") != "CANCELLED" or state.get("operation_id")
                or state.get("offline") is not True or not events
                or events[-1]["type"] != "operation.cancelled" or events[-1]["data"].get("cleanup_status") != "VERIFIED"
                or (not pending_cleanup and next((p["status"] for p in summary["phases"]
                                                      if p["name"] == "stop-runtime"), None) != "succeeded")):
            raise ValueError("AISBench did not finish cleaning up the evaluation session")
```

### K12　原生证据和冻结负载一致性

**校验与判断**　可使本项后置验证失败，清理无法确认时还可能阻塞。

核对服务、任务、操作、证据引用及摘要，按请求逐键比较实测负载。精度的额外采样值只有符合对应默认值才可兼容，多带限样本数量字段会拒绝。历史 GLM4 的 top_p 事件发生在基线，本节只是复用同一判断。

**本点源码**　`src/tuner/executors/aisbench_baseline_result.py` 第 233～244 行

```python
def _matches_generation_kwargs(expected, actual, task):
    if not isinstance(expected, dict) or not isinstance(actual, dict):
        return expected == actual
    if any(actual.get(key) != value for key, value in expected.items()):
        return False
    if all(key in expected for key in actual):
        return True
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.tasks import SUPPORTED_TASKS

    defaults = (SUPPORTED_TASKS.get(task) or {}).get("default_generation_kwargs") or {}
    return all(key in expected or (key in defaults and value == defaults[key])
               for key, value in actual.items())
```

**本点源码**　`src/tuner/executors/aisbench_baseline_result.py` 第 247～303 行

```python
def _case_result(boundary, native_path, delivery, runtime, mode, task_id, service, params):
    """从 journal boundary + runtime 原生件验账（交付根外壳不参与）。

    boundary 的 data 块由 runtime 在 ``evaluation.completed`` 落笔——它就是
    「这次评测以什么身份跑成」的权威记录；原生 stage-result 必须逐项对上它，
    再对上派单身份（service）。boundary 缺席的字段（runtime 版本间落笔面
    漂移，真机三形态实证：evaluation_type 时有时无）不参与比对——原生件的
    同名字段与派单 mode/service 才是判定面，「缺席≠漂移」与验账纪律同源。
    """
    validity = "performance_validity" if mode == "perf" else "accuracy_validity"
    data = boundary["data"]
    if (data.get("execution_status") != "SUCCEEDED"
            or (data.get("evidence_status") is not None and data.get("evidence_status") != "COMPLETE")
            or data.get(validity) != "VERIFIED"
            or (data.get("evaluation_type") or mode) != mode):
        raise ValueError(f"AISBench {mode} evidence is not verified for the original service")
    if data.get("service_id") != service["service_id"]:
        plan = _plan_service(delivery, task_id)
        if not _same_physical_service(plan, service):
            raise ValueError(f"AISBench {mode} evidence is not verified for the original service")
    native = _read(native_path)
    if native.get("operation_id") != boundary["operation_id"] or native.get("task_id") != task_id:
        raise ValueError("AISBench evaluation summary does not match the native operation")
    # 交付摘要自带 native_status 块时，其 service_id 必须与原生件一致。外壳定位面
    # 逐 run 漂移，所以扫交付根全部 stage-result 副本，命中才参与判定。
    native_status = None
    for copy in delivery.rglob("stage-result.json"):
        try:
            block = _read(copy).get("native_status")
        except (OSError, ValueError):
            continue
        if isinstance(block, dict) and "service_id" in block:
            native_status = block
            break
    recorded = native_status.get("service_id") if isinstance(native_status, dict) else None
    if recorded not in (None, native.get("service_id")):
        raise ValueError("AISBench delivery summary contradicts its native evidence")
    checksum = sha256(native_path.read_bytes()).hexdigest()
    mismatches = [k for k in ("service_id", "case_id", "evaluation_type")
                  if data.get(k) is not None and native.get(k) != data.get(k)]
    if (checksum != data.get("result_sha256") or mismatches
            or native.get(validity) != data.get(validity)):
        raise ValueError(f"AISBench evaluation evidence does not match its native receipt"
                         f"（漂移字段：{mismatches or 'checksum/validity'}）")
    load = native["actual_load"]
    if mode == "perf":
        load = load["planned"]
    expected = {key: value for key, value in params.items() if key != "generation_kwargs"}
    if any(load.get(key) != value for key, value in expected.items()) or (mode == "acc" and "num_prompts" in load):
        raise ValueError("AISBench changed the frozen workload")
    if mode == "acc" and "generation_kwargs" in params:
        accuracy = native.get("accuracy")
        task = accuracy.get("task") if isinstance(accuracy, dict) else None
        if not _matches_generation_kwargs(params["generation_kwargs"], load.get("generation_kwargs"), task):
            raise ValueError("AISBench changed the frozen workload")
    metrics, artifacts = (_perf if mode == "perf" else _accuracy)(native, native_path, params)
    return metrics, [native_path, *artifacts]
```

### K13　性能窗口、单位与精度全量

**校验与判断**　可使本项后置验证失败，清理无法确认时还可能阻塞。

性能要求一组已核验结果、统计窗口相同、请求数至少 10 个，全部窗口还要求等于正式请求数。输出 token 吞吐须为正的有限数，单位 token/s。GPQA Diamond 必须全量 198 题、非子集、百分制 0 到 100，证据和预测须可定位。

**本点源码**　`src/tuner/executors/aisbench_baseline_result.py` 第 19～43 行

```python
def _path(root, ref):
    if not isinstance(ref, str) or not ref:
        raise ValueError("Missing AISBench artifact reference")
    path = (root / ref).resolve(strict=True)
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f"AISBench artifact is outside its task directory: {ref}")
    return path


def _perf(stage, stage_path, params):
    window = "stable" if params["steady_state"] else "total"
    (group,) = stage["performance"]["groups"]  # One model and one synthetic dataset.
    if (group.get("stage") != window or group.get("status") != "VERIFIED"
            or type(group.get("requests")) is not int or group["requests"] < MIN_STABLE_SAMPLES
            or (window == "total" and group["requests"] != params["formal_requests"])):
        raise ValueError(f"AISBench did not deliver a verified {window} window with enough requests")
    evidence_path = _path(stage_path.parent, stage["performance_evidence"]["path"])
    native = _path(evidence_path.parent, group["summary_ref"])
    value = _read(native)["Output Token Throughput"][window]
    if not isinstance(value, str) or not value.endswith(" token/s"):
        raise ValueError("AISBench output token throughput must be in token/s")
    throughput = float(value.removesuffix(" token/s"))
    if not isfinite(throughput) or throughput <= 0:
        raise ValueError("Invalid AISBench output token throughput")
    refs = [evidence_path, native]
```

**本点源码**　`src/tuner/executors/aisbench_baseline_result.py` 第 84～96 行

```python
def _accuracy(stage, stage_path, params):
    acc = stage["accuracy"]
    value = acc.get("value")
    if (acc.get("dataset") != "gpqa_diamond" or acc.get("num_samples") != 198
            or acc.get("dataset_samples") != 198 or acc.get("subset") is not False
            or acc.get("unit") != "percent" or type(value) not in {int, float} or not 0 <= value <= 100):
        raise ValueError("GPQA requires verified full-dataset results")
    evidence = _path(stage_path.parent, stage["accuracy_evidence"]["path"])
    validated = _path(evidence.parent, "validated.json")
    predictions = _path(evidence.parent, _read(validated)["predictions_ref"])
    return {"dataset": "gpqa_diamond", "accuracy_pct": value, "num_samples": 198,
            "max_out_len": params["max_out_len"],
            **accuracy_truncation_fields(acc)}, [evidence, validated, predictions]
```

**本点源码**　`src/tuner/executors/benchmark.py` 第 52 行

```python
MIN_STABLE_SAMPLES = 10
```

### K14　测量通过却没有可比收益

**校验与判断**　有可继续的分支，可能损失信息或留下偏差。

有精度数据仍要对齐数据集、输出上限、测试器题集和并发才计算百分点差。性能需要同阶段且除超时时间外的参数一致才算吞吐提升。缺差值不能当成零收益。

**本点源码**　`src/tuner/executors/post_run_aisbench.py` 第 218～235 行

```python
    if mode == "acc":
        baseline = ais.read(root / ais.ACCURACY_PATH)
        original = ais.read(root / "baseline/aisbench/acc/top_input.json")
        if (baseline and baseline.get("baseline_protocol") == ais.PROTOCOL and original
                and baseline.get("dataset") == metrics["dataset"] and baseline.get("max_out_len") == metrics["max_out_len"]
                and original["evaluation"]["tester"]["datasets"] == evaluation["tester"]["datasets"]
                and original["evaluation"]["params"].get("concurrency") == evaluation["params"].get("concurrency")):
            metrics["accuracy_delta_pp"] = metrics["accuracy_pct"] - baseline["accuracy_pct"]
    else:
        baseline = ais.read(root / ais.PERF_PATH)
        original = ais.read(root / "baseline/aisbench/perf/top_input.json")
        measured = evaluation["params"]
        if (baseline and baseline.get("baseline_protocol") == ais.PROTOCOL
                and baseline.get("metric_stage") == metrics["metric_stage"] and original
                and {k: v for k, v in original["evaluation"]["params"].items() if k != "timeout_seconds"}
                == {k: v for k, v in measured.items() if k != "timeout_seconds"}):
            metrics["throughput_delta_pct"] = 100 * (metrics["throughput_median"] / baseline["throughput_median"] - 1)
    return metrics
```

### K15　测量后的资源清理和结果保存

**执行与异常**　命中特定条件时可一次中断整次运行。

先写测量结果，再清理原生任务与标记进程，最后一项才停止候选部署。身份不明、仍有活动操作、缺少清理或运行时退出凭证、进程残留、结果写坏均可能要求人工处理。普通测量失败只写验证项目状态。清理问题会拦住切换。

**本点源码**　`src/tuner/executors/post_run_verifier.py` 第 322～344 行

```python
            except Exception as exc:
                metrics.update(status="timeout" if isinstance(exc, TimeoutError) else "failed", detail=str(exc))
        metrics["elapsed_sec"] = round(time.monotonic() - started, 2)
        atomic_write_json(marker, metrics)  # Persist the outcome before any cleanup side effect.
    try:
        _finish_item(workspace, root, book, item, deployment, metrics)
    except Exception as exc:
        return _cleanup_pending(workspace, exc)
    metrics["cleanup_confirmed"] = True
    atomic_write_json(marker, metrics)
    return _execution_result(root, marker, metrics)


def execute(context, deps):
    if context.task.params["book"].get("protocol") == PROTOCOL:
        try:
            return _execute_real(context, deps)
        except Exception as exc:
            # An unreadable receipt or failure to persist a terminal result
            # must never be interpreted by the dispatcher as a clean handoff.
            result = blocked(f"Verification state cannot be reconciled: {exc}")
            result.metrics["human_required"] = "post_run_verifier_cleanup_pending"
            return result
```

**本点源码**　`src/tuner/executors/post_run_verifier.py` 第 228～258 行

```python
def _reap_verifier(workspace, book):
    from tuner.executors.domain import reap_by_mark

    if (workspace / "calls.json").exists():
        # Do this only after the native runtime's durable cleanup is confirmed.
        reap_by_mark(_reap_mark(book))
        if _marked_processes(book):
            raise ValueError("A previous verifier process is still alive")


def _finish_item(workspace, root, book, item, deployment, metrics):
    from tuner.executors import post_run_aisbench as ais

    mode = "acc" if item == "accuracy" else "perf"
    request = read(workspace / mode / "top_input.json")
    if request is not None:
        ais.cleanup(root, request)
        metrics["aisbench_cleanup"] = "verified"
        evidence = [workspace / mode / name for name in ("top_input.json", "prepare-inputs.json")]
        runtime = ais.runtime_path(root, request)
        delivery = workspace / request["task"]["id"]
        evidence.extend([runtime / "task.jsonl", delivery / "control.json", delivery / "measurement-task-summary.json"])
        existing = metrics.get("evidence_refs", [])
        metrics["evidence_refs"] = list(dict.fromkeys([
            *existing, *(p.relative_to(root).as_posix() for p in evidence if p.is_file()),
        ]))
    _reap_verifier(workspace, book)
    if item == book["enabled"][-1]:
        deployment.stop()
        metrics["deployment_cleanup"] = "verified"
    (workspace / "cleanup-pending.json").unlink(missing_ok=True)
```

**本点源码**　`src/tuner/executors/post_run_aisbench.py` 第 149～189 行

```python
def cleanup(root, request):
    """Cancel only the original eval task and confirm its runtime stopped.

    Control and tester are bound to the orchestrator's filesystem by _request.
    A launch receipt without process identity is ambiguous; keep the handoff held.
    """
    runtime = runtime_path(root, request)
    control = runtime / ".runtime"
    task_id = request["task"]["id"]
    launch = ais.read(control / "launch-receipt.json")
    identity = ais.read(control / "launch-identity.json")
    process = ais.read(control / "process.json")
    if (launch is None and process is None and identity is None
            and not (runtime / "task.jsonl").exists() and not (runtime / "state.json").exists()):
        return
    if not process or not identity or identity.get("task_id") != task_id or identity.get("node_root") != str(runtime):
        raise ValueError("AISBench launch identity is unknown")
    config = _control(root, request)
    deadline = time.monotonic() + CLEANUP_RESERVE
    status = _cli(config, deadline, "get-status", "--task-ref", task_id)
    if status.get("task_id") != task_id:
        raise ValueError("AISBench cleanup status belongs to another task")
    if status.get("operation_id"):
        raise ValueError("AISBench operation is still active; wait for its native deadline and resume")
    if status.get("offline") is True:
        if status.get("runtime") != "STOPPED" or not _recorded_cleanup(runtime, task_id):
            raise ValueError("AISBench runtime disappeared without a verified cleanup receipt")
        return
    if status["task_state"] != "CANCELLED" and not _recorded_cleanup(runtime, task_id):
        cancel = config.parent / "cancel-evaluation.json"
        if not cancel.is_file():
            atomic_write_json(cancel, {"task_ref": task_id, "scope": "task", "wait_ms": 10000,
                                       "request_id": "post-run-cleanup", "expected_version": status["task_version"]})
        _cli(config, deadline, "cancel", "--request", str(cancel))
    if not _recorded_cleanup(runtime, task_id):
        raise ValueError("AISBench client cleanup has not been confirmed")
    stop = config.parent / "stop-evaluation-runtime.json"
    _freeze(stop, {"task_ref": task_id, "nonce": identity["nonce"]})
    reply = _cli(config, deadline, "stop-runtime", "--request", str(stop))
    if reply.get("runtime_stopped") is not True:
        raise ValueError("AISBench runtime exit has not been confirmed")
```

**本点源码**　`src/tuner/executors/post_run_deployment.py` 第 110～140 行

```python
    def stop(self):
        from tuner.executors.post_run_aisbench import CLEANUP_RESERVE

        stopped = self.directory / 'unused-runtime-stopped.json'
        if stopped.is_file():
            return
        if not (self.runtime / '.runtime' / 'launch-identity.json').is_file():
            if self.order.exists():
                raise ValueError('AISBench candidate runtime identity disappeared')
            return
        service = ais.read(self.runtime / 'service.json')
        if service is not None:
            aisbench_release.stop(self.runtime, service, CLEANUP_RESERVE, config=self.config)
            return
        deadline = time.monotonic() + CLEANUP_RESERVE
        status = self._status(deadline)
        if status.get('operation_id'):
            raise ValueError('AISBench candidate deployment is still active')
        if status['task_state'] != 'NEW':
            # AISBench itself reports whether failed deployment rolled back.
            from tuner.executors.post_run_aisbench import _events

            events = _events(self.runtime, self.task)
            if (status['task_state'] not in {'FAILED', 'CANCELLED'} or not events
                    or events[-1]['data'].get('cleanup_status') != 'VERIFIED'):
                raise ValueError(f'AISBench candidate cleanup is unknown: {status["task_state"]}')
        identity = ais.read(self.runtime / '.runtime' / 'launch-identity.json')
        result = self._request(deadline, 'stop-runtime', {'task_ref': self.task, 'nonce': identity['nonce']})
        if result.get('runtime_stopped') is not True:
            raise ValueError('AISBench did not stop the unused candidate runtime')
        atomic_write_json(stopped, {'task_id': self.task})
```

### K16　后置任务失败有没有否决原 Kernel 结果

**校验与判断**　按条件跳过、重试、继续或改走其他路径。

普通失败或超时返回验证项失败，调度器看到已终结记录通常不再派同项。blocked 并有 human_required 才从这里直接停止。原 collect 的人工标记和失败次数仍另行判断。不能假定验证低于基线就会自动撤销安装。

**本点源码**　`src/tuner/executors/post_run_verifier.py` 第 158～172 行

```python
def _execution_result(root, marker, metrics):
    refs = [marker.relative_to(root).as_posix(), *metrics.get("evidence_refs", [])]
    artifacts = [artifact(ref, "post_run_evidence") for ref in refs]
    if metrics["status"] in {"succeeded", "skipped_no_candidate"}:
        return succeeded(metrics=metrics, artifacts=artifacts)
    result = failed(metrics.get("detail", metrics["status"]), f"verification_{metrics['status']}", metrics=metrics)
    result.artifacts = artifacts
    return result


def _cleanup_pending(workspace, exc):
    atomic_write_json(workspace / "cleanup-pending.json", {"detail": str(exc)})
    result = blocked(f"Verification cleanup is unconfirmed: {exc}")
    result.metrics["human_required"] = "post_run_verifier_cleanup_pending"
    return result
```

**本点源码**　`src/tuner/coordinator.py` 第 1599～1609 行

```python
            for item in book["enabled"]:
                matches = item_rows.get((book["invocation_id"], item), [])
                if any(r["state"] in {"succeeded", "failed"} and r.get("error_class") != "dead_holder"
                       for r in matches):
                    continue
                if outcome is None:
                    return True
                queued = next((r for r in matches if r["state"] == "queued"), None)
                if any(r["state"] == "running" for r in matches):
                    outcome.progressed = True
                    return True
```

**本点源码**　`src/tuner/coordinator.py` 第 1627～1642 行

```python
                result = self.dispatcher.execute(task, extra={"post_run_seconds": budget})
                self._progress_note(KIND, result)
                outcome.tasks.append(task.task_id)
                outcome.progressed = True
                if result.status == "blocked" and result.metrics.get("human_required"):
                    outcome.stop_reason = "blocked"
                    outcome.detail = result.error
                    self._record_stop("blocked", outcome.detail)
                return True
            if (outcome is not None and row["state"] == "failed"
                    and Task.from_row(row).params.get("spawn_attempt")
                    == self._read_domain_state(outcome.round_no).get("spawn_attempts")
                    and row["task_id"] not in (self._unblock_stale_ids() or set())
                    and self._apply_task_failure(outcome, row["kind"], row["error"], metrics)):
                return True
        return False
```

### K17　旧协议恢复的特殊行为

**执行与异常**　暂不推进，持续等待可能停滞或耗尽调度次数。

旧任务书没有当前协议时走兼容路径，检查旧标记进程、调用历史和项目文件。仍有进程先等待，有调用却没有结果可记失败，单次预算不超过 90 秒。当前标准快照明确带新协议。

**本点源码**　`src/tuner/executors/post_run_verifier.py` 第 335～338 行

```python
def execute(context, deps):
    if context.task.params["book"].get("protocol") == PROTOCOL:
        try:
            return _execute_real(context, deps)
```

**本点源码**　`src/tuner/executors/post_run_verifier.py` 第 345 行

```python
    return _execute_legacy(context, deps)
```

**本点源码**　`src/tuner/executors/post_run_verifier.py` 第 83～122 行

```python
    book = context.task.params["book"]
    item = context.task.params["item"]
    root = deps.run_dir.resolve()
    workspace = root / "post-run-verification" / hashlib.sha256(book["invocation_id"].encode()).hexdigest()[:24]
    workspace.mkdir(parents=True, exist_ok=True)
    atomic_write_json(workspace / "brief.json", book)
    marker = workspace / f"{item}.json"
    calls_path = workspace / "calls.json"
    calls = read(calls_path) or []
    if calls:
        mark = _reap_mark(book)
        reap_by_mark(mark)
        if any((_proc_environ(pid) or {}).get(ENV_REAP_MARK) == mark and _pid_alive(pid)
               for pid in _reap_candidate_pids()):
            from tuner.executors.base import blocked

            return blocked("Waiting for the previous verifier process to exit")
    if marker.exists():
        metrics = read(marker)
    else:
        prefix = f"post-run:{book['invocation_id']}:{item}:"
        invocation = f"{prefix}{len(calls)}"
        budget = min(90.0, context.extra.get("post_run_seconds", float("inf")))
        metrics = {"status": "timeout", "detail": "run budget exhausted"}
        if any(call.startswith(prefix) for call in calls):
            metrics = {"status": "failed", "detail": "Previous verifier invocation ended without a result"}
        elif budget > 0:
            try:
                atomic_write_json(calls_path, [*calls, invocation])
                result = run_coroutine(_invoke(workspace, root, book, item, invocation, budget, marker))
                metrics = read(marker) or {"status": "failed", "detail": str(result.error or "placeholder not called")}
                if metrics["status"] != "succeeded" and result.status == "timed_out":
                    metrics["status"] = "timeout"
            except Exception as exc:
                metrics = read(marker) or {"status": "failed", "detail": str(exc)}
        atomic_write_json(marker, metrics)
    metrics.update(invocation_id=book["invocation_id"], test=item)
    if metrics["status"] == "succeeded":
        return succeeded(metrics=metrics)
    return failed(metrics.get("detail", metrics["status"]), f"verification_{metrics['status']}", metrics=metrics)
```

## L　决定重试、停下或把控制权交给下一阶段

收集动作成功只说明成功取回了业务结论。这里再判业务状态、有效提案数、重试次数、剩余时间和后继角色。没有后继时才考虑末域专有规则。

|编号|检查或动作|主要影响|
|---|---|---|
|L01|收集成功、业务成功和有提案分别判断|按条件跳过、重试、继续或改走其他路径|
|L02|哪些状态重试，哪些直接进入阶段决策|按条件跳过、重试、继续或改走其他路径|
|L03|角色层还有几次机会|按条件跳过、重试、继续或改走其他路径|
|L04|是否允许把盘上的结果吸收到本轮状态|按条件跳过、重试、继续或改走其他路径|
|L05|要求补输入时能否切走|命中阻塞条件可暂停整次运行|
|L06|token 阻塞规则实际能否触发|按条件跳过、重试、继续或改走其他路径|
|L07|时间不足与现场问题谁优先|按条件跳过、重试、继续或改走其他路径|
|L08|交付失败也能切换下一阶段|按条件跳过、重试、继续或改走其他路径|
|L09|没有下一角色，是否进最终复测|按条件跳过、重试、继续或改走其他路径|
|L10|普通末域能否重新循环，失败是否跳过复测|按条件跳过、重试、继续或改走其他路径|
|L11|解除阻塞能否重新拉起|按条件跳过、重试、继续或改走其他路径|
|L12|切换前仍有任务在执行|暂不推进，持续等待可能停滞或耗尽调度次数|
|L13|写入新阶段与收尾宽限期|按条件跳过、重试、继续或改走其他路径|

### L01　收集成功、业务成功和有提案分别判断

**校验与判断**　按条件跳过、重试、继续或改走其他路径。

queued、running、清理待定留在原状态。验收错误、进程退出未交结果或结果不可解析、过期和其他缺失分别归类。成功轮询带 still_running 也要继续等。成功且有 status 才会按业务结果判断，不能把任意一条 succeeded 当成已交付。

**本点源码**　`src/tuner/phases/domain_machine.py` 第 838～858 行

```python
    if row is None:
        return None
    if _task_in_flight(row):
        return None
    if not _task_succeeded(row):
        metrics = _metrics_of(row)
        if metrics.get("human_required") == "post_run_cleanup_pending":
            return None
        if metrics.get("validation_errors"):
            return "verify_rejected"
        if metrics.get("exit_without_result") or metrics.get("result_unparseable"):
            return "crashed"
        if metrics.get("lease_expired"):
            return "expired"
        return "missing"
    metrics = _metrics_of(row)
    if metrics.get("still_running"):
        return "still_running"
    if "status" in metrics:
        return "delivered"
    return None
```

**本点源码**　`src/tuner/phases/domain_machine.py` 第 940～964 行

```python
    attempt = inputs["spawn_attempts"]
    collect_row = _latest_task(
        task_rows, "domain.collect", equals=("spawn_attempt", attempt)
    )
    spawn_row = _latest_task(
        task_rows, "domain.spawn", equals=("spawn_attempt", attempt)
    )
    inputs["collect_outcome"] = _collect_outcome_of(collect_row)
    inputs["spawn_outcome"] = _spawn_outcome_of(spawn_row)
    # 当前尝试的死因是否人工来源（最新一笔 collect 失败行的 stopped_by_human
    # 指标——kernel 走退出报告 stop_source、其他域走 stopped-by.json 标记）
    if collect_row is not None and not _task_succeeded(collect_row):
        stopped_by = _metrics_of(collect_row).get("stopped_by_human")
        if stopped_by:
            inputs["death_stopped_by_human"] = str(stopped_by)
    if collect_row is not None and _task_succeeded(collect_row):
        metrics = _metrics_of(collect_row)
        # proposals＝装载过的好提案支数（坏支在 metrics.proposals_rejected 记
        # 账——五裁② 坏一支拒一支不拦整轮，坏支不进计数）
        inputs["proposal_count"] = int(metrics.get("proposals") or 0)
        rejected = metrics.get("proposals_rejected")
        if isinstance(rejected, list):
            inputs["proposals_rejected"] = rejected
        if not inputs.get("result_status"):
            inputs["result_status"] = metrics.get("status")
```

### L02　哪些状态重试，哪些直接进入阶段决策

**校验与判断**　按条件跳过、重试、继续或改走其他路径。

completed、partial 按可读提案数分有提案和无提案。正常授权交付已经要求唯一提案，无提案分支主要用于兼容或降级。exhausted 和 needs_input 各自转决策。业务 failed、拒收、崩溃、缺失或过期会检查是否还有启动机会。

**本点源码**　`src/tuner/phases/domain_machine.py` 第 419～444 行

```python
    if state == DOMAIN_COLLECT:
        outcome = inputs.get("collect_outcome")
        if outcome == "delivered":
            status = inputs.get("result_status")
            proposal_count = int(inputs.get("proposal_count") or 0)
            if status in ("completed", "partial"):
                if proposal_count > 0:
                    return _decision(
                        DOMAIN_CONTROL, DomainReason.RESULT_DELIVERED, inputs
                    )
                return _decision(
                    DOMAIN_CONTROL, DomainReason.RESULT_NO_PROPOSALS, inputs
                )
            if status == "exhausted":
                return _decision(
                    DOMAIN_CONTROL, DomainReason.RESULT_EXHAUSTED, inputs
                )
            if status == "needs_input":
                return _decision(
                    DOMAIN_CONTROL, DomainReason.RESULT_NEEDS_INPUT, inputs
                )
            # status=failed：进程纪律内重试一次
            return _retry_or_fail(inputs)
        if outcome in ("verify_rejected", "crashed", "expired", "missing"):
            return _retry_or_fail(inputs)
        return None  # still_running / 在途
```

### L03　角色层还有几次机会

**校验与判断**　按条件跳过、重试、继续或改走其他路径。

首次启动加一次重试，常规上限共两次。当前尝试号减去人工停止次数小于 2，或本次已判为人工停止，才回到派发。失败原因来自交付还是运行通常共用这笔次数。尝试号增加后原行不参与新的那一次判断。

**本点源码**　`src/tuner/phases/domain_machine.py` 第 237 行

```python
MAX_DOMAIN_SPAWN_ATTEMPTS = 2
```

**本点源码**　`src/tuner/phases/domain_machine.py` 第 458～478 行

```python
    attempts = int(inputs.get("spawn_attempts") or 0)
    human_stops = int(inputs.get("human_stopped_deaths") or 0)
    detail = {"spawn_attempts": attempts, "human_stopped_deaths": human_stops}
    if (
        attempts - human_stops < MAX_DOMAIN_SPAWN_ATTEMPTS
        or inputs.get("death_stopped_by_human")
    ):
        return _decision(
            DOMAIN_SPAWN,
            DomainReason.RESULT_REJECTED_RETRY,
            inputs,
            gates={"retry_budget": True},
            detail=detail,
        )
    return _decision(
        DOMAIN_CONTROL,
        DomainReason.ROUND_FAILED,
        inputs,
        gates={"retry_budget": False},
        detail=detail,
    )
```

**本点源码**　`src/tuner/coordinator.py` 第 1377～1385 行

```python
        elif reason == dm.DomainReason.RESULT_REJECTED_RETRY:
            state["spawn_attempts"] = max(1, int(state.get("spawn_attempts") or 1)) + 1
            if inputs.get("death_stopped_by_human"):
                # 人工硬停的死亡退款：发车号照常递增（行过滤/归档依赖单调），
                # 但不占 MAX 预算——人工停＋续跑是所有者操作，真实失败仍
                # 共享既有的发车上限（_retry_or_fail 按差额计预算）
                state["human_stopped_deaths"] = (
                    int(state.get("human_stopped_deaths") or 0) + 1
                )
```

**本点源码**　`src/tuner/coordinator.py` 第 1246～1259 行

```python
                record = read_spawn_record(workspace) or {}
                if record.get("reap_mark"):
                    stopped_by = (read_stop_marker(workspace, record) or {}).get(
                        "source"
                    ) or stopped_by_human_source(workspace, record)
                    if stopped_by:
                        extras["death_stopped_by_human"] = stopped_by
        return dm.freeze_domain_inputs(
            self.run_dir,
            phase=phase,
            round_no=round_no,
            task_rows=self._domain_task_rows(round_no),
            extra=extras,
        )
```

### L04　是否允许把盘上的结果吸收到本轮状态

**校验与判断**　按条件跳过、重试、继续或改走其他路径。

未成功交付的 Kernel 即使有结果文件也不按成功吸收。磁盘状态与验收指标不同就放弃读入，回退到验收指标。可读时保存业务状态、详情及拒绝的提案。验收失败耗尽重试记录的是 round_outcome=failed，不保证有 result_status=failed。

**本点源码**　`src/tuner/coordinator.py` 第 1362～1376 行

```python
        reason = decision.reason
        state["domain_state"] = decision.target
        outcome = dm.ROUND_OUTCOME_BY_REASON.get(reason)
        if outcome is not None:
            state["round_outcome"] = outcome
        if reason in (
            dm.DomainReason.RESULT_DELIVERED,
            dm.DomainReason.RESULT_NO_PROPOSALS,
            dm.DomainReason.RESULT_EXHAUSTED,
            dm.DomainReason.RESULT_NEEDS_INPUT,
            dm.DomainReason.ROUND_FAILED,
        ):
            absorbed = self._absorb_domain_result(state, round_no, inputs)
            if absorbed:
                payload["result_absorbed"] = absorbed
```

**本点源码**　`src/tuner/coordinator.py` 第 1400～1423 行

```python
        is_kernel = state.get("slot") == pm.KERNEL_SLOT_KEY
        if is_kernel and inputs.get("collect_outcome") != "delivered":
            return []  # An interrupted attempt can leave a provisional result on disk.
        absorbed: list[str] = []
        result = self._read_domain_result(state, round_no)
        if is_kernel and result is not None and result.get("status") != inputs.get("result_status"):
            result = None
        if result is not None:
            state["result_status"] = result.get("status")
            detail = result.get("status_detail")
            if detail is not None:
                state["status_detail"] = detail
            workspace = self._domain_workspace(state, round_no)
            if workspace is not None:
                _good, rejected = load_result_proposals(workspace, result)
                if rejected:
                    state["proposals_rejected"] = rejected
                    absorbed.append("proposals_rejected")
            absorbed.append("result_json")
        else:
            # 兜底：collect 指标带回的申报面（冻结输入已合并 metrics 补位）
            state["result_status"] = inputs.get("result_status")
            absorbed.append("collect_metrics_fallback")
        return absorbed
```

### L05　要求补输入时能否切走

**校验与判断**　命中阻塞条件可暂停整次运行。

CONTROL 先看 needs_input。通常进入 BLOCKED_KERNEL_NEEDS_INPUT。只有 round_budget_fulfilled 为真才允许直接切后继或最终复测。这个量来自整份计划汇总，旧版比较总完成数与总分配，第二版汇总固定为假。不能只看 Kernel 自报已完成几轮。

**本点源码**　`src/tuner/phases/domain_machine.py` 第 606～608 行

```python
    parked = _needs_input_park(inputs)
    if parked is not None:
        return parked
```

**本点源码**　`src/tuner/phases/domain_machine.py` 第 496～501 行

```python
    outcome = inputs.get("round_outcome")
    status = inputs.get("result_status")
    if outcome != "needs_input" and status != "needs_input":
        return None
    slot = str(inputs.get("slot") or "")
    detail_text = str(inputs.get("status_detail") or "agent status=needs_input")
```

**本点源码**　`src/tuner/phases/domain_machine.py` 第 518～539 行

```python
    if slot == pm.KERNEL_SLOT_KEY:
        # 配额已履行后 kernel 报 needs_input＝"还要更多轮"（它自己已出
        # stop/quota_fulfilled 判定）：配额模式只走一遍分配好的链，不能再给它
        # 加轮——按链尽处理（有下一域就推进，否则按配额收口），不要扣死在停车。
        if inputs.get("round_budget_fulfilled"):
            next_phase = inputs.get("next_domain_phase")
            if isinstance(next_phase, str) and next_phase:
                return pm.Decision(
                    target=next_phase,
                    reason=pm.ExitReason.SWITCH_DOMAIN,
                    gate_results={"KA-1": False},
                    predicate_inputs=inputs,
                    detail=detail_text
                    + "——本次调用配额已履行（round_budget_fulfilled），按链序推进下一域",
                )
            return pm.Decision(
                target=pm.FINAL_BENCH,
                reason=pm.ExitReason.STOP_ROUND_QUOTA,
                gate_results={"KA-1": False, "round_budget_fulfilled": True},
                predicate_inputs=inputs,
                detail=detail_text + "——配额已履行且链内无下一域，进入优化后基线对比",
            )
```

**本点源码**　`src/tuner/phases/domain_machine.py` 第 556～565 行

```python
    return pm.Decision(
        target=pm.BLOCKED,
        reason="blocked_needs_input",
        gate_results={"KA-1": True},
        predicate_inputs=inputs,
        blocked_reason="BLOCKED_KERNEL_NEEDS_INPUT",
        detail=detail_text
        + f"——补齐所缺材料、移走/改名本次调用的交卷卷（{result_ref}）后 "
        "resume --unblock 再派（spawn 闸①见卷在场即不重跑）",
    )
```

**本点源码**　`src/tuner/coordinator.py` 第 1192～1195 行

```python
            "min_run_window_s": min_window,
            "round_budget_active": self._round_plan() is not None,
            "round_budget_fulfilled": bool(rounds and rounds["fulfilled"]),
            "budget_caps_active": bool(rounds and rounds.get("version") == 2),
```

**本点源码**　`src/tuner/round_budget.py` 第 270～275 行

```python
    plan = read_plan(run_dir)
    if plan is None:
        return None
    if plan.get("version") == 2:
        from tuner.budget import summary as unified_summary
        return unified_summary(run_dir)
```

**本点源码**　`src/tuner/round_budget.py` 第 286～289 行

```python
    completed = sum(v["completed_rounds"] for v in domains.values())
    return {"total_rounds": plan["total_rounds"], "completed_rounds": completed,
            "fulfilled": completed == plan["total_rounds"], "domains": domains,
            "excluded_domains": plan["excluded_domains"]}
```

**本点源码**　`src/tuner/budget.py` 第 252～258 行

```python
    total = plan["time"]["total_s"]
    return {"version": 2, "total_rounds": plan["total_rounds"],
            "completed_rounds": sum(v.get("completed_rounds") or 0 for v in domains.values()),
            "fulfilled": False, "domains": domains, "excluded_domains": plan["excluded_domains"],
            "time": {**plan["time"], "ended_epoch": data.get("ended_epoch"),
                     "elapsed_s": max(0, task_end - plan["time"]["started_epoch"]),
                     "remaining_s": max(0, plan["time"]["deadline_epoch"] - task_end) if total is not None else None}}
```

### L06　token 阻塞规则实际能否触发

**校验与判断**　按条件跳过、重试、继续或改走其他路径。

决策定义中若收到已耗尽且计量正常的事实，可产生 BLOCKED_TOKEN_BUDGET。但是当前域阶段走单独的冻结路径，普通阶段才把 token 两项写入通用输入。域专用输入未见同样注入。不能假定正常 Kernel 一定进入该阻塞分支。能直接确认的是启动拒发和轮询时发送停止标记。

**本点源码**　`src/tuner/phases/domain_machine.py` 第 372～382 行

```python
    if inputs.get("token_exhausted") and not inputs.get("token_meter_error"):
        return pm.Decision(
            target=pm.BLOCKED,
            reason="blocked_token_budget",
            gate_results={"token_budget": True},
            predicate_inputs=inputs,
            blocked_reason="BLOCKED_TOKEN_BUDGET",
            detail="token 预算已耗尽——停牌停泊(超限 invocation 经 token_stop/interrupt "
            "优雅退出,宽限窗尽走硬梯;改预算后 resume --token-budget N 续跑,"
            "拒发闸随 effective_tokens 翻新自动解除)",
        )
```

**本点源码**　`src/tuner/phases/domain_machine.py` 第 614～623 行

```python
    if inputs.get("token_exhausted") and not inputs.get("token_meter_error"):
        return pm.Decision(
            target=pm.BLOCKED,
            reason="blocked_token_budget",
            gate_results={"token_budget": True},
            predicate_inputs=inputs,
            blocked_reason="BLOCKED_TOKEN_BUDGET",
            detail="token 预算已耗尽——停泊等修订(resume --token-budget N 续跑,"
            "拒发闸随 effective_tokens 翻新自动解除;时间预算余量不再参与判停)",
        )
```

**本点源码**　`src/tuner/coordinator.py` 第 1719～1724 行

```python
        if pm.is_domain_phase(phase):
            # 域相位（含 kernel）不走通用键湖：判定输入是域子状态机自己的
            # 扁平事实（dm.freeze_domain_inputs——单 IO 点）。通用预门四键
            # （篡改/环境/端口/生效不可判）由 _domain_runtime_extras 并入。
            return self._domain_freeze(phase, round_no)
        manager = self.deps.service_manager()
```

**本点源码**　`src/tuner/coordinator.py` 第 1171～1195 行

```python
        tampered, unverified = self._verify_round_artifacts(round_no)
        world = self._world_checks_snapshot()
        extras: dict[str, Any] = {
            "artifact_tamper": tampered,
            "artifacts_unverified": unverified,
            "env_blocking": self._env_blocking(),
            "effective_undecidable": self._effective_undecidable(),
            "port_held_by_other": bool(((world or {}).get("port") or {}).get(
                "held_by_other"
            )),
            # 注册面（域相位内复验：进域后注册件被移走/损坏＝结构性异常停车）
            "domain_registry_active": registry is not None and registry.is_active,
            "domain_registry_errors": [str(e) for e in errors],
            "next_domain_phase": self._domain_next_phase(registry, slot or None),
            "entry_domain_phase": self._entry_domain_phase(registry),
            # 预算账本（remaining_budget_s＝可支配口径，域面闸门全吃它）
            "remaining_budget_s": self._domain_disposable_budget_s(),
            "dispatch_available_s": dispatch_available,
            # run 级时间账三键（进 brief 的 process.time_budget；None＝不设
            # 预算墙）——与上面那个数同一笔账，只是给 agent 的是全貌
            "time_budget": self._time_budget_table(),
            "min_run_window_s": min_window,
            "round_budget_active": self._round_plan() is not None,
            "round_budget_fulfilled": bool(rounds and rounds["fulfilled"]),
            "budget_caps_active": bool(rounds and rounds.get("version") == 2),
```

**本点源码**　`src/tuner/coordinator.py` 第 1253～1259 行

```python
        return dm.freeze_domain_inputs(
            self.run_dir,
            phase=phase,
            round_no=round_no,
            task_rows=self._domain_task_rows(round_no),
            extra=extras,
        )
```

**本点源码**　`src/tuner/phases/predicates.py` 第 233～241 行

```python
        token = world.get("token") or {}
        # token 面为停牌判定量(additive:老 run 无 world_checks.token 键＝
        # 以下键缺席＝门 inert)。计量失明(meter_error)时 exhausted 恒落 False——
        # world_checks 查6 已保证失明时 exhausted 不点火,这里只转录。
        inputs["token_budget_set"] = bool(token.get("effective_tokens"))
        inputs["token_exhausted"] = bool(token.get("exhausted"))
        inputs["token_spent"] = token.get("spent_tokens")
        inputs["token_meter_error"] = token.get("meter_error")
    return _finish_freeze(inputs, extra)
```

**本点源码**　`src/tuner/executors/domain.py` 第 773～780 行

```python
        if token_stop.should_stop(deps.run_dir):
            return failed(
                "token 预算已耗尽——拒发新车(改预算 resume --token-budget 续跑,"
                "停牌豁免不等于无限重试)",
                ERROR_ENVIRONMENT,
                metrics={"token_budget_exhausted": True},
            )
    except Exception:  # noqa: BLE001 —— 拒发面自身故障不拦发车主路径
```

### L07　时间不足与现场问题谁优先

**校验与判断**　按条件跳过、重试、继续或改走其他路径。

进入 CONTROL 后，在补输入和可能的 token 分支之后比较最小可跑窗口。窗口不够直接 CLOSE，可能跳过后继和最终复测。再判断环境、让渡失败和卡忙。整个决策之外还有全局环境检查，可能更早阻塞。

**本点源码**　`src/tuner/phases/predicates.py` 第 672～674 行

```python
    if inputs.get("domain_state") != dm.DOMAIN_CONTROL:
        return None  # 域轮推进中：子状态机管「走到哪」，派发表管「派什么」
    return dm.control_decision(inputs)
```

**本点源码**　`src/tuner/phases/predicates.py` 第 721～727 行

```python
    blocking = inputs.get("env_blocking")
    if blocking:
        shown = list(blocking)[:MAX_SHOWN_FIELD_ERRORS]
        detail = "环境已不足以继续：" + "；".join(str(x) for x in shown)
        if len(blocking) > len(shown):
            detail += f"（另有 {len(blocking) - len(shown)} 条）"
        return _blocked("BLOCKED_ENV", inputs, {}, detail)
```

**本点源码**　`src/tuner/phases/domain_machine.py` 第 625～657 行

```python
    disposable = inputs.get("remaining_budget_s")
    min_window = inputs.get("min_run_window_s")
    if not dispatch_gate_open(disposable, min_window):
        return pm.Decision(
            target=pm.CLOSE,
            reason=pm.ExitReason.STOP_BUDGET,
            gate_results={"dispatch_gate": False},
            predicate_inputs=inputs,
            detail="可支配余量不足最小可跑窗——收口保终报（预算门高于链位，"
            "脊柱自判：五裁①）",
        )

    if inputs.get("env_blocking"):
        return pm.Decision(
            target=pm.BLOCKED,
            reason="blocked_env",
            gate_results=gates,
            predicate_inputs=inputs,
            blocked_reason="BLOCKED_ENV",
            detail="脊柱世界态判现场阻塞（五查面）——修好现场后 "
            "resume --unblock 续走（五裁①：现场判定收归脊柱自有账户）",
        )
    outcome = inputs.get("round_outcome")
    if outcome in SITE_BLOCKED_OUTCOMES:
        return pm.Decision(
            target=pm.BLOCKED,
            reason="blocked_env",
            gate_results=gates,
            predicate_inputs=inputs,
            blocked_reason="BLOCKED_ENV",
            detail="让渡/发车现场问题（serve 停不掉或卡面未清零）"
            "——修好现场后 resume --unblock 续走",
        )
```

**本点源码**　`src/tuner/phases/domain_machine.py` 第 141 行

```python
SITE_BLOCKED_OUTCOMES = frozenset({"yield_failed", "spawn_busy_refused"})
```

### L08　交付失败也能切换下一阶段

**校验与判断**　按条件跳过、重试、继续或改走其他路径。

有后继时 delivered、no_proposals、exhausted、failed 都能触发 SWITCH_DOMAIN。例子是 GLM-4.5-Air 和 Qwen 两次拒收后仍进入超参。此处不再安装、验文件或撤销之前写入的内容。

**本点源码**　`src/tuner/phases/domain_machine.py` 第 133～135 行

```python
CHAIN_ADVANCING_OUTCOMES = frozenset(
    {"delivered", "no_proposals", "exhausted", "failed"}
)
```

**本点源码**　`src/tuner/phases/domain_machine.py` 第 659～672 行

```python
    next_phase = inputs.get("next_domain_phase")
    if (
        outcome in CHAIN_ADVANCING_OUTCOMES
        and isinstance(next_phase, str)
        and next_phase
    ):
        return pm.Decision(
            target=next_phase,
            reason=pm.ExitReason.SWITCH_DOMAIN,
            gate_results=gates,
            predicate_inputs=inputs,
            detail=f"域轮终局（{outcome}）＋链内未访域——链序前向推进"
            "（脊柱自判：五裁①）",
        )
```

### L09　没有下一角色，是否进最终复测

**校验与判断**　按条件跳过、重试、继续或改走其他路径。

第二版上限模式走 FINAL_BENCH，旧版按配额完成与否给出不同原因但仍可复测。它们优先于下面的末域失败判断。没有配额时，末域明确 completed 可直接进入最终复测。

**本点源码**　`src/tuner/phases/domain_machine.py` 第 674～682 行

```python
    if inputs.get("budget_caps_active"):
        return pm.Decision(target=pm.FINAL_BENCH, reason=pm.ExitReason.STOP_EXHAUSTED,
                           predicate_inputs=inputs, gate_results={"allocation_chain_finished": True},
                           detail="角色链已结束；实际用量见 budget-usage.json；进入优化后基线对比")
    if inputs.get("round_budget_active"):
        reason = pm.ExitReason.STOP_ROUND_QUOTA if inputs.get("round_budget_fulfilled") else pm.ExitReason.STOP_ROUND_SHORTFALL
        return pm.Decision(target=pm.FINAL_BENCH, reason=reason,
                           predicate_inputs=inputs, gate_results={"allocation_chain_finished": True},
                           detail="已分配域链结束；配额履行情况见 budget-usage.json，进入优化后基线对比")
```

**本点源码**　`src/tuner/phases/domain_machine.py` 第 715～722 行

```python
    if next_phase is None and status == "completed":
        return pm.Decision(
            target=pm.FINAL_BENCH,
            reason=pm.ExitReason.STOP_CHAIN_COMPLETED,
            gate_results=gates,
            predicate_inputs=inputs,
            detail="域链走尽：链内已无下一域，末域交 completed——进入优化后基线对比",
        )
```

### L10　普通末域能否重新循环，失败是否跳过复测

**校验与判断**　按条件跳过、重试、继续或改走其他路径。

要求时间、实测收益、轮数和搜索空间全部允许才再循环。当前协调器给周期收益传 None，收益条件关闭。未被前面分支接管时，明确业务 failed 或时间不足可直接 CLOSE。exhausted 或其他非预算停止原因可进 FINAL_BENCH。部分结果可能因为额外预留的测量时间不足而提前收尾。

**本点源码**　`src/tuner/coordinator.py` 第 1196～1206 行

```python
            # 衰减闸输入恒缺席（11-19 定谳：claims 永不进门，脊柱实测增益
            # 的来源已随三态退役；重测窗落线后改喂实测列）——reloop_gates
            # 对 None＝关门（无证据不续走）
            "cycle_gain_pct": None,
            "max_rounds": self.params.get("max_rounds"),
            # v1 恒开：收口由衰减门/预算门/轮帽承载（result 的待扫面申报已
            # 随五裁① 出 v1，status_detail 自由文本不进判据——SB2 边界记档）
            "search_space_remaining": True,
            # golden_required 的 dataset 半边（协议半边在 brief；freeze 合取）
            "custom_dataset_path": self.params.get("custom_dataset_path"),
        }
```

**本点源码**　`src/tuner/phases/domain_machine.py` 第 306～324 行

```python
    if remaining_disposable_s is None or min_run_window_s is None:
        budget_open = True
    else:
        budget_open = float(remaining_disposable_s) >= float(
            min_run_window_s
        ) + MEASUREMENT_ROUND_SEC
    if cycle_gain_pct is None:
        decay_open = False
    else:
        decay_open = float(cycle_gain_pct) >= decaying_keep_threshold_pct(
            int(macro_cycle) + 1
        )
    rounds_open = max_rounds is None or int(round_no) < int(max_rounds)
    return {
        "budget": budget_open,
        "decay": decay_open,
        "max_rounds": rounds_open,
        "search_space": bool(search_space_remaining),
    }
```

**本点源码**　`src/tuner/phases/domain_machine.py` 第 688～706 行

```python
    status_for_search = str(inputs.get("result_status") or "partial")
    gates = reloop_gates(
        cycle_gain_pct=inputs.get("cycle_gain_pct"),
        macro_cycle=int(inputs.get("macro_cycle") or 0),
        remaining_disposable_s=disposable,
        min_run_window_s=min_window,
        round_no=int(inputs.get("round_no") or 0),
        max_rounds=inputs.get("max_rounds"),
        search_space_remaining=bool(inputs.get("search_space_remaining"))
        and status_for_search == "partial",
    )
    if all(gates.values()):
        return pm.Decision(
            # Historical frozen decisions predate entry_domain_phase and returned to kernel.
            target=str(inputs.get("entry_domain_phase") or pm.DOMAIN_KERNEL),
            reason=pm.ExitReason.RELOOP_SELF,
            gate_results=gates,
            predicate_inputs=inputs,
        )
```

**本点源码**　`src/tuner/phases/domain_machine.py` 第 723～753 行

```python
    if status == "failed":
        close_reason: str = pm.ExitReason.CLOSE_WITH_ERROR
    elif status in ("exhausted", "completed"):
        close_reason = pm.ExitReason.STOP_EXHAUSTED
    else:
        closed = [name for name, open_ in gates.items() if not open_]
        reason_by_gate = {
            "budget": pm.ExitReason.STOP_BUDGET,
            "decay": pm.ExitReason.STOP_NO_GAIN,
            "max_rounds": pm.ExitReason.STOP_MAX_ROUNDS,
            "search_space": pm.ExitReason.STOP_EXHAUSTED,
        }
        close_reason = reason_by_gate[closed[0]]
    detail = f"关门闸：{'、'.join(name for name, open_ in gates.items() if not open_)}"
    if status in ("failed", "exhausted", "completed"):
        detail = f"agent 自申报终局（status={status}）优先于占位闸——{detail}"
    declared = str(inputs.get("status_detail") or "").strip()
    if declared:
        detail = f"{declared}——{detail}"
    close_target = (
        pm.CLOSE
        if close_reason in (pm.ExitReason.CLOSE_WITH_ERROR, pm.ExitReason.STOP_BUDGET)
        else pm.FINAL_BENCH
    )
    return pm.Decision(
        target=close_target,
        reason=close_reason,
        gate_results=gates,
        predicate_inputs=inputs,
        detail=detail,
    )
```

### L11　解除阻塞能否重新拉起

**执行与异常**　按条件跳过、重试、继续或改走其他路径。

现场阻塞和缺输入等可重置到 YIELD。某些启动或收集任务需最新失败与本次尝试相符且确有人工标记。post_run_cleanup_pending 单独排除。重置会清本轮结果并增加尝试号，不会自动修正任务书、丢失的候选、错误路径或回滚失败。

**本点源码**　`src/tuner/phases/domain_machine.py` 第 141～148 行

```python
SITE_BLOCKED_OUTCOMES = frozenset({"yield_failed", "spawn_busy_refused"})

# 解除停车后须把域轮退回发车前的终局全集：现场类之外，needs_input 停车
# （11-19 裁③「都停车等人」）的恢复承诺＝补料＋移走旧 result 卷再
# resume --unblock——不退回发车前的话，outcome 恒 needs_input 会让
# control_decision 当场再停车（与现场类同一拍回弹坑，unblock 多少次都
# 回同一格）。
REARM_ON_UNBLOCK_OUTCOMES = SITE_BLOCKED_OUTCOMES | {"needs_input"}
```

**本点源码**　`src/tuner/coordinator.py` 第 1904～1931 行

```python
        if not pm.is_domain_phase(phase):
            return
        round_no = self.machine.round_no
        state = self._read_domain_state(round_no)
        if str(state.get("round_outcome") or "") not in dm.REARM_ON_UNBLOCK_OUTCOMES:
            task_kind = {dm.DOMAIN_SPAWN: "domain.spawn", dm.DOMAIN_COLLECT: "domain.collect"}.get(
                str(state.get("domain_state") or "")
            )
            if not (resume_human_block and phase == pm.DOMAIN_KERNEL
                    and state.get("slot") == pm.KERNEL_SLOT_KEY and task_kind):
                return
            latest = next(
                (row for row in reversed(self._domain_task_rows(round_no))
                 if row["kind"] == task_kind
                 and row["params"].get("slot") == pm.KERNEL_SLOT_KEY
                 and row["params"].get("spawn_attempt") == state.get("spawn_attempts")),
                None,
            )
            if not latest or latest["state"] != "failed" or not (latest["metrics"] or {}).get("human_required"):
                return
            if latest["metrics"]["human_required"] == "post_run_cleanup_pending":
                return
        state["domain_state"] = dm.DOMAIN_YIELD
        state.pop("round_outcome", None)
        state.pop("result_status", None)
        state.pop("status_detail", None)
        state["spawn_attempts"] = int(state.get("spawn_attempts") or 1) + 1
        self._write_domain_state(round_no, state)
```

### L12　切换前仍有任务在执行

**校验与判断**　暂不推进，持续等待可能停滞或耗尽调度次数。

迁移前按目标处理排队和在途任务。还有 running 就记录 phase_barrier_hold，暂不进入下一阶段。长时间反复等待可能耗尽总调度次数。这里查的是调度任务，并不能保证所有远端模型服务都已结束。

**本点源码**　`src/tuner/phases/machine.py` 第 223～237 行

```python
        label = reason or f"phase_transition:{self.state.phase}->{target}"
        allowed = pm.TRANSITIONS.get(target, frozenset())
        if self._cancel_queued is not None:
            self._cancel_queued(label, allowed)
        if self._cancel_inflight is not None:
            self._cancel_inflight(label)
        if self._running_count is not None:
            running = self._running_count()
            if running > 0:
                self._emit(
                    "phase_barrier_hold",
                    {"from": self.state.phase, "to": target, "running": running},
                )
                return False
        return True
```

**本点源码**　`src/tuner/coordinator.py` 第 529～534 行

```python
        if not self.machine.barrier(decision.target):
            outcome.detail = "迁移栅栏推迟：仍有任务在执行"
            return outcome
        source_round = self.machine.round_no
        try:
            self.machine.advance(decision)
```

### L13　写入新阶段与收尾宽限期

**执行与异常**　按条件跳过、重试、继续或改走其他路径。

先写控制库和阶段快照，再更新进度。快照写盘 OSError 会被忽略，导致恢复线索不全。仅切向 FINAL_BENCH 或 CLOSE 时在此额外等角色退场，默认 40 秒，超时记录剩余进程，不直接撤回阶段切换。切超参时不走这段专用等待。本文到新阶段准备接管为止。

**本点源码**　`src/tuner/coordinator.py` 第 541～556 行

```python
        self._persist_phase_state()
        outcome.transition = f"{phase} → {decision.target}"
        outcome.progressed = True

        # 进度文件：一次迁移两笔——源 phase 出口收笔、目标 phase 入口开笔。
        # BLOCKED 不是步骤：目标为 BLOCKED 时源条目记 blocked、不开新笔
        self._progress_transition(phase, decision, source_round)

        if pm.is_domain_phase(phase) and decision.target == pm.FINAL_BENCH:
            self._await_agent_retreat_on_close()
        if decision.target == pm.CLOSE:
            # 收口等活 agent（121 刀 4a）：收口判定成立时上一域 agent 可能
            # 还在退场——有界窗给它自主收尾，窗尽走 closed 扫荡强收。不再
            # 出现「收口 22 秒后 agent 起新部署占满卡面」的形态；窗在终报
            # 生成之前，窗内交卷的 result 终报也吃得到。
            self._await_agent_retreat_on_close()
```

**本点源码**　`src/tuner/coordinator.py` 第 2174～2193 行

```python
        self.store.enter_phase(self.machine.phase, self.machine.round_no)
        fields: dict[str, Any] = {
            "current_phase": self.machine.phase,
            "round_no": self.machine.round_no,
        }
        if self.machine.state.stop_reason:
            fields["stop_reason"] = self.machine.state.stop_reason
        self.store.update_run(**fields)
        self._write_phase_snapshot()

    def _write_phase_snapshot(self) -> None:
        """出：无（把阶段状态写入 ``state/phase.json``）。"""
        from tuner.state.artifacts import atomic_write_json

        try:
            atomic_write_json(
                self.run_dir / "state" / "phase.json", self.machine.state.to_dict()
            )
        except OSError:
            pass  # 落盘失败不应中断循环；恢复时会回落到控制态里的阶段与轮号
```

**本点源码**　`src/tuner/coordinator.py` 第 97 行

```python
CLOSE_AGENT_GRACE_S = 40.0
```

**本点源码**　`src/tuner/coordinator.py` 第 2261～2283 行

```python
        grace = float(self.params.get("close_agent_grace_s", CLOSE_AGENT_GRACE_S))
        live = live_spawned_children(self.run_dir)
        if not live:
            return
        start = time.monotonic()
        deadline = start + max(0.0, grace)
        while live:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(1.0, remaining))
            live = live_spawned_children(self.run_dir)
        self.store.append_event(
            "agent_retreat_window",
            {
                "waited_s": round(time.monotonic() - start, 1),
                "grace_s": grace,
                "outcome": "window_expired" if live else "exited",
                "remaining_pids": [entry["pid"] for entry in live],
            },
            phase=self.machine.phase,
            round_no=self.machine.round_no,
        )
```

## M　任何一步都可能遇到的调度和系统故障

这些检查分散在调度循环、任务执行器与退出处理里，并非切换后再跑一次。定位中断时，要把最初的业务错误和最终让协调器停下的判据分别记录。

|编号|检查或动作|主要影响|
|---|---|---|
|M01|每次调度循环中，哪个检查可能先截住执行|按条件跳过、重试、继续或改走其他路径|
|M02|遗留进程与超时任务行|通常先影响本次任务，计入的同类失败累计可停|
|M03|排队、重复提交和幂等复用|暂不推进，持续等待可能停滞或耗尽调度次数|
|M04|任务是否登记，输入是否还是原件|通常先影响本次任务，计入的同类失败累计可停|
|M05|资源申请和释放|暂不推进，持续等待可能停滞或耗尽调度次数|
|M06|执行器未注册、执行抛错或结果结构异常|通常先影响本次任务，计入的同类失败累计可停|
|M07|成功返回后仍可按超时判失败|通常先影响本次任务，计入的同类失败累计可停|
|M08|登记产物和保存任务结果|通常先影响本次任务，计入的同类失败累计可停|
|M09|普通任务一败即停与累计失败|命中特定条件时可一次中断整次运行|
|M10|哪些失败会从累计账中排除|按条件跳过、重试、继续或改走其他路径|
|M11|本轮已登记文件被修改|命中阻塞条件可暂停整次运行|
|M12|磁盘、温度与 NPU 健康|命中阻塞条件可暂停整次运行|
|M13|端口与当前生效状态|命中阻塞条件可暂停整次运行|
|M14|非法状态或反复切换|命中阻塞条件可暂停整次运行|
|M15|没有进展和总次数用尽|命中特定条件时可一次中断整次运行|
|M16|未被处理的异常、预算异常和记账失败|异常若穿过协调器，可直接结束整次运行|
|M17|暂停、停止、进程被杀和主机重启|命中特定条件时可一次中断整次运行|
|M18|已记停止仍有未清理资源|需核实实际文件或进程，无法安全恢复时可阻塞|

### M01　每次调度循环中，哪个检查可能先截住执行

**执行与异常**　按条件跳过、重试、继续或改走其他路径。

先处理遗留状态与后置任务，再采集现场，推进 Kernel 子状态，派任务，最后判断是否切换。派发或后置任务已要求停下时，可能没有接下来的阶段事件。环境判断并不保证早于同一轮内的全部派发动作。

**本点源码**　`src/tuner/coordinator.py` 第 421～423 行

```python
        report = self.reconciler.run()
        if self._post_run_pending(outcome):
            return outcome
```

**本点源码**　`src/tuner/coordinator.py` 第 447～464 行

```python
        from tuner import token_budget
        try:
            token_budget.ensure(self.run_dir, self._load_resolved(), self.params)
        except (ValueError, OSError) as exc:
            self.store.append_event(
                "token_budget_invalid",
                {"error": str(exc)},
                phase=phase,
                round_no=round_no,
            )
        run_world_checks(
            self.run_dir,
            intent_mode=self.params.get("intent_mode", "full_loop"),
            reconcile_report=report,
            deadline=getattr(self, "_run_deadline", None),
            leased_handoff_active=self._leased_handoff_active(),
            runner=self.reconciler.command_runner,
        )
```

**本点源码**　`src/tuner/coordinator.py` 第 471～497 行

```python
        inputs = self._freeze(phase, round_no)
        if pm.is_domain_phase(phase):
            self._ensure_domain_state(round_no, phase)
            self._advance_domain_state(round_no, phase)
            inputs = self._freeze(phase, round_no)
        context = self._plan_context(phase, round_no, inputs)
        if self._dispatch_planned(outcome, context) == "yield":
            return outcome

        # 5. 任务执行后重新冻结：产物已变，判定须基于最新事实
        if outcome.tasks:
            inputs = self._freeze(phase, round_no)

        # 6. 判定与迁移
        decision = decide_next_phase(inputs)
        if decision is None:
            if (
                pm.is_domain_phase(phase)
                and not outcome.tasks
                and self._domain_can_advance(round_no, phase)
            ):
                # #49 同族（域对应物）：files 类跳支、判定记账类迁移规划器
                # 合法空手——子状态机还有格子可走，停泊即进程退出、下一 tick
                # 永远不来。放行续走；推不动又派不出才落到 idle 账（stalled）
                return outcome
            return self._handle_idle(outcome)
        return self._apply_decision(outcome, decision, phase)
```

### M02　遗留进程与超时任务行

**校验与判断**　通常先影响本次任务，计入的同类失败累计可停。

协调器重新检查 running 记录。绑定 PID 的执行者消失会标为 dead_holder。其他进程内任务缺开始时刻或超过 600 秒也可能被判死。这里的超时针对调度任务记录，与真实 Kernel SDK 调用时长不同。

**本点源码**　`src/tuner/state/reconcile.py` 第 43 行

```python
INPROCESS_TASK_TTL_SEC = 600.0
```

**本点源码**　`src/tuner/state/reconcile.py` 第 286～330 行

```python
        for task in self.store.tasks_by_state("running"):
            lease = task.get("lease_id")
            dead = False
            reason = ""
            if lease and str(lease).startswith("pid:"):
                try:
                    value = int(str(lease).split(":", 1)[1])
                except ValueError:
                    continue
                if not _pid_alive(value):
                    dead = True
                    reason = "执行进程已不存在（reconciler 判死）"
            else:
                started = task.get("started_at")
                try:
                    when = (
                        datetime.fromisoformat(str(started))
                        if started
                        else None
                    )
                except ValueError:
                    when = None
                if when is None:
                    # 无起跑时刻的 running 行（老 run 前代形态）——无从计寿，
                    # 按 TTL 已满处理（宁可误判重派，不留永久 barrier）
                    dead = True
                else:
                    dead = (_now() - when) > timedelta(
                        seconds=INPROCESS_TASK_TTL_SEC
                    )
                if dead:
                    reason = (
                        f"任务 running 超 {INPROCESS_TASK_TTL_SEC}s"
                        "（协调器进程中断遗留——自跑或租约句柄形；"
                        "reconciler 判死）"
                    )
            if dead:
                self.store.update_task(
                    task["task_id"],
                    state="failed",
                    error=reason,
                    error_class="dead_holder",
                    finished_at=_now().isoformat(),
                )
                report.failed_tasks.append(task["task_id"])
```

### M03　排队、重复提交和幂等复用

**校验与判断**　暂不推进，持续等待可能停滞或耗尽调度次数。

同一类任务已有一条排队，Kernel 通常本次让路。达到两条可直接记录 blocked。提交撞已有记录时跳过本次。带副作用的启动和收集不走通用成功缓存，能否复用还会由工作区记录判断。

**本点源码**　`src/tuner/coordinator.py` 第 90 行

```python
MAX_QUEUED_PER_KIND = 2
```

**本点源码**　`src/tuner/coordinator.py` 第 1481～1508 行

```python
            pending = self._queued_count(task.kind)
            if pending >= MAX_QUEUED_PER_KIND:
                outcome.stop_reason = "blocked"
                outcome.detail = (
                    f"{task.kind} 已有 {pending} 条排队任务未执行，规划停止——"
                    "通常因所需资源长期不可得或执行被反复挡回，须查该动作的资源声明"
                    "与租约持有情况"
                )
                self._record_stop("blocked", outcome.detail)
                return "yield"
            aisbench_baselines = {"baseline.aisbench_perf", "baseline.aisbench_gpqa"}
            queued = next((row for row in self.store.tasks_by_round(context.round_no)
                           if row["kind"] == task.kind and row["phase"] == context.phase
                           and row["state"] == "queued" and row["idempotency_key"] == task.idempotency_key), None
                          ) if pending and task.kind in aisbench_baselines else None
            if pending > 0 and queued is None:
                outcome.detail = f"{task.kind} 已在排队中，本 tick 不重复规划"
                return "yield"

            if queued is not None:
                task.task_id = queued["task_id"]
            elif not self.dispatcher.submit(task):
                # 机器规划走预留计数器取号，撞号＝控制面内部异常而非业务形态；
                # 跳过执行并把异常说出来，不让它在静默里变成「规划了但没派」
                outcome.detail = (outcome.detail or "") + (
                    f"{task.kind} 任务 {task.task_id} 撞已存在任务行，本 tick 跳过"
                    "（审计见 task_submit_refused 事件）。\n"
                )
```

**本点源码**　`src/tuner/tasks/dispatcher.py` 第 249～253 行

```python
        cached = (
            None
            if task.side_effects
            else self.store.find_task_by_idempotency(task.idempotency_key)
        )
```

**本点源码**　`src/tuner/phases/handlers.py` 第 578～587 行

```python
            context.task(
                "domain.collect",
                {
                    "slot": inputs.get("slot"),
                    "macro_cycle": int(inputs.get("macro_cycle") or 0),
                    "round_no": int(inputs.get("slot_invocation_no") or context.round_no),
                    "spawn_attempt": attempt,
                },
                side_effects=["domain_lease"],
            )
```

**本点源码**　`src/tuner/phases/handlers.py` 第 661～667 行

```python
    return [
        context.task(
            "domain.spawn",
            params,
            resources=["npu", "port"],
            side_effects=["domain_lease"],
        )
```

### M04　任务是否登记，输入是否还是原件

**校验与判断**　通常先影响本次任务，计入的同类失败累计可停。

任务 ID 没有登记，或者动作、阶段、轮号、幂等键有差异，均可拒发。明确声明的输入文件缺失、目录为空、已登记输入摘要不一致也会报 gate_denied。没有登记的文件在这里未必被验证。

**本点源码**　`src/tuner/policy/taskgate.py` 第 56～61 行

```python
REPLAY_CHECKED_FIELDS: tuple[str, ...] = (
    "kind",
    "phase",
    "round_no",
    "idempotency_key",
)
```

**本点源码**　`src/tuner/policy/taskgate.py` 第 125～140 行

```python
    row = store.get_task(task.task_id)
    if row is None:
        result.violations.append(
            f"任务 {task.task_id} 未在控制态登记——派发链路只执行登记过的任务"
        )
        result.rules.append("gate_task_not_registered")
        return

    altered = [
        f"{name}（登记 {row.get(name)!r} ≠ 待派 {getattr(task, name)!r}）"
        for name in REPLAY_CHECKED_FIELDS
        if _differs(row.get(name), getattr(task, name, None))
    ]
    if altered:
        result.violations.append("登记行与待派任务不一致：" + "；".join(altered))
        result.rules.append("gate_task_altered")
```

**本点源码**　`src/tuner/policy/taskgate.py` 第 175～186 行

```python
    for item in declared if isinstance(declared, list) else [declared]:
        rel = str(item)
        target = run_dir / rel
        if target.is_dir():
            # 目录型输入（如 msopprof 采集目录）空着等同于没有
            if not any(target.iterdir()):
                missing.append(f"{rel}（目录为空）")
        elif not target.is_file():
            missing.append(rel)
    if missing:
        result.violations.append("声明的输入不存在：" + "、".join(missing))
        result.rules.append("gate_input_missing")
```

**本点源码**　`src/tuner/policy/taskgate.py` 第 203～214 行

```python
    if not candidates:
        return
    for rel in candidates:
        if store.get_artifact(rel) is None:
            continue  # 未登记过，没有基准可比；不计入 unverified（它不是本任务的输入声明）
        if artifacts is None:
            result.unverified += 1
            continue
        ok, note = artifacts.verify(rel)
        if not ok:
            result.violations.append(note)
            result.rules.append("gate_input_altered")
```

**本点源码**　`src/tuner/tasks/dispatcher.py` 第 221～240 行

```python
        gate = taskgate.validate_dispatch(
            task, store=self.store, artifacts=self.artifacts, run_dir=self.run_dir
        )
        if not gate.ok:
            result = TaskResult(
                status="failed", error=gate.summary(), error_class="gate_denied"
            )
            self.store.append_event(
                "task_gate_denied",
                {
                    "task_id": task.task_id,
                    "kind": task.kind,
                    "rules": gate.rules,
                    "violations": gate.violations,
                },
                phase=task.phase,
                round_no=task.round_no,
            )
            self._commit(task, result)
            return result
```

### M05　资源申请和释放

**执行与异常**　暂不推进，持续等待可能停滞或耗尽调度次数。

申请不到所需资源时先延后，任务自己的 blocked 通常仅代表等待。已拿到的租约在 finally 释放。申请、登记或释放过程自身的异常如果越过调度器，可能导致整次异常退出。不要把调度租约与实际设备是否空闲混为一谈。

**本点源码**　`src/tuner/tasks/dispatcher.py` 第 291～309 行

```python
        if task.requires_resources:
            lease = self.resources.try_acquire(
                task.task_id, task.requires_resources, ttl_sec=task.lease_ttl_sec
            )
            if lease is None:
                self.deferred.append(task.task_id)
                return TaskResult(
                    status="blocked",
                    error="所需资源正被占用，本 tick 跳过",
                    error_class="resource_busy",
                )
            self.store.update_task(task.task_id, lease_id=lease.lease_id)

        # 3. 执行
        try:
            return self._run_with_retry(task, lease, extra or {})
        finally:
            if lease is not None:
                self.resources.release(lease)
```

**本点源码**　`src/tuner/coordinator.py` 第 1522～1538 行

```python
            outcome.tasks.append(task.task_id)
            outcome.progressed = True
            self._emit_kernel_attempt_event(task, result)
            if (result.metrics or {}).get("post_run_book") and self._post_run_pending(outcome):
                return "yield"
            if result.status == "blocked":
                # 资源被占用：本 tick 跳过，下一 tick 重试
                outcome.detail = result.error or "资源占用，推迟执行"
                return "yield"
            if result.ok:
                any_ok = True
            else:
                # 人工类失败一败即停（①）：执行器判定「重试换不出别的结果」时
                # 不烧满 L4 熔断账——每笔失败烧掉一次完整 agent 调起（算子优化
                # 吃整个租约窗），撞同一面墙三次只是把人工介入推迟两次调起。
                if self._apply_task_failure(outcome, task.kind, result.error, result.metrics):
                    return "yield"
```

### M06　执行器未注册、执行抛错或结果结构异常

**执行与异常**　通常先影响本次任务，计入的同类失败累计可停。

找不到处理器、执行中抛异常、返回对象无法转换均可记为单项失败。TimeoutError 单列，其他异常通常变成 crash。若是在验收阶段，还会先走专用降级逻辑。任务级 crash 不等于 Tuner 的 crashed。

**本点源码**　`src/tuner/tasks/dispatcher.py` 第 334～373 行

```python
    def _run_once(self, task: Task, lease: Any, extra: dict[str, Any]) -> TaskResult:
        """执行一次，并把结果落入控制态。"""
        executor = self.registry.get(task.kind)
        if executor is None:
            result = TaskResult(
                status="failed",
                error=f"未注册执行器：{task.kind}",
                error_class="no_executor",
            )
            self._commit(task, result)
            return result

        aisbench_tasks = {"domain.post_run_verifier", "baseline.aisbench_perf", "baseline.aisbench_gpqa"}
        holder = {"lease_id": f"pid:{os.getpid()}"} if task.kind in aisbench_tasks else {}
        self.store.update_task(
            task.task_id, state="running", attempt=task.attempt, started_at=_now(), **holder
        )
        context = RunnerContext(
            task=task,
            run_dir=self.run_dir,
            lease=lease,
            extra={"artifacts": self.artifacts, **extra},
        )

        started = time.monotonic()
        timeout = task.timeout_sec or DEFAULT_TIMEOUT_SEC
        try:
            raw = executor(context)
            result = (
                raw if isinstance(raw, TaskResult) else TaskResult.from_dict(raw or {})
            )
        except TimeoutError as exc:
            result = TaskResult(status="failed", error=str(exc), error_class="timeout")
        except Exception as exc:  # 执行器内部异常不应中断整个 tick
            _log_task_failure(self.run_dir, task, exc)
            result = TaskResult(
                status="failed",
                error=f"{type(exc).__name__}: {exc}",
                error_class="crash",
            )
```

### M07　成功返回后仍可按超时判失败

**校验与判断**　通常先影响本次任务，计入的同类失败累计可停。

执行结束后检查耗时，超过任务时限可覆盖成功结果。没有独立时限时执行器默认使用 1800 秒。仅超时、资源忙、临时读写错误在该执行器重试循环里默认总共执行两次。申请租约失败提前返回，不进入这个循环。

**本点源码**　`src/tuner/tasks/dispatcher.py` 第 59～63 行

```python
RETRYABLE_ERROR_CLASSES: frozenset[str] = frozenset(
    {"timeout", "resource_busy", "transient_io"}
)
DEFAULT_MAX_ATTEMPTS = 2
DEFAULT_TIMEOUT_SEC = 1800
```

**本点源码**　`src/tuner/tasks/dispatcher.py` 第 315～332 行

```python
        result = TaskResult(status="failed", error="未执行")
        for attempt in range(1, self.max_attempts + 1):
            task.attempt = attempt
            result = self._run_once(task, lease, extra)
            if result.ok or result.error_class not in RETRYABLE_ERROR_CLASSES:
                break
            self.store.append_event(
                "task_retry",
                {
                    "task_id": task.task_id,
                    "attempt": attempt,
                    "error_class": result.error_class,
                    "error": result.error,
                },
                phase=task.phase,
                round_no=task.round_no,
            )
        return result
```

**本点源码**　`src/tuner/tasks/dispatcher.py` 第 358～388 行

```python
        started = time.monotonic()
        timeout = task.timeout_sec or DEFAULT_TIMEOUT_SEC
        try:
            raw = executor(context)
            result = (
                raw if isinstance(raw, TaskResult) else TaskResult.from_dict(raw or {})
            )
        except TimeoutError as exc:
            result = TaskResult(status="failed", error=str(exc), error_class="timeout")
        except Exception as exc:  # 执行器内部异常不应中断整个 tick
            _log_task_failure(self.run_dir, task, exc)
            result = TaskResult(
                status="failed",
                error=f"{type(exc).__name__}: {exc}",
                error_class="crash",
            )

        elapsed = time.monotonic() - started
        if task.kind == "domain.post_run_verifier" and result.status == "blocked":
            self.store.update_task(task.task_id, state="queued", started_at=None, lease_id=None)
            return result
        if result.ok and elapsed > timeout:
            # 执行器未自行超时但已超预算，记为超时以便上层处理
            result = TaskResult(
                status="failed",
                error=f"执行耗时 {elapsed:.0f}s 超过上限 {timeout}s",
                error_class="timeout",
            )

        self._commit(task, result, elapsed=elapsed)
        return result
```

### M08　登记产物和保存任务结果

**执行与异常**　通常先影响本次任务，计入的同类失败累计可停。

角色与验收都成功后，声明的文件已经不存在，提交任务记录时仍能改成 missing_artifact。其他登记、数据库、序列化或事件异常可逃到协调器。安装器此时不会再替它回滚。

**本点源码**　`src/tuner/tasks/dispatcher.py` 第 392～436 行

```python
    def _commit(self, task: Task, result: TaskResult, *, elapsed: float = 0.0) -> None:
        """登记产物、更新任务状态、写入事件。"""
        if self.artifacts is not None:
            for artifact in result.artifacts:
                path = artifact.get("path")
                if path:
                    try:
                        self.artifacts.register(
                            path,
                            type_=artifact.get("type", ""),
                            produced_by_task=task.task_id,
                            round_no=task.round_no,
                        )
                    except FileNotFoundError:
                        result.error = (
                            f"{result.error or ''} 产物声明但不存在：{path}".strip()
                        )
                        result.status = "failed"
                        result.error_class = result.error_class or "missing_artifact"

        state = "succeeded" if result.ok else "failed"
        self.store.update_task(
            task.task_id,
            state=state,
            exit_code=result.exit_code,
            error=result.error,
            error_class=result.error_class,
            finished_at=_now(),
            **({"metrics_json": json.dumps(result.metrics)} if result.metrics else {}),
        )
        task.state = state
        self.store.append_event(
            "task_done",
            {
                "task_id": task.task_id,
                "kind": task.kind,
                "status": result.status,
                "elapsed_sec": round(elapsed, 2),
                "metrics": result.metrics,
                "error": result.error,
                "error_class": result.error_class,
            },
            phase=task.phase,
            round_no=task.round_no,
        )
```

### M09　普通任务一败即停与累计失败

**校验与判断**　命中特定条件时可一次中断整次运行。

普通失败带非空 human_required 即记 blocked，否则同阶段、同顶层轮号、同动作类型达到 3 条有效失败才停。角色交付两次失败可能已经切换阶段。任务未成功或单个角色进程非零退出，都不足以单独证明整次已停。

**本点源码**　`src/tuner/coordinator.py` 第 74 行

```python
MAX_KIND_FAILURES = 3
```

**本点源码**　`src/tuner/coordinator.py` 第 1525～1538 行

```python
            if (result.metrics or {}).get("post_run_book") and self._post_run_pending(outcome):
                return "yield"
            if result.status == "blocked":
                # 资源被占用：本 tick 跳过，下一 tick 重试
                outcome.detail = result.error or "资源占用，推迟执行"
                return "yield"
            if result.ok:
                any_ok = True
            else:
                # 人工类失败一败即停（①）：执行器判定「重试换不出别的结果」时
                # 不烧满 L4 熔断账——每笔失败烧掉一次完整 agent 调起（算子优化
                # 吃整个租约窗），撞同一面墙三次只是把人工介入推迟两次调起。
                if self._apply_task_failure(outcome, task.kind, result.error, result.metrics):
                    return "yield"
```

**本点源码**　`src/tuner/coordinator.py` 第 1549～1559 行

```python
    def _apply_task_failure(self, outcome, kind, error, metrics) -> bool:
        human_required = str((metrics or {}).get("human_required") or "")
        repeated = self._repeated_failures(outcome.phase, outcome.round_no, kind)
        if not human_required and repeated < MAX_KIND_FAILURES:
            return False
        reason = f"一败即停（判据：{human_required}）" if human_required else f"已失败 {repeated} 次（L4 熔断账）"
        outcome.stop_reason = "blocked"
        outcome.detail = (f"{kind} 在 {outcome.phase} 第 {outcome.round_no} 轮{reason}：\n{error}\n"
                          "排除原因后 resume --unblock 续跑，失败计数自解除时刻重起")
        self._record_stop("blocked", outcome.detail)
        return True
```

### M10　哪些失败会从累计账中排除

**校验与判断**　按条件跳过、重试、继续或改走其他路径。

排除人工停止、解除阻塞前已知的失败和版本分界前记录。连续 dead_holder 每一组首条免计，后面仍计。更换尝试号不等于清空整个阶段的同类失败。

**本点源码**　`src/tuner/coordinator.py` 第 693～712 行

```python
        rows = [
            row
            for row in self.store.tasks_by_state("failed")
            if row.get("phase") == phase
            and int(row.get("round_no") or 0) == round_no
            and row.get("kind") == kind
        ]
        # 人工硬停产生的失败不进熔断账：死因是人的动作（任务 metrics 带
        # stopped_by_human——停机收队路径的来源标记），不是环境/量具的
        # 失败模式——反复手动停不该被 L4 当成「同一种失败烧三次」熔断
        rows = [
            row
            for row in rows
            if not self.store.task_metric(row["task_id"], "stopped_by_human")
        ]
        stale = self._unblock_stale_ids()
        if stale:
            rows = [row for row in rows if row.get("task_id") not in stale]
        survived = codeid.rows_since(rows, self._failure_account_since())
        return len(ladder.breaker_rows(survived))
```

**本点源码**　`src/tuner/ladder.py` 第 53～64 行

```python
    kept: list[dict[str, Any]] = []
    in_dead_cluster = False
    for row in sorted(rows, key=_row_time):
        level = classify_failure(row)
        if level == L2_CLEAN_REBUILD:
            if in_dead_cluster:
                kept.append(row)  # 同簇第 2 笔起：重试已兑现过，再死＝非瞬态
            in_dead_cluster = True
            continue
        in_dead_cluster = False
        kept.append(row)
    return kept
```

### M11　本轮已登记文件被修改

**校验与判断**　命中阻塞条件可暂停整次运行。

有摘要且在大小上限内的文件发现内容变化会触发 BLOCKED_ROUND_ARTIFACT。大于 8 MiB、缺路径或缺摘要会跳过。文件缺失由其他步骤判断。这里的大小限制不减免安装器逐文件核验。

**本点源码**　`src/tuner/state/artifacts.py` 第 44 行

```python
MAX_BACKUP_BYTES = 8 * 1024 * 1024
```

**本点源码**　`src/tuner/coordinator.py` 第 100 行

```python
MAX_VERIFY_BYTES = MAX_BACKUP_BYTES
```

**本点源码**　`src/tuner/coordinator.py` 第 1800～1814 行

```python
        tampered: list[str] = []
        unverified = 0
        for record in self.store.artifacts_by_round(round_no):
            path = str(record.get("path") or "")
            if not path or not record.get("sha256"):
                continue
            if int(record.get("size_bytes") or 0) > MAX_VERIFY_BYTES:
                unverified += 1
                continue
            ok, note = self.artifacts.verify(path)
            if not ok and "缺失" not in note:
                # 缺失由各阶段门禁按自己的语义处置（"尚未产出"与"产出后被删"在不同
                # 阶段含义不同）；此处只管"在、但不是原来那份"
                tampered.append(note)
        return tuple(tampered), unverified
```

**本点源码**　`src/tuner/phases/predicates.py` 第 712～720 行

```python
    tampered = inputs.get("artifact_tamper")
    if tampered:
        shown = list(tampered)[:MAX_SHOWN_FIELD_ERRORS]
        detail = "产物与登记的摘要不符，判定依据不可信：" + "；".join(
            str(x) for x in shown
        )
        if len(tampered) > len(shown):
            detail += f"（另有 {len(tampered) - len(shown)} 条）"
        return _blocked("BLOCKED_ROUND_ARTIFACT", inputs, {}, detail)
```

### M12　磁盘、温度与 NPU 健康

**校验与判断**　命中阻塞条件可暂停整次运行。

可用空间低于 5 GiB、温度达到 100℃、设备报告非 OK 的异常健康状态可能触发 BLOCKED_ENV。低于 20 GiB、温度达到 85℃ 等软告警本身不会触发该硬阻塞。没有采样到也不等于已经证实健康。

**本点源码**　`src/tuner/state/health.py` 第 54～55 行

```python
DISK_FREE_MIN_GB = 5.0
DISK_FREE_WARN_GB = 20.0
```

**本点源码**　`src/tuner/state/health.py` 第 60～61 行

```python
NPU_TEMP_WARN_C = 85.0
NPU_TEMP_HARD_C = 100.0
```

**本点源码**　`src/tuner/state/health.py` 第 168～180 行

```python
        result.unknown.append(f"磁盘水位未采到（{type(exc).__name__}）")
        return
    free_gb = usage.free / (1024**3)
    result.values["disk_free_gb"] = round(free_gb, 2)
    if free_gb < DISK_FREE_MIN_GB:
        result.hard.append(
            f"磁盘可用空间 {free_gb:.1f}GB < {DISK_FREE_MIN_GB}GB，"
            "采集件与日志将写不下去"
        )
    elif free_gb < DISK_FREE_WARN_GB:
        result.soft.append(
            f"磁盘可用空间 {free_gb:.1f}GB < {DISK_FREE_WARN_GB}GB，大的采集可能半途而废"
        )
```

**本点源码**　`src/tuner/state/health.py` 第 213～226 行

```python
    result.values["npu_devices"] = devices
    temps = [d["temp_c"] for d in devices if d.get("temp_c") is not None]
    if temps:
        hottest = max(temps)
        result.values["npu_temp_max_c"] = hottest
        if hottest >= NPU_TEMP_HARD_C:
            result.hard.append(f"NPU 最高温度 {hottest:.0f}℃ ≥ {NPU_TEMP_HARD_C:.0f}℃")
        elif hottest >= NPU_TEMP_WARN_C:
            result.soft.append(
                f"NPU 最高温度 {hottest:.0f}℃ ≥ {NPU_TEMP_WARN_C:.0f}℃，"
                "已进降频区，本轮数字不宜用于下结论"
            )
    else:
        result.unknown.append("npu-smi 解析出器件但无温度读数")
```

**本点源码**　`src/tuner/state/health.py` 第 231～240 行

```python
    unhealthy = [d["id"] for d in devices if d.get("health") not in (None, "OK")]
    if unhealthy:
        result.hard.append(
            "器件自报不健康："
            + "、".join(
                f"NPU {d['id']}={d.get('health')}"
                for d in devices
                if d["id"] in unhealthy
            )
        )
```

**本点源码**　`src/tuner/coordinator.py` 第 1776～1781 行

```python
        data = self._json_or_none(self.run_dir / health.HEALTH_REL_PATH)
        latest = (data or {}).get("latest") if isinstance(data, dict) else None
        if not isinstance(latest, dict):
            return ()
        hard = latest.get("hard")
        return tuple(str(item) for item in hard or [])
```

**本点源码**　`src/tuner/phases/predicates.py` 第 721～727 行

```python
    blocking = inputs.get("env_blocking")
    if blocking:
        shown = list(blocking)[:MAX_SHOWN_FIELD_ERRORS]
        detail = "环境已不足以继续：" + "；".join(str(x) for x in shown)
        if len(blocking) > len(shown):
            detail += f"（另有 {len(blocking) - len(shown)} 条）"
        return _blocked("BLOCKED_ENV", inputs, {}, detail)
```

### M13　端口与当前生效状态

**校验与判断**　命中阻塞条件可暂停整次运行。

顶层收到端口被他人持有会阻塞。但域阶段开启资源让渡标志，普通服务端口探测会跳过，不能把每个端口故障都归给这一关。生效状态明确记 undecidable 可触发 BLOCKED_RECONCILE。它不是对安装回执的逐节点复验。

**本点源码**　`src/tuner/coordinator.py` 第 863 行

```python
        return pm.is_domain_phase(self.machine.phase)
```

**本点源码**　`src/tuner/coordinator.py` 第 1174～1180 行

```python
            "artifact_tamper": tampered,
            "artifacts_unverified": unverified,
            "env_blocking": self._env_blocking(),
            "effective_undecidable": self._effective_undecidable(),
            "port_held_by_other": bool(((world or {}).get("port") or {}).get(
                "held_by_other"
            )),
```

**本点源码**　`src/tuner/coordinator.py` 第 1760～1763 行

```python
        data = self._json_or_none(self.run_dir / EFFECTIVE_RECONCILE_REL_PATH)
        if not isinstance(data, dict) or data.get("status") != "undecidable":
            return ""
        return str(data.get("detail") or "生效态无法判定")
```

**本点源码**　`src/tuner/state/checks.py` 第 228～236 行

```python
    except (TypeError, ValueError):
        return face  # 解析不出端口号：不探（probed=False），不猜
    face["port"] = port_no
    if not service_expected:
        return face
    # A live AISBench task only accounts for its registered endpoint port.
    if "aisbench_task_id" in service and service.get("endpoint_port") != port_no:
        holder_alive = False
    resolved = _read_json(run_dir / "baseline/resolved.json") or {}
```

**本点源码**　`src/tuner/state/checks.py` 第 333～341 行

```python
    service_expected = not leased_handoff_active

    service = _guard(lambda: _check_service(run_dir, pid_alive))
    if "error" in service:
        # 服务面失明（探针故障≠世界故障）：按「无法排除是我们持有」处理，
        # 端口门不点火——fail-open 与「探不到卡不拦」同一口径
        holder_alive: bool | None = True
    else:
        holder_alive = service.get("alive")
```

**本点源码**　`src/tuner/state/checks.py` 第 350～356 行

```python
        "port": _guard(
            lambda: _check_port(
                run_dir,
                service_expected=service_expected,
                holder_alive=holder_alive,
                service=service,
            )
```

**本点源码**　`src/tuner/phases/predicates.py` 第 728～754 行

```python
    held = inputs.get("port_held_by_other")
    if held:
        # 查3：绑定失败且本 run 持有者不活＝他人占。继续跑也只是把
        # service.start 推进熔断——停车把「等外部释放」显式化。旗标来自采集侧
        # （state.checks 每 tick 落 world_checks.json，freeze 读产物转扁平键），
        # 这里不碰 socket。
        return _blocked(
            "BLOCKED_ENV",
            inputs,
            {},
            f"端口 {inputs.get('resolved_port')} 被其他进程占用（五查·查3："
            "绑定失败且本 run 服务未持有），起服必失败。处置：排查占用方"
            "（兄弟 run／外部服务／残留进程）并释放端口，然后 resume --unblock 解除",
        )
    undecidable = inputs.get("effective_undecidable")
    if undecidable:
        # 代码态**未知**（patch 半应用）而非错——此时任何度量都不可信，而不可信的
        # 数字一旦进了账本就再也分不清是哪一份代码测出来的
        return _blocked(
            "BLOCKED_RECONCILE",
            inputs,
            {},
            f"生效态无法判定，拒绝在度量前继续：{undecidable}。"
            "处置：确认 patch 应用状态后重新应用完整 diff，或清工作树回退"
            "（rollback.execute 即处置手段，恢复成功会清掉在途标记），"
            "再以 resume --unblock 解除",
        )
```

### M14　非法状态或反复切换

**校验与判断**　命中阻塞条件可暂停整次运行。

域内非法迁移先写事件、不改状态，后续可能停滞。顶层非法迁移直接记 blocked。同一轮缺实际推进且第三次重复同形迁移，转 BLOCKED_RECONCILE。

**本点源码**　`src/tuner/coordinator.py` 第 1319～1337 行

```python
        inputs = self._freeze(phase, round_no)
        decision = dm.decide_next_domain_state(inputs)
        if decision is None:
            return
        current = str(inputs.get("domain_state") or "")
        if not dm.is_legal_domain_transition(current, decision.target):
            self.store.append_event(
                "domain_illegal_transition",
                {"from": current, "to": decision.target, "reason": decision.reason},
                phase=phase,
                round_no=round_no,
            )
            return
        state = self._read_domain_state(round_no)
        payload = decision.as_event_payload(current)
        self._mutate_domain_state(state, decision, round_no, inputs, payload)
        self._write_domain_state(round_no, state)
        self.store.append_event(
            "domain_decision", payload, phase=phase, round_no=round_no
```

**本点源码**　`src/tuner/coordinator.py` 第 86 行

```python
PINGPONG_LIMIT = 3
```

**本点源码**　`src/tuner/coordinator.py` 第 514～539 行

```python
        if decision.target != pm.BLOCKED and self.machine.pingpong_streak(
            decision
        ) >= PINGPONG_LIMIT - 1:
            detail = (
                f"对踢熔断：{phase} → {decision.target}（{decision.reason}）已是"
                f"第 {PINGPONG_LIMIT} 次同形态迁移，且轮号未动、期间无结构性进展。"
                "两边的门禁各自成立却互相触发，机器无法自行脱身，转人工对账。"
            )
            blocked = pm.Decision(
                target=pm.BLOCKED,
                reason="pingpong_blocked",
                detail=detail,
                blocked_reason="BLOCKED_RECONCILE",
            )
            return self._apply_decision(outcome, blocked, phase)
        if not self.machine.barrier(decision.target):
            outcome.detail = "迁移栅栏推迟：仍有任务在执行"
            return outcome
        source_round = self.machine.round_no
        try:
            self.machine.advance(decision)
        except IllegalTransition as exc:
            outcome.stop_reason = "blocked"
            outcome.detail = f"非法迁移：{exc}"
            self._record_stop("blocked", outcome.detail)
            return outcome
```

**本点源码**　`src/tuner/phases/machine.py` 第 254～261 行

```python
        returns_to_run_head = (
            decision.reason == pm.ExitReason.RELOOP_SELF
            and source in pm.DOMAIN_TRANSITIONS
            and target in pm.DOMAIN_TRANSITIONS
            and target == decision.predicate_inputs.get("entry_domain_phase")
        )
        if not pm.is_legal_transition(source, target) and not returns_to_run_head:
            raise IllegalTransition(source, target)
```

### M15　没有进展和总次数用尽

**校验与判断**　命中特定条件时可一次中断整次运行。

进入空闲处理且无进展累计 3 次记 stalled。能继续推进子状态时可跳过该计数。排队让路、等待和成功轮询可能不走空闲分支，但仍会消耗总次数，默认 1000 次后返回 tick_limit，这个出口没有同样的停止记账。

**本点源码**　`src/tuner/coordinator.py` 第 68 行

```python
MAX_IDLE_TICKS = 3
```

**本点源码**　`src/tuner/coordinator.py` 第 485～497 行

```python
        decision = decide_next_phase(inputs)
        if decision is None:
            if (
                pm.is_domain_phase(phase)
                and not outcome.tasks
                and self._domain_can_advance(round_no, phase)
            ):
                # #49 同族（域对应物）：files 类跳支、判定记账类迁移规划器
                # 合法空手——子状态机还有格子可走，停泊即进程退出、下一 tick
                # 永远不来。放行续走；推不动又派不出才落到 idle 账（stalled）
                return outcome
            return self._handle_idle(outcome)
        return self._apply_decision(outcome, decision, phase)
```

**本点源码**　`src/tuner/coordinator.py` 第 1696～1707 行

```python
        if outcome.progressed:
            self._idle_ticks = 0
            return outcome
        self._idle_ticks += 1
        if self._idle_ticks >= MAX_IDLE_TICKS:
            outcome.stop_reason = "stalled"
            outcome.detail = (
                f"{outcome.phase} 阶段连续 {self._idle_ticks} 个 tick 无任务可派且"
                "出口条件未满足，疑有门禁输入缺失"
            )
            self._record_stop("stalled", outcome.detail)
        return outcome
```

**本点源码**　`src/tuner/coordinator.py` 第 307 行

```python
        self, *, max_ticks: int = 1000, deadline: float | None = None
```

**本点源码**　`src/tuner/coordinator.py` 第 328～358 行

```python
        while ticks < max_ticks:
            paused = self._consume_pause_request(ticks)
            if paused is not None:
                return paused
            ticks += 1
            outcome = self.tick()
            self._ticks_done = ticks
            if outcome.stop_reason:
                return RunOutcome(
                    outcome.phase,
                    outcome.round_no,
                    ticks,
                    outcome.stop_reason,
                    outcome.detail,
                    handoff_phase=(
                        outcome.phase if outcome.stop_reason == "handoff" else None
                    ),
                    blocked_reason=(
                        self.machine.state.blocked_reason
                        if outcome.stop_reason == "blocked"
                        else None
                    ),
                )
        self.progress.set_status("tick_limit")
        return RunOutcome(
            self.machine.phase,
            self.machine.round_no,
            ticks,
            "tick_limit",
            f"已达 tick 上限 {max_ticks}",
        )
```

### M16　未被处理的异常、预算异常和记账失败

**执行与异常**　异常若穿过协调器，可直接结束整次运行。

冻结、计划计算、状态文件、数据库、任务派发或清理中的异常穿过调用层会进入协调器兜底。专门的预算不足给 budget_insufficient，其他通常为 crashed。若写停止记录本身失败，可能看不到完整停止记录。

**本点源码**　`src/tuner/coordinator.py` 第 268～274 行

```python
        except Exception as exc:  # noqa: BLE001 - 收口面：任何漏网异常都要落账
            from tuner.budget import BudgetInsufficient
            if isinstance(exc, BudgetInsufficient):
                self._record_stop("budget_insufficient", str(exc))
                return RunOutcome(self.machine.phase, self.machine.round_no, self._ticks_done,
                                  "budget_insufficient", str(exc))
            return self._crashed_outcome(exc)
```

**本点源码**　`src/tuner/coordinator.py` 第 288～304 行

```python
        summary = f"{type(exc).__name__}: {exc}"
        detail = (
            f"tick 循环未捕获异常，run 按 crashed 收口（已停服释放卡与端口）：{summary}\n"
            f"{traceback.format_exc()[-1500:]}"
            "——排查后 resume 续跑（崩溃不是人工门禁，无需 --unblock）"
        )
        try:
            self._record_stop("crashed", detail)
        except Exception:  # noqa: BLE001 - 记账失败不许盖住原始死因
            pass
        return RunOutcome(
            self.machine.phase,
            self.machine.round_no,
            self._ticks_done,
            "crashed",
            detail,
        )
```

### M17　暂停、停止、进程被杀和主机重启

**执行与异常**　命中特定条件时可一次中断整次运行。

暂停请求在调度边界检查，错误 PID 的旧请求会丢弃。收到受支持信号可先记账再收队。按进程归属和标记停止时先发中断，再按情况强制停止。强杀、机器断电可能没有最终回执，下一次需按实际文件和写入意图判断。在 Linux 上还要匹配进程环境中的回收标记、进程组和工作目录，避免误杀别的实验。

**本点源码**　`src/tuner/coordinator.py` 第 371～385 行

```python
        path = self.run_dir / process.PAUSE_REQUEST_NAME
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None  # 没有请求文件（或读不了）不拦循环
        if isinstance(data, dict) and data.get("pid") not in (None, os.getpid()):
            # 归属别的 pid：那是给一个已死进程的请求，本进程只是替它收尸
            path.unlink(missing_ok=True)
            return None
        path.unlink(missing_ok=True)
        detail = "收到暂停请求，在 tick 边界停泊（已完成的 tick 不重跑）"
        self._record_stop("paused", detail)
        return RunOutcome(
            self.machine.phase, self.machine.round_no, ticks, "paused", detail
        )
```

**本点源码**　`src/tuner/coordinator.py` 第 248～267 行

```python
        from tuner.graceful_stop import StopRequested

        installed = graceful_stop.install()
        try:
            return self._run_loop(max_ticks=max_ticks, deadline=deadline)
        except StopRequested as sig:
            # 人/停机闸要求停：落账在先（亚秒）、收队在后（fail-soft 分段，
            # 见 _stop_gracefully）；第二击信号已在 handler 还原 SIG_DFL＝硬死逃生门
            detail = (
                f"收到信号 {sig.signum}，run 按人工硬停收口"
                "（已收队子进程、停服、放租约）——resume 可续"
            )
            self._stop_gracefully(detail)
            return RunOutcome(
                self.machine.phase,
                self.machine.round_no,
                self._ticks_done,
                "stopped",
                detail,
            )
```

**本点源码**　`src/tuner/kernel_stop.py` 第 244～267 行

```python
    if status.get("state") == "running":
        candidates.append((status.get("pid"), status.get("attempt_id")))
    if record.get("kernel_exit_protocol") == 1:
        candidates.append((record.get("pid"), record.get("reap_mark")))
    for pid, mark in candidates:
        if not _owned(workspace, pid, mark, record):
            continue
        try:
            if os.name == "nt":
                _taskkill_tree(pid)
            else:
                os.killpg(pid, signal.SIGINT)
                deadline = time.monotonic() + grace
                while _pid_alive(pid) and time.monotonic() < deadline:
                    time.sleep(0.05)
                if _owned(workspace, pid, mark, record):
                    os.killpg(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        deadline = time.monotonic() + 2
        while _pid_alive(pid) and time.monotonic() < deadline:
            time.sleep(0.05)
        if _pid_alive(pid):
            raise RuntimeError(f"could not stop kernel pid {pid} in {workspace}")
```

**本点源码**　`src/tuner/kernel_stop.py` 第 277～291 行

```python
            try:
                latest = read_json(workspace / REPORT_NAME)
            except ContractError:
                latest = {}
            if latest and latest != status and (latest.get("pid"), latest.get("attempt_id")) != (pid, mark):
                return None
            report = observe_exit(workspace / BRIEF_FILE_NAME, run_dir, pid=pid,
                                  attempt_id=mark, returncode=reaped_code)
            if report["state"] == "failed":
                report["stop_source"] = source
                if report["reason"] in {"signal", "process_exit", "process_lost"}:
                    report.update(reason="interrupted", message=f"kernel stopped by {source}")
                atomic_json(workspace / REPORT_NAME, report)
        return report
    return _stop_orphans(workspace, run_dir, source, record, release_services)
```

**本点源码**　`src/tuner/kernel_stop.py` 第 140～155 行

```python
def _owned(workspace, pid, mark, record):
    if not isinstance(pid, int) or pid <= 0 or not isinstance(mark, str) or not mark:
        return False
    if not _pid_alive(pid):
        return False
    if os.name == "nt":
        started = record.get("started_epoch")
        return (pid == record.get("pid") and mark == record.get("reap_mark")
                and isinstance(started, (int, float)) and _windows_spawn_matches(
                    pid, started, (workspace / SPAWN_FILE_NAME).stat().st_mtime))
    environ = _proc_environ(pid) or {}
    try:
        return (environ.get(ENV_REAP_MARK) == mark and os.getpgid(pid) == pid
                and Path(f"/proc/{pid}/cwd").resolve(strict=True) == workspace.resolve())
    except OSError:
        return False
```

### M18　已记停止仍有未清理资源

**执行与异常**　需核实实际文件或进程，无法安全恢复时可阻塞。

停止原因、进度、服务释放、子进程回收和用量结算分步完成。closed 才有这段额外扫尾，blocked 或 paused 不能据此推断全部子进程已退出。清理失败可只写事件，未捕获异常还可能发生在已有停止记录之后。

**本点源码**　`src/tuner/coordinator.py` 第 2323～2358 行

```python
        self._write_stop_account(reason, detail)
        # 进度文件：顶层状态对齐停车/收口事实；closed 时 close 条目一并收笔
        # （_apply_decision 先写终报后 _record_stop，提取器此刻读得到）。
        if reason == "closed":
            self.progress.finish(
                pm.CLOSE, reason, round_no=self.machine.round_no
            )
        self.progress.set_status(reason)
        released = self._release_service(reason)
        if reason == "closed":
            # 121 刀 1：closed 收口扫荡——_release_service 只停脊柱自家服务
            # （基线管家），域 agent 自起的远端部署记在各自工作区注册表里，
            # 脊柱任何让渡/收口路径都够不着它们（收口后 22 秒 kernel agent
            # 起自己的 PD 部署占满 16 卡直到人工清场的形态）。统一收队梯杀
            # 进程＋停远端服务，fail-soft：扫荡是善后，失败留痕不拦收口
            # （收口是判定结论）；blocked/paused 等停泊不走这里（resume 接管
            # 在飞子进程的不变式与 stopped 收口同款）。
            try:
                self._sweep_spawned_children(source="run_closed")
            except Exception as exc:  # noqa: BLE001 - fail-soft：扫荡失败不拦收口
                self.store.append_event(
                    "children_sweep_failed",
                    {"source": "run_closed", "error": f"{type(exc).__name__}: {exc}"},
                    phase=self.machine.phase,
                    round_no=self.machine.round_no,
                )
        self._finalize_round_usage(reason)
        if reason == "closed":
            # CLOSE tick 永远不来（run 循环见 stop_reason 即退出），服务回收
            # 由 _release_service 在此完成——checklist 的最后一步由这里收账
            if released:
                self.progress.finish_step("service.stop", "done", "服务已回收")
            else:
                self.progress.finish_step("service.stop", "failed", "服务释放未确认，见 service_release_failed")
            self._auto_retire_on_close()
        self._refresh_workflow_state()
```

## 减少重跑的改进建议

以下是根据以上路径提出的改进方案，尚未修改程序。目标是把确定性的错误尽早发现，把已生成的候选保存好，让恢复可以从最近一个可信步骤继续。

|优先级|应改的具体位置|建议处理与验收标准|
|---|---|---|
|优先|F12～F13 身份逐字回填|由宿主用冻结任务书生成身份，另存原始回报。若只是主程序版本与插件版本混填，先核实同一次调用、同一节点、插件根和原始摘要，再生成有审计记录的更正副本。真实模型、节点、卡或文件错配仍禁止安装。用 Air 实例验证能保住 6 个文件且不误用其他任务。|
|优先|D07、E06、F09 隔离和恢复引用|在隔离前将结果、终态、提案、候选字节和检查点按同一调用归档，留下可按摘要追踪的映射。恢复时先核原摘要，再重做未通过的步骤。若只是文件改名，应能重新验收原件，仍有契约冲突时给出字段级差异。|
|优先|F18、J01～J07 预算规则前后不一致|安装前先做无副作用的授权和用量预检，父进程仍按冻结计划最终核账。无授权时避免自动生成用量，把附加信息单独保存。存在真实授权冲突、伪造轮数或缺证据时保持拒绝。用 Qwen 记录验证同一个确定性错误不会白白消耗第二次调用。|
|优先|G05～G16 服务环境问题发现过晚|在交接资源后、昂贵的 SDK 请求前做每个目标的只读预检，记录节点、容器、解释器、包根、磁盘和备份条件。安装前仍重查目录及摘要，避免预检后现场发生变化。|
|优先|G23～H06、I15～J07 已提交却拒收|把“已写入待验收”“已核验”“未验收仍在盘”“已撤回”分别呈现。明确发现未验收文件时是否允许下一阶段使用。先重读目标和备份，再决定补验、隔离或撤销，禁止在现场已变时盲目覆盖。|
|优先|J09～J10 意外降级|保留原始异常。缺安装、用量或清理复核时只能标待核实，恢复应从缺项继续。报告分别列出是否读到结果、是否实机验过、是否核账、是否做过后置测量。|
|随后|F10～F23 对非关键字段过严|对可选说明、单位文本、扩展元数据按版本建立明确兼容规则，保留原文并提示差异。把真正影响执行、证据和安全的拒收与展示字段异常分开。禁止静默改写路径、摘要、授权或停止理由。|
|随后|I08～I10、L03、M09 失败分类|输出第一个根因、后续清理错误、实际尝试号、是否消耗重试和下一步。确定性格式错误优先重验或补齐宿主已知值。临时网关错误保留退避。清理不明则先保护现场。|
|随后|K、L 后继实际使用情况|在后续服务全新启动后记录实际导入的模块路径、文件摘要、进程启动时间与候选一致性。再附可比负载和测量结果，分别回答“是否安装”“是否加载”“是否带来收益”。|

**建议保留硬性拒绝的边界**　任务归属、跨工作区路径、未授权设备、目标节点、服务与进程所有权、原文件和备份摘要、候选字节完整性、并发改动和回滚确认。遇到这些不确定性，优先保留完整成果和现场，给出可恢复步骤。仅把异常吞掉会让后继阶段在不明环境里继续，最终更难判断实验可信度。
