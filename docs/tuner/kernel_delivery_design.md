# Kernel 单一交卷与补丁优先安装方案

> 状态：已实现通用代码和本地回归测试；尚未进行真实 NPU 环境的端到端验收。未修改远程实验环境。
>
> 核心原则：补丁验证决定能否安装；搜索和过程记录的完整性决定交付为 `completed` 还是 `partial`。缺 Git、检查点落后不能单独否定已经验证的补丁。

## 1. 目标和范围

本方案在已有单一交卷设计上，增加安装条件与过程检查的分离，解决“测出了有效优化，却因重复填写 JSON、未发布检查点或遗漏 Git 记录而无法安装”的问题。

1. 保留正式 `kernel_result.json`，SDK 从该文件填充 `data_json` 和 `AgentResult.data`，删除两个业务 JSON 的全量比较。
2. 将 `install_best` 提前到补丁验证与清场之后，不再等待搜索完成、检查点完整、Git 历史完整这些过程条件全部通过。
3. 缺少 Git 时允许可靠的测量源码快照及哈希作为替代证据；不能证明补丁与测量对应时，要求补测。
4. 补丁具备安装条件，但搜索或过程记录不完整时，以 `partial` 交付并安装，不伪造“全部搜索完成”或优化轮次。
5. 安装成功后直接收集，不因过程警告触发旧检查点恢复；覆盖安装成功但最终回执尚未写出的崩溃窗口。

沿用现有 Python 进程、CLI、结果文件、检查点、安装记录和交付回执。不增加 Agent 提交工具、独立服务或 CLI 子命令，不修改超参搜索算法，不增加切到 hyperparam 前的安装回执门禁。为保证提前安装后的恢复正确，对现有 Kernel 退出与重派路径作必要的小范围调整。

安装范围仍为现有 `install_best` 支持的实际环境中已存在的 `vllm_ascend/*.py` 文件。CANN、二进制、自定义算子动态库以及新增或删除安装文件不在本方案范围内。

## 2. 通用问题与边界

模型重复填写业务结果会造成时间、计数和说明差异，导致同一补丁在两个出口不一致。检查点未发布和 Git 历史缺失则说明过程记录不完整，不能直接证明补丁无效。

本方案适用于所有 Kernel 调用，不针对某个模型、某次运行或固定目录。性能结果必须绑定被测源码、正确性和真实部署；过程记录缺项可以部分交付，补丁证据缺项仍须补测。

## 3. 执行位置与目标流程

`src/tuner/executors/domain.py` 负责启动、收集和重派 Kernel 子进程。子进程入口是 `kernel_agent_entry.py`，内部调用 `launcher.invoke_kernel`。launcher 是 Kernel 子进程内的 Python 代码，不是额外一层服务。

SDK 调用、交付检查、清场、评审回调和 `install_best` 都由这个子进程内的程序控制。当前评审回调调用 `verify_domain_result`，主要检查结果格式、提案可读性和完整快照，不重新运行性能或精度测试。

修改前主要顺序：

```text
SDK 返回
  → 两份 JSON 比较、停止条件检查
  → 清场
  → 交付契约、检查点轮数、源码历史
  → 独立程序评审 approve
  → install_best
  → invocation_receipt.json
```

实现后的顺序：

```text
测试入口自动记录原始安装指纹、被测源码及测量证据
  → Kernel 落盘一次正式结果
  → SDK 正常结束，程序从正式文件填充业务返回
  → 清场，停止本次实验服务
  → 验证补丁：身份、完整快照、被测版本、正确性、性能收益
  → 独立程序评审 approve（沿用现有回调）
  → 固化最终结果，保存现有安装记录所需的恢复上下文
  → install_best：目标预检、备份、安装和逐目标核验；失败回滚
  → 完成交付回执，汇总过程缺项
  → 编排收集 completed / partial，后续使用已安装源码
```

过程检查可以在安装前读取并分类，便于提前确定最终状态和固化结果，但其警告不再阻塞安装。“提前”是相对于过程条件全部满足而言，不是在每次试验一见提升就覆盖默认环境。

## 4. 哪些检查阻塞安装

| 原检查 | 新处理 | 具体边界 |
| --- | --- | --- |
| SDK 状态、实际 turns、冻结 brief | 安装前保留 | SDK 未正常完成、实际 usage 无效、超既有硬预算或 brief 被改，不借磁盘结果冒充成功；预算策略本身不在本次调整。 |
| SDK 与磁盘结果逐字段相等 | 删除 | SDK 自动读取正式结果，不再要求模型再次填写同一业务对象。 |
| workflow-evaluate 停止凭证、候选搜索覆盖 | 分离检查 | 搜索是否充分影响 completed；未完成搜索可交 partial。涉及所选补丁的测量损坏或版本错配仍阻塞安装。 |
| 结果格式、身份、提案、附件、完整快照 | 安装前保留并消除重复 | 正向结果仍要求一份可安装的累计快照，不能安装身份不符、内容不明或缺必要附件的交卷。 |
| 交卷轮数不超过正式检查点 | 过程警告，可降为 partial | 不再因检查点未发布就拒绝已验证补丁；仍保留检查点用于尚未安装时的恢复。 |
| operator.git 与源码历史 | 允许等价证据 | 快照、哈希及实际运行证据能绑定被测版本即可；无法建立对应关系仍拒绝安装。 |
| 清场与独立程序评审 | 清场保留，评审检查归并 | 清场失败不安装；保留 schema、身份和快照检查，减少重复；评审不再承担 Git 或搜索完整性门槛。 |
| 安装目标、原始指纹、补丁哈希、备份、语法、安装后核验 | 保留 | 直接决定装在哪里、装什么、失败能否恢复，不降为警告。 |
| 正确性与性能收益 | 明确为补丁安装条件 | 核查有效测试，不只采信 claimed_summary；按冻结任务要求判断，不临时增加整网测试要求，也不能把请求成功解释为精度通过。 |

禁止用通用 `except ContractError` 把所有错误改为 warning。必须由产生错误的检查明确分类；未知错误、身份错误、补丁错配、测量内容损坏、部署歧义均阻塞安装。

## 5. 补丁验证如何实现

### 5.1 被测版本与交付版本对应

安装前建立以下关系：

```text
本次身份与冻结部署
  ↔ 基线/候选测试结果及测试条件
  ↔ 候选测试时实际使用的源码快照、文件哈希
  ↔ 正式提案中的全部安装文件及依赖的累计改动
```

优先复用已有 `tests/<label>/validation.json`、`source_files`、源码快照、部署记录及 AISBench 产物。检查补丁所需的完整源码与运行环境，不能只比较一个文件而遗漏依赖的其他改动。

可选 kernel_context 缺席时，普通工程测试脚本仍可使用：在实际测试时保存 `kind=script_accuracy` 清单、完整 case 定义、原始误差结果、独立参考哈希及同目录源码副本。`delivery_checks` 核验这些原始件与交付文件的对应关系，不要求补建支持库计划。完整格式见 [model_loop_ledger.md](../../src/domain_agents/kernel/references/model_loop_ledger.md)。不能在交卷时补写一个 precision_pass=true 代替原始测试。

测试入口在测量前后核验源码未变化，并记录实际起服使用的载体。多节点分别确认。仅对控制机目录算哈希，不能证明远端模型进程使用了它；overlay 试验必须明确文件、路径和实际启用证据。

交卷时才生成的哈希、模型手写“已测过”的说明、与源码没有关联的性能 CSV，不能单独充当被测版本证明。无法绑定时，用现有测试入口对保存的补丁补测，不要求重跑全部热点搜索。

### 5.2 Git 缺失的处理

调整 `verify_source_history`，不再缺 Git 立即拒收：

1. 有可用 Git 历史时，利用其定位源码，再与测量及交付文件核对。
2. Git 缺失或流程未收口时，使用同一版本的可靠测量快照及哈希；通过则允许安装，记录 `source_history_incomplete`。
3. Git 有 pending 候选时，只能安装被单独证明有效的交付快照，不能混入工作区未验证改动。其他未完成候选可以保留为过程缺项。
4. Git、快照、测量互相矛盾，或交付版本无法确认时，阻塞安装，要求澄清或补测，不静默挑选一份记录。

继续保留 Git 工具用于历史追踪、回退和续跑，不为旧实验伪造提交历史。

### 5.3 正确性、性能和搜索完成分离

复用既有测试协议及冻结 brief 的 judge：基线/候选条件可比，结果有效，达到约定的精度或等价性要求，并具有满足既有门槛的性能收益。没有冻结收益阈值时不擅自增加新百分比阈值，但须使用有效重复测量，不能只凭单次最好值。

`validate_model_stop` 拆分“当前补丁是否有有效测量”和“是否允许声明搜索完成”。后者的 continue、停止凭证缺失或过期、未搜索完热点，可转为过程缺项并限制为 `partial`；所选补丁的测量凭证失效不能降级。

未测试的其他候选可以保留 pending 并列出，不再宣称搜索穷尽。当前交付补丁本身未测试，或包含未验证的依赖改动，仍不允许安装。不能先用损坏的候选账算出一个 best 再忽略账本错误；替代证据必须能独立证明当前交付补丁有效。

### 5.4 原始安装指纹自动采集

沿用 `capture_runtime` 和 `workflow/runtime-baseline.json`。在现有源码准备/部署测试入口已知文件列表后、修改默认安装前自动调用。列表来自计划或实际部署源码清单，不要求启动时猜出所有未来文件。新增目标文件时增量采集，已有条目不覆盖。

每个目标保留实际节点、容器、Python 包根目录与原始哈希。采集失败则该补丁不具备自动安装条件。不能到安装前才把已修改源码记作原始基线。

隔离 overlay 场景下默认包通常未变化，但旧实验也必须核对可信原始版本后才能补建基线；不能仅因“现在文件能读”就采信。

## 6. 单一正式结果与状态处理

### 6.1 SDK 返回来源

Kernel 只原子写入一次 `kernel_result.json`；支持库使用现有 deliver CLI，普通工程路径继续按契约直接写正式文件。模型 StructuredOutput 仅填写 `text` 收尾说明；最终 `data_json` 由程序用正式文件内容序列化填充，`AgentResult.data` 使用解析后的同一对象。保留 `data_json`，不设为 null。

给 SDK 根调用增加可选 `result_path`，默认 None。仅 Kernel 显式启用，其他角色和原生子调用不继承。读盘在后端成功结束并断开连接后进行一次，不放进会重复执行的 `_output`。缺文件、非法 JSON 或非对象时明确报错，保留实际 usage 和会话信息。

删除 launcher 三处 `result.data != read_json(context.result_path)`。SDK 异常退出不能因文件存在而进入安装；原有耗尽兜底保留，trace 继续按现有脱敏流程保存。

### 6.2 最终状态归一化

程序在安装前收集过程结论，确定最终状态，避免安装后改变结果摘要导致安装记录与正式文件不一致。

| 补丁条件 | 过程情况 | 最终处理 |
| --- | --- | --- |
| 满足 | 搜索、过程完整，原声明符合事实 | 保持 completed 或原有 partial，安装并交付。 |
| 满足 | 搜索未完成、检查点落后，或 Git 不完整但替代证明有效 | completed 降为 partial，追加缺项说明，安装并交付。 |
| 不满足 | 任意 | 不安装；按现有错误、继续验证或 needs_input 语义处理，不用 partial 绕过补丁验证。 |
| 没有可交付补丁 | 任意 | 沿用负向结果，不能制造空提案的正向交付。 |

优先在现有 `commit_result` 中归一化。兼容模型直接写文件的路径，由 launcher 在安装前调用同一函数：宿主只能将状态降为 partial、追加 `status_detail`，原子更新正式文件，并通过 `dataclasses.replace` 等方式同步不可变 `AgentResult`。不能改补丁内容或把失败改成完成。

SDK 初次返回保留为调用审计，宿主最终状态与归一化原因记入已有交付回执；这属于程序处理结果，不再让模型生成第二份业务 JSON。归一化后重新校验 schema，此后业务对象保持固定。安装使用程序核验后读取的固定补丁字节，安装失败只更新安装/退出记录。

不修改 iteration_log 伪造检查点，也不改 brief。启用轮次额度时，`round_usage` 如实反映正式提交的进度；不足额度不能因安装成功而改成完成。相关校验必须允许“有已验证补丁、但任务未完成”的 partial，不通过另一处轮次比较再次拒收。

过程报告作为内部返回值及已有 `invocation_receipt.json` 的可选 `process_check` 保存，包含检查项、原因、证据路径和降级结论。不扩展封闭的正式结果 schema，不新增回执文件或提交工具。旧回执没有该字段时仍可读。

## 7. 安装与恢复

### 7.1 正常路径

1. SDK 正常结束，确认实际 usage、冻结输入和正式结果有效。
2. 执行既有 finally 清场，失败不安装。
3. 验证补丁、分类过程问题、归一化状态；保留独立程序评审中的身份/schema/完整快照校验，归并重复检查。
4. 固化正式结果和提案；在现有 `runtime-install.json` 中保存本次 attempt、SDK 成功状态、实际 usage、验证摘要和过程结论，供中断恢复使用。
5. 全部目标预检并备份后执行安装，逐目标核验，失败回滚。
6. 成功后写 `invocation_receipt.json`，摘要对应固化结果；不因过程缺项再抛拒收异常。
7. 正常退出，由编排收集 completed/partial。partial 表示任务不完整、有有效成果，不应等同于无成果自动重派。

保留 `_plan` 的节点、容器、Python 和默认包路径约束，以及模糊 PYTHONPATH 部署拒绝安装的行为。候选 overlay 与默认安装目标必须区分，不能把 overlay 生效当作默认包安装完成。

### 7.2 重派与崩溃窗口

| 场景 | 行为 |
| --- | --- |
| 已交付且接受的旧结果 | 直接收集，不因检查点落后重新启动 Kernel。 |
| 未安装，旧卷被拒 | 沿用改名为 kernel_result.json.rejected-时间戳，再 --resume 的流程；改名失败停止重派。 |
| 同一 SDK 会话提前交卷 | 补丁有效可部分交付；不能安装且仍可继续验证时，沿用 rejected-deliveries 归档及剩余预算。 |
| 新调用未写结果 | 报错，不读取已改名的历史结果兜底。 |
| 最终回执写出后异常退出 | 复用现有按 attempt 和结果摘要恢复已提交交付的逻辑。 |
| installed 已写出，最终回执尚未写出就崩溃 | 先核验安装记录、正式结果、提案与各目标实际哈希，补完回执并收集，不恢复旧检查点、不重调模型。 |
| 最后一个目标已安装，但 installed 尚未写出；或仅部分目标安装 | 仍按 preparing 中断处理，核验备份后回滚原始基线；回滚成功才普通重试。不能仅因目标恰好全为候选就冒充已提交成功。 |
| 回滚失败、出现第三种源码、记录无法归属本次运行 | 阻断自动重派和源码恢复，明确报告环境状态待处理。 |

安装收尾恢复必须发生在旧卷归档、`begin_attempt` 的 `_restore` 和正式文件清理之前。外层重派应先调用 Kernel 安装恢复逻辑，再决定收集还是隔离；不能只改 begin_attempt，因为旧结果可能已先被外层改名。

恢复在工作区锁内执行。不能仅凭 state=installed 信任成功，必须核对本次 brief、attempt、固定结果/提案及目标实际哈希。验证通过后只补写已有回执，不重新判断搜索是否充分，不重新扣模型预算。重复恢复幂等。

## 8. 文件与函数级修改

下表对应本次实现的代码位置。

| 文件/函数 | 具体修改 |
| --- | --- |
| [agent.md](../../src/domain_agents/kernel/agent.md) | 更新交卷段：正式结果写一次，模型只填 text，data_json 由程序填充。保留工作纪律，允许有验证成果但过程不完整时 partial，不要求补造历史。 |
| [models.py](../../src/domain_agents/common/agent_sdk/models.py)、[sdk.py](../../src/domain_agents/common/agent_sdk/sdk.py) | AgentCall/run_role 增加可选 result_path；根调用显式传入，子调用不继承；成功后一次读盘填充业务返回再写 trace，失败保留 usage/error。 |
| [claude.py](../../src/domain_agents/common/agent_sdk/claude.py) | 按当前调用是否配置 result_path 选择 text-only 模型 schema，调整 _options/_prompt/_output；默认 RESULT_SCHEMA 不变，不在 _output 多次读文件。 |
| [launcher.py](../../src/domain_agents/kernel/launcher.py)：_run_model_loop/_invoke_kernel | 传正式路径、删除三处对象比较；区分补丁拒收与过程缺项；轮次落后不再直接拒收。组织验证、过程分类、状态固化、评审、安装和回执，安装后不再因过程警告拒收。 |
| [model_loop.py](../../src/domain_agents/kernel/model_loop.py)：validate_model_stop | 拆分搜索完成与当前补丁有效性检查，返回明确分类；partial 不强制完整搜索结束，测量失效仍阻塞。调整相关 round_usage 语义，不伪造进度。 |
| [artifacts.py](../../src/domain_agents/kernel/artifacts.py)：inspect_output/verify_source_history/pack/commit_result | 保留结构校验，为版本证明增加测量快照替代路径；pack 读取原始源码时支持可信快照，不因清单保留 source_commit、但 Git 缺失就无法打包。提取共享的补丁验证、过程报告和状态归一化函数，兼容直接落盘路径。 |
| [delivery.py](../../src/domain_agents/kernel/delivery.py)：deliver/result_object | 将 deliver 开头的停止条件硬拒收改为共享分类逻辑，避免尚未落盘就被搜索条件挡住；按真实正式进度生成 round_usage，支持有效补丁的 partial。现有 CLI 的参数和入口不变。 |
| [delivery_checks.py](../../src/domain_agents/kernel/delivery_checks.py)（新增内部模块） | 集中实现 verify_patch/normalize_delivery，复用既有收益判定、case 覆盖与数值检查；验证测量源码、累计交付与正确性证据，区分过程缺项。它是 Python 共享函数，不新增 Agent 工具或 CLI。 |
| [testing.py](../../src/domain_agents/kernel/testing.py)、[distributed.py](../../src/domain_agents/kernel/distributed.py) | 准备/部署前自动采集默认安装文件基线；沿用源码前后哈希、运行载体和多目标记录；测量快照不依赖 Git 才能保存。 |
| [aisbench.py](../../src/domain_agents/kernel/aisbench.py)：prepare/collect | 模型服务测量也绑定实际 overlay 源码、部署和性能/正确性结果；沿用现有输入/产物，不只完善本地 self-test。无法识别实际源码时要求补测，不用模型自报补全。 |
| [runtime_install.py](../../src/domain_agents/kernel/runtime_install.py)：capture_runtime/install_best | 保留安装安全检查；扩展现有安装记录保存恢复上下文；提取安装收尾/回滚恢复函数，支持 preparing 中断和重复执行。 |
| [kernel_agent_entry.py](../../src/domain_agents/kernel/kernel_agent_entry.py)：spine_review | 保留独立程序验账，整理与 inspect_output 的重复项，更新注释，不描述为独立性能复测。 |
| [lifecycle.py](../../src/domain_agents/kernel/lifecycle.py)：run_attempt/observe_exit；[checkpoints.py](../../src/domain_agents/kernel/checkpoints.py)：begin_attempt | 在旧源码恢复前处理安装收尾；已有回执继续幂等；已安装交付不能被旧检查点覆盖或清空正式结果。 |
| [domain.py](../../src/tuner/executors/domain.py)：重派/collect | 在旧卷隔离前接入 Kernel 安装恢复；已提交 partial 直接收集。只调整 Kernel 自身恢复，不增加 hyperparam 切换门禁。 |
| [domain_agent_io_contract.md](domain_agent_io_contract.md) | 同步单一来源、部分交付、过程警告和安装成功语义；沿用现有状态，不新增 installed 业务状态。 |

优先在现有模块提取共享函数，不另建工作流。外层 collect 可保留输入边界验账，但不重复性能测量、安装或要求 Git/检查点完整。

必须检查整条调用链，不能只改 launcher：当前 deliver 在打包前已调用 validate_model_stop，commit_result 又调用一次；pack 也可能依赖 Git 读取原始源码。上述入口应复用同一分类与替代证据逻辑，否则仍可能在正式结果落盘前被原门槛拦住。

## 9. 历史工作区兼容

已有最终回执和有效安装记录的结果直接收集。未安装的历史候选可复用可信测量、源码快照和原始环境指纹；缺少版本绑定时用固定补丁补测，不要求重跑全部搜索，也不伪造 Git 或检查点。

新模型测量通过现有 AISBench 准备/收集入口自动绑定各目标实际包路径、整个包的 Python 源码指纹、冻结部署和原始测量产物。该探针在同样的解释器/容器/服务环境中解析包路径，不代替实际 worker 的加载与集成取证。model-history 中使用 evidence_dir 相对路径 measurement_ref 指向 perf-results.json、correctness_ref 指向对应算子验证结果（支持路径数组），source_files 使用测量输出的 source_binding.files。没有这些可靠绑定的旧记录必须补测后交付。

增加通用轮次缺口原因 partial_delivery，表示有已验证成果但搜索/过程未完成。仅 Kernel 的 partial 结果可使用该原因；外层仍核对冻结配额与已发布进度，不新增业务状态。

## 10. 验收标准

| 用例 | 必须达到的结果 |
| --- | --- |
| 单一交卷 | SDK data_json 解码为正式文件对象，AgentResult.data 来源相同；收尾说明不同不拒收，生产逻辑无全量对象比较。 |
| 文件/SDK 异常 | 文件缺失、损坏、非对象明确报错；SDK 失败、取消、超时或实际预算违规时不借文件进入安装，清场仍执行。 |
| 缺 Git、有替代证据 | 快照、实际运行载体、正确性和性能均对应交付时安装成功，记录缺项并交 partial，不要求补造 Git。 |
| Git 与测量冲突 | 不安装，明确报告矛盾，不静默切换证据掩盖冲突。 |
| 检查点落后 | round 0、交卷有已验证优化，不单凭轮数差拒收；安装并交 partial，正式进度保持真实。 |
| 搜索未完成 | 其他 pending 热点或停止策略 continue，不妨碍已验证完整补丁以 partial 安装；列出剩余工作，不宣称穷尽。 |
| 额度不足 | round_usage 如实报告不足，已有补丁可部分交付，不被其他额度比较重新拒收或伪造达标。 |
| 版本不明或文件被改 | 缺测量绑定、哈希不同、overlay 未实际启用时不安装，要求固定补丁补测。 |
| 正确性或性能不达标 | 不安装，不能降为过程警告，也不能只依赖 claimed_summary 放行。 |
| 安装基线和目标 | 每个目标自动记录真实包指纹，已有条目不覆盖；路径、节点、容器或原始哈希不符时不替换文件。 |
| 安装失败 | 所有目标 prepare 后才替换；节点失败或未知写入结果均回滚并核验，回滚失败阻断重派。 |
| installed 后、最终回执前崩溃 | 恢复在旧卷归档和源码恢复前核验并收尾，不调用模型、不恢复 round 0；重复执行幂等。 |
| preparing 中断 | 注入最后一个目标写完但 installed 未写出、部分目标写完等故障，恢复均可回滚原始基线，不留下 P/D 版本分裂。 |
| 安装记录不匹配 | 与本次 brief、结果、提案不符，或目标出现第三种源码，不认定成功、不盲目覆盖。 |
| 收集与旧卷隔离 | 已接受 partial 直接收集；未安装旧卷仍先改名，失败不重派；新调用不读归档结果。 |
| 其他角色 | result_path 未设置时量化、OptiX 和子调用行为不变，SDK 原有测试通过。 |
| 后续继承 | 使用两个模拟目标实际包执行安装，再启动全新 Python 进程验证导入补丁值；真实部署的 P/D 请求与性能继承需在 NPU 环境验收。无需新增切换门禁。 |

测试集中在已有 SDK、Kernel 和编排测试中，覆盖 test_launcher、test_model_loop、test_source_git、test_runtime_install、test_lifecycle、检查点与 spawn/collect；为 self-test 和 AISBench 源码绑定补充测试。崩溃窗口使用故障注入和模拟 RPC，不依赖大量昂贵模型实验。

```powershell
python -m pytest tests/domain_agents/common/agent_sdk tests/domain_agents/kernel tests/tuner/test_kernel_workflow_retry.py tests/tuner/test_domain_spawn_collect.py -q
```

本地验证记录及环境限制见下节；以上真实部署验收项不以模拟测试替代。

## 11. 本地验证记录与限制

本次核心回归：**440 passed、14 skipped、66 subtests passed**。范围包括公共 SDK（排除缺依赖的 native_agents 测试模块）、Kernel（排除原分支已失败的 knowledge 和 domain_contract 模块）、Kernel 重派、AISBench 原生产物绑定/PD 和外层轮次预算。

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
$env:PYTHONPATH=(Join-Path (Get-Location) 'src')
python -m pytest -p pytest_asyncio.plugin tests/domain_agents/common/agent_sdk --ignore=tests/domain_agents/common/agent_sdk/test_native_agents.py tests/domain_agents/kernel --ignore=tests/domain_agents/kernel/test_knowledge.py --ignore=tests/domain_agents/kernel/test_domain_contract.py tests/tuner/test_kernel_workflow_retry.py tests/tuner/test_aisbench_baseline_native.py tests/tuner/test_aisbench_pd.py tests/tuner/test_round_budget.py -q
```

包含上述原失败模块及 spawn/collect 的扩展回归：**299 passed、22 failed、14 skipped、620 subtests passed**。对修改前 HEAD 的隔离副本运行对应失败测试，22 项全部复现且失败清单一致：4 项 Windows 临时目录路径判断、1 项已有 max_turns=None 契约预期差异、16 项外部工程/技能依赖缺失、1 项多节点 service_ports fixture 缺键。本次未修改这些无关问题。

SDK 文件读取、错误处理和子调用隔离使用模拟后端验证；当前环境未安装 claude_agent_sdk，依赖它的原生连接/子代理测试无法执行。Ruff 未安装，已检查 Python AST 和 git diff --check。未连接真实模型服务或执行远程安装；两个模拟目标使用真实 Python 文件和子进程覆盖安装、导入、回滚及故障恢复，不代表已完成 NPU 性能和整网部署验收。

最后调整正常收集路径后，针对 SDK、生命周期、安装、检查点和 Kernel 重派复跑：**69 passed、7 skipped**；正常终态收集不重复探测远端目标，故障恢复仍核验实际安装状态。
