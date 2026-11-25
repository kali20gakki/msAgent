# Role 接入轮次与时间控制说明

这份说明面向量化、超参等 role 的实现负责人。workflow 负责分配、传递和汇总预算；role 负责内部消费、保存进度、主动收尾和返回结果。目前只有 Kernel 已实现内部消费，其他 role 不会因为收到预算字段就自动具备判停能力。

**先明确：之前给出的七个字段只是 `handoff_brief.json` 中 `process.budget_control` 的内容，不是整个文件。** 完整输入还包括模型、设备、基线、测量协议、工作区和输出路径，见第2节。

## 1. 哪些文件由谁写

以量化 role 为例。量化尚未在当前内置 registry 注册；本文假设负责人已完成注册和轮次核验适配，用它说明接入方式。

```text
<run>/
  state/
    budget-plan.json                 # workflow 写：冻结分配计划
    budget-usage.json                # workflow 写：进程状态和已核验完成数
  domains/quant/c0-r1/
    handoff_brief.json               # workflow 写：本次调用的完整只读输入
    spawn.json                       # workflow 写：进程和启动记录
    result.json                      # role 写：最终返回，实际路径以 brief 为准
    evidence/
      state.json                     # 示例：复用本模块已有状态/检查点文件
      trials/...                     # 示例：复用已有配置、测试、回退证据
    scratch/
```

`state.json`、`trials/` 是**示例名字，不要求模块新增这些文件**。模块已有 checkpoint.json 或其他状态文件时，在原文件加字段即可。下文用 evidence/state.json 代表这个已有文件。Kernel 实际使用 .kernel-checkpoints/latest.json 等文件，不使用此示例文件。

| 文件 | 谁写、何时更新 | role 是否修改 |
|---|---|---|
| `<run>/state/budget-plan.json` | workflow：基线后首次确定分配，随后冻结 | 不能 |
| `<run>/state/budget-usage.json` | workflow：初始化、首次启动、collect核验、进程退出、任务结束 | 不能 |
| 工作区 handoff_brief.json | workflow：首次发车前填实际开始和截止；同一调用重试沿用 | 只读，不能改预算 |
| 工作区 spawn.json | workflow：启动或重试时登记进程 | 不能 |
| 本模块已有状态/检查点JSON | role支持程序：启动、尝试开始、阶段变化、完整轮结束、收尾、结束 | 可以，程序维护一致性 |
| 本模块已有trial/测试JSON | role实际执行和验证程序：配置尝试、测量、保留/回退后 | 可以，保存真实证据 |
| process.result_path指定的JSON | role交付程序：收尾、状态及证据保存成功后 | 可以，按原结果协议 |

数据流是：

```text
workflow 写 handoff_brief.json
  → role 读预算，在自己的已有状态文件里更新进度和证据
  → workflow 的 collect 调用本 role 的 verify_usage()
  → 验证器读已发布状态及证据，返回核验后的完成数
  → workflow 写 budget-usage.json
```

role 不直接修改 run 级两个JSON，也不调用 tuner.budget.record() 来更新它们。

## 2. 完整 handoff_brief.json 示例

下面是**完整结构**的单机量化输入示例，没有省略顶层字段。路径、模型、版本、时间和校验码是演示值，不能照抄启动生产任务。示例按“已注册轮次验证器”展示，所以 schema_version=1.5，包含 process.round_budget 和 process.budget_control。实际也可能使用外挂 bench_spec 或多机服务图，应读取真实输入。

```json
{
  "schema_version": "1.5",
  "brief_id": "quant-c0-r1",
  "run_id": "demo",
  "domain": "quant",
  "cycle": {"macro_cycle": 0, "round": 1},
  "caller": "spine:tuner_orchestrator@example-code-id",
  "identity": {
    "model": {
      "name": "demo-model",
      "path": "/models/demo-model",
      "dtype": "bfloat16",
      "parallelism": {"tp": 2}
    },
    "framework": {
      "name": "vllm-ascend",
      "versions": {
        "vllm": "0.10.1",
        "vllm_ascend": "0.10.1rc1",
        "torch_npu": "2.5.1",
        "cann": "8.2.RC1"
      }
    },
    "hardware": {
      "topology": "single_node",
      "nodes": [{"host": "npu-host-01", "role": "head", "npu": "Ascend910B4", "cards": [0, 1]}]
    }
  },
  "objective": {
    "user_goal": {"declared": true, "metric": "throughput_qps", "op": ">=", "value": 110},
    "maximize": "throughput_qps",
    "constraints": {
      "golden_pass_required": true,
      "no_regression_axes": [],
      "forbidden_changes": ["tp_degree"],
      "latency_slo": {}
    }
  },
  "workload": {"isl": 1024, "osl": 128, "conc": 8, "anchor_point": "npu-host-01:cards-0-1"},
  "baseline_reference": {
    "effective_config": {
      "serving_flags": {"model": "/models/demo-model", "port": 8008, "tensor-parallel-size": 2},
      "env": {},
      "launch_recipe": "/runs/demo/baseline/resolved.json",
      "code_edits": []
    },
    "launch": {
      "argv": ["vllm", "serve", "/models/demo-model", "--port", "8008", "--tensor-parallel-size", "2"],
      "env": {},
      "recipe_ref": "/runs/demo/baseline/resolved.json",
      "multi_node": null
    },
    "metrics": {"throughput_qps": 100},
    "noise_band_pct": 1.0,
    "artifacts_dir": "/runs/demo/baseline"
  },
  "measurement_protocol": {
    "judge": {"metric": "throughput_qps", "op": ">=", "value": 110},
    "scoring": "same-window same-machine pair, median of 3, candidate vs baseline",
    "warmup_runs": 1,
    "measure_runs": 3,
    "golden_check": true,
    "bench_protocol": {"tool": "aisbench", "input_len": 1024, "output_len": 128, "batch_size": 8, "num_prompts": 64}
  },
  "resource_grant": {
    "nodes": [{"host": "npu-host-01", "cards": [0, 1]}],
    "service_ports": {"npu-host-01": [8008]},
    "lease_window_s": 14400,
    "ownership": "本次调用只能使用授予的设备和端口",
    "release_terms": "本角色主动收尾并释放本次资源",
    "self_test": "本角色按冻结的测量协议自测并保存证据"
  },
  "shared_evidence": {"prior_artifacts": []},
  "process": {
    "workspace_dir": "/runs/demo/domains/quant/c0-r1",
    "scratch_dir": "/runs/demo/domains/quant/c0-r1/scratch",
    "evidence_dir": "/runs/demo/domains/quant/c0-r1/evidence",
    "result_path": "/runs/demo/domains/quant/c0-r1/result.json",
    "read_only_paths": ["/runs/demo/baseline/resolved.json", "/runs/demo/baseline", "/models/demo-model"],
    "deadline_wall_clock_s": 14400,
    "budget": {"max_turns": 250},
    "time_budget": {"total_s": 14400, "elapsed_s": 3610, "remaining_disposable_s": 8990},
    "prior_state": null,
    "round_budget": {
      "plan_id": "budget-example",
      "plan_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
      "allocation_id": "budget-example:quant",
      "unit": "quant_configuration/v1",
      "assigned_rounds": 6,
      "attempt_limit": null,
      "semantics": "cap"
    },
    "budget_control": {
      "version": 2,
      "plan_id": "budget-example",
      "allocation_id": "budget-example:quant",
      "max_rounds": 6,
      "max_s": 3000,
      "started_epoch": 1800003610,
      "deadline_epoch": 1800006610
    }
  }
}
```

读取预算是 `brief["process"]["budget_control"]`，而不是把整个brief当作预算对象。路径从process读取，不另选源码公共目录。

**三个“轮”不要混淆**：cycle.round=1是role在workflow里的调用编号，工作区r1与它对应；max_rounds=6是本次调用最多完成6个业务轮；max_turns=250是旧SDK会话参数，不是业务轮数。一次调用内部可以尝试多个配置，不需要每轮重启role。

### 2.1 字段含义与空值

| 字段 | 含义及处理 |
|---|---|
| budget_control.version | 统一预算接口版本2，和brief的schema版本不是一回事 |
| plan_id | 整个run的预算计划身份 |
| allocation_id | 本role此次分配的身份，本地状态、结果必须一致 |
| max_rounds | 完整业务轮上限，null表示不限，不要求执行满 |
| max_s | 原计划分给本role的秒数，null表示没有角色时长上限 |
| started_epoch | workflow首次发车写入的Unix秒时间戳，重试不改 |
| deadline_epoch | 实际优化截止时间戳，null表示时间不限 |
| round_budget.assigned_rounds | 兼容字段名，cap模式下与max_rounds一致 |
| round_budget.semantics | cap表示上限，允许收敛或完成目标等提前退出 |
| round_budget.attempt_limit | 新模式为null，不另设隐藏的尝试次数上限 |

**时间是否受限看deadline_epoch，不单看max_s。** max_s=null时，总任务截止仍可能使deadline_epoch有值。workflow已算好有效截止：

```text
deadline_epoch = min(首次角色启动 + 角色分配时长,
                     任务总截止 - 20分钟最终测量 - 10分钟收尾)
```

不存在的限制不参与min。role不重新分配总预算、不再扣一次30分钟；但仍须在自己的窗口内给回退、保存、停服和总结留时间。

未配置轮次和时间时，新调用也可以带budget_control，但max_rounds、max_s、deadline_epoch为null。字段缺席可能是旧调用，应进入明确的旧协议兼容路径，不能自行补默认上限。正式启动的v2 brief中started_epoch应有值；不能拿预装配阶段started_epoch=null的输入自行补当前时间执行。

process.time_budget只是装配时的任务概况，不会持续刷新。新预算接入后，不应又把lease_window_s、deadline_wall_clock_s、budget.max_turns当成隐藏的4小时或250 turns调优上限；设备、端口等资源授权仍必须遵守。各负责人需要核对自己的启动器和SDK包装，本次没有替其他role修改这些内部逻辑。

## 3. role自己的JSON怎么刷新

### 3.1 首次启动：在已有状态文件保存原预算和初始进度

下面是**建议的私有结构示例，不是workflow强制的统一schema**。模块可以沿用原字段名，但必须让验证器还原预算身份、完成数和证据。示例文件为evidence/state.json。

```json
{
  "budget_state": {
    "plan_id": "budget-example",
    "allocation_id": "budget-example:quant",
    "max_rounds": 6,
    "max_s": 3000,
    "started_epoch": 1800003610,
    "deadline_epoch": 1800006610,
    "completed_rounds": 0,
    "attempts_started": 0,
    "active_attempt": null,
    "phase": "optimization",
    "stop_reason": null,
    "ended_epoch": null,
    "updated_epoch": 1800003610
  },
  "attempts": [],
  "best": {"implementation": "baseline", "evidence_refs": []}
}
```

首次启动从brief保存原身份、上限和时钟。恢复时读取旧文件并核对，不能再初始化为0。completed_rounds是完整闭环完成数；attempts_started是开始过几次尝试，失败也可能占一次尝试；active_attempt是当前尝试。phase是模块内部阶段，不是改workflow的相位。

### 3.2 开始一次尝试：增加尝试数，不增加完成数

先检查是否允许开始，再保存配置身份、开始时间、阶段，之后才改配置或执行。下面是完成第1轮、开始第2次尝试后的**完整状态示例**：

```json
{
  "budget_state": {
    "plan_id": "budget-example",
    "allocation_id": "budget-example:quant",
    "max_rounds": 6,
    "max_s": 3000,
    "started_epoch": 1800003610,
    "deadline_epoch": 1800006610,
    "completed_rounds": 1,
    "attempts_started": 2,
    "active_attempt": {"attempt_no": 2, "configuration_id": "quant-config-B", "started_epoch": 1800004100, "step": "accuracy_check"},
    "phase": "optimization",
    "stop_reason": null,
    "ended_epoch": null,
    "updated_epoch": 1800004200
  },
  "attempts": [
    {
      "attempt_no": 1,
      "configuration_id": "quant-config-A",
      "business_round_no": 1,
      "state": "completed",
      "started_epoch": 1800003620,
      "ended_epoch": 1800004090,
      "decision": "rollback",
      "final_state_verified": true,
      "effective_implementation": "baseline",
      "evidence_refs": ["trials/A/config.json", "trials/A/accuracy.json", "trials/A/performance.json", "trials/A/rollback.json"]
    }
  ],
  "best": {"implementation": "baseline", "evidence_refs": ["trials/A/rollback.json"]}
}
```

第1次配置完整执行、验证并回退，所以完成1轮；第2次仍在精度检查，不能计第2轮。下一次尝试未必对应下一个业务轮号：失败、中断可能不计轮，business_round_no只分给完整结束的业务轮。

阶段从accuracy_check变为performance_check等时，更新active_attempt.step、真实结果和updated_epoch。**阶段变化不增加completed_rounds，不重设整个role的started_epoch/deadline_epoch。**

### 3.3 一轮结束：先保存证据，再一起发布完成记录

负责人先定义业务轮。例如量化是一种配置的执行、精度/性能判定及保留或回退；超参是一组参数的执行、效果判定及保留或回退。具体哪些失败情况算完整轮，必须在模块说明和验证器中一致定义；一次工具调用或模型回复不能直接算一轮。

完整轮发布顺序：

1. 保存实际配置、测试、生效验证、保留/回退等原始证据。
2. 验证最终有效实现，记录真实decision和证据引用；回退也必须确认成功。
3. 在原状态/检查点的一次提交中加入完成记录，分配连续business_round_no，completed_rounds加1，清空active_attempt，同步best和updated_epoch。
4. 发布成功后才能开始下一次尝试或生成最终结果。

沿用已有检查点事务；若原模块只有一个JSON，可用“同目录临时写入＋原子替换”，配合原有写锁。临时文件不是新增一套轮次台账。不要先把计数写成2，再分开保存第2轮证据，否则workflow可能读到不一致的中间状态。

中断、局部失败或未完成闭环：保存尝试和恢复材料，**不因开始过就加完成数**。同一轮重复提交必须幂等，不能再加1；尝试身份、证据和结束记录都要能核对。Kernel使用operator-finish/operator-abort处理自己的规则，其他role无需调用这些Kernel命令。

### 3.4 收敛或到上限：先标记收尾，再返回结果

例如完成2轮后满足无收益条件，在已有文件将budget_state改成下面内容。**本段仅展示state.json中的budget_state字段，不是整份文件**；attempts还须保存第1、2轮真实记录，不能只写数字2。

```json
{
  "plan_id": "budget-example",
  "allocation_id": "budget-example:quant",
  "max_rounds": 6,
  "max_s": 3000,
  "started_epoch": 1800003610,
  "deadline_epoch": 1800006610,
  "completed_rounds": 2,
  "attempts_started": 2,
  "active_attempt": null,
  "phase": "closing",
  "stop_reason": "no_gain",
  "ended_epoch": null,
  "updated_epoch": 1800004600
}
```

此后不启动新优化，保存best、验证必要回退、停止本次服务和子进程、生成总结。收尾完成再将phase改成finished，填真实ended_epoch/updated_epoch，保存最终状态，最后生成result。到上限是停止新优化的原因，不能跳过总结。

### 3.5 更新时机速查

| 时机 | role自有状态更新 | 完成数是否加1 | 时间处理 |
|---|---|---|---|
| 首次启动 | 保存原身份/上限/时钟，初始化进度 | 否，初始化0 | 复制brief原值 |
| 重试/恢复 | 核对原状态、证据、有效实现并恢复阶段 | 否，保留原值 | 停机时间也计入墙钟，不延长截止 |
| 尝试开始 | attempts_started加1，设置active_attempt | 否 | 记录该尝试开始时间 |
| 长步骤结束/阶段切换 | 保存真实阶段、结果和证据 | 否 | 现算剩余，原截止不变 |
| 完整轮发布成功 | 保存闭环和best，清空active_attempt | 是，只加一次 | 记录本轮结束时间 |
| 中断/不完整尝试 | 保存中断和恢复，按模块规则结清active_attempt | 否 | 不重领预算 |
| 准备收尾 | stop_reason、closing阶段 | 否 | 留足收尾窗口 |
| 收尾完成 | finished、真实结束时间和最终证据 | 否 | 填ended_epoch |

## 4. 时间要不要每秒刷新JSON

**不需要每秒改JSON，也不要持续重写剩余时间。** 保存首次started_epoch和固定deadline_epoch，判定时计算：

```python
remaining_s = None if deadline_epoch is None else deadline_epoch - time.time()
used_s = time.time() - started_epoch
```

判定时remaining_s可以为负，表示已超优化截止，不能因此改出新窗口。显示可用剩余0及超出秒数；结束后用ended_epoch计算耗时，避免结束后继续增长。多节点使用一致的时间基准，不能每节点重设起点。

至少在接收任务后、每个业务轮开始前、长步骤前后、轮结束、恢复后检查。长工具调用要有有限超时或可中断机制，避免直到数小时调用结束才发现预算到限。工具超时后处理失败/回退并收尾，不能连带取消负责总结的整个role/SDK会话。

轮次和时间是“或”关系，任一到限就停止新优化；达标、收敛、候选耗尽也可以提前结束。进行中的轮按安全边界完成或中断恢复，只有满足完整轮定义才计数。

有时间限制时建议参考Kernel的下一轮预估：

```text
预计所需 = max(agent对完整下一轮的估算,
                最近最多3个完整业务轮的最长实际耗时) × 1.25 + 角色收尾时间
剩余时间必须大于预计所需，才开始下一轮。
```

Kernel已实现至少120秒收尾、估算证据核验和启动前复查。其他role需要自行接入这条规则或明确的模块规则，不能认为workflow已经替它执行预估。首轮参考已有基线/编译/测试耗时，未知不能当0；确实无法估算或执行就保存原因并交接。已到轮数上限或已达标无需再估下一轮。

workflow不因预算发送TERM/KILL，role即使超时仍须自己完成收尾；workflow显示真实超出并等待。负责人要排查现有启动器/SDK里硬截断整个role的预算定时器，保留工具级保护。显式用户取消和实际崩溃走独立路径。

## 5. 怎样让workflow读到完成数

### 5.1 在registry登记验证器

在src/tuner/domains/registry.py对应role条目加以下三项，保留原entry、invocation等启动配置：

```python
"round_protocol": "round_budget/v1",
"round_unit": "quant_configuration/v1",
"round_validator": "your_package.budget:verify_usage",
```

protocol沿用已有v1字符串，计划/budget_control为version2、brief为schema1.5，不是同一个版本号。round_unit表达本模块业务单位。role本身尚未注册时，需先完成正常workflow接入，增加预算字段不会自动产生能启动的role。

登记后workflow才会提供process.round_budget并核验轮数。无验证器的role也能收到budget_control和时间观察，但完成数为null/未核验；不能把未知当0，也不能随便在result增加round_usage，当前接口会拒绝没有对应grant的轮数申报。

### 5.2 实现verify_usage(brief, run_root, claimed=None)

这是由workflow调用的**只读核验函数**，不是执行优化或更新完成数的函数。接口伪代码如下，省略号处需由负责人实现真实核验，不能直接上线：

```python
def verify_usage(brief, run_root, claimed=None):
    # 从brief解析本次workspace，读本模块已发布的状态与真实证据。
    # 核对allocation、原时钟、连续完成轮号、配置身份、证据和最终状态。
    verified_count = ...
    verified_reason = ...
    value = {
        "allocation_id": brief["process"]["round_budget"]["allocation_id"],
        "assigned_rounds": brief["process"]["round_budget"]["assigned_rounds"],
        "completed_rounds": verified_count,
        "quota_status": "running" if claimed is None else "finished",
        "shortfall_reason": None if claimed is None else verified_reason,
        "state_ref": "evidence/state.json"
    }
    if claimed is not None and claimed != value:
        raise ValueError("round_usage differs from verified persisted state")
    return value
```

返回值**严格只有上述6个字段**，不能塞time、active_attempt等额外字段，当前协议封闭校验。本文约定state_ref为工作区相对路径，验证器自己负责安全解析和核验，不能越界任意读取。

至少检查：

- 本地allocation_id、分配上限、原始开始和截止与brief一致；round_budget与budget_control的身份和轮数一致。
- 完成数是非负整数，业务轮号连续，可从真实闭环重新数出，有上限时不超上限。
- 配置身份、测试、生效和保留/回退证据真实存在且属于本轮，沿用已有校验码/检查点机制防止发布后覆盖。
- active_attempt、失败、中断没有误算；同一提交重复读取不多记，恢复不清零。
- 结束原因可独立证明：max_rounds确实到数，time_exhausted确实到时或达到明确的收尾边界，no_gain满足模块收敛规则，预估不足有真实估算依据。
- claimed不为空时，与已保存最终状态和核验结果完全一致；failed/needs_input也不能直接相信申报数字。

claimed=None用于运行中核验，返回running、原因null。即使本模块phase已closing/finished，也由workflow等待进程退出后才最终验收。状态未初始化或证据无效时抛ValueError/OSError，workflow会记录未核验和错误，不能编造完成数。

### 5.3 workflow何时刷新budget-usage.json

当前实现：每次domain.collect检查进程后，对已登记round_budget的role调用tuner.round_budget.refresh_usage()，再调用本模块verify_usage(..., claimed=None)，核验后由tuner.budget.record()写汇总。

role每轮结束立即发布自有状态，workflow在**下一次collect读取时**刷新汇总；不是每次文件变化都同步通知，也不是每秒推送。不要为同步而直接改run级文件。单纯输出“完成第2轮”的模型进度消息不代替文件和核验。

已完成2轮、尚在收尾时，汇总可能含下列内容。**这里仅展示budget-usage.json中的domains.quant字段，不是整份文件**：

```json
{
  "status": "running",
  "started_epoch": 1800003610,
  "deadline_epoch": 1800006610,
  "allocation_id": "budget-example:quant",
  "assigned_rounds": 6,
  "completed_rounds": 2,
  "quota_status": "running",
  "shortfall_reason": null,
  "state_ref": "evidence/state.json",
  "verified": true
}
```

进程真正退出且最终结果核验通过后，workflow将status改finished、写ended_epoch/stop_reason，保存最终round_usage中的finished和真实shortfall_reason。status表示workflow观察的进程状态；quota_status是轮次核验协议状态，不能混为一谈。超时但进程仍活着，status仍running。

通用验证器只返回6个字段。Kernel另有专门适配读取active_attempt、attempts_started、turns_used；其他role不能假定这些私有细节会自动全部进入汇总，保存在原状态文件供验证器读取即可。workflow显示时间余量/耗时/超时秒数时按固定时钟现算，不要求持续上报remaining_s。

## 6. 最终result.json怎么写

沿用原结果协议，登记验证器后使用schema1.4，增加round_usage。先保存最终状态和证据，再原子写process.result_path。不要每轮结束都写一次最终result。

下面是**完整结果结构示例**：两种配置均完成验证并回退，真实收敛后保留baseline，无可交付改进，所以零提案、status=exhausted。timing对应开始1800003610、结束1800004610、耗时1000秒。如果有可交付best，应按原协议交completed/partial及真实完整提案，不能照搬此零提案例子。

```json
{
  "schema_version": "1.4",
  "brief_id": "quant-c0-r1",
  "status": "exhausted",
  "status_detail": "两种配置完成验证并回退，达到无收益收敛条件，保留baseline。",
  "identity_echo": {
    "model_name": "demo-model",
    "framework_name": "vllm-ascend",
    "framework_version": "0.10.1rc1",
    "nodes": [{"host": "npu-host-01", "cards": [0, 1]}]
  },
  "proposals": [],
  "iteration_log": null,
  "private_state": "evidence/state.json",
  "claimed_summary": {
    "best_proposal_id": null,
    "claimed_e2e_delta_pct": null,
    "claimed_vs": "baseline_reference",
    "best_round": null
  },
  "provenance": {
    "agent": {"name": "quant-agent", "version": "example", "runtime": "agent-sdk"},
    "timing": {
      "started": "2027-01-15T09:00:10Z",
      "ended": "2027-01-15T09:16:50Z",
      "wall_clock_s": 1000,
      "turns_used": 38
    },
    "budget_exhausted": false
  },
  "round_usage": {
    "allocation_id": "budget-example:quant",
    "assigned_rounds": 6,
    "completed_rounds": 2,
    "quota_status": "finished",
    "shortfall_reason": "no_gain",
    "state_ref": "evidence/state.json"
  }
}
```

shortfall_reason是兼容字段名，在cap模式表示结束原因，不表示必须补齐剩余轮数。finished必须有非null原因，running必须原因null。常用原因：

| 原因 | 应有事实 |
|---|---|
| max_rounds | 完整业务轮达到分配上限 |
| time_exhausted | 按原有效截止到时，或进入模块明确定义的时间收尾边界 |
| insufficient_time_for_next_round | 剩余不足完整下一轮估算＋收尾，保存估算依据 |
| goal_reached | 真实测量满足目标 |
| no_gain | 达到模块定义的连续无收益条件 |
| candidates_exhausted | 无可执行候选，有候选状态和证据 |
| needs_input | 确实缺材料/授权等，result.status也为needs_input |
| execution_failed | 真实故障，result.status也为failed |

其他允许值见domain_agents/common/round_budget.py，不能自造协议不接受的原因；细节放本模块报告或status_detail。private_state是可选的工作区相对路径恢复指针，不能写绝对路径；round_usage.state_ref由本模块验证器解释，本文也使用工作区相对路径。两者可以指向同一文件，但前者用于恢复材料传递，后者用于完成数核验，职责不同。

workflow只在进程退出后最终核验result/round_usage。结果提前写出但进程还在总结或审核时会继续等，不进入下一role；不要开后台进程或空轮询等待截止来假装跑满预算。

## 7. 重试、恢复和丢文件

- 同一逻辑调用重试：沿用原brief、工作区、allocation_id，读旧状态和证据，恢复安全步骤；不清零、不重领max_s、不延长截止。
  workflow按调用身份（`brief_id`／`domain`／`cycle.macro_cycle`／`cycle.round`／`process.workspace_dir`）判断是否同一份委托；`process.time_budget` 等每次装配都会变化的运行期账不参与判重，崩溃重试不会被误拒。
- 一轮中途崩溃：读active_attempt，核对真实模型/配置，补完闭环或验证回退并登记中断；未完整结束不补计。
- 发布前后崩溃：用原子提交、幂等尝试身份判断是否已完成；已提交不重复增加，未提交不能凭模型口述记账。
- role状态缺失或损坏：从已有检查点/不可变证据恢复后核验。无法证明原完成数和身份时明确报错，不能悄悄从0开始。
- 只有budget-usage.json丢失：workflow从冻结计划、原brief、spawn和role验证器重建；role不用重写它。budget-plan.json是冻结计划，不能当缓存随意删除后重分。
- 冻结后新增验证器：旧计划不自动升级能力、重新分配。新能力用于新run，已有run遵守原冻结配置。

## 8. 接入负责人完成清单

1. 定义本role业务轮、失败/回退是否计轮及证据规则。
2. 从budget_control读原身份、上限和时钟，空值维度不限。
3. 在本模块已有状态/检查点加预算字段，接好启动、尝试、阶段、完整轮、收尾各更新点。
4. 接好开始前、长步骤前后、轮结束和恢复后的判停；到限进入收尾，保留总结会话。
5. 原子发布真实闭环和证据，重复提交不多记，恢复不清零。
6. 实现独立verify_usage并登记registry，最终result使用1.4及真实round_usage。
7. 自测默认不限、只轮次、只时间、两者先到先停、提前收敛、失败不多记、重复提交、恢复不重置、汇总重建、超时仍能总结、结果先落盘但进程活着时不提前验收。

参考入口：Kernel的model_loop.py负责业务轮开始/结束和判定，budget.py负责下一轮时间预估，round_budget.py负责检查点计数及独立核验；workflow对应tuner/budget.py、tuner/round_budget.py、tuner/executors/domain.py。其他role借鉴流程即可，不依赖Kernel私有文件或命令。
