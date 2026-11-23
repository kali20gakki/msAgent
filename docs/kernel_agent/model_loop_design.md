# Kernel 多热点循环设计

本文件面向开发与维护，不是 Agent 执行指令。运行流程由
[agent.md](../../src/domain_agents/kernel/agent.md) 定义，台账格式见
[执行参考](../../src/domain_agents/kernel/references/model_loop_ledger.md)。

## 目标与边界

修复“第一个热点结束后，凭主观排除其余候选而正常退出”的路径。只改
`domain_agents/kernel` 及其测试；配置入口更名同步修改共享配置解析器、示例及已有
读取点，不改编排流程、通用 SDK 或外部 I/O 契约。
不规定最低优化轮数，不强行尝试不可行候选，不改变现有整网收益计算公式。

## 三项修改

1. **候选账**：新增 `evidence/workflow/candidates.json`，记录当前实现指纹、
   授权节点/卡的 profiling 覆盖及所有已发现热点。状态只有 `pending`、
   `blocked`、`tested`、`out_of_scope`、`unavailable_source`。前两项仍计作剩余；
   后三项必须引用非空证据。收益估计、未达累计目标、预计编译慢不能关闭候选。
   profiling 未覆盖全部授权节点/卡时剩余量为 unknown，不能报候选耗尽。
   `tested` 还需一个带候选 ID、结果及原始附件的 JSON 测试记录。
2. **Kernel 判定入口**：新增 `workflow-evaluate` 命令，读取上述台账和
   `model-history.json`，调用现有共享评估函数；候选数由程序统计，预算由
   KernelContext 的实际剩余时间计算（预留 120 秒收尾）。输出固定的
   `workflow/decision.json` 和绑定 brief、输入、证据 hash 的 receipt。
   不接受手填候选数量、预算标志或自行添加的轮数 policy。显式 Kernel 策略
   从 brief 指向的只读 resolved.json 读取，配置/算子任务账也绑定到 receipt。
3. **退出检查与继续**：`completed/partial/exhausted` 在落盘及启动器接收时
   都必须通过 receipt 复核，并重算出 stop。若模型绕过落盘入口提前交卷，
   启动器保存被拒结果，在同一个 SDK 会话继续 E/G；剩余时间及 turns 共用，
   不重置检查点或提前清场。没有可恢复会话时明确失败，不接受正常完成。
   `needs_input/failed` 保留异常出口；SDK 硬截断的 host 兜底仍按原协议记录，
   不伪造正常 stop。CPU 单算子 fixture（无资源租约）保留原使用方式。

## 台账示例

所有证据路径相对 `evidence_dir`；`implementation` 是实际加载的累计源码/载体
指纹，不是固定标签。每次实现变化后重新 profiling 并更新覆盖、候选账；同一
实现下不得删除已登记候选。首次 F 阶段就运行判定登记候选，后续只更新状态。

```json
{
  "schema_version": 1,
  "implementation": "sha256:actual-loaded-code-and-artifacts",
  "coverage": [
    {"host": "node-a", "cards": [0], "status": "profiled",
     "evidence": ["round-001/profiling/report.md"]}
  ],
  "candidates": [
    {"id": "gdn-prep", "status": "tested", "reason": "整网无稳定收益",
     "evidence": ["round-001/trial.json"]},
    {"id": "gdn-gating", "status": "pending", "reason": "预计小收益，待实测",
     "evidence": []}
  ]
}
```

`trial.json` 示例（附带真实精度、性能、加载或失败记录）：

```json
{"candidate_id": "gdn-prep", "outcome": "no_gain",
 "artifacts": ["round-001/e2e/result.json", "round-001/decision-details.json"]}
```

允许的 outcome：`gain`、`no_gain`、`precision_failed`、`execution_failed`。
测试失败允许换热点，不要求为精度失败的候选运行整网性能。

## 自测锚与整网精度门（aisbench-agent / deploy-eval-v2）

模型部署/释放经 vllm-model-service；整网性能与 GPQA-Diamond 精度由 aisbench-agent
子代理经 deploy-eval-v2 `eval_only` 测量（其部署/释放能力本次不接入）。该量具的 perf 口径（ignore_eos/seed 不可配）与脊柱 PRELUDE 基线不同，因此
D 段必须写 `workflow/baseline/anchor.json`，判定器以它替换 brief 的基线：

```json
{"schema_version": 1, "tool": "deploy-eval-v2",
 "metrics": {"throughput_qps": 812.4, "ttft_ms": 95.1, "tpot_ms": 18.2},
 "noise_band_pct": 1.4,
 "accuracy": {"value": 61.62, "num_samples": 198, "max_out_len": 3072,
              "truncated_samples": 2, "validity": "VERIFIED",
              "evidence": ["workflow/aisbench/dispatch/002-eval-acc/report.json"]},
 "evidence": ["workflow/aisbench/dispatch/001-eval-perf/report.json"]}
```

- `metrics` 必须含 judge 指标与全部 no_regression 轴；judge 目标按 `锚/脊柱基线`
  等比换算（`goal_throughput_pct` 覆盖同样换算）；噪声取 brief 与锚的较大值。
- 锚的 accuracy 必须 VERIFIED，截断占比（`truncated_samples/num_samples`）不得超过
  `kernel.accuracy_max_truncated_pct`（缺省 5%）；有任何模型测量（history 非空）时锚必须存在。
- 截断统计：AISBench 预测不记结束原因，子代理用被测模型的 tokenizer 重新计数每条
  prediction，token 数达到 `max_out_len − 4` 即算截断（`count_truncated_predictions.py`）。
  真机实例：Qwen3-0.6B 在模板缺省 `max_out_len=512` 下 194/198 截断在思考中途，
  准确率 23.74% 低于四选一随机水平——这种读数不能作锚。D/Q 的 acc 须显式给
  `max_out_len`（服务 `max-model-len` 减 1024）。
- 锚一经有模型测量即冻结：每条 history 记录带 `anchor_sha256`（锚文件字节的
  sha256），与现锚不符即拒绝判定——就地重建锚会让旧读数静默换基线比较。
- `precision_pass=true` 的 history 记录必须带
  `"accuracy": {"value", "num_samples", "max_out_len", "truncated_samples", "validity", "evidence"}`，
  `num_samples` 与 `max_out_len` 必须等于锚（子集或不同输出上限的读数不可比，拒绝判定）。命令按
  `validity==VERIFIED 且 锚准确率−value ≤ kernel.accuracy_max_drop_pp`（缺省 3.0
  个百分点，比较带 1e-9 浮点容差）且截断占比不超限判门（候选截断超限按精度失败而非拒收：
  输出失控写满长度本身就是劣化症状），未过即把该轮视作精度失败交共享评估器（rollback、计无提升）；
  门禁明细写入 `decision.json` 的 `accuracy_gate`。锚与精度证据的 hash 进入 receipt。
- 阈值与 GPQA 复测波动同量级（198 题一题≈0.505pp，3.0 实际等于「多错不超过 5 题」）；
  单次锚对单次候选可能误拒无害候选，调阈值或多次测锚前先看 `accuracy_gate` 明细。

```yaml
kernel:
  accuracy_max_drop_pp: 3.0
  accuracy_max_truncated_pct: 5.0
```

## 执行顺序

F 登记候选并判定 → 选 pending 热点 → 算子优化 → 回灌/复测（门禁通过时）→
更新 history 与候选状态 → workflow-evaluate → 执行 keep/tentative/rollback →
continue 回 E/G，stop 恢复最终 best、清场、交付。无收益热点的 rollback
不等于整个模型循环结束；blocked 有真实缺料时可 needs_input。

```sh
python -m domain_agents.kernel --brief "$BRIEF" --run-root "$RUN_ROOT" workflow-evaluate
```

history 可为 `[]`。命令固定读取 `evidence/workflow/` 下的文件；缺料返回错误，
不以旧 decision 顶替。被引用证据修改、history/台账变化、brief 不匹配、伪造或
过期 verdict 都拒收。预算停止须在交付时仍满足实际预算门槛。

## Kernel 配置与算子任务计数

新 YAML/resolved 使用 `kernel:`，旧 `tuning:` 兼容读取（解析器提示迁移），
两段同时存在拒绝。`max_rounds: null` 不限制算子任务数；
`no_gain_rounds: null` 关闭连续无收益停止。解析器的新 run 默认连续 3 个
算子任务增量不超过 max(2%, 噪声) 则停止；旧冻结件保持原值，不追溯补默认。
`goal_throughput_pct` 为 null 时使用 brief judge，非空时只覆盖 Kernel 内部目标。
外层 CLI 目标保持原语义，因此建议两处目标配成相同值。

```yaml
kernel:
  max_rounds: 5
  goal_throughput_pct: 10
  no_gain_rounds: 3
  no_gain_pct: 0.5
  cann_auto_clone: true
```

首次 F 后执行判定登记候选，H 前调用 `operator-start --candidate-id H1`；
一个任务可包含同一算子的多次机制修改、编译、测试和模型复测，只计一次。
结束时 `operator-finish --trial workflow/round-001/trial.json --model-rounds '[1,2]'`。
没有模型复测则传 `[]`：本地失败/无局部收益也占一次任务、计一次无整网提升。
纯分析排除不计尝试；重新优化一个算子是新的任务，不使用名称去重掩盖实际成本。
命令维护 operator-attempts.json，配置轮帽时每条模型测量必须且只能归属一个任务。
运行中的任务必须先结束记账，不能交正常完成；结束后才能启动下一个任务。

`kernel-config` 显示生效值、来源、配方 hash；启动器也把同样内容放入 prompt。
目标计算沿用共享评估器；任务上限和连续无提升按任务账聚合，避免把同一算子
多次模型复测误计成多个算子。比较每个任务开始前与完成后的整网 best，
仅统计可靠且约束通过的 keep；任务净增量超过 max(no_gain_pct, 噪声) 才重置无收益计数。

获取 CANN 源码前须执行 `cann-source-check --repo ops-nn --branch <CANN版本>`。
命令读取真实布尔授权、检查冻结版本和仓库白名单并落凭证；false 时拒绝自动获取。
此命令不下载、不升级系统；Agent 使用批准的地址执行实际获取。原生 Bash 仍具有
调用方权限，此检查不是 OS 沙箱，无法拦截主动绕过协议的 shell 命令。

## 验证与限制

回归覆盖：单热点回滚而仍有候选、编译受阻/小收益候选、PD 覆盖不完整、真实
耗尽、目标达成、预算结束、证据篡改/路径越界、提前交卷后继续并完成第二热点、
续跑不重置 turns、异常清场。运行 Kernel 现有测试，确认外部契约保持不变。

这是运行时一致性与证据完整性约束，不能自动证明报告内容真实、未发现的热点
不存在，或估算正确；需要 profiling/测试记录审阅。配对基线与冻结基线的漂移
处理另行改进，本次不改变共享收益评估算法。不会自动部署到服务器或重启实验。


## 阻塞交接与优化源码安装

未启用冻结的 workflow 轮次额度时，可通过
`workflow-handoff --reason ... --evidence ...` 及时交接尚未完成的搜索，
无需等待截止时间。前提是已完成实际算子任务、没有 pending 候选，且每个
阻塞或缺少源码的候选都有证据。判定绑定候选账和算子任务账的 hash，后续
修改会使原判定失效。有保留提案时交付 partial，没有提案时交付 needs_input，
不能宣称完整完成或候选耗尽。启用冻结轮次额度时，沿用现有的额度缺口核验
契约：真实阻塞报告为 needs_input，不绕过额度记账。时间预算是上限，
不是必须等待的时长。

在隔离副本中修改前，执行 `runtime-capture --file vllm_ascend/...py`，
登记每个授权模型服务目标默认安装路径下的原始源码。清场并通过独立审核后，
启动器将交付的累计最佳版本安装回这些原始路径。所有目标均通过原件指纹和
候选语法检查后才开始安装；备份、逐文件原子写入、安装后的 hash，以及失败时
已修改目标的恢复情况，都记录在 `workflow/runtime-install.json` 中。
发现原件被并发修改时拒绝覆盖。目前仅支持默认导入的 `vllm_ascend` 包内
已有的 Python 源文件；通过 `PYTHONPATH` 部署且默认路径不明确的情况，
以及二进制产物，需要单独适配安装流程。
