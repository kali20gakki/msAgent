# 模型循环候选台账格式

本文件是 Kernel 执行时填写 `evidence/workflow/candidates.json` 和 trial 记录的参考。
执行顺序、停止判定、轮次额度与交付要求以 `agent.md` 和支持命令为准。

## candidates.json 与 trial.json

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

融合候选在调用 `operator-start` 前将下列字段
填入对应的候选项。路径相对 `evidence_dir`，`implementation` 与台账一致。

```json
"pre_edit_analysis": {
  "route": "fusion",
  "implementation": "sha256:actual-loaded-code-and-artifacts",
  "source_evidence": "workflow/round-001/source-evidence.md",
  "development_brief": "workflow/round-001/development-brief.md",
  "chain": "workflow/round-001/chain.json",
  "assessment": "workflow/round-001/candidate.json"
}
```

生成评估时将 `--evidence-root` 指向 `evidence_dir`。`operator-start` 根据链条
和引用文件重新计算并核对评估。融合可行性通过即可登记原型，收益分数用于排序。
`measure-first` 在同一任务内补原链基线、验证原型正确性并实测对照。准入时的证据
哈希写入该次算子任务。非融合候选沿用既有候选格式，不填写此字段。

`trial.json` 示例（附带真实精度、性能、加载或失败记录）：

```json
{"candidate_id": "gdn-prep", "outcome": "no_gain",
 "artifacts": ["round-001/e2e/result.json", "round-001/decision-details.json"]}
```

允许的 outcome：`gain`、`no_gain`、`precision_failed`、`execution_failed`。
测试失败允许换热点，不要求为精度失败的候选运行整网性能。

## model-history.json 的交付证据

原有 round、metrics、precision_pass、service_stable、comparable、load_verified 字段照常填写。
可安装的正向源码交付还需以下三个引用；路径相对 evidence_dir，不能使用报告文字代替：

```json
{
  "measurement_ref": "workflow/aisbench/dispatch/c1/perf-results.json",
  "source_files": {"vllm_ascend/ops/example.py": "<从 source_binding.files 完整复制>"},
  "correctness_ref": ["tests/candidate-001/validation.json"]
}
```

measurement_ref 使用 aisbench-collect 返回的实际路径转换，不能假定 evidence_dir 一定是默认目录。
source_files 必须保留整个 source_binding.files；metrics 使用三次原生测量中位数，不能填最好单次。
correctness_ref 可以是单路径，也可以引用多个热点的正确性结果；其源码和依赖必须与被测累计实现一致，合计覆盖所有交付文件。

可选支持库会自动生成 validation.json 与同目录 files/ 源码快照。没有 kernel_context 计划时，
继续使用现有工程测试脚本；让测试脚本在实际测试时生成以下等价清单，不新增提交工具或 CLI：

```json
{
  "kind": "script_accuracy",
  "brief_id": "<本次 brief_id>",
  "label": "candidate-001",
  "ok": true,
  "precision_pass": true,
  "source_files": {"vllm_ascend/ops/example.py": "<测试时 SHA-256>"},
  "cases": [{"id": "case-1", "shape": [16, 64], "dtype": "float16", "atol": 0.001, "rtol": 0.001}],
  "reference": {"path": "tests/candidate-001/reference.py", "sha256": "<独立参考文件 SHA-256>"},
  "accuracy_report": {"path": "tests/candidate-001/accuracy.json", "sha256": "<原始输出 SHA-256>"}
}
```

清单所在目录的 files/vllm_ascend/ops/example.py 保存实测源码副本（全部 source_files 均须有对应副本）。
测试脚本先冻结用例、容差、独立参考和源码，运行真实精度与集成测试，再核对源码未改变后生成清单。
参考必须独立于候选实现；容差沿用任务/工程测试既定标准，不能为通过交付临时放宽。
原始 accuracy.json 延用支持库的 case 输出格式，例如：

```json
{
  "precision": "pass",
  "reference_sha256": "<同一独立参考 SHA-256>",
  "implementation": {"source_files": {"vllm_ascend/ops/example.py": "<测试时 SHA-256>"}, "fallback": false},
  "cases": [{"id": "case-1", "shape": [16, 64], "dtype": "float16", "precision": "pass", "max_abs_error": 0.0001, "reference_abs_max": 1.0}]
}
```

程序核对快照、原始输出与参考哈希、逐 case 覆盖/元信息、数值误差和源码绑定；
只有 ok/precision_pass 布尔值不足以放行。该适配不执行整网 golden，也不能从任意历史日志
自动推断可信精度；旧产物缺少绑定时，应以固定补丁补测。真实 worker/rank 加载、无 fallback
及集成正确性仍按 agent.md O 段取证，部署环境探针不能替代实际进程取证。

融合任务的 gain/no_gain trial 另需 `paired_performance`，指向融合 skill 规定的双侧同口径测量 JSON，原始附件列入 artifacts。`operator-finish` 及最终 workflow-evaluate 校验当前候选 ID、shape/stride、环境、图模式、计时边界、预热、同步、样本和证据文件。未测不能写 no_gain；编译/精度失败使用对应失败 outcome。
