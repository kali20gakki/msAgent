# 算子知识库 CLI

完整规则见 [设计文档](../../docs/kb/operator-kb-design.md)。独立包仅依赖 Python 标准库，不导入 msagent；新库在 `<knowledge.root>/<domain>/` 下使用 candidates、methods 及可重建索引，不自动读取旧布局。

调用方式：

```bash
python adapter.py --root <knowledge.root> --request request.json --output response.json
```

`<knowledge.root>` 是知识库根路径，对应 msagent 的 `kernel.knowledge.root` 配置；独立 CLI 仍通过 `--root` 传入。

请求与响应为 UTF-8 JSON。领域目前仅支持 kernel，缺失或不支持的 domain 报错。带 context 时 domain 位于 context 顶层；也可在请求顶层重复提供，但必须相同。仅查询方法或读取卡片时，在请求顶层提供 domain。

## Context

```json
{
  "domain": "kernel",
  "identity": {
    "target_id": "gdn_attention.forward",
    "framework": "vllm-ascend",
    "framework_version": "0.23.0",
    "backend": "ascend",
    "device": "910b4"
  }
}
```

search/materialize 只需上述字段。发布还需 implementation 和完整 case；record 还需完整 measurement。

- implementation：source_paths（安全项目内相对路径列表）、implementation_symbols（符号列表）；implementation_signature 可省略，提供时须与规范列表摘要一致。
- case：inputs、output、precision、semantics、compiler、runtime_versions、parallelism。输入须提供 shape/dtype/stride；输出提供 shape/dtype。precision、semantics、runtime_versions、parallelism 为非空对象。可附 region、behavior、assumptions。无独立调用链图要求。
- measurement：harness、reference、input_generator、warmup、repeats、timing、aggregation、boundary。warmup 为非负整数，repeats 为正整数，其余为非空文本。

## 操作

| operation | 必需内容 | 可选内容与返回 |
|---|---|---|
| search（候选） | context | query、limit（1～100，默认5）、include_methods、include_analogous、expand_analogous、cursor；返回 candidates、analogous、methods、has_more、next_cursor |
| search（方法） | domain、query、observed | include_unknown、limit；不传 context，只返回方法摘要 |
| get_method | domain、method_id | revision；返回卡片全文及该修订关联的测量证据；修订变化拒绝静默替换 |
| publish | context、files、requirements | summary、provenance；files 是材料名到本机源文件路径的映射；返回 candidate_id 与 created/unchanged |
| record | context、measurement | measurement 包含 candidate_id、measurement_id、outcome、evidence 等，返回 created/unchanged；Agent 入口强制 verified=false |
| materialize | context、candidate_id、destination | 校验候选定义与材料，复制到库外不存在的新目录，不执行或应用补丁 |

requirements 为非空对象，可含 applicability、dependencies、apply、validation；base_sha256 如提供，必须为原始源码相对路径到 SHA256 的映射，仅作开发基线参考。provenance 可含 producer、source_candidate_id；来源候选必须存在。

精确匹配只比较五项身份，跨版本或设备采用近邻回退；case、精度或源码差异不阻断方案阅读。候选按 ID 稳定分页，近邻按版本与设备亲近度再按 ID 排序。精确结果存在时默认不展开近邻，显式 expand_analogous=true 查询近邻页。游标绑定原 context、召回类别和候选集合，集合变化需重新查询。

record 的 measurement 格式：

```json
{
  "candidate_id": "<64位候选ID>",
  "measurement_id": "run-001/hotspot/attempt-1",
  "outcome": "no_gain",
  "model_verdict": "operator_only",
  "baseline_us": 100.0,
  "candidate_us": 80.0,
  "methods": [],
  "evidence": {"report": "实际报告引用"}
}
```

outcome：passed/no_gain/compile_failure/precision_failure/infrastructure_failure。model_verdict：kept/restored/operator_only/no_gain/unknown。passed 必须对应 kept；只有局部结论用 no_gain/operator_only。有效计时须为正有限数，passed/no_gain 必需两项计时。methods 为 `{id, revision}` 列表，须存在且修订一致；不会修改卡片或自动升级证据等级。

同 ID 同事实幂等；同 ID 不同事实拒绝。跨 case 复测保留原候选 ID，记录本次实际 case 和协议；材料改变必须发布新候选。没有材料的失败保留在 msagent 本轮记录，不创建空候选。

## 可信宿主核验

```bash
python host_record.py --root <knowledge.root> --request host-request.json --output host-response.json --trust-harness
```

请求包含 context、candidate_id、measurement_id、methods 和 verification。verification.workspace 是证据根目录：

- artifacts：每个发布材料名到实际被测快照相对路径的映射，必须完整覆盖。
- timing：path、sha256、baseline_field、candidate_field、precision_field。精度字段必须严格为 true，报告 boundary 必须等于本轮 measurement.boundary。
- model：path、sha256、directive_field；决定仅接受 keep 或 restore_best。

宿主对实际执行真实性负责；入口校验文件绑定，不仅凭 Agent 自报。核验可直接新增已核验记录，或对同 ID 同条件/计时/处置的记录补充 verification 并升级 verified，不重复计数。冲突拒绝；宿主报告引用保存在 verification，保留原 evidence。

## msagent 接入

冻结 recipe：

```json
{"kernel":{"knowledge":{"enabled":true,"root":"/experiment/knowledge","selfcheck":"/experiment/adapter/selfcheck.py","audit":"/experiment/adapter-audit/experience.jsonl"}}}
```

旧 required 仅兼容为启用开关，不再具有门禁含义。宿主启动预查方法，Agent 用 Kernel CLI knowledge-search 发起对象查询；框架归属须与冻结 brief 一致，版本、设备、额外环境由宿主填写。独立库仍可服务于其他源码项目。

现有 operator-finish 的 trial 可附 knowledge 绑定：candidate_id（知识库候选）、query_ref（宿主查询请求文件）、baseline_ref/validation_ref（现有局部 validation 报告）、case_id、methods，可附 measurement_id 与已有手工回传使用同一尝试标识，防止重复计数。宿主读取这些报告的 case_performance[case_id].median_us，只回传未核验的局部 no_gain/operator_only；缺少绑定或报告时记录未完成原因。query_ref 对应 operator_id 必须等于 trial.candidate_id（热点账本 ID），二者与知识库 candidate_id 不混用。

同一次本轮试验优先只走宿主自动回传。若已有手工回传，trial.knowledge.measurement_id 必须沿用原尝试标识；同 ID 结果或证据冲突会告警而非新增一条。baseline/validation 报告的 boundary 必须与查询 context.measurement.boundary 相同。

记录回传、查询、诊断均有界且非阻断；配置、超时、库损坏或缺项不拒绝 operator-start 或交付，不延长模型会话。selfcheck 只给出诊断，不能证明 Agent 理解或采用知识。

## 存储限制

默认总库 1 GiB、10000 候选、每候选1000测量、候选元数据256 KiB、测量文件4 MiB、单材料16 MiB。写锁等待2秒；索引可重建，测量更新原子替换。prune 默认 dry-run，仅接受未测量、无候选来源引用的显式 ID，外部运行引用由调用方核对。

领域目录：`--root` 始终传公共根目录，不传 kernel 子目录。请求 domain 校验后选择子目录；索引、锁和配额按领域隔离。候选及方法卡片的 domain 必须与目录一致。根目录旧布局不自动读取或迁移。
