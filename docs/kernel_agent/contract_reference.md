# Kernel Agent 输入输出约定（v1.4）

输入输出以本仓库 `src/tuner/domains/handoff.py`、`result.py`、`verify.py` 和 [域代理 I/O 规约](../tuner/domain_agent_io_contract.md) 为准。当前编排层完成环境检查与模型基线后按注册链路进入各角色；profiling 的采集、解析由各角色自行组织。运行时以本次冻结 brief 为唯一任务输入。

## 输入

brief 顶层必填字段如下；entry 是可选调用形态，不接未知结构键：

```
schema_version brief_id run_id domain cycle caller identity objective workload
baseline_reference measurement_protocol resource_grant shared_evidence process
```

- 版本 1.4；cycle 为 macro_cycle>=0、round>=1 的整数。
- identity 含 model{name,path,...}、framework{name,versions{vllm,vllm_ascend,torch_npu,cann}}、hardware{topology,nodes[]}。node 必须有 host/role/npu/非空 cards。parallelism 采用实现词表 tp/ep/pp，而不是文档示例 tensor_parallel。
- objective 包含 user_goal（未声明为 declared:false）、maximize 和 constraints 三项。workload 包含 isl/osl/conc。
- baseline_reference 包含完整 effective_config、launch、metrics、noise_band_pct、artifacts_dir；launch_recipe 是冻结件路径，必须在读白名单内。
- Kernel 收到空 metrics 时在 setup 实测至少三个样本。复用已有吞吐时只填写上游提供的延迟轴，缺失的轴可留空。
- measurement_protocol 含 scoring、warmup_runs、measure_runs、golden_check、bench_protocol。
- resource_grant=null 是提议型，不得硬件测试；租借型有 nodes/service_ports/lease_window_s/ownership/release_terms/self_test。
- shared_evidence.prior_artifacts 使用绝对路径，且外部证据必须落在 read_only_paths 白名单内；允许读取白名单之外内容不是 workspace cwd 自动授予的能力。
- process.workspace_dir/result_path/read_only_paths/deadline_wall_clock_s/budget.max_turns 必填；scratch/evidence 可省略，默认为工作区下对应目录。

解析路径：process 写入路径绝对或相对显式 run-root，必须在 workspace 内；外部只读路径可在 run-root 外。输出 proposals/iteration_log/private_state 相对 workspace；proposal.artifacts 相对 evidence_dir。拒绝路径越界和符号链接逃逸。支持库的路径检查不是 OS 沙箱。

无效 brief：stderr 给原因、exit 2、不写 result。可消费 brief 但业务缺少 shape/参考实现等：生成 needs_input、proposals=[]，原因写 status_detail；不能编造数据。

## Kernel 配套输入（不是新增 brief 键）

从 prior_artifacts 引用 kernel_context JSON，采用 kernel-local-v0.2；拒绝旧 v0.1，避免裸 precision=pass 和单标量冒充完整测量。source_dir 为 workspace 内隔离源码；files 为允许文件清单，可声明尚不存在的新文件、删除已有文件。源码树不能出现未授权文件，编译产物放树外。

计划须含 implementation_kind=python|triton|compiled、runtime_files（workspace 相对路径）、cases[{id,shape,dtype,atol,rtol}]、reference_file/reference_sha256。reference 是 prior_artifacts 中独立于候选源码的冻结文件。NPU 另需 bound_evidence，含 bound/evidence/counter_evidence/confidence 与 artifacts[{path,sha256}]，引用均须有授权且 hash 一致。

执行 build → effective → align → accuracy → perf；compiled 强制 build/align，其余可省略。命令用 argv，支持 {workspace}/{source_dir}/{result_path}/{baseline_dir}。

- build 输出 source_files（源码 hash 映射）与 artifacts（绝对运行载体路径→hash）。
- effective/align/accuracy/perf 携带 implementation={source_files,loaded_files,fallback:false}；loaded_files 须与实际载体 hash 一致，Triton 另有实际 jit_key。
- accuracy/align 输出 precision=pass、reference_sha256 和全部 cases；每 case 含 id/shape/dtype/precision/max_abs_error/reference_abs_max，误差不能超过 atol+rtol*reference_abs_max。
- perf 每 case 含 id/shape/dtype/warmup_runs/samples_us，至少预热1次、3个正有限样本，支持库自行取中位。候选另有 paired_baseline_samples_us 和顶层 baseline_source_files，证明同窗对照的基线；基线漂移超 brief.noise_band_pct 则拒绝并要求重建。
- 执行 CPU fixture、授权单机 NPU 或显式 targets 的多机 NPU；多机映射、collective 测量与恢复见 [多机算子执行](multi_node.md)。harness 必须真实采集载体/样本；通用结构校验不能识别任意程序伪造，独立审查和真实工程验收仍必要。

每轮选择平均 case 中位耗时改善且所有 case 不回退的版本，保留任意正收益，噪声只影响稳定提升声明。失败/负优化恢复历史 best 源码和载体，再复验生效/精度；预算不足仍恢复文件但未复验不能打包。每轮调用独立 stop_condition_eval.py 留 verdict，噪声来自 brief，不导入旧 Tuner。安装环境需部署技能脚本，可用 stop_evaluator_file 指向授权 prior_artifact。整网目标不会自动换算成 kernel 时延目标，单轮超过噪声带不自动停止；原始技能判定保留在 stop-skill-verdict.json，适配后的停止判定保留在 stop-verdict.json。连续两轮无稳定收益或明确候选耗尽才触发相应停止规则；停止仍保留历史 best。未提供的候选耗尽状态不会伪造。

租借进程必须读取 TUNER_DOMAIN_E2E_TIMEOUT_S，本地预算取它、brief预算、租期最小值；180秒 collect 宽限不是使用余量。TUNER_DOMAIN_REAP_MARK 仅当前代理持有，测试子进程不继承。独立 launcher 在调用 SDK 前建立 session 并传 max_turns；单独 CLI 仍首次 start 起算。租借型 launcher 强制 cleanup 回调，资源授予与 OS 隔离仍由宿主负责。

已有 code_edits 的租借型调用须在计划提供 baseline_inventory_file，指向 prior_artifacts 中的冻结 JSON：

```json
{"files": [{"path": "relative/file.py", "sha256": "<64位hash>", "content": "完整UTF-8内容"}]}
```

该清单的 path/hash 必须完整覆盖 effective_config.code_edits，与本地基线重叠的文件还必须匹配 prepare 快照；最终快照合并这份历史清单与本次累计修改。当前不支持的历史编辑格式会明确拒绝。

## 输出 result.json

原子写入 process.result_path，最后交；不加本地 local_profile、control、approved 等顶层键。

- schema_version/brief_id/identity_echo 从输入生成；echo 使用 nodes[{host,cards}]。
- status 五态：completed/partial 必须>=1提案；exhausted/failed/needs_input 必须空提案。partial 表示预算尽且有交付，不是普通中间态。
- claimed_summary 的 best_proposal_id/claimed_e2e_delta_pct/claimed_vs/best_round 可以 null；未做 E2E 测量时收益和 best_round 均 null，不能把单算子收益或0填进去。
- provenance agent 三字段；timing 的 wall_clock_s/turns_used 是非负整数。交卷使用调用方已知计数，不猜终局用量；SDK 取得 ResultMessage.num_turns 后由 launcher 写 invocation_receipt.json，保留原 result/data 镜像。CPU fixture 无模型调用时 0 是真实值。
- iteration_log 是路径/null；坏日志非阻断。private_state 是相对路径/null，载荷本体不参与验收。

## 提案件

完整字段：id/priority/title/kind/change/rationale/evidence_refs/expected_effect/internal_validation/reversible/artifacts；结构词表封闭。

change 三面全在：serving_flags/env/files。files[] 含 path/sha256，可带 content；本工具对UTF-8源码内联content并验hash，文件包保留额外副本。SHA必须64位小写十六进制。

- 提议型交 files 增量；租借型交恰一支 config_snapshot，含当前完整 serving_flags/env 和本轮累计文件修改。已有 code_edits 无完整基线文件清单时拒绝自动快照，不能丢历史修改。
- expected_effect 必须数值 delta_pct 和 high/medium/low confidence。该值为显式估计，不由单算子性能自动推导成吞吐；完全没有估计依据就不能捏造交付，应说明缺口。
- internal_validation={self_tested,protocol,observed}；单算子读数仅在 observed 中以 claim 标识，不等同框架实测。无自测 false/null/null。
- artifacts 相对 evidence_dir；id和priority逐支唯一。坏一支只拒一支，其余仍可验收。

## 使用命令

共享前缀 `python -m domain_agents.kernel --brief <文件> --run-root <run根>`：

- validate-input / render-prompt / prepare / test / pack；restore --context <计划> [--label <历史成功轮>] 恢复并复验；apply-package --package <包目录> --target <workspace内隔离树> [--reverse] 显式应用/反向恢复，不自动接旧流程。
- deliver --context <prior_artifact绝对路径> --label candidate-001 --summary ... --rationale ... --expected-metric kernel_avg_us --expected-delta-pct -5 --conditions ... --turns-used <已知整数> --runtime <真实运行时> [--status completed|partial]。
- negative-result --status needs_input|failed|exhausted --detail ... --turns-used ... --runtime ...。
- validate-output：完整结构校验、逐支文件检查及 leased纪律；contract_validated不代表框架KEEP。负状态leased上游verify有“仍要求一支快照”的矛盾，本库按status无提案规则输出并警告，不伪造快照。

SDK最终输出采用固定外壳：text简述，data_json为已写result文件同一对象的JSON字符串。SDK不做领域验收，宿主还需校验文件/data一致。result文件是域侧唯一交付面，data_json只是SDK传输镜像。


## 累计文件包与领域协议的边界

pack 只接受当前选中 best 且相对原始基线正收益，生成 comparison.md、全部累计变更与 baseline-files 副本；manifest 显式记录 add/modify/delete，支持二进制。apply-package 在改文件前验证整个包和目标基点，--reverse 恢复原树。

领域 v1.2 files 不编码删除/二进制内联；deliver 对该情形明确拒绝，不能偷偷加字段或漏交。本地包只供明确支持其协议的独立消费者使用；当前没有接入原流程 apply 或 KEEP。租借型存在历史 code_edits 但缺完整累计清单时仍拒绝，避免声称支持却丢历史优化。

validate-output 正状态至少有一支可读提案，best_proposal_id 必须指向可读提案；逐支坏提案不抹掉其余有效提案。CLI 全部坏提案返回非零；结构验证永不等同正式框架采纳。
