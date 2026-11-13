# Kernel Agent 输入输出约定（v1.2）

规范基线：远端 tuner-orchestration@36d6a2d，`docs/tuner/domain_agent_io_contract.md` 及同提交 domains/handoff.py、result.py。这里规范的是领域 I/O，不代表框架已经开放外置 KERNEL 槽位；目前框架只接 DOMAIN_SERVING/DOMAIN_QUANT，Kernel 的 kernel/KERNEL 是本地预留路由，不伪装成现役 phase。

## 输入

brief 顶层十五键全必填且不接未知结构键：

```
schema_version brief_id run_id domain slot cycle caller identity objective workload
baseline_reference measurement_protocol resource_grant shared_evidence process
```

- 版本 1.2；cycle 为 macro_cycle>=0、round>=1 的整数。
- identity 含 model{name,path,...}、framework{name,versions{vllm,vllm_ascend,torch_npu,cann}}、hardware{topology,nodes[]}。node 必须有 host/role/npu/非空 cards。parallelism 采用实现词表 tp/ep/pp，而不是文档示例 tensor_parallel。
- objective 包含 user_goal（未声明为 declared:false）、maximize 和 constraints 三项。workload 包含 isl/osl/conc。
- baseline_reference 包含完整 effective_config、launch、metrics、noise_band_pct、artifacts_dir；launch_recipe 是冻结件路径，必须在读白名单内。
- measurement_protocol 含 judge、scoring、warmup_runs、measure_runs、golden_check、bench_protocol。
- resource_grant=null 是提议型，不得硬件测试；租借型有 nodes/service_ports/lease_window_s/ownership/release_terms/self_test。
- shared_evidence.prior_artifacts 使用绝对路径，且外部证据必须落在 read_only_paths 白名单内；允许读取白名单之外内容不是 workspace cwd 自动授予的能力。
- process.workspace_dir/result_path/read_only_paths/deadline_wall_clock_s/budget.max_turns 必填；scratch/evidence 可省略，默认为工作区下对应目录。

解析路径：process 写入路径绝对或相对显式 run-root，必须在 workspace 内；外部只读路径可在 run-root 外。输出 proposals/iteration_log/private_state 相对 workspace；proposal.artifacts 相对 evidence_dir。拒绝路径越界和符号链接逃逸。支持库的路径检查不是 OS 沙箱。

无效 brief：stderr 给原因、exit 2、不写 result。可消费 brief 但业务缺少 shape/参考实现等：生成 needs_input、proposals=[]，原因写 status_detail；不能编造数据。

## Kernel 配套输入（不是新增 brief 键）

从 prior_artifacts 引用 kernel_context JSON，格式沿用本地 kernel-local-v0.1：source_dir（workspace 内隔离源码）、files 完整声明、execution_mode、command_timeout_sec、measurement_protocol、build/accuracy/perf argv。命令支持 {workspace}/{source_dir}/{result_path} 替换。

accuracy 必须实际写 precision=pass；perf 必须写顶层正有限 metric_field。源码树不能有未声明文件，构建产物写到树外。只有单机 NPU 和可信 CPU 演示可执行；多机明确不支持。

租借进程必须读取 TUNER_DOMAIN_E2E_TIMEOUT_S，本地预算取它、brief预算、租期最小值；180秒 collect 宽限不是使用余量。TUNER_DOMAIN_REAP_MARK 仅当前代理持有，测试子进程不继承。真正租期起点仍需未来 launcher 在调 SDK 前建立本地 session；当前支持命令首次 start，不能取代框架资源管理。

## 输出 result.json

原子写入 process.result_path，最后交；不加本地 local_profile、control、approved 等顶层键。

- schema_version/brief_id/identity_echo 从输入生成；echo 使用 nodes[{host,cards}]。
- status 五态：completed/partial 必须>=1提案；exhausted/failed/needs_input 必须空提案。partial 表示预算尽且有交付，不是普通中间态。
- claimed_summary 的 best_proposal_id/claimed_e2e_delta_pct/claimed_vs/best_round 可以 null；未做 E2E 测量时收益和 best_round 均 null，不能把单算子收益或0填进去。
- provenance agent 三字段；timing 的 wall_clock_s/turns_used 是非负整数。必须显式提供已知 turns，不用默认0替代未知；CPU演示脚本没有模型调用，0是真实值。
- iteration_log 是路径/null；坏日志非阻断。private_state 是相对路径/null，载荷本体不参与验收。

## 提案件

完整字段：id/priority/title/kind/change/rationale/evidence_refs/expected_effect/internal_validation/reversible/artifacts；结构词表封闭。

change 三面全在：serving_flags/env/files。files[] 含 path/sha256，可带 content；本工具对UTF-8源码内联content并验hash，文件包保留额外副本。SHA必须64位小写十六进制。

- 提议型交 files 增量；租借型交恰一支 config_snapshot，含当前完整 serving_flags/env 和本轮累计文件修改。已有 code_edits 无完整基线文件清单时拒绝自动快照，不能丢历史修改。
- expected_effect 必须数值 delta_pct 和 high/medium/low confidence。该值为显式估计，不由单算子性能自动推导成吞吐；完全没有估计依据就不能捏造交付，应说明缺口。
- internal_validation={self_tested,protocol,observed}；单算子读数仅在 observed 中以 claim 标识，不等同框架实测。无自测 false/null/null。
- artifacts 相对 evidence_dir；id和priority逐支唯一。坏一支只拒一支，其余仍可验收。

## 使用命令

共享前缀 `python -m msagent.kernel_agent --brief <文件> --run-root <run根>`：

- validate-input / render-prompt / prepare / test / pack 沿原支持入口。
- deliver --context <prior_artifact绝对路径> --label candidate-001 --summary ... --rationale ... --expected-metric kernel_avg_us --expected-delta-pct -5 --conditions ... --turns-used <已知整数> --runtime <真实运行时> [--status completed|partial]。
- negative-result --status needs_input|failed|exhausted --detail ... --turns-used ... --runtime ...。
- validate-output：完整结构校验、逐支文件检查及 leased纪律；contract_validated不代表框架KEEP。负状态leased上游verify有“仍要求一支快照”的矛盾，本库按status无提案规则输出并警告，不伪造快照。

SDK最终输出采用固定外壳：text简述，data_json为已写result文件同一对象的JSON字符串。SDK不做领域验收，宿主还需校验文件/data一致。result文件是域侧唯一交付面，data_json只是SDK传输镜像。
