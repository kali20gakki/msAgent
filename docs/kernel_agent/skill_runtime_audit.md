# Kernel 技能运行时接口排查

> 当前补正：Kernel 显式装载 tuner-workflow-controller，agent.md R 强制执行 scripts/tuner_workflow_eval.py，以 verdict 作为继续/回退/正常停止的唯一依据；算子 stop_condition_eval.py 只控制内层。下述“独立 Kernel 不执行判定脚本”是已撤销的早期处理。
>
> 历史审计记录：保留当时范围与发现；历史 18 项技能、tuner:* 和混合 E2E 参考路径不代表当前装载结构。现役职责与资源路径见 [workflow.md](workflow.md)。

## 结论与范围

src/domain_agents/kernel/agent-sdk.yaml 现在只注册实际角色 kernel，删除 sdk-assistant/sdk-reviewer 示例。测试夹具中的模拟角色不属于此生产配置。

排查 kernel 实际选择的 18 项技能（tuner:* 的8项 + 其他10项），覆盖 SKILL.md、references、assets、scripts 等配套文本及全部35个 Python 脚本。静态搜索旧工具名、控制面命令、目录/输出协议与仓内导入，并用 AST 检查 Python 导入。未运行真实模型、外部 MCP 或 NPU；外部 cannbot 仓库动态返回的技能不在当前检出范围内，不能宣称已经审计。

get_skill 确实由 msagent 底座提供：src/msagent/tools/catalog/skills.py 的 @tool("get_skill") 读取其运行时技能目录；fetch_skills 是同模块的目录接口。CC 适配器没有自动加载这些工具：src/domain_agents/common/agent_sdk/claude.py 只按配置装载原生工具、Skill 插件、显式 MCP 和 application handler；kernel 的 application 为空。

## 具体发现与处理

| 位置 | 原依赖及影响 | 本轮处理 |
|---|---|---|
| skills/tuner/hotspot-op-attribution/SKILL.md | get_skill 调用无法在当前 CC 中直接执行；AT 门禁/tuner resume 属于旧控制面 | 增加双模式读取说明及原生 Skill 示例；明确 AT 门禁不随技能迁入，独立输入/交付按 brief |
| skills/tuner/vllm-operator-e2e-test/references/e2e-perf-benchmark.md | get_skill(name="run-aisbench-evaluation", category="benchmark") 是旧底座接口 | 保留旧调用，并列出 CC Skill/Read 路径；该依赖已在 YAML 显式装载 |
| skills/operator/ops-performance-tuning/SKILL.md | run_test、emit_intent(op.edit)、op.plan/baseline/accuracy/perf/stop_eval 与 OT 门禁；独立 CC 无这些工具/状态机 | 增加运行模式说明：旧接口只用于旧会话；独立模式用原生工具/实际 harness 或 kernel-local-v0.2 CLI，保持精度先于性能、best/回退和停止契约 |
| skills/tuner/tuner-workflow-controller/SKILL.md 与 scripts/tuner_workflow_eval.py | 旧 run/resume/replay、产物 schema、默认阈值、全局安装及自动删档；脚本直接导入 tuner.state.decision | 明确独立 Kernel 仅参考历史产物，不执行旧控制命令/判定脚本；旧实现不修改，独立停止适配器继续使用 standalone stop_condition_eval.py |
| skills/tuner/vllm-operator-e2e-test/SKILL.md | 阶段名、e2e_config 默认起服/自动选卡与旧输出可能覆盖冻结资源配置 | 明确独立模式以 brief 的资源、launch、测量与预算为准；CLI 产物不等于域交付或正式验收 |

另检查 fetch_skills/fetch_tools/get_tool/run_tool、get_state/get_artifact/why_denied、bound_analyze/bound_verdict、SUBMIT_RESULT、op_state：原技能中未发现额外直接调用点（bound_analyzer.py 是本地脚本，不是 bound_analyze 工具）。角色提示词也明确旧目录工具不在当前 CC 工具面。

这些改动仅补充模式适用范围与读取方式，没有修改旧控制面代码、脚本逻辑、原门禁或把 SDK 接入旧流程。保留旧接口描述是为了旧入口继续可用，不表示独立模式也能调用。

## 不是旧底座接口的依赖

- cannbot_list_skills/search/read_skill/read_file 属于 cannbot 外部 MCP，msprof 分析接口属于 msprof-mcp。当前 YAML 显式配置服务和精确工具授权，CC 名称为 mcp__cannbot-skills__<tool> / mcp__msprof-mcp__<tool>。用实际工具 schema 的命名参数，不直接复制文档里的 Python 位置参数写法。部署缺命令/工具时 SDK 预检失败，不能假装可用。
- 本地脚本通过 Bash 调用，不需要 msagent 的 run_tool。msopprof/msprof、msdebug、mssanitizer、CANN、torch_npu、AISBench、编译器等仍是目标环境依赖，装载技能不会安装这些工具。
- 其他14项技能未发现旧底座直接工具调用或 msagent 包导入：ascend-op-rebuild、glue-waste-elimination、operator-accuracy-suite-generator、operator-performance-suite-generator、triton-pattern-cards、msot-msopprof-operator-profiler、mssanitizer-basic-usage、msdebug-basic-usage、mstx-report-soft-sync、compare-result-analyzer、ascend-fusion-op-replace、op-mfu-profiler、github-raw-fetch、run-aisbench-evaluation。
- 跨技能脚本必须定位物化后对应技能目录。例如精度套件用 --compare-analyzer-dir，性能套件引用 ops-performance-tuning 的脚本；不能按源码分组路径猜插件目录。SDK 保留整目录资料，但各技能在插件内平铺，原生 ID 为 role-skills:<id>。
- compare-result-analyzer 已为 AskUserQuestion 不可用提供降级路径；当前 SDK 显式禁用交互工具。其他技能里的人工确认/默认阈值不覆盖冻结授权与 Kernel 角色契约。

## 能力迁移的限制

get_skill 的修正是读取接口适配，可以直接对应原生 Skill/Read。run_test 与 emit_intent 涉及旧状态、可信测量与推进，不能简单改名成 Bash 后声称保证相同。独立支持库负责其声明范围内的测量/选择/恢复，宿主仍负责真实清场、独立审查和正式验收。tuner_workflow_eval.py 的源码导入依赖仍保留用于旧路径，独立路径明确不执行它。

生成器和旧 CLI 的输出没有因此自动变成 kernel-local-v0.2 报告；调用方仍需真实 harness 按该协议提供载体、参考、用例和样本证据。静态适配通过不等于任意工程、NPU 或整网执行已经验收。
