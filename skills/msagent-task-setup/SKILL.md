---
name: msagent-task-setup
user-invocable: false
description: 在 Claude Code 中为 MSAgent 单机混部、单机 PD 或双机 PD 生成、检查或迁移 e2e_config.yaml。根据指定容器的观测和用户负载准备草稿，确认后保存。仅配置，不部署或启动调优。
---

# 准备 MSAgent 调优配置

以本文件所在目录为 Skill 根目录。本文的脚本和资料都在该目录内。使用带 PyYAML 的 Python 3.11+ 运行[配置工具](scripts/setup_config.py)，无需安装 MSAgent。将脚本、意图文件和输出目录都解析为绝对路径，用户数据放在用户工作区，避免写入插件目录。

## 1. 确定目标

先整理用户已经给出的信息。只集中询问还缺的目标信息，多个候选无法区分时说明差异。用户选择的环境档案可以提供这些信息。

| 信息 | 如何确定 |
|---|---|
| 部署方式 | 单机混部，或单机、双机 PD。PD 需明确控制端、Prefill 和 Decode 所在节点，路由默认在控制端。 |
| 机器与容器 | 每端的主机名或 IP、已有容器名或 ID。只有用户明确指定当前容器时才使用它。远端使用已有 SSH 连接，不索取密码或私钥内容。 |
| 权重 | 每端的准确模型路径，允许用户明确各端路径相同。不要根据模型名猜路径。 |
| 评测数据 | 用户指定控制端包含 `gpqa_diamond.csv` 的目录。不要搜索或下载数据。 |
| 业务负载、资源范围与预算 | 记录用户给出的约束。共享机器的可用卡范围不明确时先问。未指定预算时不设置全局上限。 |

按[意图文件示例](references/input.md)整理 `intent.json`。用[配置字段与处理规则](references/yaml-fields.md)核对用户已有配置、字段位置、默认值和退役项。用户要求与运行约束冲突时，解释冲突并让用户选择，不能改写其明确要求。历史 YAML 先运行 `migrate`，迁移草稿需重新核对，不能直接确认。

## 2. 核实环境并选择参数

1. 在指定容器内按[探测说明](references/environment.md)运行[只读探测脚本](scripts/probe_environment.py)。区分本机脚本路径和目标容器路径。逐端核对解释器、权重、分词器、卡和端口，在控制端核实 GPQA 198 条记录。保留失败或未知项，不能把缺失证据标为已验证。
2. 按[经验索引](references/index.md)选择匹配的模型、精度、拓扑、芯片和版本。用[部署指引](references/deployment-policy.md)核对 TP、显存余量与专用参数。历史路径、卡号、端口和补丁只用于理解当时条件。
3. 没有匹配配方时，可采用有来源的推荐值或用户已验证的完整配置。需要查证时优先查安装版本对应的 [vLLM-Ascend 模型教程](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/index.html)。记录实际查阅的 URL、版本、日期和适用条件。无法访问时说明限制。
4. 按[评测规则](references/benchmark-policy.md)先确定 GPQA 输出预算及对应提示词模板（chat 或 completion）的最大提示词长度，再推导上下文、批处理容量和性能负载。需要场景或分模型参数时查[评测参考](references/bench/guide.md)。向用户区分业务要求和推荐场景。
5. 使用[环境探测说明](references/environment.md)中的内置 GPQA 测量工具。禁止临时编写测量或调试脚本、打印题目、安装包或修改环境。无法测量时记录原因和有依据的保守上界，缺少上界就保留待补项。
6. 根据探测结果识别精度接口能力并写入可选配置 `aisbench.accuracy_api_mode` 与 `aisbench.accuracy_task`：tokenizer 有 `chat_template` 时推荐 `chat`（或默认 `auto`）；没有 `chat_template` 时推荐 `completion` + `gpqa_gen_0_shot_str`；无法判断时保留 `auto`/`chat` 并记 warning。**`completion` 只适合没有 `chat_template`、非对话微调的模型，不是通用默认**；一般 chat/instruct 模型保持 `chat`/`auto`。`auto` 只判断接口能力，不判断模型是否经过指令微调；需要在确认页和配置说明中写明这一限制。原始 ChatGLM 等自定义 tokenizer 还需服务侧 `extra_serve_args` 包含 `--trust-remote-code`，AISBench 侧可写 `aisbench.trust_remote_code`（默认 `auto`，按起服参数和 `auto_map` 软推断）。
7. AISBench 精度和性能评测的 `temperature` 固定为 `0`。外部推荐值不能覆盖此约束。用户明确指定非零温度时说明冲突，待用户接受固定值后更新意图并重新生成。
8. 由你根据实测环境、模型架构、业务负载和查阅的资料提出完整的部署方案。逐项决定 `serve_args`、`extra_serve_args` 及 PD 各角色的参数，说明选用或排除的经验、替代方案及不确定性。缺少同型号配方时也要主动分析，不能把脚本缺省值或其他模型配方当成已验证结论。详见[输入规则](references/input.md)。

## 3. 生成、复核和保存

下面的 `PY` 是控制 Python，`SKILL_DIR` 是本 Skill 绝对路径，`INPUT` 是意图文件，`OUT` 是本轮新目录。旧配置迁移另用 `OLD_YAML` 和独立新目录 `MIGRATION`。按当前步骤分别执行。

```bash
"$PY" "$SKILL_DIR/scripts/setup_config.py" inspect --input "$INPUT"
"$PY" "$SKILL_DIR/scripts/setup_config.py" build --input "$INPUT" --output-dir "$OUT"
```

- `inspect` 检查意图结构和必需输入。`complete` 仅表示可继续准备，不能据此保存正式配置。
- `build` 生成 `draft.yaml`、`review.md`、`validation.json`、`config_sources.json` 和意图、环境快照。返回码 2 时读取 JSON 中的 `errors`、`missing` 或 `error`。先补能通过探测取得的事实，再询问剩余问题。
- 当 `status=ready_for_review` 时，在当前对话中先展示模型、目标、部署、精度、性能、预算和限制，说明来源、关键推导、排队风险、草稿绝对路径和 SHA-256。并发不超过序列槽也可能受 KV、调度、预填充和资源竞争影响。
- **提问确认前**，读取本轮 `draft.yaml` 并用 YAML 代码块逐字贴出全部内容，包括 PD 的完整 argv、环境和默认项。长文件分段连续展示，不用路径、摘要、折叠的工具输出或省略号替代。接着展示 `review.md` 中的“可调整配置”表，说明可改字段及作用。不得把凭据写入配置或聊天。展示不完整时先补齐，用户修改后重新生成并完整展示。
- **仅在用户明确确认本轮摘要后**，用本轮展示的摘要值作为 `SHA256` 执行下面的保存命令。观测超过 24 小时或目标已变化时，先更新相关证据，重新生成并确认。已确认的目录不可覆盖。

```bash
"$PY" "$SKILL_DIR/scripts/setup_config.py" confirm --directory "$OUT" --sha256 "$SHA256"
```

仅迁移历史配置时使用以下命令，核对 `migration.json` 和 `migrated.draft.yaml`，再将有效配置放入意图文件的 `config`。

```bash
"$PY" "$SKILL_DIR/scripts/setup_config.py" migrate --input "$OLD_YAML" --output-dir "$MIGRATION"
```

保存成功后报告 `e2e_config.yaml` 和 `confirmation.json` 的位置及尚未验证的运行条件。整个流程不安装环境、不下载权重、不启动服务、不执行压测或调优。
