---
name: msagent-task-setup
description: 在 CC 中交互生成 MSAgent e2e_config.yaml，收集单机混部、单机 PD 或双机 PD 的必需信息，探测目标环境，结合已验证部署经验与 AISBench 指导生成配置并展示确认。只生成 YAML，不启动模型或调优。
---

# 交互生成调优 YAML

脚本根为本 Skill 目录；仓库根是其上两级。使用控制 Python 调用 `scripts/setup_config.py`，无需用户安装额外 CLI。相对路径按 Skill 所在目录解析，不按聊天 cwd 猜测。脚本产生结构化缺失项和校验错误，不代替自然语言理解。

字段含义与用户已填写的处理规则见[设计文档第12节](../../docs/tuner/msagent_setup_design.md#12-yaml-配置项逐项清单处理规则填写区)。当前有效键/退役键由仓库 `src/tuner/setup/contract.py` 校验；遇到尚未明确的规则按本 Skill 和对应经验资料处理，不要求用户手填普通默认项。

## 交互

先从用户输入及本会话已明确的信息提取意图，展示下表；已给项不重复问。只有当前目标被明确指定时，才把“本机/当前容器”作为目标。

| 必需信息 | 单机 | 双机 PD | 用途 |
|---|---|---|---|
| 模型权重路径 | 用户提供 | 各端提供或声明同一路径 | 精确权重版本；不扫描猜路径 |
| 机器与已有容器 | 用户提供 IP/主机名和容器名/ID，或明确当前容器 | 明确 P/D、控制端及各容器 | 限定探测和执行目标 |
| GPQA 目录 | 用户提供 | 测试控制端用户提供 | 含 gpqa_diamond.csv；不自动搜索或下载 |
| 已有 SSH 连接 | 本机无需 | 远端需用户指定目标/现有 SSH 配置 | 不收集密码/私钥内容 |
| 业务负载和预算 | 可选 | 可选 | 未提供负载使用明确标记的经验场景；预算不擅自设限 |

用户选择已登记且内容完整的环境档案，相当于提供其中目标；缺任何必需项就集中询问。`inspect` 可列出未知/删除字段；不能把无效字段悄悄写入 YAML。普通默认项无需逐个问，Kernel 未指定项不设置/沿用默认；OptiX 默认 search_trials=12、allow_concurrency_search=true。

## 探测与经验选择

1. 只在用户指定机器/容器探测，按 [environment.md](references/environment.md) 取得硬件、授权卡、实际设备映射、可用端口、Python、源码及模型元数据；按 [deployment-policy.md](references/deployment-policy.md) 选择TP/卡数、内存及模型专用参数。执行 `probe_environment.py` 时读取其 JSON；缺失败项不视为通过。远端使用 SSH argv 和 docker exec，不拼用户 shell 字符串。
2. 用轻量观测支持参数选择：查路径、包元数据、设备和端口，记录控制解释器路径。Tuner 启动时执行依赖导入、网关、跨节点连通性和部署预检。
3. 读 [index.md](references/index.md)，按模型和拓扑只加载相关实验，核对权重精度、硬件/显存、vLLM/vLLM-Ascend 版本。历史主机、路径、端口、卡和补丁不直接照搬。历史 YAML 是证据，含已删除字段和旧参数，不能当新任务模板原样执行。
4. 如本地经验不足或需要版本核对，查 [vLLM-Ascend 官方模型教程](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/index.html)，优先与安装版本一致的文档/模型卡；记录真实访问 URL、版本、关键配置和检索日期。当前部署版本不支持的旗标不照抄；无法访问就说明并使用已确认经验，不能伪称查阅官网。官网配方是候选，BF16 与量化配方不能互套。
5. bench 先读 [benchmark-policy.md](references/benchmark-policy.md)，再按需要读 [bench 指导](references/bench/guide.md) 与模型 JSON/场景 JSON。其原生 case 生成参数不是 YAML 可用键。只投影当前 YAML 支持的字段；top_p、reasoning_effort 等不支持字段报告为 limitation，不能偷偷写入配置。单机参数放 serve_args/extra_serve_args；PD 放 services[].argv/env。

## 必须按依赖顺序生成

1. **先定 accuracy_max_out_len，默认8192，最低8192**。模型经验需要更高则提高；不能为适配小上下文降低。bench 原文的 min/clamp 规则在此被本项目规则覆盖。超过现役32768输出契约或模型容量时返回阻塞，不静默裁剪。
2. 用目标模型 tokenizer 和准确 GPQA 模板测最大 prompt（包含 chat template），或使用有来源的保守上界。`max_model_len >= max(accuracy_max_out_len + max(prompt_tokens,1024) + 1024, perf.input_len + perf.output_len + margin)`，并不超过模型真实上下文/部署容量；证据不足时保留草稿并询问。不能只用“减1024”的静态门保证真实198题都装得下。
3. 按模型/硬件经验选 max_num_seqs、批 token 预算、TP和图模式。未指定并发且无适用配方值时，生成器按 bench 场景和最终服务的 max_num_seqs 推导客户端并发，PD 取两端较小值。客户端并发可高于max_num_seqs，这代表排队负载，确认页必须说明，不能机械等同。
4. **num_prompts 至少15×batch_size**；旧实验10倍成功不覆盖此生成规则。默认warmups按bench经验使用并发数；seed=0、temperature=0、request_rate=0、stable口径。生成不保证实际稳态时长/截断率，不能在配置阶段运行正式压测验证。
5. 再生成/核验上下文、精度上限、性能负载和三者依赖。明确核对trust-remote-code、distributed-executor-backend、量化旗标、EP、图capture范围和MLA特定开关；兼容依据与来源写入metadata。

## 工具与产物

使用 `python scripts/setup_config.py --help` 获取完整接口。意图文件用 JSON 保存（自然语言由主Agent映射），至少包含 `topology`、`targets`、`config`；结构见 [input.md](references/input.md)。

- `inspect --input intent.json`：检查必填和已有配置，不探测/部署。
- `build --input intent.json --output-dir <新目录>`：生成 draft.yaml、validation.json、config_sources.json、review.md。来源按 `user/detected/recipe/calculated/default` 记录。无匹配模型经验或环境证据时返回needs_input，不能直接确认。
- 先向用户分类展示 review.md 中模型、部署、环境、精度、性能、预算；普通默认项折叠。说明所有推导值、限制、实际测试场景，提供完整draft.yaml路径。用户可自然语言修改后重新build。
- 用户明确确认当前摘要后，调用 `confirm --directory <目录> --sha256 <本轮review显示的hash>` 保存 e2e_config.yaml 和 confirmation.json。确认时重查草稿 hash、已记录证据时间和静态约束。观测超过24小时或用户知道目标已变动时，只刷新相关证据，重建并展示当前草稿。24小时是证据重审期限，实际资源状态由启动时预检复核。

仅生成配置。禁止启动服务、下载权重/数据、安装环境或提交调优任务。最终给用户 YAML 路径和未验证运行限制，不额外生成 CLI 参数文件。新任务拒绝bench/profiling、旧环境入口、tuning、lease_seconds及被删除的用户覆盖项；历史导入先用 `migrate` 输出独立迁移报告，不替用户确定业务口径。
