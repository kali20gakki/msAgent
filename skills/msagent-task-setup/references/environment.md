# 目标环境探测

先问用户目标机器/容器、权重路径、GPQA目录。已经在本会话明确的值不重复问；“当前容器”是明确target，不是从一堆容器中自动挑一个。脚本仅输出JSON，不安装、不拉起服务、不分配/抢占卡。

## 执行脚本

当目标容器能直接访问 Skill 时，将 `SKILL_DIR` 设为容器内的 Skill 绝对路径，按实际环境替换示例参数。控制端提供 GPQA 目录，其他节点可省略。通过 `--tokenizer-path` 指定独立分词器，PD 可用 `--peer-ip` 核对路由。

```bash
python3 "$SKILL_DIR/scripts/probe_environment.py" --model-path /user/model --gpqa-dir /user/gpqa --python-candidate /opt/env/bin/python --port 18080 --port 64023
```

当脚本只在 Claude Code 所在机器可见时，用已有连接把本地脚本通过标准输入交给目标容器的 `python3 -`。传递目标容器内的模型和数据路径，不能假定容器挂载了插件目录。

在目标容器内运行这个只读脚本；远端由主Agent用已授权SSH/docker执行，目标值作为独立argv，代码通过stdin或已授权工作根传送。控制端文件存在不能替代远端证据。脚本默认不导入自定义模型代码，权重只读取config.json、tokenizer配置和分片索引，不加载tensor。

## 候选解释器和源码

在实际启动 Tuner 的 shell 中检查 `command -v deploy-eval-v2`，比较两个解释器的 `sys.prefix`。即使路径不同，指向同一环境也无法通过 PF-7。找不到命令或环境冲突时说明缺口，不能把 `runtime_verified` 标为真。不要替用户修改 PATH 或安装依赖。

### GPQA 提示词测量

使用控制节点上已有 transformers 的评测解释器，运行[内置测量脚本](../scripts/measure_gpqa_prompt.py)，只读 CSV 与本地分词器。不要写临时 Python 脚本或输出题目。目标无法直接访问 Skill 时同样可以通过标准输入传送脚本。

```bash
HF_HUB_OFFLINE=1 "$AISBENCH_PY" -I -B "$SKILL_DIR/scripts/measure_gpqa_prompt.py" --gpqa-dir "$GPQA_DIR" --tokenizer-path "$TOKENIZER_DIR"
```

- 默认 `--api-mode chat` 测量 GPQA CoT 对话模板（需要 tokenizer 有 chat_template）。
- tokenizer 配置含 `auto_map`、使用自定义 tokenizer 实现（如原始 ChatGLM）时追加 `--trust-remote-code`，否则无法加载分词器。
- 没有 chat_template、非对话微调的模型使用 `--api-mode completion`，测量 `gpqa_gen_0_shot_str` 的原始字符串 prompt，不调用 `apply_chat_template`：

```bash
HF_HUB_OFFLINE=1 "$AISBENCH_PY" -I -B "$SKILL_DIR/scripts/measure_gpqa_prompt.py" --gpqa-dir "$GPQA_DIR" --tokenizer-path "$TOKENIZER_DIR" --api-mode completion
```

仅在本次任务使用相同的 GPQA 模板、选项轮转和分词器时，将 198 题的 `max_tokens` 记为 `prompt_budget.tokens`，注明路径和测量依据。`completion` 只适合没有 chat_template、非对话微调的模型，不是通用默认；一般 chat/instruct 模型使用 chat 测量。缺包、模板不匹配或必须执行自定义代码时，采用有来源的保守上界并标为 `conservative`，否则说明缺失项。

### 解释器核对

- 从用户指定、VIRTUAL_ENV、PATH、vllm/ais_bench脚本shebang及其同目录python、用户明确的venv根中找候选，不全盘递归。脚本的`--python-candidate`可重复。
- 用候选 Python 读取 sys.executable、sys.prefix、版本、包查找结果和安装元数据；检查同目录 ais_bench 是否存在、可执行及 shebang 归属。多个候选无法唯一选择时询问用户。实际依赖导入、CLI 执行测试和网关预检由 Tuner 完成。
- 从目标控制容器的已选环境、启动约定或实际控制解释器确认 cli_runtime 路径，记入 control fact 的 cli_runtime_python。使用 sys.prefix 区分两个环境，两个 venv 可以指向同一个基础二进制。部署解释器按同一冻结路径逐目标记录。
- vllm/vllm_ascend从import origin向上找pyproject.toml和源码；读取editable direct_url.json确认真实来源，不直接把site-packages当可编辑git仓。需要Kernel源码但无法定位就问用户。

## NPU和端口

- 采集`npu-smi info`、`npu-smi info -l`、`ASCEND_RT_VISIBLE_DEVICES`、设备节点、容器inspect映射。不要依赖只匹配65536MiB的正则。解析失败保留原文与unknown；不能把没有数据当作全空闲。
- 将物理ID、容器runtime ID、显存used/total、占用进程与用户授权卡集合关联；先按模型权重大小、KV/激活/图预算和经验选TP/卡数，再在授权集合中找匹配空闲卡。用户未限定但机器共享时先问可用资源范围，不能抢卡或杀其他进程。
- 910B/910C/950等soc代际必须按可核验型号映射，未知不猜；保留原始型号。
- socket bind仅证明瞬时可用，不做长期预留；PD用各目标`ss -lntup`/socket核对HTTP/KV/HCCL端口，按配方预留完整范围（含ASCEND_BASE_PORT等）。先选择基址，再检查范围冲突，不只检查HTTP。
- 网卡用`ip -j addr`与`ip route get <peer-IP>`确认peer实际路由，不能默认把第一张网卡或docker0用于HCCL。多接口歧义问用户。

## 权重和GPQA

GPQA路径必须用户提供，只检查该目录的gpqa_diamond.csv、可读性和198条记录，不搜索其他目录/下载数据。权重逐容器核验分片索引指向文件齐全，量化配置和dtype从真实config读取。记录模型上限；不从历史目录名猜版本。

最大prompt计数必须复用实际AISBench GPQA模板与目标tokenizer（chat template、选项与system prompt一致）。无法复用模板时说明保守上界和来源，脚本不把原始question字符数冒充tokens。PD两侧模型/tokenizer身份需匹配；共享路径要核验挂载/manifest，不把路径相同当字节一致。已有且不完整或身份冲突的权重目录需要用户处理。已有容器的双机 PD 在默认 auto 模式下，若控制端完整且确认对端目标目录不存在，可由 AISBench 在部署时创建并同步；Setup 记录目标路径、待同步状态和控制端模型身份。off 模式要求两端就绪。

确认前检查已记录证据的时间和路径绑定。对探测后已知的目标变化，只刷新受影响的观测。端口、卡和网络实际状态由 Tuner 启动时重新核对。
