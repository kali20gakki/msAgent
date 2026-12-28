# 工具输入与职责

主Agent负责自然语言理解，工具只负责结构化输入到YAML的确定性转换。下例是输入结构，不是某台机器可直接运行的模板；占位路径/身份由用户与探测结果替换。

```json
{
  "topology": "colocated",
  "model_id": "GLM-4.7-Flash",
  "recipe_id": "glm-4.7-flash-single",
  "targets": [{"id":"control", "host":"user-host", "self":true, "model_path":"/user/models/GLM-4.7-Flash"}],
  "config": {"model_path":"/user/models/GLM-4.7-Flash", "aisbench":{"gpqa_dataset_dir":"/user/datasets/gpqa"}},
  "detected": {
    "npu_devices":"0,1,2,3", "tensor_parallel_size":4, "port":18080,
    "envs":{"cli_runtime":{"python":"/user/msagent/.venv/bin/python"},"aisbench_env":{"python":"/user/serve/bin/python"}}
  },
  "prompt_budget":{"kind":"measured", "tokenizer_path":"/user/models/GLM-4.7-Flash", "tokens":3000, "basis":"actual AISBench GPQA/chat-template tokenizer maximum; replace with measurement"},
  "facts":{
    "control":{
      "host":"user-host", "container":{"self":true}, "model_path":"/user/models/GLM-4.7-Flash",
      "model_id":"GLM-4.7-Flash", "weight_precision":"bfloat16", "model_context_limit":131072,
      "model_readable":true, "weights_complete":true, "gpqa_dir":"/user/datasets/gpqa", "gpqa_rows":198,
      "tokenizer_path":"/user/models/GLM-4.7-Flash", "tokenizer_readable":true,
      "runtime_verified":true, "cli_runtime_python":"/user/msagent/.venv/bin/python", "aisbench_python":"/user/serve/bin/python", "resource_verified":true, "selected_cards":[0,1,2,3], "selected_port":18080,
      "vllm_ascend_version":"0.30.0", "soc":"a2", "captured_at":"replace-with-probe-timestamp"
    }
  }
}
```

`facts`布尔值只能在实际探测完成后填写，保留原始探测JSON及核验依据，不得为了让工具通过把unknown手动变true。默认脚本会保持runtime_verified/resource_verified=false；Agent 根据选定 Python 路径和包元数据，以及授权卡、设备映射和端口的轻量观测设置标记，并记录 host/container。captured_at 使用带时区的 ISO 8601。可以按任务指定 benchmark_scenario，long_cot 采用对应 bench 并发规则。GPQA prompt_budget.tokenizer_path 须与评测实际素材路径一致。

控制节点探测结果可包含 `chat_template_available`（true/false/unknown）与 `trust_remote_code_required`（true/false/unknown）。可选配置 `aisbench.accuracy_api_mode`（`auto`/`chat`/`completion`）与 `aisbench.accuracy_task`（`auto` 或具体 task）用于精度评测：没有 `chat_template`、非对话微调的模型才使用 `completion` + `gpqa_gen_0_shot_str`；一般 chat/instruct 模型保持 `chat` 或 `auto`。`auto` 只判断 tokenizer 能力，不能判断模型是否经过指令微调；探测缺失时保留 `auto`/旧行为并记 warning，不能因此阻止配置生成。自定义 tokenizer（探测 `trust_remote_code_required=true`）还应在服务侧 `extra_serve_args` 加 `--trust-remote-code`，并可将 `aisbench.trust_remote_code` 写为 `true`；默认 `auto` 会按起服参数与 `auto_map` 软推断。

用户显式字段放config；环境探测输出映射到detected。`recipe_id`只适用已登记精确模型、精度、A2与v0.30范围；其他版本用`sourced recommendation`：`recommendation`对象承载serve_args/extra_serve_args/aisbench策略，并在`recommendation_basis`中给官网URL/版本、经验相对路径和适用性核验。它不能改用户目标和路径。用户config覆盖推荐值，但硬约束仍执行，不会偷偷“修正”用户错误输入。

脚本的相对文件参数按调用时的工作目录解析。建议传入绝对路径。配方 ID 和适用条件见 [recipes.json](recipes.json)，字段取舍见[配置字段与处理规则](yaml-fields.md)。`benchmark_scenario` 可选 `general_decode`、`long_cot`、`prefill_long_context`。显式选择场景会覆盖配方的输入、输出长度和请求速率，`config` 中的用户设置优先。

除用户给出完整部署图外，单机和 PD 的每个模型实例都需要明确 `dtype`、`gpu_memory_utilization`、`max_model_len`、`max_num_batched_tokens`、`max_num_seqs`、`block_size`。由 Agent 提出推荐值并说明依据。单机还要判断专用旗标，不需要时显式给 `extra_serve_args: []`。容量不足时重新评估显存和图模式，再提出新值。未明确的技术参数由 Agent 主动分析补齐。

PD 额外输入：

- 共享建议置于 `recommendation.serve_args`，P/D 差异写入 `pd_recipe.prefill.args` 和 `pd_recipe.decode.args`。分别核对两端的 KV、批处理、图捕获、通信和环境，解释为什么相同或不同。根据已验证的拓扑、代理程序和端口复核生成的三组 argv。用户明确的共享参数优先。

- `placement={"prefill":"node-a","decode":"node-b","router":"node-a"}`、`control_node`，由用户明确。
- 各target含`host`、`container`、`model_path`，远端通过已有 SSH 配置连接。实际使用非默认端口时，将端口写入 SSH 配置别名，YAML 的 ssh.port 仍用 22。control_node 与唯一 self 目标一致。
- 各fact含`workspace`、`selected_cards`、`runtime_device_ids`、`network_binding={"ip":...,"interface":...}`；`allocated_ports`按prefill/decode/router分组，每模型实例含http/kv及可选hccl。两端`model_id`一致，`model_fingerprint`与`tokenizer_fingerprint`分别匹配；`weight_identity_verified=true`须以可信内容摘要manifest或共享挂载核验为依据，不能只比较目录名/分片大小；探测脚本的structural_model_fingerprint不证明权重字节相同。
- `pd_recipe={"basis":...,"connector":...,"proxy_program":...,"prefill":{"args":...,"env":...,"kv":...},"decode":...}`。proxy绝对路径须在router fact的verified_files中。可由经验/官网参数明确生成；不要原样使用历史主机/路径。实例args为连字符旗标mapping，kv为额外connector参数，角色/engine_id/端口统一派生。
- 生成器据此构建PD服务图；也接受用户显式config.deployment，但必须与targets和placement一致，走相同校验。单机 PD 将 P/D 指向同一个节点，facts.role_cards 分别提供已观测且互不重叠的卡子集，allocated_ports 列出两端和 router 各自端口。生成器可据此展开单机 PD 服务图。

不支持的PD端口范围/connector/拓扑应返回needs_input，不通过删掉实际需要的端口或旗标来绕过校验。

双机 PD 的 aisbench.model_sync.mode 默认 auto。控制端权重完整且对端路径经观测确定不存在时，在对端 fact 记录 model_path_missing=true。启动时 AISBench 负责同步并校验。关闭同步或已存在对端权重目录时，仍需提供就绪证据。
