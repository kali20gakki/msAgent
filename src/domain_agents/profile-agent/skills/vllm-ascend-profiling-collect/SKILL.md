---
name: vllm-ascend-profiling-collect
description: 在 vLLM-Ascend 多节点或单节点服务上，通过 start_profile/stop_profile API 采集 Profiling 数据，并检查服务、接口和输出文件是否完整。适用于需要按节点区分 prefill/decode、端口和输出目录的性能分析任务。
---

# vLLM-Ascend Profiling Collect

这个 skill 只负责 Profiling 采集链路：读取节点配置，预检服务和 Profiling API，按配置生成并执行 curl，最后检查输出目录和 trace 文件。

## 1. 输入配置

直接填写并使用 `config/profiler-env.example.json` 作为本次采集任务的配置文件。将其中的示例值替换为实际环境信息。配置文件包含一个处理推理请求的 `proxy` 和多个实际推理引擎的节点。`proxy` 必须包含：

- `proxy.host`、`proxy.port`：推理代理服务的 IP/主机名和端口；所有服务推理请求和压测流量都发送到该地址。

地址填写规则：单机场景下，代理服务通常就在被采集节点上，`proxy.host` 和 `proxy.port` 填写为该节点的 `host` 和 `port`；多机场景下，`proxy.host` 和 `proxy.port` 填写统一代理服务的地址，`nodes` 中每个节点分别填写各自的 `host` 和 `port`。Profiling 控制请求始终发送到节点地址，推理请求始终发送到代理地址。

每个节点必须包含：

- `name`：节点标识。
- `host`、`port`：被采集 vLLM 节点的 IP/主机名和 API 端口，用于直连该节点的健康检查及 `start_profile`、`stop_profile` 控制请求。
- `stage`：例如 `prefill`、`decode`、`pd-mix`，用于结果归类，不会自动改变服务配置。
- `model`：该节点服务对外提供的模型名称（served model name），用于 `/v1/chat/completions` 请求体中的 `model` 字段。
- `output_dir`：该节点 Profiling 文件的实际输出目录；需与服务端 Profiling 配置一致，并且 vLLM 进程可写。该字段只用于采集后检查，不通过 `start_profile` 请求传入。

## 2. 环境预检

运行：

```bash
python3 scripts/preflight_profiler.py --config config/profiler-env.example.json
```

预检主要确认每个节点的服务健康状态、模型 API 可访问，以及 `start_profile` 和 `stop_profile` 接口可用。所有节点的检查都通过后才能继续；任一项失败，都必须先排查修复并重新预检，不能进入 Profiling 采集。

## 3. Profiling 数据采集与解析

先完成服务推理验证，确认请求能正常返回结果。正式采集时，对目标节点调用 `start_profile` 开始采集；随后发送推理请求；确认请求完成后调用 `stop_profile` 结束采集。

### 3.1 服务推理验证

正式开始 Profiling 前，先发送一条推理请求，确认服务能正常返回生成结果；验证成功后再进入采集流程。

简单场景发送一条 OpenAI 兼容请求即可。请求发往配置中的 `proxy.host:proxy.port`，模型名使用该代理服务接受的模型名：

```bash
curl --fail-with-body --max-time 300 \
  'http://<proxy.host>:<proxy.port>/v1/chat/completions' \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "<model>",
    "messages": [{"role": "user", "content": "请用一句话介绍人工智能。"}],
    "max_tokens": 128,
    "temperature": 0,
    "stream": true
  }'
```

高并发场景可以使用 `vllm bench serve` 发送批量请求，例如：

```bash
vllm bench serve \
  --backend openai-chat \
  --base-url 'http://<proxy.host>:<proxy.port>' \
  --endpoint /v1/chat/completions \
  --model '<model>' \
  --tokenizer '<tokenizer-path>' \
  --dataset-name random \
  --random-input-len 1024 \
  --random-output-len 256 \
  --num-prompts 64 \
  --max-concurrency 4
```

根据采集目标场景调整请求相关的参数，例如`max_tokens`，`random-input-len`，`random-output-len`，`num-prompts`，`max-concurrency`。

Profiling 会带来额外开销，采集窗口应尽量控制在 5 分钟以内。

### 3.2 数据采集

按照 `profiler-env.example.json` 中的节点顺序，执行以下 curl 命令，开启 profiling 采集；

对每个节点执行开始采集命令（将 `<host>` 和 `<port>` 替换为实际配置值）：

```bash
curl --fail-with-body -X POST 'http://<host>:<port>/start_profile'
```

所有目标节点的开始命令成功后，在采集窗口内向共享代理服务发送本次实验的实际推理请求。Profiling 控制请求使用节点 `host:port`，推理请求使用全局 `proxy.host:proxy.port`，两者不要混用。将 Prompt 和生成长度改成实验需要的内容：

```bash
curl --fail-with-body --max-time 300 \
  'http://<proxy.host>:<proxy.port>/v1/chat/completions' \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "<model>",
    "messages": [{"role": "user", "content": "<本次实验使用的实际 Prompt>"}],
    "max_tokens": 128,
    "temperature": 0,
    "stream": true
  }'
```

请求完成后，对每个已开始采集的节点执行停止命令：

```bash
curl --fail-with-body -X POST 'http://<host>:<port>/stop_profile'
```

必须记录每个节点 start、request、stop 的 HTTP 响应和时间；任一节点停止失败，都要在结果中标记为未完整结束。不要在没有收到 start 成功响应时发送 stop，也不要把节点 A 的 output-dir 当成节点 B 的输出目录。

**采集窗口时序（硬纪律）**：顺序必须是「`start_profile` 全部成功返回 → 发送负载 → 负载完成后 `stop_profile`」——先有 Profiler、再有流量。不要用 bench/压测子进程的 stdout 行标记来触发 `start_profile`：管道 stdout 默认块缓冲，标记可能滞后数十秒才可见（真机实锤：`vllm bench serve` 的标记滞后约 24s，等标记出现再 start 时 120 个请求已经跑完，采集窗口整个落在空闲引擎上）。空窗口的判别特征是 `kernel_details.csv` / `op_statistic.csv` / `step_trace_time.csv` 缺失或为空——此时本次采集失败，不得伪造热点数据，须如实标记并按补采约束重采。若确实需要读子进程输出（如确认负载是否在发），用 `stdbuf -oL` 或 `PYTHONUNBUFFERED=1` 强制行缓冲，且只把它当观测信息，不把「看到某行」当作开窗/关窗的依据。

### 3.3 数据解析

停止采集并确认性能数据写入完成后，通过以下命令在对应节点的docker环境内调用 `torch_npu.profiler.profiler.analyse` 解析对应节点的 `output_dir` 目录下的profiling数据：

```python
from torch_npu.profiler.profiler import analyse

analyse(
    profiler_path="<output_dir>",
    max_process_number=4,
    export_type=["text"],
)
```

将 `<output_dir>` 替换为 `profiler-env.example.json` 中对应节点的实际目录。`export_type=["text"]` 导出 JSON、CSV 和 DB 文件。多节点时对每个节点的目录分别调用一次 `analyse`。

参考：[昇腾 Ascend PyTorch 调优工具：离线解析](https://www.hiascend.com/document/detail/zh/canncommercial/850/devaids/Profiling/atlasprofiling_16_0034.html)

## 4. 数据检查

profiling 数据采集解析完成后运行以下脚本进行数据完整性校验：

```bash
python3 scripts/check_profile_output.py --config config/profiler-env.example.json
```

检查脚本逐节点查找 `output_dir` 下以 `ascend_pt` 结尾的性能数据目录，并检查其中 `ASCEND_PROFILER_OUTPUT` 目录下的 `kernel_details.csv`、`op_statistic.csv`、`step_trace_time.csv` 和 `ascend_pytorch_profiler*.db` 是否存在且非空。任一目录或文件缺失、为空，检查结果即为失败。

最终报告至少包含：节点名、stage、端口、`ascend_pt` 目录、上述文件的存在性和非空状态。多节点结果按 `stage` 分组整理。

## 约束

- 不修改 vLLM 服务启动参数，不自动重启服务，不自动创建远程目录。
- Profiling 通常有明显开销；正式采集前先用短请求验证 start/stop 和 output-dir，再进行目标负载。
