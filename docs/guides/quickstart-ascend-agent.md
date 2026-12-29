# 在 Atlas A2 上用 Claude Code 启动调优（Agent 版）

在用户指定的 Linux ARM64 服务器上准备环境，用 [InferOpt-E2E](https://gitcode.com/Ascend/msagent/tree/InferOpt-E2E) 的 Claude Code 插件生成配置并启动调优。以下以 Qwen3-8B 单机混部为例。手动操作请看[人工版](quickstart-ascend.md)。

**Docker 映射宿主机全部 NPU。每次调优使用哪些卡，在第 5 步按用户要求指定。** 示例中的 `4,5,6,7` 请替换成用户实际分配的物理卡号。

## 1. 确定任务范围

- 从用户请求中取得目标机、模型、工作目录、可用卡范围和 Claude Code 网关配置。区分“必须用这几张卡”和“在这些卡内选”。共享机缺少用卡范围时先询问。
- 确认目标机具备 Docker、昇腾驱动和全卡映射权限。用 `npu-smi info`、`npu-smi info -m` 核对设备和进程。如果驱动独占会导致全卡映射失败或干扰已有任务，继续准备文件，暂缓创建容器，报告冲突。不要停止其他任务或改挂部分卡。
- 在目标机的同一个 Bash 中执行宿主机命令。使用本次独立目录和容器名，不覆盖已有资产。用户给过路径或模型时优先采用其值，并同步替换下文路径和提示词。

```bash
RUN_ID=$(date +%Y%m%d-%H%M%S)-$$
WORK="/data1/$USER/msagent-tuner/$RUN_ID"
BOX="msagent-tuner-$RUN_ID"
IMAGE=e2e-env:v0.30.0-a2
MODEL_REPO="Qwen/Qwen3-8B"
MODEL_DIR="$WORK/models/$(basename "$MODEL_REPO")"
umask 077
mkdir -p "$WORK/workspace" "$MODEL_DIR"
```

## 2. 在目标机准备镜像和模型

只使用 [Xilun_Liu/e2e_env 的 main 分支](https://gitcode.com/Xilun_Liu/e2e_env/tree/main)。调用仓库自带的脚本生成 `e2e-env:v0.30.0-a2`。已确认本机有同一版本的成品时可复用。

下列两处检出命令固定了编写本文时的分支版本。任务要求更新到最新版本时，先查看对应分支的增量，重点审阅构建脚本、Dockerfile 和插件 hooks，再用新提交的完整 SHA 替换示例值。每条命令成功后再执行下一条。

```bash
git clone --branch main --single-branch https://gitcode.com/Xilun_Liu/e2e_env.git "$WORK/e2e_env"
git -C "$WORK/e2e_env" checkout --detach dee633d240ff52218e64731ad9c871fac36c63fa
TAG="$IMAGE" bash "$WORK/e2e_env/build.sh"
```

使用支持该配方的 BuildKit。确认成品为 `linux/arm64` 并记录镜像 ID。脚本失败时保留报错并修复构建环境，不要直接使用基础镜像。

用目标机上的 Python 3.10 或更高版本直接下载权重。已有完整权重时将 `MODEL_DIR` 指向其绝对路径，跳过下载。

```bash
python3 -m venv "$WORK/download"
"$WORK/download/bin/pip" install huggingface_hub==2.8.0
"$WORK/download/bin/hf" download "$MODEL_REPO" --local-dir "$MODEL_DIR"
```

用户指定 ModelScope 时，改在上面的虚拟环境里安装 `modelscope==1.35.4`，执行 `"$WORK/download/bin/modelscope" download --model "$MODEL_REPO" --local_dir "$MODEL_DIR"`。核对模型配置、分词器和权重索引列出的所有分片。记录实际来源和版本。

## 3. 映射宿主机全部 NPU

从宿主机枚举所有物理设备节点，按数字顺序逐一传给 Docker。不要用本次任务卡号过滤设备，也不要在容器或启动 Claude 的 shell 中预设 `ASCEND_RT_VISIBLE_DEVICES`。

```bash
CONTAINER_MODEL_DIR="/models/$(basename "$MODEL_DIR")"
devices=(--device=/dev/davinci_manager --device=/dev/devmm_svm --device=/dev/hisi_hdc)
mapfile -t npus < <(printf '%s\n' /dev/davinci[0-9]* | grep -E '^/dev/davinci[0-9]+$' | sort -V)
(( ${#npus[@]} > 0 )) || exit 1
for device in "${npus[@]}"; do
  test -c "$device" || exit 1
  devices+=("--device=$device")
done
docker network create "$BOX-net"
docker run -d --name "$BOX" --network "$BOX-net" --shm-size=64g \
  "${devices[@]}" \
  -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64:ro \
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info:ro \
  -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v "$(command -v npu-smi):/usr/local/bin/npu-smi:ro" \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  -v "$WORK/workspace:/work" \
  --mount "type=bind,src=$MODEL_DIR,dst=$CONTAINER_MODEL_DIR,readonly" \
  --entrypoint /bin/bash "$IMAGE" -c 'exec sleep infinity'
docker exec -it "$BOX" bash
```

下文均在此容器的交互式 Bash 中执行。单机混部在同一容器内起服和评测，使用独立桥接网络，不向宿主机发布服务端口。对照宿主机和容器的 `npu-smi info -m` 确认全部卡可见。所选卡的物理号和运行时编号须一致。出现 `-8020`、设备缺失或重编号时先解决映射问题，不要把物理卡号改成从零开始的序号。

## 4. 安装调优工具并加载插件

镜像的交互式 Bash 自动加载 CANN。使用镜像的 Python 3.11 或 3.12 创建控制环境，保留独立的评测环境。将本次新容器的 vLLM 入口与 AISBench 使用的解释器对齐。

```bash
git clone --branch InferOpt-E2E --single-branch https://gitcode.com/Ascend/msagent.git /work/msagent
cd /work/msagent
git checkout --detach 32a504de5adf5d889cd5827efeb4940cd8d4f52f
uv sync --no-dev --python "$(command -v python3)"
uv pip install --python .venv/bin/python --no-deps -e ./src/domain_agents/aisbench/ascend_llm_cli
sed -i "1c$(head -n 1 /opt/aisbench-env/bin/ais_bench)" /opt/aisbench-env/bin/vllm
export PATH="/work/msagent/.venv/bin:/opt/aisbench-env/bin:$PATH"
export MSMODELING_ROOT=/opt/msmodeling
export OPTIX_PYTHON=/opt/msmodeling/.venv/bin/python
export TUNER_OPTIX_KNOWLEDGE=/opt/msmodeling/.agents/skills/optix-assistant/knowledge
```

缺少 Node.js 22 或 Claude Code 2.1.322 及以上版本时，按需安装。

```bash
mkdir -p /work/tools/node
curl -fL https://nodejs.org/dist/v22.24.0/node-v22.24.0-linux-arm64.tar.xz -o /work/tools/node.tar.xz
echo '2c80687029b236cb3db838be270e061391b6cee0bf32ac9aa303a3f15c405152  /work/tools/node.tar.xz' | sha256sum -c - || exit 1
tar -xJf /work/tools/node.tar.xz -C /work/tools/node --strip-components=1
export PATH="/work/tools/node/bin:$PATH"
npm install --prefix /work/tools/claude @anthropic-ai/claude-code@2.1.333
export PATH="/work/tools/claude/node_modules/.bin:$PATH"
```

通过用户授权的 Claude Code 配置或启动环境设置 `ANTHROPIC_BASE_URL`、`ANTHROPIC_MODEL` 和 `CLAUDE_MODEL`，按网关要求注入 `ANTHROPIC_AUTH_TOKEN` 或 `ANTHROPIC_API_KEY`。凭据不写入命令历史、仓库、提示词或报告。

确认 `deploy-eval-v2`、`msprof-mcp`、`ais_bench`、`vllm` 和 `claude` 可用，控制与评测 Python 的 `sys.prefix` 不同。核实镜像内 GPQA 目录含 198 条记录的 `gpqa_diamond.csv`。在真实交互终端中打开配置会话。

```bash
export CLAUDE_CODE_ENABLE_FUNCTION_HOOKS=1
claude --plugin-dir /work/msagent
```

## 5. 在 Claude Code 中指定本次用卡

换模型时，替换示例中的模型名、配置目录和运行目录。权重路径填写 `CONTAINER_MODEL_DIR` 展开后的绝对路径。在 Claude Code 中输入以下命令。

```text
/msagent-tuner:msagent-setup 在当前容器做单机混部，调优 Qwen3-8B。权重在 /models/Qwen3-8B，GPQA 目录为 /opt/benchmark/ais_bench/datasets/gpqa。本次只用宿主机物理卡 4,5,6,7，四张都用，TP=4。任一卡不可用就暂停，不要换卡。请自动选择空闲端口。控制 Python 为 /work/msagent/.venv/bin/python，评测 Python 为 /opt/aisbench-env/bin/python3。请将配置保存到 /work/setup/qwen3-8b。
```

- 如果用户只给了可选范围，将用卡要求改成“仅允许在物理卡 4,5,6,7 中按模型需要选择空闲卡，资源不足就暂停”。不预设 TP。若用户明确要求单机 PD，改写拓扑并在提示词中分别指明 Prefill 和 Decode 的物理卡组，按[部署指引](../../skills/msagent-task-setup/references/deployment-policy.md)准备网络和端口信息。
- 让[向导](../../skills/msagent-task-setup/SKILL.md)探测设备、HTTP 和通信端口、模型及 GPQA 负载。评测 Python 以 `ais_bench` 首行的实际路径为准。未指定预算时保留向导默认值。
- 等待 `ready_for_review`，核对完整草稿和可调整配置表。单机混部应明确写出 `npu_devices: "4,5,6,7"` 和 `tensor_parallel_size: 4`，或用户允许范围内实际选中的卡及对应卡数。不能留空或使用 `auto`。
- 取得本轮草稿的明确确认后，在配置会话中回复 `确认保存 SHA-256 <本轮完整摘要>`。核实向导生成了 `e2e_config.yaml` 和 `confirmation.json`。配置改变后重新确认，不能直接使用草稿。

## 6. 在同一个 Claude Code 会话中启动调优

等向导保存正式配置并结束本轮回复，再在同一会话中单独发送下列命令。`--config` 指向向导返回的 `e2e_config.yaml` 绝对路径。每次使用新的运行目录。调优期间保持会话运行。

```text
/msagent-tuner --config /work/setup/qwen3-8b/e2e_config.yaml --run-dir /work/runs/qwen3-8b-first
```

根据实际运行目录的 `state.json`、`events/events.jsonl` 或 `python src/run.py tuner status /work/runs/qwen3-8b-first --json` 确认工作流已启动。报告容器名、代码提交、镜像、模型、实际用卡、配置路径、运行目录及当前阶段。发生阻塞时给出失败步骤和原因，保留运行现场。
