# 在 Atlas A2 上用 Claude Code 启动 MSAgent 调优

以 8 卡服务器上的 Qwen3-8B 为例。容器挂入全部 NPU，本次用哪几张卡，在第 5 步告诉 Claude Code。交给 Agent 操作请用 [Agent 版](quickstart-ascend-agent.md)。

## 1. 登录服务器

在本机终端输入，换成你的用户名和服务器地址。

```bash
ssh 用户名@服务器地址
```

服务器需已安装 Docker 和昇腾驱动，允许容器挂入全部 NPU。模型权重提前放在服务器上。

## 2. 创建并进入容器

已有运行中的容器，直接跳到[进入容器](#进入容器)。首次使用时，在服务器的 Bash 中逐条执行下面的命令。

### 机器上还没有环境镜像时

已有 `e2e-env:v0.30.0-a2` 就跳过本节。否则，从 [e2e_env 的 main 分支](https://gitcode.com/Xilun_Liu/e2e_env/tree/main) 拉取代码，运行仓库自带的脚本。服务器需要能访问 Quay、GitCode、GitHub 和 Python 包源。

```bash
git clone --branch main --single-branch https://gitcode.com/Xilun_Liu/e2e_env.git
```

```bash
cd e2e_env
```

```bash
chmod +x build.sh
```

```bash
./build.sh
```

生成的镜像包含 GPQA 数据。GitCode 需要鉴权或 Quay 下载慢时，参见[镜像仓库的说明](https://gitcode.com/Xilun_Liu/e2e_env/blob/main/README.md#机器上还没有这张镜像时)。

### 创建容器

**先改模型目录。** 把示例路径换成服务器上直接存放 `config.json` 和权重文件的目录。以下命令在同一个 Bash 里运行。

```bash
MODEL_DIR="/data1/models/Qwen3-8B"
```

容器内的路径沿用模型目录名。执行下面这条命令即可，不需要再填一次模型名。

```bash
CONTAINER_MODEL_DIR="/models/$(basename "$MODEL_DIR")"
```

按上面的示例，服务器上的 `/data1/models/Qwen3-8B` 会只读挂载到容器内的 `/models/Qwen3-8B`。如果权重目录名是版本号，可直接把 `CONTAINER_MODEL_DIR` 设为你希望使用的容器内路径。

其他参数按实际情况调整。

| 参数 | 什么时候需要改 |
| --- | --- |
| `msagent-tuner`、`msagent-tuner-net` | 容器名和网络名可以自定。创建网络和 `docker run` 中的网络名要一致。 |
| `/dev/davinci{0..7}` | 示例映射整机 8 张卡。卡号不同时，按本机所有物理卡号填写。 |
| `/usr/local/Ascend/driver`、`/usr/local/dcmi`、`/etc/ascend_install.info` | 安装位置不同时，只改对应 `-v` 中冒号左边的宿主机路径。`npu-smi` 路径自动获取。 |
| `~/msagent-work` | 保存代码、配置和结果。换目录时，同步修改 `mkdir` 和挂载到 `/work` 的宿主机路径。 |

```bash
mkdir -p ~/msagent-work
```

```bash
docker network create msagent-tuner-net
```

```bash
docker run -d --name msagent-tuner --network msagent-tuner-net --shm-size=64g \
  --device=/dev/davinci{0..7} \
  --device=/dev/davinci_manager --device=/dev/devmm_svm --device=/dev/hisi_hdc \
  -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64:ro \
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info:ro \
  -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v "$(command -v npu-smi):/usr/local/bin/npu-smi:ro" \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  --mount "type=bind,src=$MODEL_DIR,dst=$CONTAINER_MODEL_DIR,readonly" \
  -v "$HOME/msagent-work:/work" \
  --entrypoint /bin/sleep e2e-env:v0.30.0-a2 infinity
```

### 进入容器

把 `xxx` 换成你的容器名，例如 `msagent-tuner`。

```bash
docker exec -it xxx /bin/bash
```

## 3. 安装调优工具

在容器里拉取调优代码，安装依赖，让 vLLM 和 AISBench 使用同一个 Python。已装好工具就从第 4 步开始。

```bash
git clone -b InferOpt-E2E --single-branch https://gitcode.com/Ascend/msagent.git /work/msagent
```

```bash
cd /work/msagent
```

```bash
uv sync --no-dev --python "$(command -v python3)"
```

```bash
uv pip install --python .venv/bin/python --no-deps -e ./src/domain_agents/aisbench/ascend_llm_cli
```

```bash
sed -i '1s/python$/python3/' /opt/aisbench-env/bin/vllm
```

安装 Node.js 和 Claude Code。已安装时跳过。

```bash
curl -fL https://nodejs.org/dist/v22.24.0/node-v22.24.0-linux-arm64.tar.xz -o /tmp/node.tar.xz
```

```bash
tar -xJf /tmp/node.tar.xz -C /usr/local --strip-components=1
```

```bash
npm install -g @anthropic-ai/claude-code@2.1.333
```

## 4. 用 Claude Code 加载调优插件

容器已配置 Claude Code 网关时跳过这一段。以下以 Bearer 鉴权为例，替换网关地址和模型名。出现提示后粘贴令牌再回车，屏幕不会显示令牌。

```bash
export ANTHROPIC_BASE_URL="https://你的网关地址"
export ANTHROPIC_MODEL="你的网关模型名"
export CLAUDE_MODEL="$ANTHROPIC_MODEL"
export ANTHROPIC_AUTH_TOKEN
```

```bash
read -rsp '网关令牌: ' ANTHROPIC_AUTH_TOKEN
```

在同一个容器终端里设置运行环境。`--plugin-dir` 指向刚才拉取的仓库根目录。

```bash
cd /work/msagent
export PATH="/work/msagent/.venv/bin:/opt/aisbench-env/bin:$PATH"
export MSMODELING_ROOT=/opt/msmodeling
export OPTIX_PYTHON=/opt/msmodeling/.venv/bin/python
export TUNER_OPTIX_KNOWLEDGE=/opt/msmodeling/.agents/skills/optix-assistant/knowledge
export CLAUDE_CODE_ENABLE_FUNCTION_HOOKS=1
```

```bash
claude --plugin-dir /work/msagent
```

## 5. 指定用卡并生成配置

- 把 `4,5,6,7` 换成本次分配给你的物理卡号。
- 换模型时，同步改示例中的模型名、权重路径和配置目录。权重路径填第 2 步得到的容器内实际路径，别直接填 `$CONTAINER_MODEL_DIR`。已有容器的 GPQA 目录也按实际路径填写。

在 Claude Code 对话框中输入以下命令。

```text
/msagent-tuner:msagent-setup 在当前容器做 Qwen3-8B 单机混部。权重在 /models/Qwen3-8B，GPQA 目录为 /opt/benchmark/ais_bench/datasets/gpqa。本次只用物理卡 4,5,6,7，列出的卡全部使用，有卡忙就暂停。请按卡数设置 TP，自动选择空闲端口，配置保存到 /work/setup/qwen3-8b。
```

向导展示配置后，把下面的占位文字换成向导给出的完整 SHA-256，回复确认。

```text
确认保存 SHA-256 <本轮摘要>
```

## 6. 启动调优

等向导提示已保存 `e2e_config.yaml`，在**同一个 Claude Code 对话框**单独输入下面的命令。若保存位置不同，把 `--config` 后的路径换成向导返回的完整路径。

```text
/msagent-tuner --config /work/setup/qwen3-8b/e2e_config.yaml
```

运行期间保持 Claude Code 和 SSH 连接。结果保存在容器的 `/work/msagent/runs/`，按示例挂载时对应服务器的 `~/msagent-work/msagent/runs/`。再次生成配置时，换一个新的配置目录。
