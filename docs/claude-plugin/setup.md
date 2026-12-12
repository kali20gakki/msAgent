# msAgent Tuner · 全新环境安装指南

> 历史注记：本指南写于插件独立目录形态时期（`plugins/claude/msagent-tuner/` 自带
> `msagent/` 冻结副本）。插件现已合入 tuner-orchestration 仓根（插件根 = 仓根 = 工程
> 根），文中命令里的插件目录一律对应现在的仓检出根，安装与使用口径以
> [README.md](../../README.md) 为准。

目标：在一台**从没配过这套环境**的 Ascend NPU 机器上，从装 Docker 容器开始，一路做到
`/msagent-tuner` 起一个真的 tuner run，并在 pane 里看到它跑。全程照抄命令即可，
每一步末尾有 ✅ 验证点——**验证不过就别往下走**，后面每一步都依赖前面。

- 适用版本：插件 `msagent-tuner` 0.1.0，冻结副本 commit `679fe80`（`tuner-orchestration`，2026-11-21 同步）。
- 已实测环境：Ascend 910B4 × 8、vllm-ascend 容器（vllm-ascend v0.23.0 + CANN 9.1.0）、
  Claude Code 2.1.322/2.1.328、Python 3.11/3.12 控制面 venv（cli_runtime）、aisbench_env。
- 常见总耗时的大头是 `uv sync` 与 AISBench 安装（下载量），其余都是分钟级配置。

```
宿主(NPU + docker)
└─ 容器(vllm-ascend: CANN / torch_npu / vllm / triton-ascend)
   ├─ Claude Code + 本插件            ← §3 §4
   ├─ 控制面 venv  /workspace/envs/msagent     ← §5.1
   ├─ aisbench_env /opt/aisbench-env           ← §5.2
   ├─ settings.json (env + pluginConfigs)     ← §6
   ├─ e2e_config.yaml                          ← §7
   └─ gpqa_diamond.csv                        ← §8
```

---

## 0. 怎么用这份文档

**只有一条路径：照 §1 → §9 手动做。** 每一步都有可复制命令和 ✅ 验证点，验证不过不要往下走。

新增 `/msagent-setup` 可交互生成并确认保存 YAML，详见[配置向导设计](../tuner/msagent_setup_design.md)。它不启动调优。原有运行命令包括：`/msagent-tuner`（起 run）、`/msagent-resume`（续跑已有 run）与
`/msagent-watch`（挂看已有 run）；收起与重开窗口用引擎自己的关闭与底栏上方那行的 `show tuner`，不需要命令。

> 插件根＝工程根：`src/` 就在插件目录下，工程本体随时可以直接用 `python src/run.py tuner run ...`
> 起 run（与插件完全同一套代码）。会话在别的 checkout 里启动时，那棵树（向上找到 `src/run.py`）
> 优先于插件自带的那份；没找到就回落插件自身（§6）。

### 0.1 最小可跑清单（照着打勾，缺一项就跑不通）

| # | 要有 | 在哪配 | 缺了会怎样 |
|---|---|---|---|
| 1 | Ascend NPU 机器（2 卡起）+ 可访问 NPU 的容器 | §1 §2 | 预检 PF-3 拦下 |
| 2 | 容器内 `CANN` 环境变量已 source、`torch_npu` 可 import | §2 | vllm 起不来 / `torch_npu` 探测失败 |
| 3 | 模型权重目录（容器内可读） | §1.2 | PF-2 拦下 |
| 4 | 容器内 `node` + `claude` CLI（run 运行时也要用） | §3 | agent 起不来（`TUNER_CLAUDE_EXE` 可救） |
| 5 | 插件目录 | §4 | 没有命令可用 |
| 6 | cli_runtime / 控制面 venv（`tuner`/`domain_agents`/`claude_agent_sdk`/`deploy-eval-v2`） | §5.1 | agent 进程 `ImportError` / CLI 不可用 |
| 7 | aisbench_env（`ais_bench` + `vllm` + `torch_npu`） | §5.2 | PF-7 拦下 |
| 8 | run 的 PATH 里同时有 `<cli_runtime>/bin`（`msprof-mcp`/`deploy-eval-v2`）、`<aisbench_env>/bin`（`ais_bench`）、`vllm`/`npu-smi`、`claude`/`node` | §5.3 | 压测跑不了 / kernel agent 的 MCP 服务起不来 |
| 8b | **启动 claude 的那个 shell 已经 source 过环境脚本**（PATH + `CLAUDE_MODEL`） | §5.4 | kernel agent 报 `FileNotFoundError: 'msprof-mcp'`；agent 悄悄退到 `sonnet` |
| 8c | **要跑 hyperparam 域**：OptiX 工具链（msmodeling **26.3.0**）+ `MSMODELING_ROOT`/`OPTIX_PYTHON`/`OPTIX_DEPLOY_PATH` | §5.5 | hyperparam 域两次 spawn 秒崩（`Missing environment variable: MSMODELING_ROOT`），该域交白卷，其它域不受影响 |
| 9 | `settings.json`（`env` + `pluginConfigs`） | §6 | pane 不加载 / 起 run 缺参数 |
| 10 | `e2e_config.yaml`（`model_path` 必填，其余有缺省） | §7 | PF-1 解析失败 |
| 11 | GPQA-Diamond 全量 CSV（198 题） | §8 | PF-8 拦下 |
| 12 | 模型连接凭证（登录态或 `ANTHROPIC_*`） | §3 §6 | agent 没有可用的"脑子"，run 空转或直接报鉴权错 |

下面的章节按这个顺序展开，每节末尾的 ✅ 就是上表某一项在位。

---

## 1. 先盘点：这台机器能不能跑

### 1.1 硬件与运行时

```sh
# 有 NPU 吗？几卡？
npu-smi info            # 期望：列出 NPU 卡与 HBM-Usage
# 有 docker 吗？
docker version --format '{{.Server.Version}}'
# 有 vllm-ascend 镜像吗？（没有就找同事要镜像 tar / 镜像仓库地址）
docker images | grep -i vllm-ascend
```

tuner 的预检门 PF-3 会硬性要求 `vllm`、`npu-smi` 在 PATH，且存在能 `import torch_npu`
的解释器（`PF-2` 要权重路径存在、`PF-5` 要端口可用，见 §9.2 的完整门表）。
**Mac / 无 NPU 的开发机装得再全也跑不了真 run**，只能 `--replay` 走夹具（附录 D）。

### 1.2 必须提前准备好的东西

| 东西 | 说明 | 例 |
|---|---|---|
| 模型权重 | 一个本地目录，**容器内可读**（safetensors 完整权重，不是 GGUF/量化包）；体积随模型 | `/models/Qwen3-0.6B` |
| GPQA-Diamond 数据集 | 完整的 198 道题，用于精度基线；CSV 须在评测容器内可读 | `/workspace/datasets/gpqa/gpqa_diamond.csv` |
| LLM 凭证 | Agent SDK 要调模型来当 agent 的脑子：`claude` 登录态，或 `ANTHROPIC_API_KEY`，或中转网关 | — |
| 磁盘 | 镜像 + 模型 + profiling 产物 + AISBench 输出 | ≥ 100 GB 余量稳妥 |
| 基础工具（容器内） | `git`（预检要读 repo HEAD）、`node`+`npm`（装 claude，且 run 时要能调到 claude）、`uv`（装控制面）、`curl`/`rsync`；**`ssh`**（只有 hyperparam/optix 域的多节点试验要它） | 见下方安装命令 |

**模型权重怎么来**（没有现成的话，容器内联网下载；也可在本机下好再拷）：

```sh
pip install -U modelscope
modelscope download --model Qwen/Qwen3-0.6B --local_dir /models/Qwen3-0.6B
ls /models/Qwen3-0.6B    # 期望有 config.json / *.safetensors / tokenizer*

# 或者用 git（装了 git-lfs 的话）
# git lfs clone https://www.modelscope.cn/Qwen/Qwen3-0.6B.git /models/Qwen3-0.6B
```

> 权重版本要和镜像里的 vllm-ascend 支持面对得上。拿不准就用同事在同机型上跑通过的模型
> ——先用小模型（0.6B/1.7B）把链路跑通，再换大模型。

**基础工具（容器内缺什么装什么）**：

```sh
command -v git node npm curl rsync || true
# Debian/Ubuntu 基础件
apt-get update && apt-get install -y git curl rsync
```

### 1.3 现在就定下四个参数（后面到处用）

| 参数 | 怎么选 | 本文示例 |
|---|---|---|
| 工作目录（挂进容器 `/workspace`） | 你自己独占的一个宿主目录 | `/root/pjx` |
| NPU 卡号 | `npu-smi info` 挑**空闲**的两张；共享机器上别抢别人的 | `"6,7"` |
| 服务端口 | 每台机器同一时刻只允许被一个 run 占；用前先确认没被占（`ss -ltnp \| grep <port>`），示例取 8008 | `8008` |
| 模型短名 | 和 `served_model_name` 一致 | `Qwen3-0.6B` |

> ⚠️ **同一台机器上跑两个 run（哪怕两个会话各起一个）必须换开**端口和卡号，
> 否则会撞在端口守卫上；即使错开了，两个 run 也会抢 host 侧 CPU/带宽，导致 perf 读数互相污染
> ——**要对比数字就串行跑**。

---

## 2. 起 vllm-ascend 容器

**为什么要容器**：宿主 CANN 常与 vllm-ascend 需要的版本不一致，直接装宿主会污染别人的环境。
官方 vllm-ascend 镜像里已经装好一致的 CANN、`torch_npu`、`vllm`、`vllm-ascend`、`triton-ascend`，
缺的只有 claude CLI 和两套 Python 环境（本指南要装的东西）。

**共享机器上不要拉新镜像、不要动别人的容器**：先 `docker images` 找现成的，先 `docker ps` 看已有容器。

```sh
mkdir -p /root/pjx/conf /root/pjx/envs /root/pjx/work

docker run -d --name <你的容器名> \
  --privileged --net=host \
  -v /root/pjx:/workspace \
  -v /models:/models:ro \
  <vllm-ascend 镜像名:tag> \
  sleep infinity

docker exec -it <你的容器名> bash
```

（`--net=host` 是为了 vllm 服务端口在宿主上直接可达；`--privileged` 是为了容器能访问 NPU 设备。）

✅ **验证（容器内，全部要绿才继续）**

```sh
npu-smi info | head -20                    # ① 能看到卡
vllm --version                             # ② vllm 在 PATH
python3 -c "import torch_npu, torch; print(torch.npu.device_count())"   # ③ ≥ 2
ls /models/<你的模型目录>                   # ④ 权重可见
df -h /workspace /tmp | tail -2            # ⑤ /workspace、/tmp 都有数十 GB 余量
env | grep -i -E "ASCEND|LD_LIBRARY_PATH" | head      # ⑥ 有 CANN 相关环境变量
```

- ①–④ 任一不过：镜像/挂载不对，**别继续**。
- ⑤ vllm 与 aisbench 都要在 `TMPDIR` 下建 unix socket（路径硬上限 107 字节），所以**工程树别放太深**：
  插件把 run 的 `TMPDIR` 设为 `<repo>/artifacts/local-temp`，这个路径加上一个 36 字符的 uuid 就是 socket 全路径。
- ⑥ **最容易漏的一条**：CANN 的环境变量（`ASCEND_HOME_PATH`/`LD_LIBRARY_PATH` 等）通常在
  容器 `~/.bashrc` 或镜像 ENV 里设好。`docker exec -it <容器> bash` 进去的**交互 shell** 一般已带上，
  但 claude 会话正是从这个 shell 起的——若第 6 条是空的，先补：

  ```sh
  source /usr/local/Ascend/ascend-toolkit/set_env.sh     # 路径按镜像实际位置
  echo 'source /usr/local/Ascend/ascend-toolkit/set_env.sh' >> ~/.bashrc
  ```

  宿主机直装形态同理（要有 `set_env.sh` 的生效环境），否则后面 vllm 起服务会因找不到驱动库失败。

> 镜像的系统 Python 一律**不要动**：尤其**不要**往里装或升级 `numpy`（`triton-ascend` 对此敏感）。
> 本指南所有依赖都装在独立 venv 里。

---

## 3. 容器内装 Claude Code

```sh
node --version || echo no-node
```

没有 node 就先装（任选其一）：

```sh
# 方式一：nvm（不需要 root 权限的场合最省事）
curl -o- https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.1/install.sh | bash
source ~/.bashrc && nvm install 20 && nvm use 20

# 方式二：apt（容器内是 Debian/Ubuntu 时）
apt-get update && apt-get install -y nodejs npm
```

装 Claude Code（国内网络慢就加镜像源）：

```sh
npm install -g @anthropic-ai/claude-code --registry=https://registry.npmmirror.com
claude --version        # 期望 ≥ 2.1.322
```

**四个必须记住的点**：

1. **启动时必须带 `CLAUDE_CODE_ENABLE_FUNCTION_HOOKS=1`**。pane 走的是 Claude Code 的
   function hooks（早期访问接口，默认关）。不带它，命令、agent、run 全都照常，只是 **pane 不会加载**。
   可以每次手写，也可以写进 `settings.json` 的 `env`（§6 推荐后者，一次配好）。
2. 凭证二选一：
   - **订阅登录（容器里没有浏览器）**：用 `claude setup-token` 生成长期 token——它给一个 URL，
     在本机浏览器打开授权，把得到的 token 粘回容器，之后 claude 与会话都复用它；
   - **API key / 中转网关**：写进 `settings.json` 的 `env`（§6）；国内直连 `api.anthropic.com`
     通常不可达，请用中转网关的 `ANTHROPIC_BASE_URL` + `ANTHROPIC_AUTH_TOKEN`。
3. **`node` 和 `claude` 必须留在 run 继承的 PATH 上**（不只是为了装插件）。run 里的 agent 是
   通过 Claude Agent SDK 再拉起 claude CLI 的：如果 node 只在 nvm 的 shell 里、或者 claude 装在
   某个不在 PATH 的目录，agent 进程会起不来。用 nvm 装的话，**要么在启动 claude 的 shell 里把
   nvm 的 bin 目录前置到 PATH（§5.3），要么机器上设 `TUNER_CLAUDE_EXE=<claude 绝对路径>` 钉死**。
4. **每次启动 claude 之前先 source 环境脚本**（§5.4）。这一条做不到，kernel agent 会因为找不到
   `msprof-mcp` 在 round 1 就退出，而且 agent 会悄悄退到 `sonnet` 模型——报错看不出是环境问题。

✅ **验证**

```sh
claude --version
CLAUDE_CODE_ENABLE_FUNCTION_HOOKS=1 claude -p "say ok"     # 能出一句回复 = 凭证通
claude plugin --help | head -5                             # plugin 子命令可用
```

---

## 4. 把插件放进容器

插件目录可以整体拷（含冻结副本，同事不需要 msagent 仓）。两种传输方式：

```sh
# 从你的开发机传到宿主（在宿主执行）
rsync -a --delete --exclude='runs/' --exclude='artifacts/' \
  /path/to/msagent-tuner/  root@<npuhost>:/root/pjx/msagent/plugins/claude/msagent-tuner/

# 或者从宿主 docker cp 进容器（容器没挂 /root/pjx 时）
docker cp /root/pjx/msagent/plugins/claude/msagent-tuner <容器名>:/workspace/msagent/plugins/claude/msagent-tuner
```

`--exclude='runs/' --exclude='artifacts/'` 是**必须**的：前者是 run 产物、后者是历史产物，拷过去既没用又可能与目标机已有 run 撞名。

✅ **验证（容器内）**

```sh
ls /workspace/msagent/plugins/claude/msagent-tuner
# 期望看到：.claude-plugin/ bridge/ conf/ docs/ hooks/ src/ tests/ README.md pyproject.toml version.info
cat /workspace/msagent/plugins/claude/msagent-tuner/version.info   # 记录 commit，便于排障对照
```

**怎么"装上"**：本插件用 `--plugin-dir` 按会话加载（这是官方给本地目录的方式，可重复给多个）：

```sh
source /workspace/env.sh          # 必须（PATH + CLAUDE_MODEL，见 §5.4）
cd /workspace/msagent
CLAUDE_CODE_ENABLE_FUNCTION_HOOKS=1 claude --plugin-dir plugins/claude/msagent-tuner
```

建议把它固化成 alias，免得每次手打（写进 `~/.bashrc`）：

```sh
alias tuner='cd /workspace/msagent && CLAUDE_CODE_ENABLE_FUNCTION_HOOKS=1 \
  claude --plugin-dir plugins/claude/msagent-tuner'
```

> ⚠️ **不要用 `claude plugin install <本地目录>`**：`install` 只从**已声明的 marketplace** 装
> （形如 `plugin@marketplace`），本地目录喂不进去会报"找不到插件"。要长期安装得先有 marketplace
> 清单（`.claude-plugin/marketplace.json`），本插件目录**没有**、仓库也还没发布到 marketplace——
> 所以标准做法就是上面的 `--plugin-dir`。想改成全局安装，让维护者补一份 marketplace 清单后再说。

✅ **验证（会话内）**

```
敲一个 /   → 命令列表里能看到 /msagent-tuner（能补全出这一条 = 插件与 hooks 都挂上了）
```

命令行侧也能核（不需要开会话）：

```sh
claude plugin validate /workspace/msagent/plugins/claude/msagent-tuner --strict
claude plugin test     /workspace/msagent/plugins/claude/msagent-tuner    # 可选，跑插件自测
```

> **只用 `/msagent-tuner`**。插件里还有别的命令，但没逐一验证过，本文档不教；先别依赖。

---

## 5. Python 环境（两个入口，各有各的位置）

AISBench 只保留**两个环境入口**，e2e config 里的 `envs` 就写这两个：

| # | 入口 | 干什么 | 装/指在哪 |
|---|---|---|---|
| 1 | **cli_runtime** | 跑 run 编排器 + 每个 agent（`claude-agent-sdk`、`mcp`、`msprof-mcp`…）与 `deploy-eval-v2` | 建在 `/workspace/envs/msagent`（§5.1）→ 填进插件设置 **`python`**，并写入 e2e config 的 `envs.cli_runtime.python` |
| 2 | **aisbench_env** | **部署与评测共用**：vllm / PD proxy / AISBench 性能与 GPQA 客户端 | 业务镜像预置在 `/opt/aisbench-env`（§5.2）→ 写入 `envs.aisbench_env.python` |

另外两条与"environment"直接相关的硬要求：

- **PATH**：`<cli_runtime>/bin`（提供 `msprof-mcp`、`deploy-eval-v2`）与
  `<aisbench_env>/bin`（提供 `ais_bench`）都要在 run 的 PATH 上（§5.3）；
- **启动 shell 必须 source 环境脚本**（PATH + `CLAUDE_MODEL`），否则 kernel agent 找不到
  `msprof-mcp`、模型退到 `sonnet`（§5.4）。

`aisbench_env` 以 `--system-site-packages` 继承镜像的 vllm / torch_npu / CANN；
**部署和评测都走它，不再单独使用镜像系统 Python**。两个环境都**不升级**镜像的
`numpy`（`triton-ascend` 对此敏感）。

### 5.1 控制面 venv

repo 指插件内的冻结副本（没有自己的 checkout 时就是它）：

```sh
export REPO=/workspace/msagent/plugins/claude/msagent-tuner
export CPY=/workspace/envs/msagent

# 首选 uv（按 uv.lock 精确锁面）
UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple \
UV_PROJECT_ENVIRONMENT=$CPY \
  uv sync --project $REPO
```

- 没装 uv：`pip install uv`（或 `curl -LsSf https://astral.sh/uv/install.sh | sh`）。
- 系统 Python < 3.11：设 `UV_PYTHON_INSTALL_MIRROR=https://ghproxy.net/https://github.com/indygreg/python-build-standalone/releases/download`，
  或先用容器里自带的 python3.11/3.12 建 venv 再 `uv pip install`。
- 镜像缺个别包（华为系 `msprof-*` 偶尔同步慢）：加 `--index https://pypi.org/simple` 回退官方源再跑一次。
- **不想引 uv** 的等价做法：

```sh
python3 -m venv $CPY
$CPY/bin/pip install -U pip
$CPY/bin/pip install -e $REPO -i https://pypi.tuna.tsinghua.edu.cn/simple
```

控制面同时是 AISBench 的 `cli_runtime`，`deploy-eval-v2` 随 msagent 安装：

```sh
$CPY/bin/python -m pip install -e $REPO/src/domain_agents/aisbench/ascend_llm_cli
```

> 用 `.devcontainer/post-create.sh` 建环境时这一步已自动完成（`install_aisbench_cli`）。

✅ **验证**

```sh
$CPY/bin/python -c "import tuner, domain_agents, claude_agent_sdk, jsonschema, deploy_eval_v2; print('deps ok')"
head -1 "$(command -v deploy-eval-v2)"              # 必须指向 $CPY/bin/python
$CPY/bin/python $REPO/src/run.py tuner code-id      # 打印代码身份与覆盖面（零副作用）
```

`code-id` 能跑起来说明 CLI 入口活；它打印的 id 用来核对「跑的是哪份代码」（和 `version.info` 对照）。

### 5.2 aisbench_env（部署 + 评测）

`ais-bench-benchmark` **不在** repo 的 `pyproject`/`uv.lock` 里；新模型要求它与
vllm/torch_npu 在同一环境里，因此：

- **用业务镜像（推荐）**：镜像构建时已建好 `/opt/aisbench-env`
  （`--system-site-packages` 继承镜像推理栈），容器拉起即就绪，无需手工安装。
- **不用业务镜像时**，按同样方法手工建：

```sh
export ABY=/workspace/envs/aisbench
python3 -m venv --system-site-packages $ABY
$ABY/bin/pip install -U pip
export PIP_CONSTRAINT=/etc/pip/ascend-constraints.txt   # 锁住 torch/torch_npu/vllm
$ABY/bin/pip install -e /opt/benchmark                  # AISBench 源码
$ABY/bin/pip install -r /opt/benchmark/requirements/api.txt
$ABY/bin/pip install -r /opt/benchmark/requirements/extra.txt
$ABY/bin/pip install "pyarrow<21"
```

✅ **验证**

```sh
$ABY/bin/python -c "import vllm, torch_npu, ais_bench, mmengine, transformers, jsonschema; print('aisbench_env ok')"
head -1 $ABY/bin/ais_bench       # 必须指向 $ABY/bin/python
$ABY/bin/python -c "import deploy_eval_v2" 2>/dev/null && echo BAD || echo "aisbench_env 不应有 deploy-eval-v2"
```

> **为什么不钉 `numpy<2` 而钉 `pyarrow<21`**：AISBench 自己钉 `numpy<2`（1.26.4），
> 但它的 requirements 允许 pyarrow 25.x（要求 numpy≥2）；装完补 `pyarrow<21` 即回到
> 实测可用组合（numpy 1.26.4 + pyarrow 20.0.0）。

### 5.3 把 PATH 接上（不做这一步压测与 kernel agent 都会挂）

run 进程继承的 PATH 上必须有**四样**，缺一样就在对应阶段炸：

| 必备 | 谁要它 | 不在 PATH 时的症状 |
|---|---|---|
| `vllm`、`npu-smi` | 预检 PF-3 | PREFLIGHT 直接拦下 |
| `ais_bench` | pressure 负载调的是**裸命令**（不走 e2e config 的 `envs.aisbench_env`） | PROFILE/pressure 阶段找不到命令 |
| **`msprof-mcp`** | kernel agent 的 MCP 服务（角色配置里就写 `command: msprof-mcp`，**按 PATH 查找**） | kernel agent 绑定/启动即失败（MCP 连接抛异常），pane 里看到 agent 起不来或立刻中断 |
| `node`（及 `claude`） | Agent SDK 在 run 里再拉起 claude CLI | agent 进程起不来（可用 `TUNER_CLAUDE_EXE` 兜底） |

`vllm`/`npu-smi` 容器里本来就在；`msprof-mcp` 与 `deploy-eval-v2` 由 §5.1 装进
**cli_runtime 的 bin**；`ais_bench` 在 §5.2 的 aisbench_env 里。所以做法是
**把两个入口的 bin 都前置到 PATH**——在**启动 claude 的那个 shell 里**（插件不替你改 PATH，
与手敲 `python src/run.py tuner run` 完全一致）：

```sh
export PATH=/workspace/envs/msagent/bin:/opt/aisbench-env/bin:$PATH
```

（用 nvm 装的 node 也一并加：`$NVM_DIR/versions/node/vX/bin`。）

✅ **验证**（模拟 run 将继承的 PATH——先把两段接上再查）

```sh
export PATH=/workspace/envs/msagent/bin:/opt/aisbench-env/bin:$PATH
for t in vllm npu-smi ais_bench msprof-mcp claude node; do
  command -v $t >/dev/null && echo "$t ok" || echo "$t MISSING"; done
```

六个 `ok` 才算过。`msprof-mcp` 缺 → 回 §5.1 重装控制面 venv；`claude`/`node` 缺 → §3。

### 5.4 启动会话前**必须** source 环境脚本（最容易漏、后果最隐蔽的一步）

run 继承的是**你启动 `claude` 那个 shell** 的环境。少 source 一次，会同时丢两样东西，
而且两边报错都长得不像"环境没配"：

| 丢的东西 | 谁要它 | 症状（真机实测） |
|---|---|---|
| PATH 上的 `<控制面venv>/bin` | kernel agent 的 MCP 服务 `msprof-mcp`（**裸命令**，按 PATH 查） | kernel agent 一 spawn 就死：`<run>/…/kernel/c0-r1/kernel_exit.json` 里 `"reason": "sdk_error"`、`SDKInvocationError: … FileNotFoundError: [Errno 2] No such file or directory: 'msprof-mcp'`；pane 里两次 spawn 都失败、round 1 就 `exited`，且**没有 agent 时间流** |
| `CLAUDE_MODEL`（以及 `ANTHROPIC_*`） | agent 的"脑子"用哪个模型 | 模型的解析顺序是 `角色 yaml 的 model → backend.model → $CLAUDE_MODEL → "sonnet"`；丢了 `CLAUDE_MODEL` 就退回字面量 **`sonnet`**：网关不认就报错，认了也**不是你要的模型**（那一轮的结论不可比） |

**做法：把环境写成一个脚本，每次开新 shell 都自动带上。** 建 `/workspace/env.sh`：

```sh
# /workspace/env.sh —— tuner 会话的环境（每次开 claude 之前生效）
export PATH=/workspace/envs/msagent/bin:/opt/aisbench-env/bin:$PATH

# agent 用哪个模型（必填！不填会退到字面量 "sonnet"）
export CLAUDE_MODEL=<你的网关/平台上的模型名>          # 例：DeepSeek-V4.1-Flash-1017

# 走中转网关时还要（用订阅登录态的话这两行留空/删掉）
export ANTHROPIC_BASE_URL=https://<你的网关>
export ANTHROPIC_AUTH_TOKEN=<网关 token>
```

然后**让它每次都自动生效**（推荐，比"记得 source"可靠）：

```sh
echo 'source /workspace/env.sh' >> ~/.bashrc
exec bash          # 让当前 shell 立刻带上（或退出重进容器）
```

> **机器上已经有现成脚本的，直接用，不要重造**：机器上可能已经有一份 `/workspace/tuner_env.sh`
> （有的机器叫 `tuner-env.sh`），内容就是上面这两类变量
> （`PATH=…/msagent/bin:…/aisbench_env/bin` + `CLAUDE_MODEL`/`ANTHROPIC_*`）。
> 先看一眼再决定是新写一份还是复用：
>
> ```sh
> cat /workspace/tuner_env.sh 2>/dev/null || cat /workspace/tuner-env.sh 2>/dev/null
> ```

不想改 `~/.bashrc` 的话，至少每次开会话前手动：

```sh
source /workspace/env.sh && claude --plugin-dir /workspace/msagent/plugins/claude/msagent-tuner
```

✅ **验证（在你**即将启动 claude** 的那个 shell 里做，顺序不能反）**

```sh
which msprof-mcp          # 期望 /workspace/envs/msagent/bin/msprof-mcp
echo "$CLAUDE_MODEL"      # 期望你的模型名，不能是空、不能是 sonnet
command -v claude node    # 都在
```

三条都对了再敲 `claude`。**验证在 A 终端、claude 起在 B 终端＝等于没做**——
它们不是同一个进程环境。

> **PATH 由 shell 决定，插件不管**：run 的 PATH 就是启动 claude 的那个 shell 的 PATH（与手敲
> `python src/run.py tuner run` 一致）。`msprof-mcp`/`ais_bench` 靠它找，`CLAUDE_MODEL`/`ANTHROPIC_*`
> 这类模型变量也靠它（或写进 `settings.json` 的 `env` 块，§6）。两边都配最稳。

### 5.5 要跑 hyperparam 域才需要：OptiX 工具链（msmodeling）

hyperparam 域（超参寻优）的实测能力**不在插件里**，在外部的 **msmodeling / OptiX** 工具链里：
插件只负责 spawn `domain_agents.optix.entry`、消费它交的卷。没装它，这个域会在**进程启动阶段秒崩**，
其它域照常跑完：

```
# <run>/domains/hyperparam/c0-r1/spawn.stderr.log
ValueError: Missing environment variable: MSMODELING_ROOT

# <run>/state/domain-r4.json
{"slot": "hyperparam", "spawn_attempts": 2, "round_outcome": "failed", "result_status": null}
```

pane 里的表现：读数板没有 hyperparam 行、`domains/hyperparam/` 下没有 `result.json`、两次 spawn 全失败。
**不跑这个域可以整节跳过**，不影响其它相位。

#### 5.5.1 装 msmodeling（**固定 26.3.0，不要用 master**）

```sh
pip3 install uv
git clone --branch 26.3.0 https://gitcode.com/Ascend/msmodeling.git /workspace/envs/msmodeling
cd /workspace/envs/msmodeling
UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple \
  uv sync --python /usr/local/python3.12.13/bin/python3   # --python 指向容器自带的 3.10+ 解释器，避免 uv 去下托管 Python
.venv/bin/msmodeling optix --help                          # 有输出＝装好了（venv 约 1.2G）
```

**为什么钉 26.3.0**：插件里的 `prepare.py` 会给 `config_preflight.py` 传 `--ttft-slo`，而 master
（2026-11-21 之后）已经删掉这个参数，直接报 `unrecognized arguments: --ttft-slo`；`26.2.0` / `26.3.0`
两分支还保留。**这个目录以后不要 `git pull`、不要切分支**，否则 hyperparam 会重新崩掉。

#### 5.5.2 部署根 `OPTIX_DEPLOY_PATH`

OptiX 用系统里的 vLLM + 一个 `ais_bench` 命令（直接用 §5.2 装的那个，版本与冻结 spec 天然一致）。
插件里的 `prepare.py` 把 `OPTIX_DEPLOY_PATH` 做成**必填**，并把它的 `bin/` 前置进子进程 PATH：

```sh
mkdir -p /workspace/optix-deploy/bin
ln -sfn /opt/aisbench-env/bin/ais_bench /workspace/optix-deploy/bin/ais_bench
```

vLLM 不用链接，走系统 PATH——`which vllm` 应落在 `/usr/local/python3.12.13/bin/vllm` 这类系统路径，
**不是** msmodeling venv 里的。

#### 5.5.3 环境变量（写进 §5.4 的环境脚本）

```sh
# ---- OptiX（hyperparam 域）----
export MSMODELING_ROOT=/workspace/envs/msmodeling
export OPTIX_PYTHON=/workspace/envs/msmodeling/.venv/bin/python
export OPTIX_DEPLOY_PATH=/workspace/optix-deploy
# 延迟上限（单位：秒，不是毫秒）——这是"调试假设"，会写进 agent 的交付声明；
# 按你机器的基线 TTFT/TPOT 放宽留余量，下面是 Qwen3-0.6B（TTFT≈1.54s / TPOT≈10.5ms）的取值
export TUNER_OPTIX_TTFT_SLO=2.5
export TUNER_OPTIX_TPOT_SLO=0.015
export TUNER_OPTIX_MAX_ROUNDS=2
```

和 §5.4 同样的纪律：**启动 claude 的那个 shell 必须 source 过**，否则 hyperparam 回到上面的秒崩。
`TUNER_DOMAIN_E2E_TIMEOUT_S` 不用手设——编排会把租约自停预算注入域进程。

#### 5.5.4 对齐 AISBench 包内的「共享真源」（按负载，一次）

OptiX 预检有一道 benchmark_spec 门禁：**ais_bench 包内**的 `synthetic_config.py` 必须等于冻结负载。
第一次预检不拦（此时还没有 context），`collect_context.py` 登记冻结负载后，第二次预检拦截：

```
ERROR: 输入长度不匹配：synthetic_config StringConfig.Input=(1, 200)，benchmark_spec.input_len_avg=128
ERROR: 输出长度不匹配：synthetic_config StringConfig.Output=(1, 100)，benchmark_spec.output_len_avg=128
ERROR: 请求数不匹配：synthetic_config RequestCount=10，benchmark_spec.num_requests=240
```

出厂默认是 200/100/10，改成你 `e2e_config.yaml` 的 `input_len`/`output_len` 和冻结的请求数
（请求数取自 spec 的 `formal_requests`，上例这轮是 240）：

```sh
P=$(/opt/aisbench-env/bin/python -c 'import ais_bench,os;print(os.path.dirname(ais_bench.__file__))')
cp -a "$P/datasets/synthetic/synthetic_config.py" "$P/datasets/synthetic/synthetic_config.py.bak"
$EDITOR "$P/datasets/synthetic/synthetic_config.py"
#   "RequestCount": 240
#   "Input"   → "Method": "uniform", "Params": {"MinValue": 128, "MaxValue": 128}
#   "Output"  → "Method": "uniform", "Params": {"MinValue": 128, "MaxValue": 128}
```

三条规矩：
- 按**负载**改，不是按机器改——以后 e2e 的 `input_len`/`output_len`/请求数变了，这里同步改；
- 重装/升级 aisbench 会把文件还原成出厂默认，需要重做；
- 跑 perf 时编排自己带 config-dir 覆盖，不看这个默认值，所以改它**不影响别的插件/历史 run 的结论**。

#### 5.5.5 验证（三级，秒级，都不占卡）

```sh
source /workspace/env.sh          # 或你机器上的 /workspace/tuner_env.sh

# ① 工具链能不能起
/workspace/envs/msmodeling/.venv/bin/msmodeling optix --help | head -3

# ② 部署栈（官方校验：vllm 走系统、ais_bench 走 optix-deploy）
cd /workspace/envs/msmodeling && .venv/bin/python -c "
from optix.deploy_env import resolve_deploy_context, validate_deploy_stack
ctx, env = resolve_deploy_context()
validate_deploy_stack(engine='vllm', benchmark='ais_bench', env=env, ctx=ctx)
print('deploy stack OK')"

# ③ 原始崩溃点（配置加载）：不再抛 Missing environment variable
cd <插件>/msagent/src && /workspace/envs/msagent/bin/python -c "
from domain_agents.common.agent_sdk.sdk import AgentConfig
role = AgentConfig.load('domain_agents/optix/agent-sdk.yaml').resolve_role('optix')
print('role OK', role.get('skills'))"
```

> 想更彻底：拿上一轮真实 brief **干跑 `prepare`**（会真实执行 msmodeling 的三个脚本，但**不起服务、不占卡**）。
> 复制 `<run>/domains/hyperparam/c0-r1/` 到临时目录，把 brief 里的 `process.workspace_dir` 改成临时目录，然后：
>
> ```sh
> TUNER_DOMAIN_E2E_TIMEOUT_S=14220 PYTHONPATH=<插件>/msagent/src \
>   /workspace/envs/msagent/bin/python -m domain_agents.optix.prepare --brief <临时>/handoff_brief.json
> ```
>
> 退出码 0、打印出 `run_id` / `max_rounds` / `per_round_time_limit_minutes`，即证明插件代码与工具链
> 接口、冻结 spec、AISBench 负载三者全对得上。

✅ 三级都过才算"装好"；第一次真 run 时盯一眼 pane 里 hyperparam 的日志（重点看 prepare 之后是否真的起了服务）。

---

## 6. 写 `settings.json`（环境变量 + 插件配置）

文件：容器内 `~/.claude/settings.json`（不存在就新建）。这份是**权威配置**，等价于 `/config` 面板里点点点。

```json
{
  "env": {
    "CLAUDE_CODE_ENABLE_FUNCTION_HOOKS": "1",
    "CLAUDE_MODEL": "<你的模型名，如 DeepSeek-V4.1-Flash-1017>",
    "ANTHROPIC_BASE_URL": "https://<你的中转网关或删掉这行>",
    "ANTHROPIC_AUTH_TOKEN": "<网关 token 或删掉这行>"
  },
  "pluginConfigs": {
    "msagent-tuner@inline": {
      "python": "/workspace/envs/msagent/bin/python",
      "config": "/workspace/conf/e2e_config_tuner2.yaml"
    }
  }
}
```

> `env` 块是**兜底**：它和 §5.4 的 `env.sh` 双保险（PATH 与模型变量都在那两处管，插件设置不管 PATH）。

**键名的 `@inline` 是什么意思**：`<插件名>@<来源>`。用 `--plugin-dir` 加载时来源是 `inline`；
通过 marketplace 安装时是 marketplace 名（如 `msagent-tuner@msagent`）。拿不准时看 `/config`
面板：每行配置后面的灰色小标签就是来源；在面板里改一次、再看 `settings.json` 里多出的键名，最稳。

**两个配置项，逐项说清**（面板里也叫这些名字）：

| 键 | 面板名 | 该填什么 | 填错的后果 |
|---|---|---|---|
| `python` | Python | **控制面 venv** 的解释器（§5.1） | **最要命的一项**：指向系统 Python 时 kernel agent 一启动就 `ImportError`（缺 `claude-agent-sdk` / `mcp`），pane 也会没有任何时间流 |
| `config` | e2e config | §7 那份 yaml 的绝对路径，或相对工程根的路径。**run 的模型名也从这份 yaml 读**（`served_model_name`，或 `model_path` 末段） | 预检找不到文件，run 起不来 |

**`env` 块还可以放这几条**（可选，排障时有用）：

| 变量 | 用途 |
|---|---|
| `CLAUDE_MODEL` | **强烈建议填**。agent 用它当脑子；不填时代码的兜底是字面量 `sonnet`（见 §5.4），你的网关不一定有这个名字 |
| `TUNER_CLAUDE_EXE` | 钉死 claude CLI 的绝对路径。`claude` 不在 run 的 PATH 上（nvm 装法常见）时，agent 进程起不来，填它就能救。放在**启动 shell 的 export** 或本 `env` 块里都行；**写进 repo 的 `.env` 不生效**（插件从 `.env` 只透传 `ANTHROPIC_*` / `CLAUDE_CODE_*`） |
| `CLAUDE_CODE_ENABLE_FUNCTION_HOOKS` | 必须 `"1"`，否则 pane 不加载（见 §3） |

✅ **验证**：重开会话后，敲 `/config`，八项的值都和你写的一致（面板显示的是
**生效值**，不是文件内容）；再确认 `CLAUDE_CODE_ENABLE_FUNCTION_HOOKS` 生效——pane 能弹出来才算真生效。

---

## 7. 准备 e2e config

这是 run 的「服务怎么起、拿什么压」的描述。**唯一必填的键是 `model_path`**，其余都有缺省值；
但缺省值是按通用场景定的，真机上通常要显式给 `npu_devices`／`port`／`envs`／`soc`。
范本（插件自带 `conf/e2e_config.yaml`，仓库里另有
`msagent/src/domain_agents/common/skills/tuner/vllm-model-service/assets/e2e_config.example.yaml`）：

```yaml
# 一份能跑的最小配置（示例：Qwen3-0.6B / 6,7 卡 / 端口 8008）
model_path: /models/Qwen3-0.6B          # 【必填】容器内可见的权重目录
served_model_name: Qwen3-0.6B           # vllm 起的服务名；空 = 从 model_path 派生
vllm_ascend_root: /vllm-workspace/vllm-ascend   # 镜像里 vllm-ascend 源码位置（算子编译/注入用）
npu_devices: "6,7"                      # 空闲卡，逗号分隔；"auto"=自动挑 HBM 占用<8GB 的卡
port: 8008                              # 每台机器同一时刻只允许一个 run 占（缺省 8000）
tensor_parallel_size: 2                 # 必须等于 npu_devices 的卡数
soc: a2                                 # 芯片代际 a2/a3/a5；结果落账要用，别留空

with_profiler_config: false             # true = 起 serve 时带 --profiler-config（要采 serve 侧画像时开）
profiler_output_dir: /workspace/work/model_profiler/e2e_pf

# 两个环境入口：cli_runtime 复用 msagent；aisbench_env 部署与评测共用。
envs:
  cli_runtime:
    python: /workspace/envs/msagent/bin/python     # §5.1
  aisbench_env:
    python: /opt/aisbench-env/bin/python           # §5.2（手工建时可用 /workspace/envs/aisbench/bin/python）
    # environment:                                 # 可选；作用于 preflight/eval/postflight
    #   PATH: /opt/aisbench-env/bin:/usr/local/bin:/usr/bin:/bin

aisbench:
  work_dir: /workspace/work/aisbench_out               # 需可写、会被反复覆写
  gpqa_dataset_dir: /workspace/datasets/gpqa   # PF-8：目录内须有 gpqa_diamond.csv
  perf:
    num_prompts: 240
    input_len: 128
    output_len: 128
    batch_size: 16
    num_warmups: 16      # 固定跳过第一波并发再计稳态（小模型必需的稳定化）
    request_rate: 0
    seed: 0
    temperature: 0

# Kernel 内部循环口径；外层 run 目标与调用次数独立配置。
kernel:
  goal_throughput_pct: null  # null 沿用 brief 目标；填百分比只覆盖 Kernel 内部目标
  max_rounds: null           # 本次 Kernel 算子任务上限；同一任务多次复测只计一次
  no_gain_rounds: 3          # 连续 N 个算子任务无可靠整网净提升则停止；null 禁用
  no_gain_pct: 2.0           # 净提升须超过 max(此值, 冻结噪声)，才清零无收益计数
  cann_auto_clone: true      # 允许检查版本后获取 CANN 源码；false 禁止自动获取

# D/E/Q 阶段 bench 口径（缺省值如下，改任何一项前后两轮都要一致）
bench:
  num_prompts: 64
  input_len: 128
  output_len: 128
  seed: 0
  max_concurrency: 8
  perf_rounds: 3
  num_warmups: 3

# 整网采集口径（profile-agent 用）
profiling:
  window_seconds: 30         # 采集窗口；推荐 30–120，>300 直接报错
  warmup_rounds: 1
```

**各段归谁用**（改了要知道影响谁）：

| 段/键 | 消费者 | 说明 |
|---|---|---|
| 顶层 `model_path`/`port`/`npu_devices`/`tensor_parallel_size` | 起 serve、预检 PF-2/PF-4/PF-5 | `extra_serve_args` 可透传任意 vllm serve 参数 |
| `tuning` | 意图登记与轮次判定（E2E 循环） | 目标、轮数上限、无进展收口阈值 |
| `bench` | D/E/Q 阶段压测 | 精度与性能口径，前后两轮必须一致 |
| `envs` | 全部阶段的环境解析 | `cli_runtime` 复用 msagent；`aisbench_env` 同时承担部署与评测（§5.2） |
| `aisbench` | AISBench 性能和 GPQA 评测 | `gpqa_dataset_dir` 见 §8；解释器不再在此声明 |
| `profiling` | kernel 内的 profile-agent | 采集窗口与负载形状 |

几个**真机上踩过**的要点：

- `tensor_parallel_size` 必须等于 `npu_devices` 的卡数，否则 vllm 起不来或启动即报错。
- `npu_devices: "auto"` 按「HBM 占用 < 8 GB」判空闲；机器上所有卡都忙时它会选不到卡，
  这时**显式写卡号**。卡号是 runtime 设备号（多 chip 机上和 `npu-smi` 的板卡号不同，拿不准就问同事）。
- `torch_npu_python` 仍可用，但它**不是环境入口**：只是可选的 profiling/torch_npu
  解释器提示，缺省优先取 `envs.aisbench_env.python`；只有需要用另一个解释器解析
  profiling 交付件时才显式给。
- `envs.aisbench_env.python` 要指向**有 vllm/torch_npu 与 ais_bench 的那个环境**
  （业务镜像的 `/opt/aisbench-env`），**不要**填控制面 venv。自己探测：

  ```sh
  for p in /opt/aisbench-env/bin/python /workspace/envs/aisbench/bin/python; do
    [ -x "$p" ] && $p -c "import vllm, torch_npu, ais_bench" 2>/dev/null && echo "OK: $p"
  done
  ```

- `soc` 与机器代次不匹配时，算子编译/画像解析会报错；不确定就问同事要一份同机型能跑的 config 再改。
- **小模型（0.6B 级）的负载要拉长**：单请求太快会让自动稳态检测判不出平台
  （实测 200×out32 时稳态样本在 184/4/3 之间乱跳，三连败触发熔断）。把 `num_prompts` 与
  `output_len` 提上去、`num_warmups` 固定下来。
- PF-8 读取 `aisbench.gpqa_dataset_dir`；请填容器内的数据**目录**。旧的 `golden_dataset` 键和 CLI `--dataset` 都不能替代这一项。

✅ **验证：不用起 run，直接用工程自己的解析器验配置**（最快、最容易定位的检查）

```sh
SKILL=/workspace/msagent/plugins/claude/msagent-tuner/src/domain_agents/common/skills/tuner/vllm-model-service
/workspace/envs/msagent/bin/python $SKILL/scripts/resolve_e2e_config.py \
  --config /workspace/conf/e2e_config_tuner2.yaml | head -40
```

它打印解析后的 resolved JSON（含自动选的卡、缺省值补充、`warnings`）。
这一步检查配置能否解析；GPQA 数据文件的可读性按 §8 单独检查。

```sh
ls -l /models/<模型目录> ; ls -ld /workspace/work/aisbench_out /workspace/work/model_profiler
```

---

## 8. 准备 GPQA-Diamond 数据集

准备 AISBench 原生 GPQA-Diamond 的 `gpqa_diamond.csv`，包含完整的 **198 道题**。把文件挂载或复制到评测容器内可读的目录，例如 `/workspace/datasets/gpqa`，并在 §7 的 YAML 里配置该目录：

```yaml
aisbench:
  gpqa_dataset_dir: /workspace/datasets/gpqa
```

PF-8 只检查配置的目录下是否存在 `gpqa_diamond.csv`；AISBench 开始评测时会验证 CSV 格式和题数。基线记录原生 GPQA 准确率，没有要求达到 100%。

✅ **验证**：在评测容器内，用配置中的实际目录检查文件可读：

```sh
test -r /workspace/datasets/gpqa/gpqa_diamond.csv && echo "GPQA CSV 可读"
```

---

## 9. 冒烟：从自检到第一轮真 run

### 9.1 八项自检（对应预检门与运行期依赖逐条预演）

```sh
REPO=/workspace/msagent/plugins/claude/msagent-tuner
CPY=/workspace/envs/msagent
ABY=/workspace/envs/aisbench
CFG=/workspace/conf/e2e_config_tuner2.yaml

# ① 控制面依赖（PF-1 的前置：解释器里真有 tuner/domain_agents/sdk）
$CPY/bin/python -c "import tuner, domain_agents, claude_agent_sdk; print('deps ok')"
# ② CLI 入口活着
$CPY/bin/python $REPO/src/run.py tuner code-id
# ③ e2e config 能被工程自己解析（PF-1/PF-2/PF-4；顺带验卡与路径）
$CPY/bin/python $REPO/src/domain_agents/common/skills/tuner/vllm-model-service/scripts/resolve_e2e_config.py \
  --config $CFG | head -20
# ④ run 将继承的 PATH：四个工具都在（PF-3 + pressure + kernel MCP + agent 后端）
PATH=$CPY/bin:$ABY/bin:$PATH
for t in vllm npu-smi ais_bench msprof-mcp claude node; do
  command -v $t >/dev/null && echo "$t ok" || echo "$t MISSING"; done
# ⑤ torch_npu 解释器（PF-3 的一部分）
<e2e config 里的 envs.aisbench_env.python> -c "import vllm, torch_npu, ais_bench; print('aisbench_env ok')"
# ⑥ GPQA-Diamond 数据集（PF-8）；使用 YAML 中配置的目录
test -r /workspace/datasets/gpqa/gpqa_diamond.csv && echo "GPQA CSV 可读"
# ⑦ 端口空闲（PF-5）
python3 - <<'PY'
import socket
s=socket.socket(); r=s.connect_ex(('127.0.0.1', 8008)); print('port 8008', 'BUSY' if r==0 else 'free')
PY
# ⑧ 插件读取侧冒烟（纯标准库，任意 python3 均可；不需要 NPU）
#    只取前两行看协议：`head` 截断会让退出码非 0，这是正常的
cd /workspace/msagent/plugins/claude/msagent-tuner && python3 -m bridge --replay <run-dir> | head -2

# ⑨ 「我这就去启动 claude」的那个 shell 里，环境到位了吗（§5.4）
which msprof-mcp ; echo "CLAUDE_MODEL=$CLAUDE_MODEL"
```

- ① 不过 → 回 §5.1 重装；② 不过看 stderr（多半依赖缺失或 Python < 3.11）。
- ③ 报错 → 回 §7，输出里的 `warnings` 也要读（冒烟口径照妖镜）。
- ④ 有 MISSING → 回 §5.3（`msprof-mcp` 缺是 kernel agent 起不来的头号原因）。
- ⑤ 不过 → 回 §7 用探测脚本找带 `torch_npu` 的解释器。
- ⑦ 报 BUSY → 换端口（并同步改 §6 的 config 路径指向的那份 yaml）。
- ⑧ 不过 → 插件文件不完整，重新 rsync。
- ⑨ `msprof-mcp` 找不到或 `CLAUDE_MODEL` 为空 → 先 `source /workspace/env.sh`（§5.4），
  **在同一个 shell 里**再启动 claude；在另一个终端验证过不算。

### 9.2 dry-run（只过预检，不真跑）

在会话里：

```
/msagent-tuner --dry-run
```

（不带任何参数也能起：模型名从 `config` 指向的 YAML 读，见 §6 的 `model` 项。`--model` 只在
想让 run 换个名字时才写。）

pane 会依次亮 `INIT ✓  PREFLIGHT ✓` 然后停。**PREFLIGHT 挂在哪个门，就去补哪一项**
（门号与判据是控制面自己的，这里是它的真实含义）：

| 门 | 判据 | 挂在这里说明 |
|---|---|---|
| PF-1 | 配置解析成功、且解析出 serve 命令 | e2e config 不存在/路径错/解析报错 → 用 §7 的 `resolve_e2e_config.py` 直接看 |
| PF-2 | `model_path` 存在 | 权重目录路径错，或容器里看不到该目录 |
| PF-3 | 工具可用（`vllm`、`npu-smi`、`torch_npu`） | 不在 NPU 机/容器里，或 PATH 没接（§5.3）；`torch_npu` 探测失败见 §7 |
| PF-4 | 解析出可用卡 | `npu_devices` 写错，或 `auto` 挑不到空闲卡（§7） |
| PF-5 | 端口可用 | 端口被占（旧 run 的 serve 还活着），或 `port` 配错 |
| PF-7 | AISBench 环境可用 | §5.2 的 aisbench_env 没装好，或 `envs.aisbench_env.python` 指错 |
| PF-8 | GPQA 数据集文件存在 | 未配置 `aisbench.gpqa_dataset_dir`，或该目录下没有 `gpqa_diamond.csv` |
| PF-10 | 软件版本快照在场 | 这是**瞬态**门（版本快照任务跑完就好），不是要你处置的环境问题 |

一次挂多个门时，先解决前面那个：PF-1 不过，后面的门全是连带。

### 9.3 第一轮真 run

```
/msagent-tuner
```

pane 应从 `INIT`、`PREFLIGHT` 进入 `BASELINE`。原始服务启动后先测性能，再测全量 GPQA，基线汇总通过后进入 `KERNEL`；`[Agent] kernel` 行会展示 agent 的活动。

**判断「真的跑通了」五条**：

1. `BASELINE ✓`，读数行出现 `读数 目标：吞吐+X%，基线：<数值> tok/s，当前：`；
2. `KERNEL` 槽里出现 `[Agent] kernel` 并**有工具调用在滚**（`⏺ Bash(...)` + `⎿ ...`）；
3. `~/.claude/projects/` 下有该 run 的转录目录在长（`ls -lt ~/.claude/projects | head`）；
4. `<run>/agent-sdk/invocations/` 下有 invocation 目录，里面有 `events.jsonl`；
5. `<run>/agent-sdk/invocations/<hash>/events.jsonl` 里能看到 `mcp` 相关事件（`msprof-mcp` 连上了）。

不一致时的第一嫌疑：

- 第 2/3 条长时间不动、pane 一行时间流都没有 → **先怀疑 `python` 配置指错**（§6 表里那一项）；
- 第 2 条一起就中断、日志里有 MCP 连接失败 → **`msprof-mcp` 不在 run 的 PATH 上**（§5.3）；
- 第 1 条迟迟未完成 → 查看 pane 当前是服务启动、性能评测还是 GPQA 评测，再核对对应日志和数据（§8、§11）。

**想先快速验证"链路通不通"**（不想等后面几个域）：`--` 之后的参数原样交给 `tuner run`，
可以跳过已接入的域（kernel 不可跳过；**只能写已接入的名字**：`serving`、`hyperparam`——
`quant` 没有接入实现，写它会直接被 CLI 拒绝）：

```
/msagent-tuner -- --skip-domains serving,hyperparam
```

这条能跑到 `KERNEL ✓` 并出 agent 时间流，说明整条链路（服务、压测、agent、MCP、pane）都通了；
再跑一次完整的不带 `--skip-domains` 的，才是真正的调优轮次。

---

## 10. 跑起来之后（日常速查）

| 想做 | 怎么做 |
|---|---|
| 起 run | `/msagent-tuner`（不带参数，或行上写任意 `tuner run` 旗标：`--goal 8`、`--max-rounds 3`、`--skip-domains serving`、`--dataset …`、`--dry-run` …，全部原样透传；插件只代填 `--model`/`--config`/`--run-dir`） |
| 续跑已有 run | `/msagent-resume <run-dir>`（参数即 `tuner resume` 的参数：阻塞态用 `--unblock`，产物被改动用 `--accept-artifact REL`；pane 从当前处跟随） |
| 挂看已有 run | `/msagent-watch <run-dir>` |
| 关 pane（**run 不停**） | 引擎自己的窗口关闭（pane 上的关闭标记 / 引擎的关闭键）；重开按底栏上方那行的 `show tuner` |
| 暂停（下个 tick 生效） | 命令行 `<python> <repo>/src/run.py tuner pause <run-dir>`（pane 底栏暂未提供该按钮） |
| 紧急停（点两次确认） | 底栏 `stop`（等同 `tuner stop <run-dir>`：落账 → 收队域/kernel 进程 → 停服放租约） |
| 看 run 的 stdout/stderr | `less <run>.plugin/stderr.log`（姊妹目录） |
| 不开 pane 看 run 状态 | `<控制面venv>/bin/python <repo>/src/run.py tuner status <run-dir>` |
| 看事件流（CLI） | `… tuner events <run-dir>`（另有 `follow` 持续跟） |
| 看控制面事件 | `tail -f <run>/events/events.jsonl` |
| 看终报 | `cat <run>/final_report.md` |

> 跟一个已在跑 / 已收口的 run：pane 里 `/msagent-watch <run-dir>`（从头读它的历史，attach 到还在跑的 run
> 时只从当前处往后）；只想要文字就用上面的 `tuner status`、`tuner events` 或直接读 run 目录。

⚠️ **退出 claude 会话 = 杀掉它起的 run**（bridge 随会话走，进程组 TERM）。一个 run 要跑两三个小时，
中途要走人**只关 pane，别退会话**。run 被阻塞（`BLOCKED`）时先排除原因，再续跑——pane 里
`/msagent-resume <run-dir> --unblock`，或等价的命令行：

```sh
$CPY/bin/python <REPO>/src/run.py tuner resume <run-dir> --unblock
```

`resume` 会先做残留清理（死任务、过期租约、孤儿服务）；`--unblock` 让 run 回到被阻塞的那个阶段继续
（不是从头开始），同时重置熔断计数。插件里的 `/msagent-resume` 与这条命令一一对应：行上的旗标原样
交给 `tuner resume`，pane 从 run 当前所在的阶段往后跟随。

---

## 11. 排障

### 11.1 症状 → 处置

| 症状 | 根因 | 处置 |
|---|---|---|
| 命令能跑、run 也起了，但 **pane 不出现** | 会话没带 `CLAUDE_CODE_ENABLE_FUNCTION_HOOKS=1` | 带变量重开会话；run 不受影响 |
| `ImportError: cannot import name 'streamablehttp_client'` / `No module named 'claude_agent_sdk'`，kernel agent 立刻失败 | `python` 指到了**系统 Python**（没有控制面依赖） | `python` 改成 `$CPY/bin/python`；重开会话 |
| kernel agent 失败、pane **完全没有时间流** | 同上（agent 进程一起就死，没有转录也没有 trace） | 同上；再核对 `~/.claude/projects` 是否有新目录 |
| 起 run 报 `port <port> already bound` | 上一个 run 的 serve 还活着 | 对旧 run 跑 `tuner stop <旧run>`（它自己停服并放租约），或给新 run 换端口 |
| PREFLIGHT 报卡被占 / vllm 起不来 OOM | 卡上还有别人的进程或 HBM 不够 | `npu-smi info` 看 HBM-Usage 与进程，换空卡 |
| PREFLIGHT 报 `PF-8` | GPQA 目录未配，或容器内没有 CSV | 核对 YAML 的 `aisbench.gpqa_dataset_dir` 和 `gpqa_diamond.csv`（§8） |
| `bench.perf` 三连败熔断（`stable_stage` 判不出平台） | 小模型负载太短 | 调大 `perf.num_prompts`/`output_len`，固定 `num_warmups`（§7） |
| GPQA 基线未通过证据校验 | CSV 不完整、评测未完成或原生结果未验证 | 确认全量 198 题并查看评测报告；准确率低于 100% 本身不会拦住基线 |
| 中途退出会话，run 没了 | run 挂在会话进程树下 | 只关 pane；重起一轮 |
| 两个 run 的 perf 数字对不上/抖动大 | 同机抢 CPU/内存/带宽（host 侧 + AISBench 客户端） | 串行跑；或彻底换开卡与端口再对比 |
| 改了插件 TS/命令但行为没变 | 插件在会话启动时装载 | 重开会话 |
| `uv sync` 卡在某个华为系包 | 镜像源缺版本 | 该包回退官方源 `--index https://pypi.org/simple`，装完再 `uv sync` 收口 |
| `msprof-mcp` 装不上 / 装成源码包要编译 | `msprof-mcp` 的 Linux wheel 要求 glibc：aarch64 ≥ 2.23、x86_64 ≥ 2.34；老镜子上会回落 sdist | 换一个新基础镜像（Ubuntu 22.04+）；或在能装的机器上装好后整体拷 venv |
| kernel agent 一起就中断，日志说 MCP/`msprof-mcp` 起不来 | `msprof-mcp` 不在 run 的 PATH 上（它是**裸命令**，不做解释器改写） | 启动 claude 的 shell 里把 `<控制面venv>/bin` 前置到 PATH（§5.3）**并且**启动前 `source /workspace/env.sh`（§5.4）——两者都做 |
| kernel agent 报 `SDKInvocationError … FileNotFoundError: [Errno 2] No such file or directory: 'msprof-mcp'`，`kernel/c0-r1/kernel_exit.json` 里 `reason: sdk_error`，两次 spawn 都失败、round 1 就 exited | **启动 claude 的 shell 没 source 过环境脚本**（PATH 里没有 `<控制面venv>/bin`） | 退出会话 → `source /workspace/env.sh` → 在同一 shell 里重开 claude；`which msprof-mcp` 有输出才启动 |
| 同一轮里 agent 用的模型变成 `sonnet`（与别的轮次不一致） | `CLAUDE_MODEL` 没设（模型解析顺序：角色 yaml → backend → `$CLAUDE_MODEL` → `sonnet`） | 在 `env.sh` 或 `settings.json` 的 `env` 里设 `CLAUDE_MODEL`（§5.4、§6） |
| agent 进程起不来、报找不到 `claude` / `node` | node 只装在 nvm 的 shell 里，或 claude 不在 PATH | 启动 claude 的 shell 里加 nvm 的 bin，或设 `TUNER_CLAUDE_EXE=<claude 绝对路径>` |
| hyperparam/optix 域的准备阶段报 `CONTROL_SSH_MISSING` | 该域的多节点试验要 `ssh`，容器里没有 | 装 `ssh` 并配好免密；或用 `-- --skip-domains hyperparam` 先跳过这个域 |
| hyperparam 域两次 spawn 全崩、`spawn.stderr.log` 里 `ValueError: Missing environment variable: MSMODELING_ROOT`，`domain-r4.json` 记 `round_outcome: failed`、无 `result.json` | 没装 OptiX 工具链，或启动 shell 没 source 到 `MSMODELING_ROOT`/`OPTIX_*` | 按 §5.5 装 msmodeling 26.3.0 并把变量写进环境脚本；`source` 后重开 claude |
| 预检报 `config_preflight.py: error: unrecognized arguments: --ttft-slo` | msmodeling 用了 master（已删该参数）而不是 26.3.0/26.2.0 | `cd /workspace/envs/msmodeling && git checkout 26.3.0`（或按 §5.5.1 重装），之后不要再 `git pull` |
| 预检报 `输入长度不匹配 / 输出长度不匹配 / 请求数不匹配：synthetic_config …` | ais_bench 包内 `synthetic_config.py` 还是出厂默认（200/100/10），与冻结负载不一致 | 按 §5.5.4 把 `RequestCount` 和 `Input`/`Output` 的 `MinValue/MaxValue` 改成 e2e 负载值 |
| vllm 起服务报找不到 `.so` / 驱动库 | CANN 环境变量没生效（不是从带 `set_env.sh` 的 shell 起的会话） | `source /usr/local/Ascend/ascend-toolkit/set_env.sh` 后重开会话（§2 ⑥） |
| `claude plugin install <目录>` 报找不到插件 | `install` 只认 `plugin@marketplace`，本插件没发布 marketplace | 改用 `claude --plugin-dir <目录>`（§4） |
| 老 run 目录报「目录非空」 | `tuner run` 拒绝复用非空 run 目录 | 用 `/msagent-tuner` 起新的（自动带时间戳），别手写同一个路径 |

### 11.2 三条最好用的定位手段

```sh
# 1) 这个 run 到底跑到哪了（控制面自述）
tail -50 <run>.plugin/stderr.log ; tail -20 <run>/events/events.jsonl

# 2) agent 那边发生了什么（Claude 自己的转录）
ls -lt ~/.claude/projects | head -3
# 进到该 run 的目录看 session jsonl 与 subagents/agent-*.jsonl

# 3) pane 读到了什么（bridge 直接吐协议行，绕过 UI 看真相）
cd /path/to/msagent-tuner && python3 -m bridge --run-dir <run-dir> | head -40
```

`python3 -m bridge --run-dir ...` 能正常吐 JSON 行、但 pane 不显示 → 问题在 UI 侧（function hooks）；
两边都空 → 问题在 run 侧（多半是解释器/依赖）。

---

## 附录 A · 目录结构

```
msagent/                         插件与工程是同一棵树（本分支模板）
├─ .claude-plugin/plugin.json   插件清单与 userConfig（python、config 两项）
├─ hooks/register.ts            function hooks 挂载点：命令、pane、bridge 接线
├─ hooks/commands.ts            命令行的解析（参数原样透传给 tuner run）
├─ bridge/                      Python 读取侧（纯标准库）：--start / --run-dir / --replay
├─ src/                         msagent 本体（run.py、tuner/、domain_agents/…），独立可跑
├─ conf/e2e_config.yaml         e2e config 样例（§7）
├─ tests/                       bridge 与 pane 读取侧测试 + fixtures（一份真实 run 的脱敏切片）
├─ README.md                    使用手册（插件与原生工程两种用法）
└─ docs/claude-plugin/setup.md  本文
```

## 附录 B · 产物对照

| 路径 | 内容 |
|---|---|
| `<repo>/runs/<model>-<MMDDHHMM>/` | run 目录（时间戳到分钟，如 `Qwen3-0.6B-11270304`；同一分钟内再起一个 run 会在名字后加序号） |
| `<run>/events/events.jsonl` | 控制面事件：阶段、任务起落、`run_stopped`、`service.start` 记录 |
| `<run>/state/progress.json` | 步骤账目（各相位/域轮次的 done 与 summary；改道前的旧 run 在 `<run>/state.json`） |
| `<run>/agent-sdk/invocations/<hash>/` | 每 agent 的 `result.json`（终态）+ `events.jsonl`（SDK trace） |
| `<run>/final_report.md` | 终报 |
| `<run>.plugin/` | run 的 stdout/stderr（姊妹目录） |
| `~/.claude/projects/<编码后的 cwd>/` | Claude 会话转录（pane 的主数据源） |

## 附录 C · 升级与卸载

**升级插件**（要保留旧副本时换个目录名即可，例如 `msagent-tuner` 与 `msagent-tuner-old` 并存）：

```sh
rsync -a --delete --exclude='runs/' --exclude='artifacts/' msagent-tuner/ <目标>:<目标路径>/
# 容器内：重开会话
```

**卸载**：会话里 `/plugin` → 卸载；或删掉插件目录；`settings.json` 里的 `pluginConfigs` 条目一并删掉。

**上游代码更新后怎么同步**：插件已与工程合为一体（仓根即插件根，无冻结副本）——更新这份仓检出、重新推到目标机即可，不再有「手动同步副本 + 重套挂点」这步。

## 附录 D · 没有 NPU 的开发机

只能验证插件本身，不能起真 run：

```sh
cd /path/to/msagent-tuner
python3 -m pytest tests -q                            # bridge 与读取侧
claude plugin test     /path/to/msagent-tuner        # pane 侧
claude plugin validate /path/to/msagent-tuner --strict
python3 -m bridge --replay <run-dir> | head -20   # 用录好的 run 流一遍
```

## 附录 E · 一页命令清单（配好之后抄这个）

```sh
# 启动会话（source 环境脚本 + function hooks，缺一不可）
source /workspace/env.sh
cd /workspace/msagent && CLAUDE_CODE_ENABLE_FUNCTION_HOOKS=1 \
  claude --plugin-dir plugins/claude/msagent-tuner

# 会话内
/msagent-tuner --model Qwen3-0.6B --dry-run     # 先过预检
/msagent-tuner --model Qwen3-0.6B               # 真跑
```

```sh
# 排障常用
PATH=/workspace/envs/msagent/bin:/opt/aisbench-env/bin:$PATH
for t in vllm npu-smi ais_bench msprof-mcp claude node; do
  command -v $t >/dev/null && echo "$t ok" || echo "$t MISSING"; done
/workspace/envs/msagent/bin/python -c "import tuner, domain_agents, claude_agent_sdk; print('deps ok')"
/workspace/envs/msagent/bin/python <REPO>/src/run.py tuner code-id
/workspace/envs/msagent/bin/python <REPO>/src/domain_agents/common/skills/tuner/vllm-model-service/scripts/resolve_e2e_config.py --config <CFG>
npu-smi info | head -20
tail -50 <run>.plugin/stderr.log
cd /workspace/msagent/plugins/claude/msagent-tuner && python3 -m bridge --run-dir <run-dir> | head -40
```
