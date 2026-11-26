---
name: msagent-tuner2-setup
description: 为 msagent-tuner2 插件装齐依赖并验证可跑：确认在 NPU 机上（或 vllm-ascend 容器内）、建控制面 .venv（uv sync 或 pip install -e .，含国内镜像与官方源回退）、建 AISBench 独立环境并接 PATH、配 .env 模型连接、核对 e2e config 与 GPQA-Diamond 数据集、逐条预演预检门（PF-2/3/6/7/8/9）。首次使用 /msagent-tuner 前，或它报「not an interpreter / no checkout / not on the PATH / 缺依赖」类错误时调用。
---

# msagent-tuner2 依赖安装

目标：让 `/msagent-tuner --model <M> --config <e2e_config.yaml>` 能在**这台机器上**起一个
真的 tuner run。所有命令都装在 repo 自己的 venv 或用户指定目录里，不污染系统 Python，
不删任何已有文件（共享机器）。逐节执行，先盘点再动手。

插件是自包含的：它自带一份冻结的 msagent 工程副本（插件目录下的 `msagent/`，含
`src/`、`pyproject.toml`、`uv.lock`、`version.info`），本地没有 msagent 仓也能跑。

## 0. 确认你在哪台机器上（tuner 只能跑在有 NPU 的机器上）

tuner 的预检（PF-2/PF-9）要求 `vllm`、`npu-smi` 在 PATH、且存在能 `import torch_npu`
的解释器——**Mac / 无 NPU 的开发机上装得再全，run 也会死在 PREFLIGHT**。先问：

```sh
npu-smi info >/dev/null 2>&1 && echo npu-ok || echo npu-missing
command -v vllm >/dev/null 2>&1 && echo vllm-ok || echo vllm-missing
```

- 两行都 ok → 继续（宿主直装形态）。
- 有 npu、没 vllm → 推荐走容器形态（见下）。
- 都没有 → 停：告诉用户这台机器跑不了 tuner，插件在本机只能 `--replay` fixture。

**容器形态（共享 NPU 机上的推荐做法）**：宿主 CANN 常与 vllm-ascend 需要的版本不一致，
直接装在宿主会污染别人的环境。用官方镜像起一个自己的容器（**复用已有镜像/容器，不要
拉新、不要动别人的容器**）：

```sh
docker images | grep vllm-ascend          # 已有什么镜像
docker run -d --name <自己的容器名> --privileged --net=host \
  -v <你的工作目录>:/workspace \
  -v <模型目录>:/models:ro \
  <vllm-ascend 镜像> sleep infinity
docker exec -it <自己的容器名> bash        # 之后所有步骤都在容器里做
```

容器里自带：CANN、torch_npu、vllm、vllm-ascend、triton-ascend（**镜像系统 Python 一律
不要动**，尤其不要往里装/升级 numpy——triton-ascend 对此敏感）。缺的是下面三样：claude
CLI（装插件用）、控制面 venv、AISBench venv。

在容器里装 Claude Code（若还没有）：`npm install -g @anthropic-ai/claude-code`，然后
`claude plugin install <这个插件目录>`，再 `CLAUDE_CODE_ENABLE_FUNCTION_HOOKS=1 claude`。

## 1. 定位 repo

跟插件同一解析链，按顺序取第一个命中 `<目录>/src/run.py` 的：

1. 插件设置 `repoRoot`（用户显式配了就以它为准）；
2. 从会话 cwd 向上找（用户在 msagent 仓里工作时命中这里——**仓里的活码优先于插件内的
   冻结副本**，开发改动即时生效）；
3. 插件内置的冻结副本：插件目录下的 `msagent/`（本地没有 msagent 仓的机器走到这里）。

三层都不命中才问用户要 checkout 路径。后续 `<python>` 一律指
`<repo>/.venv/bin/python`（Linux 容器内即此形态）。拿不准时把命中哪一层、
路径是什么告诉用户再继续。

## 2. 盘点现状（决定走哪条路，别跳过）

```sh
ls <repo>/.venv/bin/python 2>/dev/null
uv --version 2>/dev/null
python3 --version
```

- `.venv` 已存在：先用第 5 节验证；全过则只补第 3、4 节的核对项，不必重装。
- **venv 在 repo 外（容器部署常见形态）**：若插件设置的 `python` 已指向一个装好的解释器
  （如 `/workspace/envs/msagent/bin/python`），`<python>` 即指它——跳过 3A/3B 不建
  `.venv`，直接做第 5 节验证。「repo 里没有 `.venv`」本身不是错误；editable 安装的
  venv 会跟随 repo 代码更新，无需因 `git pull` 重装（`tuner code-id` 对得上即一致）。
- 决定路径：**有 uv 走 3A（首选，uv.lock 锁面精确）**；没有 uv 就装 uv（仍走 3A），
  实在不想引 uv 才走 3B（纯 pip）。

## 3. 两套 Python 环境（控制面 + AISBench，缺一不可）

### 3A. 控制面 venv（tuner 编排器 + Claude Agent SDK）

```sh
cd <repo>
UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple uv sync
```

- `uv sync` 自动建 `.venv`、按 `uv.lock` 精确安装（含 dev 组）。
- 系统没有 Python ≥3.11 时：设 `UV_PYTHON_INSTALL_MIRROR` 镜像前缀，或先自装 3.11+。
- 装完 `<repo>/.venv` 里有 `tuner`、`domain_agents`（editable）、`claude-agent-sdk`。

### 3B. 纯 pip 等价（不引 uv 时）

```sh
cd <repo>
python3.11 -m venv .venv
.venv/bin/pip install -U pip
.venv/bin/pip install -e . -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 3C. AISBench 独立 venv（**不要装进控制面，也不要装进镜像系统 Python**）

`ais-bench-benchmark` 不在 repo 的 pyproject/uv.lock 里，而 bench/perf/pressure 都要它。
独立装、版本钉死（pyarrow 20 / numpy 1.26.4 是验证过的组合，numpy 2.x 会碰 triton-ascend）：

```sh
<repo>/.venv/bin/python -m venv <你的目录>/aisbench   # 例：<repo>/.aisbench
<你的目录>/aisbench/bin/pip install \
  ais-bench-benchmark==3.1.20260630 pyarrow==20.0.0 "numpy<2" \
  -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 3D. 把 PATH 接上（不做这步，PROFILE 阶段会挂）

run 进程的 PATH 必须能找到：`vllm`、`npu-smi`（预检 PF-2）、**`ais_bench`**（PROFILE 的
pressure 负载调的是裸命令，不走 e2e config 的 `aisbench.env_cmd`）。容器里 `vllm`/`npu-smi`
通常已在前；`ais_bench` 在 3C 的 venv 里。两选一：

- 把插件设置（`/config`）里 **`pathPrefix`** 填成 aisbench venv 的 bin 目录
  （如 `/workspace/envs/aisbench/bin`，多个用 `:` 连）——插件起 run 时会前置到 PATH；
- 或者在启动 Claude Code 的 shell 里先 `export PATH=<aisbench>/bin:$PATH`。

### 3E. 镜像与源（装不动时按这个顺序排查）

- PyPI 镜像任选其一：清华 `https://pypi.tuna.tsinghua.edu.cn/simple`、阿里
  `https://mirrors.aliyun.com/pypi/simple/`、腾讯 `https://mirrors.cloud.tencent.com/pypi/simple`。
- uv 认 `UV_DEFAULT_INDEX`（老版本认 `UV_INDEX_URL`），pip 认 `-i` 或 `PIP_INDEX_URL`。
- 镜像里个别包缺版本时（`msprof-mcp==0.1.8`、`msprof-analyze` 这类华为系包偶尔同步慢），
  对该包回退官方源重试，装完再跑一次 `uv sync` 收口。
- **不需要 npm / Node 镜像**装依赖：pane 的 TS 由宿主执行；仅容器形态下装 claude CLI
  需要 npm（见第 0 节）。

## 4. 模型连接（`<repo>/.env`）、e2e config 与 GPQA-Diamond 数据集

`.env`（二选一，问用户走哪条路，不要替用户编 key）：

- **已 `claude` 登录（订阅）**：什么都不用配。Agent SDK 会话由 claude CLI 子进程承载，
  复用登录态。
- **API key / 中转网关**：在 `<repo>/.env` 写（`.gitignore` 已护住 `.env`）：

  ```dotenv
  ANTHROPIC_API_KEY=sk-ant-...
  # 走中转网关时改用（国内直连 api.anthropic.com 不可达的常见解）：
  # ANTHROPIC_BASE_URL=https://your-gateway.example
  # ANTHROPIC_AUTH_TOKEN=...
  ```

  插件只透传 `ANTHROPIC_*` 与 `CLAUDE_CODE_*` 前缀的键；终端里已 export 的变量
  优先于 `.env`。

e2e config 核对（不替用户编造内容）：

- `/msagent-tuner2` 缺省传 `--config e2e_config.yaml`（相对 `<repo>` 解析），preflight
  要求该文件存在。repo 里默认**没有**这个文件。
- 建议从样例起步：`<repo>/src/domain_agents/common/skills/tuner/vllm-model-service/`
  下的 `assets/e2e_config.example.yaml` 是样例；至少核对这几个**必填**键：
  - `with_profiler_config: true`（PF-6：full_loop 要采集，serve 必须带 profiler 配置）
  - `torch_npu_python`（PF-9：能 `import torch_npu` 的解释器，通常即镜像系统 Python）
  - `model_path` / `served_model_name` / `npu_devices` / `port` / `tensor_parallel_size`
  - `aisbench` 段：`python`（3C 的解释器）/ `env_cmd` / `gpqa_dataset_dir` / `perf` 口径
- 没有 config 时给用户三个选项：自己放一个 / 每次 `--config <路径>` / 设置里留空不传。

准备 AISBench 原生 GPQA-Diamond 的 `gpqa_diamond.csv`，包含完整的 198 道题，放到评测容器内可读的目录，例如 `/workspace/datasets/gpqa`。在 YAML 中把 `aisbench.gpqa_dataset_dir` 设为该目录。PF-8 检查文件是否存在；启动 GPQA 评测时还会校验文件格式和题数。`--dataset`、插件设置 `dataset` 和 `aisbench.golden_dataset` 都不能替代这项配置。

## 5. 验证（全过才算装完——对着预检门逐条预演）

```sh
# 1) 控制面依赖与 editable 安装都在位
<python> -c "import tuner, domain_agents, claude_agent_sdk; print('deps ok')"

# 2) CLI 入口活着（零副作用，打印代码身份与覆盖面）
<python> <repo>/src/run.py tuner code-id

# 3) 工具链在 run 将继承的 PATH 上（PF-2：vllm、npu-smi；pressure：ais_bench）
for t in vllm npu-smi ais_bench; do command -v $t >/dev/null && echo "$t ok" || echo "$t MISSING"; done

# 4) torch_npu 解释器在场（PF-9）
<e2e config 里 torch_npu_python> -c "import torch_npu; print('torch_npu ok')"

# 5) GPQA 数据集文件可读（使用 YAML 中的实际目录）
GPQA_DATASET_DIR=/workspace/datasets/gpqa
test -r "$GPQA_DATASET_DIR/gpqa_diamond.csv" && echo "GPQA CSV 可读"

# 6) 插件 bridge 本身冒烟（纯标准库，任意 python3 均可）
#    插件目录：repo 是外层 checkout 时在 <repo>/plugins/claude/msagent-tuner2；
#    repo 是插件内置副本时是内置 msagent/ 的上一级（即插件根）。
cd <插件目录> && python3 -m bridge --replay tests/fixtures/tuner-test-run | head -2
```

- 1 过不了 → 回第 3 节换路重装；2 过不了看 stderr（多半是依赖缺失或 Python <3.11）。
- 3 有 MISSING → 回 3D 接 `pathPrefix`；`vllm`/`npu-smi` 也缺说明不在 NPU 机/容器（回第 0 节）。
- 4/5 过不了 → 回第 4 节补 config 键 / 问用户要数据集。

## 6. 收尾

告诉用户：依赖已就绪，`/msagent-tuner --model <模型名> --config <e2e_config.yaml>` 即可起 run
（pane 需要 `CLAUDE_CODE_ENABLE_FUNCTION_HOOKS=1` 启动的会话）。插件设置通常不用动：
`python` 留空就找 `<repo>/.venv/bin/python`，`repoRoot` 留空就按会话目录向上找
`src/run.py`、再兜底插件内置的冻结副本；`pathPrefix` 填 aisbench venv 的 bin（3D）。
若 `.env`、e2e config 或 GPQA 数据集还有待用户提供的项，把它们点名列在收尾话里。
