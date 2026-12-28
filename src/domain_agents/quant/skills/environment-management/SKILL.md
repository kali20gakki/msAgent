---
name: environment-management
description: 量化环境准备：容器部署、依赖与 msmodelslim 安装、设备与写盘检查；只交环境事实，不跑量化。
---

# environment-management

**量化环境准备的唯一入口。** 交付要求（执行者、提交格式、自检）以调你的那份状态文档为准；本文件自足，读完就能做，不需要先读别的 skill。文末「深度材料」是可选细节，不是必经路径。

## 0. 交付物与判定

`env_quant.json`：

```json
{
  "status": "ok",
  "versions": {"python": "...", "torch": "...", "transformers": "...", "msmodelslim": "..."},
  "devices": ["..."],
  "write_probe": {"path": "...", "run_id": "..."},
  "disk_free_gb": 0,
  "container": {"id": "...", "image_digest": "..."},
  "failure_code": null
}
```

就绪与否不归你判；把上面这些事实连同命令输出一起交出去即可。

失败码：`package_missing` / `device_unavailable` / `write_denied` / `container_mismatch` → 重试；重试不成就把原因如实交上去。**这里不跑量化本身**，CLI 预检属于量化那一步。

## 1. 先看现状（永远先做）

```bash
npu-smi info | tail -20                       # 卡与占用；进程表在后半段，别看 head
docker ps --format '{{.ID}} {{.Names}} {{.Status}}'
docker exec <id> bash -lc 'python3 -V; command -v msmodelslim; ls /mnt/weight | head'
```

有容器就用，**不重建**。只在"没有可用容器/环境"时才进第 2 步。

## 2. 容器获取与部署（没有容器时）

本段来自 AISBench `Deploy and Eval v2`（PR #666），依赖 `deploy-eval-v2` CLI 0.1 / 协议 1.0，先 `deploy-eval-v2 --version` 核对；**CLI 缺失就明确报告**，不切旧版、不手搓等价流程。

- 执行前核对 `plan_ref` 的冻结输入、审阅摘要、绑定与 runtime 版本；首次 `expected_version=0`；不覆盖已有任务产物；用唯一 `request_id` 保存请求文件，恢复时保留原业务内容与幂等键。
- 顺序：核验输入 → 主机级资源声明 → 分发与共享存储核验 → 占用检查 → 全部容器创建 → 全部依赖检查 → 模型/代理启动 → 健康 → 冒烟 → 保存部署证据。代理门控、完整 KV 参数、挂载与容器基线不能因拆分丢失。
- 工具返回 `RUNNING` 就存操作与游标继续等；收到 `deployment.ready` 后核对 `service_id`、`endpoint`、`model`、`ownership`、部署摘要、健康/冒烟时间与保留策略。**事件名不算证据**；模拟结果必须标模拟。
- 失败看 `cleanup_status` 与逐资源证据；部分创建的自有资源由 runtime 收尾，agent 不按容器名/PID 猜归属；结果未知不重建容器。

`max_retries` 是"已确认失败且清理核验后"的允许次数；未知结果不重试，不静默改参数，不绕过 server 门控。

**没有 `deploy-eval-v2` 的退路**：只做只读探测（第 1 步的命令 + `docker inspect <id> --format '{{.Config.Image}} {{range .Mounts}}{{.Source}}->{{.Destination}} {{end}}'`）。要新建容器就走部署 CLI 或由人执行，不在 skill 里手写 `docker run` 绕门控。

## 3. msmodelslim 源码安装（容器里没有或版本不符时）

```bash
git clone https://gitcode.com/Ascend/msmodelslim.git <workdir>/msmodelslim   # 官方仓库在 gitcode；源码必须落在工作目录
<venv>/bin/pip install -r <workdir>/msmodelslim/requirements.txt
export PATH=<venv>/bin:$PATH     # install.sh 用 PATH 上的 pip，必须先切
cd <workdir>/msmodelslim && bash install.sh           # 清缓存 → 卸载 → pip install .
# 不想动依赖（torch 已被 vLLM 固定）时：
MSMODELSLIM_NO_DEPS=1 bash install.sh
```

校验：

```bash
<venv>/bin/pip show msmodelslim | grep -E '^(Name|Version|Location)'
msmodelslim --help | head        # 有子命令才算入口装上
```

**不要**用 `msmodelslim --version` 取版本——它先打印 MindStudio banner，版本号不在第一行。

坑：

1. 装到系统 Python、却用 venv 跑量化 = 找不到包；量化那一步用 `sys.executable` 拉起 CLI，**agfsm 在哪个 Python，msmodelslim 就要装进哪个**；
2. `install.sh` 会 `rm -rf build/ dist/ *.egg-info/`，源码树是别人编译好拷进来的话先备份；
3. 目标机 pypi 会 reset，依赖走 `/etc/pip.conf` 的清华镜像；gitcode 可达，github 不可达；
4. 装完再跑一次 `msmodelslim quant --help`，确认 CLI 入口而不只是包元数据。

## 4. 静态检查（每轮都做）

```bash
python -c "import msmodelslim; print(msmodelslim.__version__)"
python -c "import torch, transformers; print(torch.__version__, transformers.__version__)"
npu-smi info | head -8
echo probe > <save_path>/.write_probe_$$ && rm -f <save_path>/.write_probe_$$   # 写盘探针，记下 run id
df -h <save_path> | tail -1
docker inspect <id> --format '{{.Image}}'
```

把结果写进 `env_quant.json`；探针文件名带上本次 run 的 id（从 `agfsm status` 的输出里取），便于回溯。

## 5. 深度材料（可选，不读也能做）

| 主题 | 文件 |
|---|---|
| 部署全流程与验收判据 | [`references/container-deploy.md`](references/container-deploy.md) |
| 现场验收表 | [`references/host-acceptance.md`](references/host-acceptance.md) |
| Python runtime 启动与身份恢复 | [`references/launcher.md`](references/launcher.md) |

## 边界

- 负责：容器获取/部署交接、主机验收、`msmodelslim` 安装、静态环境事实。
- 不负责：量化 CLI 预检、模型加载、结构分析、评测环境（见 `evaluation`）、达标判定。
- 不写 `runs/` 之外的运行态；不替引擎下结论。

## 来源

部署段与三份深度材料：AISBench `benchmark` PR #666（commit `6c9281d`），原 `.agents/skills/ascend-llm-deployment/`，2026-11-17 取，按本流程契约删改。
msmodelslim 安装段为本库补充（PR 中没有）。
