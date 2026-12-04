# AISBench 环境预检与已知冲突修复

> 适用：Tuner D/E/Q 阶段任何 AISBench 调用前的环境预检（`scripts/check_aisbench_env.py`）与故障修复。
> 实战来源：MiniMax-M2.7-w8a8-QuaRot Tuner 闭环（2026-10，vllm-ascend v0.27.1rc1 + vllm 0.27.1 + triton-ascend 3.2.2 + CANN 9.1.0 栈，8×910B3）。

以下版本、修复命令与约束是该栈的历史实例，不是所有环境的安装建议。先核当前版本和依赖，环境修改须在授权范围内，运行中不升级推理栈；冻结 brief 优先。更换基准工具必须得到调用方对测量协议变更的明确授权，再重建可比双侧基线。

## 预检链（check_aisbench_env.py 已内置，按序执行）

1. python 版本（AISBench 仅支持 3.10 / 3.11 / 3.12）
2. 包安装：**importlib.metadata 探测**（不走 `python -m pip`——uv 创建的 venv 默认无 pip，pip 探测会把"已安装"误报为"未安装"）
3. **运行时依赖探针**：完整 import 链 `numpy → pandas → pyarrow → ais_bench` + 版本采集 + 已知冲突规则判定
4. `ais_bench` CLI 存在且与被检解释器同环境（PATH 不在时回退探测 `<prefix>/bin/ais_bench`）
5. CLI 探活 `ais_bench -h`

**为什么需要运行时探针（第 3 步）**：`import ais_bench` 顶层不触发 pyarrow/pandas 加载，`ais_bench -h` 也探测不到依赖的 numpy/pyarrow ABI 冲突——**检查通过 ≠ 运行可用**，冲突只在真正跑基准时爆发。实战中该盲区导致 D 阶段中途才发现 AISBench 不可用，被迫回退基准工具（见"回退纪律"）。

## 已知冲突与修复矩阵

| # | 症状 | 根因 | 修复 | 实测验证 |
|---|---|---|---|---|
| 1 | 跑基准时 `ImportError: pyarrow requires NumPy 2.0 or newer, found 1.26.4`；但 `check`（旧版）与 `-h` 均通过 | pandas 3.x（vllm 依赖链）拉入最新 pyarrow（≥21 要 numpy≥2），而 **numpy 1.26.4 被 triton-ascend 3.2.x 硬钉**（NPU 推理栈依赖，动了会破坏 triton overlay） | **降 pyarrow，不要动 numpy**：`pip install 'pyarrow<21'` | pyarrow 20.0.0 + pandas 3.0.6 + numpy 1.26.4 + ais-bench-benchmark 3.1.x 共存，`check_aisbench_env.py` ok=True，perf/prefill/golden 全跑通 |
| 2 | check 报"当前环境未安装 ais-bench-benchmark"，但包明明装了（uv venv） | `python -m pip list` 在 uv venv 里直接失败（无 pip 模块） | check 新版已改用 importlib.metadata；或手动 `uv pip install pip` 后复检 | m3-env（uv venv）实测 |
| 3 | check 报"找不到 ais_bench 可执行命令" | venv 未激活，`<prefix>/bin` 不在 PATH | `source <venv>/bin/activate` 后复检；或 `--env-cmd "source <venv>/bin/activate"`；Tuner 会话内保持 venv 激活态 | check 新版会给出 `<prefix>/bin/ais_bench` 回退路径提示 |
| 4 | 独立 venv 安装 ais_bench 长时间失败（本例 40 分钟超时） | 镜像源时段性受限（pypi 大依赖如 pyarrow/torch 下载极慢） | ①错峰重试；②先用 `uv pip download`/`pip download` 在网络好的时段拉 wheel、离线安装；③实在不可得走"回退纪律"（见下） | 本例独立 venv 失败后，修复 #1 直接复用主推理 venv（m3-env）成功 |
| 5 | golden 模式报 `AISBenchConfigError: TMAN-CFG-002 config content miss required param 'summarizer'` | AISBench 任务配置缺 `summarizer` 段（CLI `--summarizer` 或配置文件字段） | 补 summarizer 参数（默认 `example`）后重跑 | round-2 golden 首轮失败、补参后通过 |
| 6 | `import ais_bench` 报 `undefined symbol` / ABI 类错误 | ais_bench 安装于一个 torch 版本环境后，环境内 torch 被升降级 | 在目标解释器环境内重装 ais_bench | — |
| 7 | 独立 venv 里 `import pyarrow` 报 NumPy 1.x ABI 错误（`_ARRAY_API not found` 族），pandas 同栈损坏 | venv 自由解析漂到 numpy 2.5.5 + pandas 3.1.1，而系统/随栈 pyarrow 15 按 numpy 1.x ABI 编译（pyarrow<16 不支持 numpy 2） | **钉回 numpy（勿动系统 pyarrow）**：`pip install 'numpy==1.26.4' 'pandas==2.2.3'` | 2026-11 profile-agent 首验实测：钉回后采集/分析链全恢复 |

## 关键纪律

1. **不要动 numpy**：numpy 1.26.x 被 triton-ascend 3.2.x 硬钉（`Requires-Dist: numpy==1.26.4`）；升级 numpy 会破坏 triton overlay（`triton._C.libtriton.ascend` 加载失败）。依赖冲突一律降"非钉死方"（如 pyarrow）。
2. **AISBench 与推理栈可共存于同一 venv**：ais_bench 自己钉的是 `numpy<2,>=1.23.4`，与 triton-ascend 完全兼容——冲突源几乎总是其他包（pandas→pyarrow）的传递依赖。修复 #1 后无需独立 venv，解释器由 `envs.aisbench_env` 指定即可。
3. **预检不过不装新环境**：先按矩阵排查已知冲突（尤其 #1/#2/#3），多数"不可用"是可修复的，不要急着建独立 venv（遇 #4 网络问题时更亏）。
4. **回退纪律（最后手段）**：AISBench 确实不可得且调用方明确授权量具变更时，才可改用 `vllm bench serve`：①在角色私有工作账记录工具与原因，不写框架 baseline；②**全流程统一**该工具（基线与复测不得混用）；③报告声明工具链偏移，数字不与 AISBench 口径横向比较；④工具切换=口径变更，恢复 AISBench 后双侧重跑。未授权则报告阻塞，不自行换工具。
