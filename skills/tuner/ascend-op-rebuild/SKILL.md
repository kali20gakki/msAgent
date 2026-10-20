---
name: ascend-op-rebuild
description: 在 Ascend（昇腾）环境里把改动后的算子重新编译、安装并验证生效——覆盖 vllm-ascend 自带算子库（csrc/）和 CANN 算子库（ops-nn / ops-transformer / ops-math / ops-cv）。当用户修改了 AscendC kernel、op_host tiling 或算子相关代码后，要求重新编译、重新打包、安装替换、重启生效，或问"怎么让新算子用上""算子改了没生效""编译报错怎么办"时使用。Tuner 的回灌（O 阶段）与算子调优迭代（每轮 diff 后重编译）自动调用本 skill 获取编译、安装、生效验证与回退的完整流程。Also use whenever the user mentions vllm-ascend csrc, CANN ops rebuild, custom opp vendor, ASCEND_CUSTOM_OPP_PATH, COMPILE_CUSTOM_KERNELS, op_kernel / op_host changes, or asks to recompile Ascend operators after editing kernel code — even if they don't explicitly say "rebuild".
keywords: [ascendc, rebuild, vllm-ascend, csrc, cann, ops, compile, install, 回灌, redeploy, custom-opp]
---

# Ascend 算子重编与替换

改完 AscendC 算子代码后，让新算子真正跑起来。**有两条完全不同的链路，先判断走哪条，再执行。**

> 以下命令都假定你已经在 Ascend 容器内执行（环境变量和路径都是容器内视角）。

| 改动位置 | 链路 | 编译入口 | 生效范围 |
| --- | --- | --- | --- |
| `vllm-ascend/csrc/<域>/<算子>/` | vllm 算子库 | `bash csrc/build_aclnn.sh <root> <soc>`（首选，快）或 `pip install -e .`（完整重建兜底） | 仅 vllm 进程 |
| CANN `ops-*` 仓的 `<算子>/` | CANN 算子库 | `bash build.sh --pkg --soc=<家族级> --ops=<算子名>` | 该环境所有进程（默认用隔离安装收敛到目标进程） |

两条链路的产物形态相同（CANN 自定义算子 `.run` 包），但安装位置和生效范围不同。详细命令分别在 `references/vllm-ascend-csrc.md` 和 `references/cann-ops.md`。

## 总流程

1. **定位**：用 git 确认改动的仓库和算子，不靠猜
2. **自检**：确认 CANN 环境变量、SOC、编译开关
3. **编译**：走对应链路（读 reference）
4. **安装**：vllm 链路自动装进 Python 包；CANN 链路默认隔离安装（`--install-path`），装全局前须用户确认
5. **验证**：产物时间戳 + 进程加载 + 功能冒烟（至少做前两层）
6. **报告**：编了什么、装到哪、怎么生效、怎么回退——在 Tuner/Operator 流程中写入 `e2e_artifacts/<operator>/redeploy.log`

## 第 1 步：定位改动

```bash
# 当前目录所在仓库
git rev-parse --show-toplevel 2>/dev/null

# 改了哪些文件
git -C <repo_root> status --short
git -C <repo_root> diff --name-only HEAD
```

判断规则：

- 仓库根下有 `build.sh` 且含 `op_host/`、`op_kernel/`，或目录名形如 `ops-nn` / `ops-transformer` / `ops-math` / `ops-cv` → **CANN 链路**，读 `references/cann-ops.md`
- 仓库根下有 `csrc/` 和 `vllm_ascend/`，或 `pip show vllm_ascend` 的 `Editable project location` 指向它 → **vllm 链路**，读 `references/vllm-ascend-csrc.md`
- 改动文件全是 `.py`（没有 `.cpp` / `.h` / kernel 文件）→ **不需要编译**，重启进程即可

算子名从路径推导：`csrc/<域>/<算子名>/...` 或 `ops-*/<算子名>/...` 中的 `<算子名>`。

**先确认改动真的存在**：如果 `git status` / `git diff` 为空、且目标文件 mtime 也不是最近的，说明改动没落进这棵源码树（可能在别的 checkout、别的容器，或没保存）。这时**不要直接编译**——增量编译会判定"无改动"，产物时间戳不变，验证会把旧产物误判成新产物。先定位改动实际落在哪。

**Agent 回灌场景（Tuner/Operator）的额外校验**：改动来自 operator-tuner 产物时，先做 diff 对齐——`git -C <repo_root> diff --stat` 须与产物中的 patch 快照（如 `tuning_artifacts/<op>/round-N/kernel_diff.patch`）一致，不一致先核对再编译。cp 落盘后同样要过这条校验。

## 第 2 步：环境自检

```bash
# 一键探测（推荐）：CANN 版本/路径 + 芯片 + 两粒度 soc
python3 <skill_dir>/scripts/resolve_cann_version.py

# 或手工确认：
[ -n "$ASCEND_HOME_PATH" ] || source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null \
  || source /usr/local/Ascend/cann/set_env.sh 2>/dev/null
echo "ASCEND_HOME_PATH=$ASCEND_HOME_PATH"   # 期望 /usr/local/Ascend/cann-<ver> 或 ascend-toolkit/latest
echo "SOC_VERSION=$SOC_VERSION"
echo "COMPILE_CUSTOM_KERNELS=$COMPILE_CUSTOM_KERNELS"   # 空 = 未设置，等价于默认开启
npu-smi info 2>/dev/null | head -6          # 确认芯片型号
```

soc 值按本机芯片从映射表取，**两个粒度别搞混**：

| 芯片 | SOC_VERSION（带型号后缀，pip 链路环境变量） | 家族级（build_aclnn.sh / build.sh --soc 参数） |
|---|---|---|
| A2（910B*） | `ascend910b1` | `ascend910b` |
| A3 | `ascend910_9391` | `ascend910_93` |
| 310P | `ascend310p1` | `ascend310p` |

`COMPILE_CUSTOM_KERNELS` 为空是正常的：代码里默认值是 `1`（`vllm_ascend/envs.py`），只有显式设成 `0` 才跳过算子编译。

## 第 3–4 步：编译与安装

按第 1 步判断的链路读对应文件：

- `references/vllm-ascend-csrc.md` — csrc 算子：定位源码树、`build_aclnn.sh` 直调（首选）/ `pip install -e .`（兜底）、产物落在 Python 包内
- `references/cann-ops.md` — ops-* 算子：源码仓获取（含自动克隆配套版本）、`build.sh --pkg --ops=<算子名>` 单算子编译、隔离安装与优先级机制（首次编译前需先装 `pigz` / `dos2unix`）

## 第 5 步：验证

三层验证，至少做前两层：

1. **产物时间戳**：新编的 `.so` / kernel 二进制 mtime 应为刚刚（vllm 链路最强证据：目标算子目录 `op_impl/ai_core/tbe/kernel/<soc>/<op>/` 下有新文件）
2. **进程加载**：`/proc/<pid>/maps` 里能看到新库路径
3. **功能冒烟**：调用该算子的最小用例（vllm 起服务发请求 / 仓里的 example 或单测）。CANN 链路可用 `build.sh --run_example <op> eager cust --vendor_name=<v>`；改了 kernel 行为后重编重装再跑，输出应随之变化——这是"新算子生效"最直接的证据（实测 Add→Mul 让结果从 2.0 变 1.0）

命令见两个 reference 的"验证"节。如果目标进程没在运行（例如容器里还没有 `vllm serve`），第 2 层跳过，用第 3 层功能验证代替，或临时起一个加载了 `vllm_ascend` 的进程再查 `/proc/<pid>/maps`。

**Tuner 回灌后的服务级确认**：首轮请求无 JIT `207000` / `Custom hand fail`，golden 请求 completed 数与发送数一致。

## 在 Tuner / Operator 流程中的位置

本 skill 是 Tuner 端到端闭环中「优化 → 合入 → 复测」的编译安装环节。下列各条按**使用
场合**列出，不是执行顺序——**什么时候轮到哪一条由控制面的阶段机决定**，本文件只说那个
场合下该怎么做。阶段字母保留是为了与产物目录和历史记录对照。

1. **候选准入时**：候选算子源码在 CANN ops-* 仓且用户未提供路径时，经用户确认成本后可自动克隆与 `ASCEND_HOME_PATH` 版本配套的分支——**先读本机 CANN 版本再定分支**（用 `scripts/resolve_cann_version.py --remote` 一键完成版本读取与分支匹配，模糊匹配时须用户确认；禁用 master）；repo url、分支、commit 记入 `tuning_artifacts/<op>/scope.json`。克隆失败或用户不同意时，该候选只出建议不修改，换下一个候选由控制面决定。
2. **每轮 diff 之后**：每轮 diff 后的重编译走本 skill 对应链路；vllm 链路增量重编实测约 40s。
3. **回灌时**：改动前回显 diff 并完整落盘；编译/安装命令与输出、生效验证结果写入 `e2e_artifacts/<operator>/redeploy.log`。
4. **交回复测前**：重启服务后按 `vllm-operator-e2e-test` Step 2–5 执行单算子精度门禁与 E2E golden/perf 复验——**同口径**（同 seed / 同 prompt / 同参数），baseline 侧与 optimized 侧的服务启动环境差异仅限本 skill 安装的算子产物。
5. **回退**：vllm 链路 `git checkout -- <文件>` 后重编（产物就地恢复）；CANN 隔离安装删 `--install-path` 目录即可；CANN 全局安装删 `vendors/<vendor>_<lib>` 目录并恢复 `config.ini` 备份。回退后必须复跑验证回到基线水平。

## 关键纪律

- **服务生命周期用 PID 文件管理，禁止扫杀**（实战血泪：one-shot 任务文本在 agent 进程 argv 里，`ps aux | grep vllm | kill` / `pkill -f vllm` 会匹配到 agent 自身导致自杀）。起服务：`setsid nohup ... & echo $! > serve.pid`；停服务：`kill -- -$(cat serve.pid)`（进程组）；确认死透：`ps -p $(cat serve.pid) --no-headers`。需要清理**别人**的残留进程时，先 `ps -o pid,lstart,cmd -p <pid>` 确认归属再用精确 PID kill，绝不用模式匹配批量杀。
- **修改前后的性能对比必须同会话 A/B**（实战：同代码同卡不同时段微基准漂移 −17%，邻卡负载/时钟所致）。跨会话绝对值只作记录，不作结论依据。
- **不要盲目全量重编**。vllm 链路的 `build_aclnn.sh` 按 SOC 硬编码算子清单（无外部按算子过滤的参数），但 cmake/ninja 是增量的，只重编改动文件；CANN 链路用 `--ops=<算子名>` 限定范围。
- **编译耗时要先说**。首次全量 10~30 分钟（CANN 链路实测含依赖拉取约 12 分钟）；增量几十秒~几分钟。先说明预期，不要静默等待，编译期间可以 `tail -f` 日志。
- **共享机器纪律**。重启 vllm 前先确认进程归属，不要 kill 别人的进程；启动前检查端口归属（实战：8000 被外部服务抢占，须换端口并让 bench 指向实际端口）；共享集群上改全局 `opp/vendors` 影响该环境所有进程，**必须先向用户说明并确认**，优先用 `--install-path` 隔离安装。
- **版本配套**。CANN 算子仓的分支/tag 必须与本机 CANN 版本一致（先读 `ASCEND_HOME_PATH` 版本再选分支，见 `references/cann-ops.md`；示例：本机 9.1.0 → `9.1.0` 分支），不要用 master。
- **报错先读日志**。先看编译日志尾部 50 行，再对照 `references/troubleshooting.md`。
- **改完要能回退**。CANN 自定义算子包不支持卸载，安装前先备份 `opp/vendors/config.ini` 并记录安装路径；vllm 链路可用 `git stash` / `git checkout -- <文件>` 回退源码后重编。回退操作记入 redeploy.log。

## 参考文件

- `references/vllm-ascend-csrc.md` — vllm-ascend 算子库（csrc）编译、安装、验证
- `references/cann-ops.md` — CANN ops-* 算子库：源码获取、编译、安装、验证
- `references/troubleshooting.md` — 常见报错与处理
