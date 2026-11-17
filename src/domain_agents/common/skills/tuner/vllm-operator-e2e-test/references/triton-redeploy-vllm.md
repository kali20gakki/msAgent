# Triton-Ascend 算子回灌 vLLM-Ascend

## 1. 为什么 Triton 是最轻量回灌路径

vLLM-Ascend 使用的 Triton kernel **物理上就在 vllm-ascend 仓库自身源码树里**（不在 triton-ascend 后端仓）。kernel 用 `@triton.jit` 装饰，配合 torch/torch_npu 张量调用，**首次调用时 JIT 编译**（Triton IR → Ascend 后端 → CCE 二进制）。

证据见 `compile-triton.md §2.4`：「典型下游用法见 sgl-kernel-npu、vllm-ascend」。vllm-ascend PR #7483 的 diff 就落在该仓内（`pr_triton_constexpr_recompile.md`）。

**结论**：改源码 → 清 cache → 重启服务，无需打包安装，是 6 种 DSL 里唯一无离线产物的路径。

## 2. 回灌四步

### 2.1 定位 kernel 源码

在 vLLM-Ascend 工程根目录 grep kernel 函数名：

```bash
cd <vllm-ascend-root>
rg -n "@triton.jit" --type py | rg -i "<kernel_name_keyword>"
rg -n "def <kernel_func>" --type py
```

典型落点：`vllm_ascend/` 或 `vllm/model_executor/layers/` 下的 `*.py`，kernel 常与调用点同文件。

### 2.2 校验优化后源码已落地

对比 operator-tuner 产物的 diff 与工程内实际 diff：

```bash
git -C <vllm-ascend-root> diff -- <kernel_file>
# 与 operator-tuner 的 comparison.md 中记录的 diff 比对
```

不一致时：向用户确认后，将 operator-tuner 产物目录的 kernel 文件 cp 到工程对应位置。**禁止自动覆盖**，须用户确认。

### 2.3 清理 Triton JIT cache

JIT 编译的 CCE 二进制缓存在本机，不清会导致改动不生效。缓存位置取决于 triton-ascend 版本，常见：

- `~/.triton/cache/`
- `$TRITON_CACHE_DIR`（若设置）

用 `check_triton_cache.py` 探测并清理：

```bash
python3 <skill_dir>/scripts/check_triton_cache.py --probe
python3 <skill_dir>/scripts/check_triton_cache.py --clean
```

清理后首轮请求会重新 JIT 编译，耗时略增，属正常。

### 2.4 重启 vLLM 服务并确认 kernel 生效

```bash
# 启动（带 profiler-config，便于 Step 4 采集）
python3 -m vllm.entrypoints.openai.api_server \
    --model <model_path> \
    --served-model-name "<name>" \
    --port <port> \
    --device npu:<device_id> \
    --profiler-config '{"profiler":"torch","torch_profiler_dir":"./vllm_profile"}' \
    > server.log 2>&1 &
```

首轮请求触发新 kernel JIT 编译。检查 `server.log`：

- **成功**：无 `207000`、无 `Custom hand fail! name=<kernel>`，请求正常返回。
- **失败**：见下方排障表。

## 3. 启动失败排障

| 现象 | 原因 | 处理 |
|---|---|---|
| `Unsupported soc version: Ascend950PR 9579` | torch_npu 太旧 | 升级 torch_npu（见 `compile-triton.md §2.7`） |
| JIT 编译报错 `npu_utils.cpp` 枚举改名 | wheel 与 CANN 头文件不兼容 | 升级 triton-ascend 3.2.1+ 或打补丁 |
| `207000 This feature is not supported` + plog `Custom hand fail! name=<kernel>` | 后端不支持该 SoC，或开发中 fork 的 codegen 不完整 | 换配套组合或换正式 release 后端；**不要在此状态调性能** |
| 新 API 缺失（如 `tl.insert_slice`） | 工具链版本不足 | 升级/源码构建；属开发工作非调优，标记 BLOCKED |

## 4. 按来源仓/DSL 回灌指引

除 Triton 外的回灌路径（多数需人工执行，完成后回到本 skill 继续 Step 2–5）：

| 算子来源 / DSL | 回灌步骤 |
|---|---|
| vllm / vllm-ascend **Python 层**（torch 调用编排，如缓存化、消除冗余转置/切片） | 改工程源码 → 重启服务。editable 安装（`pip install -e`）改完即生效；正式安装需 `pip install --force-reinstall` 或重装该包。无编译产物、无 JIT cache 问题 |
| **CANN 内置算子**（kernel 在 CANN/opp 内） | 按 `ascend-op-rebuild` skill CANN 链路执行：源码仓优先用户提供，未提供时经确认自动克隆配套版本分支（repo/commit 记录）→ `build.sh --pkg --ops=<算子名>` 单算子编译 → 默认 `--install-path` 隔离安装 + 注入 `ASCEND_CUSTOM_OPP_PATH`/`LD_LIBRARY_PATH` 到服务进程 → 重启。全局安装（改 `opp/vendors/config.ini` 优先级）须用户确认。无源码且不可拉取时不满足调优准入，只输出定位建议 |
| **vllm-ascend AscendC 算子**（源在仓内 `csrc/<域>/<op>/`，如 attention、moe、gmm） | 改 op_kernel/op_host 源码 → `bash csrc/build_aclnn.sh <root> <soc>`（算子清单按 SOC 内置，增量由 cmake 保证，实测约 40s；细节遵循 `ascend-op-rebuild`）→ 产物自动装到 `vllm_ascend/_cann_ops_custom/vendors/custom_transformer/`（运行时由 `bootstrap_custom_op_env` 经 `ASCEND_CUSTOM_OPP_PATH` 加载）→ 重启 vLLM。torch adapter `_C_ascend.so` 仅在 aclnn 接口签名变化时才需重编。**回退**：`_cann_ops_custom/` 在 vllm-ascend 仓内受 git 版本管理，`git -C <vllm-ascend-root> checkout -- vllm_ascend/_cann_ops_custom/ csrc/` 即恢复；或从干净 HEAD 重新构建安装后复测确认回到基线水平（回退后必须复跑，验证回滚干净） |
| **独立 Ascend C 工程**（仓外） | `bash build.sh --pkg` → `cd build_out && ./cann-ops-*-custom_*.run --install-path=<隔离目录>` → 向服务进程注入 `ASCEND_CUSTOM_OPP_PATH`/`LD_LIBRARY_PATH` → 重启（细节遵循 `ascend-op-rebuild`；改全局须用户确认） |
| TileLang | 改源码即生效（同 Triton）；或 `generate_source()` 导出 Ascend C 源码后走 Ascend C 流程 |
| PyPTO | 删旧图缓存 → 重建图 → 重启 |
| CATLASS / SHMEM | 无现成框架加载路径，需写 PyBind 桥接或替换 HCCL 调用点，人工完成后回本 skill |

这些来源回灌后，后续 Step 2-5 的 E2E 验证流程相同。改源码前一律向用户回显 diff 并确认；回灌操作（diff 校验、编译/安装命令、重启记录）写入 `e2e_artifacts/<operator>/redeploy.log`。
