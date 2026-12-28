# 链路 A：vllm-ascend 算子库（csrc）

## 定位源码树

```bash
# 优先：editable 安装记录
VLLM_SRC=$(pip show vllm_ascend 2>/dev/null | awk -F': ' '/Editable project location/{print $2}')
# 兜底：从已导入模块反推
[ -z "$VLLM_SRC" ] && VLLM_SRC=$(python -c "import vllm_ascend,os;print(os.path.dirname(os.path.dirname(vllm_ascend.__file__)))")
echo "$VLLM_SRC"
```

实测环境返回示例：`/vllm-workspace/vllm-ascend`（以本机 `pip show` 结果为准）

## 目录结构（实测）

```
csrc/
├── attention/  moe/  gmm/  mc2/  mla_preprocess/  batch_matmul_transpose/  ...   # 按域分目录
│   └── <算子名>/
│       ├── CMakeLists.txt
│       ├── op_host/      # tiling、算子原型
│       └── op_kernel/    # AscendC kernel
├── build_aclnn.sh                    # pip 构建时调用的入口
├── third_party/catlass               # AscendC 模板库（git submodule）
└── build_out/cann-ops-transformer-custom_linux-aarch64.run   # 产物
```

`build_aclnn.sh` 的算子查找逻辑里还会探测 `csrc/ffn/`、`csrc/posembedding/`，这两个目录在部分版本里不存在，属正常。

## 编译

两种方式，**优先直调脚本（快）**：

### 方式 1（首选）：直调 build_aclnn.sh

```bash
cd "$VLLM_SRC"
# 未设置 ASCEND_HOME_PATH 时先探测 source（见 SKILL.md 第 2 步）

bash csrc/build_aclnn.sh "$VLLM_SRC" <家族级soc>
# 家族级 soc 按本机芯片取值（SKILL.md 第 2 步映射表），如 A2 → ascend910b
```

- 编译链路：`build_aclnn.sh` → 内部 `bash build.sh --pkg --ops=<SOC 内置清单>` → cmake 编译 → CPack 出 `.run` → **自动装进** `vllm_ascend/_cann_ops_custom/`（无需手动拷贝）
- 算子清单按 SOC 在脚本内硬编码（如 `ascend910b` 分支约 40 个算子），**没有外部单算子过滤参数**——不要手动改脚本清单（容易漏编）；增量靠 cmake/ninja：只重编改动文件，单算子改动重编实测约 40s
- 耗时：增量几十秒~几分钟；适合调优迭代（每轮 diff 后重编）与回灌
- `TORCH_DEVICE_BACKEND_AUTOLOAD`、`COMPILE_CUSTOM_KERNELS` 等环境变量仅 pip 链路需要，直调可不设

### 方式 2（兜底）：pip 完整重建

适用于 `setup.py` / torch adapter（`_C_ascend.so`）等 Python 侧构建配置变化、或直调脚本异常时：

```bash
cd "$VLLM_SRC"

# 未设置 ASCEND_HOME_PATH 时先探测 source（见 SKILL.md 第 2 步）
export ASCEND_TOOLKIT_HOME=$(dirname "$(readlink -f /usr/local/Ascend/ascend-toolkit/latest 2>/dev/null || echo /usr/local/Ascend/cann)")/   # 兼容路径，按本机安装形态调整
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export COMPILE_CUSTOM_KERNELS=1      # 默认就是 1；置 0 会跳过算子编译
export SOC_VERSION=<带后缀soc>       # 按本机芯片取值（SKILL.md 第 2 步映射表），如 A2 → ascend910b1；镜像里通常已设，先 echo 确认

python -m pip install --no-build-isolation --no-deps \
  --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi \
  -e . 2>&1 | tee "$PWD/vllm-ascend-build.log"
```

- `--extra-index-url` 是华为云镜像加速，网络不通时去掉该行重试

- 成功标志：日志出现 `Successfully built vllm_ascend` + `Successfully installed vllm_ascend-<version>`
- 编译链路：`setup.py` → `bash csrc/build_aclnn.sh <ROOT_DIR> <SOC_VERSION>` → cmake 编译 → CPack 出 `.run` → 装进 Python 包
- 耗时：增量几分钟；首次全量 10~30 分钟。构建期间日志里有多次 `still running` 属正常
- aclnn 接口（op_host 原型/注册）无变化时不必走此链路（torch adapter 不会重编）

## 安装位置（不用手动拷贝任何文件）

构建脚本自动安装到 Python 包内：

```
$VLLM_SRC/vllm_ascend/_cann_ops_custom/vendors/custom_transformer/
├── bin/  op_api/  op_impl/  op_proto/  scripts/  version.info
```

editable 安装下 Python 直接从源码树加载，编译产物就地更新。运行时由 `vllm_ascend/utils.py` 把该路径 prepend 到 `ASCEND_CUSTOM_OPP_PATH`。

## 生效

**重启进程**才会加载新算子（Python 启动时才加载算子和 `.so`）：

```bash
pgrep -af "vllm serve"     # 先确认进程归属，共享机器上不要 kill 别人的
```

## 验证

```bash
VENDOR="$VLLM_SRC/vllm_ascend/_cann_ops_custom/vendors/custom_transformer"

# 1) 产物时间戳（应为刚才编译时间）
stat "$VENDOR/version.info"
find "$VENDOR" -name '*.so' -newermt '-30 minutes' | head

# 1b) 直接确认「改的那个算子」被重编（最有力的证据；<soc> 为家族级值，如 ascend910b）
OP=<算子名>
find "$VENDOR/op_impl/ai_core/tbe/kernel/<soc>/$OP" -newermt '-30 minutes' | head
stat "$VENDOR/op_impl/ai_core/tbe/kernel/config/<soc>/$OP.json"

# 2) 进程实际加载了 vendor 库（需要目标进程在跑；没有就跳过这层）
PID=$(pgrep -f "vllm serve" | head -1)
[ -n "$PID" ] && cat /proc/$PID/maps 2>/dev/null | grep -m3 custom_transformer

# 3) 功能冒烟
python -c "from importlib.metadata import version; print(version('vllm_ascend'))"
# 单测：先 ls tests/ut/<域>/ 确认有对应用例，再 pytest -sv tests/ut/<域>/<用例>.py
#       （不是每个算子都有现成用例，没有就自己构造最小调用）
# 端到端：起 vllm serve 后发一个 /v1/chat/completions 请求
```

## 注意

- `--no-deps` 必带，否则 pip 会尝试重装依赖。
- `COMPILE_CUSTOM_KERNELS` 未设置时等价于 `1`（代码默认值），不要因为 `echo` 为空就以为关闭。
- **只改 `.py` 不用编译**：重启进程即可生效。
- `csrc/third_party/catlass` 是 submodule，缺失时 `build_aclnn.sh` 会自动尝试 `git submodule update --init --recursive`。容器内 GitHub 可能不通，失败见 `troubleshooting.md`。该脚本还会往 `/root/.gitconfig` 写一条 `safe.directory`（无害副作用）。
- 这些输出是正常提示不是错误：`Can't uninstall 'vllm_ascend'. No files were found to uninstall.`、`ERROR: Pipe to stdout was broken`（由 `pip show ... 接 head` 截断管道导致）。
- 编译报错找不到编译器时补：`export C_COMPILER=gcc CXX_COMPILER=g++` 再重跑。
# 多机执行范围

本文件中的命令应在 target manifest 绑定的每个目标解释器/不可变容器和隔离源码中执行。所有目标校验候选源码 hash，分别核验 SOC、CANN、Python/torch ABI 后构建，产物保存在目标独立 runtime/或隔离安装前缀；默认逐目标编译。逐目标记录构建产物、实际 worker 加载路径/hash、集成精度和恢复材料，全体完成后才提交测量。不能仅凭 head 节点的 pip/import、产物或 maps 推断其他节点采用；失败则恢复全目标 best，未知状态阻止交付。详细目标计划见 Kernel `multi_node.md`。
