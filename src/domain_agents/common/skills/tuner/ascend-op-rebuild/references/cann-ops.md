# 链路 B：CANN 算子库（ops-nn / ops-transformer / ops-math / ops-cv）

## 定位源码树

仓库已在容器里时：`git rev-parse --show-toplevel` 就是它。没有克隆过时获取（容器内一般可访问 gitcode.com）：

### 第 0 步（推荐）：防呆脚本一键探测

```bash
python3 <skill_dir>/scripts/resolve_cann_version.py --remote --repo ops-transformer
```

一次完成：本机 CANN 版本读取 → 芯片/两粒度 soc 识别 → 远程分支匹配（精确匹配直接给出；仅主.次版本相同时标记 `needs_confirm` 须与用户确认；无匹配则非零退出并列出可用分支）。加 `--json` 可直接落盘到 `scope.json`。网络不可用时去掉 `--remote` 只读本机信息，分支按第 2 步手工匹配。

### 第 1 步：读取本机 CANN 版本（禁止凭印象写死版本号）

```bash
# ASCEND_HOME_PATH 未设置时先按序探测 source（不同安装形态路径不同）
[ -n "$ASCEND_HOME_PATH" ] || source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null \
  || source /usr/local/Ascend/cann/set_env.sh 2>/dev/null

cat "$ASCEND_HOME_PATH"/*-linux/ascend_toolkit_install.info 2>/dev/null | grep -E '^version|^path'
# 输出示例：version=9.1.0 / path=/usr/local/Ascend/cann-9.1.0 → CANN_VERSION=9.1.0
```

### 第 2 步：克隆与本机版本配套的分支

分支名 = 第 1 步读到的 CANN_VERSION（如 `9.1.0` → `-b 9.1.0`），**不要用 master**：

```bash
git clone -b <CANN_VERSION> https://gitcode.com/cann/ops-transformer.git
cd ops-transformer
git log -1 --format='%H'   # 记录 commit
```

- 其余库同理，按 SKILL.md 第 1 步判断的仓选 URL：`ops-nn` / `ops-math` / `ops-cv`
- 建议克隆到调优工作目录下（如 `<workdir>/cann-src/`），避免污染 cwd
- **分支不存在时**：`git ls-remote --heads https://gitcode.com/cann/ops-transformer.git` 列出可用版本分支，选与本地版本最接近的候选并向用户确认后再用——版本不配套会编译失败或运行时不兼容

### Agent 自动获取（Tuner G 阶段准入）

经用户确认成本后执行上述流程，repo url / 分支 / commit 记入 `tuning_artifacts/<op>/scope.json`，供复现与回滚；用户已提供源码仓路径时优先用用户的（同样记录 commit）。克隆失败则该候选只出建议不修改。

## 前置依赖（首次编译必做）

`build.sh` 会检查 `pigz >= 2.4` 和 `dos2unix`，缺失时直接退出：

```
 Missing dependencies:
 - dos2unix
 - pigz (required: >= 2.4)
 Please run: bash install_deps.sh
```

仓库自带的 `install_deps.sh` 是**交互式**的（会 `read` 确认）且调用 `sudo`，在容器里非交互执行会被跳过。直接用 apt（实测可用）：

```bash
apt-get update -qq && apt-get install -y pigz dos2unix
which pigz dos2unix    # 验证
```

无 root 权限时用 `sudo` 或请管理员安装后再继续。

## 编译

```bash
# 未设置 ASCEND_HOME_PATH 时先探测 source（见"定位源码树"第 1 步）
bash build.sh --pkg --soc=<家族级soc> --ops=<算子名> -j16   # 只编改动的算子（快，推荐）
bash build.sh --pkg --soc=<家族级soc> -j16                  # 整库（慢，出完整包）
# 家族级 soc 按本机芯片取值（见 SKILL.md 第 2 步映射表），如 A2 → ascend910b
```

- `--soc` 用**家族级**值（不带型号后缀）：A2（910B*）→ `ascend910b`，A3 → `ascend910_93`，950 → `ascend950`
- `--vendor_name=<名字>` 可指定厂商名，默认 `custom`
- 产物：`build_out/cann-ops-<lib>-<vendor>_linux-<arch>.run`，例如 `cann-ops-transformer-custom_linux-aarch64.run`
- 首次编译会联网拉 `opbase`、`ops-tensor` 等依赖（CANN 9.1.0 起需要；离线用 `--cann_3rd_lib_path=<dir>`）
- 耗时（实测，ops-nn `add_example`）：首次约 6 分钟（含依赖拉取），改动后增量约 2 分钟

## 安装

### 方式 1（默认推荐）：隔离安装，不污染全局 opp/vendors

```bash
./build_out/cann-ops-transformer-custom_linux-$(uname -m).run --install-path=/opt/myops
```

目标进程（如 `vllm serve`）须在注入了以下环境变量的 shell 中启动：

```bash
export ASCEND_CUSTOM_OPP_PATH=/opt/myops/vendors/<vendor>_<lib>:${ASCEND_CUSTOM_OPP_PATH:-}
export LD_LIBRARY_PATH=/opt/myops/vendors/<vendor>_<lib>/op_api/lib:${LD_LIBRARY_PATH}
```

- 共享集群优先此方式：生效范围收敛到目标进程，**回退只需删目录 + 去掉环境变量**，不影响其他用户/进程
- Tuner 回灌（O 阶段）默认走此方式：环境变量注入 serve 命令，baseline 侧不注入——两侧仅差新算子产物，口径可控

### 方式 2：全局安装（影响该环境所有进程，改前须用户确认）

```bash
./build_out/cann-ops-transformer-custom_linux-$(uname -m).run --quiet
```

- 默认安装位置：`${ASCEND_HOME_PATH}/opp/vendors/<vendor>_<lib>/`（如 `custom_transformer`、`custom_nn`）
- 实测：安装成功后 `config.ini` 变为 `load_priority=<vendor>_<lib>,<原有项>`（新装的排最前）
- 自定义算子包**优先级高于内置 CANN 包**，同名 OpType 可覆盖
- 多个 vendor 同名算子由 `opp/vendors/config.ini` 的 `load_priority=<v1>,<v2>` 决定，越靠前越高
- **安装前先备份 `config.ini`**：该方式回退要手动删 `vendors/<vendor>_<lib>` 目录并恢复 `config.ini`

## 生效（vllm v1 多进程架构，重要实战经验）

### 注入方式：裸 env 前缀竞态不可靠，用 sitecustomize 确定性注入

**实战教训**（2026-09-11 GroupedMatmul 链路验证）：直接在 serve 命令前缀
`ASCEND_CUSTOM_OPP_PATH=... LD_LIBRARY_PATH=...` 对 vllm v1 的 worker 进程**竞态不可靠**——
变量在 EngineCore spawn 链路中可能被移除（同配置多次重启，worker 时而拿到时而拿不到）。
opapi 库经 `LD_LIBRARY_PATH` 能到 worker，但 `ASCEND_CUSTOM_OPP_PATH` 会丢。

**确定性方案：sitecustomize 注入**（每个 Python 进程解释器启动即生效，早于一切 CANN 初始化）：

```python
# <workdir>/inject/sitecustomize.py — 仅在标记进程树内激活
import os
if os.environ.get("OP_INJECT_MARKER"):  # serve 启动 shell 里 export 该标记
    prefix = os.environ["OP_INJECT_PREFIX"]  # 隔离安装的 vendors/<vendor>_<lib> 路径
    os.environ["ASCEND_CUSTOM_OPP_PATH"] = (
        prefix + ":" + os.environ.get("ASCEND_CUSTOM_OPP_PATH", ""))
    os.environ["LD_LIBRARY_PATH"] = (
        prefix + "/op_api/lib:" + os.environ.get("LD_LIBRARY_PATH", ""))
```

```bash
# serve 启动：标记 + PYTHONPATH 指向 sitecustomize 所在目录
OP_INJECT_MARKER=1 OP_INJECT_PREFIX=/data1/workdir/cann-op-install/vendors/<vendor>_<lib> \
PYTHONPATH=/data1/workdir/inject:$PYTHONPATH \
setsid nohup vllm serve ... > serve.log 2>&1 < /dev/null &
echo $! > serve.pid   # PID 文件管理，见 SKILL.md 关键纪律
```

> 验证状态：OPP 路径腿已实战确认可达 worker exec-env；LD_LIBRARY_PATH 腿未及完整端到端验证
> （该次实验中断），使用时按下方三层验证确认后再采信。

### 生效验证三层（升级版）

1. **worker 内存映射**：`grep <vendor> /proc/<worker_pid>/maps`——注意看到 opapi 库**不等于**
   tiling/kernel 都生效（tiling 库可能仍解析自 CANN 内置），须确认两条路径的库都来自注入目录
2. **CANN slog 特征值对照（最强证据）**：取证轮给 serve 加
   `ASCEND_GLOBAL_LOG_LEVEL=1 ASCEND_SLOG_PRINT_TO_STDOUT=1`，从日志抓修改前后的可区分特征
   （如 tiling 参数值 stock=256 / patched=128），发真实请求后计数对照
3. **功能冒烟**：首轮 golden 请求无异常、completed=发送数

**取证与测速必须分轮**：`ASCEND_GLOBAL_LOG_LEVEL=1` 在压测期间可产生 **19GB+ 日志**（实测），
I/O 会把吞吐拖到正常值的 1/5（74 vs 345 tok/s）——取证轮取证后即停，性能轮必须用干净服务。

**注意**：`/proc/<pid>/environ` 只是 exec 时刻快照，spawn 后 setenv 的变化不反映，**不能作为
生效/未生效的判据**，只能作参考。

### 单进程/直调场景（非 vllm 服务）

图模式靠 `ASCEND_CUSTOM_OPP_PATH` / `opp/vendors` 查找；单算子 aclnn 还需要动态库路径：

```bash
export LD_LIBRARY_PATH=${ASCEND_HOME_PATH}/opp/vendors/<vendor>_<lib>/op_api/lib:${LD_LIBRARY_PATH}
```

## 验证

```bash
VENDOR_DIR=${ASCEND_HOME_PATH}/opp/vendors/<vendor>_<lib>

# 1) 部署与优先级
grep load_priority ${ASCEND_HOME_PATH}/opp/vendors/config.ini

# 2) kernel 二进制时间戳（应为刚才编译）
stat $VENDOR_DIR/op_impl/ai_core/tbe/kernel/<家族级soc>   # 按本机芯片取值，如 ascend910b

# 3) 官方 example / 单测（实测可跑通；共享机器先挑空闲卡）
export ASCEND_RT_VISIBLE_DEVICES=0
bash build.sh --run_example <算子名> eager cust --vendor_name=<vendor>
#    改 kernel 行为后重编重装再跑，输出应随之变化——这是「新算子生效」最直接的证据
#    （实测：add_example 把 Add 改成 Mul 后，结果从 2.0 变 1.0）

# 4) 进程实际加载
PID=$(pgrep -f <目标进程> | head -1)
cat /proc/$PID/maps | grep -m3 <vendor>
```

## 注意

- **不支持卸载**（ops-transformer 官方说明）：回退要手动删 `vendors/<vendor>_<lib>` 目录，并清理 `config.ini` 里的 `load_priority` 项。**安装前先备份 config.ini**。
- `config.ini` 权限随环境而异（实测为 750）；跨用户调用报 `Can not open file: .../opp/vendors/config.ini` 时，`chmod 644`。
- 源码分支/tag 必须与 CANN 版本配套，不要用 master。
- 整包替换（把改动合进内置算子库）：`./cann-<soc>_ops-transformer_<ver>_linux-<arch>.run --full --install-path=/usr/local/Ascend`。
- 编译报错先看 `build_out` 下的日志和 `build.sh` 输出尾部，再对照 `troubleshooting.md`。
# 多机执行范围

以下 CANN/OPP 构建与安装命令按目标清单逐节点、逐不可变容器执行。先核对各目标配套版本、SOC 和 ABI，在授权隔离源码上应用相同候选，按目标分别构建并隔离安装；ASCEND_CUSTOM_OPP_PATH/loader 优先级以每个实际 worker 的环境及加载证据为准。同路径字符串不表示共享 OPP，也不能由 head 的成功外推。保存逐目标 best 载体和变量，全部目标集成精度/加载门禁通过才测量；任一失败恢复全部已触碰目标并复验，未知状态阻止采用。禁止默认覆盖各节点系统级 OPP。
