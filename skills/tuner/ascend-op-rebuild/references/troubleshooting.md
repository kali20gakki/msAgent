# 常见报错与处理

| 现象 | 原因 | 处理 |
| --- | --- | --- |
| `ASCEND_HOME_PATH` 为空 / 找不到头文件 | 没生效 CANN 环境 | 按序探测 source：`/usr/local/Ascend/ascend-toolkit/set_env.sh` → `/usr/local/Ascend/cann/set_env.sh` |
| `Unable to recognize chip name ... please manually set env SOC_VERSION` | npu-smi 没有 Chip Name 字段 | 手动 `export SOC_VERSION=<带后缀soc>`（按本机芯片查 SKILL.md 第 2 步映射表，如 A2 → `ascend910b1`） |
| `Missing dependencies: dos2unix / pigz` | 首次编译缺打包工具；`install_deps.sh` 是交互式的，非交互会跳过 | `apt-get update -qq && apt-get install -y pigz dos2unix` |
| 编译秒结束、没编任何算子 | `COMPILE_CUSTOM_KERNELS=0`（注意：未设置等价于 1，不要看 `echo` 为空就误判） | `export COMPILE_CUSTOM_KERNELS=1` 后重跑 |
| `Can't uninstall 'vllm_ascend'. No files were found to uninstall.` | editable 安装的正常提示 | 忽略 |
| `ERROR: Pipe to stdout was broken` | `pip show` 的输出被 `head` 截断 | 忽略 |
| 编译报错找不到编译器 | 编译器未被识别 | `export C_COMPILER=gcc CXX_COMPILER=g++` 后重跑 |
| catlass submodule 缺失 / fetch 失败 | 容器内访问不了 GitHub | 在能联网的机器拉好 `csrc/third_party/catlass` 后拷入，或请用户提供 |
| `Can not open file: .../opp/vendors/config.ini` | 权限限制（实测 750） | `chmod 644 ${ASCEND_HOME_PATH}/opp/vendors/config.ini` |
| `git status` 干净但用户说"改过了" | 改动没落进这棵源码树（别的 checkout / 容器 / 没保存） | **先问用户**，不要编译：否则增量编译无改动、验证假成功 |
| 编译成功但行为没变 | 进程没重启，或没走新路径 | 重启进程；确认 `/proc/<pid>/maps` 里是新库 |
| CANN `build.sh` 报版本不匹配 | 源码分支与已装 CANN 不配套 | 读 `ascend_toolkit_install.info` 的 version，切到同名分支/tag（见 cann-ops.md 第 1 步） |
| `build.sh --ops=<算子>` 报找不到算子 | 算子名写错，或不在该仓 | `ls` 仓根目录确认算子目录名 |
| 编译中途磁盘不足 | 中间产物较大 | 清理 `csrc/build`、`build_out` 后重编 |
| 自定义算子包安装时报已存在 | 重复安装 | 先删旧 `vendors/<vendor>_<lib>` 再装，或直接重装覆盖 |
| **agent/工具进程被自己 kill** | one-shot 任务文本在进程 argv（含 "vllm serve" 等字样），`ps aux \| grep vllm \| kill` / `pkill -f vllm` 模式匹配到自身（实战：agent 主体被杀，任务中断） | **禁用模式扫杀**；用 PID 文件（`kill $(cat serve.pid)`）；清理他人进程先 `ps -o pid,cmd -p <pid>` 核实归属再按精确 PID kill |
| **worker 进程拿不到注入的环境变量** | vllm v1 多进程 spawn 链路会移除 env（竞态，时灵时不灵） | sitecustomize 确定性注入（见 cann-ops.md §生效）；判据用 worker maps + slog 特征值，**不要用 `/proc/environ`**（exec 时刻快照） |
| **压测吞吐异常低（如掉到正常 1/5）** | 取证用的 `ASCEND_GLOBAL_LOG_LEVEL=1` 在压测期间写出 19GB+ 日志，I/O 拖垮服务（实测 74 vs 345 tok/s） | 取证轮与性能轮服务分离：取证完即重启干净服务再测性能 |
| **微基准数值跨会话漂移（实测 −17%）** | 邻卡负载/时钟等环境态变化 | 修改前后对比必须同会话 A/B；跨会话绝对值只作记录 |
| **服务端口起不来 / bench 打到别人的模型** | 共享机器端口被外部服务抢占（实测 8000 被占） | 启动前 `ss -tln` 检查端口归属；被占则换端口并让 bench 命令指向实际端口；冒烟时核对返回的 served-model-name |
| **worker 报 `from acl.rt import ... ModuleNotFoundError`、WorkerProc 全灭，但主进程/APIServer 正常** | sitecustomize 注入时 `env PYTHONPATH=dir:\$PYTHONPATH` 的 `\$` 转义使 env 收到字面文本，原 PYTHONPATH（含 CANN acl python 包唯一注册路径）被覆盖；主进程不 import acl 故故障点后移，极具迷惑性（实测） | PYTHONPATH 在脚本 shell 内 `export` 保留原值（`export PYTHONPATH=/inject/dir:$PYTHONPATH`），不要用 `env VAR=\$VAR` 内联转义 |
| **注入方案互相遮蔽 / 生效时灵时不灵** | 系统 site-packages 与 inject 目录存在双份 sitecustomize.py（多会话残留），加载顺序不确定 | 收敛单源：统一用 inject 目录 + marker 方案；历史系统级残留备份后删除；排查时 `find / -name sitecustomize.py` 全局清点 |

## 诊断顺序

1. 读编译日志尾部 50 行（vllm 链路日志在执行目录的 `vllm-ascend-build.log`；CANN 链路看 `build.sh` 输出和 `build_out` 下日志）
2. 对照上表
3. 确认环境三件套：`ASCEND_HOME_PATH`、`SOC_VERSION`、`COMPILE_CUSTOM_KERNELS`
4. 确认产物时间戳确实是新的（`stat` / `find -newermt`）
5. 确认目标进程已重启，且 `/proc/<pid>/maps` 里有新库
