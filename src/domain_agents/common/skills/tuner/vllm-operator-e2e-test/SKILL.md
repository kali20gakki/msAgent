---
name: vllm-operator-e2e-test
description: 将已调优的算子集成到隔离 vLLM-Ascend 模型，核验编译载体与实际加载，并对集成后的 wrapper/dispatch 做单算子精度和性能回归。用于整网复验前的算子回灌验证。
---

# 算子回灌与集成验证

输入：通过独立参考精度验证的算子 best、真实 shape/dtype/stride、累计 diff、工程/版本、隔离模型副本、基线源码/载体及回退方法。输出：redeploy 日志、累计变更与 hash、构建/加载证据、集成后的算子验证和恢复记录。

多机时以上输入/输出均须带目标映射（host、不可变容器 ID、服务实例/rank、解释器、物理卡与运行时设备号、源码/安装前缀）。用相同候选源码逐目标应用和校验；不同 ABI/SOC 环境分别编译，Triton 每目标使用隔离 cache。所有受影响目标分发/构建完成后，使用现有部署/释放接口重启相应模型实例，逐实例证明加载 hash/JIT key、wrapper/dispatch 无 fallback，并验证全集算子精度。Kernel 支持库的多目标测试和 target_manifest 可以作为算子证据，但其中的探针进程不替代模型 worker 的采用证明。

仅全体目标通过集成门禁才可提交整网性能复验；collective 算子由包含全部参与 rank 的 harness 建立通信组并同步计时，不把 head 的时延或各 rank 之和当整网时延。任一目标失败或状态未知，停止后续测量，逐目标恢复上一 model_best 的累计源码、编译载体、加载环境与服务实例并验证。保留完成/失败/未知目标的恢复账，未确认全体恢复前禁止宣称恢复完成或提交采用。此流程只调用现有 profiler/AISBench 接口，不改其实现。

完整模型 E2E 顺序和循环在 kernel/agent.md。模型部署与释放用 vllm-model-service 的共享 model_service CLI，整网性能复测用 aisbench-model-benchmark（整网精度不在 kernel 角色测量范围），整网 profiling 采集分析由 profile-agent 子代理执行，汇总用 tuning-evidence-report；本技能不执行这些流程，不定义模型目标/停止阈值。

## 1. 准备集成与恢复

核对 comparison.md 对应源码与当前选中 best，确认真实用例和参考。保存模型当前 best 的源码/新建件/二进制/加载路径/环境/cache 账及 hash，只在授权工作区操作。不用 git reset --hard、git clean 或整树 checkout 覆盖已有改动。将累计 diff 与目标路径核对后应用，不只复制最后一次候选；范围内普通回灌按既有授权执行。

## 2. 按载体回灌并确认生效

具体路径见 [载体与回退](references/triton-redeploy-vllm.md)。Python 核实际 import；Triton 在本次私有 cache、新进程触发 JIT；AscendC/C++ 用 ascend-op-rebuild 对应工程构建隔离载体并核绑定/动态加载。构建退出 0、mtime 新、进程存活都不能单独证明候选在跑。记录源码、构建件与实际 loaded 实现 hash，拒绝旧缓存/旧包/fallback 偷换实现。

scripts/check_triton_cache.py 用于检查缓存：--clean 会清多个用户缓存目录，不能在共享/租借环境盲用。优先服务启动前设置本次独立 TRITON_CACHE_DIR；需要清理时仅处理能证明归属且在授权范围的具体路径，保留原始实现恢复条件。

## 3. 集成后的算子验证

不能用“优化工程里已过测试”替代模型副本里的实际 wrapper/dispatch：

1. 从实际模型调用提取 TopN 高频、边界 shape/dtype/stride/layout、设备/rank、流和参数，核对签名、注册、加载与 fallback。
2. 将独立 CPU/可信原始实现与集成后算子喂相同输入，覆盖不同数据、重复输入变化、非默认流、对齐/非连续、zero/max/NaN/Inf 和适用的并发情形。参考不能再调用同一 candidate。
3. 按工程/任务明确的逐 dtype 容差、整数精确规则、异常位型一致性和全集用例判定；不以通用 cosine 或 MAE 单指标覆盖正式标准。检查掩码/跳过分支真实执行，记录基线已有失败。覆盖不足使用 operator-accuracy-suite-generator 和 compare-result-analyzer。
4. 精度通过才执行集成后 microbench；同 shape/设备/计时范围、排除预热/JIT、重复取分布/中位数，核对 wrapper 与纯 kernel 的时间边界及逐 case 回退。需要网格时用 operator-performance-suite-generator。
5. 保存命令、参考/hash、源码/载体 hash、逐 case 误差与性能、返回码和日志，明确是单算子结果，不能标成整网精度/收益。

编译/生效/精度失败停止性能测量，保存证据并恢复上一 best 的源码和载体，重新加载/冒烟/精度核对后再交回角色决定修复或换候选。只有集成验证通过，角色才进入整网 Q 复验。
