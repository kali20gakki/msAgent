# 模型中的算子载体与回退

| 来源/载体 | 集成操作 | 生效证据与恢复 |
|---|---|---|
| vLLM/vllm-ascend Python wrapper | 改隔离源码副本，显式使该副本进入服务 import 路径，重启本次服务 | 实际 module.__file__、源码 hash、调用/注册链和输出；恢复上一 best 文件与 import/env |
| Triton-Ascend | 修改下游工程中实际 @triton.jit 定义及必要调用点，使用本次 TRITON_CACHE_DIR，重启后真实请求触发 JIT | 源码 hash、实际 JIT key/编译版本/设备、无 fallback 的执行证据；恢复源码与 cache/加载路径，不清共享缓存 |
| vllm-ascend csrc / AscendC | 按 ascend-op-rebuild 核对本版本工程脚本，例如 csrc/build_aclnn.sh 的实际签名；将新产物放隔离副本的 _cann_ops_custom/vendors，显式加载 | 构建日志、产物 hash、Python/torch 绑定、loader/maps 与实际调用；保存并恢复上一 best 的源码、二进制和 env。不能整树 checkout |
| CANN 内置或独立 AscendC | 仅使用已授权的配套版本源码，按 ascend-op-rebuild 单算子构建并隔离安装，以 ASCEND_CUSTOM_OPP_PATH/LD_LIBRARY_PATH 等本版本机制注入 | 明确实际 kernel/lib 路径、hash 和调用链；恢复隔离安装/变量与上次载体。系统 libopapi/opp 全局覆盖不属默认权限 |
| CATLASS / SHMEM / TileLang / PyPTO | 按实际工程和本机后端探测，明确生成/编译/缓存/通信载体与接口 | 不能一律假定“改源码即生效”；记录生成件、ABI、加载与卡/rank 归属。缺构建链报缺项 |

构建、加载与验证用同一实现指纹。编译失败、JIT 207000/Custom hand fail、错误 fallback、ABI/绑定错配时先排环境与实现，不做性能归因。系统升级或全局安装不能由技能自动扩权。

回退只恢复本次记账的具体文件、新建件、载体和变量，不能丢已有用户改动或先前累计优化。恢复后重新加载并验证 hash、正确性和服务请求；必要时同口径复测，不能以恢复命令成功当已恢复行为。
