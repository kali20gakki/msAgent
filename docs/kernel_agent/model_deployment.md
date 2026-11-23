# 多机模型部署

编排器与 Kernel 共用 `domain_agents.common.model_service`。旧单机 YAML 保持原路径；配置 deployment 后使用显式服务图，可表达单机容器、多机副本、分布式 worker 和 PD 分离。Kernel 部署入口已替换为共享 CLI，不再绑定 deploy-eval-v2。

配置链：e2e_config.yaml.deployment → resolved.json.deployment → 逐节点预检及容器 ID 冻结 → brief hardware.nodes / resource_grant / launch.multi_node → 共享生命周期。recipe_ref 保存完整传输、命名空间和服务定义。旧 launch.argv 只是代表计算角色，不能用它单独拉起多机服务。

模板在 `src/domain_agents/common/skills/tuner/vllm-model-service/assets/e2e_config.multi-node.example.yaml`；详细命令见相邻 SKILL.md。多机的 SSH、Docker、卡映射、端口、解释器、路径和 PD 配方显式声明。各服务完整命令可直接写入 YAML 的 services[].argv，启动脚本只是可选封装。目标环境须已有模型、框架、KV connector 和路由程序；本实现不安装这些依赖，也不自动生成各版本 PD 命令。通信程序须固定并声明全部端口，Docker 使用 host 网络或 TCP 原号映射，配方须保证回连可达。

依赖层并发启动，逐角色健康检查，最后复查全图。注册先记启动意图再发远端命令，部分失败逆序补偿；无法确认停止时保留 unknown，阻止覆盖状态。远程 PID 只在对应 namespace 解释，不写入本地 serve.pid。持久注册支持控制面重启后的停止，目标 supervisor 到期回收，Kernel launcher/collect 再兜底。状态更新有进程间互斥锁。

算子回灌由 Kernel 多目标源码/编译/分发流程完成。候选模型从冻结 recipe 复制 resolved 到 workspace，通过 candidate-resolved 仅覆盖逐服务隔离加载/cache/cwd 路径；角色、通信、模型参数和授权资源保持冻结。全图 ready 与 smoke 证明部署可用，实际代码/动态库指纹仍需 worker 侧证据。

当前 handoff 每个主机要求非空 NPU 卡，因此 CPU router 应与授权计算节点共主机。共享部署库允许独立 CPU 节点，编排 brief 会明确拒绝无法授权的独立 CPU 主机。公共 serving_flags/env 提案尚无逐角色协议，多服务部署拒绝该类变更，防止只更新代表命令。AISBench/profile-agent 未修改，服务部署不代表跨主机 profiling 已验收。

编排层只负责环境预检、模型基线和角色交付后的整网验收，不执行 profiling 采集或解析；各角色按任务自行组织画像。旧 PROFILE 检查点恢复时跳转 Kernel，并取消尚未执行的旧采集任务。

编排层使用 `aisbench-model-benchmark` 技能测量服务公开入口；Kernel 租期内部署/释放经共享 model_service，整网性能与精度由 aisbench-agent 子代理经 deploy-eval-v2 `eval_only` 测量（不同量具，判定以 Kernel D 段自测锚为基线）；deploy-eval-v2 的部署/释放能力本次不接入。多机与 PD 部署由冻结 recipe 的 endpoint 指定入口，不接受任务参数另指服务；模型路径是压测客户端可读的 tokenizer 路径，可与远端模型路径不同。编排测量前后核验全图健康、会话及进程身份，异常读数作废。每次测量的完整部署快照保留在对应原始结果目录，多轮汇总检测部署重启。环境可比性按目标节点比较，控制机负载单独标记，不冒充服务节点负载。

离线测试覆盖配置/brief、授权、SSH/Docker 封装、PD 依赖、故障补偿、失联重试、租期、候选边界和编排调用。真实 Linux 进程组测试在 Windows 跳过。框架版本、跨机通信、KV connector、NPU 和性能仍需实机验收。
