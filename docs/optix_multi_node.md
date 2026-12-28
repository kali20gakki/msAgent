# OptiX 服务参数寻优

Hyperparam 通过 OptiX 域入口执行单机混部、单机 PD 和双机 PD。环境变量、候选格式和联调要点见 [OptiX 接入说明](../src/domain_agents/optix/README.md)。

PD 的服务及端口由 Tuner 部署计划提供。候选按服务 ID 提交启动参数、环境变量及配卡差异；TP／DP 必须与该服务的配卡匹配。Agent 按知识库生成候选，Tuner 的服务管理器和 AISBench 执行每次试验。需要 DP RPC 端口的候选使用主流程预留的端口。

试验记录见域工作区的 `trials/`。候选独立复测通过后，接入层写入提案和重放差异，供 Tuner 按既有协议验收。历史 PD 运行若留有 `tuner-pd-inflight.json`，需先由运行方确认停服并清理残留资源，再解除标记。
