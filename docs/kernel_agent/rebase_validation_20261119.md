# 多机分支与编排器集成验证

本次将多机分支 rebase 到编排器提交 `114239337ee7cb96063875ac991193c1d6b972ee`，保留已有 SSH／Docker 模型部署、AISBench 公开入口测试、多目标算子源码分发／编译／回灌，以及编排 profiling 退役行为。

## 集成调整

- 保留上游 OptiX `hyperparam` 角色、统一域状态机、Kernel 中断与检查点续跑机制。Kernel 入口为 `DOMAIN_KERNEL`，基线完成后直接进入该域。
- 保留 Kernel 原生 profile-agent 子代理与调用预算；不修改 AISBench 或 profiler provider 的实现。
- 多目标计划的运行文件位于目标命名空间，检查点只直接保存控制端源码、scratch 和 evidence 中的目标快照。每个已完成多目标测试轮发布检查点；回滚未知时不发布。续跑须重新分发选中版本、恢复全部目标运行文件，并通过生效与正确性校验。
- 对齐旧相位断言；随编排 profiling 执行器一起删除其新增专用用例，保留角色自管 profiling 的边界测试。

## 离线结果

使用项目锁定 Claude SDK `0.2.182` 的类型和模拟后端测试；没有调用真实 LLM、SSH 服务器或 NPU。

全套 `tests`：**1759 passed、21 skipped、5 failed，601 subtests passed**。5 个失败全部位于 `tests/tuner/core/test_storage_layout.py`：三个 Windows 路径格式断言、一个符号链接权限用例、一个并发原子替换权限用例。将同一测试及其源码从上游 `1142393` 原样提取后复测：36 passed、相同五项 failed。本次未修改该模块。

新增续跑用例验证两种情况：控制端恢复后目标仍残留未完成候选时，全部目标恢复到已选中的候选；目标不可达时续跑失败并保留待校验标记。多机测试共 16 项通过。Linux supervisor／真实 NPU 等跳过项仍需服务器验证。

## 服务器验证边界

1. Rebase 重写了分支提交历史。服务器若还保留旧版工作树，不要直接合并旧提交；先保存本地修改，在独立 checkout 中检出更新后的 `origin/tuner-multi-device`，再按项目依赖安装步骤准备环境。不要覆盖正在运行的代码。
2. 使用新的 run 目录；停在已退役 `E_PRIME_REPROFILE` 相位的旧 run 不能由新相位机续跑，原目录和证据应保留。
3. 两机 Kernel 验证时，在原启动命令上增加 `--skip-domains hyperparam`。本次接入的 OptiX 明确只接受单机 grant，尚未实现多机超参寻优。单机验证 OptiX 时按其 README 准备依赖，保留该槽位。
4. 继续通过 `e2e_config.yaml.deployment` 配置真实节点、已有 Docker 容器、服务命令、卡映射和 endpoint。此轮离线测试不能替代实际框架通信、PD connector、容器权限、NPU 编译与整网性能验收。
