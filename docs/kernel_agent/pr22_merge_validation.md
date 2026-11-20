# PR #22 本地合并说明

目标基线：`tuner-multi-device` 的 `8d182ff`。
合入来源：`refs/merge-requests/22/head` 的 `af03d79`。

PR 基于多机分支 rebase 前的历史，共同祖先为 `0aaf1e6`。合并保留两个父提交，
不将旧版相位机重新引入当前流程。

## 冲突处理

- 保留当前统一域链：BASELINE → DOMAIN_KERNEL，Kernel 与后续域共用
  YIELD／SPAWN／COLLECT／CONTROL 生命周期。
- 保留 Kernel 中断记账、检查点及多目标恢复复验、profile-agent 子代理和调用预算。
- 保留 SSH／Docker 模型生命周期、全服务图健康检查、AISBench 入口及测量身份校验。
- 保留已有 OptiX 单机准备、冻结 benchmark、交付转换及 hyperparam 登记；去掉
  自动合并产生的重复 hyperparam 字典项。
- 合入 PR 新增的 `pd_baseline.py`、`pd_delta.py` 及其两个测试文件。

PR 的两个 OptiX 提交共涉及 19 个路径。合并结果中 16 个路径内容与 PR 相同，
其余三个为登记表及其测试，按当前 Kernel 已进域链的行为保留。
相对目标基线，产品代码仅新增两个 PD 辅助模块，没有回退或删除现有实现。

## 能力边界

PR 增加了 PD 冻结配方与资源校验、逐服务参数差异提取，以及同一 benchmark
下输出 token 吞吐收益计算。这些函数目前没有接入 `optix.prepare` 和
`optix.delivery` 的生产调用链；`prepare` 仍明确拒绝多节点 grant。
因此本次合并不构成完整的多机超参寻优支持，多机完整编排仍需
`--skip-domains hyperparam`。后续打通该链路需要单独实现及验收。

验证不调用真实 LLM、SSH、Docker 或 NPU，不能替代目标服务器验收。

## 本地验证

- 相关回归：188 passed、1 skipped，覆盖 OptiX、PD 辅助函数、多机部署、
  Kernel 多目标执行、任务书、域链与谓词。
- 全套 `tests`：1757 passed、21 skipped、12 failed，601 subtests passed。
  五项失败为已有 Windows 存储路径／符号链接／并发权限问题；另七项源于
  本机可用磁盘约 17GB，低于健康采样的 20GB 告警线。
- 使用合并前 `8d182ff` 的独立源码副本核对上述失败；未改动相关源码和测试。
- 测试使用锁定 Claude SDK 0.2.182 的 Python 源码及 pytest-asyncio 1.3.0，
  依赖放在忽略的 artifacts 下；没有改动全局环境或运行真实模型。
- Git 冲突标记及差异空白检查通过。
