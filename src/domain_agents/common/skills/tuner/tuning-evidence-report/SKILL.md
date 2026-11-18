---
name: tuning-evidence-report
description: 汇总算子性能、集成精度、模型精度和模型性能四级证据，报告累计及增量收益、回退与限制。用于优化轮次和最终交付的证据整理，不执行服务或实验。
---

# 优化证据报告

输入：original/model_best/candidate 身份、版本/源码/载体 hash、口径、算子 comparison、集成验证、模型 perf 原始件及每轮决策（kernel 角色不测整网精度，该层如实标注未测，不编造 golden 证据）。输出：可追溯 Markdown/JSON 摘要。测量、保留和停止由调用角色决定；此技能不重新执行实验或批准结果。

逐层记录：算子基线与候选精度/性能 → 回灌后实际 wrapper/dispatch 对齐 → 模型精度（未测时如实标注）→ 模型吞吐/延迟。每项给路径、字段、实现与计时范围，缺项写未测/未知，生成脚本或退出码不算证据。

模型收益同时报相对 original 的累计值与相对上一 model_best 的本轮增量，保存双侧样本、中位数、噪声/漂移、目标和 SLO。吞吐改善百分比为 `(candidate/base-1)*100`；时延降幅为 `(base-candidate)/base*100`，与 speedup 不混用。不累加各轮百分比，不以 Amdahl/MFU 估计冒充整网测量。

记录每轮 keep/rollback/invalid、理由、恢复验证、负结果、领域外问题及真实停止原因；部分成功与目标达成分开。引用 iteration_log 和私有工作账，不创造域协议顶层字段。

最终生成 final_report.md，frontmatter 记录 stop_reason、based_on_round，正文按五部分组织：整网瓶颈/影响/置信度；profiling 的 rank、stream、时间与占比证据；热点准入表（shape/dtype、Bound、来源、缺口、排除理由）；算子每轮机制/精度/性能/回退与上板或仿真模式；模型 original/best/candidate 双锚、吞吐、TTFT/TPOT/ITL、累计/增量、噪声、SLO 和未测项（整网精度未测时如实标注，不以健康/冒烟或算子精度冒充）。最后注明交付实现、累计文件和恢复验证引用。

## 辅助渲染器的适用口径

scripts/e2e_projection_report.py 供 Python report.projection 和报告生成使用，输入 CLI 用 --help 核对。它默认按 20ms TTFT/5% 噪声及吞吐/TPOT 规则生成判语，**不能作为角色目标判定器**。仅在本次明确采用该口径且输入量纲匹配时使用，并显式传 --ttft-limit-ms/--noise-band-pct。未声明 TTFT 限制、采用其他目标/单位或存在 TPOT SLO 时直接按上述证据生成报告，不为调用此脚本编造阈值。

所有角色自测标记为 claim。当前 kernel 外层没有独立复测，不能写“框架终审通过”；通用域流程另有独立测量时也必须引用实际账本，不把交付验账或 SDK completed 当 KEEP。
