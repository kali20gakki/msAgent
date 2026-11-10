"""域槽位包（v7 S1-5：day-one schema，本轮不接域——零执行体）。

多域调优的委托面先冻结契约、后接执行：调起侧（脊柱）与接收侧（域 agent）
共享的委托封套 schema 在 :mod:`.handoff`，五个字段组各答一个问题（在哪干／
拿什么负载说话／从哪起步／有没有同构参考／按什么口径判好坏——设计档 §8）。

槽位名（S4a-7 接线窗启用，此处只声明词表）：

* ``framework`` — 框架补丁域（vllm-ascend 侧的框架级改动）
* ``serving`` — 服役配置域（flags/env/起服配方）
* ``quant`` — 量化域

**v1 单域运行**（kernel 域即现役算子调优弧）不经本包——本包是「域接入」的
接口位（开发计划 §7.4 照录：域接入候令另排段，S1-5 schema＋S4a-7 槽位即其
接口）。SWEEP 槽位不在本包（设计档 §4.4 留存规格，回归三触发后插回）。
"""

from msagent.tuner_orchestrator.domains.handoff import (
    DOMAIN_HANDOFF_GROUPS,
    validate_domain_handoff,
)

__all__ = [
    "DOMAIN_HANDOFF_GROUPS",
    "DOMAIN_SLOT_NAMES",
    "validate_domain_handoff",
]

# 域槽位词表：S4a-7 接线窗的键控位（现零执行体——声明先于使用，接口才不漂移）
DOMAIN_SLOT_NAMES = ("framework", "serving", "quant")
