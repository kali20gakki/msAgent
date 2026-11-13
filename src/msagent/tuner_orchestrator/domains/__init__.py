"""域槽位包（SB2 域对外接口 v1：契约面三件——注册清单/brief/result）。

多域调优的委托面按 1111 契约冻结（GEAK 黑盒：brief 入/result 出、零内部
工具面、不介入内部流程）：

* :mod:`.registry` — run 侧 ``domain_plugins.json`` 装载校验（注册面：
  哪个槽位有谁、怎么调、什么形态；缺席＝零注册＝老 run 退化形）；
* :mod:`.handoff` — handoff_brief.json 的 schema 校验（§1 十段词表门，
  S1-5 五组骨架按契约落点演进）；
* :mod:`.result` — domain_result.json 的 schema 校验（§2 九段＋§3 控制面
  一致性硬规则）。

brief_id 对账与 identity_echo 比对（需要 brief 在手）归验账器（SB2-3 后续件），
不在本包的纯 schema 层。

槽位词表（注册面键控位）：

* ``framework`` — 框架补丁域（v1 链位未开——注册它会被具名拒绝，开链位须
  用户点名）
* ``serving`` — 服役配置域（v1 参考插件即此槽）
* ``quant`` — 量化域

SWEEP 槽位不在本包（裁 A＝先不建；设计档 §4.4 留存规格）。
"""

from msagent.tuner_orchestrator.domains.handoff import (
    BRIEF_SCHEMA_VERSION,
    BRIEF_TOP_LEVEL,
    validate_domain_brief,
)
from msagent.tuner_orchestrator.domains.result import (
    RESULT_SCHEMA_VERSION,
    RESULT_TOP_LEVEL,
    STATUS_VALUES,
    validate_domain_result,
)

__all__ = [
    "BRIEF_SCHEMA_VERSION",
    "BRIEF_TOP_LEVEL",
    "DOMAIN_SLOT_NAMES",
    "RESULT_SCHEMA_VERSION",
    "RESULT_TOP_LEVEL",
    "STATUS_VALUES",
    "validate_domain_brief",
    "validate_domain_result",
]

# 域槽位词表：注册清单/相位机/brief 三面的公共键控位（声明先于使用，接口才不漂移）。
# hyperparam 随 S4a-7 开放（1112 档 §8.2、v1.2 §0.2 域序）。kernel 不是域链
# 成员（不随 serving→quant→hyperparam 链位开关走），词表内但在
# registry._validate_entry 另开独立校验分支。
DOMAIN_SLOT_NAMES = ("framework", "serving", "quant", "hyperparam", "kernel")
