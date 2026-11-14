"""域 agent 登记表（代码内置）：已接入 agent 的启动方式随代码走。

**定位**：接入完成的 agent 逐条登记在 :data:`BUILTIN_AGENTS`——槽位名、
agent 标识（审计面）、argv 模板、分型、预算缺省。启动命令模板只允许三个
占位符（:data:`BRIEF_PLACEHOLDER`／:data:`RUN_ROOT_PLACEHOLDER`／
:data:`PYTHON_PLACEHOLDER`，spawn 期替换成真实路径），**不允许机器绝对
路径**——机器间差异交给装机部署环节。接入一个新 agent＝改代码（登记一条＋
接好调度与回收＋写测试），不再有运行期手工配置面。

**要不要跑某个 agent**：启动参数 ``--skip-domains`` 指定（缺省全跑、
kernel 不可跳过）；名单随 run 入库、resume 自动沿用（见 cli/coordinator）。

**老 run 兼容**：run 数据库无「跳过名单」＝当作全跳过——改造前启动的老
run 升级后续跑，行为与改造前一致（那时本来就没有外部 agent 阶段），
零数据迁移。

**形态分型**（契约 §0.1）：``propositional``（提议型——无测量设施，吃 brief
出 proposals，脊柱逐支测）／``leased``（租借型——自带实验闭环，租借期内
自跑＝黑盒内部流程，brief 带 resource_grant 段）。

**kernel 两种实现**：登记表有 kernel 条目＝外部 agent 方式（impl=agent）；
无＝内置方式（internal 冻结面，老 run resume 兼容与 A↔B 回退保留）——
切换实现＝改一次代码。

旧 ``domain_plugins.json`` 已退役不再读取；机器上的遗留文件原地保留
不清理（:func:`registry_path` 仅供运维识别）。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from msagent.tuner_orchestrator.phases import model as pm

__all__ = [
    "BRIEF_PLACEHOLDER",
    "BUILTIN_AGENTS",
    "DEFAULT_IMPL",
    "DEFAULT_LEASE_WINDOW_S",
    "DEFAULT_MIN_RUN_WINDOW_S",
    "DOMAIN_FORMS",
    "IMPL_VALUES",
    "PYTHON_PLACEHOLDER",
    "RUN_ROOT_PLACEHOLDER",
    "DomainEntry",
    "DomainRegistry",
    "MIN_RUN_WINDOW_FLOOR_S",
    "SLOT_CHAIN_ORDER",
    "builtin_registry",
    "registry_path",
]

# brief 路径占位符：invocation argv 里必须出现（替换后插件由此拿到委任状）。
BRIEF_PLACEHOLDER = "{brief}"
# run 目录占位符：需要 run 级坐标的插件（如 kernel agent 弹头的 --run-root）
RUN_ROOT_PLACEHOLDER = "{run_root}"
# 解释器占位符：替换成启动编排器的同一解释器（sys.executable）——agent
# 子进程与编排器同 venv 同 import 面；模板里不允许写死机器绝对路径
PYTHON_PLACEHOLDER = "{python}"

# 形态词表（契约 §0.1 分型开关）
DOMAIN_FORMS = ("propositional", "leased")

# 链位开放的槽位（用户三裁链按序缺省调；HYPERPARAM 随 S4a-7 开放——1112 档
# §8.2，v1.2 §0.2 域序 SERVING→QUANT→HYPERPARAM→KERNEL 末槽位）。
# framework 槽位在 DOMAIN_SLOT_NAMES 词表内、链位未开——注册它会被具名拒绝，
# 开链位须用户点名（接入指南照录）。SWEEP 占位不建（裁 A）。KERNEL 不是域链
# 成员（它是入口/出口点、不随链位开关走），不在本元组内，恒可注册。
SLOT_CHAIN_ORDER = ("serving", "quant", "hyperparam")

# 实现切换开关词表（KERNEL 槧位化方案裁⑤）：internal＝impl A（相位机内置
# 候选弧循环驱动，零外部进程）／agent＝impl B（spawn 外部 kernel agent 进程，
# 走与域相同的 handoff 契约）。缺省 internal——存量注册件不带此键即原样是
# impl A，加键不是破坏性变更。
IMPL_VALUES = ("internal", "agent")
DEFAULT_IMPL = "internal"

# 域类型缺省租约上限（契约 §3 预算账本第 3 层「域类型上限」；秒）
DEFAULT_LEASE_WINDOW_S = 14400
# 域类型缺省最小可跑窗（发车闸；秒）——契约 §3 预算账本第 4 层「全局下限 600s」
DEFAULT_MIN_RUN_WINDOW_S = 3600
# 发车闸的全局下限（GEAK_MIN_RUN_S 同款）：可支配余量小于它＝不发车保收尾窗
MIN_RUN_WINDOW_FLOOR_S = 600

# ─────────────────────────────────────────────── 代码内置登记表
# 接入完成的 agent 逐条登记于此；启动命令模板只允许三个占位符
# （{brief}/{run_root}/{python}），不允许出现机器绝对路径——路径差异交给
# 装机部署环节。要跳过某个 agent 由启动参数 --skip-domains 指定（缺省全跑），
# 名单随 run 入库、resume 自动沿用。

@dataclass(frozen=True)
class DomainEntry:
    """一个域 agent 的登记条目。

    ``entry``：agent 标识（审计与账本用，脊柱不解释它）。
    ``invocation``：argv 模板，含 :data:`BRIEF_PLACEHOLDER` 必含占位＋可选
    :data:`RUN_ROOT_PLACEHOLDER`／:data:`PYTHON_PLACEHOLDER`；spawn 期替换。
    ``form``：``propositional``／``leased``（分型开关，决定 resource_grant）。
    ``lease_window_s_default``／``min_run_window_s``：预算账本缺省。
    ``impl``：``internal``（缺省）／``agent``——KERNEL 槧位的实现切换开关。
    """

    slot: str
    entry: str
    invocation: tuple[str, ...]
    form: str
    lease_window_s_default: int = DEFAULT_LEASE_WINDOW_S
    min_run_window_s: int = DEFAULT_MIN_RUN_WINDOW_S
    impl: str = DEFAULT_IMPL


@dataclass(frozen=True)
class DomainRegistry:
    """登记表装配出的注册面（跳过名单外的已接入槽位全部在场）。

    ``slots_in_order``：按链位序（serving→quant→hyperparam）排好的在场
    域槽位——相位机按它缺省依次调（「按序缺省调」）。kernel 不在链序内
    （入口/出口点），经 ``entry_for`` 直取。空＝无域＝老 run 退化形。
    """

    entries: dict[str, DomainEntry]

    @property
    def is_active(self) -> bool:
        """出：是否有任何域注册在场（无注册＝域相位不存在、行为零变化）。"""
        return bool(self.entries)

    def slots_in_order(self) -> tuple[str, ...]:
        """出：链位序内的已注册槽位（serving→quant；未注册的链位跳过）。"""
        return tuple(s for s in SLOT_CHAIN_ORDER if s in self.entries)

    def entry_for(self, slot: str) -> DomainEntry | None:
        """入：``slot`` 槽位名。出：该槽位的注册条目（未注册为 None）。"""
        return self.entries.get(slot)


BUILTIN_AGENTS: dict[str, dict] = {
    pm.KERNEL_SLOT_KEY: {
        "entry": "kernel-agent",
        "impl": "agent",
        "form": "propositional",
        "invocation": (
            PYTHON_PLACEHOLDER,
            "-m",
            "msagent.tuner_orchestrator.domains.kernel_agent_entry",
            "--brief",
            BRIEF_PLACEHOLDER,
            "--run-root",
            RUN_ROOT_PLACEHOLDER,
        ),
    },
    "serving": {
        "entry": "serving-config-stub",
        "form": "propositional",
        "invocation": (
            PYTHON_PLACEHOLDER,
            "-m",
            "msagent.tuner_orchestrator.domains.serving_config_stub",
            "--brief",
            BRIEF_PLACEHOLDER,
        ),
    },
}

# 允许出现在模板里的占位符全集；模板含表外 ``{...}`` 字样即开发期断言拦下
_TEMPLATE_PLACEHOLDERS = frozenset(
    {BRIEF_PLACEHOLDER, RUN_ROOT_PLACEHOLDER, PYTHON_PLACEHOLDER}
)


def _builtin_entry(slot: str, payload: dict) -> DomainEntry:
    """把登记表的一条记录装配成 :class:`DomainEntry`（开发期断言齐全）。"""
    invocation = tuple(str(a) for a in payload["invocation"])
    assert any(BRIEF_PLACEHOLDER in a for a in invocation), (
        f"内置登记表 {slot}.invocation 缺 {BRIEF_PLACEHOLDER}——"
        "brief 是唯一交付物，占位缺席＝调起即白跑"
    )
    assert payload.get("form") in DOMAIN_FORMS, (
        f"内置登记表 {slot}.form 不在词表内"
    )
    assert payload.get("impl", DEFAULT_IMPL) in IMPL_VALUES, (
        f"内置登记表 {slot}.impl 不在词表内"
    )
    return DomainEntry(
        slot=slot,
        entry=str(payload["entry"]),
        invocation=invocation,
        form=str(payload["form"]),
        lease_window_s_default=int(
            payload.get("lease_window_s_default", DEFAULT_LEASE_WINDOW_S)
        ),
        min_run_window_s=int(
            payload.get("min_run_window_s", DEFAULT_MIN_RUN_WINDOW_S)
        ),
        impl=str(payload.get("impl", DEFAULT_IMPL)),
    )


def builtin_registry(
    skip: frozenset[str] | set[str] | None = None,
) -> DomainRegistry:
    """出：代码内置登记表装配出的注册面（跳过名单外的槽位全部在场）。

    ``skip``＝启动参数 --skip-domains 的名单（缺省空集＝全跑）。名单核验
    （名字合法性/kernel 不可跳）在 CLI 层做，这里只消费已核验集合。
    """
    skip = skip or frozenset()
    entries = {
        slot: _builtin_entry(slot, payload)
        for slot, payload in BUILTIN_AGENTS.items()
        if slot not in skip
    }
    return DomainRegistry(entries=entries)


def registry_path(run_dir: Path) -> Path:
    """入：``run_dir`` run 目录。出：旧注册件约定位置（已退役不再读取；
    保留路径常量供运维识别机器上的遗留文件）。"""
    return Path(run_dir) / "domain_plugins.json"
