"""域 agent 登记表（代码内置）：已接入 agent 的启动方式随代码走。

**定位**：接入完成的 agent 逐条登记在 :data:`BUILTIN_AGENTS`——槽位名、
agent 标识（审计面）、argv 模板、预算缺省。启动命令模板只允许三个
占位符（:data:`BRIEF_PLACEHOLDER`／:data:`RUN_ROOT_PLACEHOLDER`／
:data:`PYTHON_PLACEHOLDER`，spawn 期替换成真实路径），**不允许机器绝对
路径**——机器间差异交给装机部署环节。接入一个新 agent＝改代码（登记一条＋
接好调度与回收＋写测试），不再有运行期手工配置面。

**要不要跑某个 agent**：启动参数 ``--skip-domains`` 指定（缺省全跑、
任意在场槽位均可跳过）；名单随 run 入库、resume 自动沿用（见 cli/coordinator）。

**旧 run 边界**：没有「跳过名单」的 run 保持已记录的意图；若当前阶段
已退役，现役协调器会在开库迁移之前拒绝续跑，不承诺旧流程在新代码中同行为。
旧 run 的目录和证据原地保留。

**分型已退役**（11-16 用户裁决：只保留租借型）：所有 agent 恒为租借型
——brief 必带 resource_grant（卡/端口/租约窗），agent 租借期内自跑闭环，
交付单元＝完整生效面快照（恰一支，脊柱对整体终审）。登记条目不再携带
形态键。

**域槽位由外部 agent 实现**：部署域链的链首须有登记条目；
调起、租约及结果收账均走域执行器。

旧 ``domain_plugins.json`` 已退役不再读取；机器上的遗留文件原地保留
不清理（:func:`registry_path` 仅供运维识别）。
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from pathlib import Path

from tuner.phases import domain_chain
from tuner.phases import model as pm

__all__ = [
    "BRIEF_PLACEHOLDER",
    "BUILTIN_AGENTS",
    "DEFAULT_LEASE_WINDOW_S",
    "DEFAULT_MIN_RUN_WINDOW_S",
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

SLOT_CHAIN_ORDER = domain_chain.DOMAIN_CHAIN_ORDER

# 域类型缺省租约上限（契约 §3 预算账本第 3 层「域类型上限」；秒）。
# ``None``＝不设上限（角色自由执行，不按墙钟截断）——这是缺省语义；
# 旧整数配置兼容读取，执行层不再以此限制时长。
DEFAULT_LEASE_WINDOW_S: int | None = None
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
    ``lease_window_s_default``：域类型租约上限缺省（``None``＝不设上限）。
    ``min_run_window_s``：发车闸最小可跑窗缺省。
    ``delivery_adapter``：可选的领域交付模块，负责识别提案、冻结证据、重放复测与终测配置。
    ``result_validator``：可选的领域收账校验函数，失败时抛出契约异常，可返回验收后的负载建议。

    本架构只有租借型一种形态，brief 恒带 resource_grant。
    """

    slot: str
    entry: str
    invocation: tuple[str, ...]
    lease_window_s_default: int | None = DEFAULT_LEASE_WINDOW_S
    min_run_window_s: int = DEFAULT_MIN_RUN_WINDOW_S
    round_protocol: str | None = None
    round_unit: str | None = None
    round_validator: str | None = None
    sdk_config_package: str | None = None
    sdk_role: str | None = None
    sdk_config_env: str | None = None
    delivery_adapter: str | None = None
    result_validator: str | None = None


@dataclass(frozen=True)
class DomainRegistry:
    """登记表装配出的注册面（跳过名单外的已接入槽位全部在场）。

    ``slots_in_order``：按部署的域链顺序返回本次运行的在场槽位。
    """

    entries: dict[str, DomainEntry]

    @property
    def is_active(self) -> bool:
        """出：是否有任何域注册在场（无注册＝域相位不存在、行为零变化）。"""
        return bool(self.slots_in_order())

    def slots_in_order(self) -> tuple[str, ...]:
        """出：链位序内的已注册槽位（未注册的链位跳过）。"""
        return tuple(s for s in SLOT_CHAIN_ORDER if s in self.entries)

    def entry_for(self, slot: str) -> DomainEntry | None:
        """入：``slot`` 槽位名。出：该槽位的注册条目（未注册为 None）。"""
        return self.entries.get(slot)

    def result_validator_for(self, slot: str | None):
        """Resolve the optional domain-specific result validation hook."""
        entry = self.entry_for(slot) if slot is not None else None
        if entry is None or entry.result_validator is None:
            return None
        module, name = entry.result_validator.split(":", 1)
        return getattr(import_module(module), name)

    def delivery_adapter_for(self, slot: str | None, proposal: dict):
        """Load a registered delivery adapter only if it recognizes this proposal."""
        entry = self.entry_for(slot) if slot is not None else None
        if entry is None or entry.delivery_adapter is None:
            return None
        adapter = import_module(entry.delivery_adapter)
        return adapter if adapter.accepts(proposal) else None


BUILTIN_AGENTS: dict[str, dict] = {
    pm.KERNEL_SLOT_KEY: {
        "entry": "kernel-agent",
        "result_validator": "domain_agents.kernel.runtime_install:validate_delivery",
        "sdk_config_package": "domain_agents.kernel",
        "sdk_role": "kernel",
        "sdk_config_env": "TUNER_KERNEL_AGENT_CONFIG",
        "round_protocol": "round_budget/v1",
        "round_unit": "kernel_operator_e2e/v1",
        "round_validator": "domain_agents.kernel.round_budget:verify_usage",
        "invocation": (
            PYTHON_PLACEHOLDER,
            "-m",
            "domain_agents.kernel.kernel_agent_entry",
            "--brief",
            BRIEF_PLACEHOLDER,
            "--run-root",
            RUN_ROOT_PLACEHOLDER,
        ),
    },
    "quant": {
        "entry": "quant-agent",
        "round_protocol": "round_budget/v1",
        "round_unit": "quant_strategy_iteration/v1",
        "round_validator": "domain_agents.quant.round_usage:verify_usage",
        "invocation": (
            PYTHON_PLACEHOLDER,
            "-m",
            "domain_agents.quant.entry",
            BRIEF_PLACEHOLDER,
        ),
    },
    "hyperparam": {
        "entry": "optix-agent",
        "sdk_config_package": "domain_agents.optix",
        "delivery_adapter": "domain_agents.optix.delivery",
        "result_validator": "domain_agents.optix.workload:validate_delivery",
        "sdk_role": "optix",
        "sdk_config_env": "TUNER_DOMAIN_AGENT_CONFIG",
        "invocation": (
            PYTHON_PLACEHOLDER,
            "-m",
            "domain_agents.optix.entry",
            BRIEF_PLACEHOLDER,
        ),
    },
    "serving": {
        "entry": "serving-config-stub",
        "invocation": (
            PYTHON_PLACEHOLDER,
            "-m",
            "tuner.domains.serving_config_stub",
            "--brief",
            BRIEF_PLACEHOLDER,
        ),
    },
}

# 允许出现在模板里的占位符全集；模板含表外 ``{...}`` 字样即开发期断言拦下
_TEMPLATE_PLACEHOLDERS = frozenset(
    {BRIEF_PLACEHOLDER, RUN_ROOT_PLACEHOLDER, PYTHON_PLACEHOLDER}
)


if SLOT_CHAIN_ORDER[0] not in BUILTIN_AGENTS:
    raise RuntimeError(f"域链链首 {SLOT_CHAIN_ORDER[0]!r} 没有已注册的 agent")


def _builtin_entry(slot: str, payload: dict) -> DomainEntry:
    """把登记表的一条记录装配成 :class:`DomainEntry`（开发期断言齐全）。"""
    invocation = tuple(str(a) for a in payload["invocation"])
    assert any(BRIEF_PLACEHOLDER in a for a in invocation), (
        f"内置登记表 {slot}.invocation 缺 {BRIEF_PLACEHOLDER}——"
        "brief 是唯一交付物，占位缺席＝调起即白跑"
    )
    lease_window_s_default = payload.get(
        "lease_window_s_default", DEFAULT_LEASE_WINDOW_S
    )
    return DomainEntry(
        slot=slot,
        entry=str(payload["entry"]),
        invocation=invocation,
        # None 原样保留（不设租约上限）；只有显式整数才转 int
        lease_window_s_default=(
            int(lease_window_s_default) if lease_window_s_default is not None else None
        ),
        min_run_window_s=int(
            payload.get("min_run_window_s", DEFAULT_MIN_RUN_WINDOW_S)
        ),
        round_protocol=payload.get("round_protocol"),
        round_unit=payload.get("round_unit"),
        round_validator=payload.get("round_validator"),
        sdk_config_package=payload.get("sdk_config_package"),
        sdk_role=payload.get("sdk_role"),
        sdk_config_env=payload.get("sdk_config_env"),
        delivery_adapter=payload.get("delivery_adapter"),
        result_validator=payload.get("result_validator"),
    )


def builtin_registry(
    skip: frozenset[str] | set[str] | None = None,
) -> DomainRegistry:
    """出：代码内置登记表装配出的注册面（跳过名单外的槽位全部在场）。

    ``skip``＝启动参数 --skip-domains 的名单（缺省空集＝全跑）。名单核验
    （槽位名合法性）在 CLI 层做，这里只消费已核验集合。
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
