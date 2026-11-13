"""域插件注册清单（SB2-1）：run 侧 ``domain_plugins.json`` 的装载与校验。

**定位**（契约 §0.1／§6）：对外接入的注册面——脊柱按相位调起外部域代理，
注册件告诉脊柱「哪个槽位有谁、怎么调、什么形态」。契约方向反转（11-11 裁）
落在本模块的结构里：**注册清单不挂 mapper**——每个条目只有 ``entry``
（插件标识，审计面）＋``invocation``（argv 模板）＋``form``（提议型/租借型分型
开关）＋每域缺省（租约上限／最小可跑窗），方言翻译在插件体内、脊柱不设翻译层。

**不受信纪律**（SB2-5 三重防线的第一道）：注册件是外部输入——

* 域名键控在封闭槽位词表内（:data:`DOMAIN_SLOT_NAMES`），表外键一律拒；
  链位开 serving/quant/hyperparam（v1.2 §0.2 域序，HYPERPARAM 随 S4a-7 开放），
  framework 槽位词表在、链位未开——注册它会被点名拒绝而非静默忽略；
* 条目内未知键一律拒（词表门同族：顶层加键是契约变更，不是配置自由）；
* ``invocation`` 必须含 ``{brief}`` 占位——brief 是唯一交付物，没占位＝
  插件收不到委任状，调起即白跑（fail-closed 在装配期拒，不留到运行期炸）。

**老 run 兼容**（域相位化三裁③）：注册件缺席＝零注册＝域相位不存在，
机器退化为 PRELUDE→KERNEL＝老 run 逐字节同行为——本模块的全部输出只在
注册件在场时被消费。注册件在场但不合法＝**不得静默降级为无域**（那是把
操作者的接入意图悄悄扔掉）：冻结层带上具名错误，域接手谓词转
BLOCKED_DOMAIN_REGISTRY 可解除停车（改好注册件 resume --unblock）。

**形态分型**（契约 §0.1）：``propositional``（提议型——无测量设施，吃 brief
出 proposals，脊柱逐支测；v1 参考插件即此形态）／``leased``（租借型——自带
实验闭环，租借期内自跑＝黑盒内部流程，brief 带 resource_grant 段）。两种
形态共用同一份 schema，分型开关决定 brief 的 resource_grant 是否非 null。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from msagent.tuner_orchestrator.domains import DOMAIN_SLOT_NAMES
from msagent.tuner_orchestrator.phases import model as pm
from msagent.tuner_orchestrator.state.schema import FieldError

__all__ = [
    "BRIEF_PLACEHOLDER",
    "DEFAULT_LEASE_WINDOW_S",
    "DEFAULT_MIN_RUN_WINDOW_S",
    "DOMAIN_FORMS",
    "IMPL_VALUES",
    "DomainEntry",
    "DomainRegistry",
    "MIN_RUN_WINDOW_FLOOR_S",
    "SLOT_CHAIN_ORDER",
    "load_domain_plugins",
    "registry_path",
]

# brief 路径占位符：invocation argv 里必须出现（替换后插件由此拿到委任状）。
BRIEF_PLACEHOLDER = "{brief}"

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

# 条目词表（fail-closed）：表外键＝契约变更，须过 schema 评审
_ENTRY_KEYS = frozenset(
    {
        "entry",
        "invocation",
        "form",
        "lease_window_s_default",
        "min_run_window_s",
        "impl",
    }
)
_ENTRY_REQUIRED = ("entry", "invocation", "form")
_ENTRY_OPTIONAL_NUM = {
    "lease_window_s_default": (1, None),
    "min_run_window_s": (MIN_RUN_WINDOW_FLOOR_S, None),
}


@dataclass(frozen=True)
class DomainEntry:
    """一个域插件的注册条目。

    ``entry``：插件标识（目录/脚本/包名——审计与账本用，脊柱不解释它）。
    ``invocation``：argv 模板，含 :data:`BRIEF_PLACEHOLDER` 占位；spawn 时
    占位被替换为本次 handoff_brief.json 的路径（插件进程视角的绝对路径）。
    ``form``：``propositional``／``leased``（分型开关，决定 resource_grant）。
    ``lease_window_s_default``／``min_run_window_s``：域类型缺省（预算账本
    第 3/4 层输入；缺省取模块常量）。
    ``impl``：``internal``（缺省）／``agent``——仅 KERNEL 槧位消费（域槽位
    恒走外部进程、无「内置」形态，该键在域条目上在场也合法但不被读取）。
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
    """本 run 的域插件注册面（装载校验后的冻结形态）。

    ``slots_in_order``：按 v1 链位序（serving→quant）排好的已注册槽位——
    相位机按它缺省依次调（三裁②「按序缺省调」）。空＝无域＝老 run 退化形。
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


def registry_path(run_dir: Path) -> Path:
    """入：``run_dir`` run 目录。出：注册件约定位置。"""
    return Path(run_dir) / "domain_plugins.json"


def load_domain_plugins(
    run_dir: Path,
) -> tuple[DomainRegistry | None, list[FieldError]]:
    """装载并校验注册件。

    入：``run_dir`` run 目录（注册件在 ``<run_dir>/domain_plugins.json``）。
    出：``(registry, errors)`` 二元组——

    * 注册件缺席：``(None, [])``——零注册＝老 run 退化形，非错误；
    * 注册件合法：``(DomainRegistry, [])``；
    * 注册件在场但不合法：``(None, [FieldError...])``——具名拒绝。装载方
      （冻结层）把错误带进谓词输入，域接手谓词据此转 BLOCKED_DOMAIN_REGISTRY；
      **不得静默降级为无域**（把操作者的接入意图扔掉比停车贵）。

    校验是纯函数面（数据进、错误出），不落任何盘面副作用——spawn 侧与谓词侧
    读同一份事实，不会各判各的。
    """
    path = registry_path(run_dir)
    if not path.is_file():
        return None, []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return None, [
            FieldError(
                "domain_plugins.json", "<root>", f"注册件不可读/非合法 JSON：{exc}"
            )
        ]

    errors: list[FieldError] = []
    if not isinstance(raw, dict):
        return None, [
            FieldError(
                "domain_plugins.json",
                "<root>",
                f"应为 JSON 对象（域名→条目），实际为 {type(raw).__name__}",
            )
        ]

    entries: dict[str, DomainEntry] = {}
    for slot, payload in raw.items():
        _validate_entry(slot, payload, errors=errors, entries=entries)

    if errors:
        return None, errors
    return DomainRegistry(entries=entries), []


def _validate_entry(
    slot: object,
    payload: object,
    *,
    errors: list[FieldError],
    entries: dict[str, DomainEntry],
) -> None:
    """校验单个条目并把合法者收进 ``entries``（具名错误就地累积）。"""
    where = "domain_plugins.json"
    if not isinstance(slot, str) or slot not in DOMAIN_SLOT_NAMES:
        errors.append(
            FieldError(
                where,
                str(slot),
                "不在域槽位词表内（framework/serving/quant/hyperparam 之外"
                "加槽位是契约变更）",
            )
        )
        return
    if slot not in SLOT_CHAIN_ORDER and slot != pm.KERNEL_SLOT_KEY:
        # 词表在、链位未开（链＝serving→quant→hyperparam，S4a-7 起）。
        # kernel 不是链成员（入口/出口点，不随链位开关走）——恒可注册，不走此闸。
        # 具名拒绝而非静默忽略：静默＝操作者以为接上了、机器永不调它。
        errors.append(
            FieldError(
                where,
                slot,
                "链位未开放（链序＝serving→quant→hyperparam；开此槽位链位须用户点名）",
            )
        )
        return
    if not isinstance(payload, dict):
        errors.append(
            FieldError(
                where,
                slot,
                f"条目应为对象，实际为 {type(payload).__name__}",
            )
        )
        return

    unknown = [key for key in payload if key not in _ENTRY_KEYS]
    for key in unknown:
        errors.append(
            FieldError(
                where,
                f"{slot}.{key}",
                "不在条目词表内（注册清单不挂 mapper：entry/invocation/form/"
                "lease_window_s_default/min_run_window_s/impl 之外加键是契约变更）",
            )
        )

    before = len(errors)

    for key in _ENTRY_REQUIRED:
        if key not in payload:
            errors.append(
                FieldError(where, f"{slot}.{key}", "缺失（必填——装配期拒，不留到运行期炸）")
            )

    entry_id = payload.get("entry")
    if isinstance(entry_id, bool) or not isinstance(entry_id, str) or not entry_id.strip():
        errors.append(
            FieldError(
                where,
                f"{slot}.entry",
                f"应为非空字符串（插件标识，审计与账本用），实际为 {entry_id!r}",
            )
        )

    invocation = payload.get("invocation")
    if not isinstance(invocation, list) or not invocation or any(
        isinstance(a, bool) or not isinstance(a, str) or not a.strip() for a in invocation
    ):
        errors.append(
            FieldError(
                where,
                f"{slot}.invocation",
                "应为非空字符串数组（argv 模板），元素须全为非空字符串",
            )
        )
    elif not any(BRIEF_PLACEHOLDER in arg for arg in invocation):
        errors.append(
            FieldError(
                where,
                f"{slot}.invocation",
                f"缺少 {BRIEF_PLACEHOLDER} 占位——brief 是唯一交付物，"
                "插件收不到委任状＝调起即白跑",
            )
        )

    form = payload.get("form")
    if form not in DOMAIN_FORMS:
        errors.append(
            FieldError(
                where,
                f"{slot}.form",
                f"应为封闭词表 {list(DOMAIN_FORMS)} 之一（分型开关），实际为 {form!r}",
            )
        )

    impl = payload.get("impl", DEFAULT_IMPL)
    if impl not in IMPL_VALUES:
        errors.append(
            FieldError(
                where,
                f"{slot}.impl",
                f"应为封闭词表 {list(IMPL_VALUES)} 之一（实现切换开关），实际为 {impl!r}",
            )
        )

    optional: dict[str, int] = {}
    for key, (low, _high) in _ENTRY_OPTIONAL_NUM.items():
        if key not in payload:
            continue
        value = payload[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < low:
            errors.append(
                FieldError(
                    where,
                    f"{slot}.{key}",
                    f"应为 ≥{low} 的整数（域类型缺省），实际为 {value!r}",
                )
            )
        else:
            optional[key] = value

    # 本条目零错才收编——带错条目不进注册面（全局有错时 registry 本就 None，
    # 但单条目隔离让「哪个条目坏」在测试与 BLOCKED 详情里一目了然）
    if len(errors) == before:
        entries[slot] = DomainEntry(
            slot=slot,
            entry=entry_id.strip(),
            invocation=tuple(invocation),  # type: ignore[arg-type]
            form=form,  # type: ignore[arg-type]
            lease_window_s_default=optional.get(
                "lease_window_s_default", DEFAULT_LEASE_WINDOW_S
            ),
            min_run_window_s=optional.get(
                "min_run_window_s", DEFAULT_MIN_RUN_WINDOW_S
            ),
            impl=impl,
        )
