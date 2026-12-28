"""domain_result 验账器：需要 brief 在手的两步校验。

**定位**：脊柱收到 agent 回账件后的**对账面**。纯 schema 校验（词表门/类型/
枚举/交付纪律）归 :mod:`.result`；本模块做需要 **brief 在手** 的两步：

* **① schema 委托**——result 的纯 schema 面照单全收（错误并轨同一份
  FieldError 流）；
* **② 交付纪律**——交付单元＝快照不拆支（恰一支、kind=config_snapshot
  ——kind 在产物件里，判读经
  :func:`~tuner.domains.result.load_result_proposals`
  路径制装载）。brief 缺 ``resource_grant`` ＝生成面 bug（所有 agent 均为
  租借型、凭证恒在场），当场点名。

**brief_id 对账与 identity_echo 比对挂 v2**：字段保留（schema 仍钉形状）
但脊柱不强制拒收对账面；v1 诉求是流程能通，一致性校验面后补。

后五步（③ 提案 apply→起服→pair→golden 的 KEEP/REJECT、④ 坏一支拒一支的
逐支装载、⑤ claims/measurements 两列分记、⑥ 双锚记账、⑦ 四动自判进决策机）
在测量与决策面（执行器/谓词层），不在本件——验账器只管「这份回账件能不能
进场」。

**纪律**：schema 面任何一步不过＝**整份拒收**（半可信的回账比没有回账危险，
它会让决策机拿着假前提走）；但**产物件级**的坏（读不出/验不过）不拦整轮
——坏一支拒一支，拒收账由装载器逐支记。错误照
:class:`~tuner.state.schema.FieldError` 返回，agent 可修后
重交。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tuner.domains.result import (
    load_result_proposals,
    validate_domain_result,
)
from tuner.state.schema import FieldError

__all__ = [
    "verify_domain_result",
]

_RESULT_PATH = "domain_result.json"


def delivery_warnings(brief: dict[str, Any], result: dict[str, Any]) -> list[str]:
    """Report strict SDK contract findings without vetoing host-side work."""
    try:
        errors = verify_domain_result(brief, result)
    except (ValueError, TypeError, KeyError, AttributeError, OverflowError, OSError) as exc:
        return [f"domain_result: {type(exc).__name__}: {exc}"]
    return [f"{e.field}: {e.message}" for e in errors]


def verify_domain_result(
    brief: dict[str, Any],
    result: dict[str, Any],
) -> list[FieldError]:
    """验一份回账件能否进场。

    入：``brief`` 本次调起的委任状（生成器产物——交付纪律与路径坐标系的
    来源）、``result`` agent 回账件。
    出：字段错误列表（空＝进场）。schema 面任何一步不过即整份拒收——错误
    逐条点名，agent 可修后重交；产物件级的坏不在此报（装载器逐支拒收记账，
    不拦整轮）。
    """
    errors: list[FieldError] = []

    # ① 纯 schema 面（词表门/类型/枚举/交付纪律——错误并轨）
    errors.extend(validate_domain_result(result, path=_RESULT_PATH))

    # ② 交付纪律（快照不拆支）
    _check_delivery_discipline(brief, result, errors=errors)
    return errors


def _check_delivery_discipline(
    brief: dict[str, Any],
    result: dict[str, Any],
    *,
    errors: list[FieldError],
) -> None:
    """② 交付纪律：交付单元＝完整生效面快照（恰一支）。

    brief 不带 resource_grant＝生成面 bug（所有 agent 均为租借型、凭证恒
    在场），当场点名不进场。kind 判读经路径制装载（kind 在产物件里——
    result 只带路径）；回账含不可解析产物件＝快照纪律无从核验，按整份拒收
    （fail-closed——能核验的纪律才放行）。

    负结果（needs_input/exhausted/failed＝零提案）豁免：零提案不变式由
    schema 步把关，快照纪律只约束正交付（completed/partial）。此前纪律对
    负结果同样生效，导致 collect 对一切负结果误报验账不过——真机实锤：
    max_turns 兜底的 exhausted 卷过了 launcher 与判定层（判定直读盘上
    result），collect 却记了一笔 contract_violation 失败账。
    """
    if brief.get("resource_grant") is None:
        errors.append(
            FieldError(
                _RESULT_PATH,
                "resource_grant",
                "brief 缺 resource_grant——租借凭证是生成面必产物（所有 agent"
                "均为租借型），缺席＝生成面 bug，当场点名不进场",
            )
        )
        return

    status = str(result.get("status") or "")
    if status not in ("completed", "partial"):
        return  # 负结果零提案：不变式归 schema 步，快照纪律只约束正交付

    proposals = result.get("proposals")
    if not isinstance(proposals, list):
        return  # 形态缺失由 schema 步点名
    workspace = Path(
        str(((brief.get("process") or {}).get("workspace_dir")) or "")
    )
    good, rejected = load_result_proposals(workspace, result, domain=brief.get("domain"))
    if len(proposals) != 1 or len(good) != 1 or rejected:
        detail = ""
        if rejected:
            detail = "（不可解析支：" + "；".join(
                f"{r.get('path')!r}: {'；'.join(r.get('errors') or [])[:120]}"
                for r in rejected[:3]
            ) + "）"
        errors.append(
            FieldError(
                _RESULT_PATH,
                "proposals",
                "租借型交付单元＝快照不拆支（开放点五）：恰一支、"
                "kind=config_snapshot（完整生效面）、产物件可解析"
                f"{detail}——脊柱对整体起服→pair→golden 终审，不拆增量逐支测"
                "（拆支浪费插件的组合判断，「不组合」规则对租借型失配）",
            )
        )
        return
    pd_delta = (
        good[0].get("kind") == "pd_parameter_delta"
        and brief.get("domain") == "hyperparam"
        and (((brief.get("baseline_reference") or {}).get("launch") or {}).get("multi_node") or {}).get("mechanism") == "pd_disaggregated"
    )
    if good[0].get("kind") != "config_snapshot" and not pd_delta:
        errors.append(
            FieldError(
                _RESULT_PATH,
                "proposals",
                f"租借型交付单元须 kind=config_snapshot（完整生效面），"
                f"实际为 {good[0].get('kind')!r}——开放点五：快照不拆支",
            )
        )
