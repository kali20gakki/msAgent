"""domain_result 验账器（SB2-3：1111 契约 §3——五裁⑤后的轻校验面）。

**定位**：脊柱收到插件回账件后的**对账面**。纯 schema 校验（词表门/类型/
枚举/交付纪律）归 :mod:`.result`；本模块做需要 **brief 在手** 的两步：

* **① schema 委托**——result 的纯 schema 面照单全收（错误并轨同一份
  FieldError 流）；
* **② 分型纪律**——租借型（brief.resource_grant 非 null）交付单元＝快照
  不拆支（开放点五：恰一支、kind=config_snapshot——kind 在产物件里，判读
  经 :func:`~msagent.tuner_orchestrator.domains.result.load_result_proposals`
  路径制装载）；注册形态与 grant 段的分型一致性（注册 leased 而 grant
  null＝生成面 bug，当场点名）。

**五裁⑤（11-12 用户直裁）**：brief_id 对账与 identity_echo 比对**挂 v2**——
字段保留（schema 仍钉形状）但脊柱不强制拒收对账面；v1 诉求是流程能通，
一致性校验面后补。原①②两步由此出 v1。

后五步（③ proposals 逐支 apply→起服→pair→golden 的 KEEP/REJECT、④ 坏一支
拒一支的逐支装载、⑤ claims/measurements 两列分记、⑥ 双锚记账、⑦ 四动
自判进决策机）在测量与决策面（执行器/谓词层），不在本件——验账器只管
「这份回账件能不能进场」。

**纪律**：schema 面任何一步不过＝**整份拒收**（§3「矛盾＝整份拒收」的同族
延伸——半可信的回账比没有回账危险，它会让决策机拿着假前提走）；但
**产物件级**的坏（读不出/验不过）不拦整轮——五裁② 坏一支拒一支，拒收账
由装载器逐支记。错误照
:class:`~msagent.tuner_orchestrator.state.schema.FieldError` 返回，代理可修后
重交。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from msagent.tuner_orchestrator.domains.result import (
    load_result_proposals,
    validate_domain_result,
)
from msagent.tuner_orchestrator.state.schema import FieldError

__all__ = [
    "verify_domain_result",
]

_RESULT_PATH = "domain_result.json"


def verify_domain_result(
    brief: dict[str, Any],
    result: dict[str, Any],
    *,
    registry_form: str | None = None,
) -> list[FieldError]:
    """验一份回账件能否进场（五裁⑤后的 v1 轻校验面）。

    入：``brief`` 本次调起的委任状（生成器产物——分型纪律与路径坐标系的
    来源）、``result`` 插件回账件、``registry_form`` 注册清单的分型
    （``proposational``/``leased``——分型一致性核对用；缺席则只按
    brief.resource_grant 判）。
    出：字段错误列表（空＝进场）。schema 面任何一步不过即整份拒收——错误
    逐条点名，代理可修后重交；产物件级的坏不在此报（装载器逐支拒收记账，
    不拦整轮——五裁②）。
    """
    errors: list[FieldError] = []

    # ① 纯 schema 面（词表门/类型/枚举/交付纪律——错误并轨）
    errors.extend(validate_domain_result(result, path=_RESULT_PATH))

    # ② 分型纪律（开放点五：租借型快照不拆支；注册形态与 grant 段一致）
    _check_form_discipline(brief, result, registry_form, errors=errors)
    return errors


def _check_form_discipline(
    brief: dict[str, Any],
    result: dict[str, Any],
    registry_form: str | None,
    *,
    errors: list[FieldError],
) -> None:
    """② 分型纪律：注册形态×grant 段×交付单元三方一致。

    租借型的 kind 判读经路径制装载（kind 在 §2.1 产物件里——result 只带
    路径）；租借回账含不可解析产物件＝快照纪律无从核验，按整份拒收
    （fail-closed——能核验的纪律才放行）。
    """
    grant = brief.get("resource_grant")
    leased_by_brief = grant is not None

    if registry_form is not None:
        expected_leased = registry_form == "leased"
        if expected_leased != leased_by_brief:
            errors.append(
                FieldError(
                    _RESULT_PATH,
                    "resource_grant",
                    f"注册形态（{registry_form}）与 brief 分型（grant "
                    f"{'非 null＝租借型' if leased_by_brief else 'null＝提议型'}）不一致"
                    "——生成面 bug，当场点名不进场",
                )
            )

    if not leased_by_brief:
        return  # 提议型：增量多提案逐支测，无快照纪律

    proposals = result.get("proposals")
    if not isinstance(proposals, list):
        return  # 形态缺失由 schema 步点名
    workspace = Path(
        str(((brief.get("process") or {}).get("workspace_dir")) or "")
    )
    good, rejected = load_result_proposals(workspace, result)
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
    if good[0].get("kind") != "config_snapshot":
        errors.append(
            FieldError(
                _RESULT_PATH,
                "proposals",
                f"租借型交付单元须 kind=config_snapshot（完整生效面），"
                f"实际为 {good[0].get('kind')!r}——开放点五：快照不拆支",
            )
        )
