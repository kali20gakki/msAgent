"""domain_result.json 的 schema 校验与路径制装载（SB2-3：1111 契约 §2/§4
——11-12 五裁后 v1.2 形态）。

**定位**：外部域代理交回的**回账件**按本档校验。契约方向反转（11-11 裁）的
输出侧落点：插件只管按 schema 交卷，脊柱按 §3 七步验账——本模块承担其中的
**纯 schema 面**（词表门＋类型/枚举＋交付纪律）与**路径制装载面**（五裁②：
result 只写提案产物件路径，内容脊柱解析）。

**11-12 五裁后的形态**（1111 档 §2/§3，用户直示）：

* **控制面出 v1**（五裁①）：``control``／``state_summary``／``requests``／
  ``next_ideas`` 不在 result 词表内——四动由脊柱状态机按产物状态自行判定，
  插件不再建议。控制面一致性硬规则随之整体挂 v2。
* **proposals 路径制**（五裁②）：``proposals``＝产物件路径串列表（相对
  工作区）；每支提案是独立的 §2.1 产物件，**坏一支拒一支不拦整轮**
  （:func:`load_result_proposals` 逐支装载、逐支拒收记账）。
* **brief_id/identity_echo 只保形状**（五裁⑤）：字段保留（schema 仍钉类型
  与封闭键），但与 brief 的**对账/比对**挂 v2——v1 诉求是流程能通，一致性
  校验面后补。
* **iteration_log**（v1.2 ②）：agent 内部迭代账，路径制、容错解析
  （坏件记事件不拦终审，:func:`load_iteration_log`）。

**权威分界**（契约 §2 刻意不对称）：本文件里的 E2E 数值全部是 **claim**——
``claimed_summary``／``expected_effect``／``internal_validation``／
``iteration_log`` 都只是声明，权威 E2E 在脊柱侧账本（claims 与 measurements
两列分记，永不相混）。rebench-first：域代理的数永远不是头条。

**词表门（§4「顶层/嵌套未定义键一律拒」）**：顶层封闭；proposals[]／
identity_echo／claimed_summary／provenance 等嵌套结构键封闭。有意开放面
照录：值映射面（change.serving_flags/env 的键是旗标名）、iteration_log
内层（插件自己的迭代账形态，脊柱只容错摘要不解释）。
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from tuner.state.schema import FieldError

__all__ = [
    "CONFIDENCE_VALUES",
    "PROPOSAL_KINDS",
    "RESULT_SCHEMA_VERSION",
    "RESULT_TOP_LEVEL",
    "STATUS_VALUES",
    "load_iteration_log",
    "load_result_proposals",
    "validate_domain_proposal",
    "validate_domain_result",
]

# 契约版本词表门：与 brief 同版同律（更版＝契约变更，须过 schema 评审）
RESULT_SCHEMA_VERSION = "1.3"

# status 五态（§2 表——脊柱侧分流依据）
STATUS_VALUES = ("completed", "partial", "exhausted", "failed", "needs_input")

# 提案产物件 kind 封闭词表（§4；apply 面按它分发）
PROPOSAL_KINDS = ("config_snapshot", "serving_flags", "env", "files", "pd_parameter_delta")

# expected_effect.confidence 封闭枚举（§4）
CONFIDENCE_VALUES = ("high", "medium", "low")

# 顶层词表（§2 v1.2 全量）：元信息对账对＋八段（control/state_summary/requests
# 已出 v1——五裁①；iteration_log 入 v1.2②；private_state 入 v1.2 §2 段语义 4）
RESULT_TOP_LEVEL = (
    "schema_version",
    "brief_id",
    "status",
    "status_detail",
    "identity_echo",
    "proposals",
    "iteration_log",
    "private_state",
    "claimed_summary",
    "provenance",
    "round_usage",
)

# 嵌套结构键词表（§4；值映射面/迭代账面除外，见模块 docstring）
_ECHO_KEYS = frozenset(
    {"model_name", "framework_name", "framework_version", "nodes"}
)
_ECHO_NODE_KEYS = frozenset({"host", "cards"})
_PROPOSAL_KEYS = frozenset(
    {
        "id",
        "priority",
        "title",
        "kind",
        "change",
        "rationale",
        "evidence_refs",
        "expected_effect",
        "internal_validation",
        "reversible",
        "artifacts",
    }
)
_CHANGE_KEYS = frozenset(
    {
        "serving_flags",
        "env",
        "files",
        "pd_parameter_delta",
        # 差异可读面：config_snapshot 仍给完整生效面，另附"实际改了哪些"，
        # 消费方不必自己拿基线 argv 去 diff
        "changed_keys",
        "baseline_flags",
    }
)
_FILE_ENTRY_KEYS = frozenset({"path", "sha256", "content"})
_EXPECTED_KEYS = frozenset({"metric", "delta_pct", "confidence", "conditions"})
_INTERNAL_VALIDATION_KEYS = frozenset({"self_tested", "protocol", "observed"})
_CLAIMED_KEYS = frozenset(
    {
        "best_proposal_id",
        "claimed_e2e_delta_pct",
        "claimed_vs",
        "best_round",
        # 延迟声明面（可选键——不在场合法，故 result 不更版）
        "claimed_latency",
        # 吞吐声明面（同上：可选键、不更版）
        "claimed_throughput",
    }
)
# claimed_latency 的键面：候选侧两轴绝对值（SLO 绝对门的对照面）＋基线侧
# 同轴（相对回归的对照面）＋降幅＋口径说明。全键可选、在场则查型。
_CLAIMED_LATENCY_KEYS = frozenset(
    {
        "ttft_ms",
        "tpot_ms",
        "baseline_ttft_ms",
        "baseline_tpot_ms",
        "ttft_reduction_pct",
        "tpot_reduction_pct",
        "measured_vs",
    }
)
# 吞吐声明面的键集。轴名自带单位（与 brief 的 maximize 轴同一套词汇：
# ``throughput_qps``——见 domains/brief.py::DEFAULT_MAXIMIZE_AXIS）。
# **这里不设百分比位**：吞吐的相对口径已经有 ``claimed_e2e_delta_pct``
# 这个唯一位置，再开一个会出现两个能互相矛盾的来源。
_CLAIMED_THROUGHPUT_KEYS = frozenset(
    {
        "throughput_qps",
        "baseline_throughput_qps",
        "measured_vs",
    }
)
_PROVENANCE_KEYS = frozenset({"agent", "timing", "budget_exhausted"})
_AGENT_KEYS = frozenset({"name", "version", "runtime"})
_TIMING_KEYS = frozenset({"started", "ended", "wall_clock_s", "turns_used"})

# files[].sha256：十六进制 64 位（§4——防篡改门家族）
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

# private_state 绝对路径形（§2 段语义 4——POSIX / 前缀与 Windows 盘符两类；
# pathlib.is_absolute 在 Windows 上不认 POSIX 绝对形，故用词形判）
_ABS_POINTER_RE = re.compile(r"^(?:[A-Za-z]:[\\/]|[\\/])")

# 必填的顶层键（status_detail 人可读补充、iteration_log 无内部迭代账的
# 代理可缺席、private_state 无私载的代理可缺席——三键容缺席）
_RESULT_REQUIRED = tuple(
    k
    for k in RESULT_TOP_LEVEL
    if k not in ("status_detail", "iteration_log", "private_state", "round_usage")
)


def validate_domain_result(data: Any, *, path: str) -> list[FieldError]:
    """校验一份 domain_result（§2 v1.2 七段）。

    入：``data`` 解析后的 JSON 对象、``path`` 错误定位用相对路径。
    出：字段错误列表（空＝合法）。brief_id 对账与 identity_echo 比对挂 v2
    （五裁⑤——本层只钉不依赖 brief 的形状面）；proposals 的产物件可解析性
    在 :func:`load_result_proposals` 逐支判（五裁②——坏一支不拦整轮，本层
    只钉「是路径串列表」）。
    """
    errors: list[FieldError] = []
    if not isinstance(data, dict):
        return [
            FieldError(
                path, "<root>", f"应为 JSON 对象，实际为 {type(data).__name__}"
            )
        ]

    for key in [k for k in data if k not in RESULT_TOP_LEVEL]:
        errors.append(
            FieldError(
                path,
                key,
                "不在 result 顶层词表内（顶层加键是契约变更，先过 schema 评审；"
                "control/state_summary/requests 已出 v1——四动由脊柱自判，"
                "五裁①）",
            )
        )
    missing = [key for key in _RESULT_REQUIRED if key not in data]
    for key in missing:
        errors.append(FieldError(path, key, "缺失（必填）"))
    if missing:
        return errors  # 顶层缺段＝根因已点名，段内级联只会出噪音

    if "round_usage" in data:
        from domain_agents.common.round_budget import validate_usage
        try:
            validate_usage(data["round_usage"])
        except ValueError as exc:
            errors.append(FieldError(path, "round_usage", str(exc)))
        if data.get("schema_version") != "1.4":
            errors.append(FieldError(path, "schema_version", "round_usage requires result schema 1.4"))
    if data["schema_version"] not in (RESULT_SCHEMA_VERSION, "1.4"):
        errors.append(
            FieldError(
                path,
                "schema_version",
                f"本脊柱只认 {RESULT_SCHEMA_VERSION}（更版＝契约变更，须过 schema 评审），"
                f"实际为 {data['schema_version']!r}",
            )
        )
    _check_str(data, "brief_id", where=path, errors=errors)
    if data["status"] not in STATUS_VALUES:
        errors.append(
            FieldError(
                path,
                "status",
                f"不在五态词表内（completed/partial/exhausted/failed/needs_input），"
                f"实际为 {data['status']!r}",
            )
        )
        return errors  # status 是分流根——不合法时后续一致性无从谈起
    if "status_detail" in data and not isinstance(data["status_detail"], str):
        errors.append(
            FieldError(
                path, "status_detail", f"应为人可读字符串，实际为 {data['status_detail']!r}"
            )
        )

    proposals = _check_proposal_paths(data["proposals"], path=path, errors=errors)
    if "iteration_log" in data and data["iteration_log"] is not None and not _is_str(
        data["iteration_log"]
    ):
        errors.append(
            FieldError(
                path,
                "iteration_log",
                f"应为 null 或非空字符串（产物件路径，相对工作区——v1.2②），"
                f"实际为 {data['iteration_log']!r}",
            )
        )
    if "private_state" in data and data["private_state"] is not None:
        # §2 段语义 4：契约只钉「null 或相对工作区的非空路径串」——载荷
        # 本体（内容/格式/大小）全归代理、脊柱不解析不校验（盲转面）；
        # 坏路径＝无续跑记忆、代理自负其咎、不拦终审，故这里不查在场。
        pointer = data["private_state"]
        if not _is_str(pointer):
            errors.append(
                FieldError(
                    path,
                    "private_state",
                    f"应为 null 或非空字符串（载荷指针，相对工作区——"
                    f"v1.2 §2 段语义 4），实际为 {pointer!r}",
                )
            )
        elif _ABS_POINTER_RE.match(pointer):
            # 跨平台绝对形（POSIX / 前缀与 Windows 盘符）——锚定责任在
            # 脊柱侧（handlers 按上轮工作区锚定），代理侧声明即拒
            errors.append(
                FieldError(
                    path,
                    "private_state",
                    f"应为相对工作区路径（锚定在脊柱侧完成——v1.2 §2 段语义 4），"
                    f"实际为绝对路径 {pointer!r}",
                )
            )
    _check_identity_echo(data["identity_echo"], path=path, errors=errors)
    _check_claimed_summary(data["claimed_summary"], path=path, errors=errors)
    _check_provenance(data["provenance"], path=path, errors=errors)

    # status×proposals 交付纪律（§2 表的 schema 面；proposals＝路径串列表）
    has_proposals = bool(proposals)
    if data["status"] in ("completed", "partial") and not has_proposals:
        errors.append(
            FieldError(
                path,
                "proposals",
                f"status={data['status']} 而提案为空——交付面与状态面矛盾"
                "（有提案是这两个状态的定义），整份拒收",
            )
        )
    if data["status"] in ("exhausted", "failed", "needs_input") and has_proposals:
        errors.append(
            FieldError(
                path,
                "proposals",
                f"status={data['status']} 不得携带提案——负结果不带半成品、缺料"
                "没开工、崩了的交付不可信（还有料可交就用 partial）",
            )
        )
    return errors


# ------------------------------------------------------------- 提案产物件（§2.1）


def validate_domain_proposal(data: Any, *, path: str) -> list[FieldError]:
    """校验一支提案产物件（§2.1 全字段——路径制装载的逐支门）。

    入：``data`` 解析后的产物件 JSON 对象、``path`` 错误定位用路径串。
    出：字段错误列表（空＝合法）。**单支口径**：id/priority 的跨支唯一性
    不在此层（装载器按交付集合判——一支坏/重不拦其余支，五裁②）。
    """
    errors: list[FieldError] = []
    if not isinstance(data, dict):
        return [
            FieldError(
                path, "<root>", f"应为 JSON 对象，实际为 {type(data).__name__}"
            )
        ]
    _check_proposal_body(data, where="proposal", path=path, errors=errors)
    return errors


def reported_status(result: dict[str, Any]) -> str | None:
    """Only a declared exhausted status establishes a completed negative search."""
    status = str(result.get("status") or "").strip().lower()
    if status in STATUS_VALUES:
        return status
    # Recognize a leading state plus an optional explanation. Do not search the
    # whole message: "partial: last trial failed" still delivers a usable result.
    head = re.split(r"[:：,，;；(（\[\s]", status, maxsplit=1)[0]
    if head in STATUS_VALUES:
        return head
    if re.match(
        r"^(?:(?:execution|run|task|agent)[_ -]+)?"
        r"(?:error|fail(?:ed|ure)?|time(?:d)?[_ -]*out|cancel(?:led|ed)?|abort(?:ed)?|"
        r"unsuccessful|stopped|interrupted|terminated|crashed|killed|执行失败|已?(?:失败|超时|停止|取消|中止))"
        r"(?![a-z0-9])", status
    ):
        return "failed"
    return None


def delivery_status(result: dict[str, Any]) -> str:
    """Route the business status without modifying the original delivery."""
    return reported_status(result) or ("partial" if result.get("proposals") else "exhausted")


def proposal_refs(result: dict[str, Any]) -> list:
    """Use the first spelling of each path without changing the signed delivery."""
    refs = result.get("proposals")
    if isinstance(refs, (str, dict)):
        refs = [refs]
    unique = []
    seen = set()
    for ref in refs if isinstance(refs, list) else ():
        if isinstance(ref, dict):
            ref = ref.get("path")
        if not isinstance(ref, str) or not ref.strip():
            continue
        ref = ref.strip()
        path = Path(ref)
        if path not in seen:
            seen.add(path)
            unique.append(ref)
    return unique


def load_result_proposals(
    workspace: Path, result: dict[str, Any], *, warnings: list[str] | None = None,
    domain: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """路径制装载（五裁②——脊柱解析提案产物件）。

    入：``workspace`` 该域轮工作区（路径坐标系锚点）、``result`` 回账件。
    出：``(好提案列表, 拒收列表)``——好提案按 ``proposals`` 原序（次序归
    :func:`~tuner.phases.domain_machine.ordered_proposals`
    排）；每条拒收项 ``{"path": …, "errors": [str, …]}``（读不出/非 JSON/
    非对象/验不过/跨支 id·priority 冲突——**坏一支拒一支不拦整轮**）。

    路径解析：相对路径锚工作区（契约开放点八——同容器坐标系）；绝对路径
    原样用（崩恢复/人工拼接件的容错面）。工作区缺席（slot 未起笔等）＝
    全体拒收——没有坐标系就没有可解析的交付。
    """
    good: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_priorities: set[int] = set()
    # SDK validators retain their strict contract. Host readers can consume a
    # usable change independently of optional descriptions and display fields.
    entries = proposal_refs(result) if warnings is not None else result.get("proposals")
    if not isinstance(entries, list):
        entries = []
    if warnings is not None and delivery_status(result) not in ("completed", "partial"):
        return [], []
    for entry in entries:
        if not _is_str(entry):
            rejected.append(
                {
                    "path": str(entry),
                    "errors": [
                        f"proposals[] 条目应为非空字符串路径，实际为 {entry!r}"
                    ],
                }
            )
            continue
        artifact_path = Path(entry)
        if not artifact_path.is_absolute():
            artifact_path = workspace / artifact_path
        try:
            data = json.loads(artifact_path.read_bytes())
        except (OSError, ValueError, RecursionError) as exc:
            rejected.append(
                {
                    "path": entry,
                    "errors": [
                        f"产物件读不出/不是合法 JSON（{type(exc).__name__}: {exc}）"
                    ],
                }
            )
            continue
        if not isinstance(data, dict):
            rejected.append(
                {
                    "path": entry,
                    "errors": [f"产物件不是 JSON 对象（{type(data).__name__}）"],
                }
            )
            continue
        if warnings is not None:
            change = data.get("change")
            if isinstance(change, dict):
                # A malformed echo cannot discard another usable change.
                change = {"files": [], "env": {}, "serving_flags": {}, **change}
                for face in ("env", "serving_flags"):
                    if not isinstance(change[face], dict):
                        warnings.append(f"{entry} {face} 格式异常，保留其他可用变更")
                        change[face] = {}
                if change["files"] is None:
                    change["files"] = []
                    warnings.append(f"{entry} files 为 null，按无文件处理")
                if domain == "kernel" and isinstance(change["files"], list):
                    change["files"] = [
                        {**item, "sha256": item["sha256"].lower()}
                        if isinstance(item, dict) and isinstance(item.get("sha256"), str) else item
                        for item in change["files"]
                    ]
                data = {**data, "change": change}
        errors = validate_domain_proposal(data, path=entry)
        if warnings is not None:
            warnings.extend(f"{entry} {e.path}.{e.field}: {e.message}" for e in errors)
        if domain == "kernel":
            # Both deliver and collect read the same proposal. The installer
            # computes the digest from bytes, so a bad claim cannot hide it.
            errors = [e for e in errors if not (
                e.path.startswith("proposal.change.files[") and e.field == "sha256")]
        if warnings is not None:
            # Partition existing findings once. Only the executable part
            # of the change determines whether this proposal can be used.
            # Quant can deliver weights through artifacts alone. Its model
            # reader checks the directory, weight files and declared config
            # digest, independently of a launch-parameter snapshot.
            quant_weights = (domain == "quant" and data.get("kind") == "config_snapshot"
                             and (data.get("artifacts") or (isinstance(change, dict) and change.get("env"))))
            errors = [e for e in errors if (
                (e.path == "proposal" and e.field in ("kind", "change"))
                or (e.path == "proposal.change" and e.field == "pd_parameter_delta")
                or (not quant_weights and e.path == "proposal.change" and e.field in (
                    "files", "serving_flags", "env", "config_snapshot"))
                or (not quant_weights and e.path.startswith("proposal.change.files[") and e.field in (
                    "entry", "path", "sha256", "content"))
            )]
            if not _is_str(data.get("id")):
                data["id"] = artifact_path.stem
            if type(data.get("priority")) is not int or data["priority"] < 1:
                data["priority"] = len(good) + 1
        # The strict SDK validator keeps its unique priority rule. A host
        # must not discard a distinct winning proposal for a sorting conflict.
        if warnings is not None and not errors and data["priority"] in seen_priorities:
            warnings.append(f"{entry} priority 重复，按交付顺序排在已有提案之后")
            data["priority"] = max(seen_priorities) + 1
        if not errors and _is_str(data.get("id")):
            if data["id"] in seen_ids:
                errors.append(
                    FieldError(
                        entry, "id", f"提案 id 重复（{data['id']!r}）——账本与产物的关联键"
                    )
                )
            elif isinstance(data.get("priority"), int) and not isinstance(
                data.get("priority"), bool
            ):
                if data["priority"] in seen_priorities:
                    errors.append(
                        FieldError(
                            entry,
                            "priority",
                            f"priority 重复（{data['priority']}）——按序逐测要求次序唯一",
                        )
                    )
                else:
                    seen_priorities.add(data["priority"])
            if data["id"] not in seen_ids:
                seen_ids.add(data["id"])
        if errors:
            rejected.append(
                {
                    "path": entry,
                    "errors": [f"{e.field}: {e.message}" for e in errors],
                }
            )
            continue
        good.append(data)
    return good, rejected


# ------------------------------------------------------------- iteration_log（§2.2）


def load_iteration_log(
    workspace: Path, result: dict[str, Any]
) -> dict[str, Any]:
    """容错解析 iteration_log（v1.2②——agent 内部迭代账，坏件不拦终审）。

    入：``workspace`` 工作区、``result`` 回账件。出：摘要 dict——

    * 正常：``{"rounds": N, "best_round": …, "claimed_sum_pct": …,
      "kept_count": …, "kernel_rounds": [...], "best_kernel_delta_pct": …,
      "precision_failed_rounds": …, "path": …}``（``claimed_sum_pct``＝
      rounds[] 里数值型 ``claimed_e2e_delta_pct`` 求和——三列对照诊断的
      「Σ迭代自报」列；``kept_count``＝kept_internally=true 的淘汰账计数；
      ``kernel_rounds``＝算子级逐轮点名〔标题/算子均耗时/相对基线增益/
      精度判读/是否内部保留/validation 件指针〕，``best_kernel_delta_pct``
      ＝其中最好的算子级增益，``precision_failed_rounds``＝精度判过且未过
      的轮数〔全未判＝None〕。``kernel_rounds`` 的行里另可带轮级延迟
      （``ttft_ms``/``tpot_ms``/``ttft_reduction_pct``/``tpot_reduction_pct``
      ——E2E 毫秒级，与同行算子级微秒分属两层、键名自带单位），有轮交了则
      汇总 ``best_ttft_reduction_pct``/``best_tpot_reduction_pct``〔一轮都
      没交＝键缺席〕。算子级与 E2E 分列：算子快 20% 不等于 E2E 快 20%，
      混进一列会读成代理没做过的 E2E 声明）；
    * 缺席：``{"rounds": 0}``（无内部迭代账是合法形态——不是所有代理都
      内部迭代）；
    * 坏件：``{"rounds": 0, "error": "…"}``（记事件/进判定件诊断面，
      **不拦终审**——claim 诊断线永不进门）。
    """
    entry = result.get("iteration_log")
    if not _is_str(entry):
        return {"rounds": 0}
    log_path = Path(entry)
    if not log_path.is_absolute():
        log_path = workspace / log_path
    try:
        data = json.loads(log_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return {"rounds": 0, "error": f"读不出/不是合法 JSON（{type(exc).__name__}: {exc}）"}
    if not isinstance(data, dict) or not isinstance(data.get("rounds"), list):
        return {"rounds": 0, "error": "iteration_log 形态不符（应为含 rounds 列表的对象）"}
    claimed_sum = 0.0
    kept = 0
    numeric_claims = 0
    kernel_rows: list[dict[str, Any]] = []
    precision_fail = 0
    precision_judged = 0
    for round_entry in data["rounds"]:
        if not isinstance(round_entry, dict):
            continue
        if round_entry.get("kept_internally") is True:
            kept += 1
        claim = round_entry.get("claimed_e2e_delta_pct")
        if isinstance(claim, (int, float)) and not isinstance(claim, bool):
            claimed_sum += float(claim)
            numeric_claims += 1
        # 算子级面（新开字段，用户裁 11-17）：逐轮点名「改了什么、算子快了
        # 多少、精度过没过」。E2E 列与它分列——算子快 20% 不等于 E2E 快 20%，
        # 两个口径混进一列会让自报列读成代理没做过的 E2E 声明。
        delta = round_entry.get("kernel_delta_pct")
        avg_us = round_entry.get("kernel_avg_us")
        precision = round_entry.get("precision_pass")
        if precision is not None:
            precision_judged += 1
            if precision is not True:
                precision_fail += 1
        # 进表判据＝这一轮交了任何一类读数（算子级／延迟）或精度判读。
        # 延迟也算一类：只跑了 E2E pair、没做算子级微秒测量的轮次同样有账
        # 可讲（真机形态——候选是服务端开关时根本没有 per-op A/B 可测）。
        latency_keys = (
            "ttft_ms",
            "tpot_ms",
            "ttft_reduction_pct",
            "tpot_reduction_pct",
        )
        has_latency = any(
            isinstance(round_entry.get(k), (int, float))
            and not isinstance(round_entry.get(k), bool)
            for k in latency_keys
        )
        if (
            any(
                isinstance(v, (int, float)) and not isinstance(v, bool)
                for v in (delta, avg_us)
            )
            or precision is not None
            or has_latency
        ):
            row = {
                "round": round_entry.get("round"),
                "title": round_entry.get("title"),
                "kernel_avg_us": avg_us,
                "kernel_delta_pct": delta,
                "precision_pass": precision,
                "kept_internally": round_entry.get("kept_internally") is True,
                "validation": round_entry.get("validation"),
            }
            # 轮级延迟（E2E 毫秒级，与同行算子级微秒分属两层——键名自带单位）：
            # 代理测了才有，缺席不补键（别让「没测」长得像「测出 0」）
            for key in (
                "ttft_ms",
                "tpot_ms",
                "ttft_reduction_pct",
                "tpot_reduction_pct",
            ):
                value = round_entry.get(key)
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    row[key] = float(value)
            kernel_rows.append(row)
    best_kernel = None
    gains = [
        float(r["kernel_delta_pct"])
        for r in kernel_rows
        if isinstance(r.get("kernel_delta_pct"), (int, float))
        and not isinstance(r.get("kernel_delta_pct"), bool)
    ]
    if gains:
        best_kernel = max(gains)
    # 两轴各自的最优降幅（没一轮交延迟＝None，不造 0）
    best_latency: dict[str, float] = {}
    for axis in ("ttft", "tpot"):
        values = [
            float(r[f"{axis}_reduction_pct"])
            for r in kernel_rows
            if isinstance(r.get(f"{axis}_reduction_pct"), (int, float))
            and not isinstance(r.get(f"{axis}_reduction_pct"), bool)
        ]
        if values:
            best_latency[f"best_{axis}_reduction_pct"] = max(values)
    return {
        "rounds": len(data["rounds"]),
        "best_round": data.get("best_round") if isinstance(
            data.get("best_round"), int
        ) and not isinstance(data.get("best_round"), bool) else None,
        "claimed_sum_pct": claimed_sum if numeric_claims else None,
        "kept_count": kept,
        # 算子级摘要（空列表＝该代理没交算子级读数；None＝一个数值都没有）
        "kernel_rounds": kernel_rows,
        "best_kernel_delta_pct": best_kernel,
        **best_latency,
        "precision_failed_rounds": precision_fail if precision_judged else None,
        "path": entry,
    }


# ---------------------------------------------------------------- 小工具


def _err(errors: list[FieldError], where: str, field: str, message: str) -> None:
    errors.append(FieldError(where, field, message))


def _is_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _check_str(
    group: dict,
    key: str,
    *,
    where: str,
    errors: list[FieldError],
) -> None:
    if not _is_str(group.get(key)):
        value = group.get(key)
        _err(
            errors,
            where,
            key,
            f"应为非空字符串，实际为 {type(value).__name__}（值 {value!r}）",
        )


def _reject_unknown(
    group: dict,
    vocab: frozenset[str],
    *,
    where: str,
    errors: list[FieldError],
) -> None:
    for key in [k for k in group if k not in vocab]:
        _err(
            errors,
            where,
            key,
            "不在该段结构键词表内（嵌套加键是契约变更，先过 schema 评审）",
        )


# ---------------------------------------------------------------- identity_echo


def _check_identity_echo(group: Any, *, path: str, errors: list[FieldError]) -> None:
    """identity_echo（v1.2④ 多机形态——nodes 逐节点）。

    与 brief.identity 的**比对**挂 v2（五裁⑤——字段保留、脊柱不强制拒收
    对账面）；本层钉形状：三键字符串＋nodes 列表（每节点 host 字符串、
    cards 非负整数列表）。回声残缺＝形状坏，仍是 schema 层的拒收面。
    """
    if not isinstance(group, dict):
        _err(
            errors,
            path,
            "identity_echo",
            f"类型应为对象，实际为 {type(group).__name__}",
        )
        return
    _reject_unknown(group, _ECHO_KEYS, where="identity_echo", errors=errors)
    for key in ("model_name", "framework_name", "framework_version"):
        _check_str(group, key, where="identity_echo", errors=errors)
    nodes = group.get("nodes")
    if (
        not isinstance(nodes, list)
        or not nodes
        or any(not isinstance(n, dict) for n in nodes)
    ):
        _err(
            errors,
            "identity_echo",
            "nodes",
            "应为非空的对象列表（v1.2④——单机＝恰一项；比对挂 v2）",
        )
        return
    for index, node in enumerate(nodes):
        where = f"identity_echo.nodes[{index}]"
        _reject_unknown(node, _ECHO_NODE_KEYS, where=where, errors=errors)
        _check_str(node, "host", where=where, errors=errors)
        cards = node.get("cards")
        if (
            not isinstance(cards, list)
            or not cards
            or any(
                isinstance(c, bool) or not isinstance(c, int) or c < 0 for c in cards
            )
        ):
            _err(
                errors,
                where,
                "cards",
                "应为非空的非负整数列表（与 brief.identity.hardware.nodes[].cards "
                "集合相等——比对归 v2）",
            )


# ---------------------------------------------------------------- proposals


def _check_proposal_paths(
    proposals: Any, *, path: str, errors: list[FieldError]
) -> list[str]:
    """proposals[]（路径制——五裁②）：每支＝产物件路径串。

    出：合法装载的路径列表。产物件本身的可解析性归装载器（坏一支拒一支
    不拦整轮），本层只钉「是路径串列表」。
    """
    if not isinstance(proposals, list):
        _err(
            errors,
            path,
            "proposals",
            f"类型应为路径字符串列表（五裁②——产物件路径，相对工作区），"
            f"实际为 {type(proposals).__name__}",
        )
        return []
    for index, entry in enumerate(proposals):
        if not _is_str(entry):
            _err(
                errors,
                path,
                f"proposals[{index}]",
                f"应为非空字符串路径（产物件相对工作区的路径），实际为 {entry!r}",
            )
    return [e for e in proposals if _is_str(e)]


def _check_proposal_body(
    proposal: dict,
    *,
    where: str,
    path: str,
    errors: list[FieldError],
) -> None:
    """§2.1 产物件字段面（validate_domain_proposal 的本体）。"""
    _reject_unknown(proposal, _PROPOSAL_KEYS, where=where, errors=errors)

    _check_str(proposal, "id", where=where, errors=errors)
    priority = proposal.get("priority")
    if isinstance(priority, bool) or not isinstance(priority, int) or priority < 1:
        _err(
            errors,
            where,
            "priority",
            f"应为 ≥1 的整数（脊柱按序逐测的次序），实际为 {priority!r}",
        )

    _check_str(proposal, "title", where=where, errors=errors)

    kind = proposal.get("kind")
    if kind not in PROPOSAL_KINDS:
        _err(
            errors,
            where,
            "kind",
            f"不在封闭词表内（{list(PROPOSAL_KINDS)}——apply 面按它分发），"
            f"实际为 {kind!r}",
        )

    _check_change(proposal.get("change"), kind=kind, where=where, errors=errors)
    _check_str(proposal, "rationale", where=where, errors=errors)

    refs = proposal.get("evidence_refs")
    if not isinstance(refs, list) or any(not _is_str(r) for r in refs):
        _err(
            errors,
            where,
            "evidence_refs",
            "应为字符串列表（指回 brief 证据——可审计推理链）",
        )

    _check_expected_effect(proposal.get("expected_effect"), where=where, errors=errors)
    _check_internal_validation(
        proposal.get("internal_validation"), where=where, errors=errors
    )

    if not isinstance(proposal.get("reversible"), bool):
        _err(
            errors,
            where,
            "reversible",
            f"应为布尔（审批分级参考），实际为 {proposal.get('reversible')!r}",
        )

    artifacts = proposal.get("artifacts")
    if not isinstance(artifacts, list) or any(not _is_str(a) for a in artifacts):
        _err(
            errors,
            where,
            "artifacts",
            "应为字符串列表（本提案证据文件，相对 evidence_dir）",
        )


def _check_change(
    change: Any, *, kind: Any, where: str, errors: list[FieldError]
) -> None:
    """change：变更面（增量只写 delta；config_snapshot 给完整生效面）。"""
    if not isinstance(change, dict):
        _err(
            errors,
            where,
            "change",
            f"类型应为对象（serving_flags/env/files 三面），实际为 {type(change).__name__}",
        )
        return
    _reject_unknown(change, _CHANGE_KEYS, where=f"{where}.change", errors=errors)
    delta = change.get("pd_parameter_delta")
    if kind == "pd_parameter_delta":
        if not isinstance(delta, dict) or not delta:
            _err(errors, f"{where}.change", "pd_parameter_delta", "PD 参数差异必须是非空对象")
        elif any(
            not isinstance(name, str)
            or not name
            or not isinstance(values, dict)
            or not (
                (set(values) == {"baseline", "winner"} and values["baseline"] != values["winner"])
                or (set(values) == {"operation", "winner"} and values["operation"] == "add")
                or (set(values) == {"operation", "baseline"} and values["operation"] == "remove")
            )
            for name, values in delta.items()
        ):
            _err(
                errors, f"{where}.change", "pd_parameter_delta", "每项须为不同的 baseline/winner 值或明确的 add/remove"
            )
        if change.get("serving_flags") or change.get("env") or change.get("files"):
            _err(errors, f"{where}.change", "pd_parameter_delta", "PD 差异不能混入其他变更面")
    elif delta is not None:
        _err(errors, f"{where}.change", "pd_parameter_delta", "仅 PD 参数差异提案允许该字段")
    for key in ("serving_flags", "env", "files"):
        if key not in change:
            _err(errors, f"{where}.change", key, "缺失（三面全在场、空面写空——apply 面不猜）")
    for key in ("serving_flags", "env"):
        if key in change and not isinstance(change[key], dict):
            _err(
                errors,
                f"{where}.change",
                key,
                "应为对象（旗标名/变量名→值；键形开放、结构封闭）",
            )
    files = change.get("files")
    if not isinstance(files, list):
        _err(errors, f"{where}.change", "files", "类型应为列表（文件补丁）")
    else:
        for i, entry in enumerate(files):
            _check_file_entry(entry, where=f"{where}.change.files[{i}]", errors=errors)

    # 差异可读面（可选）：changed_keys 是旗标名列表，baseline_flags 只覆盖这些键。
    # 两者缺席＝旧件（合法）；在场则须自洽，避免"改了 A 却标 B"的错账。
    changed = change.get("changed_keys")
    if changed is not None:
        if not isinstance(changed, list) or any(not _is_str(k) or not k for k in changed):
            _err(errors, f"{where}.change", "changed_keys", "应为非空字符串列表（旗标名）")
        elif len(set(changed)) != len(changed):
            _err(errors, f"{where}.change", "changed_keys", "旗标名重复")
    baseline_flags = change.get("baseline_flags")
    if baseline_flags is not None:
        if not isinstance(baseline_flags, dict):
            _err(errors, f"{where}.change", "baseline_flags", "应为对象（旗标名→基线值）")
        elif isinstance(changed, list) and all(isinstance(k, str) for k in changed) and not set(baseline_flags) <= set(changed):
            _err(
                errors,
                f"{where}.change",
                "baseline_flags",
                "只能覆盖 changed_keys 中的旗标",
            )

    # kind×change 非空对齐：声明的变更面必须有内容（空 delta＝什么都没改）
    if kind in ("serving_flags", "env", "files") and isinstance(change.get(kind), (dict, list)):
        if not change[kind]:
            _err(
                errors,
                f"{where}.change",
                kind,
                f"kind={kind} 而该面为空——空 delta 不是变更",
            )
    if kind == "config_snapshot":
        faces = [change.get(k) for k in ("serving_flags", "env", "files")]
        if all(not f for f in faces if isinstance(f, (dict, list))):
            _err(
                errors,
                f"{where}.change",
                "config_snapshot",
                "快照三面全空——完整生效面至少一面有内容",
            )


def _check_file_entry(entry: Any, *, where: str, errors: list[FieldError]) -> None:
    """files[] 条目：path＋sha256 必填（§4 hex64）；content 可选内联载荷。

    content 缺席时 apply 面从 artifacts 取件并验 sha——件不在 change 里在
    evidence 区，防篡改门同一家族。
    """
    if not isinstance(entry, dict):
        _err(errors, where, "entry", f"类型应为对象，实际为 {type(entry).__name__}")
        return
    _reject_unknown(entry, _FILE_ENTRY_KEYS, where=where, errors=errors)
    _check_str(entry, "path", where=where, errors=errors)
    sha = entry.get("sha256")
    if not isinstance(sha, str) or not _SHA256_RE.match(sha):
        _err(
            errors,
            where,
            "sha256",
            f"应为 64 位十六进制（防篡改门——防的是交付后被换件），实际为 {sha!r}",
        )
    if "content" in entry and not isinstance(entry["content"], str):
        _err(
            errors,
            where,
            "content",
            f"内联载荷应为字符串（大件走 artifacts 引用不内联），"
            f"实际为 {type(entry['content']).__name__}",
        )


def _check_expected_effect(effect: Any, *, where: str, errors: list[FieldError]) -> None:
    """expected_effect：声明效果（claim，非判定）——参照系＝brief.baseline_reference。"""
    if not isinstance(effect, dict):
        _err(
            errors,
            where,
            "expected_effect",
            f"类型应为对象，实际为 {type(effect).__name__}",
        )
        return
    _reject_unknown(effect, _EXPECTED_KEYS, where=f"{where}.expected_effect", errors=errors)
    _check_str(effect, "metric", where=f"{where}.expected_effect", errors=errors)
    delta = effect.get("delta_pct")
    if isinstance(delta, bool) or not isinstance(delta, (int, float)):
        _err(
            errors,
            f"{where}.expected_effect",
            "delta_pct",
            f"应为数值（非字符串——§4），实际为 {delta!r}",
        )
    if effect.get("confidence") not in CONFIDENCE_VALUES:
        _err(
            errors,
            f"{where}.expected_effect",
            "confidence",
            f"不在封闭枚举内（high/medium/low），实际为 {effect.get('confidence')!r}",
        )
    if not isinstance(effect.get("conditions"), str):
        _err(
            errors,
            f"{where}.expected_effect",
            "conditions",
            f"应为字符串（可为空——有条件成立的提案不冤杀），"
            f"实际为 {effect.get('conditions')!r}",
        )


def _check_internal_validation(
    iv: Any, *, where: str, errors: list[FieldError]
) -> None:
    """internal_validation：允许自证、标非权威（v1 多为空）。"""
    if not isinstance(iv, dict):
        _err(
            errors,
            where,
            "internal_validation",
            f"类型应为对象，实际为 {type(iv).__name__}",
        )
        return
    _reject_unknown(
        iv, _INTERNAL_VALIDATION_KEYS, where=f"{where}.internal_validation", errors=errors
    )
    if not isinstance(iv.get("self_tested"), bool):
        _err(
            errors,
            f"{where}.internal_validation",
            "self_tested",
            f"应为布尔，实际为 {iv.get('self_tested')!r}",
        )
    if iv.get("self_tested") is True:
        if iv.get("protocol") is None:
            _err(
                errors,
                f"{where}.internal_validation",
                "protocol",
                "self_tested=true 须给 protocol（跑了什么量具——没跑过就别自称自证）",
            )
        if iv.get("observed") is None:
            _err(
                errors,
                f"{where}.internal_validation",
                "observed",
                "self_tested=true 须给 observed（观测数落这里，终审仍归脊柱 pair）",
            )
    for key in ("protocol", "observed"):
        value = iv.get(key)
        if value is not None and not isinstance(value, (str, int, float, dict)):
            _err(
                errors,
                f"{where}.internal_validation",
                key,
                f"应为 null 或字符串/数值/对象，实际为 {type(value).__name__}",
            )


# ----------------------------------------------------------- claimed_summary


def _check_claimed_summary(
    group: Any,
    *,
    path: str,
    errors: list[FieldError],
) -> None:
    """claimed_summary：E2E 声明汇总——claim 列（权威数在脊柱侧账本）。

    v1.2②：``best_round`` 入列（指回 iteration_log 的轮次——诊断对照用，
    非必填：无内部迭代账的代理没有这个概念）。best_proposal_id 与本次
    交付的关联核对**挂 v2**（五裁⑤：v1 不做输入/输出一致性校验——claims
    是诊断列不是门；字段保留、形状在此钉死）。
    """
    if not isinstance(group, dict):
        _err(
            errors,
            path,
            "claimed_summary",
            f"类型应为对象，实际为 {type(group).__name__}",
        )
        return
    _reject_unknown(group, _CLAIMED_KEYS, where="claimed_summary", errors=errors)

    best = group.get("best_proposal_id")
    if best is not None and not _is_str(best):
        _err(
            errors,
            "claimed_summary",
            "best_proposal_id",
            f"应为 null 或非空字符串（有提案时代理自认的最优），实际为 {best!r}",
        )

    delta = group.get("claimed_e2e_delta_pct")
    if delta is not None and (
        isinstance(delta, bool) or not isinstance(delta, (int, float))
    ):
        _err(
            errors,
            "claimed_summary",
            "claimed_e2e_delta_pct",
            f"应为 null 或数值（声明列——脊柱实测落 measurements 列两列对照），"
            f"实际为 {delta!r}",
        )
    if group.get("claimed_vs") is not None and not _is_str(group.get("claimed_vs")):
        _err(
            errors,
            "claimed_summary",
            "claimed_vs",
            f"应为 null 或非空字符串（声明的对照基准），实际为 {group.get('claimed_vs')!r}",
        )
    _check_claimed_latency(group.get("claimed_latency"), errors=errors)
    _check_claimed_throughput(group.get("claimed_throughput"), errors=errors)

    best_round = group.get("best_round")
    if best_round is not None and (
        isinstance(best_round, bool) or not isinstance(best_round, int)
        or best_round < 1
    ):
        _err(
            errors,
            "claimed_summary",
            "best_round",
            f"应为 null 或 ≥1 的整数（v1.2②——iteration_log 的最优轮次），"
            f"实际为 {best_round!r}",
        )



def _check_claimed_latency(group: Any, *, errors: list[FieldError]) -> None:
    """claimed_latency：延迟声明面（TTFT/TPOT）——缺席合法、在场查型。

    为什么要有这个位（真机 115 实证）：代理其实在测 TTFT/TPOT——
    `kernel/c0-r1/evidence/pair/pair_result.json` 里逐轮都有
    ``mean_ttft_ms``/``mean_tpot_ms``，两侧中位也算了。但 claimed_summary
    此前只有一个吞吐口径的 ``claimed_e2e_delta_pct``，延迟**没有合法位置**，
    于是代理自造了 ``single_op_validation`` 这类表外键来承载——表外键会被
    验账器拒收，于是真实测出来的延迟数字连带整卷一起被拒。给它一个位置，
    测了就能用契约字段说。

    与脊柱侧两道延迟门的关系：本段是**声明列**（代理自报），
    ``objective.constraints.latency_slo``（绝对上限）与
    ``no_regression_axes``（相对回归）判的是**脊柱 pair 实测列**。两列
    分记、永不互换——claims 永不进门（§0 铁律三）。
    """
    if group is None:
        return
    if not isinstance(group, dict):
        _err(
            errors,
            "claimed_summary",
            "claimed_latency",
            f"应为 null 或对象（TTFT/TPOT 声明面），实际为 {type(group).__name__}",
        )
        return
    _reject_unknown(
        group, _CLAIMED_LATENCY_KEYS, where="claimed_summary.claimed_latency", errors=errors
    )
    # 四个毫秒位：非负数值或 null（0 合法——理论下限，不当坏值拦）
    for key in ("ttft_ms", "tpot_ms", "baseline_ttft_ms", "baseline_tpot_ms"):
        value = group.get(key)
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            _err(
                errors,
                "claimed_summary.claimed_latency",
                key,
                f"应为 null 或数值（毫秒），实际为 {value!r}",
            )
        elif float(value) < 0:
            _err(
                errors,
                "claimed_summary.claimed_latency",
                key,
                f"毫秒读数不应为负，实际为 {value}",
            )
    # 两个降幅位：**正＝变快**（名字自带方向；符号不校验——变慢是合法声明）
    for key in ("ttft_reduction_pct", "tpot_reduction_pct"):
        value = group.get(key)
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, (int, float))
        ):
            _err(
                errors,
                "claimed_summary.claimed_latency",
                key,
                f"应为 null 或数值（降幅％，正＝变快），实际为 {value!r}",
            )
    measured_vs = group.get("measured_vs")
    if measured_vs is not None and not _is_str(measured_vs):
        _err(
            errors,
            "claimed_summary.claimed_latency",
            "measured_vs",
            f"应为 null 或非空字符串（测量口径/对照说明），实际为 {measured_vs!r}",
        )


def _check_claimed_throughput(group: Any, *, errors: list[FieldError]) -> None:
    """claimed_throughput：吞吐声明面（候选与基线的绝对读数）——缺席合法、在场查型。

    为什么要有这个位（真机实证，联调 run …20261118-153829）：代理测出来的是
    一对绝对值——``AISBench adjacent pair 157.33 -> 169.78 qps (+7.91%)``。
    但 claimed_summary 此前只有 ``claimed_e2e_delta_pct`` 一个**百分比**位，
    两个绝对读数无处可放，于是代理把基线值塞进了 ``claimed_vs`` 的自由文本
    （``"same-window AISBench baseline (base-r2, 157.33 qps) on card 8"``），
    而候选的 169.78 qps **在交卷件里一个字都没留下**。塞进自由文本的数字
    机器读不出来，等于只在人眼前存在。这与当初给延迟开 ``claimed_latency``
    是同一类缺口：代理确实测了，契约没给位置。

    **与 claimed_e2e_delta_pct 的分工**：百分比只有那一个位置，本段不设
    百分比键——两个能各自独立填写的百分比迟早互相矛盾，而对不上的时候没有
    任何判据能说哪个对。本段放的是**算出那个百分比的两个原始读数**。

    键名自带单位（``throughput_qps``），与 brief 的 maximize 轴同一套词汇。
    与脊柱的关系同 claimed_latency：这里是**声明列**，权威数在脊柱侧账本，
    claims 永不进门（§0 铁律三）。
    """
    if group is None:
        return
    if not isinstance(group, dict):
        _err(
            errors,
            "claimed_summary",
            "claimed_throughput",
            f"应为 null 或对象（吞吐声明面），实际为 {type(group).__name__}",
        )
        return
    _reject_unknown(
        group,
        _CLAIMED_THROUGHPUT_KEYS,
        where="claimed_summary.claimed_throughput",
        errors=errors,
    )
    # 两个吞吐位：非负数值或 null（0 合法——真有一次都没跑完的形态）
    for key in ("throughput_qps", "baseline_throughput_qps"):
        value = group.get(key)
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            _err(
                errors,
                "claimed_summary.claimed_throughput",
                key,
                f"应为 null 或数值（每秒请求数），实际为 {value!r}",
            )
        elif float(value) < 0:
            _err(
                errors,
                "claimed_summary.claimed_throughput",
                key,
                f"吞吐读数不应为负，实际为 {value}",
            )
    measured_vs = group.get("measured_vs")
    if measured_vs is not None and not _is_str(measured_vs):
        _err(
            errors,
            "claimed_summary.claimed_throughput",
            "measured_vs",
            f"应为 null 或非空字符串（测量口径/对照说明），实际为 {measured_vs!r}",
        )


# ---------------------------------------------------------------- provenance


def _check_provenance(group: Any, *, path: str, errors: list[FieldError]) -> None:
    """provenance：审计面——代理自报身份＋起止/墙钟/turns（预算账本扣账依据）。"""
    if not isinstance(group, dict):
        _err(errors, path, "provenance", f"类型应为对象，实际为 {type(group).__name__}")
        return
    _reject_unknown(group, _PROVENANCE_KEYS, where="provenance", errors=errors)

    agent = group.get("agent")
    if not isinstance(agent, dict):
        _err(errors, "provenance", "agent", "类型应为对象（代理自报身份——版本进账本）")
    else:
        _reject_unknown(agent, _AGENT_KEYS, where="provenance.agent", errors=errors)
        for key in ("name", "version", "runtime"):
            _check_str(agent, key, where="provenance.agent", errors=errors)

    timing = group.get("timing")
    if not isinstance(timing, dict):
        _err(errors, "provenance", "timing", "类型应为对象（起止/墙钟/turns）")
    else:
        _reject_unknown(timing, _TIMING_KEYS, where="provenance.timing", errors=errors)
        for key in ("started", "ended"):
            _check_str(timing, key, where="provenance.timing", errors=errors)
        for key in ("wall_clock_s", "turns_used"):
            value = timing.get(key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                _err(
                    errors,
                    "provenance.timing",
                    key,
                    f"应为 ≥0 的整数（预算账本扣账依据），实际为 {value!r}",
                )

    if not isinstance(group.get("budget_exhausted"), bool):
        _err(
            errors,
            "provenance",
            "budget_exhausted",
            f"应为布尔（status=partial 的佐证），实际为 {group.get('budget_exhausted')!r}",
        )
