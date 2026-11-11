"""提案类动作的执行器：把 AI 的决定落成下游门禁读取的产物。

**"执行一个判断类动作"是什么意思**——agent 用自己的工具做判断（读交付件、检索能力、
写 patch），协调器负责**落盘与资源声明**。它不替 agent 思考，也不验证判断对不对；
它做的是让那个决定成为可被门禁消费、可被审计、可被重放的事实。

这与 Hyperloom 不同而非照搬：那边的可提案动作是具体操作（`integrate_patch`），有各自
的程序化 handler；这边的可提案动作**本身就是判断**（选哪个候选、Bound 是什么），
故"执行"只能是落盘。

由协调器落盘而非 agent 自己写，换来一条结构性质：``attribution.select`` 的"一轮只许
一个 selected"由写入方保证，而不是写完再校验。**写不进去**比**写进去再报错**强——后者
的产物已经脏了，而 resume 时谁来清理没有定义。

每个执行器都只做三件事：取提案内容、校验形式、落进约定产物。判断内容的对错不在此处
把关——那由后续门禁（AT-5/AT-6、OT-4 等）与流程闭环纠正。
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from msagent.tuner_orchestrator.executors import distill
from msagent.tuner_orchestrator.executors.base import (
    ERROR_CONTRACT,
    ERROR_ENVIRONMENT,
    ExecutorDeps,
    artifact,
    failed,
    succeeded,
)
from msagent.tuner_orchestrator.executors.operator import (
    SOC_GENERATIONS,
    msopprof_argv,
    msopprof_output_target,
)
from msagent.tuner_orchestrator.phases.predicates import readmission_ban_reason
from msagent.tuner_orchestrator.state import schema
from msagent.tuner_orchestrator.tasks.model import RunnerContext, TaskResult

__all__ = [
    "analyze",
    "bound_verdict",
    "edit",
    "locate",
    "plan",
    "register",
    "select",
]


def _round_dir(deps: ExecutorDeps, params: dict[str, Any]) -> Path:
    """入：``deps`` 共用依赖、``params`` 动作参数。出：本轮目录。"""
    return deps.run_dir / f"round-{int(params.get('round_no', 1))}"


def _read_json(path: Path) -> Any:
    """入：``path``。出：解析后的 JSON；不可读/损坏时为 None（调用方自行回落）。"""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _measured_duplicate(
    rounds_dir: Path, edit_round: int, diff: str, untracked: Any = ()
) -> dict[str, Any] | None:
    """比对当前 diff 与同口径纪元内前轮的**实测记录**（``op.edit`` 的同款拦截）。

    入：``rounds_dir`` 本算子的 ``rounds/`` 目录、``edit_round`` 当前迭代轮次、
    ``diff`` 刚从工作树生成的 diff 文本、``untracked`` 未纳入 diff 的新增文件。
    出：撞车时为该轮记录（轮号 + ``perf.json`` 的读数，给失败消息引用）；无撞车
    为 None。

    比对对象是 perf 落盘的**编辑指纹**而非盘上的 patch（真机 #1）：同轮多次落盘
    时 patch 会被后来者覆盖，而 perf 的章记的是"测量那一刻盘上那份编辑"——
    拿提议指纹对 perf 章才是"这份 diff 被量过没有"的直接证据。章失配（测的是
    同轮更早的另一份编辑）或无章（升级前的旧产物）即拦截不成立：没量过的重跑
    是补测，不是重复实验。比对范围是 ``rounds/1..edit_round-1``，归档目录
    （``rounds-*``）不在其中，跨口径纪元的重试不受此限。
    """
    from msagent.tuner_orchestrator.phases import op_machine as om

    # 指纹含未纳入 diff 的新增文件：只比 diff 文本会把"同 diff 不同新增文件"的
    # 两份编辑判成同款（口径与 om.edit_fingerprint 同源）
    digest = om.edit_fingerprint(diff, untracked)
    for index in range(1, max(edit_round, 1)):
        perf = _read_json((rounds_dir / str(index)) / "perf.json")
        if not isinstance(perf, dict) or not perf.get("measured"):
            continue
        if perf.get("measured_diff_sha256") != digest:
            continue
        return {"round": index, **perf}
    return None


def _hotspots(deps: ExecutorDeps, params: dict[str, Any]) -> tuple[Path, dict | None]:
    """入：``deps``、``params``。出：``(候选池路径, 内容)``；不可读时内容为 None。"""
    path = _round_dir(deps, params) / "hotspots.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return path, None
    return path, data if isinstance(data, dict) else None


def _no_candidate_detail(candidates: list, op: str) -> str:
    """入：``candidates`` 候选列表、``op`` 要找的算子名。出：找不到时的说明。

    **报错要指向真正该改的东西。** 原先一律报"候选池里没有算子 X"，而那句话把矛头
    指向提案方（你报了个不存在的算子）；真机上的实际情况是候选池自己用的是 ``name``
    键而不是 ``op``——**提案给的名字是对的，是候选池的形态不对**。指错方向的代价是
    让人去查提案，而问题在产物里。

    三种情形分别说清：池空、键名不对、名字确实不在池里（此时列出池里有什么）。
    """
    if not candidates:
        return f"候选池为空，无法定位 {op}——候选应由 attribution.analyze 先写出"
    keys = {k for c in candidates if isinstance(c, dict) for k in c}
    if "op" not in keys:
        present = (
            sorted(keys & {"name", "operator", "kernel", "op_name"}) or sorted(keys)[:6]
        )
        return (
            f"候选池里的候选没有 op 键（现有键如 {present}），故按算子名找不到 {op}。"
            "**这不是提案给错了名字，是候选池的形态不对**——它应由 "
            "attribution.analyze 按契约写出，字段名以 op 为准"
        )
    available = [str(c.get("op")) for c in candidates if isinstance(c, dict)][:8]
    return f"候选池里没有算子 {op}；池中现有：{'、'.join(available)}"


def _write(path: Path, payload: Any) -> None:
    """入：``path`` 目标路径、``payload`` 可序列化内容。出：无。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def _card_pin_sighting(command: Any) -> str:
    """入：``command`` 基准命令（str/list）、或 ``msopprof_argv`` 的返回（argv
    列表）。出：见到的 ``ASCEND_RT_VISIBLE_DEVICES=…`` 分词原文；没见到为空串。

    **只找不复现**：门查字面，不做外卡比对——``op.plan`` 执行器手上没有 run
    的卡配置，而提案永远不该带卡号（控制面按 run 配置注入），任何形态都是
    复述，见即拒。执行器侧的 ``_foreign_card_pin`` 保留兜底（它还拦不经提案
    的消费路径），两道门同一条纪律。
    """
    if isinstance(command, str):
        text = command
    elif isinstance(command, (list, tuple)):
        text = " ".join(str(item) for item in command)
    else:
        return ""
    for chunk in text.split():
        if chunk.startswith("ASCEND_RT_VISIBLE_DEVICES="):
            return chunk
    return ""


# ---------------------------------------------------------------- ATTRIBUTION


def analyze(context: RunnerContext, deps: ExecutorDeps) -> TaskResult:
    """把归因结论落成候选池，并落 G 步判断记录（v7 S3c）。

    入：``context.task.params`` 需含 ``scope``（分析哪些分布）、``candidates``
    （候选清单，每项需 ``op`` / ``source`` / ``score_pct``）、``non_operator``
    （瓶颈是否非算子类）、``rationale``（判读理由）、``expected_leverage_pct``
    （预计杠杆%）、``facts``（依赖事实）；支持 ``drill_down``、``round_no``。
    出：产物为 ``round-N/hotspots.json``（候选池）与 ``round-N/attribution_plan.json``
    （G 步判断记录，S1-6 schema）。

    **候选池此前没有产出方，这是真机第一次走到执行器层查出来的。** 三个提案动作里
    ``locate`` 与 ``select`` 都是**写回**候选池（前者补源码定位与 shape，后者标选中），
    而没有任何动作创建它——于是从干净起点进 ATTRIBUTION 时两者都报"候选池不可读"，
    而那正是真实流程的起点（第一轮进来时它当然不存在）。

    前四次真机尝试都没暴露它：前三次没走到执行器层，第四次投了一份残缺产物——
    **候选池存在（虽然键名不对），于是"不可读"这条路径被夹具绕过去了**。夹具不保真
    不只是浪费一次调起，它还能掩盖缺陷。

    职责分三步递进，与候选池的契约对齐（``source_path``/``shapes_topn`` 只对选中
    候选必填）：本动作建池（全 pending）→ ``locate`` 补定位 → ``select`` 标选中。

    **合并而非覆盖。** 同一轮内重复提案时按算子名合并：更新占比与来源，但不动
    ``source_path`` / ``shapes_topn`` / ``status``——否则一次重复提案会把 ``locate``
    与 ``select`` 已经做的工作清掉，而清掉不报错。

    **判断记录（S3c）**：attribution_plan.json 从"分析范围审计件"升格为 G 步判断
    记录——栈指纹由控制面组（:func:`distill.stack_fingerprint` 单源，「栈变了计划
    就该重派生」的对账面）、候选由池镜像（op/source/score_pct），判断面三要素
    （rationale／expected_leverage_pct／facts）由提案方给。两份产物同提案原子落盘：
    判断面缺件则整提案拒收（池也不写）——「判断不给理由等于没判断」是 S1-6
    schema 的契约，不是本执行器的自由裁量。老 ``scope``/``drill_down`` 不丢档：
    逐条折进 ``facts`` 首部（它们本就是依赖事实）。
    """
    params: dict[str, Any] = context.task.params
    raw = params.get("candidates")
    if not isinstance(raw, list):
        return failed(
            "缺少候选清单（candidates）——候选池是本阶段的交付物，而 locate/select "
            "都是往里写回，没有它们无从下手。瓶颈非算子类时给空列表并置 "
            "non_operator=true。提案里带上 candidates 后重提",
            ERROR_CONTRACT,
        )
    non_operator = bool(params.get("non_operator"))
    if not raw and not non_operator:
        return failed(
            "候选清单为空但未声明 non_operator——两者必有其一："
            "要么给出候选，要么说明瓶颈不在算子上（AT-2 据它路由到非算子收尾）",
            ERROR_CONTRACT,
        )

    round_no = int(params.get("round_no", 1))
    path, existing = _hotspots(deps, params)
    merged: dict[str, Any] = existing if isinstance(existing, dict) else {}
    pool: list[dict[str, Any]] = [
        item for item in (merged.get("candidates") or []) if isinstance(item, dict)
    ]
    by_op = {str(item.get("op")): item for item in pool if item.get("op")}

    for item in raw:
        if not isinstance(item, dict):
            return failed(
                f"候选项应为对象，实际为 {type(item).__name__}"
                "——把候选项改成对象后重提",
                ERROR_CONTRACT,
            )
        op = str(item.get("op") or "")
        if not op:
            return failed("候选项缺少算子名（op）——补上 op 后重提", ERROR_CONTRACT)
        target = by_op.get(op)
        if target is None:
            target = {"op": op, "status": "pending"}
            pool.append(target)
            by_op[op] = target
        # 只更新本动作负责的那几项；定位与选中的结果不动
        for key in ("source", "score_pct", "dsl", "capability", "evidence_rank0"):
            if item.get(key) is not None:
                target[key] = item[key]
        target.setdefault("status", "pending")

    merged.update({"round": round_no, "non_operator": non_operator, "candidates": pool})
    errors, _ = schema.validate_hotspots(merged, path=f"round-{round_no}/hotspots.json")
    if errors:
        # **写不进去比写进去再报错强**：不合规的候选池会让 AT-1 恒假而看不出原因，
        # 而这里把字段错误直接回给提案方，它读了能改（与交接产物的回显同源）
        shown = [str(e) for e in errors[:8]]
        more = (
            f"（另有 {len(errors) - len(shown)} 项）"
            if len(errors) > len(shown)
            else ""
        )
        return failed(
            "候选池字段校验未通过，未落盘：" + "；".join(shown) + more
            + "——按所列字段修正提案后重提",
            ERROR_CONTRACT,
        )

    # G 步判断记录（S3c）：先组、先验——判断面缺件整提案拒收，池与计划同生共死
    plan_path = _round_dir(deps, params) / "attribution_plan.json"
    facts: list[str] = []
    if params.get("scope"):
        facts.append(f"scope: {params['scope']}")
    if params.get("drill_down"):
        facts.append(f"drill_down: {params['drill_down']}")
    given_facts = params.get("facts")
    if isinstance(given_facts, list):
        facts.extend(
            str(item) for item in given_facts if str(item).strip()
        )
    plan = {
        "stack_fingerprint": distill.stack_fingerprint(deps.run_dir, round_no),
        "candidates": [
            {
                "op": item.get("op"),
                "source": item.get("source"),
                "score_pct": item.get("score_pct"),
            }
            for item in pool
            if isinstance(item, dict) and item.get("op")
        ],
        "rationale": params.get("rationale"),
        "expected_leverage_pct": params.get("expected_leverage_pct"),
        "facts": facts,
    }
    plan_errors = schema.validate_attribution_plan(
        plan, path=f"round-{round_no}/attribution_plan.json"
    )
    if plan_errors:
        shown = [str(e) for e in plan_errors[:8]]
        more = (
            f"（另有 {len(plan_errors) - len(shown)} 项）"
            if len(plan_errors) > len(shown)
            else ""
        )
        return failed(
            "判断记录（attribution_plan.json）字段校验未通过，未落盘："
            + "；".join(shown) + more
            + "——rationale／expected_leverage_pct／facts 是 G 步判断的三面"
            "（判读理由／预计杠杆／依赖事实），补齐后重提",
            ERROR_CONTRACT,
        )

    _write(path, merged)
    _write(plan_path, plan)
    rel = path.relative_to(deps.run_dir).as_posix()
    return succeeded(
        artifacts=[
            artifact(rel, "hotspots"),
            artifact(
                plan_path.relative_to(deps.run_dir).as_posix(), "attribution_plan"
            ),
        ],
        metrics={
            "candidates": len(pool),
            "non_operator": non_operator,
            "pending": sum(1 for c in pool if c.get("status") == "pending"),
        },
        evidence=[
            {"path": rel, "fields": ["candidates[].op", "candidates[].score_pct"]}
        ],
    )


def locate(context: RunnerContext, deps: ExecutorDeps) -> TaskResult:
    """把源码定位与实际调用 shape 写回对应候选。

    入：``context.task.params`` 需含 ``op``；支持 ``source_path``、``shapes_topn``、
    ``call_chain``、``round_no``。
    出：更新 ``round-N/hotspots.json`` 中该候选的字段。

    写回而非另起文件：候选池是候选的唯一载体，定位结果散在别处会让 AT-5/AT-6 读不到。
    """
    params: dict[str, Any] = context.task.params
    op = str(params.get("op") or "")
    if not op:
        return failed(
            "缺少算子名，不知道把定位结果写回哪个候选"
            "——提案里带上 op 后重提",
            ERROR_CONTRACT,
        )

    if params.get("shapes_topn") and not params.get("shapes_source"):
        return failed(
            "给了 shape/dtype 清单但没说它们是从哪读出来的（shapes_source）——"
            "基线、采集与精度套三处同用这组值，写错不报错而三处一起错。"
            "给出来源：哪份交付件的哪一列，dtype 若是从源码确认的就给文件与行号",
            ERROR_CONTRACT,
        )

    path, data = _hotspots(deps, params)
    if data is None:
        return failed(
            "候选池不可读——定位结果须写回候选，而候选池是其唯一载体；"
            "先跑建池动作生成候选池，再重提本任务",
            ERROR_CONTRACT,
        )
    candidates = data.get("candidates") or []
    target = next(
        (c for c in candidates if isinstance(c, dict) and c.get("op") == op), None
    )
    if target is None:
        return failed(
            _no_candidate_detail(candidates, op)
            + "——先跑建池动作把该候选写进候选池，再重提",
            ERROR_CONTRACT,
        )

    for key in (
        "source_path",
        "shapes_topn",
        "shapes_source",
        "call_chain",
        "attribution_status",
    ):
        if params.get(key) is not None:
            target[key] = params[key]
    _write(path, data)
    rel = path.relative_to(deps.run_dir).as_posix()
    return succeeded(
        artifacts=[artifact(rel, "hotspots")],
        metrics={"op": op, "shapes": len(target.get("shapes_topn") or [])},
    )


def select(context: RunnerContext, deps: ExecutorDeps) -> TaskResult:
    """把某个候选标记为本轮选中。

    入：``context.task.params`` 需含 ``op`` 与 ``dsl``（ascendc | triton | torch）；
    支持 ``selection_rationale``、``round_no``；双源候选（池里 ``source`` 是列表）
    须另给单值 ``source``（vllm-ascend | vllm | cann）——选中即定夺回灌改哪个仓。
    出：更新 ``round-N/hotspots.json``。

    **"一轮只许一个 selected"由此处保证，而非事后校验。** 写入前先把已有的 selected
    降回 pending，故多选在结构上做不到——写不进去比写进去再报错强：后者的产物已经脏了，
    而 resume 时谁来清理没有定义。
    """
    params: dict[str, Any] = context.task.params
    op = str(params.get("op") or "")
    if not op:
        return failed("缺少算子名，不知道选中哪个候选——提案里带上 op 后重提", ERROR_CONTRACT)

    if not params.get("dsl"):
        return failed(
            "缺少 dsl（ascendc | triton | torch）——选中即承诺用哪条工具链，"
            "编译与机制选择都据它走。schema 不强制它存在，故这里拦住：空着不报错，"
            "但后面每一步都少一个本该知道的事实。提案里带上 dsl 后重提",
            ERROR_CONTRACT,
        )

    # **双源候选的定夺通道（真机 27B round-2 两连拒）。** 候选池允许未选中候选带
    # 来源列表（同一热点在 vllm-ascend 与 cann 两侧都有可改处），而交接门要求
    # 选中候选的 source 须单值——回灌要确定改哪个代码仓。当时 agent 已把单值
    # source 放进提案参数（coordinator.db 的 params_json 可证），而本动作不消费
    # 它、落盘照抄池里的列表：门要求的事在 agent 唯一的写回通道里递不进去，
    # 整轮拖到 handoff 才死，两发 attempt 烧完——与 converged 两义同族（一个
    # 字段两套契约）。现在此处消费：给了就校验后写回；候选仍是列表而没给，
    # 任务层拒绝并指路，把整轮级停泊换成会话内可自纠的失败。
    source = params.get("source")
    if source is not None and (
        not isinstance(source, str) or source not in schema.CANDIDATE_SOURCE_VALUES
    ):
        return failed(
            "source 须为词表内单值（"
            + " | ".join(schema.CANDIDATE_SOURCE_VALUES)
            + f"），实际为 {source!r}——选中即承诺回灌改哪个代码仓，列表与"
            "词表外的值写不进选中记录。给一个单值 source 后重提",
            ERROR_CONTRACT,
        )

    path, data = _hotspots(deps, params)
    if data is None:
        return failed(
            "候选池不可读，无法标记选中"
            "——先跑建池动作生成候选池，再重提本任务",
            ERROR_CONTRACT,
        )

    candidates = data.get("candidates") or []
    target = next(
        (c for c in candidates if isinstance(c, dict) and c.get("op") == op), None
    )
    if target is None:
        return failed(
            _no_candidate_detail(candidates, op)
            + "——先跑建池动作把该候选写进候选池，再重提",
            ERROR_CONTRACT,
        )

    # **AT-4 准入禁令的提案期镜像（真机 1.95 ATTRIBUTION round-2 实锤）。**
    # 上一轮正式判死的算子被重选为 selected：select 写盘成功、任务 succeeded，
    # 随后被 phase 门拦下转 next_candidate 自环——自环唯一的盘面效果是追加
    # 历史条目，而 agent 已收工、无人换选，状态机 1.1s/tick 空转数百下
    # （pingpong 熔断对自环豁免、idle 视迁移为进展、max-ticks 拦在千位）。
    # 在写盘前拦下，与 source 单值门同一条道理：写盘后再由交接门拒，一轮
    # 已经烧完。拒因与豁免读 freeze 同一个单源函数（env_or_build /
    # below_threshold 可复活，其余判死不进本轮 selected）。
    ban_reason = readmission_ban_reason(deps.run_dir, op)
    if ban_reason:
        return failed(
            f"候选 {op} 被 AT-4 准入禁令拦下（拒因 {ban_reason}，档案 "
            "state/rejected_ops.json）——上一轮正式判死的算子本轮不得再选；"
            "env_or_build / below_threshold 拒因可复活、此拒因不在豁免列。"
            "从池里换选其他 pending 候选后重提",
            ERROR_CONTRACT,
        )

    # 定夺缺口在写盘前拦下：写盘后再由交接门拒，一轮已经烧完（attempt-1 的
    # 真实形态：select 成功、selected 候选带着来源列表落盘，两发 attempt 之一
    # 就死在这）。
    current = target.get("source")
    if source is None and not (
        isinstance(current, str) and current in schema.CANDIDATE_SOURCE_VALUES
    ):
        return failed(
            f"候选 {op} 现有来源是 {current!r}，而选中候选的 source 须单值——"
            "选中即定夺回灌改哪个代码仓。提案里带上单值 source（"
            + " | ".join(schema.CANDIDATE_SOURCE_VALUES)
            + "）后重提",
            ERROR_CONTRACT,
        )

    demoted = []
    for item in candidates:
        if item is not target and item.get("status") == "selected":
            item["status"] = "pending"
            demoted.append(item.get("op"))
    target["status"] = "selected"
    # **选中即承诺用哪条工具链。** schema 只要求"选中候选的 dsl 须单值"而不要求它
    # 存在，于是真机上选中的那条 dsl 是 None——校验过了、AT 门禁也不查，但它一路
    # 流到 scope.json、折算报告与机制选择里都是空的。谁也不报错，只是后面每一步
    # 都少一个它本该知道的事实。
    target["dsl"] = params["dsl"]
    if source is not None:
        # 落进双源中的一支：选哪支是 agent 的判断，此处只保证单值形态落盘
        target["source"] = source
    if params.get("selection_rationale"):
        target["selection_rationale"] = params["selection_rationale"]

    _write(path, data)
    rel = path.relative_to(deps.run_dir).as_posix()
    return succeeded(
        artifacts=[artifact(rel, "hotspots")],
        metrics={"selected": op, "demoted": demoted},
        evidence=[{"path": rel, "fields": ["candidates[].status"]}],
    )


# ---------------------------------------------------------------- OPERATOR_TUNING


def plan(context: RunnerContext, deps: ExecutorDeps) -> TaskResult:
    """记录本轮调优的采集用例与机制选择。

    入：``context.task.params`` 需含 ``op``；支持 ``msopprof_args``（采集参数）、
    ``accuracy_command``（工程自带的精度测试命令）、``accuracy_covers``（该命令
    覆盖被改实现的依据）、``accuracy_regex``（精度读法）、
    ``accuracy_suite_error_codes``（套件自爆退出码，#50——见校验段）、
    ``align_command``（参考对齐两腿命令，刀8 Step 2——kernel/C++ 轮的测量
    前数值门，纯 .py 轮不消费）、``compile_target``（编译目标算子名，生效门
    批件——build.sh --ops 的实参，缺省回落热点算子名）、``effectiveness``
    （生效判据 {artifact, check}——csrc/cann_builtin 轮必填，探针核测量进程
    加载账）、``soc``/``soc_basis``（芯片代际及其依据，
    配置没配时由提案补上）、``mechanism``、``cases``、``round_no``。
    出：产物为 ``round-N/tuning/<op>/plan.json``；带 shape 修正时一并写回
    ``round-N/hotspots.json``。

    **这份产物是确定性动作的参数来源**：``op.msopprof`` 的采集参数与 ``op.accuracy``
    的精度命令都从这里取。设计里说"采集参数可由 agent 提案，执行权在代码"——参数经
    此落盘，执行仍归协调器，两者由此分开。

    **给了精度命令就必须说明它覆盖被改的那段实现。** 真机上部署侧确认候选算子有工程
    自带的精度测试，而那个测试 import 的是 ``worker.v2.sample.penalties`` 里的符号，
    候选的源码路径却是 ``ops/triton/bincount.py`` 的另一个符号——**两者是否同一实现
    没人确认过**。若不是，测试照样全绿，而改动根本没被测到：这是"绿的测试什么都没
    证明"，比没有测试更危险，因为它给出的是虚假的安全感。
    """
    params: dict[str, Any] = context.task.params
    op = str(params.get("op") or "")
    if not op:
        return failed(
            "缺少算子名，无法定位调优产物目录——提案里带上 op 后重提",
            ERROR_CONTRACT,
        )

    readers = [params.get("timing_regex"), params.get("timing_json_field")]
    if params.get("benchmark_command") and not any(readers):
        return failed(
            "给了基准命令但没说怎么从它的输出里读耗时——不同工程的 harness 输出格式"
            "不同，控制面不猜。给 timing_regex（第一个捕获组取数值）或 "
            "timing_json_field（输出 JSON 里的字段名，单行与完整文档皆可）之一"
            "——补上后重提",
            ERROR_CONTRACT,
        )
    # 提交门卡号契约（0029 真机先例：门放行、执行器才拦——一次拒收＝run-block
    # 加 resume 一圈；门查在 op 会话内即拒即改）。提案永远不该带卡号：控制面按
    # run 配置注入，复述任何值（哪怕是本 run 的卡）都拆掉了注入这道防线
    pin = _card_pin_sighting(params.get("benchmark_command"))
    if pin:
        return failed(
            f"benchmark_command 复述了卡号（{pin}）——提案不得复述卡号，卡由"
            "控制面按 run 配置注入。跑在分配外的卡上挤的是别人的任务，而且"
            "那份计时数也不可信（别人的负载在同一张卡上）。去掉该前缀后重提",
            ERROR_CONTRACT,
        )
    # 量具文件声明（#51，真机 115 r30 实锤）：基准命令调用的脚本路径清单。
    # 声明了它，控制面才把文件内容计入量具身份——脚本修对即换身份、连败账
    # 自动清，不必重提 op.plan；不声明则脚本修复不清账（身份不变），须改
    # 命令重提。相对路径相对 run 目录解析（绝对路径原样）——派发与对账两侧
    # 从同一份 plan 出发，解析规则只有一条
    bench_files = params.get("benchmark_files")
    if bench_files is not None and (
        not isinstance(bench_files, list)
        or any(not isinstance(p, str) or not p.strip() for p in bench_files)
    ):
        return failed(
            "benchmark_files 须为字符串路径清单（基准命令调用的量具脚本，如 "
            '["bench/allreduce_bench.py"]；绝对路径原样使用，相对路径相对 '
            "run 目录解析）。声明后修脚本即换量具身份、连败账自动清；空清单"
            "视同未声明——把 benchmark_files 改成字符串路径清单后重提",
            ERROR_CONTRACT,
        )
    # 对齐命令（刀8 Step 2）：kernel/C++ 轮测量前数值门的两腿命令。与基准命令
    # 同一条纪律——形态在此拦、卡号不得复述（两腿由控制面注入同一张卡）。不设
    # 为必填：纯 .py 轮不消费它，缺了只拦 kernel 类轮的测量（执行器 fail-loud
    # 指路重提）
    align_command = params.get("align_command")
    if align_command is not None and not (
        isinstance(align_command, str)
        and align_command.strip()
        or isinstance(align_command, list)
        and align_command
        and all(isinstance(p, str) and p.strip() for p in align_command)
    ):
        return failed(
            "align_command 须为非空命令行字符串或非空字符串列表（对齐两腿的命令"
            "本体；腿身份/输出路径/shape 清单/seed 经 ALIGN_LEG/ALIGN_OUTPUT/"
            "ALIGN_SHAPES/ALIGN_SEED 环境变量传入，不拼命令行）——把 align_command"
            " 改成可用形态后重提",
            ERROR_CONTRACT,
        )
    pin = _card_pin_sighting(align_command)
    if pin:
        return failed(
            f"align_command 复述了卡号（{pin}）——提案不得复述卡号，卡由控制面按 "
            "run 配置注入（对齐两腿与基准命令同一条纪律）。去掉该前缀后重提",
            ERROR_CONTRACT,
        )
    # 生效门两字段（11-04 批）：compile_target＝编译目标算子名（build.sh --ops 的
    # 实参——编辑落 common 代码而热点算子名换算不出编译目标时显式申报；缺省回落
    # 热点算子名，故不设必填）；effectiveness＝生效判据，探针按它核测量进程加载
    # 账。形态在此拦；必填性（csrc/cann_builtin）在执行器面 fail-loud——提案面
    # 判不了编辑树的编译形态，形态判定在树上（与 align_command 的必填性同款）
    compile_target = params.get("compile_target")
    if compile_target is not None and (
        not isinstance(compile_target, str) or not compile_target.strip()
    ):
        return failed(
            "compile_target 须为非空字符串（build.sh --ops 的编译目标算子名，"
            "如编辑落在 matmul 公共代码而热点算子是 MatMulV2 时报 "
            "mat_mul_v3）——改成可用形态后重提；不声明则按热点算子名编译",
            ERROR_CONTRACT,
        )
    effectiveness = params.get("effectiveness")
    if effectiveness is not None:
        # 局部名避开模块级 artifact()（声明件工厂）——本函数尾段要用它
        eff_artifact = (
            effectiveness.get("artifact") if isinstance(effectiveness, dict) else None
        )
        eff_check = effectiveness.get("check") if isinstance(effectiveness, dict) else None
        if (
            not isinstance(eff_artifact, str)
            or not eff_artifact.strip()
            or eff_artifact != eff_artifact.strip()
            or eff_check not in ("basename", "path_suffix")
        ):
            return failed(
                "effectiveness 须为 {artifact: 期望命中测量进程加载账的件名"
                "（不带首尾空白）, check: basename|path_suffix}（生效门判据——"
                "csrc/cann_builtin 轮必填；check 建议用 path_suffix：隔离安装根"
                "确定，后缀能钉住「新装那一份」，避免同名 vendor 份顶账——"
                "M1 病灶即 vendor 份命中名字而主派件没换）——改成可用形态后重提",
                ERROR_CONTRACT,
            )
    # 采集参数的形态在此拦下，判定与执行器同一份（msopprof_argv）：列表是现成
    # argv；字典只认 command——真机两轮提案的自然产出都是"说明键 + 一条整串
    # 命令行"，唯一可执行的是那条命令。分开写两份判定会漂成"提案收下了、
    # 执行器跑不了"，而这种不一致不报错，只在真机上多花一轮调起才撞上
    collect_args = params.get("msopprof_args")
    if collect_args is not None:
        _argv, form_error = msopprof_argv(collect_args)
        if form_error:
            return failed(
                form_error + "——按报错修正采集参数形态后重提", ERROR_CONTRACT
            )
        # 卡号契约同款（采集与基准同一条纪律）：采集命令同样由控制面注入卡，
        # bash -c 的整串或列表项里见即拒
        pin = _card_pin_sighting(_argv)
        if pin:
            return failed(
                f"msopprof_args 复述了卡号（{pin}）——提案不得复述卡号，卡由"
                "控制面按 run 配置注入（采集与基准同一条纪律）。去掉该前缀"
                "后重提",
                ERROR_CONTRACT,
            )
        # 采集件的落点是控制面的验收目录（manifest 登记与下游 bound 分析都从
        # tuning/<op>/msopprof/ 读），而这条约定此前没在任何 agent 可见面声明过
        # ——真机 27B 的 plan 把 --output 指到 tuning 根的自命名目录：msprof 采集
        # 成功、四件 CSV 完好，验收目录空，三次同败熔断（每次约 255s）。在此钉成
        # 门：--output 必须给、且必须是验收目录的绝对路径；执行器侧同款提取
        # （msopprof_output_target）做落空诊断，兜存量盘与不经提案的写盘路径
        expected_output = _round_dir(deps, params) / "tuning" / op / "msopprof"
        collect_output = msopprof_output_target(collect_args)
        if collect_output is None:
            return failed(
                f"msopprof_args 里没给 --output——msprof 会把交付件落在运行目录"
                f"（工程仓）里，而采集件由控制面在 {expected_output} 验收。重提时"
                "--output 给该目录的绝对路径",
                ERROR_CONTRACT,
            )
        if not (
            collect_output.is_absolute()
            and collect_output.resolve() == expected_output.resolve()
        ):
            return failed(
                f"msopprof_args 的 --output 指到 {collect_output}，而采集件由控制面"
                f"在 {expected_output} 验收（清单登记与下游分析都从那里读）——"
                "msprof 采集成功了验收也是空的（真机 27B 三次同败于此）。重提时"
                "--output 给该目录的绝对路径；相对路径不收——msprof 的运行目录是"
                "工程仓，相对落点必错位",
                ERROR_CONTRACT,
            )
    if params.get("accuracy_command") and not params.get("accuracy_covers"):
        return failed(
            "给了精度命令但未说明它覆盖被改的实现（accuracy_covers）——"
            "测试存在不等于它测到你改的那段：若测的是另一条路径上的同名实现，"
            "它会照样全绿而改动未被覆盖。请给出从测试入口到被改符号的调用链",
            ERROR_CONTRACT,
        )
    # 精度读法与耗时读法同一条纪律：退出码是外壳的，不是结论的（真机 27B：
    # serve 未起、:8003 拒连，aisbench 外壳照样退出码 0——"pass": true 假阳性
    # 落进 events 档案）。给了 accuracy_regex 的精度命令按"退出码 0 且输出
    # 命中读数"双重判据收账；孤立的 regex（没有精度命令）编译了也没处用
    accuracy_regex = params.get("accuracy_regex")
    if accuracy_regex is not None and not params.get("accuracy_command"):
        return failed(
            "给了 accuracy_regex 但没有 accuracy_command——精度读法挂在精度命令"
            "的输出上，孤立的正则没有可判读的对象——给上 accuracy_command（或"
            "去掉 accuracy_regex）后重提",
            ERROR_CONTRACT,
        )
    if accuracy_regex is not None:
        try:
            re.compile(str(accuracy_regex))
        except re.error as exc:
            return failed(
                f"accuracy_regex 不是可用的正则（{exc}）——执行器侧编译不了，"
                "测量时才会炸，损失一轮调起——把 accuracy_regex 改成可用正则后重提",
                ERROR_CONTRACT,
            )
        # 过转义签名门（真机 27B run A 定谳：plan 写成 "accuracy":\\s*"pass"
        # ——反斜杠双写在正则里要求输出中真有字面反斜杠，JSON 精度行永远没有，
        # exit 0 三连 contract_violation 熔断；而它编译完全合法，上面这道编译
        # 预检拦不住）。字面反斜杠后跟 s/d/w/b/n 类字母在读数正则里没有合法
        # 用例——宁可拦紧：误拦的代价是改写后一轮重提（反馈环兜着），漏放的
        # 代价是「跑三次才死」。把死点从运行期提到提交期
        if re.search(r"\\\\[sdwbnSDWBN]", str(accuracy_regex)):
            return failed(
                f"accuracy_regex={accuracy_regex!r} 反斜杠双写（如 \\\\s 形态）"
                "——疑似多包了一层转义：这个形态要求输出里真有字面反斜杠，精度"
                "输出（JSON 行）里不会有，运行时会变成「exit 0 但正则永不命中」"
                "的契约违例连死（真机 27B 三连熔断实录）。把正则改单层转义"
                "（\\s 而非 \\\\s）后重提",
                ERROR_CONTRACT,
            )
    # 套件自爆退出码（#50，真机 1.95 r27）：apply_penalties 套件首跑第一用例
    # 自爆 exit 3，执行器只认「非 0 即未通过」，把套件自身的崩溃记成
    # accuracy_pass=false 照走 ACCURACY_FAIL_RETRY——烧 edit_round、逼换机制，
    # 而机制从未被测过（九用例 0 跑成）。退出码语义是**套件自己定的**（该套件
    # 1=异常、2=断言失败、3=套件错误；pytest 又是另一套），控制面不猜——由
    # 提案按套件源码声明哪些码表示「套件自身错误＝测量无效」。声明了的码，
    # 执行器判任务失败不落精度结论、判定层把在盘旧记录视为无效重派重测
    suite_codes = params.get("accuracy_suite_error_codes")
    if suite_codes is not None and not params.get("accuracy_command"):
        return failed(
            "给了 accuracy_suite_error_codes 但没有 accuracy_command——错误码"
            "语义挂在精度命令的套件上，孤立的清单没有可判读的对象——给上 "
            "accuracy_command（或去掉该清单）后重提",
            ERROR_CONTRACT,
        )
    if suite_codes is not None:
        if not isinstance(suite_codes, list) or not suite_codes or any(
            isinstance(code, bool) or not isinstance(code, int) for code in suite_codes
        ):
            return failed(
                "accuracy_suite_error_codes 须为非空整数清单（套件自爆退出码，"
                "如 [3]）——退出码语义见套件源码的 exit 编码约定，非整数项"
                "无法与命令退出码比对——把清单改成非空整数列表后重提",
                ERROR_CONTRACT,
            )
    # 收益方向词表在此拦（基线执行器同款判定）：吞吐/带宽类读数不给 higher，
    # 之后每一步的收益符号都是反的，且不报错
    timing_direction = params.get("timing_direction")
    if timing_direction is not None and timing_direction not in ("lower", "higher"):
        return failed(
            "timing_direction 只认 lower（读数越小越好，如耗时）或 higher（越大"
            "越好，如吞吐/带宽），收到的是 {timing_direction!r}。benchmark_command "
            "读出来的是吞吐/带宽类读数时必须显式给 higher——方向错了整场收益判定"
            "颠倒——把 timing_direction 改成 lower 或 higher 后重提",
            ERROR_CONTRACT,
        )
    # 反向防线（真机 115 r6 实证）：读数字段名本身是耗时语义（kernel_avg_us、
    # latency_ms、duration_ns……）却声明 higher——劣化会被折算成正收益过门。
    # 词表取子串：单位词（us/ms/ns/micro/milli/nano）与耗时词（latency/
    # duration/elapsed/time）。误伤方向只是多一轮重提（反馈环兜着），漏放
    # 方向是符号反了整场颠倒——宁可拦紧
    if timing_direction == "higher":
        reader_text = " ".join(
            str(r) for r in readers if r
        ).lower()
        duration_hit = next(
            (
                word
                for word in (
                    "us", "ms", "ns", "latency", "duration",
                    "elapsed", "time", "micro", "milli", "nano",
                )
                if word in reader_text
            ),
            None,
        )
        if duration_hit is not None:
            return failed(
                f"timing_direction=higher 但读数来源带耗时语义（命中 {duration_hit!r}）——"
                "读数越小越好（耗时类）必须给 lower：higher 会把劣化折算成收益，"
                "符号反了不报错，直到门禁放行假收益。若读数确为吞吐/带宽类，"
                "请换成吞吐语义的读数字段（如 throughput、tokens_per_sec）再给 higher",
                ERROR_CONTRACT,
            )

    # 芯片代际与依据成对收（与 accuracy_command/accuracy_covers 同一条纪律），词表
    # 与基线执行器同一份（SOC_GENERATIONS）——分开写两份会漂成"提案收下了执行器
    # 拒收"。**只认代际串**：型号串（如 Ascend910B3）推不出代际，收下它不会报错，
    # 只会把结果静默记到错的代际名下。配置（e2e_config.yaml 的 soc）已给时提案
    # 不必重复给——规划器取值时配置侧优先
    soc = params.get("soc")
    if soc is not None:
        soc = str(soc).strip()
        if soc not in SOC_GENERATIONS:
            return failed(
                f"soc 只认代际串 {'/'.join(SOC_GENERATIONS)}，收到的是 "
                f"{params.get('soc')!r}——型号串推不出代际，记档会静默落在错的代际"
                "名下，而代际决定这些数字能和什么比。对照同场既有 run 的"
                " resolved.json/plan.json 里记的值给出代际，并在 soc_basis 里说明"
                "现场型号与版本如何对应到这一代",
                ERROR_CONTRACT,
            )
        if not (
            isinstance(params.get("soc_basis"), str) and params["soc_basis"].strip()
        ):
            return failed(
                "给了 soc（芯片代际）但没给 soc_basis——无据的代际等于把整场结果"
                "记到说不清出处的一代名下。给出依据：现场 npu-smi 型号与 "
                "CANN/torch_npu 版本如何对应到这一代，或抄录同场既有 run 记录的"
                "出处",
                ERROR_CONTRACT,
            )

    # 提交门 work_dir 契约（27B 真机 0032-0038 五连败实证：plan 的 work_dir 指了
    # 「克隆将来才会建的落点」，门放行、执行器/子进程才炸——FileNotFoundError 落
    # 派发层 crash 兜转，三条路全死〔不走 op_plan_refused、进不了量具连败账、
    # kind 桶烧三笔熔断〕，resume 只重演同参秒败）。基准/采集/精度三处消费都拿
    # work_dir 当命令的 cwd，「等那棵树建出来才存在」的位置不是工作目录——克隆
    # 落点是 op.edit 执行期的事，不经本字段。检查只挂基准消费面字段，不触碰
    # op.edit 的克隆落点参数（阶段感知）。相对路径先锚 run 目录再核——锚定是
    # 控制面自己的口径（``_anchor_work_dir`` 同一条归一纪律）
    claimed = str(params.get("work_dir") or "").strip()
    if claimed:
        from msagent.tuner_orchestrator.executors import patch as pt

        anchored = pt._anchor_work_dir(deps, claimed)  # noqa: SLF001 - 归一纪律单点
        if anchored is None or not anchored.is_dir():
            where = f"，锚定后为 {anchored}" if anchored is not None else ""
            return failed(
                f"基准与采集命令的工作目录 work_dir 须是现场已存在的目录——收到 "
                f"{claimed!r}{where}。基准量的是当前实现，「克隆之后才会有」的"
                "位置不是工作目录：克隆落点由 op.edit 阶段执行期自建，写进 "
                "work_dir 会让基准、采集、精度三处都死在同一个 FileNotFoundError"
                "上。改提现存目录（对照 0.5B 先例 round-N/tuning 一类现场目录）"
                "后重提",
                ERROR_CONTRACT,
            )

    # 硬件上限证据只收非空字符串：它会被原样记进停止判读的 detail，供人事后
    # 核查"当时凭什么说到了硬件上限"。裸 true / 空串等于让提案一句话终止整场
    # 调优，而这正是停止准则刻意留给脚本按配置判的事
    hardware_limit = params.get("hardware_limit_evidence")
    if hardware_limit is not None and not (
        isinstance(hardware_limit, str) and hardware_limit.strip()
    ):
        return failed(
            "hardware_limit_evidence 只收非空字符串——须是可核查的证据陈述"
            "（如 msopprof 的带宽/计算利用率对设备理论峰值的占比与数据出处），"
            "裸 true 或空串不收。证据是否足以终止由停止准则按 run 级配置采信，"
            "不由提案自证",
            ERROR_CONTRACT,
        )
    # **shape/dtype 修正通道。** 候选池里记录的 shapes_topn 是归因时落下的，而它可能
    # 错——真机验出过：记录写着 bfloat16，而那个算子是整数计数（token id 与计数），
    # 实际 dtype 是 int64。错的记录会被规划器原样塞进 op.baseline 的参数、冻进
    # scope.json，于是"基准实际用的 shape"与"记录锁定的 shape"不一致，正是不可比
    # 对账的入口。修正走本动作而不是 attribution.locate：locate 的阶段 scope 只有
    # ATTRIBUTION，而需要修正的时刻在调优中段；且"采集用例"本就是本动作的职责域。
    if params.get("shapes_topn") and not params.get("shapes_source"):
        return failed(
            "给了修正的 shape/dtype 清单但没说来源（shapes_source）——"
            "修正一个无据可查的值等于把一个错的换成另一个错的。"
            "给出来源：哪份交付件的哪一列，dtype 若是从源码确认的就给文件与行号",
            ERROR_CONTRACT,
        )
    corrected = params.get("shapes_topn") is not None
    hotspots_rel = ""
    if corrected:
        path, data = _hotspots(deps, params)
        if data is None:
            return failed(
                "给了 shape/dtype 修正，但候选池不可读——修正须写回候选记录；"
                "先跑归因建池生成候选池，再重提修正",
                ERROR_CONTRACT,
            )
        target = next(
            (
                c
                for c in data.get("candidates") or []
                if isinstance(c, dict) and c.get("op") == op
            ),
            None,
        )
        if target is None:
            return failed(
                _no_candidate_detail(data.get("candidates") or [], op)
                + "——先跑建池动作把该候选写进候选池，再重提",
                ERROR_CONTRACT,
            )
        # 只改这两个键，status 等其余字段一概不动——修正不是重新归因
        target["shapes_topn"] = params["shapes_topn"]
        target["shapes_source"] = params["shapes_source"]
        _write(path, data)
        hotspots_rel = path.relative_to(deps.run_dir).as_posix()

    payload = {
        "op": op,
        "msopprof_args": params.get("msopprof_args"),
        # 容差只能来自工程现有测试：此处只记命令，不替它构造
        "accuracy_command": params.get("accuracy_command"),
        # 精度读法（与 timing_regex 同位）：精度结论按「退出码 0 且输出命中读数」
        # 双重判据收账——退出码是外壳的不是结论的（真机 27B 服务未起假 pass）
        "accuracy_regex": params.get("accuracy_regex"),
        # 该命令为何能覆盖被改实现（调用链/import 链）。缺它则上面已判失败
        "accuracy_covers": params.get("accuracy_covers"),
        # 套件自爆退出码（#50）：这些码表示套件自身错误＝测量无效，执行器与
        # 判定层同源消费（见上面校验段的真机现场）
        "accuracy_suite_error_codes": suite_codes,
        # 基准命令与耗时读法：result_saver 只记录不测量，故耗时须由工程自带
        # benchmark 或设备上的计时 harness 测出，而那条命令是项目特有的。
        # 与精度命令同一条纪律：命令由提案给，执行权在控制面。
        "benchmark_command": params.get("benchmark_command"),
        "timing_regex": params.get("timing_regex"),
        "timing_json_field": params.get("timing_json_field"),
        # 收益方向：读数本身不带"大小等于好"的信息。耗时类缺省 lower；吞吐/带宽类
        # 必须显式给 higher——词表外的值上面已拦。换了口径（含方向）会让已建基线
        # 过期，协调器据此拨回 OP_BASELINE 重测
        "timing_direction": timing_direction,
        "timing_method": params.get("timing_method"),
        "mode": params.get("mode"),
        # 量具文件（#51）：量具身份键的一部分（``om.bench_failure_state`` 的
        # 文件指纹读它），类型已在校验段拦下
        "benchmark_files": params.get("benchmark_files"),
        # 对齐命令（刀8 Step 2）：kernel/C++ 轮数值门的口径，随基线冻进 scope
        # （op.baseline 派发参数从 plan 取它）。payload 白名单漏键＝「提了、
        # 落盘即丢」，soc/soc_basis 真机先例（26/50 轮全烧）同款防线
        "align_command": params.get("align_command"),
        # 生效门两键（11-04 批）：生效判据与编译目标，随基线冻进 scope（op.baseline
        # 派发参数从 plan 取它们）——白名单漏键同款防线
        "compile_target": params.get("compile_target"),
        "effectiveness": params.get("effectiveness"),
        # 芯片代际与依据：配置（e2e_config.yaml 的 soc）缺时由提案补上，词表与依据
        # 上面已拦。op.baseline 的派发参数从 plan 取它（resolved 或 plan 双源）——
        # 此前 payload 白名单漏了这两个键，agent 提了、落盘即丢，双源皆空被拒又调
        # agent 重提（再丢）：真机 27B 的三个 attempt 会话（26/50 轮）全烧在这个
        # 环上
        "soc": soc,
        "soc_basis": params.get("soc_basis"),
        # 工程命令的工作目录。相对路径的测试与 harness 在控制面的工作目录里找不到
        "work_dir": params.get("work_dir"),
        "mechanism": params.get("mechanism"),
        "cases": params.get("cases"),
        "rationale": params.get("rationale"),
        # 剩余与已证伪的机制：停止准则的"候选耗尽"规则读它们（见
        # op_machine.iteration_state）。不给则两者为空，那条规则不触发
        "remaining_mechanisms": params.get("remaining_mechanisms"),
        "exhausted_mechanisms": params.get("exhausted_mechanisms"),
        # 硬件上限证据：停止准则"硬件上限"规则的输入（见 op_machine.iteration_state
        # 与 stop_condition_eval.py）。bound 分析判得已接近硬件上限时给出，上面
        # 已拦裸断言。默认仅记录不终止——是否采信由 run 级 stop_conditions 配置
        # 决定，提案不能自证收手
        "hardware_limit_evidence": params.get("hardware_limit_evidence"),
    }
    path = _round_dir(deps, params) / "tuning" / op / "plan.json"
    # bound 纪元的推进键＝采集基准身份，不是 plan 落盘这个动作（刀三，1.95
    # 三撞定谳）：提交门的门指引会要求 op.edit 前重提 op.plan（机制收口等
    # 程序性重提），mtime 口径下重提即推进纪元——刚落的 bound 判读被程序性
    # 动作作废，op.edit 按纪元失配拒收，门与门互相顶牛（r004 op.edit-0011
    # 三撞同因）。采集基准（msopprof_args＋work_dir，``collect_args_signature``
    # 单点）没换则沿旧纪元，判读与交付件顶账不变；真换了照旧推进。旧盘无
    # 键由 ``plan_epoch`` 回落 mtime——升级前在盘的判读照旧对账
    import time

    from msagent.tuner_orchestrator.phases import op_machine as om

    prev_plan = _read_json(path)
    signature = om.collect_args_signature(
        params.get("msopprof_args"), params.get("work_dir")
    )
    prev_epoch = om.plan_epoch(path.parent)
    if (
        isinstance(prev_plan, dict)
        and om.collect_args_signature(
            prev_plan.get("msopprof_args"), prev_plan.get("work_dir")
        )
        == signature
        and prev_epoch is not None
    ):
        payload["prof_epoch"] = prev_epoch
    else:
        payload["prof_epoch"] = time.time()
    payload["prof_fingerprint"] = signature
    _write(path, payload)
    rel = path.relative_to(deps.run_dir).as_posix()
    declared = [artifact(rel, "op_plan")]
    if hotspots_rel:
        # 改了候选池就必须连同声明：任务声明即摘要重登记，漏了它登记会停留在
        # 旧摘要上，派发后门禁拿旧摘要对新内容，把一次有据修正判成篡改（真机
        # round-1 就此阻塞过）。locate 与 select 写回候选池时都带这条声明
        declared.append(artifact(hotspots_rel, "hotspots"))
    return succeeded(
        artifacts=declared,
        metrics={
            "has_accuracy_command": bool(payload["accuracy_command"]),
            "has_coverage_evidence": bool(payload["accuracy_covers"]),
            # 芯片代际是否由本提案给出——task_done 的可见事实；配置侧给的则
            # False（与 has_accuracy_command 的"记录什么"同款语义）
            "has_soc": bool(soc),
            # 修正是要被看见的事实：一份改过 dtype 的候选记录，事后对账时得知道它
            # 在哪一步被谁改过，而不是发现"与归因时的值不一样"却查不出为什么
            "shapes_corrected": corrected,
        },
    )


def bound_verdict(context: RunnerContext, deps: ExecutorDeps) -> TaskResult:
    """落盘证据化的 Bound 判定。

    入：``context.task.params`` 需含 ``op``、``bound``、``evidence``、``confidence``；
    支持 ``counter_evidence``、``channel``、``basis``、``round_no``。
    ``channel`` 是判读通道（词表 ``msopprof``|``backup``，缺省 ``msopprof``
    ＝旧盘兼容）：``backup`` 给 msopprof CLI 覆盖不了的算子留弹性判读路
    （辩点 4 拍板：放宽弹性＋保留可审计），此时 ``basis``（判读引用的交付件
    或 diagnose-* 文档）必填——通道选择与判读依据落盘可回放，审计不丢。
    出：产物为 ``round-N/tuning/<op>/bound.json``——OT-4 的输入。

    **无证据不得先猜瓶颈**：缺证据链或置信度即判失败，不落盘。落一份没有证据的判定
    比不落更糟——OT-4 会放行它，而后面整条调优路线都建立在一个没人能反驳的结论上。
    """
    params: dict[str, Any] = context.task.params
    op = str(params.get("op") or "")
    if not op:
        return failed(
            "缺少算子名，无法定位调优产物目录——提案里带上 op 后重提",
            ERROR_CONTRACT,
        )

    missing = [k for k in ("bound", "evidence") if not params.get(k)]
    if params.get("confidence") is None:
        missing.append("confidence")
    if missing:
        return failed(
            f"Bound 判定缺 {'、'.join(missing)}——无证据不得先猜瓶颈，"
            "落一份无法被反驳的判定比不落更糟——提案里补上所缺字段后重提",
            ERROR_CONTRACT,
        )

    # 判读通道核（辩点 4 拍板：放宽弹性＋保留可审计）：msopprof 是缺省正路
    # （bound_analyze 初筛），backup 给 CLI 覆盖不了的算子留弹性路——但通道
    # 选择与判读依据必须落盘可回放。backup 而无 basis ＝只借了弹性没留审计
    # 面，拒收并指路；basis 不做路径存在性核验（diagnose-* 文档在 skill 包内，
    # 存在性核验会错杀文档引用——「可回放」＝声明与依据在盘上，事后查得到）。
    channel = str(params.get("channel") or "msopprof")
    if channel not in ("msopprof", "backup"):
        return failed(
            "判读通道不在词表（msopprof|backup）："
            f"收到 {channel}——msopprof＝bound_analyze 初筛路（缺省），"
            "backup＝CLI 覆盖不了该算子时的备用判读路——改用词表值后重提",
            ERROR_CONTRACT,
        )
    basis = params.get("basis")
    if channel == "backup" and not basis:
        return failed(
            "backup 通道的判读缺 basis——弹性判读必须留下依据：引用的交付件"
            "（如 torch_npu profiler 交付件）或 diagnose-* 文档的哪一节，"
            "带上 basis 后重提——通道选择与判读依据落盘可回放，审计不丢",
            ERROR_CONTRACT,
        )

    payload = {
        "bound": params["bound"],
        "evidence": params["evidence"],
        "confidence": params["confidence"],
        "counter_evidence": params.get("counter_evidence"),
        "channel": channel,
        "basis": basis,
    }
    from msagent.tuner_orchestrator.phases import op_machine as om

    base_dir = _round_dir(deps, params) / "tuning" / op
    # 盖当前采集纪元戳（⑥b，10-29 用户）：提交门核「verdict 纪元＝当前采集
    # 纪元」，换了采集基准（刀三：程序性重提不推进纪元）后旧 verdict 按失配
    # 拒收——presence-gated 静默沿用路径在提交侧封口。口径与判定侧陈旧键控
    # 同一单点（``plan_epoch``）
    payload["prof_epoch"] = om.plan_epoch(base_dir)
    path = base_dir / "bound.json"
    _write(path, payload)
    rel = path.relative_to(deps.run_dir).as_posix()
    return succeeded(
        artifacts=[artifact(rel, "op_bound")],
        metrics={
            "bound": params["bound"],
            "confidence": params["confidence"],
            "channel": channel,
        },
        evidence=[{"path": rel, "fields": ["bound", "evidence", "channel", "basis"]}],
    )


def edit(context: RunnerContext, deps: ExecutorDeps) -> TaskResult:
    """提交本轮的单变量改动——**记它实际改了什么，不记它声称改了什么**。

    入：``context.task.params`` 需含 ``op``；支持 ``variable``（本轮改的那一个变量）、
    ``work_dir``（只用于核对）、``diff``（只用于核对）、``edit_round``、``round_no``。
    出：产物为 ``round-N/tuning/<op>/rounds/<i>/patch.diff``。

    **op.edit 即提交**（①②，10-29 拍板）：会话主循环内改-测循环（改工程树 →
    run_test 测 → 自判）不落此门；走到这里的就是把本轮改动交上去判收——四检查
    全过＝接纳（候选登记、无中间态直达审查），任何一项不过＝拒收并指路。本函数
    是接纳判定的**唯一判定点**：机器判定节（``_candidate_edit``）不复核提交物，
    只看接纳产物在不在。

    改动仍由 agent 在工程仓里写（部署侧那台机上 vllm-ascend 是 editable 安装且
    import 直接解析到工程仓，所以改在隔离副本里根本测不到）；本执行器做五件事：

    1. **工作树由控制面定**，不取提案给的路径：主树取 ``resolved`` 的
       ``vllm_ascend_root``；主树干净而配置的上游仓（``vllm_root``）有改动时选
       上游树——算子 kernel 真身可在上游 vllm 仓，编辑落上游时主树结构上不可能
       出现该改动，单树口径会把真编辑判成"工作树没有任何改动"（真机 r25 验出）。
       resolved 两树都干净时，提案给的 ``work_dir`` 若核验为 run 目录内带改动
       的 git 仓则采信为第三棵树（``cann_auto_clone`` 预授权的算子源仓——对 CANN
       内置算子，工程仓根本不含被改文件，控制面又不知道 agent 把它克隆到了哪；
       真机 27B：真实编辑 +11/-2 落在克隆仓，收账面只认两棵树，真改动被判空
       diff）。提案路径与选中的树不一致只记录、不判失败——真改在别处的话各棵
       树必然干净，第 3 条会以更准确的措辞拦住，而为一个非必填项判失败只是
       扣分。
    2. **diff 从工作树 ``git diff`` 生成**。此前这里把提案里的 ``diff`` 字段直接
       落盘，记下的是它声称改了什么；一份记录着未发生之事的产物比没有产物更糟，
       因为后面每一步都会信它。
    3. **工作树干净即失败**。"说改了而磁盘上没改"必须报出来，否则会落下一份空 diff，
       而它看起来与"改了但 diff 没取到"完全一样。失败文案只对**选中的树**说「没有」，
       并带选树说明、声称树未采信原因与出路（真机 115 0032：真改动在 agent 自主
       克隆仓、work_dir 缺失，假话文案＋note 丢弃让下段会话与排障都只能靠猜）。
    4. **落盘位置由控制面定**（轮号与迭代轮次都取 ``state/op-r{N}.json`` 与任务
       自带的轮号，不取意图体参数），且**与已实测过的前轮 diff 相同即拒**——
       同一份改动用同一把量尺再量一遍不会有新信息；**critic redirect 在案时
       豁免**（回炉重审的处方正是同 diff 补证重提，豁免记 ``duplicate_exempted``
       入 edit 记录）。
    5. **提交门四检查**：读数半边（OT-6 精度 pass 树绑定——accuracy 记录须与
       本次编辑同指纹且 pass，套件自爆按未测到算；perf 读数同指纹在场）与机制
       清单收口（remaining 清空或 exhausted 带证据）。四检查与契约解析/指纹门
       全过＝接纳；缺半边拒收指路 run_test 先测后提（②翻面：双轨兜底退役，
       提交不触发控制面测量），fail 拒收指路回滚换机制，清单缺口指路 op.plan
       收口（④：停止判定归 agent，清单是收手的防悬空凭据）。
    """
    from msagent.tuner_orchestrator.executors import patch as pt

    params: dict[str, Any] = context.task.params
    op = str(params.get("op") or "")
    if not op:
        return failed(
            "缺少算子名，无法定位调优产物目录——提案里带上 op 后重提",
            ERROR_CONTRACT,
        )

    tree, note = pt.resolve_edit_tree(deps, claimed=params.get("work_dir"))
    if not tree:
        # 取不到工程仓根是**环境问题**，不是提案问题：提案没义务给这个事实，而门禁
        # 也查不了它。错记成契约违规会让那条"门禁要求须覆盖执行器拒收"的契约测试
        # 失效——那条不变式只对"提案内容的毛病"成立
        return failed(note, ERROR_ENVIRONMENT)

    generated = pt.generate_diff(deps, tree, claimed=params.get("diff"))
    if not generated.ok:
        # 真机 115 0032：改动真实落盘在 agent 自主克隆仓、声称 diff 与磁盘逐字合，
        # 但第三树通道没接住（work_dir 缺失/未过核验），拒绝文案照字面读＝「磁盘
        # 上没有任何改动」＝假话，且选树 note 在失败路径上整段丢弃（metrics_json
        # 为空）。修两面：说真话＋给出路（work_dir 填克隆仓路径重提即接通第三
        # 树通道）；note 与 claimed 核验结果随失败行落盘。agent_task_failures 把
        # error 截到 400 字——出路句放前面，截断也截不到它
        claim = params.get("work_dir")
        diagnostics = {"tree": tree, "work_dir": claim, "tree_note": note or None}
        if not pt.tree_status(deps, tree).is_git:
            return failed(generated.detail, ERROR_ENVIRONMENT, metrics=diagnostics)
        # 工作树在、是 git 仓、而没有改动：这一条确实是提案的毛病——它声称改了而磁盘
        # 上没改。门禁查不了（门禁不该去看文件系统），故这是个已知的反馈缺口：
        # 任务失败不走 policy_denial，agent 收不到可据以修正的东西
        no_claim = "" if claim else "提案没带 work_dir，第三树通道无从核验；"
        way_out = (
            "若改动在 agent 自主克隆的仓里（cann_auto_clone 预授权面），work_dir "
            "填该克隆仓路径重提即接通第三树通道；若改动还没写盘，先写盘再重提这份提案"
        )
        return failed(
            generated.detail + "；" + no_claim + way_out + (f"；{note}" if note else "")
            + "——按上面对照修正 work_dir 或先写盘，再重提这份提案",
            ERROR_CONTRACT,
            metrics=diagnostics,
        )

    # 落盘位置由控制面定（真机 #28b）：continue 之后控制面已把 edit_round 递增，
    # 而意图体里带的还是它提案当时以为的旧值——真机上 agent 带着 edit_round:1 重提，
    # 产物把 rounds/1/patch.diff 覆盖了。``state/op-r{N}.json`` 由协调器单写、是
    # 子状态的唯一事实源；读不到（如手工恢复的残盘）回落意图值并在 metrics 注明
    # 来源，判定复盘时才看得出这份产物挂在哪个口径上。轮号同理取任务自带的
    # 控制面值，不信 args 里的
    round_no = int(context.task.round_no or 1)
    op_state = _read_json(deps.run_dir / "state" / f"op-r{round_no}.json")
    if isinstance(op_state, dict) and op_state.get("edit_round"):
        edit_round = int(op_state["edit_round"])
        edit_round_source = "control"
    else:
        edit_round = int(params.get("edit_round") or 1)
        edit_round_source = "intent"
    tuning_base = deps.run_dir / f"round-{round_no}" / "tuning" / op

    # 同款改动拦截（真机 #28c）：plan 拒收有 plan_sha256 键控，edit 这边此前没有。
    # 只拦"同一口径纪元内、且这份 diff 被实测过"——比对对象是 perf 落盘的编辑
    # 指纹而非盘上 patch（真机 #1：同轮多次落盘会覆盖 patch，章才是"量过谁"
    # 的直接证据），重跑一遍不会有新信息；章失配（测的是同轮更早的另一份编辑）
    # 或无章（没测过/升级前旧产物）时重试是合法的补测。归档的 ``rounds-*``
    # 天然不在比对范围内：跨口径纪元重试同款改动是正当的——旧量尺量错了，
    # 正该再量一次
    duplicate = _measured_duplicate(
        tuning_base / "rounds", edit_round, generated.diff, generated.untracked
    )
    duplicate_exempted = None
    if duplicate is not None:
        # redirect 回炉豁免（1.95 serial 4 实锤）：critic 判 redirect（证据不足、
        # 回来补证重审）时，同 diff 重提正是 redirect 的处方——重复门拦的本是
        # 「无指示的原样重提」（同改动再跑无新信息），不该把回炉也拦死：两条
        # 机器声音相抵时，会话听哪条都走不通，处方被门吃掉会让 redirect 场景
        # 的候选在 critic 未重审下终结。verdict 取 critic.json 现行版（本口径
        # 纪元目录）——豁免面在提交时刻跑，复审尚未覆写、锚现行 verdict 语义
        # 正确（刀3 换锚后两门各锚各的时点：迁移检索改读本门落的
        # ``duplicate_exempted`` 章，勿再并轨）。豁免不静默：edit 记录落
        # ``duplicate_exempted``，离线复算分得清「过了门」与「门没开」
        critic = _read_json(tuning_base / "critic.json")
        if isinstance(critic, dict) and critic.get("verdict") == "redirect":
            duplicate_exempted = "critic_redirect"
        else:
            speedup = duplicate.get("speedup_pct")
            word = (
                "改善" if isinstance(speedup, (int, float)) and speedup >= 0
                else "劣化"
            )
            return failed(
                f"这份改动与第 {duplicate['round']} 轮完全相同，而那一轮已实测过："
                f"speedup {speedup}%（{word}，改后 {duplicate.get('after_us')}µs vs "
                f"基线 {duplicate.get('baseline_us')}µs）。同一份改动再跑一遍不会有新"
                "结果——先回退那一轮的改动，再重提别的变量或方向",
                ERROR_CONTRACT,
            )

    round_dir = tuning_base / "rounds" / str(edit_round)
    round_dir.mkdir(parents=True, exist_ok=True)

    # 时效绑定（P2.7，run_test 通道）：本轮已有实测产物时，其指纹须与本次提交的
    # 编辑一致——测的是 A、提交的是 A′，数字与改动的对应关系就被静默偷换了。
    # 会话内 run_test 的读数盖的是测量时刻的工作树指纹（operator.py 的盖章
    # 回落）；本次提交的 patch 与测量时同树即同 diff、同指纹。**此门只拦失配**：
    # 缺失不再放行（②翻面，10-29 拍板——「缺半边交机器补测」的双轨兜底随九态
    # 撤而退役），由下方读数半边检查拒收并指路 run_test 先测后提。指纹为 None
    # 的产物（无可归因改动时测的）在此不拦——读数半边按未测处理。
    # **在写 patch.diff 之前**：拒了的提交不该改动轮目录现场
    from msagent.tuner_orchestrator.phases import op_machine as om

    fingerprint = om.edit_fingerprint(generated.diff, generated.untracked)
    stale = [
        name
        for name in ("accuracy.json", "perf.json")
        if isinstance(
            (record := _read_json(round_dir / name)), dict
        )
        and record.get("measured_diff_sha256") not in (None, fingerprint)
    ]
    if stale:
        # 教导缺口两连拒实锤（1.95 r003 op.edit-0045/0046）：两代会话都读懂了
        # 拒绝、都没执行「先重测」——serial 24 的「重提合法」论证恰说中病灶：
        # 它预期无 perf 记录会按「缺半边」交机器补测，而门对测过别的树的旧读数
        # 走的是拒；会话的心智模型停在旧顺序循环（「控制面将从树收 diff、复起
        # 服务并执行 perf」）。改-测循环一节与 skill 明路教的调用形态漏读，拒绝
        # 文案是唯一保证在失败当口被读到的面，必须自带可执行指引：点名工具调
        # 用形态、说破「提交不触发代跑」、按失配清单给 kind
        example = stale[0].removesuffix(".json")
        kinds = "、".join(name.removesuffix(".json") for name in stale)
        order = "（先 accuracy 后 perf）" if len(stale) > 1 else ""
        return failed(
            "测量后工作树已变化：" + "、".join(stale)
            + " 的读数属于改动前的树（指纹对不上）。提交不会触发控制面测量，"
            "机器不代跑——测过别的树的旧读数只能由你在会话内重测"
            '刷新：`run_tool(tool_name="run_test", tool_args={"kind": "'
            + example + '"})`，需重测 ' + kinds + order
            + "。读数落盘后重提这份改动，本条拒绝即消除",
            ERROR_CONTRACT,
        )

    # bound 纪元核（⑥b，10-29 用户）：本候选已有 Bound 判读时，其纪元须等于
    # 当前采集纪元（``plan_epoch`` 同一单点）——**换了采集基准**（采集参数或
    # 工程树，``collect_args_signature``）重提 op.plan 后旧判读不再顶新账，
    # 失配拒收指路重跑；程序性重提不推进纪元（刀三），不会误作废判读。
    # **只核「在场而陈旧」**：判读不在场归 OT-4 位置的判定（BOUND_ANALYSIS
    # 停留等判读），不在此越权；旧盘上的 bound.json 不带 prof_epoch 键也不核
    # （判定侧的键控已兜住它们）。
    # 另核 backup 通道的依据面（辩点 4 拍板：放宽弹性＋保留可审计）：backup
    # 判读必须有 basis。执行器侧已拦「backup 而无 basis」，这里是手写盘兜底
    # ——绕过 op.bound_verdict 直写 bound.json 借弹性时，审计面不能跟着丢。
    bound_record = _read_json(tuning_base / "bound.json")
    if isinstance(bound_record, dict):
        recorded_epoch = bound_record.get("prof_epoch")
        current_epoch = om.plan_epoch(tuning_base)
        if recorded_epoch is not None and current_epoch is not None \
                and float(recorded_epoch) != float(current_epoch):
            return failed(
                "Bound 判读已过期：bound.json 盖的是采集纪元 "
                f"{recorded_epoch}，当前是 {current_epoch}——重提过 op.plan"
                "（换了采集参数或工程树）后没有重新判读，旧判读顶的是旧采集"
                "的账。提交不会替你重判：会话内重跑 "
                '`run_tool(tool_name="bound_analyze")` 拿新交付件的初筛，'
                '再 `run_tool(tool_name="bound_verdict", tool_args={"bound": '
                '..., "evidence": ..., "confidence": ...})` 落新判读，'
                "本条拒绝即消除",
                ERROR_CONTRACT,
            )
        if bound_record.get("channel") == "backup" and not bound_record.get("basis"):
            return failed(
                "Bound 判读走的是 backup 通道但没有 basis——弹性判读必须留下"
                "依据（引用的交付件或 diagnose-* 文档的哪一节）。补齐依据"
                '重落：`run_tool(tool_name="bound_verdict", tool_args='
                '{"bound": ..., "evidence": ..., "confidence": ..., '
                '"channel": "backup", "basis": ...})`，本条拒绝即消除',
                ERROR_CONTRACT,
            )

    # —— 提交门四检查（①②④，10-29 拍板）：契约解析与指纹门在上方已过
    # （generate_diff/重复门/时效绑定/⑥b 纪元核），这里是读数半边（OT-6 精度
    # pass 树绑定＋perf 在场）与机制清单收口。四检查全过＝接纳：候选登记、轮次
    # 推进、无中间态直达 CRITIC_GATE——本函数是接纳判定的**唯一判定点**，机器
    # 判定节不复核提交物（``_candidate_edit`` 只看接纳产物在不在）。判定与
    # freeze 同一取数口（``om.accuracy_reading_state``/``om.perf_measured_for``
    # /``om.mechanism_closure``），同轮的拒绝行与 op_decision 事件快照才对得
    # 上账
    #
    # 读数半边认 redirect 迁移（第四案一致化刀，11-02 真机 27B r002 op.edit-0016
    # 实锤）：critic redirect 拨回开新轮后当轮目录没有实测记录是常态——处方只
    # 要求补口径材料重审（critic 处方原文明写「补齐即可重审，候选不烧」），不
    # 要求重测；读数半边若只认当轮章，与上方重复门的 redirect 豁免对同一编辑
    # 指纹各执一套契约，「处方不被门吃」在两邻接门之间复发。迁移判准锚重复门
    # 落的豁免章（刀3）：同一事实的两个时点——这里传重复门刚判下的豁免（章在
    # 接纳后才落盘，读数半边与章同一次提交里跑），freeze 读落盘后的章、复审
    # 覆写不了它。前轮章与提交指纹逐位一致，落在共享取数口里——freeze 与这里
    # 构造性同判
    reading = om.accuracy_reading_state(
        round_dir,
        fingerprint,
        tuning_base,
        exempted=duplicate_exempted == "critic_redirect",
    )
    if reading in ("absent", "suite_error"):
        reason = (
            "本轮改动的精度记录撞了套件自爆退出码（measurement 无效，#50）"
            if reading == "suite_error"
            else "本轮改动还没有同指纹的精度记录"
        )
        return failed(
            reason + "——提交不触发控制面测量，先测后提：critic redirect 后树"
            "未变的原样重提，前轮同指纹读数自动顶本轮账（走到本拒＝这份改动与"
            "被 redirect 的那份不一致，或前轮没有可顶账的读数，须当轮重落章）；"
            "会话内 "
            '`run_tool(tool_name="run_test", tool_args={"kind": "accuracy"})` '
            "落读数后重提这份改动，本条拒绝即消除",
            ERROR_CONTRACT,
        )
    if reading == "fail":
        return failed(
            "本轮改动的精度记录是 fail——这不是缺读数，是读数说「不收」。先回滚"
            "本轮改动（工作树恢复干净）换别的机制或变量：fail 的改动不进提交门，"
            "提交上去也过不了对账；确认精度结论本身可疑（如精度命令口径错）时，"
            "经 op.plan 重提 accuracy_command/accuracy_regex 后重测",
            ERROR_CONTRACT,
        )
    if not om.perf_measured_for(
        round_dir, fingerprint, tuning_base, exempted=duplicate_exempted == "critic_redirect"
    ):
        return failed(
            "本轮改动还没有同指纹的 perf 读数——提交不触发控制面测量，先测后提："
            "critic redirect 后树未变的原样重提，前轮同指纹读数自动顶本轮账"
            "（走到本拒＝这份改动与被 redirect 的那份不一致，或前轮没有可顶账的"
            "读数，须当轮重落章）；会话内 "
            '`run_tool(tool_name="run_test", tool_args={"kind": "perf"})` '
            "落读数后重提这份改动，本条拒绝即消除",
            ERROR_CONTRACT,
        )
    # 机制清单（④防悬空）：停止判定归 agent 自判后，「何时收手」的凭据落在
    # 清单上——critic 对账（OT-8）与负结果申报出口（``_candidate_edit``）都读
    # 同一份。缺口文案自带 op.plan 收口指引
    closed, gap = om.mechanism_closure(_read_json(tuning_base / "plan.json"))
    if not closed:
        return failed(
            "机制清单未收口：" + gap + "。收口经 op.plan 重提——达标早停把 "
            "remaining_mechanisms 清空，机制穷尽把每条 exhausted_mechanisms 收成 "
            "{mechanism, evidence} 字典（证据内嵌字符串不算、机器按结构判）；"
            "收口后重提本条即过",
            ERROR_CONTRACT,
        )

    # 审查补充材料声明（B'，第五案：27B r002 redirect #2 实锤「写×读不相交」
    # ——agent 把应答材料旁挂在 tuning/<op>/ 下、在 edit.json 自由文本里写「供
    # 重审直接取用」，而 critic 证据面只组装结构件，应答永远到不了审查者）。
    # 本键是结构化通道：声明＝相对 run 目录的路径清单，提交门校验实存后落
    # edit_record，critic 证据组装认它。判据边界＝结构化键×路径实存：不在盘的
    # 声明是给审查者递空头支票，拒收指路先落盘再提
    materials = params.get("materials")
    if materials is not None:
        if not isinstance(materials, list) or not all(
            isinstance(item, str) and item for item in materials
        ):
            return failed(
                "materials 声明应为相对 run 目录的路径清单（非空字符串列表），"
                "实际形态不符——带上路径清单重提",
                ERROR_CONTRACT,
            )
        for rel_material in materials:
            material_path = Path(rel_material)
            if material_path.is_absolute() or ".." in material_path.parts:
                return failed(
                    f"materials 里的 {rel_material!r} 不是相对 run 目录的路径"
                    "（绝对路径与 .. 上跳都不收，审查锚只在 run 目录内）——"
                    "改成相对 run 目录的路径重提",
                    ERROR_CONTRACT,
                )
            if not (deps.run_dir / material_path).is_file():
                return failed(
                    f"materials 里声明的 {rel_material!r} 在 run 目录内不存在——"
                    "审查材料先写进 run 目录（任意位置）再随提交声明，critic "
                    "证据面只认在盘文件",
                    ERROR_CONTRACT,
                )

    (round_dir / "patch.diff").write_text(generated.diff, encoding="utf-8")
    # ``tree`` 是实际核对的树（可为主树或上游仓树）——口径拨回的自动回退按这
    # 份记录定位树，编辑落上游时回退才会退对地方
    edit_record: dict[str, Any] = {"tree": tree}
    if duplicate_exempted:
        # 豁免如实入档：这份提交在重复门命中后经 redirect 在案放行
        edit_record["duplicate_exempted"] = duplicate_exempted
    if note:
        # 选树说明（落点在上游 / 位置与声称不符）记下但不判失败。**失败是多余的**：
        # 真改在别处的话各棵树必然干净，上面那条"工作树没有改动"会拦住它；0032 后
        # note 与未采信原因已随失败文案与失败行落盘，「更准确的措辞」不再只在成功
        # 记录里。而提案本就没被要求给 work_dir，为一个非必填项判它失败只是在扣分，
        # 改不了任何东西
        edit_record["tree_note"] = note
    if params.get("variable"):
        edit_record["variable"] = params["variable"]
    if materials:
        # 审查补充材料声明（B'）：控制面校验实存过的相对路径清单照原样入档，
        # critic 证据组装认它（operator.critic 的双声明面之一）
        edit_record["materials"] = materials
    if generated.untracked:
        # 未纳入 diff 的新增文件如实记下。不静默丢弃：一份看不出新增的 patch 在回灌
        # 与回退两处都会漏掉这些文件
        edit_record["untracked_not_in_diff"] = generated.untracked
    if generated.claimed_mismatch:
        edit_record["claimed_diff_mismatch"] = True
    _write(round_dir / "edit.json", edit_record)

    rel = (round_dir / "patch.diff").relative_to(deps.run_dir).as_posix()
    return succeeded(
        artifacts=[artifact(rel, "op_patch")],
        metrics={
            "edit_round": edit_round,
            "edit_round_source": edit_round_source,
            "bytes": len(generated.diff),
            "tree": tree,
            "untracked_not_in_diff": len(generated.untracked),
            "claimed_diff_mismatch": generated.claimed_mismatch,
            "materials": len(materials or []),
        },
    )


def register(registry: Any, deps: ExecutorDeps) -> None:
    """入：``registry`` 执行器注册表、``deps`` 共用依赖。出：无（登记本模块的动作）。

    终报不在此登记：它已改由协调器收口当刻内联确定性生成（方案 A，
    ``executors/report.py::write_final_report``）——旧 ``report.final`` 是无人能
    提案的活死条目（CLOSE 无角色承接），留着只会再长出第二条写方。
    """
    registry.register("attribution.analyze", lambda ctx: analyze(ctx, deps))
    registry.register("attribution.locate", lambda ctx: locate(ctx, deps))
    registry.register("attribution.select", lambda ctx: select(ctx, deps))
    registry.register("op.plan", lambda ctx: plan(ctx, deps))
    registry.register("op.bound_verdict", lambda ctx: bound_verdict(ctx, deps))
    registry.register("op.edit", lambda ctx: edit(ctx, deps))
