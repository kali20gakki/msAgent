"""提示词装配：把状态投影渲染成交给 AI 会话的文本。

**只渲染当前够得着的契约。** 不把 AI 必然被拒的东西发给它——提示词里出现一个不可
提案的动作，它就会去提，然后被软拒绝，白耗一轮。故可提案动作、期望产物、必填字段
全部按当前阶段取，而非把全部动作目录倒出来。

**长参考不进提示词常驻。** 采集交付件清单、候选池全文、各轮历史都可能很长；此处只
给摘要与"去哪取"，细节由 AI 用只读通道按需拉取。提示词是入口，不是档案。

目前有两种渲染：

* :func:`render_handoff` —— 给**人**看的交接提示词，由 ``tuner handoff-prompt`` 输出，
  使用者粘给一个新的 AI 会话。它替代了此前"人自己凭记忆写提示词"的做法：真机第 20
  轮的 `errors: 0` 是部署侧手工把字段契约钉进指令里换来的，那说明契约本该由控制面
  提供——它手里本来就有全部事实。
* :func:`render_role` —— 给**循环内角色**装配的 phase-scoped 提示词（P2 批次 4 接入
  自动调起时使用）。两者共用同一份投影，故不会出现"人看到的契约"与"agent 收到的
  契约"不一致。
"""

from __future__ import annotations

import json
from typing import Any

from msagent.tuner_orchestrator.agents.projection import StateProjection
from msagent.tuner_orchestrator.phases import model as pm
from msagent.tuner_orchestrator.phases import op_machine as om
from msagent.tuner_orchestrator.policy import actions as ac

__all__ = [
    "EPRIME_TASK_BY_PHASE",
    "ROLE_BY_PHASE",
    "render_handoff",
    "render_role",
]

# 阶段 → 承接它的角色。角色与阶段 1:1，故越权必表现为越阶段（见设计 §6）。
ROLE_BY_PHASE: dict[str, str] = {
    pm.F_DISTILL: "analyst",
    pm.G_PLAN: "analyst",
    pm.OPERATOR_TUNING: "operator",
    pm.REDEPLOY: "operator",
}

# 阶段 → 必读的 skill。**微流程在 skill 里，不在提示词里**——两份流程必然漂移，
# 而漂移的那份一定是没人维护的那份。漏掉 skill 入口是实质缺口：G 阶段的三来源能力
# 映射是硬要求，漏了会把只有 cannbot 覆盖的候选误判成"不可优化"。
SKILL_BY_PHASE: dict[str, tuple[str, ...]] = {
    pm.F_DISTILL: ("hotspot-op-attribution",),
    pm.G_PLAN: ("hotspot-op-attribution",),
    pm.OPERATOR_TUNING: (
        "ops-performance-tuning",
        # Tuner 自有机制（三来源能力映射第二来源；归因交接命中 tuner:* 时
        # 按对应 skill 细化机制选择——搬运浪费路由 / Triton pattern 下钻）
        "glue-waste-elimination",
        "triton-pattern-cards",
    ),
    pm.REDEPLOY: ("ascend-op-rebuild", "vllm-operator-e2e-test"),
}

# 各交接阶段的一句话任务描述。放在提示词开头——AI 先要知道"要我干什么"，
# 再看"有哪些事实"。
TASK_BY_PHASE: dict[str, str] = {
    pm.F_DISTILL: (
        "读本轮整网采集的 profile 原始件，做结构判读蒸馏：把热点 Top-N 与"
        "方法披露蒸馏成域中立的共享先验，然后把共享先验落盘。你的活是蒸馏"
        "不是判断：不排序选型、不赋 dsl、不下「选哪个」的结论——排序、"
        "dsl 归属与工具链判断归下一阶段"
    ),
    pm.G_PLAN: (
        "读本轮整网采集的交付件，判断瓶颈在哪、是否可落地为算子问题、本轮选哪个候选，"
        "然后把候选池落盘。事实清单「E′ 共享先验」一节是脊柱预蒸馏的中性热点"
        "Top-N——程序面读数与方法披露，不是选型结论：排序、dsl 归属与工具链判断"
        "归你，把它当对账基准而非答案（与你从原料读出的排行对不上要查原因）。"
        "排行合并全部在场数据源：op_statistic 只含 AI_Core 算子、零通信行，"
        "通信耗时从 kernel_details 的 COMMUNICATION 类行与 communication 件读"
        "（各负载在场文件见事实清单），通信热点与算子候选同池，不得单源排行"
    ),
    pm.OPERATOR_TUNING: (
        "对选中的那一个算子做调优：定 Bound、选机制、单变量迭代，到停止准则为止，"
        "然后把调优结论落盘"
    ),
    pm.REDEPLOY: (
        "按算子来源选回灌路径，改动前回显 diff 并落盘，回灌后做三层生效确认，"
        "然后把回灌结论落盘"
    ),
}


# 提案模式下的任务说明。**与交接模式必须分开**：交接那句以"把结论落盘"收尾，因为
# 人接管时确实要手写那份产物；而提案模式下产物由控制面的执行器写，agent 的活是提案。
#
# 真机验出混用的后果：operator 收到的提示词里既有可提案动作清单、又有"然后把调优
# 结论落盘"，它跑了 62 步、**0 提案**——按更具体的那条指令做了。它不是不会提，是
# 被告知了另一件事。（analyst 没出问题是巧合：归因那句"把候选池落盘"恰好与
# attribution.analyze 的职责一致。）
# F 蒸馏的提案任务句：analyst 在此只提案 `attribution.distill`（落盘中性文件），
# 不产判断。同一句话也是 E′ 分段的任务句（EPRIME_TASK_BY_PHASE）——
# 两个消费点读同一份文字。
_DISTILL_PROPOSAL_TASK = (
    "读本轮整网采集的 profile 原始件，做**结构判读蒸馏**：把热点 Top-N 与"
    "方法披露蒸馏成**域中立**的共享证据，**经 emit_intent 提案**"
    "（`attribution.distill` 落盘中性文件）。你的活是蒸馏不是判断："
    "不排序选型、不赋 dsl、不下「选哪个」的结论——排序与工具链判断归"
    " G 步。top_n 每条带证据引用（哪个负载·rank·哪份账本·占比多少），"
    "notes 写清方法与边界（读了哪些件、分母口径、哪些形态没读到）。"
    "轻量程序档已跑过、解析不出算子级摘要（事实清单「E′ 共享先验」一节"
    "的披露是它留下的），需要你的结构判读：多源合并、跨负载聚合、"
    "时间线级/预聚合形态的结构提取"
)

ROLE_TASK_BY_PHASE: dict[str, str] = {
    pm.F_DISTILL: _DISTILL_PROPOSAL_TASK,
    pm.G_PLAN: (
        "读本轮整网采集的交付件，判断瓶颈在哪、是否可落地为算子问题、本轮选哪个候选，"
        "然后**经 emit_intent 提案**把结论交给控制面落盘（候选池由 attribution.analyze "
        "写，定位与选中由后两个动作补）。事实清单「E′ 共享先验」一节是脊柱预蒸馏的"
        "中性热点 Top-N——程序面读数与方法披露，不是选型结论：排序、dsl 归属与"
        "工具链判断归你，把它当对账基准而非答案（与你从原料读出的排行对不上要查"
        "原因）。排行合并全部在场数据源：op_statistic 只含 AI_Core 算子、零通信行，"
        "通信耗时从 kernel_details 的 COMMUNICATION 类行与 communication 件读"
        "（各负载在场文件见事实清单），通信热点与算子候选同池，不得单源排行。"
        "分析计算可在会话内做：`analysis_run` 起 CPU 沙箱跑你自己的脚本（读已采"
        "交付件自由验算、手搓解析 roofline）——沙箱无 NPU、产物是辅助证据，"
        "排行数字仍须引自控制面采集件"
    ),
    pm.OPERATOR_TUNING: (
        "对选中的那一个算子做调优：定 Bound、选机制、单变量改-测迭代，到停止准则为止。"
        "**测量由控制面执行**——不要 shell 自跑测量，也不自己写结论文件。改-测循环"
        "在你的会话内打完：改工程树 → `run_test` 触发精度/性能测量（会话预算＝"
        "时长；测量次数/轮次上限缺省不设、显式配置才生效）→ 读数自判：有空间就"
        "加改再测、无收益就回退换机制。"
        "`op.edit` 即提交：提交门四检查核「与工作树同指纹的精度 pass 记录＋perf 读数"
        "＋机制清单收口」（缺半边拒收并指路 `run_test`，先测后提），过＝候选登记"
        "直达审查，批不批、何时批归你自判。Bound 初筛与判读经 "
        "`bound_analyze` / `bound_verdict` 在会话内触发（⑥a：分析判读＝会话"
        "工具，判读内容归你、执行与落盘归控制面）。msopprof CLI 覆盖不了该"
        "算子（如通信算子无 PipeUtilization CSV）时不烧初筛预算硬撞——走 "
        "backup 弹性判读路：自己采集（如 torch_npu profiler）或引用 skill 的"
        "diagnose-* 文档判读，经 `bound_verdict` 带 channel=\"backup\" 与 "
        "basis（引用的交付件或文档哪一节）落盘——通道选择与判读依据落盘"
        "可回放，审计面不丢（backup 而 basis 缺会被拒收）。调用方反查经 "
        "`caller_scan` "
        "在会话内触发（⑥d：谁在调这个算子、哪一行——清单落盘可引用，grep 的与"
        "基准跑的是同一棵树同一口径）。基线与采集由控制面按机器段两锚点推进、对比"
        "在审查前生成；停止判定归你自判——机制穷尽而无收益可保留时，经 op.plan 把"
        "机制清单收口（remaining 清空或 exhausted 每条 {mechanism, evidence} "
        "字典——证据内嵌字符串不算、机器按结构判）后写 declared_negative=true "
        "申报诚实负结果（converged 另表工作态：终稿写 true、迭代中写 false——"
        "两个字段各说各的）。你的活是经 emit_intent 提案（先 op.plan 给出基准命令与"
        "采集参数），以及在需要判断的地方给出带证据的结论"
    ),
    pm.REDEPLOY: (
        "按算子来源选回灌路径，改动前回显 diff 并落盘，回灌后做三层生效确认，"
        "然后**经 emit_intent 提案**把回灌结论交给控制面"
    ),
}


# 分段的第二句：F 蒸馏相位的任务句（调起带 segment="eprime" 时读这里）。
# 同一相位的缺省段任务句在 ROLE_TASK_BY_PHASE 的 F_DISTILL 行——两处必须是
# 同一份文字（蒸馏面只有一种活法）。G 派生相位无分段句：判断面只在
# ROLE_TASK_BY_PHASE。
EPRIME_TASK_BY_PHASE: dict[str, str] = {
    pm.F_DISTILL: _DISTILL_PROPOSAL_TASK,
}


def render_handoff(proj: StateProjection) -> str:
    """把投影渲染成可直接粘给 AI 会话的交接提示词。

    入：``proj`` 状态投影。出：提示词全文。

    非交接阶段也会渲染——此时说明该阶段由控制面执行、无需 AI 接管，而不是报错：
    使用者在任意时刻敲这个命令都该得到一个有意义的回答。
    """
    lines: list[str] = []
    role = ROLE_BY_PHASE.get(proj.phase)

    if role is None:
        return _render_not_a_handoff(proj)

    lines += [
        f"# {proj.phase} 交接任务（第 {proj.round_no} 轮）",
        "",
        f"你承担 **{role}** 角色。{TASK_BY_PHASE.get(proj.phase, '')}。",
        "",
        f"- run 目录：`{proj.run_dir}`",
        f"- 模型：{proj.model or '未记录'}",
        f"- 对应旧流程阶段：{proj.phase_letters}",
    ]
    if proj.goal.get("user_goal"):
        lines.append(f"- 本次目标：{proj.goal['user_goal']}")
    lines += [
        "",
        "读这份提示词之前先读角色说明 "
        f"`resources/configs/default/prompts/roles/{role}.md`——那里是纪律，"
        "这里是本轮的事实。",
        "",
    ]
    lines += _section_skills(proj)

    lines += _section_deliverable(proj)
    lines += _section_facts(proj)
    lines += _section_history(proj)
    lines += _section_constraints(proj)
    return "\n".join(lines).rstrip() + "\n"


def render_role(proj: StateProjection, role: str, segment: str | None = None) -> str:
    """装配循环内角色的 phase-scoped 提示词。

    入：``proj`` 状态投影、``role`` 角色名、``segment`` 调起段（None＝G 段、
    ``"eprime"``＝E′ 蒸馏段，v7 S3d——同相位同角色、段不同任务句不同）。
    出：提示词全文。

    与 :func:`render_handoff` 的差别只在**写入方式**：循环内角色经 ``emit_intent``
    提交，故此处渲染可提案动作与被拒历史，而不是"把产物落盘后执行 resume"。
    事实部分完全共用，避免人看到的契约与 agent 收到的契约分叉——E′ 段与 G 段
    的分野只在任务句（先验面 vs 判断面），事实清单两段看同一份。
    """
    # 分段任务句：eprime 段有专属句（挂在 F 蒸馏相位）；段没登记或相位没
    # 上表时回提案句——回退不吞错：eprime 段若照提案句干活会产判断，那是
    # 「先验混入判断权」的漂移面，值得一眼看出（此处防御的是段键拼错）
    sentence: str | None = None
    if segment == "eprime":
        sentence = EPRIME_TASK_BY_PHASE.get(proj.phase)
    if sentence is None:
        sentence = ROLE_TASK_BY_PHASE.get(
            proj.phase, TASK_BY_PHASE.get(proj.phase, "按本阶段职责推进")
        )
    lines = [
        f"# 当前阶段：{proj.phase}（第 {proj.round_no} 轮）",
        "",
        f"你是 **{role}**。{sentence}。",
        "",
    ]
    lines += _section_skills(proj, segment)
    lines += _section_continuation(proj)
    lines += _section_pending(proj)
    lines += _section_mail(proj)
    lines += _section_proposable(proj)
    lines += _section_facts(proj)
    lines += _section_edit_history(proj)
    lines += _section_history(proj)
    lines += _section_denials(proj)
    lines += _section_failed_proposals(proj)
    lines += _section_constraints(proj)
    return "\n".join(lines).rstrip() + "\n"


# ---------------------------------------------------------------- 分节


def _render_not_a_handoff(proj: StateProjection) -> str:
    """入：``proj`` 投影。出：非交接阶段的说明文本。"""
    lines = [
        f"# {proj.phase}（第 {proj.round_no} 轮）由控制面执行，无需 AI 接管",
        "",
        f"该阶段的动作全部 internal-only，由协调器直派。run 目录：`{proj.run_dir}`。",
        "",
    ]
    if proj.stop_reason:
        lines += [f"当前停止原因：`{proj.stop_reason}`。", ""]
    lines += [
        "推进它用：",
        "",
        "```bash",
        f"msagent tuner resume {proj.run_dir}",
        "```",
        "",
    ]
    nxt = _next_handoff(proj.phase)
    if nxt:
        lines.append(
            f"按迁移表，接下来第一个需要 AI 接管的阶段是 **{nxt}**"
            f"（{TASK_BY_PHASE.get(nxt, '')}）；到达时再执行本命令取当轮提示词。"
        )
    else:
        lines.append("按迁移表，从本阶段出发已到不了任何交接阶段——该 run 正在收尾。")
    return "\n".join(lines) + "\n"


def _next_handoff(phase: str) -> str | None:
    """入：``phase`` 当前阶段。出：沿迁移表最先到达的交接阶段；到不了则为 None。

    按迁移表做宽度优先，而不是静态列举那几个交接阶段——使用者问的是"下一个是哪个"，
    而答案取决于当前位置：PROFILE 之后要先过 E′ 重测与 F 蒸馏才到 G 派生，
    E2E_VALIDATE 之后要先过 DECIDE 才回到 E′，CLOSE 之后哪儿也到不了。
    """
    from collections import deque

    from msagent.tuner_orchestrator.phases import handlers

    seen = {phase, pm.BLOCKED}
    queue = deque(sorted(pm.TRANSITIONS.get(phase, frozenset())))
    while queue:
        current = queue.popleft()
        if current in seen:
            continue
        seen.add(current)
        if current in handlers.HANDOFF_PHASES:
            return current
        queue.extend(sorted(pm.TRANSITIONS.get(current, frozenset())))
    return None


# 走提案通道的阶段。skill 的微流程是方法论，不是给 agent 的执行清单——它照着
# "严格执行"就会自己去跑测量，而那正是度量主权要拦的。
_PROPOSAL_PHASES = frozenset(ROLE_TASK_BY_PHASE)


def _section_skills(proj: StateProjection, segment: str | None = None) -> list[str]:
    """入：``proj`` 投影、``segment`` 调起段（None＝G 段、``"eprime"``＝E′
    蒸馏段）。出：必读 skill 一节。

    微流程不在提示词里复述——两份流程必然漂移。但入口必须给出，否则 AI 不知道有
    这份流程存在。

    E′ 段（S3d）**不按 G 段微流程执行**：skill 摆出来当「G 会拿什么判」的对照
    面——蒸馏的证据面照着 G 的消费需求长（能力映射/定位/shape 交接要什么
    字段），判断面一步不碰。「按更具体的那条指令做了」的真机教训正反两用：
    任务句说清是哪副面孔，skill 节就不再发另一副的执行清单给它。
    """
    names = SKILL_BY_PHASE.get(proj.phase)
    if not names:
        return []
    if segment == "eprime":
        lines = ["## skill 参考（G 段微流程，本段不按它执行）", ""]
        for name in names:
            lines.append(
                f'- skill「{name}」（已物化挂载，`.claude/skills/{name}/SKILL.md`，'
                "经 Skill 工具调起或直接 Read）——读它了解 G 段会怎么消费你的证据"
                "（能力映射、源码定位、shape 交接需要什么），蒸馏时把证据面备全；"
                "它的排序、准入与选型步骤归 G 段，本段不执行"
            )
        lines.append("")
        return lines
    lines = ["## 先读这些 skill（微流程在那里，本文件不复述）", ""]
    for name in names:
        lines.append(
            f'- 先读 skill「{name}」（已物化挂载，`.claude/skills/{name}/SKILL.md`，'
            "经 Skill 工具调起或直接 Read），按其微流程严格执行"
        )
    if proj.phase in _PROPOSAL_PHASES:
        lines.append(
            "  **按它的方法论判断，但不要代替控制面执行它的步骤**：微流程里那些"
            "「跑一次基准」「采一次 profiling」「跑精度套」由控制面做，你经提案把"
            "参数与判断给出去。自己跑的数字与基线不同口径，不可比也不可采信。"
        )
    if proj.phase == pm.G_PLAN:
        lines.append(
            "  其中**归因前的三来源能力映射是硬要求**（Operator skills + Tuner 自有机制"
            " skill + cannbot MCP，任一覆盖即准入）——漏了会把只有 cannbot 或只有 Tuner "
            "自有机制覆盖的候选误判成不可优化。"
        )
    lines.append("")
    return lines


def _section_deliverable(proj: StateProjection) -> list[str]:
    """入：``proj`` 投影。出：交付要求一节。

    必填字段逐行列出，并把产物已落回但不合规的情形单独说明——这是真机第 20 轮
    `errors: 0` 的来源：契约摆在眼前，而不是靠撞错误清单倒推。
    """
    lines = ["## 交付要求", ""]
    if not proj.expected_product:
        lines += ["本阶段未声明回传产物。", ""]
        return lines

    lines += [f"把结论写成 `{proj.expected_product}`（相对 run 目录）。", ""]
    if proj.required_fields:
        lines += ["必填字段，逐项都要有：", "", "```"]
        lines += list(proj.required_fields)
        lines += ["```", ""]

    if proj.product_present and proj.schema_errors:
        lines += [
            f"**该产物已存在但校验未通过（{len(proj.schema_errors)} 项），故未被"
            "放行——这正是你被调起的原因。**你的唯一使命是修正下列字段并重新落盘"
            "该文件，不必重做分析，也**不要在此刻提交任何新提案**：产物补合规前"
            "提案通道是冻结的，而新计划会改变战场状态，把此前的工作作废",
            "",
        ]
        shown = proj.schema_errors[:12]
        lines += [f"- {item}" for item in shown]
        if len(proj.schema_errors) > len(shown):
            lines.append(
                f"- …另有 {len(proj.schema_errors) - len(shown)} 项同类错误，"
                "详见 `events/events.jsonl`"
            )
        lines.append("")
    elif proj.product_present:
        if (
            proj.phase == pm.G_PLAN
            and proj.selected is None
            and proj.non_operator is not True
        ):
            # 判死候选被结转标 exhausted 后，池子 schema 合法但无 selected——
            # 此行若照旧说「校验通过、直接 resume」，每个重新调起的会话都据
            # 此判「件已齐」零提案收工。schema 合法 ≠ 阶段完成：AT-3 缺口
            # 必须对着 agent 说破。
            lines += [
                "该产物已存在且校验通过，但**池中尚无 selected 候选**——这正是你"
                "被调起的原因：从已定位的 pending 里 select 一个（或按结转段的"
                "复活条款重选），把池里 status=selected 落定后重新落盘 resume。"
                "**文件原样放着 resume 不会放行**——控制面在等 selected。",
                "",
            ]
        else:
            lines += [
                "该产物已存在且校验通过——若无需修改，直接执行下方 resume 即可。",
                "",
            ]

    lines += [
        "落盘后执行（控制面读到合规产物即自行继续，不需要另发通知）：",
        "",
        "```bash",
        f"msagent tuner resume {proj.run_dir}",
        "```",
        "",
    ]
    return lines


def _section_continuation(proj: StateProjection) -> list[str]:
    """入：``proj`` 投影。出："上次做到哪"一节（提案模式用）。

    **会话不跨调起复用，故接续只能走这一节。** 调起序号进 ``thread_id`` 是有意的
    （第三次调起若恢复第二次的历史，拿到的全是"工具不存在"那类已失效的既有事实），
    而那条设计的前提是"它需要的东西都在投影里"。真机验出前提当时不成立：operator
    用 66 步做完准备工作、明确写下"然后落驱动脚本并提案"就结束了，下一次调起它看不到
    这句话，只能从头再来——**而从头再来会再花 66 步**。

    剩余调起次数一并给出。它是决策相关的：还剩两次可以先做准备，只剩一次就该先提一条
    能用的提案。不告诉它，它就只能按"时间无限"来安排。默认不设上限（11-05 用户直令，
    编排器一次跑到底），此时渲染的决策相关信息换成「每次调起的会话步预算」——次数
    无限但会话不延续，agent_max_turns 才是真预算。

    ``MAX_AGENT_INVOCATIONS`` 用函数内 import 取：``coordinator`` 导入本模块（经
    ``registry``），模块级导入会成环。
    """
    if proj.phase not in _PROPOSAL_PHASES:
        return []
    if not proj.invocations_used and not proj.last_note and not proj.restored_artifacts:
        return []

    from msagent.tuner_orchestrator.coordinator import MAX_AGENT_INVOCATIONS

    # invocations_used 读的是事件流，而协调器在起会话**之前**就把本次的
    # agent_invoked 落了盘（先 append_event、后 runner(request)）——会话内的
    # 渲染读到的 used 已含本次。旧公式 used+1/left-1 假定"不含本次"，等于把
    # 本次双计一发（真机 1.95 r3 实锤：serial 5 事件面 attempt=2、烧完仍剩
    # 一发，提示词却渲染"第 3 次、还剩 0、这是最后一次"，逼它提前走最后一发
    # 的保守策略；真最后一发更会渲染出上限 3 下的"第 4 次"）。对齐后渲染的
    # 序数＝事件里的 attempt（协调器写的就是 used+1），同一个数一个答案。
    if MAX_AGENT_INVOCATIONS is None:
        left = None
        session_note = (
            "调起次数不再设上限，但会话不延续——每次调起的步预算（agent_max_turns）"
            "才是真预算，没做完的活下次只能靠这一节接续。"
        )
        quota = (
            f"这是本阶段本轮的第 {proj.invocations_used} 次调起。{session_note}"
            if proj.invocations_used
            else f"本阶段本轮的调起次数不设上限。{session_note}"
        )
    else:
        left = max(MAX_AGENT_INVOCATIONS - proj.invocations_used, 0)
        quota = (
            f"这是本阶段本轮的第 {proj.invocations_used} 次调起，"
            f"调起完本次还剩 {left} 次。"
            if proj.invocations_used
            else f"本阶段本轮的调起额度尚未消耗，共 {left} 次。"
        )
    lines = [
        "## 上次调起你做到哪（会话不延续，只有这一段）",
        "",
        quota,
        "",
    ]
    if left is not None and left <= 0:
        lines += [
            "**这是最后一次。** 本次结束后不再自动调起，流程退回人工接管。"
            "所以不要再做准备工作——用手上已有的事实提出一条能用的提案，"
            "宁可参数保守也不要没有提案。",
            "",
        ]
    if proj.last_note:
        lines += [
            "上次结束时你留下的说明（原文）：",
            "",
            "```",
            proj.last_note,
            "```",
            "",
            f"**接着做，不要重做。** 你上次产出的文件仍在 run 目录"
            f"（`{proj.run_dir}`，绝对路径在此，就是你的工作目录）里，先核一眼它们"
            "是否已存在，再决定还缺什么。",
            "",
        ]
    else:
        lines += [
            "上次调起没有留下收尾说明，故无从接续——按下面的"
            "「控制面在等什么」从当前事实出发。",
            "",
        ]
    if proj.restored_artifacts:
        lines += [
            "**你上次调起期间改写过这些已登记产物，控制面已恢复为登记版**"
            "（改动版存档在 state/artifact-quarantine/）："
            + "、".join(proj.restored_artifacts)
            + "。",
            "",
            "已登记产物不可改写——勘误/补充一律进 UPDATE_NOTE；需要更新产物内容时，"
            "提案让执行器重写并重登记。",
            "",
        ]
    # 结构化回账（v7 S2d，S1-4 schema 接线）：教在接续节——这一节渲染的
    # last_note 正是 UPDATE_NOTE 的下游，教了写法才教得清「写全了下次从哪
    # 接着做」。五字段判据单点在 ``im.HANDOFF_NOTE_FIELDS``／提交门
    # ``malformed_handoff_note``，这里不重复清单维护
    lines += [
        "收工前经 `emit_intent(UPDATE_NOTE, …)` 留结构化交接摘要——"
        "`handoff_memory` 用五字段对象：phase（所在相位）、task_summary"
        "（本次做到哪）、attempts（试过哪些路）、failure_evidence（失败的证据"
        "与读数）、conclusion（给下一轮的建议）。这一节就是你上次写的摘要被"
        "装配出来的样子：写全了，下次调起从你停下的地方接着做。缺字段或带"
        "未知键会被提交门拒收并逐项点名（格式不对按格式错收，不猜）。",
        "",
    ]
    return lines


def _section_pending(proj: StateProjection) -> list[str]:
    """入：``proj`` 投影。出："控制面在等什么"一节（提案模式用）。

    **这一节是本次调起的目标，所以放在最前面。** 真机上 operator 两次都没动起来：
    一次跑了 62 步 0 提案（不知道怎么调），一次取了一遍 state 就收手（`turns: 11`、
    `ok: true`、无 error）。第二次的原因在提示词里——它读得到"本阶段可提案的动作有
    哪三个"，读不到"控制面此刻正等着其中哪一条"。可提案清单回答的是**权限**问题，
    而它需要的是**下一步**。

    内容取自 ``op_machine.pending_proposal``，与规划器同源：那个函数既决定"派不派
    确定性任务"，也决定这里渲染什么。所以不会出现"规划器拦住了而提示词没说在等
    什么"——那正是上一次的形状。
    """
    if not proj.pending_action:
        return []
    lines = [
        "## 控制面此刻在等什么（这就是本次调起要做的事）",
        "",
        f"当前子状态：`{proj.op_state or '未记录'}`。",
        "",
        f"**控制面在等一条 `{proj.pending_action}` 提案**，缺这些参数：",
        "",
    ]
    lines += [f"- `{item}`" for item in proj.pending_missing]
    lines += [
        "",
        f"为什么卡在这儿：{proj.pending_why}。",
        "",
        "**没有这条提案，控制面一个任务都派不出来**——它不会自己往下走，也不会再提醒"
        "你一次。所以本次调起要以提交这条提案收尾：只取事实而不提案等于没有进展，"
        "而你结束之后流程就停在原地。",
        "",
        "取事实（`REQUEST`）是手段不是目的。确实缺判断依据时先取，取完就提。",
        "",
    ]
    if proj.pending_action == "op.plan" and proj.plan_present:
        # 修订纪律（11-08 件3）。真机 r2 三连形态：agent 手拼字段集修订 op.plan
        # ——0034 丢了 align_command（到门才发现）、0036 带旧判据静默覆盖回旧版
        # （attempt-9 自诊＋plan-0038 重修才解冻）。修订的正确形态只有一种：
        # 整面复用盘上已接纳的 plan.json，改你要改的，提。
        lines += [
            "### 修订 op.plan＝整面复用盘上那份，不要手拼",
            "",
            "盘上已有该算子**已接纳**的 plan.json——控制面在等的是**修订**不是首提。"
            "正确做法：直接读盘上 "
            f"`{proj.run_dir}/round-{proj.round_no}/tuning/` 下该算子的 plan.json，"
            "**整面复用它的全部字段**，只改你要改的那几处再提。手拼字段集＝丢键"
            "（真机 r2：0034 连 `align_command` 都丢、0036 手拼带旧判据把判据面"
            "静默覆盖回旧版，各烧一整轮才自诊出来）。emit 回执的预检 warning 会"
            "点名你丢了哪些键——当场补齐重提，不要收工。",
            "",
        ]
    if proj.pending_action == "op.edit":
        # 改-测循环的明路（P2.7）。只在等 op.edit 时渲染——该等待只发生在
        # OPERATOR_TUNING 的 operator 会话里，角色面天然正确，不用再传角色参数。
        # 此前组合探索（"A 单独为负、A+B 才过"）其实一直可行但没有任何文档写它
        # 是明路，连用户都以为被拦了——这就是那条明路
        lines += [
            "### 改-测循环：提交前把组合试出来",
            "",
            "等 `op.edit` 期间你不必干等：**改动直接写在工程仓里**，每步用 `run_test` "
            "触发一次控制面测量（`run_test(kind=\"accuracy\")`，kind 取 accuracy 或 "
            "perf）——测量由"
            "控制面执行，口径与基线一致，结论直接落产物，不经你转述。典型循环："
            "改 A → `run_test(kind=\"accuracy\")` 挂了 → 加 B → 还挂 → 加 C → 过了 → "
            "`run_test(kind=\"perf\")` 有收益 → `emit_intent(op.edit, "
            "variable=\"A+B+C 原子组\")` 提交整组。",
            "",
            "两条纪律：**测完别再改码**——提交门校验测量指纹与提交时的工作树一致，"
            "不一致会被拒（先重测再提交）；**先测后提**——缺任一半边读数的提交被拒收"
            "并指路 `run_test`，先 accuracy 后 perf（精度记录是 fail 的改动按 fail"
            " 拒收，出路是回滚本轮改动换机制，不是攒着读数硬提）。`run_test` 有次数"
            "上限，超限拒绝并说明；机制清单收口经 op.plan（remaining 清空或 "
            "exhausted 每条 {mechanism, evidence} 字典——证据内嵌字符串不算、"
            "机器按结构判），不收口提交门不放行。",
            "",
            "改 C++/kernel 时（vllm-ascend csrc、CANN ops-* 仓、独立 AscendC 工程），"
            "测量前控制面自动走**预量重建环**：把当前编辑树编译成算子包、隔离安装、"
            "测量进程加载新二进制——读数按构造就是新栈的，你不用（也不能）自己确认"
            "改动进没进栈。同指纹重测直接复用产物，零重复编译；首次编译 ops-* 全量"
            "约 12 分钟属正常。编译失败＝该次测量失败，拒文带编译日志尾——修编辑再"
            "触发；这类失败不占 `run_test` 次数（预算只数实际执行的测量）。",
            "",
            "纯 .py 改动照旧不编译——新进程即生效；要不要编译由 diff 触面文件集自动"
            "判定，你无需声明。",
            "",
            "kernel/C++ 轮测量前还过**参考对齐门**（重建成功后自动跑，与测量同一任务"
            "行）：按基线冻的 top shape 跑两腿——reference 腿用 torch/torch_npu 原生"
            "等价实现算参考值，candidate 腿调你改的 kernel——控制面按 Cosine > 0.999"
            " 或 MAE < dtype 容差判定。**op.plan 里要给 `align_command`**：一条两腿"
            "通吃的命令，腿身份（ALIGN_LEG）、输出落点（ALIGN_OUTPUT）、shape 清单"
            "（ALIGN_SHAPES）、随机 seed（ALIGN_SEED）都从环境变量读，把各 shape 的"
            "输出张量以 JSON 写到 ALIGN_OUTPUT——命令里不写死任何一腿。对齐未过＝"
            "该次测量失败（accuracy_mismatch 族，拒文带最差 shape 读数），修编辑再"
            "触发，不占 `run_test` 次数；同指纹复测不重跑两腿。纯 .py 改动不涉此门"
            "（数值验证走既有精度测试）。",
            "",
            "kernel/C++ 轮还过**生效门**（重建成功后自动跑，与对齐同段）：op.plan 里"
            "要给 `effectiveness` 申报 `{artifact, check}`——artifact＝编辑生效后"
            "测量进程应加载的那个产物文件名（cann_builtin 例自建件 libopapi_nn.so；"
            "csrc 例编辑产出的扩展模块 .so），check 在 `basename`（加载账文件名全等）"
            "与 `path_suffix`（路径以后缀结尾）二选一。控制面重建后用 LD_DEBUG 抓 "
            "candidate 腿真实加载账按申报核对：没命中＝该次测量失败（环境或构建族，"
            "可复活），拒文带期望件与实际加载账前几条——同名 vendor 件顶账（量具读"
            "的是旧栈）正是这门门要拦的形态，两可时选 path_suffix 钉死路径；不占 "
            "`run_test` 次数。必填工程形态没申报＝重建直接判契约错并教学。纯 .py 改动"
            "不涉此门；多目标工程（如 ops-nn）另给 `compile_target` 指定编译目标，"
            "产物名随它走。",
            "",
            "机制要看调用方时用 `caller_scan` 反查（直接调 `caller_scan`——"
            "查谁在调这个算子、哪一行；term 可换更具体的符号"
            "沿包装链上溯，清单用 get_artifact 读）。清单落盘、可作证据引用："
            "shell 自查的读数进不了证据链，落盘的这份才算数。",
            "",
        ]
    return lines


def _section_mail(proj: StateProjection) -> list[str]:
    """入：``proj`` 投影。出：未读信箱与动态任务一节（v7 S2d 接线）。

    信箱＝三停派窗的结构面（窗开即有信）：与「控制面此刻在等什么」的分工是
    结构面／叙事面——这里一行一窗说「邮箱里躺着什么」，修法与解锁路径仍在
    等什么一节。动态任务＝事件驱动后台活的在飞清单（键集已冻结，S5d 接源前
    恒空——空即不渲染，不留「动态任务：无」这种占位噪声）。
    """
    lines: list[str] = []
    if proj.inbox_unread:
        lines += [
            "## 未读信箱（停派在等的事，窗关之前持续在场）",
            "",
        ]
        for entry in proj.inbox_unread:
            op = str(entry.get("op") or "")
            lines.append(
                f"- [{entry.get('kind')}] {entry.get('summary')}"
                + (f"（算子：{op}）" if op else "")
            )
        lines += [
            "",
            "修法与解锁路径见下面「控制面此刻在等什么」一节；窗未关时重派同类"
            "任务只会再吃一次拒收，先把信处理掉。",
            "",
        ]
    if proj.dynamic_tasks:
        lines += [
            "## 动态任务（事件驱动的后台活）",
            "",
        ]
        for entry in proj.dynamic_tasks:
            lines.append(
                f"- [{entry.get('kind')}] {entry.get('summary')}"
                f"（起于 {entry.get('since')}）"
            )
        lines.append("")
    return lines


def _section_proposable(proj: StateProjection) -> list[str]:
    """入：``proj`` 投影。出：可提案动作一节（循环内角色用）。"""
    if proj.op_state in (om.ACCEPT, om.REJECT):
        # 收口态不再列清单（#30 a30 的误导源之一）：这一节按阶段口径列 op.edit
        # 等可提案动作，而收口后它们全部被子状态门拒收——与「在等什么」一节
        # 自相矛盾，agent 要撞一次拒词才知道该听谁的。整节改说唯一出口
        return [
            "## 本阶段可提案的动作",
            "",
            f"当前候选已收口（子状态 {proj.op_state}）：不再消费任何新提案，"
            "提了也会被拒收。",
            "",
            "本次要做的是交付调优结论：SUBMIT_RESULT（artifact_type="
            "tuning_result），必填字段以「控制面此刻在等什么」一节的清单为准"
            "（round 须等于所在目录的轮号，op 为本轮调优的算子名）。",
            "",
            "已登记产物不可改写——收口要引用的对照、基线等文件保持原样，"
            "勘误/补充一律进 UPDATE_NOTE；控制面留有登记副本，越轨改动会被恢复。",
            "",
        ]
    if not proj.proposable:
        return [
            "本阶段无可提案动作——全部由协调器直派。",
            "",
        ]
    lines = ["## 本阶段可提案的动作", "", "只有这几个；提其他动作会被软拒绝。", ""]
    for name in proj.proposable:
        meta = ac.action(name)
        if meta is None:
            continue
        evidence = (
            "，须引用 " + "、".join(meta.evidence_required)
            if meta.evidence_required
            else ""
        )
        # 必填参数与证据一并列出。**此前只列了证据**，于是真机上 agent 把证据全给
        # 对了而参数一个没给——门禁放行、执行器拒收，而它收到的反馈只有"已接纳"。
        args = (
            "；args 需 " + "、".join(meta.args_required) if meta.args_required else ""
        )
        # "任选其一"组也要渲染。**不渲染的代价是一轮往返**：agent 给了基准命令却
        # 不知道还要给耗时读法，被拒一次才补上——而那次拒绝本来可以不发生。
        for group in meta.args_any_of:
            args += "；另需 " + " 或 ".join(group) + " 之一"
        # 要求放在前面、说明放在后面：说明可能很长（条件必填项要解释清楚才有用），
        # 夹在中间会把"须引用 X；args 需 Y"截成读不懂的半句
        lines.append(f"- `{name}`{evidence}{args}")
        lines.append(f"  {meta.description}")
    lines += [
        "",
        "### 怎么调（照抄这个形式）",
        "",
        "工具经脊柱 MCP server 挂进你的会话，**直接按名调用**（没有转发层）：",
        "",
        "```",
        'emit_intent(',
        '    intent_type="PROPOSE_ACTION",',
        '    payload={"action_name": "<动作>", "args": {...}},',
        '    evidence=["<产物字段名>", ...],',
        ")",
        "```",
        "",
        '`REQUEST` 同理：`emit_intent(intent_type="REQUEST", '
        '"payload": {"kind": "state"}}`。只读的 `get_state` / `get_artifact` / '
        "`why_denied` 同样直接按名调。",
        "",
        "**不用先探工具签名**：上面这个形式就是它的全部参数。旧底座真机一次调起里 "
        "探工具的调用被发了 61 次、提案 0 次——它在反复确认怎么调，而不是在干活。",
        "",
        '提案的形状是 `{"action_name": "<动作>", "args": {...}}`：**动作参数放在 '
        "`args` 子字典里**，与 `evidence` 分开。两者回答不同的问题——evidence 是"
        "你据什么判断，args 是这个动作作用在谁身上。参数放错位置等于没给。",
        "",
        "度量、裁决、回灌由协调器执行，提议即被拒。需要它们的**结果**时用 "
        "`REQUEST`，不要自己跑一遍——自己跑的数字与基线不同口径，不可比也不可采信。",
        "",
        "被接纳的提案转成任务后，**在你本次会话结束**才由派发层统一执行——会话内"
        "不派发、不会出现执行产物，提交完就继续干活或收工，**不要原地等执行结果**"
        "（真机 operator 曾误以为会话内等得到派发，死等 65 分钟后被迫 ESCALATE）。",
        "",
    ]
    return lines


def _section_facts(proj: StateProjection) -> list[str]:
    """入：``proj`` 投影。出：可用事实一节。

    采集负载按"有没有算子级统计"区分——归因要按算子耗时占比排序，在只有时间线的
    负载上找占比会找不到，而 AI 无从判断是自己找错了地方还是数据真缺。
    """
    lines = ["## 手上的事实", ""]

    if proj.baseline_throughput is not None:
        lines.append(f"- 基线吞吐中位数：{proj.baseline_throughput}")
    if proj.golden_consistency is not None:
        lines.append(
            f"- golden 一致率底座：{proj.golden_consistency}"
            "（判定基准是优化前后一致率不低于它，不是 100% 逐字一致）"
        )
    if proj.bench_lock:
        # 口径字段不全时必须说明。老 run 的 baseline.json 可能只锁了模型标识，而
        # 提示词若照写"已锁定"，AI 会以为压测参数也锁住了——那正是 bench_lock 当初
        # 守不住口径的那个缺陷在人机边界上的翻版
        from msagent.tuner_orchestrator.executors.report import CALIBER_KEYS

        absent = [key for key in CALIBER_KEYS if key not in proj.bench_lock]
        if absent:
            lines.append(
                f"- 度量口径：`{_compact(proj.bench_lock)}`"
                f"  ⚠ **只锁了这些，缺 {'、'.join(absent)}**"
                "——该基线建于口径锁定补全之前，跨轮数字的可比性无法完全保证"
            )
        else:
            lines.append(
                f"- 度量口径（已锁定，不得改动）：`{_compact(proj.bench_lock)}`"
            )

    if proj.loads:
        lines.append("- 本轮采集负载：")
        for load in proj.loads:
            if load.has_operator_stats:
                note = (
                    "有算子级统计。**多源排行口径**：op_statistic 只含 AI_Core 算子、"
                    "零通信行；kernel_details 是全量 kernel 明细，Core Type="
                    "COMMUNICATION 的行就是通信 kernel；communication.json / "
                    "communication_matrix.json（若在）是通信耗时数据源；"
                    "step_trace_time.csv（若在）给 Computing/Communication/Free 三桶"
                    "——通信热点与算子候选同池，不得以 op_statistic 单源排行"
                )
            elif load.ok:
                note = (
                    "交付件齐备但**只有时间线级产物**——该负载按输入输出长度判为 "
                    "prefill 型，算子级统计不在其必需集内，别在这里找算子占比；"
                    "时间线（trace_view）仍可用于整体时间分布与通信屏障定性"
                )
            else:
                note = f"交付件不全，缺 {'、'.join(load.missing) or '未记录'}"
            lines.append(f"  - `{load.name}`：{note}")
            if load.truncated_ranks:
                # 刀③ 刀D：截断 rank 已摘出归因输入（上面的交付件清单里没有它们）。
                # 这段必须投给 AI：30B round-1 的实锤正是「截断 rank 的计数分叉被
                # 当成 rank 前向差异写进归因发现」——机器面拦在渲染侧，数据不删。
                lines.append(
                    f"      ⚠ **采集截断**：{', '.join(load.truncated_ranks)} 已摘出"
                    "归因输入（TP allreduce 锁步下跨 rank 前向数分叉物理上不可能，"
                    "分叉即截断假象而非真实现象）——不要据被摘 rank 的数据排行或"
                    "计数下结论，该负载结论以在场 rank 为准；并把截断事实记进"
                    " hotspots.json 的 notes 段（字符串数组）随产物落档，供后续轮次"
                    "与终报追溯"
                )
            for output in load.output_dirs:
                lines.append(f"      交付件：`{output}/`")
            if load.analysis_files:
                lines.append(f"      在场分析件：{'、'.join(load.analysis_files)}")
                # 刀④ 刀E：摘要表直读面指引。清单里露名字不够——AI 不知道它是
                # 什么就不会用它，超限死路（30B 实锤）原样重演。
                if "op_shape_topn.csv" in load.analysis_files:
                    lines.append(
                        "      预聚合摘要：op_shape_topn.csv＝per-op×shape 总耗时"
                        " topN（<100KB）——MB 级 shape 明细（operator_details 等）"
                        "整份读不了时先读它；要更细再用 get_artifact 切片"
                        "（offset/limit/contains）"
                    )
        if proj.profile_window_seconds is not None:
            lines.append(f"  - 采集窗口：{proj.profile_window_seconds} 秒")

    # E′ 共享先验：脊柱预蒸馏的中性热点 Top-N。F 蒸馏与 G 派生两相位都渲染——
    # F 蒸馏的全量升席以轻量档披露为起点（任务句引用的「披露是它留下的」即此节），
    # G 派生拿它当对账基准。渲染纪律＝先说清「先验与判断权」的框（共享先验
    # 不共享判断权），再给读数与披露；**缺席也要说缺席**——提示词里少一段，
    # AI 不知道那段本该存在，会把「无先验」误读成「无热点」。
    if proj.phase in (pm.F_DISTILL, pm.G_PLAN):
        prior = proj.hotspots_prior
        if prior is None:
            lines.append(
                "- E′ 共享先验：本轮无中性热点先验（采集材料不在场，或在盘件未过"
                "读侧词表门）——照常从交付件原料判读"
            )
        else:
            judgment_owner = (
                "你" if proj.phase == pm.G_PLAN else "G 派生阶段（不在本阶段）"
            )
            lines.append(
                "- **E′ 共享先验**（脊柱预蒸馏的中性热点 Top-N：程序面读数＋方法"
                f"披露，**不是选型结论**——排序、dsl 归属与工具链判断归{judgment_owner}）："
            )
            entries = [
                item
                for item in (prior.get("top_n") or [])
                if isinstance(item, dict) and item.get("name")
            ]
            if entries:
                for item in entries:
                    lines.append(
                        f"  - `{item.get('name')}`：占比 {item.get('score_pct')}%"
                    )
                    for ev in item.get("evidence") or []:
                        lines.append(f"      - 证据：{ev}")
            else:
                lines.append(
                    "  - top_n 为空（材料在场但无可解析算子级摘要，或缺料面见"
                    "下方披露）"
                )
            for note in prior.get("notes") or []:
                lines.append(f"  - 披露：{note}")

    if proj.selected is not None:
        lines += ["- **本轮选中的算子**："]
        for key, label in (
            ("op", "算子"),
            ("source", "来源"),
            ("dsl", "后端"),
            ("score_pct", "耗时占比%"),
            ("source_path", "源码路径"),
            ("suspected_bound", "疑似 Bound"),
            ("capability", "能力映射"),
        ):
            value = proj.selected.get(key)
            if value not in (None, "", []):
                lines.append(f"  - {label}：{value}")
        shapes = proj.selected.get("shapes_topn")
        if shapes:
            lines.append(
                f"  - 实际调用 shape/dtype：`{_compact(shapes)}`"
                "（调优的目标用例一律用这组，禁止 smoke shape 替代）"
            )
    elif proj.candidates:
        lines.append(
            f"- 候选池：共 {proj.candidates_total} 条"
            + (
                f"（下列前 {len(proj.candidates)} 条）"
                if proj.candidates_total > len(proj.candidates)
                else ""
            )
        )
        for item in proj.candidates:
            status = str(item.get("status") or "")
            if item.get("rejected_in_round") is not None:
                # 结转来的被拒候选：状态词之外带上"哪轮、为何"——AT 会话没有
                # 前轮记忆，只看到 exhausted/under_threshold 一个词会当成普通
                # 的已试过（#32）。env_or_build 弃掉的候选把基准失败末行一并
                # 带上（#51）：真机 AT round-3 实测，标签就躺在它读过的池条目里
                # 仍零语义追究——证据不在渲染面＝不存在。杠下降级候选把读数与
                # patch 定位一并带上（2a 杠下不丢档）：基线失真误杀的甄别靠的
                # 就是这组数字，同样不在渲染面＝不存在
                status += (
                    f"（第 {item.get('rejected_in_round')} 轮调优后被拒："
                    f"{item.get('reject_reason')}"
                )
                if item.get("reject_detail"):
                    status += f"；失败尾行：{item.get('reject_detail')}"
                facts = item.get("reject_facts")
                if isinstance(facts, dict) and facts.get("speedup_pct") is not None:
                    status += f"；实测 {facts.get('speedup_pct')}%"
                    if facts.get("baseline_us") is not None and facts.get(
                        "after_us"
                    ) is not None:
                        status += (
                            f"（基线 {facts.get('baseline_us')}µs → 改后 "
                            f"{facts.get('after_us')}µs）"
                        )
                    if facts.get("patch"):
                        status += f"，patch 在 {facts.get('patch')}"
                status += "）"
            elif status == "pending" and item.get("located"):
                status += "（已定位）"
            lines.append(
                f"  - `{item.get('op')}`  {item.get('source')}/{item.get('dsl')}"
                f"  占比 {item.get('score_pct')}  状态 {status}"
            )
        if any(
            item.get("rejected_in_round") is not None for item in proj.candidates
        ):
            lines.append(
                "  - 本池从前轮结转（换候选即换轮）：`exhausted` 条目是前一轮"
                "调优后被拒的，无新证据（占比变化 >2pp 或出现新 shape）不要重选"
                "——两类拒因例外可复活：环境或量具（env_or_build）——量具修好"
                "（脚本改对、环境恢复）本身就是新证据，可直接 select 复活该候选，"
                "并把修好的脚本路径写进新 op.plan 的 benchmark_files 让控制面看见"
                "量具身份变化（弃掉时带的失败尾行就是病灶）；生效门判负同族——"
                "条目 reject_detail 带期望产物与实际加载账摘录，环境修复或改申报"
                "（换 path_suffix 钉死路径形态）本身就是新证据，select 复活重测；"
                "杠下"
                "（under_threshold）——条目里带着实测读数与 patch 定位，基线重建"
                "（同壳基线偏差大）、占比变化 >2pp、出现新 shape 或换量具都算"
                "新证据，可直接 select 复活重测；无新证据勿重选杠下候选——"
                "同一份基线下重测还是杠下，白烧一轮；"
                "已定位的 `pending` 不必重跑 attribution.locate，完整字段"
                "（source_path/shapes_topn/capability）用 get_artifact 读 "
                f"`round-{proj.round_no}/hotspots.json` 后直接 select。"
            )

    # AT-4 判死信息必须进初始视野（2026-11 真机 1.95 r3 三波实锤）：拒文教育
    # 只在撞门后出现一次，而池条目里的 selection_rationale 是历史记录——
    # 三个 fresh 会话先后以「占比仍最高」复活已判死候选，各白烧一场调起额度。
    # 门禁的拒文只做事后教育，初始视野必须先把禁令摆出来；判据与门禁同源
    # （projection 复用 readmission_ban_reason），提示词不会比门宽、也不会比门严。
    if proj.readmission_banned:
        lines.append(
            "- **本 run 已判死的候选（AT-4 准入禁令）**："
            + "、".join(
                f"`{item.get('op')}`"
                + (
                    f"（第 {item.get('round')} 轮被拒：{item.get('reason')}）"
                    if item.get("round") is not None
                    else f"（被拒：{item.get('reason')}）"
                )
                for item in proj.readmission_banned
            )
        )
        lines.append(
            "  - 这些候选**本 run 内不得再 select**——拒因不在豁免列表"
            "（env_or_build / below_threshold），无论池面占比多高、无论自认"
            "找到了什么新证据，select 都会在选型门上被拒、白烧一场调起额度；"
            "池条目里的 selection_rationale、reject_detail 是**历史记录**，"
            "不构成复活依据。要翻案只能开新 run——选型时直接跳过它们，把额度"
            "花在其余候选上"
        )

    if proj.effective:
        source = proj.effective.get("source") or {}
        lines.append(
            f"- 当前生效态：第 {proj.effective.get('round_no')} 轮"
            f"（commit {source.get('commit') or '未记录'}）"
        )

    if proj.service:
        lines.append(
            f"- 服务：端口 {proj.service.get('port')}、PID {proj.service.get('pid')}"
            f"、卡 {proj.service.get('npu_devices') or '未记录'}"
        )
        lines.append(
            "  - **可以向它发请求做验证，但不要重启或停止它**——租约由控制面持有；"
            "确需重启时经本阶段的回灌流程做，并按三层确认验证生效。"
        )
        if proj.service.get("stop_command"):
            lines.append(
                f"  - 当前部署下的正确停服命令：`{proj.service['stop_command']}`"
                "（容器内运行时宿主机 PID 不可直接用）"
            )

    if proj.noise.get("spread_pct") is not None:
        spread = proj.noise["spread_pct"]
        lines.append(
            f"- 基线轮间离散度：{spread}%（{proj.noise.get('rounds')} 轮）"
            f"——**小于约 {spread:.0f}% 的 E2E 差异无法与噪声区分，不得归因**"
        )
        if proj.noise.get("host_loadavg_rounds"):
            lines.append(
                f"  - 各轮整机负载：{_compact(proj.noise['host_loadavg_rounds'])}"
                "（离散度偏大时先看它是不是环境所致）"
            )

    if proj.cann_auto_clone is not None:
        state = "已预授权" if proj.cann_auto_clone else "**未预授权**"
        lines.append(
            f"- CANN 源码自动克隆：{state}"
            f"（`baseline/resolved.json` 的 `tuning.cann_auto_clone`，此值为现读）"
        )
        if not proj.cann_auto_clone:
            lines.append(
                "  - 选中的 TOP1 若是 CANN 内置算子：已预授权或已落盘"
                " `cann_clone_grant` 才可直接克隆（成本说明落盘，配套分支用"
                " `resolve_cann_version.py --remote` 匹配、禁用 master）；"
                "两者都无＝授权缺口，**不得静默跳候选**——把候选照常标"
                " `selected` 并保留 `needs_external_source: true`，机器会以"
                " `BLOCKED_CANN_GRANT_MISSING` 停泊报人，真人答复落盘"
                " `cann_clone_grant`（granted/时间/原话摘要）后 resume 续跑"
            )
            lines.append(
                "  - 拒绝/克隆失败：拒因记录须含「已询问，用户拒绝/克隆失败」"
                "或「预授权克隆失败」字样（事后审计可区分死因），候选标"
                " `blocked` 转下一候选、无重试——CANN 克隆授权是全流程唯一"
                "确认点，不泛化成其他确认项"
            )
    if proj.cann_clone_grant is not None:
        lines.append(
            f"  - 本轮已落盘的克隆授权记录：`{_compact(proj.cann_clone_grant)}`"
        )

    missing = proj.missing_facts
    if missing:
        lines += ["", "**以下事实当前确实没有**（不是漏写）：", ""]
        lines += [f"- {item}" for item in missing]

    lines.append("")
    return lines


def _section_edit_history(proj: StateProjection) -> list[str]:
    """入：``proj`` 投影。出：已试编辑与实测结果一节（算子调优专属）。

    2026-10 真机 #28：stop verdict 给了 continue、开了新一轮编辑，而 agent 对
    上一轮的实测一无所知——state.rounds 里只有 ``delta_pct: 6.377``，没有方向
    也没有绝对读数，-6.4% 的劣化在它眼里与"6.377% 的变化量"无法区分，于是原样
    重提了同一份改动。本节把方向、读数与结论写成人话，并说明轮间回退的机器
    行为：劣化轮在迭代继续时由控制面自动回退（``degraded_revert``），噪声带内
    与回退未成的情形才落在 agent 头上——提示词与机器说的是同一套口径。
    """
    state = proj.op_iteration
    rounds = [r for r in (state.get("rounds") or []) if isinstance(r, dict)]
    if not rounds:
        return []
    goal = state.get("goal") or {}
    direction = str(goal.get("direction") or "lower")
    noun, good_word, bad_word = (
        ("耗时", "变快", "变慢")
        if direction == "lower"
        else ("读数", "变大", "变小")
    )
    goal_line = (
        f"收益方向：{noun}类读数（direction={direction}），数值"
        f"{'小' if direction == 'lower' else '大'}" "才是改善；基线读数 "
        f"{state.get('baseline_us')}µs，噪声带 ±{goal.get('noise_band_pct')}%"
        "——带内的变化不可归因。"
    )
    if goal.get("goal_pct") is not None:
        # 达标线随用户目标走（真机账 #4）：agent 若只看到噪声带，会按噪声带的线
        # 预期收手，而机器按目标判——两条线不一致时它的编辑策略就是错的
        goal_line += (
            f"用户目标收益 {goal['goal_pct']}%：停止准则的达标线按它判"
            "（不是噪声带），单轮改善够到它且精度通过才算达标。"
        )
    lines = [
        "## 已试过的编辑与实测结果（当前候选，改动都在工程仓里）",
        "",
        goal_line,
        "",
        "| 轮 | 改的变量 | 改后读数µs | 读数变化 | 实测结论 | 精度 |",
        "|---|---|---|---|---|---|",
    ]
    worse_rounds: list[Any] = []
    for item in rounds:
        speedup = item.get("speedup_pct")
        delta = item.get("delta_pct")
        if item.get("in_noise") is True:
            verdict = "噪声带内（不可归因）"
        elif isinstance(speedup, (int, float)) and speedup < 0:
            verdict = f"{bad_word} {abs(speedup)}%"
            worse_rounds.append(item.get("round"))
        elif isinstance(speedup, (int, float)):
            verdict = f"{good_word} {speedup}%"
        else:
            verdict = "未测到读数"
        precision = item.get("precision")
        lines.append(
            f"| {item.get('round')} | {item.get('mechanism') or '—'} | "
            f"{item.get('after_us') if item.get('after_us') is not None else '—'} | "
            f"{_fmt(delta)}% | {verdict} | "
            f"{'通过' if precision == 'pass' else ('未过' if precision else '未测')} |"
        )
    lines.append("")
    if worse_rounds:
        rounds_txt = "、".join(str(r) for r in worse_rounds)
        lines += [
            f"**第 {rounds_txt} 轮实测是负收益**——迭代继续时控制面会自动回退该轮"
            "改动（单轮回退：反向应用该轮 patch，早前轮的叠加不动，叠加正收益轮"
            "仍是你的决策）。回退结果记在 op_decision 事件的 degraded_revert 键："
            "若那里记的是“回退未成”，先按说明处置再提案，否则新改动的 diff 会叠着"
            "旧的，测出来的变化分不清是谁的贡献，单变量归因就此失守。噪声带内的"
            "微小变化不自动回退——"
            "无可归因效应，撤与不撤测不出差别。重提同一份改动仍会在执行时被拒"
            "（已有实测结论）。下一轮提**别的**变量或方向。",
            "",
        ]
    return lines


def _section_history(proj: StateProjection) -> list[str]:
    """入：``proj`` 投影。出：历史轮次一节。"""
    if not proj.rounds:
        return []
    lines = [
        "## 之前各轮",
        "",
        "| 轮 | 算子 | vs 基线% | vs 上一生效态% | 裁决 |",
        "|---|---|---|---|---|",
    ]
    for item in proj.rounds:
        lines.append(
            f"| {item.round_no} | {item.op or '—'} | "
            f"{_fmt(item.gain_vs_baseline_pct)} | "
            f"{_fmt(item.gain_vs_last_effective_pct)} | {item.action or '待判定'} |"
        )
    lines += [
        "",
        "同算子再次选中须有新证据（占比变化 >2pp 或出现新 shape），否则记 "
        "`exhausted`——否则两个算子轮流当热点会使候选池永不空。杠下降级条目"
        "（`under_threshold`，带实测读数与 patch 定位）保留原状态勿改写回 "
        "`exhausted`：有新证据（基线重建、量具更换）可重新 select 复活，"
        "无新证据不选。",
        "",
    ]
    return lines


def _section_denials(proj: StateProjection) -> list[str]:
    """入：``proj`` 投影。出：被拒历史一节（循环内角色用）。"""
    if not proj.denials:
        return []
    lines = ["## 你此前被拒的提案", "", "改正后再提；重复提同一个不会有新结果。", ""]
    for item in proj.denials:
        action = f"`{item.get('action')}` " if item.get("action") else ""
        lines.append(f"- {action}rule `{item.get('rule')}`：{item.get('hint')}")
    lines.append("")
    return lines


def _section_failed_proposals(proj: StateProjection) -> list[str]:
    """入：``proj`` 投影。出："被接纳但执行失败"一节（循环内角色用）。

    **这一节补的是一条断开的反馈回路。** 门禁拒绝走 ``policy_denial``，带 rule 与
    可操作的 hint，agent 读了能改——上一轮它就是这么把缺 evidence 改对的。而执行器
    拒绝是**任务失败**，不走那条通道：真机验出过一次，三条提案的 evidence 全给对了、
    门禁判合格、路由成任务、派发，执行器才说"缺少算子名"，两个任务以
    ``contract_violation`` 失败，而 agent 侧 ``denied: 0``——**它收到的全部反馈是
    "提案被接纳"**。

    所以"被接纳"不等于"做成了"，而此前只有前者会到它手上。这一节让后者也到。
    """
    if not proj.failed_proposals:
        return []
    lines = [
        "## 你被接纳的提案里，这些执行失败了",
        "",
        "**接纳只说明门禁放行，不说明动作做成了。** 下列任务是由你的提案派出来的，"
        "执行时被拒收——同样需要你改正后重提，门禁不会替你拦住这类问题。",
        "",
    ]
    for item in proj.failed_proposals:
        kind = item.get("kind") or "未记录"
        klass = item.get("error_class")
        suffix = f"（{klass}）" if klass else ""
        lines.append(f"- `{kind}`{suffix}：{item.get('error') or '未记录原因'}")
    lines += [
        "",
        "其中 `environment` 类不是你的提案有问题（机器或配置不具备条件），重提同样"
        "参数仍会失败——这类要在说明里讲清，交人工处置。",
        "",
    ]
    return lines


def _section_constraints(proj: StateProjection) -> list[str]:
    """入：``proj`` 投影。出：硬性约束一节。

    只列与本阶段相关的那几条。全文纪律在角色说明里，此处是会直接撞上的红线。
    """
    lines = ["## 本阶段红线", ""]
    common = [
        "产物只能落在 run 目录内的相对路径下，不写绝对路径、不含 `..`。",
        "`state/` 下的文件由控制面单写，不要改动。",
        "不手工执行已被接管的步骤（起服务、跑基准、采集、复测、改裁决字段）——"
        "手工代劳会使控制态与磁盘产物不一致，而这种不一致当时不报错，下一轮对账才暴露。",
    ]
    if proj.phase == pm.G_PLAN:
        common += [
            "一轮只标记一个 `selected`，校验会拦住多于一个。",
            "不做类型预排除：通信类的可算子级部分与搬运类浪费同样进入调优，"
            "能否优化由能力映射判定。",
            # 度量主权红线：分析计算放开（analysis_run 沙箱）、测量不放开。
            # 排行数字若引自 agent 自算推演，候选排序就建立在不可对账的口径
            # 上——与 op.* 度量动作 internal-only 是同一条主权线的归因段形态
            "沙箱实验（`analysis_run`）是辅助证据：敏感性验算、解析 roofline、定向"
            "假设都欢迎，但入池排名的 `score_pct` 仍须引自控制面采集件；沙箱结论与"
            "排行冲突时写 key_findings 或 ESCALATE，不得静默改序。测量与 NPU 实验"
            "不经沙箱（env 无卡），也不要用沙箱复刻测量。",
        ]
    if proj.phase == pm.F_DISTILL:
        common += [
            "蒸馏产物是域中立证据：不排序选型、不赋 dsl、不下「选哪个」的结论"
            "——排序与工具链判断归 G 派生阶段。",
            "`hotspots_neutral.json` 由控制面归档为共享先验；提案走 "
            "`attribution.distill`，不写其他产物。",
        ]
    if proj.phase == pm.OPERATOR_TUNING:
        common += [
            # converged／declared_negative 字段分家（11-06 用户裁定）：「还在不在
            # 干活」与「是否申报负结果」是两个概念、不能共用一个布尔。旧契约让
            # converged=false 身兼两义，两个方向各咬一次真机：写 true 被 ⑥e 前身
            # 当「正收益收口」锁派发（四面死环）；redirect 环里诚实写 false 被
            # ⑥e 当申报、烧掉 1.95 round-5 +6.164% 达标候选
            "`converged` 只表工作态：迭代未完写 `false`（控制面据此继续等你，"
            "不判你失败），终稿交卷写 `true`（结局正负另定）。负结果申报走独立"
            "字段 `declared_negative`：机制穷尽而无收益可保留时写 `true`，其余"
            "形态一律写 `false`——⑥e 只认它、不读 converged。申报前先经 op.plan "
            "把机制清单收口（remaining 清空或 exhausted 每条 {mechanism, evidence} "
            "字典——证据内嵌字符串不算、机器按结构判），否则机器停在原地说缺口、"
            "申报不出。负收益终稿若忘写申报（converged=true 而净 ≤0），会被机器"
            "的正负号路由拦下转次候选（不合入不回灌，115 缺陷实例）。",
            # #56 补：这句原来只写「不要自己跑＋需要结果用 REQUEST」——serial 26
            # 的会话正是照它得出「查 op_metrics 就够、不用 run_test」，红线节与
            # 改-测循环节（唯一明指 run_test 的那节）自相矛盾。现在与新教导面同
            # 口径：执行权在控制面、触发权在会话，禁的只是 shell 自跑
            "精度与性能测量由协调器执行；改-测循环里直接调 `run_test` 触发"
            "（读数即回），历史读数用 "
            '`REQUEST {kind: "op_metrics"}`。'
            "不要 shell 自跑——自跑的数字与基线不同口径，不可比也不可采信。",
            # 这条原来写的是"文件写入仅限 worktree 租约内"。**那个 worktree 不存在**
            # ——全仓没有任何代码创建它，也没有任何地方告诉你它在哪，而实际改动落在
            # 配置解析出的工程仓里。批次 4 把这件事定下来了：原地改 + 可靠撤销（隔离
            # 副本在 editable 安装下根本测不到），所以这条要说真话
            "改源码只改选中算子涉及的文件，**改在工程仓原地**（控制面从那棵树 "
            "`git diff` 生成本轮 patch，并据它回退）。一轮只动一个变量。",
            # 真机验出的空白：operator 判断"要给出 benchmark_command 得先造一个驱动
            # 脚本"（工程里没有能单测这个 kernel 耗时的 harness——现成的那个用
            # torch.equal 比对，是精度测试），而**没有任何地方说这个脚本该放哪**
            f"需要自己写驱动脚本或 harness 时写在 run 目录下（`{proj.run_dir}`，"
            "它就是你的工作目录），**不要写进工程仓**——它不属于本轮优化改动，"
            "写进工程仓会混进 patch 与回退范围。`benchmark_command` 里用绝对路径引用它。",
        ]
    if proj.phase == pm.REDEPLOY:
        common += [
            "`verification` 三项逐项给出；三项未全真而 `effective_verified=true` 会被拦住。",
            "起服务一律 `setsid nohup ... & echo $! > serve.pid`，停服务一律 "
            "`kill -- -$(cat serve.pid)`；**禁止 `pkill -f` 与 `ps aux | grep | kill` 扫杀**"
            '——本进程 argv 里含 "vllm" 字样，扫杀会杀死自己。',
            f"手工重启 vLLM 后立即回写登记两件套：`{proj.run_dir}` 下 "
            "`baseline/serve.pid`（协调器可探活的进程号）＋同目录 "
            "`service_lease.json`（字段见 resources/service.py 的 _write_lease）"
            "——机器 RD-4 推进门探活读的就是这份登记，缺席＝BLOCKED 停泊不推进。",
            "`redeploy.log` 写在本轮目录顶层（RD-2 读的就是这个位置）；"
            "`diff_sha256` 用 diff 文件原样 `sha256sum`，勿自造 JSON 包装口径。",
        ]
    if proj.pending_approvals:
        common.append(
            f"有待决审批：{'、'.join(proj.pending_approvals)}——相关动作在批准前不会执行。"
        )
    lines += [f"- {item}" for item in common]
    lines.append("")
    return lines


# ---------------------------------------------------------------- 工具


def _compact(value: Any) -> str:
    """入：``value`` 任意可序列化值。出：紧凑的单行 JSON 文本。"""
    try:
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    except (TypeError, ValueError):
        return str(value)


def _fmt(value: float | None) -> str:
    """入：``value`` 数值或 None。出：表格里的显示文本。"""
    return "—" if value is None else f"{value:+.2f}"
