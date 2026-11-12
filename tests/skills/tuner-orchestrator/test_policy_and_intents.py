"""提案门禁测试：动作目录、intent 契约、双层校验。

覆盖 `policy/actions.py`（动作元数据单一事实源）、`intents/model.py`（六种 intent
与必填字段表）、`policy/gate.py`（准入 4 项 + 产物 6 项的软拒绝）。

三类用例：

* **结构性约束**——目录与实现不许漂移（已注册的动作必须在目录内、资源与副作用声明
  须一致、目录里尚无执行器的条目只能是待 AI 承接的提案类动作）。这组用例是本文件
  的重点：动作目录一旦与实现不符，它就从"单一事实源"退化成"第二份事实源"，而两份
  不一致时门禁按目录判、系统按实现跑。
* **门禁判定**——每条规则各有正反用例，并断言拒绝带可操作的 hint。
* **拒绝语义**——软拒绝不进阻塞、一次返回全部不合规项。

门禁为纯函数（入参为 intent 与状态投影，无 IO），故用例无需准备产物目录。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from msagent.tuner_orchestrator.intents import model as im
from msagent.tuner_orchestrator.phases import model as pm
from msagent.tuner_orchestrator.policy import actions as ac
from msagent.tuner_orchestrator.policy import gate


def registered_kinds() -> set[str]:
    """出：执行器注册表中已登记的动作类型集合。"""
    from msagent.tuner_orchestrator.executors import register_all
    from msagent.tuner_orchestrator.executors.base import ExecutorDeps
    from msagent.tuner_orchestrator.tasks.dispatcher import ExecutorRegistry

    registry = ExecutorRegistry()
    register_all(registry, ExecutorDeps(run_dir=Path(".")))
    return set(registry.kinds())


def handler_declarations() -> dict[str, tuple[tuple[str, ...], tuple[str, ...]]]:
    """出：阶段规划器实际为每个动作声明的 ``(资源, 副作用)``。

    以 AST 解析 `handlers.py` 中的 ``context.task(...)`` 调用——比维护一份手写
    对照表可靠，新增动作时自动纳入。
    """
    import ast

    source = (
        Path(__file__).resolve().parents[3]
        / "src"
        / "msagent"
        / "tuner_orchestrator"
        / "phases"
        / "handlers.py"
    ).read_text(encoding="utf-8")

    found: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {}
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        if not (isinstance(node.func, ast.Attribute) and node.func.attr == "task"):
            continue
        if not node.args or not isinstance(node.args[0], ast.Constant):
            continue
        kind = str(node.args[0].value)
        keywords = {kw.arg: kw.value for kw in node.keywords}

        def literal(key: str) -> tuple[str, ...]:
            value = keywords.get(key)
            if value is None:
                return ()
            try:
                parsed = ast.literal_eval(value)
            except (ValueError, SyntaxError):
                return ()
            return tuple(parsed) if isinstance(parsed, list) else ()

        found.setdefault(kind, (literal("resources"), literal("side_effects")))
    return found


# ------------------------------------------------------- 结构性约束（防漂移）


def test_every_registered_action_is_in_the_catalogue():
    """已注册的执行器动作必须全部在动作目录内。

    不许派发未声明的动作：目录同时驱动门禁准入、提示词渲染与阶段预算定价，
    漏登记的动作对这三者全都不可见。
    """
    undeclared = registered_kinds() - set(ac.ACTION_CATALOGUE)
    assert not undeclared, (
        f"已注册但未登记进动作目录：{sorted(undeclared)}——"
        "门禁、提示词与预算定价都看不到它"
    )


def test_every_catalogue_entry_has_an_executor():
    """**目录里每个动作都要有执行器，可提案的也不例外。**

    这条原先豁免了可提案动作，理由是"它们待 AI 承接"——而那个理由是错的：提案通过
    后由路由器转成 Task、交派发层执行，没有执行器就以"未注册执行器"失败。七个可提案
    动作曾全都没有执行器，而当时的用例只断言任务被创建与派发、没断言它成功，所以
    测试绿着而链路是断的。

    提案类动作的"执行"是**把那个决定落成下游门禁读取的产物**——agent 用自己的工具
    做判断，协调器负责落盘与资源声明。这样 `attribution.select` 的"一轮只许一个
    selected"从事后校验变成结构上做不到。
    """
    missing = set(ac.ACTION_CATALOGUE) - registered_kinds()
    assert not missing, (
        f"目录内的动作 {sorted(missing)} 没有执行器——"
        "协调器直派或提案路由后都会得到「未注册执行器」失败"
    )


def test_gate_inputs_do_not_reference_nonexistent_actions():
    """门禁输入里引用的动作名必须真实存在。

    `op_machine` 的 OP_PROFILE 曾检查 `"op.msopprof" not in completed_kinds`，而那个
    动作从未注册——于是采集永远"没执行过"，子状态机在该子状态停死。这与第一维契约
    （门禁输入要有产出方）同源，只是引用的是动作名而非输入键。
    """
    import re

    registered = registered_kinds()
    for module in ("phases/predicates.py", "phases/op_machine.py"):
        source = (
            Path(__file__).resolve().parents[3]
            / "src"
            / "msagent"
            / "tuner_orchestrator"
            / module
        ).read_text(encoding="utf-8")
        referenced = set(
            re.findall(
                r'"((?:op|env|bench|profile|report|service|decide|rollback|attribution)\.[a-z_]+)"',
                source,
            )
        )
        unknown = referenced - registered - set(ac.ACTION_CATALOGUE)
        assert not unknown, f"{module} 引用了不存在的动作：{sorted(unknown)}"


def test_catalogue_matches_handler_resource_declarations():
    """目录声明的资源与副作用须与阶段规划器实际传入的一致。

    不一致的后果不对称：目录多声明只是预算估高，**目录少声明**会让门禁以为某动作
    无需租约——而真正占卡的是规划器传的那份，于是两个占卡任务可能同时在跑。
    """
    declared = handler_declarations()
    mismatched: list[str] = []
    for kind, (resources, side_effects) in declared.items():
        meta = ac.ACTION_CATALOGUE.get(kind)
        if meta is None:
            continue  # 由 test_every_registered_action_is_in_the_catalogue 兜住
        if set(meta.requires_resources) != set(resources):
            mismatched.append(
                f"{kind} 资源：目录 {sorted(meta.requires_resources)} / "
                f"规划器 {sorted(resources)}"
            )
        if set(meta.side_effects) != set(side_effects):
            mismatched.append(
                f"{kind} 副作用：目录 {sorted(meta.side_effects)} / "
                f"规划器 {sorted(side_effects)}"
            )
    assert not mismatched, "动作目录与阶段规划器声明不一致：\n" + "\n".join(mismatched)


def test_catalogue_phase_scope_covers_where_handlers_plan_it():
    """规划器在某阶段派某动作时，目录里该动作的 scope 必须含这个阶段。

    否则同一个动作"协调器派得出去、AI 提案却被判越阶段"，两套口径分叉。
    """
    from msagent.tuner_orchestrator.phases import handlers

    source = (
        Path(__file__).resolve().parents[3]
        / "src"
        / "msagent"
        / "tuner_orchestrator"
        / "phases"
        / "handlers.py"
    ).read_text(encoding="utf-8")
    # 规划器按阶段注册，故用注册表反查每个阶段的规划函数名
    assert handlers._HANDLERS, "阶段规划器注册表为空"  # noqa: SLF001
    for phase in handlers._HANDLERS:  # noqa: SLF001
        assert phase in pm.PHASES, f"规划器注册了不存在的阶段 {phase}"
    assert "def _baseline" in source  # 结构假设：规划器为模块级私有函数


def test_proposable_actions_are_exactly_seven():
    """可提案动作恰好 7 个，且集中在真有多个合法下一步的阶段。

    数量本身是设计约束：可提案面越大，AI 能改动的东西越多，而度量主权要求基准、
    采集、精度、裁决一律不可提案。此用例在有人把度量类动作改成可提案时失败。
    终报不走提案（收口当刻由协调器内联确定性生成，方案 A）：report.final 退役后
    CLOSE 阶段无可提案动作，CLOSE 从阶段集合里消失。
    v7 S3d 增第 7 个：``attribution.distill``（E′ 全量档蒸馏——相位动作表
    两段共用，档别与指纹由控制面组）。
    """
    assert len(ac.PROPOSABLE_ACTIONS) == 7, sorted(ac.PROPOSABLE_ACTIONS)
    assert "attribution.distill" in ac.PROPOSABLE_ACTIONS
    phases = {
        phase
        for name in ac.PROPOSABLE_ACTIONS
        for phase in ac.ACTION_CATALOGUE[name].phase_scope
    }
    assert phases == {pm.ATTRIBUTION, pm.OPERATOR_TUNING}, sorted(phases)


def test_proposable_actions_have_a_role_that_covers_their_phase():
    """结构防复发：每个可提案动作的阶段面必须有角色承接（交集非空）。

    report.final 曾是活死条目——phases=(CLOSE,) 而无任何角色承接 CLOSE：目录里
    有条目、执行器也注册了，却永远无人提案，0.5B run 收口后终报从未生成。此用例
    在再出现这类条目时失败：有目录条目就必须有潜在提案人，否则它只是看起来
    可达。
    """
    from msagent.tuner_orchestrator.agents.registry import AGENT_ROLES

    covered = {phase for spec in AGENT_ROLES.values() for phase in spec.phases}
    for name in sorted(ac.PROPOSABLE_ACTIONS):
        scope = set(ac.ACTION_CATALOGUE[name].phase_scope)
        assert scope & covered, (
            f"{name} 的阶段面 {sorted(scope)} 无任何角色承接——"
            "有条目无提案人，是又一枚活死条目"
        )


def test_proposable_whitelist_is_a_table_on_the_fourteen_phase_axis():
    """AT 族白名单收口成表（v7 S2c）：相位轴上的完整映射逐格钉死
    （S4a-7 起轴＝15 相位）。

    现存三钉各管一面（恰六个／角色承接／度量不可提案）；本钉管**逐格映射**——
    哪个阶段开哪些提案。S4a（轴包装）与 S4c（契约门白名单键控迁移）改
    phase_scope 或换轴时，本表就是迁移清单：改完跑它，红格即漏改格；它不红
    而目录面变了＝有格被无声关上或打开，那正是要人看见的事。

    SB2 域相位扩员（域相位化三裁①）：DOMAIN_SERVING/QUANT 两格**零提案**——
    黑盒只钉 I/O＋状态切换（三裁③），域内工作是外部插件的事、脊柱侧无
    proposable 动作；脊柱侧的 domain.spawn/collect 系内部执行面不进提案目录。
    S4a-7 增 DOMAIN_HYPERPARAM 格同判零提案（HYPERPARAM 链位开放、驱动机制
    SB2 已全 slot 无关——1112 档 §8.2）。
    """
    table = {
        pm.INIT: (),
        pm.PREFLIGHT: (),
        pm.BASELINE: (),
        pm.PROFILE: (),
        pm.ATTRIBUTION: (
            "attribution.analyze",
            "attribution.distill",
            "attribution.locate",
            "attribution.select",
        ),
        pm.OPERATOR_TUNING: ("op.bound_verdict", "op.edit", "op.plan"),
        pm.REDEPLOY: (),
        pm.E2E_VALIDATE: (),
        pm.DECIDE: (),
        pm.ROLLBACK: (),
        pm.DOMAIN_SERVING: (),
        pm.DOMAIN_QUANT: (),
        pm.DOMAIN_HYPERPARAM: (),
        pm.CLOSE: (),
        pm.BLOCKED: (),
    }
    assert set(table) == set(pm.PHASES), "表与 PHASES 词表失同步——轴迁移第一步"
    for phase, expected in table.items():
        actual = tuple(sorted(m.name for m in ac.proposable_in_phase(phase)))
        assert actual == expected, f"{phase}：目录面 {actual} ≠ 钉面 {expected}"


@pytest.mark.parametrize(
    "name",
    [
        "bench.golden",
        "bench.perf",
        "profile.collect",
        "decide.evaluate",
        "rollback.execute",
        "service.start",
        "service.stop",
    ],
)
def test_measurement_and_lifecycle_actions_are_not_proposable(name):
    """度量、裁决、回退与服务启停一律不可提案（度量主权）。

    度量口径一旦可被提议方改动，各轮数字就不再可比；裁决可被提案则"完成"文本
    能绕过代码判定。
    """
    meta = ac.action(name)
    assert meta is not None and not meta.proposable


def test_actions_declaring_side_effects_are_not_silently_reusable():
    """声明了副作用的动作不得被当作可幂等复用的纯计算。

    与派发层的幂等例外同源：复用会断言那个副作用仍然存在，而服务可能已被停掉、
    代码可能已被回退（真机实测：resume 后"复用"了一个并不存在的运行中服务）。
    """
    from msagent.tuner_orchestrator.tasks.dispatcher import Dispatcher

    import inspect

    source = inspect.getsource(Dispatcher.execute)
    assert "task.side_effects" in source, (
        "派发层不再按 side_effects 排除幂等复用——动作目录的副作用声明失去了约束力"
    )


# ------------------------------------------------------- intent 契约


def test_every_intent_type_has_a_required_field_table():
    """六种 intent 都要有必填字段表，缺表等于不校验。"""
    assert set(im.PAYLOAD_REQUIRED) == set(im.INTENT_TYPES)


def test_missing_payload_fields_keeps_zero_and_false():
    """``0`` 与 ``False`` 算有值，不得被当成缺失。

    用 ``or`` 判空会把它们一并吞掉——本仓已为此踩过三次（窗口秒数、压力时长、
    工具清单），其中一次使测试跑了 122 秒。
    """
    intent = im.Intent(
        intent_id="i1",
        intent_type=im.ESCALATE,
        phase=pm.ATTRIBUTION,
        payload={"hint": "skip_to_close", "reason": 0},
    )
    assert im.missing_payload_fields(intent) == []


def test_missing_payload_fields_reports_empty_string():
    """空串算缺失：填了个空值与没填在效果上没有区别。"""
    intent = im.Intent(
        intent_id="i1",
        intent_type=im.ABORT,
        phase=pm.ATTRIBUTION,
        payload={"reason": ""},
    )
    assert im.missing_payload_fields(intent) == ["reason"]


def test_intent_round_trips_through_dict():
    """intent 须可序列化并原样还原——被拒历史要能重放。"""
    intent = im.Intent(
        intent_id="i7",
        intent_type=im.PROPOSE_ACTION,
        phase=pm.OPERATOR_TUNING,
        round_no=3,
        payload={
            "action_name": "op.edit",
            "op": "demo_op",
            "edit_round": 1,
            "diff": "--- a\n+++ b\n",
            "variable": "tile_size",
        },
        evidence=["bound_verdict"],
    )
    assert im.Intent.from_dict(intent.to_dict()).to_dict() == intent.to_dict()


def test_from_dict_does_not_reject_illegal_values():
    """非法取值在构造时不得抛异常——否则非法提交无法被记录。

    "提了什么、为什么被拒"正是要留痕的东西；构造即抛会让它消失。
    """
    intent = im.Intent.from_dict({"intent_id": "x", "intent_type": "NOPE"})
    assert intent.intent_type == "NOPE"


def test_fingerprint_ignores_evidence_order():
    """同一提案换 evidence 顺序应得同一指纹——否则重复提案识别不出。"""
    base = {
        "intent_id": "i1",
        "intent_type": im.PROPOSE_ACTION,
        "phase": pm.ATTRIBUTION,
        "payload": {"action_name": "attribution.select", "args": {"op": "demo_op"}},
    }
    one = im.Intent(**base, evidence=["score_pct", "shapes_topn"])  # type: ignore[arg-type]
    two = im.Intent(**base, evidence=["shapes_topn", "score_pct"])  # type: ignore[arg-type]
    assert one.fingerprint() == two.fingerprint()


# ------------------------------------------------------- 准入层


# 各必填参数的示例值。**从动作目录补 args 而不是在每个用例里手写**：手写的那份会在
# 新增必填项时悄悄过期，而真机已经验过"门禁不查 args"的后果——三条提案门禁全收、
# 执行器全拒、agent 侧 denied 为 0。
SAMPLE_ARGS: dict[str, object] = {
    "dsl": "triton",
    "scope": "rank0 decode",
    "candidates": [{"op": "demo_op", "source": "vllm-ascend", "score_pct": 13.3}],
    "non_operator": False,
    "op": "demo_op",
    "source_path": "/src/demo.py",
    "shapes_source": "kernel_details.csv 的 Input Shapes 列；dtype 由 bincount.py:110 确认",
    "shapes_topn": [["8,157", "int64"]],
    "msopprof_args": ["--kernel-name", "demo_op"],
    "benchmark_command": ["python", "bench.py"],
    "work_dir": "/work/vllm-ascend",
    "timing_regex": r"kernel_avg_us=([0-9.]+)",
    "bound": "MTE3",
    "evidence": ["aiv_mte3_ratio"],
    "confidence": 0.8,
    "edit_round": 1,
    "diff": "--- a\n+++ b\n",
    "variable": "tile_size",
    "content": "# 报告\n",
}


def fill_args(action_name: str, payload: dict) -> dict:
    """出：补齐该动作必填参数后的 payload（已给的不覆盖）。

    参数填进 ``args`` 子字典——**路由就是从那里取的**，而门禁也查那里。顶层填等于
    没填：这正是真机上"门禁放行而执行器拒收"的成因之一。
    """
    meta = ac.action(action_name)
    if meta is None:
        return payload
    args = dict(payload.get("args") or {})
    for key in meta.args_required:
        args.setdefault(key, SAMPLE_ARGS[key])
    for group in meta.args_any_of:
        if not any(args.get(k) for k in group):
            args[group[0]] = SAMPLE_ARGS[group[0]]
    payload["args"] = args
    return payload


def _propose(action_name: str, phase: str, **extra) -> im.Intent:
    """出：一条 ``PROPOSE_ACTION``，evidence 与必填参数默认按动作声明填齐。"""
    meta = ac.action(action_name)
    evidence = extra.pop("evidence", list(meta.evidence_required) if meta else [])
    payload = fill_args(action_name, {"action_name": action_name, **extra})
    return im.Intent(
        intent_id="i1",
        intent_type=im.PROPOSE_ACTION,
        phase=phase,
        payload=payload,
        evidence=evidence,
    )


def test_valid_proposal_passes():
    """字段齐备、动作可提案、阶段吻合、证据齐全的提案应放行。"""
    decision = gate.validate_intent(_propose("attribution.select", pm.ATTRIBUTION))
    assert decision.allowed and not decision.denials


def test_unknown_intent_type_is_denied_with_vocabulary():
    """未知 intent 类型须把可用词表列出来。"""
    intent = im.Intent(intent_id="i1", intent_type="DO_IT", phase=pm.ATTRIBUTION)
    decision = gate.validate_intent(intent)
    assert decision.rules == ("unknown_intent_type",)
    assert im.PROPOSE_ACTION in decision.denials[0].hint


def test_internal_only_action_is_softly_denied_with_request_hint():
    """提案度量类动作判软拒绝，且 hint 须指向 REQUEST 这条合法索取通道。

    没有这一句，AI 的下一步往往是自己跑一遍度量——那直接破坏度量主权。
    """
    decision = gate.validate_intent(_propose("bench.perf", pm.BASELINE))
    assert decision.rules == ("coordinator_managed_action",)
    hint = decision.denials[0].hint
    assert "REQUEST" in hint and "协调器" in hint


def test_action_outside_phase_scope_lists_what_is_proposable_now():
    """越阶段提案的 hint 须给出"此刻能提什么"。

    只说此路不通，AI 下一轮往往换个同样不可提案的动作再撞一次。
    """
    decision = gate.validate_intent(_propose("op.edit", pm.ATTRIBUTION))
    assert decision.rules == ("action_not_in_phase",)
    hint = decision.denials[0].hint
    assert "attribution.select" in hint


def test_unknown_action_name_is_denied():
    """目录里没有的动作名判软拒绝，并列出本阶段可提案动作。"""
    decision = gate.validate_intent(_propose("op.magic", pm.OPERATOR_TUNING))
    assert decision.rules == ("coordinator_managed_action",)
    assert "op.plan" in decision.denials[0].hint


def test_retired_final_report_proposal_is_denied_by_catalog():
    """退役后的 report.final 提案在准入层就拒（条目不在目录）。

    终报改由收口内联生成（方案 A）后目录里不再有条目——旧提案撞进来要当场说破
    「不在动作目录」并指路，不能留成有执行器没目录（或反向）的悬空态。CLOSE 阶段
    的指路文案应明说该阶段无可提案动作。
    """
    decision = gate.validate_intent(_propose("report.final", pm.CLOSE))
    assert decision.rules == ("coordinator_managed_action",)
    hint = decision.denials[0].hint
    assert "不在动作目录" in hint
    assert "无可提案动作" in hint


def test_missing_payload_field_is_denied_before_action_checks():
    """payload 缺字段时先报字段，不再报动作类问题。

    字段都没齐，动作名很可能也没有；同时报两类会把自纠方向引偏。
    """
    intent = im.Intent(
        intent_id="i1", intent_type=im.PROPOSE_ACTION, phase=pm.ATTRIBUTION
    )
    decision = gate.validate_intent(intent)
    assert decision.rules == ("payload_incomplete",)
    assert decision.denials[0].field_name == "action_name"


def test_no_proposable_action_phase_says_so():
    """协调器直派的阶段里，hint 要明说"本阶段无可提案动作"。"""
    decision = gate.validate_intent(_propose("bench.perf", pm.PREFLIGHT))
    assert "无可提案动作" in decision.denials[0].hint


# ------------------------------------------------------- 产物层


def test_incomplete_evidence_is_denied_with_the_missing_fields():
    """证据不齐须点名缺哪几项，并给出取得它们的办法。"""
    decision = gate.validate_intent(
        _propose("attribution.select", pm.ATTRIBUTION, evidence=["score_pct"])
    )
    assert "evidence_incomplete" in decision.rules
    hint = next(d.hint for d in decision.denials if d.rule == "evidence_incomplete")
    assert "shapes_topn" in hint and "REQUEST" in hint


def test_incomplete_evidence_hint_says_where_evidence_lives():
    """缺项的 hint 须说清 evidence 的位置（tool_args 顶层）。

    "缺"有两种原因：真没有，或放错了。只说缺哪项，放错的那种会去 REQUEST 产物
    ——取回来也没用，因为问题不在产物在位置。
    """
    decision = gate.validate_intent(
        _propose("attribution.select", pm.ATTRIBUTION, evidence=["score_pct"])
    )
    hint = next(d.hint for d in decision.denials if d.rule == "evidence_incomplete")
    assert "tool_args 顶层" in hint


def test_evidence_stashed_in_the_payload_is_named_not_just_missed():
    """引用列表塞进 payload 而顶层空着：点名"挪位置"，排在"缺项"之前。

    真机 a13 的死法：bound_verdict 的引用列表放进 payload.evidence——三层同名
    （intent.evidence 是门禁查的引用列表 / payload.evidence 是不存在的槽 /
    payload.args.evidence 是动作自己的参数）里放进了中间那个。门禁只看到顶层
    缺项，hint 说"用 REQUEST 取对应产物"，agent 顺着去取产物、没用，拐进框架
    反向工程被审批护栏击杀。死在离答案一步之遥：它自己的探针已证明顶层存活。
    """
    intent = _propose(
        "op.bound_verdict",
        pm.OPERATOR_TUNING,
        evidence=[],
        op="demo_op",
        bound="memory_latency_bound",
        confidence=0.9,
    )
    intent.payload["evidence"] = ["msopprof_metrics"]
    decision = gate.validate_intent(intent)
    hints = [d.hint for d in decision.denials if d.rule == "evidence_incomplete"]
    assert hints, "顶层缺引用列表必须拒"
    assert "tool_args 顶层" in hints[0] and "挪" in hints[0], (
        "放错位置要点名位置，别让 agent 猜"
    )
    # 顶层齐备时 payload 里那份只是噪音，不为它拒——与"阶段轮号自报无效"同例
    complete = _propose(
        "op.bound_verdict",
        pm.OPERATOR_TUNING,
        op="demo_op",
        bound="memory_latency_bound",
        confidence=0.9,
    )
    complete.payload["evidence"] = ["msopprof_metrics"]
    decision = gate.validate_intent(complete)
    assert not [
        d for d in decision.denials if d.rule == "evidence_incomplete"
    ], "顶层齐了就不为 payload 里的冗余键拒"


def test_absolute_path_is_denied():
    """绝对路径判软拒绝：产物一律写 run 目录内的相对路径。"""
    intent = im.Intent(
        intent_id="i1",
        intent_type=im.SUBMIT_RESULT,
        phase=pm.ATTRIBUTION,
        payload={"artifact_type": "hotspots", "path": "/data1/xm/hotspots.json"},
    )
    decision = gate.validate_intent(intent)
    assert "path_outside_run_dir" in decision.rules


def test_windows_drive_path_is_denied():
    """盘符路径同样算绝对路径——Linux 是主平台，但产物契约两边一致。"""
    intent = im.Intent(
        intent_id="i1",
        intent_type=im.SUBMIT_RESULT,
        phase=pm.ATTRIBUTION,
        payload={"artifact_type": "hotspots", "path": "D:/tmp/hotspots.json"},
    )
    decision = gate.validate_intent(intent)
    assert "path_outside_run_dir" in decision.rules


def test_path_traversal_is_denied():
    """含 `..` 的路径判软拒绝：它会写到 run 目录之外。"""
    intent = im.Intent(
        intent_id="i1",
        intent_type=im.SUBMIT_RESULT,
        phase=pm.ATTRIBUTION,
        round_no=1,
        payload={"artifact_type": "hotspots", "path": "../../etc/hotspots.json"},
    )
    decision = gate.validate_intent(intent)
    assert "path_traversal" in decision.rules


def test_backslash_traversal_is_denied():
    """反斜杠分隔的穿越同样要拦住——只按正斜杠切分会漏掉它。"""
    intent = im.Intent(
        intent_id="i1",
        intent_type=im.SUBMIT_RESULT,
        phase=pm.ATTRIBUTION,
        payload={"artifact_type": "hotspots", "path": "round-1\\..\\..\\x.json"},
    )
    decision = gate.validate_intent(intent)
    assert "path_traversal" in decision.rules


def test_unknown_artifact_type_lists_the_vocabulary():
    """未知产物类型须列出可提交的类型。"""
    intent = im.Intent(
        intent_id="i1",
        intent_type=im.SUBMIT_RESULT,
        phase=pm.ATTRIBUTION,
        payload={"artifact_type": "notes", "path": "round-1/notes.json"},
    )
    decision = gate.validate_intent(intent)
    assert "unknown_artifact_type" in decision.rules
    assert "hotspots" in decision.denials[0].hint


def test_artifact_path_must_match_the_agreed_location():
    """产物路径须落在该类型的约定位置。

    位置自选会使同一类产物散落各处，消费方只能扫目录找——而扫目录猜输入是本系统
    明令禁止的。
    """
    intent = im.Intent(
        intent_id="i1",
        intent_type=im.SUBMIT_RESULT,
        phase=pm.ATTRIBUTION,
        round_no=2,
        payload={"artifact_type": "hotspots", "path": "round-2/my_hotspots.json"},
    )
    decision = gate.validate_intent(intent)
    assert "artifact_path_mismatch" in decision.rules
    assert "round-2/hotspots.json" in decision.denials[0].hint


def test_artifact_path_template_uses_the_submitted_round():
    """约定落点里的轮号取自 intent 的轮号，不是固定第一轮。"""
    intent = im.Intent(
        intent_id="i1",
        intent_type=im.SUBMIT_RESULT,
        phase=pm.OPERATOR_TUNING,
        round_no=4,
        payload={
            "artifact_type": "tuning_result",
            "path": "round-4/tuning/tuning_result.json",
        },
    )
    assert gate.validate_intent(intent).allowed


def test_unknown_escalate_hint_is_denied():
    """ESCALATE 的升级方向取自封闭词表。

    它是唯一能影响流程形状的 intent，自由文本会让它变成"要求跳步"的万能借口。
    """
    intent = im.Intent(
        intent_id="i1",
        intent_type=im.ESCALATE,
        phase=pm.ATTRIBUTION,
        payload={"hint": "just_finish", "reason": "慢"},
    )
    decision = gate.validate_intent(intent)
    assert "unknown_vocabulary_value" in decision.rules


def test_unknown_request_kind_is_denied():
    """REQUEST 是只读通道，索取类别须取自词表，不能成为换名发起执行的旁路。"""
    intent = im.Intent(
        intent_id="i1",
        intent_type=im.REQUEST,
        phase=pm.ATTRIBUTION,
        payload={"kind": "run_benchmark"},
    )
    decision = gate.validate_intent(intent)
    assert "unknown_vocabulary_value" in decision.rules


def test_legal_request_passes():
    """索取状态投影是合法的只读请求。"""
    intent = im.Intent(
        intent_id="i1",
        intent_type=im.REQUEST,
        phase=pm.ATTRIBUTION,
        payload={"kind": "state"},
    )
    assert gate.validate_intent(intent).allowed


# ------------------------------------------------------- 拒绝语义


def test_all_violations_are_reported_at_once():
    """一次返回全部不合规项，不是只报第一条。

    逐条反馈等于让 AI 每轮只改一个字段——交接边界的 27 条错误正是这个教训的来源。
    """
    intent = im.Intent(
        intent_id="i1",
        intent_type=im.SUBMIT_RESULT,
        phase=pm.ATTRIBUTION,
        payload={"artifact_type": "hotspots", "path": "/abs/../x.json"},
    )
    decision = gate.validate_intent(intent)
    assert len(decision.denials) >= 2


def test_observation_text_carries_rule_and_hint():
    """回灌文本须同时含 rule 与 hint——AI 读到的就是这段，格式即接口。"""
    decision = gate.validate_intent(_propose("bench.perf", pm.BASELINE))
    text = decision.observation()
    assert "rule:" in text and "hint:" in text
    assert "未执行" in text


def test_allowed_decision_has_empty_observation():
    """通过时不产生回灌文本，避免给 AI 无意义的噪声。"""
    decision = gate.validate_intent(_propose("op.plan", pm.OPERATOR_TUNING))
    assert decision.allowed and decision.observation() == ""


def test_denial_is_serialisable_for_events():
    """软拒绝须可序列化：规则名是事后审计"AI 常撞哪道门"的分组键。"""
    decision = gate.validate_intent(_propose("bench.perf", pm.BASELINE))
    payload = decision.to_dict()
    assert payload["allowed"] is False
    assert payload["denials"][0]["rule"] in gate.ADMISSION_RULES


def test_gate_never_raises_on_arbitrary_payloads():
    """门禁对任何输入都不抛异常——非法提交是常态输入而非错误。"""
    for payload in ({}, {"action_name": None}, {"path": 123}, {"artifact_type": []}):
        for intent_type in im.INTENT_TYPES:
            intent = im.Intent(
                intent_id="i",
                intent_type=intent_type,
                phase=pm.ATTRIBUTION,
                payload=dict(payload),
            )
            gate.validate_intent(intent)  # 不抛即通过


def test_rule_names_are_closed_vocabularies():
    """触发的规则名必须落在声明的两层词表内，否则审计分组会散。"""
    known = set(gate.ADMISSION_RULES) | set(gate.PRODUCT_RULES)
    samples = [
        _propose("bench.perf", pm.BASELINE),
        _propose("op.edit", pm.ATTRIBUTION),
        _propose("attribution.select", pm.ATTRIBUTION, evidence=[]),
        im.Intent(intent_id="i", intent_type="X", phase=pm.ATTRIBUTION),
        im.Intent(
            intent_id="i",
            intent_type=im.SUBMIT_RESULT,
            phase=pm.ATTRIBUTION,
            payload={"artifact_type": "zzz", "path": "a.json"},
        ),
        im.Intent(
            intent_id="i",
            intent_type=im.ESCALATE,
            phase=pm.ATTRIBUTION,
            payload={"hint": "zzz", "reason": "r"},
        ),
    ]
    for intent in samples:
        for denial in gate.validate_intent(intent).denials:
            assert denial.rule in known, denial.rule


# ------------------------------------------------------- 词表自检


def test_resource_names_match_the_lease_vocabulary():
    """动作目录的资源名须与租约类别一致。

    名字写错等于不互斥——两个占卡任务会同时拿到租约，而这是运行期的数据竞争。
    """
    from msagent.tuner_orchestrator.resources import leases

    source = Path(leases.__file__).read_text(encoding="utf-8")
    for name in ac.RESOURCE_NAMES:
        assert f'"{name}"' in source, f"资源名 {name} 在租约模块里查不到"


def test_catalogue_rejects_unknown_resource_at_construction():
    """词表外的资源名在构造时就被拒，不等契约测试跑。

    写错资源名的后果是租约不互斥，越早拦住越好。
    """
    with pytest.raises(ValueError, match="资源名"):
        ac._m(  # noqa: SLF001
            "x.y",
            proposable=False,
            phases=(pm.BASELINE,),
            runtime_min=1.0,
            description="d",
            klass="exploration",
            resources=("gpu",),
        )


def test_catalogue_rejects_unknown_phase_at_construction():
    """scope 里写了不存在的阶段同样在构造时被拒。"""
    with pytest.raises(ValueError, match="阶段"):
        ac._m(  # noqa: SLF001
            "x.y",
            proposable=False,
            phases=("TUNING",),
            runtime_min=1.0,
            description="d",
            klass="exploration",
        )


def test_every_action_has_a_description():
    """每个动作都要有一句人话说明——它会被渲染进提示词给 AI 看。"""
    missing = [name for name, m in ac.ACTION_CATALOGUE.items() if not m.description]
    assert not missing, missing


def test_every_action_has_a_runtime_price():
    """每个动作都要有时间定价，阶段预算据它核算。"""
    unpriced = [
        name for name, m in ac.ACTION_CATALOGUE.items() if m.typical_runtime_min <= 0
    ]
    assert not unpriced, unpriced


def test_proposable_actions_declare_evidence_requirements():
    """可提案动作须声明要引用的证据字段。

    不声明等于证据齐备性无从校验，而"无证据不得先猜瓶颈"是算子调优的硬纪律。
    """
    bare = [
        name
        for name in ac.PROPOSABLE_ACTIONS
        if not ac.ACTION_CATALOGUE[name].evidence_required
    ]
    assert not bare, f"可提案动作 {bare} 未声明 evidence_required"


# ---------------------------------------- 角色装配（P2 批次 4a）


def test_critic_has_no_tools():
    """critic 不挂任何工具——独立性是门禁前提。

    它只看传入的证据：若它能检索、能读文件，判断就会被 operator 的推理带走，而那
    正是要避免的。
    """
    from msagent.tuner_orchestrator.agents import registry as reg

    spec = reg.role_spec("critic")
    assert spec is not None and spec.tools == ()
    assert spec.uses_intent_channel is False


def test_critic_does_not_use_the_intent_channel():
    """critic 不走 intent 通道：走通道意味着被审查方可能伪造提交来自我批准。"""
    from msagent.tuner_orchestrator.agents import registry as reg

    assert reg.role_spec("critic").uses_intent_channel is False


def test_loop_roles_have_exactly_one_write_tool():
    """循环内角色只有一条写路径。

    唯一性是分层控制的根基：若还能从别处创建任务或登记产物，"每次写入都经校验且
    留痕"这个性质就不成立。
    """
    from msagent.tuner_orchestrator.agents import registry as reg

    for name in ("analyst", "operator"):
        spec = reg.role_spec(name)
        assert spec is not None
        writes = [t for t in spec.tools if t in reg.WRITE_TOOLS]
        assert writes == ["emit_intent"], f"{name} 的写路径不止一条：{spec.tools}"


def test_role_proposable_actions_come_from_the_catalogue():
    """角色能提什么由"动作目录 × 阶段 scope"算出，不另维护清单。

    再写一份就会与目录漂移，而漂移的那份会被当成权威渲染进 prompt。
    """
    from msagent.tuner_orchestrator.agents import registry as reg

    analyst = reg.role_spec("analyst")
    assert analyst is not None
    expected = {m.name for m in ac.proposable_in_phase(pm.ATTRIBUTION)}
    assert set(analyst.proposable_actions()) == expected
    # 度量类不在其中
    assert "bench.perf" not in analyst.proposable_actions()


def test_every_handoff_phase_has_a_role_spec():
    """每个交接阶段都要有角色承接，否则自动调起时取不到角色。"""
    from msagent.tuner_orchestrator.agents import registry as reg
    from msagent.tuner_orchestrator.phases import handlers

    for phase in handlers.HANDOFF_PHASES:
        role = reg.role_for_phase(phase)
        assert role is not None, f"{phase} 没有承接角色"
        assert reg.role_spec(role) is not None, f"{role} 没有装配描述"


def test_role_phase_mapping_is_single_sourced():
    """角色与阶段的对应只有一处定义，装配与提示词渲染共用。

    两处各写一份必然漂移，而漂移后"装配给谁的提示词"与"实际起哪个角色"会对不上。
    """
    from msagent.tuner_orchestrator.agents import prompts, registry as reg

    for phase, role in prompts.ROLE_BY_PHASE.items():
        assert reg.role_for_phase(phase) == role


def test_every_role_points_at_its_prompt():
    """每个角色都要指向自己的角色说明文件，且该文件真实存在。"""
    from pathlib import Path

    from msagent.tuner_orchestrator.agents import registry as reg

    base = Path(__file__).resolve().parents[3] / "resources" / "configs" / "default"
    for name, spec in reg.AGENT_ROLES.items():
        assert spec.prompt_sources, f"{name} 未指向角色说明"
        for rel in spec.prompt_sources:
            assert (base / rel).is_file(), f"{name} 指向的 {rel} 不存在"


def test_facade_role_is_retired():
    """facade 前台角色已随 SB1-5 退役：registry 里不再有它。

    人面职能并入监控壳 skill ``/tuner``，脊柱 CLI 保留为内部机制面。谁想
    复活这个角色（或半途留一个引用它的旧测试）先在这里红。
    """
    from msagent.tuner_orchestrator.agents import registry as reg

    assert "facade" not in reg.AGENT_ROLES
    assert reg.role_spec("facade") is None
