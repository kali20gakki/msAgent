"""E′/G 双 schema 的契约测试骨架（v7 S1-6：空实现往返）。

零执行体在场时钉往返（与 test_domain_handoff.py 同纪律）：合法产物过校验
（且 JSON dumps→loads 往返后仍过——产物要跨进程交接）、非法产物被**点名**
拒绝（可操作的定位）。S3b（E′ 双写落地）与 S3c（G 步接线）都以本档为
验收基准——schema 先落的意义就是接线窗只填生产者与消费者，不改契约。

两份文件的分野照设计档 §5.2：E′＝域中立共享证据（脊柱持有，判读权不在
它）、G＝各域相位的判断面（attribution_plan，判断权在它）。四个面在
S1-6 任务行有原文：候选/判读理由/预计杠杆/依赖事实。
"""

from __future__ import annotations

import json

from msagent.tuner_orchestrator.state.schema import (
    HOTSPOTS_NEUTRAL_FIELDS,
    HOTSPOTS_NEUTRAL_MODE_VALUES,
    validate_attribution_plan,
    validate_hotspots_neutral,
)

PATH = "hotspots.json"


def _fields(errors) -> set[str]:
    """出：错误字段名集合（按字段点名断言用）。"""
    return {e.field for e in errors}


def _neutral_minimal() -> dict:
    """出：一份最小合法的域中立 hotspots（一条带证据引用的热点）。"""
    return {
        "stack_fingerprint": {
            "model": "Qwen3-30B-A3B",
            "torch_npu": "2.3.1",
            "vllm_ascend": "0.9.1",
        },
        "mode": "lightweight",
        "top_n": [
            {
                "name": "GroupedMatmul",
                "score_pct": 29.93,
                "evidence": ["baseline/op_statistic.json:top1.grouped_matmul"],
            }
        ],
        "notes": ["轻量归因档，未跑重剖析"],
    }


def _plan_minimal() -> dict:
    """出：一份最小合法的 attribution_plan（一个候选、理由/杠杆/事实齐备）。"""
    return {
        "stack_fingerprint": {
            "model": "Qwen3-30B-A3B",
            "torch_npu": "2.3.1",
            "vllm_ascend": "0.9.1",
        },
        "candidates": [{"op": "GroupedMatmul"}],
        "rationale": "Top-1 计算热点占比 29.93%，双批次归因互证，非通信瓶颈",
        "expected_leverage_pct": 8.0,
        "facts": [
            "hotspots.json:top_n[0].score_pct=29.93",
            "op_statistic 逐算子占比表非通信行",
        ],
    }


# ======================================================== E′ 域中立 hotspots


def test_a_minimal_neutral_hotspots_round_trips_the_contract():
    """空实现往返（S1 收口门原文）：最小合法产物过校验，且 JSON dumps→loads
    往返后仍过——共享证据面要喂多个域的消费者，序列化掉形态就是假合法。"""
    hotspots = _neutral_minimal()
    assert validate_hotspots_neutral(hotspots, path=PATH) == []
    again = json.loads(json.dumps(hotspots, ensure_ascii=False))
    assert validate_hotspots_neutral(again, path=PATH) == []


def test_the_neutral_top_level_vocabulary_is_closed():
    """顶层词表封闭（HOTSPOTS_NEUTRAL_FIELDS）：脊柱持有的共享证据面姿态
    要稳——消费方（各域 agent）才能放心依赖。私加顶层键＝私改契约。"""
    hotspots = _neutral_minimal()
    hotspots["candidates"] = []  # 老 hotspots 的候选语义——恰是要拒的形态
    errors = validate_hotspots_neutral(hotspots, path=PATH)
    assert "candidates" in _fields(errors)
    assert _fields(errors) == {"candidates"}


def test_the_declared_top_level_vocabulary_stays_pinned():
    """词表钉住：加顶层键＝契约变更须过 schema 评审——词表本身漂了，评审
    面就失锚。"""
    assert HOTSPOTS_NEUTRAL_FIELDS == ("stack_fingerprint", "mode", "top_n", "notes")
    assert HOTSPOTS_NEUTRAL_MODE_VALUES == ("lightweight", "full")


def test_the_two_modes_are_both_legal_from_day_one():
    """§5.2 两档 day-one 合法：lightweight（轻量归因）与 full（完整剖析）
    都是正路——档位进词表而非布尔，后续加档＝加词过评审。"""
    for mode in HOTSPOTS_NEUTRAL_MODE_VALUES:
        hotspots = _neutral_minimal()
        hotspots["mode"] = mode
        assert validate_hotspots_neutral(hotspots, path=PATH) == [], mode


def test_a_fingerprintless_hotspots_is_rejected():
    """stack_fingerprint 非空对象（指纹幂等门的数据面）：空对象＝没有指纹，
    「同指纹不重跑、栈变必重跑」无从判。缺失与空对象同拒。"""
    for bad in (None, {}, "abc"):
        hotspots = _neutral_minimal()
        hotspots["stack_fingerprint"] = bad
        errors = validate_hotspots_neutral(hotspots, path=PATH)
        assert "stack_fingerprint" in _fields(errors), bad


def test_the_mode_vocabulary_gates_the_two_tiers():
    """mode 两档词表门：档外值拒（词表是 schema 稳定保证的执行面）。"""
    hotspots = _neutral_minimal()
    hotspots["mode"] = "deep"
    errors = validate_hotspots_neutral(hotspots, path=PATH)
    assert "mode" in _fields(errors)


def test_zero_hits_are_a_legal_result_not_a_missing_face():
    """top_n 可为空列表：真没有热点是合法结果（与老文件靠 candidates 池
    表达不同姿态）。但 top_n 键本身必填——零命中也要显式给空列表。"""
    hotspots = _neutral_minimal()
    hotspots["top_n"] = []
    assert validate_hotspots_neutral(hotspots, path=PATH) == []

    missing = _neutral_minimal()
    del missing["top_n"]
    errors = validate_hotspots_neutral(missing, path=PATH)
    assert "top_n" in _fields(errors)


def test_every_hotspot_entry_needs_a_name_a_score_and_evidence():
    """条目三必填逐面点名：name（热点标识）/score_pct（占比数值）/
    evidence（证据引用非空——判读权在各域、证据面在脊柱，排序必须可溯）。"""
    for key in ("name", "score_pct", "evidence"):
        hotspots = _neutral_minimal()
        del hotspots["top_n"][0][key]
        errors = validate_hotspots_neutral(hotspots, path=PATH)
        assert f"top_n[0].{key}" in _fields(errors), key


def test_empty_evidence_is_not_evidence():
    """evidence 空列表/空串成员同拒：没有引用的排名是断言不是证据。"""
    hotspots = _neutral_minimal()
    hotspots["top_n"][0]["evidence"] = []
    assert "top_n[0].evidence" in _fields(
        validate_hotspots_neutral(hotspots, path=PATH)
    )

    hotspots = _neutral_minimal()
    hotspots["top_n"][0]["evidence"] = ["  "]
    assert "top_n[0].evidence" in _fields(
        validate_hotspots_neutral(hotspots, path=PATH)
    )


def test_entry_dsl_stays_in_the_shared_vocabulary():
    """条目可选 dsl 过既有 CANDIDATE_DSL_VALUES 词表（域中立但 dsl 语义
    跨域一致——词表分叉＝各域对同名键异判）。"""
    hotspots = _neutral_minimal()
    hotspots["top_n"][0]["dsl"] = "ascendc"
    assert validate_hotspots_neutral(hotspots, path=PATH) == []

    hotspots["top_n"][0]["dsl"] = "cuda"
    assert "top_n[0].dsl" in _fields(
        validate_hotspots_neutral(hotspots, path=PATH)
    )


def test_unknown_keys_inside_an_entry_are_tolerated():
    """条目内未知键容忍：各域自己的结构化细节（shape 面、通信面……）长在
    条目里，不掀翻共享证据的顶层——组内是生长面，顶层才是契约面。"""
    hotspots = _neutral_minimal()
    hotspots["top_n"][0]["shapes_topn"] = [{"m": 512, "n": 512}]
    hotspots["top_n"][0]["note"] = "通信面排除后升位"
    assert validate_hotspots_neutral(hotspots, path=PATH) == []


def test_notes_stay_a_string_list():
    """notes 可选；给了就得是字符串列表（注记纪律与老文件同形——条条可读
    可对账）。"""
    hotspots = _neutral_minimal()
    del hotspots["notes"]
    assert validate_hotspots_neutral(hotspots, path=PATH) == []

    hotspots["notes"] = "not-a-list"
    assert "notes" in _fields(validate_hotspots_neutral(hotspots, path=PATH))


def test_a_non_object_neutral_root_is_named_as_such():
    """根不是对象：按 <root> 点名（与其他 schema 校验器同一形态）。"""
    errors = validate_hotspots_neutral([1, 2, 3], path=PATH)
    assert _fields(errors) == {"<root>"}


# ====================================================== G attribution_plan


def test_a_minimal_plan_round_trips_the_contract():
    """空实现往返：四 face（候选/判读理由/预计杠杆/依赖事实）齐备的最小
    计划过校验，JSON 往返后仍过。"""
    plan = _plan_minimal()
    assert validate_attribution_plan(plan, path=PATH) == []
    again = json.loads(json.dumps(plan, ensure_ascii=False))
    assert validate_attribution_plan(again, path=PATH) == []


def test_an_empty_candidate_list_is_a_legal_verdict():
    """candidates 可为空列表：「无可落候选」是合法结论（判断权在本文件——
    计划可以说「没了」，理由栏承载为什么）。键本身必填、类型必须列表。"""
    plan = _plan_minimal()
    plan["candidates"] = []
    assert validate_attribution_plan(plan, path=PATH) == []

    missing = _plan_minimal()
    del missing["candidates"]
    assert "candidates" in _fields(validate_attribution_plan(missing, path=PATH))

    wrong_type = _plan_minimal()
    wrong_type["candidates"] = {"op": "GroupedMatmul"}
    assert "candidates" in _fields(validate_attribution_plan(wrong_type, path=PATH))


def test_every_plan_face_is_required_and_named():
    """四个 face 各答一个问题，缺哪个点名哪个：stack_fingerprint（从哪份
    证据派生）/candidates（要动什么）/rationale（为什么是它们）/
    expected_leverage_pct（预期分母）/facts（站在什么事实上）。"""
    for key in ("stack_fingerprint", "candidates", "rationale", "expected_leverage_pct", "facts"):
        plan = _plan_minimal()
        del plan[key]
        errors = validate_attribution_plan(plan, path=PATH)
        assert key in _fields(errors), key


def test_a_candidate_without_an_op_is_rejected():
    """候选条目必带非空 op（候选标识——算子/配置面）：没有标识的候选无法
    被选型、无法被判死、无法被对账。"""
    plan = _plan_minimal()
    del plan["candidates"][0]["op"]
    assert "candidates[0].op" in _fields(validate_attribution_plan(plan, path=PATH))

    plan = _plan_minimal()
    plan["candidates"][0]["op"] = "  "
    assert "candidates[0].op" in _fields(validate_attribution_plan(plan, path=PATH))

    # 多条候选逐条点名（不是一刀切）
    plan = _plan_minimal()
    plan["candidates"].append({"op": "Transpose"})
    plan["candidates"].append({})
    errors = validate_attribution_plan(plan, path=PATH)
    assert "candidates[2].op" in _fields(errors)
    assert "candidates[1].op" not in _fields(errors)


def test_rationale_and_facts_cannot_be_empty():
    """判断不给理由等于没判断（rationale 非空字符串）；计划站在零个事实
    上就是悬空判断（facts 非空字符串列表）。"""
    plan = _plan_minimal()
    plan["rationale"] = "  "
    assert "rationale" in _fields(validate_attribution_plan(plan, path=PATH))

    plan = _plan_minimal()
    plan["facts"] = []
    assert "facts" in _fields(validate_attribution_plan(plan, path=PATH))

    plan = _plan_minimal()
    plan["facts"] = ["ok", 3]
    assert "facts" in _fields(validate_attribution_plan(plan, path=PATH))


def test_expected_leverage_must_be_a_number():
    """预计杠杆是 DECIDE 侧的预期分母：非数值（含布尔——bool 是 int 子类
    的既有坑）拒。int 合法（0 是合法杠杆＝「预计无增益」也是判断）。"""
    for bad in ("8", True, None, [8.0]):
        plan = _plan_minimal()
        plan["expected_leverage_pct"] = bad
        assert "expected_leverage_pct" in _fields(
            validate_attribution_plan(plan, path=PATH)
        ), bad

    plan = _plan_minimal()
    plan["expected_leverage_pct"] = 0
    assert validate_attribution_plan(plan, path=PATH) == []


def test_the_plan_top_level_vocabulary_is_closed():
    """顶层词表封闭：判断面的字段集也是契约——五个 face 之外加键＝私改
    契约，须过 schema 评审。"""
    plan = _plan_minimal()
    plan["selected"] = "GroupedMatmul"  # 选型语义属 DECIDE 不属计划
    errors = validate_attribution_plan(plan, path=PATH)
    assert "selected" in _fields(errors)
    assert _fields(errors) == {"selected"}


def test_unknown_keys_inside_a_candidate_are_tolerated():
    """候选条目内未知键容忍：各域的计划细节（预计改动面/回滚预案……）长
    在条目里——条目是生长面，顶层才是契约面。"""
    plan = _plan_minimal()
    plan["candidates"][0]["expected_edit_face"] = "csrc"
    plan["candidates"][0]["rollback_note"] = "纯 .py 载体，回退即 checkout"
    assert validate_attribution_plan(plan, path=PATH) == []


def test_a_non_object_plan_root_is_named_as_such():
    """根不是对象：按 <root> 点名（与其他 schema 校验器同一形态）。"""
    errors = validate_attribution_plan("not-a-plan", path=PATH)
    assert _fields(errors) == {"<root>"}


def test_the_plan_fingerprint_matches_the_eprime_contract():
    """E′ 与 G 的指纹是同一个对账面：同一份指纹串过两份 schema 都合法、
    空指纹串过两份都被点名——「栈变了计划该重派生」在两侧同判。"""
    hotspots = _neutral_minimal()
    plan = _plan_minimal()
    plan["stack_fingerprint"] = hotspots["stack_fingerprint"]
    assert validate_hotspots_neutral(hotspots, path=PATH) == []
    assert validate_attribution_plan(plan, path=PATH) == []

    hotspots["stack_fingerprint"] = {}
    plan["stack_fingerprint"] = {}
    assert "stack_fingerprint" in _fields(
        validate_hotspots_neutral(hotspots, path=PATH)
    )
    assert "stack_fingerprint" in _fields(
        validate_attribution_plan(plan, path=PATH)
    )
