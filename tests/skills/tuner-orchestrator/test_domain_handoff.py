"""域槽位 handoff 委托契约的测试骨架（v7 S1-5：空实现往返）。

零执行体在场时钉往返：合法委托封套过校验（且 JSON 往返后仍过——封套要跨
进程交接，序列化掉形态就是假合法）、非法封套被**点名**拒绝（可操作的定位，
不是一句「不合法」）。S4a-7 接线窗的生产者与消费者都以此为验收基准——schema
先落的意义就是接线窗只填数据不改契约。

每条纪律在 §8 有明确来处（GEAK 同构），见各用例注记。
"""

from __future__ import annotations

import json

from msagent.tuner_orchestrator.domains import (
    DOMAIN_HANDOFF_GROUPS,
    DOMAIN_SLOT_NAMES,
    validate_domain_handoff,
)

PATH = "domains/handoff.json"


def _minimal() -> dict:
    """出：一份五组齐备的最小合法封套（每组只给该组纪律要求的最低面）。

    组内未知键不进最小面——「容忍未知键」由专门用例钉，别混进基线。
    """
    return {
        "identity": {
            "model_path": "/data1/models/Qwen3-30B-A3B",
            "framework": "vllm-ascend",
            "npu": {"device_type": "910B4", "host": "115"},
            "tp": 4,
            "cards": [0, 1, 2, 3],
        },
        "workload": {"synthetic": {"isl": 128, "osl": 32, "conc": 200}},
        "baseline_reference": {"launch_recipe": {"mode": "full_loop"}},
        "same_config_reference": {"verified": False},
        "measurement_protocol": {
            "bench": {"num_prompts": 200, "batch_size": 16},
            "metric_axis": "output_throughput",
            "noise_band_pct": 1.3,
            "golden": {"frames": 16},
        },
    }


def _fields(errors) -> set[str]:
    """出：错误字段名集合（按字段点名断言用）。"""
    return {e.field for e in errors}


def test_a_minimal_handoff_round_trips_the_contract():
    """空实现往返（S1 收口门原文）：五组齐备的最小封套过校验，且 JSON
    dumps→loads 往返后仍过——封要跨进程交接，序列化掉形态就是假合法。"""
    handoff = _minimal()
    assert validate_domain_handoff(handoff, path=PATH) == []
    again = json.loads(json.dumps(handoff, ensure_ascii=False))
    assert validate_domain_handoff(again, path=PATH) == []


def test_the_five_groups_are_the_whole_top_level_vocabulary():
    """顶层词表封闭：五组之外加组＝契约变更，须过 schema 评审才进得来——
    顶层组各答一个不可合并的问题面，私加组就是私答一个问题。"""
    handoff = _minimal()
    handoff["private_notes"] = {"x": 1}
    errors = validate_domain_handoff(handoff, path=PATH)
    assert "private_notes" in _fields(errors)
    # 只多这一条错——既有五组不受牵连
    assert _fields(errors) == {"private_notes"}


def test_unknown_keys_inside_a_group_are_tolerated():
    """组内未知键容忍：各组自行演进（加一个结构化细节）不掀翻整份封套——
    组内是新事物的正常生长面，顶层才是契约面。"""
    handoff = _minimal()
    handoff["identity"]["host_kernel"] = "6.6.0"
    handoff["measurement_protocol"]["judge"] = "median"
    assert validate_domain_handoff(handoff, path=PATH) == []


def test_every_group_is_required():
    """五组全必填：缺哪组就点名哪组——缺组即缺一整个问题面（答不出「在哪
    干」的委托比没有委托更危险：域会拿猜的身份动手）。"""
    for group in DOMAIN_HANDOFF_GROUPS:
        handoff = _minimal()
        del handoff[group]
        errors = validate_domain_handoff(handoff, path=PATH)
        assert group in _fields(errors), group


def test_a_non_object_root_is_named_as_such():
    """根不是对象：按 <root> 点名（与其他 schema 校验器同一形态）。"""
    errors = validate_domain_handoff([1, 2, 3], path=PATH)
    assert _fields(errors) == {"<root>"}


# ---------------------------------------------------------------- identity


def test_identity_is_fail_closed_on_each_named_field():
    """identity fail-closed（§8 纪律原文）：model_path/framework/npu/tp/cards
    一个都不能少、少一个点名一个——身份残缺不降级为警告。"""
    for key in ("model_path", "framework", "npu", "tp", "cards"):
        handoff = _minimal()
        del handoff["identity"][key]
        errors = validate_domain_handoff(handoff, path=PATH)
        assert f"identity.{key}" in _fields(errors), key
    # 空字符串＝没说；空卡列表＝不知道在哪干；tp=0＝无效并行度——同拒
    handoff = _minimal()
    handoff["identity"]["model_path"] = "  "
    handoff["identity"]["npu"] = {}
    handoff["identity"]["tp"] = 0
    handoff["identity"]["cards"] = []
    errors = validate_domain_handoff(handoff, path=PATH)
    for key in ("model_path", "npu", "tp", "cards"):
        assert f"identity.{key}" in _fields(errors), key


# ---------------------------------------------------------------- workload


def test_workload_requires_exactly_one_source():
    """单一 workload 源（§8 纪律原文）：双源并存＝口径不明、无源＝没有负载
    说话——两个方向都拒。"""
    both = _minimal()
    both["workload"]["trace"] = {"workload_spec": "sharegpt-20261101"}
    errors = validate_domain_handoff(both, path=PATH)
    assert any(e.field == "workload" for e in errors)

    neither = _minimal()
    neither["workload"] = {}
    errors = validate_domain_handoff(neither, path=PATH)
    assert any(e.field == "workload" for e in errors)

    # 换 trace 单源：同样合法（合成不是唯一正路，回放也是 workload 源）
    trace_only = _minimal()
    trace_only["workload"] = {"trace": {"workload_spec": "sharegpt-20261101"}}
    assert validate_domain_handoff(trace_only, path=PATH) == []


def test_synthetic_needs_all_three_axes():
    """合成面三轴全必填（isl/osl/conc）：缺一轴＝负载形态不明。"""
    handoff = _minimal()
    del handoff["workload"]["synthetic"]["conc"]
    errors = validate_domain_handoff(handoff, path=PATH)
    assert "workload.synthetic.conc" in _fields(errors)


def test_a_trace_source_needs_a_spec_identifier():
    """回放面必须给 workload_spec 标识：没有标识的「回放」回放不了任何东西。"""
    handoff = _minimal()
    handoff["workload"] = {"trace": {"workload_spec": "  "}}
    errors = validate_domain_handoff(handoff, path=PATH)
    assert "workload.trace.workload_spec" in _fields(errors)


# -------------------------------------------------------- baseline_reference


def test_an_empty_baseline_reference_refuses_to_reclimb():
    """起步面缺席即拒（「调起者已做过的绝不重做」的前半）：flags/env/
    launch_recipe 一个都不给＝把调起者的配置搜索扔给域重做一遍。"""
    handoff = _minimal()
    handoff["baseline_reference"] = {}
    errors = validate_domain_handoff(handoff, path=PATH)
    assert any(
        e.field == "baseline_reference" and "重爬" in e.message for e in errors
    )


def test_baseline_reference_accepts_any_one_of_the_three_faces():
    """三个起步面任给一即合法（从调起者最优起步——最优的那面是哪面由调起者
    说了算，schema 不偏科）。"""
    for key in ("flags", "env", "launch_recipe"):
        handoff = _minimal()
        handoff["baseline_reference"] = {key: {"anything": 1}}
        assert validate_domain_handoff(handoff, path=PATH) == [], key


# ---------------------------------------------------- same_config_reference


def test_an_unverified_reference_must_be_zeroed_on_the_input_side():
    """未验证→输入侧清零（§8 纪律原文，防幻影基线增益）：verified=false 而
    reference 在场＝把未验证的参考当基线增益用——拒，验完再交接。"""
    handoff = _minimal()
    handoff["same_config_reference"] = {
        "verified": False,
        "reference": {"flags": {"x": 1}},
    }
    errors = validate_domain_handoff(handoff, path=PATH)
    assert any(
        e.field == "same_config_reference.reference" and "清零" in e.message
        for e in errors
    )


def test_a_verified_claim_needs_a_reference_behind_it():
    """宣称已验证就要给出可依的参考：verified=true 而无 reference＝空话。"""
    handoff = _minimal()
    handoff["same_config_reference"] = {"verified": True}
    errors = validate_domain_handoff(handoff, path=PATH)
    assert any(
        e.field == "same_config_reference.reference" and "可依" in e.message
        for e in errors
    )


def test_verified_must_be_an_explicit_bool():
    """verified 必填显式布尔：缺失不得默认为已验证（默认「正常」正是
    ``_check_bool`` 家族拦过的坑——缺省布尔不说真话）。"""
    handoff = _minimal()
    del handoff["same_config_reference"]["verified"]
    errors = validate_domain_handoff(handoff, path=PATH)
    assert "same_config_reference.verified" in _fields(errors)

    handoff = _minimal()
    handoff["same_config_reference"]["verified"] = "yes"
    errors = validate_domain_handoff(handoff, path=PATH)
    assert "same_config_reference.verified" in _fields(errors)


# ------------------------------------------------------ measurement_protocol


def test_the_protocol_group_pins_all_four_faces():
    """度量主权留脊柱（§8 纪律原文：一个 run 一套协议）：bench/metric_axis/
    noise_band_pct/golden 四面必填——封套带的是脊柱冻结的口径快照，域只读
    不得另立（另立的口径在验收侧分母对不上，增益即幻影）。"""
    for key in ("bench", "metric_axis", "noise_band_pct", "golden"):
        handoff = _minimal()
        del handoff["measurement_protocol"][key]
        errors = validate_domain_handoff(handoff, path=PATH)
        assert f"measurement_protocol.{key}" in _fields(errors), key


def test_noise_band_must_be_a_non_negative_number():
    """噪声带是判「带内带外」的分母：非数值或负值都是不判。"""
    for bad in ("1.3", -0.5, True, None):
        handoff = _minimal()
        handoff["measurement_protocol"]["noise_band_pct"] = bad
        errors = validate_domain_handoff(handoff, path=PATH)
        assert "measurement_protocol.noise_band_pct" in _fields(errors), bad


# ------------------------------------------------------------------ 槽位


def test_the_slot_vocabulary_stays_declared():
    """槽位词表声明先于使用（S4a-7 接线窗键控位）：FRAMEWORK/SERVING/QUANT
    三名在场——词表不在场，接线窗就得现造名字，接口即漂移。"""
    assert DOMAIN_SLOT_NAMES == ("framework", "serving", "quant")
