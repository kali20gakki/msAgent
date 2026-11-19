"""域链结构装载面的校验测试（``phases/domain_chain.py``）。

重点不是"随包那份 YAML 能装出当前值"（那是回归面，装载本身已经由全套件
间接验证），是**装载器真的会在数据自相矛盾时拒绝装载**——这正是把顺序与
边一起放进 YAML、而不是只留顺序现算边的理由：两份数据各写各的，必须有
一道门在装载期挡住 drift，不能等真跑到某条边才炸 IllegalTransition。
"""

from __future__ import annotations

import pytest

from tuner.phases import domain_chain as dc
from tuner.phases import model as pm


def test_packaged_file_loads_and_matches_todays_chain():
    """随包 domain_chain.yaml 装出的顺序与边，与收归域链前手写的字面量
    逐字节一致（纯重构钉：搬了存放位置，没有改变行为）。"""
    assert dc.DOMAIN_CHAIN_ORDER == ("kernel", "serving", "quant", "hyperparam")
    assert dc.DOMAIN_CHAIN_TRANSITIONS == {
        "kernel": frozenset({"kernel", "serving", "quant", "hyperparam"}),
        "serving": frozenset({"quant", "hyperparam", "kernel"}),
        "quant": frozenset({"hyperparam", "kernel"}),
        "hyperparam": frozenset({"kernel"}),
    }


def test_model_transitions_absorb_the_loaded_domain_chain():
    """model.py 的 TRANSITIONS 对域相位族的边，与本模块算出的边一致——
    证明 model.py 没有另起一份手写副本，是真的在吃这份装载结果。"""
    for slot, targets in dc.DOMAIN_CHAIN_TRANSITIONS.items():
        phase = pm.DOMAIN_PHASE_NAMES[slot]
        expected = {pm.DOMAIN_PHASE_NAMES[t] for t in targets} | {
            pm.CLOSE,
            pm.BLOCKED,
        }
        assert pm.TRANSITIONS[phase] == frozenset(expected)


def test_expected_transitions_requires_kernel_first():
    """forward-only 规则的锚点是 kernel 排第一位——不是"碰巧在列表头"。"""
    with pytest.raises(ValueError, match="首位必须是"):
        dc._expected_transitions(("serving", "kernel", "quant"))  # noqa: SLF001


def test_expected_transitions_is_forward_only_plus_kernel_return():
    """kernel 可达全部（含自环）；其余槠位只能到达排在自己之后者＋kernel。"""
    expected = dc._expected_transitions(("kernel", "a", "b", "c"))  # noqa: SLF001
    assert expected == {
        "kernel": frozenset({"kernel", "a", "b", "c"}),
        "a": frozenset({"b", "c", "kernel"}),
        "b": frozenset({"c", "kernel"}),
        "c": frozenset({"kernel"}),
    }


def test_reordering_without_updating_edges_is_rejected():
    """核心钉：chain_order 改了顺序、transitions 没跟着改——必须在装载期
    就拒绝，不是等运行期撞上某条缺失边才发现（批 2 时的真实事故形态）。"""
    raw = {
        # 把 quant 和 hyperparam 的位置换了，但 transitions 仍按旧顺序写
        "chain_order": ["kernel", "serving", "hyperparam", "quant"],
        "transitions": {
            "kernel": ["kernel", "serving", "quant", "hyperparam"],
            "serving": ["quant", "hyperparam", "kernel"],
            "quant": ["hyperparam", "kernel"],
            "hyperparam": ["kernel"],
        },
    }
    with pytest.raises(RuntimeError, match="forward-only 规则不"):
        dc._parse_and_validate(raw, source="<test>")  # noqa: SLF001


def test_transitions_referencing_unknown_slot_is_rejected():
    """transitions 里出现 chain_order 没声明过的槠位名——装载期拒绝，不猜。"""
    raw = {
        "chain_order": ["kernel", "serving"],
        "transitions": {
            "kernel": ["kernel", "serving"],
            "serving": ["kernel", "quant"],  # quant 不在 chain_order 里
        },
    }
    with pytest.raises(RuntimeError, match="未在 chain_order 声明"):
        dc._parse_and_validate(raw, source="<test>")  # noqa: SLF001


def test_transitions_key_set_must_match_chain_order_exactly():
    """transitions 缺一个槠位或多一个槠位——键集不一致，装载期拒绝。"""
    raw = {
        "chain_order": ["kernel", "serving", "quant"],
        "transitions": {
            "kernel": ["kernel", "serving", "quant"],
            "serving": ["quant", "kernel"],
            # 漏了 quant 这一键
        },
    }
    with pytest.raises(RuntimeError, match="键集与 chain_order 不一致"):
        dc._parse_and_validate(raw, source="<test>")  # noqa: SLF001


def test_duplicate_slot_in_chain_order_is_rejected():
    raw = {
        "chain_order": ["kernel", "serving", "serving"],
        "transitions": {
            "kernel": ["kernel", "serving"],
            "serving": ["kernel"],
        },
    }
    with pytest.raises(RuntimeError, match="含重复槧位"):
        dc._parse_and_validate(raw, source="<test>")  # noqa: SLF001


def test_non_mapping_document_is_rejected():
    with pytest.raises(RuntimeError, match="顶层须为映射"):
        dc._parse_and_validate(["not", "a", "mapping"], source="<test>")  # noqa: SLF001
