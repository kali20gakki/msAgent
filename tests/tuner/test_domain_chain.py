"""域链结构装载面的校验测试（``phases/domain_chain.py``）。

重点不是"随包那份 YAML 能装出当前值"（那是回归面，装载本身已经由全套件
间接验证），是**装载器真的会在数据自相矛盾时拒绝装载**——这正是把顺序与
边一起放进 YAML、而不是只留顺序现算边的理由：两份数据各写各的，必须有
一道门在装载期挡住 drift，不能等真跑到某条边才炸 IllegalTransition。
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tuner.phases import domain_chain as dc
from tuner.phases import model as pm


def test_packaged_file_loads_and_matches_todays_chain():
    assert dc.DOMAIN_CHAIN_ORDER == ("quant", "kernel", "hyperparam")
    assert dc.DOMAIN_CHAIN_TRANSITIONS == dc._expected_transitions(dc.DOMAIN_CHAIN_ORDER)


def test_model_transitions_absorb_the_loaded_domain_chain():
    for slot, targets in dc.DOMAIN_CHAIN_TRANSITIONS.items():
        phase = pm.domain_phase_name(slot)
        expected = {pm.domain_phase_name(target) for target in targets}
        assert pm.TRANSITIONS[phase] == expected | {pm.FINAL_BENCH, pm.CLOSE, pm.BLOCKED}


def test_entry_phase_and_skips_follow_the_loaded_chain():
    assert pm.DOMAIN_CHAIN_ENTRY_PHASE == pm.domain_phase_name(dc.DOMAIN_CHAIN_ORDER[0])
    domains = set(pm.DOMAIN_TRANSITIONS)
    assert pm.TRANSITIONS[pm.BASELINE] == domains | {pm.BASELINE, pm.FINAL_BENCH, pm.CLOSE, pm.BLOCKED}
    assert pm.TRANSITIONS[pm.PROFILE] == domains | {pm.CLOSE, pm.BLOCKED}


def test_expected_transitions_anchors_on_first_position():
    """链首是位置性的（chain_order[0]），不预设哪个槽位任链首——kernel
    排中段同样合法。"""
    expected = dc._expected_transitions(("serving", "kernel", "quant"))  # noqa: SLF001
    assert expected == {
        "serving": frozenset({"serving", "kernel", "quant"}),
        "kernel": frozenset({"quant", "serving"}),
        "quant": frozenset({"serving"}),
    }


def test_expected_transitions_is_forward_only_plus_head_return():
    """链首可达全部（含自环）；其余槽位只能到达排在自己之后者＋链首。"""
    expected = dc._expected_transitions(("kernel", "a", "b", "c"))  # noqa: SLF001
    assert expected == {
        "kernel": frozenset({"kernel", "a", "b", "c"}),
        "a": frozenset({"b", "c", "kernel"}),
        "b": frozenset({"c", "kernel"}),
        "c": frozenset({"kernel"}),
    }
    # 链首换成非 kernel 槽位：自环与回边跟位置走，不跟名字走
    expected = dc._expected_transitions(("b", "a", "kernel"))  # noqa: SLF001
    assert expected == {
        "b": frozenset({"b", "a", "kernel"}),
        "a": frozenset({"kernel", "b"}),
        "kernel": frozenset({"b"}),
    }


def test_omitting_a_slot_shrinks_the_chain():
    """缺省槽位＝本部署不跑它：校验器放行，链与边表同步收窄（模型侧的
    相位词表仍是全集——缺省只收窄链成员，不删词汇）。"""
    raw = {
        "chain_order": ["kernel", "serving"],
        "transitions": {
            "kernel": ["kernel", "serving"],
            "serving": ["kernel"],
        },
    }
    order, transitions = dc.parse_structure(raw, source="<test>")
    assert order == ("kernel", "serving")
    assert transitions["kernel"] == frozenset({"kernel", "serving"})
    assert transitions["serving"] == frozenset({"kernel"})


def test_empty_chain_order_is_rejected():
    """空链＝无域相位，装载期拒绝（链首是 PRELUDE 出口的直指目标）。"""
    raw = {"chain_order": [], "transitions": {}}
    with pytest.raises(RuntimeError, match="非空"):
        dc.parse_structure(raw, source="<test>")


def test_reordering_without_updating_edges_is_rejected():
    """核心钉：chain_order 改了顺序、transitions 没跟着改——必须在装载期
    就拒绝，不是等运行期撞上某条缺失边才发现。"""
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
        dc.parse_structure(raw, source="<test>")


def test_transitions_referencing_unknown_slot_is_rejected():
    """transitions 里出现 chain_order 没声明过的槽位名——装载期拒绝，不猜。"""
    raw = {
        "chain_order": ["kernel", "serving"],
        "transitions": {
            "kernel": ["kernel", "serving"],
            "serving": ["kernel", "quant"],  # quant 不在 chain_order 里
        },
    }
    with pytest.raises(RuntimeError, match="未在 chain_order 声明"):
        dc.parse_structure(raw, source="<test>")


def test_transitions_key_set_must_match_chain_order_exactly():
    """transitions 缺一个槽位或多一个槽位——键集不一致，装载期拒绝。"""
    raw = {
        "chain_order": ["kernel", "serving", "quant"],
        "transitions": {
            "kernel": ["kernel", "serving", "quant"],
            "serving": ["quant", "kernel"],
            # 漏了 quant 这一键
        },
    }
    with pytest.raises(RuntimeError, match="键集与 chain_order 不一致"):
        dc.parse_structure(raw, source="<test>")


def test_duplicate_slot_in_chain_order_is_rejected():
    raw = {
        "chain_order": ["kernel", "serving", "serving"],
        "transitions": {
            "kernel": ["kernel", "serving"],
            "serving": ["kernel"],
        },
    }
    with pytest.raises(RuntimeError, match="含重复槽位"):
        dc.parse_structure(raw, source="<test>")


def test_non_mapping_document_is_rejected():
    with pytest.raises(RuntimeError, match="顶层须为映射"):
        dc.parse_structure(["not", "a", "mapping"], source="<test>")  # noqa: SLF001


def test_structure_fingerprint_tracks_the_graph_not_the_bytes():
    """指纹认结构不认字节：同一张图的另一种表述（set/frozenset 之别、插入
    序不同）指纹不变；顺序、成员、边任一改动必变——这是续跑比对门
    （coordinator._require_matching_domain_chain）的判据面，判的是"图变没
    变"，不是"文件动没动"（改注释/排版不拦）。"""
    order = ("kernel", "serving", "quant")
    edges_a = {
        "kernel": frozenset({"kernel", "serving", "quant"}),
        "serving": frozenset({"quant", "kernel"}),
        "quant": frozenset({"kernel"}),
    }
    edges_b = {  # 同一张图的另一种表述：目标集排序/插入序/容器类型全不同
        "quant": {"kernel"},
        "serving": {"kernel", "quant"},
        "kernel": {"quant", "serving", "kernel"},
    }
    assert dc.structure_fingerprint(order, edges_a) == dc.structure_fingerprint(
        order, edges_b
    )

    # 评审案本体：中断后改 agent 顺序——同成员不同序，指纹必变
    assert (
        dc.structure_fingerprint(("serving", "kernel", "quant"), edges_a)
        != dc.structure_fingerprint(order, edges_a)
    )
    # 成员一改必变（缺省槽位）
    assert (
        dc.structure_fingerprint(
            ("kernel", "serving"),
            {"kernel": frozenset({"kernel", "serving"}), "serving": frozenset({"kernel"})},
        )
        != dc.structure_fingerprint(order, edges_a)
    )
    # 边一改必变（装载期校验下边由序唯一决定，这里防御性钉住指纹面本身）
    assert (
        dc.structure_fingerprint(
            order,
            {
                "kernel": frozenset({"kernel", "serving", "quant"}),
                "serving": frozenset({"quant", "kernel"}),
                "quant": frozenset({"kernel", "serving"}),
            },
        )
        != dc.structure_fingerprint(order, edges_a)
    )


def test_current_fingerprint_reads_the_loaded_chain(monkeypatch):
    """current_fingerprint 单源读模块装载结果：monkeypatch 全局即等价于
    起新进程装载了一份改过的 yaml（协调器续跑门消费的"当前"侧正是它）。"""
    before = dc.current_fingerprint()

    monkeypatch.setattr(dc, "DOMAIN_CHAIN_ORDER", ("serving", "kernel"))
    monkeypatch.setattr(
        dc,
        "DOMAIN_CHAIN_TRANSITIONS",
        {
            "serving": frozenset({"serving", "kernel"}),
            "kernel": frozenset({"serving"}),
        },
    )
    assert dc.current_fingerprint() != before


def test_unknown_slot_name_is_rejected_at_translation(monkeypatch):
    """槽位名合法性校验：chain_order/edges 里的名字必须是 Python 相位词表
    （DOMAIN_PHASE_NAMES）的成员——词表外名字（拼错、未接入的新域类型）在
    装载后的翻译步就报错，不进 TRANSITIONS。链首同理。"""
    monkeypatch.setattr(
        dc, "DOMAIN_CHAIN_TRANSITIONS", {"typo": frozenset({"kernel"})}
    )
    with pytest.raises(RuntimeError, match="相位词表外"):
        pm._domain_transitions_from_chain()


def _exercise_deployment(run: Path, slots: list[str], skip: list[str]) -> None:
    from tuner.budget import ensure_plan
    from tuner.coordinator import Coordinator
    from tuner.domains.registry import builtin_registry
    from tuner.phases.domain_machine import control_decision

    coordinator = Coordinator(run, run.name, params={"skip_domains": skip})
    try:
        on_disk = json.loads((run / "state/domain_chain.json").read_text(encoding="utf-8"))
        assert on_disk["chain_order"] == slots
        chain = [slot for slot in slots if slot not in skip]
        registry, _ = coordinator._domain_registry()
        assert list(registry.slots_in_order()) == chain
        phase = coordinator.machine
        phase.state.phase = pm.BASELINE
        next_phase = coordinator._domain_routing_keys()["domain_next_phase"]
        expected = [pm.domain_phase_name(s) for s in chain]
        assert next_phase == (expected[0] if expected else None)
        phase.advance(pm.Decision(target=next_phase or pm.CLOSE, reason=pm.ExitReason.BASELINE_READY))
        for index, slot in enumerate(chain):
            assert phase.phase == expected[index]
            if slot == "kernel":
                coordinator._ensure_domain_state(phase.round_no, phase.phase)
                inputs = coordinator._freeze(phase.phase, phase.round_no)
                assert inputs["kernel_previous_phase"] == (expected[index - 1] if index else pm.BASELINE)
            decision = control_decision({
                "next_domain_phase": coordinator._domain_next_phase(registry, slot),
                "entry_domain_phase": coordinator._entry_domain_phase(registry),
                "round_outcome": "delivered", "budget_caps_active": True,
            })
            phase.advance(decision)
        assert phase.phase == (pm.FINAL_BENCH if chain else pm.CLOSE)
        if chain:
            phase.advance(pm.Decision(target=pm.CLOSE, reason=pm.ExitReason.FINAL_BENCH_READY))
        assert [row["to"] for row in phase.state.history if pm.is_domain_phase(row["to"])] == expected

        if chain:
            # A skipped deployment head shifts the cycle return to the run's first role.
            phase.state.phase = expected[-1]
            phase.advance(pm.Decision(target=expected[0], reason=pm.ExitReason.RELOOP_SELF,
                                      predicate_inputs={"entry_domain_phase": expected[0]}))
            assert coordinator._domain_visited_slots() == {chain[0]}
        omitted = set(pm.DOMAIN_PHASE_NAMES).difference(slots)
        assert not any(pm.is_legal_transition(pm.BLOCKED, pm.domain_phase_name(s)) for s in omitted)

        # One equal-weight business round goes to the deployed head on a tie.
        init_registry = builtin_registry()
        plan = ensure_plan(
            run.parent / (run.name + "-budget"),
            {"total_rounds": 1, "weights": {s: 1 for s in slots}},
            None, init_registry,
        )
        assert list(plan["allocations"]) == slots
        assert plan["allocations"][slots[0]]["assigned_rounds"] == 1
    finally:
        coordinator.close()


def test_deployment_order_across_processes_and_resume(tmp_path):
    """Read the installed YAML afresh on each interpreter start, as in a real restart."""
    src = Path(__file__).resolve().parents[2] / "src"
    install = tmp_path / "src"
    shutil.copytree(src / "tuner", install / "tuner", ignore=shutil.ignore_patterns("__pycache__"))
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(install), str(src), env.get("PYTHONPATH", "")])
    test_script = str(Path(__file__).resolve())
    check = (
        "from pathlib import Path; import runpy,sys,json; "
        "runpy.run_path(sys.argv[1])['_exercise_deployment']("
        "Path(sys.argv[2]),json.loads(sys.argv[3]),json.loads(sys.argv[4]))"
    )
    resume = (
        "from pathlib import Path; import sys; from tuner.coordinator import Coordinator; "
        "run=Path(sys.argv[1]); Coordinator(run,run.name).close()"
    )

    def launch(command, *args):
        return subprocess.run([sys.executable, "-c", command, *map(str, args)], cwd=tmp_path,
                              env=env, capture_output=True, text=True, encoding="utf-8")

    first_run = tmp_path / "run-0"
    for index, slots in enumerate((
        ["quant", "kernel", "hyperparam"], ["kernel", "quant", "hyperparam"],
        ["quant", "hyperparam", "kernel"], ["quant"],
    )):
        # JSON is valid YAML; the implementation reads this package-local file.
        path = install / "tuner/phases/domain_chain.yaml"
        edges = {s: sorted(v) for s, v in dc._expected_transitions(tuple(slots)).items()}
        path.write_text(json.dumps({"chain_order": slots, "transitions": edges}), encoding="utf-8")
        run = tmp_path / f"run-{index}"
        for name, skips in (("", []), ("-skip-head", slots[:1]), ("-skip-all", slots)):
            result = launch(check, test_script, run.with_name(run.name + name), json.dumps(slots), json.dumps(skips))
            assert result.returncode == 0, result.stderr
        stamp = first_run / "state/domain_chain.json"
        before = stamp.read_bytes()
        result = launch(resume, first_run)
        if index:
            assert result.returncode != 0
            assert "起跑时的域链与当前部署不一致" in result.stderr
        else:
            assert result.returncode == 0, result.stderr
        assert stamp.read_bytes() == before


def test_domain_chain_snapshot_legacy_and_corruption(tmp_path):
    from tuner.coordinator import Coordinator
    from tuner.state.store import StateStore

    store = StateStore(tmp_path, "legacy")
    store.create_run(model="example")
    store.close()
    snapshot = tmp_path / "state/domain_chain.json"
    assert not snapshot.exists()
    Coordinator(tmp_path, "legacy").close()
    saved = json.loads(snapshot.read_text(encoding="utf-8"))
    assert saved["fingerprint"] == dc.current_fingerprint()
    saved["chain_order"].reverse()
    snapshot.write_text(json.dumps(saved), encoding="utf-8")
    with pytest.raises(ValueError, match="读不出或不合法"):
        Coordinator(tmp_path, "legacy")
