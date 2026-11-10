"""伪件全弧冒烟（v7 S0-3，开发计划 §4.1 收口门 ③）。

与既有单点测试的分工：既有用例各守一条边（⑥e 收口、结转、RB 门……），本文件
把**多条边接成整弧**——用同一个协调器、同一条事件流连续 tick 推过多轮，守
「弧接得上」这件事本身。重构（S2/S4）重排阶段轴时，单边用例可以逐条照着新轴
改，**弧断了只有这里红**——这正是安全网要的信号。

三条弧（真机各有过一次的实弧形态）：

1. **⑥e 判弃→换候选→新轮调优**：op 机 CANDIDATE_EDIT 真实走 REJECT（两级
   判定都自落事件）→ 相位收口 → ATTRIBUTION round-2 结转 → 分析师选次候选
   → OPERATOR_TUNING round-2（27B round-1 GroupedMatmul 判弃弧的伪件版）。
2. **AT-4 准入禁令防僵尸复活**：判弃过的算子被重选 → 相位自环 next_candidate
   换候选、不进 OT（27B 复选弧「新 run 可复选、run 内不可复活」的机器面）。
3. **rollback_then_stop 收口**：verdict 判 rollback → ROLLBACK 复验过 →
   DECIDE 路由 → CLOSE 落 stop_reason（27B run A 终局的伪件版）。

夹具全部沿用 ``test_coordinator`` 的既有形态（``_write_hotspots`` /
``_write_tuning_result`` / make_coordinator）——**不在冒烟里发明第二种夹具
形态**：夹具漂移是 characterization 最常见的自欺源（此前两次缺陷都源于夹具
与真实形态不符）。
"""

from __future__ import annotations

import json
from pathlib import Path

from msagent.tuner_orchestrator.phases import model as pm
from msagent.tuner_orchestrator.phases import op_machine as om

from test_coordinator import _write_hotspots, _write_tuning_result, make_coordinator

# 判弃收口必需的「机制清单已收口」形态（mechanism_closure 的取数口：剩余
# 清空＋证伪带证据；裸字符串＝证据没带、不算收口——test_op_machine 同款）
CLOSED_PLAN = {
    "remaining_mechanisms": [],
    "exhausted_mechanisms": [
        {"mechanism": "双缓冲", "evidence": "实测 -2.1%"},
        {"mechanism": "算子内重排", "evidence": "实测 -0.9%"},
    ],
}


def _json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _register_tuning_result(coordinator, round_no: int = 1) -> None:
    """合规交卷的登记面（serial 6 形态）：⑥e 收口的 _concluded 含登记维度，
    直写未登记＝仍在迭代不收口。"""
    coordinator.store.append_event(
        "intent_product_submitted",
        {
            "intent_id": f"i-r{round_no:03d}-0001",
            "artifact_type": "tuning_result",
            "path": f"round-{round_no}/tuning/tuning_result.json",
            "summary": "负收益如实申报（declared_negative=true）",
        },
        phase=pm.OPERATOR_TUNING,
        round_no=round_no,
    )


def _seed_declared_negative_session(coordinator, *, op_state: str) -> None:
    """OT 相位、round-1 的⑥e 交卷盘面（op 状态可指定：CANDIDATE_EDIT＝让 op
    机真实走迁移；REJECT＝预置终态、只测相位面——既有用例的形态）。

    scope.json 与 plan.json 成对落盘（口径豁免面：有提案口径而无 scope ＝
    判过期、拨回 OP_BASELINE——_reset_on_caliber_change。两边口径键都不
    声明＝None 对 None，不算换）。"""
    coordinator.machine.state.phase = pm.OPERATOR_TUNING
    _write_hotspots(coordinator.run_dir)
    _write_tuning_result(
        coordinator.run_dir, declared_negative=True, op_speedup_pct=-0.034
    )
    _json(
        coordinator.run_dir / "state" / "op-r1.json",
        {"op_state": op_state, "edit_round": 1, "profile_retries": 0},
    )
    _json(
        coordinator.run_dir
        / "round-1"
        / "tuning"
        / "demo_op"
        / "plan.json",
        CLOSED_PLAN,
    )
    _json(
        coordinator.run_dir
        / "round-1"
        / "tuning"
        / "demo_op"
        / "scope.json",
        {"caliber": "seed-scope"},
    )
    # 基线读数锚点（_reset_on_baseline_loss 的取数口：baseline/baseline_*_*.json
    # 非空——口径在而读数丢＝判崩溃残留拨回重测）
    _json(
        coordinator.run_dir
        / "round-1"
        / "tuning"
        / "demo_op"
        / "baseline"
        / "baseline_default_20260101T000000.json",
        {"kernel_avg_us": 91.826},
    )
    _register_tuning_result(coordinator)


def _select_next_candidate(coordinator, round_no: int = 2) -> None:
    """把结转后的候选池改成「次候选已定位完 selected」——分析师交卷后的盘面
    （selected 的 schema 面与 _write_hotspots 缺省 selected 同形）。

    走 ``coordinator.artifacts.write_json``（写＋登记原子面，结转/分析师通道
    同款）：结转把 round-N hotspots 登记进产物账后，裸改文件会撞 #31 防篡改
    门（BLOCKED_ROUND_ARTIFACT）——重交必须同路登记。"""
    coordinator.artifacts.write_json(
        f"round-{round_no}/hotspots.json",
        {
            "round": round_no,
            "non_operator": False,
            "candidates": [
                {
                    "op": "demo_op",
                    "source": "vllm-ascend",
                    "status": "exhausted",
                    "score_pct": 13.3,
                    "source_path": "/src/demo.py",
                    "shapes_topn": [["8,157", "int64"]],
                    "rejected_in_round": 1,
                    "reject_reason": "reject_declared_negative",
                },
                {
                    "op": "other_op",
                    "source": "vllm-ascend",
                    "dsl": "triton",
                    "status": "selected",
                    "score_pct": 9.1,
                    "source_path": "/src/other.py",
                    "shapes_topn": [["4,64", "int32"]],
                },
            ],
        },
        type_="hotspots",
        round_no=round_no,
    )


def _drive(coordinator, want_phase: str, *, max_ticks: int = 8) -> list[str]:
    """连续 tick 直到到相（或 tick 上限——上限耗尽交给调用方断言炸出来，
    驱动器不吞进度）。出：走过的相位序列（含起点）。"""
    visited = [coordinator.machine.phase]
    for _ in range(max_ticks):
        if coordinator.machine.phase in (want_phase, pm.CLOSE, pm.BLOCKED):
            break
        coordinator.tick()
        if coordinator.machine.phase != visited[-1]:
            visited.append(coordinator.machine.phase)
    return visited


# ---------------------------------------------------------------- 弧 1


def test_arc_declared_negative_reject_switches_candidate_and_round(tmp_path):
    """⑥e 全弧：op 机真实判弃（CANDIDATE_EDIT→REJECT，两级事件自落）→ 相位
    收口换轮 → 次候选 selected → 新轮 OT 起步（op 机回 OP_BASELINE）。"""
    coordinator = make_coordinator(tmp_path)
    try:
        _seed_declared_negative_session(coordinator, op_state=om.CANDIDATE_EDIT)
        # —— 弧第一段：OT 内 op 机判弃 → 相位收口 → ATTRIBUTION round-2
        visited = _drive(coordinator, pm.ATTRIBUTION)
        assert coordinator.machine.phase == pm.ATTRIBUTION, visited
        assert coordinator.machine.round_no == 2

        events = coordinator.store.events()
        op_decisions = [e for e in events if e["type"] == "op_decision"]
        assert any(
            e["payload"]["reason"] == om.OpReason.REJECT_DECLARED_NEGATIVE
            for e in op_decisions
        ), "op 级判弃事件应自落（两级判定各记各的账）"
        phase_decisions = [e for e in events if e["type"] == "phase_decision"]
        assert any(
            e["payload"]["reason"] == pm.ExitReason.REJECT_DECLARED_NEGATIVE
            for e in phase_decisions
        ), "相位级收口事件应自落"

        # 结转账本：demo_op 落档 exhausted、次候选还在池里
        carried = json.loads(
            (coordinator.run_dir / "round-2" / "hotspots.json").read_text("utf-8")
        )
        [rejected] = [c for c in carried["candidates"] if c["op"] == "demo_op"]
        assert rejected["status"] == "exhausted"
        assert rejected["reject_reason"] == "reject_declared_negative"
        assert rejected["rejected_in_round"] == 1
        # 拒证档案（AT-4 禁令的唯一读数口）
        archive = json.loads(
            (coordinator.run_dir / "state" / "rejected_ops.json").read_text(
                "utf-8"
            )
        )
        assert "demo_op" in archive

        # —— 弧第二段：分析师选次候选 → AT 门全过 → 新轮 OT
        _select_next_candidate(coordinator, round_no=2)
        visited = _drive(coordinator, pm.OPERATOR_TUNING)
        assert coordinator.machine.phase == pm.OPERATOR_TUNING, visited
        # 换候选即换轮：OT→AT 才增轮，AT→OT 不增——round-2 保持
        assert coordinator.machine.round_no == 2
        # 新候选起步＝op 机回 OP_BASELINE（op-rN.json 首次推进才落盘，冻结面读）
        fresh_inputs = coordinator._freeze(  # noqa: SLF001
            pm.OPERATOR_TUNING, 2
        )
        assert fresh_inputs.get("op_state") == om.OP_BASELINE
        # 弧全程的历史账：收口、候选选中各一条，轮号衔接无缝
        reasons = [
            entry["reason"] for entry in coordinator.machine.state.history
        ]
        assert pm.ExitReason.REJECT_DECLARED_NEGATIVE in reasons
        assert pm.ExitReason.CANDIDATE_SELECTED in reasons
    finally:
        coordinator.close()


# ---------------------------------------------------------------- 弧 2


def test_arc_readmission_ban_keeps_rejected_candidate_out(tmp_path):
    """AT-4 禁令弧：判弃过的算子被重选为 selected → 相位自环 next_candidate
    换候选重新归因，**不进 OT**——run 内不可复活的机器面（判死档案 run 级）。
    豁免面（env_or_build/below_threshold 可复活）不在此弧，由既有单点用例守。"""
    coordinator = make_coordinator(tmp_path)
    try:
        _seed_declared_negative_session(coordinator, op_state=om.REJECT)
        _drive(coordinator, pm.ATTRIBUTION)
        assert coordinator.machine.phase == pm.ATTRIBUTION
        assert coordinator.machine.round_no == 2

        # 分析师把刚判弃的 demo_op 又选了回去（僵尸复活企图）——同走登记面
        # （改写已登记产物须带新登记，否则先撞防篡改门、测不到禁令）
        coordinator.artifacts.write_json(
            "round-2/hotspots.json",
            {
                "round": 2,
                "non_operator": False,
                "candidates": [
                    {
                        "op": "demo_op",
                        "source": "vllm-ascend",
                        "dsl": "triton",
                        "status": "selected",
                        "score_pct": 13.3,
                        "source_path": "/src/demo.py",
                        "shapes_topn": [["8,157", "int64"]],
                    },
                    {
                        "op": "other_op",
                        "source": "vllm-ascend",
                        "status": "pending",
                        "score_pct": 9.1,
                        "source_path": "/src/other.py",
                        "shapes_topn": [["4,64", "int32"]],
                    },
                ],
            },
            type_="hotspots",
            round_no=2,
        )
        coordinator.tick()

        # 禁令命中：相位停在 ATTRIBUTION（自环），决策 next_candidate 且文案点名
        assert coordinator.machine.phase == pm.ATTRIBUTION
        entry = coordinator.machine.state.history[-1]
        assert entry["to"] == pm.ATTRIBUTION
        assert entry["reason"] == pm.ExitReason.NEXT_CANDIDATE
        decision_events = [
            e
            for e in coordinator.store.events()
            if e["type"] == "phase_decision"
        ]
        assert "demo_op" in decision_events[-1]["payload"]["detail"]
        assert "准入禁令" in decision_events[-1]["payload"]["detail"]
        # 轮不动：换候选重归因不换轮（OT→AT 才是换轮边）
        assert coordinator.machine.round_no == 2
    finally:
        coordinator.close()


# ---------------------------------------------------------------- 弧 3


def _seed_e2e_baseline(coordinator) -> None:
    """E2E 判定的对比锚点（decision.collect 的取数口＋schema.validate_baseline
    的必填面：throughput_median 数值＋bench_lock 口径锁定对象）。"""
    _json(
        coordinator.run_dir / "baseline" / "baseline.json",
        {
            "throughput_median": 79.1161,
            "bench_lock": {"window": "seed", "args": "seed"},
        },
    )


def _seed_round_summary(coordinator, round_no: int, *, gain_pct: float) -> None:
    """round-N/round-N.json 轮摘要（decision.collect 的取数口＋schema.validate_
    round 必填面）。不带 producer 戳＝无戳不核（codeid 判据）。

    gain_pct 给负值且精度过＝judge 判 rollback（带内无增益→回退到上一生效态）。
    """
    _json(
        coordinator.run_dir / f"round-{round_no}" / f"round-{round_no}.json",
        {
            "round": round_no,
            "status": "active",
            "action": None,
            "candidates_remaining": 1,
            "e2e": {
                "throughput_median": 79.1161 * (1 + gain_pct / 100.0),
                "gain_vs_baseline_pct": gain_pct,
                "gain_vs_last_effective_pct": gain_pct,
                "precision_pass": True,
                "service_stable": True,
                "comparable": True,
            },
        },
    )


def test_arc_rollback_then_continue_opens_next_macro_round(tmp_path):
    """回退继续宏周期弧（run A 负收益轮的形态面）：E2E 负收益 → evaluate 真
    判 rollback_then_continue → DECIDE 先遣 ROLLBACK → 回退复验过 → DECIDE
    重判（同一轮数据、但 rollback_done 已置）→ 路由 PROFILE 开下一轮——
    **DECIDE→PROFILE＝两条增轮边之一**（machine.py:227-235），换轮语义在这条
    弧上钉死（S4a 逐边保留的目标语义）。

    预置 verdict 走不通（evaluate 声明 ``state_write`` 副作用＝永不幂等复用，
    每个 DECIDE tick 都重判重写）——本弧让判定库从合法盘面真算，顺带把
    「DECIDE↔ROLLBACK 对踢防重」的机器设计钉进冒烟。"""
    coordinator = make_coordinator(tmp_path)
    try:
        coordinator.machine.state.phase = pm.DECIDE
        _seed_e2e_baseline(coordinator)
        _seed_round_summary(coordinator, 1, gain_pct=-0.96)

        # —— 弧第一段：evaluate 判回退 → DECIDE 先遣 ROLLBACK（rollback_continue）
        visited = _drive(coordinator, pm.ROLLBACK)
        assert coordinator.machine.phase == pm.ROLLBACK, visited
        assert (
            coordinator.machine.state.history[-1]["reason"]
            == pm.ExitReason.ROLLBACK_CONTINUE
        )

        # 回退执行器交卷（复验过）——执行器自身的面由 test_executors 守，
        # 此处注入交卷产物推控制器弧（RB 门读 state/rollback-N.json）
        _json(
            coordinator.run_dir / "state" / "rollback-1.json",
            {"executed": True, "verified": True},
        )
        # —— 弧第二段：ROLLBACK 复验过 → DECIDE（rolled_back）
        visited = _drive(coordinator, pm.DECIDE)
        assert coordinator.machine.phase == pm.DECIDE, visited
        assert (
            coordinator.machine.state.history[-1]["reason"]
            == pm.ExitReason.ROLLED_BACK
        )

        # —— 弧第三段：DECIDE 重判（rollback_done 已置＝不再对踢）→ PROFILE
        # 开下一轮（keep_continue 宏周期边，round 1→2）
        visited = _drive(coordinator, pm.PROFILE)
        assert coordinator.machine.phase == pm.PROFILE, visited
        assert coordinator.machine.round_no == 2, "DECIDE→PROFILE 应增轮"
        reasons = [
            entry["reason"] for entry in coordinator.machine.state.history
        ]
        assert pm.ExitReason.ROLLBACK_CONTINUE in reasons
        assert pm.ExitReason.ROLLED_BACK in reasons
        assert pm.ExitReason.KEEP_CONTINUE in reasons
    finally:
        coordinator.close()
