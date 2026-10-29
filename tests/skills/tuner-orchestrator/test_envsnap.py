"""环境快照与可比性判定的测试（P3 批次 2）。

要防的是一个具体的误判：环境变慢（降频、主机被别的负载占住、服务内存膨胀）让复测
吞吐偏低，而偏低的数字在收益口径里表现为"这个优化没用"，于是判 ``stop_no_gain``
并收手——**结论与真相正好相反**。两者的处置完全相反：无收益该换方向或收工，不可比
该把环境理好后重测同一个改动。

开工前扫描查出两处缺陷，都在这条路上：

1. **``verdict_action`` / ``verdict_directive`` 没有任何产出方。** ``decide.evaluate``
   把判定写进 ``state/verdict-N.json``，而没有人把它读进冻结输入；契约测试的豁免清单
   把这两个键声明成"协调器注入"，协调器却从未注入过。于是 DE-1 恒假、``_decide``
   恒返回 None，**DECIDE 永远路由不出去**。与 P1 查出的"OT/RD 交接永远回不来"同形，
   也同样藏在那份手工维护的豁免清单后面。
2. **不可比的轮照样计入"连续无收益"。** 即便 ``comparable=false`` 记对了，环境连续
   劣化几轮仍会判 ``stop_no_gain``——可比性判定记了但不起作用。

四组用例：快照采集、快照比较、可比性接线、判定侧的计数与阻塞。
"""

from __future__ import annotations

import json
from pathlib import Path

from msagent.tuner_orchestrator.phases import handlers
from msagent.tuner_orchestrator.phases import model as pm
from msagent.tuner_orchestrator.phases.predicates import (
    decide_next_phase,
    freeze_predicate_inputs,
)
from msagent.tuner_orchestrator.state import decision, envsnap
from msagent.tuner_orchestrator.state.store import StateStore

HEALTH_LATEST = {
    "values": {
        "npu_temp_max_c": 45.0,
        "npu_power_max_w": 90.0,
        "service_rss_mb": 4000.0,
        "npu_devices": [
            {"id": 0, "hbm_used_mb": 3000},
            {"id": 1, "hbm_used_mb": 5000},
        ],
    }
}


def snap(**values) -> dict:
    """出：一份指定读数的快照。"""
    return {"captured_at": "t", "phase": "before", "values": values, "unknown": []}


# ------------------------------------------------- 采集


def test_capture_takes_readings_from_the_health_sample():
    """快照复用健康采样的读数，不另起一次 npu-smi。

    两份独立采样会在边界上给出互相矛盾的结论（一份判降频、一份判正常），而两者
    本该描述同一时刻的同一台机器。
    """
    out = envsnap.capture(health_latest=HEALTH_LATEST, loadavg=1.5)
    assert out["values"]["npu_temp_max_c"] == 45.0
    assert out["values"]["service_rss_mb"] == 4000.0
    assert out["values"]["host_loadavg_1m"] == 1.5


def test_capture_takes_the_busiest_device_memory():
    """显存取占用最高的器件——一张卡被占满就会改变可用 batch。"""
    out = envsnap.capture(health_latest=HEALTH_LATEST, loadavg=0.0)
    assert out["values"]["npu_hbm_used_mb"] == 5000


def test_capture_records_what_it_could_not_read(monkeypatch):
    """采不到的项如实记进 unknown，不写默认值。

    写 0 会让"读不到负载"变成"负载为零"，而后者看起来是最好的环境。
    loadavg=None 的语义是「给 None 就自行读取」（envsnap.capture 文档）——
    POSIX 上 os.getloadavg 真读得到，Windows 上才是 None。所以「读不到」
    这一侧要 monkeypatch 钉死探针，平台差异不进用例。
    """
    monkeypatch.setattr(envsnap, "_read_loadavg", lambda: None)
    out = envsnap.capture(health_latest={"values": {}}, loadavg=None)
    assert "npu_temp_max_c" in out["unknown"]
    assert "host_loadavg_1m" in out["unknown"]
    assert out["values"] == {}


# ------------------------------------------------- 比较


def test_same_conditions_are_comparable():
    """两边读数接近即可比。"""
    result = envsnap.compare(snap(npu_temp_max_c=45.0), snap(npu_temp_max_c=50.0))
    assert result.comparable and result.reasons == []


def test_both_hot_is_still_comparable():
    """两边都在降频区仍然可比——比的是差值，不是绝对好坏。

    基线 93℃、本轮 93℃ 时差值相抵，两个数字仍可相减；绝对阈值归健康采样的硬档。
    """
    result = envsnap.compare(snap(npu_temp_max_c=93.0), snap(npu_temp_max_c=93.0))
    assert result.comparable


def test_large_temperature_rise_is_not_comparable():
    """本轮比基线显著更热即不可比，且说明里带上两侧读数。"""
    result = envsnap.compare(snap(npu_temp_max_c=45.0), snap(npu_temp_max_c=93.0))
    assert result.comparable is False
    assert "45" in result.reasons[0] and "93" in result.reasons[0]


def test_environment_getting_better_does_not_block():
    """环境变好不判不可比——单向判定。

    主机负载从 8 降到 1 不影响复测可信度，反过来才影响。双向判定会让"现场空了下来"
    这种好事变成拦截。
    """
    result = envsnap.compare(snap(host_loadavg_1m=9.0), snap(host_loadavg_1m=1.0))
    assert result.comparable


def test_heavier_host_load_is_not_comparable():
    """主机被别的负载占住即不可比——它直接压低吞吐。"""
    result = envsnap.compare(snap(host_loadavg_1m=0.5), snap(host_loadavg_1m=12.0))
    assert result.comparable is False


def test_missing_snapshot_is_unknown_not_incomparable():
    """缺快照时不判不可比，但必须说出"没真查"。

    老 run 没有快照（既有决定：不因缺省而全判不可比）；而若不记 unknown，"可比"
    这个结论会在从未校验的情况下被当成已校验。
    """
    result = envsnap.compare(None, snap(npu_temp_max_c=45.0))
    assert result.comparable is True
    assert result.unknown and "未经校验" in result.unknown[0]


def test_partially_missing_metric_is_unknown_not_pass():
    """某一项只有一侧有读数时记 unknown，不当作该项通过。"""
    result = envsnap.compare(snap(npu_temp_max_c=45.0), snap(host_loadavg_1m=1.0))
    assert any("NPU 最高温度" in u for u in result.unknown)


# ------------------------------------------------- 接线


def plan_context(tmp_path: Path, **inputs):
    """出：E2E_VALIDATE 的规划上下文（第 1 轮，复测与汇总已完成）。"""
    run_dir = tmp_path / "tuner-demo"
    (run_dir / "state").mkdir(parents=True, exist_ok=True)
    store = StateStore(run_dir, "tuner-demo")
    store.create_run(model="demo")
    for kind, count in (
        ("env.snapshot", 1),
        ("bench.perf", handlers.PERF_ROUNDS),
        ("bench.aggregate", 1),
    ):
        for index in range(count):
            store.insert_task(
                {
                    "task_id": f"{kind}-{index}",
                    "kind": kind,
                    "phase": pm.E2E_VALIDATE,
                    "round_no": 1,
                    "params": {},
                    "state": "succeeded",
                    "created_at": "t",
                }
            )
    return (
        run_dir,
        store,
        handlers.PlanContext(
            store,
            phase=pm.E2E_VALIDATE,
            round_no=1,
            inputs=inputs,
            resolved={},
        ),
    )


def write_snapshots(run_dir: Path, baseline: dict, round_one: dict) -> None:
    """出：无（两份快照落到约定位置）。"""
    for scope, payload in (("baseline", baseline), ("round-1", round_one)):
        path = envsnap.snapshot_path(run_dir, scope)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload), encoding="utf-8")


def test_round_summary_marks_incomparable_on_environment_drift(tmp_path):
    """环境漂移经真实规划路径传到轮次摘要任务上。

    经 ``plan_tasks`` 而非直接调 ``_comparability``：要验的正是"规划器有没有把它
    接上"，而手搭调用会把接线这一步绕过去。
    """
    run_dir, store, context = plan_context(tmp_path, bench_lock_match=True)
    write_snapshots(run_dir, snap(npu_temp_max_c=45.0), snap(npu_temp_max_c=95.0))
    task = handlers.plan_tasks(context)[0]
    store.close()
    assert task.kind == "report.round_summary"
    assert task.params["comparable"] is False
    assert any("温度" in r for r in task.params["comparable_reasons"])


def test_bench_lock_mismatch_still_marks_incomparable(tmp_path):
    """压测参数不一致仍判不可比——环境判定是新增的一项，不是替换。"""
    run_dir, store, context = plan_context(tmp_path, bench_lock_match=False)
    write_snapshots(run_dir, snap(npu_temp_max_c=45.0), snap(npu_temp_max_c=46.0))
    task = handlers.plan_tasks(context)[0]
    store.close()
    assert task.params["comparable"] is False
    assert "EV-1" in task.params["comparable_reasons"][0]


def test_clean_environment_stays_comparable(tmp_path):
    """两项都满足时可比——钉住上面两条不是靠"一律不可比"实现的。"""
    run_dir, store, context = plan_context(tmp_path, bench_lock_match=True)
    write_snapshots(run_dir, snap(npu_temp_max_c=45.0), snap(npu_temp_max_c=46.0))
    task = handlers.plan_tasks(context)[0]
    store.close()
    assert task.params["comparable"] is True


def test_missing_snapshots_surface_as_unknown_on_the_task(tmp_path):
    """缺快照时任务参数里带上"未经校验"，不静默当作可比。"""
    run_dir, store, context = plan_context(tmp_path, bench_lock_match=True)
    task = handlers.plan_tasks(context)[0]
    store.close()
    assert task.params["comparable"] is True
    assert task.params["comparable_unknown"]


def test_snapshot_scope_is_per_round(tmp_path):
    """每轮各采一份快照，落点带轮号。

    共用一份会让第 3 轮拿第 2 轮的环境去比，而"那一轮的环境"恰是判定的全部依据。
    """
    run_dir = tmp_path / "tuner-demo"
    (run_dir / "state").mkdir(parents=True)
    store = StateStore(run_dir, "tuner-demo")
    store.create_run(model="demo")
    context = handlers.PlanContext(
        store, phase=pm.E2E_VALIDATE, round_no=4, inputs={}, resolved={}
    )
    task = handlers.plan_tasks(context)[0]
    store.close()
    assert task.kind == "env.snapshot" and task.params["scope"] == "round-4"


# ------------------------------------------------- 判定侧


def round_data(round_no: int, gain: float, comparable: bool = True) -> dict:
    """出：一轮的判定输入（最简形态）。

    ``status`` 必须是 ``active``：``_completed`` 据它筛已完成轮，写成别的值会让整批
    轮次被视为不存在，判定直接 blocked——而那会让下面每条断言都"通过"得毫无意义。
    """
    return {
        "round": round_no,
        "status": "active",
        "action": None,
        "e2e": {
            "throughput_median": 100.0,
            "gain_vs_baseline_pct": gain,
            "gain_vs_last_effective_pct": gain,
            "precision_pass": True,
            "service_stable": True,
            "comparable": comparable,
        },
    }


def evaluate(rounds: list[dict], **cli):
    """出：给定各轮产物下的判定结果。"""
    inputs = decision.EvalInputs(
        baseline={"base_commit": "abc", "e2e": {"throughput_median": 100.0}},
        rounds=tuple(
            decision.RoundData(
                round_no=int(r["round"]), raw=r, path=f"round-{r['round']}.json"
            )
            for r in rounds
        ),
        cli_params=cli,
    )
    return decision.evaluate(inputs)


def test_incomparable_rounds_do_not_count_as_no_gain():
    """不可比的轮不计入"连续无收益"。

    **这是本批最要紧的一条。** 此前 comparable=false 的轮照样按"增量 ≤ 阈值"计入，
    于是环境连续劣化三轮就判 stop_no_gain 并收手——而那正是可比性判定要防的误判，
    记了 comparable=false 也拦不住。
    """
    verdict = evaluate(
        [
            round_data(1, 0.0, comparable=False),
            round_data(2, 0.0, comparable=False),
        ],
        max_incomparable_rounds=9,
    )
    assert verdict.action != "stop_no_gain", verdict.reason
    assert verdict.derived_state["consecutive_no_gain"] == 0


def test_comparable_no_gain_rounds_still_stop():
    """可比的无收益轮照旧触发停止——不可比的豁免不得殃及正常判定。"""
    verdict = evaluate([round_data(i, 0.0) for i in (1, 2, 3)])
    assert verdict.action == "stop_no_gain", verdict.reason


def test_long_incomparable_streak_blocks_instead_of_stopping():
    """连续不可比到上限时阻塞，而不是停止。

    阻塞可在现场理好后 resume 接着跑，已累积的生效态不丢；停止是不可逆的收工，
    而这里的问题不在优化上。
    """
    verdict = evaluate([round_data(i, 0.0, comparable=False) for i in (1, 2, 3)])
    assert verdict.action == "blocked"
    assert verdict.derived_state["blocked_reason"] == "BLOCKED_ENV"
    assert "不是优化无效" in verdict.reason


def test_goal_reached_wins_over_incomparable_block():
    """已达标时收工，不因现场劣化反而阻塞。

    累计收益按生效态算，而生效态来自历史上可比的轮——真达标了就该收工。
    """
    rounds = [
        {**round_data(1, 30.0), "action": "keep", "effective_commit": "c1"},
        round_data(2, 0.0, comparable=False),
        round_data(3, 0.0, comparable=False),
        round_data(4, 0.0, comparable=False),
    ]
    verdict = evaluate(rounds, goal_throughput_pct=5.0)
    assert verdict.action.endswith("stop_goal_reached"), verdict.reason


def test_incomparable_streak_counts_only_the_latest_run():
    """只统计紧邻最新轮的那一段不可比，中间夹的历史不可比轮不算。

    中间那些不代表当前现场；把它们算进来会让一次早期抖动永远记在账上。
    """
    verdict = evaluate(
        [
            round_data(1, 0.0, comparable=False),
            round_data(2, 10.0),
            round_data(3, 0.0, comparable=False),
        ],
        max_incomparable_rounds=2,
    )
    assert verdict.action != "blocked", verdict.reason
    assert verdict.derived_state["consecutive_incomparable"] == 1


# ------------------------------------------------- verdict 的产出方


def test_verdict_is_read_from_the_artifact(tmp_path):
    """``verdict_action`` 由冻结从 ``state/verdict-N.json`` 读出。

    **它此前没有任何产出方**：谓词读它，而契约测试的豁免清单把它声明成"协调器
    注入"，协调器却从未注入。于是 DE-1 恒假、DECIDE 永远路由不出去。
    """
    run_dir = tmp_path / "tuner-demo"
    (run_dir / "state").mkdir(parents=True)
    (run_dir / "state" / "verdict-2.json").write_text(
        json.dumps(
            {
                "derived_state": {"blocked_reason": "BLOCKED_ENV"},
                "round_directive": {"directive": "keep"},
                "action": "continue",
                "reason": "示例",
            }
        ),
        encoding="utf-8",
    )
    inputs = freeze_predicate_inputs(run_dir, pm.DECIDE, 2)
    assert inputs["verdict_present"] is True
    assert inputs["verdict_action"] == "continue"
    assert inputs["verdict_directive"] == "keep"
    assert inputs["verdict_blocked_reason"] == "BLOCKED_ENV"


def test_missing_verdict_keeps_the_phase_waiting(tmp_path):
    """没有判定产物时停留本阶段，不是阻塞——判定尚未执行与判定不通过是两回事。"""
    run_dir = tmp_path / "tuner-demo"
    (run_dir / "state").mkdir(parents=True)
    inputs = freeze_predicate_inputs(run_dir, pm.DECIDE, 1)
    assert inputs["verdict_present"] is False
    assert decide_next_phase(inputs) is None


def test_blocked_verdict_uses_the_reason_from_the_decision():
    """判定给出的阻塞原因被采用，而非一律报产物问题。

    两种原因的处置完全不同：产物不全要补齐后重判，环境不可比要理好现场后 resume。
    一律报产物问题会把人指向错误的方向。
    """
    decision_out = decide_next_phase(
        {
            "phase": pm.DECIDE,
            "verdict_action": "blocked",
            "verdict_blocked_reason": "BLOCKED_ENV",
            "verdict_reason": "连续 3 轮口径不可比",
        }
    )
    assert decision_out is not None
    assert decision_out.blocked_reason == "BLOCKED_ENV"
    assert "不可比" in decision_out.detail


def test_unknown_blocked_reason_falls_back_to_artifact():
    """阻塞原因不在词表内时回落到产物原因——那是本分支原先唯一的含义。"""
    decision_out = decide_next_phase(
        {
            "phase": pm.DECIDE,
            "verdict_action": "blocked",
            "verdict_blocked_reason": "BLOCKED_WHATEVER",
        }
    )
    assert decision_out is not None
    assert decision_out.blocked_reason == "BLOCKED_ROUND_ARTIFACT"
