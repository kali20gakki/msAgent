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


def plan_context(tmp_path: Path, resolved: dict | None = None, **inputs):
    """出：E2E_VALIDATE 的规划上下文（第 1 轮，复测与汇总已完成）。

    ``resolved`` 供携带 tuning 配置的用例（④ 容差覆盖/年龄门）注入。"""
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
            resolved=resolved or {},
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


def test_restart_contamination_gates_comparability(tmp_path):
    """【刀② (c)】测量中途服务重启（各轮会话戳不一致）判不可比：中位数混了
    两次启动的读数，同窗判读的前提已破——检测到重启即拒判并说破，而不是
    拿混杂读数照常比数。

    双向对照：两侧 restart_detected=false（或键缺席＝旧产物量不到）时照常可比，
    重启门只在真检出混杂时拦。
    """
    run_dir, store, context = plan_context(tmp_path, bench_lock_match=True)
    write_snapshots(run_dir, snap(npu_temp_max_c=45.0), snap(npu_temp_max_c=46.0))

    def _perf(scope, restart):
        path = run_dir / scope / "e2e" / "perf_summary.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"throughput_median": 100.0}
        if restart is not None:
            payload["restart_detected"] = restart
        path.write_text(json.dumps(payload), encoding="utf-8")

    # 本轮测量中途重启 → 不可比，理由点名会话混杂
    _perf("baseline", False)
    _perf("round-1", True)
    task = handlers.plan_tasks(context)[0]
    store.close()
    assert task.params["comparable"] is False
    assert any("重启" in r for r in task.params["comparable_reasons"])
    assert any("会话" in r for r in task.params["comparable_reasons"])

    # 双向对照：两侧无重启 → 照常可比（不因新增检测面误伤干净读数）
    run_dir2, store2, context2 = plan_context(
        tmp_path / "clean", bench_lock_match=True
    )
    write_snapshots(run_dir2, snap(npu_temp_max_c=45.0), snap(npu_temp_max_c=46.0))
    for scope in ("baseline", "round-1"):
        path = run_dir2 / scope / "e2e" / "perf_summary.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"throughput_median": 100.0, "restart_detected": False}),
            encoding="utf-8",
        )
    task2 = handlers.plan_tasks(context2)[0]
    store2.close()
    assert task2.params["comparable"] is True


def test_bench_lock_mismatch_still_marks_incomparable(tmp_path):
    """压测参数不一致仍判不可比——环境判定是新增的一项，不是替换。"""
    run_dir, store, context = plan_context(tmp_path, bench_lock_match=False)
    write_snapshots(run_dir, snap(npu_temp_max_c=45.0), snap(npu_temp_max_c=46.0))
    task = handlers.plan_tasks(context)[0]
    store.close()
    assert task.params["comparable"] is False
    assert "EV-1" in task.params["comparable_reasons"][0]


def test_unverifiable_bench_lock_is_unknown_not_incomparable(tmp_path):
    """bench_lock_match=None 是"尚不可判"，记进 unknown，不判不可比（刀③）。

    旧语义 ``not bool(None)`` 把"还没法比"塌成"比输了"，EV-1 幽灵由此而来：
    全新轮的首个摘要规划 tick 上轮文件必然缺席，freeze 产 None，消费侧再当
    False——每个新轮的 comparable=false 都带着一条假 EV-1。
    """
    run_dir, store, context = plan_context(tmp_path, bench_lock_match=None)
    write_snapshots(run_dir, snap(npu_temp_max_c=45.0), snap(npu_temp_max_c=46.0))
    task = handlers.plan_tasks(context)[0]
    store.close()
    assert task.params["comparable"] is True
    assert any("口径未比对" in u for u in task.params["comparable_unknown"])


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


# ------------------------------------------------- ④ 基线新鲜度与容差可配


def test_old_baseline_age_gates_comparability(tmp_path):
    """④ 基线新鲜度：开门（显式 48h 上限）后基线测得太久本轮判不可比——快照
    比对说"环境没怎么变"的前提是"比的是不久前的基线"，现场早换了批次时这份
    比对支撑不了"可比"这个结论。年龄门缺省不设（11-07 候裁③与 skill 对齐），
    须 resolved 显式给值。"""
    from datetime import datetime, timedelta, timezone

    run_dir, store, context = plan_context(
        tmp_path,
        resolved={"tuning": {"baseline_max_age_hours": 48}},
        bench_lock_match=True,
    )
    write_snapshots(run_dir, snap(npu_temp_max_c=45.0), snap(npu_temp_max_c=46.0))
    stale = (datetime.now(timezone.utc) - timedelta(hours=100)).isoformat()
    (run_dir / "baseline" / "baseline.json").write_text(
        json.dumps({"throughput_median": 100.0, "measured_at": stale}),
        encoding="utf-8",
    )
    task = handlers.plan_tasks(context)[0]
    store.close()
    assert task.params["comparable"] is False
    assert task.params["comparable_reasons"][0].startswith("基线测于")


def test_fresh_baseline_stays_comparable(tmp_path):
    """基线在年龄门内的干净环境照旧可比——钉住年龄门不是"一律不可比"。"""
    from datetime import datetime, timezone

    run_dir, store, context = plan_context(tmp_path, bench_lock_match=True)
    write_snapshots(run_dir, snap(npu_temp_max_c=45.0), snap(npu_temp_max_c=46.0))
    (run_dir / "baseline" / "baseline.json").write_text(
        json.dumps(
            {
                "throughput_median": 100.0,
                "measured_at": datetime.now(timezone.utc).isoformat(),
            }
        ),
        encoding="utf-8",
    )
    task = handlers.plan_tasks(context)[0]
    store.close()
    assert task.params["comparable"] is True
    assert not task.params["comparable_reasons"]


def test_age_gate_reads_snapshot_captured_at_as_fallback(tmp_path):
    """旧 run 的 baseline.json 无 measured_at 时读快照 captured_at 兜底；量不到
    测量时间则不拦——不用猜的时间拦人。年龄门须显式开（缺省不设，候裁③）。"""
    from datetime import datetime, timedelta, timezone

    run_dir, store, context = plan_context(
        tmp_path,
        resolved={"tuning": {"baseline_max_age_hours": 48}},
        bench_lock_match=True,
    )
    stale = (datetime.now(timezone.utc) - timedelta(hours=100)).isoformat()
    # 快照带 captured_at（capture() 本就落它），baseline.json 不带 measured_at
    write_snapshots(
        run_dir,
        {"captured_at": stale, "values": {"npu_temp_max_c": 45.0}, "unknown": []},
        {"captured_at": "t", "values": {"npu_temp_max_c": 46.0}, "unknown": []},
    )
    task = handlers.plan_tasks(context)[0]
    store.close()
    assert task.params["comparable"] is False
    assert task.params["comparable_reasons"][0].startswith("基线测于")


def test_age_gate_null_config_disables(tmp_path):
    """tuning.baseline_max_age_hours=null 显式关门（夜班长跑可自主决定）；
    配了笔误值同判关门——开门必须显式，笔误不配上"悄悄开门"；笔误在
    resolver 源头已被 exit 1 拦下，此处兜底与缺省同值（11-07 候裁③后缺省
    即关门，缺省面见 test_age_gate_defaults_to_off）。"""
    from datetime import datetime, timedelta, timezone

    stale = (datetime.now(timezone.utc) - timedelta(hours=100)).isoformat()
    run_dir, store, context = plan_context(
        tmp_path,
        resolved={"tuning": {"baseline_max_age_hours": None}},
        bench_lock_match=True,
    )
    write_snapshots(run_dir, snap(npu_temp_max_c=45.0), snap(npu_temp_max_c=46.0))
    (run_dir / "baseline" / "baseline.json").write_text(
        json.dumps({"throughput_median": 100.0, "measured_at": stale}),
        encoding="utf-8",
    )
    task = handlers.plan_tasks(context)[0]
    store.close()
    assert task.params["comparable"] is True


def test_age_gate_defaults_to_off(tmp_path):
    """缺省不设（11-07 候裁③「和skill保持一致」：skill 线无新鲜度概念——
    一个 run 一个基线到底）：resolved 不带该键时陈旧基线不单独触发不可比，
    开门须显式正数。对账件 docs/tuner/orchestrator_vs_skill_audit.md §3.3。"""
    from datetime import datetime, timedelta, timezone

    run_dir, store, context = plan_context(
        tmp_path,
        resolved={"tuning": {"no_gain_rounds": 3}},  # tuning 段在场、年龄门键缺席
        bench_lock_match=True,
    )
    write_snapshots(run_dir, snap(npu_temp_max_c=45.0), snap(npu_temp_max_c=46.0))
    stale = (datetime.now(timezone.utc) - timedelta(hours=100)).isoformat()
    (run_dir / "baseline" / "baseline.json").write_text(
        json.dumps({"throughput_median": 100.0, "measured_at": stale}),
        encoding="utf-8",
    )
    task = handlers.plan_tasks(context)[0]
    store.close()
    assert task.params["comparable"] is True
    assert not task.params["comparable_reasons"]


def test_env_tolerance_override_widens_the_band(tmp_path):
    """④ 容差可配：调宽的温度容差下同款温差判可比——现场按自身波动幅度标定，
    缺省 15℃ 是保守设定〔设〕。"""
    run_dir, store, context = plan_context(
        tmp_path,
        resolved={"tuning": {"env_tolerances": {"npu_temp_max_c": 100.0}}},
        bench_lock_match=True,
    )
    write_snapshots(run_dir, snap(npu_temp_max_c=45.0), snap(npu_temp_max_c=95.0))
    task = handlers.plan_tasks(context)[0]
    store.close()
    assert task.params["comparable"] is True


def test_env_tolerance_bad_value_falls_back_with_visible_note(tmp_path):
    """容差覆盖值非数值：该项回落缺省且记进 unknown——配置笔误不让判定崩溃，
    但必须可见（降级方向是"可见的没生效"，不是"静默的没生效"）。"""
    run_dir, store, context = plan_context(
        tmp_path,
        resolved={"tuning": {"env_tolerances": {"npu_temp_max_c": "很多"}}},
        bench_lock_match=True,
    )
    write_snapshots(run_dir, snap(npu_temp_max_c=45.0), snap(npu_temp_max_c=95.0))
    task = handlers.plan_tasks(context)[0]
    store.close()
    assert task.params["comparable"] is False  # 回落缺省 15℃ → 拦
    assert any("非数值" in u for u in task.params["comparable_unknown"])


def test_env_tolerance_unknown_key_is_noted_not_applied(tmp_path):
    """容差覆盖只认容差表已有键——新键加不出读数项；忽略并记进 unknown。"""
    run_dir, store, context = plan_context(
        tmp_path,
        resolved={"tuning": {"env_tolerances": {"made_up_metric": 1.0}}},
        bench_lock_match=True,
    )
    write_snapshots(run_dir, snap(npu_temp_max_c=45.0), snap(npu_temp_max_c=46.0))
    task = handlers.plan_tasks(context)[0]
    store.close()
    assert task.params["comparable"] is True
    assert any(
        "made_up_metric" in u for u in task.params["comparable_unknown"]
    )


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


def test_incomparable_streak_blocks_even_when_goal_reached():
    """环境连续不可比压过达标收口（刀④ 翻转 a9c4915 旧序）。

    旧序的依据是"累计收益按生效态算，生效态来自历史上可比的轮，真达标了就该
    收工，不该因现场劣化反而阻塞"。r40 推翻：现场正连续失证时收口＝让失证
    现场给达标结论盖章，后续轮再也不会验证这条已收口的达标。阻塞不损失真
    收益——现场理好后 resume 重测，真达标会在可比读数上再次成立。
    """
    rounds = [
        {**round_data(1, 30.0), "action": "keep", "effective_commit": "c1"},
        round_data(2, 0.0, comparable=False),
        round_data(3, 0.0, comparable=False),
        round_data(4, 0.0, comparable=False),
    ]
    verdict = evaluate(rounds, goal_throughput_pct=5.0)
    assert verdict.action == "blocked", verdict.reason
    assert verdict.derived_state["blocked_reason"] == "BLOCKED_ENV"
    assert "连续 3 轮" in verdict.reason
    assert "stop_goal_reached" not in verdict.reason


def test_current_round_incomparable_beats_goal_reached():
    """单轮不可比也压过达标收口（刀④）：生效轮真达标，最新轮失证仍先阻塞。

    与上一条不同：streak 未到上限，拦的是 ①″。生效态的累计收益是真的，但
    它来自历史可比读数；带着本轮不作数的读数收口，挂起改动就再也不会被验证。
    """
    rounds = [
        {**round_data(1, 30.0), "action": "keep", "effective_commit": "c1"},
        round_data(2, 5.0, comparable=False),
    ]
    verdict = evaluate(rounds, goal_throughput_pct=5.0)
    assert verdict.action == "blocked", verdict.reason
    assert verdict.derived_state["blocked_reason"] == "BLOCKED_ENV"
    assert verdict.round_directive["directive"] == "needs_review"
    assert "round-2" in verdict.reason


def test_r40_form_incomparable_gain_never_closes_the_run():
    """r40 缺陷形态钉死（刀④）：零 keep 轮退化读 latest、latest 不可比时，
    +11.1% 根本不进达标门。

    旧形态：cumulative 从 latest 取 +11.1%（不可比轮）→ ① 早返回
    stop_goal_reached——同一份 verdict 前脚 needs_review 宣布本轮读数
    不作数，后脚拿它关停 run（CLOSE 缺陷路由）。双面修：fallback 守卫把
    cumulative 置 None，阶梯重排让 ①″ 先拦。
    """
    verdict = evaluate(
        [round_data(1, 11.1, comparable=False)], goal_throughput_pct=5.0
    )
    assert verdict.action == "blocked", verdict.reason
    assert verdict.derived_state["blocked_reason"] == "BLOCKED_ENV"
    assert "round-1" in verdict.reason
    assert "stop_goal_reached" not in verdict.reason


def test_goal_reached_in_degenerate_case_reports_latest_round():
    """零 keep 轮达标时文案报最新轮号（刀④）：收益从来不是 baseline 的。

    旧文案 round-baseline 把排查引向"基线自己达标"，实际是最新轮的读数把
    run 关停的。
    """
    verdict = evaluate(
        [round_data(1, 11.1, comparable=True)], goal_throughput_pct=5.0
    )
    assert verdict.action.endswith("stop_goal_reached"), verdict.reason
    assert "round-1" in verdict.reason
    assert "baseline" not in verdict.reason


def test_incomparable_streak_counts_only_the_latest_run():
    """只统计紧邻最新轮的那一段不可比，中间夹的历史不可比轮不算。

    中间那些不代表当前现场；把它们算进来会让一次早期抖动永远记在账上。
    ④ 之后单轮不可比即阻塞（①″）——streak 计数的语义仍在
    ``consecutive_incomparable`` 上钉住（历史段不计数：3 而不是 2）。"""
    verdict = evaluate(
        [
            round_data(1, 0.0, comparable=False),
            round_data(2, 10.0),
            round_data(3, 0.0, comparable=False),
        ],
        max_incomparable_rounds=2,
    )
    assert verdict.action == "blocked", verdict.reason
    assert verdict.derived_state["blocked_reason"] == "BLOCKED_ENV"
    assert verdict.derived_state["consecutive_incomparable"] == 1


def test_incomparable_negative_gain_blocks_instead_of_rolling_back():
    """④ 路由重排（真机 115 round-4 形态）：comparable=false 时 gain/precision/
    stability 与它同源——读数整体不作数，"回退判据成立"本身就从不可信读数里
    推出来。旧顺序按 need_rollback 路由 rollback_then_continue，把"数据说不清"
    错当"确定变差"。"""
    rounds = [round_data(1, -5.0, comparable=False)]
    verdict = evaluate(rounds)
    assert verdict.action == "blocked", verdict.reason
    assert verdict.derived_state["blocked_reason"] == "BLOCKED_ENV"
    assert verdict.round_directive is not None
    assert verdict.round_directive["directive"] == "needs_review"
    assert verdict.round_directive["rollback_to"] is None  # 不给回退目标
    assert "不作数" in verdict.round_directive["note"]


def test_comparable_negative_gain_still_rolls_back():
    """读数作数的负增益照旧回退——④ 只重排不可比轮的路由，不动可比轮的既有判定。"""
    verdict = evaluate([round_data(1, -5.0, comparable=True)])
    assert verdict.action == "rollback_then_continue", verdict.reason
    assert verdict.round_directive["directive"] == "rollback"
    assert verdict.round_directive["rollback_to"] == "abc"  # 上一生效态（无 keep 轮→baseline）


def test_needs_review_policy_knob_no_longer_routes():
    """④：needs_review_policy=keep 不再路由——"保留后继续"会在生效态上留下收益
    未经证实的改动，还把"数据说不清"静默记成了一次 keep。旋钮保留解析（旧
    baseline/CLI 带着它不报错），不再改变行为。"""
    verdict = evaluate(
        [round_data(1, 1.0, comparable=False)], needs_review_policy="keep"
    )
    assert verdict.action == "blocked", verdict.reason
    assert verdict.derived_state["blocked_reason"] == "BLOCKED_ENV"


def test_historical_incomparable_round_is_not_rejudged():
    """已回填 action 的轮是历史，不再改判——①″ 只对**待决轮**转阻塞，回填过
    needs_review 的历史轮在新一轮判定时按其后的轮走。"""
    rounds = [
        {**round_data(1, 0.0, comparable=False), "action": "needs_review"},
        round_data(2, 3.0),
    ]
    verdict = evaluate(rounds)
    assert verdict.action == "continue", verdict.reason
    assert verdict.round_directive is not None
    assert verdict.round_directive["directive"] == "keep"


# ------------------------------------------- 刀② (d)：噪声带 keep 门


def band_round(round_no: int, gain: float, band: float, basis: str | None = None):
    """出：带实测噪声带（与可选同窗标记）的一轮判定输入。"""
    data = round_data(round_no, gain)
    data["e2e"]["noise_band_pct"] = band
    if basis is not None:
        data["e2e"]["comparison_basis"] = basis
    return data


def test_band_withholds_rolls_back_with_note():
    """【刀② (d)】带内增益（gain ≤ 带宽）不转正成生效态：回退转下一候选，
    指令注记点名两侧数字；带与同窗标记落进 derived_state（判定面可审计）。"""
    verdict = evaluate([band_round(1, 1.0, 2.0, basis="cross_session")])
    assert verdict.action == "rollback_then_continue", verdict.reason
    assert verdict.round_directive["directive"] == "rollback"
    assert "带内＝无增益" in verdict.round_directive["note"]
    assert "1.00%" in verdict.round_directive["note"]
    assert "2.00%" in verdict.round_directive["note"]
    assert verdict.derived_state["noise_band_pct"] == 2.0
    assert verdict.derived_state["comparison_basis"] == "cross_session"


def test_gain_beyond_band_keeps():
    """双向对照：增益越带（gain > 带宽）照常保留——门只拦「未获证实」的增益，
    不是新增的减速带。"""
    verdict = evaluate([band_round(1, 3.0, 2.0)])
    assert verdict.action == "continue", verdict.reason
    assert verdict.round_directive["directive"] == "keep"
    assert verdict.derived_state["noise_band_pct"] == 2.0


def test_legacy_no_band_keeps_at_zero_gain():
    """带缺席（旧代码产物）走旧口径：增益 ≥ 0 即保留，不拿猜的带拦人——
    旧 run 的 verdict 不因本刀变脸。"""
    verdict = evaluate([round_data(1, 0.0)])
    assert verdict.action == "continue", verdict.reason
    assert verdict.round_directive["directive"] == "keep"
    assert "noise_band_pct" not in verdict.derived_state


def test_band_withheld_round_cannot_close_on_goal():
    """【刀② (d)·r40 同族】带内正增益不得经「零 keep 轮退化读 latest」通道喂进
    达标面——增量在带内＝收益未获证实，累计口径（vs baseline）纵然过线也拿它
    stop_goal_reached 收口＝让未证实的增益关停 run。带内轮同不可比轮处置：
    不进累计面，回退转下一候选。

    双向对照：同读数无带（旧口径）时照旧按累计口径达标收口——门只对
    「带在场且拦下」的轮改判，不动旧面语义。
    """

    def split_round(increment: float, cumulative: float, band: float | None):
        data = round_data(1, increment)
        data["e2e"]["gain_vs_baseline_pct"] = cumulative
        if band is not None:
            data["e2e"]["noise_band_pct"] = band
        return data

    # 增量 1.0% 在带内（带 2.0%）→ 累计 11.1% 不进达标面：读数未获证实
    verdict = evaluate(
        [split_round(1.0, 11.1, 2.0)], goal_throughput_pct=5.0
    )
    assert verdict.action == "rollback_then_continue", verdict.reason
    assert "stop_goal_reached" not in verdict.action
    assert verdict.round_directive["directive"] == "rollback"
    assert verdict.derived_state["cumulative_gain_vs_baseline_pct"] is None

    # 双向对照：同读数无带（旧口径）→ 累计口径照旧达标收口
    legacy = evaluate([split_round(1.0, 11.1, None)], goal_throughput_pct=5.0)
    assert legacy.action.endswith("stop_goal_reached"), legacy.reason


def test_band_withheld_counts_toward_no_gain():
    """带内轮照常走无进展计数——回退本身就是"这一轮没带来已证实进展"的证据
    （与回退轮同语义），连续带内该换方向时 stop_no_gain 照常触发。"""
    verdict = evaluate([band_round(i, 1.0, 2.0) for i in (1, 2, 3)])
    assert verdict.action == "rollback_then_stop_no_gain", verdict.reason
    assert verdict.derived_state["consecutive_no_gain"] == 3


# ------------------------------------------------- 【第六刀】producer 戳的产出与消费


def _write_collect_run(root: Path, producer: dict | None) -> Path:
    """出一套可 collect 的最小 run 目录（schema 合法的 baseline 与一轮产物）。

    ``producer`` 控制轮产物的身份戳：None＝旧盘（升级前落盘，无戳）。"""
    (root / "baseline").mkdir(parents=True)
    (root / "baseline" / "baseline.json").write_text(
        json.dumps({"throughput_median": 100.0, "bench_lock": {"seed": 0}}),
        encoding="utf-8",
    )
    payload = {
        "round": 1,
        "status": "active",
        "action": None,
        "candidates_remaining": 5,
        "e2e": {
            "throughput_median": 101.0,
            "gain_vs_baseline_pct": 1.0,
            "gain_vs_last_effective_pct": 1.0,
            "precision_pass": True,
            "service_stable": True,
            "comparable": True,
        },
    }
    if producer is not None:
        payload["producer"] = producer
    round_dir = root / "round-1"
    round_dir.mkdir()
    (round_dir / "round-1.json").write_text(json.dumps(payload), encoding="utf-8")
    return root


def test_stale_producer_round_blocks_evaluation(tmp_path, monkeypatch):
    """【第六刀消费面】最新轮的 producer 戳与当前代码身份不符 → blocked 不消费：
    判据在新代码里跑、读数在旧代码语义下产出，路由结论两边都不认。转阻塞报人
    重跑该轮 E2E（阶段可重派、自愈），不替它猜一个结论。"""
    monkeypatch.setattr(
        decision.codeid, "compute", lambda: {"code_id": "new-code", "files": 1}
    )
    root = _write_collect_run(tmp_path, {"code_id": "old-code", "task_id": "r001-x-1"})
    inputs = decision.collect(root)
    assert inputs.stale_producer_rounds == (1,)
    verdict = decision.evaluate(inputs)
    assert verdict.action == "blocked", verdict.reason
    assert "旧代码产出" in verdict.reason


def test_matching_producer_stamp_is_consumed(tmp_path, monkeypatch):
    """戳与当前身份一致 → 照常判定——消费面挡的是失配，不是身份核对本身。"""
    monkeypatch.setattr(
        decision.codeid, "compute", lambda: {"code_id": "new-code", "files": 1}
    )
    root = _write_collect_run(tmp_path, {"code_id": "new-code", "task_id": "r001-x-1"})
    inputs = decision.collect(root)
    assert inputs.stale_producer_rounds == ()
    assert decision.evaluate(inputs).action == "continue"


def test_unstamped_legacy_round_is_not_flagged(tmp_path, monkeypatch):
    """旧盘无戳（升级前落盘的轮）不核——新纪律不追溯旧产物；那类轮由 ④ 的
    comparable 面拦（读数本身说不清时），不由身份面拦。"""
    monkeypatch.setattr(
        decision.codeid, "compute", lambda: {"code_id": "new-code", "files": 1}
    )
    root = _write_collect_run(tmp_path, None)
    inputs = decision.collect(root)
    assert inputs.stale_producer_rounds == ()
    assert decision.evaluate(inputs).action == "continue"


def test_unknown_identity_disables_the_check(tmp_path, monkeypatch):
    """当前身份哈希不出（UNKNOWN）时不核——不用猜的身份拦人（codeid 模块的
    降级方向：多算/不拦，不做反向）。"""
    monkeypatch.setattr(
        decision.codeid, "compute", lambda: {"code_id": decision.codeid.UNKNOWN}
    )
    root = _write_collect_run(tmp_path, {"code_id": "whatever", "task_id": "r001-x-1"})
    inputs = decision.collect(root)
    assert inputs.stale_producer_rounds == ()
    assert decision.evaluate(inputs).action == "continue"


def test_degrade_forms_open_both_consumer_faces(tmp_path, monkeypatch):
    """【第五案接线·降级同源双向】无戳的各形态与当前身份 UNKNOWN：EV-5 面
    （freeze 的 round_json_current_producer）与 DECIDE 面（collect 的
    stale_producer_rounds）必须**同开**——降级方向朝"多算/不拦"，且两张
    消费面共 codeid.producer_matches_current 单源，不许一个开一个关。"""

    def _assert_both_open(root: Path) -> None:
        assert decision.collect(root).stale_producer_rounds == ()
        frozen = freeze_predicate_inputs(root, pm.E2E_VALIDATE, 1)
        assert frozen["round_json_current_producer"] is True

    monkeypatch.setattr(
        decision.codeid, "compute", lambda: {"code_id": "new-code", "files": 1}
    )
    for name, producer in (
        ("unstamped", None),
        ("empty-segment", {}),
        ("empty-stamp", {"code_id": ""}),
        ("non-str-stamp", {"code_id": 123}),
        ("non-dict-segment", "handoff"),
    ):
        _assert_both_open(_write_collect_run(tmp_path / name, producer))

    # 当前身份 UNKNOWN → 两面同开（不用猜的身份拦人）
    monkeypatch.setattr(
        decision.codeid, "compute", lambda: {"code_id": decision.codeid.UNKNOWN}
    )
    _assert_both_open(
        _write_collect_run(
            tmp_path / "unknown-current", {"code_id": "whatever", "task_id": "r001-x-1"}
        )
    )


def test_both_consumer_faces_flip_with_the_single_source(tmp_path, monkeypatch):
    """【第五案接线·同源钉】把单源辅助整个换掉，两张消费面必须一起翻——
    EV-5 面（freeze 键）关、DECIDE 面（collect 报失配）同刻红。

    若两面各自内联判据（第五案的成因），换掉一个只会翻一面：装配面放行、
    消费面拦截——resume24 的 BLOCKED_ROUND_ARTIFACT 即此形态的实锤
    （一个产物两套新鲜度契约）。"""
    monkeypatch.setattr(
        decision.codeid, "producer_matches_current", lambda payload: False
    )
    root = _write_collect_run(
        tmp_path, {"code_id": "any-stamp", "task_id": "r001-x-1"}
    )
    assert decision.collect(root).stale_producer_rounds == (1,)
    frozen = freeze_predicate_inputs(root, pm.E2E_VALIDATE, 1)
    assert frozen["round_json_current_producer"] is False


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
