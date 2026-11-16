"""环境快照比较与现役停止判定的测试。"""

from __future__ import annotations

from msagent.tuner_orchestrator.state import decision, envsnap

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
