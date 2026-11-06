"""三缺陷对照测试：**修复前（旧实现）失败、修复后（新实现）通过**。

每个缺陷都跑两遍——旧实现留证"这个 bug 真实存在"，新实现留证"修好了"。
只测新实现无法证明测试真的覆盖到了缺陷。
"""

from __future__ import annotations

from conftest import make_baseline, make_round, run_legacy, run_shell

from msagent.tuner_orchestrator.state import decision

# ---------------------------------------------------------------- 缺陷①：排序


def _twelve_rounds_last_negative() -> dict[int, dict]:
    """round-1…12；前 11 轮小幅正收益并 keep，第 12 轮负收益待判定。"""
    rounds: dict[int, dict] = {}
    for no in range(1, 12):
        rounds[no] = make_round(
            no,
            gain_last=3.0,
            gain_baseline=3.0,
            action="keep",
            effective_commit=f"c{no}",
        )
    rounds[12] = make_round(12, gain_last=-3.0, gain_baseline=0.5, action=None)
    return rounds


def test_bug1_legacy_misjudges_after_round_10(make_run):
    """旧实现：字符串排序把 round-12 排到 round-2 之前，最新轮识别错误。"""
    root = make_run(_twelve_rounds_last_negative())
    _, payload = run_legacy(root)
    # 旧实现未能识别 round-12 的负收益——不会给出 rollback 指令
    directive = (payload.get("round_directive") or {}).get("directive")
    assert directive != "rollback", (
        "旧实现本应因排序缺陷而漏判，若此处为 rollback 说明前提变了"
    )


def test_bug1_fixed_sorts_by_number(make_run):
    """新实现：按轮号数字排序，round-12 被正确识别为最新轮并判回退。

    显式 max_rounds=10、12 轮超限，故停止类 verdict 带 rollback 前缀——
    正是"先回退再停"的语义（上限缺省已不设——11-06 skill 对齐，见
    test_bug1_default_cap_is_gone 对默认面的对照钉）。
    """
    root = make_run(_twelve_rounds_last_negative())
    verdict = decision.evaluate_from_root(root, {"max_rounds": 10})
    assert verdict.round_directive is not None
    assert verdict.round_directive["directive"] == "rollback"
    assert verdict.action == "rollback_then_stop_max_rounds"
    assert verdict.derived_state["rounds_completed"] == 12


def test_bug1_default_cap_is_gone(make_run):
    """12 轮、三层均未配置上限 → 缺省不设轮数上限（11-06 用户直令 skill 对齐）。

    skill 线 stop_condition_eval 默认 max_rounds=None（不限制，仅靠条件判定）；
    编排器同口径——旧默认 10 会在第 10 轮静默收口（冒烟配置血统案的放大器），
    1.95 27B run 即被显式 max_rounds=1 在 round-6 判停。修后：12 轮无上限
    配置 → 不触发 stop_max_rounds，负收益轮照常 rollback_then_continue。
    """
    root = make_run(_twelve_rounds_last_negative())
    verdict = decision.evaluate_from_root(root, {})
    assert verdict.action == "rollback_then_continue"
    assert verdict.derived_state["max_rounds"] is None


def test_bug1_fixed_continues_within_round_limit(make_run):
    """排序修复在未触及轮数上限时同样生效：9 轮 + 第 10 轮负收益 → 回退后继续。"""
    rounds: dict[int, dict] = {}
    for no in range(1, 10):
        rounds[no] = make_round(
            no,
            gain_last=3.0,
            gain_baseline=3.0,
            action="keep",
            effective_commit=f"c{no}",
        )
    rounds[10] = make_round(10, gain_last=-3.0, gain_baseline=0.5, action=None)
    # 仅 9 轮 keep + 1 轮待决 = 10 轮完成，恰好触上限；用 max_rounds=20 隔离排序验证
    root = make_run(rounds)
    verdict = decision.evaluate_from_root(root, {"max_rounds": 20})
    assert verdict.round_directive["directive"] == "rollback"
    assert verdict.action == "rollback_then_continue"


def test_bug1_collect_orders_rounds_numerically(make_run):
    """修复后：轮次按数值大小排序，round-12 被正确识别为最新轮。

    与 `test_bug1_legacy_misjudges_after_round_10` 构成对照，两者使用同一批语料。
    """
    root = make_run(_twelve_rounds_last_negative())
    inputs = decision.collect(root, {})
    assert [item.round_no for item in inputs.rounds] == list(range(1, 13))
    assert inputs.latest_round_no == 12


# ------------------------------------------------- 缺陷②：最新轮损坏被静默跳过


def _rounds_with_corrupt_latest() -> dict[int, dict | None]:
    """出：前两轮正常、最新轮 JSON 损坏（值为 None）的轮次语料。

    用于验证最新轮不可读时的处置：旧实现退回上一轮继续，新实现判定为阻塞。
    """
    return {
        1: make_round(1, gain_last=3.0, action="keep", effective_commit="c1"),
        2: make_round(2, gain_last=2.5, action="keep", effective_commit="c2"),
        3: None,  # 最新轮 JSON 损坏
    }


def test_bug2_legacy_silently_uses_stale_round(make_run):
    """旧实现：跳过损坏的最新轮，拿 round-2 判定且退出码 0——自动化不会停。"""
    root = make_run(_rounds_with_corrupt_latest())
    rc, payload = run_legacy(root)
    assert rc == 0, "旧实现对损坏最新轮返回 0（本应停下），若非 0 说明前提变了"
    assert payload.get("action") != "blocked"


def test_bug2_fixed_blocks_on_corrupt_latest(make_run):
    """新实现：最新轮损坏 → blocked，reason 指名轮号。"""
    root = make_run(_rounds_with_corrupt_latest())
    verdict = decision.evaluate_from_root(root, {})
    assert verdict.action == "blocked"
    assert "round-3" in verdict.reason
    assert verdict.derived_state["latest_round_no"] == 3


def test_bug2_shell_exit_code_is_2(make_run):
    """壳子对 blocked 返回退出码 2。"""
    root = make_run(_rounds_with_corrupt_latest())
    rc, payload = run_shell(root)
    assert rc == 2
    assert payload["action"] == "blocked"


def test_bug2_middle_corrupt_is_skipped_but_reported(make_run):
    """中间轮损坏：仍跳过，但记入 corrupt_rounds 而非无声吞掉。"""
    root = make_run(
        {
            1: make_round(1, gain_last=3.0, action="keep", effective_commit="c1"),
            2: None,  # 中间轮损坏
            3: make_round(3, gain_last=3.0, action=None),
        }
    )
    verdict = decision.evaluate_from_root(root, {})
    assert verdict.action != "blocked"
    assert verdict.derived_state["corrupt_rounds"] == [2]


# ---------------------------------------------------- 缺陷③：字段与类型校验过弱


def test_bug3_legacy_crashes_on_string_number(make_run):
    """旧实现：数值字段写成字符串 → 比较操作抛 TypeError，脚本崩溃。"""
    bad = make_round(1, action=None)
    bad["e2e"]["gain_vs_last_effective_pct"] = "3.5"
    root = make_run({1: bad})
    rc, payload = run_legacy(root)
    assert rc != 0 and rc != 2, "旧实现应因 TypeError 非正常退出"
    assert "action" not in payload


def test_bug3_fixed_blocks_on_string_number(make_run):
    """新实现：类型不合法 → blocked，并指明字段。"""
    bad = make_round(1, action=None)
    bad["e2e"]["gain_vs_last_effective_pct"] = "3.5"
    root = make_run({1: bad})
    verdict = decision.evaluate_from_root(root, {})
    assert verdict.action == "blocked"
    joined = " ".join(verdict.derived_state["schema_errors"])
    assert "gain_vs_last_effective_pct" in joined
    assert "数值" in joined


def test_bug3_legacy_never_triggers_exhausted_when_field_missing(make_run):
    """旧实现：漏填 candidates_remaining → stop_exhausted 永不触发，空转到上限。"""
    payload_round = make_round(1, action=None)
    del payload_round["candidates_remaining"]
    root = make_run({1: payload_round})
    rc, payload = run_legacy(root)
    assert rc == 0
    assert payload["action"] == "continue", "旧实现会继续跑而非指出字段缺失"


def test_bug3_fixed_requires_candidates_remaining(make_run):
    """新实现：缺 candidates_remaining → blocked。"""
    payload_round = make_round(1, action=None)
    del payload_round["candidates_remaining"]
    root = make_run({1: payload_round})
    verdict = decision.evaluate_from_root(root, {})
    assert verdict.action == "blocked"
    assert any(
        "candidates_remaining" in err for err in verdict.derived_state["schema_errors"]
    )


def test_bug3_legacy_assumes_service_stable_when_missing(make_run):
    """旧实现：service_stable 缺失时默认 True——漏填等于自动声明"服务正常"。"""
    payload_round = make_round(1, gain_last=3.0, action=None)
    del payload_round["e2e"]["service_stable"]
    root = make_run({1: payload_round})
    _, payload = run_legacy(root)
    directive = (payload.get("round_directive") or {}).get("directive")
    assert directive == "keep", "旧实现把缺失当成服务正常并判 keep"


def test_bug3_fixed_requires_service_stable(make_run):
    """新实现：service_stable 必填，缺失 → blocked（不替数据做乐观假设）。"""
    payload_round = make_round(1, gain_last=3.0, action=None)
    del payload_round["e2e"]["service_stable"]
    root = make_run({1: payload_round})
    verdict = decision.evaluate_from_root(root, {})
    assert verdict.action == "blocked"
    joined = " ".join(verdict.derived_state["schema_errors"])
    assert "service_stable" in joined


def test_bug3_tolerates_candidates_remaining_as_list(make_run):
    """现网存在把 candidates_remaining 写成数组的产物：保留容差 + 告警。"""
    root = make_run({1: make_round(1, action=None, candidates_remaining=["a", "b"])})
    verdict = decision.evaluate_from_root(root, {})
    assert verdict.action == "continue"
    assert any("candidates_remaining" in w for w in verdict.warnings)


def test_bug3_tolerates_empty_list_as_exhausted(make_run):
    """数组写法折算长度：空数组等价于 0 → stop_exhausted。"""
    root = make_run({1: make_round(1, action=None, candidates_remaining=[])})
    verdict = decision.evaluate_from_root(root, {})
    assert verdict.action == "stop_exhausted"


def test_baseline_schema_error_blocks(make_run):
    """baseline 缺 bench_lock（口径锁定）→ blocked。"""
    baseline = make_baseline()
    del baseline["bench_lock"]
    root = make_run({1: make_round(1, action=None)}, baseline=baseline)
    verdict = decision.evaluate_from_root(root, {})
    assert verdict.action == "blocked"
    assert any("bench_lock" in err for err in verdict.derived_state["schema_errors"])


# ------------------------------------------ 池耗尽＝整体停（10-30 拍板）
#
# 拍板语义：候选池耗尽＝本轮扫描干净收工（stop_exhausted 正常终止，状态落档
# 不占卡）；「从头开始再来一轮」由外层重新起 run。修的两处「停不干净」：
# 全弃选扫描（零 E2E 轮）误报 blocked；中途池干读的是过期计数、空勘无上限。
# 两者共同根因：弃选链不落 round-N.json（aborted 轮无轮文件），产物侧判据
# 读不到真值，只能走 exhausted_entry 运行期事实注入（机器迁移历史）。


def test_exhausted_entry_zero_rounds_stops_clean(make_run):
    """全弃选扫描＝零 E2E 轮＝零 round-N.json：入口事实判 stop_exhausted 正常
    收工，而非 blocked 误报（真机 1.95 现役零 E2E 形态一旦池干即中招）。"""
    root = make_run({})  # 弃选链不落轮文件，产物侧只剩基线
    verdict = decision.evaluate_from_root(root, {}, exhausted_entry=True)
    assert verdict.action == "stop_exhausted"
    assert verdict.is_blocked is False
    assert verdict.derived_state["rounds_completed"] == 0
    assert "外层" in verdict.reason


def test_zero_rounds_without_entry_fact_stays_blocked(make_run):
    """同一语料不传入口事实＝人工补跑/旧语义：照旧 blocked——差分回归保真。"""
    root = make_run({})
    verdict = decision.evaluate_from_root(root, {})
    assert verdict.action == "blocked"
    # 旧实现同一语料同样 blocked：缺陷不在"判错"，而在停不干净＋文案指错方向
    _, payload = run_legacy(root)
    assert payload["action"] == "blocked"


def test_exhausted_entry_midway_dry_stops_instead_of_continue(make_run):
    """中途池干：上一 done 轮的 candidates_remaining 是旧池时代的过期数——
    换候选即换轮，弃选链全落 aborted 轮不进 done，旧判据读它误判 continue、
    空勘白烧无上限（done 不增 → 无进展/轮数上限永不触发）。"""
    rounds = {
        1: make_round(
            1, action="keep", candidates_remaining=2, effective_commit="c1"
        ),
        2: make_round(2, status="aborted", action=None, candidates_remaining=0),
    }
    root = make_run(rounds)
    # 修前：最新 done 轮（round-1）remaining=2 → continue——真值读不到
    assert decision.evaluate_from_root(root, {}).action == "continue"
    # 修后：入口事实优先于产物侧过期判据
    verdict = decision.evaluate_from_root(root, {}, exhausted_entry=True)
    assert verdict.action == "stop_exhausted"


def test_exhausted_entry_keeps_rollback_prefix(make_run):
    """待回退轮撞上池干：先回退再停——rollback_then_ 前缀语义照旧，
    坏改动不留在生效态上收工。"""
    rounds = {
        1: make_round(1, action="keep", effective_commit="c1"),
        2: make_round(2, gain_last=-3.0, candidates_remaining=5, action=None),
    }
    root = make_run(rounds)
    verdict = decision.evaluate_from_root(
        root, {"max_rounds": 20}, exhausted_entry=True
    )
    assert verdict.round_directive["directive"] == "rollback"
    assert verdict.action == "rollback_then_stop_exhausted"
    # 修前同一语料：remaining=5 → 先回退再续勘（过期判据）
    assert decision.evaluate_from_root(
        root, {"max_rounds": 20}
    ).action == "rollback_then_continue"


def test_exhausted_entry_does_not_override_goal(make_run):
    """优先级 ① 在 ③ 前：池干但目标已达＝成功收工 stop_goal_reached，
    不是耗尽停——池干不应吞掉已经拿到的成果。"""
    rounds = {1: make_round(1, action="keep", effective_commit="c1")}
    root = make_run(rounds)
    verdict = decision.evaluate_from_root(
        root, {"goal_throughput_pct": 1}, exhausted_entry=True
    )
    assert verdict.action == "stop_goal_reached"


def test_exhausted_entry_zero_rounds_schema_corrupt_still_blocks(make_run):
    """入口事实不是免死金牌：轮产物损坏＝真异常（[1382] 刀后由零可判轮分支的
    真损坏门承接，语义不动），照旧 blocked——干涸/继续两个出口的豁免都只认
    "轮摘要从未产出"（目录在、文件缺），不认"有轮但坏了"。"""
    root = make_run({2: None})
    verdict = decision.evaluate_from_root(root, {}, exhausted_entry=True)
    assert verdict.action == "blocked"
    # 人工补跑（无入口事实）同形：文件在而坏＝真损坏，照旧停车交人工
    assert decision.evaluate_from_root(root, {}).action == "blocked"


def _carried_round(root, no: int) -> None:
    """弃选轮的真实落盘形态：结转只写 hotspots.json，round-N.json 从不存在。"""
    d = root / f"round-{no}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "hotspots.json").write_text('{"candidates": []}', encoding="utf-8")


def test_exhausted_entry_carried_shape_stops_clean(make_run):
    """真机全弃选扫描的落盘形：每个被拒轮只有 hotspots.json、无 round-N.json。
    修前 collect 把「目录在、文件缺」与「写坏」同罪标损坏轮，前置② blocked
    抢在 done 空检查之前——整体停根本走不到；修后入口事实豁免"缺文件"。"""
    root = make_run({})
    _carried_round(root, 1)
    _carried_round(root, 2)
    # [1382] 刀改判：缺省（无入口事实）不再误拦——全轮 json_less×非干涸＝
    # continue 回流程试下一候选；"写盘被杀"与"弃选轮"盘面无法区分的残留风险
    # 由「文件在而坏仍 blocked」守（真损坏＝写盘被杀的指纹）
    assert decision.evaluate_from_root(root, {}).action == "continue"
    verdict = decision.evaluate_from_root(root, {}, exhausted_entry=True)
    assert verdict.action == "stop_exhausted"
    assert verdict.derived_state["rounds_completed"] == 0


def test_exhausted_entry_midway_carried_shape_stops(make_run):
    """中途池干真机形：E2E 轮有轮文件、其后弃选轮只有 hotspots.json——
    豁免前置②后落到候选枯竭判据，上一 done 轮的过期 remaining 不再顶门。"""
    root = make_run(
        {1: make_round(1, action="keep", candidates_remaining=2, effective_commit="c1")}
    )
    _carried_round(root, 2)
    _carried_round(root, 3)
    assert decision.evaluate_from_root(root, {}).action == "blocked"  # 修前：误拦
    verdict = decision.evaluate_from_root(root, {}, exhausted_entry=True)
    assert verdict.action == "stop_exhausted"


# ---------------------------------------- [1382] 刀：零可判轮×轮摘要从未产出
#
# 27B 实锤形态：rollback→DECIDE 回流首派 decide.evaluate，round-N.json（判定
# 阶段唯一输入）全程缺席——round-1 REJECT 负向申报出口、round-2 回退收口均
# 不经 E2E 复测，唯一写方（E2E_VALIDATE 的 report.round_summary）没跑；
# rounds_found=0、corrupt=[1,2]（全 json_less）、exhausted_entry=False。
# 修前 :419 门把「从未产出」误拦成「请补齐后重判」——补齐面不存在，
# --unblock 重读同盘必再 blocked，回流冻死。


def test_zero_done_all_json_less_continues_without_entry(make_run):
    """[1382] 本 run 形态复刻：round-1/round-2 目录在、round-N.json 全缺、
    无入口事实 → continue 回流程重采集热点试下一候选（而非 blocked 冻死）。"""
    root = make_run({})
    _carried_round(root, 1)
    _carried_round(root, 2)
    verdict = decision.evaluate_from_root(root, {})
    assert verdict.action == "continue"
    assert verdict.is_blocked is False
    assert verdict.derived_state["rounds_found"] == 0
    assert verdict.derived_state["rounds_completed"] == 0
    assert verdict.derived_state["json_less_rounds"] == [1, 2]
    assert "候选流收口形态" in verdict.reason
    assert "回流程" in verdict.reason


def test_zero_done_mixed_broken_and_json_less_stays_blocked(make_run):
    """混合形态：一轮「文件在而坏」＋一轮「目录在文件缺」、零可判轮——
    corrupt 中有非 json_less 项即真损坏在场，continue 出口不接（豁免只认
    「从未产出」不认「写了但坏」），照旧 blocked 交人工。"""
    root = make_run({1: None})
    _carried_round(root, 2)
    verdict = decision.evaluate_from_root(root, {})
    assert verdict.action == "blocked"
    assert "round-1" in verdict.reason
    # 干涸入口同形也不豁免真损坏（与零轮目录的干涸终态相对）
    assert decision.evaluate_from_root(root, {}, exhausted_entry=True).action == (
        "blocked"
    )
