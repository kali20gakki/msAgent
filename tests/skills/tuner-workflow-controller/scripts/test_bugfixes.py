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

    12 轮已超过默认 max_rounds=10，故停止类 verdict 带 rollback 前缀——
    正是"先回退再停"的语义。
    """
    root = make_run(_twelve_rounds_last_negative())
    verdict = decision.evaluate_from_root(root, {})
    assert verdict.round_directive is not None
    assert verdict.round_directive["directive"] == "rollback"
    assert verdict.action == "rollback_then_stop_max_rounds"
    assert verdict.derived_state["rounds_completed"] == 12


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
