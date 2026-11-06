"""差分回归：新实现与**冻结的旧实现**在默认参数下逐字段一致。

两条纪律：

1. **深比较不是文本比较**——key 顺序与空白差异不判失败。
2. **预期分歧白名单**——三缺陷对应的样本新旧故意不同（那就是修复证据），
   白名单外任何字段差异算失败。
"""

from __future__ import annotations

import pytest
from conftest import make_baseline, make_round, run_legacy, run_shell

# ----------------------------------------------------------------- 样本定义


def _golden_cases() -> dict[str, dict]:
    """7 种 verdict 的覆盖样本（均为旧实现可正常处理的合法产物）。"""
    return {
        "continue_basic": {
            "rounds": {1: make_round(1, gain_last=3.0, gain_baseline=3.0, action=None)},
            "expect": "continue",
        },
        "rollback_then_continue": {
            "rounds": {
                1: make_round(1, gain_last=3.0, action="keep", effective_commit="c1"),
                2: make_round(2, gain_last=-2.0, gain_baseline=1.0, action=None),
            },
            "expect": "rollback_then_continue",
        },
        "rollback_then_stop_no_gain": {
            "rounds": {
                1: make_round(1, gain_last=1.0, gain_baseline=1.0, action="keep"),
                2: make_round(2, gain_last=1.5, gain_baseline=1.5, action="keep"),
                3: make_round(3, gain_last=-1.0, gain_baseline=0.5, action=None),
            },
            "expect": "rollback_then_stop_no_gain",
        },
        "stop_goal_reached": {
            "rounds": {
                1: make_round(
                    1,
                    gain_last=6.0,
                    gain_baseline=6.0,
                    action="keep",
                    effective_commit="c1",
                )
            },
            "expect": "stop_goal_reached",
        },
        "stop_no_gain": {
            "rounds": {
                1: make_round(1, gain_last=1.0, gain_baseline=1.0, action="keep"),
                2: make_round(2, gain_last=1.5, gain_baseline=2.5, action="keep"),
                3: make_round(3, gain_last=0.5, gain_baseline=3.0, action=None),
            },
            "expect": "stop_no_gain",
        },
        "stop_exhausted": {
            "rounds": {
                1: make_round(
                    1,
                    gain_last=3.0,
                    gain_baseline=3.0,
                    action=None,
                    candidates_remaining=0,
                )
            },
            "expect": "stop_exhausted",
        },
        "stop_max_rounds": {
            # 用 user_goal.max_rounds=3 触发上限，轮数保持个位数——
            # 避开缺陷①（≥10 轮时旧实现排序错乱）对本样本的干扰
            "rounds": {
                no: make_round(
                    no,
                    gain_last=1.0,
                    gain_baseline=1.0 + no * 0.1,
                    action="keep",
                    effective_commit=f"c{no}",
                )
                for no in range(1, 4)
            },
            "baseline": make_baseline(user_goal={"max_rounds": 3, "no_gain_rounds": 9}),
            "expect": "stop_max_rounds",
        },
        "no_gain_includes_rollback": {
            # 回退轮也计入无进展计数（现网语义）
            "rounds": {
                1: make_round(1, gain_last=1.0, gain_baseline=1.0, action="keep"),
                2: make_round(2, gain_last=-1.0, gain_baseline=0.0, action="rollback"),
                3: make_round(3, gain_last=1.2, gain_baseline=1.2, action=None),
            },
            "expect": "stop_no_gain",
        },
        "aborted_round_excluded": {
            # aborted 轮不参与收益判定
            "rounds": {
                1: make_round(1, gain_last=3.0, gain_baseline=3.0, action="keep"),
                2: make_round(2, gain_last=0.0, status="aborted", action=None),
                3: make_round(3, gain_last=3.0, gain_baseline=6.5, action=None),
            },
            "expect": "continue",
        },
        "param_layers_user_goal": {
            "rounds": {
                1: make_round(1, gain_last=1.0, gain_baseline=1.0, action="keep"),
                2: make_round(2, gain_last=1.0, gain_baseline=2.0, action=None),
            },
            "baseline": make_baseline(user_goal={"no_gain_rounds": 2}),
            "expect": "stop_no_gain",
        },
    }


GOLDEN_CASES = _golden_cases()


def _normalize(payload: dict) -> dict:
    """抹掉与判定无关的差异（告警列表为新实现新增的附加信息）。"""
    cleaned = {k: v for k, v in payload.items() if k != "warnings"}
    # max_rounds 缺省分歧＝11-06 用户直令（skill 模式停止条件对齐、不擅自加轮数
    # 上限）：新实现三层缺省 None（不设上限），冻结旧实现仍是 10——这是**有意**
    # 分歧（与 warnings 同类的附加面），不参与逐字段比对；显式配了上限的样本
    # 两侧行为一致，仍受比对保护。
    derived = cleaned.get("derived_state")
    if isinstance(derived, dict) and "max_rounds" in derived:
        cleaned = {
            **cleaned,
            "derived_state": {
                k: v for k, v in derived.items() if k != "max_rounds"
            },
        }
    return cleaned


def _require_verdict(payload: dict, who: str, case_name: str) -> dict:
    """守卫"空对空"假通过：拿不到 verdict 时立刻失败并暴露 stderr。

    没有这道守卫，环境问题（子进程输出被 IDE 钩子接管）会让两侧都是空 dict，
    差分断言 ``{} == {}`` 照常通过——测试全绿但什么都没比较。
    """
    if "action" not in payload:
        pytest.fail(
            f"{case_name}: {who} 未产出 verdict（payload={payload!r}）——"
            "通常是子进程输出未被取到，先看其中的 _stderr"
        )
    return payload


# ----------------------------------------------------------------- 差分测试


@pytest.mark.parametrize("case_name", sorted(GOLDEN_CASES))
def test_new_matches_legacy(case_name, make_run):
    """默认参数下，新旧实现输出逐字段一致。"""
    case = GOLDEN_CASES[case_name]
    kwargs = {"baseline": case["baseline"]} if "baseline" in case else {}
    root = make_run(case["rounds"], **kwargs)

    rc_old, out_old = run_legacy(root)
    rc_new, out_new = run_shell(root)

    _require_verdict(out_old, "旧实现", case_name)
    _require_verdict(out_new, "新实现", case_name)
    assert rc_old == rc_new, f"{case_name}: 退出码不一致"
    assert _normalize(out_old) == _normalize(out_new), (
        f"{case_name}: verdict 字段不一致"
    )


@pytest.mark.parametrize("case_name", sorted(GOLDEN_CASES))
def test_expected_verdict(case_name, make_run):
    """样本本身的 verdict 符合预期（防止样本构造失真导致差分测试空转）。"""
    case = GOLDEN_CASES[case_name]
    kwargs = {"baseline": case["baseline"]} if "baseline" in case else {}
    root = make_run(case["rounds"], **kwargs)
    _, payload = run_shell(root)
    assert payload["action"] == case["expect"], f"{case_name}: 期望 {case['expect']}"


# ------------------------------------------------- 预期分歧白名单（修复证据）

DIVERGENCE_WHITELIST = {
    "sort_bug": "缺陷①：旧实现字符串排序误判最新轮；新实现按数字排序",
    "sort_bug_directive": "缺陷①：排序错乱使旧实现把非待决轮当最新轮，不生成 round_directive",
    "blocked_detail": "缺陷③：新实现 blocked 时附 schema_errors 字段级定位，旧实现仅给一句话",
    "corrupt_latest": "缺陷②：旧实现静默用旧轮顶替；新实现 blocked",
    "type_error": "缺陷③：旧实现 TypeError 崩溃；新实现 blocked 并指明字段",
    "missing_candidates": "缺陷③：旧实现 exhausted 永不触发；新实现 blocked",
}


def test_whitelist_documents_every_divergence():
    """白名单必须为每条分歧给出修复说明——分歧不是副作用，是交付物。"""
    assert len(DIVERGENCE_WHITELIST) == 6
    for name, note in DIVERGENCE_WHITELIST.items():
        assert "缺陷" in note, f"{name} 缺少修复说明"


@pytest.mark.parametrize("case_name", sorted(DIVERGENCE_WHITELIST))
def test_whitelisted_cases_do_diverge(case_name, make_run):
    """白名单样本必须**确实**产生分歧（否则说明缺陷未被修复或样本失效）。"""
    builders = {
        "sort_bug": lambda: {
            **{
                no: make_round(
                    no,
                    gain_last=3.0,
                    gain_baseline=3.0,
                    action="keep",
                    effective_commit=f"c{no}",
                )
                for no in range(1, 12)
            },
            12: make_round(12, gain_last=-3.0, gain_baseline=0.5, action=None),
        },
        "corrupt_latest": lambda: {
            1: make_round(1, gain_last=3.0, action="keep", effective_commit="c1"),
            2: None,
        },
        "type_error": lambda: {1: _round_with_string_gain()},
        "missing_candidates": lambda: {1: _round_without_candidates()},
        "sort_bug_directive": lambda: {
            **{
                no: make_round(
                    no,
                    gain_last=3.0,
                    gain_baseline=3.0 + no * 0.1,
                    action="keep",
                    effective_commit=f"c{no}",
                )
                for no in range(1, 10)
            },
            10: make_round(10, gain_last=3.0, gain_baseline=4.0, action=None),
        },
        "blocked_detail": dict,
    }
    root = make_run(builders[case_name]())
    rc_old, out_old = run_legacy(root)
    rc_new, out_new = run_shell(root)
    # 守卫"空对空"：两侧都拿不到 verdict 时，"分歧"断言会因环境问题而误判。
    # `blocked_detail`（空产物）两侧均为 blocked，新实现才带 schema_errors，故只要求
    # 至少一侧产出了 verdict。
    assert "action" in out_old or "action" in out_new, (
        f"{case_name}: 两侧均未产出 verdict（old={out_old!r} new={out_new!r}）——"
        "环境问题而非缺陷证据"
    )
    assert (rc_old, _normalize(out_old)) != (rc_new, _normalize(out_new)), (
        f"{case_name} 未产生分歧，缺陷可能未修复"
    )


def _round_with_string_gain() -> dict:
    """出：收益字段被写成字符串 "3.5" 的轮次产物。

    上游脚本以字符串写出数值字段的情形确有发生，用于验证两版实现对此的处置一致。
    """
    payload = make_round(1, action=None)
    payload["e2e"]["gain_vs_last_effective_pct"] = "3.5"
    return payload


def _round_without_candidates() -> dict:
    """出：缺少候选池剩余量字段的轮次产物。

    该字段缺失时无法判断候选是否耗尽，用于验证两版实现对缺字段的处置一致。
    """
    payload = make_round(1, action=None)
    del payload["candidates_remaining"]
    return payload
