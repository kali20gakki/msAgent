"""测四件事：字段校验、新开关、纯函数性、CLI 契约。

1. **字段校验对不对** —— round-N.json 字段写错时（类型不对 / 值不在词表 /
   该填没填），能否准确指出是哪个字段错。

2. **两个新开关有无副作用** —— P0 新增 ``keep_threshold_mode`` 与
   ``needs_review_policy``，**默认关闭时行为必须与改造前一致**。

3. **``evaluate()`` 真的没读文件** —— 它必须是纯计算函数（P1 的"判定可重放"
   依赖这一点）。验证手段：把 ``open`` 换成"一调用就报错"再跑一遍。

4. **命令行还能照老样子用** —— 参数、``--output``、退出码未变，换目录也能跑。

前两组测"判得对不对"，后两组测"能不能被信任和复用"。
全部为文件级操作（产物目录由 ``conftest.make_run`` 生成），不依赖 NPU。
"""

from __future__ import annotations

import builtins
import json
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import SHELL_SCRIPT, make_baseline, make_round, run_shell

from msagent.tuner_orchestrator.state import decision, schema

# ----------------------------------------------------------------- schema


def test_bool_is_not_accepted_as_number():
    """bool 是 int 子类，但 True 不得当成数值通过校验。"""
    payload = make_round(1)
    payload["e2e"]["throughput_median"] = True
    errors, _ = schema.validate_round(payload, path="round-1/round-1.json", round_no=1)
    assert any(err.field == "e2e.throughput_median" for err in errors)


def test_round_number_must_match_directory():
    """round 字段与目录名须一致——防止产物被错位复制到别的轮目录。"""
    payload = make_round(2)
    errors, _ = schema.validate_round(payload, path="round-1/round-1.json", round_no=1)
    assert any("不一致" in err.message for err in errors)


def test_status_vocabulary_enforced():
    """status 只能是 active / aborted。"""
    payload = make_round(1, status="done")
    errors, _ = schema.validate_round(payload, path="round-1/round-1.json", round_no=1)
    assert any(err.field == "status" for err in errors)


def test_action_vocabulary_allows_null_and_three_values():
    """action 合法取值：null（待判定）+ keep / rollback / needs_review 三值。"""
    for action in (None, "keep", "rollback", "needs_review"):
        payload = make_round(1, action=action)
        errors, _ = schema.validate_round(
            payload, path="round-1/round-1.json", round_no=1
        )
        assert not errors, f"action={action!r} 应合法"
    payload = make_round(1, action="merge")
    errors, _ = schema.validate_round(payload, path="round-1/round-1.json", round_no=1)
    assert any(err.field == "action" for err in errors)


def test_comparable_must_be_bool_when_present():
    """comparable 可选，但给出时必须是布尔——它是"不计收益"的判据。"""
    payload = make_round(1)
    payload["e2e"]["comparable"] = "yes"
    errors, _ = schema.validate_round(payload, path="round-1/round-1.json", round_no=1)
    assert any(err.field == "e2e.comparable" for err in errors)


def test_normalize_candidates_remaining():
    """候选数归一化：整数直接用；数组折算长度（兼容现网写法）；字符串与 bool 拒收。"""
    assert schema.normalize_candidates_remaining(3) == (3, None)
    value, warning = schema.normalize_candidates_remaining(["a", "b"])
    assert value == 2 and warning is not None
    assert schema.normalize_candidates_remaining("3")[0] is None
    assert schema.normalize_candidates_remaining(True)[0] is None  # bool 不是计数


def test_baseline_requires_throughput_and_bench_lock():
    """baseline 必须有吞吐基准与口径锁定，否则无从比较。"""
    errors = schema.validate_baseline({}, path="baseline/baseline.json")
    fields = {err.field for err in errors}
    assert {"throughput_median", "bench_lock"} <= fields


# ----------------------------------------------------------------- 开关


def test_default_mode_is_fixed_and_matches_legacy_threshold(make_run):
    """默认 fixed：阈值为 no_gain_pct（2%），行为与现网一致。"""
    root = make_run(
        {
            1: make_round(1, gain_last=1.5, gain_baseline=1.5, action="keep"),
            2: make_round(2, gain_last=1.5, gain_baseline=3.0, action="keep"),
            3: make_round(3, gain_last=1.5, gain_baseline=4.5, action=None),
        }
    )
    verdict = decision.evaluate_from_root(root, {})
    # 1.5% ≤ 2% 连续 3 轮 → stop_no_gain
    assert verdict.action == "stop_no_gain"
    assert "keep_threshold_mode" not in verdict.derived_state


def test_decaying_mode_lowers_threshold_in_late_rounds(make_run):
    """decaying：第 3 轮阈值 0.4%，1.5% 的增量不再算"无进展"。"""
    root = make_run(
        {
            1: make_round(1, gain_last=1.5, gain_baseline=1.5, action="keep"),
            2: make_round(2, gain_last=1.5, gain_baseline=3.0, action="keep"),
            3: make_round(3, gain_last=1.5, gain_baseline=4.5, action=None),
        }
    )
    verdict = decision.evaluate_from_root(root, {"keep_threshold_mode": "decaying"})
    assert verdict.action == "continue"
    assert verdict.derived_state["keep_threshold_mode"] == "decaying"


def test_decaying_threshold_values():
    """衰减阈值数值：0.1 + 0.9/N。"""
    assert decision.decaying_keep_threshold_pct(1) == pytest.approx(1.0)
    assert decision.decaying_keep_threshold_pct(2) == pytest.approx(0.55)
    assert decision.decaying_keep_threshold_pct(3) == pytest.approx(0.4)
    assert decision.decaying_keep_threshold_pct(10) == pytest.approx(0.19)


def test_incomparable_round_is_fail_closed(make_run):
    """comparable=false：读数整体不作数——④ 拍板后不再按 rollback 路由（不可比
    先于回退判据：gain/precision/stability 与 comparable 同源，读数不可信时
    「回退」也是在替不可信数据做决定），转 needs_review→BLOCKED_ENV 停泊，
    理好现场 resume 重测同一改动（fail-closed 语义不变：停住，不带病推进）。"""
    root = make_run({1: make_round(1, gain_last=3.0, action=None, comparable=False)})
    verdict = decision.evaluate_from_root(root, {})
    assert verdict.round_directive["directive"] == "needs_review"
    assert verdict.action == "blocked"
    assert verdict.derived_state["blocked_reason"] == "BLOCKED_ENV"
    assert verdict.derived_state["comparable"] is False


def test_needs_review_policy_keep(make_run):
    """needs_review_policy=keep：旋钮保留解析、不再路由（④ 拍板）——不可比一律
    needs_review→BLOCKED_ENV，配 keep 不再意味着「保留后继续」（那会在生效态
    留下收益未经证实的改动，还把数据说不清静默记成一次 keep）。"""
    root = make_run({1: make_round(1, gain_last=3.0, action=None, comparable=False)})
    verdict = decision.evaluate_from_root(root, {"needs_review_policy": "keep"})
    assert verdict.round_directive["directive"] == "needs_review"
    assert verdict.action == "blocked"
    assert verdict.derived_state["blocked_reason"] == "BLOCKED_ENV"
    assert verdict.derived_state["comparable"] is False


def test_switches_from_user_goal(make_run):
    """开关同样支持从 baseline.json 的 user_goal 读取（三层解析第二层）。

    ④ 拍板后 needs_review_policy 不再路由——原断言「user_goal 配 keep →
    directive=keep」钉的是已删的 keep-continue 分支；改用仍可观测的
    keep_threshold_mode 证第二层解析在生效。"""
    root = make_run(
        {
            1: make_round(1, gain_last=1.5, gain_baseline=1.5, action="keep"),
            2: make_round(2, gain_last=1.5, gain_baseline=3.0, action="keep"),
            3: make_round(3, gain_last=1.5, gain_baseline=4.5, action=None),
        },
        baseline=make_baseline(user_goal={"keep_threshold_mode": "decaying"}),
    )
    verdict = decision.evaluate_from_root(root, {})
    assert verdict.derived_state["keep_threshold_mode"] == "decaying"
    assert verdict.action == "continue"


def test_cli_overrides_user_goal(make_run):
    """CLI 显式参数覆盖 user_goal（三层解析第一层）。"""
    root = make_run(
        {
            1: make_round(1, gain_last=1.0, gain_baseline=1.0, action="keep"),
            2: make_round(2, gain_last=1.0, gain_baseline=2.0, action=None),
        },
        baseline=make_baseline(user_goal={"no_gain_rounds": 2}),
    )
    assert decision.evaluate_from_root(root, {}).action == "stop_no_gain"
    assert decision.evaluate_from_root(root, {"no_gain_rounds": 5}).action == "continue"


def test_invalid_switch_value_falls_back_to_default(make_run):
    """开关填了非法值时回落默认，不因配置笔误使判定崩溃。"""
    root = make_run({1: make_round(1, gain_last=3.0, action=None)})
    verdict = decision.evaluate_from_root(root, {"keep_threshold_mode": "bogus"})
    assert verdict.action == "continue"  # 回落 fixed，不崩溃


# ----------------------------------------------------- 纯函数性 / 幂等


def test_evaluate_performs_no_io(make_run, monkeypatch):
    """evaluate() 必须无 IO——这是 P1"迁移可重放"契约的地基。"""
    root = make_run({1: make_round(1, gain_last=3.0, action=None)})
    inputs = decision.collect(root, {})

    def _boom(*args, **kwargs):  # pragma: no cover - 只为断言不被调用
        raise AssertionError("evaluate() 不得执行任何 IO")

    monkeypatch.setattr(builtins, "open", _boom)
    monkeypatch.setattr(Path, "read_text", _boom)
    verdict = decision.evaluate(inputs)
    assert verdict.action == "continue"


def test_evaluate_is_idempotent(make_run):
    """同一输入两次判定结果完全相同。"""
    root = make_run({1: make_round(1, gain_last=3.0, action=None)})
    inputs = decision.collect(root, {})
    assert decision.evaluate(inputs).as_dict() == decision.evaluate(inputs).as_dict()


def test_eval_inputs_are_frozen(make_run):
    """判定输入不可改——冻结后才能作为"可重放"的证据。"""
    root = make_run({1: make_round(1, gain_last=3.0, action=None)})
    inputs = decision.collect(root, {})
    with pytest.raises(AttributeError):
        inputs.baseline = {}  # type: ignore[misc]


# ----------------------------------------------------------------- CLI 兼容


def test_cli_accepts_all_legacy_flags(make_run):
    """五个历史参数全部可用，且确实生效（断言落到 derived_state）。"""
    root = make_run({1: make_round(1, gain_last=3.0, action=None)})
    rc, payload = run_shell(
        root,
        "--max-rounds",
        "20",
        "--goal-throughput-pct",
        "8",
        "--no-gain-pct",
        "1",
        "--no-gain-rounds",
        "4",
    )
    assert rc == 0
    assert payload["derived_state"]["max_rounds"] == 20
    assert payload["derived_state"]["user_goal_pct"] == 8


def test_cli_output_file_matches_library_verdict(make_run, tmp_path):
    """``--output`` 落盘的内容 == 判定库直接算出的 verdict。

    不与 ``run_shell`` 的返回值比对——后者已优先从同一个文件读取，比了恒真。
    与库结果比才真正覆盖"壳子不改写判定结论"这条契约。
    """
    root = make_run({1: make_round(1, gain_last=3.0, action=None)})
    out = tmp_path / "verdict.json"
    rc, _ = run_shell(root, "--output", str(out))
    assert rc == 0

    on_disk = json.loads(out.read_text(encoding="utf-8"))
    expected = decision.evaluate_from_root(root, {}).as_dict()
    assert on_disk == expected


def test_cli_stdout_matches_output_file(make_run, tmp_path):
    """stdout 与 ``--output`` 落盘内容一致（CLI 契约：两路输出同源）。

    直接起子进程取 stdout——某些环境（IDE 注入接管 stdout 的钩子）下管道拿不到
    输出，此时跳过而非失败：该场景由上一个用例从落盘侧覆盖。
    """
    root = make_run({1: make_round(1, gain_last=3.0, action=None)})
    out = tmp_path / "verdict.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(SHELL_SCRIPT),
            "--root",
            str(root),
            "--output",
            str(out),
        ],
        check=False,
        capture_output=True,
        text=True,
        # 父进程 pytest 以 -X utf8 跑、subprocess text=True 默认随之 UTF-8；
        # 子进程（无 -X utf8）在 Windows 输出走 locale（GBK）——错配会炸
        # reader 线程、stdout 成 None，曾伪装成「stdout 不可捕获」静默 skip
        # （假 skip 实锤）。encoding="locale" 让两侧对齐：Windows＝GBK、
        # Linux＝UTF-8；中文断言面必须解出真值（utf-8+replace 会 mojibake）
        encoding="locale",
        errors="replace",
        timeout=120,
    )
    assert proc.returncode == 0
    stdout = (proc.stdout or "").strip()
    if not stdout:
        pytest.skip("本环境下子进程 stdout 不可捕获（已由落盘侧用例覆盖）")
    assert json.loads(stdout) == json.loads(out.read_text(encoding="utf-8"))


def test_cli_exit_code_zero_for_non_blocked(make_run):
    """非 blocked 返回 0（blocked 返回 2 的用例在 test_bugfixes.py）。"""
    root = make_run({1: make_round(1, gain_last=3.0, action=None)})
    rc, _ = run_shell(root)
    assert rc == 0


def test_cli_runs_from_arbitrary_cwd(make_run, tmp_path):
    """壳子不依赖 cwd：以绝对路径在任意目录执行均可正常判定。

    壳子以标准方式 ``from msagent.tuner_orchestrator... import``（与 ``tests/ut``
    下各测试一致），msagent 可导入即可运行——无 ``sys.path`` 自举逻辑。
    """
    root = make_run({1: make_round(1, gain_last=3.0, action=None)})
    env_cwd = tmp_path / "elsewhere"
    env_cwd.mkdir()
    rc, payload = run_shell(root, cwd=env_cwd)
    assert rc == 0
    assert payload["action"] == "continue"


def test_cli_reports_clear_error_when_package_missing(make_run):
    """msagent 不可导入时给出明确的安装指引，而非 ModuleNotFoundError 堆栈。

    用 ``-S -E`` 隔离：``-S`` 跳过 site 模块（屏蔽已安装的 msagent，覆盖
    ``PYTHONPATH`` 做不到这点——site-packages 不受其影响），``-E`` 忽略环境变量
    （屏蔽源码树注入）。两者合起来才真的让 msagent 不可导入。
    """
    root = make_run({1: make_round(1, gain_last=3.0, action=None)})
    proc = subprocess.run(
        [sys.executable, "-S", "-E", str(SHELL_SCRIPT), "--root", str(root)],
        check=False,
        capture_output=True,
        text=True,
        # 同 stdout 用例：-S -E 子进程在 Windows 输出走 locale（GBK），父进程
        # -X utf8 默认错配会炸 reader 线程、stderr 整体成 None（本测试败因
        # 实锤）；encoding="locale" 两侧对齐、断言面（纯 ASCII）双平台一致
        encoding="locale",
        errors="replace",
        timeout=120,
    )
    assert proc.returncode != 0
    assert "pip install -e ." in proc.stderr
