"""步骤目录：handlers.py 的 AST 解析金样本与「无第二套文案」守护。

金样本钉的是「解析输出 == 规划函数的派发序」——handlers.py 重构打破
「代码书写序 = 派发序」的约定时，这里报警而不是 pane 上静默错序。
"""

from __future__ import annotations

from tuner.state.progress import build_catalog
from tuner.state.progress_catalog import parse_catalog


def _keys(phase: str) -> list[str]:
    return [item["id"] for item in build_catalog()[phase]]


def _rounds(phase: str, kind: str) -> int | None:
    item = next(x for x in build_catalog()[phase] if x["id"] == kind)
    return item["rounds"]


# ---------------------------------------------------------------- 金样本


def test_preflight_skeleton() -> None:
    assert _keys("preflight") == [
        "env.resolve",
        "env.preflight_check",
        "env.check_aisbench",
        "env.versions",
    ]


def test_baseline_skeleton() -> None:
    # 起服并入 baseline.aisbench_perf（AISBench deploy_and_eval）；env.snapshot 排在
    # perf 统计之后——它采服务常驻内存与显存，服务没起时读数无意义；两个统计
    # 步骤各只有一份聚合件，排在各自轮次之后（SDD §6.1）
    assert _keys("baseline") == [
        "baseline.aisbench_perf", "report.perf_aggregate", "env.snapshot",
        "baseline.aisbench_gpqa", "report.accuracy_aggregate", "report.baseline_summary",
    ]
    # 轮数由配置决定（盘上轮件推进），运行时由 progress.expect 预置
    assert _rounds("baseline", "baseline.aisbench_perf") is None


def test_profile_phase_has_no_skeleton() -> None:
    # 新代码 PROFILE 不再派发任务（画像采集/解析委托给 kernel agent 的
    # profile-agent 子代理），相位仅存旧 checkpoint 恢复入口——handlers.py
    # 无 _profile 规划函数，目录里没有 profile 键，checklist 恒为空
    assert "profile" not in build_catalog()


def test_close_skeleton_with_static_extra() -> None:
    # final_report 不走任务派发（_apply_decision 内联），是静态补充项
    assert _keys("close") == ["final_report", "service.stop"]


def test_initialization_has_no_steps() -> None:
    assert _keys("initialization") == []


def test_agent_phases_have_no_catalog() -> None:
    catalog = build_catalog()
    for key in ("kernel", "serving", "quant", "hyperparam"):
        assert key not in catalog


def test_every_skeleton_step_shows_the_native_kind_name() -> None:
    # 「无第二套文案」守护钉：步骤项就是任务 kind（与 WorkflowState 的
    # current_step 同一套词），没有 title/intro 文案键——中文文案层已删，
    # 这里拦住文案表的回流。
    catalog = build_catalog()
    for items in catalog.values():
        for item in items:
            assert item["id"], item
            assert "title" not in item, item
            assert "intro" not in item, item


# ---------------------------------------------------------------- 解析器行为


def test_parse_catalog_reads_source_order_not_bfs() -> None:
    # 先序 DFS 的回归钉：深层的 done 判断在浅层的 count 赋值之前（书写序），
    # ast.walk 的广度优先会按 AST 深度重排——flat 会跑到 deep 前面
    source = (
        "def _close(context):\n"
        "    if not context.done('deep.step'):\n"
        "        return [context.task('deep.step', {})]\n"
        "    total = context.count('flat.step')\n"
        "    if total < 4:\n"
        "        return [context.task('flat.step', {})]\n"
    )
    specs = parse_catalog(source)["close"]
    assert [s.kind for s in specs] == ["deep.step", "flat.step"]


def test_parse_catalog_binds_count_to_constant() -> None:
    source = (
        "LIMIT = 4\n"
        "def _close(context):\n"
        "    done = context.count('a.kind')\n"
        "    if done < LIMIT:\n"
        "        return []\n"
    )
    specs = parse_catalog(source)["close"]
    assert [(s.kind, s.rounds) for s in specs] == [("a.kind", 4)]


def test_parse_catalog_leaves_nonconstant_rounds_alone() -> None:
    # len(loads)/局部变量比较＝轮数运行时才知道（rounds=None）
    source = (
        "def _close(context):\n"
        "    done = context.count('a.kind')\n"
        "    if done < len(loads):\n"
        "        return []\n"
    )
    specs = parse_catalog(source)["close"]
    assert specs[0].rounds is None


def test_parse_catalog_ignores_nonliteral_and_foreign_calls() -> None:
    source = (
        "def _close(context):\n"
        "    context.task(name_var, {})\n"
        "    other.task('not.context', {})\n"
        "    context.task('real.kind', {})\n"
    )
    specs = parse_catalog(source)["close"]
    assert [s.kind for s in specs] == ["real.kind"]


def test_parse_catalog_warns_on_oversized_phase() -> None:
    body = "".join(
        f"    context.done('k{i}')\n" for i in range(25)
    )
    source = f"def _close(context):\n{body}"
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        catalog = parse_catalog(source)
    assert "close" not in catalog
    assert any("上限" in str(w.message) for w in caught)
