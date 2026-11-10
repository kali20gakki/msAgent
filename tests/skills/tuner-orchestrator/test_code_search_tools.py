"""code_search 触发通道的测试（刀B S1-9：analyst 只读源码检索面）。

覆盖 `tasks/code_search_tools.py`（触发器：ATTRIBUTION 阶段门 + 契约门 +
预算门 + 派发全链 + 幂等按 pattern+glob+树集）与 `executors/code_search.py`
（子串执行器：字面子串、黑名单目录、截断护栏、多树合并、缺席点名、全缺
environment），以及动作目录映射与 S1 dormant 契约（接线窗在 analyst 面重排
时——本文件按「通道已可构造」钉行为，RoleSpec 面在 test_agent_tools.py）。

与 caller_scan 的语义分界在本文件正面钉住：反查是**标识符边界**（`Greater`
不得命中 `GreaterOrEqual`），检索是**字面子串**（`GroupedMatmul` 命中
`GroupedMatmulV2` 是对不是错——找实现/用法时嵌在长符号里的命中也要）。
「子串不是正则」同样正面钉：正则元字符按字面匹配（regex 转义坑家族）。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, NamedTuple

import pytest

from msagent.tuner_orchestrator.executors import code_search as cs_exec
from msagent.tuner_orchestrator.executors.base import ExecutorDeps
from msagent.tuner_orchestrator.phases import model as pm
from msagent.tuner_orchestrator.policy import actions as ac
from msagent.tuner_orchestrator.resources.leases import ResourceManager
from msagent.tuner_orchestrator.state.artifacts import ArtifactStore
from msagent.tuner_orchestrator.state.store import StateStore
from msagent.tuner_orchestrator.tasks.code_search_tools import (
    CODE_SEARCH_BUDGET,
    CodeSearchTools,
)
from msagent.tuner_orchestrator.tasks.dispatcher import Dispatcher, ExecutorRegistry
from msagent.tuner_orchestrator.tasks.model import RunnerContext, Task

TERM = "GroupedMatmul"

# 触发器应答的键集：族规九键（与 caller/bound/run_test 同构）＋检索三键。
# preview 直接回传是**设计**：检索命中的是工程树公开事实不是控制面测量，防
# 自证纪律不适用（lab 输出同口径）；全量清单仍走产物（get_artifact 读）。
ANSWER_KEYS = {
    "ok",
    "status",
    "tool",
    "task_id",
    "artifacts",
    "error",
    "hint",
    "used",
    "budget",
}
PREVIEW_KEYS = {"matches", "truncated", "preview"}

# 树的源面：两处真引用＋一处长符号内嵌引用（子串语义要命中）＋黑名单目录与
# 二进制（跳过）——与 caller_scan 的树同形但断言相反：长符号算命中。
A_PY = (
    "from ops import GroupedMatmul\n"
    "\n"
    "def run(x):\n"
    "    return GroupedMatmul(x) + GroupedMatmulV2(x)\n"
)
B_PY = "out = torch.GroupedMatmul(x, y)\n"
DOT_PY = "x = a.b + 1\ny = axb\nz = Greater(a, b)\n"


# ---------------------------------------------------------------- 脚手架


def _src_tree(tmp_path: Path, name: str = "vllm-ascend") -> Path:
    """出：一棵带真引用、长符号内嵌、黑名单目录与二进制的工程树。"""
    tree = tmp_path / name
    (tree / "deep").mkdir(parents=True)
    (tree / "a.py").write_text(A_PY, encoding="utf-8")
    (tree / "deep" / "b.py").write_text(B_PY, encoding="utf-8")
    (tree / "token.py").write_text("token_bin_counts = counts[mask]\n", encoding="utf-8")
    (tree / ".git").mkdir()
    (tree / ".git" / "config").write_text(f"[core]\n{TERM}\n", encoding="utf-8")
    (tree / "__pycache__").mkdir()
    (tree / "__pycache__" / "a.pyc").write_bytes(b"\x00\x01\xcf\xff\xfe")
    (tree / "blob.bin").write_bytes(b"\x00\x01\xcf\xff\xfe")
    return tree


def _dot_tree(tmp_path: Path) -> Path:
    """出：钉「子串不是正则」的树——正则元字符形态的三行。"""
    tree = tmp_path / "regex-trap"
    tree.mkdir(parents=True)
    (tree / "dots.py").write_text(DOT_PY, encoding="utf-8")
    return tree


class _Env(NamedTuple):
    """一套可检索的环境：run 目录、状态账、派发器、依赖、树集。"""

    run_dir: Path
    store: StateStore
    dispatcher: Dispatcher
    deps: ExecutorDeps
    tree: Path


def _build_env(run_dir: Path, deps: ExecutorDeps, tree: Path) -> _Env:
    """出：注册了真 code_search 执行器的派发环境（门禁/产物登记都是真的）。

    code_search 是纯 Python 子串检索，不需要卡也不需要脚本层——真执行器直接
    接上，连执行面都是真的。
    """
    store = StateStore(run_dir, "tuner-demo")
    store.create_run(model="demo")
    registry = ExecutorRegistry()
    registry.register(
        "analysis.code_search", lambda ctx: cs_exec.run_code_search(ctx, deps)
    )
    resources = ResourceManager()
    artifacts = ArtifactStore(store.run_dir, store)
    dispatcher = Dispatcher(store.run_dir, store, resources, registry, artifacts=artifacts)
    return _Env(run_dir, store, dispatcher, deps, tree)


@pytest.fixture
def env(tmp_path: Path):
    """出：树、派发链全真的检索环境（无算子事实可摆——通道不读算子状态，
    位置由构造绑定：阶段＝ATTRIBUTION、树集＝roots）。"""
    tree = _src_tree(tmp_path)
    run_dir = tmp_path / "tuner-demo"
    (run_dir / "state").mkdir(parents=True)
    (run_dir / "round-1").mkdir(parents=True)
    deps = ExecutorDeps(run_dir=run_dir)
    instance = _build_env(run_dir, deps, tree)
    try:
        yield instance
    finally:
        instance.store.close()


def _tools(
    env: _Env,
    *,
    phase: str = pm.ATTRIBUTION,
    budget: int = CODE_SEARCH_BUDGET,
    roots: tuple[Path, ...] | None = None,
) -> CodeSearchTools:
    """出：绑定到该环境的触发器（阶段与树集随构造绑定，预算随实例走）。"""
    return CodeSearchTools(
        deps=env.deps,
        store=env.store,
        dispatcher=env.dispatcher,
        run_dir=env.run_dir,
        phase=phase,
        round_no=1,
        roots=roots if roots is not None else (env.tree,),
        budget=budget,
    )


def _refusals(env: _Env, *, reason: str) -> list[dict]:
    """出：事件流里该原因的 code_search_refused 记录（#55：拒绝也留痕）。"""
    rows = env.store.events(event_type="code_search_refused")
    return [
        row["payload"]
        for row in rows
        if row["payload"].get("reason") == reason
    ]


# ------------------------------------------------------- 执行器（子串面）


def _run_search(
    tmp_path: Path, params: dict[str, Any]
) -> tuple[Any, Path]:
    """出：``(结果, run 目录)``——不走派发直接调执行器（执行面单测）。"""
    run_dir = tmp_path / "tuner-demo"
    deps = ExecutorDeps(run_dir=run_dir)
    task = Task(task_id="t1", kind="analysis.code_search", params=params)
    result = cs_exec.run_code_search(
        RunnerContext(task=task, run_dir=run_dir, extra={}), deps
    )
    return result, run_dir


def _search_payload(run_dir: Path, result: Any) -> dict:
    """出：落盘清单的解析结果（产物面是全量清单，metrics 只是摘要）。"""
    rel = result.artifacts[0]["path"]
    return json.loads((run_dir / rel).read_text(encoding="utf-8"))


def test_search_hits_literal_substrings_including_inside_longer_symbols(tmp_path):
    """子串语义的根基：``GroupedMatmul`` 要命中 ``GroupedMatmulV2`` 里的
    内嵌引用（找实现/用法时嵌在长符号里的也是命中），这与 caller_scan 的
    标识符边界**相反且都正确**——两个通道答的是不同的问题。"""
    tree = _src_tree(tmp_path)
    result, run_dir = _run_search(
        tmp_path, {"pattern": TERM, "roots": [str(tree)]}
    )
    assert result.ok, result.error
    payload = _search_payload(run_dir, result)
    got = [(m["file"], m["line"]) for m in payload["matches"]]
    assert got == [("a.py", 1), ("a.py", 4), ("deep/b.py", 1)], got
    # 长符号里那处内嵌也在清单里——子串不是边界匹配
    assert "GroupedMatmulV2" in payload["matches"][1]["text"]
    # .git/__pycache__ 目录被剪掉、blob.bin 解不开 UTF-8 跳过：扫过三份真源码
    assert payload["stats"]["files_scanned"] == 3
    assert payload["stats"]["files_skipped"] == 1
    assert payload["stats"]["truncated"] is False


def test_the_pattern_is_a_literal_substring_not_a_regex(tmp_path):
    """正则元字符按字面匹配（regex 转义坑家族——op.accuracy 三连死的同族）：
    ``a.b`` 命中字面的 ``a.b`` 行、不得把 ``axb`` 也算命中；``Greater(``
    的括号也是字面。执行器不做任何 pattern 语法解释。"""
    tree = _dot_tree(tmp_path)
    result, run_dir = _run_search(
        tmp_path, {"pattern": "a.b", "roots": [str(tree)]}
    )
    assert result.ok, result.error
    payload = _search_payload(run_dir, result)
    assert [(m["line"], m["text"]) for m in payload["matches"]] == [(1, "x = a.b + 1")]

    result, run_dir = _run_search(
        tmp_path, {"pattern": "Greater(", "roots": [str(tree)]}
    )
    assert result.ok, result.error
    payload = _search_payload(run_dir, result)
    assert [m["text"] for m in payload["matches"]] == ["z = Greater(a, b)"]


def test_zero_matches_is_success_with_the_evidence_hint(tmp_path):
    """零命中＝成功（catalogue 条目原文：「树里没有」本身是证据）——不造
    「无结果即失败」的假象，清单照落、stats 照实。"""
    tree = _src_tree(tmp_path)
    result, run_dir = _run_search(
        tmp_path, {"pattern": "definitely_not_in_tree", "roots": [str(tree)]}
    )
    assert result.ok, result.error
    assert result.metrics["matches"] == 0
    assert result.metrics["truncated"] is False
    payload = _search_payload(run_dir, result)
    assert payload["matches"] == []
    assert payload["stats"]["matches"] == 0


def test_a_path_glob_narrows_the_scan(tmp_path):
    """path_glob 只把范围收窄（fnmatch 形、按树内相对路径）：*.cc 只扫 cc 面、
    被滤掉的文件不进 files_scanned——扫描账与命中账同源，收窄不能靠放大帽。"""
    tree = tmp_path / "mixed"
    (tree / "src").mkdir(parents=True)
    (tree / "a.py").write_text(f"out = {TERM}(x)\n", encoding="utf-8")
    (tree / "src" / "b.cc").write_text(f"out = {TERM}(y)\n", encoding="utf-8")
    result, run_dir = _run_search(
        tmp_path, {"pattern": TERM, "roots": [str(tree)], "path_glob": "*.cc"}
    )
    assert result.ok, result.error
    payload = _search_payload(run_dir, result)
    assert [m["file"] for m in payload["matches"]] == ["src/b.cc"]
    assert payload["path_glob"] == "*.cc"
    assert payload["stats"]["files_scanned"] == 1


def test_the_match_cap_truncates_and_says_so(tmp_path, monkeypatch):
    """命中护栏：清单是判读样本不是全量镜像，封顶即截断并如实标记（收窄靠
    path_glob 不靠放开帽——caller_scan 同一条纪律）。"""
    monkeypatch.setattr(cs_exec, "_CODE_SEARCH_MAX_MATCHES", 2)
    tree = _src_tree(tmp_path)
    result, run_dir = _run_search(
        tmp_path, {"pattern": TERM, "roots": [str(tree)]}
    )
    assert result.ok, result.error
    assert result.metrics["matches"] == 2
    assert result.metrics["truncated"] is True
    payload = _search_payload(run_dir, result)
    assert payload["stats"]["truncated"] is True


def test_big_files_are_skipped_by_size(tmp_path):
    """单件 1MB 帽：超者按数据/产物面跳过（计入 files_skipped）——检索的是
    源码文本面，不是给二进制大件当 grep。"""
    tree = tmp_path / "fat"
    tree.mkdir(parents=True)
    (tree / "big.dat").write_text(
        (f"{TERM}\n" * 60_000) * 2, encoding="utf-8"
    )  # > 1MB 且含上百处命中：既超件帽又超命中帽，一条用例验两面
    (tree / "small.py").write_text(f"x = {TERM}(1)\n", encoding="utf-8")
    result, run_dir = _run_search(
        tmp_path, {"pattern": TERM, "roots": [str(tree)]}
    )
    assert result.ok, result.error
    payload = _search_payload(run_dir, result)
    assert [m["file"] for m in payload["matches"]] == ["small.py"]
    assert payload["stats"]["files_skipped"] == 1


def test_two_roots_merge_and_per_root_paths_stay_relative(tmp_path):
    """多树合并：各树相对路径独立（两棵树各有 a.py 不互撞）、命中按树序
    累积；同一棵树给两遍也不重复扫（去重在契约层就做了）。"""
    tree_a = _src_tree(tmp_path, name="tree-a")
    tree_b = _src_tree(tmp_path, name="tree-b")
    result, run_dir = _run_search(
        tmp_path,
        {
            "pattern": TERM,
            "roots": [str(tree_b), str(tree_a), str(tree_a)],
        },
    )
    assert result.ok, result.error
    payload = _search_payload(run_dir, result)
    # 去重后 [tree-a, tree-b]（排序），各 3 命中（a.py×2 内嵌 + deep/b.py×1）
    assert payload["roots"] == [str(tree_a), str(tree_b)]
    files = [m["file"] for m in payload["matches"]]
    assert files == ["a.py", "a.py", "deep/b.py", "a.py", "a.py", "deep/b.py"]
    assert payload["stats"]["files_scanned"] == 6  # 两树各三份真源码


def test_a_fully_missing_root_set_fails_as_environment(tmp_path):
    """roots 全体不在盘＝environment（caller_scan 缺树同款）：接线层给的树
    一棵都不在是现场问题，不是「树里没有」——两类结论不得互相冒充。"""
    gone = str(tmp_path / "no-such-tree")
    result, _ = _run_search(
        tmp_path, {"pattern": TERM, "roots": [gone, gone + "-2"]}
    )
    assert not result.ok
    assert result.error_class == "environment"
    assert "现场问题" in result.error
    assert result.metrics["missing_roots"] == [gone, gone + "-2"]


def test_partial_missing_roots_are_named_not_hidden(tmp_path):
    """部分缺席：照扫在场树、缺席名单进 stats 与 metrics——判读的人看得见
    覆盖面，「树里没有」必须建立在知道哪些树没在场之上。"""
    tree = _src_tree(tmp_path)
    gone = str(tmp_path / "gone-tree")
    result, run_dir = _run_search(
        tmp_path, {"pattern": TERM, "roots": [str(tree), gone]}
    )
    assert result.ok, result.error
    payload = _search_payload(run_dir, result)
    assert payload["stats"]["missing_roots"] == [gone]
    assert result.metrics["missing_roots"] == [gone]
    assert payload["stats"]["matches"] == 3


def test_executor_rejects_malformed_params_as_contract(tmp_path):
    """执行器侧共用同一份校验（两套标准必漂移）：空 pattern、空 roots、空
    path_glob 都按 contract_violation 拒——触发层拦过的在这里也得拦（直接
    调用路径不经过触发器）。"""
    tree = _src_tree(tmp_path)
    for bad in (
        {"pattern": "   ", "roots": [str(tree)]},
        {"pattern": TERM, "roots": []},
        {"pattern": TERM, "roots": [str(tree)], "path_glob": "  "},
        {"pattern": TERM, "roots": "not-a-list"},
    ):
        result, _ = _run_search(tmp_path, bad)
        assert not result.ok, bad
        assert result.error_class == "contract_violation", bad


# ------------------------------------------------------- 触发通道（门面）


def test_the_full_chain_lands_the_roster_and_answers_with_previews(env):
    """全链：阶段门放行 → 真派发 → 清单落盘 → 应答带族规九键＋检索三键
    （预览直接回传、全量清单走产物）；事件 ``code_search_triggered`` 留痕
    （pattern 与树数入账）。"""
    answer = _tools(env).search(TERM)
    assert answer["ok"], answer["error"]
    assert answer["status"] == "succeeded"
    assert set(answer) == ANSWER_KEYS | PREVIEW_KEYS
    assert answer["tool"] == "code_search"
    assert answer["task_id"] == "r001-analysis.code_search-0001"
    assert answer["artifacts"] == ["code-search/r001-analysis.code_search-0001.json"]
    payload = json.loads(
        (env.run_dir / answer["artifacts"][0]).read_text(encoding="utf-8")
    )
    assert payload["pattern"] == TERM
    assert payload["stats"]["matches"] == 3
    # 预览是前几条命中（file/line/text），不是整页清单
    assert answer["matches"] == 3
    assert answer["truncated"] is False
    assert answer["preview"] == payload["matches"][:5]
    assert "get_artifact" in answer["hint"]
    events = env.store.events(event_type="code_search_triggered")
    assert events
    assert events[-1]["payload"]["pattern"] == TERM
    assert events[-1]["payload"]["roots"] == 1
    assert events[-1]["payload"]["used"] == 1
    assert answer["used"] == 1


def test_the_phase_gate_refuses_outside_attribution(env):
    """阶段门：ATTRIBUTION（归因的探索面）之外拒收，拒绝也落
    ``code_search_refused``——「证据不在渲染面＝不存在」。"""
    answer = _tools(env, phase=pm.OPERATOR_TUNING).search(TERM)
    assert answer["ok"] is False
    assert answer["status"] == "refused"
    assert "ATTRIBUTION" in answer["error"]
    assert _refusals(env, reason="phase")
    assert answer["used"] == 0
    assert set(answer) == ANSWER_KEYS


def test_contract_refusals_carry_the_rule_and_leave_a_trace(env):
    """契约门：空 pattern / 空 path_glob 按规则拒并留痕，不烧预算——agent
    改对参数即新调用。"""
    tools = _tools(env)
    for bad_pattern in ("", "   ", 12):
        answer = tools.search(bad_pattern)
        assert answer["ok"] is False, bad_pattern
        assert answer["status"] == "refused"
        assert "子串字面量" in answer["error"]
    answer = tools.search(TERM, path_glob="  ")
    assert answer["ok"] is False
    assert "path_glob" in answer["error"]
    assert _refusals(env, reason="contract")
    assert answer["used"] == 0


def test_the_budget_cap_refuses_the_next_call(env):
    """预算门：限额内换词即新任务，满了再按拒收且不派发（复用也占预算的
    对面——按都没按上就不烧）。"""
    tools = _tools(env, budget=1)
    assert tools.search(TERM)["ok"]
    second = tools.search("token_bin_counts")
    assert second["ok"] is False and second["status"] == "refused"
    assert second["used"] == 1
    assert _refusals(env, reason="budget")


def test_same_inputs_reuse_across_invocations(env):
    """幂等：同 pattern＋同树集复用旧清单（``task_reused`` 留痕）——跨实例也
    复用（agent 每次调起新实例、预算随实例，机器账幂等键说了算）；复用应答
    里产物路径与预览由触发层从盘上重建——读数的入口不因复用而消失
    （run_test/caller 同款兜底）。"""
    first = _tools(env).search(TERM)
    assert first["ok"], first["error"]
    second = _tools(env).search(TERM)
    assert second["ok"], second["error"]
    assert "复用" in second["hint"]
    assert second["artifacts"] == first["artifacts"]
    assert second["matches"] == first["matches"] == 3
    assert second["preview"] == first["preview"]
    assert second["task_id"] != first["task_id"]  # 新任务行、旧结果
    reused = env.store.events(event_type="task_reused")
    assert reused, "同 pattern 同树集该复用，而不是真跑第二次"
    assert second["used"] == 1  # 新实例的预算从零起，复用占 1


def test_root_order_and_duplicates_do_not_change_identity(env):
    """树集排序去重后进键：接线层给的顺序与重复不影响「是不是同一次检索」
    ——换了顺序就重扫一遍等于给幂等账注水。"""
    first = _tools(env).search(TERM)
    assert first["ok"], first["error"]
    second = _tools(env, roots=(env.tree, env.tree)).search(TERM)
    assert second["ok"], second["error"]
    assert "复用" in second["hint"]
    assert env.store.events(event_type="task_reused")


def test_a_new_pattern_is_a_new_task_with_its_own_roster(env):
    """换词即新任务：新任务行、新清单文件，多份清单并存互不覆写。"""
    tools = _tools(env)
    first = tools.search(TERM)
    second = tools.search("token_bin_counts")
    assert first["ok"] and second["ok"]
    assert second["task_id"] == "r001-analysis.code_search-0002"
    assert second["artifacts"] == ["code-search/r001-analysis.code_search-0002.json"]
    payload = json.loads(
        (env.run_dir / second["artifacts"][0]).read_text(encoding="utf-8")
    )
    assert payload["pattern"] == "token_bin_counts"
    assert payload["stats"]["matches"] == 1


def test_a_zero_hit_search_answers_successfully(env):
    """触发链上的零命中也走全链：清单落盘、应答 ok、hint 教「树里没有本身
    是证据」——agent 拿到的是可行动的判读指引不是含糊失败。"""
    answer = _tools(env).search("definitely_not_in_tree")
    assert answer["ok"], answer["error"]
    assert answer["matches"] == 0
    assert "树里没有" in answer["hint"]
    payload = json.loads(
        (env.run_dir / answer["artifacts"][0]).read_text(encoding="utf-8")
    )
    assert payload["stats"]["matches"] == 0


def test_a_duplicate_submit_refuses_without_burning_budget(env, monkeypatch):
    """任务行撞号（11-08 件2 的 append-only 拒收面）：不执行不烧预算，如实
    回「控制面内部异常」并留 refused 痕。"""
    monkeypatch.setattr(env.dispatcher, "submit", lambda task: False)
    answer = _tools(env).search(TERM)
    assert answer["ok"] is False
    assert answer["status"] == "refused"
    assert "撞号" in answer["error"]
    assert answer["used"] == 0
    assert _refusals(env, reason="duplicate_task_id")


def test_a_self_failure_answers_instead_of_raising(env, monkeypatch):
    """不抛异常契约：触发通道自身故障也返回结构化应答——工具面抛异常会崩掉
    整个会话（lab/caller 同款兜底）。"""
    def _boom(round_no):
        raise RuntimeError("取号失败（用例注入）")

    monkeypatch.setattr(env.store, "next_task_seq", _boom)
    answer = _tools(env).search(TERM)
    assert answer["ok"] is False
    assert answer["status"] == "error"
    assert "触发通道自身故障" in answer["error"]
    assert set(answer) == ANSWER_KEYS


def test_code_search_maps_onto_the_action_catalogue():
    """通道不造新账：``analysis.code_search`` 在动作目录里 internal-only、只在
    ATTRIBUTION——agent 无权提案它，检索是会话内工具不是可提案动作。"""
    meta = ac.action("analysis.code_search")
    assert meta is not None
    assert meta.proposable is False, "检索不可提案——执行权在会话内触发器"
    assert pm.ATTRIBUTION in meta.phase_scope
    assert not meta.requires_resources, "子串检索不要租约，别占卡"
    assert meta.action_class == "exploration"
