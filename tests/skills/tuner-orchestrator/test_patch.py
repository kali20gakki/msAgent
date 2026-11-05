"""工作树护栏与 patch 生成/应用/撤销的用例。

**用真 git 仓而不是假执行器。** 这组用例要验的恰恰是 git 自己的行为——主工作树与
副本怎么区分、`git diff` 含不含未跟踪文件、`--check` 失败时工作树有没有被动过。
把 git 换成假的，验的就只是我对 git 的想象，而今天这一整轮排查正是因为"想象的那份"
和"实际跑的那份"不是一回事。

按计划文档给批次 4 的顺序：**先验撤销，再验应用**。先有收拾现场的能力，再做会弄脏
现场的事；反过来的话，一旦应用出问题，现场就脏在一个还没有工具去清的状态上。
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from msagent.tuner_orchestrator.executors import patch as pt
from msagent.tuner_orchestrator.executors.base import ExecutorDeps

pytestmark = pytest.mark.skipif(
    shutil.which("git") is None, reason="本机没有 git，这组用例要验 git 的真实行为"
)


def _git(cwd: Path, *args: str) -> None:
    """入：``cwd`` 工作目录、``args`` git 参数。出：无（失败即抛）。"""
    subprocess.run(
        [
            "git",
            "-c",
            "user.email=t@example.com",
            "-c",
            "user.name=t",
            "-c",
            "commit.gpgsign=false",
            *args,
        ],
        cwd=cwd,
        check=True,
        capture_output=True,
    )


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """出：一个有一次提交、工作树干净的 git 仓。"""
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q", "-b", "main")
    (root / "kernel.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    (root / "keep.txt").write_text("别人的东西\n", encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "init")
    return root


@pytest.fixture
def deps(tmp_path: Path) -> ExecutorDeps:
    """出：接真 ScriptRunner 的执行器依赖（run 目录另开，不与代码仓混）。"""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    return ExecutorDeps(run_dir=run_dir)


# ---------------------------------------------------------------- 身份判定


def test_classify_main_worktree(deps, repo):
    """真实工程仓判为主工作树。"""
    kind, root = pt.classify_tree(deps, repo)
    assert kind == pt.TREE_MAIN
    assert Path(root).resolve() == repo.resolve()


def test_classify_linked_worktree(deps, repo, tmp_path):
    """``git worktree add`` 建出的副本判为 linked。

    判据是 ``--absolute-git-dir`` 与 ``--git-common-dir`` 是否相同，用的是 git 自己的
    事实，而不是"路径里有没有 worktree 字样"那种约定。
    """
    copy = tmp_path / "copy"
    _git(repo, "worktree", "add", "--detach", str(copy), "HEAD")
    kind, root = pt.classify_tree(deps, copy)
    assert kind == pt.TREE_LINKED
    assert Path(root).resolve() == copy.resolve()


def test_classify_non_git_directory(deps, tmp_path):
    """普通目录判 not_git——此类目录没有自带撤销能力，处置与"路径算错"不同。"""
    plain = tmp_path / "plain"
    plain.mkdir()
    kind, detail = pt.classify_tree(deps, plain)
    assert kind == pt.TREE_NOT_GIT
    assert detail


def test_classify_missing_directory(deps, tmp_path):
    """路径不存在单列：那是上游事实有问题，不是"这里没有版本控制"。"""
    kind, detail = pt.classify_tree(deps, tmp_path / "nope")
    assert kind == pt.TREE_MISSING
    assert "不存在" in detail


def test_classify_subdirectory_resolves_to_the_root(deps, repo):
    """传子目录时解析到工作树根——git 自己会往上找，我们要和它一致。"""
    nested = repo / "pkg" / "deep"
    nested.mkdir(parents=True)
    kind, root = pt.classify_tree(deps, nested)
    assert kind == pt.TREE_MAIN
    assert Path(root).resolve() == repo.resolve()


# ---------------------------------------------------------------- 状态


def test_status_of_a_clean_tree(deps, repo):
    status = pt.tree_status(deps, repo)
    assert status.kind == pt.TREE_MAIN
    assert not status.dirty
    assert status.modified == [] and status.untracked == []


def test_status_separates_modified_from_untracked(deps, repo):
    """已跟踪改动与未跟踪文件要分开——后者不进 ``git diff``，混在一起会漏掉新增。"""
    (repo / "kernel.py").write_text("def f():\n    return 2\n", encoding="utf-8")
    (repo / "new_kernel.py").write_text("x = 1\n", encoding="utf-8")
    status = pt.tree_status(deps, repo)
    assert status.modified == ["kernel.py"]
    assert status.untracked == ["new_kernel.py"]
    assert status.dirty


def test_status_takes_the_new_name_of_a_rename(deps, repo):
    """重命名行取 ``->`` 右侧——那才是现在磁盘上的路径。"""
    _git(repo, "mv", "kernel.py", "renamed.py")
    status = pt.tree_status(deps, repo)
    assert "renamed.py" in status.modified
    assert "kernel.py" not in status.modified


# ---------------------------------------------------------------- 撤销（先验）


def test_revert_refuses_main_worktree_by_default(deps, repo):
    """**默认不碰主工作树。** 要动真实工程仓必须显式声明，不能靠默认值滑进去。"""
    (repo / "kernel.py").write_text("坏改动\n", encoding="utf-8")
    ok, detail = pt.revert_tree(deps, repo)
    assert ok is False
    assert "只允许副本" in detail
    assert (repo / "kernel.py").read_text(encoding="utf-8") == "坏改动\n", (
        "被拒的撤销不该已经动过文件"
    )


def test_revert_main_requires_a_declared_root(deps, repo):
    """声明了范围还要给 declared_root——它是"路径有没有算错"的核对项。"""
    ok, detail = pt.revert_tree(deps, repo, scope=pt.SCOPE_DECLARED_MAIN)
    assert ok is False
    assert "declared_root" in detail


def test_revert_refuses_when_declared_root_disagrees(deps, repo, tmp_path):
    """声明的根与实际解析出的根不一致即拒绝。

    挡的正是今天那轮排查的形状：代码在位、唯一、正确，而作用在了另一份东西上。
    """
    (repo / "kernel.py").write_text("坏改动\n", encoding="utf-8")
    ok, detail = pt.revert_tree(
        deps,
        repo,
        scope=pt.SCOPE_DECLARED_MAIN,
        declared_root=tmp_path / "another-repo",
    )
    assert ok is False
    assert "不一致" in detail
    assert (repo / "kernel.py").read_text(encoding="utf-8") == "坏改动\n"


def test_revert_main_restores_tracked_files(deps, repo):
    """声明齐备时主工作树上的已跟踪改动被丢弃。"""
    (repo / "kernel.py").write_text("坏改动\n", encoding="utf-8")
    ok, _ = pt.revert_tree(
        deps, repo, scope=pt.SCOPE_DECLARED_MAIN, declared_root=repo
    )
    assert ok
    assert (repo / "kernel.py").read_text(encoding="utf-8") == "def f():\n    return 1\n"


def test_revert_main_only_deletes_files_it_was_told_it_created(deps, repo):
    """**主工作树上禁止宽扫。** 只删名单里的，别人的未跟踪文件一个不动。

    这与"禁止 `pkill -f` 扫杀"是同一条纪律：共享的现场上只能动你确知是自己造出来的
    东西，而"看起来像是我造的"不算确知。
    """
    (repo / "mine.py").write_text("本轮新建\n", encoding="utf-8")
    (repo / "theirs.log").write_text("别人的未跟踪文件\n", encoding="utf-8")
    ok, detail = pt.revert_tree(
        deps,
        repo,
        scope=pt.SCOPE_DECLARED_MAIN,
        declared_root=repo,
        created=["mine.py"],
    )
    assert ok
    assert not (repo / "mine.py").exists()
    assert (repo / "theirs.log").exists(), "不在名单里的未跟踪文件必须留着"
    assert "未动" in detail, "剩下的未跟踪文件要如实说出来，不能假装干净"


def _porcelain(cwd: Path) -> str:
    """入：``cwd`` git 仓。出：``git status --porcelain`` 原文（验索引态用）。"""
    done = subprocess.run(
        ["git", "-C", str(cwd), "status", "--porcelain"],
        capture_output=True,
        text=True,
        check=True,
    )
    return done.stdout


# ------------------------------------------- 撤销（第三格：staged 态，11-05 刀）


def test_revert_tree_discards_staged_new_file_with_its_index_entry(deps, repo):
    """名单里的新文件被 agent ``git add`` 进索引（``A`` 态）＝回退矩阵第三格
    （真机 1.95 round-4 ROLLBACK 0024 三连熔断）：``checkout -- .`` 恢复的是
    索引版、文件就是索引内容本身→原样落回；按名单只 ``unlink`` 又留 ``AD``
    残页（仍计入 modified）→复验永远判"仍有已跟踪改动未恢复"。须连索引一并
    摘除——删完 porcelain 全清才算真恢复。
    """
    (repo / "mine.py").write_text("本轮新建\n", encoding="utf-8")
    _git(repo, "add", "mine.py")
    ok, detail = pt.revert_tree(
        deps,
        repo,
        scope=pt.SCOPE_DECLARED_MAIN,
        declared_root=repo,
        created=["mine.py"],
    )
    assert ok, detail
    assert not (repo / "mine.py").exists()
    assert _porcelain(repo).strip() == "", (
        "索引残页（AD 态）仍计入 modified——复验会判未恢复，这就是三连熔断的形状"
    )
    assert "连索引" in detail, "staged 摘除数要进说明：排障区分「名单没删掉」与「索引残留」"


def test_revert_tree_sweeps_staged_new_files_blind_to_the_created_list(deps, repo):
    """名单外（存盘字段收获不到）的 staged 新文件由 git 真态动态扫摘除——
    真机 1.95 round-4 的形状：agent 先 ``git add`` 再让 op.edit 取 diff，
    新文件进了索引与 diff、``untracked_not_in_diff`` 写不出来，edit.json 无
    此键＝名单空。若只信名单，A 态条目会永远卡在索引里（``checkout -- .``
    从索引落回）→复验三连熔断。归因论证：基线门验过树净，索引里冒出的新
    条目只能来自本会话——与 ``checkout -- .`` 无差别回退名单外已跟踪改动
    同一条"恢复到基线"原则；不可归因的 ``??`` bystander 才是宽扫禁区。
    """
    (repo / "staged_blind.py").write_text("agent 暂存的新建\n", encoding="utf-8")
    _git(repo, "add", "staged_blind.py")
    ok, detail = pt.revert_tree(
        deps,
        repo,
        scope=pt.SCOPE_DECLARED_MAIN,
        declared_root=repo,
        created=None,
    )
    assert ok, detail
    assert not (repo / "staged_blind.py").exists(), (
        "名单外的 staged 新文件必须被动态扫摘除——它就是本轮编辑本体"
    )
    assert _porcelain(repo).strip() == ""
    assert "动态摘除" in detail and "staged_blind.py" in detail, (
        "动态摘除名单要进说明——排障要能区分「名单删的」与「真态扫的」"
    )


def test_revert_tree_sweeps_intent_to_add_entry_with_no_list_entry(deps, repo):
    """intent-to-add（``git add -N``、`` A`` 码）同属索引新条目家族：动态扫
    摘除后 porcelain 全清——这形态连 ``_discard_created`` 的旧分派都会漏
    （leading space 使 ``startswith("A")`` 不命中、落到 checkout HEAD 分支
    报 pathspec 错），四形态实证矩阵里它单独占一格。
    """
    (repo / "ita.py").write_text("intent to add\n", encoding="utf-8")
    _git(repo, "add", "-N", "ita.py")
    ok, detail = pt.revert_tree(
        deps,
        repo,
        scope=pt.SCOPE_DECLARED_MAIN,
        declared_root=repo,
        created=None,
    )
    assert ok, detail
    assert not (repo / "ita.py").exists()
    assert _porcelain(repo).strip() == ""
    assert "动态摘除" in detail


def test_revert_tree_sweep_spares_untracked_bystanders(deps, repo):
    """动态扫只摘索引新条目：``??`` bystander 不可归因（树上有手、别人的工
    作都可能放过未跟踪文件），一概不碰、留在 leftover 报告里——宽扫禁区与
    A 家族摘除是分层的两条纪律。
    """
    (repo / "staged.py").write_text("会话内暂存\n", encoding="utf-8")
    _git(repo, "add", "staged.py")
    (repo / "theirs.log").write_text("别人的东西\n", encoding="utf-8")
    ok, detail = pt.revert_tree(
        deps,
        repo,
        scope=pt.SCOPE_DECLARED_MAIN,
        declared_root=repo,
        created=None,
    )
    assert ok, detail
    assert not (repo / "staged.py").exists()
    assert (repo / "theirs.log").exists(), "?? bystander 必须留着"
    assert "非本轮所建，未动" in detail, "剩下的未跟踪文件要如实说出来"


def test_revert_tree_restores_staged_tracked_file_to_head(deps, repo):
    """名单里的名字带 HEAD 跟踪史（agent 暂存了对已跟踪文件的改动，``M`` 态）：
    按 ``checkout HEAD --`` 恢复提交基态——删掉一个 HEAD 认识的文件才是毁树。
    """
    (repo / "kernel.py").write_text("def f():\n    return 2\n", encoding="utf-8")
    _git(repo, "add", "kernel.py")
    ok, detail = pt.revert_tree(
        deps,
        repo,
        scope=pt.SCOPE_DECLARED_MAIN,
        declared_root=repo,
        created=["kernel.py"],
    )
    assert ok, detail
    assert (repo / "kernel.py").read_text(encoding="utf-8") == "def f():\n    return 1\n"
    assert _porcelain(repo).strip() == ""


def test_revert_round_discards_staged_new_file_beyond_the_patch(deps, repo):
    """revert_round 的名单段同款索引感知：反向应用只撤该轮 patch 的已跟踪
    改动，名单里的 staged 新文件（不在 diff 里的那部分）连索引一并摘除。
    """
    (repo / "kernel.py").write_text("def f():\n    return 2\n", encoding="utf-8")
    diff = subprocess.run(
        ["git", "-C", str(repo), "diff"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    (repo / "extra.py").write_text("本轮新建\n", encoding="utf-8")
    _git(repo, "add", "extra.py")
    ok, detail = pt.revert_round(
        deps,
        repo,
        diff,
        run_dir=deps.run_dir,
        created=["extra.py"],
        scope=pt.SCOPE_DECLARED_MAIN,
        declared_root=repo,
    )
    assert ok, detail
    assert (repo / "kernel.py").read_text(encoding="utf-8") == "def f():\n    return 1\n"
    assert not (repo / "extra.py").exists()
    assert _porcelain(repo).strip() == ""


def test_revert_linked_worktree_sweeps_clean(deps, repo, tmp_path):
    """副本上允许 ``git clean -fd``——它本来就是可丢弃的，且不需要显式声明。"""
    copy = tmp_path / "copy"
    _git(repo, "worktree", "add", "--detach", str(copy), "HEAD")
    (copy / "kernel.py").write_text("改了\n", encoding="utf-8")
    (copy / "junk.py").write_text("新建\n", encoding="utf-8")
    ok, detail = pt.revert_tree(deps, copy)
    assert ok, detail
    assert not (copy / "junk.py").exists()
    assert (copy / "kernel.py").read_text(encoding="utf-8").startswith("def f()")


def test_revert_reports_non_git_directories_as_needing_backups(deps, tmp_path):
    """不是 git 仓时说清"没有自带撤销能力"，而不是报一个含糊的失败。"""
    plain = tmp_path / "plain"
    plain.mkdir()
    ok, detail = pt.revert_tree(deps, plain, scope=pt.SCOPE_DECLARED_MAIN,
                               declared_root=plain)
    assert ok is False
    assert "备份" in detail


# ---------------------------------------------------------------- 生成


def test_generate_refuses_a_clean_tree(deps, repo):
    """**工作树干净即失败。**

    "说改了而磁盘上没改"必须报出来：不报的话会落下一份记录着空改动的 patch.diff，
    而它看起来与"改了但 diff 没取到"完全一样。
    """
    result = pt.generate_diff(deps, repo)
    assert result.ok is False
    assert "没有任何改动" in result.detail


def test_generate_takes_the_diff_from_the_tree(deps, repo):
    """diff 来自工作树实测，不来自提案里的字符串。"""
    (repo / "kernel.py").write_text("def f():\n    return 2\n", encoding="utf-8")
    result = pt.generate_diff(deps, repo)
    assert result.ok
    assert "kernel.py" in result.diff
    assert "return 2" in result.diff
    assert result.diff.endswith("\n")


def test_generate_flags_a_mismatch_with_the_claimed_diff(deps, repo):
    """提案声称的 diff 与实测不一致时报出来，并按实测落盘。

    这是"产物应当只在它所记录的事情真的发生之后才落盘"的同一处应用：不静默取其一，
    因为两者不一致本身就是要知道的事。
    """
    (repo / "kernel.py").write_text("def f():\n    return 2\n", encoding="utf-8")
    result = pt.generate_diff(deps, repo, claimed="--- 我声称改的是别的东西\n")
    assert result.ok
    assert result.claimed_mismatch
    assert "不一致" in result.detail
    assert "return 2" in result.diff


def test_generate_accepts_a_matching_claim_without_complaint(deps, repo):
    (repo / "kernel.py").write_text("def f():\n    return 2\n", encoding="utf-8")
    actual = pt.generate_diff(deps, repo).diff
    again = pt.generate_diff(deps, repo, claimed=actual)
    assert again.ok and not again.claimed_mismatch


def test_generate_includes_new_files_in_a_linked_worktree(deps, repo, tmp_path):
    """副本上用 ``git add -N`` 把未跟踪文件纳入 diff——新增文件不该被静默丢掉。"""
    copy = tmp_path / "copy"
    _git(repo, "worktree", "add", "--detach", str(copy), "HEAD")
    (copy / "brand_new.py").write_text("y = 2\n", encoding="utf-8")
    result = pt.generate_diff(deps, copy)
    assert result.ok
    assert "brand_new.py" in result.diff
    assert result.untracked == [], "已纳入 diff 的就不该再列为未纳入"


def test_generate_reports_untracked_on_main_without_touching_the_index(deps, repo):
    """主工作树上不动索引，只把未纳入的新文件报出来。

    差别不是能力差别，是**该不该在别人的现场留下索引改动**——那会改变别人看到的
    git 状态。
    """
    (repo / "kernel.py").write_text("def f():\n    return 2\n", encoding="utf-8")
    (repo / "brand_new.py").write_text("y = 2\n", encoding="utf-8")
    result = pt.generate_diff(deps, repo)
    assert result.ok
    assert result.untracked == ["brand_new.py"]
    assert "brand_new.py" not in result.diff
    status = pt.tree_status(deps, repo)
    assert status.untracked == ["brand_new.py"], "索引不该被动过"


def test_generate_fails_when_the_only_change_is_untracked_on_main(deps, repo):
    """改动全在未跟踪文件里时 diff 为空——此时要失败并说清原因，而不是落一份空 diff。"""
    (repo / "only_new.py").write_text("y = 2\n", encoding="utf-8")
    result = pt.generate_diff(deps, repo)
    assert result.ok is False
    assert "only_new.py" in result.detail
    assert result.untracked == ["only_new.py"]


# ---------------------------------------------------------------- 应用（后验）


def _one_line_patch(repo: Path, deps: ExecutorDeps) -> str:
    """出：把 kernel.py 的返回值改成 2 的补丁；生成后把工作树还原。"""
    (repo / "kernel.py").write_text("def f():\n    return 2\n", encoding="utf-8")
    diff = pt.generate_diff(deps, repo).diff
    _git(repo, "checkout", "--", ".")
    return diff


def test_apply_puts_the_change_in_and_clears_the_marker(deps, repo):
    """应用成功后在途标记要删掉——标记留着等于宣告"代码态未知"。"""
    from msagent.tuner_orchestrator.state.observe import patch_half_applied

    diff = _one_line_patch(repo, deps)
    ok, created, detail = pt.apply_patch(deps, repo, diff, run_dir=deps.run_dir)
    assert ok, detail
    assert created == []
    assert "return 2" in (repo / "kernel.py").read_text(encoding="utf-8")
    assert patch_half_applied(deps.run_dir) is False


def test_apply_refuses_a_patch_that_does_not_fit(deps, repo):
    """``--check`` 不过就不应用：全成或全不成，且不留在途标记。"""
    from msagent.tuner_orchestrator.state.observe import patch_half_applied

    before = (repo / "kernel.py").read_text(encoding="utf-8")
    ok, _, detail = pt.apply_patch(
        deps, repo, "--- a/nope.py\n+++ b/nope.py\n@@ -1 +1 @@\n-x\n+y\n",
        run_dir=deps.run_dir,
    )
    assert ok is False
    assert "未改动工作树" in detail
    assert (repo / "kernel.py").read_text(encoding="utf-8") == before
    assert patch_half_applied(deps.run_dir) is False, "放弃的应用不该留下在途标记"


def test_apply_reports_files_it_created(deps, repo, tmp_path):
    """返回新建文件名单——撤销时主工作树上要靠它逐个删，不能宽扫。

    名单取自应用前后未跟踪集合的差，而不是解析补丁头：补丁头的格式有多种方言，
    而"前后的差"是直接观测。
    """
    copy = tmp_path / "copy"
    _git(repo, "worktree", "add", "--detach", str(copy), "HEAD")
    (copy / "added.py").write_text("z = 3\n", encoding="utf-8")
    diff = pt.generate_diff(deps, copy).diff
    pt.revert_tree(deps, copy)

    ok, created, detail = pt.apply_patch(deps, copy, diff, run_dir=deps.run_dir)
    assert ok, detail
    assert created == ["added.py"]
    assert (copy / "added.py").read_text(encoding="utf-8") == "z = 3\n"


def test_apply_then_revert_round_trips_on_main(deps, repo):
    """应用 → 撤销要回到原样，含新建文件。这是批次 4 的闭环。"""
    diff = _one_line_patch(repo, deps)
    ok, created, _ = pt.apply_patch(deps, repo, diff, run_dir=deps.run_dir)
    assert ok
    ok, detail = pt.revert_tree(
        deps, repo, scope=pt.SCOPE_DECLARED_MAIN, declared_root=repo, created=created
    )
    assert ok, detail
    assert pt.tree_status(deps, repo).dirty is False


def test_apply_refuses_a_non_git_target(deps, tmp_path):
    """目标不是 git 仓就不应用——没有撤销能力的地方不该先把东西改进去。"""
    plain = tmp_path / "plain"
    plain.mkdir()
    ok, _, detail = pt.apply_patch(deps, plain, "whatever", run_dir=deps.run_dir)
    assert ok is False
    assert detail


def test_generated_diff_preserves_context_line_spacing(deps, repo):
    """上下文行的前导空格必须原样保留——unified diff 的格式就靠它。

    这一条是为那次 ``.strip()`` 补的回归：当时 porcelain 被当场改坏，而 diff 侧
    只是运气好（首行恰是 `diff --git`、尾部换行又被手工补了回去）。把"运气"换成
    用例：任何对输出的裁剪都会让这里失败。
    """
    (repo / "multi.py").write_text("a\nb\nc\nd\ne\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "multi")
    (repo / "multi.py").write_text("a\nb\nC\nd\ne\n", encoding="utf-8")

    diff = pt.generate_diff(deps, repo).diff
    context = [line for line in diff.splitlines() if line.startswith(" ")]
    assert context, "没有上下文行，这个用例就验不到东西"
    assert " b" in context and " d" in context


def test_patch_with_context_lines_applies_byte_exactly(deps, repo):
    """带上下文行的补丁要能原样应用回去——内容逐字节相同，不只是"能应用"。"""
    (repo / "multi.py").write_text("a\nb\nc\nd\ne\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "multi")
    (repo / "multi.py").write_text("a\nb\nC\nd\ne\n", encoding="utf-8")
    want = (repo / "multi.py").read_bytes()

    diff = pt.generate_diff(deps, repo).diff
    _git(repo, "checkout", "--", ".")
    ok, _, detail = pt.apply_patch(deps, repo, diff, run_dir=deps.run_dir)
    assert ok, detail
    assert (repo / "multi.py").read_bytes() == want


# ---------------------------------------------------------------- op.edit 接线


def _resolved(deps: ExecutorDeps, root, *, vllm_root=None) -> None:
    """入：``deps``、``root`` 主树根、``vllm_root`` 上游仓根（None=不配）。
    出：无（写出配置解析产物）。"""
    import json

    payload = {"vllm_ascend_root": str(root)}
    if vllm_root is not None:
        payload["vllm_root"] = str(vllm_root)
    path = Path(deps.run_dir) / "baseline" / "resolved.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


@pytest.fixture
def upstream(tmp_path: Path) -> Path:
    """出：第二个干净 git 仓——上游 vllm 仓的替身（kernel 真身在此）。"""
    root = tmp_path / "upstream"
    root.mkdir()
    _git(root, "init", "-q", "-b", "main")
    (root / "block_table.py").write_text(
        "class BlockTable:\n    def compute_slot_mapping(self):\n        return []\n",
        encoding="utf-8",
    )
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "init")
    return root


def _edit(deps: ExecutorDeps, **params):
    """入：``deps``、``params`` 任务参数。出：``op.edit`` 的执行结果。"""
    from test_executors import make_context

    from msagent.tuner_orchestrator.executors import proposal

    return proposal.edit(make_context("op.edit", {"op": "demo_op", **params}), deps)


def _stamp_readings(deps: ExecutorDeps, tree: Path, *, edit_round: int = 1) -> None:
    """提交门读数半边的配套读数（先测后提，②翻面后的接纳前提）。

    按当前工作树的 diff 算章、落同章的精度 pass 与 perf 读数——模拟会话内
    run_test 的盖章行为：``edit()`` 对同一棵树收同一份 diff，章即对得上，
    提交门四检查全过。须在工作树改动落定之后、``_edit`` 之前调。
    """
    import json as _json

    from msagent.tuner_orchestrator.phases import op_machine as om

    generated = pt.generate_diff(deps, tree)
    stamp = om.edit_fingerprint(generated.diff, generated.untracked)
    round_dir = (
        deps.run_dir / "round-1" / "tuning" / "demo_op" / "rounds" / str(edit_round)
    )
    round_dir.mkdir(parents=True, exist_ok=True)
    (round_dir / "accuracy.json").write_text(
        _json.dumps({"pass": True, "exit_code": 0, "measured_diff_sha256": stamp}),
        encoding="utf-8",
    )
    (round_dir / "perf.json").write_text(
        _json.dumps({"measured": True, "measured_diff_sha256": stamp}),
        encoding="utf-8",
    )


def test_edit_records_the_diff_from_the_tree_not_the_claim(deps, repo):
    """**记它实际改了什么，不记它声称改了什么。**

    此前这里把提案里的 ``diff`` 字段直接落盘。一份记录着未发生之事的产物比没有产物
    更糟，因为后面每一步都会信它。
    """
    _resolved(deps, repo)
    (repo / "kernel.py").write_text("def f():\n    return 2\n", encoding="utf-8")
    _stamp_readings(deps, repo)

    result = _edit(deps, diff="--- 我声称改的是别的东西\n", variable="tile_size")
    assert result.ok, result.error
    written = (
        deps.run_dir / "round-1" / "tuning" / "demo_op" / "rounds" / "1" / "patch.diff"
    ).read_text(encoding="utf-8")
    assert "return 2" in written
    assert "我声称改的是别的东西" not in written
    assert result.metrics["claimed_diff_mismatch"] is True


def test_edit_records_declared_materials(deps, repo):
    """materials 声明（B'，第五案）：随提交声明的审查补充材料清单照原样入档
    ——写侧「供重审直接取用」曾到不了审查者（27B r002 redirect #2 写×读
    不相交），结构化键＋实存校验是它唯一的通道。"""
    _resolved(deps, repo)
    (repo / "kernel.py").write_text("def f():\n    return 2\n", encoding="utf-8")
    _stamp_readings(deps, repo)
    material = deps.run_dir / "round-1" / "tuning" / "demo_op" / "accuracy_covers.md"
    material.parent.mkdir(parents=True, exist_ok=True)
    material.write_text("覆盖链证明\n", encoding="utf-8")

    result = _edit(
        deps,
        variable="tile_size",
        materials=["round-1/tuning/demo_op/accuracy_covers.md"],
    )
    assert result.ok, result.error
    assert result.metrics["materials"] == 1
    import json as _json

    edit_record = _json.loads(
        (
            deps.run_dir
            / "round-1"
            / "tuning"
            / "demo_op"
            / "rounds"
            / "1"
            / "edit.json"
        ).read_text("utf-8")
    )
    assert edit_record["materials"] == [
        "round-1/tuning/demo_op/accuracy_covers.md"
    ]


def test_edit_refuses_materials_that_are_not_a_path_list(deps, repo):
    """materials 非清单形态拒收指路——结构化键不收自由形态。"""
    from msagent.tuner_orchestrator.executors.base import ERROR_CONTRACT

    _resolved(deps, repo)
    (repo / "kernel.py").write_text("def f():\n    return 2\n", encoding="utf-8")
    _stamp_readings(deps, repo)
    result = _edit(deps, variable="tile_size", materials="accuracy_covers.md")
    assert not result.ok
    assert result.error_class == ERROR_CONTRACT
    assert "路径清单" in result.error


def test_edit_refuses_absolute_or_escaping_material_paths(deps, repo):
    """绝对路径与 .. 上跳拒收——审查锚只在 run 目录内。"""
    _resolved(deps, repo)
    (repo / "kernel.py").write_text("def f():\n    return 2\n", encoding="utf-8")
    _stamp_readings(deps, repo)
    for bad in ("C:/tmp/covers.md", "../outside.md"):
        result = _edit(deps, variable="tile_size", materials=[bad])
        assert not result.ok, bad
        assert "相对 run 目录" in result.error


def test_edit_refuses_materials_missing_from_disk(deps, repo):
    """声明了而不在盘的路径拒收指路先落盘——空头支票不进审查证据面。"""
    _resolved(deps, repo)
    (repo / "kernel.py").write_text("def f():\n    return 2\n", encoding="utf-8")
    _stamp_readings(deps, repo)
    result = _edit(
        deps, variable="tile_size", materials=["round-1/tuning/demo_op/missing.md"]
    )
    assert not result.ok
    assert "不存在" in result.error
    assert "先写进" in result.error


def test_edit_fails_when_the_tree_is_clean(deps, repo):
    """声称改了而工作树干净即失败，且理由说得出是哪种。

    真机 115 0032 后：拒收只对**选中的树**说「没有」，要带上出路（work_dir 补
    work_dir / 先写盘再重提），诊断（选中的树、work_dir、选树 note）随失败行
    落盘——此前 note 在失败路径上整段丢弃（metrics_json 为空），文案照字面读
    「磁盘上没有任何改动」＝对世界说了假话。
    """
    from msagent.tuner_orchestrator.executors.base import ERROR_CONTRACT

    _resolved(deps, repo)
    result = _edit(deps, diff="--- a\n+++ b\n")
    assert not result.ok
    assert result.error_class == ERROR_CONTRACT
    assert "没有任何改动" in result.error
    assert "控制面核对的这棵树上没有" in result.error
    assert "提案没带 work_dir" in result.error
    assert "第三树通道" in result.error
    assert "先写盘再重提" in result.error
    assert Path(result.metrics["tree"]).resolve() == repo.resolve()
    assert result.metrics["work_dir"] is None
    assert result.metrics["tree_note"] is None


def test_edit_fails_as_environment_when_the_root_is_unknown(deps, repo):
    """取不到工程仓根是环境问题，不是提案问题——分类错了会让门禁覆盖检查失效。"""
    from msagent.tuner_orchestrator.executors.base import ERROR_ENVIRONMENT

    _resolved(deps, "")
    result = _edit(deps)
    assert not result.ok
    assert result.error_class == ERROR_ENVIRONMENT


def test_edit_fails_as_environment_when_the_root_is_not_a_repo(deps, tmp_path):
    """工程仓没有版本控制同样是环境问题（且此时根本没有撤销能力）。"""
    from msagent.tuner_orchestrator.executors.base import ERROR_ENVIRONMENT

    plain = tmp_path / "plain"
    plain.mkdir()
    _resolved(deps, plain)
    result = _edit(deps)
    assert not result.ok
    assert result.error_class == ERROR_ENVIRONMENT


def test_edit_records_new_files_left_out_of_the_diff(deps, repo):
    """主工作树上未纳入 diff 的新增文件要如实记下。

    不静默丢弃：一份看不出新增的 patch 在回灌与回退两处都会漏掉这些文件。
    """
    import json

    _resolved(deps, repo)
    (repo / "kernel.py").write_text("def f():\n    return 2\n", encoding="utf-8")
    (repo / "brand_new.py").write_text("y = 2\n", encoding="utf-8")
    _stamp_readings(deps, repo)

    result = _edit(deps)
    assert result.ok, result.error
    record = json.loads(
        (
            deps.run_dir / "round-1" / "tuning" / "demo_op" / "rounds" / "1" / "edit.json"
        ).read_text(encoding="utf-8")
    )
    assert record["untracked_not_in_diff"] == ["brand_new.py"]
    assert result.metrics["untracked_not_in_diff"] == 1


# ------------------------------------------------- 双仓选树（真机 r25 落点盲区）


def test_edit_selects_the_upstream_tree_when_main_is_clean(deps, repo, upstream):
    """kernel 真身在上游 vllm 仓时，编辑落上游树——单树口径曾把它判成违约。

    真机 r25：算子实现在上游仓，编辑会话在上游树上做出了与提案逐字节一致的
    diff，而控制面只核 vllm-ascend 主树——主树在结构上不可能出现该改动，两次
    contract_violation"工作树没有任何改动"。配置 ``vllm_root`` 后按哪棵树有
    改动选树：本用例即那单的直测。
    """
    import json

    _resolved(deps, repo, vllm_root=upstream)
    (upstream / "block_table.py").write_text(
        "class BlockTable:\n    def compute_slot_mapping(self):\n"
        "        return [1]  # token 并行 grid\n",
        encoding="utf-8",
    )
    _stamp_readings(deps, upstream)

    result = _edit(deps, work_dir=str(upstream))
    assert result.ok, result.error
    written = (
        deps.run_dir / "round-1" / "tuning" / "demo_op" / "rounds" / "1" / "patch.diff"
    ).read_text(encoding="utf-8")
    assert "token 并行 grid" in written
    record = json.loads(
        (
            deps.run_dir / "round-1" / "tuning" / "demo_op" / "rounds" / "1" / "edit.json"
        ).read_text(encoding="utf-8")
    )
    assert Path(record["tree"]).resolve() == upstream.resolve()
    assert "上游" in record["tree_note"]
    # work_dir 与选中树一致：不是位置不符，无 mismatch 提示
    assert "提案声称" not in record["tree_note"]


def test_edit_prefers_the_main_tree_when_it_has_changes(deps, repo, upstream):
    """主树有改动时仍选主树——配了上游仓不改变主树优先的旧口径。"""
    _resolved(deps, repo, vllm_root=upstream)
    (repo / "kernel.py").write_text("def f():\n    return 2\n", encoding="utf-8")
    (upstream / "block_table.py").write_text("x = 1\n", encoding="utf-8")
    _stamp_readings(deps, repo)

    result = _edit(deps)
    assert result.ok, result.error
    assert Path(result.metrics["tree"]).resolve() == repo.resolve()


def test_edit_without_vllm_root_configured_keeps_the_single_tree_rule(deps, repo):
    """没配上游仓时行为与旧口径一字不差：主树干净即失败（无静默回退）。"""
    from msagent.tuner_orchestrator.executors.base import ERROR_CONTRACT

    _resolved(deps, repo)  # 不配 vllm_root
    result = _edit(deps, diff="--- a\n+++ b\n")
    assert not result.ok
    assert result.error_class == ERROR_CONTRACT
    assert "没有任何改动" in result.error


def test_edit_notes_when_the_claimed_dir_differs_from_the_selected_tree(
    deps, repo, upstream, tmp_path
):
    """选中上游树而提案声称别处：tree_note 如实记位置不符，不判失败。"""
    import json

    _resolved(deps, repo, vllm_root=upstream)
    (upstream / "block_table.py").write_text("y = 1\n", encoding="utf-8")
    _stamp_readings(deps, upstream)

    elsewhere = tmp_path / "somewhere-else"
    result = _edit(deps, work_dir=str(elsewhere))
    assert result.ok, result.error
    record = json.loads(
        (
            deps.run_dir / "round-1" / "tuning" / "demo_op" / "rounds" / "1" / "edit.json"
        ).read_text(encoding="utf-8")
    )
    assert "提案声称" in record["tree_note"]


def test_edit_notes_a_work_dir_mismatch_without_failing(deps, repo, tmp_path):
    """位置不一致只记录不判失败（单树口径下的同款行为，键名改为 tree_note）。

    失败是多余的：真改在别处的话权威那棵树必然干净，"工作树没有改动"会以更准确的
    措辞拦住；而提案本就没被要求给 ``work_dir``，为非必填项判失败只是在扣分。
    """
    import json

    _resolved(deps, repo)
    (repo / "kernel.py").write_text("def f():\n    return 2\n", encoding="utf-8")
    _stamp_readings(deps, repo)

    result = _edit(deps, work_dir=str(tmp_path / "somewhere-else"))
    assert result.ok, result.error
    record = json.loads(
        (
            deps.run_dir / "round-1" / "tuning" / "demo_op" / "rounds" / "1" / "edit.json"
        ).read_text(encoding="utf-8")
    )
    assert "提案声称" in record["tree_note"]
    assert Path(record["tree"]).resolve() == repo.resolve()


# ------------------------------------------------- 第三棵树（真机 27B 落点盲区）


@pytest.fixture
def clone_tree(deps) -> Path:
    """出：run 目录内的第三个干净 git 仓——agent 按 cann_auto_clone 预授权克隆的
    算子源仓替身（路径形态照真机：``cann-src/ops-nn``）。"""
    root = Path(deps.run_dir) / "cann-src" / "ops-nn"
    root.mkdir(parents=True)
    _git(root, "init", "-q", "-b", "main")
    (root / "matmul.cpp").write_text("// MatMulNd: route V2\n", encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "init")
    return root


def test_edit_collects_the_diff_from_a_claimed_clone_tree(deps, repo, clone_tree):
    """真机 27B 直测：编辑真实落在 agent 自主克隆的算子源仓（+11/-2），收账面只认
    resolved 两树——真改动被判空 diff contract_violation。

    ``cann_auto_clone`` 预授权了这棵树的存在，路径却只有 agent 知道——"claimed
    只核对不采信"的前提（控制面已有的事实）在此不成立。核验后采信：在 run 目录
    内、是 git 仓、有已跟踪改动。
    """
    import json

    _resolved(deps, repo)  # 不配上游；主树干净
    (clone_tree / "matmul.cpp").write_text("// MatMulNd: route V3\n", encoding="utf-8")
    _stamp_readings(deps, clone_tree)

    result = _edit(deps, work_dir=str(clone_tree))
    assert result.ok, result.error
    written = (
        deps.run_dir / "round-1" / "tuning" / "demo_op" / "rounds" / "1" / "patch.diff"
    ).read_text(encoding="utf-8")
    assert "route V3" in written
    record = json.loads(
        (
            deps.run_dir / "round-1" / "tuning" / "demo_op" / "rounds" / "1" / "edit.json"
        ).read_text(encoding="utf-8")
    )
    assert Path(record["tree"]).resolve() == clone_tree.resolve()
    assert "自主克隆" in record["tree_note"]
    # work_dir 与选中树一致：核验采信，不是位置不符
    assert "提案声称" not in record["tree_note"]


def test_edit_ignores_a_claimed_tree_outside_the_run_dir(deps, repo, tmp_path):
    """范围约束：声称的树不在 run 目录内（系统目录、别人的工程）不采信。

    核验采信的前提是那棵树在本 run 的地界内——克隆是本 run 的预授权动作，出了
    地界的"有改动的 git 仓"与本案无关，采信它等于把别处的现场收进本轮 patch。
    0032 后：没采信的**原因**（不在 run 目录内）进失败文案与失败行。
    """
    from msagent.tuner_orchestrator.executors.base import ERROR_CONTRACT

    outside = tmp_path / "outside-repo"
    outside.mkdir()
    _git(outside, "init", "-q", "-b", "main")
    (outside / "x.py").write_text("a = 1\n", encoding="utf-8")
    _git(outside, "add", "-A")
    _git(outside, "commit", "-qm", "init")
    (outside / "x.py").write_text("a = 2\n", encoding="utf-8")
    _resolved(deps, repo)

    result = _edit(deps, work_dir=str(outside))
    assert not result.ok
    assert result.error_class == ERROR_CONTRACT
    assert "没有任何改动" in result.error
    assert "未被采信" in result.error
    assert "不在 run 目录内" in result.error
    assert result.metrics["work_dir"] == str(outside)
    assert "提案声称" in (result.metrics["tree_note"] or "")


def test_edit_ignores_a_clean_claimed_clone_tree(deps, repo, clone_tree):
    """克隆后从未动过的仓不会被选中：核验要求树上有已跟踪改动。

    没有这条核验，一个只被 clone 过的仓也能顶掉"干净即失败"——那会把空 diff
    洗成合法收账。0032 后：没采信的原因（其上没有已跟踪改动）进失败文案。
    """
    from msagent.tuner_orchestrator.executors.base import ERROR_CONTRACT

    _resolved(deps, repo)
    result = _edit(deps, work_dir=str(clone_tree))
    assert not result.ok
    assert result.error_class == ERROR_CONTRACT
    assert "没有已跟踪改动" in result.error


def test_edit_clean_tree_refusal_shows_the_way_out_when_the_edit_is_in_a_clone(
    deps, repo
):
    """真机 115 0032 直测（work_dir 缺失形态）：改动真实落盘在 agent 自主克隆仓、
    声称 diff 与磁盘逐字合，而提案没带 work_dir——第三树通道无从核验，主树干净
    即拒。拒收要说真话并给出路：点明提案没带 work_dir、教 work_dir 填克隆仓路径
    重提即接通第三树通道，而不是让下段会话对着「磁盘上没有」猜。
    """
    from msagent.tuner_orchestrator.executors.base import ERROR_CONTRACT

    _resolved(deps, repo)  # 主树干净、不配上游
    clone = Path(deps.run_dir) / "cann-src" / "ops-math"
    clone.mkdir(parents=True)
    _git(clone, "init", "-q", "-b", "main")
    (clone / "transpose.cpp").write_text("// route V1\n", encoding="utf-8")
    _git(clone, "add", "-A")
    _git(clone, "commit", "-qm", "init")
    (clone / "transpose.cpp").write_text(
        "// r004 round-2：2D 张量直传 TransposeV2\n", encoding="utf-8"
    )

    result = _edit(deps, diff="--- a\n+++ b\n")  # 提案没带 work_dir
    assert not result.ok
    assert result.error_class == ERROR_CONTRACT
    assert "没有任何改动" in result.error
    assert "提案没带 work_dir" in result.error
    assert "重提即接通第三树通道" in result.error
    assert result.metrics["work_dir"] is None
    # 改动明明在克隆仓里——拒绝文案不得对整个磁盘宣称「没有改动」
    assert "这棵树上没有" in result.error


def test_edit_clean_tree_refusal_carries_the_reason_for_a_mispointed_work_dir(
    deps, repo, tmp_path
):
    """真机 115 0032 直测（work_dir 指错层形态）：拓扑照真机——克隆根 cann-src
    本身非 git 仓，真身 git 仓在其下的 ops-math；提案把 work_dir 填成克隆根，
    核验不采信。未采信原因（不是 git 仓）要进失败文案与失败行，选树 note 不再
    在失败路径上丢弃。
    """
    from msagent.tuner_orchestrator.executors.base import ERROR_CONTRACT

    _resolved(deps, repo)
    clone_root = Path(deps.run_dir) / "cann-src"  # 克隆根：非 git 仓
    clone_root.mkdir(parents=True)
    ops_math = clone_root / "ops-math"  # 真身：带改动的 git 仓
    ops_math.mkdir()
    _git(ops_math, "init", "-q", "-b", "main")
    (ops_math / "transpose.cpp").write_text("// route V1\n", encoding="utf-8")
    _git(ops_math, "add", "-A")
    _git(ops_math, "commit", "-qm", "init")
    (ops_math / "transpose.cpp").write_text("// route V2\n", encoding="utf-8")

    result = _edit(deps, diff="--- a\n+++ b\n", work_dir=str(clone_root))
    assert not result.ok
    assert result.error_class == ERROR_CONTRACT
    assert "未被采信" in result.error
    assert "不是 git 仓" in result.error
    assert result.metrics["work_dir"] == str(clone_root)
    assert "提案声称" in (result.metrics["tree_note"] or "")
    assert "不是 git 仓" in result.metrics["tree_note"]


def test_edit_prefers_resolved_trees_over_the_claimed_clone_tree(
    deps, repo, upstream, clone_tree
):
    """优先级：resolved 树先于 agent 声称——两处都有改动时以控制面知道的树为准。

    单变量纪律下两棵树同时有改动已是异常，此时不猜 agent 的落点：主树（或上游树，
    同一优先序）优先，位置不符由 tree_note 报出来。
    """
    _resolved(deps, repo, vllm_root=upstream)
    (repo / "kernel.py").write_text("def f():\n    return 2\n", encoding="utf-8")
    (clone_tree / "matmul.cpp").write_text("// V3\n", encoding="utf-8")
    _stamp_readings(deps, repo)

    result = _edit(deps, work_dir=str(clone_tree))
    assert result.ok, result.error
    assert Path(result.metrics["tree"]).resolve() == repo.resolve()


# ------------------------------------------------- 落盘位置与同款拦截


def _control_state(deps: ExecutorDeps, edit_round: int) -> None:
    """写一份控制面子状态（``state/op-r1.json``），edit_round 为给定值。"""
    import json

    path = deps.run_dir / "state" / "op-r1.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {"op_state": "CANDIDATE_EDIT", "edit_round": edit_round, "profile_retries": 0}
        ),
        encoding="utf-8",
    )


def test_edit_round_comes_from_the_control_plane_not_the_intent(deps, repo):
    """迭代轮次以 ``state/op-r{N}.json`` 为准，意图体里的旧值不照收（真机 #28b）。

    continue 之后控制面已把 edit_round 递增，而 agent 提案时带的还是它以为的
    旧值——真机上它带着 edit_round:1 重提，产物把 rounds/1/patch.diff 覆盖了，
    第一轮的实测记录就地灭失。
    """
    _resolved(deps, repo)
    _control_state(deps, 2)
    (repo / "kernel.py").write_text("def f():\n    return 2\n", encoding="utf-8")
    _stamp_readings(deps, repo, edit_round=2)

    result = _edit(deps, edit_round=1)  # 意图里的过期值
    assert result.ok, result.error
    assert result.metrics["edit_round"] == 2
    assert result.metrics["edit_round_source"] == "control"
    rounds = deps.run_dir / "round-1" / "tuning" / "demo_op" / "rounds"
    assert (rounds / "2" / "patch.diff").is_file()
    assert not (rounds / "1").exists()


def test_edit_round_falls_back_to_the_intent_without_control_state(deps, repo):
    """控制面状态读不到（手工恢复的残盘）时回落意图值，metrics 注明来源。

    不静默回落：判定复盘时要看得出这份产物挂在哪个口径上。
    """
    _resolved(deps, repo)
    (repo / "kernel.py").write_text("def f():\n    return 3\n", encoding="utf-8")
    _stamp_readings(deps, repo, edit_round=3)

    result = _edit(deps, edit_round=3)
    assert result.ok, result.error
    assert result.metrics["edit_round"] == 3
    assert result.metrics["edit_round_source"] == "intent"
    assert (
        deps.run_dir / "round-1" / "tuning" / "demo_op" / "rounds" / "3" / "patch.diff"
    ).is_file()


def test_edit_trusts_a_relative_work_dir_inside_the_run(deps, repo):
    """真机 115 serial 8 直测（「带对了仍 fire」形态）：克隆树物理上就在
    ``<run>/cann-src/ops-math``，会话按其视角带相对路径 work_dir——裸
    ``resolve`` 按进程 cwd 解析后判成「不在 run 目录内」，树明明在而拒收
    说它不在＝对世界说假话，自纠环只差路径形态一步。相对路径锚 run 目录
    归一（与 msopprof 执行器的 ``_work_dir`` 同一条纪律：路径锚定是控制面的
    职责，不逼提案面用特定形态）。
    """
    import json

    _resolved(deps, repo)  # 主树干净、不配上游
    clone = Path(deps.run_dir) / "cann-src" / "ops-math"
    clone.mkdir(parents=True)
    _git(clone, "init", "-q", "-b", "main")
    (clone / "transpose.cpp").write_text("// route V1\n", encoding="utf-8")
    _git(clone, "add", "-A")
    _git(clone, "commit", "-qm", "init")
    (clone / "transpose.cpp").write_text("// route V2\n", encoding="utf-8")
    _stamp_readings(deps, clone)

    result = _edit(deps, work_dir="cann-src/ops-math")
    assert result.ok, result.error
    # 采信的是 run 目录内那棵树（edit 记录的 tree），不是按 cwd 误解析的位置
    edit_record = json.loads(
        (
            deps.run_dir
            / "round-1"
            / "tuning"
            / "demo_op"
            / "rounds"
            / "1"
            / "edit.json"
        ).read_text(encoding="utf-8")
    )
    assert edit_record["tree"] == str(clone)


def test_edit_exempts_the_duplicate_gate_when_critic_redirects_the_candidate(
    deps, repo
):
    """redirect 回炉豁免（1.95 serial 4 实锤）：critic 判 redirect（证据不足、
    回来补证重审）后，同 diff 重提正是 redirect 的处方——重复门照拦会让两条
    机器声音相抵（pending 面教重提、提交门拒重提），处方被门吃掉，候选在
    critic 未重审下终结（serial 28 回声，这次是设计相抵非配置）。

    豁免不静默：edit 记录落 ``duplicate_exempted``，离线复算分得清「过了门」
    与「门没开」。redirect 之外不豁免——无 critic.json 的照拒由
    ``test_edit_refuses_a_diff_already_measured_in_a_prior_round`` 钉住。
    """
    import json

    from msagent.tuner_orchestrator.phases import op_machine as om

    _resolved(deps, repo)
    (repo / "kernel.py").write_text("def f():\n    return 2\n", encoding="utf-8")
    _stamp_readings(deps, repo, edit_round=1)
    first = _edit(deps, edit_round=1)
    assert first.ok, first.error

    tuning = deps.run_dir / "round-1" / "tuning" / "demo_op"
    rounds = tuning / "rounds"
    (rounds / "1" / "perf.json").write_text(
        json.dumps(
            {
                "measured": True,
                "speedup_pct": 21.555,
                "baseline_us": 729.288,
                "after_us": 572.091,
                "measured_diff_sha256": om.round_edit_fingerprint(rounds / "1"),
            }
        ),
        encoding="utf-8",
    )
    # critic 判 redirect：证据链不全，回来补证重审——处方就是同 diff 补证重提
    (tuning / "critic.json").write_text(
        json.dumps({"verdict": "redirect", "rationale": "精度证据链不全"}),
        encoding="utf-8",
    )

    _control_state(deps, 2)
    _git(repo, "checkout", "--", ".")
    (repo / "kernel.py").write_text("def f():\n    return 2\n", encoding="utf-8")
    # 同 diff 重提（redirect 的处方）。这里落第二轮同章读数＝走当轮自己的章
    # （不迁移路径）；第二轮不落读数的迁移路径由
    # test_edit_carries_redirect_readings_without_retesting 钉住
    _stamp_readings(deps, repo, edit_round=2)

    result = _edit(deps, edit_round=2)
    assert result.ok, result.error
    edit_record = json.loads(
        (rounds / "2" / "edit.json").read_text(encoding="utf-8")
    )
    assert edit_record["duplicate_exempted"] == "critic_redirect"


def test_edit_carries_redirect_readings_without_retesting(deps, repo):
    """redirect 拨回后同 diff 原样重提，前轮读数迁移顶账——无需重测（第四案）。

    真机 27B r002（11-02 op.edit-0016）：redirect 开新轮后轮目录翻页，读数
    半边只认当轮章，把同一棵树、同一份 diff、同一份实测判成「没测过」——而
    critic 处方只要求补口径材料（原文明写「补齐即可重审，候选不烧」）。重复
    门豁免认前轮章放行重提、读数半边不认，两条机器声音相抵，处方被门吃掉，
    三轮烧尽退回人工。一致化刀＝读数半边与豁免面同认一个事实：redirect 在
    案＋前轮章与提交指纹逐位一致，当轮目录缺读数时采信前轮记录。刀3 换锚下
    的提交当刻形态：豁免章在接纳后才落盘，读数半边经 ``exempted`` 传参吃
    重复门刚判下的豁免（同一事实的落盘前形态），freeze 侧读落盘后的章。
    指纹纪律不弱化——改 diff 重提照旧必须重测（下一用例钉住）。
    """
    import json

    _resolved(deps, repo)
    (repo / "kernel.py").write_text("def f():\n    return 2\n", encoding="utf-8")
    _stamp_readings(deps, repo, edit_round=1)
    first = _edit(deps, edit_round=1)
    assert first.ok, first.error

    tuning = deps.run_dir / "round-1" / "tuning" / "demo_op"
    rounds = tuning / "rounds"
    # critic 判 redirect：处方＝补口径材料重审，不要求重测
    (tuning / "critic.json").write_text(
        json.dumps({"verdict": "redirect", "rationale": "口径材料不全"}),
        encoding="utf-8",
    )
    _control_state(deps, 2)

    # 树未变、第二轮不落任何读数（机器 op.edit-0016 形态）：同 diff 原样重提
    result = _edit(deps, edit_round=2)
    assert result.ok, result.error
    assert result.metrics["edit_round"] == 2
    assert (rounds / "2" / "patch.diff").is_file()
    assert not (rounds / "2" / "accuracy.json").exists()
    assert not (rounds / "2" / "perf.json").exists()
    edit_record = json.loads(
        (rounds / "2" / "edit.json").read_text(encoding="utf-8")
    )
    assert edit_record["duplicate_exempted"] == "critic_redirect"


def test_edit_requires_retesting_when_the_redirected_tree_changed(deps, repo):
    """redirect 后改出另一份 diff 重提＝前轮章天然失配，照旧必须重测（③防偷换）。"""
    import json

    from msagent.tuner_orchestrator.executors.base import ERROR_CONTRACT

    _resolved(deps, repo)
    (repo / "kernel.py").write_text("def f():\n    return 2\n", encoding="utf-8")
    _stamp_readings(deps, repo, edit_round=1)
    first = _edit(deps, edit_round=1)
    assert first.ok, first.error

    tuning = deps.run_dir / "round-1" / "tuning" / "demo_op"
    (tuning / "critic.json").write_text(
        json.dumps({"verdict": "redirect", "rationale": "口径材料不全"}),
        encoding="utf-8",
    )
    _control_state(deps, 2)
    (repo / "kernel.py").write_text("def f():\n    return 3\n", encoding="utf-8")

    result = _edit(deps, edit_round=2)
    assert not result.ok
    assert result.error_class == ERROR_CONTRACT
    assert "本轮改动还没有同指纹的精度记录" in result.error
    assert "先测后提" in result.error
    rounds = tuning / "rounds"
    assert not (rounds / "2" / "patch.diff").exists()


def test_edit_still_refuses_a_replay_when_critic_did_not_redirect(deps, repo):
    """critic.json 在案但 verdict 不是 redirect＝豁免与迁移都不生效（④）。

    redirect 之外不豁免的「无 critic.json」形态由
    ``test_edit_refuses_a_diff_already_measured_in_a_prior_round`` 钉住；这里
    钉「有 critic.json、判的不是 redirect」——重复门照拒在前，读数半边的
    迁移到不了场。无指示的同 diff 原样重提没有活路（设计内：再跑一遍没有
    新信息）。
    """
    import json

    from msagent.tuner_orchestrator.executors.base import ERROR_CONTRACT

    _resolved(deps, repo)
    (repo / "kernel.py").write_text("def f():\n    return 2\n", encoding="utf-8")
    _stamp_readings(deps, repo, edit_round=1)
    first = _edit(deps, edit_round=1)
    assert first.ok, first.error

    tuning = deps.run_dir / "round-1" / "tuning" / "demo_op"
    (tuning / "critic.json").write_text(
        json.dumps({"verdict": "approve", "rationale": "达标"}),
        encoding="utf-8",
    )
    _control_state(deps, 2)

    result = _edit(deps, edit_round=2)
    assert not result.ok
    assert result.error_class == ERROR_CONTRACT
    assert "这份改动与第 1 轮完全相同" in result.error
    rounds = tuning / "rounds"
    assert not (rounds / "2" / "patch.diff").exists()


def test_edit_refuses_a_diff_already_measured_in_a_prior_round(deps, repo):
    """与前轮 patch 字节相同且那轮已实测 → 拒，消息带那轮的实测结论（真机 #28c）。

    plan 拒收有 plan_sha256 键控，edit 此前没有同款拦截：同一份改动用同一把
    量尺再量一遍不会有新信息，只会烧一轮 bench。
    """
    import json

    from msagent.tuner_orchestrator.executors.base import ERROR_CONTRACT
    from msagent.tuner_orchestrator.phases import op_machine as om

    _resolved(deps, repo)
    (repo / "kernel.py").write_text("def f():\n    return 2\n", encoding="utf-8")
    _stamp_readings(deps, repo, edit_round=1)
    first = _edit(deps, edit_round=1)
    assert first.ok, first.error

    rounds = deps.run_dir / "round-1" / "tuning" / "demo_op" / "rounds"
    # perf 带匹配章（真机 #1）：拦截的前提是"那份 patch 被量过"——章由
    # patch+edit 算，无章的 perf 对不上账，拦截不成立
    (rounds / "1" / "perf.json").write_text(
        json.dumps(
            {
                "measured": True,
                "speedup_pct": -6.377,
                "baseline_us": 250.053,
                "after_us": 266.0,
                "measured_diff_sha256": om.round_edit_fingerprint(rounds / "1"),
            }
        ),
        encoding="utf-8",
    )
    # 控制面翻到第 2 轮；agent 回退后原样重改同一处——diff 与第 1 轮字节相同
    _control_state(deps, 2)
    _git(repo, "checkout", "--", ".")
    (repo / "kernel.py").write_text("def f():\n    return 2\n", encoding="utf-8")

    result = _edit(deps, edit_round=2)
    assert not result.ok
    assert result.error_class == ERROR_CONTRACT
    assert "第 1 轮" in result.error
    assert "-6.377" in result.error
    assert "劣化" in result.error
    # 前轮产物原样在盘上，没有被这次拒绝碰过
    assert (rounds / "1" / "patch.diff").is_file()
    assert not (rounds / "2").exists()


def test_edit_allows_retrying_a_diff_that_was_never_measured(deps, repo):
    """被读数半边拒收过的同款改动，补测后重提即过——拒收不烧轮次。

    先测后提（②翻面）之后「前轮未实测的提交」不再有合法路径：提交成功
    必带同章读数，而带读数＝已实测，同 diff 重提必被重复门拦（redirect 之外
    不豁免）。仍要存在的通道是**拒收后的补测重提**——这正是 op.edit-0045/0046
    教导缺口两连拒（1.95 r003）的正面闭环：读数半边拒收时轮目录现场一个
    字不动（拒了的提交不落盘），会话补 run_test 后重提，重复门对这笔从未
    落盘的提交无账可查，四检查全过即接纳。
    """
    from msagent.tuner_orchestrator.executors.base import ERROR_CONTRACT

    _resolved(deps, repo)
    (repo / "kernel.py").write_text("def f():\n    return 2\n", encoding="utf-8")

    # 第一次提交：读数不在场，被读数半边拒收——产物不落盘（拒了的提交不
    # 改轮目录现场；入口处的空目录壳不算现场）
    first = _edit(deps, edit_round=1)
    assert not first.ok
    assert first.error_class == ERROR_CONTRACT
    assert "先测后提" in first.error
    rounds = deps.run_dir / "round-1" / "tuning" / "demo_op" / "rounds"
    assert not (rounds / "1" / "patch.diff").exists()

    # 会话补测（盖章读数落 rounds/1）后原样重提：不撞重复门，接纳
    _stamp_readings(deps, repo, edit_round=1)
    result = _edit(deps, edit_round=1)
    assert result.ok, result.error
    assert result.metrics["edit_round"] == 1
    assert (rounds / "1" / "patch.diff").is_file()


def test_edit_blocks_a_diff_by_its_measurement_stamp_not_the_disk_patch(deps, repo):
    """拦截按 perf 的章判，不按盘上 patch 判（真机 #1 的 r22 形态）。

    存量盘形态：同轮两次落盘（前一份被实测、后一份覆盖盘面）——P2.7 时效
    绑定后 op.edit 不再能自己造出这形态（实测后落同轮新编辑会被拒），但升级
    前的存量盘就是它：盘上 patch 是后一份的、perf 的章是前一份的。重提前
    一份时按盘上 patch 比对会误判「没量过」白烧一轮 bench；按章对账才拦得
    住。这里手摆 r22 盘面直测存量盘的查重。
    """
    import json

    from msagent.tuner_orchestrator.executors.base import ERROR_CONTRACT
    from msagent.tuner_orchestrator.phases import op_machine as om

    _resolved(deps, repo)
    # 前一份编辑（被实测过的那份）：章取它的 diff
    (repo / "kernel.py").write_text("def f():\n    return 2\n", encoding="utf-8")
    measured_diff = pt.generate_diff(deps, repo).diff
    stamp = om.edit_fingerprint(measured_diff, [])
    # 后一份编辑（后来者赢）：盘面 patch 是它的
    (repo / "kernel.py").write_text("def f():\n    return 3\n", encoding="utf-8")
    later_diff = pt.generate_diff(deps, repo).diff

    # 手摆 r22 盘面：patch 是后一份的、章是前一份的（已实测）
    rounds = deps.run_dir / "round-1" / "tuning" / "demo_op" / "rounds"
    (rounds / "1").mkdir(parents=True)
    (rounds / "1" / "patch.diff").write_text(later_diff, encoding="utf-8")
    (rounds / "1" / "edit.json").write_text(
        json.dumps({"variable": "机制 5", "untracked_not_in_diff": []}),
        encoding="utf-8",
    )
    (rounds / "1" / "perf.json").write_text(
        json.dumps(
            {
                "measured": True,
                "speedup_pct": -6326.0,
                "baseline_us": 250.053,
                "after_us": 266.0,
                "measured_diff_sha256": stamp,
            }
        ),
        encoding="utf-8",
    )

    # 控制面翻到第 2 轮；回退后重提前一份（被实测过的那份）
    _control_state(deps, 2)
    _git(repo, "checkout", "--", ".")
    (repo / "kernel.py").write_text("def f():\n    return 2\n", encoding="utf-8")

    result = _edit(deps, edit_round=2)
    assert not result.ok
    assert result.error_class == ERROR_CONTRACT
    assert "第 1 轮" in result.error
    assert "-6326" in result.error


def test_edit_allows_a_diff_that_landed_after_the_measured_one(deps, repo):
    """同轮后落盘、从未实测的编辑可以再提（真机 #1）。

    perf 的章对不上这份 diff——上次量的是同轮更早的另一份编辑，这份其实
    从没被量过。盘上 patch 与提议相同也不拦：**"出现过"与"量过"是两件事**。

    r22 存量盘形态手摆（与上一条同款：patch 是后一份的、章是前一份的），
    重提**后一份**——按盘上 patch 比对会把这份误判成已测过而误拦；按章
    对账才放行。本轮读数由先测后提半边把关（重提前先补同章读数）。
    """
    import json

    from msagent.tuner_orchestrator.phases import op_machine as om

    _resolved(deps, repo)
    # 前一份编辑（被实测的）：章取它的 diff
    (repo / "kernel.py").write_text("def f():\n    return 2\n", encoding="utf-8")
    stamp = om.edit_fingerprint(pt.generate_diff(deps, repo).diff, [])
    # 后一份编辑（盘面 patch 与本轮重提的都是它）
    (repo / "kernel.py").write_text("def f():\n    return 3\n", encoding="utf-8")

    rounds = deps.run_dir / "round-1" / "tuning" / "demo_op" / "rounds"
    (rounds / "1").mkdir(parents=True)
    (rounds / "1" / "patch.diff").write_text(
        pt.generate_diff(deps, repo).diff, encoding="utf-8"
    )
    (rounds / "1" / "edit.json").write_text(
        json.dumps({"variable": "机制 5", "untracked_not_in_diff": []}),
        encoding="utf-8",
    )
    (rounds / "1" / "perf.json").write_text(
        json.dumps(
            {
                "measured": True,
                "speedup_pct": -6.377,
                "baseline_us": 250.053,
                "after_us": 266.0,
                "measured_diff_sha256": stamp,
            }
        ),
        encoding="utf-8",
    )

    # 控制面翻到第 2 轮；重提后一份（未被量过的那份）——先补同章读数再提
    _control_state(deps, 2)
    _stamp_readings(deps, repo, edit_round=2)
    result = _edit(deps, edit_round=2)
    assert result.ok, result.error


# ------------------------------------------------- Bound 判读的通道面（辩点 4）
#
# 真机 1.95 hcom_allReduce：头名通信算子无 PipeUtilization*.csv，
# op.bound_analyze 只认 msopprof CLI 形态——3 连败烧尽预算后 blocked「一直
# 挂」。拍板＝放宽弹性＋保留可审计：backup 弹性判读合法化，提交门改核
# 「依据可回放」而非「规定形态」。本节钉门的两半。


def _write_bound_verdict(deps: ExecutorDeps, record: dict) -> None:
    """入：``deps``、``record`` 判读记录。出：手写盘一份 bound.json。

    直写盘绕过 ``op.bound_verdict`` 执行器——门侧兜底用例需要这个形态。
    """
    import json

    path = deps.run_dir / "round-1" / "tuning" / "demo_op" / "bound.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")


def test_edit_gate_accepts_a_backup_channel_verdict_with_a_basis(deps, repo):
    """辩点 4 验收①（hcom_allReduce 形态）：备用通道＋弹性判读合法过提交门。

    门核「依据可回放」而非「规定形态」——backup 判读带着 basis 在盘上，
    提交不再因「不是 msopprof 初筛形态」拒收。此前这条路的终点是预算
    烧尽 blocked；现在判读归 agent、审计归盘，路通。
    """
    _resolved(deps, repo)
    (repo / "kernel.py").write_text("def f():\n    return 2\n", encoding="utf-8")
    _stamp_readings(deps, repo)
    _write_bound_verdict(
        deps,
        {
            "bound": "communication_bound",
            "evidence": "torch_npu profiler 交付件：hcom_allReduce 跨卡通信占比 62%",
            "confidence": 0.7,
            "channel": "backup",
            "basis": "diagnose-bandwidth.md「通信算子」节",
        },
    )

    result = _edit(deps, variable="通信算子")
    assert result.ok, result.error


def test_edit_gate_refuses_a_hand_written_backup_verdict_without_a_basis(
    deps, repo,
):
    """手写盘兜底：绕过执行器直写 bound.json 借 backup 弹性时，审计面不能
    跟着丢——执行器侧已拦「backup 而无 basis」，这里是门的第二道。"""
    from msagent.tuner_orchestrator.executors.base import ERROR_CONTRACT

    _resolved(deps, repo)
    (repo / "kernel.py").write_text("def f():\n    return 2\n", encoding="utf-8")
    _stamp_readings(deps, repo)
    _write_bound_verdict(
        deps,
        {
            "bound": "communication_bound",
            "evidence": "torch_npu profiler 交付件：跨卡通信占比 62%",
            "confidence": 0.7,
            "channel": "backup",
        },
    )

    result = _edit(deps, variable="通信算子")
    assert not result.ok
    assert result.error_class == ERROR_CONTRACT
    assert "basis" in (result.error or "")
    assert "backup" in (result.error or "")


# -------------------------- 测量通道的编辑树（按位置发现：27B 两 run 卡死面）


def _measure_round_dir(deps: ExecutorDeps) -> Path:
    """出：测量侧取事实用的轮产物目录（无 patch.diff＝会话内通道的形态）。"""
    round_dir = Path(deps.run_dir) / "round-1" / "tuning" / "demo_op" / "rounds" / "1"
    round_dir.mkdir(parents=True, exist_ok=True)
    return round_dir


def test_measure_channel_discovers_the_clone_tree_without_any_claim(
    deps, repo, clone_tree
):
    """run_test 会话内通道按位置找到第三棵树——测量侧没有可声称的编辑树可带。

    真机 27B 两个 run 卡死同一点：op.edit 判「缺同指纹精度记录」，而磁盘上有与
    提案逐字节一致的真改动。病灶不在提交侧，在测量侧取事实的那一步，而且**不是
    「忘了带 claimed」那么简单**——声称这个值的两条通道含义不同：op.edit 的
    ``work_dir`` 是提案自带的编辑树（在 run 内、有改动，核验即采信），而
    ``tasks/run_test`` 传下来的 ``cwd`` 来自 ``plan.json`` 的 ``work_dir``＝**量具
    的工作目录**（真机值 ``/vllm-workspace/vllm-ascend``，工程仓、porcelain 空）。
    27B 形态下这两者结构上就是两样东西：bench 脚本在工程仓下跑，编辑落在
    ``<run>/cann-src/ops-nn`` 的克隆仓。把 cwd 当声称的编辑树，核验第二道「须在
    run 目录内」当场拒，仍回落干净主树——与不带 claimed 一字不差地复发。

    故编辑树按**位置**发现，判据与第三棵树同口径（在 run 目录内＋是 git 仓＋有
    已跟踪改动）。此前这一族用例为空不是偶然：``_stamp_readings`` 一类脚手架替
    会话"手喂"了正确的树（``generate_diff(deps, clone_tree)``），于是"测量侧
    自己找不着树"从没被问过——假件替被测方走完了它走不通的那一步。
    """
    from msagent.tuner_orchestrator.executors import rebuild as rb
    from msagent.tuner_orchestrator.phases import op_machine as om

    _resolved(deps, repo)  # 不配上游；主树干净（27B：被改文件不在工程仓里）
    (clone_tree / "matmul.cpp").write_text("// MatMulNd: route V3\n", encoding="utf-8")

    facts = rb.edit_facts(deps, _measure_round_dir(deps))

    assert facts.source == "worktree"
    assert Path(facts.tree).resolve() == clone_tree.resolve()
    assert facts.touched == ["matmul.cpp"]  # 非 .py 触面＝重建环的触发面
    assert not facts.unattributed
    # 与提交通道同指纹：提交门按它对账，两条通道同口径才闭环
    generated = pt.generate_diff(deps, clone_tree)
    assert facts.fingerprint == om.edit_fingerprint(
        generated.diff, generated.untracked
    )


def test_measure_channel_ignores_the_bench_work_dir_as_an_edit_tree(
    deps, repo, clone_tree, tmp_path
):
    """量具工作目录不是编辑树：工程仓干净时它顶不了账（真机 (a) 项直测）。

    这一条钉的是修法的方向：即便把 ``cwd`` 当声称值传进来，它指的那棵（工程
    仓、在 run 目录之外）过不了核验，结论必须仍落在真有改动的那棵上。
    """
    from msagent.tuner_orchestrator.executors import rebuild as rb

    _resolved(deps, repo)
    (clone_tree / "matmul.cpp").write_text("// MatMulNd: route V3\n", encoding="utf-8")

    tree, note = pt.resolve_edit_tree(deps, claimed=str(repo), discover=True)

    assert Path(tree).resolve() == clone_tree.resolve()
    assert "按位置发现" in note
    facts = rb.edit_facts(deps, _measure_round_dir(deps))
    assert Path(facts.tree).resolve() == clone_tree.resolve()


def test_measure_channel_refuses_to_guess_between_two_dirty_repos(
    deps, repo, clone_tree
):
    """run 目录内多棵带改动的仓＝归属不了，不猜：候选带出去由重建环拒收。

    猜错一棵的后果是无声的——读数会按错的编辑归属。宁可拒并把候选说清楚。
    """
    from msagent.tuner_orchestrator.executors import rebuild as rb

    _resolved(deps, repo)
    (clone_tree / "matmul.cpp").write_text("// MatMulNd: route V3\n", encoding="utf-8")
    second = Path(deps.run_dir) / "cann-src" / "ops-math"
    second.mkdir(parents=True)
    _git(second, "init", "-q", "-b", "main")
    (second / "add.cpp").write_text("// v1\n", encoding="utf-8")
    _git(second, "add", "-A")
    _git(second, "commit", "-qm", "init")
    (second / "add.cpp").write_text("// v2\n", encoding="utf-8")

    facts = rb.edit_facts(deps, _measure_round_dir(deps))

    assert facts.fingerprint is None
    assert len(facts.unattributed) == 2
    assert {Path(item).resolve() for item in facts.unattributed} == {
        clone_tree.resolve(),
        second.resolve(),
    }


def test_measure_channel_reports_no_edit_when_the_run_is_genuinely_clean(
    deps, repo, clone_tree
):
    """克隆后从未动过＝真的没编辑：照旧走 no_edit（基线轮的读数仍有意义）。

    "有编辑但不知是哪棵"与"真的没编辑"必须分开——前者拒，后者放。
    """
    from msagent.tuner_orchestrator.executors import rebuild as rb

    _resolved(deps, repo)

    facts = rb.edit_facts(deps, _measure_round_dir(deps))

    assert facts.fingerprint is None
    assert not facts.unattributed


def test_measure_channel_prefers_resolved_trees_over_discovery(deps, repo, clone_tree):
    """主树有改动时仍优先主树：发现的优先级钉在 resolved 与声称之后（防回归）。"""
    from msagent.tuner_orchestrator.executors import rebuild as rb

    _resolved(deps, repo)
    (repo / "kernel.py").write_text("def f():\n    return 2\n", encoding="utf-8")
    (clone_tree / "matmul.cpp").write_text("// MatMulNd: route V3\n", encoding="utf-8")

    facts = rb.edit_facts(deps, _measure_round_dir(deps))

    assert Path(facts.tree).resolve() == repo.resolve()
    assert facts.touched == ["kernel.py"]
    assert not facts.unattributed


def test_discovery_skips_clean_repos_and_nested_paths(deps, repo, clone_tree):
    """发现只收"带已跟踪改动的仓"，且走到仓就不再往里钻（仓内子目录属同一棵树）。"""
    (clone_tree / "matmul.cpp").write_text("// MatMulNd: route V3\n", encoding="utf-8")
    nested = clone_tree / "sub" / "deeper"
    nested.mkdir(parents=True)
    (nested / "x.cpp").write_text("// noise\n", encoding="utf-8")
    clean = Path(deps.run_dir) / "cann-src" / "ops-clean"
    clean.mkdir(parents=True)
    _git(clean, "init", "-q", "-b", "main")
    (clean / "k.cpp").write_text("// v1\n", encoding="utf-8")
    _git(clean, "add", "-A")
    _git(clean, "commit", "-qm", "init")

    found = pt.discover_edit_trees(deps)

    assert [Path(item).resolve() for item in found] == [clone_tree.resolve()]
