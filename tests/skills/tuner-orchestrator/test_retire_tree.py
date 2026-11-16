"""退役清理使用的安全 Git 工作树操作。"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from msagent.tuner_orchestrator import retire_tree as pt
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


