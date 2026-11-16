"""按登记账安全恢复 Git 树；主树只处理已声明的新文件与索引新增项。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from msagent.tuner_orchestrator.executors.base import ExecutorDeps

__all__ = ["SCOPE_DECLARED_MAIN", "TreeStatus", "editable_trees", "tree_status", "revert_tree"]

TREE_MAIN = "main"


TREE_LINKED = "linked"


TREE_NOT_GIT = "not_git"


TREE_MISSING = "missing"


SCOPE_LINKED_ONLY = "linked_only"


SCOPE_DECLARED_MAIN = "declared_main"


_GIT_TIMEOUT_SEC = 120.0


@dataclass
class TreeStatus:
    """一棵工作树的当前状态。

    ``kind`` 为四种身份之一；``root`` 为 git 认定的工作树根（与传入路径可能不同——
    传的是子目录时 git 会向上找）；``modified`` 为已跟踪文件的改动，``untracked``
    为未跟踪文件。``detail`` 在取不到状态时说明原因。
    """

    kind: str
    root: str = ""
    modified: list[str] = field(default_factory=list)
    untracked: list[str] = field(default_factory=list)
    detail: str = ""

    @property
    def is_git(self) -> bool:
        """出：是否是一棵 git 工作树。"""
        return self.kind in (TREE_MAIN, TREE_LINKED)

    @property
    def dirty(self) -> bool:
        """出：工作树是否有任何改动（含未跟踪文件）。"""
        return bool(self.modified or self.untracked)


def _resolved_value(deps: ExecutorDeps, key: str) -> str:
    """入：``deps`` 执行器依赖、``key`` 键名。出：配置解析产物里该键的字符串值。

    读 ``baseline/resolved.json``；读不到或键缺失返回空串。
    """
    import json

    path = Path(deps.run_dir) / "baseline" / "resolved.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = None
    return str((data or {}).get(key) or "") if isinstance(data, dict) else ""


def editable_trees(deps: ExecutorDeps) -> list[str]:
    """出：本轮编辑可能落到的树，主树（``vllm_ascend_root``）在前。

    上游 vllm 仓根（``vllm_root``）配了才进来——它是环境事实，控制面不探测不猜。
    基线要求"未改动的实现"时**每一棵**都得验：编辑落上游时主树是干净的，
    只验主树会把带改动的实现当基线量，之后每个优化都被判成无收益（真机 r25：
    归因给出的 kernel 真身在上游仓，单树口径把真编辑判成 contract_violation）。
    """
    trees = [t for t in (_resolved_value(deps, "vllm_ascend_root"), _resolved_value(deps, "vllm_root")) if t]
    seen: set[str] = set()
    unique = []
    for t in trees:
        key = str(Path(t).resolve())
        if key not in seen:
            seen.add(key)
            unique.append(t)
    return unique


def _git(
    deps: ExecutorDeps, tree: Path | str, args: list[str], *, timeout: float | None = None
) -> tuple[bool, str, str]:
    """跑一条 git 命令。

    入：``deps`` 执行器依赖、``tree`` 工作目录、``args`` git 之后的参数。
    出：``(是否成功, 标准输出原文, 错误摘要)``。

    **标准输出不做任何裁剪。** 第一版对它调了 ``.strip()``，用例当场抓出后果：
    ``git status --porcelain`` 是定宽格式，``git`` 给的首行是 `` M kernel.py``，前导
    空格被吃掉后 ``line[3:]`` 取出的文件名少一个字母（``ernel.py``）。

    diff 这一侧没被那次裁剪改坏，但原因只是运气：``.strip()`` 只动整段输出的首尾，
    而 unified diff 的首行恰好是 ``diff --git``（无前导空格），尾部那个被吃掉的换行
    又被生成函数手工补了回去。**那个"补回去"本身就是在给裁剪打补丁**——真正的问题是
    不该裁剪一份格式敏感的输出。需要裁剪的调用方自己 ``strip()``。

    一律带 ``-C <tree>``，**不依赖进程的当前目录**：控制面的 cwd 是 run 目录或任意
    位置，靠 cwd 定位工作树是"跑错目录的 checkout 会丢掉真实改动"的入口。
    """
    result = deps.scripts.run_command(
        ["git", "-C", str(tree), *args],
        timeout_sec=timeout or _GIT_TIMEOUT_SEC,
    )
    return result.ok, (result.stdout or ""), (result.stderr or "").strip()[-400:]


def classify_tree(deps: ExecutorDeps, tree: Path | str) -> tuple[str, str]:
    """判定一个目录是哪种工作树。

    入：``deps``、``tree`` 目录路径。出：``(身份, 工作树根或说明)``。

    主工作树与副本的区分用 ``--git-dir`` 与 ``--git-common-dir`` 是否相同：副本的
    ``.git`` 是一个指向主仓的文件，两者不同；主工作树上两者指向同一处。这是 git
    自己的判据，比"路径里有没有 worktree 字样"可靠——后者是约定，前者是事实。
    """
    path = Path(tree)
    if not path.is_dir():
        return TREE_MISSING, f"目录不存在：{path}"

    ok, out, err = _git(deps, path, ["rev-parse", "--is-inside-work-tree"])
    if not ok or out.strip() != "true":
        return TREE_NOT_GIT, err or "不是 git 工作树"

    ok, root, err = _git(deps, path, ["rev-parse", "--show-toplevel"])
    root = root.strip()
    if not ok or not root:
        return TREE_NOT_GIT, err or "取不到工作树根"

    ok_a, git_dir, _ = _git(deps, path, ["rev-parse", "--absolute-git-dir"])
    ok_b, common, _ = _git(deps, path, ["rev-parse", "--path-format=absolute", "--git-common-dir"])
    if not (ok_a and ok_b):
        # 取不到就按主工作树处置——**朝严的一侧降级**：误判成副本会放开 clean 宽扫
        return TREE_MAIN, root
    same = Path(git_dir.strip()).resolve() == Path(common.strip()).resolve()
    return (TREE_MAIN if same else TREE_LINKED), root


def tree_status(deps: ExecutorDeps, tree: Path | str) -> TreeStatus:
    """量一棵工作树的当前状态。

    入：``deps``、``tree`` 目录路径。出：:class:`TreeStatus`。

    ``git status --porcelain`` 的前两列是索引态与工作区态；``??`` 表示未跟踪。
    重命名行形如 ``R  old -> new``，取 ``new`` 一侧——那才是现在磁盘上的路径。
    """
    kind, root = classify_tree(deps, tree)
    if kind in (TREE_MISSING, TREE_NOT_GIT):
        return TreeStatus(kind=kind, detail=root)

    ok, out, err = _git(deps, tree, ["status", "--porcelain", "--untracked-files=all"])
    if not ok:
        return TreeStatus(kind=kind, root=root, detail=err or "取不到 git 状态")

    modified: list[str] = []
    untracked: list[str] = []
    for line in out.splitlines():
        if len(line) < 4:
            continue
        code, name = line[:2], line[3:].strip()
        if " -> " in name:
            name = name.split(" -> ", 1)[1].strip()
        name = name.strip('"')
        (untracked if code == "??" else modified).append(name)
    return TreeStatus(
        kind=kind, root=root, modified=sorted(modified), untracked=sorted(untracked)
    )


def _discard_created(
    deps: ExecutorDeps, root: Path | str, name: str
) -> tuple[bool, str]:
    """按名单删一个新建文件——**索引感知**（回退矩阵补全第三格）。

    入：``deps``、``root`` 工作树根、``name`` 名单里的根相对路径。出：
    ``(是否成功, 动作标签或失败说明)``；标签为 ``""`` 时文件已不在树上、无事
    可做，``"untracked"``/``"staged"``/``"restore_head"`` 对应下表三格。

    新建文件在 ``git status`` 里有三格，旧矩阵只覆盖第一格：

    ==========  ======================================================
    ``??``      未跟踪。``unlink`` 即可（旧矩阵唯一覆盖的格）
    ``A…``      **agent 把新文件 ``add`` 进了索引**（staged-new）。此时
                ``git checkout -- .`` 恢复的是索引版、文件就是索引内容
                本身→原样落回；只 ``unlink`` 又留 ``AD`` 残页（仍计入
                modified）→复验永远判"仍有已跟踪改动未恢复"。须
                ``git rm -f -q --`` 连索引一并摘除（真机 1.95 round-4
                ROLLBACK 0024 三连熔断的格）
    其余非空码  该名在 HEAD 里有跟踪史（M/D/R——agent 暂存了对已跟踪文件
                的改动或删除）。按 ``git checkout HEAD --`` 恢复提交基态：
                删掉一个 HEAD 认识的文件才是毁树
    ==========  ======================================================

    谁会 ``add``：harness 自身在主树上不动索引（本模块纪律、``generate_diff``
    只在副本上 ``add -N``），staged 态只能来自 agent 侧的自发行为——矩阵必须
    盖住它。本原语只动名单内的名字；名单外条目的纪律是分层的——``??``
    bystander 不可归因、一概不碰（宽扫禁区），A 家族由 :func:`revert_tree`
    的动态扫（:func:`_discard_index_new`）按 git 真态接管。
    """
    ok, out, err = _git(
        deps, root, ["status", "--porcelain", "--untracked-files=all", "--", name]
    )
    if not ok:
        return False, f"量 {name} 的索引态失败：{err}"
    line = next((s for s in out.splitlines() if s.strip()), "")
    if not line:
        return True, ""
    code = line[:2]
    if code == "??":
        target = Path(root) / name
        try:
            if target.is_file():
                target.unlink()
        except OSError as exc:
            return False, f"删除新建文件 {name} 失败：{exc}"
        return True, "untracked"
    if "A" in code:
        # X 列 A＝索引里是新增（A /AM/AD staged-new 变体）；Y 列 A＝intent-to-add
        # （git add -N 的占位条目）——两形态同属"索引里有 HEAD 外新条目"，
        # git rm -f 均能连索引带工作树一并清（四形态实证过）
        ok, _, err = _git(deps, root, ["rm", "-f", "-q", "--", name])
        if not ok:
            return False, f"连索引摘除新建文件 {name} 失败：{err}"
        return True, "staged"
    ok, _, err = _git(deps, root, ["checkout", "HEAD", "--", name])
    if not ok:
        return False, f"按 HEAD 恢复 {name} 失败：{err}"
    return True, "restore_head"


def _discard_index_new(
    deps: ExecutorDeps, root: Path | str
) -> tuple[bool, list[str], str]:
    """摘除索引里不在 HEAD 的新条目——按 git 真态动态取名单（收获面完备层）。

    存盘名单（``edit.json`` 的 ``untracked_not_in_diff``）只在编辑时文件未被
    暂存才写得出来：agent 先 ``git add``（或 ``add -N``）再让 ``op.edit`` 取
    diff，新文件进了索引与 diff、未跟踪名单为空——存盘字段收获不到它（真机
    1.95 round-4 的形状：两轮 edit.json 均无此键、patch 里却有）。此时 git
    状态本身就是权威名单：porcelain 两列码里带 ``A``（``A ``／``AM``／
    ``AD``／`` A``）＝索引有 HEAD 外新条目，逐名 ``git rm -f`` 连索引带工作
    树摘除（四形态均实证清零）。

    为什么这不是宽扫：A 家族＝对索引动过手术的条目，而主树基线经基线门验过
    净——回滚时刻树上的任何 A 条目都只能是本调优会话写进去的（可归因），
    ``checkout -- .`` 本就无差别回退名单外的**已跟踪**改动，本扫把同一条
    "恢复到基线"的原则补到索引新条目上。不可归因的 ``??`` bystander 一概
    不碰（留在 leftover 报告里）；M/D/R 等已跟踪态走 ``checkout`` 恢复。

    出：``(是否成功, 摘除名列表, 失败说明)``。
    """
    ok, out, err = _git(deps, root, ["status", "--porcelain"])
    if not ok:
        return False, [], f"扫描索引新条目失败：{err}"
    names: list[str] = []
    for line in out.splitlines():
        if len(line) < 4:
            continue
        code = line[:2]
        if "A" not in code:
            continue
        name = line[3:].strip()
        if name.startswith('"') and name.endswith('"'):
            name = name[1:-1]
        if name and name not in names:
            names.append(name)
    removed: list[str] = []
    for name in names:
        ok_one, tag = _discard_created(deps, root, name)
        if not ok_one:
            return False, removed, tag
        if tag:
            removed.append(name)
    return True, removed, ""


def revert_tree(
    deps: ExecutorDeps,
    tree: Path | str,
    *,
    scope: str = SCOPE_LINKED_ONLY,
    declared_root: str | Path | None = None,
    created: list[str] | None = None,
) -> tuple[bool, str]:
    """把工作树恢复到干净态。

    入：``deps``、``tree`` 目标工作树；``scope`` 授权范围（默认只允许副本）；
    ``declared_root`` 动主工作树时必须给出的声明根路径；``created`` 本轮新建的文件
    名单（主工作树上据它逐个删）。出：``(是否成功, 说明)``。

    **副本与主工作树的撤销方式不同，这是有意的**：

    ==========  ======================================================
    副本        ``git checkout -- .`` + ``git clean -fd``（它可丢弃）
    主工作树    ``git checkout -- .`` + **按名单逐个删 ``??`` 新建**（``??``
                不可归因、禁宽扫）+ **动态摘除索引新条目**（A 家族：基线
                净树后索引里冒出的新条目＝本会话所为、可归因）
    ==========  ======================================================

    动主工作树还要求 ``declared_root`` 与 git 实际解析出的根一致。挡住的是"路径算错
    了"——那正是今天那轮排查的形状：代码在位、唯一、正确，而作用在了另一份东西上。
    """
    kind, root = classify_tree(deps, tree)
    if kind == TREE_MISSING:
        return False, root
    if kind == TREE_NOT_GIT:
        return False, (
            f"不是 git 工作树，无自带撤销能力：{tree}"
            f"（{root}）——此类目录须改前备份、撤销即还原备份"
        )

    if kind == TREE_MAIN:
        if scope != SCOPE_DECLARED_MAIN:
            return False, (
                f"{tree} 是主工作树（根 {root}），当前授权范围只允许副本。"
                f"确需在真实工程仓上撤销须显式传 scope={SCOPE_DECLARED_MAIN} "
                "并给出 declared_root"
            )
        if declared_root is None:
            return False, "动主工作树须同时给出 declared_root，用于核对路径没算错"
        if Path(str(declared_root)).resolve() != Path(root).resolve():
            return False, (
                f"声明的根 {declared_root} 与实际解析出的根 {root} 不一致——"
                "拒绝执行：这正是'作用在了另一份东西上'的形状"
            )

    if kind == TREE_LINKED:
        # 先撤索引再丢改动：``generate_diff`` 在副本上用过 ``git add -N``，而
        # intent-to-add 的文件已进索引——此时 ``clean`` 不会删它、``checkout``
        # 反而会把它落成一个空文件。用例当场抓到了这一条：第二次应用时 git 说
        # "already exists in working directory"。
        ok, _, err = _git(deps, tree, ["reset", "-q"])
        if not ok:
            return False, f"撤销索引失败：{err}"

    ok, _, err = _git(deps, tree, ["checkout", "--", "."])
    if not ok:
        return False, f"丢弃已跟踪改动失败：{err}"

    if kind == TREE_LINKED:
        ok, _, err = _git(deps, tree, ["clean", "-fd"])
        if not ok:
            return False, f"清理未跟踪文件失败：{err}"
        return True, f"副本已恢复干净（{root}）"

    removed: list[str] = []
    staged_removed: list[str] = []
    for name in created or []:
        ok, tag = _discard_created(deps, root, name)
        if not ok:
            return False, tag
        if tag:
            removed.append(name)
            if tag == "staged":
                staged_removed.append(name)
    # 收获面完备层：存盘名单收获不到的 A 家族条目（agent 先 add 后取 diff 的
    # 形状）由 git 真态兜底——checkout 对它们无效（从索引落回），不清则复验
    # 永远判"仍有已跟踪改动未恢复"（真机 1.95 round-4 ROLLBACK 0024）
    ok_sweep, swept, sweep_err = _discard_index_new(deps, root)
    if not ok_sweep:
        return False, sweep_err
    leftover = tree_status(deps, tree).untracked
    detail = f"主工作树已丢弃已跟踪改动，按名单处理 {len(removed)} 个新建文件"
    if staged_removed:
        # 第三格是本刀新补的：点名 staged 摘除数——排障区分「名单没删掉」与
        # 「删了但索引残留」就靠它
        detail += (
            f"（其中 {len(staged_removed)} 个曾被暂存进索引、连索引一并摘除）"
        )
    if swept:
        swept_note = "、".join(swept[:5])
        detail += (
            f"；另按 git 真态动态摘除 {len(swept)} 个名单外索引新条目"
            f"（{swept_note}）"
        )
    if leftover:
        # 不扫掉它们、也不假装干净：剩下的未跟踪文件不属本轮，宽扫会毁掉别人的东西
        detail += f"；仍有 {len(leftover)} 个未跟踪文件非本轮所建，未动"
    return True, detail
