"""工作树的安全护栏，以及 patch 的生成、应用与撤销。

P3 的目标是"危险操作在结构上不可能"。本模块是这句话在文件层的落点：它经手的每个
动作都会先问"这是哪种工作树"，再决定允许做到哪一步。

**三条设计决定，都来自已经付过的学费。**

一、**不做"永不碰主工作树"的承诺，因为那会是假的。** 部署侧那台机上 vllm-ascend 是
editable 安装且 import 直接解析到工程仓，所以"改在隔离副本里"的改动根本测不到——
改动必须落在真实工程仓里才能被度量。既然如此，就不能把禁令写成"只允许动副本"，那样
真实路径只会绕过本模块。改成：**动主工作树需要显式声明，并且声明的根路径要与实际
解析出的根一致**。挡住的是"算错了目录"这类错误，而不是合法需求。

二、**在主工作树上永不做宽扫。** 副本上撤销可以 ``git clean -fd``（它本来就是可丢弃
的）；主工作树上只做 ``git checkout -- .``，而本轮新建的文件**按记录的文件名逐个删**。
这与"禁止 ``pkill -f`` 扫杀"是同一条纪律：共享的现场上只能动你确知是自己造出来的
东西，而"看起来像是我造的"不算确知。

三、**diff 从工作树生成，不取提案里的字符串。** 原先 ``op.edit`` 把 agent 提案里的
``diff`` 字段直接落盘，记下的是它**声称**改了什么。应当记它**实际**改了什么——这是
"产物应当只在它所记录的事情真的发生之后才落盘"的同一处应用。两者不一致时不静默取
其一，而是把不一致本身报出来。

**未跟踪文件不静默丢弃。** ``git diff`` 不含未跟踪文件，于是"新增了一个文件"的改动
会生成一份看不出新增的 diff。本模块把未跟踪文件单列出来，并在副本上用
``git add -N`` 把它们纳入 diff；主工作树上不动索引（那会改变别人看到的 git 状态），
只把名单报出来由调用方处置。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from msagent.tuner_orchestrator.executors.base import ExecutorDeps
from msagent.tuner_orchestrator.state.observe import PATCH_APPLY_MARKER

__all__ = [
    "COMPILED_SUFFIXES",
    "SCOPE_DECLARED_MAIN",
    "SCOPE_LINKED_ONLY",
    "TREE_LINKED",
    "TREE_MAIN",
    "TREE_MISSING",
    "TREE_NOT_GIT",
    "DiffResult",
    "TreeStatus",
    "apply_patch",
    "classify_tree",
    "discover_edit_trees",
    "generate_diff",
    "resolve_tree",
    "revert_round",
    "revert_tree",
    "tree_status",
]

# 工作树的四种身份。``missing`` 与 ``not_git`` 分开，因为处置不同：前者是路径算错了
# （上游的事实有问题），后者是这个目录确实存在但没有版本控制（撤销能力得另找）。
TREE_MAIN = "main"
TREE_LINKED = "linked"
TREE_NOT_GIT = "not_git"
TREE_MISSING = "missing"

# 破坏性操作的授权范围。默认只允许副本；要动主工作树必须显式给后者并带上声明的根。
SCOPE_LINKED_ONLY = "linked_only"
SCOPE_DECLARED_MAIN = "declared_main"

# 编译产物类后缀——**形态判定口径**：工作树已跟踪改动里出现任一即"编译形态"。
# 消费方两处共用一份口径：rollback 的回退形态判定（maps 层参不参与三态合成）
# 与 redeploy 的生效证据面形态分派（11-05 起形态与类别解耦：.py 载体的 triton
# kernel 与 python_layer 同属 python 形态）。落在 patch 而不是消费方各自模块：
# 两处必须同判据，且 redeploy 不能 import rollback（rollback 侧已 import
# redeploy）。.yaml/.toml 一类配置与 .py 同侧——重启即生效、在 maps 里同样
# 无证据面
COMPILED_SUFFIXES = (".so", ".o", ".a", ".dylib", ".dll", ".pyd")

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


@dataclass
class DiffResult:
    """一次 diff 生成的结果。

    ``diff`` 为统一格式补丁全文；``untracked`` 为未被纳入 diff 的未跟踪文件（在主
    工作树上不改索引，故它们只被报出而不进 diff）；``claimed_mismatch`` 在调用方给
    了声称的 diff 且与实测不一致时为真。
    """

    ok: bool
    diff: str = ""
    untracked: list[str] = field(default_factory=list)
    claimed_mismatch: bool = False
    detail: str = ""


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


def resolve_tree(
    deps: ExecutorDeps, *, claimed: str | None = None
) -> tuple[str, str]:
    """定出该在哪棵工作树上改动（主树口径）。

    入：``deps`` 执行器依赖、``claimed`` 提案声称的工作目录（只用于核对，不被采信）。
    出：``(工作树路径, 不一致说明)``；解析不出时路径为空串、说明给出原因。

    **路径取自配置解析的产出（``baseline/resolved.json`` 的 ``vllm_ascend_root``），
    不取提案给的那个。** 这与基线那几个参数同一条规则：控制面手上已有的事实不让提案
    复述——复述会错，而错了的表现是"改动没生效"而不是"目录不对"。

    ``claimed`` 与它不一致时**报出来**而不是二选一。那种不一致正是静默假阴性的入口：
    改动落在 A，而度量 import 的是 B，于是性能毫无变化，系统把它记成"这个优化无效"
    ——而优化无效是调优里的常态，不会有任何门禁觉得异常。

    只认主树的调用方用本函数（基线验树、无记录回退等）；**编辑落点要按哪棵树有
    改动来选**的用 :func:`resolve_edit_tree`。
    """
    root = _resolved_value(deps, "vllm_ascend_root")
    if not root:
        return "", (
            "取不到工程仓根（baseline/resolved.json 的 vllm_ascend_root）——"
            "没有它就不知道该在哪棵树上改，也无从核对度量会 import 哪一份"
        )
    if claimed and Path(str(claimed)).resolve() != Path(root).resolve():
        return root, (
            f"提案声称在 {claimed} 改动，而配置解析出的工程仓根是 {root}。"
            "两者不一致时改动可能落在不被 import 的那一份上——那会表现为"
            "「这个优化无效」而不是任何错误"
        )
    return root, ""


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


def _tree_has_tracked_changes(deps: ExecutorDeps, tree: str) -> bool:
    """出：该树是否有已跟踪改动（未跟踪新文件不算——与基线验树同口径）。"""
    status = tree_status(deps, tree)
    return status.is_git and bool(status.modified)


def _anchor_work_dir(deps: ExecutorDeps, claimed: str) -> Path | None:
    """入：``claimed`` 声称的工作目录（绝对或相对路径）。出：锚定后的绝对
    路径；解不开为 None。

    **相对路径锚 run 目录归一**（115 serial 8 实证：克隆树物理上就在
    ``<run>/cann-src/ops-math``，会话按其视角给了相对形态，而裸 ``resolve``
    按进程 cwd 解析——树明明在 run 目录内，被判成「不在」）。与 msopprof
    执行器的 ``_work_dir`` 是同一条归一纪律：路径锚定是控制面的职责，
    不该逼提案面用任何一种特定形态。
    """
    raw = Path(str(claimed))
    try:
        if raw.is_absolute():
            return raw.resolve()
        return (Path(deps.run_dir).resolve() / raw).resolve()
    except OSError:
        return None


def _claimed_edit_tree(deps: ExecutorDeps, claimed: str | None) -> tuple[str | None, str]:
    """核验提案声称的编辑树是否为 agent 自主克隆仓（cann_auto_clone 预授权面）。

    ``cann_auto_clone=true`` 预授权 agent 克隆 CANN 算子源仓，而克隆树路径只有
    agent 知道（控制面代码里没有它，配置解析的 ``resolved`` 也不含它）——"claimed
    只核对不采信"的规则理由是"控制面手上已有的事实不让提案复述"，在这第三棵树上
    前提不成立：这正是控制面**没有**的事实。于是核验后采信，不是盲信——四条全过
    才收：路径在 run 目录之内（防声称系统目录或别人的工程；相对路径先锚 run
    目录再核）、存在、是 git 仓、有已跟踪改动（与 resolved 两树的判据同口径）。
    克隆后从未动过的仓不会被选中。

    出：``(采信的树, 未采信原因)``——采信时原因为空串。原因随选树 note 与
    op.edit 的失败文案落盘：真机 115 0032，声称 diff 与克隆仓磁盘逐字合，
    work_dir 指错层（克隆根非 git 仓）核验不采信，失败文案只说「磁盘上没有
    任何改动」＝对世界说了假话，下段会话与排障都只能靠猜。
    """
    if not claimed:
        return None, "提案没带 work_dir"
    resolved = _anchor_work_dir(deps, claimed)
    if resolved is None:
        return None, "work_dir 路径解不开"
    run_root = Path(deps.run_dir).resolve()
    if not resolved.is_relative_to(run_root):
        return None, "work_dir 不在 run 目录内"
    status = tree_status(deps, resolved)
    if not status.is_git:
        return None, "work_dir 不是 git 仓（或不存在）"
    if not status.modified:
        return None, "work_dir 是 git 仓但其上没有已跟踪改动"
    return str(resolved), ""


# run 目录内的编辑树发现：往下三层够用——克隆落位的既有形态是
# ``<run>/cann-src/<repo>``（深度 2）。代码里此前没有任何落位约定（只有
# ``_anchor_work_dir`` 的 docstring 提过一次），所以发现按位置枚举而不认路径名
_DISCOVER_MAX_DEPTH = 3


def discover_edit_trees(deps: ExecutorDeps) -> list[str]:
    """出：run 目录内「是 git 仓且有已跟踪改动」的树（绝对路径、去重有序）。

    第三棵树此前只有 ``claimed`` 一条采信路，而**声称它的通道不止一个、含义也
    不是一个**：op.edit 的 ``work_dir`` 是提案自带的编辑树（``proposal`` 侧），
    run_test 触发传下来的 ``cwd`` 来自 ``plan.json`` 的 ``work_dir``＝**量具的
    工作目录**（``tasks/run_test`` 侧）。27B 形态下两者结构上就是两样东西——
    bench 脚本在 ``/vllm-workspace/vllm-ascend`` 下跑，编辑落在
    ``<run>/cann-src/ops-nn`` 的克隆仓里。于是测量通道永远拿不到编辑树，而它
    恰是「先测后提」契约要对账的那一棵：两条通道对同一棵树一个可见一个不可
    见，契约与能力面互锁（真机 27B 两个 run 卡死同一点）。

    **发现不是猜**：判据与 :func:`_claimed_edit_tree` 同口径（在 run 目录内＋
    存在＋是 git 仓＋有已跟踪改动），只把「路径只有 agent 知道」这个前提换成
    「位置在 run 目录内可枚举」。歧义由调用方处置——控制面不替人猜是哪一棵。

    走到仓就不再往里钻（仓内子目录属同一棵树）；是不是仓先看目录里有没有
    ``.git``（目录或副本的 .git 文件），只对命中的花一次 git 调用——run 目录下
    的产物目录成百上千，逐个问 git 的代价不该由测量路径付。
    """
    run_root = Path(deps.run_dir).resolve()
    found: list[str] = []
    stack: list[tuple[Path, int]] = [(run_root, 0)]
    while stack:
        path, depth = stack.pop()
        if depth >= _DISCOVER_MAX_DEPTH:
            continue
        try:
            entries = sorted(item for item in path.iterdir() if item.is_dir())
        except OSError:
            continue
        for entry in entries:
            if entry.name == ".git":
                continue
            if (entry / ".git").exists():
                if _tree_has_tracked_changes(deps, str(entry)):
                    found.append(str(entry.resolve()))
                continue
            stack.append((entry, depth + 1))
    return sorted(dict.fromkeys(found))


def resolve_edit_tree(
    deps: ExecutorDeps, *, claimed: str | None = None, discover: bool = False
) -> tuple[str, str]:
    """op.edit 的选树：主树优先，**按哪棵树上有改动**回退上游仓，再核验声称树。

    入：``deps``、``claimed`` 提案声称的工作目录（resolved 两树之外时按
    :func:`_claimed_edit_tree` 核验采信）。
    出：``(选中的树, 说明)``；说明非空时记入 edit 记录（不判失败）；一棵都取不到
    时树为空串、说明给出原因。

    算子 kernel 真身可在上游 vllm 仓（vllm-ascend 只是平台接线层）：编辑落在上游
    时主树在结构上不可能出现该改动——原先单树口径把这种编辑一律判成
    contract_violation"工作树没有任何改动"，而磁盘上明明有与提案逐字节一致的
    真改动（真机 r25 验出）。同一形态第三次出现（真机 27B：对 CANN 内置算子，
    工程仓根本不含被改文件，agent 按 ``cann_auto_clone`` 预授权克隆了算子源仓、
    编辑真实落上去，而收账面只认 resolved 两棵树——真改动被判空 diff）。选树规则：

    - 主树有改动 → 主树（配置了上游仓与否都不影响，与旧口径完全一致）；
    - 主树干净、上游树有改动 → 上游树，说明记下落点在上游；
    - resolved 两树都干净、声称树核验过（:func:`_claimed_edit_tree`）→ 声称树，
      说明记下落点在 agent 自主克隆仓；
    - resolved 两树都干净、声称缺位或未过核验、``discover`` 为真且 run 目录内
      **唯一**一棵带改动的仓（:func:`discover_edit_trees`）→ 该仓；多棵则不选，
      候选进说明。``discover`` 只给没有声称通道的调用方（测量侧拿到的 cwd 是
      量具工作目录、不是编辑树）——op.edit 有声称通道，它缺 work_dir 的拒收是
      教学门，不能用发现把它抹掉；
    - 都干净 → 主树——"干净即失败"的措辞以主树为准；
    - 主树缺失、上游树在 → 上游树；两棵都没有 → 失败，沿用
      :func:`resolve_tree` 的原因。
    """
    main, main_reason = resolve_tree(deps)
    fallback = _resolved_value(deps, "vllm_root")
    if not fallback:
        # 没配上游仓：选树与旧口径一字不差
        selected, note = main, ""
    elif main and _tree_has_tracked_changes(deps, main):
        selected = main
        note = ""
    elif fallback and _tree_has_tracked_changes(deps, fallback):
        selected = fallback
        note = (
            f"主树 {main} 干净而上游 vllm 仓 {fallback} 有本轮改动——编辑落在上游仓"
            if main
            else f"主树缺失，核上游 vllm 仓 {fallback}"
        )
    elif main:
        selected, note = main, ""
    elif fallback:
        selected, note = fallback, f"只配置了上游仓根（vllm_root）：{fallback}"
    else:
        return "", main_reason
    claim_reason = ""
    if selected and not _tree_has_tracked_changes(deps, selected):
        # resolved 两树皆干净时才试声称树：cann_auto_clone 预授权的第三棵树。
        # 优先级钉在 resolved 树之后——控制面知道的事实先于 agent 的声称，
        # 两处都有改动时（单变量纪律下已是异常）以 resolved 树为准并由下方
        # 的不一致说明报出来。没采信时原因进 note（随后随 op.edit 的失败文案
        # 与失败行落盘——真机 115 0032：真改动在克隆仓、work_dir 指错层，文案
        # 只说「磁盘上没有」＝假话且无因可查）
        claimed_tree, claim_reason = _claimed_edit_tree(deps, claimed)
        if claimed_tree is not None:
            selected = claimed_tree
            claim_reason = ""
            note = (
                f"resolved 两树（{main or '主树缺失'}"
                f"{'、' + fallback if fallback else ''}）干净，编辑落在 agent 自主"
                f"克隆的仓 {claimed_tree}（cann_auto_clone 预授权面，已核验在 run "
                "目录内且为带改动的 git 仓）"
            )
        else:
            # **按位置发现只给没有声称通道的调用方**（``discover=True``，当前仅
            # 测量侧 ``rebuild.edit_facts``）：op.edit 有声称通道，它缺 work_dir
            # 时的拒收是**教学门**——拒文点名没带 work_dir、教怎么填（0032 的
            # 教训），控制面替它把树找出来等于把那道门删了（「控制面替人猜等于
            # 删掉门禁」）。测量侧没有这条通道：run_test 触发拿到的 cwd 是量具
            # 工作目录、不是编辑树，于是只能按位置找。唯一一棵带改动的仓即采信
            # （判据同口径）；多棵则不选，候选进 note 由调用方报出来——归属不了
            # 就不猜，猜错＝读数按错的编辑归属，那是无声的错
            discovered = discover_edit_trees(deps) if discover else []
            if len(discovered) == 1:
                selected = discovered[0]
                claim_reason = ""
                note = (
                    f"resolved 两树（{main or '主树缺失'}"
                    f"{'、' + fallback if fallback else ''}）干净，按位置发现 run "
                    f"目录内唯一带改动的仓 {selected}（判据同第三棵树：在 run 目录"
                    "内、是 git 仓、有已跟踪改动）"
                )
            elif len(discovered) > 1:
                note = (note + "；" if note else "") + (
                    "run 目录内有多棵带改动的仓（"
                    + "、".join(discovered[:5])
                    + "）——归属不了就不猜，编辑树须由提案的 work_dir 点明"
                )
    if claimed:
        # 一致性比对同一把锚（相对路径先锚 run 目录）：比对的两侧若一边按
        # cwd 解析、一边是选树的绝对路径，相对形态会永远判不一致
        anchored = _anchor_work_dir(deps, claimed)
        if anchored is not None and anchored != Path(selected).resolve():
            note = (note + "；" if note else "") + (
                f"提案声称在 {claimed} 改动，而控制面核对的树是 {selected}。"
                + (f"声称树未被采信：{claim_reason}。" if claim_reason else "")
                + "两者不一致时改动可能落在不被 import 的那一份上——那会表现为"
                "「这个优化无效」而不是任何错误"
            )
    return selected, note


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


def generate_diff(
    deps: ExecutorDeps,
    tree: Path | str,
    *,
    claimed: str | None = None,
) -> DiffResult:
    """从工作树生成本轮改动的统一格式补丁。

    入：``deps``、``tree`` 工作树路径、``claimed`` 提案声称的 diff（给了就与实测
    比对）。出：:class:`DiffResult`。

    **工作树干净即失败。** "说改了而工作树没有改动"是必须报出来的——不报的话，后面
    会有一份记录着空改动的 patch.diff，而它看起来与"改了但 diff 没取到"完全一样。
    文案只对**这棵树**说「没有」，不对整个磁盘说——真改动可能落在控制面没选中的
    树上（哪棵树、为何没选中，由调用方补进失败文案）。

    副本上用 ``git add -N`` 把未跟踪文件纳入 diff；主工作树上不动索引，只把名单放进
    ``untracked`` 由调用方处置。两者的差别不是能力差别，是**该不该在别人的现场留下
    索引改动**。
    """
    status = tree_status(deps, tree)
    if not status.is_git:
        return DiffResult(ok=False, detail=status.detail or f"不是 git 工作树：{tree}")
    if not status.dirty:
        return DiffResult(
            ok=False,
            detail=(
                "工作树没有任何改动——提案声称改了，而控制面核对的这棵树上没有。"
                "不落空 diff：那与'改了但 diff 没取到'无法区分"
            ),
        )

    untracked = list(status.untracked)
    if untracked and status.kind == TREE_LINKED:
        # intent-to-add：只进索引不提交，使 git diff 覆盖新增文件。副本是可丢弃的，
        # 在它的索引上留痕没有外部影响
        ok, _, err = _git(deps, tree, ["add", "-N", "--", *untracked])
        if not ok:
            return DiffResult(ok=False, detail=f"纳入新增文件失败：{err}")
        untracked = []

    ok, diff, err = _git(deps, tree, ["diff", "--no-color"])
    if not ok:
        return DiffResult(ok=False, detail=f"生成 diff 失败：{err}")
    if not diff.strip():
        return DiffResult(
            ok=False,
            untracked=untracked,
            detail=(
                "有改动但 diff 为空"
                + (f"——改动全在未跟踪文件里：{'、'.join(untracked[:5])}" if untracked else "")
            ),
        )

    mismatch = claimed is not None and claimed.strip() != diff.strip()
    return DiffResult(
        ok=True,
        diff=diff + ("\n" if not diff.endswith("\n") else ""),
        untracked=untracked,
        claimed_mismatch=mismatch,
        detail=(
            "提案声称的 diff 与工作树实测不一致——已按实测落盘"
            if mismatch
            else ""
        ),
    )


def worktree_fingerprint(deps: ExecutorDeps) -> str | None:
    """出：当前工作树的编辑指纹；树取不到或没有改动时为 None。

    会话内测量（``run_test``，P2.7）发生在提交之前——``rounds/<i>/patch.diff``
    尚未落盘，轮指纹无从盖起，此时从工作树现抄"测的是哪份编辑"。选树与 op.edit
    提交同一条规则（:func:`resolve_edit_tree`：主树优先，按哪棵树上有改动回退
    上游仓）——两处选不同的树，提交时的对账就对不上；diff 同样出自
    :func:`generate_diff`，与提交落盘的 patch.diff 同源，同一棵树上两者逐字节
    相同，``om.edit_fingerprint`` 因此相等。树没有改动（测无可归因的编辑）时为
    None：与轮指纹缺 patch 的语义一致——无从归属，按未测处理。

    两个调用方（operator 的盖章回落、run_test 的幂等键）共用这一个函数：
    指纹口径两处各自算就会出现"同一棵树两个指纹"，而对不上不报错——那正是
    时效绑定要防的错配，不能由实现自己再制造一遍。
    """
    from msagent.tuner_orchestrator.phases import op_machine as om

    tree, _ = resolve_edit_tree(deps)
    if not tree:
        return None
    generated = generate_diff(deps, tree)
    if not generated.ok:
        return None
    return om.edit_fingerprint(generated.diff, generated.untracked)


def apply_patch(
    deps: ExecutorDeps,
    tree: Path | str,
    diff_text: str,
    *,
    run_dir: Path | str,
) -> tuple[bool, list[str], str]:
    """把一份补丁应用到工作树。

    入：``deps``、``tree`` 目标工作树、``diff_text`` 补丁全文、``run_dir`` run 目录
    （落在途标记用）。出：``(是否成功, 本次新建的文件名单, 说明)``。

    **先 ``--check`` 再应用**：全成或全不成，避免把工作树留在半应用态。``--check``
    过了而应用仍失败是极少数情形（磁盘、权限），此时在途标记仍在，由
    ``observe.patch_half_applied`` 判出——代码态此时是**未知**，不是错，而未知比错更
    危险，必须拦在度量之前。

    返回新建文件名单是为了撤销：主工作树上不允许 ``git clean`` 宽扫，只能按名单逐个
    删。名单从应用前后的未跟踪集合取差，不从补丁头解析——补丁头的格式有多种方言，
    而"应用前后的差"是直接观测。
    """
    status = tree_status(deps, tree)
    if not status.is_git:
        return False, [], status.detail or f"不是 git 工作树：{tree}"

    before = set(status.untracked)
    patch_file = Path(run_dir) / "state" / "patch_apply.diff"
    marker = Path(run_dir) / PATCH_APPLY_MARKER
    try:
        patch_file.parent.mkdir(parents=True, exist_ok=True)
        # 补丁按字节往返：write_text 默认在 Windows 把 LF 译成 CRLF，git apply
        # 会拿译过的上下文去对工作树（① 树恢复用例当场抓到）——补丁是字节级产物
        patch_file.write_text(diff_text, encoding="utf-8", newline="\n")
    except OSError as exc:
        return False, [], f"写补丁临时文件失败：{exc}"

    ok, _, err = _git(deps, tree, ["apply", "--check", "--verbose", str(patch_file)])
    if not ok:
        return False, [], f"补丁无法干净应用，已放弃（未改动工作树）：{err}"

    try:
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(str(tree), encoding="utf-8")
    except OSError as exc:
        # 标记落不下去就不应用：没有标记的应用一旦中断，半应用态无从判出
        return False, [], f"落在途标记失败，未应用：{exc}"

    ok, _, err = _git(deps, tree, ["apply", str(patch_file)])
    if not ok:
        return False, [], f"应用失败（在途标记保留，代码态未知）：{err}"

    after = set(tree_status(deps, tree).untracked)
    created = sorted(after - before)
    marker.unlink(missing_ok=True)
    return True, created, "已应用"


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


def revert_round(
    deps: ExecutorDeps,
    tree: Path | str,
    diff_text: str,
    *,
    run_dir: Path | str,
    created: list[str] | None = None,
    scope: str = SCOPE_LINKED_ONLY,
    declared_root: str | Path | None = None,
) -> tuple[bool, str]:
    """撤销**单轮**编辑：反向应用该轮 patch，早前轮次的改动不动。

    入：``deps``、``tree`` 该轮记录的工作树（``edit.json`` 的 ``tree``）、
    ``diff_text`` 该轮 patch 全文、``run_dir`` run 目录（在途标记与补丁临时文件
    落在这）、``created`` 该轮新建文件名单（未纳入 diff 的那部分）、``scope`` /
    ``declared_root`` 与 :func:`revert_tree` 同义的授权范围。出：
    ``(是否成功, 说明)``。

    与 :func:`revert_tree` 的分工：那是"整棵树回干净"（REJECT 弃候选、口径拨回
    ——现场全部作废）；本函数是"轮间继续迭代时撤掉刚测完的劣化轮"——早前轮次
    的改动可能是提案方有意叠加的正收益，整树洗掉等于替它做掉这个决策。反向应用
    恰好只动这一轮记过账的改动。

    原子性与正向应用（:func:`apply_patch`）同一套纪律：先 ``--check --reverse``
    再应用，全成或全不成。``--check`` 未过即树态与该轮 patch 已不符（之后有人
    动过同一处）：不硬撕、不 ``--reject`` 部分应用，如实报失败由调用方记事件，
    基线脏树门兜底。在途标记同用 :data:`PATCH_APPLY_MARKER`——反向应用中断在
    半途与正向半应用是同一种"代码态未知"，拦截逻辑不分方向。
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
                f"确须撤销须显式传 scope={SCOPE_DECLARED_MAIN} 并给出 declared_root"
            )
        if declared_root is None:
            return False, "动主工作树须同时给出 declared_root，用于核对路径没算错"
        if Path(str(declared_root)).resolve() != Path(root).resolve():
            return False, (
                f"声明的根 {declared_root} 与实际解析出的根 {root} 不一致——"
                "拒绝执行：这正是'作用在了另一份东西上'的形状"
            )

    if kind == TREE_LINKED:
        # generate_diff 在副本上用过 git add -N，intent-to-add 残留会让反向应用
        # 判"文件已存在"——先撤索引（与 revert_tree 同一条学费）
        ok, _, err = _git(deps, tree, ["reset", "-q"])
        if not ok:
            return False, f"撤销索引失败：{err}"

    applied = False
    if diff_text.strip():
        patch_file = Path(run_dir) / "state" / "revert_round.diff"
        marker = Path(run_dir) / PATCH_APPLY_MARKER
        try:
            patch_file.parent.mkdir(parents=True, exist_ok=True)
            # 与 apply_patch 同款：补丁按字节往返，不接受平台换行翻译
            patch_file.write_text(diff_text, encoding="utf-8", newline="\n")
        except OSError as exc:
            return False, f"写补丁临时文件失败：{exc}"
        ok, _, err = _git(deps, tree, ["apply", "--check", "--reverse", str(patch_file)])
        if not ok:
            return False, f"反向应用校验未过（树态与该轮 patch 不符），未动树：{err}"
        try:
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text(str(tree), encoding="utf-8")
        except OSError as exc:
            return False, f"落在途标记失败，未应用：{exc}"
        ok, _, err = _git(deps, tree, ["apply", "--reverse", str(patch_file)])
        if not ok:
            return False, f"反向应用失败（在途标记保留，代码态未知）：{err}"
        marker.unlink(missing_ok=True)
        applied = True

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
    detail = "已反向应用该轮 patch" if applied else "该轮 patch 为空，无已跟踪改动可撤"
    detail += f"，按名单处理 {len(removed)} 个新建文件"
    if staged_removed:
        detail += (
            f"（其中 {len(staged_removed)} 个曾被暂存进索引、连索引一并摘除）"
        )
    leftover = tree_status(deps, tree).untracked
    if leftover:
        # 早前轮次与别人的未跟踪文件不属本轮，宽扫会毁掉不属于这份撤销的东西
        detail += f"；仍有 {len(leftover)} 个未跟踪文件非本轮所建，未动"
    return True, detail
