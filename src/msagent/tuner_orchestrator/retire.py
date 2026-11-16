"""退役清理钩子（#57 同族第三支刀，11-08「1+3 并落」的刀 3）。

真机 115 实锤：退役 run 的账内改动（csrc 源文件编辑、包内重编产物）跨 run
遗留在共享工作树上，把下一个 run 堵死在净树门外——环境类拒收不进失败计数、
不召唤修复环，``--unblock`` 也洗不掉树面事实（刀 1 已把拒收喂回修复环，本刀
把「退役时收走自己的东西」机器化，让遗留根本不发生）。清理此前只能人肉两步
（checkout 声明的源文件＋手删 vendors 束）。**按 run 自己记的账**（edit.json
/ patch.diff / rebuild_stamp.json）精确撤销，账外一律不动、只报告。

三条纪律，与 live 路径的回退矩阵同源、差异处都有退役场景的原因：

- **机器只撤销自己记过账的改动。** 树上当前的已跟踪改动必须全部落在本 run
  的记录内（patch 头 ``b/`` 侧 ∪ 未入 diff 名单 ∪ stamp 记的产物）才执行
  ``revert_tree``：它的整树洗无法选择性撤销，带着账外改动执行会毁掉别人的
  现场（后来的 run、或人后来的改动）。出现账外已跟踪改动即跳过该树、逐条
  点名交人工裁决。live 回退（``_revert_round_edit``）没有这道守卫——那时树
  是本 run 的工作区、基线门刚验过净；退役清理面对的是一盘共享的残局。
- **产物面报告优先，``--purge`` 才删。** csrc 链的构建产物按 stamp 记账清
  理，分界取盘上 ``mtime`` 与该产物最近一次 ``built_at`` 的先后：早于它＝
  还是本 run 构建所写＝可清；不早于它＝已被后续构建覆盖（别的 run 的活产
  物）＝不动。隔离安装（ops 链）的产物在 run 目录内、随档留底，不占树、
  不删。
- **幂等。** 重复执行时树已净、产物已不在，逐面报「无事可做」，不翻任何账；
  ``run_retired`` 事件每次执行各落一条（退役清理是操作行为，每次都值得留痕）。

活 run 拒收在 CLI 层（``cli._retire``）：进程还活着说明还没退役。本模块不建
协调器——离线清理工具不该在退役 run 的账上补记 ``code_change``（那是 resume
「换码续跑」的语义，retire 没有「本进程执行这份代码」的事实可记）。
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from msagent.tuner_orchestrator import retire_tree as pt
from msagent.tuner_orchestrator.executors.base import ExecutorDeps

__all__ = ["retire_run"]

CLASS_VLLM_ASCEND_CSRC = "vllm_ascend_csrc"


def _json_or(path: Path) -> Any:
    """入：``path`` JSON 文件。出：解析结果；不可读或非 JSON 时为 None。"""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


@dataclass
class _EditFacts:
    """从轮目录登记的 patch 与 edit.json 提取的树账。"""

    tree: str
    touched: list[str]


def _diff_touched(diff_text: str) -> list[str]:
    """提取 unified diff 的 b/ 侧仓库相对路径，包含带引号的路径。"""
    files: list[str] = []
    for line in diff_text.splitlines():
        if not line.startswith("diff --git "):
            continue
        body = line[len("diff --git ") :]
        if body.startswith('"'):
            quoted = re.findall(r'"([^\"]*)"', body)
            if quoted:
                name = quoted[-1]
                files.append(name[2:] if name.startswith("b/") else name)
                continue
        match = re.match(r"^a/(.+) b/(.+)$", body)
        if match:
            files.append(match.group(2))
    return files


@dataclass
class _TreeAccount:
    """一棵树上本 run 记过账的改动（``retire_run`` 的扫描中间产物）。

    ``recorded`` 为已跟踪改动面的仓库相对路径集（patch 头 ``b/`` 侧 ∪ 未入
    diff 名单 ∪ stamp 自记的 ``touched``）；``created`` 为新建文件名单（轮
    产物的 ``untracked_not_in_diff`` ∪ stamp 自记的 ``created``；
    ``revert_tree`` 据它逐个删，与 live 回退同一条「?? 不可归因、按名单」
    纪律）；``artifacts`` 为 csrc 链
    stamp 记的包内产物（绝对路径 → 该 run 最近一次构建它的 ``built_at``）。
    """

    recorded: set[str] = field(default_factory=set)
    created: set[str] = field(default_factory=set)
    artifacts: dict[str, float] = field(default_factory=dict)


def _rel_to(root: Path, path: Path) -> str:
    """入：``root`` git 工作树根、``path`` 绝对路径。出：仓库相对 POSIX 路径。

    不在其下抛 ``ValueError``——树面允许集据此把「不在该树根下的产物」留给
    产物面处置，不猜归属。
    """
    return path.resolve().relative_to(root.resolve()).as_posix()


def _is_under(path: str, root: str) -> bool:
    """出：``path`` 是否在 ``root`` 目录之下（按解析后的路径前缀）。"""
    try:
        Path(path).resolve().relative_to(Path(root).resolve())
    except (ValueError, OSError):
        return False
    return True


def _claim_stamp(
    stamp: dict[str, Any],
    *,
    tree_hint: str,
    roots: list[str],
    accounts: dict[str, _TreeAccount],
    claims: dict[str, float],
    run_scoped: list[dict[str, Any]],
    stray: list[str],
) -> None:
    """把一份 ``rebuild_stamp.json`` 记的产物与编辑账归进账。入参皆就地更新。

    stamp 落盘时自带编辑账（``tree``/``touched``/``created``，账本完整性刀）：
    提交前死/退役的 run 没有 patch.diff/edit.json（工作树现抄通道不落轮产物），
    这三键是它唯一的树账——170606 形状（csrc 编辑遗留堵下一个 run 的净树门）
    由此从「守卫必跳、人工兜底」变回「按账收走」。先于链路分支记入，两类链路
    的编辑都落源码树。老 stamp 无这三键：此源为空，树账仍只从轮产物来，行为
    与本刀之前一致。

    csrc 链产物落包内树（``install_path`` 为空）——归属按 stamp 自记的树
    优先（＞``edit_facts`` 解析出的 ``tree_hint``，两者在场时同值），都没记
    的（老 stamp 无 tree 且轮目录无 patch.diff）按可编辑树前缀配，都配不上
    进 ``stray`` 只报告不删。其余链路的产物装在 run 目录内的隔离安装目录，
    随档留底、不占树、不删。
    """
    cls = str(stamp.get("class") or "")
    artifacts = [str(item) for item in stamp.get("artifacts") or []]
    tree = str(stamp.get("tree") or "") or tree_hint
    if tree:
        touched = [str(name) for name in stamp.get("touched") or []]
        created = [str(name) for name in stamp.get("created") or []]
        if touched or created:
            acc = accounts.setdefault(tree, _TreeAccount())
            acc.recorded.update(touched)
            acc.created.update(created)
    if cls != CLASS_VLLM_ASCEND_CSRC:
        if stamp.get("install_path"):
            run_scoped.append(
                {
                    "install_path": str(stamp.get("install_path")),
                    "artifacts": len(artifacts),
                }
            )
        else:
            stray.append(f"非 csrc stamp 未记 install_path（class={cls}），无从留档定位")
        return
    built_at = float(stamp.get("built_at") or 0.0)
    for path in artifacts:
        host = tree or next((root for root in roots if _is_under(path, root)), "")
        if not host:
            # 归属不明＝删了没有账可对（不知是谁的产物），只报告不删、也不进
            # claims（否则 --purge 会绕过「只报告」的承诺）
            stray.append(f"csrc 产物归不进任何可编辑树，只报告不删：{path}")
            continue
        claims[path] = max(claims.get(path, 0.0), built_at)
        acc = accounts.setdefault(host, _TreeAccount())
        acc.artifacts[path] = max(acc.artifacts.get(path, 0.0), built_at)


def _scan(
    run_dir: Path, deps: ExecutorDeps
) -> tuple[dict[str, _TreeAccount], dict[str, float], list[dict[str, Any]], list[str]]:
    """扫出本 run 记过账的树改动与构建产物。

    出：``(按树的账, csrc 产物全局清点(绝对路径→最近 built_at), 隔离安装 stamp
    报数, 归属不了的产物/stamp 点名)``。只认轮产物（``round-*/tuning/*/rounds/*/
    ``）——退役清理面对的是已落档的账。树账两源：轮产物 ``patch.diff``
    （提交通道的凭证，在场才解析 ``edit_facts``）＋ stamp 自记的
    ``tree``/``touched``/``created``（账本完整性刀——工作树现抄通道虽不落轮
    产物，重建过就有 stamp、编辑账随 stamp 持久；提交前死/退役的 run 由此
    也有账可退，170606 形状）。老 stamp 无这三键则第二源为空，行为与刀前
    一致。两源对同一棵树都记账时同轮覆盖合并（set 并集，不冲突）。
    """
    accounts: dict[str, _TreeAccount] = {}
    claims: dict[str, float] = {}
    run_scoped: list[dict[str, Any]] = []
    stray: list[str] = []
    roots = pt.editable_trees(deps)
    for rounds_dir in sorted(run_dir.glob("round-*/tuning/*/rounds/*")):
        stamp = _json_or(rounds_dir / "rebuild_stamp.json")
        stamp = stamp if isinstance(stamp, dict) else None
        facts = None
        if (rounds_dir / "patch.diff").is_file():
            edit = _json_or(rounds_dir / "edit.json")
            if isinstance(edit, dict):
                tree = str(edit.get("tree") or "")
                created = [str(name) for name in edit.get("untracked_not_in_diff") or []]
            else:
                tree, created = "", []
            facts = _EditFacts(
                tree=tree,
                touched=_diff_touched((rounds_dir / "patch.diff").read_text(encoding="utf-8"))
                + created,
            )
        if stamp is not None:
            _claim_stamp(
                stamp,
                tree_hint=str(facts.tree) if facts is not None else "",
                roots=roots,
                accounts=accounts,
                claims=claims,
                run_scoped=run_scoped,
                stray=stray,
            )
        if facts is None or not facts.tree:
            continue
        acc = accounts.setdefault(str(facts.tree), _TreeAccount())
        acc.recorded.update(str(name) for name in facts.touched)
        edit = _json_or(rounds_dir / "edit.json")
        acc.created.update(
            str(name) for name in ((edit or {}).get("untracked_not_in_diff") or [])
        )
    return accounts, claims, run_scoped, stray


def _retire_tree(deps: ExecutorDeps, tree: str, acc: _TreeAccount) -> dict[str, Any]:
    """按账回退一棵树；账外已跟踪改动在场即跳过并逐条点名。

    出：报告行（``tree``/``action``/``detail``/``foreign``）。``action`` 取值：
    ``reverted``（已按记录回退）/ ``clean``（无账内残留）/ ``skipped_foreign``
    （账外在场，未动）/ ``skipped``（探不出 git，未动）/ ``failed``（回退未成，
    文案在 ``detail``）。新建文件按名单删＝按记录的契约（与 live 回退同纪律），
    名单外未跟踪文件一律不碰、如实报数。
    """
    row: dict[str, Any] = {"tree": tree, "action": "", "detail": "", "foreign": []}
    status = pt.tree_status(deps, tree)
    if not status.is_git:
        row["action"] = "skipped"
        row["detail"] = (
            f"{status.detail or '不是 git 工作树'}——无机器撤销能力，"
            "核对现场后手工处置"
        )
        return row
    allowed = set(acc.recorded)
    for path in acc.artifacts:
        try:
            allowed.add(_rel_to(Path(status.root), Path(path)))
        except (ValueError, OSError):
            continue  # 产物不在该树根下：归产物面处置，不进树面允许集
    foreign = sorted(set(status.modified) - allowed)
    if foreign:
        row["action"] = "skipped_foreign"
        row["foreign"] = foreign
        row["detail"] = (
            "树上有本 run 账外的已跟踪改动（多半是别的 run 或人后来动的）——"
            "revert_tree 是整树洗、无法选择性撤销，带着它们执行会毁掉账外的"
            "现场。逐条点名如 foreign，确认归属后再清"
        )
        return row
    if not status.modified and not (set(acc.created) & set(status.untracked)):
        row["action"] = "clean"
        row["detail"] = "已跟踪面净、账内新建文件不在（无账内残留）"
        return row
    ok, detail = pt.revert_tree(
        deps,
        tree,
        scope=pt.SCOPE_DECLARED_MAIN,
        declared_root=tree,
        created=sorted(acc.created),
    )
    row["action"] = "reverted" if ok else "failed"
    row["detail"] = detail
    return row


def _retire_artifacts(
    claims: dict[str, float], *, purge: bool
) -> list[dict[str, Any]]:
    """csrc 产物面：报告优先，``purge`` 才删。

    分界＝盘上 ``mtime`` 与该产物**最近一次** ``built_at``（同 run 多轮 stamp
    取最晚）：早于它＝盘上还是本 run 构建所写＝可清；不早于它＝已被后续构建
    覆盖（可能是别的 run 的活产物，其 stamp 在它自己的 run 目录里、这边看不
    见）＝一律不动。时钟同值按「已被覆盖」处理——宁可漏删一个残留，不误删
    一个活产物。
    """
    rows: list[dict[str, Any]] = []
    for path, bound in sorted(claims.items()):
        target = Path(path)
        row: dict[str, Any] = {"path": path, "verdict": "", "detail": ""}
        if not target.exists():
            row["verdict"] = "gone"
            row["detail"] = "已不在（此前清理或随树恢复）"
        else:
            try:
                mtime = target.stat().st_mtime
            except OSError as exc:
                row["verdict"] = "unreadable"
                row["detail"] = f"读不到 mtime（{exc}），不删"
            else:
                if mtime >= bound:
                    row["verdict"] = "spared"
                    row["detail"] = "盘上文件不早于 stamp 的 built_at＝已被后续构建覆盖，未动"
                elif purge:
                    try:
                        target.unlink()
                    except OSError as exc:
                        row["verdict"] = "delete_failed"
                        row["detail"] = f"删除失败（{exc}）"
                    else:
                        row["verdict"] = "purged"
                else:
                    row["verdict"] = "candidate"
                    row["detail"] = "缺省只报告；加 --purge 删除"
        rows.append(row)
    return rows


def _beyond_account(
    claims: dict[str, float], *, provenance_roots: list[str], roots: list[str]
) -> list[dict[str, Any]]:
    """盘点 csrc 产物共同目录里**账外**的文件，并按对照根判出厂嫌疑。

    170606 事故的可见性面：stamp 只记编译目标命名的产物件，同目录下的
    出厂标配（libcust_opapi.so 等）不在任何账里——机器此前对它们只字
    不提，人工兜底「残余＝run 产物」的误判由此而生（rm -rf 整目录断
    标配、run B 三连崩）。本盘点把「账外还有东西」亮出来，并给机器可
    判的 provenance 结论：``provenance_roots`` 是**同构产物目录**的对照
    路径（别的机器/容器/安装面的同名目录），账外件在对照根下同名在位
    ＝出厂标配嫌疑（删前须验出生）；未配或未命中＝来历不明，删前人工
    定谳。机器不删任何账外件——「只报告」纪律的延伸，不是放权。

    盘点边界（诚实照录）：共同目录须落在可编辑树内（``roots``——跨树产物
    没有「旁边的标配」可言，共同根也可能高悬到整盘大扫）；单笔产物的
    共同目录退化为文件本身、不盘点（退父目录会扫出不可界的浅根）；多
    产物跨子目录的共同根（170606 形）才是靶面。
    """
    if not claims:
        return []
    try:
        common = os.path.commonpath(sorted(claims))
    except ValueError:
        return []
    if not any(_is_under(common, tree) for tree in roots):
        return []
    root = Path(common)
    if not root.is_dir():
        return []
    accounted = set(claims)
    present = {str(item) for item in root.rglob("*") if item.is_file()}
    extra = sorted(present - accounted)
    if not extra:
        return []
    provenance: dict[str, dict[str, Any]] = {}
    for path in extra:
        rel = Path(path).relative_to(root)
        hits = [
            str(candidate)
            for candidate in provenance_roots
            if (Path(candidate) / rel).is_file()
        ]
        provenance[path] = (
            {"status": "standard_suspect", "hits": hits}
            if hits
            else {"status": "unknown", "hits": []}
        )
    return [{"dir": common, "beyond_account": extra, "provenance": provenance}]


def retire_run(
    store: Any,
    run_dir: Path | str,
    *,
    purge: bool = False,
    deps: ExecutorDeps | None = None,
    provenance_roots: list[str] | None = None,
) -> dict[str, Any]:
    """退役清理一个 run：按它自己记的账收走树上的改动与包内构建产物。

    入：``store`` 该 run 的控制态（``run_retired`` 事件的落点）、``run_dir``
    run 目录、``purge`` 连构建产物一并删除（缺省只盘点）、``deps`` 执行器依赖
    （缺省按 run 目录新建；测试可注入）、``provenance_roots`` 同构产物目录的
    对照路径列表（账外件的出厂嫌疑判定，见 :func:`_beyond_account`）。
    出：报告（``trees``/``artifacts``/``run_scoped``/``stray``/
    ``beyond_account``/``event_seq``），CLI 据此打印。

    **幂等**：树已净报 ``clean``、产物已不在报 ``gone``，不翻任何账；每次
    执行各落一条 ``run_retired`` 事件（阶段与轮号取控制态的冻结面——退役
    时没有活着的机器，最后一次停下时的位置就是它的位置）。
    """
    run_dir = Path(run_dir)
    deps = deps or ExecutorDeps(run_dir=run_dir)
    accounts, claims, run_scoped, stray = _scan(run_dir, deps)
    trees = [
        _retire_tree(deps, tree, acc) for tree, acc in sorted(accounts.items())
    ]
    artifacts = _retire_artifacts(claims, purge=purge)
    beyond = _beyond_account(
        claims,
        provenance_roots=list(provenance_roots or []),
        roots=pt.editable_trees(deps),
    )
    run = store.get_run() or {}
    round_no = run.get("round_no")
    payload = {
        "purged": bool(purge),
        "trees": [
            {"tree": row["tree"], "action": row["action"]}
            | ({"foreign": row["foreign"]} if row["foreign"] else {})
            for row in trees
        ],
        "artifacts": {
            "purged": [r["path"] for r in artifacts if r["verdict"] == "purged"],
            "candidates": [r["path"] for r in artifacts if r["verdict"] == "candidate"],
            "spared": [r["path"] for r in artifacts if r["verdict"] == "spared"],
            "gone": [r["path"] for r in artifacts if r["verdict"] == "gone"],
            "run_scoped": len(run_scoped),
        },
        "stray": stray,
        "beyond_account": [
            {
                "dir": row["dir"],
                "count": len(row["beyond_account"]),
                "standard_suspect": sorted(
                    path
                    for path, verdict in row["provenance"].items()
                    if verdict["status"] == "standard_suspect"
                ),
                "unknown": sorted(
                    path
                    for path, verdict in row["provenance"].items()
                    if verdict["status"] == "unknown"
                ),
            }
            for row in beyond
        ],
    }
    seq = store.append_event(
        "run_retired",
        payload,
        phase=str(run.get("current_phase") or ""),
        round_no=int(round_no) if isinstance(round_no, int) else None,
    )
    return {
        "purged": bool(purge),
        "trees": trees,
        "artifacts": artifacts,
        "run_scoped": run_scoped,
        "stray": stray,
        "beyond_account": beyond,
        "event_seq": seq,
    }
