"""回退的执行器（ROLLBACK 阶段）——批次 6：多树恢复 + 复验档位。

一个动作 ``rollback.execute``：把代码与服务恢复到上一次保留的生效态。

回退序列三步，顺序不可调换：

1. **恢复代码**——``editable_trees`` 的每一棵都清回干净（编辑可落在上游 vllm 仓，
   真机 r25：kernel 真身在上游而 vllm-ascend 只是接线层——只回主树会留着负收益
   那轮的实现继续被 import）；账本记的 commit 所在那棵额外防御性切回该提交
   （正常流程 ``op.edit`` 只改工作树不动 HEAD，此步为 no-op，兜的是历史上有人
   commit 过的情形）。清工作树走 ``patch.revert_tree`` 的主树通道——分类护栏、
   声明根核对、"按名单删新建"在那里，自己拼 ``git checkout`` 只会漂移。
2. **重启服务**——旧进程仍加载着被回退的实现，不重启则后续度量测的仍是旧代码。
3. **复验**（``verify_mode``，默认 ``full``）——要回答的问题**不是**"与上次 keep
   时的瞬时指纹一致吗"：服务重启后 PID 必变、二进制的部署指纹也必变，那是
   ``compare`` 为 Reconciler 的"账本 vs 现在"设计的口径，拿来当回退复验会在生产
   路径上永远判不一致。该问的是"**回退到的实现现在真的在跑吗**"：

   * 代码组（两档都做）：每棵树无已跟踪改动；切过提交的树 HEAD 与目标一致。
   * ``full`` 追加生效观测，与 redeploy 的三层验证同一套（方向无关）：服务
     进程为回退后新起、``/proc/<pid>/maps`` 指向本 run 的实现、冒烟后 serve.log
     无 JIT 回退标记。每层结论**三态**：pass / fail / unavailable（① 拍板）——
     "没测到"与"测到没有"是两回事：前者是观测通道不在（/proc 读不到、日志窗口
     划不出、HTTP 通道不可用），后者才是实打实的"在跑的不是回退到的实现"。
     maps 层按**回退形态**分派参与（27B r002 rollback-0029/0030/0031 同形态
     停报、17 裁）：丢弃前的树改动带编译产物（.so/.o 等）→ 三层照旧；全 .py
     或树净（熔断重试时树已回净）→ python 形态，纯 .py 不经 mmap、maps 对它
     True/False 都不构成证据，照跑照记（note 写明不适用非未通过）但不参与
     合成——生效证据＝进程新起＋冒烟。任一**参与**层 fail 即整体判失败
     （确定的未过）；无 fail 而有 unavailable 即整体
     **不可得**——不判失败（重派只会原样再来一遍、还多烧一次服务重启），以
     "已执行未复验"落 ``state/rollback-<轮>.json``，由阶段谓词转阻塞交人工观测。
   * ``minimal`` 只验代码组（观测通道受限或调试时显式降档）。

第三步失败不得继续：此时实际运行的是什么代码已无法确定，再往下的任何度量都不可
采信。故校验不通过时返回失败，由阶段谓词转入阻塞态等待人工处置，而非带病进入
下一轮。

**复验结论落 ``state/rollback-<轮>.json``**：ROLLBACK 门禁（RB-1/RB-2）与 DECIDE
路由的 ``rollback_done`` 此前读的是协调器注入项——而协调器从未注入过（契约测试
的已知缺口清单记着它们），成功回退一样走不出本阶段。现在由本执行器把
``executed``/``verified``/``verify_unavailable`` 如实落盘，冻结输入从文件读取，
``tuner replay`` 因此可离线复算这次路由。

**回退到哪一档如实记**：账本 keep 的是"commit + 工作树改动"时，丢弃工作树改动只能
回到提交基态——那是更早的已知好态（保守方向合法），但不是账本记的那个实现。此时
指标记 ``partial_restore`` 说明而不装作已完整回退；完整恢复 keep 的工作树态需要
keep 时的快照，属"轮间回退"件的范畴。
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from msagent.tuner_orchestrator.executors.base import (
    ERROR_CONTRACT,
    ERROR_ENVIRONMENT,
    ExecutorDeps,
    failed,
    succeeded,
)
from msagent.tuner_orchestrator.executors import patch as pt
from msagent.tuner_orchestrator.executors import redeploy as rd
from msagent.tuner_orchestrator.state import observe
from msagent.tuner_orchestrator.state.effective import EffectiveState, fingerprint_dict
from msagent.tuner_orchestrator.tasks.model import RunnerContext, TaskResult

__all__ = ["execute", "register"]

_VERIFY_MODES = ("full", "minimal")

# 回退形态判定的编译产物后缀口径：已跟踪改动里出现任一即编译形态。与 redeploy
# ``CLASS_PYTHON_LAYER`` 注释（「纯 .py 改动无编译产物，重启即生效」）同一事实
# 的反面；.yaml/.toml 一类配置与 .py 同侧——重启即生效、在 maps 里同样无证据面。
# 11-05 起形态口径单源化在 patch.COMPILED_SUFFIXES（redeploy 的形态分派同读它，
# 两处必须同判据；本模块不得被 redeploy import，故常量住在 patch）
_COMPILED_SUFFIXES = pt.COMPILED_SUFFIXES


def execute(context: RunnerContext, deps: ExecutorDeps) -> TaskResult:
    """执行回退序列。

    入：``context.task.params`` 支持 ``repo_dir``（代码仓目录，单值或列表；缺省取
    ``editable_trees``——主树在前、配了上游 vllm 仓则含上游）、``target_commit``
    （回退目标提交，缺省时取生效态记录值）、``restart_service``（是否重启服务，
    默认是；为否时服务层观测一并跳过——那是"声明本次回退不涉运行时"，不是
    "没测到"）、``serve_command``、``port``、``model_name``（冒烟用）、
    ``health_timeout_sec``（就绪等待上限；规划器按配置与起服实测自校准后下发）、
    ``verify_mode``（``full`` 默认 / ``minimal`` 只验代码组）。
    出：成功时指标记录各步骤结果与 ``rollback_executed``/``rollback_verified``
    （RB-1/RB-2 门禁的输入），并把复验结论落 ``state/rollback-<轮>.json``；
    任一步骤失败即判失败（类别为环境问题，不重试）且失败行**带 steps 层明细**
    ——真机 0057/0058 复验层误报时排障只能靠猜，就是失败行丢了明细的教训（③）。
    """
    params: dict[str, Any] = context.task.params
    mode = str(params.get("verify_mode") or "full")
    if mode not in _VERIFY_MODES:
        return failed(
            f"未知的复验档位 {mode!r}（可选：{'、'.join(_VERIFY_MODES)}）"
            "——改成所列档位之一后重提",
            ERROR_CONTRACT,
        )
    steps: dict[str, Any] = {"verify_mode": mode}

    recorded = EffectiveState.read(deps.run_dir)
    target = params.get("target_commit") or (
        (recorded.source or {}).get("commit") if recorded else None
    )
    # 双缺→HEAD 语义（27B r002 rollback-0026/0027/0028 三连败停泊、17 裁）：
    # 生效态 commit 只在 keep 物化时写（keep.py 第四步），REJECT/ROLLBACK 弧
    # 永不到 keep——任何首轮/未 keep 形态结构性双缺，等一个不存在的
    # target_commit 就是死锁（qwen 现场三连败实证：没有谁能补此参数）。这不
    # 是「猜」：双缺时回退的唯一语义＝丢弃未提交改动、树回 HEAD——与
    # redeploy.py 写进产物里的回退路径文案（「git checkout -- . 后重启服务」）
    # 同一条事实，此前是 rollback 执行器契约没认它。_restore_tree 对
    # target=None 的语义早已完备（恢复＝丢弃工作树改动），本入口此前是全链
    # 唯一把这语义挡死的地方；target_commit:null 如实落档保审计
    if not target:
        target = None
        steps["target_source"] = (
            "双缺（参数无 target_commit、生效态无记录〔keep 未跑〕）——"
            "按丢弃未提交改动语义回退到 HEAD"
        )

    # 第一步：恢复代码——每一棵可能承载编辑的树都要清，含上游 vllm 仓
    trees = _restore_targets(deps, params, recorded)
    if not trees:
        return failed(
            "无法确定代码仓目录（配置解析的 vllm_ascend_root 与生效态记录的 "
            "source.repo 都没有）——不恢复代码的回退会让服务带着被判负收益的那版"
            "实现重启，故不继续",
            ERROR_ENVIRONMENT,
        )
    commit_tree = _commit_tree(deps, params, recorded, trees)
    # 回退形态判定（17 裁、27B r002 rollback-0029/0030/0031 同形态停报定谳）：
    # 判定源＝丢弃前的树改动——恢复动作一做就看不见了；且 rollback 面前没有
    # 候选 source/dsl，redeploy classify 的输入面在这里不存在，要丢弃的树改动
    # 自己就是形态事实。python 形态（全 .py／树净）里 maps 是结构性噪声层，
    # 照跑照记但不参与三态合成（处置见 _verify_effective）
    python_form = not _tree_has_compiled_changes(deps, trees)
    steps["verify_form"] = "python_layer" if python_form else "compiled"
    # 新建文件名单收获（回退矩阵第三格、真机 1.95 round-4 ROLLBACK 0024 三连
    # 熔断）：REJECT 弧 ``_revert_round_edit`` 撤的同一份账——edit.json 的
    # ``untracked_not_in_diff``。收获面是两层的：存盘字段是主面（编辑时未暂
    # 存才写得出来）；agent 先 add 后取 diff 的形状存盘字段收获不到（两轮
    # edit.json 均无此键），由 revert_tree 内嵌的 git 真态动态扫兜底（A 家
    # 族条目连索引摘除）——没有这层时索引新文件会卡在索引里（``checkout
    # -- .`` 从索引落回、untracked 扫描又看不见它），复验判"仍有已跟踪改
    # 动未恢复"×3 → 熔断
    created_by_tree = _run_created_names(deps)
    details: list[str] = []
    for tree in trees:
        restored, detail = _restore_tree(
            deps,
            tree,
            target if tree == commit_tree else None,
            created=created_by_tree.get(str(Path(tree).resolve())),
        )
        details.append(f"{tree}：{detail}")
        if not restored:
            # ③：失败行带 steps——恢复到哪棵树失败、之前各树恢复到什么状态，
            # 都是继续排障要用的层明细
            return failed(f"恢复代码失败：{detail}", ERROR_ENVIRONMENT, metrics={"steps": steps})
    steps["restore_code"] = "；".join(details)
    steps["trees"] = trees
    # 恢复成功即清除半应用标记：代码已回到已知提交/干净树，"代码态未知"的前提
    # 不复存在。不清的话，之后的对账与复验会把这次回退自己判成 undecidable。
    (Path(deps.run_dir) / observe.PATCH_APPLY_MARKER).unlink(missing_ok=True)

    # 第二步：重启服务——旧进程仍加载着被回退的实现
    old_pid: int | None = None
    new_pid: int | None = None
    restarted = params.get("restart_service", True)
    if restarted:
        manager = deps.service_manager()
        old_pid = manager.read_pid()
        manager.stop()
        port = int(params.get("port") or 0)
        serve_command = params.get("serve_command")
        if not serve_command or port <= 0:
            return failed(
                "需要重启服务，但缺少启动命令或端口"
                "——派发参数里带上 serve_command 与 port 后重提",
                ERROR_CONTRACT,
                metrics={"steps": steps},
            )
        health_timeout = float(params.get("health_timeout_sec", 900))
        steps["health_timeout_sec"] = health_timeout
        started = time.monotonic()
        handle = manager.start(list(serve_command), port=port, env=params.get("env"))
        new_pid = handle.pid
        healthy = manager.wait_healthy(port, timeout_sec=health_timeout)
        health_wait = time.monotonic() - started
        steps["health_wait_sec"] = round(health_wait, 1)
        steps["restart_service"] = (
            f"就绪（{health_wait:.0f}s）" if healthy else f"未就绪（窗口 {health_timeout:.0f}s）"
        )
        if not healthy:
            manager.stop()
            # ③：就绪窗口与实际等待时长都进失败行——大模型冷加载可远超缺省
            # 900s（真机 27B 实测 931s），先要看的就是"窗口给够了吗"
            return failed(
                f"回退后服务未能就绪（窗口 {health_timeout:.0f}s，已等待 {health_wait:.0f}s）",
                ERROR_ENVIRONMENT,
                metrics={"steps": steps},
            )
    else:
        steps["restart_service"] = "跳过"

    # 第三步：复验。代码组两档都做；full 追加生效观测（服务层证据只在重启过时
    # 才有——restart_service=False 是显式声明"本次回退不涉运行时"）
    code_ok, code_note = _verify_code(deps, trees, commit_tree, target)
    verify: dict[str, Any] = {"code_ok": code_ok, "code_note": code_note}
    if mode == "full" and restarted:
        effective_status, effective = _verify_effective(
            deps,
            params,
            trees=trees,
            old_pid=old_pid,
            new_pid=new_pid,
            python_form=python_form,
        )
        verify["effective"] = effective
        verify["effective_status"] = effective_status
    elif mode == "full":
        verify["effective"] = "跳过（未重启服务——声明本次回退不涉运行时）"
        effective_status = "pass"
    else:
        verify["effective"] = "跳过（minimal 档只验代码组）"
        effective_status = "pass"
    steps["verify"] = verify
    if not code_ok:
        return failed(
            f"回退后代码组复核未过：{code_note}",
            ERROR_ENVIRONMENT,
            metrics={"steps": steps},
        )
    if effective_status == "fail":
        return failed(
            "回退后生效观测未过：实际在跑的不是回退到的实现",
            ERROR_ENVIRONMENT,
            metrics={"steps": steps},
        )
    verified = code_ok and effective_status == "pass"

    partial_note = _partial_restore_note(recorded)
    if partial_note:
        steps["partial_restore"] = partial_note

    unavailable_note = ""
    if effective_status == "unavailable":
        # ① 拍板：观测不可得 ≠ 确定未过。回退序列本身已执行完（代码已恢复、
        # 服务已重启），复验的某一层是"没测到"——重派本任务只会原样再来一遍、
        # 还多烧一次服务重启。以"已执行未复验"收口，交人工观测后处置
        layers = effective if isinstance(effective, dict) else {}
        statuses = layers.get("layer_status") or {}
        layer_notes = layers.get("layer_notes") or {}
        # python 形态的 maps 不参与合成，「没测到」同样不进不可得明细——它不是
        # 这条复验链的证据层
        exempt = {"maps"} if python_form else set()
        unavailable_note = (
            "；".join(
                f"{name}：{layer_notes.get(name, '')}"
                for name, st in statuses.items()
                if st == "unavailable" and name not in exempt
            )
            or "生效观测通道不可用"
        )

    # 复验结论落盘：RB-1/RB-2 与 rollback_done 的产出方（此前是协调器注入项
    # 而协调器从未注入——契约测试已知缺口清单记着它们，成功回退也走不出本阶段）
    state_written = _write_state(
        deps,
        context,
        target=target,
        verified=verified,
        unavailable=bool(unavailable_note),
        unavailable_note=unavailable_note,
        steps=steps,
    )
    if not state_written:
        steps["state_write"] = "落盘失败——复验门输入缺失，机器会重派本任务"

    return succeeded(
        metrics={
            "target_commit": target,
            "steps": steps,
            # 门禁的两个输入：执行到这里即已执行，复验通过才算复验通过。
            # unavailable 时 verified=False——谓词据此转阻塞（不判失败：那会
            # 按确定性失败烧三次重派，每次都白白重启一回服务）
            "rollback_executed": True,
            "rollback_verified": verified,
            "verify_unavailable": bool(unavailable_note),
            **({"verify_unavailable_note": unavailable_note} if unavailable_note else {}),
        }
    )


def _write_state(
    deps: ExecutorDeps,
    context: RunnerContext,
    *,
    target: str | None,
    verified: bool,
    unavailable: bool,
    unavailable_note: str,
    steps: dict[str, Any],
) -> bool:
    """把复验结论写进 ``state/rollback-<轮>.json``。

    入：``deps``、``context``（取轮号）、``target`` 回退目标提交（双缺走 HEAD
    语义时为 None、如实落 null 保审计）、``verified`` 复验是否通过、
    ``unavailable``/``unavailable_note`` 观测不可得与否及其层明细、``steps``
    各步骤结果。出：是否落盘成功（失败不挡主流程——代价是复验门输入缺失、
    机器重派本任务，见调用处 steps 注记）。
    """
    from msagent.tuner_orchestrator.state.artifacts import atomic_write_json

    round_no = int(context.task.round_no or 0)
    if round_no <= 0:
        return False
    payload = {
        "round": round_no,
        "executed": True,
        "verified": verified,
        "verify_unavailable": unavailable,
        "unavailable_note": unavailable_note,
        "target_commit": target,
        "steps": steps,
    }
    try:
        atomic_write_json(
            Path(deps.run_dir) / "state" / f"rollback-{round_no}.json", payload
        )
    except OSError:
        return False
    return True


def _restore_targets(
    deps: ExecutorDeps, params: dict[str, Any], recorded: EffectiveState | None
) -> list[str]:
    """出：要恢复的树列表（主树在前）。

    显式 ``repo_dir``（单值或列表）优先；缺省取 ``editable_trees``；账本记的仓
    不在列表里时追加——它是"keep 态在哪棵树"的记录，必须被恢复。
    """
    raw = params.get("repo_dir")
    if isinstance(raw, (list, tuple)):
        trees = [str(x) for x in raw if x]
    elif raw:
        trees = [str(raw)]
    else:
        trees = pt.editable_trees(deps)
    ledger = str(((recorded.source or {}) if recorded else {}).get("repo") or "")
    if ledger:
        seen = {str(Path(t).resolve()) for t in trees}
        if str(Path(ledger).resolve()) not in seen:
            trees = [*trees, ledger]
    return trees


def _commit_tree(
    deps: ExecutorDeps,
    params: dict[str, Any],
    recorded: EffectiveState | None,
    trees: list[str],
) -> str:
    """出：防御性切提交的那棵树（账本记的仓；无账本时取列表首位）。"""
    ledger = str(((recorded.source or {}) if recorded else {}).get("repo") or "")
    if ledger and ledger in trees:
        return ledger
    raw = params.get("repo_dir")
    if isinstance(raw, str) and raw:
        return raw
    return trees[0]


def _tree_has_compiled_changes(deps: ExecutorDeps, trees: list[str]) -> bool:
    """出：任一树的**已跟踪**改动里是否有编译产物类文件（后缀口径见常量）。

    回退形态的判定源＝丢弃前的树 diff：rollback 面前没有候选 source/dsl，
    redeploy ``classify`` 的输入面在这里不存在，回退动作要丢弃的树改动自己
    就是形态事实（恢复一做就看不见了，故在恢复循环之前扫）。带编译产物 →
    maps 参与三态合成；全 .py 或零改动（含树净重派形态——熔断重试时树已
    回净）→ python 形态。非 git 树读不到改动、按无编译产物计：那样的树
    过不了恢复步骤，到不了复验，判定结果无从影响结局。
    """
    for tree in trees:
        for name in pt.tree_status(deps, tree).modified:
            if Path(name).suffix.lower() in _COMPILED_SUFFIXES:
                return True
    return False


def _run_created_names(deps: ExecutorDeps) -> dict[str, list[str]]:
    """出：各工作树的新建文件名单（树根→名单），全 run 各轮聚合。

    源＝``round-*/tuning/*/rounds/*/edit.json`` 的 ``tree`` 与
    ``untracked_not_in_diff`` 两键——``op.edit`` 落盘的账（主树不动索引是
    patch 模块的纪律，新建文件只在那里被记账；REJECT 弧聚合 1..edit_round
    各轮的同一份账再撤）。ROLLBACK 面前没有 edit_round 概念，全 run 所有轮
    一并聚合去重：早前轮建的新文件只拿最后一轮名单会漏（REJECT 侧同一条
    学费）。坏档跳过不炸：名单缺了的树按无名单处置，复验门兜底。
    """
    out: dict[str, list[str]] = {}
    for edit_path in sorted(
        Path(deps.run_dir).glob("round-*/tuning/*/rounds/*/edit.json")
    ):
        try:
            data = json.loads(edit_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        tree = str(data.get("tree") or "")
        if not tree:
            continue
        key = str(Path(tree).resolve())
        bucket = out.setdefault(key, [])
        for name in data.get("untracked_not_in_diff") or []:
            text = str(name)
            if text and text not in bucket:
                bucket.append(text)
    return out


def _restore_tree(
    deps: ExecutorDeps, tree: str, target: str | None, *, created: list[str] | None = None
) -> tuple[bool, str]:
    """清一棵工作树，必要时防御性切回目标提交。

    入：``deps``、``tree`` 工作树、``target`` 目标提交（仅账本树携带，其余树为
    None——它们的恢复就是丢弃工作树改动，HEAD 本就不曾动过）、``created`` 本
    run 记过账的新建文件名单（收获自各轮 edit.json，见 :func:`_run_created_names`
    ——REJECT 弧 ``_revert_round_edit`` 撤的同一份账）。出：``(是否成功,
    说明)``。``git checkout -- .`` 会丢弃该目录下全部未提交改动，而路径来自上游
    的事实；``revert_tree`` 的主树通道（分类护栏 + 声明根核对 + 未跟踪残留如实报
    ＋按名单的索引感知删除）已经挡住"作用在了另一份东西上"，这里不另拼一套。
    """
    ok, detail = pt.revert_tree(
        deps, tree, scope=pt.SCOPE_DECLARED_MAIN, declared_root=tree, created=created
    )
    if not ok:
        return False, detail
    if target:
        head = _rev_parse(deps, tree)
        if head and head != target:
            result = deps.scripts.run_command(
                ["git", "-C", tree, "checkout", target], timeout_sec=300
            )
            if not result.ok:
                return False, (result.stderr or result.stdout or "").strip()[-300:]
            detail += f"；已从 {head[:12]} 切回 {target[:12]}"
    return True, detail


def _verify_code(
    deps: ExecutorDeps, trees: list[str], commit_tree: str, target: str | None
) -> tuple[bool, str]:
    """复验代码组：每棵树无已跟踪改动；切过提交的树 HEAD 与目标一致。

    已跟踪口径与基线验树一致（未跟踪新文件不算改动）：回退丢弃的就是已跟踪改动，
    未跟踪残留是"别人的东西不宽扫"，如实报出但不当作没恢复。
    """
    notes: list[str] = []
    for tree in trees:
        status = pt.tree_status(deps, tree)
        if not status.is_git:
            return False, f"{tree} 复验时已不是 git 工作树（{status.detail}）"
        if status.modified:
            return False, (
                f"{tree} 仍有已跟踪改动未恢复：{', '.join(status.modified[:5])}"
            )
        if status.untracked:
            notes.append(f"{tree} 有 {len(status.untracked)} 个未跟踪文件未清")
    if commit_tree and target:
        head = _rev_parse(deps, commit_tree)
        if not head:
            return False, f"{commit_tree} 量不到 HEAD，无从确认回到的提交"
        if head != target:
            return False, f"{commit_tree} HEAD 为 {head}，与回退目标 {target} 不一致"
    return True, "；".join(notes) if notes else "各树无已跟踪改动"


def _verify_effective(
    deps: ExecutorDeps,
    params: dict[str, Any],
    *,
    trees: list[str],
    old_pid: int | None,
    new_pid: int | None,
    python_form: bool,
) -> tuple[str, dict[str, Any]]:
    """full 档的生效观测（redeploy 三层同款、方向无关）：新起进程 / maps / 冒烟。

    入：``deps``、``params``（冒烟用）、``trees`` 恢复的树、``old_pid``/
    ``new_pid`` 重启前后进程号、``python_form`` 回退形态（丢弃前的树改动无
    编译产物类文件——判定在 execute 里、恢复动作之前做，丢弃后即不可复现）。
    出：``(整体结论, 各层结果)``。整体结论**三态**（① 拍板）：任一**参与**层
    ``fail`` 即 ``"fail"``（确定的未过——在跑的不是回退到的实现）；无 fail
    而有 ``unavailable`` 即 ``"unavailable"``（观测通道不在，重派只会原样再来
    一遍）；否则 ``"pass"``。参与层集按形态分派（17 裁、27B r002
    rollback-0029/0030/0031 同形态停报定谳——与 redeploy 口一同一条根：maps
    对 python 形态 True/False 都不构成证据＝结构性噪声层）：python 形态剥离
    maps，生效证据＝进程新起（重启加载 HEAD 版 .py）＋冒烟，maps 照跑照记
    ——三态与布尔如实落档、note 写明「不适用非未通过」，读档的人不必猜
    maps=False 是「测到没有」还是「结构性测不到」；编译形态三层照旧。各层
    结果带 ``layer_status``/``layer_notes``（层名→三态/
    说明）与既有布尔键（``new_process``/``maps``/``no_jit_fallback``——pass 的
    折叠，redeploy 布尔口径可对照读）。

    三层判据：新起进程（新 pid 缺→unavailable、与旧同→fail）；maps 走
    ``rd.maps_layer``（/proc 读不到或无期望片段→unavailable、读到了而期望路径
    不在场→fail）；冒烟走 ``rd._smoke_parts``（发不出/无响应/窗口划不出→
    unavailable，发出了而非 200 或窗口里有 JIT 回退标记→fail）。判据取自结构化
    字段而非解析 note 文本——后者会随文案漂移。
    """
    statuses: dict[str, str] = {}
    notes: dict[str, str] = {}
    # 第一层：新起进程
    if not new_pid:
        statuses["new_process"] = "unavailable"
        notes["new_process"] = "重启后拿不到新进程号——进程面无从验证"
    elif new_pid == old_pid:
        statuses["new_process"] = "fail"
        notes["new_process"] = f"进程号未变（{new_pid}）——跑着的还是重启前那个进程"
    else:
        statuses["new_process"] = "pass"
        notes["new_process"] = f"新进程号 {new_pid}（旧 {old_pid}）"
    # 第二层：maps 指向本 run 的实现（期望 = 恢复的树 + 部署包目录）
    expected = [str(t) for t in trees]
    pkg_dir = rd._vllm_ascend_pkg_dir(deps, _read_resolved(deps))  # noqa: SLF001 - 与 test_redeploy 同款引用
    if pkg_dir:
        expected.append(pkg_dir)
    pid = new_pid or old_pid or 0
    statuses["maps"], notes["maps"] = rd.maps_layer(pid, expected)
    if python_form:
        # 照跑照记之后的「不适用」标注（照抄口一 note 文案形态）：实测三态留在
        # layer_status、布尔照落，note 写明该层对本形态不适用非未通过
        notes["maps"] = (
            "python 层改动不经 mmap，该层对本形态不适用非未通过——生效证据＝"
            "进程新起（重启加载 HEAD 版 .py）＋冒烟；maps 实测照记："
            + notes["maps"]
        )
    # 第三层：冒烟后 serve.log 无 JIT 回退标记
    manager = deps.service_manager()
    parts = rd._smoke_parts(
        deps,
        port=int(params.get("port") or 0),
        model_name=str(params.get("model_name") or ""),
        log_path=manager.log_path,
    )
    if parts["jit_markers"]:
        statuses["smoke"] = "fail"
        notes["smoke"] = parts["note"]
    elif not parts["request_issued"] or parts["status_code"] in (None, 0):
        # status 0＝传输层没拿到响应（连不上/无应答），与"没发出"同属观测通道
        # 不在；拿到了真实状态码而非 200 才是"测到没有"
        statuses["smoke"] = "unavailable"
        notes["smoke"] = parts["note"] or "冒烟请求未能发出"
    elif parts["status_code"] != 200:
        statuses["smoke"] = "fail"
        notes["smoke"] = parts["note"]
    elif parts["log_window"] is None:
        statuses["smoke"] = "unavailable"
        notes["smoke"] = parts["note"] or "日志窗口划不出，JIT 面没核到"
    else:
        statuses["smoke"] = "pass"
        notes["smoke"] = parts["note"]

    # 三态合成按形态分派参与层集：python 形态剥离 maps（fail 判定只看
    # new_process＋smoke），编译形态照旧任一层 fail 即 fail。合取框架本身
    # 不变——变的只是参与集，与 redeploy 口一「按形态换证据面不是少验」
    # 同一条纪律：分派不是放水，编译形态的 maps fail 照样整体判失败
    participating = (
        ("new_process", "smoke") if python_form else ("new_process", "maps", "smoke")
    )
    verdicts = [statuses[name] for name in participating]
    if "fail" in verdicts:
        status = "fail"
    elif "unavailable" in verdicts:
        status = "unavailable"
    else:
        status = "pass"
    layers: dict[str, Any] = {
        "new_process": statuses["new_process"] == "pass",
        "maps": statuses["maps"] == "pass",
        "no_jit_fallback": statuses["smoke"] == "pass",
        "maps_note": notes["maps"],
        "smoke_note": notes["smoke"],
        "layer_status": statuses,
        "layer_notes": notes,
    }
    return status, layers


def _partial_restore_note(recorded: EffectiveState | None) -> str:
    """出：账本 keep 态带工作树改动时的"部分回退"说明；完整回退返回空串。"""
    if recorded is None:
        return ""
    ledger_diff = str((recorded.source or {}).get("diff_sha256") or "")
    if not ledger_diff or ledger_diff == fingerprint_dict({"diff": ""}):
        return ""
    return (
        "账本 keep 的是带工作树改动的态（diff_sha256 非干净树指纹），本序列已回到"
        "提交基态——保守方向合法但非账本记的那个实现；完整恢复需 keep 时的快照"
        "（轮间回退件的范畴），下一轮度量请按基线口径理解读数"
    )


def _read_resolved(deps: ExecutorDeps) -> dict[str, Any]:
    """出：``baseline/resolved.json`` 内容；不可读时为空字典。"""
    path = Path(deps.run_dir) / "baseline" / "resolved.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _rev_parse(deps: ExecutorDeps, tree: str) -> str:
    """出：该树当前 HEAD；量不到为空串。"""
    result = deps.scripts.run_command(
        ["git", "-C", tree, "rev-parse", "HEAD"], timeout_sec=60
    )
    if result.ok:
        return (result.stdout or "").strip()
    return ""


def register(registry: Any, deps: ExecutorDeps) -> None:
    """入：``registry`` 执行器注册表、``deps`` 共用依赖。出：无（登记本模块的动作）。"""
    registry.register("rollback.execute", lambda ctx: execute(ctx, deps))
