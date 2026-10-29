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
     无 JIT 回退标记。**"没测到"与"测到没有"同样挡住**。
   * ``minimal`` 只验代码组（观测通道受限或调试时显式降档）。

第三步失败不得继续：此时实际运行的是什么代码已无法确定，再往下的任何度量都不可
采信。故校验不通过时返回失败，由阶段谓词转入阻塞态等待人工处置，而非带病进入
下一轮。

**回退到哪一档如实记**：账本 keep 的是"commit + 工作树改动"时，丢弃工作树改动只能
回到提交基态——那是更早的已知好态（保守方向合法），但不是账本记的那个实现。此时
指标记 ``partial_restore`` 说明而不装作已完整回退；完整恢复 keep 的工作树态需要
keep 时的快照，属"轮间回退"件的范畴。
"""

from __future__ import annotations

import json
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


def execute(context: RunnerContext, deps: ExecutorDeps) -> TaskResult:
    """执行回退序列。

    入：``context.task.params`` 支持 ``repo_dir``（代码仓目录，单值或列表；缺省取
    ``editable_trees``——主树在前、配了上游 vllm 仓则含上游）、``target_commit``
    （回退目标提交，缺省时取生效态记录值）、``restart_service``（是否重启服务，
    默认是；为否时服务层观测一并跳过——那是"声明本次回退不涉运行时"，不是
    "没测到"）、``serve_command``、``port``、``model_name``（冒烟用）、
    ``verify_mode``（``full`` 默认 / ``minimal`` 只验代码组）。
    出：成功时指标记录各步骤结果与 ``rollback_executed``/``rollback_verified``
    （RB-1/RB-2 门禁的输入）；任一步骤失败即判失败，类别为环境问题（不重试）。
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
    if not target:
        return failed(
            "既未指定回退目标提交，生效态中也无记录，无法确定回退到哪个版本"
            "——派发参数里带上 target_commit 后重提",
            ERROR_CONTRACT,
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
    details: list[str] = []
    for tree in trees:
        restored, detail = _restore_tree(
            deps, tree, target if tree == commit_tree else None
        )
        details.append(f"{tree}：{detail}")
        if not restored:
            return failed(f"恢复代码失败：{detail}", ERROR_ENVIRONMENT)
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
            )
        handle = manager.start(list(serve_command), port=port, env=params.get("env"))
        new_pid = handle.pid
        healthy = manager.wait_healthy(
            port, timeout_sec=float(params.get("health_timeout_sec", 900))
        )
        steps["restart_service"] = "就绪" if healthy else "未就绪"
        if not healthy:
            manager.stop()
            return failed("回退后服务未能就绪", ERROR_ENVIRONMENT)
    else:
        steps["restart_service"] = "跳过"

    # 第三步：复验。代码组两档都做；full 追加生效观测（服务层证据只在重启过时
    # 才有——restart_service=False 是显式声明"本次回退不涉运行时"）
    code_ok, code_note = _verify_code(deps, trees, commit_tree, target)
    verify: dict[str, Any] = {"code_ok": code_ok, "code_note": code_note}
    if mode == "full" and restarted:
        effective_ok, effective = _verify_effective(
            deps,
            params,
            trees=trees,
            old_pid=old_pid,
            new_pid=new_pid,
        )
        verify["effective"] = effective
    elif mode == "full":
        verify["effective"] = "跳过（未重启服务——声明本次回退不涉运行时）"
        effective_ok = True
    else:
        verify["effective"] = "跳过（minimal 档只验代码组）"
        effective_ok = True
    steps["verify"] = verify
    if not code_ok:
        return failed(f"回退后代码组复核未过：{code_note}", ERROR_ENVIRONMENT)
    if not effective_ok:
        return failed("回退后生效观测未过：实际在跑的不是回退到的实现", ERROR_ENVIRONMENT)

    partial_note = _partial_restore_note(recorded)
    if partial_note:
        steps["partial_restore"] = partial_note

    return succeeded(
        metrics={
            "target_commit": target,
            "steps": steps,
            # 门禁的两个输入此前**没有任何产出方**，ROLLBACK 阶段因此走不出去。
            # 由本执行器如实给出：执行到这里即已执行，复验通过才算复验通过。
            "rollback_executed": True,
            "rollback_verified": code_ok and effective_ok,
        }
    )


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


def _restore_tree(
    deps: ExecutorDeps, tree: str, target: str | None
) -> tuple[bool, str]:
    """清一棵工作树，必要时防御性切回目标提交。

    入：``deps``、``tree`` 工作树、``target`` 目标提交（仅账本树携带，其余树为
    None——它们的恢复就是丢弃工作树改动，HEAD 本就不曾动过）。出：``(是否成功,
    说明)``。``git checkout -- .`` 会丢弃该目录下全部未提交改动，而路径来自上游
    的事实；``revert_tree`` 的主树通道（分类护栏 + 声明根核对 + 未跟踪残留如实报）
    已经挡住"作用在了另一份东西上"，这里不另拼一套。
    """
    ok, detail = pt.revert_tree(
        deps, tree, scope=pt.SCOPE_DECLARED_MAIN, declared_root=tree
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
) -> tuple[bool, dict[str, Any]]:
    """full 档的生效观测（redeploy 三层同款、方向无关）：新起进程 / maps / 冒烟。

    出：``(是否通过, 各层结果)``。任一层"没测到"（/proc 读不到、日志窗口划不出、
    HTTP 通道不可用）都算不通过——与 redeploy 的"三层是 AND"同一条纪律。
    """
    layers: dict[str, Any] = {}
    pid = new_pid or old_pid or 0
    layers["new_process"] = bool(new_pid) and new_pid != old_pid
    expected = [str(t) for t in trees]
    pkg_dir = rd._vllm_ascend_pkg_dir(deps, _read_resolved(deps))  # noqa: SLF001 - 与 test_redeploy 同款引用
    if pkg_dir:
        expected.append(pkg_dir)
    layers["maps"], maps_note = rd._maps_contains(pid, expected)  # noqa: SLF001 - 同上
    layers["maps_note"] = maps_note
    manager = deps.service_manager()
    no_jit, _model, smoke_note = rd.smoke_check(
        deps,
        port=int(params.get("port") or 0),
        model_name=str(params.get("model_name") or ""),
        log_path=manager.log_path,
    )
    layers["no_jit_fallback"] = no_jit
    layers["smoke_note"] = smoke_note
    ok = bool(layers["new_process"]) and bool(layers["maps"]) and bool(no_jit)
    return ok, layers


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
