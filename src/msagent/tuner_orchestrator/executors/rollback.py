"""回退的执行器（ROLLBACK 阶段）。

一个动作 ``rollback.execute``：把代码与服务恢复到上一次保留的生效态。

回退序列固定为三步，顺序不可调换：

1. **恢复代码**——按生效态记录的提交与补丁指纹还原工作区。
2. **重启服务**——旧进程仍加载着被回退的实现，不重启则后续度量测的仍是旧代码。
3. **校验生效态**——重新采集实际状态与记录值比对，确认回退确实生效。

第三步失败不得继续：此时实际运行的是什么代码已无法确定，再往下的任何度量都不可
采信。故校验不通过时返回失败，由阶段谓词转入阻塞态等待人工处置，而非带病进入
下一轮。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from msagent.tuner_orchestrator.executors.base import (
    ERROR_CONTRACT,
    ERROR_ENVIRONMENT,
    ExecutorDeps,
    failed,
    succeeded,
)
from msagent.tuner_orchestrator.state import observe
from msagent.tuner_orchestrator.state.effective import EffectiveState, compare
from msagent.tuner_orchestrator.tasks.model import RunnerContext, TaskResult

__all__ = ["execute", "register"]


def execute(context: RunnerContext, deps: ExecutorDeps) -> TaskResult:
    """执行回退序列。

    入：``context.task.params`` 支持 ``repo_dir``（代码仓目录）、``target_commit``
    （回退目标提交，缺省时取生效态记录值）、``restart_service``（是否重启服务，
    默认是）、``port``、``probe``（采集实际状态的函数，用于校验，缺省时跳过比对）。
    出：成功时指标记录各步骤结果；任一步骤失败即判失败，类别为环境问题（不重试）。
    """
    params: dict[str, Any] = context.task.params
    steps: dict[str, Any] = {}

    recorded = EffectiveState.read(deps.run_dir)
    target = params.get("target_commit") or (
        (recorded.source or {}).get("commit") if recorded else None
    )
    if not target:
        return failed(
            "既未指定回退目标提交，生效态中也无记录，无法确定回退到哪个版本",
            ERROR_CONTRACT,
        )

    # 第一步：恢复代码
    repo_dir = params.get("repo_dir") or (
        (recorded.source or {}).get("repo") if recorded else None
    )
    if not repo_dir:
        # **不跳过。** 原先这里写一句"跳过（未指定代码仓目录）"就继续往下走，而
        # `repo_dir` 那个 run 级参数全仓没有产出方——于是生产路径上回退从来不恢复
        # 代码，却照样重启服务、照样往下走。这与那个没人传的 `probe` 钩子是同一个
        # 形状：一个可选项制造了"这一步会做"的假象，而它从来没被做过。
        #
        # 不恢复代码的回退不是回退：服务会带着被判为负收益的那版实现重启。
        return failed(
            "无法确定代码仓目录（配置解析的 vllm_ascend_root 与生效态记录的 "
            "source.repo 都没有）——不恢复代码的回退会让服务带着被判负收益的那版"
            "实现重启，故不继续",
            ERROR_ENVIRONMENT,
        )
    restored, detail = _restore_code(deps, str(repo_dir), str(target))
    steps["restore_code"] = detail
    if not restored:
        return failed(f"恢复代码失败：{detail}", ERROR_ENVIRONMENT)

    # 第二步：重启服务——旧进程仍加载着被回退的实现
    if params.get("restart_service", True):
        manager = deps.service_manager()
        manager.stop()
        port = int(params.get("port") or 0)
        serve_command = params.get("serve_command")
        if not serve_command or port <= 0:
            return failed("需要重启服务，但缺少启动命令或端口", ERROR_CONTRACT)
        manager.start(list(serve_command), port=port, env=params.get("env"))
        healthy = manager.wait_healthy(
            port, timeout_sec=float(params.get("health_timeout_sec", 900))
        )
        steps["restart_service"] = "就绪" if healthy else "未就绪"
        if not healthy:
            manager.stop()
            return failed("回退后服务未能就绪", ERROR_ENVIRONMENT)
    else:
        steps["restart_service"] = "跳过"

    # 第三步：校验回退确实生效
    #
    # **默认就去量真机，而不是"调用方没给采集函数就跳过"。** 原先 ``probe`` 是个
    # 可选参数，而生产代码里没人传过它（只有用例传）——于是生产路径上回退完成后
    # 不校验，还在指标里写"跳过"。那个钩子制造了"回退会自我校验"的假象，而回退
    # 失败却表现为成功，后面每一轮都建立在错误的代码态上。
    probe = params.get("probe")
    if recorded is not None:
        observed = (
            probe()
            if callable(probe)
            else observe.observe(
                deps.run_dir,
                repo_dir=params.get("repo_dir") or (recorded.source or {}).get("repo"),
                recorded=recorded,
                bench_lock=(recorded.measurement or {}).get("bench_lock") or {},
            )
        )
        verdict = compare(recorded, observed)
        steps["verify"] = verdict.status
        if not verdict.is_consistent:
            return failed(
                "回退后生效态仍与记录不一致："
                + "；".join(verdict.mismatches or [verdict.detail]),
                ERROR_ENVIRONMENT,
            )
    else:
        # 无账本即无回退目标，前面已拦住；走到这里只可能是显式指定了 target_commit
        steps["verify"] = "跳过（尚无生效态记录可对账）"

    return succeeded(
        metrics={
            "target_commit": target,
            "steps": steps,
            # 门禁的两个输入此前**没有任何产出方**，ROLLBACK 阶段因此走不出去。
            # 由本执行器如实给出：执行到这里即已执行，校验一致才算复验通过。
            "rollback_executed": True,
            "rollback_verified": steps["verify"] == "consistent",
        }
    )


def _restore_code(deps: ExecutorDeps, repo_dir: str, commit: str) -> tuple[bool, str]:
    """把代码仓恢复到指定提交。

    入：``repo_dir`` 代码仓目录、``commit`` 目标提交。
    出：``(是否成功, 说明)``。先丢弃工作区改动再切回目标提交——补丁可能只应用了
    一半，残留改动会使后续构建出的实现既非新版也非旧版。

    **动手之前先确认这是什么目录。** ``git checkout -- .`` 会丢弃该目录下的全部未
    提交改动，而这个路径来自上游的事实；上游算错了的后果不是报错，是别人的工作被
    丢掉。故先经 ``patch.classify_tree`` 判一次：不是 git 工作树就拒绝，而不是让
    git 自己去报一个看不出严重性的错误。
    """
    from msagent.tuner_orchestrator.executors import patch as pt

    kind, root = pt.classify_tree(deps, repo_dir)
    if kind in (pt.TREE_MISSING, pt.TREE_NOT_GIT):
        return False, f"{repo_dir} 不是可回退的 git 工作树（{root}）"

    runner = deps.scripts
    for args in (
        ["git", "-C", repo_dir, "checkout", "--", "."],
        ["git", "-C", repo_dir, "checkout", commit],
    ):
        result = runner.run_command(args, timeout_sec=300)
        if not result.ok:
            return False, (result.stderr or result.stdout or "").strip()[-300:]

    # **恢复成功即清除半应用标记。** 不清的话，本函数的调用方在恢复后用
    # ``observe`` 对账，而标记还在会让 compare 判 ``undecidable``——于是半应用
    # 之后的那次回退**永远过不了自己的校验**，尽管它恰恰是半应用的处置手段。
    # 代码已经恢复到已知提交，"代码态未知"的前提不复存在。
    (Path(deps.run_dir) / observe.PATCH_APPLY_MARKER).unlink(missing_ok=True)
    return True, f"已恢复至 {commit}（工作树根 {root}，半应用标记已清除）"


def register(registry: Any, deps: ExecutorDeps) -> None:
    """入：``registry`` 执行器注册表、``deps`` 共用依赖。出：无（登记本模块的动作）。"""
    registry.register("rollback.execute", lambda ctx: execute(ctx, deps))
