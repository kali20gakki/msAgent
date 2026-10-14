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

from typing import Any

from msagent.tuner_orchestrator.executors.base import (
    ERROR_CONTRACT,
    ERROR_ENVIRONMENT,
    ExecutorDeps,
    failed,
    succeeded,
)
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
    repo_dir = params.get("repo_dir")
    if repo_dir:
        restored, detail = _restore_code(deps, str(repo_dir), str(target))
        steps["restore_code"] = detail
        if not restored:
            return failed(f"恢复代码失败：{detail}", ERROR_ENVIRONMENT)
    else:
        steps["restore_code"] = "跳过（未指定代码仓目录）"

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
    probe = params.get("probe")
    if callable(probe) and recorded is not None:
        verdict = compare(recorded, probe())
        steps["verify"] = verdict.status
        if not verdict.is_consistent:
            return failed(
                "回退后生效态仍与记录不一致："
                + "；".join(verdict.mismatches or [verdict.detail]),
                ERROR_ENVIRONMENT,
            )
    else:
        steps["verify"] = "跳过（未提供实际状态采集）"

    return succeeded(metrics={"target_commit": target, "steps": steps})


def _restore_code(deps: ExecutorDeps, repo_dir: str, commit: str) -> tuple[bool, str]:
    """把代码仓恢复到指定提交。

    入：``repo_dir`` 代码仓目录、``commit`` 目标提交。
    出：``(是否成功, 说明)``。先丢弃工作区改动再切回目标提交——补丁可能只应用了
    一半，残留改动会使后续构建出的实现既非新版也非旧版。
    """
    runner = deps.scripts
    for args in (
        ["git", "-C", repo_dir, "checkout", "--", "."],
        ["git", "-C", repo_dir, "checkout", commit],
    ):
        returncode, stdout, stderr = runner._executor(  # noqa: SLF001 - 非 skill 脚本
            args, cwd=None, env=None, timeout=300
        )
        if returncode != 0:
            return False, (stderr or stdout or "").strip()[-300:]
    return True, f"已恢复至 {commit}"


def register(registry: Any, deps: ExecutorDeps) -> None:
    """入：``registry`` 执行器注册表、``deps`` 共用依赖。出：无（登记本模块的动作）。"""
    registry.register("rollback.execute", lambda ctx: execute(ctx, deps))
