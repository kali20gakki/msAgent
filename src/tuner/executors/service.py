"""推理服务启停的执行器（多目标部署与停服）。

两个动作：

- ``service.start`` 只处理 ``resolved["deployment"]`` 在场的多目标形态：
  ``ServiceManager.start_resolved`` 使用共享生命周期。**单机 ``serve_command``
  形态不再在这里起服**——BASELINE 的原始服务由 ``baseline.aisbench_perf`` 一次
  派单「起服 + 评测」（AISBench ``deploy_and_eval``，见
  :mod:`tuner.executors.aisbench_baseline`）；BASELINE 规划器也不再派本动作。
  旧任务账若仍有单机 ``service.start`` 行，明确拒收并指向 AISBench 起服。
- ``service.stop`` 终止服务（多目标走 registry；AISBench 起的由原任务释放；
  旧单机按 PID 文件）。

服务启停属不可自动回收的副作用，故这两个动作只能由协调器派发，不接受提案。
"""

from __future__ import annotations

from typing import Any

from tuner.executors.base import (
    ERROR_CONTRACT,
    ERROR_ENVIRONMENT,
    ExecutorDeps,
    failed,
    succeeded,
)
from tuner.tasks.model import RunnerContext, TaskResult

__all__ = ["register", "start", "stop"]

DEFAULT_HEALTH_TIMEOUT_SEC = 900.0


def start(context: RunnerContext, deps: ExecutorDeps) -> TaskResult:
    """启动多目标推理服务并等待就绪。

    入：``context.task.params`` 支持 ``resolved``（已解析配置，缺省时从
    ``baseline/resolved.json`` 读取）、``health_timeout_sec``、``reuse_running``。
    出：成功时指标含 session_id 与端口。
    """
    params: dict[str, Any] = context.task.params
    manager = deps.service_manager()

    resolved = params.get("resolved") or _load_resolved(deps)
    if not isinstance(resolved, dict):
        return failed(
            "缺少已解析配置，无法构造启动命令"
            "——先跑 op.baseline 生成 baseline/resolved.json，再重提本任务",
            ERROR_CONTRACT,
        )
    if resolved.get("deployment") is None and not resolved.get("serve_command"):
        return failed("已解析配置缺 serve_command——请在 e2e 配置中补齐启动命令后重跑基线", ERROR_CONTRACT)

    if resolved.get("deployment") is None:
        return failed(
            "单机 serve_command 形态的起服已并入 baseline.aisbench_perf（AISBench "
            "deploy_and_eval 派单），service.start 不再承担——该任务行不应出现在新 run；"
            "旧 run resume 遇到此行请按 BASELINE 规划器重派 perf",
            ERROR_CONTRACT,
        )
    from domain_agents.common.model_service import PlanError
    try:
        result = manager.start_resolved(
            resolved, reuse_running=params.get("reuse_running", True),
            health_timeout_sec=params.get("health_timeout_sec", DEFAULT_HEALTH_TIMEOUT_SEC),
            cwd=params.get("cwd"),
        )
    except (PlanError, OSError, ValueError) as exc:
        return failed(f"模型服务启动失败：{exc}", ERROR_ENVIRONMENT)
    return succeeded(metrics=result,
        evidence=[{"path": "baseline/deployment/service.json", "fields": ["deployment", "receipts", "state"]}])


def stop(context: RunnerContext, deps: ExecutorDeps) -> TaskResult:
    """终止推理服务。

    入：``context.task.params`` 支持 ``timeout_sec``（等待优雅退出的时长，超时后
    强制终止）。
    出：成功结果，指标记录本次是否确实执行了终止（服务本就未运行时为 False）。
    终止按进程组进行，不按命令行模式匹配查找进程。
    """
    params: dict[str, Any] = context.task.params
    manager = deps.service_manager()
    from tuner.resources.service import ServiceManager

    aisbench_owned = isinstance(manager, ServiceManager) and manager.deployed_service() is not None
    try:
        acted = manager.stop(timeout_sec=float(params.get("timeout_sec", 30.0)))
    except (OSError, ValueError) as exc:
        return failed(f"服务未全部确认停止：{exc}", ERROR_ENVIRONMENT)
    if not aisbench_owned and manager.is_running():
        return failed("服务在强制终止后仍存活", ERROR_ENVIRONMENT)
    return succeeded(metrics={"stopped": acted})


def _load_resolved(deps: ExecutorDeps) -> dict[str, Any] | None:
    """入：``deps`` 共用依赖。出：``baseline/resolved.json`` 的内容；不可读时为 None。"""
    import json

    path = deps.run_dir / "baseline" / "resolved.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def register(registry: Any, deps: ExecutorDeps) -> None:
    """入：``registry`` 执行器注册表、``deps`` 共用依赖。出：无（登记本模块的动作）。"""
    registry.register("service.start", lambda ctx: start(ctx, deps))
    registry.register("service.stop", lambda ctx: stop(ctx, deps))
