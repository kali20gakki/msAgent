"""推理服务启停的执行器（BASELINE 与回灌后重启）。

两个动作：

- ``service.start`` 按 ``baseline/resolved.json`` 中的启动命令拉起服务，等待健康检查
  通过后登记生效态的服务字段。
- ``service.stop`` 终止服务进程组。

服务启动属不可自动回收的副作用，故这两个动作只能由协调器派发，不接受提案。启动
前若已有存活服务，按参数决定复用还是先停后起——重复拉起会造成端口冲突与显存
不足，而非简单失败。
"""

from __future__ import annotations

from typing import Any

from tuner.executors.base import (
    ERROR_CONTRACT,
    ERROR_ENVIRONMENT,
    ERROR_TIMEOUT,
    ExecutorDeps,
    failed,
    succeeded,
)
from tuner.tasks.model import RunnerContext, TaskResult

__all__ = ["register", "start", "stop", "ensure_start_request"]

DEFAULT_HEALTH_TIMEOUT_SEC = 900.0


def start(context: RunnerContext, deps: ExecutorDeps) -> TaskResult:
    """启动推理服务并等待就绪。

    入：``context.task.params`` 支持 ``resolved``（已解析配置，缺省时从
    ``baseline/resolved.json`` 读取）、``health_timeout_sec``（等待就绪上限，模型加载
    通常需数分钟）、``reuse_running``（已有服务存活时是否直接复用，默认复用）。
    出：成功时指标含进程号、进程组号与端口，供生效态登记与后续对账使用；
    健康检查超时判失败且类别为超时（可重试，换卡或重试一次常可恢复）。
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

    if resolved.get("deployment") is not None:
        from domain_agents.common.model_service import PlanError
        try:
            if not params.get("reuse_running", True):
                manager.stop()
            result = manager.start_deployment(resolved["deployment"],
                timeout_sec=params.get("health_timeout_sec"))
        except (PlanError, OSError, ValueError) as exc:
            return failed(f"多目标部署失败（恢复状态见 baseline/deployment/service.json）：{exc}", ERROR_ENVIRONMENT)
        return succeeded(metrics={"deployment": True, "session_id": result["session_id"],
                                  "port": result["deployment"]["endpoint"]["port"], "state": result["state"]},
            evidence=[{"path": "baseline/deployment/service.json", "fields": ["deployment", "receipts", "state"]}])

    command = resolved.get("serve_command")
    if not isinstance(command, list) or not command:
        return failed(
            "已解析配置中的 serve_command 缺失或格式非法"
            "——在 e2e 配置里写明 serve_command（命令词数组）后重跑",
            ERROR_CONTRACT,
        )
    port = int(params.get("port") or resolved.get("port") or 0)
    if port <= 0:
        return failed(
            "已解析配置中的端口非法——在 e2e 配置里写明合法端口号后重跑",
            ERROR_CONTRACT,
        )

    if manager.is_running() and params.get("reuse_running", True):
        pid = manager.read_pid()
        return succeeded(metrics={"pid": pid, "port": port, "reused": True})
    if manager.is_running():
        manager.stop()

    handle = manager.start(
        command,
        port=port,
        env=resolved.get("env") if isinstance(resolved.get("env"), dict) else None,
        cwd=params.get("cwd"),
    )
    timeout = float(params.get("health_timeout_sec", DEFAULT_HEALTH_TIMEOUT_SEC))
    if not manager.wait_healthy(port, timeout_sec=timeout):
        # 未就绪的服务必须停掉：否则它继续占着卡与端口，下次启动必然失败
        manager.stop()
        return failed(f"服务在 {timeout:.0f}s 内未就绪，已终止", ERROR_TIMEOUT)

    return succeeded(
        metrics={
            "pid": handle.pid,
            "pgid": handle.pgid,
            "port": port,
            "reused": False,
        },
        evidence=[{"path": "baseline/serve.log", "fields": ["command"]}],
    )


def stop(context: RunnerContext, deps: ExecutorDeps) -> TaskResult:
    """终止推理服务。

    入：``context.task.params`` 支持 ``timeout_sec``（等待优雅退出的时长，超时后
    强制终止）。
    出：成功结果，指标记录本次是否确实执行了终止（服务本就未运行时为 False）。
    终止按进程组进行，不按命令行模式匹配查找进程。
    """
    params: dict[str, Any] = context.task.params
    manager = deps.service_manager()
    try:
        acted = manager.stop(timeout_sec=float(params.get("timeout_sec", 30.0)))
    except (OSError, ValueError) as exc:
        return failed(f"服务未全部确认停止：{exc}", ERROR_ENVIRONMENT)
    if manager.is_running():
        return failed("服务在强制终止后仍存活", ERROR_ENVIRONMENT)
    return succeeded(metrics={"stopped": acted})


def ensure_start_request(
    resolved: dict[str, Any] | None,
    *,
    health_timeout_sec: float | None = None,
) -> dict[str, Any]:
    """出：「确保服务在运行」的派发配方。

    入：``resolved`` 已解析配置、``health_timeout_sec`` 就绪等待上限
    （``None`` 时省略，执行器按自身缺省处置）。
    出：服务启动任务的参数、资源与副作用标记。
    """
    params: dict[str, Any] = {"resolved": resolved, "reuse_running": True}
    if health_timeout_sec is not None:
        params["health_timeout_sec"] = health_timeout_sec
    return {
        "params": params,
        "requires_resources": ["service", "port"],
        "side_effects": ["service_lifecycle"],
    }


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
