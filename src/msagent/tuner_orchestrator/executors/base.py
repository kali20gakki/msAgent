"""执行器的共用依赖与结果构造。

各执行器所需的外部能力（脚本调用、服务进程管理、HTTP 请求）集中在
:class:`ExecutorDeps` 中一次性注入，不在执行过程中各自创建。测试替换其中任一项
即可在无昇腾环境的情况下驱动完整流程。

本模块同时提供构造任务结果的辅助函数，使各执行器返回的结构保持一致：成功结果
统一带上产物声明与指标，失败结果统一带上错误类别，后者决定该任务是否重试。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from msagent.tuner_orchestrator.executors.script import ScriptRunner
from msagent.tuner_orchestrator.resources.service import ServiceManager
from msagent.tuner_orchestrator.tasks.model import TaskResult

__all__ = [
    "ExecutorDeps",
    "artifact",
    "blocked",
    "failed",
    "succeeded",
]

# 与派发层 RETRYABLE_ERROR_CLASSES 对应：仅以下类别会被重试
ERROR_TIMEOUT = "timeout"
ERROR_TRANSIENT_IO = "transient_io"
# 业务类失败，不重试
ERROR_SCRIPT = "script_failed"
ERROR_PRECISION = "precision"
ERROR_CONTRACT = "contract_violation"
ERROR_ENVIRONMENT = "environment"


@dataclass
class ExecutorDeps:
    """执行器的外部依赖。

    ``run_dir`` 为本次 run 的产物根目录；``scripts`` 调用 skill 脚本；``services``
    管理推理服务进程；``http_post`` 向服务发 POST 请求（采集的起止端点），签名为
    ``(url, timeout_sec) -> 状态码``，替换后可在测试中模拟采集时序。
    """

    run_dir: Path
    scripts: ScriptRunner = field(default_factory=ScriptRunner)
    services: ServiceManager | None = None
    http_post: Callable[[str, float], int] | None = None

    def __post_init__(self) -> None:
        self.run_dir = Path(self.run_dir)
        if self.services is None:
            self.services = ServiceManager(self.run_dir)
        if self.http_post is None:
            self.http_post = _default_http_post

    def service_manager(self) -> ServiceManager:
        """出：服务进程管理器（构造时已确保非空，此处仅收敛类型）。"""
        assert self.services is not None
        return self.services

    def post(self, url: str, timeout_sec: float = 30.0) -> int:
        """入：``url`` 目标地址、``timeout_sec`` 超时秒数。出：HTTP 状态码（失败为 0）。"""
        assert self.http_post is not None
        return self.http_post(url, timeout_sec)


def _default_http_post(url: str, timeout_sec: float) -> int:
    """入：``url`` 目标地址、``timeout_sec`` 超时秒数。
    出：HTTP 状态码；连接失败或超时返回 0。
    """
    import urllib.error
    import urllib.request

    request = urllib.request.Request(url, data=b"", method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout_sec) as response:  # noqa: S310
            return int(response.status)
    except urllib.error.HTTPError as exc:
        return int(exc.code)
    except (urllib.error.URLError, OSError, TimeoutError):
        return 0


def artifact(path: str, type_: str = "") -> dict[str, str]:
    """入：``path`` 相对 run 目录的产物路径、``type_`` 产物类别。
    出：产物声明项。派发层据此登记哈希，文件不存在时会把任务判为失败。
    """
    return {"path": path, "type": type_}


def succeeded(
    *,
    artifacts: list[dict[str, Any]] | None = None,
    metrics: dict[str, Any] | None = None,
    evidence: list[dict[str, Any]] | None = None,
) -> TaskResult:
    """入：``artifacts`` 产物声明、``metrics`` 结构化指标、``evidence`` 结论引用的证据。
    出：成功的 :class:`TaskResult`。
    """
    return TaskResult(
        status="succeeded",
        artifacts=artifacts or [],
        metrics=metrics or {},
        evidence=evidence or [],
    )


def failed(
    error: str, error_class: str = ERROR_SCRIPT, *, exit_code: int = 1
) -> TaskResult:
    """入：``error`` 失败原因、``error_class`` 失败类别（决定是否重试）、
    ``exit_code`` 退出码。出：失败的 :class:`TaskResult`。
    """
    return TaskResult(
        status="failed", error=error, error_class=error_class, exit_code=exit_code
    )


def blocked(reason: str) -> TaskResult:
    """入：``reason`` 需外部介入的原因。
    出：状态为 ``blocked`` 的 :class:`TaskResult`，由上层决定是否进入阻塞态。
    """
    return TaskResult(status="blocked", error=reason, error_class="needs_intervention")
