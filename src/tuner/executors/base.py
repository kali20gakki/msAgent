"""执行器的共用依赖与结果构造。

各执行器所需的外部能力（脚本调用、服务进程管理、HTTP 请求）集中在
:class:`ExecutorDeps` 中一次性注入，不在执行过程中各自创建。测试替换其中任一项
即可在无昇腾环境的情况下驱动完整流程。

本模块同时提供构造任务结果的辅助函数，使各执行器返回的结构保持一致：成功结果
统一带上产物声明与指标，失败结果统一带上错误类别，后者决定该任务是否重试。
"""

from __future__ import annotations

import asyncio
import shlex
import shutil
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from tuner.executors.script import ScriptRunner
from tuner.resources.http import post_status, request_json
from tuner.resources.service import ServiceManager
from tuner.tasks.model import TaskResult

__all__ = [
    "ExecutorDeps",
    "aisbench_candidates",
    "aisbench_env",
    "probe_aisbench",
    "probe_torch_npu",
    "torch_npu_candidates",
    "artifact",
    "blocked",
    "failed",
    "run_coroutine",
    "succeeded",
]

# 与派发层 RETRYABLE_ERROR_CLASSES 对应：仅以下类别会被重试
ERROR_TIMEOUT = "timeout"
ERROR_TRANSIENT_IO = "transient_io"
# 共享网关自愈窗口期间的瞬时抖动（401/429/503 形）——不进
# RETRYABLE_ERROR_CLASSES（那套是 tick 内立即二次重试，网关自愈要分钟级
# 窗口，秒级重试只会在窗口没愈合时白烧）；退避节奏见
# phases/handlers.py::PlanContext.gateway_backoff_remaining_s
ERROR_GATEWAY_TRANSIENT = "gateway_transient"
# 业务类失败，不重试
ERROR_SCRIPT = "script_failed"
ERROR_PRECISION = "precision"
ERROR_CONTRACT = "contract_violation"
ERROR_ENVIRONMENT = "environment"
# 基准命令非零退出——候选本身起不来。与 environment 的分界：换一个候选能救
# （当前候选连续两次即 REJECT_ENV_OR_BUILD 换次候选），而 environment 是现场
# 问题（脏树/资源占用），交人工才能解
ERROR_BUILD = "build_failed"
# 参考对齐未过（刀8 Step 2）：候选栈的输出偏离语义参考实现超出判据——编辑的
# 数值毛病，修编辑重测才救得了，换候选/换环境都不对症。不在可重试集里（与
# script_failed/precision 同属业务结论类）
ERROR_ACCURACY = "accuracy_mismatch"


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
    # 带 JSON 体的请求（回灌执行器的冒烟请求）：``(method, url, payload, timeout_sec)
    # -> (状态码, 响应体文本)``。与 ``http_post`` 分开而不是合成一个通道：后者被
    # 采集时序的测试大量注入，改它的签名会牵动一批既有用例；冒烟是回灌独有需求。
    http_json: Callable[[str, str, Any, float], tuple[int, str]] | None = None
    # 服务可用性探测。度量任务据此区分"产物缺失"与"服务不可连"——两者表现相同
    # 而处置完全不同。可替换以便测试不依赖真实监听端口。
    service_probe: Callable[[int], bool] | None = None
    # 独立审查者（CRITIC_GATE）。签名为 ``(证据路径列表, 超时秒) -> {verdict,
    # rationale, timed_out}``。**同步调用而非 intent 通道**：走通道意味着被审查方
    # 可能伪造提交来自我批准，而同步调用的排他性由构造保证——只有协调器持有它。
    # 未注入时审查执行器落 reject：无人审查时默认不合入，这是降级拦截而非降级放行。
    critic: Callable[[list[str], float], dict[str, Any]] | None = None

    def __post_init__(self) -> None:
        self.run_dir = Path(self.run_dir)
        if self.services is None:
            self.services = ServiceManager(self.run_dir)
        if self.http_post is None:
            self.http_post = post_status
        if self.http_json is None:
            self.http_json = request_json

    def service_manager(self) -> ServiceManager:
        """出：服务进程管理器（构造时已确保非空，此处仅收敛类型）。"""
        assert self.services is not None
        return self.services

    def service_ok(self, port: int) -> bool:
        """入：``port`` 服务端口。出：服务是否可用。

        默认以健康端点是否响应判断，而非仅看进程：服务可能由外部管理（此时本 run
        没有 PID 文件），也可能进程在而未就绪。端口响应才是度量能否进行的实据。
        """
        if self.service_probe is not None:
            return self.service_probe(port)
        if port <= 0:
            return False
        registered = self.service_manager().deployment_manager.read()
        if registered and registered["state"] != "stopped":
            return self.service_manager().deployment_manager.status(health=True)["state"] == "ready"
        if isinstance(self.services, ServiceManager) and self.services.deployed_service() is not None:
            return self.service_manager().is_running()
        from tuner.resources.http import get_ok

        return get_ok(f"http://127.0.0.1:{port}/v1/models", timeout_sec=5.0)

    def post(self, url: str, timeout_sec: float = 30.0) -> int:
        """入：``url`` 目标地址、``timeout_sec`` 超时秒数。出：HTTP 状态码（失败为 0）。"""
        assert self.http_post is not None
        return self.http_post(url, timeout_sec)

    def post_detail(self, url: str, timeout_sec: float = 30.0) -> tuple[int, str]:
        """入：``url`` 目标地址、``timeout_sec`` 超时秒数。
        出：``(状态码, 失败原因)``——超时与连接不可达分得开
        （:func:`tuner.resources.http.post_status_detail`）；``http_post``
        注入面（测试）不区分时按旧语义把 0 归"unreachable"。
        """
        if self.http_post is not post_status:
            return self.http_post(url, timeout_sec), ""
        from tuner.resources.http import post_status_detail

        return post_status_detail(url, timeout_sec)


def torch_npu_candidates(
    resolved: dict[str, Any], explicit: str | None = None
) -> list[str]:
    """列出可能带 torch_npu 的解释器，按可信度排序。

    入：``resolved`` 已解析配置、``explicit`` 显式指定的解释器（优先级最高）。
    出：候选解释器路径列表（已去重）。

    **不能用当前进程的解释器**：控制面装在隔离的工具环境里，而 torch_npu 装在
    系统 Python，解析 profiler 数据必须用后者。候选顺序的依据是"能跑 vllm 的
    解释器一定能解析 profiler 数据"——vllm 本身依赖 torch_npu，故其可执行文件
    同目录下的 python 必然可用，这比依赖 PATH 顺序可靠。
    """
    candidates: list[str] = []
    if explicit:
        candidates.append(str(explicit))
    # 两入口模型：aisbench_env 继承镜像推理栈，是 torch_npu 的首选来源。
    profiles = (resolved.get("environment") or {}).get("profiles") or {}
    aisbench_python = (profiles.get("aisbench_env") or {}).get("python")
    if aisbench_python:
        candidates.append(str(aisbench_python))
    configured = resolved.get("torch_npu_python")
    if configured:
        candidates.append(str(configured))

    vllm_path = shutil.which("vllm")
    if vllm_path:
        bin_dir = Path(vllm_path).parent
        for name in ("python3", "python"):
            sibling = bin_dir / name
            if sibling.exists():
                candidates.append(str(sibling))

    for name in ("python3", "python"):
        found = shutil.which(name)
        if found:
            candidates.append(found)

    unique: list[str] = []
    for item in candidates:
        if item not in unique:
            unique.append(item)
    return unique


def probe_torch_npu(deps: ExecutorDeps, interpreter: str) -> bool:
    """入：``deps`` 共用依赖、``interpreter`` 解释器路径。出：该解释器能否导入 torch_npu。"""
    returncode, _, _ = deps.scripts._executor(  # noqa: SLF001 - 探测非 skill 脚本
        [interpreter, "-c", "import torch_npu"], cwd=None, env=None, timeout=120
    )
    return returncode == 0


def aisbench_env(
    resolved: dict[str, Any], params: dict[str, Any]
) -> tuple[str | None, str | None]:
    """取 AISBench 的环境激活命令与解释器。

    入：``resolved`` 已解析配置、``params`` 动作参数（显式值优先）。
    出：``(env_cmd, python)``，未配置的项为 None。

    两者都来自 ``e2e_config.yaml`` 的 ``aisbench`` 段，经解析后落在
    ``resolved["aisbench_args"]`` 里。**此前两个字段都只从动作参数读，而动作参数
    没有任何产出方**——于是用户在配置里写的 `env_cmd` 从未生效过：AISBench 装在
    独立环境时，预检与压测都不会 source 那条激活命令，表现为"装了却说没装"。
    """
    args = resolved.get("aisbench_args")
    config = args if isinstance(args, dict) else {}
    environment = resolved.get("environment") if isinstance(resolved.get("environment"), dict) else {}
    aisbench_env = (environment.get("profiles") or {}).get("aisbench_env") or {}
    env_cmd = params.get("env_cmd") or config.get("env_cmd")
    python = (
        params.get("python") or params.get("aisbench_python")
        or aisbench_env.get("python") or config.get("python")
    )
    if not env_cmd and aisbench_env.get("aisbench"):
        # 从显式 tester.aisbench 派生 PATH 激活，供 check_aisbench_env / gen_aisbench_cmd
        # 使用；不新增配置键，也不依赖调用方的 PATH 顺序。
        bin_dir = str(PurePosixPath(str(aisbench_env["aisbench"])).parent)
        env_cmd = "export PATH=" + shlex.quote(bin_dir) + ":$PATH"
    return (str(env_cmd) if env_cmd else None, str(python) if python else None)


def aisbench_candidates(
    resolved: dict[str, Any], explicit: str | None = None
) -> list[str]:
    """列出可能装有 AISBench 的解释器，按可信度排序。

    入：``resolved`` 已解析配置、``explicit`` 显式指定的解释器（优先级最高）。
    出：候选解释器路径列表（已去重）。

    与 :func:`torch_npu_candidates` 同一手法，解决同一个问题：**检查脚本原先把
    ``--python`` 默认成裸 ``"python"``，于是"AISBench 装没装"这个事实取决于调用
    方的 PATH 顺序**。真机上曾因给 PATH 前置了另一个虚拟环境的 bin 目录，同一份
    环境、同一份代码，PF-7 从通过翻成不通过。

    候选顺序的依据是"``ais_bench`` 可执行文件同目录下的解释器一定装着它"——
    这比依赖 PATH 顺序可靠，正如 vllm 的同目录解释器一定带 torch_npu。
    """
    candidates: list[str] = []
    if explicit:
        candidates.append(str(explicit))

    ais_bench = shutil.which("ais_bench")
    if ais_bench:
        bin_dir = Path(ais_bench).parent
        for name in ("python3", "python"):
            sibling = bin_dir / name
            if sibling.exists():
                candidates.append(str(sibling))

    for name in ("python3", "python"):
        found = shutil.which(name)
        if found:
            candidates.append(found)

    unique: list[str] = []
    for item in candidates:
        if item not in unique:
            unique.append(item)
    return unique


def probe_aisbench(deps: ExecutorDeps, interpreter: str) -> bool:
    """入：``deps`` 共用依赖、``interpreter`` 解释器路径。出：该解释器能否导入 ais_bench。"""
    returncode, _, _ = deps.scripts._executor(  # noqa: SLF001 - 探测非 skill 脚本
        [interpreter, "-c", "import ais_bench"], cwd=None, env=None, timeout=120
    )
    return returncode == 0


def artifact(path: str, type_: str = "") -> dict[str, str]:
    """入：``path`` 相对 run 目录的产物路径、``type_`` 产物类别。
    出：产物声明项。派发层据此登记哈希，文件不存在时会把任务判为失败。
    """
    return {"path": path, "type": type_}


def run_coroutine(coro):
    """在同步执行器里跑一个协程，兼容主循环已在 event loop 里的形态。

    ``bootstrap/app.py`` 用 ``asyncio.run(main())`` 驱动整个 tuner 主循环，
    同步派发链（dispatcher → executor）上直接 ``asyncio.run`` 会撞
    "asyncio.run() cannot be called from a running event loop"。已有运行中的
    loop 时切到独立线程开新 loop 跑完再回来——单发任务的粒度远大于线程开销。
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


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
    error: str,
    error_class: str = ERROR_SCRIPT,
    *,
    exit_code: int = 1,
    metrics: dict[str, Any] | None = None,
) -> TaskResult:
    """入：``error`` 失败原因、``error_class`` 失败类别（决定是否重试）、
    ``exit_code`` 退出码、``metrics`` 失败时的结构化诊断。出：失败的
    :class:`TaskResult`。

    派发层对失败任务同样持久化指标（dispatcher 只认 ``result.metrics`` 非空），
    而失败恰恰是最需要诊断的时候——真机 115 0032：选树说明只在成功记录里有、
    失败行 ``metrics_json`` 为空，排障只能靠猜。失败原因属文案、诊断属结构化
    字段，两者都进失败行。
    """
    return TaskResult(
        status="failed",
        error=error,
        error_class=error_class,
        exit_code=exit_code,
        metrics=metrics or {},
    )


def blocked(reason: str) -> TaskResult:
    """入：``reason`` 需外部介入的原因。
    出：状态为 ``blocked`` 的 :class:`TaskResult`，由上层决定是否进入阻塞态。
    """
    return TaskResult(status="blocked", error=reason, error_class="needs_intervention")
