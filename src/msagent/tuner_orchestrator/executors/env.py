"""环境解析与预检的执行器（PREFLIGHT 阶段）。

两个动作：

- ``env.resolve`` 调用 ``resolve_e2e_config.py``，把 ``e2e_config.yaml`` 解析为
  启动命令、基准参数与采集参数，结果落至 ``baseline/resolved.json``。后续所有阶段
  以该文件为唯一配置来源，不再各自读取原始 YAML。
- ``env.check_aisbench`` 调用 ``check_aisbench_env.py`` 核对 AISBench 运行环境。
  该检查不通过时整轮度量无从谈起，故归入预检而非留到执行基准时才发现。

两者均不产生副作用，可安全重试。
"""

from __future__ import annotations

from typing import Any

from msagent.tuner_orchestrator.executors.base import (
    ERROR_CONTRACT,
    ERROR_ENVIRONMENT,
    ExecutorDeps,
    artifact,
    failed,
    succeeded,
)
from msagent.tuner_orchestrator.tasks.model import RunnerContext, TaskResult

__all__ = ["check_aisbench", "profiler_enabled", "register", "resolve"]

E2E_SKILL = "vllm-operator-e2e-test"
RESOLVED_REL_PATH = "baseline/resolved.json"
PREFLIGHT_LOG_REL_PATH = "state/preflight.log"
# 服务启动参数中启用采集能力的开关。采集窗口的起止请求依赖它，而它只能在启动时
# 指定——基线与采集复用同一服务实例，启动后无法补加。
PROFILER_FLAG = "--profiler-config"


def profiler_enabled(resolved: dict[str, Any]) -> bool:
    """入：``resolved`` 已解析配置。出：服务启动命令是否带采集配置。

    该开关在配置中默认关闭，因此并非所有 run 都会启用；是否构成问题取决于本次
    run 会不会执行采集阶段，由 PREFLIGHT 门禁判断。
    """
    command = resolved.get("serve_command")
    if not isinstance(command, list):
        return False
    return any(str(item) == PROFILER_FLAG for item in command)


def resolve(context: RunnerContext, deps: ExecutorDeps) -> TaskResult:
    """解析 e2e 配置。

    入：``context.task.params`` 支持 ``config``（配置文件路径）、``npu_devices``
    （覆盖可见卡号）、``port``（覆盖端口）。
    出：成功时产物为 ``baseline/resolved.json``，指标含端口、卡号与服务启动命令长度；
    解析失败或产物缺少关键字段时判失败。
    """
    params: dict[str, Any] = context.task.params
    output_path = deps.run_dir / RESOLVED_REL_PATH

    args = [
        "--config",
        str(params.get("config", "e2e_config.yaml")),
        "--output",
        str(output_path),
    ]
    if params.get("npu_devices"):
        args += ["--npu-devices", str(params["npu_devices"])]
    if params.get("port"):
        args += ["--port", str(params["port"])]

    result = deps.scripts.run(
        E2E_SKILL,
        "resolve_e2e_config.py",
        args,
        output_path=output_path,
        cwd=params.get("cwd"),
        timeout_sec=params.get("timeout_sec"),
        log_path=deps.run_dir / PREFLIGHT_LOG_REL_PATH,
    )
    if not result.ok:
        return failed(f"解析 e2e 配置失败：{result.error_summary()}", ERROR_ENVIRONMENT)

    resolved = result.output
    if not isinstance(resolved, dict):
        return failed(f"{RESOLVED_REL_PATH} 未生成或内容非 JSON 对象", ERROR_CONTRACT)
    missing = [
        key for key in ("serve_command", "aisbench_args", "port") if key not in resolved
    ]
    if missing:
        return failed(
            f"{RESOLVED_REL_PATH} 缺少必需字段：{'、'.join(missing)}", ERROR_CONTRACT
        )

    return succeeded(
        artifacts=[artifact(RESOLVED_REL_PATH, "resolved_config")],
        metrics={
            "port": resolved.get("port"),
            "npu_devices": resolved.get("npu_devices"),
            "model_path": resolved.get("model_path"),
            "served_model_name": resolved.get("served_model_name"),
            # 服务是否带采集配置。不在此判断缺失与否——该配置只有将执行采集的 run
            # 才需要（PF-6 门禁按意图模式与旁路情况判断），执行器只记事实。
            "profiler_enabled": profiler_enabled(resolved),
        },
        evidence=[
            {"path": RESOLVED_REL_PATH, "fields": ["serve_command", "aisbench_args"]}
        ],
    )


def check_aisbench(context: RunnerContext, deps: ExecutorDeps) -> TaskResult:
    """核对 AISBench 运行环境。

    入：``context.task.params`` 支持 ``env_cmd``（执行前需 source 的环境脚本）与
    ``python``（AISBench 使用的解释器）。
    出：成功时指标记录检查通过；不通过时判失败，类别为环境问题（不重试，需人工处置）。
    """
    params: dict[str, Any] = context.task.params
    args: list[str] = []
    if params.get("env_cmd"):
        args += ["--env-cmd", str(params["env_cmd"])]
    if params.get("python"):
        args += ["--python", str(params["python"])]

    result = deps.scripts.run(
        E2E_SKILL,
        "check_aisbench_env.py",
        args,
        timeout_sec=params.get("timeout_sec", 300),
        log_path=deps.run_dir / PREFLIGHT_LOG_REL_PATH,
    )
    if not result.ok:
        return failed(
            f"AISBench 环境检查未通过：{result.error_summary()}", ERROR_ENVIRONMENT
        )
    return succeeded(metrics={"aisbench_env_ok": True})


def register(registry: Any, deps: ExecutorDeps) -> None:
    """入：``registry`` 执行器注册表、``deps`` 共用依赖。出：无（登记本模块的动作）。"""
    registry.register("env.resolve", lambda ctx: resolve(ctx, deps))
    registry.register("env.check_aisbench", lambda ctx: check_aisbench(ctx, deps))
