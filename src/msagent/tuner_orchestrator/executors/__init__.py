"""确定性阶段的执行器集合。

每个模块对应一类动作，经各自的 ``register`` 把动作登记到执行器注册表。
:func:`register_all` 一次性登记全部动作，供协调器在启动时调用。

执行器只做三件事：按参数构造命令、执行、把结果归一化为任务结果。不做阶段判定
（属阶段谓词）、不写控制态（属派发层）、不决定是否重试（由失败类别决定）。

度量类动作（基准、采集、精度）只能由协调器派发，不接受提案——度量口径一旦可被
提议方改动，各轮数字就不再可比。
"""

from __future__ import annotations

from typing import Any

from msagent.tuner_orchestrator.executors import (
    benchmark,
    code_search,
    decide,
    distill,
    domain,
    env,
    keep,
    lab,
    operator,
    profiling,
    proposal,
    redeploy,
    report,
    rollback,
    service,
)
from msagent.tuner_orchestrator.executors.base import ExecutorDeps
from msagent.tuner_orchestrator.executors.script import ScriptRunner

__all__ = ["ExecutorDeps", "ScriptRunner", "register_all"]

# 登记顺序不影响行为，仅便于核对覆盖范围
_MODULES = (
    env,
    service,
    benchmark,
    profiling,
    operator,
    proposal,
    decide,
    distill,
    domain,
    keep,
    rollback,
    report,
    redeploy,
    lab,
    code_search,
)


def register_all(registry: Any, deps: ExecutorDeps) -> list[str]:
    """登记全部确定性动作。

    入：``registry`` 执行器注册表、``deps`` 共用依赖（run 目录、脚本调用、服务
    管理、HTTP 请求）。
    出：已登记的动作类型列表，供启动自检核对。
    """
    for module in _MODULES:
        module.register(registry, deps)
    return registry.kinds()
