"""按 AISBench 的进程标记收队——薄转发到 :mod:`domain_agents.common.model_service.marked_process`。

判据实现在 ``model_service`` 层（服务生命周期归它）；本模块只是 tuner 侧的
稳定入口，BASELINE 的 ``ServiceManager._stop_deployed`` 经这里调。
"""

from __future__ import annotations

from domain_agents.common.model_service.marked_process import (  # noqa: F401
    MARKER,
    marked_groups,
    stop_marked_groups,
)

__all__ = ["MARKER", "marked_groups", "stop_marked_groups"]
