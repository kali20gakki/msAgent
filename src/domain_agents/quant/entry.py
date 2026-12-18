"""quant 域代理的启动入口（登记表 invocation 的目标）。

为什么需要这一层：``tuner.domains.sdk_entry`` 的缺省配置解析只认随包的
``domain_agents.kernel/agent-sdk.yaml``；quant 要用自己那份，又不允许在登记表里
写机器绝对路径。这里用 ``importlib.resources`` 锚定随包文件，再把 argv 交给
sdk_entry——wheel 安装与 editable 检出解析到同一份。

**角色 ID 由本入口固定**（接入指南第二步）：登记表只回答「怎么起进程」，角色身份
属于包内配置，所以 ``invocation`` 里不带 ``--role``::

    "quant": {
        "entry": "quant-agent",
        "invocation": (
            PYTHON_PLACEHOLDER, "-m", "domain_agents.quant.entry", BRIEF_PLACEHOLDER,
        ),
        "min_run_window_s": 3600,
    },

用法：``python -m domain_agents.quant.entry <brief.json>``。
``--config`` 可显式覆盖（部署面换 profile 时用），不给就用随包那份；
``TUNER_DOMAIN_AGENT_CONFIG`` 由 sdk_entry 兜底，但显式 ``--config`` 优先。

**资源释放兜底**：``sdk_entry`` 的 ``finally`` 只处理 hyperparam，量化的服务不在
它的白名单里（``tuner/executors/domain.py`` 的 ``_cleanup_model_services`` 同）。
本入口在 ``finally`` 里调 :func:`domain_agents.quant.release.release_workspace`：
``evidence/model-service`` 注册表在场时交给 tuner 清理；否则按
``evidence/workflow/aisbench/dispatch`` 里未释放的 ``deploy_and_eval`` 任务调
``stop_owned``。真正的门在 ``mapping result``（回执不全不写 result）。
"""

from __future__ import annotations

import json
import sys
from importlib.resources import files
from pathlib import Path

from domain_agents.quant import release
from tuner.domains.sdk_entry import main as sdk_main

__all__ = ["ROLE_ID", "config_path", "main"]

ENTRY_NAME = "quant-entry"
ROLE_ID = "quant"
CONFIG_RESOURCE = "agent-sdk.yaml"


def config_path() -> str:
    """出：随包 ``agent-sdk.yaml`` 的路径字符串（editable 检出＝源树那份）。"""
    return str(files("domain_agents.quant").joinpath(CONFIG_RESOURCE))


def _has_config(args: list[str]) -> bool:
    """出：argv 里是否已显式给了 ``--config``（含 ``--config=…`` 形态）。"""
    return any(a == "--config" or a.startswith("--config=") for a in args)


def _brief_path(args: list[str]) -> Path | None:
    """出：brief 位置参数（跳过 ``--config``/``--role`` 的值）。"""
    skip_next = False
    for arg in args:
        if skip_next:
            skip_next = False
            continue
        if arg in ("--config", "--role"):
            skip_next = True
            continue
        if arg.startswith("-"):
            continue
        return Path(arg)
    return None


def _workspace(brief_path: Path | None) -> Path | None:
    """出：brief 里的 ``process.workspace_dir``；读不出＝None（不拦启动）。"""
    if brief_path is None:
        return None
    try:
        brief = json.loads(Path(brief_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    process = brief.get("process") if isinstance(brief, dict) else None
    value = process.get("workspace_dir") if isinstance(process, dict) else None
    if not isinstance(value, str) or not value.strip():
        return None
    return Path(value)


def main(argv: list[str] | None = None) -> int:
    """出：透传给 sdk_entry 的退出码（0 已交卷 / 1 未完成 / 2 用法或 brief 不可用）。"""
    args = list(sys.argv[1:] if argv is None else argv)
    if not _has_config(args):
        args = ["--config", config_path(), *args]
    if "--role" not in args:
        args = ["--role", ROLE_ID, *args]
    workspace = _workspace(_brief_path(args))
    try:
        return sdk_main(args)
    finally:
        if workspace is not None:
            for problem in release.release_workspace(workspace):
                print(f"{ENTRY_NAME}: 释放兜底未完成：{problem}", file=sys.stderr)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
