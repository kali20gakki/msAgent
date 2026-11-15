"""KERNEL impl=agent 进程弹头：脊柱 spawn 调起面 → kernel_agent.launcher 的桥。

注册件 ``invocation`` 指向本模块（``python -m
msagent.tuner_orchestrator.domains.kernel_agent_entry --brief {brief}
--run-root {run_root}``）。机器面零改：spawn/collect、租约梯、REAP、崩溃
恢复全部照旧——本件只是 argv 模板的一个普通 python 进程。

``--config``（agent-sdk.yaml 路径）是机器部署面的事实，不是逐次调起都变
的参数，不进登记表模板（模板只认 {brief}/{run_root}/{python} 三个占位符、
不许机器绝对路径）。解析序＝``--config`` 显式传入（装机面需要非缺省路径时
留的口子）→ ``TUNER_KERNEL_AGENT_CONFIG`` 环境变量（与 ``TUNER_CLAUDE_EXE``
同款口径），两者都缺席即 fail-loud。

分工：launcher（:func:`msagent.kernel_agent.launcher.invoke_kernel`）自带
四重收口校验（brief 冻结未被改／SDK data 与盘上 result 同一对象／契约
验过／轮次不超帽）与预算起算；本弹头补三件——

* **进程壳**：argv → asyncio.run（launcher 是 async 库函数）；
* **独立审查回调**：launcher 要求正向交付必须过一道不由模型自证的
  review——本弹头以脊柱验账器（``verify_domain_result``）承担：只看
  交付证据（result/提案装载），不看会话 transcript，与 launcher 的
  「review 只吃 evidence」纪律一致。审查不过＝非零退出、盘上卷交
  collect 侧按验账拒处置；
* **租借型收尾回调**：登记表 ``form=leased``（当前登记值）时 brief 带
  真实 ``resource_grant``，launcher 强制要求非 None 的 cleanup——本弹头
  以 :func:`kernel_cleanup` 承担（REAP 标记收割，与 collect 终态同一套
  机制，提议型调起时标记缺席自然空操作）。
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path
from typing import Any

__all__ = [
    "CONFIG_ENV_VAR",
    "ENTRY_NAME",
    "kernel_cleanup",
    "main",
    "resolve_config_path",
    "spine_review",
]

ENTRY_NAME = "kernel-agent-entry"
# 装机面给非缺省 agent-sdk.yaml 路径留的口子（TUNER_CLAUDE_EXE 同款口径）。
CONFIG_ENV_VAR = "TUNER_KERNEL_AGENT_CONFIG"


async def spine_review(brief: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    """独立审查：脊柱验账器跑 result（含提案装载）——出 approve/reject。

    入：``brief`` 本次调用的契约输入、``result`` agent 交的卷。出：launcher
    认的审查回执（``verdict`` 键）；拒收时带逐字段错误清单。
    """
    from msagent.tuner_orchestrator.domains.verify import verify_domain_result

    registry_form = "leased" if brief.get("resource_grant") is not None else "propositional"
    errors = verify_domain_result(brief, result, registry_form=registry_form)
    if errors:
        return {
            "verdict": "reject",
            "errors": [
                f"{error.path}.{error.field}: {error.message}" for error in errors[:10]
            ],
        }
    return {"verdict": "approve", "reviewer": "spine-verify"}


async def kernel_cleanup(context: Any) -> None:
    """租借型收尾：按 REAP 标记收割本次调起期间脱管的进程。

    与 ``domain.collect`` 终态的 REAP 是同一套机制（:func:`reap_by_mark`），
    这里是子进程退出前的第一道、collect 侧是兜底的第二道——两道幂等不
    冲突（先收干净，后面再扫到的就是空表）。``TUNER_DOMAIN_REAP_MARK``
    缺席（提议型调起，没有这个标记）即空操作。
    """
    from msagent.tuner_orchestrator.executors.domain import ENV_REAP_MARK, reap_by_mark

    mark = os.environ.get(ENV_REAP_MARK, "")
    if mark:
        reap_by_mark(mark)


def resolve_config_path(cli_value: str | None) -> str:
    """入：``--config`` 的 CLI 值（未传为 None）。出：agent-sdk.yaml 路径。

    解析序＝CLI 显式值 > ``TUNER_KERNEL_AGENT_CONFIG`` 环境变量；两者都
    缺席即 fail-loud（装机面没接好口子时宁可早炸、不要吃一个 None 猜路径）。
    """
    if cli_value:
        return cli_value
    env_value = os.environ.get(CONFIG_ENV_VAR)
    if env_value:
        return env_value
    raise RuntimeError(
        f"{ENTRY_NAME}: 未给 --config 且 {CONFIG_ENV_VAR} 环境变量未设置"
        "——agent-sdk.yaml 路径是机器部署面的事实，装机时须接好这个口子"
    )


def _invoke(args: argparse.Namespace) -> None:
    from msagent.kernel_agent.launcher import invoke_kernel

    async def review(context: Any, result: dict[str, Any], check: dict[str, Any]) -> dict[str, Any]:
        return await spine_review(context.brief, result)

    asyncio_run = asyncio.run(
        invoke_kernel(
            brief_path=Path(args.brief),
            run_root=Path(args.run_root),
            config_path=Path(resolve_config_path(args.config)),
            run_dir=Path(args.run_root),
            review=review,
            cleanup=kernel_cleanup,
        )
    )
    return asyncio_run


def main(argv: list[str] | None = None) -> int:
    """进程入口。出：0＝调起完成且审查过；1＝launcher/审查/契约任一面拒收
    （stderr 带因）；2＝用法错误。卷的收账归 collect，本件不代写不代改。
    """
    parser = argparse.ArgumentParser(
        prog=ENTRY_NAME,
        description="KERNEL impl=agent 进程弹头（spawn argv 模板换弹目标）",
    )
    parser.add_argument(
        "--config",
        default=None,
        help=f"agent-sdk.yaml 路径（缺省读 {CONFIG_ENV_VAR} 环境变量）",
    )
    parser.add_argument("--brief", required=True, help="handoff_brief.json 落盘路径")
    parser.add_argument("--run-root", required=True, help="run 目录绝对路径")
    args = parser.parse_args(argv)
    try:
        _invoke(args)
    except Exception as exc:  # noqa: BLE001 - 进程壳：任何失败都转 stderr＋非零退出
        print(f"{ENTRY_NAME}: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
