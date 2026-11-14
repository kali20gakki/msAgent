"""KERNEL impl=agent 进程弹头：脊柱 spawn 调起面 → kernel_agent.launcher 的桥。

注册件 ``invocation`` 指向本模块（``python -m
msagent.tuner_orchestrator.domains.kernel_agent_entry --config <yaml>
--brief {brief} --run-root {run_root}``）。机器面零改：spawn/collect、
租约梯、REAP、崩溃恢复全部照旧——本件只是 argv 模板的一个普通 python
进程。

分工：launcher（:func:`msagent.kernel_agent.launcher.invoke_kernel`）自带
四重收口校验（brief 冻结未被改／SDK data 与盘上 result 同一对象／契约
验过／轮次不超帽）与预算起算；本弹头补两件——

* **进程壳**：argv → asyncio.run（launcher 是 async 库函数）；
* **独立审查回调**：launcher 要求正向交付必须过一道不由模型自证的
  review——本弹头以脊柱验账器（``verify_domain_result``）承担：只看
  交付证据（result/提案装载），不看会话 transcript，与 launcher 的
  「review 只吃 evidence」纪律一致。审查不过＝非零退出、盘上卷交
  collect 侧按验账拒处置。

v1 边界：``resource_grant=null``（提议型）——cleanup 回调缺席是 launcher
的合法形态；租借型接线（让渡/收回/baseline_inventory 策展）候重测窗同批。
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path
from typing import Any

__all__ = [
    "ENTRY_NAME",
    "main",
    "spine_review",
]

ENTRY_NAME = "kernel-agent-entry"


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


def _invoke(args: argparse.Namespace) -> None:
    from msagent.kernel_agent.launcher import invoke_kernel

    async def review(context: Any, result: dict[str, Any], check: dict[str, Any]) -> dict[str, Any]:
        return await spine_review(context.brief, result)

    asyncio_run = asyncio.run(
        invoke_kernel(
            brief_path=Path(args.brief),
            run_root=Path(args.run_root),
            config_path=Path(args.config),
            run_dir=Path(args.run_root),
            review=review,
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
    parser.add_argument("--config", required=True, help="agent-sdk.yaml 路径")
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
