"""KERNEL 外部 agent 启动桥：spawn 子进程调用 kernel_agent.launcher。

注册件 ``invocation`` 指向本模块（``python -m
domain_agents.kernel.kernel_agent_entry --brief {brief}
--run-root {run_root}``）。机器面零改：spawn/collect、租约梯、REAP、崩溃
恢复仍由执行器管理。进程为每次尝试写 kernel_exit.json，供 workflow 收账。

``--config``（agent-sdk.yaml 路径）不进登记表模板（模板只认
{brief}/{run_root}/{python} 三个占位符、不许机器绝对路径）。解析序＝
``--config`` 显式值 → ``TUNER_KERNEL_AGENT_CONFIG`` 环境变量 → **随包分发的
本包 agent-sdk.yaml**（kernel 的所有内容都在 kernel 包内）。配置文件跟着
代码走，所以缺省什么都不用配；前两者只是换 profile 的覆盖口。

分工：launcher（:func:`domain_agents.kernel.launcher.invoke_kernel`）自带
brief 冻结、调用预算、交付与补丁验证；SDK data 由正式结果文件填充，
过程缺项允许已验证成果以 partial 安装。本入口补三件——

* **进程壳**：argv → asyncio.run（launcher 是 async 库函数）；
* **独立审查回调**：launcher 要求正向交付必须过一道不由模型自证的
  review——本弹头以脊柱验账器（``verify_domain_result``）承担：只看
  交付证据（result/提案装载），不看会话 transcript，与 launcher 的
  「review 只吃 evidence」纪律一致。审查不过＝非零退出、盘上卷交
  collect 侧按验账拒处置；
* **租借型收尾回调**：brief 带 ``resource_grant``，launcher 要求 cleanup；
  本弹头以 :func:`kernel_cleanup` 收割 REAP 标记，collect 终态再兜底检查。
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
    "CONFIG_RESOURCE_REL",
    "ENTRY_NAME",
    "kernel_cleanup",
    "main",
    "packaged_config_path",
    "resolve_config_path",
    "spine_review",
]

ENTRY_NAME = "kernel-agent-entry"
# 换 profile 时的覆盖口（缺省走随包那份，见 resolve_config_path）。
CONFIG_ENV_VAR = "TUNER_KERNEL_AGENT_CONFIG"
# 随包分发的角色配置（相对 resources 包根）
CONFIG_RESOURCE_REL = "agent-sdk.yaml"


async def spine_review(brief: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    """独立审查：脊柱验账器跑 result（含提案装载）——出 approve/reject。

    入：``brief`` 本次调用的契约输入、``result`` agent 交的卷。出：launcher
    认的审查回执（``verdict`` 键）；拒收时带逐字段错误清单。
    """
    from tuner.domains.verify import verify_domain_result

    errors = verify_domain_result(brief, result)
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
    冲突（先收干净，后面再扫到的就是空表）。未提供标记时不做跨进程清理。
    """
    from tuner.executors.domain import ENV_REAP_MARK, reap_by_mark

    from domain_agents.common.model_service.aisbench_cleanup import AISBenchCleanupError
    from domain_agents.common.model_service.manager import cleanup_workspace

    preserve_service = False
    try:
        cleanup_workspace(context.workspace, context.run_root)
    except AISBenchCleanupError:
        preserve_service = True
        raise
    finally:
        mark = os.environ.get(ENV_REAP_MARK, "")
        if mark and not preserve_service:
            reap_by_mark(mark)


def packaged_config_path() -> Path | None:
    """出：随包分发的 agent-sdk.yaml（定位不到为 None）。

    角色配置与提示词随 kernel 包分发（``files("domain_agents.kernel")``），
    装好的环境里恒在场；editable 安装时解析到检出树那份——机器上手工改过
    model 之类的部署面覆盖因此自动生效，不需要再额外指路。
    """
    try:
        from importlib.resources import files

        candidate = files("domain_agents.kernel").joinpath(CONFIG_RESOURCE_REL)
    except (ImportError, ModuleNotFoundError, TypeError):
        return None
    try:
        if candidate.is_file():
            return Path(str(candidate))
    except OSError:
        return None
    return None


def resolve_config_path(cli_value: str | None) -> str:
    """入：``--config`` 的 CLI 值（未传为 None）。出：agent-sdk.yaml 路径。

    解析序＝CLI 显式值 > ``TUNER_KERNEL_AGENT_CONFIG`` 环境变量 > **随包分发
    的那份**。前两者是覆盖口（装机面要换 profile 时用），缺省不需要任何配置
    ——配置文件本身跟着代码走，让每台机器再 export 一次等于凭空加一道装机
    工序，忘了就起不来。三者全缺（包资源都定位不到）才 fail-loud。
    """
    if cli_value:
        return cli_value
    env_value = os.environ.get(CONFIG_ENV_VAR)
    if env_value:
        return env_value
    packaged = packaged_config_path()
    if packaged is not None:
        return str(packaged)
    raise RuntimeError(
        f"{ENTRY_NAME}: 定位不到随包的 {CONFIG_RESOURCE_REL}，且未给 --config／"
        f"{CONFIG_ENV_VAR}——包资源面异常（装机不完整），请核安装体"
    )


def _invoke(args: argparse.Namespace, resume: bool) -> None:
    from domain_agents.kernel.launcher import invoke_kernel

    async def review(context: Any, result: dict[str, Any], check: dict[str, Any]) -> dict[str, Any]:
        return await spine_review(context.brief, result)

    asyncio.run(
        invoke_kernel(
            brief_path=Path(args.brief),
            run_root=Path(args.run_root),
            config_path=Path(resolve_config_path(args.config)),
            run_dir=Path(args.run_root),
            review=review,
            cleanup=kernel_cleanup,
            resume=resume,
        )
    )


def main(argv: list[str] | None = None) -> int:
    """进程入口。出：0＝调起完成且审查过；1＝launcher/审查/契约任一面拒收
    （stderr 带因）；2＝用法错误。卷的收账归 collect，本件不代写不代改。
    """
    parser = argparse.ArgumentParser(
        prog=ENTRY_NAME,
        description="KERNEL 外部 agent 进程启动桥",
    )
    parser.add_argument(
        "--config",
        default=None,
        help=(
            f"agent-sdk.yaml 路径（缺省用随包那份；{CONFIG_ENV_VAR} 可覆盖）"
        ),
    )
    parser.add_argument("--brief", required=True, help="handoff_brief.json 落盘路径")
    parser.add_argument("--run-root", required=True, help="run 目录绝对路径")
    parser.add_argument("--resume", action="store_true", help="从同一工作区最后完整轮次续跑")
    args = parser.parse_args(argv)
    try:
        from .context import KernelContext
        from .lifecycle import run_attempt

        context = KernelContext.load(Path(args.brief), Path(args.run_root))
        return run_attempt(context, lambda resume: _invoke(args, resume), resume=args.resume)
    except Exception as exc:  # noqa: BLE001 - 进程壳：任何失败都转 stderr＋非零退出
        print(f"{ENTRY_NAME}: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
