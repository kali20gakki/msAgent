"""域 agent 的 Agent SDK 启动器（登记表 argv 模板的目标）。

读 brief、调起配置中的角色，并比对结构化输出与盘上的交卷文件。
配置缺省用随包分发的那份；--config 与 TUNER_DOMAIN_AGENT_CONFIG 是换
profile 的覆盖口。登记表无需包含机器绝对路径。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from domain_agents.common.agent_sdk.sdk import AgentSDK
from tuner.domains.handoff import validate_domain_brief

__all__ = [
    "build_prompt",
    "main",
    "resolve_config_path",
]

ENTRY_NAME = "sdk-entry"
# 换 profile 时的覆盖口（缺省走随包那份）
CONFIG_ENV_VAR = "TUNER_DOMAIN_AGENT_CONFIG"
CONFIG_RESOURCE_REL = "agent-sdk.yaml"


def resolve_config_path(cli_value: str | None) -> Path:
    """出：角色配置路径。

    解析序＝``--config`` 显式值 → ``TUNER_DOMAIN_AGENT_CONFIG`` 环境变量 →
    随包分发的 kernel 包 ``agent-sdk.yaml``（现役唯一角色配置）。配置随代码
    走，故缺省零配置；前两者是换 profile 的覆盖口。三者全缺才拒绝启动。
    """
    value = cli_value or os.environ.get(CONFIG_ENV_VAR)
    if value:
        return Path(value)
    try:
        from importlib.resources import files

        packaged = files("domain_agents.kernel").joinpath(CONFIG_RESOURCE_REL)
        if packaged.is_file():
            return Path(str(packaged))
    except (ImportError, ModuleNotFoundError, TypeError, OSError):
        pass
    raise ValueError(f"定位不到随包的 {CONFIG_RESOURCE_REL}，且未给 --config／{CONFIG_ENV_VAR}")


# spawn 注入面（executors/domain.py 的 spawn_env_table）：REAP 标＝本次
# 发车的收割标记；SDK 会话不再按域租约设置执行时限。
ENV_REAP_MARK = "TUNER_DOMAIN_REAP_MARK"


class _BadBrief(Exception):
    """brief 不可用（读不出/关键面缺失/词表不过）——与确定性桩同款 fail-closed 形。"""


def _load_brief(brief_path: Path) -> dict[str, Any]:
    """Read the handoff. Schema diagnostics are advisory."""
    try:
        brief = json.loads(brief_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise _BadBrief(f"{brief_path} 读不出（{exc}）") from exc
    if not isinstance(brief, dict):
        raise _BadBrief("brief 顶层非对象")
    errors = validate_domain_brief(brief, path=str(brief_path))
    if errors:
        detail = "；".join(f"{error.path}.{error.field}：{error.message}" for error in errors[:5])
        more = f"（另有 {len(errors) - 5} 处）" if len(errors) > 5 else ""
        print(f"{ENTRY_NAME}: brief warning: {detail}{more}", file=sys.stderr)
    process = brief.get("process")
    if (
        not isinstance(process, dict)
        or not str(process.get("workspace_dir") or "").strip()
        or not str(process.get("result_path") or "").strip()
    ):
        raise _BadBrief("brief.process.workspace_dir/result_path 缺席——工作区布局是交付前提")
    if not str(brief.get("brief_id") or "").strip():
        raise _BadBrief("brief.brief_id 缺席——对账键不齐")
    return brief


def _run_root(brief_path: Path, brief: dict[str, Any]) -> Path:
    """出：run 根——自 brief 落盘位沿目录树上行找 run_id 同名目录。"""
    run_id = str(brief.get("run_id") or "").strip()
    if not run_id:
        raise _BadBrief("brief.run_id 缺席——run 根无从定位")
    for ancestor in brief_path.resolve().parents:
        if ancestor.name == run_id:
            return ancestor
    raise _BadBrief(f"自 brief 路径上行找不到 run_id 同名目录（{run_id}）——工作区布局约定被破坏")


def _within(root: Path, candidate: Path) -> bool:
    """出：candidate 解析后是否落在 root 内（含相等）。"""
    try:
        Path(candidate).resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


def _prompt_brief(brief: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of brief for prompt rendering, omitting default 4h limits when no time budget is set."""
    import copy

    prompt_brief = copy.deepcopy(brief)
    process = prompt_brief.get("process")
    if isinstance(process, dict):
        budget_control = process.get("budget_control")
        has_deadline = (
            process.get("time_budget") is not None
            or (isinstance(budget_control, dict) and budget_control.get("deadline_epoch") is not None)
        )
        if not has_deadline:
            process.pop("deadline_wall_clock_s", None)
            grant = prompt_brief.get("resource_grant")
            if isinstance(grant, dict):
                grant.pop("lease_window_s", None)
    return prompt_brief


def build_prompt(brief: dict[str, Any]) -> str:
    """出：调起 prompt＝brief 全文 JSON＋指路段（只指路，不增删事实）。"""
    process = brief.get("process") or {}
    read_only = process.get("read_only_paths") or []
    lines = [
        "你是本轮的域代理。委任状（handoff_brief）全文如下，全部事实以它为准：",
        "",
        "```json",
        json.dumps(_prompt_brief(brief), ensure_ascii=False, indent=2),
        "```",
        "",
        "指路（不增删事实）：",
        f"- 工作目录（workspace）：{process.get('workspace_dir')}",
        f"- 交卷路径（result_path）：{process.get('result_path')}——result.json 写到这里，这是唯一交卷路径",
        "- 身份回声：result 的 identity_echo 逐键回声 brief.identity 的对应面",
        f"- 只读面（read_only_paths）：{json.dumps(read_only, ensure_ascii=False)}",
        "- 域业务态（completed/partial/exhausted/needs_input/failed）写在"
        " result.status；内部迭代逐条进 iteration_log（路径制）",
    ]
    return "\n".join(lines)


def _invoke_role(
    *,
    config_path: Path,
    role_id: str,
    prompt: str,
    brief: dict[str, Any],
    run_root: Path,
    workspace: Path,
    invocation_id: str,
    timeout_sec: float | None,
    progress_store=None,
    cooperative_budget: bool = False,
    reap_mark: str = "",
) -> Any:
    """出：AgentResult（同步壳包 asyncio——单发进程，无并发语义）。"""

    budget = (brief.get("process") or {}).get("budget") or {}
    max_turns = budget.get("max_turns")

    async def _run() -> Any:
        watcher = None
        registry = None
        stop_dog = None
        if progress_store is not None:
            from domain_agents.optix.progress import tool_registry, watch

            registry = tool_registry(progress_store)
            watcher = asyncio.create_task(watch(progress_store))

        async def _token_stop_watchdog(sdk):
            """停牌梯的 entry 侧(梯2):轮询本工作区的
            token_stop.json(reap_mark 锚定),见标记即 interrupt 根会话。

            SDK 控制通道中断(收口 aborted_streaming,平台一致);
            中断后 SDK 正常收尾走既有 finally 链——meter 自累计账封盘,
            豁免由编排器侧 stopped-by.json 承担。轮询 2.5s(编排器侧宽限窗
            60s 的零头,给 interrupt 留足生效余量)。fail-soft:狗挂了不碰
            执行主路径,硬梯背书还在。
            """
            from tuner import token_stop

            invocation = None

            def _capture(state):
                nonlocal invocation
                invocation = state

            sdk.on_invocation = _capture
            try:
                while True:
                    await asyncio.sleep(2.5)
                    marker = token_stop.read_stop(workspace, reap_mark)
                    if marker is None or invocation is None:
                        continue
                    await invocation.interrupt()
                    return  # 中断已发,SDK 收口链自己走完
            except asyncio.CancelledError:
                pass

        try:
            async with AgentSDK(config_path=config_path) as sdk:
                stop_dog = asyncio.create_task(_token_stop_watchdog(sdk))
                return await sdk.run_role(
                    role_id,
                    prompt=prompt,
                    workspace=workspace,
                    run_dir=run_root,
                    run_id=str(brief["run_id"]),
                    invocation_id=invocation_id,
                    tool_registry=registry,
                    approval_policy="approve",
                    timeout_sec=timeout_sec,
                    max_turns=max_turns if isinstance(max_turns, int) else None,
                    cooperative_budget=cooperative_budget,
                )
        finally:
            if stop_dog is not None:
                stop_dog.cancel()
                try:
                    await stop_dog
                except (asyncio.CancelledError, Exception):  # noqa: BLE001
                    pass
            if watcher is not None:
                watcher.cancel()
                try:
                    await watcher
                except asyncio.CancelledError:
                    pass
                except Exception:
                    import logging

                    logging.getLogger(__name__).exception("OptiX observation stopped unexpectedly")

    return asyncio.run(_run())


def main(argv: list[str] | None = None, *, cooperative_budget: bool = False) -> int:
    """启动器入口（``python -m … [--config <yml>] --role <id> <brief>``）。

    出：0＝调起完成且对账过；1＝调起未完成或域违约（不写不删任何卷）；
    2＝用法/brief 不可用（与确定性桩同款 fail-closed 形）。
    """
    parser = argparse.ArgumentParser(
        prog=ENTRY_NAME,
        description="域插件 Agent SDK 启动器（argv 模板换弹目标）",
    )
    parser.add_argument(
        "--config",
        default=None,
        help=f"agent-sdk.yml 路径（缺省从 {CONFIG_ENV_VAR} 环境变量读取）",
    )
    parser.add_argument("--role", required=True, help="YAML 角色 id（与槽位一一对应）")
    parser.add_argument(
        "brief",
        help="handoff_brief.json 落盘路径（argv 模板 {brief} 替换位）",
    )
    args = parser.parse_args(argv)
    try:
        config_path = resolve_config_path(args.config)
    except ValueError as exc:
        print(f"{ENTRY_NAME}: {exc}", file=sys.stderr)
        return 2

    brief_path = Path(args.brief)
    try:
        brief = _load_brief(brief_path)
        run_root = _run_root(brief_path, brief)
    except _BadBrief as exc:
        print(f"{ENTRY_NAME}: brief 不可用：{exc}", file=sys.stderr)
        return 2

    workspace = Path(str(brief["process"]["workspace_dir"]))
    result_path = Path(str(brief["process"]["result_path"]))
    for label, candidate in (("workspace", workspace), ("result_path", result_path)):
        if not _within(run_root, candidate):
            print(
                f"{ENTRY_NAME}: {label} 指到 run 根之外（{candidate}）——注册面或 brief 被污染，拒绝执行",
                file=sys.stderr,
            )
            return 2

    reap_mark = (os.environ.get(ENV_REAP_MARK) or "").strip()
    if not reap_mark:
        print(
            f"{ENTRY_NAME}: 环境缺 {ENV_REAP_MARK}（spawn 注入面）——invocation_id 无从构造",
            file=sys.stderr,
        )
        return 2
    # brief_id 前缀保审计可读；REAP 标保每次发车唯一（同轮重发车不撞
    # trace 目录）
    invocation_id = f"{brief['brief_id']}:{reap_mark}"

    progress_store = None
    progress_stop = None
    if brief.get("domain") == "hyperparam":
        import threading
        from domain_agents.optix.progress import create_store

        candidate_store = create_store(brief, workspace, invocation_id)
        progress_store = candidate_store
        progress_store.safe(progress_store.initialize)
        progress_store.safe(lambda: progress_store.lifecycle("running"))
        progress_stop = threading.Event()

        def heartbeat():
            while not progress_stop.wait(10):
                progress_store.safe(lambda: progress_store.mutate(lambda state: None, heartbeat=True))

        threading.Thread(target=heartbeat, name="optix-progress-heartbeat", daemon=True).start()

    def progress_finish(status, *, domain_status=None, error=None, delivery_check=None):
        if progress_stop is not None:
            progress_stop.set()
        if progress_store is not None:

            def update(state):
                state["domain_status"] = domain_status
                state["finalization"]["delivery_check"] = delivery_check or (
                    "completed" if status == "completed" else "failed"
                )

            progress_store.safe(lambda: progress_store.mutate(update))
            progress_store.safe(lambda: progress_store.lifecycle(status, error=error))

    try:
        try:
            result = _invoke_role(
                config_path=config_path,
                role_id=args.role,
                prompt=build_prompt(brief),
                brief=brief,
                run_root=run_root,
                workspace=workspace,
                invocation_id=invocation_id,
                timeout_sec=None,
                progress_store=progress_store,
                cooperative_budget=cooperative_budget,
                reap_mark=reap_mark,
            )
        finally:
            if progress_store is not None:
                progress_store.safe(lambda: progress_store.lifecycle("finalizing"))
                progress_store.safe(
                    lambda: progress_store.mutate(lambda state: state["finalization"].update(cleanup="running"))
                )
            cleanup_state = "completed"
            if brief.get("domain") == "hyperparam":
                from domain_agents.common.model_service.manager import cleanup_workspace
                from domain_agents.optix.aisbench import recover_trials
                from domain_agents.optix.cleanup import check_legacy_cleanup

                # Recovery reads trial metadata. A stale trial must not prevent
                # the service manager from releasing the other deployments.
                try:
                    recover_trials(workspace, run_root)
                except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError) as exc:
                    print(f"{ENTRY_NAME}: OptiX 试验恢复告警，继续按部署记录清理：{exc}", file=sys.stderr)
                for action, arguments in (
                    (cleanup_workspace, (workspace, run_root)),
                    (check_legacy_cleanup, (workspace,)),
                ):
                    try:
                        action(*arguments)
                    except Exception as exc:
                        cleanup_state = "failed"
                        print(f"{ENTRY_NAME}: OptiX 清理未确认，继续收账：{exc}", file=sys.stderr)
            if progress_store is not None:
                progress_store.safe(
                    lambda: progress_store.mutate(lambda state: state["finalization"].update(cleanup=cleanup_state))
                )
    except BaseException as exc:
        if progress_store is not None:

            def mark_cleanup_if_running(state):
                if state["finalization"]["cleanup"] == "running":
                    state["finalization"]["cleanup"] = "failed"

            progress_store.safe(lambda: progress_store.mutate(mark_cleanup_if_running))
        progress_finish(
            "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
            error={"type": type(exc).__name__, "message": str(exc)},
        )
        raise

    if result.status != "completed":
        progress_finish(result.status if result.status in {"timed_out", "cancelled"} else "failed")
        # SDK 可能在角色写完临时结果后才报告超时或取消。保留该文件供排查，
        # 避免父进程仅凭文件在场就采用这次未完成的交付。
        if result_path.is_file():
            try:
                result_path.rename(result_path.with_name(f"{result_path.name}.rejected-{time.time_ns()}"))
            except OSError as exc:
                print(f"{ENTRY_NAME}: 未能隔离未完成的交付：{exc}", file=sys.stderr)
        summary = json.dumps(
            {
                "role": result.role_id,
                "status": result.status,
                "error": result.error,
            },
            ensure_ascii=False,
        )
        print(f"{ENTRY_NAME}: 调起未完成：{summary}", file=sys.stderr)
        return 1

    if not result_path.is_file():
        progress_finish("failed")
        print(
            f"{ENTRY_NAME}: 调起完成但交卷缺席：{result_path}",
            file=sys.stderr,
        )
        return 1
    try:
        on_disk = json.loads(result_path.read_bytes())
    except (OSError, ValueError, RecursionError) as exc:
        progress_finish("failed")
        print(
            f"{ENTRY_NAME}: 交卷不可读（{exc}）：{result_path}",
            file=sys.stderr,
        )
        return 1
    if on_disk != result.data:
        print(f"{ENTRY_NAME}: warning: SDK 声明与盘上交卷不一致，按 {result_path} 收账", file=sys.stderr)
    if progress_store is not None:
        from tuner.domains.result import delivery_status
        domain_status = delivery_status(on_disk) if isinstance(on_disk, dict) else None
        progress_finish("completed", domain_status=domain_status,
                        delivery_check="completed" if domain_status else "failed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
