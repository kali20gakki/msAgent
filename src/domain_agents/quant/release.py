"""交卷前的资源释放：先停服务，再发布 result。

接入指南 §3.2 的硬顺序是「先完成资源释放，再发布 result」：普通域一旦出现
result，编排器就可能收账并回收进程，此后继续跑实验或补证据都不安全。本模块把
这条纪律落成两件可执行的事：

- :func:`check_released`：``mapping result`` 发布正结果前的门。回执缺席、服务
  记录为空、或任何一条没标 ``stopped``，都拒绝写 result。
- :func:`release_workspace`：``entry`` 的 ``finally`` 兜底。
  ``evidence/model-service`` 注册表在场时调 tuner 的 ``cleanup_workspace``；
  否则扫描 ``evidence/workflow/aisbench/dispatch/*/top_input.json``，对仍有
  ``service.json`` 且未确认释放的 ``deploy_and_eval`` 任务，用该任务自己的
  ``control.json`` 调 ``stop_owned``。不按名字猜 PID、不 kill 未记录的服务。

回执由代理在停掉本次起的服务后写 ``work/release.json``：

```json
{
  "checked_at": "2026-11-22T08:00:00Z",
  "services": [
    {
      "name": "vllm-quant-eval",
      "endpoint": "127.0.0.1:8007",
      "pid": 12345,
      "state": "stopped",
      "evidence": "npu-smi info 不再列出该 pid；端口 8007 已释放"
    }
  ]
}
```

``state`` 只认 ``stopped``。缺字段不等于停止，按未确认处理。
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

__all__ = [
    "RECEIPT_REL",
    "check_released",
    "load_receipt",
    "receipt_path",
    "release_workspace",
]

# 回执路径（相对 workspace_dir）——写死在这里，mapping 与 entry 共用一份。
RECEIPT_REL = "work/release.json"

_SERVICE_KEYS = frozenset({"name", "endpoint", "pid", "state", "evidence"})
_STOPPED = "stopped"


def receipt_path(workspace: Path) -> Path:
    """入：本次工作区。出：释放回执的绝对路径。"""
    return Path(workspace) / RECEIPT_REL


def load_receipt(workspace: Path) -> dict[str, Any] | None:
    """出：回执对象；文件不在或读不出＝None（调用方按未确认处理）。"""
    path = receipt_path(workspace)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def check_released(workspace: Path) -> list[str]:
    """出：阻止发布的问题列表；空＝可以写 result。

    只认回执里的 ``state="stopped"``。服务名单为空也算问题——量化跑过评测就
    一定起过服务，没有记录说明回执没按实际写，不能当成「无事发生」。
    """
    path = receipt_path(workspace)
    if not path.is_file():
        return [f"缺 {RECEIPT_REL}：发布正结果前必须先停服务并写回执"]

    receipt = load_receipt(workspace)
    if receipt is None:
        return [f"{RECEIPT_REL} 读不出或不是对象"]

    services = receipt.get("services")
    if not isinstance(services, list) or not services:
        return [f"{RECEIPT_REL} 的 services 应为非空列表（起了几个服务就记几条）"]

    problems: list[str] = []
    for index, service in enumerate(services):
        where = f"services[{index}]"
        if not isinstance(service, dict):
            problems.append(f"{where} 应为对象")
            continue
        unknown = set(service) - _SERVICE_KEYS
        if unknown:
            problems.append(f"{where} 有表外键：{sorted(unknown)}")
        name = service.get("name")
        if not isinstance(name, str) or not name.strip():
            problems.append(f"{where}.name 缺（服务的可核对标识）")
            name = where
        if service.get("state") != _STOPPED:
            problems.append(
                f"{name} 未确认停止（state={service.get('state')!r}，只认 "
                f"{_STOPPED!r}）"
            )
        pid = service.get("pid")
        if pid is not None and (
            isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0
        ):
            problems.append(f"{name}.pid 应为正整数或省略，实际为 {pid!r}")
    return problems


def _read_object(path: Path) -> dict[str, Any] | None:
    """出：普通文件里的 JSON 对象；软链接、缺席或坏件＝None。"""
    if path.is_symlink() or not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _confirmed_released(runtime: Path, service: dict[str, Any]) -> bool:
    """出：运行根已经记下释放。服务记录还在也不再调 stop。"""
    state = _read_object(runtime / "state.json")
    if isinstance(state, dict) and state.get("state") == "RELEASED":
        return True
    receipt = _read_object(runtime / "tuner-release-confirmed.json")
    return (
        isinstance(receipt, dict)
        and receipt.get("task_state") == "RELEASED"
        and receipt.get("service_id") == service.get("service_id")
    )


def _stop_dispatch(top_path: Path, stop_owned: Any) -> list[str]:
    """出：这一张 ``deploy_and_eval`` 工单的释放问题；其他动作跳过。"""
    if top_path.is_symlink():
        return [f"派单是软链接，不跟随：{top_path}"]
    top = _read_object(top_path)
    if top is None:
        return [f"派单读不出：{top_path}"]
    task = top.get("task") if isinstance(top.get("task"), dict) else {}
    if task.get("action") != "deploy_and_eval":
        return []
    task_id = task.get("id")
    nodes = top.get("nodes") if isinstance(top.get("nodes"), dict) else {}
    control = nodes.get(task.get("control_node"))
    deliverables = top.get("deliverables") if isinstance(top.get("deliverables"), dict) else {}
    local_dir = deliverables.get("local_dir")
    allowed = control.get("allowed_root") if isinstance(control, dict) else None
    if not isinstance(task_id, str) or not task_id or not isinstance(allowed, str) or not allowed:
        return [f"派单缺 task.id 或控制节点 allowed_root：{top_path}"]
    if not isinstance(local_dir, str) or not local_dir:
        return [f"派单缺 deliverables.local_dir：{top_path}"]
    runtime = Path(allowed) / task_id
    if runtime.is_symlink():
        return [f"运行根是软链接，不跟随：{runtime}"]
    service_path = runtime / "service.json"
    if not service_path.exists():
        return []
    service = _read_object(service_path)
    if service is None:
        return [f"service.json 读不出：{service_path}"]
    if _confirmed_released(runtime, service):
        return []
    config = Path(local_dir) / task_id / "control.json"
    if config.is_symlink() or not config.is_file():
        return [f"未释放任务缺 control.json：{config}"]
    try:
        stop_owned(runtime, service, config=config)
    except (OSError, KeyError, TypeError, ValueError, subprocess.SubprocessError) as exc:
        return [f"AISBench 释放未完成（{task_id}）：{exc}"]
    return []


def _release_aisbench(workspace: Path) -> list[str]:
    """出：按 quant 自己的派单释放仍在跑的 AISBench 服务。

    只认 ``dispatch/*/top_input.json``。
    """
    dispatch = workspace / "evidence" / "workflow" / "aisbench" / "dispatch"
    if not dispatch.exists():
        return []
    if dispatch.is_symlink() or not dispatch.is_dir():
        return [f"aisbench 派单目录不可用：{dispatch}"]
    try:
        from tuner.resources.aisbench_release import stop_owned
    except ImportError as exc:  # pragma: no cover - 装机缺依赖时
        return [f"导入 AISBench 释放器失败：{exc}"]
    problems: list[str] = []
    for top_path in sorted(dispatch.glob("*/top_input.json")):
        problems.extend(_stop_dispatch(top_path, stop_owned))
    return problems


def release_workspace(workspace: Path) -> list[str]:
    """出：兜底释放的问题列表；空＝没发现问题。

    只做有据可查的事：

    1. ``workspace/evidence/model-service`` 注册表在场 → 调 tuner 的
       ``cleanup_workspace``（旧的共享 model_service 部署）；
    2. 否则按 aisbench 派单调 ``stop_owned``；
    3. 有回执就核对。缺回执只报告，不猜测性杀进程。
    """
    workspace = Path(workspace)
    problems: list[str] = []

    registry = workspace / "evidence" / "model-service"
    if registry.exists():
        try:
            from domain_agents.common.model_service.manager import (
                cleanup_workspace,
            )
        except ImportError as exc:  # pragma: no cover - 装机缺依赖时
            problems.append(f"model-service 注册表在场但导入清理器失败：{exc}")
        else:
            try:
                cleanup_workspace(workspace)
            except (OSError, ValueError) as exc:
                problems.append(f"model-service 清理未完成：{exc}")
            return problems

    problems.extend(_release_aisbench(workspace))
    # 没有注册表也没有回执＝本次没起过服务（或负结果提前退出），不算问题；
    # 有回执就核对一遍，把「写了但没停干净」报出来。
    if receipt_path(workspace).is_file():
        problems.extend(check_released(workspace))
    return problems
