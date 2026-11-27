"""按 AISBench 的进程标记收队——与 ``deploy_eval_v2.existing_container_node.STOP_SCRIPT`` 同一判据。

AISBench 在 borrowed container 里起服时（``SelfContainerNode.start_service`` /
``ExistingContainerNode.start_service``），给服务脚本的进程组 leader 打
``BENCH_TASK_ID=<task_id>`` 环境标记；它的释放逻辑就靠这个标记认领进程组：

* **只认 leader**：vLLM worker 子进程会丢掉这个环境变量，所以不能要求组内每个
  成员都带标记，否则会漏掉真正的组、误报「不存在」；
* **只杀本任务的组**：组 leader 的 ``/proc/<pid>/environ`` 含标记才算本任务的，
  容器里其他进程一律不碰；
* **收队后再核一遍**：leader 退出后子进程可能成孤儿，按组号复查存活。

AISBench 那段是嵌在字串里的 shell 脚本（要经 ``docker exec``/子进程送到容器
里执行），没法直接 import；本模块是它的 Python 复刻，判据逐条对应。**不在
Windows 上跑**（无 ``/proc``），非 POSIX 直接返回「没找到」。
"""

from __future__ import annotations

import os
import signal
import sys
import time
from pathlib import Path

__all__ = [
    "MARKER",
    "marked_groups",
    "stop_marked_groups",
]

# 与 AISBench existing_container_node.MARKER 同名——两处由契约测试钉住。
MARKER = "BENCH_TASK_ID"


def _process_group_leaders() -> dict[int, int]:
    """出：``{pid: pgid}``——当前所有非僵尸、且自身为组 leader 的进程。"""
    leaders: dict[int, int] = {}
    if not Path("/proc").is_dir():
        return leaders
    for entry in Path("/proc").iterdir():
        if not entry.name.isdecimal():
            continue
        try:
            pid = int(entry.name)
            stat = (entry / "stat").read_bytes().rsplit(b")", 1)[1].split()
            if stat[0] == b"Z":
                continue
            pgid = int(stat[2])
        except (OSError, IndexError, ValueError):
            continue
        if pid == pgid and pid > 1:
            leaders[pid] = pgid
    return leaders


def _has_marker(pid: int, task_id: str) -> bool:
    """出：进程 ``pid`` 的环境里是否带 ``BENCH_TASK_ID=<task_id>``。"""
    try:
        environ = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
    except OSError:
        return False
    return f"{MARKER}={task_id}".encode() in environ


def _group_alive(pgid: int) -> bool:
    """出：进程组 ``pgid`` 里是否还有非僵尸成员。"""
    if not Path("/proc").is_dir():
        return False
    for entry in Path("/proc").iterdir():
        if not entry.name.isdecimal():
            continue
        try:
            stat = (entry / "stat").read_bytes().rsplit(b")", 1)[1].split()
            if stat[0] != b"Z" and int(stat[2]) == pgid:
                return True
        except (OSError, IndexError, ValueError):
            continue
    return False


def marked_groups(task_id: str) -> set[int]:
    """出：本任务（``task_id``）起的所有进程组号——leader 带标记的那些。"""
    return {pgid for pid, pgid in _process_group_leaders().items() if _has_marker(pid, task_id)}


def stop_marked_groups(task_id: str, grace: float = 30.0) -> bool:
    """收掉本任务的所有进程组；返回是否找到了带标记的组。

    先 SIGTERM 整组、等 ``grace`` 秒，仍存活则 SIGKILL。与 AISBench 一样
    **不按 argv/进程名匹配**——本仓有实战事故：one-shot 任务的命令行里含
    "vllm" 字样，模式扫杀会杀到 agent 自己。
    """
    if sys.platform != "linux":
        return False
    targets = marked_groups(task_id)
    if not targets:
        return False

    def _signal(signum: int) -> None:
        for pgid in list(targets):
            try:
                os.killpg(pgid, signum)
            except OSError:
                pass

    _signal(signal.SIGTERM)
    deadline = time.monotonic() + max(0.1, grace)
    while time.monotonic() < deadline:
        targets = {pgid for pgid in targets if _group_alive(pgid)}
        if not targets:
            return True
        time.sleep(0.2)
    _signal(signal.SIGKILL)
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        targets = {pgid for pgid in targets if _group_alive(pgid)}
        if not targets:
            return True
        time.sleep(0.1)
    return True
