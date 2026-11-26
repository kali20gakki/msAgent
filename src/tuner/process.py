"""Detached run 的 spawn 与 attach（P4 前半件，被工具瘦身为前置）。

``msagent tuner run`` 把协调器循环挂在 CLI 进程上同步驱动——run 的生命期绑在
启动它的进程上，会话断开 run 即死。detached 起跑把 run 转投子进程：spawn 后
立刻返回，进度经控制态（``tuner status``）与 run 目录日志可查，续跑同样 spawn
``resume``。唯一调用方曾是 facade 工具 ``tuner_run``（起 run 一律 detached，
不把 agent 会话挂死在小时级循环上），facade 随 SB1-5 退役后 ``spawn_detached``
被 CLI ``--detach`` 收编；本模块的活面是探活、暂停请求、停机闸（CLI
pause/stop 与协调器在用）与驱动席位（单驱动守卫：前台路径自登记
``register_driver``＋豁免自己的探活 ``another_driver_alive``，121 双驱动
定谳的修复面——run.pid 此前只有 detach 父侧落，前台×前台互相不可见）。

**子进程自举**：``python -m tuner.bootstrap.app``——用当前解释器跑
同一个 CLI 入口（模块带 ``__main__`` 守卫），不依赖 PATH 上的 console
script，也保证子进程导入的是与本进程同一份安装（升级换脑即换代码这条
纪律的同一面：spawn 出去的 run 与 spawn 它的人跑同一份包）。

**平台差异**：POSIX ``start_new_session=True``（脱离控制组，Ctrl-C 与会话
退出不传导给 run）；Windows ``DETACHED_PROCESS``（无控制台）。stdout/stderr
一律重定向到 run 目录日志——detached 进程没有可继承的终端，不重定向就丢
输出。

**spawn 元数据落盘**（``run.pid`` + ``run.proc.json``）：探活与停机要找的
是"当前持有者"——pid 文件每次 spawn 覆写，历史在事件流与日志里，不在这。
进程判活复用 :mod:`..state.reconcile` 的 ``_pid_alive``（procfs/Linux、
POSIX 信号、Windows OpenProcess 三路径，僵尸判死、不确定判活）——同一
run 里任务租约与孤儿服务用的是同一把尺，不另立第二份。
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

from tuner.state.reconcile import _pid_alive

# 子进程经它自举 CLI（模块带 __main__ 守卫，见模块 docstring）
CLI_MODULE = "tuner.bootstrap.app"

RUN_LOG_NAME = "logs/run.log"
PID_FILE_NAME = "run.pid"
PROC_FILE_NAME = "run.proc.json"
# 协作式暂停的请求文件（CLI 写、协调器在 tick 边界消费）：平台中立、跨进程，
# 不依赖信号能否送达 detached 进程。json 含 pid——请求归属于写它时的持有进程
PAUSE_REQUEST_NAME = "state/pause.request"
# 驱动席位锁文件（前台路径持有，OS 文件锁随进程消亡自动释放）：run.pid 的
# 探活是咨询面（覆盖写有竞窗），锁才是互斥本体——两进程同时到场，后到者
# 拿锁即拒，先到者的 pid 账有没有写都不影响裁决
DRIVER_LOCK_NAME = "run.driver.lock"

__all__ = [
    "CLI_MODULE",
    "SpawnInfo",
    "DRIVER_LOCK_NAME",
    "PID_FILE_NAME",
    "PROC_FILE_NAME",
    "RUN_LOG_NAME",
    "PAUSE_REQUEST_NAME",
    "another_driver_alive",
    "read_pid",
    "read_spawn_info",
    "register_driver",
    "request_pause",
    "run_process_alive",
    "spawn_detached",
    "terminate_run",
]


@dataclass(frozen=True)
class SpawnInfo:
    """一次 detached spawn 的结果（同时落盘为 run.proc.json）。"""

    pid: int
    run_dir: Path
    log_path: Path
    argv: tuple[str, ...]
    started_at: str


def spawn_detached(argv: Sequence[str], *, run_dir: Path) -> SpawnInfo:
    """转投一个 detached 子进程跑 ``argv`` 给出的 tuner 子命令。

    入：``argv`` 不含程序名的子命令与其参数（如 ``("tuner", "run",
    "--model", "x")``）；``run_dir`` run 目录（日志与元数据落这里）。
    出：``SpawnInfo``（进程已起、元数据已落盘）。

    只负责"起进程、留账"，不解读子命令语义——参数组装是调用方的事
    （facade 工具曾是调用方、有自己的口径，随 SB1-5 退役；CLI 直起不经
    本函数），这里拿到的 argv 原样落盘供复盘。
    """
    log_path = run_dir / RUN_LOG_NAME
    log_path.parent.mkdir(parents=True, exist_ok=True)
    full_argv = [sys.executable, "-m", CLI_MODULE, *argv]
    # 日志是 UTF-8 打开的文件，子进程的 stdout 必须按同一编码写：Windows 上
    # 缺省按控制台代码页（如 cp936）编码，拒文里的 ❌ 与中文会触发编码异常
    # 被渲染层吞掉，run.log 落成**零字节**——父侧已打印「已转投后台」，
    # 操作者看到的是「像成功，但日志空白」。显式钉死而不是靠平台默认。
    child_env = {**os.environ, "PYTHONIOENCODING": "utf-8"}

    with log_path.open("a", encoding="utf-8") as log:
        if os.name == "nt":
            proc = subprocess.Popen(  # noqa: S603 - argv 由调用方按 CLI 口径组装
                full_argv,
                stdout=log,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                env=child_env,
                creationflags=(
                    subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
                ),
            )
        else:
            proc = subprocess.Popen(  # noqa: S603 - argv 由调用方按 CLI 口径组装
                full_argv,
                stdout=log,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                env=child_env,
                start_new_session=True,
            )
    info = SpawnInfo(
        pid=proc.pid,
        run_dir=run_dir,
        log_path=log_path,
        argv=tuple(argv),
        started_at=datetime.now(timezone.utc).isoformat(),
    )
    (run_dir / PID_FILE_NAME).write_text(f"{proc.pid}\n", encoding="utf-8")
    (run_dir / PROC_FILE_NAME).write_text(
        json.dumps(
            {
                "pid": info.pid,
                "argv": list(info.argv),
                "started_at": info.started_at,
                "log": str(RUN_LOG_NAME),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return info


def read_spawn_info(run_dir: Path) -> SpawnInfo | None:
    """读最近一次 spawn 的元数据；没 spawn 过（无 run.proc.json）返回 None。

    元数据与 pid 文件是同一次落盘，但读侧各自独立容错：proc 文件缺失不
    影响探活（pid 文件还在就能查），反之亦然。
    """
    proc_file = run_dir / PROC_FILE_NAME
    try:
        data = json.loads(proc_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    pid = data.get("pid")
    if not isinstance(pid, int):
        return None
    argv = tuple(str(a) for a in (data.get("argv") or []))
    return SpawnInfo(
        pid=pid,
        run_dir=run_dir,
        log_path=run_dir / str(data.get("log") or RUN_LOG_NAME),
        argv=argv,
        started_at=str(data.get("started_at") or ""),
    )


def read_pid(run_dir: Path) -> int | None:
    """出：``run.pid`` 记录的当前持有进程号；没有或读不出为 None。"""
    try:
        return int((run_dir / PID_FILE_NAME).read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def run_process_alive(run_dir: Path) -> bool:
    """run 的当前持有进程是否存活（按 run.pid，非"run 是否还在推进"）。

    进程死了不等于 run 完了——正常结束的 run 进程也不在了，推进与结束
    要看控制态（stop_reason）与日志。这个判活只回答"还有进程在跑吗"，
    供 status 区分"运行中 / 已结束 / 成了孤儿账"。
    """
    pid = read_pid(run_dir)
    return pid is not None and _pid_alive(pid)


def another_driver_alive(run_dir: Path) -> int | None:
    """是否有**别的**活进程在驱动本 run（单驱动守卫的咨询面）。

    出：别的活驱动 pid；无（没登记／登记的是自己／登记的已死）为 None。
    豁免自己是硬需求：detach 两段式的子进程回前台路径时，run.pid 已被
    父侧写成它自己的 pid——不豁免会自拒（守护自己的门）。
    """
    pid = read_pid(run_dir)
    if pid is None or pid == os.getpid():
        return None
    return pid if _pid_alive(pid) else None


def register_driver(run_dir: Path) -> None:
    """把当前进程登记为 run 驱动（run.pid＋run.proc.json，覆盖写）。

    前台路径此前不落 pid 账（只有 ``--detach`` 父侧落）——两次前台 resume
    互相看不见，探活守卫对"前台×前台"双驱动全盲（121 定谳：第二发 resume
    直进循环，双写同一控制态）。登记后 stop/status/后继 resume 都看得见
    前台驱动。账面与 ``spawn_detached`` 同形（pid 文件每次覆盖写，历史在
    事件流与日志里）；进程退出不回收（死 pid 对探活自然失效）。
    """
    (run_dir / PID_FILE_NAME).write_text(f"{os.getpid()}\n", encoding="utf-8")
    (run_dir / PROC_FILE_NAME).write_text(
        json.dumps(
            {
                "pid": os.getpid(),
                "argv": list(sys.argv),
                "started_at": datetime.now(timezone.utc).isoformat(),
                "log": str(RUN_LOG_NAME),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def request_pause(run_dir: Path, pid: int) -> Path:
    """落一个暂停请求，出：请求文件路径。

    入：``pid`` 请求归属的持有进程号（CLI 侧取 ``run.pid`` 当时的值）。
    协调器在 tick 边界见到请求即优雅停泊（stop_reason=paused）并消费文件；
    **pid 对不上当前进程的请求视为死进程遗留**，被下一个 run/resume 收尸——
    于是「CLI 探活后进程恰好死亡」的竞态窗口里，resume 不会被旧请求绊住。
    """
    path = run_dir / PAUSE_REQUEST_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {"pid": pid, "requested_at": datetime.now(timezone.utc).isoformat()},
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def terminate_run(run_dir: Path, *, grace_seconds: float = 10.0) -> bool:
    """请求持有进程停止：先温和后强杀，返回停止时是否已确认死。

    这是给人与 CLI ``stop`` 子命令用的紧急闸——detached 进程没有可继承的
    终端，Ctrl-C 到不了它，没有这条路就只剩 kill -9（历史注：工具瘦身设计
    表上 facade 只有 run/status/approve 三件、不含停机，故停机闸只落在
    CLI 面；facade 已随 SB1-5 退役）。

    POSIX 走 SIGTERM（触发协调器 ``StopRequested`` 落账停机——见
    ``tuner/graceful_stop.py`` 与 ``Coordinator._stop_gracefully``：落账
    stopped＋统一收队＋停服＋放租约；宽限窗要盖得住该收口的时长预算）再
    宽限、SIGKILL 兜底；Windows 对非子进程没有温和信号，直接
    ``TerminateProcess``——平台不对称如实记录，不假装优雅。
    """
    try:
        pid = int((run_dir / PID_FILE_NAME).read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return True  # 没有 pid 账可停，视为无事可做

    if not _pid_alive(pid):
        return True
    if os.name == "nt":
        return _terminate_windows(pid)
    os.kill(pid, signal.SIGTERM)
    deadline = time.monotonic() + grace_seconds
    while time.monotonic() < deadline:
        if not _pid_alive(pid):
            return True
        time.sleep(0.2)
    os.kill(pid, signal.SIGKILL)  # type: ignore[attr-defined]  # POSIX 分支专属
    time.sleep(0.5)
    return not _pid_alive(pid)


def _terminate_windows(pid: int) -> bool:
    """Windows 停机路径：``OpenProcess`` + ``TerminateProcess``。"""
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        # PROCESS_TERMINATE(0x1)；同步终止，无需等待句柄
        handle = kernel32.OpenProcess(0x1, False, pid)
        if not handle:
            return not _pid_alive(pid)
        try:
            kernel32.TerminateProcess(handle, 1)
        finally:
            kernel32.CloseHandle(handle)
    except Exception:
        return False
    time.sleep(0.5)
    return not _pid_alive(pid)
