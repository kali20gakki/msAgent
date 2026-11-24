"""SIGTERM/SIGINT 落账停机的信号面（停机收队统一化 v2 档 1）。

POSIX 上把 SIGTERM/SIGINT 翻译成 ``StopRequested``（BaseException——任务层
``except Exception`` 不许吞），协调器 ``Coordinator.run`` 收口为 ``stopped``
（落账＋收队＋停服＋放租约，见 ``Coordinator._stop_gracefully``）。

Windows 对非子进程没有温和信号可发，本模块不装（``install()`` 返回 False），
行为退回现状——平台不对称如实记录（process.py 同款立场）。

逃生门（不变式 5）：handler 首次触发即把 **两个** 信号都还原 ``SIG_DFL``——
任意第二击＝立即硬死。只还原本次信号会让「SIGTERM 收尾中按 Ctrl+C」变成在
except 块内部二次抛 BaseException 冒穿 ``run()``：既非宣称的立即硬死，也无
任何记账，是未定义形态。
"""

from __future__ import annotations

import os
import signal
from typing import Any

__all__ = ["StopRequested", "install", "uninstall"]


class StopRequested(BaseException):
    """停机请求（信号面抛出）。

    BaseException 而非 Exception：这是「人/停机闸要求停」的意志，任何任务层
    的 ``except Exception`` 都不许把它吞成一次普通失败——吞掉它等于把停机请求
    变成崩溃收口（reason=crashed），账面撒谎。
    """

    def __init__(self, signum: int) -> None:
        super().__init__(signum)
        self.signum = signum


# install 前各信号的原 handler，uninstall 时还原（follow 同款纪律）。
_previous: dict[int, Any] = {}


def install() -> bool:
    """注册 SIGTERM/SIGINT → raise StopRequested。出：是否装上。

    Windows 一律不装（无温和信号）；POSIX 非主线程 ``signal.signal`` 抛
    ValueError，同样不装——两种形态都返回 False、行为退回现状。步 0 之后
    生产路径必在主线程，False 只是测试面与异常环境的保险而非常态。
    """
    if os.name == "nt":
        return False
    if not isinstance(getattr(signal, "SIGTERM", None), signal.Signals):
        return False

    def _raise(signum, _frame):  # pragma: no cover - 信号回调体，测试经注册表钉
        # 逃生门先行：首次触发即把两个信号都还原 SIG_DFL，任意第二击＝硬死
        for name in ("SIGTERM", "SIGINT"):
            try:
                signal.signal(getattr(signal, name), signal.SIG_DFL)
            except (ValueError, OSError, AttributeError):
                pass
        raise StopRequested(signum)

    for name in ("SIGTERM", "SIGINT"):
        signum = getattr(signal, name)
        try:
            _previous[signum] = signal.signal(signum, _raise)
        except (ValueError, OSError):
            continue
    installed = bool(_previous)
    if not installed:
        _previous.clear()
    return installed


def uninstall() -> None:
    """还原 install 前的 handler（幂等；没装过则无操作）。"""
    for signum, handler in _previous.items():
        try:
            signal.signal(signum, handler)
        except (ValueError, OSError, TypeError):
            pass
    _previous.clear()
