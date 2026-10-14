"""对自身推理服务的 HTTP 调用。

两个用途：轮询服务是否就绪（GET ``/v1/models``），以及划定采集窗口
（POST ``/start_profile`` 与 ``/stop_profile``）。原流程中这两件事由代理执行
``curl`` 完成，此处改为在进程内发起，以便把状态码直接作为判定依据，并在测试中
以假实现替换。

两个函数都不抛异常：连接失败、超时、服务返回错误码都归一化为返回值。调用方据
返回值决定重试还是判失败——网络异常在服务启动阶段属常态，不是程序错误。

仅用于访问本 run 自己拉起的服务，地址来自已解析配置，不接受外部输入。
"""

from __future__ import annotations

import urllib.error
import urllib.request

__all__ = ["get_ok", "post_status"]

DEFAULT_TIMEOUT_SEC = 30.0


def get_ok(url: str, timeout_sec: float = 5.0) -> bool:
    """入：``url`` 目标地址、``timeout_sec`` 超时秒数。
    出：是否返回 200。连接失败或超时返回 False——服务加载模型期间连不上属正常。
    """
    try:
        with urllib.request.urlopen(url, timeout=timeout_sec) as response:  # noqa: S310
            return bool(response.status == 200)
    except (urllib.error.URLError, OSError, TimeoutError):
        return False


def post_status(url: str, timeout_sec: float = DEFAULT_TIMEOUT_SEC) -> int:
    """入：``url`` 目标地址、``timeout_sec`` 超时秒数。
    出：HTTP 状态码；连接失败或超时返回 0。

    错误码按原值返回而非转为异常：采集起止请求的状态码需要原样记入任务结果，
    便于区分"服务不支持该端点"（404）与"采集已在进行中"（400）等情形。
    """
    request = urllib.request.Request(url, data=b"", method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout_sec) as response:  # noqa: S310
            return int(response.status)
    except urllib.error.HTTPError as exc:
        return int(exc.code)
    except (urllib.error.URLError, OSError, TimeoutError):
        return 0
