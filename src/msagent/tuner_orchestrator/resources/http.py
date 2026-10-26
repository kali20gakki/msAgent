"""对自身推理服务的 HTTP 调用。

两个用途：轮询服务是否就绪（GET ``/v1/models``），以及划定采集窗口
（POST ``/start_profile`` 与 ``/stop_profile``）。原流程中这两件事由代理执行
``curl`` 完成，此处改为在进程内发起，以便把状态码直接作为判定依据，并在测试中
以假实现替换。

三个函数都不抛异常：连接失败、超时、服务返回错误码都归一化为返回值。调用方据
返回值决定重试还是判失败——网络异常在服务启动阶段属常态，不是程序错误。

仅用于访问本 run 自己拉起的服务，地址来自已解析配置，不接受外部输入。
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any

__all__ = ["get_ok", "post_status", "request_json"]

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


def request_json(
    method: str,
    url: str,
    payload: Any,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
) -> tuple[int, str]:
    """发一次带 JSON 体的请求并收回响应体。

    入：``method`` HTTP 方法、``url`` 目标地址、``payload`` 请求体对象（None 表示
    无体请求，如 GET）、``timeout_sec`` 超时秒数。
    出：``(状态码, 响应体文本)``；连接失败或超时为 ``(0, "")``。

    回灌执行器的冒烟请求需要它：先 GET ``/v1/models`` 取 model id，再 POST
    ``/v1/completions`` 发一轮推理——**要读响应体**（model id 在体里），这是
    :func:`post_status` 只回状态码所给不了的。与同模块其余函数同一条纪律：
    不抛异常、状态码归一化为返回值、仅访问本 run 自己的服务。
    """
    data = None
    headers: dict[str, str] = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout_sec) as response:  # noqa: S310
            return int(response.status), (response.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as exc:
        try:
            body = exc.read().decode("utf-8", errors="replace")
        except OSError:
            body = ""
        return int(exc.code), body
    except (urllib.error.URLError, OSError, TimeoutError):
        return 0, ""
