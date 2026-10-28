#!/usr/bin/python3
# -*- coding: utf-8 -*-
# -------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is part of the MindStudio project.
#
# MindStudio is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#
#    http://license.coscl.org.cn/MulanPSL2
#
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
# -------------------------------------------------------------------------

import logging
import sys
import warnings
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path
from typing import Any, cast

from msagent.core.settings import settings

# File format includes full context (for log file)
FILE_LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s"

_ERROR_LOGGERS = (
    "langchain_google_genai._function_utils",
    "langchain_anthropic",
    "langchain_openai",
)

_WARNING_LOGGERS = (
    "httpx",
    "httpcore",
    "urllib3",
    "langgraph.checkpoint",
    "aiosqlite",
    "markdown_it",
)

# httpcore 自定义的 TRACE 级别（标准 logging 没有）：连接池获取、socket 创建、
# connect 协程调度全在 TRACE 上，DEBUG 都打不到。诊断模式放开时用这个数字
_TRACE_LEVEL = 5


def _apply_trace_profile() -> None:
    """诊断模式（``MSAGENT_TRACE_HTTP=1``）放开被压制的请求层日志。

    常规把 httpx/httpcore 压到 WARNING 是对的——正常请求没有值得留的日志，
    而 openai 客户端 HTTP 层失败必留 retry 记录（WARNING），压不到它。但真机
    出过"挂死在请求发出之前"的形态：socket 建了从未 connect、零 retry 日志、
    600s 超时从未触发——**没有任何一次 HTTP 尝试在途可供记录**。这种形态下
    唯一能照亮挂点的是 httpcore 的 TRACE 轨迹（连接池获取→socket→connect
    协程调度逐行留痕，挂死时日志停在最后一行=挂点后一帧）。间歇性触发的事
    故没法复刻探针，只能让采样常开：本函数把 httpcore 提到 TRACE、httpx
    与请求层框架提到 DEBUG，日志量上升是采样成本，可接受。
    """
    logging.getLogger("httpcore").setLevel(_TRACE_LEVEL)
    logging.getLogger("httpx").setLevel(logging.DEBUG)
    # 请求层外圈：langchain 进出模型调用的轨迹（被 _ERROR_LOGGERS 压死的
    # langchain_openai 也放开——诊断期错误本身就是要看的）
    for name in ("langchain_openai", "langchain_core", "langgraph.checkpoint", "aiosqlite"):
        logging.getLogger(name).setLevel(logging.DEBUG)


def _install_unraisablehook_filter() -> None:
    original_hook = sys.unraisablehook

    def _filtered_hook(unraisable: object) -> None:
        exc_value = getattr(unraisable, "exc_value", None)
        if isinstance(exc_value, ValueError) and "I/O operation on closed file" in str(exc_value):
            return
        cast(Any, original_hook)(unraisable)

    if getattr(sys.unraisablehook, "__name__", "") != "_filtered_hook":
        sys.unraisablehook = _filtered_hook


def configure_logging(
    show_logs: bool = False,
    working_dir: Path | None = None,
    log_dir: Path | None = None,
) -> None:
    """Configure application logging.

    Args:
        show_logs: Enable file logging and show log location hint.
        working_dir: Legacy base directory used when ``log_dir`` is omitted.
        log_dir: Explicit global log directory.
    """
    if working_dir is None:
        working_dir = Path.cwd()

    # Configure root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(settings.log_level)

    # Clear existing handlers
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)

    # Keep a no-op handler installed so Python's logging.lastResort
    # does not dump ERROR tracebacks to stderr when verbose logging is off.
    root_logger.addHandler(logging.NullHandler())

    for logger_name in _ERROR_LOGGERS:
        logging.getLogger(logger_name).setLevel(logging.ERROR)
    for logger_name in _WARNING_LOGGERS:
        logging.getLogger(logger_name).setLevel(logging.WARNING)
    if settings.trace_http:
        _apply_trace_profile()

    # Suppress langchain_aws warnings
    warnings.filterwarnings("ignore", module="langchain_aws.chat_models.bedrock")

    # Suppress LangSmith UUID v7 deprecation warning
    warnings.filterwarnings(
        "ignore",
        message="LangSmith now uses UUID v7",
        category=UserWarning,
        module="pydantic.v1.main",
    )

    # Suppress GPT-2 tokenizer fallback warning for Ollama models
    warnings.filterwarnings(
        "ignore",
        message="Using fallback GPT-2 tokenizer",
        category=UserWarning,
    )

    # Suppress benign pydantic serializer noise when LangGraph/deepagents
    # passes runtime context objects through internal serialization paths.
    warnings.filterwarnings(
        "ignore",
        message=r"Pydantic serializer warnings:",
        category=UserWarning,
        module=r"pydantic(\.v1)?\.main",
    )

    # Always write logs to disk so they are available without -v.
    log_dir = log_dir or working_dir / ".msagent" / "logs"
    log_file_path = log_dir / "app.log"
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = TimedRotatingFileHandler(
            log_file_path,
            when="midnight",
            interval=1,
            backupCount=7,  # Keep 7 days of logs
            encoding="utf-8",
        )
        # Rotated files will be named app.log.YYYY-MM-DD
        file_handler.suffix = "%Y-%m-%d"
        file_handler.setFormatter(logging.Formatter(FILE_LOG_FORMAT))
        root_logger.addHandler(file_handler)

        if show_logs:
            # Print log file location hint only when verbose mode is active.
            abs_log_path = log_file_path.resolve()
            print(f"📝 Logs written to: {abs_log_path}", flush=True)
    except OSError:
        pass  # Sandbox may block file creation

    # Suppress urllib3 "I/O operation on closed file" during botocore GC cleanup.
    _install_unraisablehook_filter()


def get_logger(name: str) -> logging.Logger:
    """Get a logger with the specified name.

    Args:
        name: Logger name

    Returns:
        logging.Logger: Logger
    """
    return logging.getLogger(name)
