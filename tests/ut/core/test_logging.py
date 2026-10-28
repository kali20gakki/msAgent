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

from __future__ import annotations

import logging
import warnings
from pathlib import Path

from msagent.core.logging import configure_logging, get_logger


def test_configure_logging_hides_tracebacks_without_verbose(
    tmp_path: Path,
    capsys,
) -> None:
    root_logger = logging.getLogger()
    original_handlers = root_logger.handlers[:]
    original_level = root_logger.level

    try:
        configure_logging(show_logs=False, working_dir=tmp_path)

        assert any(isinstance(handler, logging.NullHandler) for handler in root_logger.handlers)

        logger = get_logger("msagent.tests.logging")
        try:
            raise RuntimeError("boom")
        except RuntimeError:
            logger.exception("hidden traceback")

        captured = capsys.readouterr()
        assert captured.out == ""
        assert captured.err == ""
    finally:
        for handler in root_logger.handlers[:]:
            root_logger.removeHandler(handler)
        for handler in original_handlers:
            root_logger.addHandler(handler)
        root_logger.setLevel(original_level)


def test_configure_logging_suppresses_pydantic_serializer_warning(tmp_path: Path) -> None:
    original_filters = warnings.filters[:]
    try:
        configure_logging(show_logs=False, working_dir=tmp_path)

        assert any(
            action == "ignore"
            and category is UserWarning
            and getattr(message, "pattern", "") == r"Pydantic serializer warnings:"
            and "pydantic" in getattr(module, "pattern", "")
            for action, message, category, module, _ in warnings.filters
        )
    finally:
        warnings.filters[:] = original_filters


def test_trace_profile_opens_the_request_path_logs() -> None:
    """诊断模式（MSAGENT_TRACE_HTTP）放开被压制的请求层日志。

    常规把 httpx/httpcore 压到 WARNING 是对的——正常请求没有值得留的日志。
    但真机出过"挂死在请求发出之前"的形态（socket 建了从未 connect、零 retry
    日志）：唯一能照亮那一段暗区的是 httpcore 的 TRACE 轨迹（连接池获取→
    socket→connect 协程调度逐行留痕）。本测试钉住放开动作的级别语义。
    """
    from msagent.core.logging import _WARNING_LOGGERS, _apply_trace_profile

    touched = ("httpcore", "httpx", "langchain_openai", "langchain_core",
               "langgraph.checkpoint", "aiosqlite")
    original_levels = {name: logging.getLogger(name).level for name in touched}
    try:
        _apply_trace_profile()
        # httpcore 自定义 TRACE 级别（数字 5）：连接轨迹只在 TRACE 上，DEBUG 都打不到
        assert logging.getLogger("httpcore").level == 5
        assert logging.getLogger("httpx").level == logging.DEBUG
        for name in ("langchain_openai", "langchain_core"):
            assert logging.getLogger(name).level == logging.DEBUG
    finally:
        # 还原到压制名单的默认（WARNING），避免污染其他测试的日志行为
        for name in _WARNING_LOGGERS:
            logging.getLogger(name).setLevel(logging.WARNING)
        logging.getLogger("langchain_openai").setLevel(logging.ERROR)
        logging.getLogger("langchain_core").setLevel(original_levels["langchain_core"])
