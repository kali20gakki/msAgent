#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# -------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is part of the MindStudio project.
#
# MindStudio is licensed under Mulan PSL v2 that can be found in the
# LICENSE file in the root directory of this source tree.
# -------------------------------------------------------------------------

"""Main CLI application entry point (tuner orchestrator only)."""

import asyncio
import sys
from pathlib import Path

from tuner.bootstrap.legacy import (
    create_legacy_parser,
    dispatch_legacy_command,
    render_root_help,
    render_version_info,
)
from tuner.bootstrap.theme import console
from tuner.core.logging import configure_logging, get_logger
from tuner.core.paths import AppPaths
from tuner.core.storage_layout import StorageLayoutError, validate_and_initialize_storage_layout


def create_parser():
    """Create the CLI parser (tuner only)."""
    return create_legacy_parser()


def _soften_console_encoding() -> None:
    """把 stdout/stderr 的编码错误处置从 strict 翻成 replace。

    Windows 中文控制台缺省 GBK 编不出 ``❌``（print_error 的前缀）→
    UnicodeEncodeError → 被 :func:`cli` 的兜底 except 吞成退出码 1：错误
    消息全丢、退出码从契约的 2 失真成 1（真机实测）。只动 errors 不动
    encoding——终端编码是人家终端的事，emoji 退化成 ``?``、中文照常显示。
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(errors="replace")
        except (OSError, ValueError):  # 非文本流/已关闭＝按原样用
            continue


async def main() -> int:
    """Main CLI entry point."""
    _soften_console_encoding()
    raw_argv = sys.argv[1:]
    if raw_argv in (["--help"], ["-h"]):
        render_root_help()
        return 0
    if raw_argv in (["--version"], ["-V"]):
        render_version_info()
        return 0

    parser = create_parser()
    args = parser.parse_args(raw_argv)

    working_dir = Path(getattr(args, "working_dir", Path.cwd()))
    app_paths = AppPaths.resolve()
    try:
        validate_and_initialize_storage_layout(app_paths)
    except StorageLayoutError as exc:
        console.print_error(str(exc))
        return 1

    configure_logging(
        show_logs=getattr(args, "verbose", False),
        working_dir=working_dir,
        log_dir=app_paths.logs_dir,
    )
    logger = get_logger(__name__)

    try:
        return await dispatch_legacy_command(args)
    except Exception as e:
        console.print_error(f"Unexpected error: {e}")
        console.print("")
        logger.exception("CLI error")
        return 1


def cli():
    """Synchronous CLI entry point for setuptools."""
    try:
        exit_code = asyncio.run(main())
        sys.exit(exit_code)
    except KeyboardInterrupt:
        sys.exit(0)
    except Exception:
        sys.exit(1)


if __name__ == "__main__":
    cli()
