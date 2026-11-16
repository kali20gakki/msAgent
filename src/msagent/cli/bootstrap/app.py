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

from msagent.cli.bootstrap.legacy import (
    create_legacy_parser,
    dispatch_legacy_command,
    render_root_help,
    render_version_info,
)
from msagent.cli.theme import console
from msagent.core.logging import configure_logging, get_logger
from msagent.core.paths import AppPaths
from msagent.core.storage_layout import StorageLayoutError, validate_and_initialize_storage_layout


def create_parser():
    """Create the CLI parser (tuner only)."""
    return create_legacy_parser()


async def main() -> int:
    """Main CLI entry point."""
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
