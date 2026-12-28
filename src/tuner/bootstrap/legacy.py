#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# -------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is part of the MindStudio project.
#
# MindStudio is licensed under Mulan PSL v2 that can be found in the
# LICENSE file in the root directory of this source tree.
# -------------------------------------------------------------------------

"""CLI surface: tuner orchestration only."""

from __future__ import annotations

import argparse
import configparser
from pathlib import Path

from tuner.bootstrap.theme import console
from tuner.core.constants import APP_NAME
from tuner.cli import add_tuner_parser, handle_tuner_command

PUBLIC_COMMANDS = {"tuner"}
ROOT_ONLY_FLAGS = {"--help", "-h", "--version", "-V"}

# code-id --expect 探针的全包覆盖金丝雀：探针须扫 tuner 与 domain_agents
# 两个顶层包的全部源码、不只核心子包——此常量钉住「探照灯照得到子包外的
# 文件」。必须住在被扫包内、核心子包之外的保留文件里（前址
# tools/internal/tuner.py 已随工作台退役删除）。
CODE_ID_CANARY_MARKER = "tuner-orchestrator-package-canary"

ROOT_HELP_TEXT = """Description:
  Tuner orchestrator CLI: end-to-end NPU model tuning via external agents.

Usage:
  python src/run.py tuner <command> [options]

Commands:
  tuner run       Launch a tuning run (--model is required).
  tuner resume    Resume a parked or interrupted run.
  tuner status    Show run status and the latest event sequence number.
  tuner events    Read/tail the run event stream.
  tuner follow    Live terminal view of run progress.
  tuner report    Show the final report or a per-round report.
  tuner replay    Recompute replayable phase decisions with current predicates.
  tuner code-id   Print the identity of the code actually imported.
  tuner pause     Request a graceful pause at the next tick boundary.
  tuner stop      Terminate the run process now.

Optional arguments:
  -h, --help      Show help message and exit.
  -V, --version   Show version information and exit.

Examples:
  # Launch a full tuning run in the background
  python src/run.py tuner run --model Qwen3-30B-A3B --detach --json

  # Watch progress in another terminal
  python src/run.py tuner follow <run_dir> --observe-only

Troubleshooting:
  - "command not found": run via `python src/run.py` from the repository root.
  - Unknown subcommand: `python src/run.py tuner --help` lists every action.
"""

VERSION_BANNER = """=================================================================
                   >>>>>   MindStudio   <<<<<
    THE END-TO-END TOOLCHAIN TO UNLEASH HUAWEI ASCEND COMPUTE
================================================================="""

VERSION_INFO_DEFAULTS = {
    "version": "",
    "commit": "unknown",
    "date": "unknown",
    "repo": "https://gitcode.com/Ascend/msagent",
}


def _load_version_info() -> dict[str, str]:
    for path in (
        Path(__file__).resolve().parents[1] / "version.info",
        Path(__file__).resolve().parents[3] / "version.info",
    ):
        if not path.exists():
            continue
        try:
            parser = configparser.ConfigParser()
            parser.read(path, encoding="utf-8")
            section = parser["PACKAGE"]
            return {
                key: section.get(key.capitalize(), default).strip() or default
                for key, default in VERSION_INFO_DEFAULTS.items()
            }
        except Exception:
            continue

    return VERSION_INFO_DEFAULTS.copy()


def render_root_help() -> None:
    console.print(ROOT_HELP_TEXT, end="", markup=False)


def _resolve_copyright_year(build_date: str) -> str:
    return build_date[:4] if len(build_date) >= 4 and build_date[:4].isdigit() else "2026"


def render_version_info() -> None:
    version_info = _load_version_info()
    copyright_year = _resolve_copyright_year(version_info["date"])
    version_text = (
        f"{VERSION_BANNER}\n"
        f"{APP_NAME} {version_info.get('version') or 'unknown'} ({version_info['commit']})\n"
        f"Copyright (C) {copyright_year} Huawei Technologies Co., Ltd.\n"
        "License: Mulan PSL v2.\n\n"
        "Build Info:\n"
        f"  Date : {version_info['date']}\n"
        f"  Repo : {version_info['repo']}\n"
    )
    console.print(version_text, end="", markup=False)


def create_legacy_parser() -> argparse.ArgumentParser:
    """Create the tuner-only CLI parser."""
    parser = argparse.ArgumentParser(
        prog=APP_NAME,
        description="tuner orchestrator CLI",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "-V",
        "--version",
        action="store_true",
        help="Show version information and exit",
    )
    subparsers = parser.add_subparsers(dest="cli_command", metavar="{tuner}")

    add_tuner_parser(subparsers)

    return parser


async def dispatch_legacy_command(args: argparse.Namespace) -> int:
    """Dispatch a parsed tuner command; no command shows help."""
    if getattr(args, "version", False):
        render_version_info()
        return 0

    command = getattr(args, "cli_command", None)
    if command == "tuner":
        return await handle_tuner_command(args)

    render_root_help()
    return 0
