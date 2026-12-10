# -------------------------------------------------------------------------
# This file is part of the MindStudio project.
# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
#
# MindStudio is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#
#          http://license.coscl.org.cn/MulanPSL2
#
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
# -------------------------------------------------------------------------

"""Flag risky or incomplete shell commands in Markdown without running them."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

_FENCE_RE = re.compile(r"^\s*(```|~~~)(.*)$")
_SHELL_INFO = {"bash", "sh", "shell", "zsh", "console", "shellsession"}
_PLACEHOLDER_RE = re.compile(
    r"(<[^>\n]{1,80}>)|(\{[A-Z][A-Z0-9_]*\})|(\bYOUR_[A-Z0-9_]*\b)|(\bCHANGEME\b)"
)
_PIPE_TO_SHELL_RE = re.compile(r"\b(?:curl|wget)\b[^|\n]*\|\s*(?:sh|bash)\b")
_SUDO_RE = re.compile(r"(?:^|[;&|]\s*)sudo\b")


def select_markdown_files(root: Path) -> list[Path]:
    """Return README.md when it exists."""
    readme = root / "README.md"
    if not readme.is_file():
        return []
    return [readme]


def _info_is_shell(info: str) -> bool:
    token = info.strip().split()[0].lower() if info.strip() else ""
    return token in _SHELL_INFO


def iter_shell_lines(markdown: str) -> list[tuple[int, str]]:
    """Return command lines from fenced shell blocks, with their source line numbers."""
    commands: list[tuple[int, str]] = []
    fence: str | None = None
    capture = False
    for number, line in enumerate(markdown.splitlines(), start=1):
        match = _FENCE_RE.match(line)
        if fence is None:
            if match is None:
                continue
            fence = match.group(1)
            capture = _info_is_shell(match.group(2))
            continue
        if line.strip().startswith(fence):
            fence = None
            capture = False
            continue
        if not capture:
            continue
        command = line.strip()
        if command.startswith("$ "):
            command = command[2:].strip()
        if not command or command.startswith("#"):
            continue
        commands.append((number, command))
    return commands


def check_command(command: str) -> list[str]:
    """Return the finding kinds present in one command line."""
    kinds: list[str] = []
    if _PLACEHOLDER_RE.search(command):
        kinds.append("placeholder")
    if _SUDO_RE.search(command):
        kinds.append("sudo")
    if _PIPE_TO_SHELL_RE.search(command):
        kinds.append("pipe_to_shell")
    return kinds


def check_file(root: Path, markdown_file: Path) -> list[dict[str, object]]:
    """Return command findings for one Markdown file."""
    text = markdown_file.read_text(encoding="utf-8", errors="replace")
    relative = markdown_file.resolve().relative_to(root.resolve()).as_posix()
    findings: list[dict[str, object]] = []
    for line_number, command in iter_shell_lines(text):
        for kind in check_command(command):
            findings.append(
                {
                    "file": relative,
                    "line": line_number,
                    "kind": kind,
                    "command": command,
                }
            )
    return findings


def check_repository(root: Path) -> dict[str, object]:
    """Check shell fences in README.md."""
    root = root.resolve()
    files = select_markdown_files(root)
    findings: list[dict[str, object]] = []
    for markdown_file in files:
        findings.extend(check_file(root, markdown_file))
    return {
        "root": str(root),
        "files": [path.resolve().relative_to(root).as_posix() for path in files],
        "findings": findings,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Flag incomplete or risky shell snippets in README.md.")
    parser.add_argument("root", type=Path, help="Repository root that contains README.md")
    args = parser.parse_args(argv)
    if not args.root.is_dir():
        print(f"Not a directory: {args.root}", file=sys.stderr)
        return 2
    report = check_repository(args.root)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
