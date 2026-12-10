#!/usr/bin/python3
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

"""Check local paths named by documented shell commands.

Link checks ignore ``python scripts/setup.py`` inside a bash fence. This
script resolves those relative paths from the repository root and follows
``cd`` across ``&&`` and ``;`` on the same line. It does not run anything.
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import sys
from pathlib import Path

from check_doc_commands import iter_shell_lines
from check_doc_links import select_markdown_files

_CHAIN_RE = re.compile(r"(\s*(?:&&|\|\||[;|])\s*)")
_SCHEME_RE = re.compile(r"^[a-z][a-z0-9+.-]*:", re.IGNORECASE)
_PLACEHOLDER_RE = re.compile(r"(<[^>\s]{1,80}>)|(\{[A-Z0-9_]+\})|(\bYOUR_[A-Z0-9_]*\b)")
_ENV_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_OUTPUT_REDIRS = {">", ">>", "1>", "2>", "&>", "2>&1"}
_INPUT_REDIRS = {"<", "0<"}
_PATH_SUFFIXES = {
    ".py",
    ".sh",
    ".bash",
    ".ps1",
    ".md",
    ".txt",
    ".yml",
    ".yaml",
    ".toml",
    ".json",
    ".cfg",
    ".ini",
    ".lock",
}


def _split_chain(command: str) -> list[tuple[str, str]]:
    """Split one shell line into ``(joiner, segment)`` pairs."""
    parts = _CHAIN_RE.split(command)
    segments: list[tuple[str, str]] = [("", parts[0])]
    for index in range(1, len(parts), 2):
        joiner = parts[index].strip()
        segment = parts[index + 1] if index + 1 < len(parts) else ""
        segments.append((joiner, segment))
    return [(joiner, segment.strip()) for joiner, segment in segments if segment.strip()]


def _tokens(segment: str) -> list[str]:
    try:
        return shlex.split(segment, posix=True)
    except ValueError:
        return []


def _looks_like_local_path(token: str) -> bool:
    if not token or token.startswith(("-", "$")) or _SCHEME_RE.match(token):
        return False
    if _PLACEHOLDER_RE.search(token):
        return False
    if token in {".", ".."} or token.startswith(("./", "../", ".\\", "..\\")):
        return True
    if "/" in token or "\\" in token:
        return True
    return Path(token).suffix.lower() in _PATH_SUFFIXES


def _inside(root: Path, candidate: Path) -> bool:
    try:
        candidate.resolve().relative_to(root)
    except ValueError:
        return False
    return True


def _resolve(root: Path, cwd: Path, token: str) -> tuple[Path | None, str | None]:
    """Return ``(candidate, kind)``. ``kind`` is set when the path should be reported."""
    raw = token.rstrip(".,:)")
    path = Path(raw)
    if path.is_absolute():
        candidate = path.resolve()
        if not _inside(root, candidate):
            return None, "external"
    else:
        candidate = (cwd / raw).resolve()
        if not _inside(root, candidate):
            return candidate, "escapes_root"
    if candidate.exists():
        return candidate, None
    return candidate, "missing_path"


def _check_tokens(
    tokens: list[str],
    *,
    root: Path,
    cwd: Path,
) -> tuple[list[tuple[str, str]], Path]:
    index = 0
    while index < len(tokens) and _ENV_RE.match(tokens[index]) and not _looks_like_local_path(tokens[index]):
        index += 1
    if index >= len(tokens):
        return [], cwd
    command = tokens[index]
    findings: list[tuple[str, str]] = []
    if command == "cd":
        target = next((token for token in tokens[index + 1 :] if not token.startswith("-")), "")
        if target and _looks_like_local_path(target):
            candidate, kind = _resolve(root, cwd, target)
            if kind is None and candidate is not None and candidate.is_dir():
                return [], candidate
            if kind in {"missing_path", "escapes_root"}:
                findings.append((kind, target))
        return findings, cwd

    expect_input = False
    skip_output = False
    for token in tokens[index + 1 :]:
        if token in _OUTPUT_REDIRS or token.startswith(">"):
            skip_output = True
            continue
        if token in _INPUT_REDIRS:
            expect_input = True
            continue
        if skip_output:
            skip_output = False
            continue
        if not expect_input and not _looks_like_local_path(token):
            continue
        _, kind = _resolve(root, cwd, token)
        if kind in {"missing_path", "escapes_root", "external"}:
            findings.append((kind or "missing_path", token.rstrip(".,:)")))
        expect_input = False
    return findings, cwd


def check_command(root: Path, command: str) -> tuple[list[dict[str, str]], int]:
    """Return path issues for one command and the count of external paths left unchecked."""
    if _PLACEHOLDER_RE.search(command):
        return [], 0
    cwd = root
    issues: list[dict[str, str]] = []
    external = 0
    for joiner, segment in _split_chain(command):
        if joiner in {"||", "|"}:
            cwd = root
        findings, cwd = _check_tokens(_tokens(segment), root=root, cwd=cwd)
        for kind, target in findings:
            if kind == "external":
                external += 1
                continue
            issues.append({"kind": kind, "path": target, "command": command})
    return issues, external


def check_file(root: Path, markdown_file: Path) -> tuple[list[dict[str, object]], int]:
    """Return path issues for shell fences in one Markdown file."""
    text = markdown_file.read_text(encoding="utf-8", errors="replace")
    relative = markdown_file.resolve().relative_to(root).as_posix()
    issues: list[dict[str, object]] = []
    external = 0
    for line_number, command in iter_shell_lines(text):
        command_issues, command_external = check_command(root, command)
        external += command_external
        for issue in command_issues:
            issues.append({"file": relative, "line": line_number, **issue})
    return issues, external


def check_repository(root: Path) -> dict[str, object]:
    """Check command paths in the README and the local Markdown files it links."""
    root = root.resolve()
    files = select_markdown_files(root)
    issues: list[dict[str, object]] = []
    external = 0
    for markdown_file in files:
        file_issues, file_external = check_file(root, markdown_file)
        issues.extend(file_issues)
        external += file_external
    return {
        "root": str(root),
        "files": [path.resolve().relative_to(root).as_posix() for path in files],
        "issues": issues,
        "external_paths_unchecked": external,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check local paths named by documented shell commands.")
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
