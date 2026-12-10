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

"""Check local images referenced by the README walk.

``check_doc_links.py`` skips image markup on purpose. A missing screenshot
still blocks a newcomer, so this script checks those targets the same way:
relative to the Markdown file, inside the repository, and without the network.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from check_doc_links import select_markdown_files, split_link_target

_IMAGE_RE = re.compile(r"!\[[^\]]*\]\(([^)]+)\)|<img\b[^>]*\bsrc=[\"']([^\"']+)[\"']", re.IGNORECASE)
_FENCE_RE = re.compile(r"^\s*(```|~~~)")
_SCHEME_RE = re.compile(r"^[a-z][a-z0-9+.-]*:", re.IGNORECASE)


def _strip_fenced_blocks(markdown: str) -> list[tuple[int, str]]:
    lines: list[tuple[int, str]] = []
    in_fence = False
    for number, line in enumerate(markdown.splitlines(), start=1):
        if _FENCE_RE.match(line):
            in_fence = not in_fence
            continue
        if not in_fence:
            lines.append((number, line))
    return lines


def _is_inside(root: Path, candidate: Path) -> bool:
    try:
        candidate.relative_to(root.resolve())
    except ValueError:
        return False
    return True


def check_file(root: Path, markdown_file: Path) -> tuple[list[dict[str, object]], int]:
    """Return image issues for one file and the count of remote images left unchecked."""
    text = markdown_file.read_text(encoding="utf-8", errors="replace")
    issues: list[dict[str, object]] = []
    remote_images = 0
    for line_number, line in _strip_fenced_blocks(text):
        for match in _IMAGE_RE.finditer(line):
            raw = match.group(1) or match.group(2) or ""
            path_text, _fragment = split_link_target(raw)
            if not path_text or _SCHEME_RE.match(path_text):
                remote_images += 1
                continue
            candidate = (markdown_file.parent / path_text).resolve()
            relative = markdown_file.resolve().relative_to(root.resolve()).as_posix()
            if not _is_inside(root, candidate):
                kind = "escapes_root"
            elif not candidate.is_file():
                kind = "missing_file"
            else:
                continue
            issues.append({"file": relative, "line": line_number, "kind": kind, "target": path_text})
    return issues, remote_images


def check_repository(root: Path) -> dict[str, object]:
    """Check images in the README and the local Markdown files it links."""
    root = root.resolve()
    files = select_markdown_files(root)
    issues: list[dict[str, object]] = []
    remote_images = 0
    for markdown_file in files:
        file_issues, file_remote = check_file(root, markdown_file)
        issues.extend(file_issues)
        remote_images += file_remote
    return {
        "root": str(root),
        "files": [path.resolve().relative_to(root).as_posix() for path in files],
        "issues": issues,
        "remote_images_unchecked": remote_images,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check local Markdown and HTML images.")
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
