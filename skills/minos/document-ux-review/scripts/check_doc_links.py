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

"""Check local Markdown links and heading anchors without using the network."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

_LINK_RE = re.compile(r"(?<!\!)\[[^\]]*\]\(([^)]+)\)")
_HEADING_RE = re.compile(r"(?m)^#{1,6}\s+(.+?)\s*$")
_FENCE_RE = re.compile(r"^\s*(```|~~~)")
_SCHEME_RE = re.compile(r"^[a-z][a-z0-9+.-]*:", re.IGNORECASE)


def github_heading_slug(title: str) -> str:
    """Return a GitHub-style heading slug, keeping Unicode letters."""
    text = re.sub(r"<[^>]+>", "", title)
    text = re.sub(r"[*_`]", "", text).strip().lower()
    text = re.sub(r"[^\w\s-]", "", text, flags=re.UNICODE)
    text = re.sub(r"\s+", "-", text)
    return text.strip("-")


def heading_slugs(markdown: str) -> set[str]:
    """Collect heading slugs, ignoring headings inside fenced code blocks."""
    slugs: set[str] = set()
    in_fence = False
    for line in markdown.splitlines():
        if _FENCE_RE.match(line):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        match = _HEADING_RE.match(line)
        if match is None:
            continue
        slug = github_heading_slug(match.group(1))
        if slug:
            slugs.add(slug)
    return slugs


def split_link_target(raw: str) -> tuple[str, str]:
    """Split an inline link target into a path and a fragment."""
    target = raw.strip()
    if target.startswith("<"):
        end = target.find(">")
        if end != -1:
            body = target[1:end]
            path, _, fragment = body.partition("#")
            return path.strip(), fragment.strip()
    match = re.match(r"(\S+?)(?:\s+(?:\"[^\"]*\"|'[^']*'))?$", target)
    body = match.group(1) if match is not None else target.split()[0]
    path, _, fragment = body.partition("#")
    return path.strip(), fragment.strip()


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


def select_markdown_files(root: Path) -> list[Path]:
    """Return the README plus local Markdown files it links, one hop only."""
    readme = root / "README.md"
    if not readme.is_file():
        return []
    selected = [readme]
    seen = {readme.resolve()}
    text = readme.read_text(encoding="utf-8", errors="replace")
    for _, line in _strip_fenced_blocks(text):
        for match in _LINK_RE.finditer(line):
            path_text, _fragment = split_link_target(match.group(1))
            if not path_text or _SCHEME_RE.match(path_text):
                continue
            candidate = (readme.parent / path_text).resolve()
            if candidate.suffix.lower() != ".md" or candidate in seen:
                continue
            if not _is_inside(root, candidate) or not candidate.is_file():
                continue
            seen.add(candidate)
            selected.append(candidate)
    return selected


def _is_inside(root: Path, candidate: Path) -> bool:
    try:
        candidate.relative_to(root.resolve())
    except ValueError:
        return False
    return True


def check_file(root: Path, markdown_file: Path) -> tuple[list[dict[str, object]], int]:
    """Return link issues for one file and the count of remote links left unchecked."""
    text = markdown_file.read_text(encoding="utf-8", errors="replace")
    own_slugs = heading_slugs(text)
    issues: list[dict[str, object]] = []
    remote_links = 0
    slug_cache: dict[Path, set[str]] = {markdown_file.resolve(): own_slugs}

    for line_number, line in _strip_fenced_blocks(text):
        for match in _LINK_RE.finditer(line):
            path_text, fragment = split_link_target(match.group(1))
            if _SCHEME_RE.match(path_text):
                remote_links += 1
                continue
            if not path_text:
                if fragment and fragment.lower() not in own_slugs:
                    issues.append(_issue(root, markdown_file, line_number, "missing_anchor", f"#{fragment}"))
                continue
            candidate = (markdown_file.parent / path_text).resolve()
            if not _is_inside(root, candidate):
                issues.append(_issue(root, markdown_file, line_number, "escapes_root", path_text))
                continue
            if not candidate.is_file():
                issues.append(_issue(root, markdown_file, line_number, "missing_file", path_text))
                continue
            if not fragment:
                continue
            if candidate not in slug_cache:
                target_text = candidate.read_text(encoding="utf-8", errors="replace")
                slug_cache[candidate] = heading_slugs(target_text)
            if fragment.lower() not in slug_cache[candidate]:
                issues.append(
                    _issue(root, markdown_file, line_number, "missing_anchor", f"{path_text}#{fragment}")
                )
    return issues, remote_links


def _issue(root: Path, markdown_file: Path, line_number: int, kind: str, target: str) -> dict[str, object]:
    relative = markdown_file.resolve().relative_to(root.resolve()).as_posix()
    return {
        "file": relative,
        "line": line_number,
        "kind": kind,
        "target": target,
    }


def check_repository(root: Path) -> dict[str, object]:
    """Check the README and the local Markdown files it links."""
    root = root.resolve()
    files = select_markdown_files(root)
    issues: list[dict[str, object]] = []
    remote_links = 0
    for markdown_file in files:
        file_issues, file_remote_links = check_file(root, markdown_file)
        issues.extend(file_issues)
        remote_links += file_remote_links
    return {
        "root": str(root),
        "files": [path.resolve().relative_to(root).as_posix() for path in files],
        "issues": issues,
        "remote_links_unchecked": remote_links,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check local Markdown links and heading anchors.")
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
