#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CANNBot 知识库 MCP：列举、检索、读取技能和参考文件。

路径优先级：显式 CANNBOT_SKILLS_DIR > 包内 cannbot-skills >
/workspace/code/cannbot-skills。Python 服务器不等于知识载荷：部署时须
提供包含 SKILL.md 的知识库；list/search/read_skill 会明确报告空载荷。
显式目录配置无效时不静默回落到其他知识库。长参考使用 start_line 分页。
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

DEFAULT_DIR = "/workspace/code/cannbot-skills"
# 可选包内知识载荷；当前源码构建输入不包含该目录。
BUNDLED_DIR = Path(__file__).resolve().parent / "cannbot-skills"


def _resolve_root() -> Path:
    """优先使用显式目录，缺席时尝试包内载荷和部署默认目录。"""
    env = os.environ.get("CANNBOT_SKILLS_DIR")
    if env:
        return Path(env).resolve()
    if BUNDLED_DIR.is_dir():
        return BUNDLED_DIR.resolve()
    return Path(DEFAULT_DIR).resolve()


ROOT = _resolve_root()
MAX_SEARCH_HITS = 40
MAX_READ_LINES = 400


# ---------------- 纯实现层（与传输解耦，便于测试） ----------------

def _safe_path(rel: str) -> Path:
    p = (ROOT / rel).resolve()
    if not p.is_relative_to(ROOT.resolve()):
        raise ValueError(f"path escapes cannbot root: {rel}")
    return p


def _knowledge_error() -> str | None:
    if not ROOT.is_dir() or not next(ROOT.rglob("SKILL.md"), None):
        return (f"[ERROR] cannbot 知识库缺失或为空: {ROOT}；"
                "请将 CANNBOT_SKILLS_DIR 指向包含 SKILL.md 的知识库。"
                "MCP 连接成功不代表知识可用。")
    return None


def _frontmatter_desc(text: str) -> str:
    """提取 frontmatter description，兼容单行（含引号）/多行（> / >- 折叠）三种格式。"""
    m = re.search(r"^description:\s*(>?-?)\s*(.*)$", text, re.M)
    if not m:
        return ""
    parts = []
    same_line = m.group(2).strip()
    for q in ('"', "'"):
        if same_line.startswith(q) and same_line.endswith(q) and len(same_line) >= 2:
            same_line = same_line[1:-1]
            break
    if same_line:
        parts.append(same_line)
    else:
        block = re.match(r"(?:[ \t]+[^\n]+\n?)+", text[m.end():])
        if block:
            parts.append(" ".join(block.group(0).split()))
    return " ".join(parts)[:180]


def list_skills(category: str = "") -> str:
    if error := _knowledge_error():
        return error
    base = _safe_path(category.strip("/") if category else "")
    if not base.is_dir():
        cats = ", ".join(sorted(d.name for d in ROOT.iterdir() if d.is_dir()))
        return f"[ERROR] category 不存在: {category}（可用: {cats}）"
    rows = []
    for skill_md in sorted(base.rglob("SKILL.md")):
        text = skill_md.read_text(encoding="utf-8", errors="replace")
        name_m = re.search(r"^name:\s*(.+)$", text, re.M)
        rows.append(f"{skill_md.relative_to(ROOT)}\n    {name_m.group(1).strip() if name_m else '(无 name)'}"
                    f" | {_frontmatter_desc(text)}")
    return f"cannbot skills（{len(rows)} 个）:\n" + ("\n".join(rows) if rows else "未找到 SKILL.md")


def read_skill(name: str) -> str:
    if error := _knowledge_error():
        return error
    rel = name.strip("/")
    for c in (_safe_path(f"{rel}/SKILL.md"), _safe_path(f"ops/{rel}/SKILL.md")):
        if c.is_file():
            return c.read_text(encoding="utf-8", errors="replace")
    matches = [str(p.relative_to(ROOT)) for p in ROOT.rglob(f"*{rel}*/SKILL.md")]
    return ("[ERROR] 未找到。相近的：\n" + "\n".join(matches[:10])) if matches else f"[ERROR] 未找到 skill: {name}"


def search(keyword: str, category: str = "", max_hits: int = MAX_SEARCH_HITS) -> str:
    if error := _knowledge_error():
        return error
    base = _safe_path(category.strip("/") if category else "")
    if not base.is_dir():
        return f"[ERROR] category 不存在: {category}"
    pat = re.compile(re.escape(keyword), re.I)
    hits, scanned = [], 0
    for md in sorted(base.rglob("*.md")):
        scanned += 1
        try:
            for i, line in enumerate(md.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                if pat.search(line):
                    hits.append(f"{md.relative_to(ROOT)}:{i}: {line.strip()[:200]}")
                    if len(hits) >= max_hits:
                        return f"[{keyword}] 命中（截断于 {max_hits} 条，扫描 {scanned} 个 md）:\n" + "\n".join(hits)
        except OSError:
            continue
    return f"[{keyword}] 共 {len(hits)} 条命中（扫描 {scanned} 个 md）:\n" + ("\n".join(hits) if hits else "无")


def read_file(path: str, max_lines: int = MAX_READ_LINES, start_line: int = 1) -> str:
    if start_line < 1 or max_lines < 1:
        raise ValueError("start_line and max_lines must be positive")
    p = _safe_path(path)
    if not p.is_file():
        return f"[ERROR] 文件不存在: {path}"
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    end = start_line - 1 + max_lines
    suffix = f"\n... (共 {len(lines)} 行，继续读取 start_line={end + 1})" if len(lines) > end else ""
    return f"{path}（{len(lines)} 行，从 {start_line} 行）:\n" + "\n".join(lines[start_line - 1:end]) + suffix


# ---------------- MCP 层（兼容 mcp 1.x fastmcp 与 2.x lowlevel） ----------------

TOOLS = [
    {"name": "cannbot_list_skills", "description": "列出 cannbot 仓库的 skills（category 可选: ops/model/graph/runtime/infra/plugins-official...），返回 name+描述",
     "inputSchema": {"type": "object", "properties": {"category": {"type": "string", "description": "类目过滤，空=全部"}}, "required": []}},
    {"name": "cannbot_read_skill", "description": "读取指定 cannbot skill 的 SKILL.md 全文（name 为目录名或相对路径）",
     "inputSchema": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}},
    {"name": "cannbot_search", "description": "cannbot 全库 markdown 关键字检索，返回 文件:行号:内容",
     "inputSchema": {"type": "object", "properties": {"keyword": {"type": "string"}, "category": {"type": "string"}, "max_hits": {"type": "integer"}}, "required": ["keyword"]}},
    {"name": "cannbot_read_file", "description": "读 cannbot 仓库内任意文本文件（相对路径，越界拒绝）",
     "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}, "max_lines": {"type": "integer"}, "start_line": {"type": "integer", "minimum": 1}}, "required": ["path"]}},
]

_HANDLERS = {
    "cannbot_list_skills": lambda a: list_skills(a.get("category", "")),
    "cannbot_read_skill": lambda a: read_skill(a["name"]),
    "cannbot_search": lambda a: search(a["keyword"], a.get("category", ""), int(a.get("max_hits", MAX_SEARCH_HITS))),
    "cannbot_read_file": lambda a: read_file(a["path"], int(a.get("max_lines", MAX_READ_LINES)), int(a.get("start_line", 1))),
}


def _run_fastmcp() -> None:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP
    mcp = FastMCP("cannbot-skills", instructions=(
        "CANNBot skills 按需检索：list_skills → search → read_skill/read_file。"
        "内容来自 cannbot 仓库工作树，git pull 后即生效。"))

    @mcp.tool()
    def cannbot_list_skills(category: str = "") -> str:
        """列出 cannbot 仓库的 skills（category 可选: ops/model/graph/runtime/infra/plugins-official...）"""
        return list_skills(category)

    @mcp.tool()
    def cannbot_read_skill(name: str) -> str:
        """读取指定 cannbot skill 的 SKILL.md 全文（name 为目录名或相对路径）"""
        return read_skill(name)

    @mcp.tool()
    def cannbot_search(keyword: str, category: str = "") -> str:
        """cannbot 全库 markdown 关键字检索，返回 文件:行号:内容"""
        return search(keyword, category)

    @mcp.tool()
    def cannbot_read_file(path: str, max_lines: int = MAX_READ_LINES, start_line: int = 1) -> str:
        """读 cannbot 仓库内任意文本文件（相对路径，越界拒绝）"""
        return read_file(path, max_lines, start_line)

    mcp.run(transport="stdio")


def _run_lowlevel() -> None:  # mcp 2.x
    from mcp.server import Server
    from mcp.server.stdio import stdio_server

    async def _on_list_tools(params):
        return TOOLS

    async def _on_call_tool(name: str, arguments: dict):
        try:
            text = _HANDLERS[name](arguments or {})
        except KeyError:
            text = f"[ERROR] 未知工具: {name}"
        except Exception as e:  # noqa: BLE001
            text = f"[ERROR] {type(e).__name__}: {e}"
        from mcp import types
        return types.CallToolResult(content=[types.TextContent(type="text", text=text)])

    server = Server("cannbot-skills",
                    on_list_tools=_on_list_tools,
                    on_call_tool=_on_call_tool,
                    instructions="CANNBot skills 按需检索（Ascend 算子开发/调优技能仓库）。")
    import anyio
    async def _serve():
        async with stdio_server() as (read_stream, write_stream):
            await server.run(read_stream, write_stream,
                             server.create_initialization_options())
    anyio.run(_serve)


def main() -> None:
    if not ROOT.is_dir():
        print(f"[cannbot-mcp] WARN: CANNBOT_SKILLS_DIR 不存在: {ROOT}", file=sys.stderr, flush=True)
    try:
        from mcp.server.fastmcp import FastMCP  # noqa: F401
        _run_fastmcp()
    except ImportError:
        _run_lowlevel()


if __name__ == "__main__":
    main()
