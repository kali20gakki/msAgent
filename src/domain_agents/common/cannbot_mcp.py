#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CANNBot skills MCP server — 把 cannbot-skills 仓库以 MCP 工具形式接入 msagent。

设计目标：msagent 侧已策展的 skill 知识保持不变（快路径）；本 server 提供 cannbot
全库的**按需检索**（慢路径）——cannbot 仓库更新后 git pull 即生效，无需改 msagent。

工具：
  cannbot_list_skills(category?)      列出全部/指定类目的 cannbot skill（含一句话描述）
  cannbot_read_skill(name)            读指定 skill 的 SKILL.md 全文
  cannbot_search(keyword, category?)  全库 md 关键字检索（返回 文件:行号:命中行）
  cannbot_read_file(path)             读 cannbot 仓库内任意文本文件（路径越界拒绝）

运行：stdio transport；cannbot 仓库路径解析优先级：
1. 环境变量 CANNBOT_SKILLS_DIR（指向 cannbot 仓库工作树，git pull 后内容即时生效）
2. wheel 内打包副本 resources/configs/default/cannbot-skills/（构建时打入，随版本更新）
   ——**实况标注（115 i-0007 踩出）**：此目录在源码树从未存在（git ls-tree 全树
   零命中，源码树 resources/configs/default/ 下无 cannbot-skills/），而构建链
   （hatch packages 含 "src/domain_agents" 与 "resources"）从源码树打包，故 wheel 里同样
   没有——**本级的兜底自设计起从未生效**，生效面只有第 1 级与第 3 级。三级
   结构保留：将来外部 cannbot-skills 渠道把副本纳入该目录后，本级无需改码即可
   生效。
3. 旧默认路径 /workspace/code/cannbot-skills
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

DEFAULT_DIR = "/workspace/code/cannbot-skills"
# wheel 打包副本路径：源码树形态＝src/resources/…（该目录从未存在）、wheel 形态＝
# site-packages/resources/…（构建输入来自源码树、同样没有此目录）——见模块头与
# _resolve_root 的实况标注
BUNDLED_DIR = Path(__file__).resolve().parent.parent / "resources" / "configs" / "default" / "cannbot-skills"


def _resolve_root() -> Path:
    """解析优先级：CANNBOT_SKILLS_DIR 环境变量 > wheel 内打包目录 > 旧默认路径。

    实况标注（只标注不改行为）：第②级（BUNDLED_DIR）自设计起从未生效——该目录
    在源码树从未存在（git ls-tree 零命中），构建链从源码树打包故 wheel 内同样
    没有；当前生效面＝环境变量（第①级）或默认路径（第③级）。115 上 i-0007 三级
    全落空即此实况的踩出点。三级结构保留：将来外部 cannbot-skills 渠道把副本纳入
    resources/configs/default/cannbot-skills/ 后，第②级无需改码即可生效。
    """
    env = os.environ.get("CANNBOT_SKILLS_DIR")
    if env and Path(env).is_dir():
        return Path(env).resolve()
    # 第②级：目录当前不在源码树/构建链，此分支恒假（实况见函数 docstring）——
    # 保留分支＝将来纳入渠道后无需改回，删了反而要重写
    if BUNDLED_DIR.is_dir():
        return BUNDLED_DIR.resolve()
    return Path(DEFAULT_DIR).resolve()


ROOT = _resolve_root()
MAX_SEARCH_HITS = 40
MAX_READ_LINES = 400


# ---------------- 纯实现层（与传输解耦，便于测试） ----------------

def _safe_path(rel: str) -> Path:
    p = (ROOT / rel).resolve()
    if not str(p).startswith(str(ROOT)):
        raise ValueError(f"path escapes cannbot root: {rel}")
    return p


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
    base = ROOT / (category.strip("/") if category else "")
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
    rel = name.strip("/")
    for c in (ROOT / rel / "SKILL.md", ROOT / "ops" / rel / "SKILL.md"):
        if c.is_file():
            return c.read_text(encoding="utf-8", errors="replace")
    matches = [str(p.relative_to(ROOT)) for p in ROOT.rglob(f"*{rel}*/SKILL.md")]
    return ("[ERROR] 未找到。相近的：\n" + "\n".join(matches[:10])) if matches else f"[ERROR] 未找到 skill: {name}"


def search(keyword: str, category: str = "", max_hits: int = MAX_SEARCH_HITS) -> str:
    base = ROOT / (category.strip("/") if category else "")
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


def read_file(path: str, max_lines: int = MAX_READ_LINES) -> str:
    p = _safe_path(path)
    if not p.is_file():
        return f"[ERROR] 文件不存在: {path}"
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    suffix = f"\n... (共 {len(lines)} 行，已截断至前 {max_lines} 行)" if len(lines) > max_lines else ""
    return f"{path}（{len(lines)} 行）:\n" + "\n".join(lines[:max_lines]) + suffix


# ---------------- MCP 层（兼容 mcp 1.x fastmcp 与 2.x lowlevel） ----------------

TOOLS = [
    {"name": "cannbot_list_skills", "description": "列出 cannbot 仓库的 skills（category 可选: ops/model/graph/runtime/infra/plugins-official...），返回 name+描述",
     "inputSchema": {"type": "object", "properties": {"category": {"type": "string", "description": "类目过滤，空=全部"}}, "required": []}},
    {"name": "cannbot_read_skill", "description": "读取指定 cannbot skill 的 SKILL.md 全文（name 为目录名或相对路径）",
     "inputSchema": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}},
    {"name": "cannbot_search", "description": "cannbot 全库 markdown 关键字检索，返回 文件:行号:内容",
     "inputSchema": {"type": "object", "properties": {"keyword": {"type": "string"}, "category": {"type": "string"}, "max_hits": {"type": "integer"}}, "required": ["keyword"]}},
    {"name": "cannbot_read_file", "description": "读 cannbot 仓库内任意文本文件（相对路径，越界拒绝）",
     "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}, "max_lines": {"type": "integer"}}, "required": ["path"]}},
]

_HANDLERS = {
    "cannbot_list_skills": lambda a: list_skills(a.get("category", "")),
    "cannbot_read_skill": lambda a: read_skill(a["name"]),
    "cannbot_search": lambda a: search(a["keyword"], a.get("category", ""), int(a.get("max_hits", MAX_SEARCH_HITS))),
    "cannbot_read_file": lambda a: read_file(a["path"], int(a.get("max_lines", MAX_READ_LINES))),
}


def _run_fastmcp() -> None:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP
    mcp = FastMCP("cannbot-skills", instructions=(
        "CANNBot skills 按需检索。msagent 内置知识不够时：list_skills → search → read_skill/read_file。"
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
    def cannbot_read_file(path: str, max_lines: int = MAX_READ_LINES) -> str:
        """读 cannbot 仓库内任意文本文件（相对路径，越界拒绝）"""
        return read_file(path, max_lines)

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
