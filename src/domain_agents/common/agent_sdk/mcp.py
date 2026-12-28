"""Validate MCP capabilities and construct per-call native server configs."""

from __future__ import annotations

import os
import sys
from contextlib import AsyncExitStack

from mcp import ClientSession, StdioServerParameters
from mcp.client.sse import sse_client
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamablehttp_client

from .models import MCPServerSpec


def native_server(server: MCPServerSpec) -> dict:
    if server.transport == "stdio":
        command = server.command
        args = list(server.args)
        if command == "python" and args[:2] == ["-m", "domain_agents.common.cannbot_mcp"]:
            command = sys.executable
        if server.cwd is not None:
            # 原生 stdio 参数没有单独 cwd；用 Python 切目录后 exec，避免 shell 拼接。
            args = [
                "-c",
                "import os,sys; os.chdir(sys.argv[1]); os.execvp(sys.argv[2], sys.argv[2:])",
                str(server.cwd),
                command,
                *args,
            ]
            command = sys.executable
        return {"type": "stdio", "command": command, "args": args, "env": server.env or {}}
    return {"type": server.transport, "url": server.url, "headers": server.headers or {}}


async def validate_mcp(servers: tuple[MCPServerSpec, ...], selected: tuple[str, ...]) -> list[str]:
    # 预检连接结束后会关闭；CC 执行时另连一次，stdio 服务因此通常启动两次。
    ids = [server.id for server in servers]
    if len(ids) != len(set(ids)) or "application" in ids:
        raise ValueError("MCP server IDs must be unique; application is reserved")
    for name in selected:
        if "/" not in name or name.split("/", 1)[0] not in ids or "*" in name:
            raise ValueError(f"MCP tool must reference a selected server and exact tool: {name}")
    denied = []
    for server in servers:
        config = native_server(server)
        async with AsyncExitStack() as stack:
            if server.transport == "stdio":
                parameters = StdioServerParameters(
                    command=config["command"], args=config["args"], env={**os.environ, **config["env"]}
                )
                transport = await stack.enter_async_context(stdio_client(parameters))
            elif server.transport == "http":
                transport = await stack.enter_async_context(
                    streamablehttp_client(
                        server.url,
                        headers=server.headers,
                    )
                )
            elif server.transport == "sse":
                transport = await stack.enter_async_context(sse_client(server.url, headers=server.headers))
            else:
                raise ValueError(f"Unknown MCP transport: {server.transport}")
            session = await stack.enter_async_context(ClientSession(transport[0], transport[1]))
            await session.initialize()
            available = set()
            cursor = None
            while True:
                # 服务可能分页返回能力，不能只拿第一页就判断所选工具不存在。
                page = await session.list_tools(cursor=cursor)
                available.update(tool.name for tool in page.tools)
                cursor = page.nextCursor
                if not cursor:
                    break
            missing = {name.split("/", 1)[1] for name in selected if name.split("/", 1)[0] == server.id} - available
            if missing:
                raise ValueError(f"MCP server {server.id} lacks tools: {sorted(missing)}")
            # 原生工具列表隐藏未授权项，执行时的 PreToolUse 仍做第二道授权检查。
            denied.extend(f"mcp__{server.id}__{name}" for name in available if f"{server.id}/{name}" not in selected)
    return denied
