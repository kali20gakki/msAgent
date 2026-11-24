"""Public, backend-neutral agent invocation types and application tools."""

from __future__ import annotations

import inspect
import json
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from jsonschema import Draft202012Validator

# 统一工具 ID 与 CC 名称的唯一映射；配置校验和后端装配共用，避免词表漂移。
BUILTIN_TOOLS = {
    "read_file": ("Read",),
    "search": ("Glob", "Grep"),
    "write_file": ("Write",),
    "edit_file": ("Edit",),
    "shell": ("Bash",),
}


@dataclass(frozen=True)
class RegisteredTool:
    name: str
    description: str
    input_schema: dict
    handler: Callable[[dict], Awaitable[dict]]


class ToolRegistry:
    """Bind tools explicitly; registration never grants execution permission."""

    def __init__(self) -> None:
        self._tools: dict[str, RegisteredTool] = {}

    def register_tool(
        self, name: str, description: str, input_schema: dict, handler: Callable[[dict], Awaitable[dict]]
    ) -> None:
        if not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]*", name) or name == "delegate":
            raise ValueError(f"Invalid or reserved tool name: {name}")
        if name in self._tools:
            raise ValueError(f"Duplicate tool: {name}")
        # 注册时先检查 schema 本身；模型实际调用时再检查具体参数。
        Draft202012Validator.check_schema(input_schema)
        if not callable(handler):
            raise TypeError("Tool handler must be callable")
        self._tools[name] = RegisteredTool(name, description, input_schema, handler)

    def get(self, name: str) -> RegisteredTool:
        if name not in self._tools:
            raise ValueError(f"Application tool is not registered: {name}")
        return self._tools[name]

    async def invoke(self, name: str, arguments: dict) -> dict:
        tool = self.get(name)
        # 校验必须在 handler 执行前完成，避免非法参数已经触发业务副作用。
        Draft202012Validator(tool.input_schema).validate(arguments)
        pending = tool.handler(arguments)
        if not inspect.isawaitable(pending):
            raise TypeError(f"Tool {name} handler must return an awaitable")
        result = await pending
        if not isinstance(result, dict):
            raise TypeError(f"Tool {name} must return a dict")
        # 工具结果要能经 MCP 传输；拒绝 NaN 等不符合标准 JSON 的值。
        json.dumps(result, allow_nan=False)
        return result


@dataclass(frozen=True)
class BackendSpec:
    adapter: str
    model: str
    # Per-call subprocess environment; never mutate the host environment for credentials.
    env: dict[str, str] = field(default_factory=dict, repr=False)


@dataclass(frozen=True)
class SkillSpec:
    id: str
    path: Path
    # YAML 分组选择器也是业务可引用名；运行时仍只注册一个 canonical ID。
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class MCPServerSpec:
    id: str
    transport: Literal["stdio", "http", "sse"]
    command: str | None = None
    args: tuple[str, ...] = ()
    cwd: Path | None = None
    env: dict[str, str] | None = None
    url: str | None = None
    headers: dict[str, str] | None = None


@dataclass(frozen=True)
class ToolPolicy:
    # 名称集合只表达授权；application 实现由 YAML 自动绑定或显式 ToolRegistry 提供。
    # None selects the runtime's default tools; () explicitly disables ordinary builtins.
    # Explicit Python construction keeps its existing empty default; YAML omission maps to None.
    builtin: tuple[str, ...] | None = ()
    application: tuple[str, ...] = ()
    mcp: tuple[str, ...] = ()


@dataclass(frozen=True)
class SubagentSpec:
    role_id: str
    description: str
    backend: BackendSpec
    system_prompt: str
    skills: tuple[SkillSpec, ...]
    mcp_servers: tuple[MCPServerSpec, ...]
    tool_policy: ToolPolicy
    tool_registry: ToolRegistry
    timeout_sec: float | None = None
    subagents: dict[str, SubagentSpec] = field(default_factory=dict)


@dataclass(frozen=True)
class AgentCall:
    # 静态角色能力与本次任务在此汇合；run() 不再读取 YAML 补全这些字段。
    role_id: str
    backend: BackendSpec
    system_prompt: str
    skills: tuple[SkillSpec, ...]
    mcp_servers: tuple[MCPServerSpec, ...]
    tool_policy: ToolPolicy
    tool_registry: ToolRegistry
    run_id: str  # 整个编排 run 的关联 ID，多次角色调用通常共用。
    invocation_id: str  # 本次调用唯一 ID，重试和 resume 也应生成新值。
    prompt: str
    workspace: Path  # CC 的 cwd，不等于操作系统沙箱。
    run_dir: Path  # SDK trace 的保存根目录，可与候选代码树分离。
    approval_policy: str
    subagents: dict[str, SubagentSpec] = field(default_factory=dict)
    timeout_sec: float | None = None
    resume: str | None = None  # 原生 CC session ID；None 表示新建会话。
    max_turns: int | None = None
    new_session_id: str | None = None  # Allow a caller to persist a native UUID before launch.


@dataclass(frozen=True)
class AgentResult:
    # status 是 SDK 执行状态；data 中的领域 status 由角色返回、控制面验收。
    role_id: str
    run_id: str
    invocation_id: str
    status: str
    text: str
    data: dict | None
    backend_session_id: str | None
    usage: dict
    trace_dir: Path
    error: dict | None
