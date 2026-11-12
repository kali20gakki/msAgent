"""Parse project roles; import selected application handlers only when binding."""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field, replace
from pathlib import Path

import yaml
from jsonschema import Draft202012Validator

from .application import ApplicationToolSpec
from .command import parse_command
from .models import (
    BUILTIN_TOOLS,
    BackendSpec,
    MCPServerSpec,
    SkillSpec,
    SubagentSpec,
    ToolPolicy,
    ToolRegistry,
)


def _expand(value):
    # 只展开 YAML 值中的显式 ${NAME}，不执行 shell，也不展开提示词文件正文。
    if isinstance(value, dict):
        return {key: _expand(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand(item) for item in value]
    if isinstance(value, str):

        def substitute(match):
            name = match.group(1)
            if name not in os.environ:
                raise ValueError(f"Missing environment variable: {name}")
            return os.environ[name]

        return re.sub(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}", substitute, value)
    return value


def _keys(value: dict, allowed: set[str], location: str) -> None:
    if not isinstance(value, dict):
        raise TypeError(f"Expected mapping at {location}")
    unknown = value.keys() - allowed
    if unknown:
        raise ValueError(f"Unknown keys at {location}: {sorted(unknown)}")


def _names(value, location: str, *, unique: bool = True) -> tuple[str, ...]:
    if not isinstance(value, list) or any(not isinstance(item, str) or not item for item in value):
        raise ValueError(f"Expected string list at {location}")
    if unique and len(set(value)) != len(value):
        raise ValueError(f"Duplicate entries at {location}")
    return tuple(value)


@dataclass(frozen=True)
class ResolvedRole:
    role_id: str
    backend: BackendSpec
    system_prompt: str
    skills: tuple[SkillSpec, ...]
    mcp_servers: tuple[MCPServerSpec, ...]
    tool_policy: ToolPolicy
    timeout_sec: float | None
    subagents: dict[str, ResolvedRole]
    description: str = ""
    application_tools: dict[str, ApplicationToolSpec] = field(default_factory=dict)

    def bind(self, registries: dict[str, ToolRegistry] | None = None, *, _modules=None) -> SubagentSpec:
        # 显式 Python 绑定按工具优先于 YAML；创建新表，不修改调用方注册表。
        registries = registries or {}
        modules = {} if _modules is None else _modules
        provided = registries.get(self.role_id, ToolRegistry())
        registry = ToolRegistry()
        for name in self.tool_policy.application:
            try:
                registered = provided.get(name)
            except ValueError:
                definition = self.application_tools.get(name)
                if definition is None:
                    raise ValueError(f"Application tool is not registered or configured: {name}") from None
                registry.register_tool(
                    name, definition.description, definition.input_schema, definition.load_handler(modules)
                )
            else:
                registry.register_tool(name, registered.description, registered.input_schema, registered.handler)
        return SubagentSpec(
            self.role_id,
            self.description,
            self.backend,
            self.system_prompt,
            self.skills,
            self.mcp_servers,
            self.tool_policy,
            registry,
            self.timeout_sec,
            {name: child.bind(registries, _modules=modules) for name, child in self.subagents.items()},
        )


class AgentConfig:
    """Read exactly one explicit project config; no parent-directory search."""

    def __init__(self, path: Path, document: dict):
        _keys(
            document,
            {"version", "root", "backend", "backends", "roles", "mcp_servers", "application_tools"},
            "config",
        )
        if document.get("version") != 1:
            raise ValueError("Agent SDK config version must be 1")
        self.path = path
        self.root = (path.parent / document.get("root", "..")).resolve()
        self.document = document
        definitions = document.get("application_tools", {})
        if not isinstance(definitions, dict):
            raise TypeError("application_tools must be a mapping")
        self.application_tools = {name: self._application_tool(name, raw) for name, raw in definitions.items()}
        _keys(document.get("roles", {}), set(document.get("roles", {})), "roles")
        # 加载即校验全部角色，防止坏配置潜伏到某次委派才暴露。
        for role_id in document.get("roles", {}):
            self.resolve_role(role_id)

    @classmethod
    def load(cls, path: Path) -> AgentConfig:
        path = Path(path).resolve()
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(document, dict):
            raise TypeError("Agent SDK config must be a mapping")
        return cls(path, document)

    def resolve_role(self, role_id: str, _stack: tuple[str, ...] = ()) -> ResolvedRole:
        # 配置图不得有环；运行时 max_depth 不能代替静态循环引用检查。
        if role_id in _stack:
            raise ValueError(f"Cyclic subagent roles: {' -> '.join((*_stack, role_id))}")
        if role_id not in self.document.get("roles", {}):
            raise ValueError(f"Unknown role: {role_id}")
        raw = _expand(self.document["roles"][role_id])
        _keys(raw, {"backend", "system_prompt", "skills", "mcp", "tools", "limits", "subagents"}, role_id)
        backend_id = raw.get("backend", self.document.get("backend"))
        backend = _expand(self.document.get("backends", {}).get(backend_id, {}))
        _keys(backend, {"adapter", "model"}, "backend")
        if backend.get("adapter") != "claude" or not backend.get("model"):
            raise ValueError(f"Role {role_id} requires a configured claude backend and model")
        prompt = raw.get("system_prompt", {})
        _keys(prompt, {"files", "inline"}, "system_prompt")
        texts = [
            (self.root / file).read_text(encoding="utf-8")
            for file in _names(prompt.get("files", []), "system_prompt.files")
        ]
        texts.append(prompt.get("inline", ""))
        # 文件顺序保留，inline 最后追加，让角色职责可以分文件维护。
        system_prompt = "\n\n".join(texts).strip()
        if not system_prompt:
            raise ValueError(f"Role {role_id} needs a nonempty system prompt")
        tools = raw.get("tools", {})
        _keys(tools, {"builtin", "application", "mcp"}, "tools")
        policy = ToolPolicy(*(_names(tools.get(key, []), f"tools.{key}") for key in ("builtin", "application", "mcp")))
        if set(policy.builtin) - BUILTIN_TOOLS.keys():
            raise ValueError(f"Unknown builtin tools: {sorted(set(policy.builtin) - BUILTIN_TOOLS.keys())}")
        if "delegate" in policy.application:
            raise ValueError("delegate is reserved; declare subagents instead")
        servers = tuple(self._server(name) for name in _names(raw.get("mcp", []), "mcp"))
        # 连接服务不等于开放全部工具；授权必须精确到已选择服务中的工具名。
        for name in policy.mcp:
            if "/" not in name or name.split("/", 1)[0] not in {s.id for s in servers} or "*" in name:
                raise ValueError(f"MCP tool must reference a selected server and exact tool: {name}")
        limits = raw.get("limits", {})
        _keys(limits, {"timeout_sec"}, "limits")
        timeout = limits.get("timeout_sec")
        if timeout is not None and (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("timeout_sec must be positive")
        children = {}
        for name, description in raw.get("subagents", {}).items():
            if not isinstance(description, str) or not description.strip():
                raise ValueError(f"Subagent {name} needs a description")
            children[name] = replace(self.resolve_role(name, (*_stack, role_id)), description=description)
        return ResolvedRole(
            role_id,
            BackendSpec(**backend),
            system_prompt,
            tuple(self._skill(item) for item in raw.get("skills", [])),
            servers,
            policy,
            timeout,
            children,
            application_tools={
                name: self.application_tools[name] for name in policy.application if name in self.application_tools
            },
        )

    def _application_tool(self, name: str, raw: dict) -> ApplicationToolSpec:
        # 加载配置只校验声明，不执行工具模块；实际 import 推迟到所选角色 bind。
        if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]*", name) or name == "delegate":
            raise ValueError(f"Invalid or reserved application tool name: {name}")
        _keys(raw, {"description", "input_schema", "handler"}, f"application_tools.{name}")
        description = raw.get("description")
        if not isinstance(description, str) or not description.strip():
            raise ValueError(f"Application tool {name} needs a description")
        schema = raw.get("input_schema")
        if not isinstance(schema, dict) or schema.get("type") != "object":
            raise ValueError(f"Application tool {name} input_schema must have type object")
        Draft202012Validator.check_schema(schema)
        handler = raw.get("handler", {})
        if isinstance(handler, dict) and handler.get("type") == "command":
            return ApplicationToolSpec(
                name, description, schema, command_spec=parse_command(handler, schema, self.root)
            )
        _keys(handler, {"type", "file", "module", "function"}, f"application_tools.{name}.handler")
        if handler.get("type", "python") != "python":
            raise ValueError(f"Unknown application handler type: {handler.get('type')}")
        source_keys = set(handler) & {"file", "module"}
        if len(source_keys) != 1:
            raise ValueError(f"Application tool {name} handler needs exactly one of file or module")
        function = handler.get("function")
        if not isinstance(function, str) or not function.isidentifier():
            raise ValueError(f"Application tool {name} needs a function name")
        source = handler[next(iter(source_keys))]
        if not isinstance(source, str) or not source.strip():
            raise ValueError(f"Application tool {name} needs a nonempty handler source")
        file = (self.root / source).resolve() if "file" in source_keys else None
        if file is not None and (file.suffix != ".py" or not file.is_file()):
            raise ValueError(f"Application tool {name} file must be an existing Python file: {file}")
        if file is None and not all(part.isidentifier() for part in source.split(".")):
            raise ValueError(f"Application tool {name} has an invalid module name")
        return ApplicationToolSpec(name, description, schema, function, file, source if file is None else None)

    def _skill(self, raw: dict) -> SkillSpec:
        # 此处只解析路径；frontmatter 和配套资源在 invocation 准备阶段处理。
        _keys(raw, {"id", "path"}, "skill")
        path = (self.root / raw["path"]).resolve()
        path = path / "SKILL.md" if path.is_dir() else path
        if path.name != "SKILL.md" or not path.is_file():
            raise ValueError(f"Skill must point to SKILL.md: {path}")
        return SkillSpec(raw["id"], path)

    def _server(self, name: str) -> MCPServerSpec:
        # application 留给 SDK 的进程内工具桥，外部服务不能占用这个名称。
        if not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]*", name) or name == "application":
            raise ValueError(f"Invalid or reserved MCP server ID: {name}")
        if name not in self.document.get("mcp_servers", {}):
            raise ValueError(f"Unknown MCP server: {name}")
        raw = _expand(self.document["mcp_servers"][name])
        _keys(raw, {"transport", "command", "args", "cwd", "env", "url", "headers"}, "mcp_server")
        kind = raw.get("transport")
        if kind == "stdio":
            if not raw.get("command") or raw.get("url") or raw.get("headers"):
                raise ValueError(f"Invalid stdio server: {name}")
        elif kind in {"http", "sse"}:
            if not raw.get("url") or any(raw.get(key) for key in ("command", "args", "cwd", "env")):
                raise ValueError(f"Invalid remote server: {name}")
        else:
            raise ValueError(f"Unknown MCP transport: {kind}")
        return MCPServerSpec(
            id=name,
            transport=kind,
            command=raw.get("command"),
            args=_names(raw.get("args", []), "mcp.args", unique=False) if raw.get("args") else (),
            cwd=(self.root / raw["cwd"]).resolve() if raw.get("cwd") else None,
            env=raw.get("env"),
            url=raw.get("url"),
            headers=raw.get("headers"),
        )
