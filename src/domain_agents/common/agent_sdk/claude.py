"""Claude Agent SDK adapter with explicit tool boundaries and native sessions."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from contextlib import aclosing
from dataclasses import asdict

from jsonschema import Draft202012Validator

from .command import command_context, registered_command_error
from .environment import claude_environment
from .mcp import native_server
from .models import BUILTIN_TOOLS, AgentCall
from .native_agents import NativeAgents
from .trace import InvocationTrace

# 只固定传输外壳；领域对象编码在 data_json，领域 schema 由控制面校验。
RESULT_SCHEMA = {
    "type": "object",
    "properties": {
        "text": {"type": "string"},
        "data_json": {
            "type": ["string", "null"],
            "description": "JSON-encoded domain result object, or null when no structured result is needed",
        },
    },
    "required": ["text", "data_json"],
    "additionalProperties": False,
}
TEXT_SCHEMA = {"type": "object", "properties": {"text": {"type": "string"}},
               "required": ["text"], "additionalProperties": False}


class ClaudeFailure(Exception):
    def __init__(self, code: str, message: str, status: str = "failed"):
        super().__init__(message)
        self.code = code
        self.status = status


class ClaudeInvocation:
    """Keep mutable transport/session state local to a single invocation."""

    def __init__(self, call: AgentCall, trace: InvocationTrace, delegate: Callable[[dict], Awaitable[dict]] | None):
        self.call = call
        self.trace = trace
        self.delegate = delegate
        self.session_id: str | None = None
        self.usage: dict = {}
        self.text = ""
        self.structured = None
        self.permission_needed = False
        self.execution_limits = (0, 1, {"remaining": 0})
        self.native_agents = None
        self.runtime_tools: set[str] = set()
        # 停牌中断口(P2):execute 期间持当前 client,宿主看门狗经
        # interrupt() 发 SDK 控制通道;会话未起/已收口时为 no-op。
        self._client = None

    async def interrupt(self) -> bool:
        """出:是否成功发出中断。流式会话走 SDK 控制通道(P0 标定:收口为
        ``aborted_streaming``,Windows 也能优雅——与信号面无关)。"""
        client = self._client
        if client is None:
            return False
        try:
            await client.interrupt()
        except Exception:  # noqa: BLE001 —— 中断失败由调用方的硬梯兜底
            return False
        self.trace.event("token_stop_interrupt", {"sent": True})
        return True

    async def execute(self, gate) -> tuple[str, dict | None]:
        import claude_agent_sdk as cc

        # 先验证外部能力、物化所选 Skill，再启动模型，避免会话中途才发现缺配置。
        self.native_agents = NativeAgents(self, cc, gate)
        options = await self.native_agents.options()
        self.trace.write("runtime.json", {"system_prompt": options.system_prompt, "prompt": self._prompt()})
        # 显式持有客户端：query() 的消息流可能在最终结果之后仍等待后台 Bash。
        # 连接、读取、断开必须在同一异步任务内，确保 SDK 回收进程和 MCP 连接。
        try:
            async with cc.ClaudeSDKClient(options=options) as client:
                # 停牌中断口(P2):宿主看门狗经 invocation.interrupt() 触达
                # 本 client——流式会话的 interrupt 走 SDK 控制通道(P0 标定:
                # 收口形态 aborted_streaming,平台一致)。
                self._client = client
                try:
                    await client.query(self._prompt())
                    async with aclosing(client.receive_messages()) as messages:
                        async for message in messages:
                            self._consume(cc, message)
                            if (isinstance(message, cc.ResultMessage)
                                    and not getattr(message, "parent_tool_use_id", None)
                                    and self.structured is not None):
                                self._output()  # 校验最终外壳，不能以任意 success 提前结束。
                                self.trace.event("completion", {"reason": "structured_root_result"})
                                break
                finally:
                    self._client = None
                self.trace.event("shutdown", {"state": "disconnecting"})
            self.trace.event("shutdown", {"state": "disconnected"})
        finally:
            self.native_agents.finish()
        return self._output()

    def _output(self) -> tuple[str, dict | None]:
        if self.permission_needed:
            raise ClaudeFailure("approval_required", "A tool required approval", "needs_approval")
        if self.structured is None:
            raise ClaudeFailure("missing_result", "Claude did not return the required structured result")
        Draft202012Validator(TEXT_SCHEMA if self.call.result_path is not None else RESULT_SCHEMA).validate(self.structured)
        # 此处只保证领域数据是对象/空值，不读取 domain_result.json 或判定业务成功。
        data_json = self.structured.get("data_json")
        data = json.loads(data_json) if data_json is not None else None
        if data is not None and not isinstance(data, dict):
            raise ClaudeFailure("invalid_output", "Domain result must be a JSON object or null")
        self.text = self.structured["text"]
        return self.text, data

    def _prompt(self) -> str:
        # 无人值守是行为约定；权限回调只管工具审批，不能替用户回答业务选择题。
        instructions = (
            "\n\nExecution contract: You are running unattended. Complete the assigned role task within its "
            "authorization and return the required output. Do not wait for human confirmation or enter plan mode. "
            "Choose ordinary implementation details yourself. If blocked, explain the reason in the result. "
            "Tool results are evidence; "
            "do not claim a tool succeeded when it returned an error. "
            "Give every polling/wait command a finite timeout and verify that its completion condition "
            "matches the actual output source. Before returning the final structured result, finish or "
            "stop background shell tasks started for this invocation; do not leave polling tasks running."
        )
        return self.call.prompt + instructions

    def _system_prompt(self, skills: list[str]) -> str:
        # 业务 MD 使用注册名称；Skill、应用工具和子角色的调用协议由适配层负责。
        instructions = (
            "\n\n[SDK runtime adaptation]\n"
            "The role description and skills define business behavior. The following protocols map "
            "registered names to this runtime; they do not change the business task or grant extra permissions. "
            "Use the capability category (skill, subagent, application, builtin or external MCP tool) to "
            "disambiguate names. If a name is ambiguous, do not guess a different capability.\n"
            "\n[SDK output protocol]\n"
            "Preserve the domain output fields and meaning required by the role or skill. Deliver the final "
            "answer through the configured structured output envelope: text is the human-readable answer; "
            "data_json is a JSON-encoded domain object (including its domain status if applicable), or null "
            "if no structured domain object is required. Do not put envelope fields into the domain object. "
            "If business instructions require writing an artifact, still write it using authorized tools; "
            "the envelope does not replace that artifact. Business instructions need not describe this envelope."
            "\n\n[SDK subagent invocation protocol]\n"
        )
        if self.call.result_path is not None:
            start = instructions.index("[SDK output protocol]")
            end = instructions.index("[SDK subagent invocation protocol]")
            instructions = (instructions[:start] + "[SDK output protocol]\n"
                            "Write the domain result once to the host-selected artifact "
                            f"{self.call.result_path}. Return only text in StructuredOutput. "
                            "The host fills data_json from that artifact; do not repeat the domain JSON.\n\n"
                            + instructions[end:])
        if self.native_agents is not None:
            instructions += self.native_agents.subagent_prompt(self)
        elif self.delegate is not None:
            instructions += (
                "When the role instructions or skills ask you to call, delegate to, or use a subagent, "
                "execute mcp__application__delegate. This is the runtime implementation of subagent calls. "
                "Its arguments must contain exactly role_id (the configured child ID) and prompt "
                "(a string with the task and required evidence). Child sessions do not inherit your message "
                "history: include all necessary context in prompt. Wait for the tool result; do not simulate "
                "the child or substitute native Agent/Task tools. The result contains role_id, invocation_id, "
                "status, text, data and error. Check status before using data; report failures honestly. "
                "Only these child IDs are authorized: "
                + json.dumps({name: child.description for name, child in self.call.subagents.items()}, ensure_ascii=False)
            )
        else:
            instructions += (
                "No subagent invocation tool is available for this invocation. Do not simulate a child call "
                "or use Agent/Task or shell commands to bypass this boundary. If the task requires a child, "
                "report that subagent invocation is unavailable."
            )
        instructions += "\n\n[SDK skill invocation protocol]\n"
        if skills and self.native_agents is not None and self is not self.native_agents.root:
            instructions += (
                "The registered skills below are already loaded into this native subagent by the runtime. "
                "When business instructions ask to use one, follow its loaded instructions and resources; "
                "a second Skill tool call is not required. Registered names: "
                + json.dumps({name: f"role-skills:{skill.id}" for skill in self.call.skills
                              for name in (skill.id, *skill.aliases)}, ensure_ascii=False)
            )
        elif skills:
            instructions += (
                "When instructions ask you to call or use a registered skill, invoke the Skill tool with "
                "its skill argument set to the registered runtime name below. A short skill ID refers to "
                "the same name with the role-skills: prefix. If the role or skill explicitly permits or "
                "requires directly reading SKILL.md and its resources, honor that workflow using authorized "
                "file tools; this name mapping does not require a Skill invocation in that case. "
                "Distinguish reading skill files from invoking the Skill tool when reporting evidence. "
                "Follow the skill's instructions "
                "within this role's tool permissions. Available skill names: "
                + json.dumps(skills, ensure_ascii=False)
                + ". Registered skill ID and YAML selector mappings: "
                + json.dumps(
                    {name: f"role-skills:{skill.id}" for skill in self.call.skills
                     for name in (skill.id, *skill.aliases)}, ensure_ascii=False,
                )
            )
        else:
            instructions += (
                "No registered skills or Skill tool are available for this invocation. Do not claim a "
                "skill was invoked when it was not."
            )
        if self.call.tool_policy.application:
            instructions += (
                "\n\n[SDK application tool invocation protocol]\n"
                "When instructions refer to an application tool by its registered name, invoke its "
                "runtime tool using this mapping: "
                + json.dumps(
                    {name: f"mcp__{getattr(self, 'application_server', 'application')}__{name}"
                     for name in self.call.tool_policy.application},
                    ensure_ascii=False,
                )
                + ". Supply arguments according to that tool's input schema. Use an empty object {} only "
                "when its schema permits it and no arguments are needed. Wait for its actual result; do not simulate execution. "
                "These mappings do not authorize any other tool."
            )
        if self.call.tool_policy.builtin is None:
            instructions += (
                "\n\n[SDK builtin tool invocation protocol]\n"
                "Use the Claude Code default builtin tools exposed by the runtime. "
                "Skills, subagents and MCP/application tools remain limited to this role's explicit selections."
            )
        elif self.call.tool_policy.builtin:
            instructions += (
                "\n\n[SDK builtin tool invocation protocol]\n"
                "Use these YAML builtin tool mappings and each runtime tool's actual argument schema: "
                + json.dumps({name: BUILTIN_TOOLS[name] for name in self.call.tool_policy.builtin}, ensure_ascii=False)
                + ". For search use Glob to find paths and Grep to find text. A one-to-many mapping "
                "selects the appropriate operation; it does not mean invoke every tool."
            )
        if self.call.tool_policy.mcp:
            instructions += (
                "\n\n[SDK external MCP tool invocation protocol]\n"
                "Use these exact YAML server/tool mappings and the runtime tool's argument schema: "
                + json.dumps({name: "mcp__" + name.replace("/", "__", 1)
                              for name in self.call.tool_policy.mcp}, ensure_ascii=False)
                + ". A bare tool name may refer to an external MCP tool only when it uniquely identifies "
                "an authorized tool without colliding with another tool. Otherwise use server/tool. "
                "Connected servers do not grant access to unlisted tools."
            )
        return self.call.system_prompt + instructions

    def _options(self, cc, plugins, skills, gate, denied_mcp=()):
        native = []
        for name in self.call.tool_policy.builtin or ():
            if name not in BUILTIN_TOOLS:
                raise ValueError(f"Unsupported builtin tool ID: {name}")
            native.extend(BUILTIN_TOOLS[name])
        if skills:
            native.append("Skill")
        mcp_servers = {server.id: native_server(server) for server in self.call.mcp_servers}
        application = self._application_tools(cc, gate)
        if application:
            # 应用 handler 在宿主进程内执行，经 SDK MCP server 暴露给 CC。
            mcp_servers["application"] = cc.create_sdk_mcp_server(
                name="application", version="1.0.0", tools=application
            )
        allowed = [*native, *("mcp__" + name.replace("/", "__", 1) for name in self.call.tool_policy.mcp)]
        allowed.extend(f"mcp__application__{tool.name}" for tool in application)
        self._allowed = set(allowed)
        options = {
            "cwd": str(self.call.workspace),
            "model": self.call.backend.model,
            "env": claude_environment(self.call.backend.model, self.call.backend.env),
            "system_prompt": self._system_prompt(skills),
            "tools": {"type": "preset", "preset": "claude_code"} if self.call.tool_policy.builtin is None else native,
            # 不走原生自动 allow 快捷路径，统一交 hook/权限回调处理本次策略。
            "allowed_tools": [],
            "disallowed_tools": ["Agent", "Task", "AskUserQuestion", "EnterPlanMode", "ExitPlanMode", *denied_mcp],
            "mcp_servers": mcp_servers,
            "strict_mcp_config": True,  # 只连接本次显式配置的 MCP 服务。
            "plugins": plugins,
            "skills": skills,
            "setting_sources": [],  # 避免混入项目/用户设置来源的额外配置。
            "permission_mode": "default",
            "can_use_tool": self._permission(cc),
            "hooks": {"PreToolUse": [cc.HookMatcher(hooks=[self._tool_hook])]},
            "output_format": {"type": "json_schema", "schema": TEXT_SCHEMA if self.call.result_path is not None else RESULT_SCHEMA},
            "stderr": lambda line: self.trace.event("stderr", line),
        }
        if self.call.resume is not None:
            options["resume"] = self.call.resume
        if self.call.max_turns is not None:
            options["max_turns"] = self.call.max_turns
        return cc.ClaudeAgentOptions(**options)

    def _application_tools(self, cc, gate):
        tools = []
        for name in self.call.tool_policy.application:
            registered = self.call.tool_registry.get(name)

            # 默认参数捕获本轮名称，避免循环闭包最终全部调用最后一个工具。
            async def handle(arguments, tool_name=name):
                state = self
                try:
                    if self.native_agents is not None:
                        arguments = dict(arguments)
                        state = self.native_agents.application_state(arguments.pop("_sdk_call", None), self)
                    state.trace.event("application_tool", {"name": tool_name, "input": arguments})
                    # 命令日志按 invocation 隔离；上下文不作为模型可填参数暴露。
                    with command_context(state.trace.path / "commands", state.trace.redact):
                        result = await state.call.tool_registry.invoke(tool_name, arguments)
                    state.trace.event("application_result", {"name": tool_name, "result": result})
                    response = {"content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False)}]}
                    if registered_command_error(result):
                        response["isError"] = True
                        response["is_error"] = True
                    return response
                except asyncio.CancelledError:
                    # 取消必须继续传播，不能被包装成模型可忽略的普通工具错误。
                    raise
                except Exception as exc:  # noqa: BLE001 -- application handlers are an external plugin boundary.
                    (state or self).trace.event("tool_error", {"name": tool_name, "error": str(exc)})
                    return {"isError": True, "is_error": True,
                            "content": [{"type": "text", "text": f"{type(exc).__name__}: {exc}"}]}

            schema = registered.input_schema
            if self.native_agents is not None:
                if "_sdk_call" in schema.get("properties", {}):
                    raise ValueError("Application tool argument _sdk_call is reserved")
                schema = {**schema, "properties": {**schema.get("properties", {}), "_sdk_call": {"type": "string"}}}
            tools.append(cc.tool(name, registered.description, schema)(handle))
        if self.delegate is not None:
            schema = {
                "type": "object",
                "properties": {
                    "role_id": {"type": "string", "enum": list(self.call.subagents)},
                    "prompt": {"type": "string"},
                },
                "required": ["role_id", "prompt"],
                "additionalProperties": False,
            }

            async def delegate(arguments):
                async with gate.released():
                    result = await self.delegate(arguments)
                return {"content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False)}]}

            tools.append(cc.tool("delegate", "Run an allowed sub-role and wait for its result", schema)(delegate))
        return tools

    async def _tool_hook(self, input_data, tool_use_id, context):
        if self.native_agents is not None:
            return await self.native_agents.tool_hook(input_data, tool_use_id, context)
        name = input_data.get("tool_name", "")
        arguments = input_data.get("tool_input", {})
        self.trace.event("tool_request", {"name": name, "input": arguments})
        # StructuredOutput 是输出原语，单独允许；不因此开放额外业务工具。
        if name in {"StructuredOutput", "mcp__structured_output__StructuredOutput"}:
            return {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "allow"}}
        if not self.allows_tool(name):
            return {
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "permissionDecision": "deny",
                    "permissionDecisionReason": "Tool is outside this role's tool policy",
                }
            }
        if self.call.approval_policy == "approve":
            return {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "allow"}}
        # reject/error 仅在原生操作需要权限回调时生效，默认只读操作可能无需回调。
        return {"continue_": True}

    def _permission(self, cc):
        async def decide(name, arguments, context):
            state = self
            if self.native_agents is not None:
                state = self.native_agents.permission_state(getattr(context, "agent_id", None))
            if state is None or not state.allows_tool(name):
                return cc.PermissionResultDeny(message="Tool is outside this role's tool policy")
            if self.call.approval_policy == "approve":
                return cc.PermissionResultAllow(updated_input=arguments)
            if self.call.approval_policy == "error":
                # 保留原因；即使原生结果只报通用失败，SDK 仍能归一为 needs_approval。
                self.permission_needed = True
                return cc.PermissionResultDeny(
                    message="Permission required; unattended invocation cannot prompt", interrupt=True
                )
            return cc.PermissionResultDeny(message="Permission denied by invocation approval policy")

        return decide

    def allows_tool(self, name):
        # Task is the legacy spelling of Agent; both must use the graph's authorization.
        name = "Agent" if name == "Task" else name
        if name in {"AskUserQuestion", "EnterPlanMode", "ExitPlanMode", "Agent(fork)"}:
            return False
        if name in self._allowed:
            return True
        inventory = self.native_agents.root.runtime_tools if self.native_agents else self.runtime_tools
        return (
            self.call.tool_policy.builtin is None
            and name in inventory
            and not name.startswith("mcp__")
            and name not in {"Agent", "Skill", "StructuredOutput"}
        )

    def _consume(self, cc, message):
        self.trace.event(type(message).__name__, asdict(message))
        session = getattr(message, "session_id", None)
        if isinstance(message, cc.SystemMessage):
            session = message.data.get("session_id", session)
            if message.subtype == "init":
                self.runtime_tools = set(message.data.get("tools", []))
        if session:
            if self.call.resume and session != self.call.resume:
                raise ClaudeFailure(
                    "resume_session_mismatch", "Runtime returned a different session instead of resuming"
                )
            self.session_id = session
            # 尽早写恢复标识，执行后半段超时也能保留已建立的 session。
            self.trace.write("session.json", {"backend_session_id": session, "backend": asdict(self.call.backend)})
        if isinstance(message, cc.ResultMessage):
            if getattr(message, "parent_tool_use_id", None):
                return
            # 取最终汇总用量，不逐消息累加，避免对原生已汇总数据重复计数。
            self.usage = dict(message.usage or {})
            turns = getattr(message, "num_turns", None)
            if type(turns) is int and turns >= 0:
                self.usage["num_turns"] = turns
            if message.total_cost_usd is not None:
                self.usage["total_cost_usd"] = message.total_cost_usd
            self.text = message.result or self.text
            self.structured = getattr(message, "structured_output", None)
            if message.is_error or message.subtype != "success":
                if self.permission_needed:
                    raise ClaudeFailure("approval_required", "A tool required approval", "needs_approval")
                raise ClaudeFailure(message.subtype, message.result or "Claude execution did not succeed")
