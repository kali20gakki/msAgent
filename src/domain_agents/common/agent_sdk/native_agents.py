"""Compile a role graph into Claude's native agents, with per-agent policy hooks."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import replace
from uuid import uuid4

from .mcp import native_server, validate_mcp
from .models import BUILTIN_TOOLS
from .skills import materialize_skills
from .trace import InvocationTrace

OUTPUT_TOOLS = {"StructuredOutput", "mcp__structured_output__StructuredOutput"}
ENV_MODELS = {"ANTHROPIC_MODEL", "ANTHROPIC_SMALL_FAST_MODEL", "CLAUDE_MODEL"}
BLOCKED_TOOLS = ["AskUserQuestion", "EnterPlanMode", "ExitPlanMode", "Agent(fork)"]


class NativeAgents:
    """One native session owns its graph; unknown child identities fail closed."""

    def __init__(self, root, cc, gate):
        self.root, self.cc, self.gate = root, cc, gate
        self.max_depth, self.concurrency, self.budget = root.execution_limits
        self.templates = {root.call.role_id: root}
        self.native_children = {}
        self.independent_children = {}
        self.active = {}
        self.pending = {}
        self.bridge_tokens = {}
        self.reserved = set()
        self.plugins = []
        self.servers = {}
        self._collect(root, (), 0)

    def _collect(self, state, stack, depth):
        role = state.call.role_id
        if role in stack:
            raise ValueError(f"Cyclic subagent roles: {role}")
        self.native_children.setdefault(role, {})
        self.independent_children.setdefault(role, {})
        state.native_agents = self
        state.application_server = (
            "application" if state is self.root else "role_" + hashlib.sha256(role.encode()).hexdigest()[:12]
        )
        if self.max_depth == 0:
            return
        for name, child in state.call.subagents.items():
            if name != child.role_id:
                raise ValueError("Subagent key must equal its role_id")
            if name in (*stack, role):
                raise ValueError(f"Cyclic subagent roles: {name}")
            root_env = {k: v for k, v in self.root.call.backend.env.items() if k not in ENV_MODELS}
            child_env = {k: v for k, v in child.backend.env.items() if k not in ENV_MODELS}
            # Native agents share process environment. A separate deadline also requires an independent call.
            if child.backend.adapter != "claude" or child_env != root_env or child.timeout_sec is not None:
                self.independent_children[role][name] = child
                continue
            self.native_children[role][name] = child
            if name in self.templates:
                previous = self.templates[name].call
                fields = ("backend", "system_prompt", "skills", "mcp_servers", "tool_policy", "subagents")
                if any(getattr(previous, f) != getattr(child, f) for f in fields):
                    raise ValueError(f"Conflicting native role definition: {name}")
                for tool in child.tool_policy.application:
                    if previous.tool_registry.get(tool) != child.tool_registry.get(tool):
                        raise ValueError(f"Conflicting native role tool binding: {name}/{tool}")
                continue
            call = replace(
                self.root.call, role_id=name, backend=child.backend, system_prompt=child.system_prompt,
                skills=child.skills, mcp_servers=child.mcp_servers, tool_policy=child.tool_policy,
                tool_registry=child.tool_registry, subagents=child.subagents, resume=None, result_path=None,
            )
            template = type(state)(call, self.root.trace, None)
            self.templates[name] = template
            self._collect(template, (*stack, role), depth + 1)

    def subagent_prompt(self, state):
        role = state.call.role_id
        native = {k: v.description for k, v in self.native_children[role].items()}
        independent = {k: v.description for k, v in self.independent_children[role].items()}
        text = "Registered native subagents (use Agent with the registered name): " + json.dumps(native, ensure_ascii=False)
        if independent:
            text += (
                ". Independent role jobs use mcp__" + state.application_server
                + "__delegate with role_id and prompt: " + json.dumps(independent, ensure_ascii=False)
            )
        text += (
            ". Supply the task and necessary evidence, wait for the actual report, and preserve its "
            "domain data. Spawn children fresh in the foreground: never pass run_in_background or "
            "resume in the Agent request — the runtime rejects background or resumed spawns. "
        )
        if state is not self.root:
            text += (
                "Return your final report as a JSON object with text and data_json (a JSON-encoded domain object "
                "or null). This is a native Agent report, not a separate session's AgentResult. "
            )
        return text

    async def options(self):
        # A single session loads the union; hooks and each AgentDefinition restrict the role's subset.
        selected = {}
        for state in self.templates.values():
            # Session-wide native messages can contain a descendant's MCP diagnostics.
            for server in state.call.mcp_servers:
                self.root.trace._secrets.extend((server.env or {}).values())
                self.root.trace._secrets.extend((server.headers or {}).values())
            for skill in state.call.skills:
                if skill.id in selected and selected[skill.id].path != skill.path:
                    raise ValueError(f"Conflicting native skill ID: {skill.id}")
                selected[skill.id] = skill
        self.plugins, all_skills = materialize_skills(tuple(selected.values()), self.root.trace.path)
        builtin = set()
        denied_mcp = set()
        for role, state in self.templates.items():
            state._skills = [f"role-skills:{skill.id}" for skill in state.call.skills]
            denied_mcp.update(await validate_mcp(state.call.mcp_servers, state.call.tool_policy.mcp))
            native = [tool for name in state.call.tool_policy.builtin or () for tool in BUILTIN_TOOLS[name]]
            if state._skills:
                native.append("Skill")
            if self.native_children[role]:
                native.append("Agent")
            builtin.update(native)
            state._allowed = set(native)
            state._allowed.update("mcp__" + name.replace("/", "__", 1) for name in state.call.tool_policy.mcp)
            for server in state.call.mcp_servers:
                config = native_server(server)
                if server.id in self.servers and self.servers[server.id] != config:
                    raise ValueError(f"Conflicting native MCP server: {server.id}")
                self.servers[server.id] = config
            state.delegate = None
            tools = state._application_tools(self.cc, self.gate)
            if self.independent_children[role]:
                tools.append(self._bridge_tool(state))
            if tools:
                if state.application_server in self.servers:
                    raise ValueError(f"Reserved application server: {state.application_server}")
                self.servers[state.application_server] = self.cc.create_sdk_mcp_server(
                    name=state.application_server, version="1.0.0", tools=tools,
                )
                state._allowed.update(f"mcp__{state.application_server}__{tool.name}" for tool in tools)
        # Start with ordinary root options, then replace the native graph's session-wide inventory.
        options = self.root._options(self.cc, self.plugins, self.root._skills, self.gate)
        # _options computes the root set; restore the graph-aware inventory.
        self.root._allowed = self._allowed_for(self.root)
        options.tools = (
            {"type": "preset", "preset": "claude_code"}
            if any(state.call.tool_policy.builtin is None for state in self.templates.values())
            else sorted(builtin)
        )
        options.mcp_servers = self.servers
        options.skills = all_skills
        # Task is a legacy alias of Agent; banning it also hides Agent in current CLIs.
        selected_tools = set().union(*(self._allowed_for(state) for state in self.templates.values()))
        options.disallowed_tools = [*BLOCKED_TOOLS, *sorted(denied_mcp - selected_tools)]
        if not any(self.native_children.values()):
            options.disallowed_tools.append("Agent")
        options.env.update({
            "CLAUDE_AGENT_SDK_DISABLE_BUILTIN_AGENTS": "1",
            "CLAUDE_CODE_MAX_SUBAGENT_SPAWN_DEPTH": str(max(1, self.max_depth)),
            # Native waiting parents count as live agents, unlike ExecutionGate sessions.
            "CLAUDE_CODE_MAX_CONCURRENT_SUBAGENTS": str(max(self.concurrency, self.max_depth)),
        })
        options.agents = {
            role: self.cc.AgentDefinition(
                description=next(child.description for children in self.native_children.values()
                                 for name, child in children.items() if name == role),
                prompt=state._system_prompt(state._skills) + (
                    "\nFinal report contract: return ONLY one JSON object, no prose or code fences: "
                    '{"text":"brief explanation","data_json":"JSON-encoded business object"}. '
                    "Encode the business object as a JSON string in data_json, or use null if no object is required. "
                    "The parent extracts the original business object from data_json."
                ),
                tools=None if state.call.tool_policy.builtin is None else sorted(state._allowed - {"Skill"}),
                skills=state._skills,
                model=state.call.backend.model,
                maxTurns=state.call.max_turns,
                background=False,
            ) for role, state in self.templates.items() if state is not self.root
        }
        options.hooks.update({
            "SubagentStart": [self.cc.HookMatcher(hooks=[self.start_hook])],
            "SubagentStop": [self.cc.HookMatcher(hooks=[self.stop_hook])],
            "PostToolUse": [self.cc.HookMatcher(hooks=[self.post_hook])],
            "PostToolUseFailure": [self.cc.HookMatcher(hooks=[self.failure_hook])],
        })
        self.root.trace.write("native-agents.json", {
            "roles": list(options.agents), "native_edges": {k: list(v) for k, v in self.native_children.items()},
            "independent_edges": {k: list(v) for k, v in self.independent_children.items()},
        })
        return options

    def _allowed_for(self, state):
        role = state.call.role_id
        names = {tool for name in state.call.tool_policy.builtin or () for tool in BUILTIN_TOOLS[name]}
        if state._skills:
            names.add("Skill")
        if self.native_children[role]:
            names.add("Agent")
        names.update("mcp__" + name.replace("/", "__", 1) for name in state.call.tool_policy.mcp)
        names.update(f"mcp__{state.application_server}__{name}" for name in state.call.tool_policy.application)
        if self.independent_children[role]:
            names.add(f"mcp__{state.application_server}__delegate")
        return names

    def permission_state(self, agent_id):
        if agent_id is None:
            return self.root
        item = self.active.get(agent_id)
        return item[0] if item and not item[3] else None

    def application_state(self, token, template):
        state = self.bridge_tokens.pop(token, None)
        if state is None or state.call.role_id != template.call.role_id:
            raise ValueError("Application tool requires an authorized role request")
        return state

    @staticmethod
    def decision(allow, reason=None, updated=None):
        output = {"hookEventName": "PreToolUse", "permissionDecision": "allow" if allow else "deny"}
        if reason:
            output["permissionDecisionReason"] = reason
        if updated is not None:
            output["updatedInput"] = updated
        return {"hookSpecificOutput": output}

    async def tool_hook(self, data, tool_use_id, context):
        state = self.permission_state(data.get("agent_id"))
        if state is None:
            return self.decision(False, "Unknown or stopped native subagent")
        name, arguments = data.get("tool_name", ""), data.get("tool_input", {})
        state.trace.event("tool_request", {"name": name, "input": arguments, "tool_use_id": tool_use_id})
        name = "Agent" if name == "Task" else name
        if name in OUTPUT_TOOLS:
            return self.decision(state is self.root, "Structured output belongs to the root session")
        if not state.allows_tool(name):
            return self.decision(False, "Tool is outside this role's tool policy")
        if name == "Skill" and arguments.get("skill") not in state._skills:
            return self.decision(False, "Skill is outside this role's selection")
        if name == "Agent":
            role = arguments.get("subagent_type")
            parent_depth = self.active[data["agent_id"]][1] if data.get("agent_id") else 0
            if role not in self.native_children[state.call.role_id] or arguments.get("resume") or arguments.get("run_in_background"):
                return self.decision(False, "Only fresh, foreground registered children are authorized")
            if parent_depth >= self.max_depth:
                return self.decision(False, "Subagent depth exhausted")
            if any(item[1] == role for key, item in self.pending.items() if key != tool_use_id):
                return self.decision(False, "Wait for the previous same-role subagent to start before spawning another")
            if tool_use_id not in self.reserved:
                if self.budget["remaining"] <= 0:
                    return self.decision(False, "Subagent call budget exhausted")
                self.budget["remaining"] -= 1
                self.reserved.add(tool_use_id)
                self.pending[tool_use_id] = (state, role, parent_depth + 1, arguments.get("prompt", ""))
        if name.startswith(f"mcp__{state.application_server}__"):
            if name.endswith("__delegate"):
                depth = self.active[data["agent_id"]][1] if data.get("agent_id") else 0
                if depth >= self.max_depth:
                    return self.decision(False, "Subagent depth exhausted")
            token = uuid4().hex
            self.bridge_tokens[token] = state
            updated = {**arguments, "_sdk_call": token}
            if self.root.call.approval_policy == "approve":
                return self.decision(True, updated=updated)
            return {"hookSpecificOutput": {"hookEventName": "PreToolUse", "updatedInput": updated}}
        if self.root.call.approval_policy == "approve":
            return self.decision(True)
        return {"continue_": True}

    async def start_hook(self, data, tool_use_id, context):
        role, agent_id = data.get("agent_type"), data.get("agent_id")
        # CLI versions may omit the spawn ID here; only a unique pending role is attributable.
        key = tool_use_id if tool_use_id in self.pending else data.get("tool_use_id")
        if key not in self.pending:
            matches = [k for k, v in self.pending.items() if v[1] == role]
            if len(matches) == 1:
                key = matches[0]
        pending = self.pending.pop(key, None)
        if not pending or pending[1] != role or not agent_id or agent_id in self.active:
            raise RuntimeError("Cannot attribute native subagent start to an authorized spawn")
        parent, _, depth, prompt = pending
        template = self.templates[role]
        call = replace(template.call, invocation_id=uuid4().hex, prompt=prompt)
        trace = InvocationTrace(call, parent.call.invocation_id)
        state = type(self.root)(call, trace, None)
        state._skills, state._allowed = template._skills, self._allowed_for(template)
        state.application_server, state.native_agents = template.application_server, self
        trace.write("runtime.json", {"system_prompt": template._system_prompt(template._skills), "prompt": prompt,
                                     "native_agent_id": agent_id})
        trace.write("session.json", {"backend_session_id": data.get("session_id"), "native_agent_id": agent_id})
        trace.event("native_subagent_start", data)
        self.active[agent_id] = [state, depth, key, False]
        # Role skills are preloaded by AgentDefinition.skills, without requiring a Skill tool call.
        trace.event("skills_loaded", {"skills": state._skills})
        return {"continue_": True}

    def _result(self, state, agent_id, status, text, data=None, error=None):
        state.trace.write("result.json", {
            "role_id": state.call.role_id, "run_id": state.call.run_id,
            "invocation_id": state.call.invocation_id, "status": status,
            "text": text, "data": data, "backend_session_id": self.root.session_id,
            "native_agent_id": agent_id, "usage": {}, "trace_dir": str(state.trace.path), "error": error,
        })

    async def stop_hook(self, data, tool_use_id, context):
        agent_id = data.get("agent_id")
        item = self.active.get(agent_id)
        if item is None:
            raise RuntimeError("Unknown native subagent stop")
        state = item[0]
        text = data.get("last_assistant_message", "")
        try:
            candidates = [text.strip(), *re.findall(r"```(?:json)?\s*([\s\S]*?)```", text)]
            report = None
            for candidate in reversed(candidates):
                try:
                    value = json.loads(candidate)
                except ValueError:
                    continue
                if isinstance(value, dict):
                    report = value
                    break
            if report is None:
                raise ValueError("Native Agent report has no JSON object")
            # A domain-only JSON report is also a valid native response; normalize at the boundary.
            if "data_json" not in report:
                report = {"text": text, "data_json": json.dumps(report, ensure_ascii=False)}
            # Native reports arrive as text, and the model may embed the domain object directly.
            domain = report["data_json"]
            if domain is not None and not isinstance(domain, dict):
                domain = json.loads(domain)
            if domain is not None and not isinstance(domain, dict):
                raise ValueError("Domain result must be an object or null")
            self._result(state, agent_id, "completed", report["text"], domain)
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            self._result(state, agent_id, "failed", text, error={"code": "invalid_output", "message": str(exc)})
        state.trace.event("native_subagent_stop", data)
        item[3] = True
        return {"continue_": True}

    async def post_hook(self, data, tool_use_id, context):
        state = self.permission_state(data.get("agent_id"))
        if state is None:
            return {"continue_": True}
        state.trace.event("tool_result", data)
        return {"continue_": True}

    async def failure_hook(self, data, tool_use_id, context):
        self.pending.pop(tool_use_id, None)
        state = self.permission_state(data.get("agent_id"))
        (state or self.root).trace.event("tool_failure", data)
        return {"continue_": True}

    def _bridge_tool(self, template):
        schema = {
            "type": "object", "properties": {
                "role_id": {"type": "string", "enum": list(self.independent_children[template.call.role_id])},
                "prompt": {"type": "string"}, "_sdk_call": {"type": "string"},
            }, "required": ["role_id", "prompt"], "additionalProperties": False,
        }

        async def invoke(arguments):
            state = self.bridge_tokens.pop(arguments.get("_sdk_call"), None)
            if state is None or state.call.role_id != template.call.role_id:
                raise ValueError("Independent delegation requires an authorized tool request")
            depth = next((item[1] for item in self.active.values() if item[0] is state), 0)
            call = replace(state.call, subagents=self.independent_children[state.call.role_id])
            delegate = self.root.delegate_factory(call, state.trace, depth)
            async with self.gate.released():
                result = await delegate({k: arguments[k] for k in ("role_id", "prompt")})
            return {"content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False)}]}

        return self.cc.tool("delegate", "Run an independently configured role job", schema)(invoke)

    def finish(self):
        for agent_id, (state, _, _, stopped) in self.active.items():
            if not stopped:
                self._result(state, agent_id, "failed", "", error={
                    "code": "native_subagent_incomplete", "message": "Session ended before subagent stop",
                })
