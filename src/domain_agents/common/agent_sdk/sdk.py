"""Standalone role invocation, configuration loading, and bounded delegation."""

from __future__ import annotations

import asyncio
import json
import math
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

from .claude import ClaudeFailure, ClaudeInvocation
from .config import AgentConfig
from .models import AgentCall, AgentResult, ToolRegistry
from .trace import InvocationTrace


def _describe_exception(exc: BaseException) -> str:
    """Flatten ``ExceptionGroup`` sub-exceptions into the message text.

    ``asyncio.TaskGroup``/anyio machinery wraps the real failure (e.g. a
    ``validate_mcp`` ``ValueError`` naming the missing tool) in an
    ``ExceptionGroup`` whose own ``str()`` only says "N sub-exceptions" —
    the actionable message is one level deeper and gets lost without this.
    """
    if isinstance(exc, BaseExceptionGroup):
        inner = "; ".join(_describe_exception(sub) for sub in exc.exceptions)
        return f"{type(exc).__name__}({inner})"
    return f"{type(exc).__name__}: {exc}"


class ExecutionGate:
    """A parent waiting for a child gives its execution slot back temporarily."""

    def __init__(self, semaphore: asyncio.Semaphore):
        self.semaphore = semaphore
        self.held = False
        self._delegate_lock = asyncio.Lock()

    async def acquire(self):
        await self.semaphore.acquire()
        self.held = True

    def release(self):
        if self.held:
            self.held = False
            self.semaphore.release()

    @asynccontextmanager
    async def released(self):
        # 同一父调用串行委派；等待子角色前归还名额，单并发时也不会父等子死锁。
        async with self._delegate_lock:
            self.release()
            yield
            await self.acquire()


class AgentSDK:
    """Invoke configured roles without depending on the Tuner coordinator."""

    def __init__(
        self,
        *,
        max_depth: int = 2,
        max_concurrency: int = 4,
        project_root: Path | None = None,
        config_path: Path | None = None,
        max_calls: int = 32,
    ):
        if max_depth < 0 or max_concurrency < 1 or max_calls < 1:
            raise ValueError("Invalid SDK execution limits")
        self.max_depth = max_depth
        self.max_calls = max_calls
        self.max_concurrency = max_concurrency
        self.project_root = Path(project_root).resolve() if project_root else None
        self.config_path = Path(config_path).resolve() if config_path else None
        self._semaphore = asyncio.Semaphore(max_concurrency)
        # 这些状态只在本实例生效；跨进程的会话和资源互斥由编排层负责。
        self._resuming: set[str] = set()
        self._tasks: set[asyncio.Task] = set()
        self._closed = False
        # 停牌中断口(P2):宿主看门狗注册的回调,每次根 invocation 建立/
        # 收口时通知(回调收到 ClaudeInvocation——它的 interrupt() 直达
        # 当前流式 client)。子 invocation 不通知:停牌只打断根会话。
        self.on_invocation = None

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        await self.aclose()

    async def run_role(
        self,
        role_id: str,
        *,
        prompt: str,
        workspace: Path,
        run_dir: Path,
        run_id: str,
        invocation_id: str | None = None,
        tool_registry: ToolRegistry | None = None,
        role_tools: dict[str, ToolRegistry] | None = None,
        approval_policy: str = "approve",
        timeout_sec: float | None = None,
        resume: str | None = None,
        max_turns: int | None = None,
        cooperative_budget: bool = False,
        result_path: Path | None = None,
    ) -> AgentResult:
        """Reload YAML and bind tools. Cooperative owners stop internally and keep
        their summary session alive, without an SDK invocation deadline.
        """
        # 配置来源与执行 workspace 分离，候选 worktree 无需复制项目注册配置。
        path = self.config_path or (self.project_root or Path(workspace).resolve()) / ".tuner" / "agent-sdk.yaml"
        role = AgentConfig.load(path).resolve_role(role_id)
        registries = dict(role_tools or {})
        # 顶层显式绑定优先；复制 mapping，避免改写调用方传入的角色工具表。
        if tool_registry is not None:
            registries[role_id] = tool_registry
        bound = role.bind(registries)
        # Existing callers retain their role timeout; opt-in owners manage it internally.
        budgets = [] if cooperative_budget else [value for value in (timeout_sec, role.timeout_sec) if value is not None]
        return await self.run(
            AgentCall(
                role_id=role_id,
                backend=bound.backend,
                system_prompt=bound.system_prompt,
                skills=bound.skills,
                mcp_servers=bound.mcp_servers,
                tool_policy=bound.tool_policy,
                tool_registry=bound.tool_registry,
                subagents=bound.subagents,
                run_id=run_id,
                invocation_id=invocation_id or uuid4().hex,
                prompt=prompt,
                workspace=Path(workspace).resolve(),
                run_dir=Path(run_dir).resolve(),
                approval_policy=approval_policy,
                timeout_sec=min(budgets) if budgets else None,
                resume=resume,
                max_turns=max_turns,
                result_path=Path(result_path).resolve() if result_path is not None else None,
            )
        )

    async def run(self, call: AgentCall) -> AgentResult:
        # 显式装配入口不读 YAML；每个顶层调用单独计数，子树共享此预算。
        self._validate(call)
        return await self._run(call, depth=0, parent=None, budget={"remaining": self.max_calls})

    def _validate(self, call: AgentCall) -> None:
        if self._closed:
            raise RuntimeError("AgentSDK is closed")
        if call.backend.adapter != "claude":
            raise ValueError("Only the claude backend is implemented")
        if not isinstance(call.backend.model, str) or not call.backend.model.strip():
            raise ValueError("A nonempty backend model is required")
        if not isinstance(call.backend.env, dict) or any(
            not isinstance(key, str) or not isinstance(value, str) for key, value in call.backend.env.items()
        ):
            raise ValueError("Backend env must map strings to strings")
        if call.approval_policy not in {"approve", "reject", "error"}:
            raise ValueError("approval_policy must be approve, reject, or error")
        if call.resume is not None and (not isinstance(call.resume, str) or not call.resume.strip()):
            raise ValueError("resume must be a nonempty session ID or None")
        if call.max_turns is not None and (type(call.max_turns) is not int or call.max_turns < 1):
            raise ValueError("max_turns must be a positive integer or None")
        if not call.run_id or not call.invocation_id or not call.role_id:
            raise ValueError("run_id, invocation_id, and role_id are required")
        if call.timeout_sec is not None and (not math.isfinite(call.timeout_sec) or call.timeout_sec <= 0):
            raise ValueError("timeout_sec must be positive and finite")
        if not Path(call.workspace).is_dir():
            raise ValueError("workspace must be an existing directory")
        for name in call.tool_policy.application:
            call.tool_registry.get(name)

    async def _run(self, call: AgentCall, *, depth: int, parent: str | None, budget: dict) -> AgentResult:
        self._validate(call)
        # trace 创建在执行异常归一范围之外；记录目录冲突/不可写需向宿主抛出。
        trace = InvocationTrace(call, parent)
        state = ClaudeInvocation(call, trace, None)
        # Native children and independent sessions consume the same call-tree budget.
        state.execution_limits = (self.max_depth - depth, self.max_concurrency, budget)
        if depth == 0 and self.on_invocation is not None:
            try:
                self.on_invocation(state)
            except Exception:  # noqa: BLE001 —— 观察口失败不碰执行主路径
                pass
        state.delegate_factory = lambda child_call, child_trace, child_depth: self._delegate(
            child_call, child_trace, depth + child_depth, budget, deadline
        )
        gate = ExecutionGate(self._semaphore)
        status, error, data = "completed", None, None
        claimed_session = False
        task = asyncio.current_task()
        deadline = asyncio.get_running_loop().time() + call.timeout_sec if call.timeout_sec else None
        self._tasks.add(task)
        try:
            if budget["remaining"] <= 0:
                raise ClaudeFailure("call_budget_exhausted", "Delegation call budget exhausted")
            budget["remaining"] -= 1
            if call.resume:
                # 防同一实例并发写同一会话；失败时不悄悄改成新会话。
                if call.resume in self._resuming:
                    raise ClaudeFailure("session_busy", "This session is already being resumed")
                self._resuming.add(call.resume)
                claimed_session = True
            if call.subagents and depth < self.max_depth:
                state.delegate = self._delegate(call, trace, depth, budget, deadline)
            # 排队时间也计入时限，不只限制模型生成阶段。
            async with asyncio.timeout(call.timeout_sec):
                await gate.acquire()
                _, data = await state.execute(gate)
                if call.result_path is not None:
                    try:
                        def reject_constant(value):
                            raise ValueError(f"non-finite JSON constant: {value}")
                        data = json.loads(Path(call.result_path).read_text(encoding="utf-8"),
                                          parse_constant=reject_constant)
                        if not isinstance(data, dict):
                            raise ValueError("domain result must be a JSON object")
                        data_json = json.dumps(data, ensure_ascii=False, allow_nan=False)
                    except (OSError, ValueError) as exc:
                        data = None
                        raise ClaudeFailure("result_read_error", f"Cannot read result artifact {call.result_path}: {exc}") from exc
                    trace.write("structured-output.json", {"text": state.text, "data_json": data_json})
                    trace.event("result_source", {"path": str(call.result_path)})
        except TimeoutError:
            status, error = "timed_out", {"code": "timeout", "message": "Invocation deadline exceeded"}
        except asyncio.CancelledError:
            status, error = "cancelled", {"code": "cancelled", "message": "Invocation cancelled"}
        except ClaudeFailure as exc:
            status, error = exc.status, {"code": exc.code, "message": str(exc)}
        except Exception as exc:  # noqa: BLE001 -- normalize third-party SDK errors at the public boundary.
            status, error = "failed", {"code": "backend_error", "message": _describe_exception(exc)}
        finally:
            gate.release()
            if claimed_session:
                self._resuming.discard(call.resume)
            self._tasks.discard(task)
        error = trace.redact(error)
        # 外层状态由实际执行填充，不能用模型 data.status 替代超时/取消等信息。
        result = AgentResult(
            call.role_id,
            call.run_id,
            call.invocation_id,
            status,
            state.text,
            data,
            state.session_id,
            state.usage,
            trace.path,
            error,
        )
        trace.write("result.json", result)
        # 子调用先留记录再传播取消，确保父调用不会把取消当作普通工具结果吞掉。
        if parent is not None and status == "cancelled":
            raise asyncio.CancelledError
        return result

    def _delegate(self, parent_call, trace, depth, budget, deadline):
        async def invoke(arguments):
            if set(arguments) != {"role_id", "prompt"}:
                return {"status": "failed", "error": "delegate only accepts role_id and prompt"}
            role_id = arguments["role_id"]
            child = parent_call.subagents.get(role_id)
            if child is None or not isinstance(arguments["prompt"], str):
                return {"status": "failed", "error": "Unknown sub-role or invalid prompt"}
            # 只继承 run/目录/审批策略，能力全部换成子角色配置，并新建独立会话。
            child_call = replace(
                parent_call,
                role_id=role_id,
                backend=child.backend,
                system_prompt=child.system_prompt,
                skills=child.skills,
                mcp_servers=child.mcp_servers,
                tool_policy=child.tool_policy,
                tool_registry=child.tool_registry,
                subagents=child.subagents,
                invocation_id=uuid4().hex,
                prompt=arguments["prompt"],
                resume=None,
                result_path=None,
                timeout_sec=child.timeout_sec,
            )
            if deadline is not None:
                # 父时限使用单调时钟；子角色不能超过父调用剩余时间。
                remaining = max(0.000001, deadline - asyncio.get_running_loop().time())
                child_call = replace(child_call, timeout_sec=min(remaining, child.timeout_sec or remaining))
            task = asyncio.create_task(
                self._run(child_call, depth=depth + 1, parent=parent_call.invocation_id, budget=budget)
            )
            try:
                result = await task
            finally:
                if not task.done():
                    task.cancel()
                    await task
            response = {
                "role_id": role_id,
                "invocation_id": result.invocation_id,
                "status": result.status,
                "text": result.text,
                "data": result.data,
                "error": result.error,
            }
            trace.event("delegation_result", response)
            return response

        return invoke

    async def aclose(self) -> None:
        # 等待活动调用的 finally 清理，不只是给 task 发取消信号。
        self._closed = True
        tasks = [task for task in self._tasks if task is not asyncio.current_task()]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
