"""Execute declared argv tools with bounded output and invocation-local evidence."""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
import signal
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from string import Formatter
from uuid import uuid4

import anyio

_context = ContextVar("agent_sdk_command_context", default=None)


@contextmanager
def command_context(directory, redact):
    token = _context.set((directory, redact))
    try:
        yield
    finally:
        _context.reset(token)


class CommandResult(dict):
    """Only SDK command results carry automatic MCP error semantics."""


def registered_command_error(result):
    return isinstance(result, CommandResult) and result["status"] != "completed"


async def stop_tree(process):
    # 独立进程组涵盖 CLI 派生的负载进程；Windows 通过 taskkill 终止整棵树。
    if os.name == "nt":
        if process.returncode is None:
            killer = await asyncio.create_subprocess_exec(
                "taskkill",
                "/PID",
                str(process.pid),
                "/T",
                "/F",
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            await killer.wait()
            if process.returncode is None:
                process.kill()
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    await process.wait()


@dataclass(frozen=True)
class CommandSpec:
    command: str
    args: tuple[str, ...]
    cwd: Path
    env: dict[str, str]
    timeout_sec: float
    output_format: str
    max_output_bytes: int

    async def invoke(self, arguments: dict) -> CommandResult:
        context = _context.get()
        if context is None:
            raise RuntimeError("Command tools must run through AgentSDK with an invocation trace")
        directory, redact = context
        directory = directory / uuid4().hex
        directory.mkdir(parents=True)
        # 仅 args 支持标量替换，不做 shell 拼接，不允许模型指定可执行文件或环境变量。
        values = {}
        for key, value in arguments.items():
            if isinstance(value, (dict, list)) or value is None:
                continue
            values[key] = str(value).lower() if isinstance(value, bool) else str(value)
        argv = [self.command, *(arg.format_map(values) for arg in self.args)]
        buffers = {"stdout": bytearray(), "stderr": bytearray()}
        process = None
        readers = []
        finished = None
        overflow = asyncio.Event()
        status, error, data = "completed", None, None

        async def drain(name, stream):
            while chunk := await stream.read(65536):
                buffer = buffers[name]
                remaining = self.max_output_bytes - len(buffer)
                buffer.extend(chunk[:remaining])
                if len(chunk) > remaining:
                    overflow.set()

        async def check_limit():
            await overflow.wait()
            raise ValueError("output_limit")

        try:
            # shield 避免取消恰好落在启动期间而遗失已创建的进程句柄。
            launch = asyncio.create_task(
                asyncio.create_subprocess_exec(
                    *argv,
                    cwd=self.cwd,
                    env={**os.environ, **self.env},
                    stdin=asyncio.subprocess.DEVNULL,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    start_new_session=os.name != "nt",
                )
            )
            try:
                process = await asyncio.shield(launch)
            except asyncio.CancelledError:
                with anyio.CancelScope(shield=True):
                    process = await launch
                raise
            async with asyncio.timeout(self.timeout_sec):
                readers = [asyncio.create_task(drain(name, getattr(process, name))) for name in buffers]
                limit_task = asyncio.create_task(check_limit())
                readers.append(limit_task)
                # limit_task 不参与成功完成条件；FIRST_COMPLETED 监视超限或正常退出。
                finished = asyncio.gather(*readers[:-1], process.wait())
                await asyncio.wait([finished, limit_task], return_when=asyncio.FIRST_COMPLETED)
                if overflow.is_set():
                    raise ValueError("output_limit")
                await finished
            if process.returncode != 0:
                status, error = "failed", "nonzero_exit"
            elif self.output_format == "json":
                try:
                    data = json.loads(buffers["stdout"].decode("utf-8-sig"), parse_constant=_invalid_constant)
                except (ValueError, UnicodeError):
                    status, error = "failed", "invalid_json"
        except TimeoutError:
            status, error = "timed_out", "command_timeout"
        except asyncio.CancelledError:
            status, error = "cancelled", "cancelled"
            raise
        except (OSError, ValueError) as exc:
            status, error = "failed", "output_limit" if str(exc) == "output_limit" else "command_error"
        finally:
            # CC 的 MCP bridge 使用 AnyIO 的持续取消；单独 asyncio.shield 仍会
            # 在每个 await 收到取消，必须保护整段清理及证据落盘。
            with anyio.CancelScope(shield=True):
                await self._finish(process, finished, readers)

            # 完整有界日志脱敏后保存，模型仅收到最多 8K 字符的预览。
            def clean(value):
                value = redact(value)
                if isinstance(value, str):
                    for secret in self.env.values():
                        if secret:
                            value = value.replace(secret, "[REDACTED]")
                elif isinstance(value, dict):
                    value = {key: clean(item) for key, item in value.items()}
                elif isinstance(value, list):
                    value = [clean(item) for item in value]
                return value

            streams = {name: clean(value.decode("utf-8", errors="replace")) for name, value in buffers.items()}
            for name, value in streams.items():
                (directory / f"{name}.log").write_text(value, encoding="utf-8")
            result = CommandResult(
                status=status,
                exit_code=process.returncode if process else None,
                error=error,
                stdout=streams["stdout"][:8192],
                stderr=streams["stderr"][:8192],
                data=clean(data),
                stdout_log=str(directory / "stdout.log"),
                stderr_log=str(directory / "stderr.log"),
            )
            (directory / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        return result

    @staticmethod
    async def _finish(process, finished, readers):
        if process is not None:
            # 读管道必须保持活跃直到进程退出，否则满管道可能让 wait 永久阻塞。
            await stop_tree(process)
        if finished is not None:
            await asyncio.gather(finished, return_exceptions=True)
        for reader in readers:
            if not reader.done():
                reader.cancel()
        await asyncio.gather(*readers, return_exceptions=True)


def _invalid_constant(value):
    raise ValueError(f"Invalid JSON constant: {value}")


def parse_command(raw: dict, schema: dict, root: Path, environment=None) -> CommandSpec:
    allowed = {"type", "command", "args", "cwd", "env", "timeout_sec", "output"}
    if raw.keys() - allowed:
        raise ValueError(f"Unknown command handler keys: {sorted(raw.keys() - allowed)}")
    command = raw.get("command")
    if not isinstance(command, str) or not command.strip() or "\x00" in command:
        raise ValueError("Command handler needs a command")
    # 路径形式相对 root；裸命令通过部署环境 PATH 查找。
    if "/" in command or "\\" in command:
        command = str((root / command).resolve())
    if Path(command).suffix.lower() in {".cmd", ".bat"}:
        raise ValueError("Use a native executable; .cmd/.bat tools require an explicit shell executable")
    args = raw.get("args", [])
    if not isinstance(args, list) or any(not isinstance(arg, str) for arg in args):
        raise TypeError("Command args must be a string list")
    properties = schema.get("properties", {})
    for arg in args:
        for _, field, format_spec, conversion in Formatter().parse(arg):
            if field is not None and (
                field not in properties
                or not field.isidentifier()
                or format_spec
                or conversion
                or properties[field].get("type") not in {"string", "integer", "number", "boolean"}
            ):
                raise ValueError("Command placeholders must reference scalar input_schema properties")
    cwd = raw.get("cwd", ".")
    if not isinstance(cwd, str) or not (root / cwd).resolve().is_dir():
        raise ValueError("Command cwd must be an existing directory relative to root")
    env = raw.get("env", {})
    if not isinstance(env, dict) or any(not isinstance(k, str) or not isinstance(v, str) for k, v in env.items()):
        raise TypeError("Command env must map strings to strings")

    def expand(match):
        name = match[1]
        source = os.environ if environment is None else environment
        if name not in source:
            raise ValueError(f"Missing environment variable: {name}")
        return source[name]

    env = {key: re.sub(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}", expand, value) for key, value in env.items()}
    timeout = raw.get("timeout_sec", 300)
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Command timeout_sec must be positive and finite")
    output = raw.get("output", {})
    if not isinstance(output, dict) or output.keys() - {"format", "max_output_bytes"}:
        raise ValueError("Unknown command output configuration")
    kind, limit = output.get("format", "text"), output.get("max_output_bytes", 1048576)
    if kind not in {"text", "json"}:
        raise ValueError("Command output format must be text or json")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("Command max_output_bytes must be a positive integer")
    return CommandSpec(command, tuple(args), (root / cwd).resolve(), env, timeout, kind, limit)
