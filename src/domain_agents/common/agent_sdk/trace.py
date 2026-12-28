"""Per-invocation diagnostics with credential redaction and early session capture."""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path

from .models import AgentCall


class InvocationTrace:
    def __init__(self, call: AgentCall, parent: str | None):
        digest = hashlib.sha256(call.invocation_id.encode()).hexdigest()[:24]
        self.path = Path(call.run_dir).resolve() / "agent-sdk" / "invocations" / digest
        # 同一 run_dir 下不覆盖重复调用；哈希目录名也避免原始 ID 中路径字符的影响。
        self.path.mkdir(parents=True, exist_ok=False)
        # 启发式脱敏仅处理 SDK 记录，不保证覆盖任意秘密，也不修改 CC 原生 transcript。
        self._secrets = [
            value
            for name, value in os.environ.items()
            if re.search(r"TOKEN|SECRET|PASSWORD|API_KEY", name, re.IGNORECASE) and len(value) >= 6
        ]
        for server in call.mcp_servers:
            self._secrets.extend((server.headers or {}).values())
            self._secrets.extend((server.env or {}).values())
        self._secrets.extend(
            value for key, value in call.backend.env.items()
            if key not in {"CLAUDE_MODEL", "ANTHROPIC_MODEL", "ANTHROPIC_SMALL_FAST_MODEL", "CLAUDE_CODE_DISABLE_ADVISOR_TOOL"}
        )
        self.write(
            "input.json",
            {
                "run_id": call.run_id,
                "invocation_id": call.invocation_id,
                "parent_invocation_id": parent,
                "role_id": call.role_id,
                "backend": asdict(call.backend),
                "prompt": call.prompt,
                "system_prompt": call.system_prompt,
                "workspace": str(call.workspace),
                "run_dir": str(call.run_dir),
                "resume": call.resume,
                "timeout_sec": call.timeout_sec,
                "max_turns": call.max_turns,
                "result_path": str(call.result_path) if call.result_path is not None else None,
                "approval_policy": call.approval_policy,
                "tool_policy": asdict(call.tool_policy),
                "skills": [asdict(skill) for skill in call.skills],
                "mcp_servers": [asdict(server) for server in call.mcp_servers],
                "subagents": list(call.subagents),
            },
        )

    def redact(self, value):
        if is_dataclass(value) and not isinstance(value, type):
            value = asdict(value)
        if isinstance(value, dict):
            # 匹配敏感字段而非所有含 token 的键，保留 input_tokens 等用量计数。
            return {
                str(key): "[REDACTED]"
                if re.search(
                    r"authorization|(?:^|_)auth_token$|^token$|secret|password|api.key|^env$|^headers$",
                    str(key),
                    re.IGNORECASE,
                )
                else self.redact(item)
                for key, item in value.items()
            }
        if isinstance(value, (tuple, list)):
            return [self.redact(item) for item in value]
        if isinstance(value, str):
            for secret in self._secrets:
                if secret:
                    value = value.replace(secret, "[REDACTED]")
            return re.sub(r"(?i)(bearer\s+)[\w./+=:-]+", r"\1[REDACTED]", value)
        if isinstance(value, Path):
            return str(value)
        return value

    def write(self, filename: str, value) -> None:
        target = self.path / filename
        temporary = self.path / (filename + ".tmp")
        temporary.write_text(json.dumps(self.redact(value), ensure_ascii=False, indent=2), encoding="utf-8")
        # 临时文件替换减少半份快照；这里不提供数据库事务或 fsync 持久性保证。
        temporary.replace(target)

    def event(self, kind: str, value) -> None:
        record = {"time": datetime.now(timezone.utc).isoformat(), "type": kind, "value": self.redact(value)}
        with (self.path / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
