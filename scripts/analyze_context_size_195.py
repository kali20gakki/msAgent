"""Analyze the gpqa trace on 1.95: per-turn context growth from content chars.

Answers: what does the real context look like turn over turn (UserMessage tool
results + AssistantMessage content), so the v2 extrapolation base (content
chars / ~3.5 tokens-per-char) can be validated against the reported truth
(input 112,025 for 16 turns... note: 120 UserMessage rows for the session).
"""
import json
from pathlib import Path

TRACE = Path("/data1/xm/msagent-token-p1/runs/Qwen2.5-Coder-0.5B-Instruct-12090745"
             "/agent-sdk/invocations/a7200d412fbd14e002d23f49/events.jsonl")

rows = [json.loads(l) for l in TRACE.read_text(encoding="utf-8").splitlines() if l.strip()]

user_chars = 0
assistant_chars = 0
system_rows = 0
for row in rows:
    kind = row.get("type")
    value = row.get("value") or {}
    if kind == "UserMessage":
        for block in value.get("content") or []:
            if isinstance(block, dict):
                user_chars += len(str(block.get("content") or ""))
    elif kind == "AssistantMessage":
        for block in value.get("content") or []:
            if isinstance(block, dict):
                assistant_chars += len(str(block.get("text") or block.get("thinking") or ""))
    elif kind == "SystemMessage":
        system_rows += 1

total_chars = user_chars + assistant_chars
print(f"UserMessage rows: {sum(1 for r in rows if r['type'] == 'UserMessage')}")
print(f"AssistantMessage rows: {sum(1 for r in rows if r['type'] == 'AssistantMessage')}")
print(f"SystemMessage rows: {system_rows}")
print(f"tool-result chars (UserMessage): {user_chars:,}")
print(f"assistant content chars: {assistant_chars:,}")
print(f"total content chars: {total_chars:,}")
# tokens ≈ chars / 3.5 (mixed content: tool output + text)
for ratio in (3.0, 3.5, 4.0):
    print(f"  at 1/{ratio}: ~{round(total_chars / ratio):,} tokens")
print(f"reported truth: input 112,025 (+cache 6.4M?) — session 16 turns")
