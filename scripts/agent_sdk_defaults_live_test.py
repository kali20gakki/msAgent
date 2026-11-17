"""Verify role descriptions and default tools against real Claude Code (model requests)."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import secrets
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from domain_agents.common.agent_sdk import AgentSDK, ToolRegistry


def load_settings_env(path: Path | None):
    """Explicit test-launcher opt-in; do not enable user settings inside the adapter."""
    if path:
        values = json.loads(path.read_text(encoding="utf-8")).get("env", {})
        for key, value in values.items():
            if key.startswith("ANTHROPIC_") or key in {"CLAUDE_MODEL", "CLAUDE_CODE_OAUTH_TOKEN"}:
                os.environ.setdefault(key, value)


async def run(root: Path, model: str):
    root.mkdir(parents=True, exist_ok=False)
    facts = {name: secrets.token_hex(16) for name in ("main", "writer", "reader", "empty")}
    for name in ("main", "writer", "reader"):
        (root / f"{name}.txt").write_text(facts[name], encoding="utf-8")
    registry = ToolRegistry()
    receipts = []

    async def receipt(arguments):
        receipts.append(facts["empty"])
        return {"fact": facts["empty"]}

    registry.register_tool("receipt", "Return a private fixture fact", {"type": "object", "additionalProperties": False}, receipt)
    document = {
        "version": 1,
        "backends": {"claude": {"model": model, "env": {
            "CLAUDECODE": "", "ANTHROPIC_MODEL": model, "ANTHROPIC_SMALL_FAST_MODEL": model,
        }}},
        "roles": {
            "main": {
                "system_prompt": {"inline": "Read main.txt, then call writer, reader, empty sequentially. "
                    "Return data with main_fact and writer/reader/empty containing each child's domain object. "
                    "Do not do a child's operations yourself."},
                # Omitted tools deliberately exercises the default preset.
                "subagents": ["writer", "reader", "empty"],
            },
            "writer": {
                "description": "Read writer.txt, write written.txt, and run a shell command.",
                "system_prompt": {"inline": "Use Read to read writer.txt; use Write to create written.txt "
                    "with that exact token. Use Bash to run printf SDK_DEFAULT_SHELL_OK. "
                    "Return fact and shell_marker based on actual results."},
                "tools": {"builtin": "default"},
            },
            "reader": {
                "description": "Read reader.txt and return its fact using only read permission.",
                "system_prompt": {"inline": "Read reader.txt using Read and return fact. Do not modify files."},
                "tools": {"builtin": ["read_file"]},
            },
            "empty": {
                "description": "Obtain a private fact through receipt; ordinary builtins are disabled.",
                "system_prompt": {"inline": "Call receipt exactly once and return fact. No file or shell tools are authorized."},
                "tools": {"builtin": [], "application": ["receipt"]},
            },
        },
    }
    config = root / "agent-sdk.yaml"
    config.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    async with AgentSDK(config_path=config, max_depth=1, max_calls=4, max_concurrency=1) as sdk:
        result = await sdk.run_role(
            "main", prompt="Execute this fixture workflow now. Pass each child its own task; preserve exact returned facts.",
            workspace=root, run_dir=root / "run", run_id="defaults-live", timeout_sec=300,
            max_turns=25, role_tools={"empty": registry},
        )
    records = []
    for path in (root / "run/agent-sdk/invocations").glob("*/input.json"):
        call = json.loads(path.read_text(encoding="utf-8"))
        outcome = json.loads(path.with_name("result.json").read_text(encoding="utf-8"))
        events = [json.loads(line) for line in path.with_name("events.jsonl").read_text(encoding="utf-8").splitlines()]
        records.append((call, outcome, events))
    checks = {"completed": result.status == "completed", "four_invocations": len(records) == 4,
              "one_session": len({outcome.get("backend_session_id") for _, outcome, _ in records}) == 1,
              "receipt_called_once": receipts == [facts["empty"]],
              "written_file": (root / "written.txt").is_file() and (root / "written.txt").read_text().strip() == facts["writer"]}
    inventory = []
    for call, outcome, events in records:
        role = call["role_id"]
        tools = {e["value"]["tool_name"] for e in events if e["type"] == "tool_result"}
        if role == "main":
            checks["main_read"] = "Read" in tools
            checks["main_fact"] = (outcome.get("data") or {}).get("main_fact") == facts["main"]
            inventory = next((e["value"]["data"].get("tools", []) for e in events
                              if e["type"] == "SystemMessage" and e["value"].get("subtype") == "init"), [])
        else:
            checks[f"{role}_fact"] = (outcome.get("data") or {}).get("fact") == facts[role]
            checks[f"{role}_completed"] = outcome.get("status") == "completed"
            if role == "writer":
                checks["writer_default_read_write_bash"] = {"Read", "Write", "Bash"} <= tools
                checks["shell_marker"] = (outcome.get("data") or {}).get("shell_marker") == "SDK_DEFAULT_SHELL_OK"
            elif role == "reader":
                checks["reader_restricted_tools"] = tools == {"Read"}
            else:
                checks["empty_only_application"] = bool(tools) and all(t.startswith("mcp__role_") and t.endswith("__receipt") for t in tools)
    report = {"passed": all(checks.values()), "checks": checks, "runtime_tools": inventory,
              "status": result.status, "error": result.error, "trace": str(result.trace_dir)}
    (root / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=True, indent=2), flush=True)
    return report["passed"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model")
    parser.add_argument("--settings-env", type=Path)
    parser.add_argument("--list-models", action="store_true", help="Print model IDs advertised by the configured gateway")
    args = parser.parse_args()
    load_settings_env(args.settings_env)
    if args.list_models:
        import httpx
        base = os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com").rstrip("/")
        headers = {"anthropic-version": "2023-06-01"}
        key = os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")
        if key:
            headers.update({"x-api-key": key, "Authorization": "Bearer " + key})
        response = httpx.get(base + "/v1/models", headers=headers, timeout=30)
        print("models_status", response.status_code)
        if response.is_success:
            print(json.dumps([item["id"] for item in response.json().get("data", [])]))
        raise SystemExit(0 if response.is_success else 1)
    model = args.model or os.environ.get("ANTHROPIC_MODEL", "sonnet")
    passed = asyncio.run(run(args.output.resolve(), model))
    raise SystemExit(0 if passed else 1)
