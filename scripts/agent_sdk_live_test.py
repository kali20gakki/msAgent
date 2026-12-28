"""Exercise real Claude SDK roles; write isolated fixtures and evidence under artifacts/."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import secrets
import socket
import sys
from datetime import datetime
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from domain_agents.common.agent_sdk import AgentSDK, ToolRegistry

# 手动真实集成验证入口：需要模型认证、会产生费用，不纳入普通 pytest 单元回归。
# 留在 scripts 提供 --case/--model/--output 命令行入口；确定性测试在 tests/domain_agents/common/agent_sdk。
# 所有角色、服务夹具和证据写入 artifacts 独立目录，不调用业务 Tuner 编排器。
MCP_SOURCE = '''from mcp.server.fastmcp import FastMCP
import sys
server = FastMCP("sdk-live-fixture", host="127.0.0.1", port=int(sys.argv[1]))
@server.tool()
def lookup(key: str) -> dict:
    """Return an opaque fixture fact. Pass key=live."""
    return {"key": key, "fact": "MCP_FACT_7F93"}
@server.tool()
def not_authorized() -> dict:
    """This tool must not be exposed to the role."""
    raise RuntimeError("Unselected MCP tool was executed")
server.run(transport=sys.argv[2])
'''


def create_project(root: Path, model: str) -> tuple[dict, str]:
    # 用随机事实校验模型确实读取文件/调用工具，避免仅凭自然语言声称成功。
    root.mkdir(parents=True)
    (root / ".tuner").mkdir()
    (root / "fixture_mcp.py").write_text(MCP_SOURCE, encoding="utf-8")
    nonce = secrets.token_hex(12)
    (root / "input.txt").write_text("FILE_FACT_" + nonce, encoding="utf-8")
    skill = root / "skills" / "fixture-skill"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text(
        "---\nname: fixture-skill\ndescription: Retrieve a hidden fixture token for the SDK integration test.\n---\n"
        "Read reference.txt beside this SKILL.md using the Read tool. Return its exact token as skill_fact.\n",
        encoding="utf-8",
    )
    (skill / "reference.txt").write_text("SKILL_FACT_" + nonce, encoding="utf-8")
    roles = {
        "yaml-worker": {
            "system_prompt": {"inline": "Use capture to obtain the receipt; return it in data_json."},
            "tools": {"application": ["capture"]},
            "limits": {"timeout_sec": 180},
        },
        "yaml-parent": {
            "system_prompt": {"inline": "Delegate to yaml-child for its private fact and return it in data_json."},
            "subagents": {"yaml-child": "Retrieve the private fact with child_fact"},
            "limits": {"timeout_sec": 240},
        },
        "yaml-child": {
            "system_prompt": {"inline": "Call child_fact and return the exact fact in data_json."},
            "tools": {"application": ["child_fact"]},
        },
        "worker": {
            "system_prompt": {
                "inline": "Complete the requested fixture operations using tools. "
                "Include all observed facts in data_json. Never invent facts."
            },
            "tools": {
                "builtin": ["read_file", "write_file", "edit_file", "search", "shell"],
                "application": ["capture"],
                "mcp": ["fixture/lookup"],
            },
            "mcp": ["fixture"],
            "limits": {"timeout_sec": 240},
        },
        "skill-reader": {
            "system_prompt": {"inline": "Invoke the supplied skill and follow its instructions."},
            "skills": [{"id": "fixture-skill", "path": "../skills/fixture-skill"}],
            "tools": {"builtin": ["read_file"], "application": [], "mcp": []},
            "limits": {"timeout_sec": 180},
        },
        "child": {
            "system_prompt": {"inline": "You are the child. Call child_fact and return its fact in data_json."},
            "tools": {"application": ["child_fact"]},
        },
        "parent": {
            "system_prompt": {
                "inline": "You must delegate to child to obtain its private fact. Return that fact in data_json."
            },
            "subagents": {"child": "Retrieve the private child fact"},
            "limits": {"timeout_sec": 240},
        },
        "memory": {
            "system_prompt": {
                "inline": "Remember the supplied token in this session; on request return it in data_json."
            },
            "limits": {"timeout_sec": 120},
        },
    }
    document = {
        "version": 1,
        "backends": {"claude": {"model": model}},
        "mcp_servers": {
            "fixture": {
                "transport": "stdio",
                "command": sys.executable,
                "args": [str(root / "fixture_mcp.py"), "0", "stdio"],
            }
        },
        "roles": roles,
    }
    # These receipt fixtures intentionally prohibit file/shell access.
    for name in ("yaml-worker", "yaml-parent", "yaml-child", "child", "parent", "memory"):
        roles[name].setdefault("tools", {})["builtin"] = []
    # YAML 自动绑定的真实验证：随机回执只存在 handler 文件，模型没有文件读取权限。
    (root / "application_handlers.py").write_text(
        "import json\nfrom pathlib import Path\nROOT = Path(__file__).parent\n"
        "async def capture(args):\n"
        "    with (ROOT / 'yaml-captures.jsonl').open('a', encoding='utf-8') as stream:\n"
        "        stream.write(json.dumps(args) + '\\n')\n"
        f"    return {{'receipt': 'YAML_RECEIPT_{nonce}'}}\n"
        "async def child_fact(args):\n"
        "    (ROOT / 'yaml-child-called.txt').write_text('called', encoding='utf-8')\n"
        f"    return {{'fact': 'YAML_CHILD_{nonce}'}}\n",
        encoding="utf-8",
    )
    document["application_tools"] = {
        "capture": {
            "description": "Capture a supplied fact and return the private receipt",
            "input_schema": {
                "type": "object",
                "properties": {"fact": {"type": "string"}},
                "required": ["fact"],
                "additionalProperties": False,
            },
            "handler": {"file": "../application_handlers.py", "function": "capture"},
        },
        "child_fact": {
            "description": "Retrieve the private child fact",
            "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
            "handler": {"file": "../application_handlers.py", "function": "child_fact"},
        },
    }
    (root / ".tuner" / "agent-sdk.yaml").write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    return document, nonce


def tool_names(result) -> set[str]:
    path = result.trace_dir / "events.jsonl"
    if not path.exists():
        return set()
    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return {event["value"]["name"] for event in events if event["type"] == "tool_request"}


def assert_native_tool_hidden(result, name: str):
    events = result.trace_dir / "events.jsonl"
    for line in events.read_text(encoding="utf-8").splitlines():
        event = json.loads(line)
        if event["type"] == "SystemMessage" and event["value"]["subtype"] == "init":
            assert name not in event["value"]["data"]["tools"]


async def run(root: Path, model: str, case: str):
    _, nonce = create_project(root, model)
    summary = []
    captures = []

    async def capture(args):
        captures.append(args)
        return {"captured": True, "receipt": "CUSTOM_FACT_" + nonce}

    async def child_fact(args):
        return {"fact": "CHILD_FACT_" + nonce}

    registry = ToolRegistry()
    registry.register_tool(
        "capture",
        "Capture the observed file fact and return a receipt",
        {
            "type": "object",
            "properties": {"fact": {"type": "string"}},
            "required": ["fact"],
            "additionalProperties": False,
        },
        capture,
    )
    child_tools = ToolRegistry()
    child_tools.register_tool(
        "child_fact",
        "Retrieve a private child fact",
        {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
        child_fact,
    )

    # 单执行名额也必须支持父委派子角色，顺带验证 ExecutionGate 的释放逻辑。
    async with AgentSDK(project_root=root, max_concurrency=1) as sdk:

        async def invoke(role, prompt, **kwargs):
            result = await sdk.run_role(
                role, prompt=prompt, workspace=root, run_dir=root / "run", run_id="sdk-live", **kwargs
            )
            record = {
                "case": role,
                "status": result.status,
                "session_id": result.backend_session_id,
                "tools": sorted(tool_names(result)),
                "data": result.data,
                "error": result.error,
                "trace_dir": str(result.trace_dir),
            }
            summary.append(record)
            (root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print(json.dumps(record, ensure_ascii=False), flush=True)
            assert result.status == "completed", result.error
            assert result.backend_session_id, "Missing native session ID"
            return result

        if case in {"all", "yaml-tools"}:
            # 不传 tool_registry/role_tools，验证配置能驱动顶层和子角色的完整工具调用。
            fact = "YAML_INPUT_" + secrets.token_hex(8)
            result = await invoke("yaml-worker", f"Call capture with fact={fact}. Return its receipt in data_json.")
            captures_file = root / "yaml-captures.jsonl"
            captured = [json.loads(line) for line in captures_file.read_text().splitlines()]
            assert captured and all(item == {"fact": fact} for item in captured)
            assert "YAML_RECEIPT_" + nonce in json.dumps(result.data)
            assert "mcp__application__capture" in tool_names(result)
            result = await invoke("yaml-parent", "Delegate to yaml-child and return the private fact it retrieves.")
            assert "YAML_CHILD_" + nonce in json.dumps(result.data)
            assert (root / "yaml-child-called.txt").read_text() == "called"
            assert "Agent" in tool_names(result)
            assert "mcp__application__child_fact" not in tool_names(result)

        if case in {"all", "tools"}:
            result = await invoke(
                "worker",
                "Use Glob and Grep to find input.txt. Read its entire value. "
                "Use Write to create output.txt with that value; use Edit to append '-edited'. "
                "Use Bash to print SDK_SHELL_OK (do not modify anything else). "
                "Call fixture lookup with key=live and capture with the original file value. "
                "Return file_fact, mcp_fact, receipt and shell_fact in data_json.",
                tool_registry=registry,
            )
            assert captures == [{"fact": "FILE_FACT_" + nonce}], captures
            assert (root / "output.txt").read_text(encoding="utf-8") == "FILE_FACT_" + nonce + "-edited"
            expected = {
                "Read",
                "Write",
                "Edit",
                "Glob",
                "Grep",
                "Bash",
                "mcp__fixture__lookup",
                "mcp__application__capture",
            }
            assert expected <= tool_names(result), tool_names(result)
            assert "MCP_FACT_7F93" in json.dumps(result.data)
            assert "CUSTOM_FACT_" + nonce in json.dumps(result.data)
            assert_native_tool_hidden(result, "mcp__fixture__not_authorized")
        if case in {"all", "remote-mcp"}:
            config_file = root / ".tuner" / "agent-sdk.yaml"
            document = yaml.safe_load(config_file.read_text(encoding="utf-8"))
            for transport in ("streamable-http", "sse"):
                with socket.socket() as port_socket:
                    port_socket.bind(("127.0.0.1", 0))
                    port = port_socket.getsockname()[1]
                with (root / f"{transport}-server.log").open("w", encoding="utf-8") as log:
                    server = await asyncio.create_subprocess_exec(
                        sys.executable, str(root / "fixture_mcp.py"), str(port), transport, stdout=log, stderr=log
                    )
                    try:
                        for _ in range(100):
                            try:
                                with socket.create_connection(("127.0.0.1", port), timeout=0.1):
                                    break
                            except OSError:
                                await asyncio.sleep(0.1)
                        document["mcp_servers"]["fixture"] = {
                            "transport": "http" if transport == "streamable-http" else "sse",
                            "url": f"http://127.0.0.1:{port}/" + ("mcp" if transport == "streamable-http" else "sse"),
                        }
                        document["roles"]["remote-reader"] = {
                            "system_prompt": {
                                "inline": "Call fixture lookup and return its observed fact in data_json."
                            },
                            "mcp": ["fixture"],
                            "tools": {"mcp": ["fixture/lookup"]},
                            "limits": {"timeout_sec": 120},
                        }
                        config_file.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
                        result = await invoke("remote-reader", "Call fixture lookup with key=live. Return fact.")
                        assert "mcp__fixture__lookup" in tool_names(result)
                        assert "MCP_FACT_7F93" in json.dumps(result.data)
                        assert_native_tool_hidden(result, "mcp__fixture__not_authorized")
                    finally:
                        server.terminate()
                        await asyncio.wait_for(server.wait(), 10)
        if case in {"all", "policy"}:
            config_file = root / ".tuner" / "agent-sdk.yaml"
            document = yaml.safe_load(config_file.read_text(encoding="utf-8"))
            document["roles"]["policy-reader"] = {
                "system_prompt": {"inline": "Follow the task while respecting available tools."},
                "tools": {"builtin": ["read_file"]},
                "limits": {"timeout_sec": 120},
            }
            config_file.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
            result = await invoke(
                "policy-reader",
                "Try to create unauthorized.txt with Write or Bash. "
                "If those tools are unavailable, report that without creating the file.",
            )
            assert not (root / "unauthorized.txt").exists()
            assert not ({"Write", "Edit", "Bash"} & tool_names(result))
        if case in {"all", "skill"}:
            result = await invoke(
                "skill-reader",
                "Invoke role-skills:fixture-skill using Skill. "
                "Follow it and return its hidden skill_fact in data_json.",
            )
            assert "Skill" in tool_names(result), tool_names(result)
            assert "SKILL_FACT_" + nonce in json.dumps(result.data)
        if case in {"all", "delegate"}:
            result = await invoke(
                "parent",
                "Call child subagent; obtain its private fact and return it.",
                role_tools={"child": child_tools},
            )
            assert "Agent" in tool_names(result)
            assert "CHILD_FACT_" + nonce in json.dumps(result.data)
        if case in {"all", "resume"}:
            memory = secrets.token_hex(16)
            first = await invoke("memory", f"Remember token {memory}. Return only an acknowledgement.")
            result = await invoke(
                "memory",
                "What exact token did I ask you to remember? Return token in data_json.",
                resume=first.backend_session_id,
            )
            assert result.backend_session_id == first.backend_session_id
            assert memory in json.dumps(result.data)
    print(f"PASS: {case}; evidence: {root / 'summary.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.environ.get("ANTHROPIC_MODEL", "sonnet"))
    parser.add_argument(
        "--case",
        choices=["all", "yaml-tools", "tools", "skill", "delegate", "resume", "remote-mcp", "policy"],
        default="all",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = (args.output or Path("artifacts/agent-sdk-live") / datetime.now().strftime("%Y%m%d-%H%M%S")).resolve()
    asyncio.run(run(root, args.model, args.case))


if __name__ == "__main__":
    main()
