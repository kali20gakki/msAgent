"""Real CC coverage for YAML command tools; no Python registry is supplied."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import secrets
import sys
from datetime import datetime
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from domain_agents.common.agent_sdk import AgentSDK

FIXTURE = """import json,os,pathlib,subprocess,sys,time
root=pathlib.Path(__file__).parent
mode=sys.argv[1]
if mode in ("timeout", "cancel"):
    heartbeat=root/(mode+".heartbeat")
    subprocess.Popen([sys.executable,str(root/"heartbeat.py"),str(heartbeat)])
    (root/(mode+".started")).write_text(str(os.getpid()))
    print("started",flush=True)
    time.sleep(60)
elif mode=="text":
    print("TEXT_"+json.loads((root/"facts.json").read_text())["fact"])
    print(sys.argv[2])
    print("DIAGNOSTIC",file=sys.stderr)
elif mode=="json":
    print(json.dumps(dict(fact=json.loads((root/"facts.json").read_text())["fact"],
        argument=sys.argv[2],scalars=sys.argv[3:],cwd=os.getcwd(),env=os.environ["PUBLIC_FLAG"])))
elif mode=="fail":
    print("EXPECTED_FAILURE",file=sys.stderr); sys.exit(7)
elif mode=="badjson": print("not JSON")
elif mode=="limit": print("x"*1000000)
elif mode=="redact": print(os.environ["PRIVATE_KEY"])
"""


async def run(root, model):
    root.mkdir(parents=True)
    (root / ".tuner").mkdir()
    (root / "fixture.py").write_text(FIXTURE, encoding="utf-8")
    (root / "heartbeat.py").write_text(
        "import pathlib,sys,time\np=pathlib.Path(sys.argv[1])\n"
        "while True:\n p.write_text(str(time.time()))\n time.sleep(0.1)\n",
        encoding="utf-8",
    )
    nonce = secrets.token_hex(12)
    (root / "facts.json").write_text(json.dumps({"fact": nonce}), encoding="utf-8")
    os.environ["SDK_COMMAND_PRIVATE_KEY"] = secrets.token_hex(24)
    tools = {}
    for name in ("text", "json", "fail", "badjson", "limit", "timeout", "cancel", "redact", "path", "missing", "shell"):
        handler = {
            "type": "command",
            "command": sys.executable,
            "args": [str(root / "fixture.py"), name],
            "cwd": "..",
            "env": {"PYTHONIOENCODING": "utf-8"},
            "timeout_sec": 20,
        }
        schema = {"type": "object", "properties": {}, "additionalProperties": False}
        if name in {"text", "json"}:
            handler["args"].append("{value}")
            schema["properties"] = {"value": {"type": "string", "description": "Exact literal supplied in task"}}
            schema["required"] = ["value"]
        if name == "json":
            schema["properties"].update(
                count={"type": "integer"}, ratio={"type": "number"}, enabled={"type": "boolean"}
            )
            schema["required"] += ["count", "ratio", "enabled"]
            handler["args"] += ["{count}", "{ratio}", "{enabled}", "{{literal}}"]
            handler["env"]["PUBLIC_FLAG"] = "public-value"
            handler["output"] = {"format": "json"}
        if name == "badjson":
            handler["output"] = {"format": "json"}
        if name == "limit":
            handler["output"] = {"max_output_bytes": 128}
        if name == "timeout":
            handler["timeout_sec"] = 2
        if name == "redact":
            handler["env"]["PRIVATE_KEY"] = "${SDK_COMMAND_PRIVATE_KEY}"
        if name in {"path", "missing"}:
            handler["command"] = "hostname" if name == "path" else "agent-sdk-nonexistent-command-9e35b"
            handler["args"] = []
        if name == "shell":
            # 显式 shell 只运行固定代码，不将模型参数拼进 shell 源码。
            handler["command"] = "cmd.exe" if os.name == "nt" else "/bin/sh"
            handler["args"] = ["/c", "echo COMMAND_SHELL_OK"] if os.name == "nt" else ["-c", "echo COMMAND_SHELL_OK"]
        tools[name] = {
            "description": f"Run the {name} fixture exactly once and report actual results",
            "input_schema": schema,
            "handler": handler,
        }
    roles = {
        "commands": {
            "system_prompt": {
                "inline": "Call all tools named in the task, even if others fail. "
                "Do not retry expected failures. Return observed tool results in data_json."
            },
            "tools": {"application": [name for name in tools if name != "cancel"]},
            "limits": {"timeout_sec": 240},
        },
        "cancel-role": {
            "system_prompt": {"inline": "Immediately call cancel once; wait for its result."},
            "tools": {"application": ["cancel"]},
            "limits": {"timeout_sec": 120},
        },
        "parent": {
            "system_prompt": {"inline": "Delegate to child. Return the exact child's result."},
            "subagents": {"child": "Obtain private text via text tool"},
            "limits": {"timeout_sec": 120},
        },
        "child": {
            "system_prompt": {"inline": "Call text with value=child then return its stdout in data_json."},
            "tools": {"application": ["text"]},
            "limits": {"timeout_sec": 100},
        },
    }
    for role in roles.values():
        role.setdefault("tools", {})["builtin"] = []
    document = {
        "version": 1,
        "backends": {"claude": {"model": model}},
        "application_tools": tools,
        "roles": roles,
    }
    (root / ".tuner" / "agent-sdk.yaml").write_text(yaml.safe_dump(document), encoding="utf-8")
    literal = 'space 中文 ; $(echo NOT_EXECUTED) & | "quoted"'
    async with AgentSDK(project_root=root, max_concurrency=1) as sdk:
        result = await sdk.run_role(
            "commands",
            prompt="Call text and json with value exactly "
            + json.dumps(literal, ensure_ascii=False)
            + ". For json also use count=3, ratio=1.25, enabled=true. "
            "Also call fail, badjson, limit, timeout, redact, path, missing, shell once each. Return observed facts/errors.",
            workspace=root,
            run_dir=root / "run",
            run_id="command-live",
        )
        assert result.status == "completed", result.error
        events = [
            json.loads(line) for line in (result.trace_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        actual = {
            event["value"]["name"]: event["value"]["result"]
            for event in events
            if event["type"] == "application_result"
        }
        assert set(actual) == set(tools) - {"cancel"}, actual.keys()
        assert "TEXT_" + nonce in actual["text"]["stdout"]
        assert literal in actual["text"]["stdout"]
        assert actual["text"]["stderr"].strip() == "DIAGNOSTIC"
        assert actual["json"]["data"] == {
            "fact": nonce,
            "argument": literal,
            "scalars": ["3", "1.25", "true", "{literal}"],
            "cwd": str(root),
            "env": "[REDACTED]",
        }
        assert actual["path"]["status"] == "completed" and actual["path"]["stdout"].strip()
        assert actual["shell"]["status"] == "completed" and actual["shell"]["stdout"].strip() == "COMMAND_SHELL_OK"
        for name, error in {
            "fail": "nonzero_exit",
            "badjson": "invalid_json",
            "limit": "output_limit",
            "timeout": "command_timeout",
            "missing": "command_error",
        }.items():
            assert actual[name]["error"] == error, actual[name]
        assert actual["fail"]["exit_code"] == 7
        assert "[REDACTED]" in actual["redact"]["stdout"]
        assert len(Path(actual["limit"]["stdout_log"]).read_bytes()) <= 128
        await stopped(root / "timeout.heartbeat")
        print("PASS argv/text/json/cwd/env/exit/stderr/logs/redaction/output-limit/timeout/tree", flush=True)
        child = await sdk.run_role(
            "parent",
            prompt="Delegate to child to call text and return its private fact.",
            workspace=root,
            run_dir=root / "run",
            run_id="command-live",
        )
        assert child.status == "completed" and nonce in json.dumps(child.data), (child.status, child.error, child.data)
        print("PASS delegated command tool", flush=True)
        task = asyncio.create_task(
            sdk.run_role(
                "cancel-role", prompt="Call cancel now.", workspace=root, run_dir=root / "run", run_id="command-live"
            )
        )
        async with asyncio.timeout(90):
            while not (root / "cancel.started").exists():
                await asyncio.sleep(0.1)
        # 等派生进程写心跳后再取消，验证不是只停止 CLI 父进程。
        async with asyncio.timeout(5):
            while not (root / "cancel.heartbeat").exists():
                await asyncio.sleep(0.05)
        task.cancel()
        cancelled = await task
        assert cancelled.status == "cancelled", cancelled
        await stopped(root / "cancel.heartbeat")
        logs = list((cancelled.trace_dir / "commands").glob("*/result.json"))
        assert logs and json.loads(logs[0].read_text())["status"] == "cancelled"
        # 两个真实会话并行运行，共享 SDK 但不共享命令证据目录。
        async with AgentSDK(project_root=root, max_concurrency=2) as parallel_sdk:
            parallel = await asyncio.gather(
                *(
                    parallel_sdk.run_role(
                        "child",
                        prompt="Call text with value=child and return its private fact.",
                        workspace=root,
                        run_dir=root / "run",
                        run_id="parallel-live",
                    )
                    for _ in range(2)
                )
            )
        assert all(item.status == "completed" and nonce in json.dumps(item.data) for item in parallel)
        assert parallel[0].trace_dir != parallel[1].trace_dir
        assert all(list((item.trace_dir / "commands").glob("*/result.json")) for item in parallel)
        summary = {
            "status": "passed",
            "checks": list(actual)
            + ["delegate", "cancellation", "process-tree", "parallel-isolation", "scalar-substitution"],
            "traces": [str(item.trace_dir) for item in (result, child, cancelled, *parallel)],
        }
        (root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("PASS cancellation/process-tree; evidence: " + str(root / "summary.json"), flush=True)


async def stopped(path):
    assert path.exists(), "Child process did not start"
    before = path.read_text()
    await asyncio.sleep(0.5)
    assert path.read_text() == before, "Child process survived cleanup"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.environ.get("ANTHROPIC_MODEL", "sonnet"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    target = (
        args.output or Path("artifacts/agent-sdk-command-live") / datetime.now().strftime("%Y%m%d-%H%M%S")
    ).resolve()
    asyncio.run(run(target, args.model))
