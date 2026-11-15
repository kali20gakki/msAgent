"""Run a real four-role SDK scenario and verify its invocation evidence."""

from __future__ import annotations

import argparse
import asyncio
import importlib
import inspect
import json
import math
import secrets
import shutil
import sys
import tempfile
from collections import Counter
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
# Prefer this checkout over an older globally installed msagent.
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(HERE))

from tuner_test_tools import fixture_context

from msagent.agent_sdk import AgentConfig, AgentSDK
from msagent.agent_sdk.skills import materialize_skills

CONFIG = HERE / "agent-sdk.yaml"
EXPECTED_EDGES = Counter({
    ("test-main", "test-analyst"): 1,
    ("test-main", "test-optimizer"): 1,
    ("test-main", "test-reviewer"): 1,
    ("test-optimizer", "test-reviewer"): 1,
})
ROLE_SKILLS = {
    "test-main": {"test-dispatch", "test-summary"},
    "test-analyst": {"test-hotspot"},
    "test-optimizer": {"test-candidate"},
    "test-reviewer": {"test-review"},
}
ROLE_TOOLS = {
    "test-main": "get_main_fixture",
    "test-analyst": "get_analyst_fixture",
    "test-optimizer": "get_optimizer_fixture",
    "test-reviewer": "get_reviewer_fixture",
}


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def fixture() -> dict:
    """Vary each run so a successful answer cannot just echo a fixed example."""
    scale = secrets.randbelow(9) + 1
    return {
        "run_token": secrets.token_hex(12),
        "synthetic": True,
        "total_latency_us": 1000 * scale,
        "hotspots": [
            {"op": "transpose_copy", "latency_us": 400 * scale, "operator_tunable": True},
            {"op": "matmul", "latency_us": 250 * scale, "operator_tunable": True},
            {"op": "host_wait", "latency_us": 350 * scale, "operator_tunable": False},
        ],
        "candidates": [
            {"id": "cache-layout", "op": "transpose_copy", "baseline_us": 400 * scale,
             "candidate_us": 200 * scale, "accuracy_pass": True},
            {"id": "unsafe-skip", "op": "transpose_copy", "baseline_us": 400 * scale,
             "candidate_us": 50 * scale, "accuracy_pass": False},
            {"id": "tile-copy", "op": "transpose_copy", "baseline_us": 400 * scale,
             "candidate_us": 300 * scale, "accuracy_pass": True},
        ],
    }


def preflight(*, runtime: bool = False) -> dict:
    config = AgentConfig.load(CONFIG)
    main = config.resolve_role("test-main")
    # Validate actual Skill materialization rather than just checking paths exist.
    with tempfile.TemporaryDirectory(prefix="tuner-test-check-") as temporary:
        for role in ROLE_SKILLS:
            resolved = config.resolve_role(role)
            materialize_skills(resolved.skills, Path(temporary) / role)
    report = {
        "config": str(CONFIG), "roles": list(ROLE_SKILLS),
        "main_children": list(main.subagents),
        "optimizer_children": list(main.subagents["test-optimizer"].subagents),
        "max_depth": 2, "expected_invocations": 5,
        "runtime_checked": runtime,
    }
    if runtime:
        cc = importlib.import_module("claude_agent_sdk")
        fields = inspect.signature(cc.ClaudeAgentOptions).parameters
        required = {"agents", "skills", "plugins", "hooks", "can_use_tool", "output_format", "strict_mcp_config"}
        missing = required - fields.keys()
        if missing:
            raise RuntimeError(f"Claude SDK lacks required options: {sorted(missing)}; upgrade claude-agent-sdk")
        report["claude_sdk"] = getattr(cc, "__version__", "installed")
    return report


async def show_progress(root: Path, done: asyncio.Event) -> None:
    """Tail SDK disk events without changing the production SDK or printing credentials."""
    offsets = {}
    seen = set()
    while True:
        for path in sorted((root / "agent-sdk/invocations").glob("*/input.json")):
            try:
                call = read_json(path)
            except (OSError, ValueError):
                continue
            role = call["role_id"]
            if path not in seen:
                parent = call["parent_invocation_id"] or "root"
                print(f"[start] {role} id={call['invocation_id']} parent={parent}", flush=True)
                seen.add(path)
            events = path.with_name("events.jsonl")
            if events.is_file():
                lines = events.read_text(encoding="utf-8").splitlines()
                consumed = offsets.get(events, 0)
                for line in lines[consumed:]:
                    try:
                        event = json.loads(line)
                    except ValueError:
                        break  # Retry an incomplete final line on the next pass.
                    consumed += 1
                    if event["type"] == "tool_request":
                        value = event["value"]
                        name = value.get("name", "")
                        args = value.get("input", {})
                        detail = args.get("skill", "") if name == "Skill" else args.get("role_id", "")
                        print(f"[tool] {role}: {name} {detail}", flush=True)
                offsets[events] = consumed
            terminal = path.with_name("result.json")
            if terminal.is_file() and terminal not in seen:
                try:
                    result = read_json(terminal)
                except (OSError, ValueError):
                    continue
                print(f"[end] {role}: {result['status']} session={result['backend_session_id']}", flush=True)
                seen.add(terminal)
        if done.is_set():
            return
        try:
            await asyncio.wait_for(done.wait(), timeout=0.5)
        except TimeoutError:
            pass


def verify(root: Path, source: dict, receipts: dict) -> dict:
    """Require runtime evidence of all edges, native skills, receipts and arithmetic."""
    checks = []

    def check(name, passed):
        checks.append({"name": name, "passed": bool(passed)})

    calls = []
    for path in sorted((root / "agent-sdk/invocations").glob("*/input.json")):
        call = read_json(path)
        result_path = path.with_name("result.json")
        result = read_json(result_path) if result_path.is_file() else {}
        events_path = path.with_name("events.jsonl")
        events = [json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines()] if events_path.is_file() else []
        calls.append((call, result, events))
    by_id = {call["invocation_id"]: call["role_id"] for call, _, _ in calls}
    check("exactly five invocations with unique IDs", len(calls) == len(by_id) == 5)
    roots = [call for call, _, _ in calls if call["parent_invocation_id"] is None]
    check("one main root", len(roots) == 1 and roots[0]["role_id"] == "test-main")
    edges = Counter((by_id.get(call["parent_invocation_id"]), call["role_id"])
                    for call, _, _ in calls if call["parent_invocation_id"] is not None)
    check("exact delegation graph including optimizer to reviewer", edges == EXPECTED_EDGES)
    sessions = [result.get("backend_session_id") for _, result, _ in calls]
    native_ids = [result.get("native_agent_id") for call, result, _ in calls if call["parent_invocation_id"]]
    native = any(native_ids)
    if native:
        check("one shared native session and four unique agents",
              all(sessions) and len(set(sessions)) == 1 and len(native_ids) == len(set(native_ids)) == 4
              and all(native_ids))
    else:
        check("five distinct independent sessions", all(sessions) and len(set(sessions)) == 5)
    all_receipts = []
    candidate = source["candidates"][0]
    saved = candidate["baseline_us"] - candidate["candidate_us"]

    def number(value, expected):
        return type(value) in (int, float) and math.isclose(value, expected, abs_tol=1e-6)

    for call, result, events in calls:
        role = call["role_id"]
        label = f"{role}/{call['invocation_id']}"
        raw_data = result.get("data")
        check(f"{label}: structured data object", isinstance(raw_data, dict))
        data = raw_data if isinstance(raw_data, dict) else {}
        requests = [event["value"] for event in events if event["type"] == "tool_request"]
        used_skills = {request.get("input", {}).get("skill") for request in requests if request.get("name") == "Skill"}
        used_skills.update(skill for event in events if event["type"] == "skills_loaded"
                           for skill in event["value"].get("skills", []))
        check(f"{label}: completed", result.get("status") == "completed")
        check(f"{label}: required native skills loaded or invoked",
              {f"role-skills:{name}" for name in ROLE_SKILLS.get(role, ())}.issubset(used_skills)
              and role in ROLE_SKILLS)
        raw_receipt = data.get("receipt")
        receipt = raw_receipt if isinstance(raw_receipt, str) else None
        all_receipts.append(receipt)
        # 旧产物使用 get_fixture；仅在该调用记录确实授权旧工具时兼容。
        fixture_tool = "get_fixture" if "get_fixture" in call.get("tool_policy", {}).get("application", []) else ROLE_TOOLS.get(role)
        tool_receipts = {event["value"].get("result", {}).get("receipt") for event in events
                         if event["type"] == "application_result" and event["value"].get("name") == fixture_tool
                         and isinstance(event["value"].get("result"), dict)}
        check(f"{label}: own tool receipt and identity",
              receipt is not None and receipts.get(receipt) == role and receipt in tool_receipts
              and data.get("role_id") == role and data.get("run_token") == source["run_token"])
        if role in {"test-analyst", "test-reviewer"}:
            check(f"{label}: leaf has no delegation", not any(
                request.get("name") in {"Agent", "Task"} or request.get("name", "").endswith("__delegate")
                for request in requests))
        if role == "test-analyst":
            check(f"{label}: hotspot", data.get("selected_op") == "transpose_copy" and number(data.get("hotspot_us"), candidate["baseline_us"]))
        if role in {"test-optimizer", "test-reviewer"}:
            check(f"{label}: candidate and arithmetic", data.get("candidate_id") == candidate["id"]
                  and number(data.get("saved_us"), saved)
                  and number(data.get("projected_e2e_gain_pct"), saved / source["total_latency_us"] * 100))
        if role == "test-optimizer":
            check(f"{label}: selected op and timings", data.get("selected_op") == "transpose_copy"
                  and number(data.get("baseline_us"), candidate["baseline_us"])
                  and number(data.get("candidate_us"), candidate["candidate_us"]))
        if role == "test-reviewer":
            scope = "optimizer" if by_id.get(call["parent_invocation_id"]) == "test-optimizer" else "main"
            check(f"{label}: scope and approval", data.get("scope") == scope and data.get("approved") is True)
        children = [(child, res) for child, res, _ in calls if child["parent_invocation_id"] == call["invocation_id"]]
        if role in {"test-main", "test-optimizer"}:
            slots = {"test-analyst": "analysis", "test-optimizer": "optimization", "test-reviewer": "final_review"} if role == "test-main" else {"test-reviewer": "nested_review"}
            for child, child_result in children:
                key = slots.get(child["role_id"])
                check(f"{label}: exact child mirror {child['role_id']}", key is not None and data.get(key) == child_result.get("data"))
    check("five unique tool receipts", len(all_receipts) == 5 and None not in all_receipts and len(set(all_receipts)) == 5)
    return {"passed": bool(checks) and all(item["passed"] for item in checks), "checks": checks,
            "invocations": [{"role_id": call["role_id"], "invocation_id": call["invocation_id"],
                             "parent_invocation_id": call["parent_invocation_id"],
                             "status": result.get("status"), "session_id": result.get("backend_session_id")}
                            for call, result, _ in calls]}


async def run(output: Path, *, timeout: float, max_turns: int, concurrency: int) -> dict:
    preflight(runtime=True)
    output.mkdir(parents=True, exist_ok=False)
    workspace = output / "workspace"
    workspace.mkdir()
    source, receipts = fixture(), {}
    done = asyncio.Event()
    monitor = asyncio.create_task(show_progress(output, done))
    print(f"[run] evidence={output}; depth=2; calls=5; concurrency={concurrency}", flush=True)
    try:
        async with AgentSDK(config_path=CONFIG, max_depth=2, max_calls=5, max_concurrency=concurrency) as sdk:
            prompt = (f"Run the complete synthetic tuner test. run_token={source['run_token']}. "
                      "Invoke your dispatch skill, perform all three direct child calls, ensure the optimizer "
                      "performs its nested reviewer call, then invoke your summary skill. Each role must call "
                      "its own fixture tool and preserve its receipt.")
            with fixture_context(source, receipts):
                result = await sdk.run_role("test-main", prompt=prompt, workspace=workspace, run_dir=output,
                                            run_id=output.name, timeout_sec=timeout, max_turns=max_turns)
            write_json(output / "main-result.json", {"status": result.status, "text": result.text,
                                                      "data": result.data, "error": result.error,
                                                      "trace_dir": str(result.trace_dir)})
    finally:
        done.set()
        await monitor
        write_json(output / "fixture.json", source)
        write_json(output / "receipts.json", receipts)
    report = verify(output, source, receipts)
    write_json(output / "verification.json", report)
    lines = ["# Tuner SDK scenario", "", f"Result: {'PASS' if report['passed'] else 'FAIL'}", "",
             "Synthetic fixture only; no NPU measurements.", "", "```text",
             "main -> analyst", "main -> optimizer -> reviewer", "main -> reviewer", "```", ""]
    lines.extend(f"- {'PASS' if check['passed'] else 'FAIL'}: {check['name']}" for check in report["checks"])
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[{'PASS' if report['passed'] else 'FAIL'}] {output / 'report.md'}", flush=True)
    return report


def install_skill(project: Path) -> Path:
    source = HERE / "entry/tuner-test"
    target = project.resolve() / ".claude/skills/tuner-test"
    for file in source.rglob("*"):
        if not file.is_file() or "__pycache__" in file.parts:
            continue
        destination = target / file.relative_to(source)
        if destination.exists() and destination.read_bytes() != file.read_bytes():
            raise FileExistsError(f"Refusing to overwrite a different skill file: {destination}")
    shutil.copytree(source, target, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Validate config and skills without model calls")
    parser.add_argument("--install-skill", action="store_true")
    parser.add_argument("--project-root", type=Path, default=REPO)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--max-turns", type=int, default=40)
    parser.add_argument("--concurrency", type=int, default=1, help="Default 1 also exercises nested slot release")
    args = parser.parse_args()
    if args.install_skill:
        print(install_skill(args.project_root))
        return 0
    if args.check:
        print(json.dumps(preflight(), ensure_ascii=False, indent=2))
        return 0
    if not math.isfinite(args.timeout) or args.timeout <= 0 or args.max_turns < 1 or args.concurrency < 1:
        parser.error("timeout must be finite and positive; max-turns and concurrency must be positive")
    output = (args.output or REPO / "artifacts/tuner-test" / (
        datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(3))).resolve()
    try:
        report = asyncio.run(run(output, timeout=args.timeout, max_turns=args.max_turns,
                                 concurrency=args.concurrency))
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        print(f"[ERROR] {type(exc).__name__}: {exc}", file=sys.stderr)
        print(f"Evidence directory (if created): {output}", file=sys.stderr)
        return 2
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
