"""P0 calibration for the token-budget design: SDK usage accounting + interrupt semantics.

Answers, on the real gateway stack (ClaudeSDKClient -> claude CLI -> newapi):
  Phase A: per-turn usage fidelity and turn-sum vs ResultMessage-aggregate consistency.
  Phase B: client.interrupt() — message stream after interrupt, result subtype, session resumability.
  Phase C: native max_budget_usd behavior through the gateway (cheap extra, non-fatal).

Run (container_xm):
  source /data1/xm/tuner_launch_scripts/env_195.sh && \
  python3 scripts/probe_token_metering_p0.py /data1/xm/probe-out

Output: <outdir>/metering_events.json (raw), summary printed to stdout as JSON.
"""
import asyncio
import dataclasses
import json
import os
import sys
import time
from pathlib import Path

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/probe-out")
OUT.mkdir(parents=True, exist_ok=True)
LOG = []
T0 = time.time()


def log(event, data):
    rec = {"t": round(time.time() - T0, 3), "event": event, "data": data}
    LOG.append(rec)
    print("EV " + json.dumps({"event": event, "data": data}, ensure_ascii=False, default=str)[:700], flush=True)


def options(**extra):
    """Build ClaudeAgentOptions from an explicit kwargs dict.

    缺省 = 最小配置(model/cwd/setting_sources/stderr);变体阶梯逐件叠加,
    不用 None 覆盖——ClaudeAgentOptions 部分字段不收 None。
    """
    import claude_agent_sdk as cc

    async def deny(name, arguments, context):
        return cc.PermissionResultDeny(message="probe: unattended invocation", interrupt=True)

    base = dict(
        model=os.environ.get("ANTHROPIC_MODEL") or "GLM-5.3-Flash",
        setting_sources=[],
        cwd=str(OUT),
        stderr=lambda line: print("STDERR " + line.rstrip(), flush=True),
    )
    if extra.pop("full_recipe", False):
        env = {k: v for k, v in os.environ.items()
               if k.startswith(("ANTHROPIC_", "CLAUDE_CODE_", "AWS_", "GOOGLE_")) or k == "CLAUDE_MODEL"}
        base.update(dict(
            env=env,
            system_prompt="You are a metering probe. Answer prompts exactly as instructed.",
            tools={"type": "preset", "preset": "claude_code"},
            allowed_tools=[],
            disallowed_tools=["Agent", "Task", "AskUserQuestion", "EnterPlanMode", "ExitPlanMode"],
            permission_mode="default",
            can_use_tool=deny,
            output_format={"type": "json_schema", "schema": {
                "type": "object", "properties": {"text": {"type": "string"}},
                "required": ["text"], "additionalProperties": False}},
            thinking={"type": "disabled"},
        ))
    base.update(extra)
    return cc.ClaudeAgentOptions(**base)


async def drain(client, label, *, first=False):
    """Read the message stream of an in-flight query until its root ResultMessage."""
    import claude_agent_sdk as cc
    result = None
    async for msg in client.receive_messages():
        name = type(msg).__name__
        d = dataclasses.asdict(msg)
        d = json.loads(json.dumps(d, default=str))  # normalize non-serializable parts
        if isinstance(msg, cc.AssistantMessage):
            log(f"{label}.assistant", {
                "message_id": d.get("message_id"), "session_id": d.get("session_id"),
                "parent_tool_use_id": d.get("parent_tool_use_id"),
                "usage": d.get("usage"), "stop_reason": d.get("stop_reason"),
                "text_len": sum(len(b.get("text", "")) for b in d.get("content", []) if isinstance(b, dict)),
            })
        elif isinstance(msg, cc.ResultMessage):
            log(f"{label}.result", {
                "subtype": d.get("subtype"), "terminal_reason": d.get("terminal_reason"),
                "is_error": d.get("is_error"), "usage": d.get("usage"),
                "model_usage": d.get("model_usage"), "num_turns": d.get("num_turns"),
                "total_cost_usd": d.get("total_cost_usd"),
                "duration_ms": d.get("duration_ms"), "duration_api_ms": d.get("duration_api_ms"),
                "result_head": str(d.get("result"))[:120],
            })
            result = d
            # 生产 execute() 同款:root ResultMessage 即 break——流式客户端会话常驻,
            # 流不会自然结束,傻等 = 永久挂起。
            break
        elif isinstance(msg, cc.SystemMessage):
            log(f"{label}.system", {"subtype": d.get("subtype")})
    return result


async def variant(variant_name, **extra):
    """One query with a named option combination; returns (ok, result, seconds)."""
    import claude_agent_sdk as cc
    t0 = time.time()
    log(f"{variant_name}.start", {})
    try:
        async with cc.ClaudeSDKClient(options=options(**extra)) as client:
            await client.query(f"Reply with exactly this word and nothing else: {variant_name}")
            result = await asyncio.wait_for(drain(client, variant_name), timeout=90)
        ok = bool(result and result.get("subtype") == "success")
        log(f"{variant_name}.done", {"ok": ok, "seconds": round(time.time() - t0, 1)})
        return ok, result, time.time() - t0
    except Exception as exc:
        log(f"{variant_name}.failed", {"type": type(exc).__name__, "str": str(exc)[:200],
                                      "seconds": round(time.time() - t0, 1)})
        return False, None, time.time() - t0


async def phase0_variant_ladder():
    """Bisect the wedge: from minimal to the production recipe, one piece at a time."""
    ok1, _, _ = await variant("V1_minimal")
    if not ok1:
        return "V1_minimal"
    ok2, _, _ = await variant("V2_thinking_disabled", thinking={"type": "disabled"})
    if not ok2:
        return "V2_thinking_disabled"
    ok3, _, _ = await variant("V3_json_schema", thinking={"type": "disabled"},
                              output_format={"type": "json_schema", "schema": {
                                  "type": "object", "properties": {"text": {"type": "string"}},
                                  "required": ["text"], "additionalProperties": False}})
    if not ok3:
        return "V3_json_schema"
    ok4, _, _ = await variant("V4_full_recipe", full_recipe=True)
    if not ok4:
        return "V4_full_recipe"
    return None  # full production recipe works


async def phase_a_multi_turn():
    import claude_agent_sdk as cc
    turns, per_turn, final = 3, [], None
    async with cc.ClaudeSDKClient(options=options(full_recipe=True)) as client:
        for i in range(turns):
            await client.query(f"Reply with exactly this word and nothing else: A{i + 1}")
            final = await asyncio.wait_for(drain(client, f"A{i + 1}"), timeout=180)
    return final


async def phase_b_interrupt():
    import claude_agent_sdk as cc
    session_id, result = None, None
    async with cc.ClaudeSDKClient(options=options(full_recipe=True)) as client:
        await client.query(
            "Count slowly from 1 to 300, one number per line, no other text. Take your time.")
        async def sleeper():
            await asyncio.sleep(6)
            log("B.interrupt_call", {})
            await client.interrupt()
        task = asyncio.create_task(sleeper())
        try:
            result = await asyncio.wait_for(drain(client, "B"), timeout=180)
        except Exception as exc:
            log("B.exception", {"type": type(exc).__name__, "str": str(exc)})
        finally:
            task.cancel()
        session_id = getattr(client, "session_id", None) or (result or {}).get("session_id")
    # resume-after-interrupt: same backend session, short question.
    resumed = None
    if session_id:
        try:
            async with cc.ClaudeSDKClient(options=options(full_recipe=True, resume=session_id)) as client:
                await client.query("Reply with exactly this word and nothing else: RESUMED")
                resumed = await asyncio.wait_for(drain(client, "B2"), timeout=120)
        except Exception as exc:
            log("B2.exception", {"type": type(exc).__name__, "str": str(exc)})
    return result, session_id, resumed


async def phase_c_native_budget():
    import claude_agent_sdk as cc
    try:
        async with cc.ClaudeSDKClient(options=options(full_recipe=True, max_budget_usd=0.000001)) as client:
            await client.query("Reply with exactly this word and nothing else: C1")
            return await asyncio.wait_for(drain(client, "C"), timeout=120)
    except Exception as exc:
        log("C.exception", {"type": type(exc).__name__, "str": str(exc)})
        return None


def assistant_rows():
    return [r["data"] for r in LOG if r["event"].endswith(".assistant")]


def dedup_turn_sum():
    seen, total = {}, {}
    for d in assistant_rows():
        mid = d.get("message_id")
        if mid is None or mid in seen:
            continue
        seen[mid] = True
        for k, v in (d.get("usage") or {}).items():
            if isinstance(v, (int, float)):
                total[k] = total.get(k, 0) + v
    return len(seen), total


async def main():
    import claude_agent_sdk as cc
    log("env", {"sdk_version": cc.__version__ if hasattr(cc, "__version__") else "n/a",
                "model": os.environ.get("ANTHROPIC_MODEL"), "base_url": os.environ.get("ANTHROPIC_BASE_URL")})
    wedge = await phase0_variant_ladder()
    summary_ladder = {"wedge_variant": wedge}
    if wedge:
        print("LADDER " + json.dumps(summary_ladder, ensure_ascii=False), flush=True)
        (OUT / "metering_events.json").write_text(
            json.dumps(LOG, ensure_ascii=False, indent=1), encoding="utf-8")
        return
    final_a = await phase_a_multi_turn()
    result_b, session_b, resumed_b = await phase_b_interrupt()
    result_c = await phase_c_native_budget()

    n_turns, turn_sum = dedup_turn_sum()
    summary = {
        "phase_a": {
            "assistant_rows": len(assistant_rows()),
            "distinct_turns": n_turns,
            "turn_usage_sum": turn_sum,
            "result_usage": (final_a or {}).get("usage"),
            "result_model_usage": (final_a or {}).get("model_usage"),
            "num_turns": (final_a or {}).get("num_turns"),
            "total_cost_usd": (final_a or {}).get("total_cost_usd"),
            "output_tokens_nonzero": any(
                (d.get("usage") or {}).get("output_tokens") for d in assistant_rows()),
        },
        "phase_b": {
            "result_subtype": (result_b or {}).get("subtype"),
            "terminal_reason": (result_b or {}).get("terminal_reason"),
            "result_usage": (result_b or {}).get("usage"),
            "session_id": session_b,
            "resume_worked": bool(resumed_b and resumed_b.get("subtype") == "success"
                                  and "RESUMED" in str(resumed_b.get("result"))),
            "resume_session_id": (resumed_b or {}).get("session_id"),
        },
        "phase_c": {
            "result_subtype": (result_c or {}).get("subtype"),
            "terminal_reason": (result_c or {}).get("terminal_reason"),
            "is_error": (result_c or {}).get("is_error"),
        },
    }
    (OUT / "metering_events.json").write_text(
        json.dumps(LOG, ensure_ascii=False, indent=1), encoding="utf-8")
    print("SUMMARY " + json.dumps(summary, ensure_ascii=False, default=str), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
