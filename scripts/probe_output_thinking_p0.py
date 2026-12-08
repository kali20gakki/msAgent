"""P0 round 2: where do OUTPUT and THINKING token counts come from, in-band?

网关带外对账不可用后,预算口径要含 output+thinking,只能在 SDK 带内找源:
  - thinking: CLI 的 thinking_tokens 通知带 estimated_tokens(累计式)——本轮验证其
    结构与归属(message 间如何分布、disabled 时是否仍流)。
  - output: P0 第一轮 SDK 路径 usage.output 恒 0,但同网关 claude -p 却报 19。
    本轮三变体定位差异(settings 加载面),并测 GLM 文本的字符/token 比给估算兜底。

Variants (each one query "Count from 1 to 30, one number per line"):
  W1: minimal, NO setting_sources key at all (closest to claude -p).
  W2: W1 + thinking disabled (do thinking notifications still flow?).
  W3: W1 + setting_sources=[] (production recipe) — isolate the settings effect.

Run: source /data1/xm/tuner_launch_scripts/env_195.sh && python3 probe_output_thinking_p0.py <outdir>
"""
import asyncio
import dataclasses
import json
import os
import sys
import time
from pathlib import Path

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/probe2-out")
OUT.mkdir(parents=True, exist_ok=True)
LOG = []
T0 = time.time()


def log(event, data):
    rec = {"t": round(time.time() - T0, 3), "event": event, "data": data}
    LOG.append(rec)
    print("EV " + json.dumps(rec, ensure_ascii=False, default=str)[:600], flush=True)


def options(**extra):
    import claude_agent_sdk as cc
    base = dict(
        model=os.environ.get("ANTHROPIC_MODEL") or "GLM-5.3-Flash",
        cwd=str(OUT),
        stderr=lambda line: print("STDERR " + line.rstrip(), flush=True),
    )
    if extra.pop("empty_settings", False):
        base["setting_sources"] = []
    base.update(extra)
    return cc.ClaudeAgentOptions(**base)


async def drain(client, label):
    import claude_agent_sdk as cc
    result = None
    async for msg in client.receive_messages():
        d = dataclasses.asdict(msg)
        d = json.loads(json.dumps(d, default=str))
        if isinstance(msg, cc.AssistantMessage):
            blocks = d.get("content", [])
            kinds = {}
            for b in blocks:
                if isinstance(b, dict):
                    kind = b.get("type", "?")
                    length = len(b.get("text") or b.get("thinking") or "")
                    kinds.setdefault(kind, 0)
                    kinds[kind] += length
            log(f"{label}.assistant", {
                "message_id": d.get("message_id"), "session_id": d.get("session_id"),
                "usage": d.get("usage"), "stop_reason": d.get("stop_reason"),
                "block_chars": kinds,
            })
        elif isinstance(msg, cc.ResultMessage):
            log(f"{label}.result", {
                "subtype": d.get("subtype"), "terminal_reason": d.get("terminal_reason"),
                "usage": d.get("usage"), "model_usage": d.get("model_usage"),
                "num_turns": d.get("num_turns"), "total_cost_usd": d.get("total_cost_usd"),
            })
            result = d
            break  # 流式会话常驻:root ResultMessage 即 break,傻等=永久挂起
        elif isinstance(msg, cc.SystemMessage):
            log(f"{label}.system", d)  # 全量记:estimated_tokens/delta/uuid/session 都要
    return result


async def run_variant(name, prompt, **extra):
    import claude_agent_sdk as cc
    t0 = time.time()
    try:
        async with cc.ClaudeSDKClient(options=options(**extra)) as client:
            await client.query(prompt)
            result = await asyncio.wait_for(drain(client, name), timeout=180)
        log(f"{name}.done", {"seconds": round(time.time() - t0, 1)})
        return result
    except Exception as exc:
        log(f"{name}.failed", {"type": type(exc).__name__, "str": str(exc)[:200],
                              "seconds": round(time.time() - t0, 1)})
        return None


async def main():
    import claude_agent_sdk as cc
    log("env", {"sdk_version": cc.__version__ if hasattr(cc, "__version__") else "n/a",
                "model": os.environ.get("ANTHROPIC_MODEL")})
    prompt = "Count from 1 to 30, one number per line, nothing else."
    await run_variant("W1_default_settings", prompt)
    await run_variant("W2_thinking_disabled", prompt, thinking={"type": "disabled"})
    await run_variant("W3_empty_settings", prompt, empty_settings=True)
    (OUT / "events.json").write_text(json.dumps(LOG, ensure_ascii=False, indent=1), encoding="utf-8")

    def summarize(label):
        rows = [r for r in LOG if r["event"].startswith(label)]
        sysm = [r for r in rows if r["event"].endswith(".system")]
        think = [(r["data"].get("estimated_tokens"), r["data"].get("estimated_tokens_delta"))
                 for r in sysm if r["data"].get("subtype") == "thinking_tokens"]
        ast = [r for r in rows if r["event"].endswith(".assistant")]
        res = next((r["data"] for r in rows if r["event"].endswith(".result")), {})
        chars = sum(r["data"]["block_chars"].get("text", 0) for r in ast)
        thinking_chars = sum(r["data"]["block_chars"].get("thinking", 0) for r in ast)
        return {
            "assistant_msgs": len({r["data"].get("message_id") for r in ast}),
            "output_usage_nonzero": any((r["data"].get("usage") or {}).get("output_tokens") for r in ast),
            "result_usage": res.get("usage"), "result_model_usage": res.get("model_usage"),
            "thinking_notifications": len(think),
            "thinking_last_estimate": think[-1][0] if think else None,
            "thinking_chars_in_blocks": thinking_chars,
            "text_chars": chars,
        }
    summary = {w: summarize(w) for w in ("W1_default_settings", "W2_thinking_disabled", "W3_empty_settings")}
    print("SUMMARY " + json.dumps(summary, ensure_ascii=False, default=str), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
