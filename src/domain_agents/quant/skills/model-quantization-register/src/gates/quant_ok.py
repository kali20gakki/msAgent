#!/usr/bin/env python3
"""QUANTIZE 成功门禁：只读持久化日志/产物，不信 agent 自报。"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from biz import goal as _goal  # noqa: E402


def emit(passed: bool, reason: str) -> int:
    print(json.dumps({"pass": passed, "reason": reason,
                      "verdict": {"gate_pass": passed}}, ensure_ascii=False))
    return 0


def main() -> int:
    payload = json.load(sys.stdin)
    obs = payload.get("observation") or {}
    if not payload.get("run_id"):
        return emit(obs.get("status") == "ok" and not obs.get("state_failure"),
                    f"status={obs.get('status')!r}")
    if obs.get("status") != "ok" or obs.get("state_failure"):
        return emit(False, f"observation not ok: {obs.get('status')!r}")

    state = payload.get("state") or {}
    goal = _goal(payload)
    ctx = state.get("context") or {}
    raw_work = ctx.get("workdir")
    if not raw_work:
        return emit(False, "workdir missing")
    workdir = Path(raw_work).resolve()
    raw_log = obs.get("log_path")
    if not raw_log:
        return emit(False, "quant log_path missing")
    log = Path(raw_log)
    if not log.is_absolute():
        log = (workdir / log).resolve()
    try:
        log.relative_to(workdir)
    except Exception:  # noqa: BLE001
        return emit(False, "log path escapes workdir")
    if not log.is_file() or log.stat().st_size == 0:
        return emit(False, "quant log missing/empty")
    text = log.read_text(encoding="utf-8", errors="replace")
    m = re.findall(r"\[quantize\]\s*exit_code=(-?\d+)", text)
    if not m:
        return emit(False, "quant log missing exit_code")
    if int(m[-1]) != 0:
        return emit(False, f"quant exit_code={m[-1]}")

    raw_q = obs.get("quantized_path")
    if not raw_q:
        return emit(False, "quantized_path missing")
    qpath = Path(raw_q)
    if not qpath.is_absolute():
        qpath = (workdir / qpath).resolve()
    if not qpath.exists():
        return emit(False, f"quantized path missing: {qpath}")
    files = [p for p in qpath.rglob("*") if p.is_file()] if qpath.is_dir() else []
    if not files or sum(p.stat().st_size for p in files) <= 0:
        return emit(False, "quantized artifact empty")
    st = [p for p in files if p.suffix == ".safetensors"]
    if not st:
        return emit(False, "quantized artifact has no .safetensors")
    total = sum(p.stat().st_size for p in files)
    if total < 64 * 1024 * 1024:
        return emit(False, f"quantized artifact too small: {total} bytes")
    if not (qpath / "config.json").is_file():
        return emit(False, "quantized artifact missing config.json")
    return emit(True, f"quant ok; files={len(files)}; bytes={total}")


if __name__ == "__main__":
    raise SystemExit(main())
