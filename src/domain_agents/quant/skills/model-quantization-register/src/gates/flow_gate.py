#!/usr/bin/env python3
"""AGFSM 量化主流程门禁。

stdin 读 payload；stdout 最后一行 {pass, reason, verdict}。
只读 observation/verdict/budget/state.context，
以及生产模式下显式允许的命令/产物。
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from biz import goal as _goal  # noqa: E402


def _emit(passed: bool, reason: str, sf: str | None = None, source: dict | None = None) -> int:
    verdict = {
        "gate_pass": passed,
        "state_failure": sf,
        "source": source,
    }
    print(json.dumps({"pass": passed, "reason": reason, "verdict": verdict}, ensure_ascii=False))
    return 0


def _context(payload: dict) -> dict:
    state = payload.get("state") or {}
    goal = _goal(payload)
    return state.get("context") or {}


def _workdir(payload: dict) -> Path | None:
    ctx = _context(payload)
    raw = ctx.get("workdir") or payload.get("workdir")
    return Path(raw).resolve() if raw else None


def _model_path(payload: dict, obs: dict) -> Path | None:
    raw = obs.get("model_path") or goal.get("model_path")
    return Path(raw).resolve() if raw else None


def _size_bytes(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            total += p.stat().st_size
    return total


def _env_live(payload: dict, obs: dict) -> tuple[bool, str]:
    workdir = _workdir(payload)
    model = _model_path(payload, obs)
    if workdir is None or model is None:
        return True, "live env check skipped (no workdir/model)"
    try:
        proc = subprocess.run(
            ["msmodelslim", "--help"],
            cwd=str(workdir),
            capture_output=True,
            text=True,
            timeout=60,
        )
    except FileNotFoundError:
        return False, "msmodelslim not found"
    except Exception as exc:  # noqa: BLE001
        return False, f"msmodelslim --help failed: {exc}"
    if proc.returncode != 0:
        return False, f"msmodelslim --help exit={proc.returncode}"
    if not model.exists():
        return False, f"model_path missing: {model}"
    model_size = _size_bytes(model)
    if model_size <= 0:
        return False, "model dir empty"
    free = shutil.disk_usage(workdir).free
    if free < model_size:
        return False, f"disk_low free={free} model={model_size}"
    return True, "live env check ok"


def _quant_live(payload: dict, obs: dict) -> tuple[bool, str]:
    workdir = _workdir(payload)
    obs_log = obs.get("log_path")
    if workdir is None or not obs_log:
        return True, "live quant check skipped (no workdir/log)"
    log = (workdir / obs_log).resolve()
    try:
        log.relative_to(workdir)
    except Exception:  # noqa: BLE001
        return False, "log path escapes workdir"
    if not log.is_file() or log.stat().st_size == 0:
        return False, "quant log missing/empty"
    text = log.read_text(encoding="utf-8", errors="replace")
    matches = re.findall(r"\[quantize\]\s*exit_code=(\d+)", text)
    if not matches:
        return False, "quant log missing exit_code"
    if int(matches[-1]) != 0:
        return False, f"quant exit_code={matches[-1]}"
    qdir = obs.get("quantized_path")
    if qdir:
        qpath = Path(qdir)
        if not qpath.is_absolute():
            qpath = (workdir / qdir).resolve()
        if not qpath.exists():
            return False, f"quantized path missing: {qpath}"
        files = [p for p in qpath.rglob("*") if p.is_file()] if qpath.is_dir() else []
        if not files or sum(p.stat().st_size for p in files) <= 0:
            return False, "quantized artifact empty"
    return True, "live quant check ok"


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except Exception as exc:  # noqa: BLE001
        return _emit(False, f"invalid input: {exc}")

    gate = payload.get("gate") or {}
    obs = payload.get("observation") or {}
    verdict = payload.get("verdict") or {}
    budget = payload.get("budget") or {}
    mode = gate.get("mode", "success")
    status = obs.get("status")
    sf = obs.get("state_failure")
    if not sf and obs.get("failure_code"):
        sf = obs.get("failure_code")
    if status == "engine_error":
        # 机械层只说“没观测/超时/被杀”；归成哪个业务失败码是本流程的事
        kind = (obs.get("engine") or {}).get("kind")
        sf = {"stopped": "interrupted", "no_output": "interrupted",
              "timeout": "transient", "exec_error": "transient"}.get(kind, "unknown")
        status = "failed"
    source = obs.get("source")
    reasons: list[str] = []

    if mode == "success":
        passed = status == "ok" and not sf
        reason = f"status={status!r} state_failure={sf!r}"
    elif mode == "env_ok":
        passed = status == "ok" and not sf
        if passed:
            passed, reason = _env_live(payload, obs)
        else:
            reason = f"status={status!r} state_failure={sf!r}"
    elif mode == "quant_ok":
        passed = status == "ok" and not sf
        if passed:
            passed, reason = _quant_live(payload, obs)
        else:
            reason = f"status={status!r} state_failure={sf!r}"
    elif mode == "failure":
        wanted = set(gate.get("state_failures") or [])
        key = gate.get("retry_budget_key")
        exhausted = bool(key) and int(budget.get(key, 0)) <= 0
        passed = (status == "failed" and (not wanted or sf in wanted)) or exhausted
        reason = (f"state_failure={sf!r} wanted={sorted(wanted)}"
                  + (f" retry_budget={key}:{budget.get(key)}" if key else ""))
    elif mode == "retry":
        wanted = set(gate.get("state_failures") or [])
        key = gate.get("budget_key")
        remaining = int(budget.get(key, 0)) if key else 1
        # 失败但没带码 = 观测不合法（例如证据内容不对），同样按可重试处理，
        # 不能因为“没有失败码”就落到无出边。
        untyped = status == "failed" and not sf
        passed = status == "failed" and (not wanted or sf in wanted or untyped) and remaining > 0
        reason = f"state_failure={sf!r} untyped={untyped}, {key}={remaining}"
    elif mode == "resume":
        target = gate.get("target")
        got = obs.get("resume_to")
        passed = status == "ok" and got == target
        reason = f"resume_to={got!r} target={target!r}"
    elif mode == "decision":
        target = gate.get("target")
        got = obs.get("decision")
        passed = status == "ok" and got == target
        reason = f"decision={got!r} target={target!r}"
    elif mode == "outcome":
        target = gate.get("target")
        got = verdict.get("run_outcome")
        report_ok = obs.get("report_ok", True)
        passed = status == "ok" and got == target and bool(report_ok)
        reason = f"run_outcome={got!r} target={target!r} report_ok={report_ok!r}"
    elif mode == "summary_fail":
        report_ok = obs.get("report_ok", True)
        report_exhausted = bool(obs.get("report_retry_exhausted"))
        passed = status == "ok" and (
            (verdict.get("run_outcome") == "fail" and bool(report_ok))
            or report_exhausted
        )
        reason = f"outcome={verdict.get('run_outcome')!r} report_ok={report_ok!r} exhausted={report_exhausted!r}"
    elif mode == "summary_retry":
        report_ok = obs.get("report_ok", True)
        remaining = int(budget.get(gate.get("budget_key", "summary_retries"), 0))
        passed = status == "ok" and not bool(report_ok) and remaining > 0
        reason = f"report_ok={report_ok!r} remaining={remaining}"
    elif mode == "accuracy":
        passed = status == "ok" and obs.get("accuracy_pass") is False and int(budget.get("rounds", 0)) > 0
        reason = f"accuracy_pass={obs.get('accuracy_pass')!r} rounds={budget.get('rounds')!r}"
    elif mode == "escalate_retry":
        passed = status == "failed"
        reason = f"state_failure={sf!r}"
    else:
        passed = False
        reason = f"unknown gate mode: {mode!r}"

    if passed:
        reasons.append(reason)
    return _emit(passed, reason, sf, source)


if __name__ == "__main__":
    raise SystemExit(main())
