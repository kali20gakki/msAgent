#!/usr/bin/env python3
"""STRATEGY 门禁：量化配置校验 + strategy.json 审计检查。

mode=success（默认）：全对才过；
mode=invalid：有问题才过（用于"重来一次"的边，次数由边的 max_takes 管）。
gate-test 无 run_id 时只判 status。
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path


def emit(passed: bool, reason: str) -> int:
    print(json.dumps({"pass": passed, "reason": reason,
                      "verdict": {"gate_pass": passed}}, ensure_ascii=False))
    return 0


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_quant_config(path: Path) -> tuple[bool, str]:
    from msmodelslim.core.task.practice.config import PracticeConfig
    from msmodelslim.utils.security import yaml_safe_load
    try:
        content = yaml_safe_load(str(path))
    except Exception as exc:  # noqa: BLE001
        return False, f"quant_config parse error: {exc}"
    if not isinstance(content, dict):
        return False, "quant_config root must be mapping"
    try:
        PracticeConfig.model_validate(content)
        return True, "quant_config schema ok"
    except Exception as exc:  # noqa: BLE001
        return False, f"quant_config schema error: {exc}"


def errors_of(payload: dict, obs: dict) -> list[str]:
    errs: list[str] = []
    state = payload.get("state") or {}
    ctx = state.get("context") or {}
    raw_work = ctx.get("workdir")
    if not raw_work:
        return ["workdir missing"]
    workdir = Path(raw_work).resolve()
    round_no = str(obs.get("round") or "1")

    def resolve(raw: str | None, default: Path) -> Path:
        if not raw:
            return default
        p = Path(raw)
        return p if p.is_absolute() else workdir / p

    strategy_path = resolve(obs.get("strategy_path"), workdir / f"round_{round_no}/strategy.json")
    quant_config_path = resolve(obs.get("quant_config_path"), workdir / f"round_{round_no}/quant_config.yaml")
    if not strategy_path.is_file():
        return [f"strategy.json missing: {strategy_path}"]
    if not quant_config_path.is_file():
        return [f"quant_config.yaml missing: {quant_config_path}"]

    ok, reason = validate_quant_config(quant_config_path)
    if not ok:
        errs.append(reason)
    try:
        strategy = json.loads(strategy_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return errs + [f"strategy.json invalid: {exc}"]
    if not str(strategy.get("decision") or "").strip():
        errs.append("strategy decision missing")
    try:
        if int(strategy.get("round") or 0) <= 0:
            errs.append("strategy round invalid")
    except (TypeError, ValueError):
        errs.append("strategy round invalid")
    if str(strategy.get("quant_config", {}).get("sha256") or "") != sha(quant_config_path):
        errs.append("quant_config sha mismatch")
    for ref in (strategy.get("inputs") or {}).get("history_refs") or []:
        p = Path(ref)
        if not p.is_absolute():
            p = workdir / p
        if not p.exists():
            errs.append(f"history ref missing: {ref}")
    return errs


def main() -> int:
    payload = json.load(sys.stdin)
    gate = payload.get("gate") or {}
    obs = payload.get("observation") or {}
    mode = gate.get("mode", "success")

    if not payload.get("run_id"):
        ok = obs.get("status") == "ok" and not obs.get("state_failure")
        passed = (not ok) if mode == "invalid" else ok
        return emit(passed, f"status={obs.get('status')!r}")

    if mode == "invalid":
        errs = errors_of(payload, obs)
        return emit(bool(errs), "；".join(errs) if errs else "strategy ok（不需要重来）")

    if obs.get("status") != "ok" or obs.get("state_failure"):
        return emit(False, f"observation not ok: {obs.get('status')!r}")
    errs = errors_of(payload, obs)
    if errs:
        return emit(False, "；".join(errs))
    return emit(True, "strategy ok")


if __name__ == "__main__":
    raise SystemExit(main())
