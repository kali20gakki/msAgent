#!/usr/bin/env python3
"""FP_EVAL 门禁：验 FP 基线覆盖与证据内容。

mode=success（默认）：全对才过；
mode=invalid：有问题才过（用于"重来一次"的边，次数由边的 max_takes 管）。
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


def errors_of(payload: dict, obs: dict) -> list[str]:
    state = payload.get("state") or {}
    goal = payload.get("goal") or (state.get("context") or {}).get("goal") or {}
    ctx = state.get("context") or {}
    raw_work = ctx.get("workdir")
    if not raw_work:
        return ["workdir missing"]
    workdir = Path(raw_work).resolve()
    raw_path = obs.get("fp_baseline_path")
    if raw_path:
        path = Path(raw_path)
        if not path.is_absolute():
            path = workdir / path
    else:
        path = workdir / "fp_baseline.json"
    if not path.is_file():
        return [f"fp_baseline missing: {path}"]
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return [f"fp_baseline invalid: {exc}"]
    errs: list[str] = []
    if data.get("model_kind") != "fp":
        errs.append("model_kind must be fp")
    model = data.get("model_path")
    if not model or not Path(model).exists():
        errs.append("fp model_path missing")
    required = set((((goal.get("accuracy_requirement") or {}).get("per_dataset")) or {}).keys())
    datasets = data.get("datasets") or {}
    missing = required - set(datasets)
    if missing:
        errs.append(f"fp datasets missing: {sorted(missing)}")
    for name, item in datasets.items():
        if not isinstance(item, dict) or item.get("score") is None:
            errs.append(f"fp score missing: {name}")
            continue
        if not item.get("config_digest"):
            errs.append(f"fp config_digest missing: {name}")
        ev = item.get("evidence") or {}
        ep = ev.get("path")
        if not ep:
            errs.append(f"fp evidence missing: {name}")
            continue
        p = Path(ep)
        if not p.is_absolute():
            p = workdir / p
        if not p.is_file() or p.stat().st_size <= 0 or not p.read_text(encoding="utf-8", errors="replace").strip():
            errs.append(f"fp evidence empty: {name}")
            continue
        if ev.get("sha256") and sha(p) != ev["sha256"]:
            errs.append(f"fp evidence sha mismatch: {name}")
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
        if obs.get("state_failure") == "fp_eval_env_failed":
            return emit(True, "fp_eval_env_failed：可重试")
        errs = errors_of(payload, obs)
        return emit(bool(errs), "；".join(errs) if errs else "fp eval ok（不需要重来）")

    if obs.get("status") != "ok" or obs.get("state_failure"):
        return emit(False, f"observation not ok: {obs.get('status')!r}")
    errs = errors_of(payload, obs)
    if errs:
        return emit(False, "；".join(errs))
    return emit(True, "fp eval ok")


if __name__ == "__main__":
    raise SystemExit(main())
